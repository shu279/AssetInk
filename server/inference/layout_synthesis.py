"""Coarse-layout & color-guided per-object synthesis engine (Issue #86, parent #72).

Treats rough hand-drawn blobs strictly as **position, approximate scale, and coarse
color distribution**, while each object palette item's text prompt (falling back to
`name` when `prompt` is blank) and optional per-material reference image determine
the **actual object form, parts, and texture**:

- **Step 1 (`extract_object_layouts`)**:
  Extracts per-`material.id` spatial layout (`bbox`, moment-based `centroid (cx, cy)`,
  moment-based spread `(rx, ry)`, `dominant_rgb`, `coarse_color_grid`, quantized
  `color_swatches`), a **smoothed coarse color-layout guide image** that destroys
  jagged hand-drawn brush bumps while preserving position/scale/color distribution,
  and an expanded padded `generation_box` clamped to canvas bounds (and intersected
  with `region_mask_weights` when active) so protruding parts (bottle neck, cork
  stopper, mug handle) can grow naturally outside the original rough blob.
  Strictly separates distinct `material.id` entries even when they share the exact
  same painted RGB color.

- **Step 2 (`CoarseColorGuidanceConfig`, `ConflictResolutionPolicy`,
  `blend_coarse_color_guidance`, `build_object_synthesis_plan`)**:
  Implements the two-phase denoising guidance schedule: early steps
  (`step_ratio <= guidance_end_ratio`, default `0.40`) gently inject coarse color and
  layout guidance (prioritizing painted base color over a conflicting-color reference
  photo while keeping highlights/shadows free), whereas late steps
  (`step_ratio > guidance_end_ratio`) leave contour and fine detail 100% free.
  Resolves per-object prompts (`prompt` if non-empty else `name`) through
  `server.inference.prompt_i18n.translate_material_prompt` plus object-shape
  Japanese-to-English enrichment.

- **Step 3 (`compose_object_synthesis_results`)**:
  Synthesizes and extracts each object independently by `material.id` (zero bleed
  between adjacent same-color objects), extracts clean straight-alpha foreground
  preserving protruding parts (cork/neck) AND interior handle holes without causing
  Swiss-cheese holes on interior white glass highlights, and composites back into
  exact canvas coordinates with strict 0-pixel invariance outside `region_mask_weights`
  and on protected/confirmed unchanged sibling objects.

- **Step 4 (`compute_object_layout_fingerprints`, `diff_dirty_object_ids`)**:
  Deterministically fingerprints each object's position/scale/color/prompt/reference
  independently of siblings so `preview` and `finish` share identical layout metadata
  and regenerate only changed objects while protecting confirmed siblings.

Zero third-party dependencies required: runs on Python 3.12 stdlib with optional
NumPy fast paths producing bit-for-bit identical output, plus lazy Diffusers CUDA
integration guarded by `check_allowed_gpu_name` (NVIDIA A100/H100 only).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import math
import re
import threading
import time
import unicodedata
from typing import TYPE_CHECKING, Any, Collection, Mapping, Sequence

if TYPE_CHECKING:
    from server.inference.material_reference import MaterialReferenceSpec

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

from server.inference.base import (
    DEFAULT_SDXL_MODEL_ID,
    GpuPolicyError,
    JobCancelledError,
    check_allowed_gpu_name,
    compose_output_rgba,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
)
from server.inference.preview_accel import (
    DEFAULT_TAESDXL_REPO,
    TinyVaePreviewManager,
)
from server.inference.prompt_i18n import (
    TranslatedPrompt,
    contains_japanese,
    merge_negative_prompts,
    normalize_english_prompt,
    translate_material_prompt,
    translate_prompt_to_english,
)
from server.inference.regional import feather_mask_weights
from server.inference.silhouette import (
    DEFAULT_DARK_BACKDROP_RGB,
    DEFAULT_LIGHT_BACKDROP_RGB,
    build_silhouette_refinement_prompts,
    select_studio_backdrop_rgb,
)
from server.png_codec import RgbaImage
from server.protocol import GenerateRequest, MaterialSpec, ReferenceImageSpec

DEFAULT_GUIDANCE_END_RATIO = 0.40
DEFAULT_EARLY_BLEND_STRENGTH = 0.34
DEFAULT_PADDING_RATIO = 0.45
DEFAULT_MIN_PADDING_PX = 24
DEFAULT_MAX_PADDING_PX = 160
DEFAULT_COARSE_GRID_SIZE = 4
COLOR_CONFLICT_RGB_THRESHOLD = 72.0

# Issue #86 A100 fixes: SDXL 1.0 anti-tiling synthesis resolution floor (>= 768, multiple of 64),
# preview LCM-LoRA acceleration default, and calibrated layout IP-Adapter scale (~0.38).
DEFAULT_SDXL_MIN_SYNTHESIS_SIZE = 768
DEFAULT_SDXL_MAX_SYNTHESIS_SIZE = 1024
DEFAULT_SDXL_SIZE_MULTIPLE = 64
DEFAULT_LCM_LORA_REPO = "latent-consistency/lcm-lora-sdxl"
DEFAULT_LAYOUT_IP_ADAPTER_SCALE = 0.38
DEFAULT_LAYOUT_CONFLICT_IP_ADAPTER_MAX_SCALE = 0.38

_SINGLE_OBJECT_FRAMING_CUE = "single isolated centered object on a clean uniform studio background"

_ANTI_TILING_NEGATIVE_TERMS: tuple[str, ...] = (
    "grid",
    "collage",
    "multiple objects",
    "sprite sheet",
    "repeated pattern",
    "tiled",
    "split panel",
    "contact sheet",
    "multiple views",
)

_NONZERO_TO_FF = b"\x00" + b"\xff" * 255
_NONZERO_TO_01 = b"\x00" + b"\x01" * 255
_ZERO_TO_FF = b"\xff" + b"\x00" * 255
_EQ255_TO_FF = b"\x00" * 255 + b"\xff"
_SEMI_1_TO_254 = b"\x00" + b"\xff" * 254 + b"\x00"
_U8_TO_NORM_F32: tuple[float, ...] = tuple(v / 127.5 - 1.0 for v in range(256))

# Precomputed fixed-point super-Gaussian ellipse alpha LUT for d2 in [0.00, 3.00]
# Guarantees bit-for-bit NumPy <-> stdlib parity with zero floating-point drift.
_ELLIPSE_LUT_STEPS = 300
_ELLIPSE_ALPHA_LUT: tuple[int, ...] = tuple(
    max(0, min(255, int(round(255.0 * math.exp(-0.85 * ((i / 100.0) ** 1.5))))))
    for i in range(_ELLIPSE_LUT_STEPS + 1)
)

# Supplemental Japanese -> English object form / parts / ornament vocabulary for Issue #86.
# Applied only to supplement `server.inference.prompt_i18n.translate_material_prompt`
# so object-identity & protruding-part terms (e.g. コルク栓, 薬瓶, 六角柱, 縦縞, 取っ手)
# translate cleanly without modifying `prompt_i18n.py`.
_OBJECT_SHAPE_LEXICON: tuple[tuple[str, str], ...] = (
    ("コルク栓のある丸いガラスの薬瓶", "round glass potion bottle with narrow bottle neck and wooden cork stopper"),
    ("コルク栓付き", "with wooden cork stopper"),
    ("コルク栓", "wooden cork stopper"),
    ("コルクの栓", "wooden cork stopper"),
    ("コルク", "natural cork"),
    ("薬瓶", "glass potion bottle with narrow bottle neck"),
    ("魔法の瓶", "ornate magic potion bottle with narrow neck"),
    ("小瓶", "small glass vial bottle with narrow neck"),
    ("香水瓶", "ornate glass perfume bottle with stopper"),
    ("花瓶", "sculpted flower vase"),
    ("瓶", "glass bottle with narrow neck"),
    ("ボトル", "bottle with narrow neck"),
    ("栓", "bottle stopper"),
    ("瓶の首", "narrow bottle neck"),
    ("六角柱の水晶", "hexagonal prism crystal pillar with sharp flat facets and crisp ridges"),
    ("六角柱", "hexagonal prism pillar with sharp flat facets and crisp ridges"),
    ("六角形", "hexagonal geometric shape"),
    ("八角形", "octagonal geometric shape"),
    ("三角柱", "triangular prism with crisp flat faces"),
    ("結晶", "faceted crystalline formation with sharp edges"),
    ("稜線", "crisp beveled facet ridges"),
    ("平らな面", "clean flat planar faces"),
    ("取っ手付き", "with curved side handle and open interior handle loop"),
    ("取っ手のある", "with curved side handle and open interior handle loop"),
    ("取っ手", "curved side handle with open interior loop"),
    ("マグカップ", "ceramic mug cup"),
    ("ティーカップ", "porcelain teacup"),
    ("カップ", "cup vessel"),
    ("縦縞模様", "crisp vertical striped pattern"),
    ("縦縞", "crisp vertical striped pattern"),
    ("横縞模様", "crisp horizontal striped pattern"),
    ("横縞", "crisp horizontal striped pattern"),
    ("丸い", "smooth round spherical"),
    ("丸型", "smooth round"),
    ("球体", "smooth spherical"),
    ("細長い", "slender elongated"),
    ("厚みのある", "thick-walled solid"),
    ("厚み", "thick-walled depth"),
    ("宝箱", "ornate treasure chest"),
    ("宝石箱", "ornate jewelry box"),
    ("ランタン", "ornate hanging lantern"),
    ("ランプ", "stylized magic lamp"),
    ("魔法の杖", "ornate magic staff"),
    ("杖", "carved staff"),
    ("剣", "stylized sword blade with hilt"),
    ("盾", "ornate heraldic shield"),
    ("鍵", "ornate antique key"),
    ("王冠", "ornate jeweled crown"),
    ("指輪", "ornate ring band"),
    ("壺", "sculpted ceramic amphora jar"),
    ("帽子", "stylized hat"),
    ("本", "bound hardcover book"),
    ("巻物", "rolled parchment scroll"),
)

_OBJECT_ISOLATION_NEGATIVE_TERMS = (
    *_ANTI_TILING_NEGATIVE_TERMS,
    "background scenery",
    "neighboring objects",
    "extra objects",
    "reference photo background",
    "drop shadow",
    "cast shadow",
    "frame",
    "border",
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoarseColorSwatch:
    """One dominant quantized color cluster inside an object's painted footprint."""

    rgb: tuple[int, int, int]
    fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rgb": list(self.rgb),
            "hex": _rgb_to_hex(self.rgb),
            "fraction": round(self.fraction, 4),
        }


@dataclass(frozen=True)
class ObjectLayoutSpec:
    """Step 1 output: per-`material.id` coarse spatial layout, color guide, and padded crop box."""

    material_id: str
    material_name: str
    canvas_width: int
    canvas_height: int
    pixel_count: int
    bbox: tuple[int, int, int, int]  # tight active (x0, y0, x1_excl, y1_excl)
    centroid: tuple[float, float]  # (cx, cy) in canvas coordinates
    spread: tuple[float, float]  # equivalent semi-axes (rx, ry) from 2nd moments
    dominant_rgb: tuple[int, int, int]
    palette_hex: tuple[str, ...]
    color_swatches: tuple[CoarseColorSwatch, ...]
    coarse_grid_size: int
    coarse_color_grid: tuple[tuple[int, int, int], ...]  # length == coarse_grid_size^2
    generation_box: tuple[int, int, int, int]  # expanded padded (gx0, gy0, gx1_excl, gy1_excl)
    backdrop_rgb: tuple[int, int, int]
    coarse_guide_rgb: bytes  # length == gw * gh * 3 (smoothed coarse color-layout guide)
    coarse_alpha_mask: bytes  # length == gw * gh (0..255 soft layout envelope inside generation_box)
    active_mask_weights: bytes  # length == canvas_width * canvas_height (this object's active mask)
    crop_seed_rgba: RgbaImage  # gw x gh RGBA of this object's original strokes only
    allowed_crop_mask: bytes | None = None  # gw x gh region_mask crop when region_mask is active

    @property
    def generation_width(self) -> int:
        return self.generation_box[2] - self.generation_box[0]

    @property
    def generation_height(self) -> int:
        return self.generation_box[3] - self.generation_box[1]

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "material_id": self.material_id,
            "material_name": self.material_name,
            "pixel_count": self.pixel_count,
            "bbox": list(self.bbox),
            "centroid": [round(self.centroid[0], 3), round(self.centroid[1], 3)],
            "spread": [round(self.spread[0], 3), round(self.spread[1], 3)],
            "dominant_rgb": list(self.dominant_rgb),
            "dominant_hex": _rgb_to_hex(self.dominant_rgb),
            "color_swatches": [s.to_dict() for s in self.color_swatches],
            "generation_box": list(self.generation_box),
            "generation_size": [self.generation_width, self.generation_height],
            "backdrop_rgb": list(self.backdrop_rgb),
        }


@dataclass(frozen=True)
class ConflictResolutionPolicy:
    """Explicit priority policy when hand-drawn color, text prompt, and reference photo conflict.

    Matches Issue #86 specification:
    - Painted base color > reference photo color (e.g., light-blue paint stays light-blue
      even when using a red bottle reference photo).
    - Text prompt object identity > reference photo object.
    - Reference photo supplies texture, ornament, pattern, and style without importing
      reference photo background or neighboring objects.
    - Highlights and shadows retain natural brightness and subtle color variation.
    """

    base_color_priority: str = "painted_over_reference"
    object_identity_priority: str = "text_over_reference"
    reference_role: str = "texture_ornament_style_only"
    allow_lighting_color_variation: bool = True
    reference_color_suppression: float = 0.82
    import_reference_background: bool = False
    import_reference_neighbors: bool = False
    enable_post_transfer_chroma_guard: bool = True
    max_chroma_guard_strength: float = 0.72

    def __post_init__(self) -> None:
        if self.base_color_priority not in ("painted_over_reference", "reference_over_painted", "balanced"):
            raise ValueError(f"Unsupported base_color_priority: {self.base_color_priority!r}")
        if self.object_identity_priority not in ("text_over_reference", "balanced"):
            raise ValueError(f"Unsupported object_identity_priority: {self.object_identity_priority!r}")
        if not (0.0 <= self.reference_color_suppression <= 1.0):
            raise ValueError(
                f"reference_color_suppression must be in [0.0, 1.0], got {self.reference_color_suppression}"
            )
        if not (0.0 <= self.max_chroma_guard_strength <= 1.0):
            raise ValueError(
                f"max_chroma_guard_strength must be in [0.0, 1.0], got {self.max_chroma_guard_strength}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_color_priority": self.base_color_priority,
            "object_identity_priority": self.object_identity_priority,
            "reference_role": self.reference_role,
            "allow_lighting_color_variation": self.allow_lighting_color_variation,
            "reference_color_suppression": round(self.reference_color_suppression, 4),
            "import_reference_background": self.import_reference_background,
            "import_reference_neighbors": self.import_reference_neighbors,
            "enable_post_transfer_chroma_guard": self.enable_post_transfer_chroma_guard,
            "max_chroma_guard_strength": round(self.max_chroma_guard_strength, 4),
        }


@dataclass(frozen=True)
class CoarseColorGuidanceConfig:
    """Two-phase denoising guidance schedule for layout & coarse color conditioning.

    - Early steps (`step_ratio <= guidance_end_ratio`, default `0.40`): gently inject
      smoothed coarse color/layout guidance so position, approximate scale, and painted
      base color lock in early.
    - Late steps (`step_ratio > guidance_end_ratio`): weight drops strictly to `0.0` so
      contours, protruding parts, and fine surface texture remain 100% free to follow
      the text prompt and optional per-material reference image.
    """

    guidance_end_ratio: float = DEFAULT_GUIDANCE_END_RATIO
    early_blend_strength: float = DEFAULT_EARLY_BLEND_STRENGTH
    chroma_priority_boost: float = 0.55
    end_floor_factor: float = 0.25

    def __post_init__(self) -> None:
        if not (0.0 <= self.guidance_end_ratio <= 1.0):
            raise ValueError(f"guidance_end_ratio must be in [0.0, 1.0], got {self.guidance_end_ratio}")
        if not (0.0 <= self.early_blend_strength <= 1.0):
            raise ValueError(
                f"early_blend_strength must be in [0.0, 1.0], got {self.early_blend_strength}"
            )
        if not (0.0 <= self.chroma_priority_boost <= 1.0):
            raise ValueError(
                f"chroma_priority_boost must be in [0.0, 1.0], got {self.chroma_priority_boost}"
            )
        if not (0.0 <= self.end_floor_factor <= 1.0):
            raise ValueError(
                f"end_floor_factor must be in [0.0, 1.0], got {self.end_floor_factor}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "guidance_end_ratio": round(self.guidance_end_ratio, 4),
            "early_blend_strength": round(self.early_blend_strength, 4),
            "chroma_priority_boost": round(self.chroma_priority_boost, 4),
            "end_floor_factor": round(self.end_floor_factor, 4),
        }


@dataclass(frozen=True)
class ObjectSynthesisItem:
    """Per-object synthesis plan linking Step 1 layout, resolved English prompt, and reference."""

    material_id: str
    material_name: str
    layout: ObjectLayoutSpec
    prompt_source: str  # "prompt" | "name" | "fallback"
    raw_prompt: str
    translated_prompt: TranslatedPrompt
    enriched_shape_terms: tuple[str, ...]
    positive_prompt: str
    negative_prompt: str
    reference_image: ReferenceImageSpec | MaterialReferenceSpec | None
    reference_dominant_rgb: tuple[int, int, int] | None
    reference_color_distance: float
    has_reference_color_conflict: bool
    effective_reference_weight: float
    fingerprint: str
    is_dirty: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "material_id": self.material_id,
            "material_name": self.material_name,
            "prompt_source": self.prompt_source,
            "raw_prompt": self.raw_prompt,
            "translated_prompt": self.translated_prompt.to_dict(),
            "enriched_shape_terms": list(self.enriched_shape_terms),
            "positive_prompt": self.positive_prompt,
            "negative_prompt": self.negative_prompt,
            "has_reference_image": self.reference_image is not None,
            "reference_dominant_rgb": (
                list(self.reference_dominant_rgb) if self.reference_dominant_rgb is not None else None
            ),
            "reference_color_distance": round(self.reference_color_distance, 3),
            "has_reference_color_conflict": self.has_reference_color_conflict,
            "effective_reference_weight": round(self.effective_reference_weight, 4),
            "fingerprint": self.fingerprint,
            "is_dirty": self.is_dirty,
            "layout": self.layout.to_metadata_dict(),
        }


@dataclass(frozen=True)
class ObjectSynthesisPlan:
    """Complete per-layer multi-object synthesis plan shared between preview and finish."""

    mode: str
    canvas_width: int
    canvas_height: int
    global_prompt: str
    negative_prompt: str
    has_region_mask: bool
    guidance_config: CoarseColorGuidanceConfig
    conflict_policy: ConflictResolutionPolicy
    items: tuple[ObjectSynthesisItem, ...]
    dirty_material_ids: tuple[str, ...]
    protected_material_ids: tuple[str, ...]
    fingerprints: dict[str, str]

    def get_item(self, material_id: str) -> ObjectSynthesisItem | None:
        for item in self.items:
            if item.material_id == material_id:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "canvas_size": [self.canvas_width, self.canvas_height],
            "global_prompt": self.global_prompt,
            "negative_prompt": self.negative_prompt,
            "has_region_mask": self.has_region_mask,
            "guidance_config": self.guidance_config.to_dict(),
            "conflict_policy": self.conflict_policy.to_dict(),
            "dirty_material_ids": list(self.dirty_material_ids),
            "protected_material_ids": list(self.protected_material_ids),
            "fingerprints": dict(self.fingerprints),
            "items": [item.to_dict() for item in self.items],
        }


@dataclass(frozen=True)
class ObjectSynthesisResult:
    """Synthesized RGB (on studio backdrop) or pre-extracted RGBA for a single object crop."""

    material_id: str
    generated_rgb: bytes | None = None
    generated_rgba: RgbaImage | None = None
    backdrop_rgb: tuple[int, int, int] | None = None
    steps_executed: int = 0
    gpu_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ComposedSynthesisOutput:
    """Step 3 output: composed full-canvas straight-alpha RGBA plus per-object extracted crops."""

    image: RgbaImage
    extracted_objects: dict[str, RgbaImage]
    composited_material_ids: tuple[str, ...]
    protected_material_ids: tuple[str, ...]
    protruding_pixel_counts: dict[str, int]
    carved_hole_pixel_counts: dict[str, int]
    applied_settings: dict[str, Any]


@dataclass(frozen=True)
class ObjectLayoutDiff:
    """Detailed selective regeneration diff between two fingerprint maps."""

    dirty_ids: tuple[str, ...]
    unchanged_ids: tuple[str, ...]
    added_ids: tuple[str, ...]
    modified_ids: tuple[str, ...]
    removed_ids: tuple[str, ...]


# ---------------------------------------------------------------------------
# Color & geometry helpers (zero dependencies + optional NumPy parity)
# ---------------------------------------------------------------------------


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.strip()
    if len(cleaned) == 7 and cleaned[0] == "#":
        return (
            int(cleaned[1:3], 16),
            int(cleaned[3:5], 16),
            int(cleaned[5:7], 16),
        )
    return (128, 128, 128)


def _rgb_euclidean_distance(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    return math.sqrt(
        float((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
    )


def _perceptual_distance(
    r: int,
    g: int,
    b: int,
    bg_r: int,
    bg_g: int,
    bg_b: int,
    chroma_bg: int,
) -> float:
    dr = r - bg_r
    dg = g - bg_g
    db = b - bg_b
    r_bar = 0.5 * (r + bg_r)
    w_r = 2.0 + r_bar / 256.0
    w_b = 2.0 + (255.0 - r_bar) / 256.0
    rgb_d = math.sqrt((w_r * dr * dr + 4.0 * dg * dg + w_b * db * db) / 3.0)
    c_hi = r if r >= g else g
    if b > c_hi:
        c_hi = b
    c_lo = r if r <= g else g
    if b < c_lo:
        c_lo = b
    chroma_px = c_hi - c_lo
    chroma_bonus = 0.35 * (chroma_px - chroma_bg) if chroma_px > chroma_bg else 0.0
    return rgb_d + chroma_bonus


def _describe_rgb_color_name(rgb: tuple[int, int, int]) -> str:
    """Map an RGB triplet to a concise English color phrase for conflict-resistant CLIP cues."""
    r, g, b = rgb
    c_max = max(r, g, b)
    c_min = min(r, g, b)
    delta = c_max - c_min
    lum = (77 * r + 150 * g + 29 * b) >> 8

    if delta <= 22:
        if lum >= 225:
            return "pure white"
        if lum >= 165:
            return "light silver gray"
        if lum >= 85:
            return "neutral gray"
        return "deep charcoal black"

    if c_max == r:
        hue = (60.0 * ((g - b) / float(delta))) % 360.0
    elif c_max == g:
        hue = 60.0 * (((b - r) / float(delta)) + 2.0)
    else:
        hue = 60.0 * (((r - g) / float(delta)) + 4.0)

    prefix = "light pastel " if lum >= 180 else ("deep dark " if lum <= 85 else "vibrant ")
    if hue < 18.0 or hue >= 342.0:
        base = "pink" if lum >= 165 else "red"
    elif hue < 42.0:
        base = "peach orange" if lum >= 175 else ("warm brown" if lum <= 130 else "orange")
    elif hue < 68.0:
        base = "warm yellow"
    elif hue < 160.0:
        base = "green"
    elif hue < 205.0:
        base = "sky blue" if lum >= 160 else "cyan teal"
    elif hue < 252.0:
        base = "blue"
    elif hue < 292.0:
        base = "purple violet"
    else:
        base = "pink magenta"
    return f"{prefix}{base}"


def _average_opaque_rgb(image: RgbaImage) -> tuple[int, int, int]:
    """Compute weighted mean RGB of visible pixels (`A > 0`) with exact NumPy/stdlib parity."""
    n = image.width * image.height
    if n == 0:
        return (128, 128, 128)
    if _NP is not None:
        arr = _NP.frombuffer(image.pixels, dtype=_NP.uint8).reshape(n, 4)
        a = arr[:, 3].astype(_NP.int64)
        sw = int(a.sum())
        if sw <= 0:
            return (128, 128, 128)
        half = sw >> 1
        r = int((int((arr[:, 0].astype(_NP.int64) * a).sum()) + half) // sw)
        g = int((int((arr[:, 1].astype(_NP.int64) * a).sum()) + half) // sw)
        b = int((int((arr[:, 2].astype(_NP.int64) * a).sum()) + half) // sw)
        return (r, g, b)

    src = image.pixels
    sr = sg = sb = sw = 0
    for off in range(0, n * 4, 4):
        av = src[off + 3]
        if av > 0:
            sr += src[off] * av
            sg += src[off + 1] * av
            sb += src[off + 2] * av
            sw += av
    if sw <= 0:
        return (128, 128, 128)
    half = sw >> 1
    return ((sr + half) // sw, (sg + half) // sw, (sb + half) // sw)


def _bbox_from_mask_bytes(mask: bytes, width: int, height: int) -> tuple[int, int, int, int] | None:
    if _NP is not None:
        arr = _NP.frombuffer(mask, dtype=_NP.uint8).reshape(height, width) > 0
        if not bool(arr.any()):
            return None
        ys = _NP.flatnonzero(arr.any(axis=1))
        xs = _NP.flatnonzero(arr.any(axis=0))
        return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)

    nz = mask.translate(_NONZERO_TO_FF)
    if b"\xff" not in nz:
        return None
    zero_row = b"\x00" * width
    min_y = height
    max_y = -1
    min_x = width
    max_x = -1
    off = 0
    for y in range(height):
        row = nz[off : off + width]
        off += width
        if row != zero_row:
            if y < min_y:
                min_y = y
            max_y = y
            fx = row.find(255)
            if fx < min_x:
                min_x = fx
            lx = row.rfind(255)
            if lx > max_x:
                max_x = lx
    if max_y < 0:
        return None
    return (min_x, min_y, max_x + 1, max_y + 1)


def _crop_1ch(buf: bytes, width: int, x0: int, y0: int, x1: int, y1: int) -> bytes:
    if _NP is not None:
        h = len(buf) // width
        arr = _NP.frombuffer(buf, dtype=_NP.uint8).reshape(h, width)
        return _NP.ascontiguousarray(arr[y0:y1, x0:x1]).tobytes()
    cw = x1 - x0
    out = bytearray(cw * (y1 - y0))
    dst = 0
    for y in range(y0, y1):
        src = y * width + x0
        out[dst : dst + cw] = buf[src : src + cw]
        dst += cw
    return bytes(out)


def _crop_rgba_masked(
    image: RgbaImage,
    mask_weights: bytes,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> RgbaImage:
    """Crop RGBA to `(x0, y0, x1, y1)` keeping ONLY pixels where `mask_weights > 0`."""
    cw = x1 - x0
    ch = y1 - y0
    if _NP is not None:
        img_arr = _NP.frombuffer(image.pixels, dtype=_NP.uint8).reshape(image.height, image.width, 4)
        msk_arr = _NP.frombuffer(mask_weights, dtype=_NP.uint8).reshape(image.height, image.width)
        sub_img = img_arr[y0:y1, x0:x1, :]
        sub_msk = msk_arr[y0:y1, x0:x1] > 0
        keep = sub_msk & (sub_img[:, :, 3] > 0)
        out = _NP.where(keep[:, :, None], sub_img, _NP.uint8(0))
        return RgbaImage(width=cw, height=ch, pixels=out.tobytes())

    src = image.pixels
    w = image.width
    crop_m = _crop_1ch(mask_weights, w, x0, y0, x1, y1)
    # Extract cropped channels in bulk
    out_r = bytearray(cw * ch)
    out_g = bytearray(cw * ch)
    out_b = bytearray(cw * ch)
    out_a = bytearray(cw * ch)
    src_r = src[0::4]
    src_g = src[1::4]
    src_b = src[2::4]
    src_a = src[3::4]
    dst = 0
    for y in range(y0, y1):
        s0 = y * w + x0
        s1 = s0 + cw
        out_r[dst : dst + cw] = src_r[s0:s1]
        out_g[dst : dst + cw] = src_g[s0:s1]
        out_b[dst : dst + cw] = src_b[s0:s1]
        out_a[dst : dst + cw] = src_a[s0:s1]
        dst += cw

    n = cw * ch
    keep_i = int.from_bytes(crop_m.translate(_NONZERO_TO_FF), "little") & int.from_bytes(
        bytes(out_a).translate(_NONZERO_TO_FF), "little"
    )
    out = bytearray(n * 4)
    out[0::4] = (int.from_bytes(out_r, "little") & keep_i).to_bytes(n, "little")
    out[1::4] = (int.from_bytes(out_g, "little") & keep_i).to_bytes(n, "little")
    out[2::4] = (int.from_bytes(out_b, "little") & keep_i).to_bytes(n, "little")
    out[3::4] = (int.from_bytes(out_a, "little") & keep_i).to_bytes(n, "little")
    return RgbaImage(width=cw, height=ch, pixels=bytes(out))


# ---------------------------------------------------------------------------
# Step 1: Per-material coarse layout & smoothed color-layout guide extractor
# ---------------------------------------------------------------------------


def _compute_object_moments_and_color_grid(
    crop_rgba: RgbaImage,
    crop_mask: bytes,
    fallback_rgb: tuple[int, int, int],
    grid_size: int = DEFAULT_COARSE_GRID_SIZE,
) -> tuple[
    tuple[float, float],  # (cx_local, cy_local)
    tuple[float, float],  # (rx, ry)
    tuple[int, int, int],  # dominant_rgb
    tuple[CoarseColorSwatch, ...],
    tuple[tuple[int, int, int], ...],  # coarse_color_grid (grid_size * grid_size)
]:
    """Compute exact weighted spatial moments, dominant color, swatches, and GxG color grid.

    Uses exact integer accumulators so NumPy and stdlib paths produce bit-for-bit identical
    centroids, spreads, dominant colors, swatches, and coarse color grids.
    """
    gw, gh = crop_rgba.width, crop_rgba.height
    n = gw * gh

    if _NP is not None:
        arr = _NP.frombuffer(crop_rgba.pixels, dtype=_NP.uint8).reshape(gh, gw, 4)
        m = _NP.frombuffer(crop_mask, dtype=_NP.uint8).reshape(gh, gw)
        a = arr[:, :, 3]
        active = (a > 0) & (m > 0)
        if not bool(active.any()):
            default_grid = (fallback_rgb,) * (grid_size * grid_size)
            return (
                (gw * 0.5, gh * 0.5),
                (max(2.0, gw * 0.25), max(2.0, gh * 0.25)),
                fallback_rgb,
                (CoarseColorSwatch(rgb=fallback_rgb, fraction=1.0),),
                default_grid,
            )
        ys_idx, xs_idx = _NP.nonzero(active)
        a_act = a[ys_idx, xs_idx].astype(_NP.int64)
        m_act = m[ys_idx, xs_idx].astype(_NP.int64)
        w_act = _NP.maximum(_NP.int64(1), (a_act * m_act) // _NP.int64(255))
        r_act = arr[ys_idx, xs_idx, 0].astype(_NP.int64)
        g_act = arr[ys_idx, xs_idx, 1].astype(_NP.int64)
        b_act = arr[ys_idx, xs_idx, 2].astype(_NP.int64)

        xs64 = xs_idx.astype(_NP.int64)
        ys64 = ys_idx.astype(_NP.int64)
        sum_w = int(w_act.sum())
        sum_wx = int((w_act * xs64).sum())
        sum_wy = int((w_act * ys64).sum())
        sum_wxx = int((w_act * xs64 * xs64).sum())
        sum_wyy = int((w_act * ys64 * ys64).sum())
        sum_wr = int((w_act * r_act).sum())
        sum_wg = int((w_act * g_act).sum())
        sum_wb = int((w_act * b_act).sum())

        cx_local = (sum_wx / float(sum_w)) + 0.5
        cy_local = (sum_wy / float(sum_w)) + 0.5
        mean_x0 = sum_wx / float(sum_w)
        mean_y0 = sum_wy / float(sum_w)
        var_x = max(1.0, (sum_wxx / float(sum_w)) - mean_x0 * mean_x0)
        var_y = max(1.0, (sum_wyy / float(sum_w)) - mean_y0 * mean_y0)
        rx = max(2.0, 2.0 * math.sqrt(var_x))
        ry = max(2.0, 2.0 * math.sqrt(var_y))
        half = sum_w >> 1
        dominant_rgb = (
            (sum_wr + half) // sum_w,
            (sum_wg + half) // sum_w,
            (sum_wb + half) // sum_w,
        )

        # Quantized 5-bit/channel color buckets for swatches (top 4)
        qkey = ((r_act >> 3) << 10) | ((g_act >> 3) << 5) | (b_act >> 3)
        uniq_keys, inv_idx = _NP.unique(qkey, return_inverse=True)
        k_cnt = uniq_keys.size
        bw = _NP.bincount(inv_idx, weights=w_act, minlength=k_cnt)
        br = _NP.bincount(inv_idx, weights=w_act * r_act, minlength=k_cnt)
        bg = _NP.bincount(inv_idx, weights=w_act * g_act, minlength=k_cnt)
        bb = _NP.bincount(inv_idx, weights=w_act * b_act, minlength=k_cnt)
        buckets: list[tuple[int, int, int, int, int]] = []
        for idx_b in range(k_cnt):
            wi = int(round(float(bw[idx_b])))
            if wi > 0:
                h_i = wi >> 1
                buckets.append(
                    (
                        wi,
                        int(uniq_keys[idx_b]),
                        (int(round(float(br[idx_b]))) + h_i) // wi,
                        (int(round(float(bg[idx_b]))) + h_i) // wi,
                        (int(round(float(bb[idx_b]))) + h_i) // wi,
                    )
                )
        buckets.sort(key=lambda t: (-t[0], t[1]))
        top_buckets = buckets[:4]
        top_w_sum = sum(t[0] for t in top_buckets) or 1
        swatches = tuple(
            CoarseColorSwatch(rgb=(t[2], t[3], t[4]), fraction=t[0] / float(top_w_sum))
            for t in top_buckets
        )

        # Coarse GxG spatial color grid over [cx_local +- 1.25*rx, cy_local +- 1.25*ry]
        min_gx = cx_local - 1.25 * rx
        min_gy = cy_local - 1.25 * ry
        inv_sx = grid_size / max(1.0, 2.5 * rx)
        inv_sy = grid_size / max(1.0, 2.5 * ry)
        gx_i = _NP.clip(_NP.floor(((xs64.astype(_NP.float64) + 0.5) - min_gx) * inv_sx).astype(_NP.int64), 0, grid_size - 1)
        gy_i = _NP.clip(_NP.floor(((ys64.astype(_NP.float64) + 0.5) - min_gy) * inv_sy).astype(_NP.int64), 0, grid_size - 1)
        cell_idx = gy_i * grid_size + gx_i
        nc = grid_size * grid_size
        cw_arr = _NP.bincount(cell_idx, weights=w_act, minlength=nc)
        cr_arr = _NP.bincount(cell_idx, weights=w_act * r_act, minlength=nc)
        cg_arr = _NP.bincount(cell_idx, weights=w_act * g_act, minlength=nc)
        cb_arr = _NP.bincount(cell_idx, weights=w_act * b_act, minlength=nc)
        cell_vals: list[tuple[int, int, int] | None] = []
        for ci in range(nc):
            wi = int(round(float(cw_arr[ci])))
            if wi > 0:
                hi = wi >> 1
                cell_vals.append(
                    (
                        (int(round(float(cr_arr[ci]))) + hi) // wi,
                        (int(round(float(cg_arr[ci]))) + hi) // wi,
                        (int(round(float(cb_arr[ci]))) + hi) // wi,
                    )
                )
            else:
                cell_vals.append(None)
    else:
        src = crop_rgba.pixels
        active_ff = (
            int.from_bytes(src[3::4].translate(_NONZERO_TO_FF), "little")
            & int.from_bytes(crop_mask.translate(_NONZERO_TO_FF), "little")
        ).to_bytes(n, "little")

        if b"\xff" not in active_ff:
            default_grid = (fallback_rgb,) * (grid_size * grid_size)
            return (
                (gw * 0.5, gh * 0.5),
                (max(2.0, gw * 0.25), max(2.0, gh * 0.25)),
                fallback_rgb,
                (CoarseColorSwatch(rgb=fallback_rgb, fraction=1.0),),
                default_grid,
            )

        sum_w = sum_wx = sum_wy = sum_wxx = sum_wyy = 0
        sum_wr = sum_wg = sum_wb = 0
        q_buckets: dict[int, list[int]] = {}
        act_positions: list[tuple[int, int, int, int, int, int]] = []

        pos = active_ff.find(255, 0)
        while pos != -1:
            y = pos // gw
            x = pos - y * gw
            off = pos * 4
            av = src[off + 3]
            mv = crop_mask[pos]
            w_px = (av * mv) // 255
            if w_px <= 0:
                w_px = 1
            rv = src[off]
            gv = src[off + 1]
            bv = src[off + 2]

            sum_w += w_px
            sum_wx += w_px * x
            sum_wy += w_px * y
            sum_wxx += w_px * x * x
            sum_wyy += w_px * y * y
            sum_wr += w_px * rv
            sum_wg += w_px * gv
            sum_wb += w_px * bv

            qk = ((rv >> 3) << 10) | ((gv >> 3) << 5) | (bv >> 3)
            ent = q_buckets.get(qk)
            if ent is None:
                q_buckets[qk] = [w_px, w_px * rv, w_px * gv, w_px * bv]
            else:
                ent[0] += w_px
                ent[1] += w_px * rv
                ent[2] += w_px * gv
                ent[3] += w_px * bv

            act_positions.append((x, y, w_px, rv, gv, bv))
            pos = active_ff.find(255, pos + 1)

        cx_local = (sum_wx / float(sum_w)) + 0.5
        cy_local = (sum_wy / float(sum_w)) + 0.5
        mean_x0 = sum_wx / float(sum_w)
        mean_y0 = sum_wy / float(sum_w)
        var_x = max(1.0, (sum_wxx / float(sum_w)) - mean_x0 * mean_x0)
        var_y = max(1.0, (sum_wyy / float(sum_w)) - mean_y0 * mean_y0)
        rx = max(2.0, 2.0 * math.sqrt(var_x))
        ry = max(2.0, 2.0 * math.sqrt(var_y))
        half = sum_w >> 1
        dominant_rgb = (
            (sum_wr + half) // sum_w,
            (sum_wg + half) // sum_w,
            (sum_wb + half) // sum_w,
        )

        sorted_q = sorted(q_buckets.items(), key=lambda kv: (-kv[1][0], kv[0]))[:4]
        top_w_sum = sum(kv[1][0] for kv in sorted_q) or 1
        swatches = tuple(
            CoarseColorSwatch(
                rgb=(
                    (ent[1] + (ent[0] >> 1)) // ent[0],
                    (ent[2] + (ent[0] >> 1)) // ent[0],
                    (ent[3] + (ent[0] >> 1)) // ent[0],
                ),
                fraction=ent[0] / float(top_w_sum),
            )
            for _, ent in sorted_q
        )

        nc = grid_size * grid_size
        cw_list = [0] * nc
        cr_list = [0] * nc
        cg_list = [0] * nc
        cb_list = [0] * nc
        min_gx = cx_local - 1.25 * rx
        min_gy = cy_local - 1.25 * ry
        inv_sx = grid_size / max(1.0, 2.5 * rx)
        inv_sy = grid_size / max(1.0, 2.5 * ry)
        for x, y, w_px, rv, gv, bv in act_positions:
            gxi = int(math.floor(((x + 0.5) - min_gx) * inv_sx))
            gyi = int(math.floor(((y + 0.5) - min_gy) * inv_sy))
            if gxi < 0:
                gxi = 0
            elif gxi >= grid_size:
                gxi = grid_size - 1
            if gyi < 0:
                gyi = 0
            elif gyi >= grid_size:
                gyi = grid_size - 1
            ci = gyi * grid_size + gxi
            cw_list[ci] += w_px
            cr_list[ci] += w_px * rv
            cg_list[ci] += w_px * gv
            cb_list[ci] += w_px * bv

        cell_vals = []
        for ci in range(nc):
            wi = cw_list[ci]
            if wi > 0:
                hi = wi >> 1
                cell_vals.append(((cr_list[ci] + hi) // wi, (cg_list[ci] + hi) // wi, (cb_list[ci] + hi) // wi))
            else:
                cell_vals.append(None)

    # Fill any empty cells in the GxG coarse color grid from nearest populated cell
    populated = [
        (ci // grid_size, ci % grid_size, rgb)
        for ci, rgb in enumerate(cell_vals)
        if rgb is not None
    ]
    filled_grid: list[tuple[int, int, int]] = []
    for ci, rgb in enumerate(cell_vals):
        if rgb is not None:
            filled_grid.append(rgb)
        elif not populated:
            filled_grid.append(dominant_rgb)
        else:
            cy_c = ci // grid_size
            cx_c = ci % grid_size
            best_d = 10**9
            best_rgb = dominant_rgb
            for py_c, px_c, prgb in populated:
                d2 = (cy_c - py_c) ** 2 + (cx_c - px_c) ** 2
                if d2 < best_d:
                    best_d = d2
                    best_rgb = prgb
            filled_grid.append(best_rgb)

    return (cx_local, cy_local), (rx, ry), dominant_rgb, swatches, tuple(filled_grid)


def _build_smoothed_coarse_guide(
    crop_mask: bytes,
    gw: int,
    gh: int,
    cx_local: float,
    cy_local: float,
    rx: float,
    ry: float,
    coarse_color_grid: tuple[tuple[int, int, int], ...],
    grid_size: int,
    backdrop_rgb: tuple[int, int, int],
) -> tuple[bytes, bytes]:
    """Synthesize smoothed coarse color-layout guide RGB and soft alpha envelope.

    Intentionally destroys high-frequency brush bumps and jagged contour jitter by
    combining:
    - A smooth moment-based super-Gaussian ellipse envelope (65% weight)
    - A 3-pass separable box-blurred version of the rough mask (35% weight)
    - A bilinearly upsampled GxG coarse spatial color field over the moment box
    Composited cleanly over `backdrop_rgb` with bit-for-bit NumPy/stdlib parity.
    """
    n = gw * gh
    # 3-pass box blur approximates a wide Gaussian low-pass filter on the rough silhouette
    blur_r = max(3, min(32, int(round(max(rx, ry) * 0.28))))
    blurred = feather_mask_weights(crop_mask, gw, gh, blur_r)
    blurred = feather_mask_weights(blurred, gw, gh, blur_r)
    blurred = feather_mask_weights(blurred, gw, gh, blur_r)

    inv_rx = 1.0 / max(1.0, rx)
    inv_ry = 1.0 / max(1.0, ry)
    dx2_vals = [(((x + 0.5) - cx_local) * inv_rx) ** 2 for x in range(gw)]
    dy2_vals = [(((y + 0.5) - cy_local) * inv_ry) ** 2 for y in range(gh)]

    uniform_color = all(c == coarse_color_grid[0] for c in coarse_color_grid)
    bg_r, bg_g, bg_b = backdrop_rgb

    min_gx = cx_local - 1.25 * rx
    min_gy = cy_local - 1.25 * ry
    span_x = max(1.0, 2.5 * rx)
    span_y = max(1.0, 2.5 * ry)
    max_g = grid_size - 1

    # Precompute 1D fixed-point (0..256) bilinear interpolation coordinates along X and Y
    x_i0 = [0] * gw
    x_i1 = [0] * gw
    x_fx = [0] * gw
    for x in range(gw):
        u = ((x + 0.5) - min_gx) / span_x * grid_size - 0.5
        if u <= 0.0:
            x_i0[x] = x_i1[x] = 0
            x_fx[x] = 0
        elif u >= max_g:
            x_i0[x] = x_i1[x] = max_g
            x_fx[x] = 0
        else:
            i0 = int(math.floor(u))
            x_i0[x] = i0
            x_i1[x] = min(max_g, i0 + 1)
            x_fx[x] = int(round((u - i0) * 256.0))

    y_j0 = [0] * gh
    y_j1 = [0] * gh
    y_fy = [0] * gh
    for y in range(gh):
        v = ((y + 0.5) - min_gy) / span_y * grid_size - 0.5
        if v <= 0.0:
            y_j0[y] = y_j1[y] = 0
            y_fy[y] = 0
        elif v >= max_g:
            y_j0[y] = y_j1[y] = max_g
            y_fy[y] = 0
        else:
            j0 = int(math.floor(v))
            y_j0[y] = j0
            y_j1[y] = min(max_g, j0 + 1)
            y_fy[y] = int(round((v - j0) * 256.0))

    if _NP is not None:
        lut_arr = _NP.array(_ELLIPSE_ALPHA_LUT, dtype=_NP.uint8)
        dx2_np = _NP.array(dx2_vals, dtype=_NP.float64)[None, :]
        dy2_np = _NP.array(dy2_vals, dtype=_NP.float64)[:, None]
        d2 = dx2_np + dy2_np
        lut_idx = _NP.floor(d2 * 100.0 + 0.5).astype(_NP.int32)
        in_range = lut_idx <= _ELLIPSE_LUT_STEPS
        safe_idx = _NP.where(in_range, _NP.maximum(0, lut_idx), 0)
        ell_a = _NP.where(in_range, lut_arr[safe_idx], _NP.uint8(0))

        blur_arr = _NP.frombuffer(blurred, dtype=_NP.uint8).reshape(gh, gw).astype(_NP.uint16)
        coarse_a = ((blur_arr * _NP.uint16(35) + ell_a.astype(_NP.uint16) * _NP.uint16(65) + _NP.uint16(50)) // _NP.uint16(100)).astype(_NP.uint8)
        coarse_a_16 = coarse_a.astype(_NP.uint16)
        inv_a_16 = _NP.uint16(255) - coarse_a_16

        if uniform_color:
            cr, cg, cb = coarse_color_grid[0]
            out_rgb = _NP.empty((gh, gw, 3), dtype=_NP.uint8)
            out_rgb[:, :, 0] = ((_NP.uint16(cr) * coarse_a_16 + _NP.uint16(bg_r) * inv_a_16 + _NP.uint16(127)) // _NP.uint16(255)).astype(_NP.uint8)
            out_rgb[:, :, 1] = ((_NP.uint16(cg) * coarse_a_16 + _NP.uint16(bg_g) * inv_a_16 + _NP.uint16(127)) // _NP.uint16(255)).astype(_NP.uint8)
            out_rgb[:, :, 2] = ((_NP.uint16(cb) * coarse_a_16 + _NP.uint16(bg_b) * inv_a_16 + _NP.uint16(127)) // _NP.uint16(255)).astype(_NP.uint8)
            return out_rgb.tobytes(), coarse_a.tobytes()

        grid_np = _NP.array(coarse_color_grid, dtype=_NP.int32).reshape(grid_size, grid_size, 3)
        xi0 = _NP.array(x_i0, dtype=_NP.int32)[None, :]
        xi1 = _NP.array(x_i1, dtype=_NP.int32)[None, :]
        xfx = _NP.array(x_fx, dtype=_NP.int32)[None, :, None]
        yj0 = _NP.array(y_j0, dtype=_NP.int32)[:, None]
        yj1 = _NP.array(y_j1, dtype=_NP.int32)[:, None]
        yfy = _NP.array(y_fy, dtype=_NP.int32)[:, None, None]

        c00 = grid_np[yj0, xi0]
        c10 = grid_np[yj0, xi1]
        c01 = grid_np[yj1, xi0]
        c11 = grid_np[yj1, xi1]
        ix = 256 - xfx
        iy = 256 - yfy
        top = (c00 * ix + c10 * xfx + 128) >> 8
        bot = (c01 * ix + c11 * xfx + 128) >> 8
        col = ((top * iy + bot * yfy + 128) >> 8).astype(_NP.uint16)

        bg_np = _NP.array((bg_r, bg_g, bg_b), dtype=_NP.uint16).reshape(1, 1, 3)
        out_rgb = ((col * coarse_a_16[:, :, None] + bg_np * inv_a_16[:, :, None] + _NP.uint16(127)) // _NP.uint16(255)).astype(_NP.uint8)
        return out_rgb.tobytes(), coarse_a.tobytes()

    # Pure-Python stdlib implementation (bit-for-bit identical to NumPy path)
    lut = _ELLIPSE_ALPHA_LUT
    lut_max = _ELLIPSE_LUT_STEPS
    coarse_alpha = bytearray(n)
    out_rgb_b = bytearray(n * 3)

    if uniform_color:
        cr, cg, cb = coarse_color_grid[0]
        # Build 256-entry alpha -> composited RGB channel LUTs for C-speed translation
        r_lut = bytes((cr * a + bg_r * (255 - a) + 127) // 255 for a in range(256))
        g_lut = bytes((cg * a + bg_g * (255 - a) + 127) // 255 for a in range(256))
        b_lut = bytes((cb * a + bg_b * (255 - a) + 127) // 255 for a in range(256))

        for y in range(gh):
            dy2 = dy2_vals[y]
            row_off = y * gw
            for x in range(gw):
                idx_f = (dx2_vals[x] + dy2) * 100.0 + 0.5
                li = int(idx_f)
                ea = lut[li] if 0 <= li <= lut_max else 0
                ba = blurred[row_off + x]
                coarse_alpha[row_off + x] = (ba * 35 + ea * 65 + 50) // 100

        ca_bytes = bytes(coarse_alpha)
        out_rgb_b[0::3] = ca_bytes.translate(r_lut)
        out_rgb_b[1::3] = ca_bytes.translate(g_lut)
        out_rgb_b[2::3] = ca_bytes.translate(b_lut)
        return bytes(out_rgb_b), ca_bytes

    for y in range(gh):
        dy2 = dy2_vals[y]
        j0 = y_j0[y]
        j1 = y_j1[y]
        fy = y_fy[y]
        iy = 256 - fy
        row0 = j0 * grid_size
        row1 = j1 * grid_size
        row_off = y * gw
        for x in range(gw):
            li = int((dx2_vals[x] + dy2) * 100.0 + 0.5)
            ea = lut[li] if 0 <= li <= lut_max else 0
            ba = blurred[row_off + x]
            ca = (ba * 35 + ea * 65 + 50) // 100
            coarse_alpha[row_off + x] = ca
            d = (row_off + x) * 3
            if ca == 0:
                out_rgb_b[d] = bg_r
                out_rgb_b[d + 1] = bg_g
                out_rgb_b[d + 2] = bg_b
                continue
            i0 = x_i0[x]
            i1 = x_i1[x]
            fx = x_fx[x]
            ix = 256 - fx
            c00 = coarse_color_grid[row0 + i0]
            c10 = coarse_color_grid[row0 + i1]
            c01 = coarse_color_grid[row1 + i0]
            c11 = coarse_color_grid[row1 + i1]
            inv_a = 255 - ca
            top_r = (c00[0] * ix + c10[0] * fx + 128) >> 8
            bot_r = (c01[0] * ix + c11[0] * fx + 128) >> 8
            col_r = (top_r * iy + bot_r * fy + 128) >> 8
            top_g = (c00[1] * ix + c10[1] * fx + 128) >> 8
            bot_g = (c01[1] * ix + c11[1] * fx + 128) >> 8
            col_g = (top_g * iy + bot_g * fy + 128) >> 8
            top_b = (c00[2] * ix + c10[2] * fx + 128) >> 8
            bot_b = (c01[2] * ix + c11[2] * fx + 128) >> 8
            col_b = (top_b * iy + bot_b * fy + 128) >> 8
            out_rgb_b[d] = (col_r * ca + bg_r * inv_a + 127) // 255
            out_rgb_b[d + 1] = (col_g * ca + bg_g * inv_a + 127) // 255
            out_rgb_b[d + 2] = (col_b * ca + bg_b * inv_a + 127) // 255

    return bytes(out_rgb_b), bytes(coarse_alpha)


def extract_object_layouts(
    rgba_image: RgbaImage,
    materials: Sequence[MaterialSpec],
    region_mask_weights: bytes | None = None,
    *,
    padding_ratio: float = DEFAULT_PADDING_RATIO,
    min_padding_px: int = DEFAULT_MIN_PADDING_PX,
    max_padding_px: int = DEFAULT_MAX_PADDING_PX,
    coarse_grid_size: int = DEFAULT_COARSE_GRID_SIZE,
    backdrop_rgb_override: tuple[int, int, int] | None = None,
) -> tuple[ObjectLayoutSpec, ...]:
    """Step 1: Extract per-`material.id` coarse layout, color guide, and padded generation box.

    Guarantees:
    - Strictly separates distinct `material.id` objects even when painted with identical RGB.
    - Intersects active object pixels and expanded `generation_box` with `region_mask_weights`
      when active, and clamps strictly to canvas bounds `[0..W, 0..H]`.
    - Smoothed coarse color-layout guide removes jagged hand-drawn contour bumps while
      retaining centroid, approximate spread, and coarse color distribution.
    - Materials with zero active pixels (transparent or outside lasso) are omitted.
    """
    width, height = rgba_image.width, rgba_image.height
    total = width * height
    if total == 0 or not materials:
        return ()

    if region_mask_weights is not None and len(region_mask_weights) != total:
        raise ValueError(
            f"region_mask_weights length {len(region_mask_weights)} does not match "
            f"{width}x{height} ({total})"
        )
    if coarse_grid_size < 1 or coarse_grid_size > 16:
        raise ValueError(f"coarse_grid_size must be in [1, 16], got {coarse_grid_size}")

    rm_bytes: bytes | None = None
    rm_bbox: tuple[int, int, int, int] | None = None
    if region_mask_weights is not None:
        rm_bytes = (
            bytes(region_mask_weights)
            if not isinstance(region_mask_weights, bytes)
            else region_mask_weights
        )
        rm_bbox = _bbox_from_mask_bytes(rm_bytes, width, height)
        if rm_bbox is None:
            return ()

    if _NP is not None:
        img_alpha = _NP.frombuffer(rgba_image.pixels, dtype=_NP.uint8).reshape(height, width, 4)[:, :, 3]
        active_base = img_alpha > 0
        if rm_bytes is not None:
            active_base = active_base & (
                _NP.frombuffer(rm_bytes, dtype=_NP.uint8).reshape(height, width) > 0
            )
    else:
        active_base_i = int.from_bytes(rgba_image.pixels[3::4].translate(_NONZERO_TO_FF), "little")
        if rm_bytes is not None:
            active_base_i &= int.from_bytes(rm_bytes.translate(_NONZERO_TO_FF), "little")

    eff_min_pad = min(min_padding_px, max(6, min(width, height) // 8))
    eff_max_pad = max(eff_min_pad, min(max_padding_px, max(width, height) // 2))

    layouts: list[ObjectLayoutSpec] = []
    for mat in materials:
        if len(mat.mask_weights) != total:
            raise ValueError(
                f"Material '{mat.id}' mask_weights length {len(mat.mask_weights)} "
                f"does not match {width}x{height} ({total})"
            )

        if _NP is not None:
            mat_arr = _NP.frombuffer(mat.mask_weights, dtype=_NP.uint8).reshape(height, width)
            eff_arr = _NP.where(active_base, mat_arr, _NP.uint8(0))
            nz = eff_arr > 0
            pixel_count = int(_NP.count_nonzero(nz))
            if pixel_count == 0:
                continue
            ys = _NP.flatnonzero(nz.any(axis=1))
            xs = _NP.flatnonzero(nz.any(axis=0))
            bbox = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
            eff_mask_bytes = eff_arr.tobytes()
        else:
            eff_i = int.from_bytes(mat.mask_weights, "little") & active_base_i
            if eff_i == 0:
                continue
            eff_mask_bytes = eff_i.to_bytes(total, "little")
            pixel_count = total - eff_mask_bytes.count(0)
            bbox_opt = _bbox_from_mask_bytes(eff_mask_bytes, width, height)
            if bbox_opt is None:
                continue
            bbox = bbox_opt

        bw = bbox[2] - bbox[0]
        bh = bbox[3] - bbox[1]
        base_pad = max(eff_min_pad, min(eff_max_pad, int(round(max(bw, bh) * max(0.0, padding_ratio)))))
        # Slightly generous upward padding accommodates protruding bottle necks & cork stoppers
        pad_top = min(eff_max_pad, int(round(base_pad * 1.15)))

        gx0 = max(0, bbox[0] - base_pad)
        gy0 = max(0, bbox[1] - pad_top)
        gx1 = min(width, bbox[2] + base_pad)
        gy1 = min(height, bbox[3] + base_pad)

        if rm_bbox is not None:
            gx0 = max(gx0, rm_bbox[0])
            gy0 = max(gy0, rm_bbox[1])
            gx1 = min(gx1, rm_bbox[2])
            gy1 = min(gy1, rm_bbox[3])
            if gx1 <= gx0 or gy1 <= gy0:
                continue

        gw = gx1 - gx0
        gh = gy1 - gy0
        crop_mask = _crop_1ch(eff_mask_bytes, width, gx0, gy0, gx1, gy1)
        crop_seed = _crop_rgba_masked(rgba_image, eff_mask_bytes, gx0, gy0, gx1, gy1)
        allowed_crop = _crop_1ch(rm_bytes, width, gx0, gy0, gx1, gy1) if rm_bytes is not None else None

        backdrop_rgb = (
            backdrop_rgb_override
            if backdrop_rgb_override is not None
            else select_studio_backdrop_rgb(crop_seed)
        )

        (cx_local, cy_local), (rx, ry), dominant_rgb, swatches, coarse_grid = (
            _compute_object_moments_and_color_grid(
                crop_seed,
                crop_mask,
                fallback_rgb=_hex_to_rgb(mat.color),
                grid_size=coarse_grid_size,
            )
        )
        coarse_guide_rgb, coarse_alpha_mask = _build_smoothed_coarse_guide(
            crop_mask,
            gw,
            gh,
            cx_local,
            cy_local,
            rx,
            ry,
            coarse_grid,
            coarse_grid_size,
            backdrop_rgb,
        )

        layouts.append(
            ObjectLayoutSpec(
                material_id=mat.id,
                material_name=mat.name,
                canvas_width=width,
                canvas_height=height,
                pixel_count=pixel_count,
                bbox=bbox,
                centroid=(gx0 + cx_local, gy0 + cy_local),
                spread=(rx, ry),
                dominant_rgb=dominant_rgb,
                palette_hex=mat.palette_colors,
                color_swatches=swatches,
                coarse_grid_size=coarse_grid_size,
                coarse_color_grid=coarse_grid,
                generation_box=(gx0, gy0, gx1, gy1),
                backdrop_rgb=backdrop_rgb,
                coarse_guide_rgb=coarse_guide_rgb,
                coarse_alpha_mask=coarse_alpha_mask,
                active_mask_weights=eff_mask_bytes,
                crop_seed_rgba=crop_seed,
                allowed_crop_mask=allowed_crop,
            )
        )

    return tuple(layouts)


# ---------------------------------------------------------------------------
# Step 2: Two-phase coarse color guidance schedule & object synthesis planner
# ---------------------------------------------------------------------------


def compute_coarse_guidance_weight(
    step_ratio: float,
    config: CoarseColorGuidanceConfig | None = None,
) -> float:
    """Return early-step coarse guidance weight in `[0.0, 1.0]`.

    - Early phase (`0.0 <= step_ratio <= guidance_end_ratio`): smooth cosine taper
      from `early_blend_strength` down to `early_blend_strength * end_floor_factor`.
    - Late phase (`step_ratio > guidance_end_ratio`): strictly `0.0` (100% free
      contour, parts, and fine surface detail).
    """
    cfg = config or CoarseColorGuidanceConfig()
    if cfg.early_blend_strength <= 0.0 or cfg.guidance_end_ratio <= 0.0:
        return 0.0
    sr_raw = float(step_ratio)
    if not math.isfinite(sr_raw):
        return 0.0
    sr = max(0.0, sr_raw)
    if sr > cfg.guidance_end_ratio:
        return 0.0
    t = sr / cfg.guidance_end_ratio
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * t))
    scale = cfg.end_floor_factor + (1.0 - cfg.end_floor_factor) * cosine_decay
    return max(0.0, min(1.0, cfg.early_blend_strength * scale))


def blend_coarse_color_guidance(
    current_rgb: bytes,
    coarse_guide_rgb: bytes,
    width: int,
    height: int,
    *,
    step_ratio: float,
    config: CoarseColorGuidanceConfig | None = None,
    layout_envelope_mask: bytes | None = None,
    painted_base_rgb: tuple[int, int, int] | None = None,
    reference_dominant_rgb: tuple[int, int, int] | None = None,
    policy: ConflictResolutionPolicy | None = None,
) -> bytes:
    """Inject coarse color & layout guidance during early denoising steps only.

    Guarantees:
    - For `step_ratio > config.guidance_end_ratio`: returns `current_rgb` unchanged
      (0 modified bytes), leaving late-step contours and detail 100% free.
    - When `layout_envelope_mask` is supplied: pixels outside the soft layout envelope
      (`mask == 0`, e.g. where protruding bottle necks/corks grow) remain untouched.
    - When `reference_dominant_rgb` conflicts with `painted_base_rgb` and
      `policy.base_color_priority == "painted_over_reference"`: applies luminance-preserving
      chromatic guidance so the user's painted base color overrides conflicting reference
      hues while preserving 3D specular highlights and shadow shading.
    - Bit-for-bit identical output across NumPy and pure-stdlib paths.
    """
    n = width * height
    expected = n * 3
    if len(current_rgb) != expected:
        raise ValueError(f"current_rgb length {len(current_rgb)} != {expected}")
    if len(coarse_guide_rgb) != expected:
        raise ValueError(f"coarse_guide_rgb length {len(coarse_guide_rgb)} != {expected}")
    if layout_envelope_mask is not None and len(layout_envelope_mask) != n:
        raise ValueError(f"layout_envelope_mask length {len(layout_envelope_mask)} != {n}")

    cfg = config or CoarseColorGuidanceConfig()
    pol = policy or ConflictResolutionPolicy()
    weight = compute_coarse_guidance_weight(step_ratio, cfg)
    if weight <= 0.0:
        return current_rgb

    # Compute conflict-aware chromatic boost when painted base color conflicts with reference photo
    chroma_weight = 0.0
    if (
        pol.base_color_priority == "painted_over_reference"
        and painted_base_rgb is not None
        and reference_dominant_rgb is not None
    ):
        dist = _rgb_euclidean_distance(painted_base_rgb, reference_dominant_rgb)
        if dist >= COLOR_CONFLICT_RGB_THRESHOLD:
            conflict_ratio = min(1.0, (dist - COLOR_CONFLICT_RGB_THRESHOLD) / 140.0)
            extra = cfg.chroma_priority_boost * pol.reference_color_suppression * (0.4 + 0.6 * conflict_ratio)
            chroma_weight = min(0.90, weight + extra)
    elif pol.base_color_priority == "painted_over_reference" and painted_base_rgb is not None:
        chroma_weight = min(0.65, weight * 0.60)

    w_q = int(round(weight * 255.0))
    cw_q = int(round(chroma_weight * 255.0))
    if w_q <= 0 and cw_q <= 0:
        return current_rgb

    preserve_luma = pol.allow_lighting_color_variation
    # When lighting variation is allowed, anchor luminance gently (1/3 weight) so 3D specular
    # highlights & dark shadows keep full dynamic range while chroma tracks the painted base color.
    luma_w_q = (w_q // 3) if preserve_luma else w_q
    eff_chroma_q = max(w_q, cw_q) if preserve_luma else cw_q

    if _NP is not None:
        cur = _NP.frombuffer(current_rgb, dtype=_NP.uint8).reshape(n, 3).astype(_NP.int32)
        gde = _NP.frombuffer(coarse_guide_rgb, dtype=_NP.uint8).reshape(n, 3).astype(_NP.int32)
        if layout_envelope_mask is not None:
            env = _NP.frombuffer(layout_envelope_mask, dtype=_NP.uint8).astype(_NP.int32)
            eff_w = (luma_w_q * env + 127) // 255
            eff_cw = (eff_chroma_q * env + 127) // 255
        else:
            eff_w = _NP.full(n, luma_w_q, dtype=_NP.int32)
            eff_cw = _NP.full(n, eff_chroma_q, dtype=_NP.int32)

        inv_w = 255 - eff_w
        blended = (cur * inv_w[:, None] + gde * eff_w[:, None] + 127) // 255

        if preserve_luma and eff_chroma_q > 0:
            # Luminance-preserving chromatic anchor: keeps highlights & shadows from `blended`
            # while pulling chromatic offset (rgb - luma) toward painted base / coarse guide
            l_cur = (77 * blended[:, 0] + 150 * blended[:, 1] + 29 * blended[:, 2]) >> 8
            if painted_base_rgb is not None:
                pr, pg, pb = painted_base_rgb
                l_base = (77 * pr + 150 * pg + 29 * pb) >> 8
                tgt_chroma = _NP.array((pr - l_base, pg - l_base, pb - l_base), dtype=_NP.int32)[None, :]
            else:
                l_gde = (77 * gde[:, 0] + 150 * gde[:, 1] + 29 * gde[:, 2]) >> 8
                tgt_chroma = gde - l_gde[:, None]
            cur_chroma = blended - l_cur[:, None]
            inv_cw = 255 - eff_cw
            new_chroma = (cur_chroma * inv_cw[:, None] + tgt_chroma * eff_cw[:, None] + 127) // 255
            out = _NP.clip(l_cur[:, None] + new_chroma, 0, 255).astype(_NP.uint8)
        else:
            out = _NP.clip(blended, 0, 255).astype(_NP.uint8)
        return out.tobytes()

    # Pure-Python stdlib path (exact bit-for-bit integer arithmetic parity with NumPy path)
    out_b = bytearray(current_rgb)
    has_env = layout_envelope_mask is not None
    if preserve_luma and painted_base_rgb is not None:
        pr, pg, pb = painted_base_rgb
        l_base = (77 * pr + 150 * pg + 29 * pb) >> 8
        tr_c = pr - l_base
        tg_c = pg - l_base
        tb_c = pb - l_base
    else:
        tr_c = tg_c = tb_c = 0

    for i in range(n):
        if has_env:
            ev = layout_envelope_mask[i]  # type: ignore[index]
            if ev == 0:
                continue
            ew = (luma_w_q * ev + 127) // 255
            ecw = (eff_chroma_q * ev + 127) // 255
        else:
            ew = luma_w_q
            ecw = eff_chroma_q
        if ew == 0 and ecw == 0:
            continue
        off = i * 3
        inv_w = 255 - ew
        br = (current_rgb[off] * inv_w + coarse_guide_rgb[off] * ew + 127) // 255
        bg = (current_rgb[off + 1] * inv_w + coarse_guide_rgb[off + 1] * ew + 127) // 255
        bb = (current_rgb[off + 2] * inv_w + coarse_guide_rgb[off + 2] * ew + 127) // 255
        if preserve_luma and ecw > 0:
            l_cur = (77 * br + 150 * bg + 29 * bb) >> 8
            if painted_base_rgb is None:
                gr = coarse_guide_rgb[off]
                gg = coarse_guide_rgb[off + 1]
                gb = coarse_guide_rgb[off + 2]
                l_g = (77 * gr + 150 * gg + 29 * gb) >> 8
                tcr, tcg, tcb = gr - l_g, gg - l_g, gb - l_g
            else:
                tcr, tcg, tcb = tr_c, tg_c, tb_c
            inv_cw = 255 - ecw
            nr = l_cur + (((br - l_cur) * inv_cw + tcr * ecw + 127) // 255)
            ng = l_cur + (((bg - l_cur) * inv_cw + tcg * ecw + 127) // 255)
            nb = l_cur + (((bb - l_cur) * inv_cw + tcb * ecw + 127) // 255)
            out_b[off] = 0 if nr < 0 else (255 if nr > 255 else nr)
            out_b[off + 1] = 0 if ng < 0 else (255 if ng > 255 else ng)
            out_b[off + 2] = 0 if nb < 0 else (255 if nb > 255 else nb)
        else:
            out_b[off] = 0 if br < 0 else (255 if br > 255 else br)
            out_b[off + 1] = 0 if bg < 0 else (255 if bg > 255 else bg)
            out_b[off + 2] = 0 if bb < 0 else (255 if bb > 255 else bb)

    return bytes(out_b)


def blend_latent_coarse_guidance(
    current_latent: Any,
    guide_latent: Any,
    *,
    step_ratio: float,
    config: CoarseColorGuidanceConfig | None = None,
    latent_envelope: Any | None = None,
) -> tuple[Any, float]:
    """Generic early-step latent guidance mixer (works with PyTorch tensors, NumPy arrays, or lists).

    Returns `(updated_latent, applied_weight)`. For `step_ratio > guidance_end_ratio`,
    returns `(current_latent, 0.0)` with zero computation.
    """
    weight = compute_coarse_guidance_weight(step_ratio, config)
    if weight <= 0.0:
        return current_latent, 0.0
    if isinstance(current_latent, (list, tuple)) and isinstance(guide_latent, (list, tuple)):
        if latent_envelope is not None:
            blended = [
                c * (1.0 - weight * e) + g * (weight * e)
                for c, g, e in zip(current_latent, guide_latent, latent_envelope)
            ]
        else:
            blended = [c * (1.0 - weight) + g * weight for c, g in zip(current_latent, guide_latent)]
        return (tuple(blended) if isinstance(current_latent, tuple) else blended), weight

    # Tensor / NumPy ndarray broadcast arithmetic
    eff_w = weight if latent_envelope is None else (latent_envelope * weight)
    return current_latent * (1.0 - eff_w) + guide_latent * eff_w, weight


def _enrich_object_shape_japanese(
    raw_text: str,
    base_translated: TranslatedPrompt,
) -> tuple[TranslatedPrompt, tuple[str, ...]]:
    """Enrich `prompt_i18n.translate_material_prompt` output with Issue #86 object/part lexicon."""
    if not raw_text or not contains_japanese(raw_text):
        return base_translated, ()

    normalized = unicodedata.normalize("NFKC", raw_text)
    sorted_lex = sorted(_OBJECT_SHAPE_LEXICON, key=lambda pair: (-len(pair[0]), pair[0]))

    matched_jp: list[str] = []
    matched_en: list[str] = []
    idx = 0
    n = len(normalized)
    while idx < n:
        hit: tuple[str, str] | None = None
        for jp, en in sorted_lex:
            if normalized.startswith(jp, idx):
                hit = (jp, en)
                break
        if hit is not None:
            jp, en = hit
            if jp not in matched_jp:
                matched_jp.append(jp)
            if en not in matched_en:
                matched_en.append(en)
            idx += len(jp)
        else:
            idx += 1

    if not matched_en:
        return base_translated, ()

    # Drop raw unmatched Japanese tokens that our object-shape lexicon just resolved
    remaining_unmatched = tuple(
        tok
        for tok in base_translated.unmatched_japanese
        if not any((tok in jp) or (jp in tok) for jp in matched_jp)
    )

    # Strip raw Japanese fragments from base_translated.english if prompt_i18n had 0 vocab hits
    base_clauses = [
        c.strip()
        for c in base_translated.english.split(",")
        if c.strip() and not contains_japanese(c)
    ]
    # Place concrete object-identity / form terms first so CLIP prioritizes what object to build
    combined = normalize_english_prompt(", ".join(matched_en + base_clauses))
    merged_matched = tuple(dict.fromkeys((*matched_jp, *base_translated.matched_terms)))

    return (
        TranslatedPrompt(
            original=base_translated.original,
            english=combined,
            translated=True,
            matched_terms=merged_matched,
            unmatched_japanese=remaining_unmatched,
            negative_hints=base_translated.negative_hints,
        ),
        tuple(matched_jp),
    )


def _describe_rgb_base_hue_word(rgb: tuple[int, int, int]) -> str | None:
    """Return a concise single-word chromatic hue name for negative color-cast suppression."""
    r, g, b = rgb
    c_max = max(r, g, b)
    c_min = min(r, g, b)
    delta = c_max - c_min
    if delta <= 32:
        return None
    if c_max == r:
        hue = (60.0 * ((g - b) / float(delta))) % 360.0
    elif c_max == g:
        hue = 60.0 * (((b - r) / float(delta)) + 2.0)
    else:
        hue = 60.0 * (((r - g) / float(delta)) + 4.0)
    if hue < 18.0 or hue >= 342.0:
        return "red"
    if hue < 45.0:
        return "orange"
    if hue < 72.0:
        return "yellow"
    if hue < 165.0:
        return "green"
    if hue < 252.0:
        return "blue"
    if hue < 298.0:
        return "purple"
    return "pink"


def compute_effective_layout_reference_weight(
    raw_weight: float,
    *,
    has_color_conflict: bool,
    policy: ConflictResolutionPolicy | None = None,
) -> float:
    """Calibrate per-object IP-Adapter scale for texture/pattern transfer without hue hijack.

    When user-painted base color has priority over the reference image, lowers the default
    layout IP-Adapter scale from ~0.60 down to ~0.38 (and gently lower under strong color
    divergence) so surface texture/ornament transfers without overriding painted hue.
    """
    w = max(0.0, min(1.0, float(raw_weight)))
    if w <= 0.0:
        return 0.0
    pol = policy or ConflictResolutionPolicy()
    if pol.base_color_priority != "painted_over_reference":
        return round(w, 4)
    if has_color_conflict:
        suppression = 1.0 - 0.22 * pol.reference_color_suppression
        scaled = w * (DEFAULT_LAYOUT_IP_ADAPTER_SCALE / 0.75) * suppression
        return round(max(0.18, min(DEFAULT_LAYOUT_CONFLICT_IP_ADAPTER_MAX_SCALE, scaled)), 4)
    scaled = w * (DEFAULT_LAYOUT_IP_ADAPTER_SCALE / 0.70)
    return round(max(0.15, min(0.45, scaled)), 4)


def resolve_object_prompt(
    mat: MaterialSpec,
    *,
    global_prompt: str = "",
    negative_prompt: str = "",
    backdrop_rgb: tuple[int, int, int] = DEFAULT_LIGHT_BACKDROP_RGB,
    dominant_rgb: tuple[int, int, int] | None = None,
    has_reference_image: bool = False,
    has_reference_color_conflict: bool = False,
    reference_dominant_rgb: tuple[int, int, int] | None = None,
    policy: ConflictResolutionPolicy | None = None,
) -> tuple[str, str, TranslatedPrompt, tuple[str, ...], str, str]:
    """Resolve effective positive/negative English SDXL prompts for one object.

    Follows Issue #86 priority:
    - Uses `mat.prompt` when non-empty, falling back to `mat.name` when blank.
    - Passes through `server.inference.prompt_i18n.translate_material_prompt` + shape enrichment,
      preserving Japanese negation `negative_hints` and merging them into the negative prompt.
    - Reinforces user's painted base hue while instructing texture/surface-pattern-only transfer
      when a reference image is attached.
    - Enforces clean single-object centered framing and anti-tiling negative cues so SDXL crops
      never collapse into multi-object grids or contact sheets.
    """
    pol = policy or ConflictResolutionPolicy()
    raw_prompt_field = (mat.prompt or "").strip()
    raw_name_field = (mat.name or "").strip()
    if raw_prompt_field:
        prompt_source = "prompt"
        raw_effective = raw_prompt_field
    elif raw_name_field:
        prompt_source = "name"
        raw_effective = raw_name_field
    else:
        prompt_source = "fallback"
        raw_effective = ""

    base_tr = translate_material_prompt(
        raw_prompt_field,
        raw_name_field,
        global_prompt=global_prompt,
    )
    enriched_tr, shape_terms = _enrich_object_shape_japanese(raw_effective, base_tr)

    pos_parts: list[str] = [enriched_tr.english] if enriched_tr.english else []
    if dominant_rgb is not None and pol.base_color_priority == "painted_over_reference":
        color_phrase = _describe_rgb_color_name(dominant_rgb)
        if has_reference_color_conflict:
            pos_parts.append(
                f"dominant {color_phrase} base color, preserve painted {color_phrase} hue, "
                "transfer surface texture and pattern only"
            )
        elif has_reference_image:
            pos_parts.append(
                f"keep painted {color_phrase} base hue with transferred surface texture and pattern"
            )
        elif color_phrase not in enriched_tr.english.lower():
            pos_parts.append(f"{color_phrase} color palette")

    if pol.allow_lighting_color_variation:
        pos_parts.append("natural dimensional highlights and soft shadows")

    # Clean single-object framing prevents SDXL multi-object grid / collage collapse
    bg_lum = (77 * backdrop_rgb[0] + 150 * backdrop_rgb[1] + 29 * backdrop_rgb[2]) >> 8
    pos_parts.append(_SINGLE_OBJECT_FRAMING_CUE)
    if bg_lum < 128:
        pos_parts.append("solid dark slate backdrop")

    raw_neg = (negative_prompt or "").strip()
    base_neg = (
        translate_prompt_to_english(raw_neg).english
        if raw_neg and contains_japanese(raw_neg)
        else raw_neg
    )
    if enriched_tr.negative_hints:
        base_neg = merge_negative_prompts(base_neg, enriched_tr.negative_hints)

    pos_raw = normalize_english_prompt(", ".join(pos_parts))
    pos, neg = build_silhouette_refinement_prompts(
        pos_raw,
        base_neg,
        backdrop_rgb=backdrop_rgb,
        has_region_mask=False,
    )

    neg_lower = neg.lower()
    extra_neg = [t for t in _OBJECT_ISOLATION_NEGATIVE_TERMS if t not in neg_lower]
    if has_reference_image and not pol.import_reference_background:
        if "complex background" not in neg_lower:
            extra_neg.append("complex background")
    if (
        has_reference_color_conflict
        and pol.base_color_priority == "painted_over_reference"
        and reference_dominant_rgb is not None
    ):
        ref_hue = _describe_rgb_base_hue_word(reference_dominant_rgb)
        if ref_hue is not None and re.search(rf"\b{re.escape(ref_hue)}\b", pos.lower()) is None:
            cast_term = f"{ref_hue} color cast"
            if cast_term not in neg_lower:
                extra_neg.append(cast_term)
    if extra_neg:
        neg = merge_negative_prompts(neg, extra_neg)

    return prompt_source, raw_effective, enriched_tr, shape_terms, pos, neg


# ---------------------------------------------------------------------------
# Step 4: Deterministic per-object fingerprints & selective regeneration diff
# ---------------------------------------------------------------------------


def _hash_reference_spec(ref: ReferenceImageSpec | MaterialReferenceSpec | None) -> str:
    if ref is None:
        return "none"
    h = hashlib.sha256()
    h.update(f"{ref.mode}|{ref.weight:.4f}|{ref.image.width}x{ref.image.height}|".encode("utf-8"))
    h.update(ref.image.pixels)
    return h.hexdigest()


def compute_object_layout_fingerprints(
    rgba_image: RgbaImage,
    materials: Sequence[MaterialSpec],
    *,
    global_prompt: str = "",
    negative_prompt: str = "",
    per_material_references: Mapping[str, ReferenceImageSpec | MaterialReferenceSpec | None] | None = None,
    global_reference: ReferenceImageSpec | MaterialReferenceSpec | None = None,
    region_mask_weights: bytes | None = None,
    padding_ratio: float = DEFAULT_PADDING_RATIO,
) -> dict[str, str]:
    """Step 4: Compute deterministic per-`material.id` SHA-256 fingerprints for selective regen.

    Each object's fingerprint depends strictly on:
    - Its own active masked pixels, bbox, centroid, spread, coarse color grid & guide
    - Its own `id`, `name`, `prompt`, `color`, `palette_colors`, `opacity`
    - Its own per-material reference image (if any)
    - Shared global prompt / negative prompt / global reference
    It is 100% independent of sibling materials' edits, so moving/recoloring/reprompting
    object A leaves object B's fingerprint bit-for-bit identical.
    """
    layouts = extract_object_layouts(
        rgba_image,
        materials,
        region_mask_weights=region_mask_weights,
        padding_ratio=padding_ratio,
    )
    mat_by_id = {m.id: m for m in materials}
    global_ref_hash = _hash_reference_spec(global_reference)
    g_prompt_norm = (global_prompt or "").strip()
    n_prompt_norm = (negative_prompt or "").strip()

    fps: dict[str, str] = {}
    for layout in layouts:
        mat = mat_by_id[layout.material_id]
        mat_ref = per_material_references.get(mat.id) if per_material_references else None
        h = hashlib.sha256()
        meta_str = (
            f"v1|{mat.id}|{mat.name.strip()}|{mat.prompt.strip()}|{mat.color}|"
            f"{','.join(mat.palette_colors)}|{mat.opacity:.4f}|"
            f"{g_prompt_norm}|{n_prompt_norm}|{global_ref_hash}|"
            f"{_hash_reference_spec(mat_ref)}|"
            f"{layout.bbox}|{layout.generation_box}|"
            f"{layout.centroid[0]:.3f},{layout.centroid[1]:.3f}|"
            f"{layout.spread[0]:.3f},{layout.spread[1]:.3f}|"
            f"{layout.dominant_rgb}|{layout.coarse_color_grid}|"
        )
        h.update(meta_str.encode("utf-8"))
        # Hash only this object's own cropped seed RGBA (never sibling pixels!)
        h.update(layout.crop_seed_rgba.pixels)
        if layout.allowed_crop_mask is not None:
            h.update(b"|rm|")
            h.update(layout.allowed_crop_mask)
        fps[mat.id] = h.hexdigest()
    return fps


def diff_object_layout_changes(
    previous_fingerprints: Mapping[str, str] | None,
    current_fingerprints: Mapping[str, str],
) -> ObjectLayoutDiff:
    """Return detailed added, modified, unchanged, removed, and dirty object IDs."""
    prev = dict(previous_fingerprints) if previous_fingerprints is not None else {}
    added: list[str] = []
    modified: list[str] = []
    unchanged: list[str] = []
    for mid, fp in current_fingerprints.items():
        if mid not in prev:
            added.append(mid)
        elif prev[mid] != fp:
            modified.append(mid)
        else:
            unchanged.append(mid)
    removed = [mid for mid in prev.keys() if mid not in current_fingerprints]
    dirty = tuple(added + modified)
    return ObjectLayoutDiff(
        dirty_ids=dirty,
        unchanged_ids=tuple(unchanged),
        added_ids=tuple(added),
        modified_ids=tuple(modified),
        removed_ids=tuple(removed),
    )


def diff_dirty_object_ids(
    previous_fingerprints: Mapping[str, str] | None,
    current_fingerprints: Mapping[str, str],
) -> tuple[str, ...]:
    """Step 4: Return deterministic tuple of `material_id`s needing regeneration."""
    return diff_object_layout_changes(previous_fingerprints, current_fingerprints).dirty_ids


def build_object_synthesis_plan(
    rgba_image: RgbaImage,
    materials: Sequence[MaterialSpec],
    *,
    global_prompt: str = "",
    negative_prompt: str = "",
    region_mask_weights: bytes | None = None,
    per_material_references: Mapping[str, ReferenceImageSpec | MaterialReferenceSpec | None] | None = None,
    global_reference: ReferenceImageSpec | MaterialReferenceSpec | None = None,
    mode: str = "finish",
    guidance_config: CoarseColorGuidanceConfig | None = None,
    conflict_policy: ConflictResolutionPolicy | None = None,
    dirty_material_ids: Collection[str] | None = None,
    previous_fingerprints: Mapping[str, str] | None = None,
    padding_ratio: float = DEFAULT_PADDING_RATIO,
) -> ObjectSynthesisPlan:
    """Step 2: Build complete per-object synthesis plan shared between preview and finish."""
    cfg = guidance_config or CoarseColorGuidanceConfig()
    pol = conflict_policy or ConflictResolutionPolicy()

    layouts = extract_object_layouts(
        rgba_image,
        materials,
        region_mask_weights=region_mask_weights,
        padding_ratio=padding_ratio,
    )
    mat_by_id = {m.id: m for m in materials}
    fingerprints = compute_object_layout_fingerprints(
        rgba_image,
        materials,
        global_prompt=global_prompt,
        negative_prompt=negative_prompt,
        per_material_references=per_material_references,
        global_reference=global_reference,
        region_mask_weights=region_mask_weights,
        padding_ratio=padding_ratio,
    )

    if dirty_material_ids is not None:
        dirty_set = set(dirty_material_ids)
    elif previous_fingerprints is not None:
        dirty_set = set(diff_dirty_object_ids(previous_fingerprints, fingerprints))
    else:
        dirty_set = set(fingerprints.keys())

    items: list[ObjectSynthesisItem] = []
    dirty_list: list[str] = []
    protected_list: list[str] = []

    for layout in layouts:
        mat = mat_by_id[layout.material_id]
        # Strictly scope per-material reference to this material.id (never leak across siblings);
        # cleared/None per-material entries fall back cleanly to global_reference.
        mat_ref = per_material_references.get(mat.id) if per_material_references is not None else None
        ref_spec = mat_ref if mat_ref is not None else global_reference
        ref_dom_rgb = _average_opaque_rgb(ref_spec.image) if ref_spec is not None else None
        ref_dist = (
            _rgb_euclidean_distance(layout.dominant_rgb, ref_dom_rgb)
            if ref_dom_rgb is not None
            else 0.0
        )
        has_conflict = ref_dom_rgb is not None and ref_dist >= COLOR_CONFLICT_RGB_THRESHOLD
        if ref_spec is not None:
            eff_ref_w = compute_effective_layout_reference_weight(
                ref_spec.weight,
                has_color_conflict=has_conflict,
                policy=pol,
            )
        else:
            eff_ref_w = 0.0

        p_src, raw_p, tr_p, shape_terms, pos_p, neg_p = resolve_object_prompt(
            mat,
            global_prompt=global_prompt,
            negative_prompt=negative_prompt,
            backdrop_rgb=layout.backdrop_rgb,
            dominant_rgb=layout.dominant_rgb,
            has_reference_image=ref_spec is not None,
            has_reference_color_conflict=has_conflict,
            reference_dominant_rgb=ref_dom_rgb,
            policy=pol,
        )

        is_dirty = mat.id in dirty_set
        if is_dirty:
            dirty_list.append(mat.id)
        else:
            protected_list.append(mat.id)

        items.append(
            ObjectSynthesisItem(
                material_id=mat.id,
                material_name=mat.name,
                layout=layout,
                prompt_source=p_src,
                raw_prompt=raw_p,
                translated_prompt=tr_p,
                enriched_shape_terms=shape_terms,
                positive_prompt=pos_p,
                negative_prompt=neg_p,
                reference_image=ref_spec,
                reference_dominant_rgb=ref_dom_rgb,
                reference_color_distance=ref_dist,
                has_reference_color_conflict=has_conflict,
                effective_reference_weight=eff_ref_w,
                fingerprint=fingerprints[mat.id],
                is_dirty=is_dirty,
            )
        )

    return ObjectSynthesisPlan(
        mode=mode,
        canvas_width=rgba_image.width,
        canvas_height=rgba_image.height,
        global_prompt=(global_prompt or "").strip(),
        negative_prompt=(negative_prompt or "").strip(),
        has_region_mask=region_mask_weights is not None,
        guidance_config=cfg,
        conflict_policy=pol,
        items=tuple(items),
        dirty_material_ids=tuple(dirty_list),
        protected_material_ids=tuple(protected_list),
        fingerprints=fingerprints,
    )


def build_object_synthesis_plan_from_request(
    req: GenerateRequest,
    *,
    per_material_references: Mapping[str, ReferenceImageSpec | MaterialReferenceSpec | None] | None = None,
    guidance_config: CoarseColorGuidanceConfig | None = None,
    conflict_policy: ConflictResolutionPolicy | None = None,
    dirty_material_ids: Collection[str] | None = None,
    previous_fingerprints: Mapping[str, str] | None = None,
    padding_ratio: float = DEFAULT_PADDING_RATIO,
) -> ObjectSynthesisPlan:
    """Convenience adapter building an `ObjectSynthesisPlan` directly from `GenerateRequest`.

    When `per_material_references` is omitted (`None`), automatically extracts non-`None`
    per-material references from `req.materials[].reference` while leaving unset/cleared
    materials to fall back cleanly to `req.reference_image`.
    """
    resolved_per_mat_refs = (
        per_material_references
        if per_material_references is not None
        else {m.id: m.reference for m in req.materials if m.reference is not None}
    )
    return build_object_synthesis_plan(
        req.image,
        req.materials,
        global_prompt=req.global_prompt,
        negative_prompt=req.negative_prompt,
        region_mask_weights=req.region_mask_weights,
        per_material_references=resolved_per_mat_refs,
        global_reference=req.reference_image,
        mode=req.mode,
        guidance_config=guidance_config,
        conflict_policy=conflict_policy,
        dirty_material_ids=dirty_material_ids,
        previous_fingerprints=previous_fingerprints,
        padding_ratio=padding_ratio,
    )


# ---------------------------------------------------------------------------
# Step 3: Isolated straight-alpha extraction (protruding parts + handle holes)
#         & strict invariant-preserving canvas composition
# ---------------------------------------------------------------------------


def _median_int(vals: list[int]) -> int:
    vals.sort()
    m = len(vals) >> 1
    if len(vals) & 1:
        return vals[m]
    return (vals[m - 1] + vals[m]) >> 1


@dataclass(frozen=True)
class _CropBackdropModel:
    """Perimeter-sampled studio backdrop model capturing color, local variance, and edge profiles."""

    bg_rgb: tuple[int, int, int]
    bg_spread: float
    bg_local_var: float
    bg_chroma_spread: float
    backdrop_peak_strength: float
    top_profile: tuple[tuple[int, int, int], ...]
    bottom_profile: tuple[tuple[int, int, int], ...]
    left_profile: tuple[tuple[int, int, int], ...]
    right_profile: tuple[tuple[int, int, int], ...]
    is_uniform: bool


def _bitmask_borders_local(width: int, height: int) -> tuple[int, int, int]:
    n = width * height
    all_mask = int.from_bytes(b"\xff" * n, "little")
    if width <= 1:
        return all_mask, 0, 0
    not_left = int.from_bytes((b"\x00" + b"\xff" * (width - 1)) * height, "little")
    not_right = int.from_bytes((b"\xff" * (width - 1) + b"\x00") * height, "little")
    return all_mask, not_left, not_right


def _dilate_box_ff_local(mask_ff: bytes, width: int, height: int, radius: int) -> bytes:
    """Fast Chebyshev square dilation of a `0x00`/`0xFF` byte mask with NumPy/stdlib parity."""
    if radius <= 0 or width <= 0 or height <= 0 or b"\xff" not in mask_ff:
        return mask_ff
    if _NP is not None:
        arr = _NP.frombuffer(mask_ff, dtype=_NP.uint8).reshape(height, width) > 0
        r = min(radius, max(width, height))
        csum_h = _NP.empty((height, width + 1), dtype=_NP.int32)
        csum_h[:, 0] = 0
        _NP.cumsum(arr, axis=1, dtype=_NP.int32, out=csum_h[:, 1:])
        xs = _NP.arange(width, dtype=_NP.int32)
        horiz = (csum_h[:, _NP.minimum(width, xs + r + 1)] - csum_h[:, _NP.maximum(0, xs - r)]) > 0
        csum_v = _NP.empty((height + 1, width), dtype=_NP.int32)
        csum_v[0, :] = 0
        _NP.cumsum(horiz, axis=0, dtype=_NP.int32, out=csum_v[1:, :])
        ys = _NP.arange(height, dtype=_NP.int32)
        vert = (csum_v[_NP.minimum(height, ys + r + 1), :] - csum_v[_NP.maximum(0, ys - r), :]) > 0
        return _NP.where(vert, _NP.uint8(255), _NP.uint8(0)).tobytes()

    n = width * height
    all_mask = int.from_bytes(b"\xff" * n, "little")
    m = int.from_bytes(mask_ff, "little")
    row_bits = width * 8
    rem = min(radius, width - 1)
    step = 1
    while rem > 0:
        d = step if step <= rem else rem
        rem -= d
        nl = int.from_bytes((b"\x00" * d + b"\xff" * (width - d)) * height, "little")
        nr = int.from_bytes((b"\xff" * (width - d) + b"\x00" * d) * height, "little")
        shift = d * 8
        m = m | ((m & nr) << shift) | ((m & nl) >> shift)
        step <<= 1
    rem = min(radius, height - 1)
    step = 1
    while rem > 0:
        d = step if step <= rem else rem
        rem -= d
        shift = d * row_bits
        m = m | ((m << shift) & all_mask) | (m >> shift)
        step <<= 1
    return m.to_bytes(n, "little")


def _dilate4_ff_local(mask_ff: bytes, width: int, height: int) -> bytes:
    """Single-step 4-connected dilation of a `0x00`/`0xFF` byte mask."""
    if _NP is not None:
        arr = _NP.frombuffer(mask_ff, dtype=_NP.uint8).reshape(height, width) > 0
        out = arr.copy()
        if width > 1:
            out[:, 1:] |= arr[:, :-1]
            out[:, :-1] |= arr[:, 1:]
        if height > 1:
            out[1:, :] |= arr[:-1, :]
            out[:-1, :] |= arr[1:, :]
        return _NP.where(out, _NP.uint8(255), _NP.uint8(0)).tobytes()
    n = width * height
    all_mask, not_l, not_r = _bitmask_borders_local(width, height)
    m = int.from_bytes(mask_ff, "little")
    row_bits = width * 8
    out = m | ((m & not_r) << 8) | ((m & not_l) >> 8) | ((m << row_bits) & all_mask) | (m >> row_bits)
    return out.to_bytes(n, "little")


def _erode8_ff_local(mask_ff: bytes, width: int, height: int, radius: int = 2) -> bytes:
    """Chebyshev 8-connected box erosion of a `0x00`/`0xFF` byte mask."""
    if radius <= 0 or width <= 0 or height <= 0 or b"\xff" not in mask_ff:
        return mask_ff
    if _NP is not None:
        arr = _NP.frombuffer(mask_ff, dtype=_NP.uint8).reshape(height, width) > 0
        r = min(radius, max(width, height))
        inv = ~arr
        csum_h = _NP.empty((height, width + 1), dtype=_NP.int32)
        csum_h[:, 0] = 0
        _NP.cumsum(inv, axis=1, dtype=_NP.int32, out=csum_h[:, 1:])
        xs = _NP.arange(width, dtype=_NP.int32)
        horiz_zero = (csum_h[:, _NP.minimum(width, xs + r + 1)] - csum_h[:, _NP.maximum(0, xs - r)]) > 0
        csum_v = _NP.empty((height + 1, width), dtype=_NP.int32)
        csum_v[0, :] = 0
        _NP.cumsum(horiz_zero, axis=0, dtype=_NP.int32, out=csum_v[1:, :])
        ys = _NP.arange(height, dtype=_NP.int32)
        vert_zero = (csum_v[_NP.minimum(height, ys + r + 1), :] - csum_v[_NP.maximum(0, ys - r), :]) > 0
        return _NP.where(~vert_zero, _NP.uint8(255), _NP.uint8(0)).tobytes()
    n = width * height
    all_m = int.from_bytes(b"\xff" * n, "little")
    inv_ff = (all_m ^ int.from_bytes(mask_ff, "little")).to_bytes(n, "little")
    dil_inv = _dilate_box_ff_local(inv_ff, width, height, radius)
    return (all_m ^ int.from_bytes(dil_inv, "little")).to_bytes(n, "little")


def _propagate_rgb_outward_local(
    r_bytes: bytes,
    g_bytes: bytes,
    b_bytes: bytes,
    valid_ff: bytes,
    width: int,
    height: int,
    steps: int,
) -> tuple[bytes, bytes, bytes, bytes]:
    """Propagate valid foreground RGB outward by `steps` iterations with exact NumPy/stdlib parity."""
    n = width * height
    if steps <= 0 or n == 0 or b"\xff" not in valid_ff:
        return r_bytes, g_bytes, b_bytes, valid_ff
    if _NP is not None:
        r = _NP.frombuffer(r_bytes, dtype=_NP.uint8).reshape(height, width).copy()
        g = _NP.frombuffer(g_bytes, dtype=_NP.uint8).reshape(height, width).copy()
        b = _NP.frombuffer(b_bytes, dtype=_NP.uint8).reshape(height, width).copy()
        valid = _NP.frombuffer(valid_ff, dtype=_NP.uint8).reshape(height, width) > 0
        for _ in range(steps):
            if bool(valid.all()):
                break
            prev_cnt = int(_NP.count_nonzero(valid))
            if width > 1:
                cur_h = valid.copy()
                take_l = (~valid[:, 1:]) & cur_h[:, :-1]
                if bool(take_l.any()):
                    r[:, 1:][take_l] = r[:, :-1][take_l]
                    g[:, 1:][take_l] = g[:, :-1][take_l]
                    b[:, 1:][take_l] = b[:, :-1][take_l]
                    valid[:, 1:] |= take_l
                take_r = (~valid[:, :-1]) & cur_h[:, 1:]
                if bool(take_r.any()):
                    r[:, :-1][take_r] = r[:, 1:][take_r]
                    g[:, :-1][take_r] = g[:, 1:][take_r]
                    b[:, :-1][take_r] = b[:, 1:][take_r]
                    valid[:, :-1] |= take_r
            if height > 1:
                cur_v = valid.copy()
                take_u = (~valid[1:, :]) & cur_v[:-1, :]
                if bool(take_u.any()):
                    r[1:, :][take_u] = r[:-1, :][take_u]
                    g[1:, :][take_u] = g[:-1, :][take_u]
                    b[1:, :][take_u] = b[:-1, :][take_u]
                    valid[1:, :] |= take_u
                take_d = (~valid[:-1, :]) & cur_v[1:, :]
                if bool(take_d.any()):
                    r[:-1, :][take_d] = r[1:, :][take_d]
                    g[:-1, :][take_d] = g[1:, :][take_d]
                    b[:-1, :][take_d] = b[1:, :][take_d]
                    valid[:-1, :] |= take_d
            if int(_NP.count_nonzero(valid)) == prev_cnt:
                break
        return (
            r.tobytes(),
            g.tobytes(),
            b.tobytes(),
            _NP.where(valid, _NP.uint8(255), _NP.uint8(0)).tobytes(),
        )

    all_m, not_l, not_r = _bitmask_borders_local(width, height)
    row_bits = width * 8
    vi = int.from_bytes(valid_ff, "little")
    ri = int.from_bytes(r_bytes, "little") & vi
    gi = int.from_bytes(g_bytes, "little") & vi
    bi = int.from_bytes(b_bytes, "little") & vi
    for _ in range(steps):
        if vi == all_m:
            break
        start_v = vi
        f_r = ((start_v & not_r) << 8) & (all_m ^ vi)
        if f_r:
            ri |= ((ri & not_r) << 8) & f_r
            gi |= ((gi & not_r) << 8) & f_r
            bi |= ((bi & not_r) << 8) & f_r
            vi |= f_r
        f_l = ((start_v & not_l) >> 8) & (all_m ^ vi)
        if f_l:
            ri |= ((ri & not_l) >> 8) & f_l
            gi |= ((gi & not_l) >> 8) & f_l
            bi |= ((bi & not_l) >> 8) & f_l
            vi |= f_l
        mid_v = vi
        f_d = ((mid_v << row_bits) & all_m) & (all_m ^ vi)
        if f_d:
            ri |= ((ri << row_bits) & all_m) & f_d
            gi |= ((gi << row_bits) & all_m) & f_d
            bi |= ((bi << row_bits) & all_m) & f_d
            vi |= f_d
        f_u = (mid_v >> row_bits) & (all_m ^ vi)
        if f_u:
            ri |= (ri >> row_bits) & f_u
            gi |= (gi >> row_bits) & f_u
            bi |= (bi >> row_bits) & f_u
            vi |= f_u
        if vi == start_v:
            break
    return (
        ri.to_bytes(n, "little"),
        gi.to_bytes(n, "little"),
        bi.to_bytes(n, "little"),
        vi.to_bytes(n, "little"),
    )


def _scanline_flood_fill_01(
    cand_01: bytes,
    width: int,
    height: int,
    seeds: list[tuple[int, int]],
    *,
    connectivity: int = 4,
) -> bytes:
    """Fast C-level scanline flood fill over a `0x00`/`0x01` grid."""
    if not seeds or width <= 0 or height <= 0:
        return b"\x00" * (width * height)
    rows = [cand_01[y * width : (y + 1) * width] for y in range(height)]
    vis = [bytearray(width) for _ in range(height)]
    stack: list[tuple[int, int, int]] = []
    for sy, sx in seeds:
        if 0 <= sy < height and 0 <= sx < width:
            rc = rows[sy]
            rv = vis[sy]
            if rc[sx] and not rv[sx]:
                lx = rc.rfind(0, 0, sx) + 1
                rx = rc.find(0, sx)
                rx = width - 1 if rx == -1 else rx - 1
                rv[lx : rx + 1] = b"\x01" * (rx - lx + 1)
                stack.append((sy, lx, rx))
    is_8 = connectivity == 8
    while stack:
        y, x0, x1 = stack.pop()
        scan_start = (x0 - 1 if x0 > 0 else 0) if is_8 else x0
        scan_end = (x1 + 2 if x1 + 1 < width else width) if is_8 else (x1 + 1)
        for ny in (y - 1, y + 1):
            if 0 <= ny < height:
                rc = rows[ny]
                rv = vis[ny]
                x = scan_start
                while x < scan_end:
                    nx = rc.find(1, x, scan_end)
                    if nx == -1:
                        break
                    if rv[nx]:
                        nxt = rv.find(0, nx, scan_end)
                        if nxt == -1:
                            break
                        x = nxt
                        continue
                    lx = rc.rfind(0, 0, nx) + 1
                    rx = rc.find(0, nx)
                    rx = width - 1 if rx == -1 else rx - 1
                    rv[lx : rx + 1] = b"\x01" * (rx - lx + 1)
                    stack.append((ny, lx, rx))
                    x = rx + 1
    return b"".join(vis)


def _fill_and_smooth_1d_profile(
    raw: list[tuple[int, int, int] | None],
    fallback: tuple[int, int, int],
    smooth_radius: int,
) -> tuple[tuple[int, int, int], ...]:
    """Interpolate outlier gaps in a 1D perimeter profile and apply deterministic box smoothing."""
    n = len(raw)
    if n == 0:
        return ()
    valid_idxs = [i for i, v in enumerate(raw) if v is not None]
    if not valid_idxs:
        return (fallback,) * n

    filled: list[tuple[int, int, int]] = [fallback] * n
    first_i = valid_idxs[0]
    first_v = raw[first_i]
    assert first_v is not None
    for i in range(first_i + 1):
        filled[i] = first_v
    for k in range(len(valid_idxs) - 1):
        i0 = valid_idxs[k]
        i1 = valid_idxs[k + 1]
        v0 = raw[i0]
        v1 = raw[i1]
        assert v0 is not None and v1 is not None
        filled[i0] = v0
        span = i1 - i0
        if span > 1:
            half = span >> 1
            for i in range(i0 + 1, i1):
                t = i - i0
                it = span - t
                filled[i] = (
                    (v0[0] * it + v1[0] * t + half) // span,
                    (v0[1] * it + v1[1] * t + half) // span,
                    (v0[2] * it + v1[2] * t + half) // span,
                )
    last_i = valid_idxs[-1]
    last_v = raw[last_i]
    assert last_v is not None
    for i in range(last_i, n):
        filled[i] = last_v

    if smooth_radius <= 0 or n <= 2 or all(v == filled[0] for v in filled):
        return tuple(filled)

    r = min(smooth_radius, n - 1)
    out: list[tuple[int, int, int]] = []
    for i in range(n):
        lo = 0 if i - r < 0 else i - r
        hi = n - 1 if i + r >= n else i + r
        cnt = hi - lo + 1
        sr = sg = sb = 0
        for j in range(lo, hi + 1):
            c = filled[j]
            sr += c[0]
            sg += c[1]
            sb += c[2]
        half = cnt >> 1
        out.append(((sr + half) // cnt, (sg + half) // cnt, (sb + half) // cnt))
    return tuple(out)


def _model_crop_border_backdrop(
    generated_rgb: bytes,
    width: int,
    height: int,
    seed_alpha: bytes,
    backdrop_rgb: tuple[int, int, int],
) -> _CropBackdropModel:
    """Model actual rendered studio backdrop color, local variance, and smooth edge profiles.

    Unlike fixed-threshold white-only estimation, clusters perimeter border pixels across all
    4 edges so shaded gray, off-white, cream, or slightly tinted SDXL studio backdrops are
    modeled accurately without producing solid square cutouts.
    """
    band = max(1, min(3, min(width, height) // 16))

    # Collect unique perimeter pixels from outer `band` on all 4 edges
    non_seed_samples: list[tuple[int, int, int]] = []
    all_samples: list[tuple[int, int, int]] = []

    def _visit(p: int) -> None:
        o = p * 3
        rgb = (generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2])
        all_samples.append(rgb)
        if seed_alpha[p] == 0:
            non_seed_samples.append(rgb)

    for y in range(band):
        ro = y * width
        for x in range(width):
            _visit(ro + x)
    for y in range(max(band, height - band), height):
        ro = y * width
        for x in range(width):
            _visit(ro + x)
    for y in range(band, max(band, height - band)):
        ro = y * width
        for x in range(band):
            _visit(ro + x)
        for x in range(max(band, width - band), width):
            _visit(ro + x)

    samples = non_seed_samples if len(non_seed_samples) >= max(8, (width + height) // 2) else all_samples
    if len(samples) < 4:
        return _CropBackdropModel(
            bg_rgb=backdrop_rgb,
            bg_spread=0.0,
            bg_local_var=0.0,
            bg_chroma_spread=0.0,
            backdrop_peak_strength=0.0,
            top_profile=(backdrop_rgb,) * width,
            bottom_profile=(backdrop_rgb,) * width,
            left_profile=(backdrop_rgb,) * height,
            right_profile=(backdrop_rgb,) * height,
            is_uniform=True,
        )

    # Fast exact-uniform shortcut (100% synthetic/flat backdrop)
    first_s = samples[0]
    if all(s == first_s for s in samples):
        return _CropBackdropModel(
            bg_rgb=first_s,
            bg_spread=0.0,
            bg_local_var=0.0,
            bg_chroma_spread=0.0,
            backdrop_peak_strength=1.0,
            top_profile=(first_s,) * width,
            bottom_profile=(first_s,) * width,
            left_profile=(first_s,) * height,
            right_profile=(first_s,) * height,
            is_uniform=True,
        )

    # Dominant 4-bit/channel quantized border cluster with 3x3x3 neighborhood aggregation
    bins: dict[tuple[int, int, int], list[int]] = {}
    for r, g, b in samples:
        key = (r >> 4, g >> 4, b >> 4)
        ent = bins.get(key)
        if ent is None:
            bins[key] = [1, r, g, b]
        else:
            ent[0] += 1
            ent[1] += r
            ent[2] += g
            ent[3] += b

    br, bg, bb = backdrop_rgb
    best_key: tuple[int, int, int] = next(iter(bins.keys()))
    best_score: tuple[int, int, int] = (-1, 0, 0)
    best_center: tuple[int, int, int] = backdrop_rgb

    for key in sorted(bins.keys()):
        qr, qg, qb = key
        cnt = sr = sg = sb = 0
        for dr in (-1, 0, 1):
            nr = qr + dr
            if not (0 <= nr <= 15):
                continue
            for dg in (-1, 0, 1):
                ng = qg + dg
                if not (0 <= ng <= 15):
                    continue
                for db in (-1, 0, 1):
                    nb = qb + db
                    if not (0 <= nb <= 15):
                        continue
                    ent = bins.get((nr, ng, nb))
                    if ent is not None:
                        cnt += ent[0]
                        sr += ent[1]
                        sg += ent[2]
                        sb += ent[3]
        half = cnt >> 1
        cr = (sr + half) // cnt
        cg = (sg + half) // cnt
        cb = (sb + half) // cnt
        chroma_c = max(cr, cg, cb) - min(cr, cg, cb)
        dist_intended = (cr - br) ** 2 + (cg - bg) ** 2 + (cb - bb) ** 2
        # Maximize border pixel count; break ties toward lower chroma & closer to intended backdrop
        score = (cnt, -chroma_c, -dist_intended)
        if score > best_score:
            best_score = score
            best_key = key
            best_center = (cr, cg, cb)

    c0_r, c0_g, c0_b = best_center
    c0_chroma = max(c0_r, c0_g, c0_b) - min(c0_r, c0_g, c0_b)
    inliers = [
        rgb
        for rgb in samples
        if _perceptual_distance(rgb[0], rgb[1], rgb[2], c0_r, c0_g, c0_b, c0_chroma) <= 58.0
    ]
    if len(inliers) < 4:
        inliers = list(samples)
    peak_strength = len(inliers) / float(max(1, len(samples)))

    in_rs = [c[0] for c in inliers]
    in_gs = [c[1] for c in inliers]
    in_bs = [c[2] for c in inliers]
    est_rgb = (_median_int(in_rs), _median_int(in_gs), _median_int(in_bs))
    er, eg, eb = est_rgb
    chroma_bg = max(er, eg, eb) - min(er, eg, eb)

    dists = sorted(_perceptual_distance(r, g, b, er, eg, eb, chroma_bg) for r, g, b in inliers)
    bg_spread = float(dists[min(len(dists) - 1, int(len(dists) * 0.80))])

    chroma_devs = sorted(abs((max(r, g, b) - min(r, g, b)) - chroma_bg) for r, g, b in inliers)
    bg_chroma_spread = float(chroma_devs[min(len(chroma_devs) - 1, int(len(chroma_devs) * 0.80))])

    # Measure local adjacent-pixel step variance along the 4 outer perimeter rings
    adj_diffs: list[float] = []
    inlier_edge_thresh = max(58.0, bg_spread * 2.2 + 20.0)

    def _collect_edge_steps(coords: list[int]) -> None:
        prev: tuple[int, int, int] | None = None
        for p in coords:
            if seed_alpha[p] > 0:
                prev = None
                continue
            o = p * 3
            cur = (generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2])
            if _perceptual_distance(cur[0], cur[1], cur[2], er, eg, eb, chroma_bg) <= inlier_edge_thresh:
                if prev is not None:
                    pc = max(prev[0], prev[1], prev[2]) - min(prev[0], prev[1], prev[2])
                    adj_diffs.append(_perceptual_distance(cur[0], cur[1], cur[2], prev[0], prev[1], prev[2], pc))
                prev = cur
            else:
                prev = None

    _collect_edge_steps([x for x in range(width)])
    _collect_edge_steps([(height - 1) * width + x for x in range(width)])
    _collect_edge_steps([y * width for y in range(height)])
    _collect_edge_steps([y * width + (width - 1) for y in range(height)])
    if len(adj_diffs) >= 2:
        adj_diffs.sort()
        bg_local_var = float(adj_diffs[min(len(adj_diffs) - 1, int(len(adj_diffs) * 0.80))])
    else:
        bg_local_var = 0.0

    # Build smoothed 1D profiles along all 4 edges for smooth studio gradient modeling (Coons patch)
    profile_thresh = max(65.0, bg_spread * 2.4 + 22.0)

    def _row_profile(y_start: int, y_end: int) -> list[tuple[int, int, int] | None]:
        prof: list[tuple[int, int, int] | None] = []
        for x in range(width):
            sr = sg = sb = cnt = 0
            for y in range(y_start, y_end):
                p = y * width + x
                if seed_alpha[p] > 0:
                    continue
                o = p * 3
                r, g, b = generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2]
                if _perceptual_distance(r, g, b, er, eg, eb, chroma_bg) <= profile_thresh:
                    sr += r
                    sg += g
                    sb += b
                    cnt += 1
            if cnt > 0:
                h_c = cnt >> 1
                prof.append(((sr + h_c) // cnt, (sg + h_c) // cnt, (sb + h_c) // cnt))
            else:
                prof.append(None)
        return prof

    def _col_profile(x_start: int, x_end: int) -> list[tuple[int, int, int] | None]:
        prof: list[tuple[int, int, int] | None] = []
        for y in range(height):
            ro = y * width
            sr = sg = sb = cnt = 0
            for x in range(x_start, x_end):
                p = ro + x
                if seed_alpha[p] > 0:
                    continue
                o = p * 3
                r, g, b = generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2]
                if _perceptual_distance(r, g, b, er, eg, eb, chroma_bg) <= profile_thresh:
                    sr += r
                    sg += g
                    sb += b
                    cnt += 1
            if cnt > 0:
                h_c = cnt >> 1
                prof.append(((sr + h_c) // cnt, (sg + h_c) // cnt, (sb + h_c) // cnt))
            else:
                prof.append(None)
        return prof

    rx_s = max(2, min(8, width // 12))
    ry_s = max(2, min(8, height // 12))
    top_p = list(_fill_and_smooth_1d_profile(_row_profile(0, band), est_rgb, rx_s))
    bot_p = list(_fill_and_smooth_1d_profile(_row_profile(max(0, height - band), height), est_rgb, rx_s))
    left_p = list(_fill_and_smooth_1d_profile(_col_profile(0, band), est_rgb, ry_s))
    right_p = list(_fill_and_smooth_1d_profile(_col_profile(max(0, width - band), width), est_rgb, ry_s))

    # Harmonize 4 corner anchors so the Coons patch is strictly continuous at every corner
    tl = tuple((top_p[0][c] + left_p[0][c] + 1) >> 1 for c in range(3))
    tr = tuple((top_p[-1][c] + right_p[0][c] + 1) >> 1 for c in range(3))
    bl = tuple((bot_p[0][c] + left_p[-1][c] + 1) >> 1 for c in range(3))
    br_c = tuple((bot_p[-1][c] + right_p[-1][c] + 1) >> 1 for c in range(3))
    top_p[0] = left_p[0] = (tl[0], tl[1], tl[2])
    top_p[-1] = right_p[0] = (tr[0], tr[1], tr[2])
    bot_p[0] = left_p[-1] = (bl[0], bl[1], bl[2])
    bot_p[-1] = right_p[-1] = (br_c[0], br_c[1], br_c[2])

    is_uniform = (
        all(v == est_rgb for v in top_p)
        and all(v == est_rgb for v in bot_p)
        and all(v == est_rgb for v in left_p)
        and all(v == est_rgb for v in right_p)
    )
    return _CropBackdropModel(
        bg_rgb=est_rgb,
        bg_spread=bg_spread,
        bg_local_var=bg_local_var,
        bg_chroma_spread=bg_chroma_spread,
        backdrop_peak_strength=peak_strength,
        top_profile=tuple(top_p),
        bottom_profile=tuple(bot_p),
        left_profile=tuple(left_p),
        right_profile=tuple(right_p),
        is_uniform=is_uniform,
    )


def _evaluate_bg_field_rgb(model: _CropBackdropModel, width: int, height: int) -> bytes:
    """Evaluate exact fixed-point Coons-patch studio backdrop RGB field (0-LSB NumPy/stdlib parity)."""
    if model.is_uniform:
        return bytes(model.bg_rgb) * (width * height)

    denom_x = max(1, width - 1)
    denom_y = max(1, height - 1)
    hx = denom_x >> 1
    hy = denom_y >> 1
    u_q = [(x * 256 + hx) // denom_x if width > 1 else 0 for x in range(width)]
    v_q = [(y * 256 + hy) // denom_y if height > 1 else 0 for y in range(height)]
    tl = model.top_profile[0]
    tr = model.top_profile[-1]
    bl = model.bottom_profile[0]
    br = model.bottom_profile[-1]

    if _NP is not None:
        uq = _NP.array(u_q, dtype=_NP.int32)[None, :, None]
        vq = _NP.array(v_q, dtype=_NP.int32)[:, None, None]
        iu = 256 - uq
        iv = 256 - vq
        top_np = _NP.array(model.top_profile, dtype=_NP.int32)[None, :, :]
        bot_np = _NP.array(model.bottom_profile, dtype=_NP.int32)[None, :, :]
        left_np = _NP.array(model.left_profile, dtype=_NP.int32)[:, None, :]
        right_np = _NP.array(model.right_profile, dtype=_NP.int32)[:, None, :]
        tl_np = _NP.array(tl, dtype=_NP.int32).reshape(1, 1, 3)
        tr_np = _NP.array(tr, dtype=_NP.int32).reshape(1, 1, 3)
        bl_np = _NP.array(bl, dtype=_NP.int32).reshape(1, 1, 3)
        br_np = _NP.array(br, dtype=_NP.int32).reshape(1, 1, 3)
        edge_sum = (top_np * iv + bot_np * vq + left_np * iu + right_np * uq) << 8
        corner_sum = tl_np * iu * iv + tr_np * uq * iv + bl_np * iu * vq + br_np * uq * vq
        vals = _NP.clip((edge_sum - corner_sum + 32768) >> 16, 0, 255).astype(_NP.uint8)
        return vals.tobytes()

    out = bytearray(width * height * 3)
    top_p = model.top_profile
    bot_p = model.bottom_profile
    left_p = model.left_profile
    right_p = model.right_profile
    for y in range(height):
        vy = v_q[y]
        ivy = 256 - vy
        lp = left_p[y]
        rp = right_p[y]
        row_o = y * width * 3
        for x in range(width):
            ux = u_q[x]
            iux = 256 - ux
            tp = top_p[x]
            bp = bot_p[x]
            o = row_o + x * 3
            w00 = iux * ivy
            w10 = ux * ivy
            w01 = iux * vy
            w11 = ux * vy
            for c in range(3):
                e_s = (tp[c] * ivy + bp[c] * vy + lp[c] * iux + rp[c] * ux) << 8
                c_s = tl[c] * w00 + tr[c] * w10 + bl[c] * w01 + br[c] * w11
                v = (e_s - c_s + 32768) >> 16
                out[o + c] = 0 if v < 0 else (255 if v > 255 else v)
    return bytes(out)


def _compute_field_bg_strict_and_relax_01(
    generated_rgb: bytes,
    bg_field_rgb: bytes,
    width: int,
    height: int,
    model: _CropBackdropModel,
) -> tuple[bytes, bytes, int]:
    """Classify per-pixel strict and relaxed-smooth background candidates against `bg_field_rgb`.

    Returns `(strict_01, relax_01, step_thresh_int)` with strict 0-LSB NumPy/stdlib parity.
    """
    n = width * height
    strict_thresh = max(12.0, min(38.0, 12.0 + 1.8 * model.bg_spread + 1.6 * model.bg_local_var))
    relax_thresh = max(strict_thresh + 10.0, min(60.0, strict_thresh * 1.55 + 6.0))
    step_thresh_int = max(8, min(24, int(round(8.0 + 2.5 * model.bg_local_var))))
    max_chroma_excess = max(18.0, min(42.0, 18.0 + 1.5 * model.bg_chroma_spread))

    if _NP is not None:
        gen_u8 = _NP.frombuffer(generated_rgb, dtype=_NP.uint8).reshape(height, width, 3)
        bg_u8 = _NP.frombuffer(bg_field_rgb, dtype=_NP.uint8).reshape(height, width, 3)
        gen_f = gen_u8.astype(_NP.float64)
        bg_f = bg_u8.astype(_NP.float64)
        dr = gen_f[:, :, 0] - bg_f[:, :, 0]
        dg = gen_f[:, :, 1] - bg_f[:, :, 1]
        db = gen_f[:, :, 2] - bg_f[:, :, 2]
        r_bar = 0.5 * (gen_f[:, :, 0] + bg_f[:, :, 0])
        w_r = 2.0 + r_bar / 256.0
        w_b = 2.0 + (255.0 - r_bar) / 256.0
        rgb_d = _NP.sqrt((w_r * dr * dr + 4.0 * dg * dg + w_b * db * db) / 3.0)

        c_hi = _NP.maximum(_NP.maximum(gen_u8[:, :, 0], gen_u8[:, :, 1]), gen_u8[:, :, 2]).astype(_NP.int32)
        c_lo = _NP.minimum(_NP.minimum(gen_u8[:, :, 0], gen_u8[:, :, 1]), gen_u8[:, :, 2]).astype(_NP.int32)
        b_hi = _NP.maximum(_NP.maximum(bg_u8[:, :, 0], bg_u8[:, :, 1]), bg_u8[:, :, 2]).astype(_NP.int32)
        b_lo = _NP.minimum(_NP.minimum(bg_u8[:, :, 0], bg_u8[:, :, 1]), bg_u8[:, :, 2]).astype(_NP.int32)
        chroma_excess = (c_hi - c_lo) - (b_hi - b_lo)
        chroma_bonus = _NP.where(chroma_excess > 0, chroma_excess.astype(_NP.float64) * 0.35, 0.0)
        d_field = rgb_d + chroma_bonus

        strict_m = d_field <= strict_thresh
        relax_cand = (~strict_m) & (d_field <= relax_thresh) & (chroma_excess.astype(_NP.float64) <= max_chroma_excess)
        if bool(relax_cand.any()):
            gen_i = gen_u8.astype(_NP.int16)
            smooth_cnt = _NP.zeros((height, width), dtype=_NP.uint8)
            if width > 1:
                dx_ok = _NP.max(_NP.abs(gen_i[:, 1:, :] - gen_i[:, :-1, :]), axis=2) <= step_thresh_int
                smooth_cnt[:, 1:] += dx_ok.astype(_NP.uint8)
                smooth_cnt[:, :-1] += dx_ok.astype(_NP.uint8)
            if height > 1:
                dy_ok = _NP.max(_NP.abs(gen_i[1:, :, :] - gen_i[:-1, :, :]), axis=2) <= step_thresh_int
                smooth_cnt[1:, :] += dy_ok.astype(_NP.uint8)
                smooth_cnt[:-1, :] += dy_ok.astype(_NP.uint8)
            relax_m = relax_cand & (smooth_cnt >= 2)
        else:
            relax_m = _NP.zeros((height, width), dtype=bool)
        return (
            _NP.where(strict_m, _NP.uint8(1), _NP.uint8(0)).tobytes(),
            _NP.where(relax_m, _NP.uint8(1), _NP.uint8(0)).tobytes(),
            step_thresh_int,
        )

    # Pure-Python stdlib path (exact bit-for-bit parity with NumPy path)
    strict_out = bytearray(n)
    relax_out = bytearray(n)
    relax_list: list[int] = []
    if model.is_uniform:
        er, eg, eb = model.bg_rgb
        chroma_bg = max(er, eg, eb) - min(er, eg, eb)
        near_ch = min(255, int(math.ceil(relax_thresh * 1.25)) + 1)
        sure_ch = max(0, int(math.floor(strict_thresh / 2.45)))
        gen_r = generated_rgb[0::3]
        gen_g = generated_rgb[1::3]
        gen_b = generated_rgb[2::3]

        def _lut(center: int, thresh: int) -> bytes:
            return bytes(255 if abs(v - center) <= thresh else 0 for v in range(256))

        near_i = (
            int.from_bytes(gen_r.translate(_lut(er, near_ch)), "little")
            & int.from_bytes(gen_g.translate(_lut(eg, near_ch)), "little")
            & int.from_bytes(gen_b.translate(_lut(eb, near_ch)), "little")
        )
        sure_i = (
            int.from_bytes(gen_r.translate(_lut(er, sure_ch)), "little")
            & int.from_bytes(gen_g.translate(_lut(eg, sure_ch)), "little")
            & int.from_bytes(gen_b.translate(_lut(eb, sure_ch)), "little")
        )
        strict_out[:] = sure_i.to_bytes(n, "little").translate(_NONZERO_TO_01)
        ambig_i = near_i ^ sure_i
        if ambig_i:
            ambig_b = ambig_i.to_bytes(n, "little")
            pos = ambig_b.find(255, 0)
            while pos != -1:
                rv, gv, bv = gen_r[pos], gen_g[pos], gen_b[pos]
                d = _perceptual_distance(rv, gv, bv, er, eg, eb, chroma_bg)
                if d <= strict_thresh:
                    strict_out[pos] = 1
                elif d <= relax_thresh:
                    c_hi = rv if rv >= gv else gv
                    if bv > c_hi:
                        c_hi = bv
                    c_lo = rv if rv <= gv else gv
                    if bv < c_lo:
                        c_lo = bv
                    if float((c_hi - c_lo) - chroma_bg) <= max_chroma_excess:
                        relax_list.append(pos)
                pos = ambig_b.find(255, pos + 1)
    else:
        for pos in range(n):
            o = pos * 3
            rv, gv, bv = generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2]
            br_v, bg_v, bb_v = bg_field_rgb[o], bg_field_rgb[o + 1], bg_field_rgb[o + 2]
            b_hi = br_v if br_v >= bg_v else bg_v
            if bb_v > b_hi:
                b_hi = bb_v
            b_lo = br_v if br_v <= bg_v else bg_v
            if bb_v < b_lo:
                b_lo = bb_v
            c_bg = b_hi - b_lo
            d = _perceptual_distance(rv, gv, bv, br_v, bg_v, bb_v, c_bg)
            if d <= strict_thresh:
                strict_out[pos] = 1
            elif d <= relax_thresh:
                c_hi = rv if rv >= gv else gv
                if bv > c_hi:
                    c_hi = bv
                c_lo = rv if rv <= gv else gv
                if bv < c_lo:
                    c_lo = bv
                if float((c_hi - c_lo) - c_bg) <= max_chroma_excess:
                    relax_list.append(pos)

    for pos in relax_list:
        y = pos // width
        x = pos - y * width
        o = pos * 3
        rv, gv, bv = generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2]
        smooth_cnt = 0
        if x > 0:
            no = o - 3
            if (
                abs(rv - generated_rgb[no]) <= step_thresh_int
                and abs(gv - generated_rgb[no + 1]) <= step_thresh_int
                and abs(bv - generated_rgb[no + 2]) <= step_thresh_int
            ):
                smooth_cnt += 1
        if x + 1 < width:
            no = o + 3
            if (
                abs(rv - generated_rgb[no]) <= step_thresh_int
                and abs(gv - generated_rgb[no + 1]) <= step_thresh_int
                and abs(bv - generated_rgb[no + 2]) <= step_thresh_int
            ):
                smooth_cnt += 1
        if y > 0:
            no = o - width * 3
            if (
                abs(rv - generated_rgb[no]) <= step_thresh_int
                and abs(gv - generated_rgb[no + 1]) <= step_thresh_int
                and abs(bv - generated_rgb[no + 2]) <= step_thresh_int
            ):
                smooth_cnt += 1
        if y + 1 < height:
            no = o + width * 3
            if (
                abs(rv - generated_rgb[no]) <= step_thresh_int
                and abs(gv - generated_rgb[no + 1]) <= step_thresh_int
                and abs(bv - generated_rgb[no + 2]) <= step_thresh_int
            ):
                smooth_cnt += 1
        if smooth_cnt >= 2:
            relax_out[pos] = 1

    return bytes(strict_out), bytes(relax_out), step_thresh_int


def _compute_field_bg_candidates_01(
    generated_rgb: bytes,
    bg_field_rgb: bytes,
    width: int,
    height: int,
    model: _CropBackdropModel,
) -> bytes:
    """Classify per-pixel background candidates against local `bg_field_rgb` + smoothness guard.

    Combines a strict local-backdrop match with a relaxed gradient-continuity match (requiring
    low chroma excess and locally smooth cardinal neighbors so smooth studio shading/vignettes
    flood cleanly while sharp object boundaries remain intact). Bit-for-bit NumPy/stdlib parity.
    """
    strict_01, relax_01, _ = _compute_field_bg_strict_and_relax_01(
        generated_rgb, bg_field_rgb, width, height, model
    )
    if _NP is not None:
        s_arr = _NP.frombuffer(strict_01, dtype=_NP.uint8)
        r_arr = _NP.frombuffer(relax_01, dtype=_NP.uint8)
        return _NP.where((s_arr | r_arr) > 0, _NP.uint8(1), _NP.uint8(0)).tobytes()
    n = width * height
    out_i = int.from_bytes(strict_01, "little") | int.from_bytes(relax_01, "little")
    return out_i.to_bytes(n, "little")


def _flood_fill_bg_with_relax_continuity_01(
    strict_01: bytes,
    relax_01: bytes,
    generated_rgb: bytes,
    width: int,
    height: int,
    seeds: list[tuple[int, int]],
    step_thresh_int: int,
) -> bytes:
    """Flood-fill outer background from `seeds`, gating relaxed candidates on local edge continuity.

    Pixels in `strict_01` flood unconditionally (4-connected). Pixels in `relax_01` can only be
    entered from an already-reached background neighbor whose RGB channel difference is within
    `step_thresh_int`, preventing flood-fill from jumping across weak/bright specular edges on
    object silhouettes (e.g. bright specular mug rims) while still flooding smooth studio shading.
    """
    n = width * height
    if not seeds or n == 0:
        return b"\x00" * n
    if relax_01.find(1) == -1:
        return _scanline_flood_fill_01(strict_01, width, height, seeds, connectivity=4)

    vis = bytearray(n)
    queue: deque[int] = deque()
    for sy, sx in seeds:
        if 0 <= sy < height and 0 <= sx < width:
            p = sy * width + sx
            if not vis[p] and (strict_01[p] or relax_01[p]):
                vis[p] = 1
                queue.append(p)

    gen_r = generated_rgb[0::3]
    gen_g = generated_rgb[1::3]
    gen_b = generated_rgb[2::3]
    while queue:
        cur = queue.popleft()
        cy = cur // width
        cx = cur - cy * width
        cr, cg, cb = gen_r[cur], gen_g[cur], gen_b[cur]

        if cx > 0:
            nb = cur - 1
            if not vis[nb]:
                if strict_01[nb]:
                    vis[nb] = 1
                    queue.append(nb)
                elif relax_01[nb]:
                    if (
                        abs(gen_r[nb] - cr) <= step_thresh_int
                        and abs(gen_g[nb] - cg) <= step_thresh_int
                        and abs(gen_b[nb] - cb) <= step_thresh_int
                    ):
                        vis[nb] = 1
                        queue.append(nb)
        if cx + 1 < width:
            nb = cur + 1
            if not vis[nb]:
                if strict_01[nb]:
                    vis[nb] = 1
                    queue.append(nb)
                elif relax_01[nb]:
                    if (
                        abs(gen_r[nb] - cr) <= step_thresh_int
                        and abs(gen_g[nb] - cg) <= step_thresh_int
                        and abs(gen_b[nb] - cb) <= step_thresh_int
                    ):
                        vis[nb] = 1
                        queue.append(nb)
        if cy > 0:
            nb = cur - width
            if not vis[nb]:
                if strict_01[nb]:
                    vis[nb] = 1
                    queue.append(nb)
                elif relax_01[nb]:
                    if (
                        abs(gen_r[nb] - cr) <= step_thresh_int
                        and abs(gen_g[nb] - cg) <= step_thresh_int
                        and abs(gen_b[nb] - cb) <= step_thresh_int
                    ):
                        vis[nb] = 1
                        queue.append(nb)
        if cy + 1 < height:
            nb = cur + width
            if not vis[nb]:
                if strict_01[nb]:
                    vis[nb] = 1
                    queue.append(nb)
                elif relax_01[nb]:
                    if (
                        abs(gen_r[nb] - cr) <= step_thresh_int
                        and abs(gen_g[nb] - cg) <= step_thresh_int
                        and abs(gen_b[nb] - cb) <= step_thresh_int
                    ):
                        vis[nb] = 1
                        queue.append(nb)

    return bytes(vis)


def _recover_concave_specular_highlights_01(
    fg_kept_01: bytes,
    strict_01: bytes,
    generated_rgb: bytes,
    bg_field_rgb: bytes,
    seed_alpha: bytes,
    width: int,
    height: int,
    *,
    bg_reached_01: bytes | None = None,
) -> bytes:
    """Restore bright specular object highlights inside `seed_alpha > 0` that sit in concave silhouette pockets.

    Handles both:
    - Non-strict pale specular notches along outer rims (`hits >= 5` of 8 rays), and
    - Pure-white specular reflection bands splitting a painted solid body (`seed_alpha > 0`,
      `lum >= 224`, horizontally bridged by painted-core foreground (`seed_alpha > 0`) on both
      left and right within 45% of `seed_bbox` width, vertically anchored inside `seed_alpha > 0`
      with `hits >= 5`, and flanked by a bright lit face `lum >= 185`) — prevents vertical
      specular canyons on glossy ceramic mugs while never filling background outside narrow
      bottle necks, cork shoulders, or slender crystals near border washes.
    """
    bbox = _bbox_from_mask_bytes(fg_kept_01, width, height)
    if bbox is None:
        return fg_kept_01
    x0, y0, x1, y1 = bbox
    seed_bbox = _bbox_from_mask_bytes(seed_alpha, width, height)
    seed_w = max(1, (seed_bbox[2] - seed_bbox[0]) if seed_bbox is not None else (x1 - x0))
    max_bridge_span = max(12, (seed_w * 45) // 100)
    ray_len = max(12, min(width, height) // 2)
    out_fg = bytearray(fg_kept_01)
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1))

    for y in range(y0, min(height, y1)):
        ro = y * width
        for x in range(x0, min(width, x1)):
            p = ro + x
            if fg_kept_01[p] or seed_alpha[p] == 0:
                continue
            if bg_reached_01 is not None and not bg_reached_01[p]:
                continue
            o3 = p * 3
            rv, gv, bv = generated_rgb[o3], generated_rgb[o3 + 1], generated_rgb[o3 + 2]
            lum_px = (77 * rv + 150 * gv + 29 * bv) >> 8
            if lum_px < 220:
                continue
            br_v, bg_v, bb_v = bg_field_rgb[o3], bg_field_rgb[o3 + 1], bg_field_rgb[o3 + 2]
            lum_bg = (77 * br_v + 150 * bg_v + 29 * bb_v) >> 8
            c_px = max(rv, gv, bv) - min(rv, gv, bv)
            c_bg = max(br_v, bg_v, bb_v) - min(br_v, bg_v, bb_v)
            is_strict_flat = bool(strict_01[p] and lum_px <= lum_bg + 4 and (c_px - c_bg) <= 6)
            if is_strict_flat and lum_px < 224:
                continue

            hits = 0
            hit_l = False
            hit_r = False
            hit_u = False
            hit_d = False
            hit_l_in_seed = False
            hit_r_in_seed = False
            hit_v_in_seed = False
            dist_l = 0
            dist_r = 0
            wall_lum_l = 0
            wall_lum_r = 0
            for d_idx, (dx, dy) in enumerate(dirs):
                cx, cy = x + dx, y + dy
                steps = 0
                while steps < ray_len and 0 <= cx < width and 0 <= cy < height:
                    np_idx = cy * width + cx
                    if fg_kept_01[np_idx]:
                        hits += 1
                        if d_idx == 0:
                            hit_l = True
                            if seed_alpha[np_idx] > 0:
                                hit_l_in_seed = True
                            dist_l = steps + 1
                            no3 = np_idx * 3
                            wall_lum_l = (
                                77 * generated_rgb[no3]
                                + 150 * generated_rgb[no3 + 1]
                                + 29 * generated_rgb[no3 + 2]
                            ) >> 8
                        elif d_idx == 1:
                            hit_r = True
                            if seed_alpha[np_idx] > 0:
                                hit_r_in_seed = True
                            dist_r = steps + 1
                            no3 = np_idx * 3
                            wall_lum_r = (
                                77 * generated_rgb[no3]
                                + 150 * generated_rgb[no3 + 1]
                                + 29 * generated_rgb[no3 + 2]
                            ) >> 8
                        elif d_idx == 2:
                            hit_u = True
                            if seed_alpha[np_idx] > 0:
                                hit_v_in_seed = True
                        elif d_idx == 3:
                            hit_d = True
                            if seed_alpha[np_idx] > 0:
                                hit_v_in_seed = True
                        break
                    cx += dx
                    cy += dy
                    steps += 1
                if (not is_strict_flat) and hits >= 5 and ((hit_l and hit_r) or (hit_u and hit_d)):
                    out_fg[p] = 1
                    break

            if is_strict_flat:
                if (
                    hit_l_in_seed
                    and hit_r_in_seed
                    and hit_v_in_seed
                    and hits >= 5
                    and (dist_l + dist_r) <= max_bridge_span
                    and (wall_lum_l >= 185 or wall_lum_r >= 185)
                ):
                    out_fg[p] = 1

    return bytes(out_fg)


def _peel_outer_chroma_aura_01(
    fg_kept_01: bytes,
    bg_reached_01: bytes,
    generated_rgb: bytes,
    bg_field_rgb: bytes,
    seed_alpha: bytes,
    dominant_rgb: tuple[int, int, int],
    width: int,
    height: int,
    model: _CropBackdropModel,
    *,
    max_depth: int = 56,
) -> bytes:
    """Peel diffuse saturated outer aura/glow and trapped inner backlight beyond crisp silhouettes.

    Targets low-gradient colored studio aura halos (e.g. cyan/blue or pink/magenta outer glow
    from coarse-color guidance) clinging outside crisp object boundaries while strictly protecting:
    - Painted layout core pixels (`seed_alpha > 0` never starts peeling; at most 40% of any
      peeled component and 45% of painted core may enter narrow-neck concave pockets)
    - Bottle stoppers and contrasting ornaments (strict integer hue alignment with object core)
    - Crystal facets and outline-free solid objects (core-relative chroma cap + 3-px inner
      silhouette barrier verification requiring sharp wall contrast along >= 65% of inner
      contact, or >= 58% with very smooth interior and strong wall step >= 54)
    - Protruding same-hue knobs/spires and thin decorative rims (clinging perimeter ratio >= 28%
      and minimum depth >= 3 for saturated aura components + pinched-filament guard)

    Strict 0-LSB NumPy/stdlib parity via 100% integer candidate classification.
    """
    n = width * height
    if n == 0:
        return fg_kept_01

    if _NP is not None:
        fg_arr = _NP.frombuffer(fg_kept_01, dtype=_NP.uint8) > 0
        if not bool(fg_arr.any()):
            return fg_kept_01
        seed_arr = _NP.frombuffer(seed_alpha, dtype=_NP.uint8) > 0
        fg_seed = fg_arr & seed_arr
        seed_fg_total = int(_NP.count_nonzero(fg_seed))
        if seed_fg_total == 0:
            return fg_kept_01

        gen_u8 = _NP.frombuffer(generated_rgb, dtype=_NP.uint8).reshape(n, 3)
        bg_u8 = _NP.frombuffer(bg_field_rgb, dtype=_NP.uint8).reshape(n, 3)
        gen_i = gen_u8.astype(_NP.int32)
        bg_i = bg_u8.astype(_NP.int32)
        lum_px = (77 * gen_i[:, 0] + 150 * gen_i[:, 1] + 29 * gen_i[:, 2]) >> 8
        lum_bg = (77 * bg_i[:, 0] + 150 * bg_i[:, 1] + 29 * bg_i[:, 2]) >> 8
        c_hi = _NP.maximum(_NP.maximum(gen_u8[:, 0], gen_u8[:, 1]), gen_u8[:, 2]).astype(_NP.int32)
        c_lo = _NP.minimum(_NP.minimum(gen_u8[:, 0], gen_u8[:, 1]), gen_u8[:, 2]).astype(_NP.int32)
        b_hi = _NP.maximum(_NP.maximum(bg_u8[:, 0], bg_u8[:, 1]), bg_u8[:, 2]).astype(_NP.int32)
        b_lo = _NP.minimum(_NP.minimum(bg_u8[:, 0], bg_u8[:, 1]), bg_u8[:, 2]).astype(_NP.int32)
        chroma_px = c_hi - c_lo
        chroma_bg = b_hi - b_lo

        chroma_hist = _NP.bincount(chroma_px[fg_seed], minlength=256)
        target_p50 = (seed_fg_total * 50) // 100
        target_p75 = (seed_fg_total * 75) // 100
        acc = 0
        p50_c = -1
        p75_c = 0
        for c_bin in range(256):
            acc += int(chroma_hist[c_bin])
            if p50_c < 0 and acc >= target_p50 and acc > 0:
                p50_c = c_bin
            if acc >= target_p75 and acc > 0:
                p75_c = c_bin
                break
        if p50_c < 0:
            p50_c = 0

        core_m = fg_seed & (chroma_px >= p50_c)
        sc_cnt = int(_NP.count_nonzero(core_m))
        if sc_cnt == 0:
            return fg_kept_01
        sr = int(gen_i[core_m, 0].astype(_NP.int64).sum())
        sg = int(gen_i[core_m, 1].astype(_NP.int64).sum())
        sb = int(gen_i[core_m, 2].astype(_NP.int64).sum())
        sl = int(lum_px[core_m].astype(_NP.int64).sum())
        core_r = (sr + (sc_cnt >> 1)) // sc_cnt
        core_g = (sg + (sc_cnt >> 1)) // sc_cnt
        core_b = (sb + (sc_cnt >> 1)) // sc_cnt
        core_lum = (sl + (sc_cnt >> 1)) // sc_cnt
        core_chroma = p75_c

        cs = core_r + core_g + core_b
        vcx = 3 * core_r - cs
        vcy = 3 * core_g - cs
        vcz = 3 * core_b - cs
        vc_n2 = vcx * vcx + vcy * vcy + vcz * vcz

        ds = dominant_rgb[0] + dominant_rgb[1] + dominant_rgb[2]
        vdx = 3 * dominant_rgb[0] - ds
        vdy = 3 * dominant_rgb[1] - ds
        vdz = 3 * dominant_rgb[2] - ds
        vd_n2 = vdx * vdx + vdy * vdy + vdz * vdz

        # Local smoothness among 4-connected foreground neighbors (step <= 18); outer 1-px AA pixels
        # directly adjacent to `bg_reached_01` may bridge up to `step_lim = 64` into smooth aura.
        fg_2d = fg_arr.reshape(height, width)
        bg_outer_2d = (_NP.frombuffer(bg_reached_01, dtype=_NP.uint8) > 0).reshape(height, width) & (~fg_2d)
        gen_2d = gen_u8.reshape(height, width, 3).astype(_NP.int16)
        fg_nbs = _NP.zeros((height, width), dtype=_NP.uint8)
        smooth_nbs = _NP.zeros((height, width), dtype=_NP.uint8)
        adj_bg_2d = _NP.zeros((height, width), dtype=_NP.bool_)
        if width > 1:
            dx_fg = fg_2d[:, 1:] & fg_2d[:, :-1]
            dx_sm = dx_fg & (_NP.max(_NP.abs(gen_2d[:, 1:, :] - gen_2d[:, :-1, :]), axis=2) <= 18)
            dx_fg_u8 = dx_fg.astype(_NP.uint8)
            dx_sm_u8 = dx_sm.astype(_NP.uint8)
            fg_nbs[:, 1:] += dx_fg_u8
            fg_nbs[:, :-1] += dx_fg_u8
            smooth_nbs[:, 1:] += dx_sm_u8
            smooth_nbs[:, :-1] += dx_sm_u8
            adj_bg_2d[:, 1:] |= bg_outer_2d[:, :-1]
            adj_bg_2d[:, :-1] |= bg_outer_2d[:, 1:]
        if height > 1:
            dy_fg = fg_2d[1:, :] & fg_2d[:-1, :]
            dy_sm = dy_fg & (_NP.max(_NP.abs(gen_2d[1:, :, :] - gen_2d[:-1, :, :]), axis=2) <= 18)
            dy_fg_u8 = dy_fg.astype(_NP.uint8)
            dy_sm_u8 = dy_sm.astype(_NP.uint8)
            fg_nbs[1:, :] += dy_fg_u8
            fg_nbs[:-1, :] += dy_fg_u8
            smooth_nbs[1:, :] += dy_sm_u8
            smooth_nbs[:-1, :] += dy_sm_u8
            adj_bg_2d[1:, :] |= bg_outer_2d[:-1, :]
            adj_bg_2d[:-1, :] |= bg_outer_2d[1:, :]
        smooth_ok = (fg_nbs.reshape(n) == 0) | (smooth_nbs.reshape(n) > 0) | adj_bg_2d.reshape(n)

        lum_floor_sat = max(108, min(168, core_lum - 24))
        sat_chroma_cap = (
            min(142, (core_chroma * 86) // 100, core_chroma - 12) if core_chroma >= 55 else 0
        )
        in_seed_chroma_cap = min(88, (core_chroma * 58) // 100) if core_chroma >= 40 else 32
        pale_cap = _NP.maximum(_NP.int32(56), chroma_bg + _NP.int32(52))

        gen_i64 = gen_u8.astype(_NP.int64)
        ps = gen_i64[:, 0] + gen_i64[:, 1] + gen_i64[:, 2]
        vpx = 3 * gen_i64[:, 0] - ps
        vpy = 3 * gen_i64[:, 1] - ps
        vpz = 3 * gen_i64[:, 2] - ps
        vp_n2 = vpx * vpx + vpy * vpy + vpz * vpz
        dot_c = vpx * vcx + vpy * vcy + vpz * vcz
        dot_d = vpx * vdx + vpy * vdy + vpz * vdz

        # On light studio backdrops (`lum_bg >= 140`), allow glowing inner backlight up to 255
        # so shaded backdrops (`lum_bg ~ 185..225`) never clip the bright inner halo layer.
        base_ok = fg_arr & smooth_ok & (lum_bg >= 140)
        in_seed_floor = _NP.maximum(_NP.int32(core_lum + 16), lum_bg - _NP.int32(56))
        in_seed_m = base_ok & seed_arr & (lum_px >= in_seed_floor) & (chroma_px <= in_seed_chroma_cap)

        out_base = base_ok & (~seed_arr)
        pale_floor = _NP.maximum(_NP.int32(168), lum_bg - _NP.int32(76))
        aligned_c = (vp_n2 > 0) & (vc_n2 > 0) & (dot_c > 0) & (100 * dot_c * dot_c >= 42 * vp_n2 * vc_n2)
        aligned_d = (vp_n2 > 0) & (vd_n2 > 0) & (dot_d > 0) & (100 * dot_d * dot_d >= 42 * vp_n2 * vd_n2)
        pale_hue_ok = (chroma_px < 30) | ((vc_n2 == 0) & (vd_n2 == 0)) | aligned_c | aligned_d
        out_pale_m = out_base & (chroma_px <= pale_cap) & (lum_px >= pale_floor) & pale_hue_ok

        sat_floor = _NP.maximum(_NP.int32(lum_floor_sat), lum_bg - _NP.int32(138))
        out_sat_m = (
            out_base
            & (~out_pale_m)
            & (sat_chroma_cap > pale_cap)
            & (chroma_px <= sat_chroma_cap)
            & (lum_px >= sat_floor)
            & (aligned_c | aligned_d)
        )
        cand_m = in_seed_m | out_pale_m | out_sat_m
        if not bool(cand_m.any()):
            return fg_kept_01
        sat_m = out_sat_m | (in_seed_m & (chroma_px > pale_cap))
        aura_cand_01 = _NP.where(cand_m, _NP.uint8(1), _NP.uint8(0)).tobytes()
        sat_flag_01 = _NP.where(sat_m, _NP.uint8(1), _NP.uint8(0)).tobytes()
    else:
        gen_r_0 = generated_rgb[0::3]
        gen_g_0 = generated_rgb[1::3]
        gen_b_0 = generated_rgb[2::3]
        chroma_hist_l = [0] * 256
        seed_fg_total = 0
        p = fg_kept_01.find(1, 0)
        while p != -1:
            if seed_alpha[p] > 0:
                rv, gv, bv = gen_r_0[p], gen_g_0[p], gen_b_0[p]
                c_hi_v = rv if rv >= gv else gv
                if bv > c_hi_v:
                    c_hi_v = bv
                c_lo_v = rv if rv <= gv else gv
                if bv < c_lo_v:
                    c_lo_v = bv
                chroma_hist_l[c_hi_v - c_lo_v] += 1
                seed_fg_total += 1
            p = fg_kept_01.find(1, p + 1)
        if seed_fg_total == 0:
            return fg_kept_01

        target_p50 = (seed_fg_total * 50) // 100
        target_p75 = (seed_fg_total * 75) // 100
        acc = 0
        p50_c = -1
        p75_c = 0
        for c_bin in range(256):
            acc += chroma_hist_l[c_bin]
            if p50_c < 0 and acc >= target_p50 and acc > 0:
                p50_c = c_bin
            if acc >= target_p75 and acc > 0:
                p75_c = c_bin
                break
        if p50_c < 0:
            p50_c = 0

        sr = sg = sb = sl = sc_cnt = 0
        p = fg_kept_01.find(1, 0)
        while p != -1:
            if seed_alpha[p] > 0:
                rv, gv, bv = gen_r_0[p], gen_g_0[p], gen_b_0[p]
                c_hi_v = rv if rv >= gv else gv
                if bv > c_hi_v:
                    c_hi_v = bv
                c_lo_v = rv if rv <= gv else gv
                if bv < c_lo_v:
                    c_lo_v = bv
                if (c_hi_v - c_lo_v) >= p50_c:
                    sr += rv
                    sg += gv
                    sb += bv
                    sl += (77 * rv + 150 * gv + 29 * bv) >> 8
                    sc_cnt += 1
            p = fg_kept_01.find(1, p + 1)
        if sc_cnt == 0:
            return fg_kept_01

        core_r = (sr + (sc_cnt >> 1)) // sc_cnt
        core_g = (sg + (sc_cnt >> 1)) // sc_cnt
        core_b = (sb + (sc_cnt >> 1)) // sc_cnt
        core_lum = (sl + (sc_cnt >> 1)) // sc_cnt
        core_chroma = p75_c

        cs = core_r + core_g + core_b
        vcx = 3 * core_r - cs
        vcy = 3 * core_g - cs
        vcz = 3 * core_b - cs
        vc_n2 = vcx * vcx + vcy * vcy + vcz * vcz

        ds = dominant_rgb[0] + dominant_rgb[1] + dominant_rgb[2]
        vdx = 3 * dominant_rgb[0] - ds
        vdy = 3 * dominant_rgb[1] - ds
        vdz = 3 * dominant_rgb[2] - ds
        vd_n2 = vdx * vdx + vdy * vdy + vdz * vdz

        lum_floor_sat = max(108, min(168, core_lum - 24))
        sat_chroma_cap = (
            min(142, (core_chroma * 86) // 100, core_chroma - 12) if core_chroma >= 55 else 0
        )
        in_seed_chroma_cap = min(88, (core_chroma * 58) // 100) if core_chroma >= 40 else 32

        cand_buf = bytearray(n)
        sat_buf = bytearray(n)
        any_cand = False
        p = fg_kept_01.find(1, 0)
        while p != -1:
            o = p * 3
            rv, gv, bv = gen_r_0[p], gen_g_0[p], gen_b_0[p]
            br_v, bg_v, bb_v = bg_field_rgb[o], bg_field_rgb[o + 1], bg_field_rgb[o + 2]
            lum_bg = (77 * br_v + 150 * bg_v + 29 * bb_v) >> 8
            if lum_bg >= 140:
                lum_px = (77 * rv + 150 * gv + 29 * bv) >> 8
                y = p // width
                x = p - y * width
                fg_nbs = 0
                smooth_nbs = 0
                adj_outer_bg = False
                if x > 0:
                    nb_i = p - 1
                    if fg_kept_01[nb_i]:
                        fg_nbs += 1
                        if (
                            abs(rv - gen_r_0[nb_i]) <= 18
                            and abs(gv - gen_g_0[nb_i]) <= 18
                            and abs(bv - gen_b_0[nb_i]) <= 18
                        ):
                            smooth_nbs += 1
                    elif bg_reached_01[nb_i]:
                        adj_outer_bg = True
                if x + 1 < width:
                    nb_i = p + 1
                    if fg_kept_01[nb_i]:
                        fg_nbs += 1
                        if (
                            abs(rv - gen_r_0[nb_i]) <= 18
                            and abs(gv - gen_g_0[nb_i]) <= 18
                            and abs(bv - gen_b_0[nb_i]) <= 18
                        ):
                            smooth_nbs += 1
                    elif bg_reached_01[nb_i]:
                        adj_outer_bg = True
                if y > 0:
                    nb_i = p - width
                    if fg_kept_01[nb_i]:
                        fg_nbs += 1
                        if (
                            abs(rv - gen_r_0[nb_i]) <= 18
                            and abs(gv - gen_g_0[nb_i]) <= 18
                            and abs(bv - gen_b_0[nb_i]) <= 18
                        ):
                            smooth_nbs += 1
                    elif bg_reached_01[nb_i]:
                        adj_outer_bg = True
                if y + 1 < height:
                    nb_i = p + width
                    if fg_kept_01[nb_i]:
                        fg_nbs += 1
                        if (
                            abs(rv - gen_r_0[nb_i]) <= 18
                            and abs(gv - gen_g_0[nb_i]) <= 18
                            and abs(bv - gen_b_0[nb_i]) <= 18
                        ):
                            smooth_nbs += 1
                    elif bg_reached_01[nb_i]:
                        adj_outer_bg = True
                if fg_nbs == 0 or smooth_nbs > 0 or adj_outer_bg:
                    c_hi_v = rv if rv >= gv else gv
                    if bv > c_hi_v:
                        c_hi_v = bv
                    c_lo_v = rv if rv <= gv else gv
                    if bv < c_lo_v:
                        c_lo_v = bv
                    chroma_px = c_hi_v - c_lo_v
                    b_hi_v = br_v if br_v >= bg_v else bg_v
                    if bb_v > b_hi_v:
                        b_hi_v = bb_v
                    b_lo_v = br_v if br_v <= bg_v else bg_v
                    if bb_v < b_lo_v:
                        b_lo_v = bb_v
                    chroma_bg = b_hi_v - b_lo_v
                    pale_cap = 56 if (chroma_bg + 52) < 56 else (chroma_bg + 52)

                    if seed_alpha[p] > 0:
                        in_floor = (
                            (core_lum + 16)
                            if (core_lum + 16) >= (lum_bg - 56)
                            else (lum_bg - 56)
                        )
                        if lum_px >= in_floor and chroma_px <= in_seed_chroma_cap:
                            cand_buf[p] = 1
                            any_cand = True
                            if chroma_px > pale_cap:
                                sat_buf[p] = 1
                    else:
                        pale_floor = 168 if (lum_bg - 76) < 168 else (lum_bg - 76)
                        matched_pale = False
                        if chroma_px <= pale_cap and lum_px >= pale_floor:
                            pale_ok = True
                            if chroma_px >= 30 and (vc_n2 > 0 or vd_n2 > 0):
                                ps = rv + gv + bv
                                vpx = 3 * rv - ps
                                vpy = 3 * gv - ps
                                vpz = 3 * bv - ps
                                vp_n2 = vpx * vpx + vpy * vpy + vpz * vpz
                                pale_ok = False
                                if vp_n2 > 0 and vc_n2 > 0:
                                    dot_c = vpx * vcx + vpy * vcy + vpz * vcz
                                    if dot_c > 0 and 100 * dot_c * dot_c >= 42 * vp_n2 * vc_n2:
                                        pale_ok = True
                                if (not pale_ok) and vp_n2 > 0 and vd_n2 > 0:
                                    dot_d = vpx * vdx + vpy * vdy + vpz * vdz
                                    if dot_d > 0 and 100 * dot_d * dot_d >= 42 * vp_n2 * vd_n2:
                                        pale_ok = True
                            if pale_ok:
                                cand_buf[p] = 1
                                any_cand = True
                                matched_pale = True
                        if (
                            (not matched_pale)
                            and sat_chroma_cap > pale_cap
                            and chroma_px <= sat_chroma_cap
                        ):
                            sat_floor = (
                                lum_floor_sat
                                if lum_floor_sat >= (lum_bg - 138)
                                else (lum_bg - 138)
                            )
                            if lum_px >= sat_floor:
                                ps = rv + gv + bv
                                vpx = 3 * rv - ps
                                vpy = 3 * gv - ps
                                vpz = 3 * bv - ps
                                vp_n2 = vpx * vpx + vpy * vpy + vpz * vpz
                                aligned = False
                                if vp_n2 > 0 and vc_n2 > 0:
                                    dot_c = vpx * vcx + vpy * vcy + vpz * vcz
                                    if dot_c > 0 and 100 * dot_c * dot_c >= 42 * vp_n2 * vc_n2:
                                        aligned = True
                                if (not aligned) and vp_n2 > 0 and vd_n2 > 0:
                                    dot_d = vpx * vdx + vpy * vdy + vpz * vdz
                                    if dot_d > 0 and 100 * dot_d * dot_d >= 42 * vp_n2 * vd_n2:
                                        aligned = True
                                if aligned:
                                    cand_buf[p] = 1
                                    sat_buf[p] = 1
                                    any_cand = True
            p = fg_kept_01.find(1, p + 1)
        if not any_cand:
            return fg_kept_01
        aura_cand_01 = bytes(cand_buf)
        sat_flag_01 = bytes(sat_buf)

    # Multi-source BFS strictly seeded at `seed_alpha == 0` pixels adjacent to outer `bg_reached_01`
    depth = bytearray(n)
    queue: deque[int] = deque()
    deep_seeds: deque[int] = deque()
    gen_r = generated_rgb[0::3]
    gen_g = generated_rgb[1::3]
    gen_b = generated_rgb[2::3]

    p = aura_cand_01.find(1, 0)
    while p != -1:
        if seed_alpha[p] == 0:
            y = p // width
            x = p - y * width
            if (
                (x > 0 and bg_reached_01[p - 1] and (not fg_kept_01[p - 1]))
                or (x + 1 < width and bg_reached_01[p + 1] and (not fg_kept_01[p + 1]))
                or (y > 0 and bg_reached_01[p - width] and (not fg_kept_01[p - width]))
                or (y + 1 < height and bg_reached_01[p + width] and (not fg_kept_01[p + width]))
            ):
                depth[p] = 1
                queue.append(p)
        p = aura_cand_01.find(1, p + 1)

    if not queue:
        return fg_kept_01

    while queue:
        cur = queue.popleft()
        d_cur = depth[cur]
        if d_cur > max_depth:
            continue
        cy = cur // width
        cx = cur - cy * width
        cr, cg, cb = gen_r[cur], gen_g[cur], gen_b[cur]
        nd = d_cur + 1
        step_lim = 64 if d_cur == 1 else 32
        for nb in (
            cur - 1 if cx > 0 else -1,
            cur + 1 if cx + 1 < width else -1,
            cur - width if cy > 0 else -1,
            cur + width if cy + 1 < height else -1,
        ):
            if nb >= 0 and aura_cand_01[nb] and depth[nb] == 0:
                ny = nb // width
                nx = nb - ny * width
                h_pinched = (
                    nx > 0
                    and nx + 1 < width
                    and fg_kept_01[nb - 1]
                    and (not aura_cand_01[nb - 1])
                    and fg_kept_01[nb + 1]
                    and (not aura_cand_01[nb + 1])
                )
                v_pinched = (
                    ny > 0
                    and ny + 1 < height
                    and fg_kept_01[nb - width]
                    and (not aura_cand_01[nb - width])
                    and fg_kept_01[nb + width]
                    and (not aura_cand_01[nb + width])
                )
                if h_pinched or v_pinched:
                    continue
                if (
                    abs(gen_r[nb] - cr) <= step_lim
                    and abs(gen_g[nb] - cg) <= step_lim
                    and abs(gen_b[nb] - cb) <= step_lim
                ):
                    depth[nb] = nd
                    if nd > max_depth:
                        deep_seeds.append(nb)
                    else:
                        queue.append(nb)

    protected_deep = bytearray(n)
    for ds_p in deep_seeds:
        protected_deep[ds_p] = 1
    while deep_seeds:
        cur = deep_seeds.popleft()
        cy = cur // width
        cx = cur - cy * width
        for nb in (
            cur - 1 if cx > 0 else -1,
            cur + 1 if cx + 1 < width else -1,
            cur - width if cy > 0 else -1,
            cur + width if cy + 1 < height else -1,
        ):
            if nb >= 0 and depth[nb] > 0 and not protected_deep[nb]:
                protected_deep[nb] = 1
                deep_seeds.append(nb)

    elig = bytearray(n)
    any_elig = False
    for idx_p in range(n):
        if 1 <= depth[idx_p] <= max_depth and not protected_deep[idx_p]:
            elig[idx_p] = 1
            any_elig = True
    if not any_elig:
        return fg_kept_01

    # Per-component silhouette-barrier, clinging-geometry, and painted-core protection checks
    vis = bytearray(n)
    out_fg = bytearray(fg_kept_01)
    elig_b = bytes(elig)
    pos = elig_b.find(1, 0)
    while pos != -1:
        if not vis[pos]:
            comp: list[int] = []
            stack = [pos]
            vis[pos] = 1
            in_seed_cnt = 0
            has_sat = False
            comp_max_depth = 0
            while stack:
                c = stack.pop()
                comp.append(c)
                if seed_alpha[c] > 0:
                    in_seed_cnt += 1
                if sat_flag_01[c]:
                    has_sat = True
                if depth[c] > comp_max_depth:
                    comp_max_depth = depth[c]
                cy = c // width
                cx = c - cy * width
                for nb in (
                    c - 1 if cx > 0 else -1,
                    c + 1 if cx + 1 < width else -1,
                    c - width if cy > 0 else -1,
                    c + width if cy + 1 < height else -1,
                ):
                    if nb >= 0 and elig_b[nb] and not vis[nb]:
                        vis[nb] = 1
                        stack.append(nb)

            comp_len = len(comp)
            if (
                comp_len >= 12
                and in_seed_cnt * 100 <= seed_fg_total * 45
                and in_seed_cnt * 100 <= comp_len * 40
            ):
                int_step_sum = 0
                int_edges = 0
                bar_hits = 0
                bar_tot = 0
                bg_tot = 0
                wall_step_sum = 0
                for idx_p in comp:
                    py = idx_p // width
                    px = idx_p - py * width
                    pr, pg, pb = gen_r[idx_p], gen_g[idx_p], gen_b[idx_p]
                    pl = (77 * pr + 150 * pg + 29 * pb) >> 8
                    pc_hi = pr if pr >= pg else pg
                    if pb > pc_hi:
                        pc_hi = pb
                    pc_lo = pr if pr <= pg else pg
                    if pb < pc_lo:
                        pc_lo = pb
                    pc = pc_hi - pc_lo
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nx, ny = px + dx, py + dy
                        if 0 <= nx < width and 0 <= ny < height:
                            nb = ny * width + nx
                            if elig_b[nb]:
                                if nb > idx_p:
                                    dr = abs(pr - gen_r[nb])
                                    dg = abs(pg - gen_g[nb])
                                    db = abs(pb - gen_b[nb])
                                    md = dr if dr >= dg else dg
                                    if db > md:
                                        md = db
                                    int_step_sum += md
                                    int_edges += 1
                            elif fg_kept_01[nb]:
                                bar_tot += 1
                                dr = abs(pr - gen_r[nb])
                                dg = abs(pg - gen_g[nb])
                                db = abs(pb - gen_b[nb])
                                best_s = dr if dr >= dg else dg
                                if db > best_s:
                                    best_s = db
                                qr, qg, qb = gen_r[nb], gen_g[nb], gen_b[nb]
                                for step_k in (2, 3):
                                    nxk, nyk = px + dx * step_k, py + dy * step_k
                                    if 0 <= nxk < width and 0 <= nyk < height:
                                        nbk = nyk * width + nxk
                                        if fg_kept_01[nbk] and not elig_b[nbk]:
                                            drk = abs(pr - gen_r[nbk])
                                            dgk = abs(pg - gen_g[nbk])
                                            dbk = abs(pb - gen_b[nbk])
                                            sk = drk if drk >= dgk else dgk
                                            if dbk > sk:
                                                sk = dbk
                                            if sk > best_s:
                                                best_s = sk
                                                qr, qg, qb = gen_r[nbk], gen_g[nbk], gen_b[nbk]
                                    else:
                                        break
                                ql = (77 * qr + 150 * qg + 29 * qb) >> 8
                                qc_hi = qr if qr >= qg else qg
                                if qb > qc_hi:
                                    qc_hi = qb
                                qc_lo = qr if qr <= qg else qg
                                if qb < qc_lo:
                                    qc_lo = qb
                                qc = qc_hi - qc_lo
                                wall_step_sum += best_s
                                if best_s >= 30 or ql <= pl - 24 or qc >= pc + 28:
                                    bar_hits += 1
                            else:
                                bg_tot += 1
                        else:
                            bg_tot += 1

                mean_int = (int_step_sum / float(int_edges)) if int_edges > 0 else 0.0
                bar_ratio = (bar_hits / float(bar_tot)) if bar_tot > 0 else 0.0
                mean_ws = (wall_step_sum / float(bar_tot)) if bar_tot > 0 else 0.0
                perim_tot = bar_tot + bg_tot
                cling_ok = (bar_tot == 0) or (perim_tot > 0 and bar_tot * 100 >= perim_tot * 28)

                if has_sat:
                    min_ws = 42.0 if in_seed_cnt > 0 else 36.0
                    should_peel = (
                        comp_max_depth >= 3
                        and cling_ok
                        and mean_int <= 14.0
                        and bar_tot > 0
                        and (
                            (bar_ratio >= 0.65 and mean_ws >= min_ws)
                            or (bar_ratio >= 0.58 and mean_ws >= 54.0 and mean_int <= 8.0)
                        )
                    )
                else:
                    if in_seed_cnt > 0:
                        should_peel = (
                            comp_len >= 60
                            and cling_ok
                            and mean_int <= 15.0
                            and bar_tot > 0
                            and bar_ratio >= 0.65
                            and mean_ws >= 36.0
                        )
                    else:
                        should_peel = (
                            mean_int <= 16.0
                            and (bar_tot == 0 or (bar_ratio >= 0.55 and mean_ws >= 26.0))
                        )
                if should_peel:
                    for idx_p in comp:
                        out_fg[idx_p] = 0
        pos = elig_b.find(1, pos + 1)

    fg_cnt = fg_kept_01.count(1)
    out_cnt = out_fg.count(1)
    if out_cnt == 0 or (out_cnt * 100 < fg_cnt * 15):
        return fg_kept_01
    return bytes(out_fg)


def _peel_border_backdrop_wash_01(
    fg_kept_01: bytes,
    generated_rgb: bytes,
    bg_field_rgb: bytes,
    seed_alpha: bytes,
    dominant_rgb: tuple[int, int, int],
    width: int,
    height: int,
    *,
    border_pad_margin: int = 8,
    min_border_touch: int = 8,
    min_comp_area: int = 40,
) -> bytes:
    """Peel smooth tinted studio backdrop corner washes flush with padded crop borders.

    Targets residual colored backdrop corners (e.g. cyan/blue studio corner wash in
    `REDREF BLUE` preview where the crop center is bright white while left/right corners
    retain saturated backdrop tint) while strictly protecting:
    - Painted object cores (seeding is strictly `seed_alpha == 0` on padded crop borders;
      only bright pale near-white narrow-neck shoulder pockets <= 20% of the component may
      be traversed inside `seed_alpha > 0`, never saturated painted body pixels)
    - Objects legitimately clamped against a canvas edge (only crop border edges separated
      from `seed_alpha` bbox by at least `border_pad_margin` pixels may seed)
    - Wooden corks, crystal facets, mug bodies, and protruding interior parts (never touch
      >= `min_border_touch` padded crop border pixels AND lack crisp dark inner silhouette wall)

    Strict 0-LSB NumPy/stdlib parity via 100% integer classification.
    """
    n = width * height
    if n == 0 or width < 4 or height < 4:
        return fg_kept_01
    seed_bbox = _bbox_from_mask_bytes(seed_alpha, width, height)
    if seed_bbox is None:
        return fg_kept_01
    sx0, sy0, sx1, sy1 = seed_bbox
    pad_left = sx0 >= border_pad_margin
    pad_right = (width - sx1) >= border_pad_margin
    pad_top = sy0 >= border_pad_margin
    pad_bot = (height - sy1) >= border_pad_margin
    if not (pad_left or pad_right or pad_top or pad_bot):
        return fg_kept_01

    if _NP is not None:
        fg_arr = _NP.frombuffer(fg_kept_01, dtype=_NP.uint8) > 0
        seed_arr = _NP.frombuffer(seed_alpha, dtype=_NP.uint8) > 0
        fg_seed = fg_arr & seed_arr
        seed_fg_total = int(_NP.count_nonzero(fg_seed))
        if seed_fg_total == 0:
            return fg_kept_01

        gen_u8 = _NP.frombuffer(generated_rgb, dtype=_NP.uint8).reshape(n, 3)
        bg_u8 = _NP.frombuffer(bg_field_rgb, dtype=_NP.uint8).reshape(n, 3)
        gen_i = gen_u8.astype(_NP.int32)
        bg_i = bg_u8.astype(_NP.int32)
        lum_px = (77 * gen_i[:, 0] + 150 * gen_i[:, 1] + 29 * gen_i[:, 2]) >> 8
        lum_bg = (77 * bg_i[:, 0] + 150 * bg_i[:, 1] + 29 * bg_i[:, 2]) >> 8
        c_hi = _NP.maximum(_NP.maximum(gen_u8[:, 0], gen_u8[:, 1]), gen_u8[:, 2]).astype(_NP.int32)
        c_lo = _NP.minimum(_NP.minimum(gen_u8[:, 0], gen_u8[:, 1]), gen_u8[:, 2]).astype(_NP.int32)
        chroma_px = c_hi - c_lo

        chroma_hist = _NP.bincount(chroma_px[fg_seed], minlength=256)
        target_p50 = (seed_fg_total * 50) // 100
        target_p75 = (seed_fg_total * 75) // 100
        acc = 0
        p50_c = -1
        p75_c = 0
        for c_bin in range(256):
            acc += int(chroma_hist[c_bin])
            if p50_c < 0 and acc >= target_p50 and acc > 0:
                p50_c = c_bin
            if acc >= target_p75 and acc > 0:
                p75_c = c_bin
                break
        if p50_c < 0:
            p50_c = 0

        core_m = fg_seed & (chroma_px >= p50_c)
        sc_cnt = int(_NP.count_nonzero(core_m))
        if sc_cnt == 0:
            return fg_kept_01
        sr = int(gen_i[core_m, 0].astype(_NP.int64).sum())
        sg = int(gen_i[core_m, 1].astype(_NP.int64).sum())
        sb = int(gen_i[core_m, 2].astype(_NP.int64).sum())
        sl = int(lum_px[core_m].astype(_NP.int64).sum())
        core_r = (sr + (sc_cnt >> 1)) // sc_cnt
        core_g = (sg + (sc_cnt >> 1)) // sc_cnt
        core_b = (sb + (sc_cnt >> 1)) // sc_cnt
        core_lum = (sl + (sc_cnt >> 1)) // sc_cnt
        core_chroma = p75_c

        cs = core_r + core_g + core_b
        vcx = 3 * core_r - cs
        vcy = 3 * core_g - cs
        vcz = 3 * core_b - cs
        vc_n2 = vcx * vcx + vcy * vcy + vcz * vcz

        ds = dominant_rgb[0] + dominant_rgb[1] + dominant_rgb[2]
        vdx = 3 * dominant_rgb[0] - ds
        vdy = 3 * dominant_rgb[1] - ds
        vdz = 3 * dominant_rgb[2] - ds
        vd_n2 = vdx * vdx + vdy * vdy + vdz * vdz

        fg_2d = fg_arr.reshape(height, width)
        gen_2d = gen_u8.reshape(height, width, 3).astype(_NP.int16)
        fg_nbs = _NP.zeros((height, width), dtype=_NP.uint8)
        smooth_nbs = _NP.zeros((height, width), dtype=_NP.uint8)
        if width > 1:
            dx_fg = fg_2d[:, 1:] & fg_2d[:, :-1]
            dx_sm = dx_fg & (_NP.max(_NP.abs(gen_2d[:, 1:, :] - gen_2d[:, :-1, :]), axis=2) <= 18)
            fg_nbs[:, 1:] += dx_fg.astype(_NP.uint8)
            fg_nbs[:, :-1] += dx_fg.astype(_NP.uint8)
            smooth_nbs[:, 1:] += dx_sm.astype(_NP.uint8)
            smooth_nbs[:, :-1] += dx_sm.astype(_NP.uint8)
        if height > 1:
            dy_fg = fg_2d[1:, :] & fg_2d[:-1, :]
            dy_sm = dy_fg & (_NP.max(_NP.abs(gen_2d[1:, :, :] - gen_2d[:-1, :, :]), axis=2) <= 18)
            fg_nbs[1:, :] += dy_fg.astype(_NP.uint8)
            fg_nbs[:-1, :] += dy_fg.astype(_NP.uint8)
            smooth_nbs[1:, :] += dy_sm.astype(_NP.uint8)
            smooth_nbs[:-1, :] += dy_sm.astype(_NP.uint8)
        smooth_ok = (fg_nbs.reshape(n) == 0) | (smooth_nbs.reshape(n) > 0)

        wash_lum_floor = max(92, core_lum - 74)
        wash_chroma_cap = max(60, core_chroma - 4) if core_chroma >= 64 else max(48, core_chroma)
        in_seed_wash_chroma = min(52, (core_chroma * 45) // 100) if core_chroma >= 40 else 24

        gen_i64 = gen_u8.astype(_NP.int64)
        ps = gen_i64[:, 0] + gen_i64[:, 1] + gen_i64[:, 2]
        vpx = 3 * gen_i64[:, 0] - ps
        vpy = 3 * gen_i64[:, 1] - ps
        vpz = 3 * gen_i64[:, 2] - ps
        vp_n2 = vpx * vpx + vpy * vpy + vpz * vpz
        dot_c = vpx * vcx + vpy * vcy + vpz * vcz
        dot_d = vpx * vdx + vpy * vdy + vpz * vdz
        aligned_c = (vp_n2 > 0) & (vc_n2 > 0) & (dot_c > 0) & (100 * dot_c * dot_c >= 42 * vp_n2 * vc_n2)
        aligned_d = (vp_n2 > 0) & (vd_n2 > 0) & (dot_d > 0) & (100 * dot_d * dot_d >= 42 * vp_n2 * vd_n2)
        hue_ok = (chroma_px < 30) | ((vc_n2 == 0) & (vd_n2 == 0)) | aligned_c | aligned_d

        core_l1 = (
            _NP.abs(gen_i[:, 0] - _NP.int32(core_r))
            + _NP.abs(gen_i[:, 1] - _NP.int32(core_g))
            + _NP.abs(gen_i[:, 2] - _NP.int32(core_b))
        )
        out_wash_m = (
            fg_arr
            & (~seed_arr)
            & smooth_ok
            & (lum_bg >= 140)
            & (lum_px >= wash_lum_floor)
            & (chroma_px <= wash_chroma_cap)
            & (core_l1 > 36)
            & hue_ok
        )
        in_seed_floor = _NP.maximum(_NP.int32(core_lum + 26), lum_bg - _NP.int32(42))
        in_seed_wash_m = (
            fg_arr
            & seed_arr
            & smooth_ok
            & (lum_bg >= 140)
            & (lum_px >= in_seed_floor)
            & (chroma_px <= in_seed_wash_chroma)
        )
        wash_m = out_wash_m | in_seed_wash_m
        if not bool(wash_m.any()):
            return fg_kept_01
        wash_cand_01 = _NP.where(wash_m, _NP.uint8(1), _NP.uint8(0)).tobytes()
    else:
        gen_r_0 = generated_rgb[0::3]
        gen_g_0 = generated_rgb[1::3]
        gen_b_0 = generated_rgb[2::3]
        chroma_hist_l = [0] * 256
        seed_fg_total = 0
        p = fg_kept_01.find(1, 0)
        while p != -1:
            if seed_alpha[p] > 0:
                rv, gv, bv = gen_r_0[p], gen_g_0[p], gen_b_0[p]
                c_hi_v = rv if rv >= gv else gv
                if bv > c_hi_v:
                    c_hi_v = bv
                c_lo_v = rv if rv <= gv else gv
                if bv < c_lo_v:
                    c_lo_v = bv
                chroma_hist_l[c_hi_v - c_lo_v] += 1
                seed_fg_total += 1
            p = fg_kept_01.find(1, p + 1)
        if seed_fg_total == 0:
            return fg_kept_01

        target_p50 = (seed_fg_total * 50) // 100
        target_p75 = (seed_fg_total * 75) // 100
        acc = 0
        p50_c = -1
        p75_c = 0
        for c_bin in range(256):
            acc += chroma_hist_l[c_bin]
            if p50_c < 0 and acc >= target_p50 and acc > 0:
                p50_c = c_bin
            if acc >= target_p75 and acc > 0:
                p75_c = c_bin
                break
        if p50_c < 0:
            p50_c = 0

        sr = sg = sb = sl = sc_cnt = 0
        p = fg_kept_01.find(1, 0)
        while p != -1:
            if seed_alpha[p] > 0:
                rv, gv, bv = gen_r_0[p], gen_g_0[p], gen_b_0[p]
                c_hi_v = rv if rv >= gv else gv
                if bv > c_hi_v:
                    c_hi_v = bv
                c_lo_v = rv if rv <= gv else gv
                if bv < c_lo_v:
                    c_lo_v = bv
                if (c_hi_v - c_lo_v) >= p50_c:
                    sr += rv
                    sg += gv
                    sb += bv
                    sl += (77 * rv + 150 * gv + 29 * bv) >> 8
                    sc_cnt += 1
            p = fg_kept_01.find(1, p + 1)
        if sc_cnt == 0:
            return fg_kept_01

        core_r = (sr + (sc_cnt >> 1)) // sc_cnt
        core_g = (sg + (sc_cnt >> 1)) // sc_cnt
        core_b = (sb + (sc_cnt >> 1)) // sc_cnt
        core_lum = (sl + (sc_cnt >> 1)) // sc_cnt
        core_chroma = p75_c

        cs = core_r + core_g + core_b
        vcx = 3 * core_r - cs
        vcy = 3 * core_g - cs
        vcz = 3 * core_b - cs
        vc_n2 = vcx * vcx + vcy * vcy + vcz * vcz

        ds = dominant_rgb[0] + dominant_rgb[1] + dominant_rgb[2]
        vdx = 3 * dominant_rgb[0] - ds
        vdy = 3 * dominant_rgb[1] - ds
        vdz = 3 * dominant_rgb[2] - ds
        vd_n2 = vdx * vdx + vdy * vdy + vdz * vdz

        wash_lum_floor = max(92, core_lum - 74)
        wash_chroma_cap = max(60, core_chroma - 4) if core_chroma >= 64 else max(48, core_chroma)
        in_seed_wash_chroma = min(52, (core_chroma * 45) // 100) if core_chroma >= 40 else 24

        cand_buf = bytearray(n)
        any_cand = False
        p = fg_kept_01.find(1, 0)
        while p != -1:
            o = p * 3
            br_v, bg_v, bb_v = bg_field_rgb[o], bg_field_rgb[o + 1], bg_field_rgb[o + 2]
            lum_bg = (77 * br_v + 150 * bg_v + 29 * bb_v) >> 8
            if lum_bg >= 140:
                rv, gv, bv = gen_r_0[p], gen_g_0[p], gen_b_0[p]
                lum_px = (77 * rv + 150 * gv + 29 * bv) >> 8
                c_hi_v = rv if rv >= gv else gv
                if bv > c_hi_v:
                    c_hi_v = bv
                c_lo_v = rv if rv <= gv else gv
                if bv < c_lo_v:
                    c_lo_v = bv
                chroma_px = c_hi_v - c_lo_v
                is_in_seed = seed_alpha[p] > 0
                if is_in_seed:
                    in_floor = (
                        (core_lum + 26)
                        if (core_lum + 26) >= (lum_bg - 42)
                        else (lum_bg - 42)
                    )
                    pre_ok = lum_px >= in_floor and chroma_px <= in_seed_wash_chroma
                else:
                    core_l1_v = abs(rv - core_r) + abs(gv - core_g) + abs(bv - core_b)
                    pre_ok = lum_px >= wash_lum_floor and chroma_px <= wash_chroma_cap and core_l1_v > 36
                if pre_ok:
                    y = p // width
                    x = p - y * width
                    fg_nbs = 0
                    smooth_nbs = 0
                    if x > 0 and fg_kept_01[p - 1]:
                        fg_nbs += 1
                        if (
                            abs(rv - gen_r_0[p - 1]) <= 18
                            and abs(gv - gen_g_0[p - 1]) <= 18
                            and abs(bv - gen_b_0[p - 1]) <= 18
                        ):
                            smooth_nbs += 1
                    if x + 1 < width and fg_kept_01[p + 1]:
                        fg_nbs += 1
                        if (
                            abs(rv - gen_r_0[p + 1]) <= 18
                            and abs(gv - gen_g_0[p + 1]) <= 18
                            and abs(bv - gen_b_0[p + 1]) <= 18
                        ):
                            smooth_nbs += 1
                    if y > 0 and fg_kept_01[p - width]:
                        fg_nbs += 1
                        if (
                            abs(rv - gen_r_0[p - width]) <= 18
                            and abs(gv - gen_g_0[p - width]) <= 18
                            and abs(bv - gen_b_0[p - width]) <= 18
                        ):
                            smooth_nbs += 1
                    if y + 1 < height and fg_kept_01[p + width]:
                        fg_nbs += 1
                        if (
                            abs(rv - gen_r_0[p + width]) <= 18
                            and abs(gv - gen_g_0[p + width]) <= 18
                            and abs(bv - gen_b_0[p + width]) <= 18
                        ):
                            smooth_nbs += 1
                    if fg_nbs == 0 or smooth_nbs > 0:
                        if is_in_seed:
                            cand_buf[p] = 1
                            any_cand = True
                        else:
                            hue_ok = True
                            if chroma_px >= 30 and (vc_n2 > 0 or vd_n2 > 0):
                                ps = rv + gv + bv
                                vpx = 3 * rv - ps
                                vpy = 3 * gv - ps
                                vpz = 3 * bv - ps
                                vp_n2 = vpx * vpx + vpy * vpy + vpz * vpz
                                hue_ok = False
                                if vp_n2 > 0 and vc_n2 > 0:
                                    dot_c = vpx * vcx + vpy * vcy + vpz * vcz
                                    if dot_c > 0 and 100 * dot_c * dot_c >= 42 * vp_n2 * vc_n2:
                                        hue_ok = True
                                if (not hue_ok) and vp_n2 > 0 and vd_n2 > 0:
                                    dot_d = vpx * vdx + vpy * vdy + vpz * vdz
                                    if dot_d > 0 and 100 * dot_d * dot_d >= 42 * vp_n2 * vd_n2:
                                        hue_ok = True
                            if hue_ok:
                                cand_buf[p] = 1
                                any_cand = True
            p = fg_kept_01.find(1, p + 1)
        if not any_cand:
            return fg_kept_01
        wash_cand_01 = bytes(cand_buf)

    # Seed strictly from padded outer crop border edges (`seed_alpha == 0` guaranteed)
    gen_r = generated_rgb[0::3]
    gen_g = generated_rgb[1::3]
    gen_b = generated_rgb[2::3]
    reached = bytearray(n)
    queue: deque[int] = deque()

    def _seed_border(idx_b: int) -> None:
        if seed_alpha[idx_b] == 0 and wash_cand_01[idx_b] and not reached[idx_b]:
            reached[idx_b] = 1
            queue.append(idx_b)

    if pad_top:
        for x in range(width):
            _seed_border(x)
    if pad_bot:
        bo = (height - 1) * width
        for x in range(width):
            _seed_border(bo + x)
    if pad_left:
        for y in range(height):
            _seed_border(y * width)
    if pad_right:
        for y in range(height):
            _seed_border(y * width + (width - 1))

    if not queue:
        return fg_kept_01

    while queue:
        cur = queue.popleft()
        cy = cur // width
        cx = cur - cy * width
        cr, cg, cb = gen_r[cur], gen_g[cur], gen_b[cur]
        for nb in (
            cur - 1 if cx > 0 else -1,
            cur + 1 if cx + 1 < width else -1,
            cur - width if cy > 0 else -1,
            cur + width if cy + 1 < height else -1,
        ):
            if nb >= 0 and wash_cand_01[nb] and not reached[nb]:
                ny = nb // width
                nx = nb - ny * width
                h_pinched = (
                    nx > 0
                    and nx + 1 < width
                    and fg_kept_01[nb - 1]
                    and (not wash_cand_01[nb - 1])
                    and fg_kept_01[nb + 1]
                    and (not wash_cand_01[nb + 1])
                )
                v_pinched = (
                    ny > 0
                    and ny + 1 < height
                    and fg_kept_01[nb - width]
                    and (not wash_cand_01[nb - width])
                    and fg_kept_01[nb + width]
                    and (not wash_cand_01[nb + width])
                )
                if h_pinched or v_pinched:
                    continue
                nr, ng, nb_v = gen_r[nb], gen_g[nb], gen_b[nb]
                if seed_alpha[nb] > 0:
                    step_w = 14
                else:
                    nhi = nr if nr >= ng else ng
                    if nb_v > nhi:
                        nhi = nb_v
                    nlo = nr if nr <= ng else ng
                    if nb_v < nlo:
                        nlo = nb_v
                    step_w = 32 if (nhi - nlo) <= 75 else 22
                if (
                    abs(nr - cr) <= step_w
                    and abs(ng - cg) <= step_w
                    and abs(nb_v - cb) <= step_w
                ):
                    reached[nb] = 1
                    queue.append(nb)

    reached_b = bytes(reached)
    vis = bytearray(n)
    out_fg = bytearray(fg_kept_01)
    pos = reached_b.find(1, 0)
    while pos != -1:
        if not vis[pos]:
            comp: list[int] = []
            stack = [pos]
            vis[pos] = 1
            border_cnt = 0
            in_seed_w = 0
            while stack:
                c = stack.pop()
                comp.append(c)
                if seed_alpha[c] > 0:
                    in_seed_w += 1
                cy = c // width
                cx = c - cy * width
                if (
                    (pad_left and cx == 0)
                    or (pad_right and cx == width - 1)
                    or (pad_top and cy == 0)
                    or (pad_bot and cy == height - 1)
                ):
                    border_cnt += 1
                for nb in (
                    c - 1 if cx > 0 else -1,
                    c + 1 if cx + 1 < width else -1,
                    c - width if cy > 0 else -1,
                    c + width if cy + 1 < height else -1,
                ):
                    if nb >= 0 and reached_b[nb] and not vis[nb]:
                        vis[nb] = 1
                        stack.append(nb)

            comp_len_w = len(comp)
            if (
                comp_len_w >= min_comp_area
                and border_cnt >= min_border_touch
                and in_seed_w * 100 <= comp_len_w * 20
                and in_seed_w * 100 <= seed_fg_total * 30
            ):
                int_step_sum = 0
                int_edges = 0
                bar_hits = 0
                bar_tot = 0
                wall_step_sum = 0
                for idx_p in comp:
                    py = idx_p // width
                    px = idx_p - py * width
                    pr, pg, pb = gen_r[idx_p], gen_g[idx_p], gen_b[idx_p]
                    pl = (77 * pr + 150 * pg + 29 * pb) >> 8
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nx, ny = px + dx, py + dy
                        if 0 <= nx < width and 0 <= ny < height:
                            nb = ny * width + nx
                            if reached_b[nb]:
                                if nb > idx_p:
                                    dr = abs(pr - gen_r[nb])
                                    dg = abs(pg - gen_g[nb])
                                    db = abs(pb - gen_b[nb])
                                    md = dr if dr >= dg else dg
                                    if db > md:
                                        md = db
                                    int_step_sum += md
                                    int_edges += 1
                            elif fg_kept_01[nb]:
                                bar_tot += 1
                                dr = abs(pr - gen_r[nb])
                                dg = abs(pg - gen_g[nb])
                                db = abs(pb - gen_b[nb])
                                best_s = dr if dr >= dg else dg
                                if db > best_s:
                                    best_s = db
                                qr, qg, qb = gen_r[nb], gen_g[nb], gen_b[nb]
                                nx2, ny2 = nx + dx, ny + dy
                                if 0 <= nx2 < width and 0 <= ny2 < height:
                                    nb2 = ny2 * width + nx2
                                    if fg_kept_01[nb2] and not reached_b[nb2]:
                                        dr2 = abs(pr - gen_r[nb2])
                                        dg2 = abs(pg - gen_g[nb2])
                                        db2 = abs(pb - gen_b[nb2])
                                        s2 = dr2 if dr2 >= dg2 else dg2
                                        if db2 > s2:
                                            s2 = db2
                                        if s2 > best_s:
                                            best_s = s2
                                            qr, qg, qb = gen_r[nb2], gen_g[nb2], gen_b[nb2]
                                ql = (77 * qr + 150 * qg + 29 * qb) >> 8
                                wall_step_sum += best_s
                                if best_s >= 30 or ql <= pl - 26:
                                    bar_hits += 1

                mean_int = (int_step_sum / float(int_edges)) if int_edges > 0 else 0.0
                bar_ratio = (bar_hits / float(bar_tot)) if bar_tot > 0 else 0.0
                mean_ws = (wall_step_sum / float(bar_tot)) if bar_tot > 0 else 0.0
                if mean_int <= 11.0 and (bar_tot == 0 or (bar_ratio >= 0.65 and mean_ws >= 36.0)):
                    for idx_p in comp:
                        out_fg[idx_p] = 0
        pos = reached_b.find(1, pos + 1)

    fg_cnt = fg_kept_01.count(1)
    out_cnt = out_fg.count(1)
    if out_cnt == 0 or (out_cnt * 100 < fg_cnt * 15):
        return fg_kept_01
    return bytes(out_fg)


def _peel_outer_pale_mist_01(
    fg_kept_01: bytes,
    bg_reached_01: bytes,
    generated_rgb: bytes,
    bg_field_rgb: bytes,
    width: int,
    height: int,
    model: _CropBackdropModel,
    *,
    max_depth: int = 48,
    dominant_rgb: tuple[int, int, int] | None = None,
    seed_alpha: bytes | None = None,
) -> bytes:
    """Peel outer-boundary pale tinted mist halos connected to outer background without eating object bodies.

    Verifies per-component inner silhouette barrier contrast (`bar_ratio` + `mean_ws`) and
    painted layout core protection (`seed_alpha` overlap requires either a thin `<= 4`-px outer
    mist ring backed by a crisp dark outline `ql <= 115`, or `<= 30%` core overlap with strong
    barrier contrast `bar_ratio >= 0.65, mean_ws >= 36.0`) so bright lit specular body faces
    (e.g. glossy ceramic mugs), outline-free crystal facets, and contrasting-hue stoppers
    (e.g. warm wooden cork highlights) suffer zero nibble.
    Strict 0-LSB NumPy/stdlib parity.
    """
    n = width * height
    if n == 0:
        return fg_kept_01

    strict_thresh = max(12.0, min(38.0, 12.0 + 1.8 * model.bg_spread + 1.6 * model.bg_local_var))
    relax_thresh = max(strict_thresh + 10.0, min(60.0, strict_thresh * 1.55 + 6.0))
    min_mist_d = max(relax_thresh + 6.0, 32.0)
    max_mist_d = 135.0
    max_mist_chroma_excess = 82.0
    max_entry_step = 78
    max_inner_step = 36

    dom_hue_active = (
        dominant_rgb is not None and (max(dominant_rgb) - min(dominant_rgb)) >= 30
    )
    if dom_hue_active and dominant_rgb is not None:
        ds_m = dominant_rgb[0] + dominant_rgb[1] + dominant_rgb[2]
        vdx_m = 3 * dominant_rgb[0] - ds_m
        vdy_m = 3 * dominant_rgb[1] - ds_m
        vdz_m = 3 * dominant_rgb[2] - ds_m
        vd_n2_m = vdx_m * vdx_m + vdy_m * vdy_m + vdz_m * vdz_m
    else:
        vdx_m = vdy_m = vdz_m = vd_n2_m = 0

    if _NP is not None:
        fg_arr = _NP.frombuffer(fg_kept_01, dtype=_NP.uint8) > 0
        if not bool(fg_arr.any()):
            return fg_kept_01
        gen_u8 = _NP.frombuffer(generated_rgb, dtype=_NP.uint8).reshape(n, 3)
        bg_u8 = _NP.frombuffer(bg_field_rgb, dtype=_NP.uint8).reshape(n, 3)
        gen_i = gen_u8.astype(_NP.int32)
        bg_i = bg_u8.astype(_NP.int32)
        lum_px = (77 * gen_i[:, 0] + 150 * gen_i[:, 1] + 29 * gen_i[:, 2]) >> 8
        lum_bg = (77 * bg_i[:, 0] + 150 * bg_i[:, 1] + 29 * bg_i[:, 2]) >> 8
        c_hi = _NP.maximum(_NP.maximum(gen_u8[:, 0], gen_u8[:, 1]), gen_u8[:, 2]).astype(_NP.int32)
        c_lo = _NP.minimum(_NP.minimum(gen_u8[:, 0], gen_u8[:, 1]), gen_u8[:, 2]).astype(_NP.int32)
        b_hi = _NP.maximum(_NP.maximum(bg_u8[:, 0], bg_u8[:, 1]), bg_u8[:, 2]).astype(_NP.int32)
        b_lo = _NP.minimum(_NP.minimum(bg_u8[:, 0], bg_u8[:, 1]), bg_u8[:, 2]).astype(_NP.int32)
        chroma_px = c_hi - c_lo
        chroma_bg = b_hi - b_lo
        chroma_excess = chroma_px - chroma_bg

        gen_f = gen_u8.astype(_NP.float64)
        bg_f = bg_u8.astype(_NP.float64)
        dr = gen_f[:, 0] - bg_f[:, 0]
        dg = gen_f[:, 1] - bg_f[:, 1]
        db = gen_f[:, 2] - bg_f[:, 2]
        r_bar = 0.5 * (gen_f[:, 0] + bg_f[:, 0])
        w_r = 2.0 + r_bar / 256.0
        w_b = 2.0 + (255.0 - r_bar) / 256.0
        rgb_d = _NP.sqrt((w_r * dr * dr + 4.0 * dg * dg + w_b * db * db) / 3.0)
        chroma_bonus = _NP.where(chroma_excess > 0, chroma_excess.astype(_NP.float64) * 0.35, 0.0)
        d_field = rgb_d + chroma_bonus

        lum_floor = _NP.maximum(_NP.int32(172), lum_bg - _NP.int32(72))
        chroma_cap_base = _NP.maximum(_NP.int32(58), chroma_bg + _NP.int32(54))
        chroma_cap_bright = _NP.maximum(_NP.int32(72), chroma_bg + _NP.int32(68))
        chroma_cap = _NP.where(lum_px >= lum_bg - _NP.int32(28), chroma_cap_bright, chroma_cap_base)
        if dom_hue_active and vd_n2_m > 0:
            gen_i64 = gen_u8.astype(_NP.int64)
            ps_m = gen_i64[:, 0] + gen_i64[:, 1] + gen_i64[:, 2]
            vpx_m = 3 * gen_i64[:, 0] - ps_m
            vpy_m = 3 * gen_i64[:, 1] - ps_m
            vpz_m = 3 * gen_i64[:, 2] - ps_m
            vp_n2_m = vpx_m * vpx_m + vpy_m * vpy_m + vpz_m * vpz_m
            dot_m = vpx_m * vdx_m + vpy_m * vdy_m + vpz_m * vdz_m
            hue_ok = (chroma_px < 30) | (
                (vp_n2_m > 0) & (dot_m > 0) & (100 * dot_m * dot_m >= 42 * vp_n2_m * vd_n2_m)
            )
        else:
            hue_ok = True
        mist_m = (
            fg_arr
            & hue_ok
            & (lum_bg >= 140)
            & (lum_px >= lum_floor)
            & (chroma_excess.astype(_NP.float64) <= max_mist_chroma_excess)
            & (chroma_px <= chroma_cap)
            & (d_field > min_mist_d)
            & (d_field <= max_mist_d)
        )
        if not bool(mist_m.any()):
            return fg_kept_01
        mist_01 = _NP.where(mist_m, _NP.uint8(1), _NP.uint8(0)).tobytes()
    else:
        mist_buf = bytearray(n)
        any_mist = False
        p = fg_kept_01.find(1, 0)
        while p != -1:
            o = p * 3
            rv, gv, bv = generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2]
            br_v, bg_v, bb_v = bg_field_rgb[o], bg_field_rgb[o + 1], bg_field_rgb[o + 2]
            lum_bg = (77 * br_v + 150 * bg_v + 29 * bb_v) >> 8
            if lum_bg >= 140:
                lum_px = (77 * rv + 150 * gv + 29 * bv) >> 8
                lum_floor = 172 if (lum_bg - 72) < 172 else (lum_bg - 72)
                if lum_px >= lum_floor:
                    c_hi = rv if rv >= gv else gv
                    if bv > c_hi:
                        c_hi = bv
                    c_lo = rv if rv <= gv else gv
                    if bv < c_lo:
                        c_lo = bv
                    b_hi = br_v if br_v >= bg_v else bg_v
                    if bb_v > b_hi:
                        b_hi = bb_v
                    b_lo = br_v if br_v <= bg_v else bg_v
                    if bb_v < b_lo:
                        b_lo = bb_v
                    chroma_px = c_hi - c_lo
                    chroma_bg = b_hi - b_lo
                    chroma_excess = chroma_px - chroma_bg
                    if lum_px >= lum_bg - 28:
                        chroma_cap = 72 if (chroma_bg + 68) < 72 else (chroma_bg + 68)
                    else:
                        chroma_cap = 58 if (chroma_bg + 54) < 58 else (chroma_bg + 54)
                    hue_ok = True
                    if dom_hue_active and vd_n2_m > 0 and chroma_px >= 30:
                        ps_m = rv + gv + bv
                        vpx_m = 3 * rv - ps_m
                        vpy_m = 3 * gv - ps_m
                        vpz_m = 3 * bv - ps_m
                        vp_n2_m = vpx_m * vpx_m + vpy_m * vpy_m + vpz_m * vpz_m
                        dot_m = vpx_m * vdx_m + vpy_m * vdy_m + vpz_m * vdz_m
                        if not (vp_n2_m > 0 and dot_m > 0 and 100 * dot_m * dot_m >= 42 * vp_n2_m * vd_n2_m):
                            hue_ok = False
                    if hue_ok and float(chroma_excess) <= max_mist_chroma_excess and chroma_px <= chroma_cap:
                        d_field = _perceptual_distance(rv, gv, bv, br_v, bg_v, bb_v, chroma_bg)
                        if min_mist_d < d_field <= max_mist_d:
                            mist_buf[p] = 1
                            any_mist = True
            p = fg_kept_01.find(1, p + 1)
        if not any_mist:
            return fg_kept_01
        mist_01 = bytes(mist_buf)

    depth = bytearray(n)
    queue: deque[int] = deque()
    deep_seeds: deque[int] = deque()
    gen_r = generated_rgb[0::3]
    gen_g = generated_rgb[1::3]
    gen_b = generated_rgb[2::3]

    p = mist_01.find(1, 0)
    while p != -1:
        y = p // width
        x = p - y * width
        pr, pg, pb = gen_r[p], gen_g[p], gen_b[p]
        adj_bg = False
        if x > 0 and bg_reached_01[p - 1] and (not fg_kept_01[p - 1]):
            nb = p - 1
            if (
                abs(pr - gen_r[nb]) <= max_entry_step
                and abs(pg - gen_g[nb]) <= max_entry_step
                and abs(pb - gen_b[nb]) <= max_entry_step
            ):
                adj_bg = True
        if (not adj_bg) and x + 1 < width and bg_reached_01[p + 1] and (not fg_kept_01[p + 1]):
            nb = p + 1
            if (
                abs(pr - gen_r[nb]) <= max_entry_step
                and abs(pg - gen_g[nb]) <= max_entry_step
                and abs(pb - gen_b[nb]) <= max_entry_step
            ):
                adj_bg = True
        if (not adj_bg) and y > 0 and bg_reached_01[p - width] and (not fg_kept_01[p - width]):
            nb = p - width
            if (
                abs(pr - gen_r[nb]) <= max_entry_step
                and abs(pg - gen_g[nb]) <= max_entry_step
                and abs(pb - gen_b[nb]) <= max_entry_step
            ):
                adj_bg = True
        if (not adj_bg) and y + 1 < height and bg_reached_01[p + width] and (not fg_kept_01[p + width]):
            nb = p + width
            if (
                abs(pr - gen_r[nb]) <= max_entry_step
                and abs(pg - gen_g[nb]) <= max_entry_step
                and abs(pb - gen_b[nb]) <= max_entry_step
            ):
                adj_bg = True
        if adj_bg:
            depth[p] = 1
            queue.append(p)
        p = mist_01.find(1, p + 1)

    if not queue:
        return fg_kept_01

    while queue:
        cur = queue.popleft()
        d_cur = depth[cur]
        if d_cur > max_depth:
            continue
        cy = cur // width
        cx = cur - cy * width
        cr, cg, cb = gen_r[cur], gen_g[cur], gen_b[cur]
        nd = d_cur + 1
        for nb in (
            cur - 1 if cx > 0 else -1,
            cur + 1 if cx + 1 < width else -1,
            cur - width if cy > 0 else -1,
            cur + width if cy + 1 < height else -1,
        ):
            if nb >= 0 and mist_01[nb] and depth[nb] == 0:
                ny = nb // width
                nx = nb - ny * width
                # Never peel a 1-px AA filament sandwiched between non-mist foreground on opposite sides
                h_pinched = (
                    nx > 0
                    and nx + 1 < width
                    and fg_kept_01[nb - 1]
                    and (not mist_01[nb - 1])
                    and fg_kept_01[nb + 1]
                    and (not mist_01[nb + 1])
                )
                v_pinched = (
                    ny > 0
                    and ny + 1 < height
                    and fg_kept_01[nb - width]
                    and (not mist_01[nb - width])
                    and fg_kept_01[nb + width]
                    and (not mist_01[nb + width])
                )
                if h_pinched or v_pinched:
                    continue
                if (
                    abs(gen_r[nb] - cr) <= max_inner_step
                    and abs(gen_g[nb] - cg) <= max_inner_step
                    and abs(gen_b[nb] - cb) <= max_inner_step
                ):
                    depth[nb] = nd
                    if nd > max_depth:
                        deep_seeds.append(nb)
                    else:
                        queue.append(nb)

    protected_deep = bytearray(n)
    for ds in deep_seeds:
        protected_deep[ds] = 1
    while deep_seeds:
        cur = deep_seeds.popleft()
        cy = cur // width
        cx = cur - cy * width
        for nb in (
            cur - 1 if cx > 0 else -1,
            cur + 1 if cx + 1 < width else -1,
            cur - width if cy > 0 else -1,
            cur + width if cy + 1 < height else -1,
        ):
            if nb >= 0 and depth[nb] > 0 and not protected_deep[nb]:
                protected_deep[nb] = 1
                deep_seeds.append(nb)

    elig_m = bytearray(n)
    any_elig_m = False
    for idx_p in range(n):
        if 1 <= depth[idx_p] <= max_depth and not protected_deep[idx_p]:
            elig_m[idx_p] = 1
            any_elig_m = True
    if not any_elig_m:
        return fg_kept_01

    elig_mb = bytes(elig_m)
    vis_m = bytearray(n)
    out_fg = bytearray(fg_kept_01)
    pos = elig_mb.find(1, 0)
    while pos != -1:
        if not vis_m[pos]:
            comp_m: list[int] = []
            stack_m = [pos]
            vis_m[pos] = 1
            in_seed_m = 0
            comp_md = 0
            while stack_m:
                c = stack_m.pop()
                comp_m.append(c)
                if seed_alpha is not None and seed_alpha[c] > 0:
                    in_seed_m += 1
                if depth[c] > comp_md:
                    comp_md = depth[c]
                cy = c // width
                cx = c - cy * width
                for nb in (
                    c - 1 if cx > 0 else -1,
                    c + 1 if cx + 1 < width else -1,
                    c - width if cy > 0 else -1,
                    c + width if cy + 1 < height else -1,
                ):
                    if nb >= 0 and elig_mb[nb] and not vis_m[nb]:
                        vis_m[nb] = 1
                        stack_m.append(nb)

            bar_hits_m = 0
            dark_hits_m = 0
            bar_tot_m = 0
            wall_step_m = 0
            for idx_p in comp_m:
                py = idx_p // width
                px = idx_p - py * width
                pr, pg, pb = gen_r[idx_p], gen_g[idx_p], gen_b[idx_p]
                pl = (77 * pr + 150 * pg + 29 * pb) >> 8
                pc_hi = pr if pr >= pg else pg
                if pb > pc_hi:
                    pc_hi = pb
                pc_lo = pr if pr <= pg else pg
                if pb < pc_lo:
                    pc_lo = pb
                pc = pc_hi - pc_lo
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx, ny = px + dx, py + dy
                    if 0 <= nx < width and 0 <= ny < height:
                        nb = ny * width + nx
                        if fg_kept_01[nb] and not elig_mb[nb]:
                            bar_tot_m += 1
                            dr = abs(pr - gen_r[nb])
                            dg = abs(pg - gen_g[nb])
                            db = abs(pb - gen_b[nb])
                            best_s = dr if dr >= dg else dg
                            if db > best_s:
                                best_s = db
                            qr, qg, qb = gen_r[nb], gen_g[nb], gen_b[nb]
                            nx2, ny2 = nx + dx, ny + dy
                            if 0 <= nx2 < width and 0 <= ny2 < height:
                                nb2 = ny2 * width + nx2
                                if fg_kept_01[nb2] and not elig_mb[nb2]:
                                    dr2 = abs(pr - gen_r[nb2])
                                    dg2 = abs(pg - gen_g[nb2])
                                    db2 = abs(pb - gen_b[nb2])
                                    s2 = dr2 if dr2 >= dg2 else dg2
                                    if db2 > s2:
                                        s2 = db2
                                    if s2 > best_s:
                                        best_s = s2
                                        qr, qg, qb = gen_r[nb2], gen_g[nb2], gen_b[nb2]
                            ql = (77 * qr + 150 * qg + 29 * qb) >> 8
                            qc_hi = qr if qr >= qg else qg
                            if qb > qc_hi:
                                qc_hi = qb
                            qc_lo = qr if qr <= qg else qg
                            if qb < qc_lo:
                                qc_lo = qb
                            qc = qc_hi - qc_lo
                            wall_step_m += best_s
                            if best_s >= 30 or ql <= pl - 24 or qc >= pc + 28:
                                bar_hits_m += 1
                            if ql <= 115 and ql <= pl - 70:
                                dark_hits_m += 1

            bar_ratio_m = (bar_hits_m / float(bar_tot_m)) if bar_tot_m > 0 else 0.0
            dark_ratio_m = (dark_hits_m / float(bar_tot_m)) if bar_tot_m > 0 else 0.0
            mean_ws_m = (wall_step_m / float(bar_tot_m)) if bar_tot_m > 0 else 0.0
            comp_len_m = len(comp_m)
            if in_seed_m > 0:
                if comp_md <= 4 and bar_tot_m > 0 and dark_ratio_m >= 0.70 and mean_ws_m >= 60.0:
                    ok_m = True
                else:
                    ok_m = (
                        in_seed_m * 100 <= comp_len_m * 30
                        and bar_tot_m > 0
                        and bar_ratio_m >= 0.65
                        and mean_ws_m >= 36.0
                    )
            else:
                ok_m = bar_tot_m == 0 or (bar_ratio_m >= 0.55 and mean_ws_m >= 26.0)
            if ok_m:
                for idx_p in comp_m:
                    out_fg[idx_p] = 0
        pos = elig_mb.find(1, pos + 1)

    fg_cnt = fg_kept_01.count(1)
    out_cnt = out_fg.count(1)
    if out_cnt == 0 or (out_cnt * 100 < fg_cnt * 15):
        return fg_kept_01
    return bytes(out_fg)


_MIN_BOUNDARY_ALPHA = 18
_DECONTAM_MIN_ALPHA_U8 = 51  # exact 0.20 * 255 for 0-LSB fixed-point decontamination

_INTERIOR_HOLE_FALSE_POSITIVE_RE = re.compile(
    r"(?:"
    r"\b(?:growth\s+rings?|tree\s+rings?|no\s+handles?|without\s+(?:a\s+)?handles?|handleless|cupcakes?)\b"
    r"|輪郭|年輪|一輪挿し|輪切り|カップケーキ|取っ手のない|取っ手なし|持ち手のない|持ち手なし"
    r")",
    re.IGNORECASE,
)

_INTERIOR_HOLE_EN_RE = re.compile(
    r"\b(?:"
    r"handle|handles|handled|"
    r"mug|mugs|cup|cups|teacup|teacups|"
    r"ring|rings|wreath|wreaths|"
    r"arch|arches|archway|archways|"
    r"donut|donuts|doughnut|doughnuts|"
    r"frame|frames|framed|"
    r"openwork|lace|lacy|lacework|filigree|"
    r"hoop|hoops|loop|loops|wheel|wheels|torus|pretzel"
    r")\b",
    re.IGNORECASE,
)

_INTERIOR_HOLE_JP_RE = re.compile(
    r"(?:"
    r"取っ手|持ち手|ハンドル|"
    r"マグカップ|ティーカップ|コーヒーカップ|カップ|マグ|"
    r"リング|指輪|花輪|リース|浮き輪|首輪|腕輪|耳輪|輪っか|車輪|ホイール|"
    r"アーチ|ドーナツ|ドーナッツ|フレーム|額縁|透かし|レース|網目|メッシュ|輪"
    r")"
)


def object_allows_interior_holes(
    *,
    material_name: str = "",
    raw_prompt: str = "",
    positive_prompt: str = "",
) -> bool:
    """Return True only when object cues explicitly indicate a loop/ring/handle/arch/frame/openwork form.

    Prevents interior hole carving from punching transparent holes through bright translucent
    centers of solid/glass vessels such as `薬瓶`, `potion bottle`, `crystal`, or `水晶`.
    """
    combined = " ".join(
        part.strip()
        for part in (material_name, raw_prompt, positive_prompt)
        if part and part.strip()
    )
    if not combined:
        return False
    normalized = unicodedata.normalize("NFKC", combined)
    cleaned = _INTERIOR_HOLE_FALSE_POSITIVE_RE.sub(" ", normalized)
    return bool(_INTERIOR_HOLE_EN_RE.search(cleaned) or _INTERIOR_HOLE_JP_RE.search(cleaned))


def _carve_interior_openings(
    fg_kept_01: bytes,
    generated_rgb: bytes,
    bg_field_rgb: bytes,
    seed_alpha: bytes,
    width: int,
    height: int,
    model: _CropBackdropModel,
    *,
    min_hole_area: int = 9,
) -> tuple[bytes, int]:
    """Carve enclosed backdrop-matching interior openings for loop/handle/openwork objects.

    Uses a two-tier backdrop-cavity detector (strict local backdrop match + slightly relaxed
    ambient-occluded neutral cavity match inside the outer foreground contour) paired with
    2-pixel local surrounding ring contrast and specular-highlight guards so mug handle loops
    carve reliably without eating ceramic walls or bright specular highlights.
    Produces strict 0-LSB identical results across NumPy and pure-stdlib backends.
    """
    n = width * height
    if n == 0:
        return fg_kept_01, 0

    strict_hole_thresh = max(18.0, min(46.0, 18.0 + 2.0 * model.bg_spread + 1.8 * model.bg_local_var))
    relaxed_hole_thresh = max(98.0, min(115.0, strict_hole_thresh * 2.1 + 42.0))
    max_hole_chroma = max(22.0, min(44.0, 22.0 + 1.5 * model.bg_chroma_spread))
    relaxed_max_chroma = max(24.0, min(40.0, 24.0 + 1.4 * model.bg_chroma_spread))

    if _NP is not None:
        fg_arr = _NP.frombuffer(fg_kept_01, dtype=_NP.uint8) > 0
        if not bool(fg_arr.any()):
            return fg_kept_01, 0
        gen_u8 = _NP.frombuffer(generated_rgb, dtype=_NP.uint8).reshape(n, 3)
        bg_u8 = _NP.frombuffer(bg_field_rgb, dtype=_NP.uint8).reshape(n, 3)
        gen_f = gen_u8.astype(_NP.float64)
        bg_f = bg_u8.astype(_NP.float64)
        dr = gen_f[:, 0] - bg_f[:, 0]
        dg = gen_f[:, 1] - bg_f[:, 1]
        db = gen_f[:, 2] - bg_f[:, 2]
        r_bar = 0.5 * (gen_f[:, 0] + bg_f[:, 0])
        w_r = 2.0 + r_bar / 256.0
        w_b = 2.0 + (255.0 - r_bar) / 256.0
        rgb_d = _NP.sqrt((w_r * dr * dr + 4.0 * dg * dg + w_b * db * db) / 3.0)
        c_hi = _NP.maximum(_NP.maximum(gen_u8[:, 0], gen_u8[:, 1]), gen_u8[:, 2]).astype(_NP.int32)
        c_lo = _NP.minimum(_NP.minimum(gen_u8[:, 0], gen_u8[:, 1]), gen_u8[:, 2]).astype(_NP.int32)
        b_hi = _NP.maximum(_NP.maximum(bg_u8[:, 0], bg_u8[:, 1]), bg_u8[:, 2]).astype(_NP.int32)
        b_lo = _NP.minimum(_NP.minimum(bg_u8[:, 0], bg_u8[:, 1]), bg_u8[:, 2]).astype(_NP.int32)
        chroma_px = c_hi - c_lo
        chroma_bg = b_hi - b_lo
        chroma_excess = chroma_px - chroma_bg
        chroma_bonus = _NP.where(chroma_excess > 0, chroma_excess.astype(_NP.float64) * 0.35, 0.0)
        d_field = rgb_d + chroma_bonus

        gen_i = gen_u8.astype(_NP.int32)
        bg_i = bg_u8.astype(_NP.int32)
        lum_px = (77 * gen_i[:, 0] + 150 * gen_i[:, 1] + 29 * gen_i[:, 2]) >> 8
        lum_bg = (77 * bg_i[:, 0] + 150 * bg_i[:, 1] + 29 * bg_i[:, 2]) >> 8
        lum_diff = lum_px - lum_bg
        is_light_bg = lum_bg >= 140
        lum_hi_light = (lum_diff <= 6) | ((lum_bg < 236) & (lum_diff <= 24) & (lum_px <= 246))
        lum_ok_strict = _NP.where(is_light_bg, lum_hi_light, (lum_diff <= 36) & (lum_px < 190))
        lum_ok_relax = _NP.where(
            is_light_bg,
            (lum_diff >= -82) & lum_hi_light,
            (lum_diff >= -24) & (lum_diff <= 34),
        )
        strict_m = (
            fg_arr
            & lum_ok_strict
            & (d_field <= strict_hole_thresh)
            & (chroma_excess.astype(_NP.float64) <= max_hole_chroma)
        )
        relax_chroma_cap = _NP.maximum(_NP.int32(38), chroma_bg + _NP.int32(28))
        relax_m = (
            fg_arr
            & (~strict_m)
            & lum_ok_relax
            & (d_field <= relaxed_hole_thresh)
            & (chroma_excess.astype(_NP.float64) <= relaxed_max_chroma)
            & (chroma_px <= relax_chroma_cap)
        )
        cand_m = strict_m | relax_m
        if int(_NP.count_nonzero(cand_m)) < min_hole_area:
            return _carve_tinted_ao_handle_openings(
                fg_kept_01,
                generated_rgb,
                bg_field_rgb,
                seed_alpha,
                width,
                height,
                model,
                min_hole_area=min_hole_area,
            )
        body_m = fg_arr & (~cand_m)
        body_cnt = int(_NP.count_nonzero(body_m))
        body_lum_sum = int(lum_px[body_m].astype(_NP.int64).sum()) if body_cnt > 0 else 0
        body_chroma_sum = int(chroma_px[body_m].astype(_NP.int64).sum()) if body_cnt > 0 else 0
        cand_01 = _NP.where(cand_m, _NP.uint8(1), _NP.uint8(0)).tobytes()
        strict_01 = _NP.where(strict_m, _NP.uint8(1), _NP.uint8(0)).tobytes()
    else:
        cand_buf = bytearray(n)
        strict_buf = bytearray(n)
        cand_cnt = 0
        body_cnt = 0
        body_lum_sum = 0
        body_chroma_sum = 0
        p = fg_kept_01.find(1, 0)
        while p != -1:
            o = p * 3
            rv, gv, bv = generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2]
            br_v, bg_v, bb_v = bg_field_rgb[o], bg_field_rgb[o + 1], bg_field_rgb[o + 2]
            b_hi = br_v if br_v >= bg_v else bg_v
            if bb_v > b_hi:
                b_hi = bb_v
            b_lo = br_v if br_v <= bg_v else bg_v
            if bb_v < b_lo:
                b_lo = bb_v
            c_bg = b_hi - b_lo
            c_hi = rv if rv >= gv else gv
            if bv > c_hi:
                c_hi = bv
            c_lo = rv if rv <= gv else gv
            if bv < c_lo:
                c_lo = bv
            chroma_px = c_hi - c_lo
            chroma_excess = chroma_px - c_bg
            lum_px = (77 * rv + 150 * gv + 29 * bv) >> 8
            lum_bg = (77 * br_v + 150 * bg_v + 29 * bb_v) >> 8
            lum_diff = lum_px - lum_bg
            if lum_bg >= 140:
                lum_hi_ok = (lum_diff <= 6) or (lum_bg < 236 and lum_diff <= 24 and lum_px <= 246)
                lum_ok_strict = lum_hi_ok
                lum_ok_relax = (lum_diff >= -82) and lum_hi_ok
            else:
                lum_ok_strict = (lum_diff <= 36) and (lum_px < 190)
                lum_ok_relax = -24 <= lum_diff <= 34

            matched = False
            if lum_ok_strict or lum_ok_relax:
                d = _perceptual_distance(rv, gv, bv, br_v, bg_v, bb_v, c_bg)
                if lum_ok_strict and (d <= strict_hole_thresh) and (float(chroma_excess) <= max_hole_chroma):
                    strict_buf[p] = 1
                    cand_buf[p] = 1
                    cand_cnt += 1
                    matched = True
                elif lum_ok_relax and (d <= relaxed_hole_thresh) and (float(chroma_excess) <= relaxed_max_chroma):
                    relax_chroma_cap = 38 if (c_bg + 28) < 38 else (c_bg + 28)
                    if chroma_px <= relax_chroma_cap:
                        cand_buf[p] = 1
                        cand_cnt += 1
                        matched = True
            if not matched:
                body_cnt += 1
                body_lum_sum += lum_px
                body_chroma_sum += chroma_px
            p = fg_kept_01.find(1, p + 1)
        if cand_cnt < min_hole_area:
            return _carve_tinted_ao_handle_openings(
                fg_kept_01,
                generated_rgb,
                bg_field_rgb,
                seed_alpha,
                width,
                height,
                model,
                min_hole_area=min_hole_area,
            )
        cand_01 = bytes(cand_buf)
        strict_01 = bytes(strict_buf)

    fg_body_mean_lum = (body_lum_sum / float(body_cnt)) if body_cnt > 0 else 128.0
    fg_body_mean_chroma = (body_chroma_sum / float(body_cnt)) if body_cnt > 0 else 0.0
    visited = bytearray(n)
    out_fg = bytearray(fg_kept_01)
    carved_count = 0
    min_white_interior_area = max(min_hole_area * 3, 28)
    interior_mean_d_cap = relaxed_hole_thresh * 0.96

    pos = cand_01.find(1, 0)
    while pos != -1:
        if not visited[pos]:
            comp: list[int] = []
            touches_border = False
            outside_seed = 0
            strict_cnt = 0
            stack = [pos]
            visited[pos] = 1
            while stack:
                cur = stack.pop()
                comp.append(cur)
                if seed_alpha[cur] == 0:
                    outside_seed += 1
                if strict_01[cur]:
                    strict_cnt += 1
                cy = cur // width
                cx = cur - cy * width
                if cx == 0 or cy == 0 or cx == width - 1 or cy == height - 1:
                    touches_border = True
                if cx > 0:
                    nb = cur - 1
                    if not fg_kept_01[nb]:
                        touches_border = True
                    elif cand_01[nb] and not visited[nb]:
                        visited[nb] = 1
                        stack.append(nb)
                if cx + 1 < width:
                    nb = cur + 1
                    if not fg_kept_01[nb]:
                        touches_border = True
                    elif cand_01[nb] and not visited[nb]:
                        visited[nb] = 1
                        stack.append(nb)
                if cy > 0:
                    nb = cur - width
                    if not fg_kept_01[nb]:
                        touches_border = True
                    elif cand_01[nb] and not visited[nb]:
                        visited[nb] = 1
                        stack.append(nb)
                if cy + 1 < height:
                    nb = cur + width
                    if not fg_kept_01[nb]:
                        touches_border = True
                    elif cand_01[nb] and not visited[nb]:
                        visited[nb] = 1
                        stack.append(nb)

            comp_len = len(comp)
            should_carve = False
            if (not touches_border) and comp_len >= min_hole_area:
                comp_set = set(comp)
                comp_d_sum = 0.0
                comp_lum_sum = 0
                comp_max_lum = 0
                comp_bg_lum_sum = 0
                comp_chroma_sum = 0
                bright_cnt = 0
                ring_list: list[int] = []
                ring_seen: set[int] = set()

                for idx_p in comp:
                    o = idx_p * 3
                    rv, gv, bv = generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2]
                    br_v, bg_v, bb_v = bg_field_rgb[o], bg_field_rgb[o + 1], bg_field_rgb[o + 2]
                    c_bg = br_v if br_v >= bg_v else bg_v
                    if bb_v > c_bg:
                        c_bg = bb_v
                    b_lo = br_v if br_v <= bg_v else bg_v
                    if bb_v < b_lo:
                        b_lo = bb_v
                    c_bg -= b_lo
                    c_hi = rv if rv >= gv else gv
                    if bv > c_hi:
                        c_hi = bv
                    c_lo = rv if rv <= gv else gv
                    if bv < c_lo:
                        c_lo = bv
                    comp_chroma_sum += c_hi - c_lo
                    lum_v = (77 * rv + 150 * gv + 29 * bv) >> 8
                    bg_lum_v = (77 * br_v + 150 * bg_v + 29 * bb_v) >> 8
                    comp_lum_sum += lum_v
                    if lum_v > comp_max_lum:
                        comp_max_lum = lum_v
                    if lum_v > bg_lum_v + 4:
                        bright_cnt += 1
                    comp_bg_lum_sum += bg_lum_v
                    comp_d_sum += _perceptual_distance(rv, gv, bv, br_v, bg_v, bb_v, c_bg)

                    py = idx_p // width
                    px = idx_p - py * width
                    # Only inspect the 2-px local surrounding ring from boundary pixels of `comp`
                    if (
                        (px > 0 and (idx_p - 1) not in comp_set)
                        or (px + 1 < width and (idx_p + 1) not in comp_set)
                        or (py > 0 and (idx_p - width) not in comp_set)
                        or (py + 1 < height and (idx_p + width) not in comp_set)
                    ):
                        y_lo = 0 if py < 2 else py - 2
                        y_hi = height - 1 if py + 2 >= height else py + 2
                        x_lo = 0 if px < 2 else px - 2
                        x_hi = width - 1 if px + 2 >= width else px + 2
                        for ny in range(y_lo, y_hi + 1):
                            row_n = ny * width
                            for nx in range(x_lo, x_hi + 1):
                                ni = row_n + nx
                                if fg_kept_01[ni] and (not cand_01[ni]) and (ni not in ring_seen):
                                    ring_seen.add(ni)
                                    ring_list.append(ni)

                inv_c = 1.0 / float(comp_len)
                comp_mean_d = comp_d_sum * inv_c
                comp_mean_lum = comp_lum_sum * inv_c
                comp_mean_bg_lum = comp_bg_lum_sum * inv_c
                comp_mean_chroma = comp_chroma_sum * inv_c

                ring_len = len(ring_list)
                if ring_len > 0:
                    ring_d_sum = 0.0
                    ring_lum_sum = 0
                    ring_chroma_sum = 0
                    for ni in ring_list:
                        o = ni * 3
                        rv, gv, bv = generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2]
                        br_v, bg_v, bb_v = bg_field_rgb[o], bg_field_rgb[o + 1], bg_field_rgb[o + 2]
                        b_hi = br_v if br_v >= bg_v else bg_v
                        if bb_v > b_hi:
                            b_hi = bb_v
                        b_lo = br_v if br_v <= bg_v else bg_v
                        if bb_v < b_lo:
                            b_lo = bb_v
                        c_bg = b_hi - b_lo
                        c_hi = rv if rv >= gv else gv
                        if bv > c_hi:
                            c_hi = bv
                        c_lo = rv if rv <= gv else gv
                        if bv < c_lo:
                            c_lo = bv
                        ring_chroma_sum += c_hi - c_lo
                        ring_lum_sum += (77 * rv + 150 * gv + 29 * bv) >> 8
                        ring_d_sum += _perceptual_distance(rv, gv, bv, br_v, bg_v, bb_v, c_bg)
                    inv_r = 1.0 / float(ring_len)
                    ring_mean_d = ring_d_sum * inv_r
                    ring_mean_lum = ring_lum_sum * inv_r
                    ring_mean_chroma = ring_chroma_sum * inv_r
                else:
                    ring_mean_d = 0.0
                    ring_mean_lum = 0.0
                    ring_mean_chroma = 0.0

                d_contrast = ring_mean_d - comp_mean_d
                sat_contrast = ring_mean_chroma - comp_mean_chroma

                # Protect bright glossy specular highlights on ceramic walls using luminance &
                # local saturation / backdrop-proximity contrast against the surrounding ring.
                is_specular = False
                if comp_mean_bg_lum >= 140.0 and (
                    (
                        comp_mean_lum >= comp_mean_bg_lum + 4.0
                        and (outside_seed * 2 < comp_len or comp_mean_bg_lum >= 236.0 or comp_mean_lum >= 246.0)
                    )
                    or (
                        outside_seed * 4 < comp_len
                        and (bright_cnt * 2 >= comp_len or comp_mean_lum >= comp_mean_bg_lum - 2.0)
                        and float(comp_max_lum) > comp_mean_bg_lum + 6.0
                    )
                ):
                    is_specular = True
                elif (
                    outside_seed * 4 < comp_len
                    and comp_max_lum >= 242
                    and ring_len > 0
                    and ring_mean_lum > fg_body_mean_lum + 10.0
                    and ring_mean_lum >= 195.0
                    and (
                        (fg_body_mean_chroma >= 28.0 and ring_mean_chroma < fg_body_mean_chroma * 0.80)
                        or d_contrast < 48.0
                    )
                ):
                    is_specular = True
                elif (
                    outside_seed == 0
                    and comp_mean_bg_lum >= 244.0
                    and comp_mean_lum >= 248.0
                    and comp_len < min_white_interior_area
                ):
                    is_specular = True

                if not is_specular:
                    if outside_seed == comp_len:
                        if (strict_cnt * 2 >= comp_len) or (
                            ring_len > 0
                            and d_contrast >= 22.0
                            and (sat_contrast >= 12.0 or ring_mean_d >= 42.0)
                        ):
                            should_carve = True
                    elif outside_seed * 4 >= comp_len:
                        if (strict_cnt * 2 >= comp_len and (ring_len == 0 or d_contrast >= 18.0)) or (
                            ring_len > 0
                            and d_contrast >= 26.0
                            and (sat_contrast >= 14.0 or ring_mean_d >= 48.0)
                        ):
                            should_carve = True
                    elif (
                        ring_len > 0
                        and comp_mean_d <= interior_mean_d_cap
                        and (
                            (
                                strict_cnt * 2 >= comp_len
                                and d_contrast >= 20.0
                                and (sat_contrast >= 10.0 or ring_mean_d >= 42.0)
                            )
                            or (d_contrast >= 22.0 and (sat_contrast >= 12.0 or ring_mean_d >= 48.0))
                        )
                    ):
                        should_carve = True

            if should_carve:
                for idx_p in comp:
                    out_fg[idx_p] = 0
                carved_count += comp_len
        pos = cand_01.find(1, pos + 1)

    out_after_pass1 = bytes(out_fg)
    out_final, extra_carved = _carve_tinted_ao_handle_openings(
        out_after_pass1,
        generated_rgb,
        bg_field_rgb,
        seed_alpha,
        width,
        height,
        model,
        min_hole_area=min_hole_area,
    )
    return out_final, carved_count + extra_carved


def _carve_tinted_ao_handle_openings(
    fg_kept_01: bytes,
    generated_rgb: bytes,
    bg_field_rgb: bytes,
    seed_alpha: bytes,
    width: int,
    height: int,
    model: _CropBackdropModel,
    *,
    min_hole_area: int = 9,
) -> tuple[bytes, int]:
    """Tier-3 enclosed handle-pocket detector for tinted bounce-light and deep-AO interiors.

    Runs after Tier 1+2 neutral backdrop hole carving on remaining `fg_kept_01` when
    `allow_interior_holes` is active. Carves smooth, strictly enclosed pockets that carry
    ambient occlusion or colored bounce light from surrounding ceramic/painted walls ONLY
    when ALL defense-in-depth guards pass:
    - Strictly enclosed inside foreground (`not touches_border`) and compact (`<= 25%` fg area)
    - Non-specular (dimmer than light backdrop; brighter than dark backdrop)
    - Smooth plateau interior (`mean_internal_step <= 12.0` — rejects wood grain, brushed metal, facets)
    - Strong backdrop-directed contrast against 2-px surrounding wall ring (`d_contrast`, `lum_gap`, `sat_contrast`)
    - Crisp closed step walls on at least 3 of 4 cardinal sides (`wall_ratio >= 0.65`, `mean_wall_step >= 22..28`)
    - When mostly inside `seed_alpha > 0`, additionally requires thin-arch proximity to outer silhouette
      plus tighter body-relative chroma cap so solid mug bodies, wood knots, metal, and crystals never carve.

    Strict 0-LSB NumPy/stdlib parity.
    """
    n = width * height
    if n == 0:
        return fg_kept_01, 0
    fg_cnt = fg_kept_01.count(1)
    if fg_cnt < min_hole_area * 4:
        return fg_kept_01, 0

    strict_hole_thresh = max(18.0, min(46.0, 18.0 + 2.0 * model.bg_spread + 1.8 * model.bg_local_var))
    relaxed_hole_thresh = max(98.0, min(115.0, strict_hole_thresh * 2.1 + 42.0))
    tinted_hole_thresh = min(218.0, max(210.0, relaxed_hole_thresh + 98.0))
    dark_tinted_thresh = min(160.0, relaxed_hole_thresh + 45.0)

    if _NP is not None:
        fg_arr = _NP.frombuffer(fg_kept_01, dtype=_NP.uint8) > 0
        gen_u8 = _NP.frombuffer(generated_rgb, dtype=_NP.uint8).reshape(n, 3)
        bg_u8 = _NP.frombuffer(bg_field_rgb, dtype=_NP.uint8).reshape(n, 3)
        gen_f = gen_u8.astype(_NP.float64)
        bg_f = bg_u8.astype(_NP.float64)
        dr = gen_f[:, 0] - bg_f[:, 0]
        dg = gen_f[:, 1] - bg_f[:, 1]
        db = gen_f[:, 2] - bg_f[:, 2]
        r_bar = 0.5 * (gen_f[:, 0] + bg_f[:, 0])
        w_r = 2.0 + r_bar / 256.0
        w_b = 2.0 + (255.0 - r_bar) / 256.0
        rgb_d = _NP.sqrt((w_r * dr * dr + 4.0 * dg * dg + w_b * db * db) / 3.0)

        c_hi = _NP.maximum(_NP.maximum(gen_u8[:, 0], gen_u8[:, 1]), gen_u8[:, 2]).astype(_NP.int32)
        c_lo = _NP.minimum(_NP.minimum(gen_u8[:, 0], gen_u8[:, 1]), gen_u8[:, 2]).astype(_NP.int32)
        b_hi = _NP.maximum(_NP.maximum(bg_u8[:, 0], bg_u8[:, 1]), bg_u8[:, 2]).astype(_NP.int32)
        b_lo = _NP.minimum(_NP.minimum(bg_u8[:, 0], bg_u8[:, 1]), bg_u8[:, 2]).astype(_NP.int32)
        chroma_px = c_hi - c_lo
        chroma_bg = b_hi - b_lo
        chroma_excess = chroma_px - chroma_bg
        chroma_bonus = _NP.where(chroma_excess > 0, chroma_excess.astype(_NP.float64) * 0.35, 0.0)
        d_field = rgb_d + chroma_bonus

        body_m = fg_arr & (d_field > strict_hole_thresh)
        body_cnt = int(_NP.count_nonzero(body_m))
        if body_cnt > 0:
            c_hist = _NP.bincount(chroma_px[body_m], minlength=256)
            target_p75 = (body_cnt * 75) // 100
            acc = 0
            body_p75_c = 0
            for c_bin in range(256):
                acc += int(c_hist[c_bin])
                if acc >= target_p75 and acc > 0:
                    body_p75_c = c_bin
                    break
        else:
            body_p75_c = 0
        has_body_c_cap = body_cnt > 0 and body_p75_c >= 40
        body_c_cap = max(0, min((body_p75_c * 88) // 100, body_p75_c - 10)) if has_body_c_cap else 255

        gen_i = gen_u8.astype(_NP.int32)
        bg_i = bg_u8.astype(_NP.int32)
        lum_px = (77 * gen_i[:, 0] + 150 * gen_i[:, 1] + 29 * gen_i[:, 2]) >> 8
        lum_bg = (77 * bg_i[:, 0] + 150 * bg_i[:, 1] + 29 * bg_i[:, 2]) >> 8
        lum_diff = lum_px - lum_bg

        is_light = lum_bg >= 140
        light_c_cap = _NP.maximum(_NP.int32(56), _NP.minimum(_NP.int32(92), chroma_bg + _NP.int32(88)))
        if has_body_c_cap:
            light_c_cap = _NP.minimum(light_c_cap, _NP.int32(body_c_cap))
        dark_c_cap = _NP.maximum(_NP.int32(46), _NP.minimum(_NP.int32(72), chroma_bg + _NP.int32(42)))

        lum_hi_light = (lum_diff <= 6) | ((lum_bg < 236) & (lum_diff <= 24) & (lum_px <= 246))
        light_m = (
            fg_arr
            & is_light
            & (lum_diff >= -124)
            & lum_hi_light
            & (d_field <= tinted_hole_thresh)
            & (chroma_px <= light_c_cap)
        )
        dark_m = (
            fg_arr
            & (~is_light)
            & (lum_diff >= -28)
            & (lum_diff <= 58)
            & (lum_px < 175)
            & (d_field <= dark_tinted_thresh)
            & (chroma_px <= dark_c_cap)
        )
        cand_m = light_m | dark_m
        if int(_NP.count_nonzero(cand_m)) < min_hole_area:
            return fg_kept_01, 0
        cand_01 = _NP.where(cand_m, _NP.uint8(1), _NP.uint8(0)).tobytes()
    else:
        gen_r_0 = generated_rgb[0::3]
        gen_g_0 = generated_rgb[1::3]
        gen_b_0 = generated_rgb[2::3]
        body_cnt = 0
        c_hist_l = [0] * 256
        p = fg_kept_01.find(1, 0)
        while p != -1:
            o = p * 3
            rv, gv, bv = gen_r_0[p], gen_g_0[p], gen_b_0[p]
            br_v, bg_v, bb_v = bg_field_rgb[o], bg_field_rgb[o + 1], bg_field_rgb[o + 2]
            b_hi = br_v if br_v >= bg_v else bg_v
            if bb_v > b_hi:
                b_hi = bb_v
            b_lo = br_v if br_v <= bg_v else bg_v
            if bb_v < b_lo:
                b_lo = bb_v
            c_bg = b_hi - b_lo
            d = _perceptual_distance(rv, gv, bv, br_v, bg_v, bb_v, c_bg)
            if d > strict_hole_thresh:
                c_hi = rv if rv >= gv else gv
                if bv > c_hi:
                    c_hi = bv
                c_lo = rv if rv <= gv else gv
                if bv < c_lo:
                    c_lo = bv
                c_hist_l[c_hi - c_lo] += 1
                body_cnt += 1
            p = fg_kept_01.find(1, p + 1)

        if body_cnt > 0:
            target_p75 = (body_cnt * 75) // 100
            acc = 0
            body_p75_c = 0
            for c_bin in range(256):
                acc += c_hist_l[c_bin]
                if acc >= target_p75 and acc > 0:
                    body_p75_c = c_bin
                    break
        else:
            body_p75_c = 0
        has_body_c_cap = body_cnt > 0 and body_p75_c >= 40
        body_c_cap = max(0, min((body_p75_c * 88) // 100, body_p75_c - 10)) if has_body_c_cap else 255

        cand_buf = bytearray(n)
        cand_cnt = 0
        p = fg_kept_01.find(1, 0)
        while p != -1:
            o = p * 3
            rv, gv, bv = gen_r_0[p], gen_g_0[p], gen_b_0[p]
            br_v, bg_v, bb_v = bg_field_rgb[o], bg_field_rgb[o + 1], bg_field_rgb[o + 2]
            lum_px = (77 * rv + 150 * gv + 29 * bv) >> 8
            lum_bg = (77 * br_v + 150 * bg_v + 29 * bb_v) >> 8
            lum_diff = lum_px - lum_bg
            c_hi = rv if rv >= gv else gv
            if bv > c_hi:
                c_hi = bv
            c_lo = rv if rv <= gv else gv
            if bv < c_lo:
                c_lo = bv
            chroma_px = c_hi - c_lo
            b_hi = br_v if br_v >= bg_v else bg_v
            if bb_v > b_hi:
                b_hi = bb_v
            b_lo = br_v if br_v <= bg_v else bg_v
            if bb_v < b_lo:
                b_lo = bb_v
            c_bg = b_hi - b_lo

            if lum_bg >= 140:
                if lum_diff >= -124 and (
                    lum_diff <= 6 or (lum_bg < 236 and lum_diff <= 24 and lum_px <= 246)
                ):
                    c_cap = c_bg + 88
                    if c_cap > 92:
                        c_cap = 92
                    if c_cap < 56:
                        c_cap = 56
                    if has_body_c_cap and body_c_cap < c_cap:
                        c_cap = body_c_cap
                    if chroma_px <= c_cap:
                        d = _perceptual_distance(rv, gv, bv, br_v, bg_v, bb_v, c_bg)
                        if d <= tinted_hole_thresh:
                            cand_buf[p] = 1
                            cand_cnt += 1
            else:
                if -28 <= lum_diff <= 58 and lum_px < 175:
                    c_cap = c_bg + 42
                    if c_cap > 72:
                        c_cap = 72
                    if c_cap < 46:
                        c_cap = 46
                    if chroma_px <= c_cap:
                        d = _perceptual_distance(rv, gv, bv, br_v, bg_v, bb_v, c_bg)
                        if d <= dark_tinted_thresh:
                            cand_buf[p] = 1
                            cand_cnt += 1
            p = fg_kept_01.find(1, p + 1)
        if cand_cnt < min_hole_area:
            return fg_kept_01, 0
        cand_01 = bytes(cand_buf)

    fg_bbox = _bbox_from_mask_bytes(fg_kept_01, width, height)
    if fg_bbox is None:
        return fg_kept_01, 0
    fg_min_dim = min(fg_bbox[2] - fg_bbox[0], fg_bbox[3] - fg_bbox[1])
    max_arch_px = max(14, (fg_min_dim * 28) // 100)
    body_ref_c = float(body_p75_c)

    gen_r = generated_rgb[0::3]
    gen_g = generated_rgb[1::3]
    gen_b = generated_rgb[2::3]
    visited = bytearray(n)
    out_fg = bytearray(fg_kept_01)
    carved_count = 0
    max_hole_area = max(36, fg_cnt // 4)

    pos = cand_01.find(1, 0)
    while pos != -1:
        if not visited[pos]:
            comp: list[int] = []
            touches_crop_edge = False
            bg_touch_cnt = 0
            outside_seed = 0
            stack = [pos]
            visited[pos] = 1
            while stack:
                cur = stack.pop()
                comp.append(cur)
                if seed_alpha[cur] == 0:
                    outside_seed += 1
                cy = cur // width
                cx = cur - cy * width
                if cx == 0 or cy == 0 or cx == width - 1 or cy == height - 1:
                    touches_crop_edge = True
                for nb in (
                    cur - 1 if cx > 0 else -1,
                    cur + 1 if cx + 1 < width else -1,
                    cur - width if cy > 0 else -1,
                    cur + width if cy + 1 < height else -1,
                ):
                    if nb >= 0:
                        if not fg_kept_01[nb]:
                            bg_touch_cnt += 1
                        elif cand_01[nb] and not visited[nb]:
                            visited[nb] = 1
                            stack.append(nb)

            comp_len = len(comp)
            if (
                (not touches_crop_edge)
                and bg_touch_cnt <= 3
                and min_hole_area <= comp_len <= max_hole_area
            ):
                comp_set = set(comp)
                comp_d_sum = 0.0
                comp_lum_sum = 0
                comp_bg_lum_sum = 0
                comp_chroma_sum = 0
                comp_bg_chroma_sum = 0
                bright_cnt = 0
                bright_peak_cnt = 0
                int_step_sum = 0
                int_edges = 0
                wall_hits = 0
                wall_tot = 0
                wall_step_sum = 0
                side_hits = [0, 0, 0, 0]
                side_tot = [0, 0, 0, 0]
                ring_seen: set[int] = set()
                ring_list: list[int] = []
                cx0 = width
                cx1 = -1
                cy0 = height
                cy1 = -1

                for idx_p in comp:
                    py = idx_p // width
                    px = idx_p - py * width
                    if px < cx0:
                        cx0 = px
                    if px > cx1:
                        cx1 = px
                    if py < cy0:
                        cy0 = py
                    if py > cy1:
                        cy1 = py
                    o = idx_p * 3
                    rv, gv, bv = gen_r[idx_p], gen_g[idx_p], gen_b[idx_p]
                    br_v, bg_v, bb_v = bg_field_rgb[o], bg_field_rgb[o + 1], bg_field_rgb[o + 2]
                    b_hi = br_v if br_v >= bg_v else bg_v
                    if bb_v > b_hi:
                        b_hi = bb_v
                    b_lo = br_v if br_v <= bg_v else bg_v
                    if bb_v < b_lo:
                        b_lo = bb_v
                    c_bg = b_hi - b_lo
                    c_hi = rv if rv >= gv else gv
                    if bv > c_hi:
                        c_hi = bv
                    c_lo = rv if rv <= gv else gv
                    if bv < c_lo:
                        c_lo = bv
                    c_px = c_hi - c_lo
                    lp = (77 * rv + 150 * gv + 29 * bv) >> 8
                    lb = (77 * br_v + 150 * bg_v + 29 * bb_v) >> 8
                    comp_lum_sum += lp
                    comp_bg_lum_sum += lb
                    comp_chroma_sum += c_px
                    comp_bg_chroma_sum += c_bg
                    if lp > lb + 4:
                        bright_cnt += 1
                    if lp >= 246 and lp >= lb - 3:
                        bright_peak_cnt += 1
                    comp_d_sum += _perceptual_distance(rv, gv, bv, br_v, bg_v, bb_v, c_bg)

                    is_bnd = False
                    for sidx, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                        nx, ny = px + dx, py + dy
                        if 0 <= nx < width and 0 <= ny < height:
                            nb = ny * width + nx
                            if nb in comp_set:
                                if nb > idx_p:
                                    dr = abs(rv - gen_r[nb])
                                    dg = abs(gv - gen_g[nb])
                                    db = abs(bv - gen_b[nb])
                                    md = dr if dr >= dg else dg
                                    if db > md:
                                        md = db
                                    int_step_sum += md
                                    int_edges += 1
                            elif fg_kept_01[nb]:
                                is_bnd = True
                                wall_tot += 1
                                side_tot[sidx] += 1
                                dr = abs(rv - gen_r[nb])
                                dg = abs(gv - gen_g[nb])
                                db = abs(bv - gen_b[nb])
                                best_s = dr if dr >= dg else dg
                                if db > best_s:
                                    best_s = db
                                qr, qg, qb = gen_r[nb], gen_g[nb], gen_b[nb]
                                for step_k in (2, 3):
                                    nxk, nyk = px + dx * step_k, py + dy * step_k
                                    if 0 <= nxk < width and 0 <= nyk < height:
                                        nbk = nyk * width + nxk
                                        if fg_kept_01[nbk] and nbk not in comp_set:
                                            drk = abs(rv - gen_r[nbk])
                                            dgk = abs(gv - gen_g[nbk])
                                            dbk = abs(bv - gen_b[nbk])
                                            sk = drk if drk >= dgk else dgk
                                            if dbk > sk:
                                                sk = dbk
                                            if sk > best_s:
                                                best_s = sk
                                                qr, qg, qb = gen_r[nbk], gen_g[nbk], gen_b[nbk]
                                    else:
                                        break
                                ql = (77 * qr + 150 * qg + 29 * qb) >> 8
                                qc_hi = qr if qr >= qg else qg
                                if qb > qc_hi:
                                    qc_hi = qb
                                qc_lo = qr if qr <= qg else qg
                                if qb < qc_lo:
                                    qc_lo = qb
                                qc = qc_hi - qc_lo
                                lgap = (lp - ql) if lb >= 140 else (ql - lp)
                                wall_step_sum += best_s
                                if best_s >= 22 or lgap >= 18 or (qc - c_px) >= 22:
                                    wall_hits += 1
                                    side_hits[sidx] += 1
                    if is_bnd:
                        y_lo = 0 if py < 2 else py - 2
                        y_hi = height - 1 if py + 2 >= height else py + 2
                        x_lo = 0 if px < 2 else px - 2
                        x_hi = width - 1 if px + 2 >= width else px + 2
                        for ny in range(y_lo, y_hi + 1):
                            row_n = ny * width
                            for nx in range(x_lo, x_hi + 1):
                                ni = row_n + nx
                                if fg_kept_01[ni] and (ni not in comp_set) and (ni not in ring_seen):
                                    ring_seen.add(ni)
                                    ring_list.append(ni)

                if ring_list and wall_tot > 0:
                    inv_c = 1.0 / float(comp_len)
                    comp_mean_d = comp_d_sum * inv_c
                    comp_mean_lum = comp_lum_sum * inv_c
                    comp_mean_bg_lum = comp_bg_lum_sum * inv_c
                    comp_mean_chroma = comp_chroma_sum * inv_c
                    comp_mean_bg_chroma = comp_bg_chroma_sum * inv_c

                    ring_d_sum = 0.0
                    ring_lum_sum = 0
                    ring_chroma_sum = 0
                    for ni in ring_list:
                        o = ni * 3
                        rv, gv, bv = gen_r[ni], gen_g[ni], gen_b[ni]
                        br_v, bg_v, bb_v = bg_field_rgb[o], bg_field_rgb[o + 1], bg_field_rgb[o + 2]
                        b_hi = br_v if br_v >= bg_v else bg_v
                        if bb_v > b_hi:
                            b_hi = bb_v
                        b_lo = br_v if br_v <= bg_v else bg_v
                        if bb_v < b_lo:
                            b_lo = bb_v
                        c_bg = b_hi - b_lo
                        c_hi = rv if rv >= gv else gv
                        if bv > c_hi:
                            c_hi = bv
                        c_lo = rv if rv <= gv else gv
                        if bv < c_lo:
                            c_lo = bv
                        ring_chroma_sum += c_hi - c_lo
                        ring_lum_sum += (77 * rv + 150 * gv + 29 * bv) >> 8
                        ring_d_sum += _perceptual_distance(rv, gv, bv, br_v, bg_v, bb_v, c_bg)

                    inv_r = 1.0 / float(len(ring_list))
                    ring_mean_d = ring_d_sum * inv_r
                    ring_mean_lum = ring_lum_sum * inv_r
                    ring_mean_chroma = ring_chroma_sum * inv_r

                    d_con = ring_mean_d - comp_mean_d
                    s_con = ring_mean_chroma - comp_mean_chroma
                    l_gap = (
                        (comp_mean_lum - ring_mean_lum)
                        if comp_mean_bg_lum >= 140.0
                        else (ring_mean_lum - comp_mean_lum)
                    )
                    mean_int = (int_step_sum / float(int_edges)) if int_edges > 0 else 0.0
                    wall_ratio = wall_hits / float(wall_tot)
                    mean_ws = wall_step_sum / float(wall_tot)
                    sides_ok = sum(
                        1 for k in range(4) if side_tot[k] > 0 and side_hits[k] * 2 >= side_tot[k]
                    )

                    mostly_out = outside_seed * 2 >= comp_len
                    is_spec = comp_mean_bg_lum >= 140.0 and (
                        comp_mean_lum >= 246.0
                        or (
                            (not mostly_out or comp_mean_bg_lum >= 236.0)
                            and (
                                comp_mean_lum >= comp_mean_bg_lum - 4.0
                                or bright_cnt * 4 >= comp_len
                            )
                        )
                        or (outside_seed * 4 < comp_len and bright_peak_cnt * 10 >= comp_len)
                    )
                    enclosure_ok = (bg_touch_cnt == 0) or (
                        mostly_out
                        and bg_touch_cnt * 20 <= wall_tot
                        and wall_ratio >= 0.72
                    )

                    # Inside-seed defense-in-depth: require thin-arch proximity & tighter chroma ratio
                    interior_ok = True
                    if outside_seed * 4 < comp_len:
                        cx_m = (cx0 + cx1) >> 1
                        cy_m = (cy0 + cy1) >> 1
                        near_outer_arch = False
                        for sx, sy, dx, dy in (
                            (cx0 - 1, cy_m, -1, 0),
                            (cx1 + 1, cy_m, 1, 0),
                            (cx_m, cy0 - 1, 0, -1),
                            (cx_m, cy1 + 1, 0, 1),
                        ):
                            tx, ty = sx, sy
                            steps = 0
                            while 0 <= tx < width and 0 <= ty < height and steps <= max_arch_px:
                                if not fg_kept_01[ty * width + tx]:
                                    near_outer_arch = True
                                    break
                                tx += dx
                                ty += dy
                                steps += 1
                            if near_outer_arch:
                                break
                        neutral_ok = comp_mean_chroma <= max(44.0, comp_mean_bg_chroma + 38.0)
                        tinted_arch_ok = (
                            comp_mean_chroma <= 78.0
                            and body_ref_c >= 50.0
                            and comp_mean_chroma <= body_ref_c * 0.65
                        )
                        interior_ok = near_outer_arch and (neutral_ok or tinted_arch_ok)

                    if (
                        (not is_spec)
                        and enclosure_ok
                        and interior_ok
                        and mean_int <= 12.0
                        and wall_ratio >= 0.65
                        and sides_ok >= 3
                        and mean_ws >= (22.0 if mostly_out else 28.0)
                        and d_con >= (28.0 if mostly_out else 36.0)
                        and l_gap >= (14.0 if mostly_out else 18.0)
                        and (
                            (ring_mean_chroma >= 35.0 and s_con >= (12.0 if mostly_out else 14.0))
                            or (d_con >= 50.0 and l_gap >= 28.0)
                        )
                    ):
                        for idx_p in comp:
                            out_fg[idx_p] = 0
                        carved_count += comp_len
        pos = cand_01.find(1, pos + 1)

    return bytes(out_fg), carved_count


def extract_object_foreground_rgba(
    layout: ObjectLayoutSpec,
    generated_rgb: bytes,
    *,
    backdrop_rgb: tuple[int, int, int] | None = None,
    min_hole_area: int = 9,
    allow_interior_holes: bool | None = None,
) -> tuple[RgbaImage, int, int]:
    """Extract straight-alpha foreground crop via robust border-seed flood-fill matting.

    Models perimeter border backdrop color, local variance, and smooth studio lighting
    gradients (Coons patch), floods background cleanly from all 4 edges (preventing
    rectangular square cutouts on shaded/tinted SDXL renders), preserves protruding parts
    (cork/neck/handle), gates enclosed interior hole carving to loop/ring/handle/arch/frame/
    openwork objects (`allow_interior_holes`, defaulting to `object_allows_interior_holes(
    material_name=layout.material_name)`), suppresses low-alpha halo wisps (`a < 18 -> 0`),
    and applies exact fixed-point background-color decontamination on all semi-transparent
    boundary pixels (`0 < a < 255`) with strict 0-LSB NumPy/stdlib parity.

    Returns `(extracted_rgba, protruding_pixel_count, carved_hole_pixel_count)`.
    """
    gw, gh = layout.generation_width, layout.generation_height
    n = gw * gh
    if len(generated_rgb) != n * 3:
        raise ValueError(f"generated_rgb length {len(generated_rgb)} != {n * 3}")

    bg = backdrop_rgb if backdrop_rgb is not None else layout.backdrop_rgb
    seed_crop = layout.crop_seed_rgba
    seed_alpha = seed_crop.pixels[3::4]

    if n == 0:
        return RgbaImage(width=gw, height=gh, pixels=b""), 0, 0

    seed_fg_count = n - seed_alpha.count(0)
    if seed_fg_count == 0:
        return RgbaImage(width=gw, height=gh, pixels=b"\x00" * (n * 4)), 0, 0

    # Tiny or full-bleed crops (>85% rough seed coverage) preserve original straight alpha cleanly
    if gw <= 2 or gh <= 2 or (seed_fg_count / float(n)) > 0.85:
        out_fb = compose_output_rgba(seed_crop, generated_rgb)
        return out_fb, 0, 0

    # 1. Sample perimeter border pixels to model backdrop color + local variance + smooth edge field
    model = _model_crop_border_backdrop(generated_rgb, gw, gh, seed_alpha, bg)
    bg_field_rgb = _evaluate_bg_field_rgb(model, gw, gh)

    # 2. Classify background candidates and flood-fill cleanly from all 4 edges
    strict_01, relax_01, step_thresh_int = _compute_field_bg_strict_and_relax_01(
        generated_rgb, bg_field_rgb, gw, gh, model
    )
    if _NP is not None:
        bg_cand_01 = _NP.where(
            (_NP.frombuffer(strict_01, dtype=_NP.uint8) | _NP.frombuffer(relax_01, dtype=_NP.uint8)) > 0,
            _NP.uint8(1),
            _NP.uint8(0),
        ).tobytes()
    else:
        bg_cand_01 = (int.from_bytes(strict_01, "little") | int.from_bytes(relax_01, "little")).to_bytes(n, "little")

    bg_seeds: list[tuple[int, int]] = []
    top_row = bg_cand_01[:gw]
    x = top_row.find(1, 0)
    while x != -1:
        bg_seeds.append((0, x))
        nx = top_row.find(0, x)
        if nx == -1:
            break
        x = top_row.find(1, nx)
    if gh > 1:
        bot_off = (gh - 1) * gw
        bot_row = bg_cand_01[bot_off : bot_off + gw]
        x = bot_row.find(1, 0)
        while x != -1:
            bg_seeds.append((gh - 1, x))
            nx = bot_row.find(0, x)
            if nx == -1:
                break
            x = bot_row.find(1, nx)
    for y in range(1, gh - 1):
        ro = y * gw
        if bg_cand_01[ro]:
            bg_seeds.append((y, 0))
        if gw > 1 and bg_cand_01[ro + gw - 1]:
            bg_seeds.append((y, gw - 1))

    bg_reached_01 = _flood_fill_bg_with_relax_continuity_01(
        strict_01, relax_01, generated_rgb, gw, gh, bg_seeds, step_thresh_int
    )

    # 3. Keep 8-connected foreground components overlapping the rough object core (removes stray corner specks)
    seed_fg_ff = seed_alpha.translate(_NONZERO_TO_FF)
    core_r = max(2, min(8, min(gw, gh) // 16))
    core_ff = _dilate_box_ff_local(seed_fg_ff, gw, gh, core_r)

    if _NP is not None:
        bg_r_arr = _NP.frombuffer(bg_reached_01, dtype=_NP.uint8)
        fg_raw_01 = _NP.where(bg_r_arr == 0, _NP.uint8(1), _NP.uint8(0)).tobytes()
        core_arr = _NP.frombuffer(core_ff, dtype=_NP.uint8) > 0
        seed_2d = ((bg_r_arr == 0) & core_arr).reshape(gh, gw)
        run_starts = seed_2d.copy()
        if gw > 1:
            run_starts[:, 1:] &= ~seed_2d[:, :-1]
        sy_arr, sx_arr = _NP.nonzero(run_starts)
        fg_seeds: list[tuple[int, int]] = list(zip(sy_arr.tolist(), sx_arr.tolist()))
    else:
        all_m = int.from_bytes(b"\xff" * n, "little")
        fg_raw_i = all_m ^ int.from_bytes(bg_reached_01.translate(_NONZERO_TO_FF), "little")
        fg_raw_01 = fg_raw_i.to_bytes(n, "little").translate(_NONZERO_TO_01)
        seed_i = fg_raw_i & int.from_bytes(core_ff, "little")
        fg_seeds = []
        if seed_i:
            seed_b = seed_i.to_bytes(n, "little")
            p = seed_b.find(255, 0)
            while p != -1:
                sy = p // gw
                sx = p - sy * gw
                fg_seeds.append((sy, sx))
                row_end = (sy + 1) * gw
                nxt_z = seed_b.find(0, p + 1, row_end)
                p = seed_b.find(255, row_end) if nxt_z == -1 else seed_b.find(255, nxt_z + 1)

    if fg_seeds:
        fg_kept_01 = _scanline_flood_fill_01(fg_raw_01, gw, gh, fg_seeds, connectivity=8)
    else:
        # Fallback if SDXL slightly shifted a small centered object outside core_ff: keep primary centered component
        gx0, gy0, _, _ = layout.generation_box
        cx_l = layout.centroid[0] - gx0
        cy_l = layout.centroid[1] - gy0
        vis_f = bytearray(n)
        best_comp: list[int] = []
        best_rank = -1.0
        diag = float(max(gw, gh))
        p = fg_raw_01.find(1, 0)
        while p != -1:
            if not vis_f[p]:
                comp: list[int] = []
                stack = [p]
                vis_f[p] = 1
                sx_c = sy_c = 0
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    cy_p = cur // gw
                    cx_p = cur - cy_p * gw
                    sx_c += cx_p
                    sy_c += cy_p
                    for dx in (-1, 0, 1):
                        nx = cx_p + dx
                        if not (0 <= nx < gw):
                            continue
                        for dy in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            ny = cy_p + dy
                            if 0 <= ny < gh:
                                nb = ny * gw + nx
                                if fg_raw_01[nb] and not vis_f[nb]:
                                    vis_f[nb] = 1
                                    stack.append(nb)
                c_len = len(comp)
                d_c = math.hypot((sx_c / float(c_len)) - cx_l, (sy_c / float(c_len)) - cy_l)
                rank = c_len / (1.0 + d_c / max(1.0, diag))
                if rank > best_rank:
                    best_rank = rank
                    best_comp = comp
            p = fg_raw_01.find(1, p + 1)
        if best_comp:
            kept_buf = bytearray(n)
            for idx_p in best_comp:
                kept_buf[idx_p] = 1
            fg_kept_01 = bytes(kept_buf)
        else:
            fg_kept_01 = b"\x00" * n

    # 3b. Peel diffuse colored outer aura/glow and padded-border backdrop washes connected to
    #     outer background, restore bright specular highlights sitting inside concave painted-core
    #     pockets (only from original `bg_reached_01`, never undoing freshly peeled halos/washes),
    #     peel residual outer pale mist halos, and prune any detached outer halo fragments.
    fg_kept_before_peel_01 = fg_kept_01
    fg_after_chroma_01 = _peel_outer_chroma_aura_01(
        fg_kept_01,
        bg_reached_01,
        generated_rgb,
        bg_field_rgb,
        seed_alpha,
        layout.dominant_rgb,
        gw,
        gh,
        model,
    )
    fg_after_wash_01 = _peel_border_backdrop_wash_01(
        fg_after_chroma_01,
        generated_rgb,
        bg_field_rgb,
        seed_alpha,
        layout.dominant_rgb,
        gw,
        gh,
    )
    fg_after_rec_01 = _recover_concave_specular_highlights_01(
        fg_after_wash_01,
        strict_01,
        generated_rgb,
        bg_field_rgb,
        seed_alpha,
        gw,
        gh,
        bg_reached_01=bg_reached_01,
    )
    if fg_after_rec_01 != fg_kept_01:
        if _NP is not None:
            bg_after_chroma_01 = _NP.where(
                (_NP.frombuffer(bg_reached_01, dtype=_NP.uint8) > 0)
                | (_NP.frombuffer(fg_after_rec_01, dtype=_NP.uint8) == 0),
                _NP.uint8(1),
                _NP.uint8(0),
            ).tobytes()
        else:
            all_m_c = int.from_bytes(b"\xff" * n, "little")
            not_fg_c = all_m_c ^ int.from_bytes(fg_after_rec_01.translate(_NONZERO_TO_FF), "little")
            bg_c_i = int.from_bytes(bg_reached_01.translate(_NONZERO_TO_FF), "little") | not_fg_c
            bg_after_chroma_01 = bg_c_i.to_bytes(n, "little").translate(_NONZERO_TO_01)
    else:
        bg_after_chroma_01 = bg_reached_01

    fg_kept_01 = _peel_outer_pale_mist_01(
        fg_after_rec_01,
        bg_after_chroma_01,
        generated_rgb,
        bg_field_rgb,
        gw,
        gh,
        model,
        dominant_rgb=layout.dominant_rgb,
        seed_alpha=seed_alpha,
    )

    if fg_kept_01 != fg_kept_before_peel_01 and fg_seeds:
        if _NP is not None:
            post_fg_arr = _NP.frombuffer(fg_kept_01, dtype=_NP.uint8) > 0
            core_arr_p = _NP.frombuffer(core_ff, dtype=_NP.uint8) > 0
            post_seed_2d = (post_fg_arr & core_arr_p).reshape(gh, gw)
            post_starts = post_seed_2d.copy()
            if gw > 1:
                post_starts[:, 1:] &= ~post_seed_2d[:, :-1]
            psy_arr, psx_arr = _NP.nonzero(post_starts)
            post_seeds: list[tuple[int, int]] = list(zip(psy_arr.tolist(), psx_arr.tolist()))
        else:
            post_seed_i = int.from_bytes(fg_kept_01.translate(_NONZERO_TO_FF), "little") & int.from_bytes(
                core_ff, "little"
            )
            post_seeds = []
            if post_seed_i:
                ps_b = post_seed_i.to_bytes(n, "little")
                p = ps_b.find(255, 0)
                while p != -1:
                    sy = p // gw
                    sx = p - sy * gw
                    post_seeds.append((sy, sx))
                    row_end = (sy + 1) * gw
                    nxt_z = ps_b.find(0, p + 1, row_end)
                    p = ps_b.find(255, row_end) if nxt_z == -1 else ps_b.find(255, nxt_z + 1)
        if post_seeds:
            pruned_01 = _scanline_flood_fill_01(fg_kept_01, gw, gh, post_seeds, connectivity=8)
            if pruned_01.count(1) * 4 >= fg_kept_01.count(1):
                fg_kept_01 = pruned_01

    # 4. Gate interior hole carving to loop/ring/handle/arch/frame/openwork objects so solid/glass
    #    vessels (e.g. potion bottles, crystals) never get their bright translucent centers carved.
    allow_holes = (
        bool(allow_interior_holes)
        if allow_interior_holes is not None
        else object_allows_interior_holes(material_name=layout.material_name)
    )
    if allow_holes:
        fg_final_01, carved_holes = _carve_interior_openings(
            fg_kept_01,
            generated_rgb,
            bg_field_rgb,
            seed_alpha,
            gw,
            gh,
            model,
            min_hole_area=min_hole_area,
        )
    else:
        fg_final_01, carved_holes = fg_kept_01, 0
    fg_final_ff = fg_final_01.translate(_NONZERO_TO_FF)

    # 5. Partition into solid interior foreground (>= 2 px inside) and smooth anti-aliased edge band
    solid_fg_ff = _erode8_ff_local(fg_final_ff, gw, gh, radius=2)
    fg_dil1_ff = _dilate4_ff_local(fg_final_ff, gw, gh)

    if _NP is not None:
        solid_arr = _NP.frombuffer(solid_fg_ff, dtype=_NP.uint8) > 0
        dil1_arr = _NP.frombuffer(fg_dil1_ff, dtype=_NP.uint8) > 0
        suppressed_arr = (_NP.frombuffer(fg_kept_before_peel_01, dtype=_NP.uint8) > 0) & (
            _NP.frombuffer(fg_final_01, dtype=_NP.uint8) == 0
        )
        edge_band_ff = _NP.where(
            dil1_arr & (~solid_arr) & (~suppressed_arr), _NP.uint8(255), _NP.uint8(0)
        ).tobytes()
        gen_arr = _NP.frombuffer(generated_rgb, dtype=_NP.uint8).reshape(n, 3)
        ref_r = bytearray(_NP.where(solid_arr, gen_arr[:, 0], _NP.uint8(0)).tobytes())
        ref_g = bytearray(_NP.where(solid_arr, gen_arr[:, 1], _NP.uint8(0)).tobytes())
        ref_b = bytearray(_NP.where(solid_arr, gen_arr[:, 2], _NP.uint8(0)).tobytes())
        ref_a = bytearray(_NP.where(solid_arr, _NP.uint8(255), _NP.uint8(0)).tobytes())
    else:
        all_m = int.from_bytes(b"\xff" * n, "little")
        solid_i = int.from_bytes(solid_fg_ff, "little")
        suppressed_i = int.from_bytes(fg_kept_before_peel_01.translate(_NONZERO_TO_FF), "little") & (
            all_m ^ int.from_bytes(fg_final_ff, "little")
        )
        edge_i = int.from_bytes(fg_dil1_ff, "little") & (all_m ^ solid_i) & (all_m ^ suppressed_i)
        edge_band_ff = edge_i.to_bytes(n, "little")
        ref_r = bytearray((int.from_bytes(generated_rgb[0::3], "little") & solid_i).to_bytes(n, "little"))
        ref_g = bytearray((int.from_bytes(generated_rgb[1::3], "little") & solid_i).to_bytes(n, "little"))
        ref_b = bytearray((int.from_bytes(generated_rgb[2::3], "little") & solid_i).to_bytes(n, "little"))
        ref_a = bytearray(solid_fg_ff)

    # 6. Anti-dark-halo color-line projection & background decontamination on the boundary band
    gen_r = generated_rgb[0::3]
    gen_g = generated_rgb[1::3]
    gen_b = generated_rgb[2::3]
    nf_r, nf_g, nf_b, nf_valid = _propagate_rgb_outward_local(
        gen_r, gen_g, gen_b, solid_fg_ff, gw, gh, steps=4
    )

    bg_low = max(12.0, min(38.0, 12.0 + 1.8 * model.bg_spread + 1.6 * model.bg_local_var))
    bg_high = max(bg_low + 18.0, min(68.0, bg_low + 24.0 + 1.5 * model.bg_spread))
    noise_floor = max(4.0, 1.5 * model.bg_local_var)
    _N8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1))
    sqrt_fn = math.sqrt

    edge_positions: list[int] = []
    pos = edge_band_ff.find(255, 0)
    while pos != -1:
        edge_positions.append(pos)
        ry = pos // gw
        rx = pos - ry * gw
        in_fg = fg_final_ff[pos] != 0
        pr, pg, pb = gen_r[pos], gen_g[pos], gen_b[pos]
        o3 = pos * 3
        er, eg, eb = bg_field_rgb[o3], bg_field_rgb[o3 + 1], bg_field_rgb[o3 + 2]

        # Fast path: inner boundary pixel identical to unmixed solid_fg stays crisp opaque
        if in_fg and nf_valid[pos] and pr == nf_r[pos] and pg == nf_g[pos] and pb == nf_b[pos]:
            ref_r[pos], ref_g[pos], ref_b[pos], ref_a[pos] = pr, pg, pb, 255
            pos = edge_band_ff.find(255, pos + 1)
            continue

        ux = float(pr - er)
        uy = float(pg - eg)
        uz = float(pb - eb)
        u_sq = ux * ux + uy * uy + uz * uz

        r_bar = 0.5 * (pr + er)
        w_r = 2.0 + r_bar / 256.0
        w_b = 2.0 + (255.0 - r_bar) / 256.0
        p_dist = sqrt_fn((w_r * ux * ux + 4.0 * uy * uy + w_b * uz * uz) / 3.0)
        c_hi = pr if pr >= pg else pg
        if pb > c_hi:
            c_hi = pb
        c_lo = pr if pr <= pg else pg
        if pb < c_lo:
            c_lo = pb
        b_hi = er if er >= eg else eg
        if eb > b_hi:
            b_hi = eb
        b_lo = er if er <= eg else eg
        if eb < b_lo:
            b_lo = eb
        c_diff = (c_hi - c_lo) - (b_hi - b_lo)
        if c_diff > 0:
            p_dist += 0.35 * c_diff

        if (not in_fg) and p_dist <= noise_floor:
            pos = edge_band_ff.find(255, pos + 1)
            continue

        best_fg: tuple[int, int, int] | None = None
        best_v_sq = 0.0
        best_perp_sq = 1e18

        if nf_valid[pos]:
            fr, fg_c, fb = nf_r[pos], nf_g[pos], nf_b[pos]
            vx = float(fr - er)
            vy = float(fg_c - eg)
            vz = float(fb - eb)
            v_sq = vx * vx + vy * vy + vz * vz
            best_fg = (fr, fg_c, fb)
            best_v_sq = v_sq
            if v_sq >= 1.0:
                t = (ux * vx + uy * vy + uz * vz) / v_sq
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                dx_r = ux - t * vx
                dy_r = uy - t * vy
                dz_r = uz - t * vz
                best_perp_sq = dx_r * dx_r + dy_r * dy_r + dz_r * dz_r
            else:
                best_perp_sq = u_sq

        if best_fg is None or best_perp_sq > 900.0:
            for dx, dy in _N8:
                nx = rx + dx
                ny = ry + dy
                if 0 <= nx < gw and 0 <= ny < gh:
                    ni = ny * gw + nx
                    if fg_final_ff[ni]:
                        fr, fg_c, fb = gen_r[ni], gen_g[ni], gen_b[ni]
                        vx = float(fr - er)
                        vy = float(fg_c - eg)
                        vz = float(fb - eb)
                        v_sq = vx * vx + vy * vy + vz * vz
                        if v_sq > u_sq:
                            t = (ux * vx + uy * vy + uz * vz) / v_sq
                            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                            dx_r = ux - t * vx
                            dy_r = uy - t * vy
                            dz_r = uz - t * vz
                            perp_sq = dx_r * dx_r + dy_r * dy_r + dz_r * dz_r
                            if perp_sq < best_perp_sq:
                                best_perp_sq = perp_sq
                                best_v_sq = v_sq
                                best_fg = (fr, fg_c, fb)

        if best_fg is None:
            if in_fg:
                if p_dist >= bg_high:
                    ref_r[pos], ref_g[pos], ref_b[pos], ref_a[pos] = pr, pg, pb, 255
                elif p_dist > bg_low:
                    a_lin = (p_dist - bg_low) / (bg_high - bg_low)
                    av = max(1, min(255, int(round(a_lin * 255.0))))
                    ref_r[pos], ref_g[pos], ref_b[pos], ref_a[pos] = pr, pg, pb, av
            pos = edge_band_ff.find(255, pos + 1)
            continue

        fr, fg_c, fb = best_fg
        if in_fg and (
            u_sq >= best_v_sq * 0.985
            or (best_perp_sq > 52.0 * 52.0 and p_dist > bg_high)
        ):
            ref_r[pos], ref_g[pos], ref_b[pos], ref_a[pos] = pr, pg, pb, 255
            pos = edge_band_ff.find(255, pos + 1)
            continue

        if best_v_sq >= 64.0:
            vx = float(fr - er)
            vy = float(fg_c - eg)
            vz = float(fb - eb)
            a_proj = (ux * vx + uy * vy + uz * vz) / best_v_sq
            a_proj = 0.0 if a_proj < 0.0 else (1.0 if a_proj > 1.0 else a_proj)
            if (not in_fg) and (a_proj < 0.04 or best_perp_sq > 30.0 * 30.0):
                pos = edge_band_ff.find(255, pos + 1)
                continue
            if a_proj < 0.04:
                pos = edge_band_ff.find(255, pos + 1)
                continue
            if a_proj >= 0.992:
                ref_r[pos], ref_g[pos], ref_b[pos], ref_a[pos] = pr, pg, pb, 255
            else:
                av = max(1, min(254, int(round(a_proj * 255.0))))
                ref_r[pos], ref_g[pos], ref_b[pos], ref_a[pos] = pr, pg, pb, av
        else:
            if p_dist > bg_low:
                a_lin = min(1.0, (p_dist - bg_low) / max(1.0, bg_high - bg_low))
                av = max(1, min(255, int(round(a_lin * 255.0))))
                ref_r[pos], ref_g[pos], ref_b[pos], ref_a[pos] = pr, pg, pb, (255 if av >= 250 else av)

        pos = edge_band_ff.find(255, pos + 1)

    # 7. Smooth 1-pass edge-aware bilateral alpha feathering strictly on boundary rim pixels
    #    (never modifies `solid_fg == 255` and never wakes up `(0,0,0,0)` pixels -> 0 dark halo!)
    if edge_positions:
        orig_a = bytes(ref_a)
        for p in edge_positions:
            ca = orig_a[p]
            if ca == 0:
                continue
            y = p // gw
            x = p - y * gw
            pr, pg, pb = gen_r[p], gen_g[p], gen_b[p]
            has_sub = False
            w_sum = 32
            a_sum = ca * 32
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < gw and 0 <= ny < gh:
                    ni = ny * gw + nx
                    na = orig_a[ni]
                    if na < 255:
                        has_sub = True
                    dr = abs(pr - gen_r[ni])
                    dg = abs(pg - gen_g[ni])
                    db = abs(pb - gen_b[ni])
                    md = dr if dr >= dg else dg
                    if db > md:
                        md = db
                    wn = 16 // (1 + (md // 24))
                    if wn > 0:
                        w_sum += wn
                        a_sum += na * wn
            if not has_sub:
                continue
            fa = (a_sum + (w_sum >> 1)) // w_sum
            if fa < _MIN_BOUNDARY_ALPHA:
                ref_r[p] = ref_g[p] = ref_b[p] = ref_a[p] = 0
            else:
                ref_a[p] = 255 if fa > 255 else fa

        # 7b. Low-alpha halo suppression (`a < 18 -> 0`) + exact fixed-point background-color
        #     decontamination `F = clamp((C - (1 - a) * BG) / max(a, 0.20))` on all semi-transparent
        #     boundary pixels (`0 < a < 255`) using final post-feathering alpha (0-LSB NumPy/stdlib parity).
        min_dec_a = _DECONTAM_MIN_ALPHA_U8  # 51 == exact 0.20 * 255
        max_num_floor = 255 * min_dec_a
        half_floor = min_dec_a >> 1
        inv_floor = 255 - min_dec_a
        for p in edge_positions:
            av = ref_a[p]
            if av == 0:
                continue
            if av < _MIN_BOUNDARY_ALPHA:
                ref_r[p] = ref_g[p] = ref_b[p] = ref_a[p] = 0
                continue
            if av >= 255:
                continue
            cr, cg, cb = gen_r[p], gen_g[p], gen_b[p]
            o3 = p * 3
            er, eg, eb = bg_field_rgb[o3], bg_field_rgb[o3 + 1], bg_field_rgb[o3 + 2]
            inv_a = 255 - av
            has_nf = nf_valid[p] != 0
            if av >= min_dec_a:
                max_num = 255 * av
                half_d = av >> 1
                nr = 255 * cr - inv_a * er
                ng = 255 * cg - inv_a * eg
                nb = 255 * cb - inv_a * eb
                ur = 0 if nr <= 0 else (255 if nr >= max_num else (nr + half_d) // av)
                ug = 0 if ng <= 0 else (255 if ng >= max_num else (ng + half_d) // av)
                ub = 0 if nb <= 0 else (255 if nb >= max_num else (nb + half_d) // av)
            elif has_nf:
                rem_a = min_dec_a - av
                nr = 255 * cr - inv_a * er + rem_a * nf_r[p]
                ng = 255 * cg - inv_a * eg + rem_a * nf_g[p]
                nb = 255 * cb - inv_a * eb + rem_a * nf_b[p]
                ur = 0 if nr <= 0 else (255 if nr >= max_num_floor else (nr + half_floor) // min_dec_a)
                ug = 0 if ng <= 0 else (255 if ng >= max_num_floor else (ng + half_floor) // min_dec_a)
                ub = 0 if nb <= 0 else (255 if nb >= max_num_floor else (nb + half_floor) // min_dec_a)
            else:
                nr = 255 * cr - inv_floor * er
                ng = 255 * cg - inv_floor * eg
                nb = 255 * cb - inv_floor * eb
                ur = 0 if nr <= 0 else (255 if nr >= max_num_floor else (nr + half_floor) // min_dec_a)
                ug = 0 if ng <= 0 else (255 if ng >= max_num_floor else (ng + half_floor) // min_dec_a)
                ub = 0 if nb <= 0 else (255 if nb >= max_num_floor else (nb + half_floor) // min_dec_a)

            if has_nf:
                fr, fg_c, fb = nf_r[p], nf_g[p], nf_b[p]
                lum_u = (77 * ur + 150 * ug + 29 * ub) >> 8
                lum_f = (77 * fr + 150 * fg_c + 29 * fb) >> 8
                lum_b = (77 * er + 150 * eg + 29 * eb) >> 8
                lo_lum = lum_f if lum_f <= lum_b else lum_b
                hi_lum = lum_f if lum_f >= lum_b else lum_b
                if lum_u < lo_lum - 18 or lum_u > hi_lum + 18:
                    ur = (ur + 3 * fr + 2) >> 2
                    ug = (ug + 3 * fg_c + 2) >> 2
                    ub = (ub + 3 * fb + 2) >> 2

            ref_r[p] = ur
            ref_g[p] = ug
            ref_b[p] = ub

    # 8. Assemble canonical straight-alpha RGBA (strictly (0,0,0,0) wherever alpha == 0)
    if _NP is not None:
        out_arr = _NP.empty((n, 4), dtype=_NP.uint8)
        a_np = _NP.frombuffer(ref_a, dtype=_NP.uint8)
        nz = a_np > 0
        out_arr[:, 0] = _NP.where(nz, _NP.frombuffer(ref_r, dtype=_NP.uint8), _NP.uint8(0))
        out_arr[:, 1] = _NP.where(nz, _NP.frombuffer(ref_g, dtype=_NP.uint8), _NP.uint8(0))
        out_arr[:, 2] = _NP.where(nz, _NP.frombuffer(ref_b, dtype=_NP.uint8), _NP.uint8(0))
        out_arr[:, 3] = a_np
        extracted = RgbaImage(width=gw, height=gh, pixels=out_arr.tobytes())
        sa_np = _NP.frombuffer(seed_alpha, dtype=_NP.uint8)
        protruding_count = int(_NP.count_nonzero(nz & (sa_np == 0)))
    else:
        a_bytes = bytes(ref_a)
        keep_nz = int.from_bytes(a_bytes.translate(_NONZERO_TO_FF), "little")
        out_px = bytearray(n * 4)
        out_px[0::4] = (int.from_bytes(ref_r, "little") & keep_nz).to_bytes(n, "little")
        out_px[1::4] = (int.from_bytes(ref_g, "little") & keep_nz).to_bytes(n, "little")
        out_px[2::4] = (int.from_bytes(ref_b, "little") & keep_nz).to_bytes(n, "little")
        out_px[3::4] = a_bytes
        extracted = RgbaImage(width=gw, height=gh, pixels=bytes(out_px))
        prot_i = keep_nz & int.from_bytes(seed_alpha.translate(_ZERO_TO_FF), "little")
        protruding_count = prot_i.to_bytes(n, "little").count(255) if prot_i else 0

    return extracted, protruding_count, carved_holes


def apply_hue_preserving_chroma_guard(
    extracted: RgbaImage,
    painted_base_rgb: tuple[int, int, int],
    reference_dominant_rgb: tuple[int, int, int],
    *,
    seed_alpha: bytes | None = None,
    coarse_alpha_mask: bytes | None = None,
    policy: ConflictResolutionPolicy | None = None,
) -> RgbaImage:
    """Gentle luminance-preserving post-transfer chroma guard for conflicting-color references.

    When user-painted base color strongly diverges from `reference_dominant_rgb` AND the
    synthesized core color actually drifted toward the reference hue (e.g. crimson red-ref
    turning a light-blue bottle red), strips the unwanted reference-aligned chroma cast and
    gently pulls midtone chroma back toward `painted_base_rgb` while preserving:
    - 100% of luminance Y (keeps high-frequency texture, engraving, stripes & 3D shading intact)
    - Crisp white specular highlights (`Y >= 244`) & deep shadows (`Y <= 16`)
    - Non-body protruding parts outside `coarse_alpha_mask` / `seed_alpha` (e.g. wooden cork)
    - Canonical `(0, 0, 0, 0)` on transparent pixels & bit-for-bit NumPy/stdlib parity.
    """
    pol = policy or ConflictResolutionPolicy()
    if (
        not pol.enable_post_transfer_chroma_guard
        or pol.base_color_priority != "painted_over_reference"
        or pol.max_chroma_guard_strength <= 0.0
    ):
        return extracted

    w, h = extracted.width, extracted.height
    n = w * h
    if n == 0:
        return extracted

    if _rgb_euclidean_distance(painted_base_rgb, reference_dominant_rgb) < COLOR_CONFLICT_RGB_THRESHOLD:
        return extracted

    pr, pg, pb = painted_base_rgb
    rr, rg, rb = reference_dominant_rgb
    # Only guard when both painted base and reference carry meaningful chromatic hue
    if (max(pr, pg, pb) - min(pr, pg, pb)) < 24 or (max(rr, rg, rb) - min(rr, rg, rb)) < 24:
        return extracted

    y_p = (77 * pr + 150 * pg + 29 * pb) >> 8
    tp_r, tp_g, tp_b = pr - y_p, pg - y_p, pb - y_p
    p_norm = math.sqrt(float(tp_r * tp_r + tp_g * tp_g + tp_b * tp_b))

    y_ref = (77 * rr + 150 * rg + 29 * rb) >> 8
    tr_r, tr_g, tr_b = rr - y_ref, rg - y_ref, rb - y_ref
    r_norm_sq = tr_r * tr_r + tr_g * tr_g + tr_b * tr_b
    r_norm = math.sqrt(float(r_norm_sq))
    if p_norm < 12.0 or r_norm < 12.0:
        return extracted

    # Measure synthesized object's actual core dominant RGB (inside painted body)
    if _NP is not None:
        arr = _NP.frombuffer(extracted.pixels, dtype=_NP.uint8).reshape(n, 4)
        a_arr = arr[:, 3]
        core_m = a_arr >= 128
        if seed_alpha is not None:
            sa_arr = _NP.frombuffer(seed_alpha, dtype=_NP.uint8)
            core_seed = core_m & (sa_arr > 0)
            if bool(core_seed.any()):
                core_m = core_seed
        cnt = int(_NP.count_nonzero(core_m))
        if cnt == 0:
            return extracted
        sub_c = arr[core_m]
        sr = int(sub_c[:, 0].astype(_NP.int64).sum())
        sg = int(sub_c[:, 1].astype(_NP.int64).sum())
        sb = int(sub_c[:, 2].astype(_NP.int64).sum())
    else:
        src_px = extracted.pixels
        sr = sg = sb = cnt = 0
        use_seed = seed_alpha is not None
        for idx_p in range(n):
            o4 = idx_p * 4
            if src_px[o4 + 3] >= 128 and ((not use_seed) or seed_alpha[idx_p] > 0):  # type: ignore[index]
                sr += src_px[o4]
                sg += src_px[o4 + 1]
                sb += src_px[o4 + 2]
                cnt += 1
        if cnt == 0 and use_seed:
            for idx_p in range(n):
                o4 = idx_p * 4
                if src_px[o4 + 3] >= 128:
                    sr += src_px[o4]
                    sg += src_px[o4 + 1]
                    sb += src_px[o4 + 2]
                    cnt += 1
        if cnt == 0:
            return extracted

    half_c = cnt >> 1
    mr = (sr + half_c) // cnt
    mg = (sg + half_c) // cnt
    mb = (sb + half_c) // cnt

    y_m = (77 * mr + 150 * mg + 29 * mb) >> 8
    mc_r, mc_g, mc_b = mr - y_m, mg - y_m, mb - y_m
    m_norm = math.sqrt(float(mc_r * mc_r + mc_g * mc_g + mc_b * mc_b))

    cos_paint = (
        float(mc_r * tp_r + mc_g * tp_g + mc_b * tp_b) / (m_norm * p_norm)
        if m_norm >= 4.0
        else 0.0
    )
    cos_ref = (
        float(mc_r * tr_r + mc_g * tr_g + mc_b * tr_b) / (m_norm * r_norm)
        if m_norm >= 4.0
        else 0.0
    )
    d_paint = _rgb_euclidean_distance((mr, mg, mb), painted_base_rgb)
    d_ref = _rgb_euclidean_distance((mr, mg, mb), reference_dominant_rgb)

    # No-op when synthesized object already matches the user's painted hue cleanly!
    if cos_paint >= 0.70 and d_paint < d_ref * 0.75:
        return extracted

    drift = max(0.0, min(1.0, (0.75 - cos_paint) / 1.40))
    ref_pull = max(0.0, min(1.0, (cos_ref + 0.10) / 0.90))
    base_strength = min(
        pol.max_chroma_guard_strength,
        (0.30 + 0.45 * drift + 0.12 * ref_pull) * pol.reference_color_suppression,
    )
    s_paint_q = max(0, min(256, int(round(base_strength * 256.0))))
    s_ref_q = max(0, min(256, int(round(min(0.90, base_strength * 1.25) * 256.0))))
    if s_paint_q == 0 and s_ref_q == 0:
        return extracted

    if _NP is not None:
        arr = _NP.frombuffer(extracted.pixels, dtype=_NP.uint8).reshape(n, 4).copy()
        a_arr = arr[:, 3]
        nz = a_arr > 0
        if not bool(nz.any()):
            return extracted

        if coarse_alpha_mask is not None and seed_alpha is not None:
            env = _NP.maximum(
                _NP.frombuffer(coarse_alpha_mask, dtype=_NP.uint8),
                _NP.where(_NP.frombuffer(seed_alpha, dtype=_NP.uint8) > 0, _NP.uint8(255), _NP.uint8(0)),
            )
        elif coarse_alpha_mask is not None:
            env = _NP.frombuffer(coarse_alpha_mask, dtype=_NP.uint8)
        elif seed_alpha is not None:
            env = _NP.where(_NP.frombuffer(seed_alpha, dtype=_NP.uint8) > 0, _NP.uint8(255), _NP.uint8(0))
        else:
            env = _NP.full(n, 255, dtype=_NP.uint8)

        active = nz & (env > 0)
        if not bool(active.any()):
            return extracted

        sub = arr[active].astype(_NP.int64)
        env_s = env[active].astype(_NP.int64)
        r_v = sub[:, 0]
        g_v = sub[:, 1]
        b_v = sub[:, 2]
        yv = (77 * r_v + 150 * g_v + 29 * b_v) >> 8

        lum_w = _NP.zeros_like(yv)
        mid = (yv >= 56) & (yv <= 204)
        low_ramp = (yv > 16) & (yv < 56)
        hi_ramp = (yv > 204) & (yv < 244)
        lum_w[mid] = 256
        lum_w[low_ramp] = ((yv[low_ramp] - 16) * 256) // 40
        lum_w[hi_ramp] = ((244 - yv[hi_ramp]) * 256) // 40

        eff_q = (lum_w * env_s + 127) // 255
        cr = r_v - yv
        cg = g_v - yv
        cb = b_v - yv

        if r_norm_sq >= 64 and s_ref_q > 0:
            dot_ref = cr * tr_r + cg * tr_g + cb * tr_b
            pos_ref = dot_ref > 0
            if bool(pos_ref.any()):
                eff_ref_q = (s_ref_q * eff_q + 128) >> 8
                denom = r_norm_sq * 256
                cr = _NP.where(pos_ref, cr - ((dot_ref * tr_r * eff_ref_q) // denom), cr)
                cg = _NP.where(pos_ref, cg - ((dot_ref * tr_g * eff_ref_q) // denom), cg)
                cb = _NP.where(pos_ref, cb - ((dot_ref * tr_b * eff_ref_q) // denom), cb)

        eff_p_q = (s_paint_q * eff_q + 128) >> 8
        inv_p_q = 256 - eff_p_q
        nr = _NP.clip(yv + ((cr * inv_p_q + tp_r * eff_p_q + 128) >> 8), 0, 255).astype(_NP.uint8)
        ng = _NP.clip(yv + ((cg * inv_p_q + tp_g * eff_p_q + 128) >> 8), 0, 255).astype(_NP.uint8)
        nb = _NP.clip(yv + ((cb * inv_p_q + tp_b * eff_p_q + 128) >> 8), 0, 255).astype(_NP.uint8)

        arr[active, 0] = nr
        arr[active, 1] = ng
        arr[active, 2] = nb
        return RgbaImage(width=w, height=h, pixels=arr.tobytes())

    # Pure-Python stdlib path (exact bit-for-bit int64 arithmetic parity with NumPy path)
    out = bytearray(extracted.pixels)
    has_ca = coarse_alpha_mask is not None
    has_sa = seed_alpha is not None
    denom = r_norm_sq * 256

    for idx_p in range(n):
        o4 = idx_p * 4
        if out[o4 + 3] == 0:
            continue
        if has_ca and has_sa:
            sa_v = 255 if seed_alpha[idx_p] > 0 else 0  # type: ignore[index]
            ca_v = coarse_alpha_mask[idx_p]  # type: ignore[index]
            env_v = ca_v if ca_v >= sa_v else sa_v
        elif has_ca:
            env_v = coarse_alpha_mask[idx_p]  # type: ignore[index]
        elif has_sa:
            env_v = 255 if seed_alpha[idx_p] > 0 else 0  # type: ignore[index]
        else:
            env_v = 255
        if env_v == 0:
            continue

        rv, gv, bv = out[o4], out[o4 + 1], out[o4 + 2]
        yv = (77 * rv + 150 * gv + 29 * bv) >> 8
        if yv <= 16 or yv >= 244:
            continue
        if yv < 56:
            lum_w = ((yv - 16) * 256) // 40
        elif yv <= 204:
            lum_w = 256
        else:
            lum_w = ((244 - yv) * 256) // 40

        eff_q = (lum_w * env_v + 127) // 255
        cr = rv - yv
        cg = gv - yv
        cb = bv - yv

        if r_norm_sq >= 64 and s_ref_q > 0:
            dot_ref = cr * tr_r + cg * tr_g + cb * tr_b
            if dot_ref > 0:
                eff_ref_q = (s_ref_q * eff_q + 128) >> 8
                cr = cr - ((dot_ref * tr_r * eff_ref_q) // denom)
                cg = cg - ((dot_ref * tr_g * eff_ref_q) // denom)
                cb = cb - ((dot_ref * tr_b * eff_ref_q) // denom)

        eff_p_q = (s_paint_q * eff_q + 128) >> 8
        inv_p_q = 256 - eff_p_q
        nr = yv + ((cr * inv_p_q + tp_r * eff_p_q + 128) >> 8)
        ng = yv + ((cg * inv_p_q + tp_g * eff_p_q + 128) >> 8)
        nb = yv + ((cb * inv_p_q + tp_b * eff_p_q + 128) >> 8)
        out[o4] = 0 if nr < 0 else (255 if nr > 255 else nr)
        out[o4 + 1] = 0 if ng < 0 else (255 if ng > 255 else ng)
        out[o4 + 2] = 0 if nb < 0 else (255 if nb > 255 else nb)

    return RgbaImage(width=w, height=h, pixels=bytes(out))


def _source_over_pixel(
    dst_r: int,
    dst_g: int,
    dst_b: int,
    dst_a: int,
    src_r: int,
    src_g: int,
    src_b: int,
    src_a: int,
) -> tuple[int, int, int, int]:
    """Exact straight-alpha Porter-Duff source-over compositing."""
    if src_a <= 0:
        return (dst_r, dst_g, dst_b, dst_a)
    if src_a >= 255 or dst_a <= 0:
        return (src_r, src_g, src_b, src_a)
    inv_sa = 255 - src_a
    # Exact scaled weights: w_src = src_a * 255, w_dst = dst_a * (255 - src_a)
    w_src = src_a * 255
    w_dst = dst_a * inv_sa
    w_out = w_src + w_dst
    out_a = (w_out + 127) // 255
    if out_a <= 0 or w_out <= 0:
        return (0, 0, 0, 0)
    half = w_out >> 1
    out_r = (src_r * w_src + dst_r * w_dst + half) // w_out
    out_g = (src_g * w_src + dst_g * w_dst + half) // w_out
    out_b = (src_b * w_src + dst_b * w_dst + half) // w_out
    return (
        255 if out_r > 255 else out_r,
        255 if out_g > 255 else out_g,
        255 if out_b > 255 else out_b,
        255 if out_a > 255 else out_a,
    )


def _apply_region_mask_strict(
    original: RgbaImage,
    candidate: RgbaImage,
    region_mask_weights: bytes,
) -> RgbaImage:
    """Enforce exact 0-pixel invariance where `rw == 0` and clean straight-alpha blend on `0 < rw < 255`."""
    w, h = original.width, original.height
    n = w * h
    rm_b = bytes(region_mask_weights) if not isinstance(region_mask_weights, bytes) else region_mask_weights

    if _NP is not None:
        orig_arr = _NP.frombuffer(original.pixels, dtype=_NP.uint8).reshape(n, 4)
        cand_arr = _NP.frombuffer(candidate.pixels, dtype=_NP.uint8).reshape(n, 4)
        rw = _NP.frombuffer(rm_b, dtype=_NP.uint8)
        out = orig_arr.copy()
        full = rw == 255
        out[full] = cand_arr[full]
        semi = (rw > 0) & (rw < 255)
        if bool(semi.any()):
            rw_s = rw[semi].astype(_NP.int32)
            inv_s = 255 - rw_s
            oa = orig_arr[semi, 3].astype(_NP.int32)
            ca = cand_arr[semi, 3].astype(_NP.int32)
            ao = (oa * inv_s + ca * rw_s + 127) // 255
            wo = oa * inv_s
            wc = ca * rw_s
            wt = wo + wc
            safe_wt = _NP.where(wt > 0, wt, 1)[:, None]
            rgb = (
                orig_arr[semi, :3].astype(_NP.int32) * wo[:, None]
                + cand_arr[semi, :3].astype(_NP.int32) * wc[:, None]
                + (safe_wt >> 1)
            ) // safe_wt
            nz = ao > 0
            out[semi, :3] = _NP.where(nz[:, None], rgb.astype(_NP.uint8), _NP.uint8(0))
            out[semi, 3] = ao.astype(_NP.uint8)
        # Canonical (0,0,0,0) on all A == 0
        out[out[:, 3] == 0] = 0
        return RgbaImage(width=w, height=h, pixels=out.tobytes())

    orig_px = original.pixels
    cand_px = candidate.pixels
    rw_0_i = int.from_bytes(rm_b.translate(_ZERO_TO_FF), "little")
    rw_255_i = int.from_bytes(rm_b.translate(_EQ255_TO_FF), "little")

    out_chs = []
    for c in range(4):
        och = orig_px[c::4]
        cch = cand_px[c::4]
        merged = ((int.from_bytes(och, "little") & rw_0_i) | (int.from_bytes(cch, "little") & rw_255_i)).to_bytes(
            n, "little"
        )
        out_chs.append(bytearray(merged))

    out_r, out_g, out_b, out_a = out_chs
    semi_ff = rm_b.translate(_SEMI_1_TO_254)
    p = semi_ff.find(255, 0)
    while p != -1:
        rv = rm_b[p]
        inv = 255 - rv
        o4 = p * 4
        oa_v = orig_px[o4 + 3]
        ca_v = cand_px[o4 + 3]
        ao = (oa_v * inv + ca_v * rv + 127) // 255
        if ao == 0:
            out_r[p] = out_g[p] = out_b[p] = out_a[p] = 0
        else:
            wo = oa_v * inv
            wc = ca_v * rv
            wt = wo + wc
            if wt > 0:
                half = wt >> 1
                out_r[p] = (orig_px[o4] * wo + cand_px[o4] * wc + half) // wt
                out_g[p] = (orig_px[o4 + 1] * wo + cand_px[o4 + 1] * wc + half) // wt
                out_b[p] = (orig_px[o4 + 2] * wo + cand_px[o4 + 2] * wc + half) // wt
            out_a[p] = ao
        p = semi_ff.find(255, p + 1)

    keep_nz = int.from_bytes(bytes(out_a).translate(_NONZERO_TO_FF), "little")
    out_px = bytearray(n * 4)
    out_px[0::4] = (int.from_bytes(out_r, "little") & keep_nz).to_bytes(n, "little")
    out_px[1::4] = (int.from_bytes(out_g, "little") & keep_nz).to_bytes(n, "little")
    out_px[2::4] = (int.from_bytes(out_b, "little") & keep_nz).to_bytes(n, "little")
    out_px[3::4] = out_a
    return RgbaImage(width=w, height=h, pixels=bytes(out_px))


def compose_object_synthesis_results(
    base_image: RgbaImage,
    plan: ObjectSynthesisPlan,
    object_results: Mapping[str, ObjectSynthesisResult] | Sequence[ObjectSynthesisResult],
    *,
    confirmed_image: RgbaImage | None = None,
    protected_material_masks: Mapping[str, bytes] | None = None,
    region_mask_weights: bytes | None = None,
    z_order: Sequence[str] | None = None,
    isolate_sibling_footprints: bool = True,
) -> ComposedSynthesisOutput:
    """Step 3: Composite isolated per-object synthesis crops into full canvas coordinates.

    Strict Safety Invariants:
    1. Protruding parts (bottle neck, cork stopper) outside the rough blob are preserved
       with anti-aliased straight alpha.
    2. Interior handle holes outside the rough core are carved cleanly to `(0,0,0,0)`,
       while interior bright highlights inside the rough core stay opaque (0 Swiss-cheese).
    3. Pixels outside `region_mask_weights` (`rw == 0`): **0 changed pixels** (exact byte
       match with `starting_canvas`).
    4. Protected / non-dirty confirmed sibling objects: **0 changed pixels** (exact byte
       match with `starting_canvas`), even if a dirty object's padded generation box
       overlaps them!
    5. When `isolate_sibling_footprints=True`, active dirty objects cannot overwrite
       another sibling object's own footprint, preventing adjacent same-color bleed.
    6. Every `A == 0` pixel is canonical `(0, 0, 0, 0)`, with bit-for-bit NumPy/stdlib parity.
    """
    w, h = base_image.width, base_image.height
    n = w * h
    if w != plan.canvas_width or h != plan.canvas_height:
        raise ValueError(
            f"base_image dimensions ({w}x{h}) do not match plan ({plan.canvas_width}x{plan.canvas_height})"
        )
    if confirmed_image is not None and (confirmed_image.width != w or confirmed_image.height != h):
        raise ValueError("confirmed_image dimensions do not match base_image")
    if region_mask_weights is not None and len(region_mask_weights) != n:
        raise ValueError(f"region_mask_weights length {len(region_mask_weights)} != {n}")

    results_map: dict[str, ObjectSynthesisResult]
    if isinstance(object_results, Mapping):
        results_map = dict(object_results)
    else:
        results_map = {r.material_id: r for r in object_results}

    starting_canvas = (confirmed_image if confirmed_image is not None else base_image).normalize_transparent()

    # Build strict protection mask covering all non-dirty items (+ their confirmed protruding parts)
    # and any explicit protected masks, using fast C-level byte bitmasks.
    protected_i = 0
    protected_ids: list[str] = []
    dirty_orig_i = 0
    for item in plan.items:
        if item.is_dirty and item.material_id in results_map:
            dirty_orig_i |= int.from_bytes(item.layout.active_mask_weights.translate(_NONZERO_TO_FF), "little")

    all_ones = int.from_bytes(b"\xff" * n, "little")
    not_dirty_orig_i = all_ones ^ dirty_orig_i
    start_alpha_ff = starting_canvas.pixels[3::4].translate(_NONZERO_TO_FF)

    for item in plan.items:
        if not item.is_dirty or item.material_id not in results_map:
            protected_ids.append(item.material_id)
            protected_i |= int.from_bytes(item.layout.active_mask_weights.translate(_NONZERO_TO_FF), "little")
            # When confirmed_image is provided, also protect previously confirmed protruding parts
            # inside the protected object's generation_box (excluding dirty objects' own rough masks).
            if confirmed_image is not None:
                gx0, gy0, gx1, gy1 = item.layout.generation_box
                box_buf = bytearray(n)
                row_ff = b"\xff" * (gx1 - gx0)
                for by in range(gy0, gy1):
                    off_b = by * w + gx0
                    box_buf[off_b : off_b + (gx1 - gx0)] = row_ff
                box_i = int.from_bytes(box_buf, "little")
                protected_i |= box_i & int.from_bytes(start_alpha_ff, "little") & not_dirty_orig_i

    if protected_material_masks is not None:
        for mid, pm in protected_material_masks.items():
            if len(pm) != n:
                raise ValueError(f"protected mask '{mid}' length {len(pm)} != {n}")
            if mid not in protected_ids:
                protected_ids.append(mid)
            pm_b = bytes(pm) if not isinstance(pm, bytes) else pm
            protected_i |= int.from_bytes(pm_b.translate(_NONZERO_TO_FF), "little")

    protected_mask = protected_i.to_bytes(n, "little")

    # Determine deterministic compositing z-order of dirty items with available results
    item_by_id = {it.material_id: it for it in plan.items}
    if z_order is not None:
        ordered_ids = [
            mid for mid in z_order if mid in item_by_id and item_by_id[mid].is_dirty and mid in results_map
        ]
        for it in plan.items:
            if it.is_dirty and it.material_id in results_map and it.material_id not in ordered_ids:
                ordered_ids.append(it.material_id)
    else:
        ordered_ids = [
            it.material_id for it in plan.items if it.is_dirty and it.material_id in results_map
        ]

    # Step 3a: Extract straight-alpha crops for all dirty items
    extracted_objects: dict[str, RgbaImage] = {}
    protruding_counts: dict[str, int] = {}
    hole_counts: dict[str, int] = {}

    for mid in ordered_ids:
        item = item_by_id[mid]
        res = results_map[mid]
        gw, gh = item.layout.generation_width, item.layout.generation_height
        if res.generated_rgba is not None:
            if res.generated_rgba.width != gw or res.generated_rgba.height != gh:
                raise ValueError(
                    f"Result '{mid}' generated_rgba ({res.generated_rgba.width}x{res.generated_rgba.height}) "
                    f"does not match generation_box ({gw}x{gh})"
                )
            ext = res.generated_rgba.normalize_transparent()
            sa = item.layout.crop_seed_rgba.pixels[3::4]
            ea = ext.pixels[3::4]
            prot = sum(1 for a_e, a_s in zip(ea, sa) if a_e > 0 and a_s == 0)
            extracted_objects[mid] = ext
            protruding_counts[mid] = prot
            hole_counts[mid] = 0
        elif res.generated_rgb is not None:
            if len(res.generated_rgb) != gw * gh * 3:
                raise ValueError(
                    f"Result '{mid}' generated_rgb length {len(res.generated_rgb)} != {gw * gh * 3}"
                )
            ext, prot, holes = extract_object_foreground_rgba(
                item.layout,
                res.generated_rgb,
                backdrop_rgb=res.backdrop_rgb or item.layout.backdrop_rgb,
                allow_interior_holes=object_allows_interior_holes(
                    material_name=item.material_name,
                    raw_prompt=item.raw_prompt,
                    positive_prompt=item.positive_prompt,
                ),
            )
            if (
                item.has_reference_color_conflict
                and item.reference_dominant_rgb is not None
                and plan.conflict_policy.base_color_priority == "painted_over_reference"
                and plan.conflict_policy.enable_post_transfer_chroma_guard
            ):
                ext = apply_hue_preserving_chroma_guard(
                    ext,
                    item.layout.dominant_rgb,
                    item.reference_dominant_rgb,
                    seed_alpha=item.layout.crop_seed_rgba.pixels[3::4],
                    coarse_alpha_mask=item.layout.coarse_alpha_mask,
                    policy=plan.conflict_policy,
                )
            extracted_objects[mid] = ext
            protruding_counts[mid] = prot
            hole_counts[mid] = holes
        else:
            raise ValueError(f"ObjectSynthesisResult for '{mid}' must provide generated_rgb or generated_rgba")

    # Step 3b: Prepare working canvas — clear ONLY dirty objects' old rough footprints
    # (never clearing protected pixels!) so old rough brush bumps never linger behind refined shapes.
    clear_i = dirty_orig_i & (all_ones ^ protected_i)
    keep_start_i = all_ones ^ clear_i
    start_px = starting_canvas.pixels
    work = bytearray(n * 4)
    if clear_i == 0:
        work[:] = start_px
    else:
        for c in range(4):
            work[c::4] = (int.from_bytes(start_px[c::4], "little") & keep_start_i).to_bytes(n, "little")

    # Pre-index all sibling active masks so dirty object A never bleeds into sibling B's core footprint
    sibling_masks = {it.material_id: it.layout.active_mask_weights for it in plan.items}

    # Step 3c: Composite each dirty object's extracted foreground back into exact canvas coordinates
    for mid in ordered_ids:
        item = item_by_id[mid]
        ext = extracted_objects[mid]
        gx0, gy0, gx1, gy1 = item.layout.generation_box
        gw = gx1 - gx0
        gh = gy1 - gy0
        ext_px = ext.pixels
        other_masks = (
            [msk for omid, msk in sibling_masks.items() if omid != mid]
            if isolate_sibling_footprints
            else []
        )

        for ly in range(gh):
            cy = gy0 + ly
            canvas_row = cy * w
            crop_row = ly * gw
            for lx in range(gw):
                co4 = (crop_row + lx) * 4
                sa = ext_px[co4 + 3]
                if sa == 0:
                    continue
                cx = gx0 + lx
                c_idx = canvas_row + cx
                if protected_mask[c_idx] > 0:
                    continue
                if other_masks and any(om[c_idx] > 0 for om in other_masks):
                    continue
                dst4 = c_idx * 4
                out_r, out_g, out_b, out_a = _source_over_pixel(
                    work[dst4],
                    work[dst4 + 1],
                    work[dst4 + 2],
                    work[dst4 + 3],
                    ext_px[co4],
                    ext_px[co4 + 1],
                    ext_px[co4 + 2],
                    sa,
                )
                work[dst4] = out_r
                work[dst4 + 1] = out_g
                work[dst4 + 2] = out_b
                work[dst4 + 3] = out_a

    # Step 3d: Strictly restore protected pixels from starting_canvas (guaranteed 0 changed pixels)
    if protected_i != 0:
        not_prot_i = all_ones ^ protected_i
        for c in range(4):
            cur_c = int.from_bytes(work[c::4], "little")
            st_c = int.from_bytes(start_px[c::4], "little")
            work[c::4] = ((cur_c & not_prot_i) | (st_c & protected_i)).to_bytes(n, "little")

    candidate = RgbaImage(width=w, height=h, pixels=bytes(work)).normalize_transparent()

    # Step 3e: Enforce strict 0-pixel invariance outside region_mask_weights
    if region_mask_weights is not None:
        final_img = _apply_region_mask_strict(starting_canvas, candidate, region_mask_weights)
    else:
        final_img = candidate

    applied_settings: dict[str, Any] = {
        "synthesis_strategy": "isolated_coarse_layout_per_object",
        "mode": plan.mode,
        "composited_material_ids": list(ordered_ids),
        "protected_material_ids": list(protected_ids),
        "protruding_pixel_counts": dict(protruding_counts),
        "carved_hole_pixel_counts": dict(hole_counts),
        "guidance_config": plan.guidance_config.to_dict(),
        "conflict_policy": plan.conflict_policy.to_dict(),
        "region_mask_applied": region_mask_weights is not None,
        "fingerprints": dict(plan.fingerprints),
    }
    return ComposedSynthesisOutput(
        image=final_img,
        extracted_objects=extracted_objects,
        composited_material_ids=tuple(ordered_ids),
        protected_material_ids=tuple(protected_ids),
        protruding_pixel_counts=protruding_counts,
        carved_hole_pixel_counts=hole_counts,
        applied_settings=applied_settings,
    )


# ---------------------------------------------------------------------------
# Reference-pattern analysis & CPU Stub + lazy Diffusers object synthesizers
# ---------------------------------------------------------------------------


def _classify_reference_pattern(ref_image: RgbaImage | None) -> tuple[str, int]:
    """Deterministically analyze an optional per-material reference image for texture/ornament cues.

    Detects vertical stripes vs horizontal stripes vs floral/radial ornament vs general texture
    purely from spatial gradients and pixel statistics (zero ML dependencies).
    """
    if ref_image is None:
        return "none", 0
    w, h = ref_image.width, ref_image.height
    px = ref_image.pixels
    # Compute horizontal vs vertical luminance gradient energy
    gx_sum = 0
    gy_sum = 0
    step = max(1, min(w, h) // 32)
    for y in range(0, h - 1, step):
        row = y * w
        for x in range(0, w - 1, step):
            o = (row + x) * 4
            ox = (row + x + 1) * 4
            oy = (row + w + x) * 4
            l0 = (77 * px[o] + 150 * px[o + 1] + 29 * px[o + 2]) >> 8
            lx = (77 * px[ox] + 150 * px[ox + 1] + 29 * px[ox + 2]) >> 8
            ly = (77 * px[oy] + 150 * px[oy + 1] + 29 * px[oy + 2]) >> 8
            gx_sum += abs(lx - l0)
            gy_sum += abs(ly - l0)

    digest = int.from_bytes(hashlib.sha256(px[: min(len(px), 4096)]).digest()[:4], "little")
    if gx_sum > int(gy_sum * 1.6) + 20:
        return "vertical_stripes", digest
    if gy_sum > int(gx_sum * 1.6) + 20:
        return "horizontal_stripes", digest
    if gx_sum + gy_sum > 40:
        return "floral_ornament", digest
    return "subtle_texture", digest


def _classify_object_archetype(positive_prompt: str) -> str:
    low = positive_prompt.lower()
    if any(k in low for k in ("potion bottle", "bottle", "vial", "cork stopper", "flask")):
        return "potion_bottle"
    if any(k in low for k in ("hexagonal", "crystal", "prism", "gemstone", "quartz")):
        return "hex_crystal"
    if any(k in low for k in ("mug", "teacup", "cup", "handle loop", "side handle")):
        return "handled_mug"
    return "stylized_prop"


def _render_procedural_object_rgb(
    item: ObjectSynthesisItem,
    *,
    seed: int,
    mode: str,
) -> bytes:
    """Render deterministic prompt+reference-driven procedural object on `layout.backdrop_rgb`.

    Used by `StubLayoutObjectSynthesizer` for CPU dry-run & contract verification (NOT real GPU
    image quality):
    - Uses ONLY `(cx, cy)`, `(rx, ry)`, `dominant_rgb` (never copies jagged rough contour!).
    - Renders distinct geometry per prompt archetype (corked round bottle with protruding neck,
      faceted hexagonal prism crystal, or ceramic mug with protruding handle & open loop hole).
    - Applies per-material reference pattern (`floral_ornament` vs `vertical_stripes`) and
      deliberately tests conflicting-color reference tinting so `blend_coarse_color_guidance`
      demonstrably enforces painted base color priority!
    """
    layout = item.layout
    gw, gh = layout.generation_width, layout.generation_height
    gx0, gy0, _, _ = layout.generation_box
    cx = layout.centroid[0] - gx0
    cy = layout.centroid[1] - gy0
    rx, ry = layout.spread
    base_r = max(6.0, 0.5 * (rx + ry))
    bg_r, bg_g, bg_b = layout.backdrop_rgb

    archetype = _classify_object_archetype(item.positive_prompt)
    pattern, ref_hash = _classify_reference_pattern(
        item.reference_image.image if item.reference_image is not None else None
    )
    seed_h = hashlib.sha256(f"{seed}|{mode}|{item.material_id}|{item.positive_prompt}".encode("utf-8")).digest()
    seed_phase = (seed_h[0] / 255.0) * 0.45
    detail_gain = 1.0 if mode == "finish" else 0.78

    # Start with base color; if a conflicting-color ref photo exists, simulate mild raw ref tint
    # BEFORE early coarse-color guidance pulls it back to the user's painted base color!
    dr, dg, db = layout.dominant_rgb
    if item.reference_dominant_rgb is not None and item.effective_reference_weight > 0.0:
        rr, rg, rb = item.reference_dominant_rgb
        tint = 0.35 * item.effective_reference_weight
        base_col = (
            int(round(dr * (1.0 - tint) + rr * tint)),
            int(round(dg * (1.0 - tint) + rg * tint)),
            int(round(db * (1.0 - tint) + rb * tint)),
        )
    else:
        base_col = (dr, dg, db)

    out = bytearray(bytes(layout.backdrop_rgb) * (gw * gh))

    def _clamp(v: float) -> int:
        iv = int(round(v))
        return 0 if iv < 0 else (255 if iv > 255 else iv)

    def _blend_px(x: int, y: int, r: int, g: int, b: int, alpha_f: float) -> None:
        if not (0 <= x < gw and 0 <= y < gh) or alpha_f <= 0.0:
            return
        o = (y * gw + x) * 3
        if alpha_f >= 1.0:
            out[o], out[o + 1], out[o + 2] = r, g, b
        else:
            a = int(round(alpha_f * 255.0))
            inv = 255 - a
            out[o] = (r * a + out[o] * inv + 127) // 255
            out[o + 1] = (g * a + out[o + 1] * inv + 127) // 255
            out[o + 2] = (b * a + out[o + 2] * inv + 127) // 255

    def _apply_ornament(nx: float, ny: float, r: float, g: float, b: float) -> tuple[int, int, int]:
        if pattern == "vertical_stripes":
            wave = math.sin((nx * 6.0 + seed_phase) * math.pi)
            stripe = 1.0 + (0.28 * detail_gain if wave > 0.15 else -0.22 * detail_gain)
            return _clamp(r * stripe), _clamp(g * stripe), _clamp(b * stripe)
        if pattern == "horizontal_stripes":
            wave = math.sin((ny * 6.0 + seed_phase) * math.pi)
            stripe = 1.0 + (0.26 * detail_gain if wave > 0.15 else -0.20 * detail_gain)
            return _clamp(r * stripe), _clamp(g * stripe), _clamp(b * stripe)
        if pattern == "floral_ornament":
            ang = math.atan2(ny, nx)
            rad = math.hypot(nx, ny)
            petals = math.cos(5.0 * ang + seed_phase) * math.sin(rad * 7.0)
            if petals > 0.35:
                boost = 44.0 * detail_gain
                return _clamp(r + boost * 0.9), _clamp(g + boost * 0.75), _clamp(b + boost * 0.4)
            if petals < -0.45:
                return _clamp(r * 0.80), _clamp(g * 0.84), _clamp(b * 0.88)
        elif pattern == "subtle_texture":
            n_val = math.sin((nx * 9.0 + ny * 7.0 + (ref_hash & 15)) * 1.3) * 14.0 * detail_gain
            return _clamp(r + n_val), _clamp(g + n_val), _clamp(b + n_val)
        return _clamp(r), _clamp(g), _clamp(b)

    if archetype == "potion_bottle":
        body_r = max(6.0, base_r * 0.94)
        neck_w = max(3.5, body_r * 0.28)
        neck_top = cy - body_r * 1.34
        neck_bot = cy - body_r * 0.78
        cork_w = max(3.0, neck_w * 0.86)
        cork_top = cy - body_r * 1.56
        cork_bot = neck_top + body_r * 0.12

        for y in range(gh):
            dy = (y + 0.5) - cy
            for x in range(gw):
                dx = (x + 0.5) - cx
                # 1. Protruding wooden cork stopper (grows OUTSIDE original rough circle!)
                if cork_top - 1.5 <= y + 0.5 <= cork_bot + 1.5 and abs(dx) <= cork_w + 1.5:
                    sdf_c = max(abs(dx) - cork_w, (cork_top - (y + 0.5)), ((y + 0.5) - cork_bot))
                    if sdf_c < 1.0:
                        af = 1.0 if sdf_c <= -0.5 else max(0.0, (1.0 - sdf_c) / 1.5)
                        shade = 0.88 + 0.18 * (1.0 - (dx / max(1.0, cork_w)) * 0.5)
                        _blend_px(x, y, _clamp(178 * shade), _clamp(132 * shade), _clamp(88 * shade), af)
                        continue
                # 2. Protruding glass bottle neck + lip collar
                if neck_top - 1.5 <= y + 0.5 <= neck_bot + 2.0:
                    collar = 1.24 if abs((y + 0.5) - neck_top) <= max(2.0, body_r * 0.08) else 1.0
                    eff_nw = neck_w * collar
                    sdf_n = max(abs(dx) - eff_nw, (neck_top - (y + 0.5)), ((y + 0.5) - neck_bot))
                    if sdf_n < 1.0:
                        af = 1.0 if sdf_n <= -0.5 else max(0.0, (1.0 - sdf_n) / 1.5)
                        glint = 1.18 if dx < -eff_nw * 0.2 else 0.92
                        _blend_px(
                            x,
                            y,
                            _clamp(base_col[0] * glint + 18),
                            _clamp(base_col[1] * glint + 18),
                            _clamp(base_col[2] * glint + 18),
                            af,
                        )
                        continue
                # 3. Smooth round glass potion body (100% independent of jagged input contour)
                dist = math.hypot(dx, dy)
                sdf = dist - body_r
                if sdf < 1.0:
                    af = 1.0 if sdf <= -0.5 else max(0.0, (1.0 - sdf) / 1.5)
                    nx = dx / body_r
                    ny = dy / body_r
                    # 3D glass shading + crisp upper-left specular highlight
                    rim = 1.0 - 0.18 * max(0.0, dist / body_r - 0.65)
                    light = 0.86 + 0.26 * max(0.0, -0.55 * nx - 0.65 * ny + 0.45)
                    cr = base_col[0] * light * rim
                    cg = base_col[1] * light * rim
                    cb = base_col[2] * light * rim
                    # Specular glass highlight inside body (pure white highlight -> must NOT cause Swiss-cheese!)
                    hl_d = math.hypot(nx + 0.34, ny + 0.32)
                    if hl_d < 0.18:
                        hl = (1.0 - hl_d / 0.18) * 0.92
                        cr = cr * (1.0 - hl) + 255.0 * hl
                        cg = cg * (1.0 - hl) + 255.0 * hl
                        cb = cb * (1.0 - hl) + 255.0 * hl
                    else:
                        cr, cg, cb = _apply_ornament(nx, ny, cr, cg, cb)
                    _blend_px(x, y, _clamp(cr), _clamp(cg), _clamp(cb), af)

    elif archetype == "hex_crystal":
        # Tall faceted hexagonal prism crystal with pointed apex and crisp planar ridges
        half_w = max(5.0, rx * 0.72)
        half_h = max(8.0, ry * 1.24)
        shoulder_y = half_h * 0.54
        for y in range(gh):
            dy = (y + 0.5) - cy
            ay = abs(dy)
            if ay > half_h + 1.5:
                continue
            if ay <= shoulder_y:
                max_x = half_w
            else:
                t = (ay - shoulder_y) / max(1.0, half_h - shoulder_y)
                max_x = half_w * max(0.0, 1.0 - t)
            for x in range(gw):
                dx = (x + 0.5) - cx
                sdf = abs(dx) - max_x
                if sdf < 1.0 and ay <= half_h + 0.8:
                    af = 1.0 if sdf <= -0.5 else max(0.0, (1.0 - sdf) / 1.5)
                    # Three distinct flat planar crystal facets with crisp vertical ridges
                    nx = dx / max(1.0, half_w)
                    ny = dy / max(1.0, half_h)
                    if nx < -0.33:
                        facet = 1.16
                    elif nx > 0.33:
                        facet = 0.78
                    else:
                        facet = 0.98 + 0.10 * (-ny)
                    ridge = 26.0 * detail_gain if (abs(abs(nx) - 0.33) < 0.055) else 0.0
                    cr, cg, cb = _apply_ornament(
                        nx, ny, base_col[0] * facet + ridge, base_col[1] * facet + ridge, base_col[2] * facet + ridge
                    )
                    _blend_px(x, y, cr, cg, cb, af)

    elif archetype == "handled_mug":
        # Ceramic mug body + protruding curved side handle enclosing an open backdrop-colored loop hole
        mw = max(6.0, rx * 0.80)
        mh = max(8.0, ry * 0.94)
        h_outer_r = max(5.5, mh * 0.64)
        h_inner_r = max(3.2, h_outer_r * 0.56)
        # Position handle arch cleanly protruding outside the rough circle (clamped inside generation box)
        max_h_cx = max(cx + mw + 2.0, (gw - 2.0) - h_outer_r)
        h_cx = min(max_h_cx, cx + rx + h_inner_r * 0.45)
        h_cy = cy
        for y in range(gh):
            dy = (y + 0.5) - cy
            ay = abs(dy)
            for x in range(gw):
                dx = (x + 0.5) - cx
                px_x = x + 0.5
                # Mug cylindrical body
                sdf_body = max(abs(dx) - mw, ay - mh)
                if sdf_body < 1.0:
                    af = 1.0 if sdf_body <= -0.5 else max(0.0, (1.0 - sdf_body) / 1.5)
                    shade = 0.88 + 0.22 * (1.0 - abs(dx / mw + 0.25))
                    cr, cg, cb = _apply_ornament(
                        dx / mw, dy / mh, base_col[0] * shade, base_col[1] * shade, base_col[2] * shade
                    )
                    _blend_px(x, y, cr, cg, cb, af)
                    continue
                # Protruding D-shaped handle: upper & lower arms from mug wall to h_cx + circular outer arch
                if px_x >= cx + mw - 1.5:
                    if px_x <= h_cx:
                        sdf_arm = max(h_inner_r - ay, ay - h_outer_r)
                        sdf_h = sdf_arm
                    else:
                        hd = math.hypot(px_x - h_cx, (y + 0.5) - h_cy)
                        sdf_h = max(hd - h_outer_r, h_inner_r - hd)
                    if sdf_h < 1.0:
                        af = 1.0 if sdf_h <= -0.5 else max(0.0, (1.0 - sdf_h) / 1.5)
                        _blend_px(
                            x,
                            y,
                            _clamp(base_col[0] * 0.92),
                            _clamp(base_col[1] * 0.92),
                            _clamp(base_col[2] * 0.92),
                            af,
                        )
    else:
        # Smooth stylized rounded prop with shading & ornament
        for y in range(gh):
            dy = ((y + 0.5) - cy) / max(1.0, ry)
            for x in range(gw):
                dx = ((x + 0.5) - cx) / max(1.0, rx)
                d = math.hypot(dx, dy)
                sdf = (d - 1.0) * base_r
                if sdf < 1.0:
                    af = 1.0 if sdf <= -0.5 else max(0.0, (1.0 - sdf) / 1.5)
                    shade = 0.88 + 0.24 * max(0.0, -0.5 * dx - 0.5 * dy + 0.5)
                    cr, cg, cb = _apply_ornament(
                        dx, dy, base_col[0] * shade, base_col[1] * shade, base_col[2] * shade
                    )
                    _blend_px(x, y, cr, cg, cb, af)

    return bytes(out)


class StubLayoutObjectSynthesizer:
    """Zero-dependency CPU stub synthesizer exercising the full 2-phase coarse guidance schedule."""

    def synthesize_object(
        self,
        item: ObjectSynthesisItem,
        *,
        plan: ObjectSynthesisPlan,
        seed: int = 42,
        steps: int = 8,
        cancel_event: threading.Event | None = None,
    ) -> ObjectSynthesisResult:
        t0 = time.perf_counter()
        gw, gh = item.layout.generation_width, item.layout.generation_height
        total_steps = max(2, int(steps))

        # Render prompt + reference driven target candidate (clean smooth geometry, no jagged lock)
        target_rgb = _render_procedural_object_rgb(item, seed=seed, mode=plan.mode)

        # Simulate iterative denoising starting from coarse layout + transitioning through early/late phases.
        # Early steps inject coarse color/layout guidance; late steps sharpen cleanly to the final
        # prompt+reference geometry (leaving crisp studio backdrop outside refined contours while
        # retaining the painted base color priority established in early steps).
        guided_target_rgb = target_rgb
        early_steps_guided = 0
        late_steps_free = 0

        for step_idx in range(total_steps):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError(
                    f"Cancelled during stub synthesis of '{item.material_id}' at step {step_idx}"
                )
            step_ratio = step_idx / float(total_steps)
            w = compute_coarse_guidance_weight(step_ratio, plan.guidance_config)
            if w > 0.0:
                early_steps_guided += 1
                guided_target_rgb = blend_coarse_color_guidance(
                    guided_target_rgb,
                    item.layout.coarse_guide_rgb,
                    gw,
                    gh,
                    step_ratio=step_ratio,
                    config=plan.guidance_config,
                    layout_envelope_mask=item.layout.coarse_alpha_mask,
                    painted_base_rgb=item.layout.dominant_rgb,
                    reference_dominant_rgb=item.reference_dominant_rgb,
                    policy=plan.conflict_policy,
                )
            else:
                late_steps_free += 1

        # Keep clean flat studio backdrop where target_rgb is background (prevents coarse-guide
        # ghost halo around narrower shapes like hexagonal crystals) while applying the early
        # color-guided chroma on actual synthesized foreground pixels!
        bg_r, bg_g, bg_b = item.layout.backdrop_rgb
        if _NP is not None:
            t_arr = _NP.frombuffer(target_rgb, dtype=_NP.uint8).reshape(gw * gh, 3)
            g_arr = _NP.frombuffer(guided_target_rgb, dtype=_NP.uint8).reshape(gw * gh, 3)
            is_bg = (t_arr[:, 0] == bg_r) & (t_arr[:, 1] == bg_g) & (t_arr[:, 2] == bg_b)
            # Blend 55% late-step crisp target + 45% early-guided target on foreground
            # (or 80% early-guided when conflicting reference color was corrected)
            if item.has_reference_color_conflict and plan.conflict_policy.base_color_priority == "painted_over_reference":
                fg_mix = ((t_arr.astype(_NP.int32) * 51 + g_arr.astype(_NP.int32) * 204 + 127) // 255).astype(_NP.uint8)
            else:
                fg_mix = ((t_arr.astype(_NP.int32) * 165 + g_arr.astype(_NP.int32) * 90 + 127) // 255).astype(_NP.uint8)
            cur_rgb = _NP.where(is_bg[:, None], t_arr, fg_mix).tobytes()
        else:
            conflict_fix = (
                item.has_reference_color_conflict
                and plan.conflict_policy.base_color_priority == "painted_over_reference"
            )
            wt_t = 51 if conflict_fix else 165
            wt_g = 255 - wt_t
            out_buf = bytearray(target_rgb)
            for idx_p in range(gw * gh):
                o3 = idx_p * 3
                tr, tg, tb = target_rgb[o3], target_rgb[o3 + 1], target_rgb[o3 + 2]
                if tr == bg_r and tg == bg_g and tb == bg_b:
                    continue
                out_buf[o3] = (tr * wt_t + guided_target_rgb[o3] * wt_g + 127) // 255
                out_buf[o3 + 1] = (tg * wt_t + guided_target_rgb[o3 + 1] * wt_g + 127) // 255
                out_buf[o3 + 2] = (tb * wt_t + guided_target_rgb[o3 + 2] * wt_g + 127) // 255
            cur_rgb = bytes(out_buf)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ObjectSynthesisResult(
            material_id=item.material_id,
            generated_rgb=cur_rgb,
            backdrop_rgb=item.layout.backdrop_rgb,
            steps_executed=total_steps,
            gpu_ms=elapsed_ms,
            metadata={
                "backend": "stub",
                "real_gpu_verified": False,
                "archetype": _classify_object_archetype(item.positive_prompt),
                "early_steps_guided": early_steps_guided,
                "late_steps_free": late_steps_free,
            },
        )


def compute_sdxl_synthesis_size(
    crop_width: int,
    crop_height: int,
    *,
    min_size: int = DEFAULT_SDXL_MIN_SYNTHESIS_SIZE,
    max_size: int = DEFAULT_SDXL_MAX_SYNTHESIS_SIZE,
    multiple: int = DEFAULT_SDXL_SIZE_MULTIPLE,
) -> tuple[int, int]:
    """Compute SDXL-safe crop synthesis dimensions preventing 512x512 multi-object tiling collapse.

    Preserves crop aspect ratio while enforcing a clean minimum synthesis size (`>= 768`,
    multiple of `64` by default) clamped to `[min_size, max_size]`. Configurable down to
    smaller multiples for lightweight unit-test stubs.
    """
    if crop_width < 1 or crop_height < 1:
        raise ValueError(f"crop dimensions must be >= 1, got {crop_width}x{crop_height}")
    if multiple < 8 or multiple % 8 != 0:
        raise ValueError(f"size_multiple must be a positive multiple of 8, got {multiple}")
    if min_size < multiple:
        raise ValueError(f"min_synthesis_size ({min_size}) must be >= size_multiple ({multiple})")
    if max_size < min_size:
        raise ValueError(f"max_synthesis_size ({max_size}) must be >= min_synthesis_size ({min_size})")

    min_aligned = ((min_size + multiple - 1) // multiple) * multiple
    max_aligned = max(min_aligned, (max_size // multiple) * multiple)
    short_s = float(min(crop_width, crop_height))
    long_s = float(max(crop_width, crop_height))

    if long_s > max_aligned:
        scale = max_aligned / long_s
    elif short_s < min_aligned:
        scale = min(min_aligned / short_s, max_aligned / long_s)
    else:
        scale = 1.0

    work_w = max(multiple, min(max_aligned, int(round((crop_width * scale) / float(multiple))) * multiple))
    work_h = max(multiple, min(max_aligned, int(round((crop_height * scale) / float(multiple))) * multiple))

    if max(work_w, work_h) < min_aligned:
        if crop_width >= crop_height:
            work_w = min_aligned
        if crop_height >= crop_width:
            work_h = min_aligned
    if min(work_w, work_h) < min_aligned and (long_s / short_s) <= (max_aligned / float(min_aligned)) + 1e-6:
        if work_w < min_aligned:
            work_w = min_aligned
        if work_h < min_aligned:
            work_h = min_aligned
    return work_w, work_h


class DiffusersLayoutObjectSynthesizer:
    """Resident SDXL txt2img + early-step coarse-color latent guidance synthesizer for A100/H100.

    Strictly enforces NVIDIA A100/H100 via `check_allowed_gpu_name`, loads SDXL lazily on
    `load()`, enforces SDXL-safe synthesis resolution (`>= 768`, multiple of 64 by default)
    to prevent 512x512 multi-object tiling collapse, wires zero-reload LCM-LoRA + TAESDXL
    preview acceleration cleanly when available, supports isolated per-material IP-Adapter
    reference conditioning inside `try/finally` with `unload_ip_adapter()`, and injects coarse
    layout/color latents strictly during early steps (`step_ratio <= guidance_end_ratio`).
    """

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_SDXL_MODEL_ID,
        dtype: str = "bf16",
        device: str = "cuda",
        local_files_only: bool = False,
        min_synthesis_size: int = DEFAULT_SDXL_MIN_SYNTHESIS_SIZE,
        max_synthesis_size: int = DEFAULT_SDXL_MAX_SYNTHESIS_SIZE,
        size_multiple: int = DEFAULT_SDXL_SIZE_MULTIPLE,
        use_preview_lcm_lora: bool = True,
        lcm_lora_repo: str = DEFAULT_LCM_LORA_REPO,
        lcm_lora_adapter_name: str = "lcm",
        lcm_lora_scale: float = 1.0,
        use_preview_tiny_vae: bool = True,
        preview_tiny_vae_repo: str = DEFAULT_TAESDXL_REPO,
        torch_module: Any | None = None,
        diffusers_module: Any | None = None,
        pil_image_module: Any | None = None,
    ) -> None:
        if device != "cuda":
            raise GpuPolicyError(
                f"DiffusersLayoutObjectSynthesizer requires device='cuda' on NVIDIA A100/H100, got '{device}'."
            )
        if dtype not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"Unsupported dtype '{dtype}' (expected one of bf16, fp16, fp32)")
        # Validate synthesis size bounds up front
        compute_sdxl_synthesis_size(
            64,
            64,
            min_size=min_synthesis_size,
            max_size=max_synthesis_size,
            multiple=size_multiple,
        )
        self._model_id = model_id
        self._dtype = dtype
        self._device = device
        self._local_files_only = local_files_only
        self._min_synthesis_size = int(min_synthesis_size)
        self._max_synthesis_size = int(max_synthesis_size)
        self._size_multiple = int(size_multiple)
        self._use_preview_lcm_lora = bool(use_preview_lcm_lora)
        self._lcm_lora_repo = str(lcm_lora_repo)
        self._lcm_lora_adapter_name = str(lcm_lora_adapter_name)
        self._lcm_lora_scale = float(lcm_lora_scale)
        self._use_preview_tiny_vae = bool(use_preview_tiny_vae)
        self._preview_tiny_vae_repo = str(preview_tiny_vae_repo)
        self._torch = torch_module
        self._diffusers = diffusers_module
        self._pil_image = pil_image_module
        self._pipe: Any | None = None
        self._torch_dtype: Any | None = None
        self._gpu_name: str = ""
        self._gpu_policy_matched: str = ""
        self._finish_scheduler: Any | None = None
        self._preview_scheduler: Any | None = None
        self._lcm_lora_loaded: bool = False
        self._lora_load_count: int = 0
        self._tiny_vae_mgr: TinyVaePreviewManager | None = None
        self._tiny_vae_loaded: bool = False
        self._active_vae: str = "full"

    @property
    def gpu_device_name(self) -> str:
        return self._gpu_name

    @property
    def lcm_lora_loaded(self) -> bool:
        return self._lcm_lora_loaded

    @property
    def tiny_vae_loaded(self) -> bool:
        return self._tiny_vae_loaded

    def load(self) -> dict[str, Any]:
        if self._torch is None:
            import torch as _torch  # type: ignore[import-not-found]
            self._torch = _torch
        if self._diffusers is None:
            import diffusers as _diffusers  # type: ignore[import-not-found]
            self._diffusers = _diffusers
        if self._pil_image is None:
            from PIL import Image as _pil_img  # type: ignore[import-not-found]
            self._pil_image = _pil_img

        if not self._torch.cuda.is_available():
            raise GpuPolicyError("CUDA is not available. Only NVIDIA A100/H100 may run Diffusers synthesis.")
        self._gpu_name = str(self._torch.cuda.get_device_name(0))
        self._gpu_policy_matched = check_allowed_gpu_name(self._gpu_name)

        dtype_map = {
            "bf16": self._torch.bfloat16,
            "fp16": self._torch.float16,
            "fp32": self._torch.float32,
        }
        torch_dtype = dtype_map[self._dtype]
        self._torch_dtype = torch_dtype
        self._pipe = self._diffusers.StableDiffusionXLPipeline.from_pretrained(
            self._model_id,
            torch_dtype=torch_dtype,
            use_safetensors=True,
            local_files_only=self._local_files_only,
        ).to(device=self._device, dtype=torch_dtype)

        self._finish_scheduler = getattr(self._pipe, "scheduler", None)
        self._preview_scheduler = None
        self._lcm_lora_loaded = False
        self._lora_load_count = 0

        # Load LCM-LoRA once onto the resident UNet for zero-reload preview acceleration when available
        if (
            self._use_preview_lcm_lora
            and self._lcm_lora_repo
            and hasattr(self._pipe, "load_lora_weights")
        ):
            try:
                lora_kwargs: dict[str, Any] = {
                    "adapter_name": self._lcm_lora_adapter_name,
                    "local_files_only": self._local_files_only,
                }
                if self._local_files_only:
                    lora_kwargs["weight_name"] = "pytorch_lora_weights.safetensors"
                self._pipe.load_lora_weights(self._lcm_lora_repo, **lora_kwargs)
                if hasattr(self._pipe, "disable_lora"):
                    self._pipe.disable_lora()
                if (
                    self._finish_scheduler is not None
                    and hasattr(self._finish_scheduler, "config")
                    and hasattr(self._diffusers, "LCMScheduler")
                ):
                    self._preview_scheduler = self._diffusers.LCMScheduler.from_config(
                        self._finish_scheduler.config
                    )
                self._lcm_lora_loaded = True
                self._lora_load_count = 1
            except Exception:
                # Gracefully fall back to standard scheduler if offline cache lacks LCM-LoRA
                self._lcm_lora_loaded = False
                self._preview_scheduler = None

        # Load TAESDXL tiny VAE once for zero-reload preview acceleration when available
        self._tiny_vae_mgr = None
        self._tiny_vae_loaded = False
        self._active_vae = "full"
        if (
            self._use_preview_tiny_vae
            and self._preview_tiny_vae_repo
            and hasattr(self._diffusers, "AutoencoderTiny")
            and hasattr(self._pipe, "vae")
        ):
            try:
                mgr = TinyVaePreviewManager(
                    taesdxl_repo=self._preview_tiny_vae_repo,
                    local_files_only=self._local_files_only,
                    torch_module=self._torch,
                    diffusers_module=self._diffusers,
                )
                mgr.load_tiny_vae(self._pipe, device=self._device, torch_dtype=torch_dtype)
                self._tiny_vae_mgr = mgr
                self._tiny_vae_loaded = True
            except Exception:
                self._tiny_vae_mgr = None
                self._tiny_vae_loaded = False

        return {
            "gpu_device_name": self._gpu_name,
            "gpu_policy_matched": self._gpu_policy_matched,
            "model_id": self._model_id,
            "dtype": self._dtype,
            "real_gpu_verified": True,
            "lcm_lora_loaded": self._lcm_lora_loaded,
            "tiny_vae_loaded": self._tiny_vae_loaded,
            "min_synthesis_size": self._min_synthesis_size,
            "max_synthesis_size": self._max_synthesis_size,
            "size_multiple": self._size_multiple,
        }

    def _configure_mode(self, mode: str) -> tuple[bool, bool]:
        """Toggle LCM-LoRA + LCMScheduler + TAESDXL cleanly between `preview` and `finish`."""
        assert self._pipe is not None
        lcm_active = False
        tiny_vae_active = False
        if mode == "preview":
            if self._lcm_lora_loaded:
                if hasattr(self._pipe, "enable_lora"):
                    self._pipe.enable_lora()
                if hasattr(self._pipe, "set_adapters"):
                    self._pipe.set_adapters(
                        [self._lcm_lora_adapter_name],
                        adapter_weights=[self._lcm_lora_scale],
                    )
                if self._preview_scheduler is not None:
                    self._pipe.scheduler = self._preview_scheduler
                lcm_active = True
            if self._tiny_vae_loaded and self._tiny_vae_mgr is not None:
                self._tiny_vae_mgr.use_preview_vae(
                    self._pipe,
                    device=self._device,
                    torch_dtype=self._torch_dtype,
                )
                self._active_vae = "tiny"
                tiny_vae_active = True
        else:
            if self._lcm_lora_loaded and hasattr(self._pipe, "disable_lora"):
                self._pipe.disable_lora()
            if self._finish_scheduler is not None:
                self._pipe.scheduler = self._finish_scheduler
            if self._tiny_vae_loaded and self._tiny_vae_mgr is not None:
                self._tiny_vae_mgr.use_finish_vae(self._pipe)
                self._active_vae = "full"
        return lcm_active, tiny_vae_active

    def synthesize_object(
        self,
        item: ObjectSynthesisItem,
        *,
        plan: ObjectSynthesisPlan,
        seed: int = 42,
        steps: int | None = None,
        guidance_scale: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ObjectSynthesisResult:
        if self._pipe is None:
            raise RuntimeError("DiffusersLayoutObjectSynthesizer.load() must be called first")
        assert self._torch is not None and self._pil_image is not None

        lcm_active, tiny_vae_active = self._configure_mode(plan.mode)

        gw, gh = item.layout.generation_width, item.layout.generation_height
        # Enforce SDXL-safe synthesis size (>= 768, multiple of 64 by default) to prevent multi-object tiling
        work_w, work_h = compute_sdxl_synthesis_size(
            gw,
            gh,
            min_size=self._min_synthesis_size,
            max_size=self._max_synthesis_size,
            multiple=self._size_multiple,
        )

        guide_pil = self._pil_image.frombytes("RGB", (gw, gh), item.layout.coarse_guide_rgb).resize(
            (work_w, work_h), self._pil_image.BILINEAR
        )
        env_pil = self._pil_image.frombytes("L", (gw, gh), item.layout.coarse_alpha_mask).resize(
            (work_w // 8, work_h // 8), self._pil_image.BILINEAR
        )

        # Encode smoothed coarse guide to SDXL latent space once (supports both AutoencoderKL & AutoencoderTiny)
        torch = self._torch
        guide_bytes = guide_pil.tobytes()
        if _NP is not None:
            arr_g: Any = _NP.frombuffer(guide_bytes, dtype=_NP.uint8).astype(_NP.float32) * (1.0 / 127.5) - 1.0
        else:
            arr_g = list(map(_U8_TO_NORM_F32.__getitem__, guide_bytes))
        vae_dtype = getattr(self._pipe.vae, "dtype", None) or self._torch_dtype
        g_tensor = torch.tensor(arr_g, device=self._device, dtype=vae_dtype).reshape(
            1, work_h, work_w, 3
        ).permute(0, 3, 1, 2)
        with torch.no_grad():
            enc = self._pipe.vae.encode(g_tensor)
            vae_cfg = getattr(self._pipe.vae, "config", None)
            if hasattr(enc, "latent_dist"):
                scaling = getattr(vae_cfg, "scaling_factor", 0.13025)
                guide_lat = enc.latent_dist.mean * scaling
            elif hasattr(enc, "latents"):
                scaling = getattr(vae_cfg, "scaling_factor", 1.0)
                guide_lat = enc.latents * scaling
            else:
                raise RuntimeError("VAE encode output provides neither latent_dist nor latents")
        unet_dtype = getattr(getattr(self._pipe, "unet", None), "dtype", guide_lat.dtype)
        if hasattr(guide_lat, "to"):
            guide_lat = guide_lat.to(device=self._device, dtype=unet_dtype)

        env_vals = [v / 255.0 for v in env_pil.tobytes()]
        env_tensor = torch.tensor(env_vals, device=self._device, dtype=guide_lat.dtype).reshape(
            1, 1, work_h // 8, work_w // 8
        )

        if plan.mode == "preview":
            num_steps = steps if steps is not None else (6 if lcm_active else 8)
            cfg_scale = guidance_scale if guidance_scale is not None else (1.5 if lcm_active else 2.0)
        else:
            num_steps = steps if steps is not None else 28
            cfg_scale = guidance_scale if guidance_scale is not None else 7.0
        generator = torch.Generator(device=self._device).manual_seed(int(seed))
        noise_gen = torch.Generator(device=self._device).manual_seed(int(seed) + 9973)

        def _on_step_end(pipe: Any, step_idx: int, timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
            if cancel_event is not None and cancel_event.is_set():
                pipe._interrupt = True
                return callback_kwargs
            # `callback_on_step_end` runs AFTER `scheduler.step`, so on the terminal step
            # `latents` is already clean `x_0` — never re-inject noise into `x_0`.
            sched_ts = getattr(getattr(pipe, "scheduler", None), "timesteps", None)
            if (step_idx + 1) >= num_steps:
                return callback_kwargs
            if sched_ts is not None and (step_idx + 1) >= len(sched_ts):
                return callback_kwargs
            step_ratio = step_idx / float(max(1, num_steps))
            latents = callback_kwargs.get("latents")
            if latents is not None and compute_coarse_guidance_weight(step_ratio, plan.guidance_config) > 0.0:
                target_t = sched_ts[step_idx + 1] if sched_ts is not None else timestep
                if hasattr(target_t, "ndim") and target_t.ndim == 0 and hasattr(target_t, "reshape"):
                    target_t = target_t.reshape(1)
                eps = torch.randn(
                    guide_lat.shape,
                    generator=noise_gen,
                    device=guide_lat.device,
                    dtype=guide_lat.dtype,
                )
                noisy_guide = pipe.scheduler.add_noise(guide_lat, eps, target_t)
                updated, _ = blend_latent_coarse_guidance(
                    latents,
                    noisy_guide,
                    step_ratio=step_ratio,
                    config=plan.guidance_config,
                    latent_envelope=env_tensor,
                )
                callback_kwargs["latents"] = updated
            return callback_kwargs

        # Optional per-material isolated IP-Adapter conditioning (strictly unloaded in finally)
        ip_loaded = False
        pipe_kwargs: dict[str, Any] = {
            "prompt": item.positive_prompt,
            "negative_prompt": item.negative_prompt,
            "width": work_w,
            "height": work_h,
            "num_inference_steps": num_steps,
            "guidance_scale": cfg_scale,
            "generator": generator,
            "callback_on_step_end": _on_step_end,
            "callback_on_step_end_tensor_inputs": ["latents"],
        }

        torch.cuda.reset_peak_memory_stats(0)
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()

        pipe_out: Any = None
        try:
            if item.reference_image is not None and item.effective_reference_weight > 0.0:
                if hasattr(self._pipe, "load_ip_adapter") and hasattr(self._pipe, "set_ip_adapter_scale"):
                    ref_rgb = composite_rgba_over_rgb(item.reference_image.image, (255, 255, 255))
                    ref_pil = self._pil_image.frombytes(
                        "RGB",
                        (item.reference_image.image.width, item.reference_image.image.height),
                        ref_rgb,
                    )
                    self._pipe.load_ip_adapter(
                        "h94/IP-Adapter",
                        subfolder="sdxl_models",
                        weight_name="ip-adapter_sdxl.bin",
                        local_files_only=self._local_files_only,
                    )
                    ip_loaded = True
                    # Move & cast newly loaded IP-Adapter encoder/projection modules to active device/dtype (A100 bf16)
                    self._pipe = self._pipe.to(device=self._device, dtype=self._torch_dtype)
                    if item.reference_image.mode in ("style", "texture", "pattern"):
                        ip_scale: Any = {
                            "up": {"block_0": [0.0, float(item.effective_reference_weight), 0.0]}
                        }
                    else:
                        ip_scale = float(item.effective_reference_weight)
                    self._pipe.set_ip_adapter_scale(ip_scale)
                    pipe_kwargs["ip_adapter_image"] = ref_pil
            pipe_out = self._pipe(**pipe_kwargs)
        finally:
            if ip_loaded and hasattr(self._pipe, "unload_ip_adapter"):
                self._pipe.unload_ip_adapter()

        ev_end.record()
        torch.cuda.synchronize(0)
        gpu_ms = float(ev_start.elapsed_time(ev_end))
        peak_alloc_mb = round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 2)
        peak_res_mb = round(torch.cuda.max_memory_reserved(0) / (1024.0 * 1024.0), 2)

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError(f"Cancelled during Diffusers synthesis of '{item.material_id}'")

        out_images = getattr(pipe_out, "images", None)
        if not out_images:
            raise RuntimeError(f"Diffusers pipeline returned no images for '{item.material_id}'")
        out_pil = out_images[0]

        resized_rgb = out_pil.convert("RGB").resize((gw, gh), self._pil_image.LANCZOS).tobytes()
        return ObjectSynthesisResult(
            material_id=item.material_id,
            generated_rgb=resized_rgb,
            backdrop_rgb=item.layout.backdrop_rgb,
            steps_executed=num_steps,
            gpu_ms=round(gpu_ms, 3),
            metadata={
                "backend": "diffusers",
                "real_gpu_verified": True,
                "gpu_device_name": self._gpu_name,
                "peak_vram_allocated_mb": peak_alloc_mb,
                "peak_vram_reserved_mb": peak_res_mb,
                "work_resolution": [work_w, work_h],
                "lcm_lora_active": lcm_active,
                "tiny_vae_active": tiny_vae_active,
                "active_vae": self._active_vae,
            },
        )


def run_layout_guided_synthesis(
    rgba_image: RgbaImage,
    materials: Sequence[MaterialSpec],
    *,
    synthesizer: Any | None = None,
    global_prompt: str = "",
    negative_prompt: str = "",
    region_mask_weights: bytes | None = None,
    per_material_references: Mapping[str, ReferenceImageSpec | MaterialReferenceSpec | None] | None = None,
    global_reference: ReferenceImageSpec | MaterialReferenceSpec | None = None,
    mode: str = "finish",
    seed: int = 42,
    steps: int | None = None,
    guidance_config: CoarseColorGuidanceConfig | None = None,
    conflict_policy: ConflictResolutionPolicy | None = None,
    confirmed_image: RgbaImage | None = None,
    dirty_material_ids: Collection[str] | None = None,
    previous_fingerprints: Mapping[str, str] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[ComposedSynthesisOutput, ObjectSynthesisPlan, dict[str, ObjectSynthesisResult]]:
    """High-level end-to-end orchestrator running Steps 1 -> 2 -> synthesize -> 3 cleanly."""
    plan = build_object_synthesis_plan(
        rgba_image,
        materials,
        global_prompt=global_prompt,
        negative_prompt=negative_prompt,
        region_mask_weights=region_mask_weights,
        per_material_references=per_material_references,
        global_reference=global_reference,
        mode=mode,
        guidance_config=guidance_config,
        conflict_policy=conflict_policy,
        dirty_material_ids=dirty_material_ids,
        previous_fingerprints=previous_fingerprints,
    )
    synth = synthesizer if synthesizer is not None else StubLayoutObjectSynthesizer()
    eff_steps = steps if steps is not None else (8 if mode == "preview" else 24)

    results: dict[str, ObjectSynthesisResult] = {}
    for item in plan.items:
        if not item.is_dirty:
            continue
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError(f"Cancelled before synthesizing '{item.material_id}'")
        results[item.material_id] = synth.synthesize_object(
            item,
            plan=plan,
            seed=seed,
            steps=eff_steps,
            cancel_event=cancel_event,
        )

    composed = compose_object_synthesis_results(
        rgba_image,
        plan,
        results,
        confirmed_image=confirmed_image,
        region_mask_weights=region_mask_weights,
    )
    return composed, plan, results
