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
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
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
    extract_refined_foreground_alpha,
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

_NONZERO_TO_FF = b"\x00" + b"\xff" * 255
_ZERO_TO_FF = b"\xff" + b"\x00" * 255
_EQ255_TO_FF = b"\x00" * 255 + b"\xff"
_SEMI_1_TO_254 = b"\x00" + b"\xff" * 254 + b"\x00"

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
    "background scenery",
    "neighboring objects",
    "extra objects",
    "multiple objects",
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

    def __post_init__(self) -> None:
        if self.base_color_priority not in ("painted_over_reference", "reference_over_painted", "balanced"):
            raise ValueError(f"Unsupported base_color_priority: {self.base_color_priority!r}")
        if self.object_identity_priority not in ("text_over_reference", "balanced"):
            raise ValueError(f"Unsupported object_identity_priority: {self.object_identity_priority!r}")
        if not (0.0 <= self.reference_color_suppression <= 1.0):
            raise ValueError(
                f"reference_color_suppression must be in [0.0, 1.0], got {self.reference_color_suppression}"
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


def resolve_object_prompt(
    mat: MaterialSpec,
    *,
    global_prompt: str = "",
    negative_prompt: str = "",
    backdrop_rgb: tuple[int, int, int] = DEFAULT_LIGHT_BACKDROP_RGB,
    dominant_rgb: tuple[int, int, int] | None = None,
    has_reference_image: bool = False,
    has_reference_color_conflict: bool = False,
    policy: ConflictResolutionPolicy | None = None,
) -> tuple[str, str, TranslatedPrompt, tuple[str, ...], str, str]:
    """Resolve effective positive/negative English SDXL prompts for one object.

    Follows Issue #86 priority:
    - Uses `mat.prompt` when non-empty, falling back to `mat.name` when blank.
    - Passes through `server.inference.prompt_i18n.translate_material_prompt` + shape enrichment,
      preserving Japanese negation `negative_hints` and merging them into the negative prompt.
    - Reinforces user's painted base color when `base_color_priority == "painted_over_reference"`.
    - Adds studio isolation positive/negative cues so single-object crops stay clean on backdrop.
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
            pos_parts.append(f"dominant {color_phrase} base color")
        elif color_phrase not in enriched_tr.english.lower():
            pos_parts.append(f"{color_phrase} color palette")

    if pol.allow_lighting_color_variation:
        pos_parts.append("natural dimensional highlights and soft shadows")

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
            eff_ref_w = ref_spec.weight
            if has_conflict and pol.base_color_priority == "painted_over_reference":
                # Keep full texture/ornament transfer while moderating raw color hijack
                eff_ref_w = max(0.25, min(1.0, ref_spec.weight * (1.0 - 0.25 * pol.reference_color_suppression)))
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


def _estimate_crop_background_rgb(
    generated_rgb: bytes,
    width: int,
    height: int,
    backdrop_rgb: tuple[int, int, int],
) -> tuple[tuple[int, int, int], float]:
    """Robustly estimate rendered studio background RGB and noise floor from outer 2px border."""
    br, bg, bb = backdrop_rgb
    rs: list[int] = []
    gs: list[int] = []
    bs: list[int] = []
    band = min(2, min(width, height))
    max_sq = 85 * 85

    def _add(p: int) -> None:
        o = p * 3
        r, g, b = generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2]
        if (r - br) ** 2 + (g - bg) ** 2 + (b - bb) ** 2 <= max_sq:
            rs.append(r)
            gs.append(g)
            bs.append(b)

    for y in range(band):
        ro = y * width
        for x in range(width):
            _add(ro + x)
    for y in range(max(band, height - band), height):
        ro = y * width
        for x in range(width):
            _add(ro + x)
    for y in range(band, max(band, height - band)):
        ro = y * width
        for x in range(band):
            _add(ro + x)
        for x in range(max(band, width - band), width):
            _add(ro + x)

    if len(rs) < 4:
        return backdrop_rgb, 0.0
    est = (_median_int(rs), _median_int(gs), _median_int(bs))
    er, eg, eb = est
    c_bg = max(er, eg, eb) - min(er, eg, eb)
    dists = sorted(_perceptual_distance(r, g, b, er, eg, eb, c_bg) for r, g, b in zip(rs, gs, bs))
    p80 = dists[min(len(dists) - 1, int(len(dists) * 0.80))]
    return est, float(p80)


def _carve_interior_background_holes(
    extracted: RgbaImage,
    generated_rgb: bytes,
    seed_alpha: bytes,
    backdrop_rgb: tuple[int, int, int],
    *,
    min_hole_area: int = 9,
) -> tuple[RgbaImage, int]:
    """Carve enclosed backdrop-matching interior holes (e.g. mug handle loops) outside rough core.

    Distinguishes true interior handle/ring holes from bright white glass highlights:
    - Pixels inside the user's painted body (`seed_alpha > 0`) are NEVER carved ->
      0 Swiss-cheese holes on bright specular highlights or white glass glints!
    - Enclosed 4-connected regions outside the painted body (`seed_alpha == 0`) that
      tightly match the rendered studio background and exceed `min_hole_area` are
      carved to canonical `(0, 0, 0, 0)` with clean color-decontaminated anti-aliased rims.
    """
    w, h = extracted.width, extracted.height
    n = w * h
    if n == 0:
        return extracted, 0

    bg_rgb, bg_noise = _estimate_crop_background_rgb(generated_rgb, w, h, backdrop_rgb)
    er, eg, eb = bg_rgb
    chroma_bg = max(er, eg, eb) - min(er, eg, eb)
    hole_thresh = max(12.0, min(26.0, 12.0 + 2.0 * bg_noise))

    ext_px = extracted.pixels
    ext_a = ext_px[3::4]

    # Identify candidate pixels: currently opaque/semi-opaque, outside original painted body, close to bg
    if _NP is not None:
        ea_arr = _NP.frombuffer(ext_a, dtype=_NP.uint8)
        sa_arr = _NP.frombuffer(seed_alpha, dtype=_NP.uint8)
        eligible = (ea_arr > 0) & (sa_arr == 0)
        if not bool(eligible.any()):
            return extracted, 0
        rgb_arr = _NP.frombuffer(generated_rgb, dtype=_NP.uint8).reshape(n, 3).astype(_NP.float64)
        dr = rgb_arr[:, 0] - float(er)
        dg = rgb_arr[:, 1] - float(eg)
        db = rgb_arr[:, 2] - float(eb)
        r_bar = 0.5 * (rgb_arr[:, 0] + float(er))
        w_r = 2.0 + r_bar / 256.0
        w_b = 2.0 + (255.0 - r_bar) / 256.0
        rgb_d = _NP.sqrt((w_r * dr * dr + 4.0 * dg * dg + w_b * db * db) / 3.0)
        c_hi = _NP.maximum(_NP.maximum(rgb_arr[:, 0], rgb_arr[:, 1]), rgb_arr[:, 2])
        c_lo = _NP.minimum(_NP.minimum(rgb_arr[:, 0], rgb_arr[:, 1]), rgb_arr[:, 2])
        c_bonus = _NP.maximum(0.0, (c_hi - c_lo) - float(chroma_bg)) * 0.35
        cand_mask = eligible & ((rgb_d + c_bonus) <= hole_thresh)
        if int(_NP.count_nonzero(cand_mask)) < min_hole_area:
            return extracted, 0
        cand_bytes = _NP.where(cand_mask, _NP.uint8(1), _NP.uint8(0)).tobytes()
    else:
        elig_i = int.from_bytes(ext_a.translate(_NONZERO_TO_FF), "little") & int.from_bytes(
            seed_alpha.translate(_ZERO_TO_FF), "little"
        )
        if elig_i == 0:
            return extracted, 0
        elig_b = elig_i.to_bytes(n, "little")
        cand_buf = bytearray(n)
        cand_cnt = 0
        p = elig_b.find(255, 0)
        while p != -1:
            o = p * 3
            if (
                _perceptual_distance(
                    generated_rgb[o], generated_rgb[o + 1], generated_rgb[o + 2], er, eg, eb, chroma_bg
                )
                <= hole_thresh
            ):
                cand_buf[p] = 1
                cand_cnt += 1
            p = elig_b.find(255, p + 1)
        if cand_cnt < min_hole_area:
            return extracted, 0
        cand_bytes = bytes(cand_buf)

    # 4-connected component labeling on candidate interior holes (strictly interior, area >= min_hole_area)
    visited = bytearray(n)
    carved_mask = bytearray(n)
    carved_count = 0

    pos = cand_bytes.find(1, 0)
    while pos != -1:
        if not visited[pos]:
            comp: list[int] = []
            touches_border = False
            stack = [pos]
            visited[pos] = 1
            while stack:
                cur = stack.pop()
                comp.append(cur)
                cy = cur // w
                cx = cur - cy * w
                if cx == 0 or cy == 0 or cx == w - 1 or cy == h - 1:
                    touches_border = True
                if cx > 0:
                    nb = cur - 1
                    if cand_bytes[nb] and not visited[nb]:
                        visited[nb] = 1
                        stack.append(nb)
                if cx + 1 < w:
                    nb = cur + 1
                    if cand_bytes[nb] and not visited[nb]:
                        visited[nb] = 1
                        stack.append(nb)
                if cy > 0:
                    nb = cur - w
                    if cand_bytes[nb] and not visited[nb]:
                        visited[nb] = 1
                        stack.append(nb)
                if cy + 1 < h:
                    nb = cur + w
                    if cand_bytes[nb] and not visited[nb]:
                        visited[nb] = 1
                        stack.append(nb)

            if (not touches_border) and len(comp) >= min_hole_area:
                for idx_p in comp:
                    carved_mask[idx_p] = 255
                carved_count += len(comp)
        pos = cand_bytes.find(1, pos + 1)

    if carved_count == 0:
        return extracted, 0

    out = bytearray(ext_px)
    # Zero out confirmed interior hole pixels
    for idx_p in range(n):
        if carved_mask[idx_p]:
            o4 = idx_p * 4
            out[o4] = 0
            out[o4 + 1] = 0
            out[o4 + 2] = 0
            out[o4 + 3] = 0

    # Decontaminate 1px inner rim directly adjacent to carved hole (outside original seed core)
    _N8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1))
    rim_pixels: set[int] = set()
    p_c = carved_mask.find(255, 0)
    while p_c != -1:
        cy = p_c // w
        cx = p_c - cy * w
        for dx, dy in _N8:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h:
                ni = ny * w + nx
                if not carved_mask[ni] and seed_alpha[ni] == 0 and out[ni * 4 + 3] > 0:
                    rim_pixels.add(ni)
        p_c = carved_mask.find(255, p_c + 1)

    for rp in rim_pixels:
        ry = rp // w
        rx = rp - ry * w
        o3 = rp * 3
        pr, pg, pb = generated_rgb[o3], generated_rgb[o3 + 1], generated_rgb[o3 + 2]
        ux, uy, uz = float(pr - er), float(pg - eg), float(pb - eb)
        u_sq = ux * ux + uy * uy + uz * uz

        # Find strongest non-rim foreground neighbor for color-line projection
        best_fg: tuple[int, int, int] | None = None
        best_v_sq = u_sq
        for dx, dy in _N8:
            nx, ny = rx + dx, ry + dy
            if 0 <= nx < w and 0 <= ny < h:
                ni = ny * w + nx
                if ni not in rim_pixels and not carved_mask[ni] and out[ni * 4 + 3] >= 240:
                    no3 = ni * 3
                    fr, fg_c, fb = generated_rgb[no3], generated_rgb[no3 + 1], generated_rgb[no3 + 2]
                    vx, vy, vz = float(fr - er), float(fg_c - eg), float(fb - eb)
                    v_sq = vx * vx + vy * vy + vz * vz
                    if v_sq > best_v_sq:
                        best_v_sq = v_sq
                        best_fg = (fr, fg_c, fb)

        if best_fg is not None and best_v_sq >= 64.0:
            fr, fg_c, fb = best_fg
            vx, vy, vz = float(fr - er), float(fg_c - eg), float(fb - eb)
            a_proj = max(0.0, min(1.0, (ux * vx + uy * vy + uz * vz) / best_v_sq))
            o4 = rp * 4
            if a_proj < 0.05:
                out[o4 : o4 + 4] = b"\x00\x00\x00\x00"
                carved_count += 1
            elif a_proj < 0.98:
                inv_a = 1.0 - a_proj
                denom = max(a_proj, 0.05)
                ur = max(0.0, min(255.0, (pr - inv_a * er) / denom))
                ug = max(0.0, min(255.0, (pg - inv_a * eg) / denom))
                ub = max(0.0, min(255.0, (pb - inv_a * eb) / denom))
                out[o4] = int(round(ur))
                out[o4 + 1] = int(round(ug))
                out[o4 + 2] = int(round(ub))
                out[o4 + 3] = max(1, min(254, int(round(a_proj * 255.0))))

    return RgbaImage(width=w, height=h, pixels=bytes(out)), carved_count


def extract_object_foreground_rgba(
    layout: ObjectLayoutSpec,
    generated_rgb: bytes,
    *,
    backdrop_rgb: tuple[int, int, int] | None = None,
    min_hole_area: int = 9,
) -> tuple[RgbaImage, int, int]:
    """Extract straight-alpha foreground crop preserving protruding parts AND interior handle holes.

    Returns `(extracted_rgba, protruding_pixel_count, carved_hole_pixel_count)`.
    """
    gw, gh = layout.generation_width, layout.generation_height
    bg = backdrop_rgb if backdrop_rgb is not None else layout.backdrop_rgb
    seed_crop = layout.crop_seed_rgba
    seed_alpha = seed_crop.pixels[3::4]

    # Full generation-box margin lets protruding bottle necks, corks, and handles stay connected
    extracted = extract_refined_foreground_alpha(
        seed_crop,
        generated_rgb,
        bg,
        region_mask_weights=None,
        margin_px=max(gw, gh),
    )

    extracted, carved_holes = _carve_interior_background_holes(
        extracted,
        generated_rgb,
        seed_alpha,
        bg,
        min_hole_area=min_hole_area,
    )

    # Count foreground pixels that cleanly grew OUTSIDE the original rough painted blob
    if _NP is not None:
        ea = _NP.frombuffer(extracted.pixels, dtype=_NP.uint8).reshape(gh, gw, 4)[:, :, 3]
        sa = _NP.frombuffer(seed_alpha, dtype=_NP.uint8).reshape(gh, gw)
        protruding_count = int(_NP.count_nonzero((ea > 0) & (sa == 0)))
    else:
        ext_a = extracted.pixels[3::4]
        n = gw * gh
        prot_i = int.from_bytes(ext_a.translate(_NONZERO_TO_FF), "little") & int.from_bytes(
            seed_alpha.translate(_ZERO_TO_FF), "little"
        )
        protruding_count = prot_i.to_bytes(n, "little").count(255) if prot_i else 0

    return extracted, protruding_count, carved_holes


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


class DiffusersLayoutObjectSynthesizer:
    """Resident SDXL txt2img + early-step coarse-color latent guidance synthesizer for A100/H100.

    Strictly enforces NVIDIA A100/H100 via `check_allowed_gpu_name`, loads SDXL lazily on
    `load()`, supports isolated per-material IP-Adapter reference conditioning inside
    `try/finally` with `unload_ip_adapter()`, and injects coarse layout/color latents
    strictly during early steps (`step_ratio <= guidance_end_ratio`).
    """

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_SDXL_MODEL_ID,
        dtype: str = "bf16",
        device: str = "cuda",
        local_files_only: bool = False,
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
        self._model_id = model_id
        self._dtype = dtype
        self._device = device
        self._local_files_only = local_files_only
        self._torch = torch_module
        self._diffusers = diffusers_module
        self._pil_image = pil_image_module
        self._pipe: Any | None = None
        self._torch_dtype: Any | None = None
        self._gpu_name: str = ""
        self._gpu_policy_matched: str = ""

    @property
    def gpu_device_name(self) -> str:
        return self._gpu_name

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
        return {
            "gpu_device_name": self._gpu_name,
            "gpu_policy_matched": self._gpu_policy_matched,
            "model_id": self._model_id,
            "dtype": self._dtype,
            "real_gpu_verified": True,
        }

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

        gw, gh = item.layout.generation_width, item.layout.generation_height
        # Work at SDXL-friendly resolution (multiple of 8, long side clamped to [512, 1024])
        long_side = float(max(gw, gh))
        scale = 512.0 / long_side if long_side < 512.0 else (1024.0 / long_side if long_side > 1024.0 else 1.0)
        work_w = max(64, min(1024, ((int(round(gw * scale)) + 7) // 8) * 8))
        work_h = max(64, min(1024, ((int(round(gh * scale)) + 7) // 8) * 8))

        guide_pil = self._pil_image.frombytes("RGB", (gw, gh), item.layout.coarse_guide_rgb).resize(
            (work_w, work_h), self._pil_image.BILINEAR
        )
        env_pil = self._pil_image.frombytes("L", (gw, gh), item.layout.coarse_alpha_mask).resize(
            (work_w // 8, work_h // 8), self._pil_image.BILINEAR
        )

        # Encode smoothed coarse guide to SDXL latent space once (cast to UNet dtype if VAE is upcast)
        torch = self._torch
        arr_g = [v / 127.5 - 1.0 for v in guide_pil.tobytes()]
        g_tensor = torch.tensor(arr_g, device=self._device, dtype=self._pipe.vae.dtype).reshape(
            1, work_h, work_w, 3
        ).permute(0, 3, 1, 2)
        with torch.no_grad():
            guide_lat = self._pipe.vae.encode(g_tensor).latent_dist.mean * self._pipe.vae.config.scaling_factor
        unet_dtype = getattr(getattr(self._pipe, "unet", None), "dtype", guide_lat.dtype)
        if hasattr(guide_lat, "to"):
            guide_lat = guide_lat.to(device=self._device, dtype=unet_dtype)

        env_vals = [v / 255.0 for v in env_pil.tobytes()]
        env_tensor = torch.tensor(env_vals, device=self._device, dtype=guide_lat.dtype).reshape(
            1, 1, work_h // 8, work_w // 8
        )

        num_steps = steps if steps is not None else (8 if plan.mode == "preview" else 28)
        cfg_scale = guidance_scale if guidance_scale is not None else (2.0 if plan.mode == "preview" else 7.0)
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
                    if item.reference_image.mode == "style":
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
