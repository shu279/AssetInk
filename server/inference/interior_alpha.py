"""Interior material translucency and straight-alpha decontamination (Issue #77).

Complements Issue #70 (exterior silhouette refinement) by controlling interior
material alpha strictly inside translucent material masks while preserving
opaque materials, white highlights, lasso boundaries, and `"preserve"` mode:

- `VALID_INTERIOR_ALPHA_MODES = ("preserve", "lace_mesh", "tinted_glass", "auto")`
- `infer_material_translucency_mode(prompt, name, opacity)`:
  Classifies lace/mesh/embroidery prompts as `"lace_mesh"`, glass/crystal/water/
  ice/translucent prompts as `"tinted_glass"`, and opaque materials (wood, metal,
  stone, cloth, etc.) as `"preserve"` with negation and substring-collision guards.
- `apply_interior_material_translucency(...)`:
  * `"preserve"`: leaves material alpha bit-for-bit identical to input.
  * `"lace_mesh"`: punches clean openwork holes where uniform backdrop-matching
    openings, low-chroma recessed inter-thread pores, OR same-hue pastel tinted
    ambient-occlusion cavities appear inside the lace mask, protects white/colored
    lace threads, vivid/cross-hue embroidered floral motifs, multiplicative cloth
    folds, and 1-pixel bright highlights via directional enclosure + luminance/
    saturation/chromaticity-alignment guards, fills trapped dark pore-center
    specks, anti-aliases hole rims via color-line projection, and decontaminates
    straight-alpha RGB toward the surrounding lace thread color (zero dark rim
    halo / color fringe).
  * `"tinted_glass"`: preserves crisp specular highlights and dark rims while
    applying smooth Beer-Lambert-guided semi-transparent interior alpha and
    clip-free straight-alpha background decontamination.
  * Strict invariants: 0 changed pixels outside `region_mask_weights`, 0 holes
    outside translucent materials, canonical `(0, 0, 0, 0)` transparent pixels,
    and min-safe composition when `exterior_refined=True` (no double-attenuation
    of #70's feathered exterior silhouette).
- `augment_lace_mesh_prompt(...)`:
  Compactly reinforces `lace_mesh` prompts with clear openwork perforation cues
  within CLIP's 77-token budget while leaving opaque/preserve prompts untouched.
- `check_multi_background_fringe(...)`:
  Quantifies transparent-hole bleed and semi-transparent halo cleanliness across
  multiple compositing backgrounds (default white, dark slate, and green).

Zero third-party dependencies: uses optional NumPy when installed and falls back
to an exact-parity pure Python 3.12 standard-library implementation.
"""

from __future__ import annotations

import itertools
import math
import operator
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

from server.png_codec import RgbaImage

VALID_INTERIOR_ALPHA_MODES: tuple[str, ...] = (
    "preserve",
    "lace_mesh",
    "tinted_glass",
    "auto",
)

DEFAULT_FRINGE_BACKGROUNDS: tuple[tuple[int, int, int], ...] = (
    (255, 255, 255),
    (17, 24, 39),
    (34, 197, 94),
)

_NONZERO_TO_FF = b"\x00" + b"\xff" * 255
_NONZERO_TO_01 = b"\x00" + b"\x01" * 255
_ZERO_TO_FF = b"\xff" + b"\x00" * 255
_EQ255_TO_FF = b"\x00" * 255 + b"\xff"
_SEMI_1_TO_254 = b"\x00" + b"\xff" * 254 + b"\x00"

# ---------------------------------------------------------------------------
# Material translucency mode classification
# ---------------------------------------------------------------------------

_OPAQUE_NEGATION_RE = re.compile(
    r"(?:"
    r"\b(?:opaque|non[- ]?transparent|not\s+transparent|not\s+translucent|solid\s+opaque)\b"
    r"|不透明|透けない|透けなし|非透過"
    r")",
    re.IGNORECASE,
)

_LACE_MESH_RE = re.compile(
    r"(?:"
    r"\b(?:lace|lacy|lacework|mesh|net|netting|fishnet|openwork|eyelet|tulle|gauze|veiling|filigree|embroidery|embroidered|crochet|doily|macrame|bobbinet|tatting|guipure|chantilly|perforated\s+lace)\b"
    r"|レース|網目|網状|メッシュ|チュール|透かし|刺繍|レース編み|レース模様|ネット編み|透かしレース|アイレット|クロシェ|ボビンレース"
    r")",
    re.IGNORECASE,
)

_TINTED_GLASS_EN_RE = re.compile(
    r"\b(?:glass|glassy|crystal|crystalline|water|watery|ice|icy|translucent|transparent|semi[- ]?transparent|see[- ]?through|stained[- ]?glass|frosted[- ]?glass|quartz|gemstone|amber|jelly|vitreous|acrylic|perspex|clear\s+resin)\b",
    re.IGNORECASE,
)

# Guard against Japanese compound false positives such as 水色 (light blue),
# 防水 (waterproof), 水平 (horizontal), 水彩 (watercolor).
_JP_WATER_COMPOUND_NOISE_RE = re.compile(
    r"(?:水色|防水|耐水|撥水|水平|水準|水道|水槽|水彩|香水|排水|給水|断水|噴水|墨水|化粧水)"
)

_TINTED_GLASS_JP_RE = re.compile(
    r"(?:ガラス|硝子|水晶|クリスタル|氷|透明|半透明|ステンドグラス|すりガラス|透ける|透け感|透け素材|ゼリー|飴細工|水面|水滴|水流|清水|流水|純水|(?<![防耐撥香排給断噴墨木金鉄])水(?![色平準道槽彩]))"
)

_OPAQUE_MATERIAL_RE = re.compile(
    r"(?:"
    r"\b(?:wood|wooden|timber|oak|pine|mahogany|walnut|bark|metal|metallic|iron|steel|silver|gold|golden|brass|bronze|copper|chrome|titanium|aluminum|aluminium|stone|rock|granite|marble|brick|concrete|slate|cloth|fabric|cotton|linen|wool|silk|velvet|denim|canvas|leather|suede|skin|flesh|fur|plastic|vinyl|ceramic|porcelain|clay|pottery|paper|cardboard|rubber|matte|opaque)\b"
    r"|木材|木目|木製|金属|鉄|鋼|銀|金製|黄金|真鍮|青銅|銅|石材|岩石|大理石|煉瓦|レンガ|布地|布|綿|麻|ウール|絹|レザー|革|皮膚|肌|毛皮|プラスチック|陶器|磁器|粘土|紙"
    r"|(?<![透])木(?![綿])"
    r")",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Compact CLIP-77-safe openwork prompt cue helper for `lace_mesh` (Issue #77)
# ---------------------------------------------------------------------------

LACE_MESH_OPENWORK_PROMPT_CUE = (
    "openwork lace mesh with clear perforations between fine threads"
)

_LACE_OPENWORK_CUE_CANDIDATES: tuple[str, ...] = (
    LACE_MESH_OPENWORK_PROMPT_CUE,
    "openwork mesh perforations between fine threads",
    "openwork mesh perforations",
)
_LACE_HAS_OPENWORK_RE = re.compile(r"\b(?:openwork|eyelet|bobbinet|guipure)\b", re.IGNORECASE)
_LACE_HAS_PERFORATION_RE = re.compile(
    r"\b(?:perforation|perforations|perforated|holes|gaps|see[- ]?through\s+mesh|mesh\s+openings)\b",
    re.IGNORECASE,
)
_CLIP_TOKEN_PIECE_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def _estimate_clip_token_count(text: str) -> int:
    """Conservative stdlib CLIP BPE token count estimate (excludes BOS/EOS)."""
    total = 0
    for piece in _CLIP_TOKEN_PIECE_RE.findall(text or ""):
        if piece.isascii() and piece.isalnum():
            total += max(1, (len(piece) + 5) // 6)
        elif piece.isascii():
            total += 1
        else:
            # Non-ASCII UTF-8 characters typically expand to 2-3 BPE byte tokens
            total += len(piece.encode("utf-8"))
    return total


def augment_lace_mesh_prompt(
    prompt: str,
    *,
    mode: str = "auto",
    name: str = "",
    opacity: float = 1.0,
    max_clip_tokens: int = 77,
) -> str:
    """Reinforce a `lace_mesh` prompt with compact openwork perforation cues.

    - Leaves `"preserve"`, `"tinted_glass"`, and opaque materials verbatim.
    - Stays idempotent if openwork + perforation cues are already present.
    - Respects SDXL's CLIP 77-token budget (leaving 2 tokens for BOS/EOS).
    """
    norm_mode = _normalize_mode(mode)
    eff_mode = (
        infer_material_translucency_mode(prompt=prompt, name=name, opacity=opacity)
        if norm_mode == "auto"
        else norm_mode
    )
    if eff_mode != "lace_mesh":
        return prompt

    base = (prompt or "").strip()
    if base and _LACE_HAS_OPENWORK_RE.search(base) and _LACE_HAS_PERFORATION_RE.search(base):
        return prompt

    # Reserve 2 tokens for CLIP <|startoftext|> and <|endoftext|>
    budget = max(0, int(max_clip_tokens) - 2)
    base_tokens = _estimate_clip_token_count(base)
    if base_tokens >= budget:
        return prompt

    for cue in _LACE_OPENWORK_CUE_CANDIDATES:
        candidate = f"{base}, {cue}" if base else cue
        if _estimate_clip_token_count(candidate) <= budget:
            return candidate
    return prompt


def _normalize_mode(mode: str) -> str:
    if not isinstance(mode, str):
        raise ValueError(
            f"Interior alpha mode must be a string in {VALID_INTERIOR_ALPHA_MODES}, got {type(mode).__name__}"
        )
    cleaned = mode.strip().lower()
    if cleaned not in VALID_INTERIOR_ALPHA_MODES:
        raise ValueError(
            f"Unsupported interior alpha mode {mode!r}; expected one of {VALID_INTERIOR_ALPHA_MODES}"
        )
    return cleaned


def infer_material_translucency_mode(
    prompt: str = "",
    name: str = "",
    opacity: float = 1.0,
) -> str:
    """Classify a material into `'lace_mesh'`, `'tinted_glass'`, or `'preserve'`.

    Priority rules:
    1. Explicit opaque negations (`opaque`, `不透明`, `透けない`, etc.) -> `'preserve'`.
    2. Lace / mesh / embroidery cues -> `'lace_mesh'` (takes precedence over generic
       translucent words so phrases like `'透けるレース'` stay `'lace_mesh'`).
    3. Glass / crystal / water / ice / translucent cues -> `'tinted_glass'`.
    4. Explicit opaque materials (wood, metal, stone, cloth, etc.) -> `'preserve'`.
    5. Unspecified material with explicit low `opacity <= 0.85` -> `'tinted_glass'`;
       otherwise `'preserve'`.
    """
    text = f"{name or ''} {prompt or ''}".strip()

    if text and _OPAQUE_NEGATION_RE.search(text):
        return "preserve"

    if text and _LACE_MESH_RE.search(text):
        return "lace_mesh"

    if text:
        if _TINTED_GLASS_EN_RE.search(text):
            return "tinted_glass"
        cleaned_jp = _JP_WATER_COMPOUND_NOISE_RE.sub(" ", text)
        if _TINTED_GLASS_JP_RE.search(cleaned_jp):
            return "tinted_glass"
        if _OPAQUE_MATERIAL_RE.search(text):
            return "preserve"

    try:
        op = float(opacity)
    except (TypeError, ValueError):
        op = 1.0
    if math.isfinite(op) and 0.0 < op <= 0.85:
        return "tinted_glass"

    return "preserve"


# ---------------------------------------------------------------------------
# Internal helpers & normalized material records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ResolvedMaterial:
    material_id: str
    name: str
    prompt: str
    opacity: float
    mask_weights: bytes
    mode: str  # "preserve" | "lace_mesh" | "tinted_glass"


def _extract_material_fields(mat: Any, index: int) -> tuple[str, str, str, float, bytes]:
    if isinstance(mat, Mapping):
        mat_id = str(mat.get("id") or mat.get("material_id") or f"material_{index}")
        name = str(mat.get("name") or mat.get("material_name") or "")
        prompt = str(mat.get("prompt") or mat.get("material_prompt") or "")
        opacity = float(mat.get("opacity", 1.0))
        raw_mask = mat.get("mask_weights")
    else:
        mat_id = str(getattr(mat, "id", None) or getattr(mat, "material_id", None) or f"material_{index}")
        name = str(getattr(mat, "name", None) or getattr(mat, "material_name", None) or "")
        prompt = str(getattr(mat, "prompt", None) or getattr(mat, "material_prompt", None) or "")
        opacity = float(getattr(mat, "opacity", 1.0))
        raw_mask = getattr(mat, "mask_weights", None)

    if raw_mask is None:
        raise ValueError(f"Material '{mat_id}' is missing 'mask_weights'")
    mask_bytes = bytes(raw_mask) if not isinstance(raw_mask, bytes) else raw_mask
    return mat_id, name, prompt, opacity, mask_bytes


def _resolve_material_mode(
    mat_id: str,
    name: str,
    prompt: str,
    opacity: float,
    mode_overrides: str | Mapping[str, str] | None,
) -> str:
    requested = "auto"
    if isinstance(mode_overrides, str):
        requested = _normalize_mode(mode_overrides)
    elif isinstance(mode_overrides, Mapping):
        if mat_id in mode_overrides:
            requested = _normalize_mode(mode_overrides[mat_id])
        elif "*" in mode_overrides:
            requested = _normalize_mode(mode_overrides["*"])
        elif "__default__" in mode_overrides:
            requested = _normalize_mode(mode_overrides["__default__"])
    elif mode_overrides is not None:
        raise ValueError(
            f"mode_overrides must be None, a mode string, or a mapping, got {type(mode_overrides).__name__}"
        )

    if requested == "auto":
        return infer_material_translucency_mode(prompt=prompt, name=name, opacity=opacity)
    return requested


def _validate_backdrop_rgb(backdrop_rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    if len(backdrop_rgb) != 3:
        raise ValueError(f"backdrop_rgb must be a 3-tuple of ints, got {backdrop_rgb!r}")
    br, bg, bb = int(backdrop_rgb[0]), int(backdrop_rgb[1]), int(backdrop_rgb[2])
    if not (0 <= br <= 255 and 0 <= bg <= 255 and 0 <= bb <= 255):
        raise ValueError(f"backdrop_rgb channels must be in 0..255, got {backdrop_rgb!r}")
    return (br, bg, bb)


def _round_u8_float(val: float) -> int:
    if val <= 0.0:
        return 0
    if val >= 255.0:
        return 255
    return int(val + 0.5)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge0 == edge1:
        return 1.0 if x >= edge1 else 0.0
    t = (x - edge0) / (edge1 - edge0)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


def _smoothstep_numpy(edge0: float, edge1: float, x: Any) -> Any:
    assert _NP is not None
    t = _NP.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bbox_from_mask_bytes(mask: bytes, width: int, height: int) -> tuple[int, int, int, int] | None:
    if _NP is not None:
        arr = _NP.frombuffer(mask, dtype=_NP.uint8).reshape(height, width)
        nz = arr > 0
        if not bool(nz.any()):
            return None
        ys = _NP.flatnonzero(nz.any(axis=1))
        xs = _NP.flatnonzero(nz.any(axis=0))
        return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)

    nz_b = mask.translate(_NONZERO_TO_01)
    if b"\x01" not in nz_b:
        return None
    zero_row = b"\x00" * width
    min_y = height
    max_y = -1
    min_x = width
    max_x = -1
    off = 0
    for y in range(height):
        row = nz_b[off : off + width]
        off += width
        if row != zero_row:
            if y < min_y:
                min_y = y
            max_y = y
            fx = row.find(1)
            if fx < min_x:
                min_x = fx
            lx = row.rfind(1)
            if lx > max_x:
                max_x = lx
    if max_y < 0:
        return None
    return (min_x, min_y, max_x + 1, max_y + 1)


# ---------------------------------------------------------------------------
# Lace mesh interior translucency (NumPy + pure-stdlib exact parity)
# ---------------------------------------------------------------------------

_LACE_STRICT_CORE_D = 4.5
_LACE_STRICT_CORE_CHROMA = 6.0
_LACE_FLAT_CORE_D = 9.5
_LACE_FLAT_CORE_CHROMA = 6.5
_LACE_FLAT_NEIGHBOR_D = 11.0
_LACE_BG_CAND_D = 12.0
_LACE_BG_CAND_CHROMA = 8.0
_LACE_RIM_MAX_PERP_SQ = 30.0 * 30.0
_LACE_MIN_PROJECTION_ALPHA = 0.06
_LACE_OPAQUE_PROJECTION_ALPHA = 0.95

# Adaptive local-contrast / low-chroma inter-thread shaded pore detection (Issue #77)
_LACE_PORE_RAY_SCALES: tuple[tuple[int, int], ...] = ((1, 5), (4, 12))
_LACE_PORE_MIN_RAY_COUNT = 2
_LACE_PORE_DIR_MIN_DELTA_Y = 10.0
_LACE_PORE_MIN_REF_Y = 100.0
_LACE_PORE_MIN_DELTA_Y = 14.0
_LACE_PORE_NEUTRAL_MIN_DELTA_Y = 22.0
_LACE_PORE_MAX_CHROMA = 32
_LACE_PORE_MAX_SAT = 0.18
_LACE_PORE_CHROMATIC_MIN_REF_SAT = 0.085
_LACE_PORE_CHROMATIC_MIN_REF_CHROMA = 18.0
_LACE_PORE_MAX_SAT_RATIO = 0.78
_LACE_PORE_MAX_CHROMA_RATIO = 0.72
_LACE_PORE_MIN_CHROMA_DROP = 8.0
_LACE_PORE_NEUTRAL_MAX_CHROMA = 14
_LACE_PORE_NEUTRAL_MAX_SAT = 0.075
_LACE_PORE_OPEN_STRENGTH = 0.88
_LACE_PORE_RIM_MIN_V_SQ = 100.0
_LACE_PORE_RIM_MIN_T = 0.05
_LACE_PORE_RIM_MAX_T = 0.75
# Adaptive tinted ambient-occlusion cavity detection inside bright/pastel openwork lace (Issue #77)
_LACE_AO_MIN_REF_Y = 204.0
_LACE_AO_MAX_REF_SAT = 0.18
_LACE_AO_MAX_REF_CHROMA = 44.0
_LACE_AO_MAX_CHROMA = 76
_LACE_AO_MAX_SAT = 0.38
_LACE_AO_DEEP_Y_MAX = 135.0
_LACE_AO_DEEP_MIN_DELTA_Y = 65.0
_LACE_AO_DEEP_MAX_CHROMA = 105
_LACE_AO_MIN_DELTA_Y = 15.5
_LACE_AO_MIN_SAT_RATIO = 1.22
_LACE_AO_MIN_CHROMA_GAIN = 4.0
_LACE_AO_DEEP_SKIP_CGAIN_DELTA_Y = 38.0
_LACE_AO_MIN_HUE_COS_SQ = 0.35 * 0.35
_LACE_AO_OPEN_STRENGTH = 0.62
# Chromatic-enclosed near-backdrop neutral openings inside colored lace
_LACE_OFFWHITE_MAX_D = 30.0
_LACE_OFFWHITE_MAX_D_CHR = 8.0
_LACE_OFFWHITE_MAX_CHROMA = 12
_LACE_OFFWHITE_MAX_SAT = 0.06
_LACE_OFFWHITE_MIN_REF_CHROMA = 24.0
_LACE_OFFWHITE_MIN_REF_SAT = 0.11
_LACE_OFFWHITE_MIN_CHROMA_DROP = 16.0
_LACE_OFFWHITE_MAX_SAT_RATIO = 0.45


def _build_prefix_2d_rows_stdlib(grid: list[int] | bytearray, rh: int, rw: int) -> list[list[int]]:
    acc = itertools.accumulate
    add = operator.add
    prev = [0] * (rw + 1)
    rows = [prev]
    app = rows.append
    off = 0
    for _ in range(rh):
        nxt_off = off + rw
        cur = list(map(add, prev, acc(grid[off:nxt_off], initial=0)))
        app(cur)
        prev = cur
        off = nxt_off
    return rows


def _build_prefix_2d_stdlib(grid: list[int], rh: int, rw: int) -> list[int]:
    w1 = rw + 1
    p = [0] * ((rh + 1) * w1)
    for y in range(rh):
        row_acc = 0
        g_off = y * rw
        p_cur = (y + 1) * w1
        p_prev = y * w1
        for x in range(rw):
            row_acc += grid[g_off + x]
            p[p_cur + x + 1] = p[p_prev + x + 1] + row_acc
    return p


def _rect_sum_stdlib(p: list[int], w1: int, y0: int, x0: int, y1: int, x1: int) -> int:
    return p[y1 * w1 + x1] - p[y0 * w1 + x1] - p[y1 * w1 + x0] + p[y0 * w1 + x0]


def _build_prefix_2d_numpy(grid: Any) -> Any:
    assert _NP is not None
    rh, rw = grid.shape
    p = _NP.zeros((rh + 1, rw + 1), dtype=_NP.int64)
    p[1:, 1:] = _NP.cumsum(_NP.cumsum(grid.astype(_NP.int64), axis=0), axis=1)
    return p


def _rect_sum_numpy(p: Any, y0: Any, x0: Any, y1: Any, x1: Any) -> Any:
    return p[y1, x1] - p[y0, x1] - p[y1, x0] + p[y0, x0]


def _apply_lace_mesh_stdlib(
    gen_r: bytes,
    gen_g: bytes,
    gen_b: bytes,
    gen_a: bytes,
    mat_weights: bytes,
    opaque_block_weights: bytes | None,
    width: int,
    height: int,
    backdrop_rgb: tuple[int, int, int],
    *,
    exterior_refined: bool,
) -> tuple[bytes, bytes, bytes, bytes]:
    bbox = _bbox_from_mask_bytes(mat_weights, width, height)
    if bbox is None:
        return gen_r, gen_g, gen_b, gen_a

    x0, y0, x1, y1 = bbox
    # Expand analysis ROI by 1px for boundary neighborhood queries
    rx0 = max(0, x0 - 1)
    ry0 = max(0, y0 - 1)
    rx1 = min(width, x1 + 1)
    ry1 = min(height, y1 + 1)
    rw = rx1 - rx0
    rh = ry1 - ry0
    roi_n = rw * rh
    w1 = rw + 1

    br, bg, bb = backdrop_rgb
    b_rg = br - bg
    b_gb = bg - bb
    b_rb = br - bb

    in_lace = bytearray(roi_n)
    d_arr = [0.0] * roi_n
    c_arr = [0.0] * roi_n
    bg_cand = bytearray(roi_n)
    roi_r = [0] * roi_n
    roi_g = [0] * roi_n
    roi_b = [0] * roi_n
    roi_y_int = [0] * roi_n
    roi_m_int = [0] * roi_n
    roi_c_int = [0] * roi_n
    roi_s = [0.0] * roi_n

    sqrt = math.sqrt
    d_r_lut = [0.299 * (i - br) * (i - br) for i in range(256)]
    d_g_lut = [0.587 * (i - bg) * (i - bg) for i in range(256)]
    d_b_lut = [0.114 * (i - bb) * (i - bb) for i in range(256)]
    has_ob = opaque_block_weights is not None
    in_lace_cnt = 0
    in_min_y_int = 255000
    in_max_y_int = 0
    has_bg_cand = False
    has_ow_raw = False
    ow_raw = bytearray(roi_n)

    for ly in range(rh):
        gy = ry0 + ly
        g_row = gy * width
        l_row = ly * rw
        for lx in range(rw):
            gx = rx0 + lx
            gidx = g_row + gx
            lidx = l_row + lx
            mw = mat_weights[gidx]
            if mw == 0 or gen_a[gidx] == 0:
                continue
            if has_ob and opaque_block_weights[gidx] >= mw:
                continue
            in_lace[lidx] = 1
            in_lace_cnt += 1
            pr = gen_r[gidx]
            pg = gen_g[gidx]
            pb = gen_b[gidx]
            roi_r[lidx] = pr
            roi_g[lidx] = pg
            roi_b[lidx] = pb
            yv_int = 299 * pr + 587 * pg + 114 * pb
            roi_y_int[lidx] = yv_int
            if yv_int < in_min_y_int:
                in_min_y_int = yv_int
            if yv_int > in_max_y_int:
                in_max_y_int = yv_int
            cmax = pr if pr >= pg and pr >= pb else (pg if pg >= pb else pb)
            cmin = pr if pr <= pg and pr <= pb else (pg if pg <= pb else pb)
            c_int = cmax - cmin
            roi_m_int[lidx] = cmax
            roi_c_int[lidx] = c_int
            s_val = (float(c_int) / float(cmax)) if cmax > 0 else 0.0
            roi_s[lidx] = s_val

            d_rgb = sqrt(d_r_lut[pr] + d_g_lut[pg] + d_b_lut[pb])
            dc1 = abs((pr - pg) - b_rg)
            dc2 = abs((pg - pb) - b_gb)
            dc3 = abs((pr - pb) - b_rb)
            d_chr = float(dc1 if dc1 >= dc2 and dc1 >= dc3 else (dc2 if dc2 >= dc3 else dc3))
            d_val = d_rgb + 0.45 * d_chr
            d_arr[lidx] = d_val
            c_arr[lidx] = d_chr
            if d_val <= _LACE_BG_CAND_D and d_chr <= _LACE_BG_CAND_CHROMA:
                bg_cand[lidx] = 1
                has_bg_cand = True
            elif (
                d_val <= _LACE_OFFWHITE_MAX_D
                and d_chr <= _LACE_OFFWHITE_MAX_D_CHR
                and c_int <= _LACE_OFFWHITE_MAX_CHROMA
                and s_val <= _LACE_OFFWHITE_MAX_SAT
            ):
                ow_raw[lidx] = 1
                has_ow_raw = True

    if in_lace_cnt == 0:
        return gen_r, gen_g, gen_b, gen_a

    # Pass 1A: identify confirmed uniform backdrop-matching mesh opening cores
    hole_core = bytearray(roi_n)
    has_hole_core = False
    if has_bg_cand:
        pos = bg_cand.find(1, 0)
        while pos != -1:
            lidx = pos
            pos = bg_cand.find(1, pos + 1)
            d_val = d_arr[lidx]
            d_chr = c_arr[lidx]
            if d_val > _LACE_FLAT_CORE_D or d_chr > _LACE_FLAT_CORE_CHROMA:
                continue

            ly = lidx // rw
            lx = lidx - ly * rw
            bg_n8 = 0
            for dy in (-1, 0, 1):
                ny = ly + dy
                if 0 <= ny < rh:
                    n_row = ny * rw
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = lx + dx
                        if 0 <= nx < rw and bg_cand[n_row + nx]:
                            bg_n8 += 1
            if bg_n8 < 3:
                continue

            if d_val <= _LACE_STRICT_CORE_D and d_chr <= _LACE_STRICT_CORE_CHROMA:
                hole_core[lidx] = 1
                has_hole_core = True
                continue

            max_n4_d = 0.0
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx = lx + dx
                ny = ly + dy
                if 0 <= nx < rw and 0 <= ny < rh:
                    nidx = ny * rw + nx
                    if in_lace[nidx] and d_arr[nidx] > max_n4_d:
                        max_n4_d = d_arr[nidx]
            if max_n4_d <= _LACE_FLAT_NEIGHBOR_D:
                hole_core[lidx] = 1
                has_hole_core = True

    # Pass 1B: detect chromatic-enclosed near-backdrop neutral openings inside colored lace
    if has_ow_raw:
        if has_hole_core:
            ref_1b = [1 if (in_lace[i] and not hole_core[i]) else 0 for i in range(roi_n)]
            c_1b = [roi_c_int[i] if ref_1b[i] else 0 for i in range(roi_n)]
            m_1b = [roi_m_int[i] if ref_1b[i] else 0 for i in range(roi_n)]
            # Re-check ow_raw excluding hole_core
            for i in range(roi_n):
                if hole_core[i]:
                    ow_raw[i] = 0
        else:
            ref_1b = in_lace
            c_1b = roi_c_int
            m_1b = roi_m_int

        p_cnt_1b = _build_prefix_2d_rows_stdlib(ref_1b, rh, rw)
        p_c_1b = _build_prefix_2d_rows_stdlib(c_1b, rh, rw)
        p_m_1b = _build_prefix_2d_rows_stdlib(m_1b, rh, rw)

        ow_cand = bytearray(roi_n)
        has_ow_cand = False
        pos = ow_raw.find(1, 0)
        while pos != -1:
            lidx = pos
            pos = ow_raw.find(1, pos + 1)
            ly = lidx // rw
            lx = lidx - ly * rw
            c_px = float(roi_c_int[lidx])
            s_px = roi_s[lidx]
            enc_cnt = 0
            has_v = False
            has_h = False
            for d_idx in range(4):
                best_c = -1.0
                best_s = 0.0
                for r_in, r_out in _LACE_PORE_RAY_SCALES:
                    if d_idx == 0:
                        q_y0 = 0 if ly < r_out else ly - r_out
                        q_y1 = 0 if ly < r_in else ly - r_in
                        q_x0, q_x1 = lx, lx + 1
                    elif d_idx == 1:
                        q_y0 = rh if ly + r_in + 1 > rh else ly + r_in + 1
                        q_y1 = rh if ly + r_out + 1 > rh else ly + r_out + 1
                        q_x0, q_x1 = lx, lx + 1
                    elif d_idx == 2:
                        q_y0, q_y1 = ly, ly + 1
                        q_x0 = 0 if lx < r_out else lx - r_out
                        q_x1 = 0 if lx < r_in else lx - r_in
                    else:
                        q_y0, q_y1 = ly, ly + 1
                        q_x0 = rw if lx + r_in + 1 > rw else lx + r_in + 1
                        q_x1 = rw if lx + r_out + 1 > rw else lx + r_out + 1
                    if q_y1 <= q_y0 or q_x1 <= q_x0:
                        continue
                    py1 = p_cnt_1b[q_y1]
                    py0 = p_cnt_1b[q_y0]
                    cnt = py1[q_x1] - py0[q_x1] - py1[q_x0] + py0[q_x0]
                    if cnt < _LACE_PORE_MIN_RAY_COUNT:
                        continue
                    cy1 = p_c_1b[q_y1]
                    cy0 = p_c_1b[q_y0]
                    cs = cy1[q_x1] - cy0[q_x1] - cy1[q_x0] + cy0[q_x0]
                    cd = float(cs) / float(cnt)
                    if cd > best_c:
                        my1 = p_m_1b[q_y1]
                        my0 = p_m_1b[q_y0]
                        ms = my1[q_x1] - my0[q_x1] - my1[q_x0] + my0[q_x0]
                        best_c = cd
                        best_s = (float(cs) / float(ms)) if ms > 0 else 0.0
                if (
                    best_c >= _LACE_OFFWHITE_MIN_REF_CHROMA
                    and best_s >= _LACE_OFFWHITE_MIN_REF_SAT
                    and (best_c - c_px) >= _LACE_OFFWHITE_MIN_CHROMA_DROP
                    and (s_px / best_s) <= _LACE_OFFWHITE_MAX_SAT_RATIO
                ):
                    enc_cnt += 1
                    if d_idx < 2:
                        has_v = True
                    else:
                        has_h = True
            if enc_cnt >= 3 and has_v and has_h:
                ow_cand[lidx] = 1
                has_ow_cand = True

        if has_ow_cand:
            ow_add = bytearray(roi_n)
            pos = ow_cand.find(1, 0)
            while pos != -1:
                lidx = pos
                pos = ow_cand.find(1, pos + 1)
                ly = lidx // rw
                lx = lidx - ly * rw
                n8 = 0
                for dy in (-1, 0, 1):
                    ny = ly + dy
                    if 0 <= ny < rh:
                        n_row = ny * rw
                        for dx in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            nx = lx + dx
                            if 0 <= nx < rw and (ow_cand[n_row + nx] or hole_core[n_row + nx]):
                                n8 += 1
                if n8 >= 3:
                    ow_add[lidx] = 1
            pos = ow_add.find(1, 0)
            while pos != -1:
                hole_core[pos] = 1
                has_hole_core = True
                pos = ow_add.find(1, pos + 1)

    out_r = bytearray(gen_r)
    out_g = bytearray(gen_g)
    out_b = bytearray(gen_b)
    out_a = bytearray(gen_a)
    rim_mask = bytearray(roi_n)

    # Pass 1C: apply backdrop-matching hole cores & 1px AA rims with decontamination
    if b"\x01" in hole_core:
        for ly in range(rh):
            l_row = ly * rw
            for lx in range(rw):
                lidx = l_row + lx
                if not in_lace[lidx] or hole_core[lidx]:
                    continue
                adj = False
                for dy in (-1, 0, 1):
                    ny = ly + dy
                    if 0 <= ny < rh:
                        n_row = ny * rw
                        for dx in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            nx = lx + dx
                            if 0 <= nx < rw and hole_core[n_row + nx]:
                                adj = True
                                break
                        if adj:
                            break
                if adj:
                    rim_mask[lidx] = 1

        for ly in range(rh):
            gy = ry0 + ly
            g_row = gy * width
            l_row = ly * rw
            for lx in range(rw):
                lidx = l_row + lx
                if not in_lace[lidx]:
                    continue
                gx = rx0 + lx
                gidx = g_row + gx
                mw = mat_weights[gidx]
                a_in = gen_a[gidx]

                if hole_core[lidx]:
                    if mw == 255:
                        out_r[gidx] = 0
                        out_g[gidx] = 0
                        out_b[gidx] = 0
                        out_a[gidx] = 0
                    else:
                        inv_m = 255 - mw
                        a_new = (a_in * inv_m + 127) // 255
                        if a_new == 0:
                            out_r[gidx] = 0
                            out_g[gidx] = 0
                            out_b[gidx] = 0
                            out_a[gidx] = 0
                        else:
                            out_a[gidx] = a_new
                    continue

                if not rim_mask[lidx]:
                    continue

                pr = gen_r[gidx]
                pg = gen_g[gidx]
                pb = gen_b[gidx]
                ux = float(pr - br)
                uy = float(pg - bg)
                uz = float(pb - bb)
                u_sq = ux * ux + uy * uy + uz * uz

                best_key: tuple[int, float, float] | None = None
                best_perp_sq = 1e18
                best_v_sq = 0.0
                best_fg: tuple[int, int, int] | None = None

                for dy in (-2, -1, 0, 1, 2):
                    ny = ly + dy
                    if not (0 <= ny < rh):
                        continue
                    ngy = ry0 + ny
                    n_row = ny * rw
                    ng_row = ngy * width
                    for dx in (-2, -1, 0, 1, 2):
                        nx = lx + dx
                        if not (0 <= nx < rw):
                            continue
                        nidx = n_row + nx
                        if not in_lace[nidx] or hole_core[nidx] or rim_mask[nidx]:
                            continue
                        ngidx = ng_row + (rx0 + nx)
                        fr = gen_r[ngidx]
                        fg = gen_g[ngidx]
                        fb = gen_b[ngidx]
                        vx = float(fr - br)
                        vy = float(fg - bg)
                        vz = float(fb - bb)
                        v_sq = vx * vx + vy * vy + vz * vz
                        if v_sq < 64.0:
                            continue
                        dot = ux * vx + uy * vy + uz * vz
                        t = dot / v_sq
                        if t < 0.0:
                            t = 0.0
                        elif t > 1.0:
                            t = 1.0
                        ex = ux - t * vx
                        ey = uy - t * vy
                        ez = uz - t * vz
                        perp_sq = ex * ex + ey * ey + ez * ez
                        cand_key = (0, -v_sq, perp_sq) if perp_sq <= 4.0 else (1, perp_sq, -v_sq)
                        if best_key is None or cand_key < best_key:
                            best_key = cand_key
                            best_perp_sq = perp_sq
                            best_v_sq = v_sq
                            best_fg = (fr, fg, fb)

                if best_fg is None or best_perp_sq > _LACE_RIM_MAX_PERP_SQ:
                    continue

                fr, fg, fb = best_fg
                if u_sq >= best_v_sq * 0.96:
                    continue

                vx = float(fr - br)
                vy = float(fg - bg)
                vz = float(fb - bb)
                a_proj = (ux * vx + uy * vy + uz * vz) / best_v_sq
                if a_proj < 0.0:
                    a_proj = 0.0
                elif a_proj > 1.0:
                    a_proj = 1.0

                if a_proj >= _LACE_OPAQUE_PROJECTION_ALPHA:
                    continue

                if a_proj < _LACE_MIN_PROJECTION_ALPHA:
                    a_target = 0
                    nr, ng, nb = 0, 0, 0
                else:
                    a_target = max(1, min(254, _round_u8_float(a_proj * 255.0)))
                    if exterior_refined and a_in < 255:
                        if a_in <= a_target:
                            continue
                        nr, ng, nb = pr, pg, pb
                    else:
                        inv_a = 1.0 - a_proj
                        ur = (float(pr) - inv_a * float(br)) / a_proj
                        ug = (float(pg) - inv_a * float(bg)) / a_proj
                        ub = (float(pb) - inv_a * float(bb)) / a_proj
                        ur = 0.0 if ur < 0.0 else (255.0 if ur > 255.0 else ur)
                        ug = 0.0 if ug < 0.0 else (255.0 if ug > 255.0 else ug)
                        ub = 0.0 if ub < 0.0 else (255.0 if ub > 255.0 else ub)
                        if a_proj < 0.25:
                            pull = (0.25 - a_proj) / 0.25
                            keep = 1.0 - pull
                            ur = keep * ur + pull * float(fr)
                            ug = keep * ug + pull * float(fg)
                            ub = keep * ub + pull * float(fb)
                        nr = _round_u8_float(ur)
                        ng = _round_u8_float(ug)
                        nb = _round_u8_float(ub)

                a_eff = a_target if a_target < a_in else a_in

                if mw == 255:
                    if a_eff == 0:
                        out_r[gidx] = 0
                        out_g[gidx] = 0
                        out_b[gidx] = 0
                        out_a[gidx] = 0
                    else:
                        out_r[gidx] = nr
                        out_g[gidx] = ng
                        out_b[gidx] = nb
                        out_a[gidx] = a_eff
                else:
                    inv_m = 255 - mw
                    a_blend = (a_in * inv_m + a_eff * mw + 127) // 255
                    if a_blend == 0:
                        out_r[gidx] = 0
                        out_g[gidx] = 0
                        out_b[gidx] = 0
                        out_a[gidx] = 0
                    else:
                        wo = a_in * inv_m
                        wn = a_eff * mw
                        wt = wo + wn
                        half = wt >> 1
                        out_r[gidx] = (pr * wo + nr * wn + half) // wt
                        out_g[gidx] = (pg * wo + ng * wn + half) // wt
                        out_b[gidx] = (pb * wo + nb * wn + half) // wt
                        out_a[gidx] = a_blend

    # Pass 2: adaptive local-contrast recessed inter-thread pores (desaturated/neutral & pastel tinted-AO cavities)
    if not has_hole_core:
        valid_ref = in_lace
        valid_cnt = in_lace_cnt
        min_y_int = in_min_y_int
        max_y_int = in_max_y_int
        vr_y = roi_y_int
        vr_c = roi_c_int
        vr_m = roi_m_int
        vr_r = roi_r
        vr_g = roi_g
        vr_b = roi_b
    else:
        valid_ref = bytearray(roi_n)
        valid_cnt = 0
        min_y_int = 255000
        max_y_int = 0
        vr_y = [0] * roi_n
        vr_c = [0] * roi_n
        vr_m = [0] * roi_n
        vr_r = [0] * roi_n
        vr_g = [0] * roi_n
        vr_b = [0] * roi_n
        for i in range(roi_n):
            if in_lace[i] and not hole_core[i] and not rim_mask[i]:
                valid_ref[i] = 1
                valid_cnt += 1
                yv = roi_y_int[i]
                if yv < min_y_int:
                    min_y_int = yv
                if yv > max_y_int:
                    max_y_int = yv
                vr_y[i] = yv
                vr_c[i] = roi_c_int[i]
                vr_m[i] = roi_m_int[i]
                vr_r[i] = roi_r[i]
                vr_g[i] = roi_g[i]
                vr_b[i] = roi_b[i]

    min_delta_y_int = int(_LACE_PORE_MIN_DELTA_Y * 1000.0)
    if valid_cnt < 16 or (max_y_int - min_y_int) < min_delta_y_int:
        return bytes(out_r), bytes(out_g), bytes(out_b), bytes(out_a)

    p_cnt = _build_prefix_2d_rows_stdlib(valid_ref, rh, rw)
    p_y = _build_prefix_2d_rows_stdlib(vr_y, rh, rw)
    p_c = _build_prefix_2d_rows_stdlib(vr_c, rh, rw)
    p_m = _build_prefix_2d_rows_stdlib(vr_m, rh, rw)
    p_r: list[list[int]] | None = None
    p_g: list[list[int]] | None = None
    p_b: list[list[int]] | None = None

    pore_cand = bytearray(roi_n)
    pore_is_ao = bytearray(roi_n)
    pore_str = [0.0] * roi_n
    has_pore_cand = False
    y_cut_int = max_y_int - min_delta_y_int

    for ly in range(rh):
        l_row = ly * rw
        for lx in range(rw):
            lidx = l_row + lx
            if not valid_ref[lidx]:
                continue
            y_px_i = roi_y_int[lidx]
            if y_px_i > y_cut_int:
                continue
            c_px_i = roi_c_int[lidx]
            s_px = roi_s[lidx]
            y_px = float(y_px_i) / 1000.0
            is_deep_cand = (y_px <= _LACE_AO_DEEP_Y_MAX) and (c_px_i <= _LACE_AO_DEEP_MAX_CHROMA)
            if not is_deep_cand and (c_px_i > _LACE_AO_MAX_CHROMA or s_px > _LACE_AO_MAX_SAT):
                continue
            c_px = float(c_px_i)

            y_sum_b = 0.0
            c_sum_b = 0.0
            s_sum_b = 0.0
            b_qy0 = [0, 0, 0, 0]
            b_qx0 = [0, 0, 0, 0]
            b_qy1 = [0, 0, 0, 0]
            b_qx1 = [0, 0, 0, 0]
            b_cnt_arr = [0, 0, 0, 0]
            b_cnt = 0
            has_v = False
            has_h = False

            for d_idx in range(4):
                best_y = -1.0
                best_c = 0.0
                best_s = 0.0
                best_q = (0, 0, 0, 0, 0)
                for r_in, r_out in _LACE_PORE_RAY_SCALES:
                    if d_idx == 0:
                        q_y0 = 0 if ly < r_out else ly - r_out
                        q_y1 = 0 if ly < r_in else ly - r_in
                        q_x0, q_x1 = lx, lx + 1
                    elif d_idx == 1:
                        q_y0 = rh if ly + r_in + 1 > rh else ly + r_in + 1
                        q_y1 = rh if ly + r_out + 1 > rh else ly + r_out + 1
                        q_x0, q_x1 = lx, lx + 1
                    elif d_idx == 2:
                        q_y0, q_y1 = ly, ly + 1
                        q_x0 = 0 if lx < r_out else lx - r_out
                        q_x1 = 0 if lx < r_in else lx - r_in
                    else:
                        q_y0, q_y1 = ly, ly + 1
                        q_x0 = rw if lx + r_in + 1 > rw else lx + r_in + 1
                        q_x1 = rw if lx + r_out + 1 > rw else lx + r_out + 1
                    if q_y1 <= q_y0 or q_x1 <= q_x0:
                        continue
                    py1 = p_cnt[q_y1]
                    py0 = p_cnt[q_y0]
                    cnt = py1[q_x1] - py0[q_x1] - py1[q_x0] + py0[q_x0]
                    if cnt < _LACE_PORE_MIN_RAY_COUNT:
                        continue
                    yy1 = p_y[q_y1]
                    yy0 = p_y[q_y0]
                    ys = yy1[q_x1] - yy0[q_x1] - yy1[q_x0] + yy0[q_x0]
                    yd = float(ys) / (1000.0 * float(cnt))
                    if yd > best_y:
                        cy1 = p_c[q_y1]
                        cy0 = p_c[q_y0]
                        cs = cy1[q_x1] - cy0[q_x1] - cy1[q_x0] + cy0[q_x0]
                        my1 = p_m[q_y1]
                        my0 = p_m[q_y0]
                        ms = my1[q_x1] - my0[q_x1] - my1[q_x0] + my0[q_x0]
                        best_y = yd
                        best_c = float(cs) / float(cnt)
                        best_s = (float(cs) / float(ms)) if ms > 0 else 0.0
                        best_q = (q_y0, q_x0, q_y1, q_x1, cnt)

                if best_y >= 0.0 and (best_y - y_px) >= _LACE_PORE_DIR_MIN_DELTA_Y:
                    y_sum_b += best_y
                    c_sum_b += best_c
                    s_sum_b += best_s
                    b_qy0[b_cnt] = best_q[0]
                    b_qx0[b_cnt] = best_q[1]
                    b_qy1[b_cnt] = best_q[2]
                    b_qx1[b_cnt] = best_q[3]
                    b_cnt_arr[b_cnt] = best_q[4]
                    b_cnt += 1
                    if d_idx < 2:
                        has_v = True
                    else:
                        has_h = True

            if b_cnt < 3 or not (has_v and has_h):
                continue

            nb = float(b_cnt)
            y_ref = y_sum_b / nb
            c_ref = c_sum_b / nb
            s_ref = s_sum_b / nb
            if y_ref < _LACE_PORE_MIN_REF_Y:
                continue
            delta_y = y_ref - y_px
            if delta_y < _LACE_PORE_MIN_DELTA_Y:
                continue

            strength = 0.0
            branch_a_ok = False
            if c_px_i <= _LACE_PORE_MAX_CHROMA and s_px <= _LACE_PORE_MAX_SAT:
                if s_ref >= _LACE_PORE_CHROMATIC_MIN_REF_SAT and c_ref >= _LACE_PORE_CHROMATIC_MIN_REF_CHROMA:
                    sat_ratio = s_px / s_ref
                    c_ratio = c_px / c_ref
                    if (
                        sat_ratio <= _LACE_PORE_MAX_SAT_RATIO
                        and c_ratio <= _LACE_PORE_MAX_CHROMA_RATIO
                        and (c_ref - c_px) >= _LACE_PORE_MIN_CHROMA_DROP
                    ):
                        tl = (delta_y - 12.0) / 16.0
                        s_lum = 0.0 if tl <= 0.0 else (1.0 if tl >= 1.0 else tl * tl * (3.0 - 2.0 * tl))
                        ts = (sat_ratio - _LACE_PORE_MAX_SAT_RATIO) / (0.42 - _LACE_PORE_MAX_SAT_RATIO)
                        s_sat = 0.0 if ts <= 0.0 else (1.0 if ts >= 1.0 else ts * ts * (3.0 - 2.0 * ts))
                        cand_str = s_lum * (0.45 + 0.55 * s_sat)
                        if cand_str > 0.02:
                            strength = cand_str
                            branch_a_ok = True
                else:
                    if (
                        c_px_i <= _LACE_PORE_NEUTRAL_MAX_CHROMA
                        and s_px <= _LACE_PORE_NEUTRAL_MAX_SAT
                        and c_px <= c_ref + 3.0
                        and delta_y >= _LACE_PORE_NEUTRAL_MIN_DELTA_Y
                    ):
                        tl = (delta_y - 20.0) / 24.0
                        s_lum = 0.0 if tl <= 0.0 else (1.0 if tl >= 1.0 else tl * tl * (3.0 - 2.0 * tl))
                        ts = (s_px - 0.035) / (_LACE_PORE_NEUTRAL_MAX_SAT - 0.035)
                        s_sat = 1.0 - (0.0 if ts <= 0.0 else (1.0 if ts >= 1.0 else ts * ts * (3.0 - 2.0 * ts)))
                        cand_str = s_lum * (0.50 + 0.50 * s_sat)
                        if cand_str > 0.02:
                            strength = cand_str
                            branch_a_ok = True

            if branch_a_ok:
                pore_cand[lidx] = 1
                pore_str[lidx] = strength
                has_pore_cand = True
                continue

            # Branch B: bright/pastel raised lace threads enclosing same-hue tinted ambient-occlusion cavities
            if (
                y_ref >= _LACE_AO_MIN_REF_Y
                and s_ref > 0.0
                and s_ref <= _LACE_AO_MAX_REF_SAT
                and c_ref > 0.0
                and c_ref <= _LACE_AO_MAX_REF_CHROMA
                and delta_y >= _LACE_AO_MIN_DELTA_Y
            ):
                norm_cavity = (c_px_i <= _LACE_AO_MAX_CHROMA) and (s_px <= _LACE_AO_MAX_SAT)
                deep_cavity = (
                    (y_px <= _LACE_AO_DEEP_Y_MAX)
                    and (delta_y >= _LACE_AO_DEEP_MIN_DELTA_Y)
                    and (c_px_i <= _LACE_AO_DEEP_MAX_CHROMA)
                )
                sat_ratio = s_px / s_ref
                if (
                    (norm_cavity or deep_cavity)
                    and sat_ratio >= _LACE_AO_MIN_SAT_RATIO
                    and (
                        delta_y >= _LACE_AO_DEEP_SKIP_CGAIN_DELTA_Y
                        or (c_px - c_ref) >= _LACE_AO_MIN_CHROMA_GAIN
                    )
                ):
                    if p_r is None:
                        p_r = _build_prefix_2d_rows_stdlib(vr_r, rh, rw)
                        p_g = _build_prefix_2d_rows_stdlib(vr_g, rh, rw)
                        p_b = _build_prefix_2d_rows_stdlib(vr_b, rh, rw)
                    assert p_g is not None and p_b is not None
                    r_sum_b = 0.0
                    g_sum_b = 0.0
                    b_sum_b = 0.0
                    for bi in range(b_cnt):
                        qy0_i = b_qy0[bi]
                        qx0_i = b_qx0[bi]
                        qy1_i = b_qy1[bi]
                        qx1_i = b_qx1[bi]
                        cnt_f = float(b_cnt_arr[bi])
                        r_row1 = p_r[qy1_i]
                        r_row0 = p_r[qy0_i]
                        g_row1 = p_g[qy1_i]
                        g_row0 = p_g[qy0_i]
                        b_row1 = p_b[qy1_i]
                        b_row0 = p_b[qy0_i]
                        r_sum_b += float(r_row1[qx1_i] - r_row0[qx1_i] - r_row1[qx0_i] + r_row0[qx0_i]) / cnt_f
                        g_sum_b += float(g_row1[qx1_i] - g_row0[qx1_i] - g_row1[qx0_i] + g_row0[qx0_i]) / cnt_f
                        b_sum_b += float(b_row1[qx1_i] - b_row0[qx1_i] - b_row1[qx0_i] + b_row0[qx0_i]) / cnt_f
                    r_ref = r_sum_b / nb
                    g_ref = g_sum_b / nb
                    b_ref = b_sum_b / nb
                    vrx = r_ref - y_ref
                    vry = g_ref - y_ref
                    vrz = b_ref - y_ref
                    vpx = float(roi_r[lidx]) - y_px
                    vpy = float(roi_g[lidx]) - y_px
                    vpz = float(roi_b[lidx]) - y_px
                    nr_sq = vrx * vrx + vry * vry + vrz * vrz
                    np_sq = vpx * vpx + vpy * vpy + vpz * vpz
                    dot_h = vrx * vpx + vry * vpy + vrz * vpz
                    hue_ok = (
                        nr_sq < 16.0
                        or np_sq < 16.0
                        or (dot_h > 0.0 and (dot_h * dot_h) >= (_LACE_AO_MIN_HUE_COS_SQ * nr_sq * np_sq))
                    )
                    if hue_ok:
                        tl = (delta_y - 14.5) / 8.5
                        s_lum = 0.0 if tl <= 0.0 else (1.0 if tl >= 1.0 else tl * tl * (3.0 - 2.0 * tl))
                        tb = (sat_ratio - _LACE_AO_MIN_SAT_RATIO) / (1.55 - _LACE_AO_MIN_SAT_RATIO)
                        s_boost = 0.0 if tb <= 0.0 else (1.0 if tb >= 1.0 else tb * tb * (3.0 - 2.0 * tb))
                        ao_str = s_lum * (0.55 + 0.45 * s_boost)
                        if ao_str > 0.02:
                            pore_cand[lidx] = 1
                            pore_is_ao[lidx] = 1
                            pore_str[lidx] = ao_str
                            has_pore_cand = True

    if not has_pore_cand:
        return bytes(out_r), bytes(out_g), bytes(out_b), bytes(out_a)

    # Spatial coherence filter (n8 >= 3 rejects 1px dark pinpricks & thin seam artifacts)
    pore_core = bytearray(roi_n)
    core_a_target = [255] * roi_n
    has_pore_core = False
    pos = pore_cand.find(1, 0)
    while pos != -1:
        lidx = pos
        pos = pore_cand.find(1, pos + 1)
        ly = lidx // rw
        lx = lidx - ly * rw
        n8 = 0
        for dy in (-1, 0, 1):
            ny = ly + dy
            if 0 <= ny < rh:
                n_row = ny * rw
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = lx + dx
                    if 0 <= nx < rw and pore_cand[n_row + nx]:
                        n8 += 1
        if n8 >= 3:
            pore_core[lidx] = 1
            has_pore_core = True
            st = pore_str[lidx]
            open_thresh = _LACE_AO_OPEN_STRENGTH if pore_is_ao[lidx] else _LACE_PORE_OPEN_STRENGTH
            if st >= open_thresh:
                core_a_target[lidx] = 0
            else:
                core_a_target[lidx] = max(1, min(254, int((1.0 - st) * 255.0 + 0.5)))

    if not has_pore_core:
        return bytes(out_r), bytes(out_g), bytes(out_b), bytes(out_a)

    # 1-pass interior cavity fill: dark specks completely trapped inside carved pores
    fill_add = bytearray(roi_n)
    for ly in range(rh):
        l_row = ly * rw
        for lx in range(rw):
            lidx = l_row + lx
            if not valid_ref[lidx] or pore_core[lidx]:
                continue
            nb_cnt = 0
            nb_y_sum = 0
            for dy in (-1, 0, 1):
                ny = ly + dy
                if 0 <= ny < rh:
                    n_row = ny * rw
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = lx + dx
                        if 0 <= nx < rw:
                            nidx = n_row + nx
                            if pore_core[nidx]:
                                nb_cnt += 1
                                nb_y_sum += roi_y_int[nidx]
            if nb_cnt >= 5 and (roi_y_int[lidx] * nb_cnt) <= nb_y_sum:
                fill_add[lidx] = 1
    pos = fill_add.find(1, 0)
    while pos != -1:
        pore_core[pos] = 1
        core_a_target[pos] = 0
        pos = fill_add.find(1, pos + 1)

    # 1px transition rim around shaded pore cores (mark neighbors of pore_core)
    pore_rim = bytearray(roi_n)
    pos = pore_core.find(1, 0)
    while pos != -1:
        lidx = pos
        pos = pore_core.find(1, pos + 1)
        ly = lidx // rw
        lx = lidx - ly * rw
        for dy in (-1, 0, 1):
            ny = ly + dy
            if 0 <= ny < rh:
                n_row = ny * rw
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = lx + dx
                    if 0 <= nx < rw:
                        nidx = n_row + nx
                        if valid_ref[nidx] and not pore_core[nidx]:
                            pore_rim[nidx] = 1

    # Exact integer prefix sums for clean surrounding solid thread color F_local & pore shadow S_local
    st_cnt_grid = [0] * roi_n
    st_r_grid = [0] * roi_n
    st_g_grid = [0] * roi_n
    st_b_grid = [0] * roi_n
    st_tot_cnt = 0
    st_tot_r = 0
    st_tot_g = 0
    st_tot_b = 0

    pc_cnt_grid = [0] * roi_n
    pc_r_grid = [0] * roi_n
    pc_g_grid = [0] * roi_n
    pc_b_grid = [0] * roi_n
    pc_a_grid = [0] * roi_n

    for i in range(roi_n):
        if valid_ref[i] and not pore_core[i] and not pore_rim[i]:
            st_cnt_grid[i] = 1
            rv, gv, bv = roi_r[i], roi_g[i], roi_b[i]
            st_r_grid[i] = rv
            st_g_grid[i] = gv
            st_b_grid[i] = bv
            st_tot_cnt += 1
            st_tot_r += rv
            st_tot_g += gv
            st_tot_b += bv
        elif pore_core[i]:
            pc_cnt_grid[i] = 1
            pc_r_grid[i] = roi_r[i]
            pc_g_grid[i] = roi_g[i]
            pc_b_grid[i] = roi_b[i]
            pc_a_grid[i] = core_a_target[i]

    p_st_cnt = _build_prefix_2d_rows_stdlib(st_cnt_grid, rh, rw)
    p_st_r = _build_prefix_2d_rows_stdlib(st_r_grid, rh, rw)
    p_st_g = _build_prefix_2d_rows_stdlib(st_g_grid, rh, rw)
    p_st_b = _build_prefix_2d_rows_stdlib(st_b_grid, rh, rw)

    p_pc_cnt = _build_prefix_2d_rows_stdlib(pc_cnt_grid, rh, rw)
    p_pc_r = _build_prefix_2d_rows_stdlib(pc_r_grid, rh, rw)
    p_pc_g = _build_prefix_2d_rows_stdlib(pc_g_grid, rh, rw)
    p_pc_b = _build_prefix_2d_rows_stdlib(pc_b_grid, rh, rw)
    p_pc_a = _build_prefix_2d_rows_stdlib(pc_a_grid, rh, rw)

    if st_tot_cnt > 0:
        fb_r = (st_tot_r + (st_tot_cnt >> 1)) // st_tot_cnt
        fb_g = (st_tot_g + (st_tot_cnt >> 1)) // st_tot_cnt
        fb_b = (st_tot_b + (st_tot_cnt >> 1)) // st_tot_cnt
    else:
        fb_r = fb_g = fb_b = 0

    def _local_thread_rgb(ly_i: int, lx_i: int, pr_i: int, pg_i: int, pb_i: int) -> tuple[int, int, int]:
        for rad in (4, 9):
            q_y0 = 0 if ly_i < rad else ly_i - rad
            q_y1 = rh if ly_i + rad + 1 > rh else ly_i + rad + 1
            q_x0 = 0 if lx_i < rad else lx_i - rad
            q_x1 = rw if lx_i + rad + 1 > rw else lx_i + rad + 1
            cy1 = p_st_cnt[q_y1]
            cy0 = p_st_cnt[q_y0]
            cnt_s = cy1[q_x1] - cy0[q_x1] - cy1[q_x0] + cy0[q_x0]
            if cnt_s > 0:
                half_s = cnt_s >> 1
                ry1 = p_st_r[q_y1]
                ry0 = p_st_r[q_y0]
                gy1 = p_st_g[q_y1]
                gy0 = p_st_g[q_y0]
                by1 = p_st_b[q_y1]
                by0 = p_st_b[q_y0]
                return (
                    ((ry1[q_x1] - ry0[q_x1] - ry1[q_x0] + ry0[q_x0]) + half_s) // cnt_s,
                    ((gy1[q_x1] - gy0[q_x1] - gy1[q_x0] + gy0[q_x0]) + half_s) // cnt_s,
                    ((by1[q_x1] - by0[q_x1] - by1[q_x0] + by0[q_x0]) + half_s) // cnt_s,
                )
        if st_tot_cnt > 0:
            return fb_r, fb_g, fb_b
        return pr_i, pg_i, pb_i

    # Apply smooth alpha reduction & local-thread RGB decontamination on shaded pores & rims
    core_or_rim = (
        int.from_bytes(pore_core, "little") | int.from_bytes(pore_rim, "little")
    ).to_bytes(roi_n, "little")
    pos = core_or_rim.find(1, 0)
    while pos != -1:
        lidx = pos
        pos = core_or_rim.find(1, pos + 1)
        ly = lidx // rw
        lx = lidx - ly * rw
        is_core = pore_core[lidx] != 0
        gidx = (ry0 + ly) * width + (rx0 + lx)
        mw = mat_weights[gidx]
        a_in = gen_a[gidx]
        pr = roi_r[lidx]
        pg = roi_g[lidx]
        pb = roi_b[lidx]

        if is_core:
            a_target = core_a_target[lidx]
            if a_target == 0:
                if mw == 255:
                    out_r[gidx] = 0
                    out_g[gidx] = 0
                    out_b[gidx] = 0
                    out_a[gidx] = 0
                else:
                    inv_m = 255 - mw
                    a_new = (a_in * inv_m + 127) // 255
                    if a_new == 0:
                        out_r[gidx] = 0
                        out_g[gidx] = 0
                        out_b[gidx] = 0
                        out_a[gidx] = 0
                    else:
                        out_a[gidx] = a_new
                continue

            if exterior_refined and a_in < 255:
                if a_in <= a_target:
                    continue
                a_eff = a_target
                nr, ng, nb = pr, pg, pb
            else:
                a_eff = a_target if a_target < a_in else a_in
                nr, ng, nb = _local_thread_rgb(ly, lx, pr, pg, pb)
        else:
            q_y0 = 0 if ly < 1 else ly - 1
            q_y1 = rh if ly + 2 > rh else ly + 2
            q_x0 = 0 if lx < 1 else lx - 1
            q_x1 = rw if lx + 2 > rw else lx + 2
            pcy1 = p_pc_cnt[q_y1]
            pcy0 = p_pc_cnt[q_y0]
            pc_cnt = pcy1[q_x1] - pcy0[q_x1] - pcy1[q_x0] + pcy0[q_x0]
            if pc_cnt <= 0:
                continue
            half_pc = pc_cnt >> 1
            pry1 = p_pc_r[q_y1]
            pry0 = p_pc_r[q_y0]
            pgy1 = p_pc_g[q_y1]
            pgy0 = p_pc_g[q_y0]
            pby1 = p_pc_b[q_y1]
            pby0 = p_pc_b[q_y0]
            pay1 = p_pc_a[q_y1]
            pay0 = p_pc_a[q_y0]
            sr = ((pry1[q_x1] - pry0[q_x1] - pry1[q_x0] + pry0[q_x0]) + half_pc) // pc_cnt
            sg = ((pgy1[q_x1] - pgy0[q_x1] - pgy1[q_x0] + pgy0[q_x0]) + half_pc) // pc_cnt
            sb = ((pby1[q_x1] - pby0[q_x1] - pby1[q_x0] + pby0[q_x0]) + half_pc) // pc_cnt
            a_core_mean = float(pay1[q_x1] - pay0[q_x1] - pay1[q_x0] + pay0[q_x0]) / (
                255.0 * float(pc_cnt)
            )

            fr, fg, fb = _local_thread_rgb(ly, lx, pr, pg, pb)
            fmax = fr if fr >= fg and fr >= fb else (fg if fg >= fb else fb)
            fmin = fr if fr <= fg and fr <= fb else (fg if fg <= fb else fb)
            c_f = fmax - fmin
            smax = sr if sr >= sg and sr >= sb else (sg if sg >= sb else sb)
            smin = sr if sr <= sg and sr <= sb else (sg if sg <= sb else sb)
            c_s = smax - smin
            c_guard = (c_f if c_f >= c_s else c_s) + 6
            if roi_c_int[lidx] > c_guard:
                continue

            vx = float(fr - sr)
            vy = float(fg - sg)
            vz = float(fb - sb)
            v_sq = vx * vx + vy * vy + vz * vz
            if v_sq < _LACE_PORE_RIM_MIN_V_SQ:
                continue

            ux = float(pr - sr)
            uy = float(pg - sg)
            uz = float(pb - sb)
            t = (ux * vx + uy * vy + uz * vz) / v_sq
            if t <= _LACE_PORE_RIM_MIN_T or t >= _LACE_PORE_RIM_MAX_T:
                continue

            ex = ux - t * vx
            ey = uy - t * vy
            ez = uz - t * vz
            if (ex * ex + ey * ey + ez * ez) > _LACE_RIM_MAX_PERP_SQ:
                continue

            a_target_f = a_core_mean + (1.0 - a_core_mean) * t
            if a_target_f >= _LACE_OPAQUE_PROJECTION_ALPHA:
                continue
            a_target = max(1, min(254, _round_u8_float(a_target_f * 255.0)))

            if exterior_refined and a_in < 255:
                if a_in <= a_target:
                    continue
                a_eff = a_target
                nr, ng, nb = pr, pg, pb
            else:
                a_eff = a_target if a_target < a_in else a_in
                inv_t = 1.0 - t
                ur = (float(pr) - inv_t * float(sr)) / t
                ug = (float(pg) - inv_t * float(sg)) / t
                ub = (float(pb) - inv_t * float(sb)) / t
                ur = 0.0 if ur < 0.0 else (255.0 if ur > 255.0 else ur)
                ug = 0.0 if ug < 0.0 else (255.0 if ug > 255.0 else ug)
                ub = 0.0 if ub < 0.0 else (255.0 if ub > 255.0 else ub)
                pull = (
                    1.0
                    if t < 0.35
                    else (0.35 + 0.65 * (_LACE_PORE_RIM_MAX_T - t) / (_LACE_PORE_RIM_MAX_T - 0.35))
                )
                keep = 1.0 - pull
                nr = _round_u8_float(keep * ur + pull * float(fr))
                ng = _round_u8_float(keep * ug + pull * float(fg))
                nb = _round_u8_float(keep * ub + pull * float(fb))

        if mw == 255:
            out_r[gidx] = nr
            out_g[gidx] = ng
            out_b[gidx] = nb
            out_a[gidx] = a_eff
        else:
            inv_m = 255 - mw
            a_blend = (a_in * inv_m + a_eff * mw + 127) // 255
            if a_blend == 0:
                out_r[gidx] = 0
                out_g[gidx] = 0
                out_b[gidx] = 0
                out_a[gidx] = 0
            else:
                wo = a_in * inv_m
                wn = a_eff * mw
                wt = wo + wn
                half = wt >> 1
                out_r[gidx] = (pr * wo + nr * wn + half) // wt
                out_g[gidx] = (pg * wo + ng * wn + half) // wt
                out_b[gidx] = (pb * wo + nb * wn + half) // wt
                out_a[gidx] = a_blend

    return bytes(out_r), bytes(out_g), bytes(out_b), bytes(out_a)


def _apply_lace_mesh_numpy(
    gen_r: bytes,
    gen_g: bytes,
    gen_b: bytes,
    gen_a: bytes,
    mat_weights: bytes,
    opaque_block_weights: bytes | None,
    width: int,
    height: int,
    backdrop_rgb: tuple[int, int, int],
    *,
    exterior_refined: bool,
) -> tuple[bytes, bytes, bytes, bytes]:
    assert _NP is not None
    bbox = _bbox_from_mask_bytes(mat_weights, width, height)
    if bbox is None:
        return gen_r, gen_g, gen_b, gen_a

    x0, y0, x1, y1 = bbox
    rx0 = max(0, x0 - 1)
    ry0 = max(0, y0 - 1)
    rx1 = min(width, x1 + 1)
    ry1 = min(height, y1 + 1)
    rh = ry1 - ry0
    rw = rx1 - rx0

    r_full = _NP.frombuffer(gen_r, dtype=_NP.uint8).reshape(height, width)
    g_full = _NP.frombuffer(gen_g, dtype=_NP.uint8).reshape(height, width)
    b_full = _NP.frombuffer(gen_b, dtype=_NP.uint8).reshape(height, width)
    a_full = _NP.frombuffer(gen_a, dtype=_NP.uint8).reshape(height, width)
    mw_full = _NP.frombuffer(mat_weights, dtype=_NP.uint8).reshape(height, width)

    r_u8 = r_full[ry0:ry1, rx0:rx1]
    g_u8 = g_full[ry0:ry1, rx0:rx1]
    b_u8 = b_full[ry0:ry1, rx0:rx1]
    r_roi = r_u8.astype(_NP.float64)
    g_roi = g_u8.astype(_NP.float64)
    b_roi = b_u8.astype(_NP.float64)
    a_roi = a_full[ry0:ry1, rx0:rx1]
    mw_roi = mw_full[ry0:ry1, rx0:rx1]

    in_lace = (mw_roi > 0) & (a_roi > 0)
    if opaque_block_weights is not None:
        ob_roi = _NP.frombuffer(opaque_block_weights, dtype=_NP.uint8).reshape(height, width)[ry0:ry1, rx0:rx1]
        in_lace = in_lace & (ob_roi < mw_roi)

    if not bool(in_lace.any()):
        return gen_r, gen_g, gen_b, gen_a

    r_i64 = r_u8.astype(_NP.int64)
    g_i64 = g_u8.astype(_NP.int64)
    b_i64 = b_u8.astype(_NP.int64)
    y_int = _NP.where(in_lace, 299 * r_i64 + 587 * g_i64 + 114 * b_i64, 0)
    m_int = _NP.where(in_lace, _NP.maximum(_NP.maximum(r_i64, g_i64), b_i64), 0)
    min_int = _NP.where(in_lace, _NP.minimum(_NP.minimum(r_i64, g_i64), b_i64), 0)
    c_int = _NP.where(in_lace, m_int - min_int, 0)
    safe_m_f = _NP.where(m_int > 0, m_int.astype(_NP.float64), 1.0)
    s_roi = _NP.where(in_lace & (m_int > 0), c_int.astype(_NP.float64) / safe_m_f, 0.0)

    br, bg, bb = float(backdrop_rgb[0]), float(backdrop_rgb[1]), float(backdrop_rgb[2])
    b_rg = br - bg
    b_gb = bg - bb
    b_rb = br - bb

    dr = r_roi - br
    dg = g_roi - bg
    db = b_roi - bb
    d_rgb = _NP.sqrt(0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db)
    dc1 = _NP.abs((r_roi - g_roi) - b_rg)
    dc2 = _NP.abs((g_roi - b_roi) - b_gb)
    dc3 = _NP.abs((r_roi - b_roi) - b_rb)
    d_chr = _NP.maximum(_NP.maximum(dc1, dc2), dc3)
    d_val = _NP.where(in_lace, d_rgb + 0.45 * d_chr, 0.0)
    d_chr_masked = _NP.where(in_lace, d_chr, 0.0)

    bg_cand = in_lace & (d_val <= _LACE_BG_CAND_D) & (d_chr_masked <= _LACE_BG_CAND_CHROMA)

    # 8-connected neighbor count of bg_cand
    bg_pad = _NP.pad(bg_cand.astype(_NP.uint8), ((1, 1), (1, 1)), mode="constant", constant_values=0)
    bg_n8 = (
        bg_pad[0:rh, 0:rw]
        + bg_pad[0:rh, 1 : rw + 1]
        + bg_pad[0:rh, 2 : rw + 2]
        + bg_pad[1 : rh + 1, 0:rw]
        + bg_pad[1 : rh + 1, 2 : rw + 2]
        + bg_pad[2 : rh + 2, 0:rw]
        + bg_pad[2 : rh + 2, 1 : rw + 1]
        + bg_pad[2 : rh + 2, 2 : rw + 2]
    )

    # Max 4-neighbor D inside lace mask
    d_pad = _NP.pad(d_val, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    max_n4_d = _NP.maximum(
        _NP.maximum(d_pad[0:rh, 1 : rw + 1], d_pad[2 : rh + 2, 1 : rw + 1]),
        _NP.maximum(d_pad[1 : rh + 1, 0:rw], d_pad[1 : rh + 1, 2 : rw + 2]),
    )

    strict_core = (
        bg_cand
        & (bg_n8 >= 3)
        & (d_val <= _LACE_STRICT_CORE_D)
        & (d_chr_masked <= _LACE_STRICT_CORE_CHROMA)
    )
    flat_core = (
        bg_cand
        & (bg_n8 >= 3)
        & (d_val <= _LACE_FLAT_CORE_D)
        & (d_chr_masked <= _LACE_FLAT_CORE_CHROMA)
        & (max_n4_d <= _LACE_FLAT_NEIGHBOR_D)
    )
    hole_core = strict_core | flat_core

    ys = _NP.arange(rh, dtype=_NP.intp)[:, None]
    xs = _NP.arange(rw, dtype=_NP.intp)[None, :]

    # Pass 1B: detect chromatic-enclosed near-backdrop neutral openings inside colored lace
    ow_raw = (
        in_lace
        & (~hole_core)
        & (d_val <= _LACE_OFFWHITE_MAX_D)
        & (d_chr_masked <= _LACE_OFFWHITE_MAX_D_CHR)
        & (c_int <= _LACE_OFFWHITE_MAX_CHROMA)
        & (s_roi <= _LACE_OFFWHITE_MAX_SAT)
    )
    if bool(ow_raw.any()):
        ref_1b = in_lace & (~hole_core)
        p_cnt_1b = _build_prefix_2d_numpy(ref_1b.astype(_NP.int64))
        p_c_1b = _build_prefix_2d_numpy(_NP.where(ref_1b, c_int, 0))
        p_m_1b = _build_prefix_2d_numpy(_NP.where(ref_1b, m_int, 0))

        enc_cnt = _NP.zeros((rh, rw), dtype=_NP.int32)
        has_v = _NP.zeros((rh, rw), dtype=_NP.bool_)
        has_h = _NP.zeros((rh, rw), dtype=_NP.bool_)
        c_f = c_int.astype(_NP.float64)

        for d_idx in range(4):
            best_c = _NP.full((rh, rw), -1.0, dtype=_NP.float64)
            best_s = _NP.zeros((rh, rw), dtype=_NP.float64)
            for r_in, r_out in _LACE_PORE_RAY_SCALES:
                if d_idx == 0:
                    q_y0 = _NP.maximum(0, ys - r_out)
                    q_y1 = _NP.maximum(0, ys - r_in)
                    q_x0, q_x1 = xs, xs + 1
                elif d_idx == 1:
                    q_y0 = _NP.minimum(rh, ys + r_in + 1)
                    q_y1 = _NP.minimum(rh, ys + r_out + 1)
                    q_x0, q_x1 = xs, xs + 1
                elif d_idx == 2:
                    q_y0, q_y1 = ys, ys + 1
                    q_x0 = _NP.maximum(0, xs - r_out)
                    q_x1 = _NP.maximum(0, xs - r_in)
                else:
                    q_y0, q_y1 = ys, ys + 1
                    q_x0 = _NP.minimum(rw, xs + r_in + 1)
                    q_x1 = _NP.minimum(rw, xs + r_out + 1)
                cnt = _rect_sum_numpy(p_cnt_1b, q_y0, q_x0, q_y1, q_x1)
                ok = cnt >= _LACE_PORE_MIN_RAY_COUNT
                safe_cnt = _NP.where(ok, cnt, 1).astype(_NP.float64)
                cs = _rect_sum_numpy(p_c_1b, q_y0, q_x0, q_y1, q_x1)
                cd = _NP.where(ok, cs.astype(_NP.float64) / safe_cnt, -1.0)
                better = ok & (cd > best_c)
                ms = _rect_sum_numpy(p_m_1b, q_y0, q_x0, q_y1, q_x1)
                safe_ms = _NP.where(ms > 0, ms, 1).astype(_NP.float64)
                sd = _NP.where(ms > 0, cs.astype(_NP.float64) / safe_ms, 0.0)
                best_c = _NP.where(better, cd, best_c)
                best_s = _NP.where(better, sd, best_s)

            safe_bs = _NP.where(best_s > 0.0, best_s, 1.0)
            enc_dir = (
                (best_c >= _LACE_OFFWHITE_MIN_REF_CHROMA)
                & (best_s >= _LACE_OFFWHITE_MIN_REF_SAT)
                & ((best_c - c_f) >= _LACE_OFFWHITE_MIN_CHROMA_DROP)
                & ((s_roi / safe_bs) <= _LACE_OFFWHITE_MAX_SAT_RATIO)
            )
            enc_cnt = enc_cnt + enc_dir.astype(_NP.int32)
            if d_idx < 2:
                has_v = has_v | enc_dir
            else:
                has_h = has_h | enc_dir

        ow_cand = ow_raw & (enc_cnt >= 3) & has_v & has_h
        if bool(ow_cand.any()):
            ow_union = ow_cand | hole_core
            ou_pad = _NP.pad(ow_union.astype(_NP.uint8), ((1, 1), (1, 1)), mode="constant", constant_values=0)
            ou_n8 = (
                ou_pad[0:rh, 0:rw]
                + ou_pad[0:rh, 1 : rw + 1]
                + ou_pad[0:rh, 2 : rw + 2]
                + ou_pad[1 : rh + 1, 0:rw]
                + ou_pad[1 : rh + 1, 2 : rw + 2]
                + ou_pad[2 : rh + 2, 0:rw]
                + ou_pad[2 : rh + 2, 1 : rw + 1]
                + ou_pad[2 : rh + 2, 2 : rw + 2]
            )
            hole_core = hole_core | (ow_cand & (ou_n8 >= 3))

    out_r = r_full.copy()
    out_g = g_full.copy()
    out_b = b_full.copy()
    out_a = a_full.copy()

    or_roi = out_r[ry0:ry1, rx0:rx1]
    og_roi = out_g[ry0:ry1, rx0:rx1]
    ob_roi = out_b[ry0:ry1, rx0:rx1]
    oa_roi = out_a[ry0:ry1, rx0:rx1]

    rim_mask = _NP.zeros((rh, rw), dtype=_NP.bool_)

    # Pass 1C: apply backdrop-matching hole cores & 1px AA rims
    if bool(hole_core.any()):
        hc_pad = _NP.pad(hole_core, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        hc_dil = (
            hc_pad[0:rh, 0:rw]
            | hc_pad[0:rh, 1 : rw + 1]
            | hc_pad[0:rh, 2 : rw + 2]
            | hc_pad[1 : rh + 1, 0:rw]
            | hc_pad[1 : rh + 1, 2 : rw + 2]
            | hc_pad[2 : rh + 2, 0:rw]
            | hc_pad[2 : rh + 2, 1 : rw + 1]
            | hc_pad[2 : rh + 2, 2 : rw + 2]
        )
        rim_mask = in_lace & (~hole_core) & hc_dil

        core_full = hole_core & (mw_roi == 255)
        or_roi[core_full] = 0
        og_roi[core_full] = 0
        ob_roi[core_full] = 0
        oa_roi[core_full] = 0

        core_soft = hole_core & (mw_roi < 255)
        if bool(core_soft.any()):
            inv_m = 255 - mw_roi[core_soft].astype(_NP.int32)
            a_new = ((a_roi[core_soft].astype(_NP.int32) * inv_m + 127) // 255).astype(_NP.uint8)
            oa_roi[core_soft] = a_new
            zero_soft = core_soft.copy()
            zero_soft[core_soft] = a_new == 0
            or_roi[zero_soft] = 0
            og_roi[zero_soft] = 0
            ob_roi[zero_soft] = 0

        if bool(rim_mask.any()):
            solid_thread_bd = in_lace & (~hole_core) & (~rim_mask)
            rim_ys, rim_xs = _NP.nonzero(rim_mask)
            for ly_i, lx_i in zip(rim_ys.tolist(), rim_xs.tolist()):
                pr = int(r_full[ry0 + ly_i, rx0 + lx_i])
                pg = int(g_full[ry0 + ly_i, rx0 + lx_i])
                pb = int(b_full[ry0 + ly_i, rx0 + lx_i])
                a_in = int(a_roi[ly_i, lx_i])
                mw = int(mw_roi[ly_i, lx_i])
                ux = float(pr) - br
                uy = float(pg) - bg
                uz = float(pb) - bb
                u_sq = ux * ux + uy * uy + uz * uz

                best_key: tuple[int, float, float] | None = None
                best_perp_sq = 1e18
                best_v_sq = 0.0
                best_fg: tuple[int, int, int] | None = None

                y_lo = 0 if ly_i < 2 else ly_i - 2
                y_hi = rh if ly_i + 3 > rh else ly_i + 3
                x_lo = 0 if lx_i < 2 else lx_i - 2
                x_hi = rw if lx_i + 3 > rw else lx_i + 3

                for ny in range(y_lo, y_hi):
                    for nx in range(x_lo, x_hi):
                        if not solid_thread_bd[ny, nx]:
                            continue
                        fr = int(r_full[ry0 + ny, rx0 + nx])
                        fg = int(g_full[ry0 + ny, rx0 + nx])
                        fb = int(b_full[ry0 + ny, rx0 + nx])
                        vx = float(fr) - br
                        vy = float(fg) - bg
                        vz = float(fb) - bb
                        v_sq = vx * vx + vy * vy + vz * vz
                        if v_sq < 64.0:
                            continue
                        t = (ux * vx + uy * vy + uz * vz) / v_sq
                        if t < 0.0:
                            t = 0.0
                        elif t > 1.0:
                            t = 1.0
                        ex = ux - t * vx
                        ey = uy - t * vy
                        ez = uz - t * vz
                        perp_sq = ex * ex + ey * ey + ez * ez
                        cand_key = (0, -v_sq, perp_sq) if perp_sq <= 4.0 else (1, perp_sq, -v_sq)
                        if best_key is None or cand_key < best_key:
                            best_key = cand_key
                            best_perp_sq = perp_sq
                            best_v_sq = v_sq
                            best_fg = (fr, fg, fb)

                if best_fg is None or best_perp_sq > _LACE_RIM_MAX_PERP_SQ:
                    continue
                fr, fg, fb = best_fg
                if u_sq >= best_v_sq * 0.96:
                    continue
                vx = float(fr) - br
                vy = float(fg) - bg
                vz = float(fb) - bb
                a_proj = (ux * vx + uy * vy + uz * vz) / best_v_sq
                if a_proj < 0.0:
                    a_proj = 0.0
                elif a_proj > 1.0:
                    a_proj = 1.0
                if a_proj >= _LACE_OPAQUE_PROJECTION_ALPHA:
                    continue

                if a_proj < _LACE_MIN_PROJECTION_ALPHA:
                    a_target = 0
                    nr, ng, nb = 0, 0, 0
                else:
                    a_target = max(1, min(254, _round_u8_float(a_proj * 255.0)))
                    if exterior_refined and a_in < 255:
                        if a_in <= a_target:
                            continue
                        nr, ng, nb = pr, pg, pb
                    else:
                        inv_a = 1.0 - a_proj
                        ur = (float(pr) - inv_a * br) / a_proj
                        ug = (float(pg) - inv_a * bg) / a_proj
                        ub = (float(pb) - inv_a * bb) / a_proj
                        ur = 0.0 if ur < 0.0 else (255.0 if ur > 255.0 else ur)
                        ug = 0.0 if ug < 0.0 else (255.0 if ug > 255.0 else ug)
                        ub = 0.0 if ub < 0.0 else (255.0 if ub > 255.0 else ub)
                        if a_proj < 0.25:
                            pull = (0.25 - a_proj) / 0.25
                            keep = 1.0 - pull
                            ur = keep * ur + pull * float(fr)
                            ug = keep * ug + pull * float(fg)
                            ub = keep * ub + pull * float(fb)
                        nr = _round_u8_float(ur)
                        ng = _round_u8_float(ug)
                        nb = _round_u8_float(ub)

                a_eff = a_target if a_target < a_in else a_in

                if mw == 255:
                    if a_eff == 0:
                        or_roi[ly_i, lx_i] = 0
                        og_roi[ly_i, lx_i] = 0
                        ob_roi[ly_i, lx_i] = 0
                        oa_roi[ly_i, lx_i] = 0
                    else:
                        or_roi[ly_i, lx_i] = nr
                        og_roi[ly_i, lx_i] = ng
                        ob_roi[ly_i, lx_i] = nb
                        oa_roi[ly_i, lx_i] = a_eff
                else:
                    inv_m = 255 - mw
                    a_blend = (a_in * inv_m + a_eff * mw + 127) // 255
                    if a_blend == 0:
                        or_roi[ly_i, lx_i] = 0
                        og_roi[ly_i, lx_i] = 0
                        ob_roi[ly_i, lx_i] = 0
                        oa_roi[ly_i, lx_i] = 0
                    else:
                        wo = a_in * inv_m
                        wn = a_eff * mw
                        wt = wo + wn
                        half = wt >> 1
                        or_roi[ly_i, lx_i] = (pr * wo + nr * wn + half) // wt
                        og_roi[ly_i, lx_i] = (pg * wo + ng * wn + half) // wt
                        ob_roi[ly_i, lx_i] = (pb * wo + nb * wn + half) // wt
                        oa_roi[ly_i, lx_i] = a_blend

    # Pass 2: adaptive local-contrast recessed inter-thread pores (desaturated/neutral & pastel tinted-AO cavities)
    valid_ref = in_lace & (~hole_core) & (~rim_mask)
    valid_cnt = int(_NP.count_nonzero(valid_ref))
    min_delta_y_int = int(_LACE_PORE_MIN_DELTA_Y * 1000.0)
    if valid_cnt < 16:
        return out_r.tobytes(), out_g.tobytes(), out_b.tobytes(), out_a.tobytes()

    y_valid = y_int[valid_ref]
    min_y_int = int(y_valid.min())
    max_y_int = int(y_valid.max())
    if (max_y_int - min_y_int) < min_delta_y_int:
        return out_r.tobytes(), out_g.tobytes(), out_b.tobytes(), out_a.tobytes()

    p_cnt = _build_prefix_2d_numpy(valid_ref.astype(_NP.int64))
    p_y = _build_prefix_2d_numpy(_NP.where(valid_ref, y_int, 0))
    p_c = _build_prefix_2d_numpy(_NP.where(valid_ref, c_int, 0))
    p_m = _build_prefix_2d_numpy(_NP.where(valid_ref, m_int, 0))
    p_r = _build_prefix_2d_numpy(_NP.where(valid_ref, r_i64, 0))
    p_g = _build_prefix_2d_numpy(_NP.where(valid_ref, g_i64, 0))
    p_b = _build_prefix_2d_numpy(_NP.where(valid_ref, b_i64, 0))

    y_px = y_int.astype(_NP.float64) / 1000.0
    c_px_f = c_int.astype(_NP.float64)

    y_sum_b = _NP.zeros((rh, rw), dtype=_NP.float64)
    c_sum_b = _NP.zeros((rh, rw), dtype=_NP.float64)
    s_sum_b = _NP.zeros((rh, rw), dtype=_NP.float64)
    r_sum_b = _NP.zeros((rh, rw), dtype=_NP.float64)
    g_sum_b = _NP.zeros((rh, rw), dtype=_NP.float64)
    b_sum_b = _NP.zeros((rh, rw), dtype=_NP.float64)
    b_cnt = _NP.zeros((rh, rw), dtype=_NP.int32)
    has_v = _NP.zeros((rh, rw), dtype=_NP.bool_)
    has_h = _NP.zeros((rh, rw), dtype=_NP.bool_)

    for d_idx in range(4):
        best_y = _NP.full((rh, rw), -1.0, dtype=_NP.float64)
        best_c = _NP.zeros((rh, rw), dtype=_NP.float64)
        best_s = _NP.zeros((rh, rw), dtype=_NP.float64)
        best_r = _NP.zeros((rh, rw), dtype=_NP.float64)
        best_g = _NP.zeros((rh, rw), dtype=_NP.float64)
        best_b = _NP.zeros((rh, rw), dtype=_NP.float64)
        for r_in, r_out in _LACE_PORE_RAY_SCALES:
            if d_idx == 0:
                q_y0 = _NP.maximum(0, ys - r_out)
                q_y1 = _NP.maximum(0, ys - r_in)
                q_x0, q_x1 = xs, xs + 1
            elif d_idx == 1:
                q_y0 = _NP.minimum(rh, ys + r_in + 1)
                q_y1 = _NP.minimum(rh, ys + r_out + 1)
                q_x0, q_x1 = xs, xs + 1
            elif d_idx == 2:
                q_y0, q_y1 = ys, ys + 1
                q_x0 = _NP.maximum(0, xs - r_out)
                q_x1 = _NP.maximum(0, xs - r_in)
            else:
                q_y0, q_y1 = ys, ys + 1
                q_x0 = _NP.minimum(rw, xs + r_in + 1)
                q_x1 = _NP.minimum(rw, xs + r_out + 1)
            cnt = _rect_sum_numpy(p_cnt, q_y0, q_x0, q_y1, q_x1)
            ok = cnt >= _LACE_PORE_MIN_RAY_COUNT
            safe_cnt = _NP.where(ok, cnt, 1).astype(_NP.float64)
            y_sum = _rect_sum_numpy(p_y, q_y0, q_x0, q_y1, q_x1)
            yd = _NP.where(ok, y_sum.astype(_NP.float64) / (1000.0 * safe_cnt), -1.0)
            better = ok & (yd > best_y)
            cs = _rect_sum_numpy(p_c, q_y0, q_x0, q_y1, q_x1)
            ms = _rect_sum_numpy(p_m, q_y0, q_x0, q_y1, q_x1)
            rs = _rect_sum_numpy(p_r, q_y0, q_x0, q_y1, q_x1)
            gs = _rect_sum_numpy(p_g, q_y0, q_x0, q_y1, q_x1)
            bs = _rect_sum_numpy(p_b, q_y0, q_x0, q_y1, q_x1)
            cd = cs.astype(_NP.float64) / safe_cnt
            safe_ms = _NP.where(ms > 0, ms, 1).astype(_NP.float64)
            sd = _NP.where(ms > 0, cs.astype(_NP.float64) / safe_ms, 0.0)
            rd = rs.astype(_NP.float64) / safe_cnt
            gd = gs.astype(_NP.float64) / safe_cnt
            bd = bs.astype(_NP.float64) / safe_cnt
            best_y = _NP.where(better, yd, best_y)
            best_c = _NP.where(better, cd, best_c)
            best_s = _NP.where(better, sd, best_s)
            best_r = _NP.where(better, rd, best_r)
            best_g = _NP.where(better, gd, best_g)
            best_b = _NP.where(better, bd, best_b)

        bright = (best_y >= 0.0) & ((best_y - y_px) >= _LACE_PORE_DIR_MIN_DELTA_Y)
        y_sum_b = _NP.where(bright, y_sum_b + best_y, y_sum_b)
        c_sum_b = _NP.where(bright, c_sum_b + best_c, c_sum_b)
        s_sum_b = _NP.where(bright, s_sum_b + best_s, s_sum_b)
        r_sum_b = _NP.where(bright, r_sum_b + best_r, r_sum_b)
        g_sum_b = _NP.where(bright, g_sum_b + best_g, g_sum_b)
        b_sum_b = _NP.where(bright, b_sum_b + best_b, b_sum_b)
        b_cnt = b_cnt + bright.astype(_NP.int32)
        if d_idx < 2:
            has_v = has_v | bright
        else:
            has_h = has_h | bright

    eligible_base = (
        valid_ref
        & ((max_y_int - y_int) >= min_delta_y_int)
        & (b_cnt >= 3)
        & has_v
        & has_h
    )
    safe_nb = _NP.where(b_cnt > 0, b_cnt, 1).astype(_NP.float64)
    y_ref = y_sum_b / safe_nb
    c_ref = c_sum_b / safe_nb
    s_ref = s_sum_b / safe_nb
    r_ref = r_sum_b / safe_nb
    g_ref = g_sum_b / safe_nb
    b_ref = b_sum_b / safe_nb
    delta_y = y_ref - y_px

    base_ok = (
        eligible_base
        & (y_ref >= _LACE_PORE_MIN_REF_Y)
        & (delta_y >= _LACE_PORE_MIN_DELTA_Y)
    )
    base_a_ok = base_ok & (c_int <= _LACE_PORE_MAX_CHROMA) & (s_roi <= _LACE_PORE_MAX_SAT)
    is_chrom = (s_ref >= _LACE_PORE_CHROMATIC_MIN_REF_SAT) & (c_ref >= _LACE_PORE_CHROMATIC_MIN_REF_CHROMA)

    safe_s_ref = _NP.where(s_ref > 0.0, s_ref, 1.0)
    safe_c_ref = _NP.where(c_ref > 0.0, c_ref, 1.0)
    sat_ratio = s_roi / safe_s_ref
    c_ratio = c_px_f / safe_c_ref

    chrom_ok = (
        base_a_ok
        & is_chrom
        & (sat_ratio <= _LACE_PORE_MAX_SAT_RATIO)
        & (c_ratio <= _LACE_PORE_MAX_CHROMA_RATIO)
        & ((c_ref - c_px_f) >= _LACE_PORE_MIN_CHROMA_DROP)
    )
    chrom_str = _smoothstep_numpy(12.0, 28.0, delta_y) * (
        0.45 + 0.55 * _smoothstep_numpy(_LACE_PORE_MAX_SAT_RATIO, 0.42, sat_ratio)
    )
    chrom_cand = chrom_ok & (chrom_str > 0.02)

    neut_ok = (
        base_a_ok
        & (~is_chrom)
        & (c_int <= _LACE_PORE_NEUTRAL_MAX_CHROMA)
        & (s_roi <= _LACE_PORE_NEUTRAL_MAX_SAT)
        & (c_px_f <= (c_ref + 3.0))
        & (delta_y >= _LACE_PORE_NEUTRAL_MIN_DELTA_Y)
    )
    neut_str = _smoothstep_numpy(20.0, 44.0, delta_y) * (
        0.50 + 0.50 * (1.0 - _smoothstep_numpy(0.035, _LACE_PORE_NEUTRAL_MAX_SAT, s_roi))
    )
    neut_cand = neut_ok & (neut_str > 0.02)
    branch_a_ok = chrom_cand | neut_cand

    # Branch B: bright/pastel raised lace threads enclosing same-hue tinted ambient-occlusion cavities
    norm_cavity = (c_int <= _LACE_AO_MAX_CHROMA) & (s_roi <= _LACE_AO_MAX_SAT)
    deep_cavity = (
        (y_px <= _LACE_AO_DEEP_Y_MAX)
        & (delta_y >= _LACE_AO_DEEP_MIN_DELTA_Y)
        & (c_int <= _LACE_AO_DEEP_MAX_CHROMA)
    )
    vrx = r_ref - y_ref
    vry = g_ref - y_ref
    vrz = b_ref - y_ref
    vpx = r_roi - y_px
    vpy = g_roi - y_px
    vpz = b_roi - y_px
    nr_sq = vrx * vrx + vry * vry + vrz * vrz
    np_sq = vpx * vpx + vpy * vpy + vpz * vpz
    dot_h = vrx * vpx + vry * vpy + vrz * vpz
    hue_ok = (
        (nr_sq < 16.0)
        | (np_sq < 16.0)
        | ((dot_h > 0.0) & ((dot_h * dot_h) >= (_LACE_AO_MIN_HUE_COS_SQ * nr_sq * np_sq)))
    )
    ao_ok = (
        base_ok
        & (~branch_a_ok)
        & (y_ref >= _LACE_AO_MIN_REF_Y)
        & (s_ref > 0.0)
        & (s_ref <= _LACE_AO_MAX_REF_SAT)
        & (c_ref > 0.0)
        & (c_ref <= _LACE_AO_MAX_REF_CHROMA)
        & (delta_y >= _LACE_AO_MIN_DELTA_Y)
        & (norm_cavity | deep_cavity)
        & (sat_ratio >= _LACE_AO_MIN_SAT_RATIO)
        & ((delta_y >= _LACE_AO_DEEP_SKIP_CGAIN_DELTA_Y) | ((c_px_f - c_ref) >= _LACE_AO_MIN_CHROMA_GAIN))
        & hue_ok
    )
    ao_str = _smoothstep_numpy(14.5, 23.0, delta_y) * (
        0.55 + 0.45 * _smoothstep_numpy(_LACE_AO_MIN_SAT_RATIO, 1.55, sat_ratio)
    )
    ao_cand = ao_ok & (ao_str > 0.02)

    pore_str = _NP.where(chrom_cand, chrom_str, _NP.where(neut_cand, neut_str, _NP.where(ao_cand, ao_str, 0.0)))
    pore_cand = branch_a_ok | ao_cand
    if not bool(pore_cand.any()):
        return out_r.tobytes(), out_g.tobytes(), out_b.tobytes(), out_a.tobytes()

    pc_pad = _NP.pad(pore_cand.astype(_NP.uint8), ((1, 1), (1, 1)), mode="constant", constant_values=0)
    pc_n8 = (
        pc_pad[0:rh, 0:rw]
        + pc_pad[0:rh, 1 : rw + 1]
        + pc_pad[0:rh, 2 : rw + 2]
        + pc_pad[1 : rh + 1, 0:rw]
        + pc_pad[1 : rh + 1, 2 : rw + 2]
        + pc_pad[2 : rh + 2, 0:rw]
        + pc_pad[2 : rh + 2, 1 : rw + 1]
        + pc_pad[2 : rh + 2, 2 : rw + 2]
    )
    pore_core = pore_cand & (pc_n8 >= 3)
    if not bool(pore_core.any()):
        return out_r.tobytes(), out_g.tobytes(), out_b.tobytes(), out_a.tobytes()

    open_thresh = _NP.where(ao_cand, _LACE_AO_OPEN_STRENGTH, _LACE_PORE_OPEN_STRENGTH)
    semi_a = _NP.clip(_NP.floor((1.0 - pore_str) * 255.0 + 0.5), 1.0, 254.0).astype(_NP.int64)
    core_a_target = _NP.where(
        pore_core,
        _NP.where(pore_str >= open_thresh, 0, semi_a),
        255,
    )

    # 1-pass interior cavity fill: dark specks completely trapped inside carved pores
    pcore_i64 = pore_core.astype(_NP.int64)
    pcore_y = _NP.where(pore_core, y_int, 0)
    pc_i_pad = _NP.pad(pcore_i64, ((1, 1), (1, 1)), mode="constant", constant_values=0)
    pc_y_pad = _NP.pad(pcore_y, ((1, 1), (1, 1)), mode="constant", constant_values=0)
    fill_nb_cnt = (
        pc_i_pad[0:rh, 0:rw]
        + pc_i_pad[0:rh, 1 : rw + 1]
        + pc_i_pad[0:rh, 2 : rw + 2]
        + pc_i_pad[1 : rh + 1, 0:rw]
        + pc_i_pad[1 : rh + 1, 2 : rw + 2]
        + pc_i_pad[2 : rh + 2, 0:rw]
        + pc_i_pad[2 : rh + 2, 1 : rw + 1]
        + pc_i_pad[2 : rh + 2, 2 : rw + 2]
    )
    fill_nb_y = (
        pc_y_pad[0:rh, 0:rw]
        + pc_y_pad[0:rh, 1 : rw + 1]
        + pc_y_pad[0:rh, 2 : rw + 2]
        + pc_y_pad[1 : rh + 1, 0:rw]
        + pc_y_pad[1 : rh + 1, 2 : rw + 2]
        + pc_y_pad[2 : rh + 2, 0:rw]
        + pc_y_pad[2 : rh + 2, 1 : rw + 1]
        + pc_y_pad[2 : rh + 2, 2 : rw + 2]
    )
    fill_add = valid_ref & (~pore_core) & (fill_nb_cnt >= 5) & ((y_int * fill_nb_cnt) <= fill_nb_y)
    pore_core = pore_core | fill_add
    core_a_target = _NP.where(fill_add, 0, core_a_target)

    pcore_pad = _NP.pad(pore_core, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    pcore_dil = (
        pcore_pad[0:rh, 0:rw]
        | pcore_pad[0:rh, 1 : rw + 1]
        | pcore_pad[0:rh, 2 : rw + 2]
        | pcore_pad[1 : rh + 1, 0:rw]
        | pcore_pad[1 : rh + 1, 2 : rw + 2]
        | pcore_pad[2 : rh + 2, 0:rw]
        | pcore_pad[2 : rh + 2, 1 : rw + 1]
        | pcore_pad[2 : rh + 2, 2 : rw + 2]
    )
    pore_rim = valid_ref & (~pore_core) & pcore_dil
    solid_thread = valid_ref & (~pore_core) & (~pore_rim)

    # Exact integer prefix sums for local solid thread color F_local & pore shadow S_local
    p_st_cnt = _build_prefix_2d_numpy(solid_thread.astype(_NP.int64))
    p_st_r = _build_prefix_2d_numpy(_NP.where(solid_thread, r_i64, 0))
    p_st_g = _build_prefix_2d_numpy(_NP.where(solid_thread, g_i64, 0))
    p_st_b = _build_prefix_2d_numpy(_NP.where(solid_thread, b_i64, 0))

    st_tot_cnt = int(p_st_cnt[rh, rw])
    if st_tot_cnt > 0:
        fb_r = (int(p_st_r[rh, rw]) + (st_tot_cnt >> 1)) // st_tot_cnt
        fb_g = (int(p_st_g[rh, rw]) + (st_tot_cnt >> 1)) // st_tot_cnt
        fb_b = (int(p_st_b[rh, rw]) + (st_tot_cnt >> 1)) // st_tot_cnt
    else:
        fb_r = fb_g = fb_b = 0

    # Local thread RGB from 9x9 -> 19x19 -> ROI fallback -> pixel
    if st_tot_cnt > 0:
        f_r = _NP.full((rh, rw), fb_r, dtype=_NP.int64)
        f_g = _NP.full((rh, rw), fb_g, dtype=_NP.int64)
        f_b = _NP.full((rh, rw), fb_b, dtype=_NP.int64)
    else:
        f_r = r_i64.copy()
        f_g = g_i64.copy()
        f_b = b_i64.copy()
    for rad in (9, 4):
        q_y0 = _NP.maximum(0, ys - rad)
        q_y1 = _NP.minimum(rh, ys + rad + 1)
        q_x0 = _NP.maximum(0, xs - rad)
        q_x1 = _NP.minimum(rw, xs + rad + 1)
        cnt_s = _rect_sum_numpy(p_st_cnt, q_y0, q_x0, q_y1, q_x1)
        has_s = cnt_s > 0
        safe_s = _NP.where(has_s, cnt_s, 1)
        half_s = safe_s >> 1
        f_r = _NP.where(has_s, (_rect_sum_numpy(p_st_r, q_y0, q_x0, q_y1, q_x1) + half_s) // safe_s, f_r)
        f_g = _NP.where(has_s, (_rect_sum_numpy(p_st_g, q_y0, q_x0, q_y1, q_x1) + half_s) // safe_s, f_g)
        f_b = _NP.where(has_s, (_rect_sum_numpy(p_st_b, q_y0, q_x0, q_y1, q_x1) + half_s) // safe_s, f_b)

    # Apply pore_core: zero-alpha openings
    pc_zero = pore_core & (core_a_target == 0)
    pc_zero_full = pc_zero & (mw_roi == 255)
    or_roi[pc_zero_full] = 0
    og_roi[pc_zero_full] = 0
    ob_roi[pc_zero_full] = 0
    oa_roi[pc_zero_full] = 0

    pc_zero_soft = pc_zero & (mw_roi < 255)
    if bool(pc_zero_soft.any()):
        inv_m = 255 - mw_roi[pc_zero_soft].astype(_NP.int32)
        a_new = ((a_roi[pc_zero_soft].astype(_NP.int32) * inv_m + 127) // 255).astype(_NP.uint8)
        oa_roi[pc_zero_soft] = a_new
        z_soft = pc_zero_soft.copy()
        z_soft[pc_zero_soft] = a_new == 0
        or_roi[z_soft] = 0
        og_roi[z_soft] = 0
        ob_roi[z_soft] = 0

    # Apply pore_core: semi-transparent shaded pores with clean F_local straight RGB
    pc_semi = pore_core & (core_a_target > 0)
    if bool(pc_semi.any()):
        a_roi_i = a_roi.astype(_NP.int64)
        if exterior_refined:
            keep_ext = pc_semi & (a_roi_i < 255) & (a_roi_i <= core_a_target)
            act_semi = pc_semi & (~keep_ext)
            a_eff_s = _NP.where(a_roi_i < 255, core_a_target, _NP.minimum(core_a_target, a_roi_i))
            nr_s = _NP.where(a_roi_i < 255, r_i64, f_r)
            ng_s = _NP.where(a_roi_i < 255, g_i64, f_g)
            nb_s = _NP.where(a_roi_i < 255, b_i64, f_b)
        else:
            act_semi = pc_semi
            a_eff_s = _NP.minimum(core_a_target, a_roi_i)
            nr_s, ng_s, nb_s = f_r, f_g, f_b

        s_full = act_semi & (mw_roi == 255)
        or_roi[s_full] = nr_s[s_full].astype(_NP.uint8)
        og_roi[s_full] = ng_s[s_full].astype(_NP.uint8)
        ob_roi[s_full] = nb_s[s_full].astype(_NP.uint8)
        oa_roi[s_full] = a_eff_s[s_full].astype(_NP.uint8)

        s_soft = act_semi & (mw_roi < 255)
        if bool(s_soft.any()):
            mw_s = mw_roi[s_soft].astype(_NP.int64)
            inv_s = 255 - mw_s
            ai_s = a_roi_i[s_soft]
            ae_s = a_eff_s[s_soft]
            a_bl = (ai_s * inv_s + ae_s * mw_s + 127) // 255
            wo = ai_s * inv_s
            wn = ae_s * mw_s
            wt = wo + wn
            safe_wt = _NP.where(wt > 0, wt, 1)
            half_wt = safe_wt >> 1
            r_bl = ((r_i64[s_soft] * wo + nr_s[s_soft] * wn + half_wt) // safe_wt).astype(_NP.uint8)
            g_bl = ((g_i64[s_soft] * wo + ng_s[s_soft] * wn + half_wt) // safe_wt).astype(_NP.uint8)
            b_bl = ((b_i64[s_soft] * wo + nb_s[s_soft] * wn + half_wt) // safe_wt).astype(_NP.uint8)
            nz_bl = a_bl > 0
            or_roi[s_soft] = _NP.where(nz_bl, r_bl, _NP.uint8(0))
            og_roi[s_soft] = _NP.where(nz_bl, g_bl, _NP.uint8(0))
            ob_roi[s_soft] = _NP.where(nz_bl, b_bl, _NP.uint8(0))
            oa_roi[s_soft] = a_bl.astype(_NP.uint8)

    # Apply pore_rim: 1px smooth color-line projection & local-thread RGB decontamination
    if bool(pore_rim.any()):
        p_pc_cnt = _build_prefix_2d_numpy(pore_core.astype(_NP.int64))
        p_pc_r = _build_prefix_2d_numpy(_NP.where(pore_core, r_i64, 0))
        p_pc_g = _build_prefix_2d_numpy(_NP.where(pore_core, g_i64, 0))
        p_pc_b = _build_prefix_2d_numpy(_NP.where(pore_core, b_i64, 0))
        p_pc_a = _build_prefix_2d_numpy(_NP.where(pore_core, core_a_target, 0))

        q_y0 = _NP.maximum(0, ys - 1)
        q_y1 = _NP.minimum(rh, ys + 2)
        q_x0 = _NP.maximum(0, xs - 1)
        q_x1 = _NP.minimum(rw, xs + 2)
        pc_cnt = _rect_sum_numpy(p_pc_cnt, q_y0, q_x0, q_y1, q_x1)
        safe_pc = _NP.where(pc_cnt > 0, pc_cnt, 1)
        half_pc = safe_pc >> 1
        sr = (_rect_sum_numpy(p_pc_r, q_y0, q_x0, q_y1, q_x1) + half_pc) // safe_pc
        sg = (_rect_sum_numpy(p_pc_g, q_y0, q_x0, q_y1, q_x1) + half_pc) // safe_pc
        sb = (_rect_sum_numpy(p_pc_b, q_y0, q_x0, q_y1, q_x1) + half_pc) // safe_pc
        a_core_mean = _rect_sum_numpy(p_pc_a, q_y0, q_x0, q_y1, q_x1).astype(_NP.float64) / (
            255.0 * safe_pc.astype(_NP.float64)
        )

        fmax = _NP.maximum(_NP.maximum(f_r, f_g), f_b)
        fmin = _NP.minimum(_NP.minimum(f_r, f_g), f_b)
        c_f = fmax - fmin
        smax = _NP.maximum(_NP.maximum(sr, sg), sb)
        smin = _NP.minimum(_NP.minimum(sr, sg), sb)
        c_s = smax - smin
        c_guard = _NP.maximum(c_f, c_s) + 6

        vx = (f_r - sr).astype(_NP.float64)
        vy = (f_g - sg).astype(_NP.float64)
        vz = (f_b - sb).astype(_NP.float64)
        v_sq = vx * vx + vy * vy + vz * vz
        safe_v_sq = _NP.where(v_sq >= _LACE_PORE_RIM_MIN_V_SQ, v_sq, 1.0)

        ux = (r_i64 - sr).astype(_NP.float64)
        uy = (g_i64 - sg).astype(_NP.float64)
        uz = (b_i64 - sb).astype(_NP.float64)
        t = (ux * vx + uy * vy + uz * vz) / safe_v_sq
        ex = ux - t * vx
        ey = uy - t * vy
        ez = uz - t * vz
        perp_sq = ex * ex + ey * ey + ez * ez
        a_target_f = a_core_mean + (1.0 - a_core_mean) * t

        rim_ok = (
            pore_rim
            & (pc_cnt > 0)
            & (c_int <= c_guard)
            & (v_sq >= _LACE_PORE_RIM_MIN_V_SQ)
            & (t > _LACE_PORE_RIM_MIN_T)
            & (t < _LACE_PORE_RIM_MAX_T)
            & (perp_sq <= _LACE_RIM_MAX_PERP_SQ)
            & (a_target_f < _LACE_OPAQUE_PROJECTION_ALPHA)
        )
        if bool(rim_ok.any()):
            a_target_r = _NP.clip(_NP.floor(a_target_f * 255.0 + 0.5), 1.0, 254.0).astype(_NP.int64)
            safe_t = _NP.where(rim_ok, t, 1.0)
            inv_t = 1.0 - safe_t
            ur = _NP.clip((r_roi - inv_t * sr.astype(_NP.float64)) / safe_t, 0.0, 255.0)
            ug = _NP.clip((g_roi - inv_t * sg.astype(_NP.float64)) / safe_t, 0.0, 255.0)
            ub = _NP.clip((b_roi - inv_t * sb.astype(_NP.float64)) / safe_t, 0.0, 255.0)
            pull = _NP.where(
                safe_t < 0.35,
                1.0,
                0.35 + 0.65 * (_LACE_PORE_RIM_MAX_T - safe_t) / (_LACE_PORE_RIM_MAX_T - 0.35),
            )
            keep = 1.0 - pull
            nr_r = _NP.clip(_NP.floor(keep * ur + pull * f_r.astype(_NP.float64) + 0.5), 0.0, 255.0).astype(
                _NP.int64
            )
            ng_r = _NP.clip(_NP.floor(keep * ug + pull * f_g.astype(_NP.float64) + 0.5), 0.0, 255.0).astype(
                _NP.int64
            )
            nb_r = _NP.clip(_NP.floor(keep * ub + pull * f_b.astype(_NP.float64) + 0.5), 0.0, 255.0).astype(
                _NP.int64
            )

            a_roi_i = a_roi.astype(_NP.int64)
            if exterior_refined:
                keep_ext_r = rim_ok & (a_roi_i < 255) & (a_roi_i <= a_target_r)
                act_rim = rim_ok & (~keep_ext_r)
                a_eff_r = _NP.where(a_roi_i < 255, a_target_r, _NP.minimum(a_target_r, a_roi_i))
                nr_r = _NP.where(a_roi_i < 255, r_i64, nr_r)
                ng_r = _NP.where(a_roi_i < 255, g_i64, ng_r)
                nb_r = _NP.where(a_roi_i < 255, b_i64, nb_r)
            else:
                act_rim = rim_ok
                a_eff_r = _NP.minimum(a_target_r, a_roi_i)

            r_full_m = act_rim & (mw_roi == 255)
            or_roi[r_full_m] = nr_r[r_full_m].astype(_NP.uint8)
            og_roi[r_full_m] = ng_r[r_full_m].astype(_NP.uint8)
            ob_roi[r_full_m] = nb_r[r_full_m].astype(_NP.uint8)
            oa_roi[r_full_m] = a_eff_r[r_full_m].astype(_NP.uint8)

            r_soft_m = act_rim & (mw_roi < 255)
            if bool(r_soft_m.any()):
                mw_s = mw_roi[r_soft_m].astype(_NP.int64)
                inv_s = 255 - mw_s
                ai_s = a_roi_i[r_soft_m]
                ae_s = a_eff_r[r_soft_m]
                a_bl = (ai_s * inv_s + ae_s * mw_s + 127) // 255
                wo = ai_s * inv_s
                wn = ae_s * mw_s
                wt = wo + wn
                safe_wt = _NP.where(wt > 0, wt, 1)
                half_wt = safe_wt >> 1
                r_bl = ((r_i64[r_soft_m] * wo + nr_r[r_soft_m] * wn + half_wt) // safe_wt).astype(_NP.uint8)
                g_bl = ((g_i64[r_soft_m] * wo + ng_r[r_soft_m] * wn + half_wt) // safe_wt).astype(_NP.uint8)
                b_bl = ((b_i64[r_soft_m] * wo + nb_r[r_soft_m] * wn + half_wt) // safe_wt).astype(_NP.uint8)
                nz_bl = a_bl > 0
                or_roi[r_soft_m] = _NP.where(nz_bl, r_bl, _NP.uint8(0))
                og_roi[r_soft_m] = _NP.where(nz_bl, g_bl, _NP.uint8(0))
                ob_roi[r_soft_m] = _NP.where(nz_bl, b_bl, _NP.uint8(0))
                oa_roi[r_soft_m] = a_bl.astype(_NP.uint8)

    return out_r.tobytes(), out_g.tobytes(), out_b.tobytes(), out_a.tobytes()


# ---------------------------------------------------------------------------
# Tinted glass interior translucency (NumPy + pure-stdlib exact parity)
# ---------------------------------------------------------------------------

_DEFAULT_GLASS_BASE_ALPHA = 0.52


def _resolve_glass_base_alpha(opacity: float) -> float:
    try:
        op = float(opacity)
    except (TypeError, ValueError):
        op = 1.0
    if not math.isfinite(op) or op >= 0.95:
        return _DEFAULT_GLASS_BASE_ALPHA
    if op <= 0.0:
        return 0.18
    return max(0.18, min(0.82, op))


def _decontaminate_glass_pixel(
    pr: int,
    pg: int,
    pb: int,
    a_eff_u8: int,
    br: int,
    bg: int,
    bb: int,
) -> tuple[int, int, int]:
    """Bounded clip-free straight-alpha background decontamination for tinted glass."""
    t_want = 1.0 - (float(a_eff_u8) / 255.0)
    if t_want <= 1e-6:
        return pr, pg, pb

    t_max = t_want
    for c_val, b_val in ((pr, br), (pg, bg), (pb, bb)):
        if b_val > 0:
            lim_lo = float(c_val) / float(b_val)
            if lim_lo < t_max:
                t_max = lim_lo
        if b_val < 255:
            lim_hi = float(255 - c_val) / float(255 - b_val)
            if lim_hi < t_max:
                t_max = lim_hi

    if t_max <= 1e-6:
        return pr, pg, pb

    # Full exact unmixing when C lies within the physical blend gamut over B;
    # 85% conservative unmixing when C is already more saturated than B-blended gamut.
    t_eff = t_want if t_max >= t_want else (0.85 * t_max)
    denom = 1.0 - t_eff
    if denom <= 1e-6:
        return pr, pg, pb

    ur = (float(pr) - t_eff * float(br)) / denom
    ug = (float(pg) - t_eff * float(bg)) / denom
    ub = (float(pb) - t_eff * float(bb)) / denom
    return _round_u8_float(ur), _round_u8_float(ug), _round_u8_float(ub)


def _apply_tinted_glass_stdlib(
    gen_r: bytes,
    gen_g: bytes,
    gen_b: bytes,
    gen_a: bytes,
    mat_weights: bytes,
    opaque_block_weights: bytes | None,
    width: int,
    height: int,
    opacity: float,
    backdrop_rgb: tuple[int, int, int],
    *,
    exterior_refined: bool,
) -> tuple[bytes, bytes, bytes, bytes]:
    bbox = _bbox_from_mask_bytes(mat_weights, width, height)
    if bbox is None:
        return gen_r, gen_g, gen_b, gen_a

    x0, y0, x1, y1 = bbox
    rw = x1 - x0
    rh = y1 - y0
    roi_n = rw * rh

    in_glass = bytearray(roi_n)
    lum_arr = [0.0] * roi_n
    sat_arr = [0.0] * roi_n
    lum_sum = 0.0
    glass_count = 0

    r_lut = [0.299 * i for i in range(256)]
    g_lut = [0.587 * i for i in range(256)]
    b_lut = [0.114 * i for i in range(256)]
    inv_255 = 1.0 / 255.0
    has_ob = opaque_block_weights is not None

    for ly in range(rh):
        gy = y0 + ly
        g_row = gy * width
        l_row = ly * rw
        for lx in range(rw):
            gx = x0 + lx
            gidx = g_row + gx
            lidx = l_row + lx
            mw = mat_weights[gidx]
            if mw == 0 or gen_a[gidx] == 0:
                continue
            if has_ob and opaque_block_weights[gidx] >= mw:
                continue
            in_glass[lidx] = 1
            pr = gen_r[gidx]
            pg = gen_g[gidx]
            pb = gen_b[gidx]
            lum = (r_lut[pr] + g_lut[pg] + b_lut[pb]) / 255.0
            cmax = pr if pr >= pg and pr >= pb else (pg if pg >= pb else pb)
            cmin = pr if pr <= pg and pr <= pb else (pg if pg <= pb else pb)
            sat = (cmax - cmin) / 255.0
            lum_arr[lidx] = lum
            sat_arr[lidx] = sat
            lum_sum += lum
            glass_count += 1

    if glass_count == 0:
        return gen_r, gen_g, gen_b, gen_a

    region_mean_y = lum_sum / float(glass_count)
    alpha_base = _resolve_glass_base_alpha(opacity)
    br, bg, bb = backdrop_rgb

    out_r = bytearray(gen_r)
    out_g = bytearray(gen_g)
    out_b = bytearray(gen_b)
    out_a = bytearray(gen_a)

    for ly in range(rh):
        gy = y0 + ly
        g_row = gy * width
        l_row = ly * rw
        for lx in range(rw):
            lidx = l_row + lx
            if not in_glass[lidx]:
                continue
            gx = x0 + lx
            gidx = g_row + gx
            mw = mat_weights[gidx]
            a_in = gen_a[gidx]
            pr = gen_r[gidx]
            pg = gen_g[gidx]
            pb = gen_b[gidx]

            lum = lum_arr[lidx]
            sat = sat_arr[lidx]

            # Local 3x3 luminance mean and 4-neighbor RGB gradient inside glass mask
            if 0 < ly < rh - 1 and 0 < lx < rw - 1:
                row_up = l_row - rw
                row_dn = l_row + rw
                i_ul = row_up + lx - 1
                i_u = row_up + lx
                i_ur = row_up + lx + 1
                i_l = lidx - 1
                i_r = lidx + 1
                i_dl = row_dn + lx - 1
                i_d = row_dn + lx
                i_dr = row_dn + lx + 1

                loc_y_sum = 0.0
                loc_y_cnt = 0
                if in_glass[i_ul]:
                    loc_y_sum += lum_arr[i_ul]
                    loc_y_cnt += 1
                if in_glass[i_u]:
                    loc_y_sum += lum_arr[i_u]
                    loc_y_cnt += 1
                if in_glass[i_ur]:
                    loc_y_sum += lum_arr[i_ur]
                    loc_y_cnt += 1
                if in_glass[i_l]:
                    loc_y_sum += lum_arr[i_l]
                    loc_y_cnt += 1
                loc_y_sum += lum
                loc_y_cnt += 1
                if in_glass[i_r]:
                    loc_y_sum += lum_arr[i_r]
                    loc_y_cnt += 1
                if in_glass[i_dl]:
                    loc_y_sum += lum_arr[i_dl]
                    loc_y_cnt += 1
                if in_glass[i_d]:
                    loc_y_sum += lum_arr[i_d]
                    loc_y_cnt += 1
                if in_glass[i_dr]:
                    loc_y_sum += lum_arr[i_dr]
                    loc_y_cnt += 1
                local_mean_y = loc_y_sum / float(loc_y_cnt)

                max_diff = 0
                if in_glass[i_l]:
                    ngidx = gidx - 1
                    dr = abs(pr - gen_r[ngidx])
                    dg = abs(pg - gen_g[ngidx])
                    db = abs(pb - gen_b[ngidx])
                    md = dr if dr >= dg and dr >= db else (dg if dg >= db else db)
                    if md > max_diff:
                        max_diff = md
                if in_glass[i_r]:
                    ngidx = gidx + 1
                    dr = abs(pr - gen_r[ngidx])
                    dg = abs(pg - gen_g[ngidx])
                    db = abs(pb - gen_b[ngidx])
                    md = dr if dr >= dg and dr >= db else (dg if dg >= db else db)
                    if md > max_diff:
                        max_diff = md
                if in_glass[i_u]:
                    ngidx = gidx - width
                    dr = abs(pr - gen_r[ngidx])
                    dg = abs(pg - gen_g[ngidx])
                    db = abs(pb - gen_b[ngidx])
                    md = dr if dr >= dg and dr >= db else (dg if dg >= db else db)
                    if md > max_diff:
                        max_diff = md
                if in_glass[i_d]:
                    ngidx = gidx + width
                    dr = abs(pr - gen_r[ngidx])
                    dg = abs(pg - gen_g[ngidx])
                    db = abs(pb - gen_b[ngidx])
                    md = dr if dr >= dg and dr >= db else (dg if dg >= db else db)
                    if md > max_diff:
                        max_diff = md
            else:
                loc_y_sum = 0.0
                loc_y_cnt = 0
                for dy in (-1, 0, 1):
                    ny = ly + dy
                    if 0 <= ny < rh:
                        n_row = ny * rw
                        for dx in (-1, 0, 1):
                            nx = lx + dx
                            if 0 <= nx < rw:
                                nidx = n_row + nx
                                if in_glass[nidx]:
                                    loc_y_sum += lum_arr[nidx]
                                    loc_y_cnt += 1
                local_mean_y = loc_y_sum / float(loc_y_cnt) if loc_y_cnt > 0 else lum

                max_diff = 0
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx = lx + dx
                    ny = ly + dy
                    if 0 <= nx < rw and 0 <= ny < rh:
                        nidx = ny * rw + nx
                        if in_glass[nidx]:
                            ngidx = (y0 + ny) * width + (x0 + nx)
                            dr = abs(pr - gen_r[ngidx])
                            dg = abs(pg - gen_g[ngidx])
                            db = abs(pb - gen_b[ngidx])
                            md = dr if dr >= dg and dr >= db else (dg if dg >= db else db)
                            if md > max_diff:
                                max_diff = md
            grad = float(max_diff) / 255.0

            # Smooth interior glass alpha guided by opacity, saturation, and optical depth
            a_interior = alpha_base + 0.10 * (sat - 0.35) + 0.08 * (0.55 - lum)
            if a_interior < 0.20:
                a_interior = 0.20
            elif a_interior > 0.76:
                a_interior = 0.76

            # Specular highlight detection (preserves crisp opaque glossy reflections)
            tb = (lum - 0.78) / (0.93 - 0.78)
            bright_part = 0.0 if tb <= 0.0 else (1.0 if tb >= 1.0 else tb * tb * (3.0 - 2.0 * tb))
            ta = (sat - 0.10) / (0.32 - 0.10)
            achromatic_part = 1.0 - (0.0 if ta <= 0.0 else (1.0 if ta >= 1.0 else ta * ta * (3.0 - 2.0 * ta)))
            delta_y = lum - region_mean_y
            local_delta_y = lum - local_mean_y
            best_dy = delta_y if delta_y >= local_delta_y else local_delta_y
            tc = (best_dy - 0.05) / (0.18 - 0.05)
            contrast_part = 0.0 if tc <= 0.0 else (1.0 if tc >= 1.0 else tc * tc * (3.0 - 2.0 * tc))
            s_spec = bright_part * achromatic_part * contrast_part
            if lum >= 0.92 and sat <= 0.14 and best_dy >= 0.03 and s_spec < 0.95:
                s_spec = 0.95

            # Dark rim / outline and bevel edge preservation
            td = (lum - 0.32) / (0.12 - 0.32)
            d_dark = 0.0 if td <= 0.0 else (1.0 if td >= 1.0 else td * td * (3.0 - 2.0 * td))
            te = (grad - 0.20) / (0.48 - 0.20)
            e_rim = 0.0 if te <= 0.0 else (1.0 if te >= 1.0 else te * te * (3.0 - 2.0 * te))

            boost = 0.96 * s_spec
            dark_boost = 0.88 * d_dark
            if dark_boost > boost:
                boost = dark_boost
            rim_boost = 0.32 * e_rim
            if rim_boost > boost:
                boost = rim_boost

            a_target_f = a_interior + (1.0 - a_interior) * boost
            if a_target_f > 1.0:
                a_target_f = 1.0
            a_target = int(a_target_f * 255.0 + 0.5)
            if a_target < 1:
                a_target = 1
            elif a_target > 255:
                a_target = 255

            # Min-safe composition with input / #70 exterior refined alpha
            if exterior_refined and a_in < 255:
                if a_in <= a_target:
                    # Already feathered exterior edge: never double-attenuate or re-decontaminate
                    continue
                a_eff = a_target
                nr, ng, nb = pr, pg, pb
            else:
                a_eff = a_target if a_target < a_in else a_in
                if a_eff < a_in:
                    t_want = 1.0 - (float(a_eff) / 255.0)
                    if t_want <= 1e-6:
                        nr, ng, nb = pr, pg, pb
                    else:
                        t_max = t_want
                        if br > 0:
                            lim_lo = float(pr) / float(br)
                            if lim_lo < t_max:
                                t_max = lim_lo
                        if br < 255:
                            lim_hi = float(255 - pr) / float(255 - br)
                            if lim_hi < t_max:
                                t_max = lim_hi
                        if bg > 0:
                            lim_lo = float(pg) / float(bg)
                            if lim_lo < t_max:
                                t_max = lim_lo
                        if bg < 255:
                            lim_hi = float(255 - pg) / float(255 - bg)
                            if lim_hi < t_max:
                                t_max = lim_hi
                        if bb > 0:
                            lim_lo = float(pb) / float(bb)
                            if lim_lo < t_max:
                                t_max = lim_lo
                        if bb < 255:
                            lim_hi = float(255 - pb) / float(255 - bb)
                            if lim_hi < t_max:
                                t_max = lim_hi
                        if t_max <= 1e-6:
                            nr, ng, nb = pr, pg, pb
                        else:
                            t_eff = t_want if t_max >= t_want else (0.85 * t_max)
                            denom = 1.0 - t_eff
                            if denom <= 1e-6:
                                nr, ng, nb = pr, pg, pb
                            else:
                                ur = (float(pr) - t_eff * float(br)) / denom
                                ug = (float(pg) - t_eff * float(bg)) / denom
                                ub = (float(pb) - t_eff * float(bb)) / denom
                                nr = 0 if ur <= 0.0 else (255 if ur >= 255.0 else int(ur + 0.5))
                                ng = 0 if ug <= 0.0 else (255 if ug >= 255.0 else int(ug + 0.5))
                                nb = 0 if ub <= 0.0 else (255 if ub >= 255.0 else int(ub + 0.5))
                else:
                    nr, ng, nb = pr, pg, pb

            if mw == 255:
                out_r[gidx] = nr
                out_g[gidx] = ng
                out_b[gidx] = nb
                out_a[gidx] = a_eff
            else:
                inv_m = 255 - mw
                a_blend = (a_in * inv_m + a_eff * mw + 127) // 255
                if a_blend == 0:
                    out_r[gidx] = 0
                    out_g[gidx] = 0
                    out_b[gidx] = 0
                    out_a[gidx] = 0
                else:
                    wo = a_in * inv_m
                    wn = a_eff * mw
                    wt = wo + wn
                    half = wt >> 1
                    out_r[gidx] = (pr * wo + nr * wn + half) // wt
                    out_g[gidx] = (pg * wo + ng * wn + half) // wt
                    out_b[gidx] = (pb * wo + nb * wn + half) // wt
                    out_a[gidx] = a_blend

    return bytes(out_r), bytes(out_g), bytes(out_b), bytes(out_a)


def _apply_tinted_glass_numpy(
    gen_r: bytes,
    gen_g: bytes,
    gen_b: bytes,
    gen_a: bytes,
    mat_weights: bytes,
    opaque_block_weights: bytes | None,
    width: int,
    height: int,
    opacity: float,
    backdrop_rgb: tuple[int, int, int],
    *,
    exterior_refined: bool,
) -> tuple[bytes, bytes, bytes, bytes]:
    assert _NP is not None
    bbox = _bbox_from_mask_bytes(mat_weights, width, height)
    if bbox is None:
        return gen_r, gen_g, gen_b, gen_a

    x0, y0, x1, y1 = bbox
    rh = y1 - y0
    rw = x1 - x0

    r_full = _NP.frombuffer(gen_r, dtype=_NP.uint8).reshape(height, width)
    g_full = _NP.frombuffer(gen_g, dtype=_NP.uint8).reshape(height, width)
    b_full = _NP.frombuffer(gen_b, dtype=_NP.uint8).reshape(height, width)
    a_full = _NP.frombuffer(gen_a, dtype=_NP.uint8).reshape(height, width)
    mw_full = _NP.frombuffer(mat_weights, dtype=_NP.uint8).reshape(height, width)

    r_u8 = r_full[y0:y1, x0:x1]
    g_u8 = g_full[y0:y1, x0:x1]
    b_u8 = b_full[y0:y1, x0:x1]
    a_roi = a_full[y0:y1, x0:x1]
    mw_roi = mw_full[y0:y1, x0:x1]

    in_glass = (mw_roi > 0) & (a_roi > 0)
    if opaque_block_weights is not None:
        ob_roi = _NP.frombuffer(opaque_block_weights, dtype=_NP.uint8).reshape(height, width)[y0:y1, x0:x1]
        in_glass = in_glass & (ob_roi < mw_roi)

    if not bool(in_glass.any()):
        return gen_r, gen_g, gen_b, gen_a

    r_f = r_u8.astype(_NP.float64)
    g_f = g_u8.astype(_NP.float64)
    b_f = b_u8.astype(_NP.float64)

    lum = (0.299 * r_f + 0.587 * g_f + 0.114 * b_f) / 255.0
    cmax = _NP.maximum(_NP.maximum(r_u8, g_u8), b_u8).astype(_NP.float64)
    cmin = _NP.minimum(_NP.minimum(r_u8, g_u8), b_u8).astype(_NP.float64)
    sat = (cmax - cmin) / 255.0

    region_mean_y = float(lum[in_glass].mean())
    alpha_base = _resolve_glass_base_alpha(opacity)

    # Local 3x3 masked luminance mean
    ig_f = in_glass.astype(_NP.float64)
    lum_m = _NP.where(in_glass, lum, 0.0)
    lum_pad = _NP.pad(lum_m, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    cnt_pad = _NP.pad(ig_f, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    loc_y_sum = (
        lum_pad[0:rh, 0:rw]
        + lum_pad[0:rh, 1 : rw + 1]
        + lum_pad[0:rh, 2 : rw + 2]
        + lum_pad[1 : rh + 1, 0:rw]
        + lum_pad[1 : rh + 1, 1 : rw + 1]
        + lum_pad[1 : rh + 1, 2 : rw + 2]
        + lum_pad[2 : rh + 2, 0:rw]
        + lum_pad[2 : rh + 2, 1 : rw + 1]
        + lum_pad[2 : rh + 2, 2 : rw + 2]
    )
    loc_y_cnt = (
        cnt_pad[0:rh, 0:rw]
        + cnt_pad[0:rh, 1 : rw + 1]
        + cnt_pad[0:rh, 2 : rw + 2]
        + cnt_pad[1 : rh + 1, 0:rw]
        + cnt_pad[1 : rh + 1, 1 : rw + 1]
        + cnt_pad[1 : rh + 1, 2 : rw + 2]
        + cnt_pad[2 : rh + 2, 0:rw]
        + cnt_pad[2 : rh + 2, 1 : rw + 1]
        + cnt_pad[2 : rh + 2, 2 : rw + 2]
    )
    safe_cnt = _NP.where(loc_y_cnt > 0.0, loc_y_cnt, 1.0)
    local_mean_y = _NP.where(loc_y_cnt > 0.0, loc_y_sum / safe_cnt, lum)

    # 4-neighbor max RGB diff inside glass mask
    r_i = r_u8.astype(_NP.int32)
    g_i = g_u8.astype(_NP.int32)
    b_i = b_u8.astype(_NP.int32)
    max_diff = _NP.zeros((rh, rw), dtype=_NP.int32)
    if rw > 1:
        pair_h = in_glass[:, :-1] & in_glass[:, 1:]
        dh = _NP.maximum(
            _NP.maximum(_NP.abs(r_i[:, :-1] - r_i[:, 1:]), _NP.abs(g_i[:, :-1] - g_i[:, 1:])),
            _NP.abs(b_i[:, :-1] - b_i[:, 1:]),
        )
        dh = _NP.where(pair_h, dh, 0)
        max_diff[:, :-1] = _NP.maximum(max_diff[:, :-1], dh)
        max_diff[:, 1:] = _NP.maximum(max_diff[:, 1:], dh)
    if rh > 1:
        pair_v = in_glass[:-1, :] & in_glass[1:, :]
        dv = _NP.maximum(
            _NP.maximum(_NP.abs(r_i[:-1, :] - r_i[1:, :]), _NP.abs(g_i[:-1, :] - g_i[1:, :])),
            _NP.abs(b_i[:-1, :] - b_i[1:, :]),
        )
        dv = _NP.where(pair_v, dv, 0)
        max_diff[:-1, :] = _NP.maximum(max_diff[:-1, :], dv)
        max_diff[1:, :] = _NP.maximum(max_diff[1:, :], dv)
    grad = max_diff.astype(_NP.float64) / 255.0

    a_interior = _NP.clip(alpha_base + 0.10 * (sat - 0.35) + 0.08 * (0.55 - lum), 0.20, 0.76)

    bright_part = _smoothstep_numpy(0.78, 0.93, lum)
    achromatic_part = 1.0 - _smoothstep_numpy(0.10, 0.32, sat)
    best_dy = _NP.maximum(lum - region_mean_y, lum - local_mean_y)
    contrast_part = _smoothstep_numpy(0.05, 0.18, best_dy)
    s_spec = bright_part * achromatic_part * contrast_part
    hard_spec = (lum >= 0.92) & (sat <= 0.14) & (best_dy >= 0.03)
    s_spec = _NP.where(hard_spec, _NP.maximum(s_spec, 0.95), s_spec)

    d_dark = _smoothstep_numpy(0.32, 0.12, lum)
    e_rim = _smoothstep_numpy(0.20, 0.48, grad)
    boost = _NP.maximum(_NP.maximum(0.96 * s_spec, 0.88 * d_dark), 0.32 * e_rim)

    a_target_f = _NP.minimum(1.0, a_interior + (1.0 - a_interior) * boost)
    a_target = _NP.clip(_NP.floor(a_target_f * 255.0 + 0.5), 1.0, 255.0).astype(_NP.uint8)

    if exterior_refined:
        keep_ext = in_glass & (a_roi < 255) & (a_roi <= a_target)
        a_eff = _NP.where(in_glass & (~keep_ext), _NP.minimum(a_roi, a_target), a_roi)
        do_decontam = in_glass & (a_roi == 255) & (a_eff < a_roi)
    else:
        keep_ext = _NP.zeros_like(in_glass)
        a_eff = _NP.where(in_glass, _NP.minimum(a_roi, a_target), a_roi)
        do_decontam = in_glass & (a_eff < a_roi)

    nr = r_u8.copy()
    ng = g_u8.copy()
    nb = b_u8.copy()

    if bool(do_decontam.any()):
        br, bg, bb = backdrop_rgb
        t_want = 1.0 - (a_eff.astype(_NP.float64) / 255.0)
        t_max = t_want.copy()
        for ch_f, b_val in ((r_f, br), (g_f, bg), (b_f, bb)):
            if b_val > 0:
                t_max = _NP.minimum(t_max, ch_f / float(b_val))
            if b_val < 255:
                t_max = _NP.minimum(t_max, (255.0 - ch_f) / float(255 - b_val))
        valid_t = do_decontam & (t_want > 1e-6) & (t_max > 1e-6)
        t_eff = _NP.where(t_max >= t_want, t_want, 0.85 * t_max)
        denom = _NP.where(valid_t, _NP.maximum(1.0 - t_eff, 1e-6), 1.0)
        ur = _NP.clip(_NP.floor((r_f - t_eff * float(br)) / denom + 0.5), 0.0, 255.0).astype(_NP.uint8)
        ug = _NP.clip(_NP.floor((g_f - t_eff * float(bg)) / denom + 0.5), 0.0, 255.0).astype(_NP.uint8)
        ub = _NP.clip(_NP.floor((b_f - t_eff * float(bb)) / denom + 0.5), 0.0, 255.0).astype(_NP.uint8)
        nr = _NP.where(valid_t, ur, nr)
        ng = _NP.where(valid_t, ug, ng)
        nb = _NP.where(valid_t, ub, nb)

    out_r = r_full.copy()
    out_g = g_full.copy()
    out_b = b_full.copy()
    out_a = a_full.copy()

    active = in_glass & (~keep_ext)
    full_m = active & (mw_roi == 255)
    out_r[y0:y1, x0:x1] = _NP.where(full_m, nr, out_r[y0:y1, x0:x1])
    out_g[y0:y1, x0:x1] = _NP.where(full_m, ng, out_g[y0:y1, x0:x1])
    out_b[y0:y1, x0:x1] = _NP.where(full_m, nb, out_b[y0:y1, x0:x1])
    out_a[y0:y1, x0:x1] = _NP.where(full_m, a_eff, out_a[y0:y1, x0:x1])

    soft_m = active & (mw_roi < 255)
    if bool(soft_m.any()):
        mw_s = mw_roi[soft_m].astype(_NP.int32)
        inv_s = 255 - mw_s
        ai_s = a_roi[soft_m].astype(_NP.int32)
        ae_s = a_eff[soft_m].astype(_NP.int32)
        a_blend = (ai_s * inv_s + ae_s * mw_s + 127) // 255
        wo = ai_s * inv_s
        wn = ae_s * mw_s
        wt = wo + wn
        safe_wt = _NP.where(wt > 0, wt, 1)
        half = safe_wt >> 1
        r_bl = ((r_u8[soft_m].astype(_NP.int32) * wo + nr[soft_m].astype(_NP.int32) * wn + half) // safe_wt).astype(_NP.uint8)
        g_bl = ((g_u8[soft_m].astype(_NP.int32) * wo + ng[soft_m].astype(_NP.int32) * wn + half) // safe_wt).astype(_NP.uint8)
        b_bl = ((b_u8[soft_m].astype(_NP.int32) * wo + nb[soft_m].astype(_NP.int32) * wn + half) // safe_wt).astype(_NP.uint8)
        nz = a_blend > 0
        or_roi = out_r[y0:y1, x0:x1]
        og_roi = out_g[y0:y1, x0:x1]
        ob_roi = out_b[y0:y1, x0:x1]
        oa_roi = out_a[y0:y1, x0:x1]
        or_roi[soft_m] = _NP.where(nz, r_bl, _NP.uint8(0))
        og_roi[soft_m] = _NP.where(nz, g_bl, _NP.uint8(0))
        ob_roi[soft_m] = _NP.where(nz, b_bl, _NP.uint8(0))
        oa_roi[soft_m] = a_blend.astype(_NP.uint8)

    return out_r.tobytes(), out_g.tobytes(), out_b.tobytes(), out_a.tobytes()


# ---------------------------------------------------------------------------
# Region-mask composition & canonical transparent normalization
# ---------------------------------------------------------------------------


def _pack_rgba_with_region_mask_stdlib(
    original: RgbaImage,
    proc_r: bytes,
    proc_g: bytes,
    proc_b: bytes,
    proc_a: bytes,
    region_mask_weights: bytes | None,
) -> RgbaImage:
    width, height = original.width, original.height
    n = width * height

    keep_proc_i = int.from_bytes(proc_a.translate(_NONZERO_TO_FF), "little")
    clean_r = (int.from_bytes(proc_r, "little") & keep_proc_i).to_bytes(n, "little")
    clean_g = (int.from_bytes(proc_g, "little") & keep_proc_i).to_bytes(n, "little")
    clean_b = (int.from_bytes(proc_b, "little") & keep_proc_i).to_bytes(n, "little")

    if region_mask_weights is None:
        out_px = bytearray(n * 4)
        out_px[0::4] = clean_r
        out_px[1::4] = clean_g
        out_px[2::4] = clean_b
        out_px[3::4] = proc_a
        return RgbaImage(width=width, height=height, pixels=bytes(out_px))

    rm_b = bytes(region_mask_weights) if not isinstance(region_mask_weights, bytes) else region_mask_weights
    orig_px = original.pixels
    orig_r = orig_px[0::4]
    orig_g = orig_px[1::4]
    orig_b = orig_px[2::4]
    orig_a = orig_px[3::4]

    rw_0_i = int.from_bytes(rm_b.translate(_ZERO_TO_FF), "little")
    rw_255_i = int.from_bytes(rm_b.translate(_EQ255_TO_FF), "little")

    out_r = bytearray(((int.from_bytes(orig_r, "little") & rw_0_i) | (int.from_bytes(clean_r, "little") & rw_255_i)).to_bytes(n, "little"))
    out_g = bytearray(((int.from_bytes(orig_g, "little") & rw_0_i) | (int.from_bytes(clean_g, "little") & rw_255_i)).to_bytes(n, "little"))
    out_b = bytearray(((int.from_bytes(orig_b, "little") & rw_0_i) | (int.from_bytes(clean_b, "little") & rw_255_i)).to_bytes(n, "little"))
    out_a = bytearray(((int.from_bytes(orig_a, "little") & rw_0_i) | (int.from_bytes(proc_a, "little") & rw_255_i)).to_bytes(n, "little"))

    semi_ff = rm_b.translate(_SEMI_1_TO_254)
    p = semi_ff.find(255, 0)
    while p != -1:
        rv = rm_b[p]
        inv = 255 - rv
        oa_v = orig_a[p]
        pa_v = proc_a[p]
        ao = (oa_v * inv + pa_v * rv + 127) // 255
        if ao == 0:
            out_r[p] = 0
            out_g[p] = 0
            out_b[p] = 0
            out_a[p] = 0
        else:
            wo = oa_v * inv
            wp = pa_v * rv
            wt = wo + wp
            half = wt >> 1
            out_r[p] = (orig_r[p] * wo + clean_r[p] * wp + half) // wt
            out_g[p] = (orig_g[p] * wo + clean_g[p] * wp + half) // wt
            out_b[p] = (orig_b[p] * wo + clean_b[p] * wp + half) // wt
            out_a[p] = ao
        p = semi_ff.find(255, p + 1)

    out_px = bytearray(n * 4)
    out_px[0::4] = out_r
    out_px[1::4] = out_g
    out_px[2::4] = out_b
    out_px[3::4] = out_a
    return RgbaImage(width=width, height=height, pixels=bytes(out_px))


def _pack_rgba_with_region_mask_numpy(
    original: RgbaImage,
    proc_r: bytes,
    proc_g: bytes,
    proc_b: bytes,
    proc_a: bytes,
    region_mask_weights: bytes | None,
) -> RgbaImage:
    assert _NP is not None
    width, height = original.width, original.height
    n = width * height

    pa = _NP.frombuffer(proc_a, dtype=_NP.uint8)
    nz = pa > 0
    proc_arr = _NP.empty((n, 4), dtype=_NP.uint8)
    proc_arr[:, 0] = _NP.where(nz, _NP.frombuffer(proc_r, dtype=_NP.uint8), _NP.uint8(0))
    proc_arr[:, 1] = _NP.where(nz, _NP.frombuffer(proc_g, dtype=_NP.uint8), _NP.uint8(0))
    proc_arr[:, 2] = _NP.where(nz, _NP.frombuffer(proc_b, dtype=_NP.uint8), _NP.uint8(0))
    proc_arr[:, 3] = pa

    if region_mask_weights is None:
        return RgbaImage(width=width, height=height, pixels=proc_arr.tobytes())

    orig_arr = _NP.frombuffer(original.pixels, dtype=_NP.uint8).reshape(n, 4)
    rw_arr = _NP.frombuffer(region_mask_weights, dtype=_NP.uint8)

    out = orig_arr.copy()
    full_in = rw_arr == 255
    out[full_in] = proc_arr[full_in]

    semi = (rw_arr > 0) & (rw_arr < 255)
    if bool(semi.any()):
        rw_s = rw_arr[semi].astype(_NP.int32)
        inv_s = 255 - rw_s
        oa = orig_arr[semi, 3].astype(_NP.int32)
        pa_s = proc_arr[semi, 3].astype(_NP.int32)
        a_out = (oa * inv_s + pa_s * rw_s + 127) // 255
        wo = oa * inv_s
        wp = pa_s * rw_s
        wt = wo + wp
        safe_wt = _NP.where(wt > 0, wt, 1)[:, None]
        rgb_blend = (
            orig_arr[semi, :3].astype(_NP.int32) * wo[:, None]
            + proc_arr[semi, :3].astype(_NP.int32) * wp[:, None]
            + (safe_wt >> 1)
        ) // safe_wt
        a_nz = a_out > 0
        out[semi, :3] = _NP.where(a_nz[:, None], rgb_blend.astype(_NP.uint8), _NP.uint8(0))
        out[semi, 3] = a_out.astype(_NP.uint8)

    return RgbaImage(width=width, height=height, pixels=out.tobytes())


def _combine_opaque_block_weights(
    opaque_masks: list[bytes],
    total_pixels: int,
) -> bytes | None:
    if not opaque_masks:
        return None
    if len(opaque_masks) == 1:
        return opaque_masks[0]
    if _NP is not None:
        acc = _NP.frombuffer(opaque_masks[0], dtype=_NP.uint8).copy()
        for m in opaque_masks[1:]:
            _NP.maximum(acc, _NP.frombuffer(m, dtype=_NP.uint8), out=acc)
        return acc.tobytes()

    acc_b = bytearray(opaque_masks[0])
    for m in opaque_masks[1:]:
        for i in range(total_pixels):
            v = m[i]
            if v > acc_b[i]:
                acc_b[i] = v
    return bytes(acc_b)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def apply_interior_material_translucency(
    original: RgbaImage,
    generated_rgba: RgbaImage,
    materials: Sequence[Any],
    *,
    backdrop_rgb: tuple[int, int, int] = (255, 255, 255),
    region_mask_weights: bytes | bytearray | None = None,
    mode_overrides: str | Mapping[str, str] | None = None,
    exterior_refined: bool = False,
) -> RgbaImage:
    """Apply material-aware interior translucency while safeguarding opaque regions.

    Parameters
    ----------
    original:
        Original straight-alpha canvas image prior to generation. Pixels outside
        `region_mask_weights` (`rw == 0`) are guaranteed byte-for-byte identical
        to `original`.
    generated_rgba:
        Generated straight-alpha image (either from `compose_output_rgba` or
        after Issue #70 exterior silhouette refinement).
    materials:
        Sequence of `MaterialSpec`, `MaterialRegionPlan`, or dict-like objects
        providing `id`/`material_id`, `name`, `prompt`, `opacity`, and
        `mask_weights`.
    backdrop_rgb:
        Studio backdrop RGB color rendered behind/through openings (default pure
        white `(255, 255, 255)`).
    region_mask_weights:
        Optional per-pixel `0..255` lasso/marquee mask.
    mode_overrides:
        Optional global mode string (`"preserve"`, `"lace_mesh"`, `"tinted_glass"`,
        `"auto"`) or per-`material_id` mapping.
    exterior_refined:
        Set `True` when `generated_rgba` already underwent Issue #70 exterior
        silhouette refinement so already-feathered exterior boundary pixels are
        never double-attenuated or double-decontaminated.
    """
    width, height = original.width, original.height
    if generated_rgba.width != width or generated_rgba.height != height:
        raise ValueError(
            f"generated_rgba dimensions ({generated_rgba.width}x{generated_rgba.height}) "
            f"do not match original ({width}x{height})"
        )

    total_pixels = width * height
    bg = _validate_backdrop_rgb(backdrop_rgb)

    rm_bytes: bytes | None = None
    if region_mask_weights is not None:
        rm_bytes = (
            bytes(region_mask_weights)
            if not isinstance(region_mask_weights, bytes)
            else region_mask_weights
        )
        if len(rm_bytes) != total_pixels:
            raise ValueError(
                f"region_mask_weights length {len(rm_bytes)} does not match "
                f"{width}x{height} ({total_pixels})"
            )

    # Validate global mode override even when materials is empty
    if isinstance(mode_overrides, str):
        _normalize_mode(mode_overrides)
    elif isinstance(mode_overrides, Mapping):
        for k, v in mode_overrides.items():
            _normalize_mode(v)
    elif mode_overrides is not None:
        raise ValueError(
            f"mode_overrides must be None, a mode string, or a mapping, got {type(mode_overrides).__name__}"
        )

    resolved: list[_ResolvedMaterial] = []
    opaque_masks: list[bytes] = []
    translucent_materials: list[_ResolvedMaterial] = []

    for idx, mat in enumerate(materials):
        mat_id, name, prompt, opacity, mask_bytes = _extract_material_fields(mat, idx)
        if len(mask_bytes) != total_pixels:
            raise ValueError(
                f"Material '{mat_id}' mask_weights length {len(mask_bytes)} does not match "
                f"{width}x{height} ({total_pixels})"
            )
        eff_mode = _resolve_material_mode(mat_id, name, prompt, opacity, mode_overrides)
        rec = _ResolvedMaterial(
            material_id=mat_id,
            name=name,
            prompt=prompt,
            opacity=opacity,
            mask_weights=mask_bytes,
            mode=eff_mode,
        )
        resolved.append(rec)
        if eff_mode == "preserve":
            opaque_masks.append(mask_bytes)
        else:
            translucent_materials.append(rec)

    gen_px = generated_rgba.pixels
    cur_r = gen_px[0::4]
    cur_g = gen_px[1::4]
    cur_b = gen_px[2::4]
    cur_a = gen_px[3::4]

    if not translucent_materials:
        if rm_bytes is None:
            return generated_rgba.normalize_transparent()
        if _NP is not None:
            return _pack_rgba_with_region_mask_numpy(original, cur_r, cur_g, cur_b, cur_a, rm_bytes)
        return _pack_rgba_with_region_mask_stdlib(original, cur_r, cur_g, cur_b, cur_a, rm_bytes)

    opaque_block = _combine_opaque_block_weights(opaque_masks, total_pixels)

    for rec in translucent_materials:
        if rec.mode == "lace_mesh":
            if _NP is not None:
                cur_r, cur_g, cur_b, cur_a = _apply_lace_mesh_numpy(
                    cur_r,
                    cur_g,
                    cur_b,
                    cur_a,
                    rec.mask_weights,
                    opaque_block,
                    width,
                    height,
                    bg,
                    exterior_refined=exterior_refined,
                )
            else:
                cur_r, cur_g, cur_b, cur_a = _apply_lace_mesh_stdlib(
                    cur_r,
                    cur_g,
                    cur_b,
                    cur_a,
                    rec.mask_weights,
                    opaque_block,
                    width,
                    height,
                    bg,
                    exterior_refined=exterior_refined,
                )
        elif rec.mode == "tinted_glass":
            if _NP is not None:
                cur_r, cur_g, cur_b, cur_a = _apply_tinted_glass_numpy(
                    cur_r,
                    cur_g,
                    cur_b,
                    cur_a,
                    rec.mask_weights,
                    opaque_block,
                    width,
                    height,
                    rec.opacity,
                    bg,
                    exterior_refined=exterior_refined,
                )
            else:
                cur_r, cur_g, cur_b, cur_a = _apply_tinted_glass_stdlib(
                    cur_r,
                    cur_g,
                    cur_b,
                    cur_a,
                    rec.mask_weights,
                    opaque_block,
                    width,
                    height,
                    rec.opacity,
                    bg,
                    exterior_refined=exterior_refined,
                )

    if _NP is not None:
        return _pack_rgba_with_region_mask_numpy(original, cur_r, cur_g, cur_b, cur_a, rm_bytes)
    return _pack_rgba_with_region_mask_stdlib(original, cur_r, cur_g, cur_b, cur_a, rm_bytes)


# ---------------------------------------------------------------------------
# Multi-background fringe cleanliness diagnostic helper
# ---------------------------------------------------------------------------


def _check_multi_background_fringe_stdlib(
    rgba_image: RgbaImage,
    mask_weights: bytes | None,
    validated_bgs: tuple[tuple[int, int, int], ...],
    backdrop_rgb: tuple[int, int, int],
) -> dict[str, Any]:
    px = rgba_image.pixels
    n = rgba_image.width * rgba_image.height
    br, bg_g, bb = backdrop_rgb

    total_pixels = 0
    transparent_pixels = 0
    semi_pixels = 0
    opaque_pixels = 0
    non_canonical_transparent = 0

    opaque_r_sum = 0
    opaque_g_sum = 0
    opaque_b_sum = 0

    semi_indices: list[int] = []
    trans_indices: list[int] = []

    for i in range(n):
        if mask_weights is not None and mask_weights[i] == 0:
            continue
        total_pixels += 1
        off = i * 4
        r, g, b, a = px[off], px[off + 1], px[off + 2], px[off + 3]
        if a == 0:
            transparent_pixels += 1
            trans_indices.append(i)
            if r != 0 or g != 0 or b != 0:
                non_canonical_transparent += 1
        elif a == 255:
            opaque_pixels += 1
            opaque_r_sum += r
            opaque_g_sum += g
            opaque_b_sum += b
        else:
            semi_pixels += 1
            semi_indices.append(i)

    # Estimate whether opaque foreground is genuinely distinct from backdrop_rgb
    fg_dist_from_backdrop = 0.0
    if opaque_pixels > 0:
        mr = opaque_r_sum / opaque_pixels
        mg = opaque_g_sum / opaque_pixels
        mb = opaque_b_sum / opaque_pixels
        fg_dist_from_backdrop = math.sqrt((mr - br) ** 2 + (mg - bg_g) ** 2 + (mb - bb) ** 2)

    fringe_pixel_count = 0
    semi_dist_sum = 0.0
    for i in semi_indices:
        off = i * 4
        r, g, b = px[off], px[off + 1], px[off + 2]
        dist_bg = math.sqrt((r - br) ** 2 + (g - bg_g) ** 2 + (b - bb) ** 2)
        semi_dist_sum += dist_bg
        if fg_dist_from_backdrop > 40.0 and dist_bg < 20.0:
            fringe_pixel_count += 1

    mean_semi_rgb_dist_to_backdrop = (
        round(semi_dist_sum / semi_pixels, 3) if semi_pixels > 0 else 0.0
    )
    fringe_ratio = round(fringe_pixel_count / semi_pixels, 4) if semi_pixels > 0 else 0.0

    per_background: list[dict[str, Any]] = []
    max_transparent_bleed = 0.0

    for bg_c in validated_bgs:
        tr, tg, tb = bg_c
        t_max_err = 0.0
        t_err_sum = 0.0
        for i in trans_indices:
            off = i * 4
            r, g, b, a = px[off], px[off + 1], px[off + 2], px[off + 3]
            inv = 255 - a
            cr = (r * a + tr * inv + 127) // 255
            cg = (g * a + tg * inv + 127) // 255
            cb = (b * a + tb * inv + 127) // 255
            err = float(abs(cr - tr) + abs(cg - tg) + abs(cb - tb))
            if err > t_max_err:
                t_max_err = err
            t_err_sum += err

        s_delta_sum = 0.0
        for i in semi_indices:
            off = i * 4
            r, g, b, a = px[off], px[off + 1], px[off + 2], px[off + 3]
            inv = 255 - a
            cr = (r * a + tr * inv + 127) // 255
            cg = (g * a + tg * inv + 127) // 255
            cb = (b * a + tb * inv + 127) // 255
            s_delta_sum += (abs(cr - tr) + abs(cg - tg) + abs(cb - tb)) / 3.0

        if t_max_err > max_transparent_bleed:
            max_transparent_bleed = t_max_err

        per_background.append(
            {
                "background_rgb": list(bg_c),
                "transparent_max_error": round(t_max_err, 4),
                "transparent_mean_error": round(
                    t_err_sum / transparent_pixels if transparent_pixels > 0 else 0.0, 4
                ),
                "semi_mean_delta_from_bg": round(
                    s_delta_sum / semi_pixels if semi_pixels > 0 else 0.0, 3
                ),
            }
        )

    return {
        "total_pixels": total_pixels,
        "transparent_pixels": transparent_pixels,
        "semi_transparent_pixels": semi_pixels,
        "opaque_pixels": opaque_pixels,
        "non_canonical_transparent_pixels": non_canonical_transparent,
        "max_transparent_bleed": round(max_transparent_bleed, 4),
        "mean_semi_rgb_dist_to_backdrop": mean_semi_rgb_dist_to_backdrop,
        "fringe_pixel_count": fringe_pixel_count,
        "fringe_ratio": fringe_ratio,
        "backdrop_rgb": list(backdrop_rgb),
        "per_background": per_background,
        "passed": (
            non_canonical_transparent == 0
            and max_transparent_bleed == 0.0
            and fringe_ratio <= 0.15
        ),
    }


def _check_multi_background_fringe_numpy(
    rgba_image: RgbaImage,
    mask_weights: bytes | None,
    validated_bgs: tuple[tuple[int, int, int], ...],
    backdrop_rgb: tuple[int, int, int],
) -> dict[str, Any]:
    assert _NP is not None
    arr = _NP.frombuffer(rgba_image.pixels, dtype=_NP.uint8).reshape(-1, 4)
    if mask_weights is not None:
        m = _NP.frombuffer(mask_weights, dtype=_NP.uint8) > 0
        sub = arr[m]
    else:
        sub = arr

    total_pixels = int(sub.shape[0])
    a = sub[:, 3]
    trans_mask = a == 0
    opaque_mask = a == 255
    semi_mask = (~trans_mask) & (~opaque_mask)

    transparent_pixels = int(_NP.count_nonzero(trans_mask))
    opaque_pixels = int(_NP.count_nonzero(opaque_mask))
    semi_pixels = int(_NP.count_nonzero(semi_mask))

    if transparent_pixels > 0:
        trans_rgb = sub[trans_mask, :3]
        non_canonical_transparent = int(_NP.count_nonzero((trans_rgb != 0).any(axis=1)))
    else:
        non_canonical_transparent = 0

    br, bg_g, bb = backdrop_rgb
    bg_vec = _NP.array([float(br), float(bg_g), float(bb)], dtype=_NP.float64)

    fg_dist_from_backdrop = 0.0
    if opaque_pixels > 0:
        fg_mean = sub[opaque_mask, :3].astype(_NP.float64).mean(axis=0)
        fg_dist_from_backdrop = float(_NP.sqrt(_NP.sum((fg_mean - bg_vec) ** 2)))

    if semi_pixels > 0:
        semi_sub = sub[semi_mask]
        semi_rgb_f = semi_sub[:, :3].astype(_NP.float64)
        semi_dists = _NP.sqrt(_NP.sum((semi_rgb_f - bg_vec) ** 2, axis=1))
        mean_semi_rgb_dist_to_backdrop = round(float(semi_dists.mean()), 3)
        if fg_dist_from_backdrop > 40.0:
            fringe_pixel_count = int(_NP.count_nonzero(semi_dists < 20.0))
        else:
            fringe_pixel_count = 0
        fringe_ratio = round(fringe_pixel_count / semi_pixels, 4)
    else:
        semi_sub = sub[:0]
        mean_semi_rgb_dist_to_backdrop = 0.0
        fringe_pixel_count = 0
        fringe_ratio = 0.0

    trans_sub = sub[trans_mask] if transparent_pixels > 0 else sub[:0]

    per_background: list[dict[str, Any]] = []
    max_transparent_bleed = 0.0

    for bg_c in validated_bgs:
        bg_i = _NP.array(bg_c, dtype=_NP.int32).reshape(1, 3)
        if transparent_pixels > 0:
            t_a = trans_sub[:, 3:4].astype(_NP.int32)
            t_inv = 255 - t_a
            t_comp = (trans_sub[:, :3].astype(_NP.int32) * t_a + bg_i * t_inv + 127) // 255
            t_errs = _NP.sum(_NP.abs(t_comp - bg_i), axis=1).astype(_NP.float64)
            t_max_err = float(t_errs.max())
            t_mean_err = float(t_errs.mean())
        else:
            t_max_err = 0.0
            t_mean_err = 0.0

        if semi_pixels > 0:
            s_a = semi_sub[:, 3:4].astype(_NP.int32)
            s_inv = 255 - s_a
            s_comp = (semi_sub[:, :3].astype(_NP.int32) * s_a + bg_i * s_inv + 127) // 255
            s_mean_delta = float(_NP.mean(_NP.abs(s_comp - bg_i)))
        else:
            s_mean_delta = 0.0

        if t_max_err > max_transparent_bleed:
            max_transparent_bleed = t_max_err

        per_background.append(
            {
                "background_rgb": list(bg_c),
                "transparent_max_error": round(t_max_err, 4),
                "transparent_mean_error": round(t_mean_err, 4),
                "semi_mean_delta_from_bg": round(s_mean_delta, 3),
            }
        )

    return {
        "total_pixels": total_pixels,
        "transparent_pixels": transparent_pixels,
        "semi_transparent_pixels": semi_pixels,
        "opaque_pixels": opaque_pixels,
        "non_canonical_transparent_pixels": non_canonical_transparent,
        "max_transparent_bleed": round(max_transparent_bleed, 4),
        "mean_semi_rgb_dist_to_backdrop": mean_semi_rgb_dist_to_backdrop,
        "fringe_pixel_count": fringe_pixel_count,
        "fringe_ratio": fringe_ratio,
        "backdrop_rgb": list(backdrop_rgb),
        "per_background": per_background,
        "passed": (
            non_canonical_transparent == 0
            and max_transparent_bleed == 0.0
            and fringe_ratio <= 0.15
        ),
    }


def check_multi_background_fringe(
    rgba_image: RgbaImage,
    mask_weights: bytes | bytearray | None = None,
    backgrounds: Sequence[tuple[int, int, int]] = DEFAULT_FRINGE_BACKGROUNDS,
    *,
    backdrop_rgb: tuple[int, int, int] = (255, 255, 255),
) -> dict[str, Any]:
    """Quantify transparent-hole bleed and semi-transparent fringe across backgrounds."""
    n = rgba_image.width * rgba_image.height
    mw_bytes: bytes | None = None
    if mask_weights is not None:
        mw_bytes = bytes(mask_weights) if not isinstance(mask_weights, bytes) else mask_weights
        if len(mw_bytes) != n:
            raise ValueError(
                f"mask_weights length {len(mw_bytes)} does not match "
                f"{rgba_image.width}x{rgba_image.height} ({n})"
            )

    validated_bgs = tuple(_validate_backdrop_rgb(bg) for bg in backgrounds)
    if not validated_bgs:
        raise ValueError("backgrounds must contain at least one RGB tuple")
    validated_backdrop = _validate_backdrop_rgb(backdrop_rgb)

    if _NP is not None:
        return _check_multi_background_fringe_numpy(
            rgba_image, mw_bytes, validated_bgs, validated_backdrop
        )
    return _check_multi_background_fringe_stdlib(
        rgba_image, mw_bytes, validated_bgs, validated_backdrop
    )
