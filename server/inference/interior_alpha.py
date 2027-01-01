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
    openings appear inside the lace mask, protects white/colored lace threads and
    1-pixel bright highlights via local uniformity + chroma guards, anti-aliases
    hole rims via color-line projection, and decontaminates straight-alpha RGB.
  * `"tinted_glass"`: preserves crisp specular highlights and dark rims while
    applying smooth Beer-Lambert-guided semi-transparent interior alpha and
    clip-free straight-alpha background decontamination.
  * Strict invariants: 0 changed pixels outside `region_mask_weights`, 0 holes
    outside translucent materials, canonical `(0, 0, 0, 0)` transparent pixels,
    and min-safe composition when `exterior_refined=True` (no double-attenuation
    of #70's feathered exterior silhouette).
- `check_multi_background_fringe(...)`:
  Quantifies transparent-hole bleed and semi-transparent halo cleanliness across
  multiple compositing backgrounds (default white, dark slate, and green).

Zero third-party dependencies: uses optional NumPy when installed and falls back
to an exact-parity pure Python 3.12 standard-library implementation.
"""

from __future__ import annotations

import math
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
    r"\b(?:lace|lacy|lacework|mesh|net|netting|fishnet|openwork|eyelet|tulle|gauze|veiling|filigree|embroidery|embroidered|crochet|doily|macrame|bobbinet)\b"
    r"|レース|網目|網状|メッシュ|チュール|透かし|刺繍|レース編み|レース模様|ネット編み"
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
    r"\b(?:wood|wooden|timber|oak|pine|mahogany|walnut|bark|metal|metallic|iron|steel|silver|gold|golden|brass|bronze|copper|chrome|titanium|aluminum|aluminium|stone|rock|granite|marble|brick|concrete|slate|cloth|fabric|cotton|linen|wool|silk|velvet|denim|canvas|leather|suede|ceramic|porcelain|clay|pottery|paper|cardboard|rubber|matte|opaque)\b"
    r"|木材|木目|木製|金属|鉄|鋼|銀|金製|黄金|真鍮|青銅|銅|石材|岩石|大理石|煉瓦|レンガ|布地|布|綿|麻|ウール|絹|レザー|革|陶器|磁器|粘土|紙"
    r"|(?<![透])木(?![綿])"
    r")",
    re.IGNORECASE,
)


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

    br, bg, bb = backdrop_rgb
    b_rg = br - bg
    b_gb = bg - bb
    b_rb = br - bb

    in_lace = bytearray(roi_n)
    d_arr = [0.0] * roi_n
    c_arr = [0.0] * roi_n
    bg_cand = bytearray(roi_n)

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
            if opaque_block_weights is not None and opaque_block_weights[gidx] >= mw:
                continue
            in_lace[lidx] = 1
            pr = gen_r[gidx]
            pg = gen_g[gidx]
            pb = gen_b[gidx]
            dr = pr - br
            dg = pg - bg
            db = pb - bb
            d_rgb = math.sqrt(0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db)
            dc1 = abs((pr - pg) - b_rg)
            dc2 = abs((pg - pb) - b_gb)
            dc3 = abs((pr - pb) - b_rb)
            d_chr = float(dc1 if dc1 >= dc2 and dc1 >= dc3 else (dc2 if dc2 >= dc3 else dc3))
            d_val = d_rgb + 0.45 * d_chr
            d_arr[lidx] = d_val
            c_arr[lidx] = d_chr
            if d_val <= _LACE_BG_CAND_D and d_chr <= _LACE_BG_CAND_CHROMA:
                bg_cand[lidx] = 1

    # Pass 1: identify confirmed uniform mesh opening cores (protects 1px highlights & white thread spines)
    hole_core = bytearray(roi_n)
    for ly in range(rh):
        l_row = ly * rw
        for lx in range(rw):
            lidx = l_row + lx
            if not bg_cand[lidx]:
                continue
            d_val = d_arr[lidx]
            d_chr = c_arr[lidx]
            if d_val > _LACE_FLAT_CORE_D or d_chr > _LACE_FLAT_CORE_CHROMA:
                continue

            # Count 8-connected background-matching neighbors inside the lace mask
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
                continue

            # Check 4-neighbor uniformity for noisy diffusion backdrop interiors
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

    # Fast exit if no mesh openings were detected
    if b"\x01" not in hole_core:
        return gen_r, gen_g, gen_b, gen_a

    # Pass 2: identify 1px anti-aliased rim directly adjacent (8-connected) to hole cores
    rim_mask = bytearray(roi_n)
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

    out_r = bytearray(gen_r)
    out_g = bytearray(gen_g)
    out_b = bytearray(gen_b)
    out_a = bytearray(gen_a)

    # Pass 3: compute hole core & anti-aliased rim straight RGBA with decontamination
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
                # Target alpha is 0 inside a confirmed mesh opening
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

            # Find best solid thread reference pixel in 5x5 neighborhood (not in hole_core or rim_mask)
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
                        # Preserve #70 exterior feathered pixel without double attenuation or re-decontamination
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

            # Min-safe composition with input/exterior alpha (never raises alpha above a_in)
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

    r_roi = r_full[ry0:ry1, rx0:rx1].astype(_NP.float64)
    g_roi = g_full[ry0:ry1, rx0:rx1].astype(_NP.float64)
    b_roi = b_full[ry0:ry1, rx0:rx1].astype(_NP.float64)
    a_roi = a_full[ry0:ry1, rx0:rx1]
    mw_roi = mw_full[ry0:ry1, rx0:rx1]

    in_lace = (mw_roi > 0) & (a_roi > 0)
    if opaque_block_weights is not None:
        ob_roi = _NP.frombuffer(opaque_block_weights, dtype=_NP.uint8).reshape(height, width)[ry0:ry1, rx0:rx1]
        in_lace = in_lace & (ob_roi < mw_roi)

    if not bool(in_lace.any()):
        return gen_r, gen_g, gen_b, gen_a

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
    if not bool(hole_core.any()):
        return gen_r, gen_g, gen_b, gen_a

    # 8-connected dilation of hole_core -> 1px AA rim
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

    out_r = r_full.copy()
    out_g = g_full.copy()
    out_b = b_full.copy()
    out_a = a_full.copy()

    or_roi = out_r[ry0:ry1, rx0:rx1]
    og_roi = out_g[ry0:ry1, rx0:rx1]
    ob_roi = out_b[ry0:ry1, rx0:rx1]
    oa_roi = out_a[ry0:ry1, rx0:rx1]

    # Apply hole core transparency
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

    # Apply 1px anti-aliased rim color-line projection + decontamination
    if bool(rim_mask.any()):
        solid_thread = in_lace & (~hole_core) & (~rim_mask)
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
                    if not solid_thread[ny, nx]:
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
            if opaque_block_weights is not None and opaque_block_weights[gidx] >= mw:
                continue
            in_glass[lidx] = 1
            pr = gen_r[gidx]
            pg = gen_g[gidx]
            pb = gen_b[gidx]
            lum = (0.299 * pr + 0.587 * pg + 0.114 * pb) / 255.0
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
            bright_part = _smoothstep(0.78, 0.93, lum)
            achromatic_part = 1.0 - _smoothstep(0.10, 0.32, sat)
            delta_y = lum - region_mean_y
            local_delta_y = lum - local_mean_y
            best_dy = delta_y if delta_y >= local_delta_y else local_delta_y
            contrast_part = _smoothstep(0.05, 0.18, best_dy)
            s_spec = bright_part * achromatic_part * contrast_part
            if lum >= 0.92 and sat <= 0.14 and best_dy >= 0.03:
                s_spec = max(s_spec, 0.95)

            # Dark rim / outline and bevel edge preservation
            d_dark = _smoothstep(0.32, 0.12, lum)
            e_rim = _smoothstep(0.20, 0.48, grad)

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
            a_target = max(1, min(255, _round_u8_float(a_target_f * 255.0)))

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
                    nr, ng, nb = _decontaminate_glass_pixel(pr, pg, pb, a_eff, br, bg, bb)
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


def _smoothstep_numpy(edge0: float, edge1: float, x: Any) -> Any:
    assert _NP is not None
    t = _NP.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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
