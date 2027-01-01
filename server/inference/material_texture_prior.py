"""Deterministic flat-region Material Texture Prior for SDXL img2img (Issues #75 & #77).

When a user paints a flat solid-color swatch (e.g. `#FFD4D4` pale pink floral lace or a
flat brown oak panel), the interior luminance standard deviation is `luma_std ≈ 0`. Because
SDXL img2img initializes its latent from the encoded sketch, a zero-variance flat region
often stays nearly flat even at `strength=0.75` and `CFG=5.0`, yielding zero visible floral
lace embroidery, zero recessed openwork pores (`mat_lace transparent_ratio = 0.0` in #77),
and overly smooth plastic-like wood.

This module injects deterministic, hue-preserving micro-structure priors strictly into
flat hand-painted regions (`luma_std < 8.0`) right before img2img encoding, while obeying
strict safety and honesty invariants:

- **Flat-region guard (`luma_std < 8.0`)**: Computes interior luminance standard deviation
  over opaque pixels inside each material mask. Already-detailed hand-drawn sketches
  (`luma_std >= 8.0`) receive strictly 0 bytes changed.
- **Plain / solid / smooth guard**: Never injects any texture into plain, solid, smooth,
  unpatterned, or negated materials (`plain`, `solid`, `smooth`, `無地`, `シンプル`,
  `つるつる`, `matte plain`, `no floral pattern`, etc.), keeping `#75`'s `#FFD4D4`
  floral-vs-plain A/B contrast control 100% honest and uncontaminated.
- **Material-specific micro-structure priors**:
  * `"lace"`: Scalloped floral-lace filigree lattice with bright fine lace threads
    (`+14..+22` luma) alternating with crisp recessed low-chroma openwork eyelet pores
    (`-38..-55` luma vs threads) arranged on a multi-scale hexagonal rosette + scalloped
    mesh grid, sized directly within `interior_alpha.py`'s pore-detection ray window.
  * `"floral"`: Organic multi-petal flower rosettes + curved leaf stems with soft tonal
    contrast (`±18..28` luma) and hue-preserving shading (100% opaque woven fabric).
  * `"wood"`: Wavy elongated directional wood-grain fiber striations + subtle elongated
    growth-ring cathedral arcs (`±14..22` luma, preserving warm timber hue).
  * `"metal"`: Fine brushed anisotropic sheen + crisp angled specular highlight rib +
    subtle beveled rim glint (`±16..24` luma, 100% opaque).
- **Strict pixel & color invariants**:
  * 0 bytes mutated outside each matching material mask and outside `region_mask_weights`.
  * `alpha == 0` pixels strictly preserved as canonical `(0, 0, 0, 0)`; every pixel's
    straight alpha byte is preserved bit-for-bit.
  * Mean interior RGB preserved within `<= 4/255` L1 (and `<= 5/255` per channel even on
    ceiling-clipped hues like `#FFD4D4`) via exact per-region zero-mean re-centering.

Pure Python 3.12 stdlib with an optional NumPy fast-path maintaining `<= 1 LSB` (typically
exact `0 LSB`) parity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any
import unicodedata

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

from server.png_codec import RgbaImage

VALID_TEXTURE_PRIOR_KINDS: tuple[str, ...] = (
    "none",
    "lace",
    "floral",
    "wood",
    "metal",
)

DEFAULT_FLAT_LUMA_STD_THRESHOLD: float = 8.0
DEFAULT_TEXTURE_PRIOR_STRENGTH: float = 1.0

_SQRT3 = math.sqrt(3.0)
_TWO_PI = 2.0 * math.pi
_WHITESPACE_RE = re.compile(r"\s+")

_NONZERO_TO_01 = b"\x00" + b"\x01" * 255
_EQ255_TO_01 = b"\x00" * 255 + b"\x01"
_LUMA_R_LUT: tuple[float, ...] = tuple(0.299 * i for i in range(256))
_LUMA_G_LUT: tuple[float, ...] = tuple(0.587 * i for i in range(256))
_LUMA_B_LUT: tuple[float, ...] = tuple(0.114 * i for i in range(256))

# ---------------------------------------------------------------------------
# Material classification & plain/smooth/negation guards
# ---------------------------------------------------------------------------

_PLAIN_SOLID_SMOOTH_RE = re.compile(
    r"(?:"
    r"\b(?:matte\s+plain|plain|solid|smooth|unpatterned|patternless|flat\s+color|no\s+pattern|without\s+pattern)\b"
    r"|無地|シンプル|つるつる|ツルツル|柄なし|柄無し|模様なし|模様無し|模様のない|装飾なし|単色|のっぺり"
    r")",
    re.IGNORECASE,
)

_EN_NEGATED_TEXTURE_RE = re.compile(
    r"\b(?:no|without|not|non[- ]?)\s+(?:[a-z]+\s+){0,2}"
    r"(?:lace|lacy|lacework|mesh|openwork|eyelet|doily|tulle|filigree|"
    r"floral|flower|flowers|botanical|brocade|damask|embroidery|embroidered|"
    r"wood|wooden|woodgrain|grain|timber|metal|metallic|pattern|patterns)\b",
    re.IGNORECASE,
)

_JP_NEGATED_TEXTURE_RE = re.compile(
    r"(?:レース|メッシュ|網目|網状|網|花柄|花模様|刺繍|木目|木材|金属|模様|柄)"
    r"(?:なし|無し|のない|は不要|を入れない|禁止)"
)

_LACE_RE = re.compile(
    r"(?:"
    r"\b(?:lace|lacy|lacework|mesh|eyelet|doily|tulle|filigree|openwork|crochet|guipure|bobbinet)\b"
    r"|レース|網目|網状|メッシュ|チュール|透かし|アイレット|網(?!膜)"
    r")",
    re.IGNORECASE,
)

_FLORAL_RE = re.compile(
    r"(?:"
    r"\b(?:floral|flower|flowers|flowery|botanical|brocade|damask|embroidery|embroidered|blossom|petals?)\b"
    r"|花柄|花模様|小花|花びら|刺繍|ボタニカル|ブロケード|ダマスク"
    r")",
    re.IGNORECASE,
)

_WOOD_RE = re.compile(
    r"(?:"
    r"\b(?:wood|wooden|woodgrain|oak|walnut|cedar|pine|timber|plank|bark|mahogany|birch|maple|teak)\b"
    r"|木目|木材|木製|木の|杉|檜|ヒノキ|(?<![積並])木(?![綿炭曜日])"
    r")",
    re.IGNORECASE,
)

_METAL_RE = re.compile(
    r"(?:"
    r"\b(?:metal|metallic|steel|silver|gold|golden|brass|chrome|iron|armor|armour|bronze|copper|titanium|alumin(?:um|ium))\b"
    r"|金属|メタル|金具|鉄|鋼|銀|真鍮|青銅|ブロンズ|シルバー|ゴールド|クローム"
    r")",
    re.IGNORECASE,
)

_VERTICAL_GRAIN_RE = re.compile(r"(?:\bvertical\b|縦木目|縦方向|縦縞)", re.IGNORECASE)
_HORIZONTAL_GRAIN_RE = re.compile(r"(?:\bhorizontal\b|横木目|横方向|横縞)", re.IGNORECASE)


def texture_prior_backend() -> str:
    """Return active numeric backend (`'numpy'` if NumPy is installed, else `'stdlib'`)."""
    return "numpy" if _NP is not None else "stdlib"


def _resolve_use_numpy(use_numpy: bool | None) -> bool:
    if use_numpy is None:
        return _NP is not None
    if use_numpy and _NP is None:
        raise RuntimeError("NumPy backend explicitly requested, but numpy is not installed.")
    return bool(use_numpy)


def _normalize_text(text: str) -> str:
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", str(text))).strip()


def classify_material_texture_prior(prompt: str = "", name: str = "") -> str:
    """Classify a material into `'lace'`, `'floral'`, `'wood'`, `'metal'`, or `'none'`.

    Strict priority rules:
    1. Plain / solid / smooth / unpatterned guard -> always `'none'`.
    2. Strip negated English/Japanese texture clauses (`no floral pattern`, `レースなし`, etc.).
    3. Match `'lace'` -> `'floral'` -> `'wood'` -> `'metal'` in specificity order.
    4. All other materials (glass, stone, ceramic, empty, etc.) -> `'none'`.
    """
    norm_prompt = _normalize_text(prompt)
    norm_name = _normalize_text(name)
    combined = f"{norm_name} {norm_prompt}".strip()
    if not combined:
        return "none"

    if _PLAIN_SOLID_SMOOTH_RE.search(combined):
        return "none"

    cleaned = _EN_NEGATED_TEXTURE_RE.sub(" ", combined)
    cleaned = _JP_NEGATED_TEXTURE_RE.sub(" ", cleaned)

    if _LACE_RE.search(cleaned):
        return "lace"
    if _FLORAL_RE.search(cleaned):
        return "floral"
    if _WOOD_RE.search(cleaned):
        return "wood"
    if _METAL_RE.search(cleaned):
        return "metal"
    return "none"


def _infer_wood_vertical(prompt: str, name: str, bw: int, bh: int) -> bool:
    """Determine wood grain orientation (False = horizontal fibers, True = vertical fibers)."""
    combined = f"{_normalize_text(name)} {_normalize_text(prompt)}".strip()
    if _HORIZONTAL_GRAIN_RE.search(combined):
        return False
    if _VERTICAL_GRAIN_RE.search(combined):
        return True
    # Wide planks/shelves and square panels run horizontal by default;
    # very tall narrow vertical handles (aspect >= 2.2) run vertical unless specified.
    return bh >= bw * 2.2


# ---------------------------------------------------------------------------
# Telemetry dataclasses & material extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MaterialTexturePriorEntry:
    """Per-material audit record produced by `apply_material_texture_prior_with_report`."""

    material_id: str
    kind: str
    applied: bool
    skip_reason: str | None
    luma_std_before: float
    luma_std_after: float
    pixel_count: int
    mean_rgb_delta: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "material_id": self.material_id,
            "kind": self.kind,
            "applied": self.applied,
            "skip_reason": self.skip_reason,
            "luma_std_before": round(self.luma_std_before, 4),
            "luma_std_after": round(self.luma_std_after, 4),
            "pixel_count": self.pixel_count,
            "mean_rgb_delta": [round(v, 4) for v in self.mean_rgb_delta],
        }


@dataclass(frozen=True)
class MaterialTexturePriorResult:
    """Output image and structured telemetry from `apply_material_texture_prior_with_report`."""

    image: RgbaImage
    applied: bool
    entries: tuple[MaterialTexturePriorEntry, ...]
    backend: str

    def to_telemetry_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "backend": self.backend,
            "materials": {
                e.material_id: e.kind for e in self.entries if e.applied
            },
            "entries": [e.to_dict() for e in self.entries],
        }


@dataclass(frozen=True)
class _MaterialRecord:
    material_id: str
    name: str
    prompt: str
    mask_weights: bytes


def _extract_material_record(mat: Any, index: int) -> _MaterialRecord:
    if isinstance(mat, Mapping):
        mat_id = str(
            mat.get("id")
            or mat.get("material_id")
            or mat.get("region_id")
            or f"material_{index}"
        )
        name = str(mat.get("name") or mat.get("material_name") or "")
        prompt = str(mat.get("prompt") or mat.get("material_prompt") or "")
        raw_mask = mat.get("mask_weights")
    else:
        mat_id = str(
            getattr(mat, "id", None)
            or getattr(mat, "material_id", None)
            or getattr(mat, "region_id", None)
            or f"material_{index}"
        )
        name = str(getattr(mat, "name", None) or getattr(mat, "material_name", None) or "")
        prompt = str(
            getattr(mat, "prompt", None) or getattr(mat, "material_prompt", None) or ""
        )
        raw_mask = getattr(mat, "mask_weights", None)

    if raw_mask is None:
        raise ValueError(f"Material '{mat_id}' is missing 'mask_weights'")
    mask_bytes = raw_mask if isinstance(raw_mask, bytes) else bytes(raw_mask)
    return _MaterialRecord(
        material_id=mat_id,
        name=name,
        prompt=prompt,
        mask_weights=mask_bytes,
    )


def _validate_image(image: RgbaImage) -> tuple[int, int, bytes]:
    w = int(image.width)
    h = int(image.height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Image dimensions must be positive, got {w}x{h}")
    raw = image.pixels if isinstance(image.pixels, bytes) else bytes(image.pixels)
    expected = w * h * 4
    if len(raw) != expected:
        raise ValueError(
            f"Image pixels length {len(raw)} does not match {w}x{h}x4 ({expected})"
        )
    return w, h, raw


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge0 == edge1:
        return 1.0 if x >= edge1 else 0.0
    t = (x - edge0) / (edge1 - edge0)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


def _smoothstep_np(edge0: float, edge1: float, x: Any) -> Any:
    assert _NP is not None
    t = _NP.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _clamp_round_u8(val: float) -> int:
    if val <= 0.0:
        return 0
    if val >= 255.0:
        return 255
    return int(math.floor(val + 0.5))


# ---------------------------------------------------------------------------
# Per-material interior luminance standard deviation guard
# ---------------------------------------------------------------------------


def _compute_region_luma_std_stdlib(
    pixels: bytes,
    mask: bytes,
    region_mask: bytes | None,
    total_pixels: int,
) -> tuple[float, int]:
    r_lut = _LUMA_R_LUT
    g_lut = _LUMA_G_LUT
    b_lut = _LUMA_B_LUT

    m_nz = int.from_bytes(mask.translate(_NONZERO_TO_01), "little")
    if region_mask is not None:
        m_nz &= int.from_bytes(region_mask.translate(_NONZERO_TO_01), "little")
    if m_nz == 0:
        return 0.0, 0

    a_bytes = pixels[3::4]
    opaq_i = m_nz & int.from_bytes(a_bytes.translate(_EQ255_TO_01), "little")
    if opaq_i != 0:
        target_b = opaq_i.to_bytes(total_pixels, "little")
    else:
        any_i = m_nz & int.from_bytes(a_bytes.translate(_NONZERO_TO_01), "little")
        if any_i == 0:
            return 0.0, 0
        target_b = any_i.to_bytes(total_pixels, "little")

    vals: list[float] = []
    app = vals.append
    pos = target_b.find(1, 0)
    while pos != -1:
        end = target_b.find(0, pos)
        if end == -1:
            end = total_pixels
        o4 = pos * 4
        for _ in range(pos, end):
            app(r_lut[pixels[o4]] + g_lut[pixels[o4 + 1]] + b_lut[pixels[o4 + 2]])
            o4 += 4
        pos = target_b.find(1, end)

    n = len(vals)
    if n < 2:
        return 0.0, n
    mean_y = sum(vals) / float(n)
    var = sum((v - mean_y) * (v - mean_y) for v in vals) / float(n)
    return (math.sqrt(var) if var > 0.0 else 0.0), n


def _compute_region_luma_std_numpy(
    pixels: bytes,
    mask: bytes,
    region_mask: bytes | None,
) -> tuple[float, int]:
    assert _NP is not None
    arr = _NP.frombuffer(pixels, dtype=_NP.uint8).reshape(-1, 4)
    m = _NP.frombuffer(mask, dtype=_NP.uint8) > 0
    if region_mask is not None:
        m = m & (_NP.frombuffer(region_mask, dtype=_NP.uint8) > 0)
    a = arr[:, 3]
    sel = m & (a == 255)
    n = int(_NP.count_nonzero(sel))
    if n == 0:
        sel = m & (a > 0)
        n = int(_NP.count_nonzero(sel))
    if n < 2:
        return 0.0, n
    rgb = arr[sel, :3].astype(_NP.float64)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    mean_y = float(_NP.mean(luma))
    diff = luma - mean_y
    var = float(_NP.mean(diff * diff))
    return (math.sqrt(var) if var > 0.0 else 0.0), n


def compute_region_luma_std(
    image: RgbaImage,
    mask_weights: bytes | bytearray,
    *,
    region_mask_weights: bytes | bytearray | None = None,
    use_numpy: bool | None = None,
) -> tuple[float, int]:
    """Compute interior Rec.601 luminance standard deviation over opaque pixels in `mask_weights`.

    Returns `(luma_std, pixel_count)` in `0..255` luminance units. Falls back to non-zero
    alpha pixels only if the region contains zero fully opaque (`alpha == 255`) pixels.
    """
    w, h, raw = _validate_image(image)
    total = w * h
    mask = mask_weights if isinstance(mask_weights, bytes) else bytes(mask_weights)
    if len(mask) != total:
        raise ValueError(f"mask_weights length {len(mask)} != {total}")
    rm: bytes | None = None
    if region_mask_weights is not None:
        rm = (
            region_mask_weights
            if isinstance(region_mask_weights, bytes)
            else bytes(region_mask_weights)
        )
        if len(rm) != total:
            raise ValueError(f"region_mask_weights length {len(rm)} != {total}")

    if _resolve_use_numpy(use_numpy):
        return _compute_region_luma_std_numpy(raw, mask, rm)
    return _compute_region_luma_std_stdlib(raw, mask, rm, total)


# ---------------------------------------------------------------------------
# Bounding-box & hex-lattice geometry helpers (exact stdlib / NumPy parity)
# ---------------------------------------------------------------------------


def _find_mask_bbox_stdlib(
    mask: bytes,
    alpha: bytes,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    total = width * height
    act_i = int.from_bytes(mask.translate(_NONZERO_TO_01), "little") & int.from_bytes(
        alpha.translate(_NONZERO_TO_01), "little"
    )
    if act_i == 0:
        return None
    nz_b = act_i.to_bytes(total, "little")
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


def _find_mask_bbox_numpy(
    mask: bytes,
    pixels: bytes,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    assert _NP is not None
    m = _NP.frombuffer(mask, dtype=_NP.uint8).reshape(height, width) > 0
    a = _NP.frombuffer(pixels, dtype=_NP.uint8).reshape(height, width, 4)[:, :, 3] > 0
    act = m & a
    if not bool(act.any()):
        return None
    ys = _NP.flatnonzero(act.any(axis=1))
    xs = _NP.flatnonzero(act.any(axis=0))
    return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)


# ---------------------------------------------------------------------------
# Pattern delta generators (pure stdlib)
# ---------------------------------------------------------------------------


def _hex_nearest_scalar(
    u: float,
    v: float,
    pitch: float,
    row_h: float,
) -> tuple[float, float, int, int]:
    """Return `(dx, dy, col, row)` to the nearest center of a staggered hex lattice."""
    floor = math.floor
    r_est = int(floor(v / row_h))
    best_d2 = 1e30
    best_dx = 0.0
    best_dy = 0.0
    best_c = 0
    best_r = 0
    for rr in (r_est, r_est + 1):
        cy = (rr + 0.5) * row_h
        dy = v - cy
        x_off = (0.5 * pitch) if (rr & 1) else 0.0
        c_est = int(floor((u - x_off) / pitch))
        for cc in (c_est, c_est + 1):
            cx = (cc + 0.5) * pitch + x_off
            dx = u - cx
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_dx = dx
                best_dy = dy
                best_c = cc
                best_r = rr
    return best_dx, best_dy, best_c, best_r


def _apply_zero_mean_and_clamp_stdlib(
    orig_r: list[int],
    orig_g: list[int],
    orig_b: list[int],
    dr: list[float],
    dg: list[float],
    db: list[float],
    weights: list[float],
    *,
    is_lace: bool = False,
    pore_flags: list[float] | None = None,
) -> tuple[list[int], list[int], list[int], tuple[float, float, float]]:
    """Re-center deltas to preserve mean interior RGB (`<= 4/255` L1) and clamp to uint8."""
    n = len(orig_r)
    if n == 0:
        return [], [], [], (0.0, 0.0, 0.0)

    inv_n = 1.0 / float(n)
    # Center raw deltas over non-pore (or all) pixels while protecting lace pore depth & low chroma
    if is_lace and pore_flags is not None:
        # Compute unweighted mean delta across the full region, then redistribute the
        # compensating offset strictly onto non-pore thread pixels so openwork eyelet
        # pores keep their crisp recessed neutral dark contrast!
        non_pore_w_sum = 0.0
        sum_dr = 0.0
        sum_dg = 0.0
        sum_db = 0.0
        for i in range(n):
            wi = weights[i]
            sum_dr += dr[i] * wi
            sum_dg += dg[i] * wi
            sum_db += db[i] * wi
            non_pore_w_sum += (1.0 - pore_flags[i]) * wi

        if non_pore_w_sum > 1e-6:
            shift_r = max(-10.0, min(14.0, -sum_dr / non_pore_w_sum))
            shift_g = max(-10.0, min(14.0, -sum_dg / non_pore_w_sum))
            shift_b = max(-10.0, min(14.0, -sum_db / non_pore_w_sum))
            for i in range(n):
                npw = 1.0 - pore_flags[i]
                if npw > 0.0:
                    dr[i] += shift_r * npw
                    dg[i] += shift_g * npw
                    db[i] += shift_b * npw
    else:
        w_sum = sum(weights)
        if w_sum > 1e-6:
            mean_dr = sum(dr[i] * weights[i] for i in range(n)) / w_sum
            mean_dg = sum(dg[i] * weights[i] for i in range(n)) / w_sum
            mean_db = sum(db[i] * weights[i] for i in range(n)) / w_sum
            for i in range(n):
                dr[i] -= mean_dr
                dg[i] -= mean_dg
                db[i] -= mean_db

    # 1st clamp pass + exact post-clamp residual check for ceiling/floor-clipped hues
    out_r = [0] * n
    out_g = [0] * n
    out_b = [0] * n
    res_r = 0.0
    res_g = 0.0
    res_b = 0.0
    for i in range(n):
        wi = weights[i]
        r0 = orig_r[i]
        g0 = orig_g[i]
        b0 = orig_b[i]
        vr = r0 + (dr[i] if wi == 1.0 else dr[i] * wi)
        vg = g0 + (dg[i] if wi == 1.0 else dg[i] * wi)
        vb = b0 + (db[i] if wi == 1.0 else db[i] * wi)
        nr = 0 if vr <= 0.0 else (255 if vr >= 255.0 else int(vr + 0.5))
        ng = 0 if vg <= 0.0 else (255 if vg >= 255.0 else int(vg + 0.5))
        nb = 0 if vb <= 0.0 else (255 if vb >= 255.0 else int(vb + 0.5))
        out_r[i] = nr
        out_g[i] = ng
        out_b[i] = nb
        res_r += nr - r0
        res_g += ng - g0
        res_b += nb - b0

    mean_res_r = res_r * inv_n
    mean_res_g = res_g * inv_n
    mean_res_b = res_b * inv_n

    # 2nd gentle compensation pass for non-lace ceiling/floor-clipped colors (e.g. R=255 in #FFD4D4 floral).
    # For lace we NEVER scale single channels independently inside pores because that would distort
    # neutral low-chroma pore contrast required by `interior_alpha.py`.
    if not is_lace:
        max_allowed = 3.4
        if (
            abs(mean_res_r) > max_allowed
            or abs(mean_res_g) > max_allowed
            or abs(mean_res_b) > max_allowed
        ):
            for ch_vals, ch_orig, ch_d, ch_mean in (
                (out_r, orig_r, dr, mean_res_r),
                (out_g, orig_g, dg, mean_res_g),
                (out_b, orig_b, db, mean_res_b),
            ):
                if abs(ch_mean) <= max_allowed:
                    continue
                scale_factor = max_allowed / abs(ch_mean)
                if ch_mean < 0.0:
                    for i in range(n):
                        wi = weights[i]
                        di = ch_d[i] if wi == 1.0 else ch_d[i] * wi
                        if di < 0.0:
                            di *= scale_factor
                        vc = ch_orig[i] + di
                        ch_vals[i] = 0 if vc <= 0.0 else (255 if vc >= 255.0 else int(vc + 0.5))
                else:
                    for i in range(n):
                        wi = weights[i]
                        di = ch_d[i] if wi == 1.0 else ch_d[i] * wi
                        if di > 0.0:
                            di *= scale_factor
                        vc = ch_orig[i] + di
                        ch_vals[i] = 0 if vc <= 0.0 else (255 if vc >= 255.0 else int(vc + 0.5))

            res_r = sum(out_r[i] - orig_r[i] for i in range(n))
            res_g = sum(out_g[i] - orig_g[i] for i in range(n))
            res_b = sum(out_b[i] - orig_b[i] for i in range(n))
            mean_res_r = res_r * inv_n
            mean_res_g = res_g * inv_n
            mean_res_b = res_b * inv_n

    return out_r, out_g, out_b, (mean_res_r, mean_res_g, mean_res_b)


def _generate_region_stdlib(
    kind: str,
    pixels: bytes,
    mask: bytes,
    region_mask: bytes | None,
    width: int,
    height: int,
    bbox: tuple[int, int, int, int],
    *,
    prompt: str,
    name: str,
    strength: float,
    scale_factor: float = 1.0,
) -> tuple[list[int], list[int], list[int], list[int], tuple[float, float, float]]:
    """Generate deterministic micro-structure RGB values for active pixels inside `bbox`."""
    bx0, by0, bx1, by1 = bbox
    bw = bx1 - bx0
    bh = by1 - by0
    min_dim = float(min(bw, bh))
    scale = max(1.0, float(scale_factor))
    eff_min_dim = min_dim / scale

    sin = math.sin
    cos = math.cos
    hypot = math.hypot
    atan2 = math.atan2
    exp = math.exp
    floor = math.floor

    indices: list[int] = []
    orig_r: list[int] = []
    orig_g: list[int] = []
    orig_b: list[int] = []
    weights: list[float] = []
    dr_list: list[float] = []
    dg_list: list[float] = []
    db_list: list[float] = []
    pore_flags: list[float] = []

    idx_app = indices.append
    r_app = orig_r.append
    g_app = orig_g.append
    b_app = orig_b.append
    w_app = weights.append
    dr_app = dr_list.append
    dg_app = dg_list.append
    db_app = db_list.append
    pf_app = pore_flags.append

    r_lut = _LUMA_R_LUT
    g_lut = _LUMA_G_LUT
    b_lut = _LUMA_B_LUT
    has_rm = region_mask is not None
    bw_f = float(bw)
    bh_f = float(bh)
    sqrt = math.sqrt

    if kind == "lace":
        # Hexagonal floral-lace filigree lattice with crisp recessed openwork eyelet pores
        base_pitch = max(12.0, min(26.0, eff_min_dim / 6.5))
        pitch = base_pitch * scale
        row_h = pitch * (0.5 * _SQRT3)
        half_p = 0.5 * pitch
        inv_row_h = 1.0 / row_h
        inv_pitch = 1.0 / pitch
        # Dual triangle vertices lie at distance P / sqrt(3) from medallion centers;
        # pore radius tuned for ~10-13% crisp open pore cores (transparent_ratio > 0.08)
        # while staying strictly inside interior_alpha.py's 1..12px ray enclosure window!
        dual_y_off = pitch / _SQRT3
        pore_r = max(2.05, min(4.2, 0.156 * base_pitch)) * scale
        pore_rim = max(0.50, 0.025 * base_pitch) * scale
        edge_margin = (2.0 if eff_min_dim >= 16.0 else 1.0) * scale
        collar_inv = 1.0 / max(1.0, 0.065 * pitch)
        pi_6 = math.pi / 6.0
        pi_3 = math.pi / 3.0

        edge_e0 = edge_margin - 0.5
        edge_e1 = edge_margin + 1.0
        edge_inv = 1.0 / (edge_e1 - edge_e0)
        x_u = [float(x - bx0) + 0.5 for x in range(bx0, bx1)]

        for y in range(by0, by1):
            v = float(y - by0) + 0.5
            row_off = y * width
            dist_y_edge = v if v < (bh_f - v) else (bh_f - v)
            r_est = int(floor(v * inv_row_h))
            rr0 = r_est
            rr1 = r_est + 1
            dy0 = v - (rr0 + 0.5) * row_h
            dy1 = v - (rr1 + 0.5) * row_h
            dy0_sq = dy0 * dy0
            dy1_sq = dy1 * dy1
            xoff0 = half_p if (rr0 & 1) else 0.0
            xoff1 = half_p if (rr1 & 1) else 0.0

            for lx, x in enumerate(range(bx0, bx1)):
                idx = row_off + x
                mv = mask[idx]
                if mv == 0:
                    continue
                if has_rm:
                    rw = region_mask[idx]
                    if rw == 0:
                        continue
                else:
                    rw = 255
                o4 = idx * 4
                a = pixels[o4 + 3]
                if a == 0:
                    continue

                u = x_u[lx]
                r0 = pixels[o4]
                g0 = pixels[o4 + 1]
                b0 = pixels[o4 + 2]
                y0 = r_lut[r0] + g_lut[g0] + b_lut[b0]

                # Inline O(1) nearest hex center (2 rows x 2 cols)
                c0 = int(floor((u - xoff0) * inv_pitch))
                dx = u - ((c0 + 0.5) * pitch + xoff0)
                dy = dy0
                best_d2 = dx * dx + dy0_sq
                dx_t = dx - pitch
                d2_t = dx_t * dx_t + dy0_sq
                if d2_t < best_d2:
                    best_d2 = d2_t
                    dx = dx_t

                c1 = int(floor((u - xoff1) * inv_pitch))
                dx_a = u - ((c1 + 0.5) * pitch + xoff1)
                d2_a = dx_a * dx_a + dy1_sq
                if d2_a < best_d2:
                    best_d2 = d2_a
                    dx = dx_a
                    dy = dy1
                dx_b = dx_a - pitch
                d2_b = dx_b * dx_b + dy1_sq
                if d2_b < best_d2:
                    best_d2 = d2_b
                    dx = dx_b
                    dy = dy1

                dist = sqrt(best_d2)
                r_norm = dist / half_p
                theta = atan2(dy, dx)

                # Fold angle modulo 60 deg to locate nearest dual hex vertex (eyelet site)
                ang_fold = ((theta + pi_6) % pi_3) - pi_6
                vx_loc = dist * cos(ang_fold) - dual_y_off
                vy_loc = dist * sin(ang_fold)
                d_pore = hypot(vx_loc, vy_loc)
                phi_p = atan2(vy_loc, vx_loc)
                pore_r_eff = pore_r * (1.0 + 0.08 * cos(3.0 * phi_p))

                dist_edge = dist_y_edge
                dx_e = u if u < (bw_f - u) else (bw_f - u)
                if dx_e < dist_edge:
                    dist_edge = dx_e
                if dist_edge >= edge_e1:
                    edge_allow = 1.0
                elif dist_edge <= edge_e0:
                    edge_allow = 0.0
                else:
                    te = (dist_edge - edge_e0) * edge_inv
                    edge_allow = te * te * (3.0 - 2.0 * te)

                pe0 = pore_r_eff - 0.25
                pe1 = pore_r_eff + pore_rim
                if d_pore >= pe1:
                    pore_w = 0.0
                elif d_pore <= pe0:
                    pore_w = edge_allow
                else:
                    tp = (d_pore - pe0) / (pe1 - pe0)
                    pore_w = (1.0 - tp * tp * (3.0 - 2.0 * tp)) * edge_allow

                # 6-petal scalloped floral rosette contour & fine connecting filigree threads
                cos6 = cos(6.0 * theta)
                r_petal = 0.46 + 0.13 * cos6
                t_pr = (r_norm - r_petal) / 0.11
                petal_ridge = exp(-(t_pr * t_pr))
                t_cp = r_norm / 0.15
                center_pearl = exp(-(t_cp * t_cp))
                collar_d = (d_pore - (pore_r_eff + pore_rim + 0.85)) * collar_inv
                eyelet_collar = exp(-(collar_d * collar_d))
                t_mn = (r_norm - 0.72) / 0.18
                mesh_net = 0.5 + 0.5 * cos6 * exp(-(t_mn * t_mn))

                # Raised bright lace threads (+14..+22 luma) + soft pink-saturated petal contour
                peak_t = petal_ridge
                ec_s = eyelet_collar * 0.92
                cp_s = center_pearl * 0.95
                if ec_s > peak_t:
                    peak_t = ec_s
                if cp_s > peak_t:
                    peak_t = cp_s
                thread_boost = 18.0 * peak_t + 5.0 * mesh_net
                t_ps = (r_norm - 0.27) / 0.11
                petal_shade = -8.0 * exp(-(t_ps * t_ps)) * (0.5 - 0.5 * cos6)
                luma_thread = thread_boost + petal_shade

                # Recessed openwork eyelet pore: dark (-38..-50 luma vs bright threads)
                # AND strongly desaturated toward neutral gray so interior_alpha.py carves it cleanly!
                max_ch = r0 if (r0 >= g0 and r0 >= b0) else (g0 if g0 >= b0 else b0)
                min_ch = r0 if (r0 <= g0 and r0 <= b0) else (g0 if g0 <= b0 else b0)
                chroma0 = max_ch - min_ch
                if y0 >= 120.0:
                    if chroma0 < 18:
                        pore_luma_drop = -45.0
                    elif max_ch >= 250:
                        pore_luma_drop = -35.0
                    else:
                        pore_luma_drop = -42.0
                else:
                    pore_luma_drop = -0.36 * y0
                target_pore_y = 12.0 if (y0 + pore_luma_drop) < 12.0 else (y0 + pore_luma_drop)
                pore_dr = (0.12 * (r0 + pore_luma_drop) + 0.88 * target_pore_y) - r0
                pore_dg = (0.12 * (g0 + pore_luma_drop) + 0.88 * target_pore_y) - g0
                pore_db = (0.12 * (b0 + pore_luma_drop) + 0.88 * target_pore_y) - b0

                keep_t = 1.0 - pore_w
                if chroma0 < 18 and max_ch < 252 and luma_thread > 0.0:
                    max_headroom = float(250 - max_ch)
                    if max_headroom < 0.0:
                        max_headroom = 0.0
                    if luma_thread > max_headroom:
                        luma_thread = max_headroom
                thr_r = luma_thread if (r0 < 250 or luma_thread >= 0.0) else (luma_thread * 0.25)
                thr_g = luma_thread if (g0 < 250 or luma_thread >= 0.0) else (luma_thread * 0.25)
                thr_b = luma_thread if (b0 < 250 or luma_thread >= 0.0) else (luma_thread * 0.25)

                dr_v = (keep_t * thr_r + pore_w * pore_dr) * strength
                dg_v = (keep_t * thr_g + pore_w * pore_dg) * strength
                db_v = (keep_t * thr_b + pore_w * pore_db) * strength

                w_px = 1.0 if (mv == 255 and rw == 255 and a == 255) else ((mv / 255.0) * (rw / 255.0) * (a / 255.0))
                idx_app(idx)
                r_app(r0)
                g_app(g0)
                b_app(b0)
                w_app(w_px)
                dr_app(dr_v)
                dg_app(dg_v)
                db_app(db_v)
                pf_app(pore_w)

    elif kind == "floral":
        # Organic multi-petal flower rosettes + curved leaf stems (opaque woven fabric)
        pitch = max(14.0, min(36.0, eff_min_dim / 4.2)) * scale
        row_h = pitch * (0.5 * _SQRT3)
        half_p = 0.5 * pitch
        vine_k = _TWO_PI / pitch

        inv_row_h = 1.0 / row_h
        inv_pitch = 1.0 / pitch
        x_u = [float(x - bx0) + 0.5 for x in range(bx0, bx1)]
        x_sin09 = [sin(u * 0.9) for u in x_u]
        phi_step = _TWO_PI / 16.0

        for y in range(by0, by1):
            v = float(y - by0) + 0.5
            row_off = y * width
            r_est = int(floor(v * inv_row_h))
            rr0 = r_est
            rr1 = r_est + 1
            dy0 = v - (rr0 + 0.5) * row_h
            dy1 = v - (rr1 + 0.5) * row_h
            dy0_sq = dy0 * dy0
            dy1_sq = dy1 * dy1
            xoff0 = half_p if (rr0 & 1) else 0.0
            xoff1 = half_p if (rr1 & 1) else 0.0
            v_055 = 0.55 * v
            v_sin_vine = 0.45 * sin(v * vine_k * 0.5)
            v_08 = 0.8 * v
            v_cos09 = 2.8 * cos(v * 0.9)

            for lx, x in enumerate(range(bx0, bx1)):
                idx = row_off + x
                mv = mask[idx]
                if mv == 0:
                    continue
                if has_rm:
                    rw = region_mask[idx]
                    if rw == 0:
                        continue
                else:
                    rw = 255
                o4 = idx * 4
                a = pixels[o4 + 3]
                if a == 0:
                    continue

                u = x_u[lx]
                r0 = pixels[o4]
                g0 = pixels[o4 + 1]
                b0 = pixels[o4 + 2]

                # Inline _hex_nearest_scalar
                c0 = int(floor((u - xoff0) * inv_pitch))
                dx = u - ((c0 + 0.5) * pitch + xoff0)
                dy = dy0
                best_d2 = dx * dx + dy0_sq
                cc = c0
                rr = rr0
                dx_t = dx - pitch
                d2_t = dx_t * dx_t + dy0_sq
                if d2_t < best_d2:
                    best_d2 = d2_t
                    dx = dx_t
                    cc = c0 + 1

                c1 = int(floor((u - xoff1) * inv_pitch))
                dx_a = u - ((c1 + 0.5) * pitch + xoff1)
                d2_a = dx_a * dx_a + dy1_sq
                if d2_a < best_d2:
                    best_d2 = d2_a
                    dx = dx_a
                    dy = dy1
                    cc = c1
                    rr = rr1
                dx_b = dx_a - pitch
                d2_b = dx_b * dx_b + dy1_sq
                if d2_b < best_d2:
                    best_d2 = d2_b
                    dx = dx_b
                    dy = dy1
                    cc = c1 + 1
                    rr = rr1

                r_norm = sqrt(best_d2) / half_p
                theta = atan2(dy, dx)
                phi_cell = ((rr * 37 + cc * 17) & 15) * phi_step
                ang = theta - phi_cell

                petal_wave = cos(5.0 * ang)
                r_blossom = 0.50 + 0.14 * petal_wave
                ib0 = r_blossom - 0.08
                ib1 = r_blossom + 0.08
                if r_norm >= ib1:
                    in_blossom = 0.0
                elif r_norm <= ib0:
                    in_blossom = 1.0
                else:
                    tib = (r_norm - ib0) / (ib1 - ib0)
                    in_blossom = 1.0 - tib * tib * (3.0 - 2.0 * tib)

                if r_norm <= 0.14:
                    sm_14_30 = 0.0
                elif r_norm >= 0.30:
                    sm_14_30 = 1.0
                else:
                    t14 = (r_norm - 0.14) / 0.16
                    sm_14_30 = t14 * t14 * (3.0 - 2.0 * t14)

                if r_norm <= 0.16:
                    sm_16_35 = 0.0
                elif r_norm >= 0.35:
                    sm_16_35 = 1.0
                else:
                    t16 = (r_norm - 0.16) / 0.19
                    sm_16_35 = t16 * t16 * (3.0 - 2.0 * t16)

                if r_norm <= 0.11:
                    center_dot = 1.0
                elif r_norm >= 0.17:
                    center_dot = 0.0
                else:
                    tcd = (r_norm - 0.11) / 0.06
                    center_dot = 1.0 - tcd * tcd * (3.0 - 2.0 * tcd)

                petal_body = in_blossom * (0.55 + 0.45 * petal_wave) * sm_14_30
                petal_cleft = in_blossom * (-petal_wave if petal_wave < 0.0 else 0.0) * sm_16_35
                tpr = (r_norm - 0.19) / 0.06
                pollen_ring = exp(-(tpr * tpr))

                out_blossom = 1.0 - in_blossom
                stem_curve = abs(sin((u + v_055) * vine_k * 0.5 + v_sin_vine))
                tsc = stem_curve / 0.18
                stem = out_blossom * exp(-(tsc * tsc))
                lf_v = sin((u - v_08) * vine_k) * cos((0.6 * u + v) * vine_k)
                leaf_field = out_blossom * (lf_v if lf_v > 0.0 else 0.0)
                weave = x_sin09[lx] * v_cos09

                luma_delta = (
                    24.0 * petal_body
                    + 18.0 * pollen_ring
                    - 22.0 * petal_cleft
                    - 24.0 * center_dot
                    - 16.0 * stem
                    - 14.0 * leaf_field
                    + weave
                ) * strength

                stem_cool = (stem + leaf_field) * strength
                dr_v = luma_delta - 2.5 * stem_cool
                dg_v = luma_delta + 1.5 * stem_cool
                db_v = luma_delta + 0.8 * stem_cool

                w_px = 1.0 if (mv == 255 and rw == 255 and a == 255) else ((mv / 255.0) * (rw / 255.0) * (a / 255.0))
                idx_app(idx)
                r_app(r0)
                g_app(g0)
                b_app(b0)
                w_app(w_px)
                dr_app(dr_v)
                dg_app(dg_v)
                db_app(db_v)

    elif kind == "wood":
        # Directional wavy wood-grain fiber striations + subtle elongated growth-ring arcs
        is_vert = _infer_wood_vertical(prompt, name, bw, bh)
        grain_span = float(bw if is_vert else bh)
        along_span = float(bh if is_vert else bw)
        # Fiber period ~6..12px across grain so fibers stay crisp at 512px & 1024px
        fiber_period = max(5.0, min(11.0, (grain_span / scale) / 16.0)) * scale
        grain_freq = _TWO_PI / fiber_period
        warp_freq = _TWO_PI / max(24.0 * scale, along_span * 0.85)
        # Deterministic elongated cathedral growth-ring arc center
        knot_s = along_span * 0.38
        knot_t = grain_span * 0.44

        x_u = [float(x - bx0) + 0.5 for x in range(bx0, bx1)]
        if not is_vert:
            x_sin012 = [0.25 * sin(u * 0.12) for u in x_u]
            x_knot = [(u - knot_s) * 0.18 for u in x_u]

        for y in range(by0, by1):
            v = float(y - by0) + 0.5
            row_off = y * width
            if not is_vert:
                t_coord = v
                t_knot = t_coord - knot_t
                t_w1 = 0.14 * t_coord * warp_freq
                t_w2 = 0.08 * t_coord * warp_freq
            else:
                s_coord = v
                s_sin012 = 0.25 * sin(s_coord * 0.12)
                s_knot = (s_coord - knot_s) * 0.18
                s_w1 = s_coord * warp_freq
                s_w2 = s_coord * warp_freq * 2.1

            for lx, x in enumerate(range(bx0, bx1)):
                idx = row_off + x
                mv = mask[idx]
                if mv == 0:
                    continue
                if has_rm:
                    rw = region_mask[idx]
                    if rw == 0:
                        continue
                else:
                    rw = 255
                o4 = idx * 4
                a = pixels[o4 + 3]
                if a == 0:
                    continue

                u = x_u[lx]
                r0 = pixels[o4]
                g0 = pixels[o4 + 1]
                b0 = pixels[o4 + 2]

                if not is_vert:
                    warp = (
                        1.9 * sin(u * warp_freq + t_w1)
                        + 0.85 * sin(u * warp_freq * 2.1 - t_w2)
                    )
                    ring_d = hypot(x_knot[lx], t_knot)
                    phase = (t_coord + warp) * grain_freq + 0.28 * ring_d * grain_freq
                    s_term = x_sin012[lx]
                else:
                    t_coord = u
                    warp = (
                        1.9 * sin(s_w1 + 0.14 * t_coord * warp_freq)
                        + 0.85 * sin(s_w2 - 0.08 * t_coord * warp_freq)
                    )
                    ring_d = hypot(s_knot, t_coord - knot_t)
                    phase = (t_coord + warp) * grain_freq + 0.28 * ring_d * grain_freq
                    s_term = s_sin012

                g_val = (
                    0.58 * sin(phase)
                    + 0.27 * sin(2.0 * phase + 0.65)
                    + 0.15 * sin(4.0 * phase + s_term)
                )
                luma_delta = (19.5 * g_val) * strength
                dr_v = luma_delta * 1.12
                dg_v = luma_delta * 0.96
                db_v = luma_delta * 0.78

                w_px = 1.0 if (mv == 255 and rw == 255 and a == 255) else ((mv / 255.0) * (rw / 255.0) * (a / 255.0))
                idx_app(idx)
                r_app(r0)
                g_app(g0)
                b_app(b0)
                w_app(w_px)
                dr_app(dr_v)
                dg_app(dg_v)
                db_app(db_v)

    elif kind == "metal":
        # Brushed anisotropic sheen + crisp angled specular highlight rib + beveled rim glint
        inv_bw = 2.0 / float(max(1, bw))
        inv_bh = 2.0 / float(max(1, bh))
        brush_k = _TWO_PI / (max(4.0, min(8.0, eff_min_dim / 20.0)) * scale)

        x_u = [float(x - bx0) + 0.5 for x in range(bx0, bx1)]
        x_nx = [u * inv_bw - 1.0 for u in x_u]
        x_edge = [1.0 - abs(nx) for nx in x_nx]

        for y in range(by0, by1):
            v = float(y - by0) + 0.5
            ny = v * inv_bh - 1.0
            y_edge = 1.0 - abs(ny)
            ny_diag = 0.67 * ny
            ny_bev = -0.72 * ny
            vb1 = v * brush_k
            vb2 = v * brush_k * 2.1
            row_off = y * width
            for lx, x in enumerate(range(bx0, bx1)):
                idx = row_off + x
                mv = mask[idx]
                if mv == 0:
                    continue
                if has_rm:
                    rw = region_mask[idx]
                    if rw == 0:
                        continue
                else:
                    rw = 255
                o4 = idx * 4
                a = pixels[o4 + 3]
                if a == 0:
                    continue

                u = x_u[lx]
                nx = x_nx[lx]
                r0 = pixels[o4]
                g0 = pixels[o4 + 1]
                b0 = pixels[o4 + 2]

                diag = 0.74 * nx + ny_diag
                t1 = (diag + 0.26) / 0.14
                t2 = (diag - 0.44) / 0.18
                t3 = (diag - 0.08) / 0.22
                spec_primary = exp(-(t1 * t1))
                spec_secondary = exp(-(t2 * t2))
                spec_trough = exp(-(t3 * t3))

                xe = x_edge[lx]
                edge_d = xe if xe < y_edge else y_edge
                te = edge_d / 0.07
                rim_env = exp(-(te * te))
                bd = -0.72 * nx + ny_bev
                bevel_dir = -1.0 if bd < -1.0 else (1.0 if bd > 1.0 else bd)

                brush = 0.6 * sin(vb1 + 0.05 * u) + 0.4 * sin(vb2 - 0.03 * u)

                luma_delta = (
                    24.5 * spec_primary
                    + 10.5 * spec_secondary
                    - 18.5 * spec_trough
                    + 20.0 * rim_env * bevel_dir
                    + 4.5 * brush
                ) * strength
                dr_v = luma_delta * 0.96
                dg_v = luma_delta * 1.00
                db_v = luma_delta * 1.05

                w_px = 1.0 if (mv == 255 and rw == 255 and a == 255) else ((mv / 255.0) * (rw / 255.0) * (a / 255.0))
                idx_app(idx)
                r_app(r0)
                g_app(g0)
                b_app(b0)
                w_app(w_px)
                dr_app(dr_v)
                dg_app(dg_v)
                db_app(db_v)

    if not indices:
        return [], [], [], [], (0.0, 0.0, 0.0)

    out_r, out_g, out_b, mean_delta = _apply_zero_mean_and_clamp_stdlib(
        orig_r,
        orig_g,
        orig_b,
        dr_list,
        dg_list,
        db_list,
        weights,
        is_lace=(kind == "lace"),
        pore_flags=pore_flags if kind == "lace" else None,
    )
    return indices, out_r, out_g, out_b, mean_delta


# ---------------------------------------------------------------------------
# Vectorized NumPy fast-path (0-LSB / <=1-LSB parity with stdlib)
# ---------------------------------------------------------------------------


def _hex_nearest_numpy(
    u: Any,
    v: Any,
    pitch: float,
    row_h: float,
) -> tuple[Any, Any, Any, Any]:
    assert _NP is not None
    r_est = _NP.floor(v / row_h).astype(_NP.int64)
    best_d2 = _NP.full(u.shape, 1e30, dtype=_NP.float64)
    best_dx = _NP.zeros(u.shape, dtype=_NP.float64)
    best_dy = _NP.zeros(u.shape, dtype=_NP.float64)
    best_c = _NP.zeros(u.shape, dtype=_NP.int64)
    best_r = _NP.zeros(u.shape, dtype=_NP.int64)

    for dr_i in (0, 1):
        rr = r_est + dr_i
        cy = (rr.astype(_NP.float64) + 0.5) * row_h
        dy = v - cy
        x_off = _NP.where((rr & 1) != 0, 0.5 * pitch, 0.0)
        c_est = _NP.floor((u - x_off) / pitch).astype(_NP.int64)
        for dc_i in (0, 1):
            cc = c_est + dc_i
            cx = (cc.astype(_NP.float64) + 0.5) * pitch + x_off
            dx = u - cx
            d2 = dx * dx + dy * dy
            better = d2 < best_d2
            best_d2 = _NP.where(better, d2, best_d2)
            best_dx = _NP.where(better, dx, best_dx)
            best_dy = _NP.where(better, dy, best_dy)
            best_c = _NP.where(better, cc, best_c)
            best_r = _NP.where(better, rr, best_r)

    return best_dx, best_dy, best_c, best_r


def _apply_zero_mean_and_clamp_numpy(
    orig_rgb: Any,
    d_rgb: Any,
    weights: Any,
    *,
    is_lace: bool = False,
    pore_flags: Any | None = None,
) -> tuple[Any, tuple[float, float, float]]:
    assert _NP is not None
    n = orig_rgb.shape[0]
    if n == 0:
        return orig_rgb.astype(_NP.uint8), (0.0, 0.0, 0.0)

    d_work = d_rgb.copy()
    w_col = weights[:, None]

    if is_lace and pore_flags is not None:
        npw = 1.0 - pore_flags
        non_pore_w_sum = float(_NP.sum(npw * weights))
        if non_pore_w_sum > 1e-6:
            sums = _NP.sum(d_work * w_col, axis=0)
            shifts = _NP.clip(-sums / non_pore_w_sum, -10.0, 14.0)
            d_work = d_work + npw[:, None] * shifts[None, :]
    else:
        w_sum = float(_NP.sum(weights))
        if w_sum > 1e-6:
            means = _NP.sum(d_work * w_col, axis=0) / w_sum
            d_work = d_work - means[None, :]

    scaled = d_work * w_col
    clamped = _NP.clip(_NP.floor(orig_rgb + scaled + 0.5), 0.0, 255.0)
    mean_res = _NP.mean(clamped - orig_rgb, axis=0)

    if not is_lace:
        max_allowed = 3.4
        if bool(_NP.any(_NP.abs(mean_res) > max_allowed)):
            for c in range(3):
                cm = float(mean_res[c])
                if abs(cm) <= max_allowed:
                    continue
                sf = max_allowed / abs(cm)
                sc = scaled[:, c]
                if cm < 0.0:
                    adj = _NP.where(sc < 0.0, sc * sf, sc)
                else:
                    adj = _NP.where(sc > 0.0, sc * sf, sc)
                clamped[:, c] = _NP.clip(_NP.floor(orig_rgb[:, c] + adj + 0.5), 0.0, 255.0)
            mean_res = _NP.mean(clamped - orig_rgb, axis=0)

    return clamped.astype(_NP.uint8), (
        float(mean_res[0]),
        float(mean_res[1]),
        float(mean_res[2]),
    )


def _apply_region_numpy(
    kind: str,
    orig_arr: Any,
    out_arr: Any,
    mask_2d: Any,
    region_mask_2d: Any | None,
    bbox: tuple[int, int, int, int],
    *,
    prompt: str,
    name: str,
    strength: float,
    scale_factor: float = 1.0,
) -> tuple[float, float, float]:
    assert _NP is not None
    bx0, by0, bx1, by1 = bbox
    bw = bx1 - bx0
    bh = by1 - by0
    min_dim = float(min(bw, bh))
    scale = max(1.0, float(scale_factor))
    eff_min_dim = min_dim / scale

    sub_orig = orig_arr[by0:by1, bx0:bx1, :]
    sub_mask = mask_2d[by0:by1, bx0:bx1]
    sub_alpha = sub_orig[:, :, 3]
    active = (sub_mask > 0) & (sub_alpha > 0)
    if region_mask_2d is not None:
        sub_rm = region_mask_2d[by0:by1, bx0:bx1]
        active = active & (sub_rm > 0)
    else:
        sub_rm = None

    ys_loc, xs_loc = _NP.nonzero(active)
    if ys_loc.size == 0:
        return (0.0, 0.0, 0.0)

    u = xs_loc.astype(_NP.float64) + 0.5
    v = ys_loc.astype(_NP.float64) + 0.5
    orig_rgb = sub_orig[ys_loc, xs_loc, :3].astype(_NP.float64)
    mv = sub_mask[ys_loc, xs_loc].astype(_NP.float64) / 255.0
    av = sub_alpha[ys_loc, xs_loc].astype(_NP.float64) / 255.0
    if sub_rm is not None:
        rv = sub_rm[ys_loc, xs_loc].astype(_NP.float64) / 255.0
        weights = mv * rv * av
    else:
        weights = mv * av

    pore_flags: Any | None = None
    d_rgb = _NP.zeros_like(orig_rgb, dtype=_NP.float64)

    if kind == "lace":
        base_pitch = max(12.0, min(26.0, eff_min_dim / 6.5))
        pitch = base_pitch * scale
        row_h = pitch * (0.5 * _SQRT3)
        half_p = 0.5 * pitch
        dual_y_off = pitch / _SQRT3
        pore_r = max(2.05, min(4.2, 0.156 * base_pitch)) * scale
        pore_rim = max(0.50, 0.025 * base_pitch) * scale
        edge_margin = (2.0 if eff_min_dim >= 16.0 else 1.0) * scale

        r0 = orig_rgb[:, 0]
        g0 = orig_rgb[:, 1]
        b0 = orig_rgb[:, 2]
        y0 = 0.299 * r0 + 0.587 * g0 + 0.114 * b0

        dx, dy, _cc, _rr = _hex_nearest_numpy(u, v, pitch, row_h)
        dist = _NP.hypot(dx, dy)
        r_norm = dist / half_p
        theta = _NP.arctan2(dy, dx)

        ang_fold = _NP.mod(theta + math.pi / 6.0, math.pi / 3.0) - (math.pi / 6.0)
        vx_loc = dist * _NP.cos(ang_fold) - dual_y_off
        vy_loc = dist * _NP.sin(ang_fold)
        d_pore = _NP.hypot(vx_loc, vy_loc)
        phi_p = _NP.arctan2(vy_loc, vx_loc)
        pore_r_eff = pore_r * (1.0 + 0.08 * _NP.cos(3.0 * phi_p))

        dist_edge = _NP.minimum(
            _NP.minimum(v, float(bh) - v),
            _NP.minimum(u, float(bw) - u),
        )
        edge_allow = _smoothstep_np(edge_margin - 0.5, edge_margin + 1.0, dist_edge)
        pore_w = (1.0 - _smoothstep_np(pore_r_eff - 0.25, pore_r_eff + pore_rim, d_pore)) * edge_allow

        cos6 = _NP.cos(6.0 * theta)
        r_petal = 0.46 + 0.13 * cos6
        petal_ridge = _NP.exp(-(((r_norm - r_petal) / 0.11) ** 2))
        center_pearl = _NP.exp(-((r_norm / 0.15) ** 2))
        collar_d = _NP.abs(d_pore - (pore_r_eff + pore_rim + 0.85))
        eyelet_collar = _NP.exp(-((collar_d / max(1.0, 0.065 * pitch)) ** 2))
        mesh_net = 0.5 + 0.5 * cos6 * _NP.exp(-(((r_norm - 0.72) / 0.18) ** 2))

        thread_boost = (
            18.0 * _NP.maximum(_NP.maximum(petal_ridge, eyelet_collar * 0.92), center_pearl * 0.95)
            + 5.0 * mesh_net
        )
        petal_shade = -8.0 * _NP.exp(-(((r_norm - 0.27) / 0.11) ** 2)) * (0.5 - 0.5 * cos6)
        luma_thread = thread_boost + petal_shade

        max_ch = _NP.maximum(_NP.maximum(r0, g0), b0)
        min_ch = _NP.minimum(_NP.minimum(r0, g0), b0)
        chroma0 = max_ch - min_ch
        pore_luma_drop = _NP.where(
            y0 >= 120.0,
            _NP.where(
                chroma0 < 18.0,
                -45.0,
                _NP.where(max_ch >= 250.0, -35.0, -42.0),
            ),
            -0.36 * y0,
        )
        target_pore_y = _NP.maximum(12.0, y0 + pore_luma_drop)
        pore_dr = (0.12 * (r0 + pore_luma_drop) + 0.88 * target_pore_y) - r0
        pore_dg = (0.12 * (g0 + pore_luma_drop) + 0.88 * target_pore_y) - g0
        pore_db = (0.12 * (b0 + pore_luma_drop) + 0.88 * target_pore_y) - b0

        keep_t = 1.0 - pore_w
        near_white_cap = (chroma0 < 18.0) & (max_ch < 252.0) & (luma_thread > 0.0)
        max_headroom = _NP.maximum(0.0, 250.0 - max_ch)
        luma_thread = _NP.where(near_white_cap, _NP.minimum(luma_thread, max_headroom), luma_thread)
        thr_r = _NP.where((r0 < 250.0) | (luma_thread >= 0.0), luma_thread, luma_thread * 0.25)
        thr_g = _NP.where((g0 < 250.0) | (luma_thread >= 0.0), luma_thread, luma_thread * 0.25)
        thr_b = _NP.where((b0 < 250.0) | (luma_thread >= 0.0), luma_thread, luma_thread * 0.25)

        d_rgb[:, 0] = (keep_t * thr_r + pore_w * pore_dr) * strength
        d_rgb[:, 1] = (keep_t * thr_g + pore_w * pore_dg) * strength
        d_rgb[:, 2] = (keep_t * thr_b + pore_w * pore_db) * strength
        pore_flags = pore_w

    elif kind == "floral":
        pitch = max(14.0, min(36.0, eff_min_dim / 4.2)) * scale
        row_h = pitch * (0.5 * _SQRT3)
        half_p = 0.5 * pitch
        vine_k = _TWO_PI / pitch

        dx, dy, cc, rr = _hex_nearest_numpy(u, v, pitch, row_h)
        r_norm = _NP.hypot(dx, dy) / half_p
        theta = _NP.arctan2(dy, dx)
        phi_cell = ((rr * 37 + cc * 17) & 15).astype(_NP.float64) * (_TWO_PI / 16.0)
        ang = theta - phi_cell

        petal_wave = _NP.cos(5.0 * ang)
        r_blossom = 0.50 + 0.14 * petal_wave
        in_blossom = 1.0 - _smoothstep_np(r_blossom - 0.08, r_blossom + 0.08, r_norm)
        petal_body = in_blossom * (0.55 + 0.45 * petal_wave) * _smoothstep_np(0.14, 0.30, r_norm)
        petal_cleft = in_blossom * _NP.maximum(0.0, -petal_wave) * _smoothstep_np(0.16, 0.35, r_norm)
        center_dot = 1.0 - _smoothstep_np(0.11, 0.17, r_norm)
        pollen_ring = _NP.exp(-(((r_norm - 0.19) / 0.06) ** 2))

        out_blossom = 1.0 - in_blossom
        stem_curve = _NP.abs(_NP.sin((u + 0.55 * v) * vine_k * 0.5 + 0.45 * _NP.sin(v * vine_k * 0.5)))
        stem = out_blossom * _NP.exp(-((stem_curve / 0.18) ** 2))
        leaf_field = out_blossom * _NP.maximum(
            0.0,
            _NP.sin((u - 0.8 * v) * vine_k) * _NP.cos((0.6 * u + v) * vine_k),
        )
        weave = 2.8 * (_NP.sin(u * 0.9) * _NP.cos(v * 0.9))

        luma_delta = (
            24.0 * petal_body
            + 18.0 * pollen_ring
            - 22.0 * petal_cleft
            - 24.0 * center_dot
            - 16.0 * stem
            - 14.0 * leaf_field
            + weave
        ) * strength
        stem_cool = (stem + leaf_field) * strength
        d_rgb[:, 0] = luma_delta - 2.5 * stem_cool
        d_rgb[:, 1] = luma_delta + 1.5 * stem_cool
        d_rgb[:, 2] = luma_delta + 0.8 * stem_cool

    elif kind == "wood":
        is_vert = _infer_wood_vertical(prompt, name, bw, bh)
        grain_span = float(bw if is_vert else bh)
        along_span = float(bh if is_vert else bw)
        fiber_period = max(5.0, min(11.0, (grain_span / scale) / 16.0)) * scale
        grain_freq = _TWO_PI / fiber_period
        warp_freq = _TWO_PI / max(24.0 * scale, along_span * 0.85)
        knot_s = along_span * 0.38
        knot_t = grain_span * 0.44

        s_coord = v if is_vert else u
        t_coord = u if is_vert else v

        warp = (
            1.9 * _NP.sin(s_coord * warp_freq + 0.14 * t_coord * warp_freq)
            + 0.85 * _NP.sin(s_coord * warp_freq * 2.1 - 0.08 * t_coord * warp_freq)
        )
        ring_d = _NP.hypot((s_coord - knot_s) * 0.18, t_coord - knot_t)
        phase = (t_coord + warp) * grain_freq + 0.28 * ring_d * grain_freq
        g_val = (
            0.58 * _NP.sin(phase)
            + 0.27 * _NP.sin(2.0 * phase + 0.65)
            + 0.15 * _NP.sin(4.0 * phase + 0.25 * _NP.sin(s_coord * 0.12))
        )
        luma_delta = (19.5 * g_val) * strength
        d_rgb[:, 0] = luma_delta * 1.12
        d_rgb[:, 1] = luma_delta * 0.96
        d_rgb[:, 2] = luma_delta * 0.78

    elif kind == "metal":
        inv_bw = 2.0 / float(max(1, bw))
        inv_bh = 2.0 / float(max(1, bh))
        brush_k = _TWO_PI / (max(4.0, min(8.0, eff_min_dim / 20.0)) * scale)

        nx = u * inv_bw - 1.0
        ny = v * inv_bh - 1.0
        diag = 0.74 * nx + 0.67 * ny
        spec_primary = _NP.exp(-(((diag + 0.26) / 0.14) ** 2))
        spec_secondary = _NP.exp(-(((diag - 0.44) / 0.18) ** 2))
        spec_trough = _NP.exp(-(((diag - 0.08) / 0.22) ** 2))

        edge_d = _NP.minimum(1.0 - _NP.abs(nx), 1.0 - _NP.abs(ny))
        rim_env = _NP.exp(-((edge_d / 0.07) ** 2))
        bevel_dir = _NP.clip(-0.72 * nx - 0.72 * ny, -1.0, 1.0)

        brush = 0.6 * _NP.sin(v * brush_k + 0.05 * u) + 0.4 * _NP.sin(v * brush_k * 2.1 - 0.03 * u)
        luma_delta = (
            24.5 * spec_primary
            + 10.5 * spec_secondary
            - 18.5 * spec_trough
            + 20.0 * rim_env * bevel_dir
            + 4.5 * brush
        ) * strength
        d_rgb[:, 0] = luma_delta * 0.96
        d_rgb[:, 1] = luma_delta * 1.00
        d_rgb[:, 2] = luma_delta * 1.05

    clamped_rgb, mean_delta = _apply_zero_mean_and_clamp_numpy(
        orig_rgb,
        d_rgb,
        weights,
        is_lace=(kind == "lace"),
        pore_flags=pore_flags,
    )
    out_arr[by0 + ys_loc, bx0 + xs_loc, :3] = clamped_rgb
    return mean_delta


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def apply_material_texture_prior_with_report(
    image: RgbaImage,
    materials: Sequence[Any],
    *,
    region_mask_weights: bytes | bytearray | None = None,
    flat_luma_std_threshold: float = DEFAULT_FLAT_LUMA_STD_THRESHOLD,
    strength: float = DEFAULT_TEXTURE_PRIOR_STRENGTH,
    scale_factor: float = 1.0,
    enable_texture_prior: bool = True,
    use_numpy: bool | None = None,
) -> MaterialTexturePriorResult:
    """Apply deterministic flat-region texture priors and return image + structured audit report."""
    width, height, orig_raw = _validate_image(image)
    total_pixels = width * height

    if not math.isfinite(flat_luma_std_threshold) or flat_luma_std_threshold < 0.0:
        raise ValueError(
            f"flat_luma_std_threshold must be finite and >= 0.0, got {flat_luma_std_threshold!r}"
        )
    if not math.isfinite(strength) or strength < 0.0:
        raise ValueError(f"strength must be finite and >= 0.0, got {strength!r}")
    if not math.isfinite(scale_factor) or scale_factor <= 0.0:
        raise ValueError(f"scale_factor must be finite and > 0.0, got {scale_factor!r}")
    eff_strength = min(1.0, float(strength))
    eff_scale = max(1.0, float(scale_factor))

    rm_bytes: bytes | None = None
    if region_mask_weights is not None:
        rm_bytes = (
            region_mask_weights
            if isinstance(region_mask_weights, bytes)
            else bytes(region_mask_weights)
        )
        if len(rm_bytes) != total_pixels:
            raise ValueError(
                f"region_mask_weights length {len(rm_bytes)} does not match "
                f"{width}x{height} ({total_pixels})"
            )

    np_active = _resolve_use_numpy(use_numpy)
    backend_name = "numpy" if np_active else "stdlib"

    if not enable_texture_prior or eff_strength == 0.0 or not materials:
        return MaterialTexturePriorResult(
            image=image,
            applied=False,
            entries=(),
            backend=backend_name,
        )

    records: list[_MaterialRecord] = []
    for idx, mat in enumerate(materials):
        rec = _extract_material_record(mat, idx)
        if len(rec.mask_weights) != total_pixels:
            raise ValueError(
                f"Material '{rec.material_id}' mask_weights length {len(rec.mask_weights)} "
                f"does not match {width}x{height} ({total_pixels})"
            )
        records.append(rec)

    entries: list[MaterialTexturePriorEntry] = []
    any_applied = False

    if np_active:
        assert _NP is not None
        orig_arr = _NP.frombuffer(orig_raw, dtype=_NP.uint8).reshape(height, width, 4)
        out_arr = orig_arr.copy()
        rm_2d = (
            _NP.frombuffer(rm_bytes, dtype=_NP.uint8).reshape(height, width)
            if rm_bytes is not None
            else None
        )
        for rec in records:
            kind = classify_material_texture_prior(rec.prompt, rec.name)
            if kind == "none":
                entries.append(
                    MaterialTexturePriorEntry(
                        material_id=rec.material_id,
                        kind=kind,
                        applied=False,
                        skip_reason="kind_none",
                        luma_std_before=0.0,
                        luma_std_after=0.0,
                        pixel_count=0,
                        mean_rgb_delta=(0.0, 0.0, 0.0),
                    )
                )
                continue

            luma_before, px_count = _compute_region_luma_std_numpy(
                orig_raw, rec.mask_weights, rm_bytes
            )
            if px_count == 0:
                entries.append(
                    MaterialTexturePriorEntry(
                        material_id=rec.material_id,
                        kind=kind,
                        applied=False,
                        skip_reason="empty_mask",
                        luma_std_before=0.0,
                        luma_std_after=0.0,
                        pixel_count=0,
                        mean_rgb_delta=(0.0, 0.0, 0.0),
                    )
                )
                continue
            if px_count < 4:
                entries.append(
                    MaterialTexturePriorEntry(
                        material_id=rec.material_id,
                        kind=kind,
                        applied=False,
                        skip_reason="too_small",
                        luma_std_before=luma_before,
                        luma_std_after=luma_before,
                        pixel_count=px_count,
                        mean_rgb_delta=(0.0, 0.0, 0.0),
                    )
                )
                continue
            if luma_before + 1e-9 >= flat_luma_std_threshold:
                entries.append(
                    MaterialTexturePriorEntry(
                        material_id=rec.material_id,
                        kind=kind,
                        applied=False,
                        skip_reason="already_textured",
                        luma_std_before=luma_before,
                        luma_std_after=luma_before,
                        pixel_count=px_count,
                        mean_rgb_delta=(0.0, 0.0, 0.0),
                    )
                )
                continue

            bbox = _find_mask_bbox_numpy(rec.mask_weights, orig_raw, width, height)
            if bbox is None or (bbox[2] - bbox[0]) < 2 or (bbox[3] - bbox[1]) < 2:
                entries.append(
                    MaterialTexturePriorEntry(
                        material_id=rec.material_id,
                        kind=kind,
                        applied=False,
                        skip_reason="too_small",
                        luma_std_before=luma_before,
                        luma_std_after=luma_before,
                        pixel_count=px_count,
                        mean_rgb_delta=(0.0, 0.0, 0.0),
                    )
                )
                continue

            mask_2d = _NP.frombuffer(rec.mask_weights, dtype=_NP.uint8).reshape(height, width)
            mean_delta = _apply_region_numpy(
                kind,
                orig_arr,
                out_arr,
                mask_2d,
                rm_2d,
                bbox,
                prompt=rec.prompt,
                name=rec.name,
                strength=eff_strength,
                scale_factor=eff_scale,
            )
            any_applied = True
            luma_after, _ = _compute_region_luma_std_numpy(
                out_arr.tobytes(), rec.mask_weights, rm_bytes
            )
            entries.append(
                MaterialTexturePriorEntry(
                    material_id=rec.material_id,
                    kind=kind,
                    applied=True,
                    skip_reason=None,
                    luma_std_before=luma_before,
                    luma_std_after=luma_after,
                    pixel_count=px_count,
                    mean_rgb_delta=mean_delta,
                )
            )

        out_image = (
            RgbaImage(width=width, height=height, pixels=out_arr.tobytes())
            if any_applied
            else image
        )
        return MaterialTexturePriorResult(
            image=out_image,
            applied=any_applied,
            entries=tuple(entries),
            backend=backend_name,
        )

    # Pure Python 3.12 stdlib path
    out_buf = bytearray(orig_raw)
    alpha_bytes = orig_raw[3::4]

    for rec in records:
        kind = classify_material_texture_prior(rec.prompt, rec.name)
        if kind == "none":
            entries.append(
                MaterialTexturePriorEntry(
                    material_id=rec.material_id,
                    kind=kind,
                    applied=False,
                    skip_reason="kind_none",
                    luma_std_before=0.0,
                    luma_std_after=0.0,
                    pixel_count=0,
                    mean_rgb_delta=(0.0, 0.0, 0.0),
                )
            )
            continue

        luma_before, px_count = _compute_region_luma_std_stdlib(
            orig_raw, rec.mask_weights, rm_bytes, total_pixels
        )
        if px_count == 0:
            entries.append(
                MaterialTexturePriorEntry(
                    material_id=rec.material_id,
                    kind=kind,
                    applied=False,
                    skip_reason="empty_mask",
                    luma_std_before=0.0,
                    luma_std_after=0.0,
                    pixel_count=0,
                    mean_rgb_delta=(0.0, 0.0, 0.0),
                )
            )
            continue
        if px_count < 4:
            entries.append(
                MaterialTexturePriorEntry(
                    material_id=rec.material_id,
                    kind=kind,
                    applied=False,
                    skip_reason="too_small",
                    luma_std_before=luma_before,
                    luma_std_after=luma_before,
                    pixel_count=px_count,
                    mean_rgb_delta=(0.0, 0.0, 0.0),
                )
            )
            continue
        if luma_before + 1e-9 >= flat_luma_std_threshold:
            entries.append(
                MaterialTexturePriorEntry(
                    material_id=rec.material_id,
                    kind=kind,
                    applied=False,
                    skip_reason="already_textured",
                    luma_std_before=luma_before,
                    luma_std_after=luma_before,
                    pixel_count=px_count,
                    mean_rgb_delta=(0.0, 0.0, 0.0),
                )
            )
            continue

        bbox = _find_mask_bbox_stdlib(rec.mask_weights, alpha_bytes, width, height)
        if bbox is None or (bbox[2] - bbox[0]) < 2 or (bbox[3] - bbox[1]) < 2:
            entries.append(
                MaterialTexturePriorEntry(
                    material_id=rec.material_id,
                    kind=kind,
                    applied=False,
                    skip_reason="too_small",
                    luma_std_before=luma_before,
                    luma_std_after=luma_before,
                    pixel_count=px_count,
                    mean_rgb_delta=(0.0, 0.0, 0.0),
                )
            )
            continue

        idxs, nr_list, ng_list, nb_list, mean_delta = _generate_region_stdlib(
            kind,
            orig_raw,
            rec.mask_weights,
            rm_bytes,
            width,
            height,
            bbox,
            prompt=rec.prompt,
            name=rec.name,
            strength=eff_strength,
            scale_factor=eff_scale,
        )
        if not idxs:
            entries.append(
                MaterialTexturePriorEntry(
                    material_id=rec.material_id,
                    kind=kind,
                    applied=False,
                    skip_reason="empty_mask",
                    luma_std_before=luma_before,
                    luma_std_after=luma_before,
                    pixel_count=px_count,
                    mean_rgb_delta=(0.0, 0.0, 0.0),
                )
            )
            continue

        r_lut = _LUMA_R_LUT
        g_lut = _LUMA_G_LUT
        b_lut = _LUMA_B_LUT
        lumas_op: list[float] = []
        lumas_any: list[float] = []
        op_app = lumas_op.append
        any_app = lumas_any.append
        for k in range(len(idxs)):
            idx = idxs[k]
            o4 = idx * 4
            nr = nr_list[k]
            ng = ng_list[k]
            nb = nb_list[k]
            out_buf[o4] = nr
            out_buf[o4 + 1] = ng
            out_buf[o4 + 2] = nb
            # Alpha byte out_buf[o4 + 3] is strictly untouched!
            yv = r_lut[nr] + g_lut[ng] + b_lut[nb]
            if alpha_bytes[idx] == 255:
                op_app(yv)
            elif not lumas_op:
                any_app(yv)
        any_applied = True
        vals_after = lumas_op if lumas_op else lumas_any
        n_after = len(vals_after)
        if n_after < 2:
            luma_after = 0.0
        else:
            mean_ya = sum(vals_after) / float(n_after)
            var_a = sum((v - mean_ya) * (v - mean_ya) for v in vals_after) / float(n_after)
            luma_after = math.sqrt(var_a) if var_a > 0.0 else 0.0
        entries.append(
            MaterialTexturePriorEntry(
                material_id=rec.material_id,
                kind=kind,
                applied=True,
                skip_reason=None,
                luma_std_before=luma_before,
                luma_std_after=luma_after,
                pixel_count=px_count,
                mean_rgb_delta=mean_delta,
            )
        )

    out_image = (
        RgbaImage(width=width, height=height, pixels=bytes(out_buf))
        if any_applied
        else image
    )
    return MaterialTexturePriorResult(
        image=out_image,
        applied=any_applied,
        entries=tuple(entries),
        backend=backend_name,
    )


def apply_material_texture_prior(
    image: RgbaImage,
    materials: Sequence[Any],
    *,
    region_mask_weights: bytes | bytearray | None = None,
    flat_luma_std_threshold: float = DEFAULT_FLAT_LUMA_STD_THRESHOLD,
    strength: float = DEFAULT_TEXTURE_PRIOR_STRENGTH,
    scale_factor: float = 1.0,
    enable_texture_prior: bool = True,
    use_numpy: bool | None = None,
) -> RgbaImage:
    """Inject deterministic micro-structure priors into flat (`luma_std < 8.0`) material regions.

    Guarantees:
    - 0-byte mutation outside matching material masks, outside `region_mask_weights`,
      and on transparent (`alpha == 0`) pixels.
    - 0-byte mutation on already-detailed sketches (`luma_std >= 8.0`) and on plain/solid/
      smooth materials (`plain`, `solid`, `smooth`, `無地`, `シンプル`, `つるつる`, etc.).
    - Exact straight-alpha preservation on every pixel and mean interior RGB preserved
      within `<= 4/255` L1 so base hue never drifts.
    """
    return apply_material_texture_prior_with_report(
        image,
        materials,
        region_mask_weights=region_mask_weights,
        flat_luma_std_threshold=flat_luma_std_threshold,
        strength=strength,
        scale_factor=scale_factor,
        enable_texture_prior=enable_texture_prior,
        use_numpy=use_numpy,
    ).image
