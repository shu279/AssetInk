"""Multi-material regional conditioning, soft boundary compositing, and swap diagnostics.

Implements Issue #11 regional material conditioning and Issue #46 CPU acceleration:
- Strictly separates `materials[]` semantic masks from `region_mask_png_base64` (lasso).
- Combines shared `global_prompt` with each active material's description so adjacent
  regions (e.g., wood handle + metal ornament) receive distinct texture prompts under
  one consistent overall illustration style.
- Composites per-region RGB passes with configurable seam feathering (`0..4` px) while
  guaranteeing zero bleed into transparent pixels (`A == 0`) or outside `region_mask`.
- Uses vectorized NumPy prefix-sum box blur and weighted blending when NumPy is
  installed, with an optimized zero-dependency stdlib fallback producing bit-for-bit
  identical output.
- Provides `analyze_material_swap()` (and CLI `python3 -m server.inference.regional`) to
  measure interior region delta, outside-region drift (`0`), alpha preservation (`0`),
  and exact boundary/seam pixels where cross-material blending occurs.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from itertools import accumulate, repeat
from operator import add, floordiv, sub
from pathlib import Path
from typing import Any, Callable

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

from server.inference.prompt_i18n import (
    DEFAULT_FALLBACK_STYLE_PROMPT,
    merge_negative_prompts,
    translate_material_prompt,
    translate_prompt_to_english,
)
from server.png_codec import RgbaImage
from server.protocol import GenerateRequest, MaterialSpec, default_mock_capabilities, parse_generate_request

_NONZERO_TO_FF = b"\x00" + b"\xff" * 255
_INV_255_LUT = bytes(255 - i for i in range(256))


@dataclass(frozen=True)
class MaterialRegionPlan:
    material_id: str
    material_name: str
    material_prompt: str
    combined_prompt: str
    color: str
    palette_colors: tuple[str, ...]
    opacity: float
    pixel_count: int
    bbox: tuple[int, int, int, int]  # (x0, y0, x1_exclusive, y1_exclusive)
    mask_weights: bytes
    translated_prompt: str | None = None
    prompt_translated: bool = False
    matched_jp_terms: tuple[str, ...] = ()
    unmatched_jp_terms: tuple[str, ...] = ()
    negative_prompt_hints: tuple[str, ...] = ()

    @property
    def original_material_prompt(self) -> str:
        """Raw material prompt, falling back cleanly to `material_name` when blank."""
        return self.material_prompt.strip() or self.material_name.strip()

    @property
    def effective_material_prompt(self) -> str:
        """Effective material prompt delivered to SDXL (translated English, name fallback)."""
        if self.translated_prompt is not None:
            return self.translated_prompt
        return self.material_prompt.strip() or self.material_name.strip()

    def resolved_negative_prompt(self, base_negative: str) -> str:
        """Merge `base_negative` with this region's Japanese negation hints."""
        return merge_negative_prompts(base_negative, self.negative_prompt_hints)


@dataclass(frozen=True)
class RegionalConditioningPlan:
    mode: str
    global_prompt: str
    negative_prompt: str
    regions: tuple[MaterialRegionPlan, ...]
    unassigned_pixel_count: int
    unassigned_mask_weights: bytes | None
    has_region_mask: bool
    has_reference_image: bool
    strategy: str  # "single_pass" | "regional_multidiffusion"
    original_global_prompt: str | None = None
    original_negative_prompt: str | None = None
    global_prompt_translated: bool = False
    negative_prompt_translated: bool = False
    global_matched_jp_terms: tuple[str, ...] = ()
    global_unmatched_jp_terms: tuple[str, ...] = ()
    global_negative_prompt_hints: tuple[str, ...] = ()

    @property
    def active_material_ids(self) -> tuple[str, ...]:
        return tuple(r.material_id for r in self.regions)

    @property
    def single_pass_prompt(self) -> str:
        if len(self.regions) == 1 and self.unassigned_pixel_count == 0:
            return self.regions[0].combined_prompt
        return self.global_prompt

    @property
    def single_pass_negative_prompt(self) -> str:
        if len(self.regions) == 1 and self.unassigned_pixel_count == 0:
            return self.regions[0].resolved_negative_prompt(self.negative_prompt)
        return self.negative_prompt

    @property
    def has_regional_negative_hints(self) -> bool:
        return any(bool(r.negative_prompt_hints) for r in self.regions)

    @property
    def any_prompt_translated(self) -> bool:
        return (
            self.global_prompt_translated
            or self.negative_prompt_translated
            or any(r.prompt_translated for r in self.regions)
        )

    def negative_prompt_for_region(self, region: MaterialRegionPlan) -> str:
        """Return effective negative prompt for `region`, merging global + regional negation hints."""
        return region.resolved_negative_prompt(self.negative_prompt)

    def to_applied_settings(
        self,
        *,
        negative_prompt_allowed: bool = True,
        regional_strategy_override: str | None = None,
    ) -> dict[str, Any]:
        """Build JSON-serializable regional conditioning & i18n telemetry for `applied_settings`."""
        material_prompts_applied = {r.material_id: r.combined_prompt for r in self.regions}
        material_negative_prompts_applied: dict[str, str] = {}
        material_i18n: dict[str, dict[str, Any]] = {}
        all_neg_hints: list[str] = list(self.global_negative_prompt_hints)

        for r in self.regions:
            reg_neg = self.negative_prompt_for_region(r) if negative_prompt_allowed else ""
            if reg_neg:
                material_negative_prompts_applied[r.material_id] = reg_neg
            for hint in r.negative_prompt_hints:
                if hint not in all_neg_hints:
                    all_neg_hints.append(hint)
            material_i18n[r.material_id] = {
                "original": r.original_material_prompt,
                "material_prompt": r.material_prompt,
                "material_name": r.material_name,
                "used_name_fallback": not bool(r.material_prompt.strip()),
                "english": r.effective_material_prompt,
                "combined_prompt": r.combined_prompt,
                "translated": r.prompt_translated,
                "matched_terms": list(r.matched_jp_terms),
                "unmatched_japanese": list(r.unmatched_jp_terms),
                "negative_hints": list(r.negative_prompt_hints),
                "effective_negative_prompt": reg_neg,
            }

        eff_neg = (
            self.single_pass_negative_prompt
            if (
                negative_prompt_allowed
                and len(self.regions) == 1
                and self.unassigned_pixel_count == 0
            )
            else (self.negative_prompt if negative_prompt_allowed else "")
        )
        return {
            "active_material_ids": list(self.active_material_ids),
            "unassigned_pixel_count": self.unassigned_pixel_count,
            "regional_conditioning_strategy": regional_strategy_override or self.strategy,
            "material_prompts_applied": material_prompts_applied,
            "material_negative_prompts_applied": material_negative_prompts_applied,
            "global_prompt_applied": self.global_prompt,
            "negative_prompt_effective": eff_neg,
            "prompt_i18n": {
                "translated": self.any_prompt_translated,
                "global_prompt": {
                    "original": (
                        self.original_global_prompt
                        if self.original_global_prompt is not None
                        else self.global_prompt
                    ),
                    "english": self.global_prompt,
                    "translated": self.global_prompt_translated,
                    "matched_terms": list(self.global_matched_jp_terms),
                    "unmatched_japanese": list(self.global_unmatched_jp_terms),
                    "negative_hints": list(self.global_negative_prompt_hints),
                },
                "negative_prompt": {
                    "original": (
                        self.original_negative_prompt
                        if self.original_negative_prompt is not None
                        else self.negative_prompt
                    ),
                    "english": self.negative_prompt,
                    "translated": self.negative_prompt_translated,
                    "hints_applied": all_neg_hints if negative_prompt_allowed else [],
                    "hints_detected": all_neg_hints,
                },
                "materials": material_i18n,
            },
        }


def compose_material_prompt(
    global_prompt: str,
    mat: MaterialSpec,
    *,
    default_global_prompt: str = DEFAULT_FALLBACK_STYLE_PROMPT,
) -> str:
    """Combine shared global style prompt with material prompt/name, translating Japanese for SDXL."""
    return translate_material_prompt(
        mat.prompt,
        mat.name,
        global_prompt=global_prompt,
        default_global_prompt=default_global_prompt,
    ).english


def _build_material_region_plan(
    mat: MaterialSpec,
    *,
    base_global: str,
    prioritize_material_prompt: bool,
    pixel_count: int,
    bbox: tuple[int, int, int, int],
    mask_weights: bytes,
) -> MaterialRegionPlan:
    raw_mat = mat.prompt.strip() or mat.name.strip()
    t_mat = translate_prompt_to_english(raw_mat) if raw_mat else None

    if prioritize_material_prompt:
        combined = translate_material_prompt(
            mat.prompt,
            mat.name,
            global_prompt="",
            default_global_prompt=base_global,
        ).english
    else:
        combined = translate_material_prompt(
            mat.prompt,
            mat.name,
            global_prompt=base_global,
            default_global_prompt=DEFAULT_FALLBACK_STYLE_PROMPT,
        ).english

    translated_prompt = (
        t_mat.english
        if (t_mat is not None and (t_mat.translated or t_mat.english != raw_mat))
        else None
    )
    return MaterialRegionPlan(
        material_id=mat.id,
        material_name=mat.name,
        material_prompt=mat.prompt,
        combined_prompt=combined,
        color=mat.color,
        palette_colors=mat.palette_colors,
        opacity=mat.opacity,
        pixel_count=pixel_count,
        bbox=bbox,
        mask_weights=mask_weights,
        translated_prompt=translated_prompt,
        prompt_translated=bool(t_mat is not None and t_mat.translated),
        matched_jp_terms=t_mat.matched_terms if t_mat is not None else (),
        unmatched_jp_terms=t_mat.unmatched_japanese if t_mat is not None else (),
        negative_prompt_hints=t_mat.negative_hints if t_mat is not None else (),
    )


def _build_regional_conditioning_plan_numpy(
    req: GenerateRequest,
    base_global: str,
    *,
    expanded_masks: dict[str, bytes] | None = None,
    resolved_negative: str | None = None,
    prioritize_material_prompt: bool = False,
    original_global_prompt: str | None = None,
    original_negative_prompt: str | None = None,
    global_prompt_translated: bool = False,
    negative_prompt_translated: bool = False,
    global_matched_jp_terms: tuple[str, ...] = (),
    global_unmatched_jp_terms: tuple[str, ...] = (),
    global_negative_prompt_hints: tuple[str, ...] = (),
) -> RegionalConditioningPlan:
    assert _NP is not None
    width = req.image.width
    height = req.image.height
    region_mask = req.region_mask_weights
    neg_prompt = req.negative_prompt.strip() if resolved_negative is None else resolved_negative

    alpha = _NP.frombuffer(req.image.pixels, dtype=_NP.uint8).reshape(height, width, 4)[:, :, 3]
    active = alpha > 0
    if region_mask is not None:
        rm_active = _NP.frombuffer(region_mask, dtype=_NP.uint8).reshape(height, width) > 0
        active = active & rm_active
    else:
        rm_active = None

    has_expanded = expanded_masks is not None
    covered = _NP.zeros((height, width), dtype=_NP.uint8)
    orig_covered = _NP.zeros((height, width), dtype=_NP.uint8) if has_expanded else covered
    regions: list[MaterialRegionPlan] = []

    for mat in req.materials:
        raw_mat = _NP.frombuffer(mat.mask_weights, dtype=_NP.uint8).reshape(height, width)
        if has_expanded and mat.id in expanded_masks:
            _NP.maximum(orig_covered, _NP.where(active, raw_mat, _NP.uint8(0)), out=orig_covered)
            eff = _NP.frombuffer(expanded_masks[mat.id], dtype=_NP.uint8).reshape(height, width)
            if rm_active is not None:
                eff = _NP.where(rm_active, eff, _NP.uint8(0))
        else:
            eff = _NP.where(active, raw_mat, _NP.uint8(0))
            if has_expanded:
                _NP.maximum(orig_covered, eff, out=orig_covered)
        nz = eff > 0
        ys = _NP.flatnonzero(nz.any(axis=1))
        if ys.size > 0:
            y0 = int(ys[0])
            y1 = int(ys[-1]) + 1
            nz_crop = nz[y0:y1]
            xs = _NP.flatnonzero(nz_crop.any(axis=0))
            x0 = int(xs[0])
            x1 = int(xs[-1]) + 1
            count = int(_NP.count_nonzero(nz_crop[:, x0:x1]))
            _NP.maximum(covered, eff, out=covered)
            regions.append(
                _build_material_region_plan(
                    mat,
                    base_global=base_global,
                    prioritize_material_prompt=prioritize_material_prompt,
                    pixel_count=count,
                    bbox=(x0, y0, x1, y1),
                    mask_weights=eff.tobytes(),
                )
            )

    cov_ref = orig_covered if has_expanded else covered
    unassigned_mask = active & (cov_ref < 255)
    unassigned_count = int(_NP.count_nonzero(unassigned_mask))
    if unassigned_count > 0:
        unassigned_arr = _NP.where(unassigned_mask, _NP.uint8(255) - cov_ref, _NP.uint8(0))
        unassigned_bytes: bytes | None = unassigned_arr.tobytes()
    else:
        unassigned_bytes = None

    strategy = (
        "regional_multidiffusion"
        if (len(regions) >= 2 or (len(regions) == 1 and unassigned_count > 0))
        else "single_pass"
    )
    return RegionalConditioningPlan(
        mode=req.mode,
        global_prompt=base_global,
        negative_prompt=neg_prompt,
        regions=tuple(regions),
        unassigned_pixel_count=unassigned_count,
        unassigned_mask_weights=unassigned_bytes,
        has_region_mask=region_mask is not None,
        has_reference_image=(
            req.reference_image is not None
            or any(m.reference is not None for m in req.materials)
        ),
        strategy=strategy,
        original_global_prompt=original_global_prompt,
        original_negative_prompt=original_negative_prompt,
        global_prompt_translated=global_prompt_translated,
        negative_prompt_translated=negative_prompt_translated,
        global_matched_jp_terms=global_matched_jp_terms,
        global_unmatched_jp_terms=global_unmatched_jp_terms,
        global_negative_prompt_hints=global_negative_prompt_hints,
    )


def _build_regional_conditioning_plan_stdlib(
    req: GenerateRequest,
    base_global: str,
    *,
    expanded_masks: dict[str, bytes] | None = None,
    resolved_negative: str | None = None,
    prioritize_material_prompt: bool = False,
    original_global_prompt: str | None = None,
    original_negative_prompt: str | None = None,
    global_prompt_translated: bool = False,
    negative_prompt_translated: bool = False,
    global_matched_jp_terms: tuple[str, ...] = (),
    global_unmatched_jp_terms: tuple[str, ...] = (),
    global_negative_prompt_hints: tuple[str, ...] = (),
) -> RegionalConditioningPlan:
    width = req.image.width
    height = req.image.height
    total_pixels = width * height
    src_pixels = req.image.pixels
    region_mask = req.region_mask_weights
    neg_prompt = req.negative_prompt.strip() if resolved_negative is None else resolved_negative

    active_bytes = src_pixels[3::4].translate(_NONZERO_TO_FF)
    active_i = int.from_bytes(active_bytes, "little")
    rm_i: int | None = None
    if region_mask is not None:
        rm_bytes = bytes(region_mask) if not isinstance(region_mask, bytes) else region_mask
        rm_i = int.from_bytes(rm_bytes.translate(_NONZERO_TO_FF), "little")
        active_i &= rm_i

    if not req.materials:
        if active_i == 0:
            unassigned_count = 0
            unassigned_bytes: bytes | None = None
        else:
            unassigned_bytes = active_i.to_bytes(total_pixels, "little")
            unassigned_count = total_pixels - unassigned_bytes.count(0)
        return RegionalConditioningPlan(
            mode=req.mode,
            global_prompt=base_global,
            negative_prompt=neg_prompt,
            regions=(),
            unassigned_pixel_count=unassigned_count,
            unassigned_mask_weights=unassigned_bytes,
            has_region_mask=region_mask is not None,
            has_reference_image=req.reference_image is not None,
            strategy="single_pass",
            original_global_prompt=original_global_prompt,
            original_negative_prompt=original_negative_prompt,
            global_prompt_translated=global_prompt_translated,
            negative_prompt_translated=negative_prompt_translated,
            global_matched_jp_terms=global_matched_jp_terms,
            global_unmatched_jp_terms=global_unmatched_jp_terms,
            global_negative_prompt_hints=global_negative_prompt_hints,
        )

    has_expanded = expanded_masks is not None
    all_ones = int.from_bytes(b"\xff" * total_pixels, "little")
    zero_row = b"\x00" * width
    covered_i = 0
    covered_nz_i = 0
    orig_covered_i = 0
    orig_covered_nz_i = 0
    regions: list[MaterialRegionPlan] = []

    for mat in req.materials:
        raw_orig_i = int.from_bytes(mat.mask_weights, "little") & active_i
        if has_expanded and raw_orig_i != 0:
            raw_orig_b = raw_orig_i.to_bytes(total_pixels, "little")
            raw_orig_nz_i = int.from_bytes(raw_orig_b.translate(_NONZERO_TO_FF), "little")
            ov_o = orig_covered_nz_i & raw_orig_nz_i
            if ov_o == 0:
                orig_covered_i |= raw_orig_i
            else:
                prev_o = orig_covered_i.to_bytes(total_pixels, "little")
                non_ov_o = all_ones ^ ov_o
                buf_o = bytearray(
                    ((orig_covered_i & non_ov_o) | (raw_orig_i & non_ov_o)).to_bytes(total_pixels, "little")
                )
                ov_ob = ov_o.to_bytes(total_pixels, "little")
                pos = ov_ob.find(255, 0)
                while pos != -1:
                    av = prev_o[pos]
                    bv = raw_orig_b[pos]
                    buf_o[pos] = av if av >= bv else bv
                    pos = ov_ob.find(255, pos + 1)
                orig_covered_i = int.from_bytes(buf_o, "little")
            orig_covered_nz_i |= raw_orig_nz_i

        if has_expanded and mat.id in expanded_masks:
            eff_i = int.from_bytes(expanded_masks[mat.id], "little")
            if rm_i is not None:
                eff_i &= rm_i
        else:
            eff_i = raw_orig_i
        if eff_i == 0:
            continue
        eff_bytes = eff_i.to_bytes(total_pixels, "little")
        count = total_pixels - eff_bytes.count(0)
        eff_nz = eff_bytes.translate(_NONZERO_TO_FF)

        first_nz = eff_nz.find(255)
        last_nz = eff_nz.rfind(255)
        min_y = first_nz // width
        max_y = last_nz // width
        first_x = first_nz % width
        last_x = last_nz % width
        min_x = first_x if first_x <= last_x else last_x
        max_x = last_x if last_x >= first_x else first_x
        if min_y < max_y and (min_x > 0 or max_x < width - 1):
            row_off = min_y * width
            for _ in range(min_y, max_y + 1):
                row = eff_nz[row_off : row_off + width]
                row_off += width
                if row != zero_row:
                    if min_x > 0:
                        fx = row.find(255, 0, min_x)
                        if fx != -1:
                            min_x = fx
                    if max_x < width - 1:
                        lx = row.rfind(255, max_x + 1)
                        if lx != -1:
                            max_x = lx
                    if min_x == 0 and max_x == width - 1:
                        break

        eff_nz_i = int.from_bytes(eff_nz, "little")
        ov_i = covered_nz_i & eff_nz_i
        if ov_i == 0:
            covered_i |= eff_i
        else:
            prev_cov = covered_i.to_bytes(total_pixels, "little")
            non_ov_mask = all_ones ^ ov_i
            cov_buf = bytearray(((covered_i & non_ov_mask) | (eff_i & non_ov_mask)).to_bytes(total_pixels, "little"))
            ov_bytes = ov_i.to_bytes(total_pixels, "little")
            pos = ov_bytes.find(255, 0)
            while pos != -1:
                av = prev_cov[pos]
                bv = eff_bytes[pos]
                cov_buf[pos] = av if av >= bv else bv
                pos = ov_bytes.find(255, pos + 1)
            covered_i = int.from_bytes(cov_buf, "little")
        covered_nz_i |= eff_nz_i

        regions.append(
            _build_material_region_plan(
                mat,
                base_global=base_global,
                prioritize_material_prompt=prioritize_material_prompt,
                pixel_count=count,
                bbox=(min_x, min_y, max_x + 1, max_y + 1),
                mask_weights=eff_bytes,
            )
        )

    cov_ref_i = orig_covered_i if expanded_masks is not None else covered_i
    covered_bytes = cov_ref_i.to_bytes(total_pixels, "little")
    unassigned_i = int.from_bytes(covered_bytes.translate(_INV_255_LUT), "little") & active_i
    if unassigned_i == 0:
        unassigned_count = 0
        unassigned_bytes = None
    else:
        unassigned_bytes = unassigned_i.to_bytes(total_pixels, "little")
        unassigned_count = total_pixels - unassigned_bytes.count(0)

    strategy = (
        "regional_multidiffusion"
        if (len(regions) >= 2 or (len(regions) == 1 and unassigned_count > 0))
        else "single_pass"
    )
    return RegionalConditioningPlan(
        mode=req.mode,
        global_prompt=base_global,
        negative_prompt=neg_prompt,
        regions=tuple(regions),
        unassigned_pixel_count=unassigned_count,
        unassigned_mask_weights=unassigned_bytes,
        has_region_mask=region_mask is not None,
        has_reference_image=(
            req.reference_image is not None
            or any(m.reference is not None for m in req.materials)
        ),
        strategy=strategy,
        original_global_prompt=original_global_prompt,
        original_negative_prompt=original_negative_prompt,
        global_prompt_translated=global_prompt_translated,
        negative_prompt_translated=negative_prompt_translated,
        global_matched_jp_terms=global_matched_jp_terms,
        global_unmatched_jp_terms=global_unmatched_jp_terms,
        global_negative_prompt_hints=global_negative_prompt_hints,
    )


def build_regional_conditioning_plan(
    req: GenerateRequest,
    *,
    silhouette_mode: str = "preserve",
    refinement_margin_px: int | None = None,
    global_prompt_override: str | None = None,
    negative_prompt_override: str | None = None,
    prioritize_material_prompt: bool | None = None,
) -> RegionalConditioningPlan:
    """Build per-material regional conditioning plan over active opaque/in-lasso pixels.

    Translates Japanese global/material/negative prompts into clean English SDXL
    visual descriptors via `prompt_i18n`, routes Japanese negation clauses into
    negative prompt guidance, and preserves pure-English prompts losslessly.

    When `silhouette_mode="refine"` and materials are present, dilates material masks
    into the silhouette refinement halo using Voronoi propagation so newly reshaped
    edges inherit the nearest material prompt while preserving original interiors.
    """
    raw_req_global = req.global_prompt.strip()
    t_req_global = translate_prompt_to_english(raw_req_global) if raw_req_global else None

    if global_prompt_override is not None and global_prompt_override.strip():
        raw_override = global_prompt_override.strip()
        t_override = translate_prompt_to_english(raw_override)
        base_global = t_override.english or DEFAULT_FALLBACK_STYLE_PROMPT
        global_prompt_translated = bool(
            (t_req_global is not None and t_req_global.translated) or t_override.translated
        )
        original_global_prompt = (
            raw_req_global
            if (global_prompt_translated and raw_req_global)
            else (raw_override if t_override.translated else None)
        )
        global_matched_jp = tuple(
            dict.fromkeys(
                [
                    *(t_req_global.matched_terms if t_req_global is not None else ()),
                    *t_override.matched_terms,
                ]
            )
        )
        global_unmatched_jp = tuple(
            dict.fromkeys(
                [
                    *(t_req_global.unmatched_japanese if t_req_global is not None else ()),
                    *t_override.unmatched_japanese,
                ]
            )
        )
        global_neg_hints = tuple(
            dict.fromkeys(
                [
                    *(t_req_global.negative_hints if t_req_global is not None else ()),
                    *t_override.negative_hints,
                ]
            )
        )
        auto_prioritize = (
            not bool(raw_req_global)
            and not t_override.translated
            and raw_override.startswith(DEFAULT_FALLBACK_STYLE_PROMPT)
        )
    else:
        base_global = (
            t_req_global.english
            if (t_req_global is not None and t_req_global.english)
            else DEFAULT_FALLBACK_STYLE_PROMPT
        )
        global_prompt_translated = bool(t_req_global is not None and t_req_global.translated)
        original_global_prompt = raw_req_global if global_prompt_translated else None
        global_matched_jp = t_req_global.matched_terms if t_req_global is not None else ()
        global_unmatched_jp = t_req_global.unmatched_japanese if t_req_global is not None else ()
        global_neg_hints = t_req_global.negative_hints if t_req_global is not None else ()
        auto_prioritize = not bool(raw_req_global)

    use_prioritize = auto_prioritize if prioritize_material_prompt is None else bool(prioritize_material_prompt)

    raw_req_neg = req.negative_prompt.strip()
    t_req_neg = translate_prompt_to_english(raw_req_neg) if raw_req_neg else None
    if negative_prompt_override is not None:
        raw_neg_ov = negative_prompt_override.strip()
        t_neg_ov = translate_prompt_to_english(raw_neg_ov) if raw_neg_ov else None
        base_neg = t_neg_ov.english if t_neg_ov is not None else ""
        neg_translated = bool(
            (t_req_neg is not None and t_req_neg.translated)
            or (t_neg_ov is not None and t_neg_ov.translated)
        )
        original_neg = (
            raw_req_neg
            if (neg_translated and raw_req_neg)
            else (raw_neg_ov if (t_neg_ov is not None and t_neg_ov.translated) else None)
        )
    else:
        base_neg = t_req_neg.english if t_req_neg is not None else ""
        neg_translated = bool(t_req_neg is not None and t_req_neg.translated)
        original_neg = raw_req_neg if neg_translated else None

    resolved_negative = merge_negative_prompts(base_neg, global_neg_hints)

    expanded_masks: dict[str, bytes] | None = None
    if silhouette_mode == "refine" and req.materials:
        from server.inference.silhouette import (
            compute_refinement_margin_px,
            expand_material_masks_for_refinement,
        )

        margin = (
            compute_refinement_margin_px(req.image, req.region_mask_weights)
            if refinement_margin_px is None
            else int(refinement_margin_px)
        )
        if margin > 0:
            expanded_masks = expand_material_masks_for_refinement(
                req,
                req.image.width,
                req.image.height,
                margin,
            )

    builder_kwargs: dict[str, Any] = {
        "expanded_masks": expanded_masks,
        "resolved_negative": resolved_negative,
        "prioritize_material_prompt": use_prioritize,
        "original_global_prompt": original_global_prompt,
        "original_negative_prompt": original_neg,
        "global_prompt_translated": global_prompt_translated,
        "negative_prompt_translated": neg_translated,
        "global_matched_jp_terms": global_matched_jp,
        "global_unmatched_jp_terms": global_unmatched_jp,
        "global_negative_prompt_hints": global_neg_hints,
    }
    if _NP is not None:
        return _build_regional_conditioning_plan_numpy(req, base_global, **builder_kwargs)
    return _build_regional_conditioning_plan_stdlib(req, base_global, **builder_kwargs)


def _feather_mask_weights_numpy(
    weights: bytes,
    width: int,
    height: int,
    radius: int,
) -> bytes:
    assert _NP is not None
    arr = _NP.frombuffer(weights, dtype=_NP.uint8).reshape(height, width)

    r = _NP.int32(min(radius, max(width, height)))
    w32 = _NP.int32(width)
    h32 = _NP.int32(height)

    # Horizontal separable box blur via int32 prefix sums (O(W*H), independent of radius)
    csum_h = _NP.empty((height, width + 1), dtype=_NP.int32)
    csum_h[:, 0] = 0
    _NP.cumsum(arr, axis=1, dtype=_NP.int32, out=csum_h[:, 1:])

    xs = _NP.arange(width, dtype=_NP.int32)
    x0 = _NP.maximum(_NP.int32(0), xs - r)
    x1_excl = _NP.minimum(w32, xs + r + _NP.int32(1))
    h_span = x1_excl - x0
    horiz = ((csum_h[:, x1_excl] - csum_h[:, x0]) // h_span).astype(_NP.uint8)

    # Vertical separable box blur via int32 prefix sums
    csum_v = _NP.empty((height + 1, width), dtype=_NP.int32)
    csum_v[0, :] = 0
    _NP.cumsum(horiz, axis=0, dtype=_NP.int32, out=csum_v[1:, :])

    ys = _NP.arange(height, dtype=_NP.int32)
    y0 = _NP.maximum(_NP.int32(0), ys - r)
    y1_excl = _NP.minimum(h32, ys + r + _NP.int32(1))
    v_span = (y1_excl - y0)[:, None]
    out = ((csum_v[y1_excl, :] - csum_v[y0, :]) // v_span).astype(_NP.uint8)
    return out.tobytes()


def _feather_mask_weights_stdlib(
    weights: bytes,
    width: int,
    height: int,
    radius: int,
) -> bytes:
    w_bytes = bytes(weights) if not isinstance(weights, bytes) else weights
    total = width * height
    if total == 0:
        return w_bytes
    first = w_bytes[0]
    if w_bytes == bytes((first,)) * total:
        return w_bytes

    zero_row = b"\x00" * width
    full_row = b"\xff" * width
    win = 2 * radius + 1

    # Horizontal pass using C-level itertools.accumulate + map(sub/floordiv)
    horiz_rows: list[bytes] = []
    prev_in_row: bytes | None = None
    prev_h_row = b""
    if width > 2 * radius:
        left_spans = tuple(range(radius + 1, win))
        right_x0 = tuple(range(width - 2 * radius, width - radius))
        right_spans = tuple(width - x0 for x0 in right_x0)
        row_off = 0
        for _ in range(height):
            row = w_bytes[row_off : row_off + width]
            row_off += width
            if row == prev_in_row:
                horiz_rows.append(prev_h_row)
                continue
            prev_in_row = row
            if row == zero_row or row == full_row:
                prev_h_row = row
                horiz_rows.append(row)
                continue
            acc = list(accumulate(row, initial=0))
            left = bytes(acc[s] // s for s in left_spans)
            mid = bytes(map(floordiv, map(sub, acc[win:], acc[:-win]), repeat(win)))
            acc_end = acc[width]
            right = bytes((acc_end - acc[x0]) // s for x0, s in zip(right_x0, right_spans))
            prev_h_row = left + mid + right
            horiz_rows.append(prev_h_row)
    else:
        x0s = tuple(0 if x < radius else x - radius for x in range(width))
        x1s = tuple(width if x + radius + 1 > width else x + radius + 1 for x in range(width))
        spans = tuple(x1 - x0 for x0, x1 in zip(x0s, x1s))
        row_off = 0
        for _ in range(height):
            row = w_bytes[row_off : row_off + width]
            row_off += width
            if row == prev_in_row:
                horiz_rows.append(prev_h_row)
                continue
            prev_in_row = row
            if row == zero_row or row == full_row:
                prev_h_row = row
                horiz_rows.append(row)
                continue
            acc = list(accumulate(row, initial=0))
            prev_h_row = bytes((acc[x1] - acc[x0]) // s for x0, x1, s in zip(x0s, x1s, spans))
            horiz_rows.append(prev_h_row)

    # Vertical sliding-window pass using C-level map(add/sub/floordiv) across rows
    cur_y0 = 0
    cur_y1 = height - 1 if radius >= height else radius
    col_sums = list(horiz_rows[0])
    for yi in range(1, cur_y1 + 1):
        r_add = horiz_rows[yi]
        if r_add != zero_row:
            col_sums = list(map(add, col_sums, r_add))

    out_rows: list[bytes] = []
    prev_out_row: bytes | None = None
    prev_span = -1
    for y in range(height):
        target_y0 = 0 if y < radius else y - radius
        target_y1 = height - 1 if y + radius >= height else y + radius
        changed = False
        if cur_y1 + 1 == target_y1 and cur_y0 + 1 == target_y0:
            # Fast interior 1-row slide: if entering row == leaving row, sums are identical
            r_add = horiz_rows[target_y1]
            r_sub = horiz_rows[cur_y0]
            cur_y1 = target_y1
            cur_y0 = target_y0
            if r_add != r_sub:
                if r_add != zero_row:
                    col_sums = list(map(add, col_sums, r_add))
                if r_sub != zero_row:
                    col_sums = list(map(sub, col_sums, r_sub))
                changed = True
        else:
            while cur_y1 < target_y1:
                cur_y1 += 1
                r_add = horiz_rows[cur_y1]
                if r_add != zero_row:
                    col_sums = list(map(add, col_sums, r_add))
                    changed = True
            while cur_y0 < target_y0:
                r_sub = horiz_rows[cur_y0]
                if r_sub != zero_row:
                    col_sums = list(map(sub, col_sums, r_sub))
                    changed = True
                cur_y0 += 1
        span = cur_y1 - cur_y0 + 1
        if not changed and span == prev_span and prev_out_row is not None:
            out_rows.append(prev_out_row)
        else:
            prev_out_row = bytes(map(floordiv, col_sums, repeat(span)))
            prev_span = span
            out_rows.append(prev_out_row)

    return b"".join(out_rows)


def feather_mask_weights(
    weights: bytes,
    width: int,
    height: int,
    radius: int,
) -> bytes:
    """Apply a fast separable box-blur feather of `radius` pixels (0 = exact binary mask)."""
    if radius <= 0:
        return weights
    if _NP is not None:
        return _feather_mask_weights_numpy(weights, width, height, radius)
    return _feather_mask_weights_stdlib(weights, width, height, radius)


def _composite_regional_rgb_numpy(
    width: int,
    height: int,
    feathered: list[tuple[bytes, bytes]],
    fallback_rgb: bytes,
) -> bytes:
    assert _NP is not None
    total_pixels = width * height
    w_sum = _NP.zeros(total_pixels, dtype=_NP.int32)
    rgb_acc = _NP.zeros((total_pixels, 3), dtype=_NP.int32)

    for fmask, rgb in feathered:
        w = _NP.frombuffer(fmask, dtype=_NP.uint8).astype(_NP.int32)
        w_sum += w
        rgb_arr = _NP.frombuffer(rgb, dtype=_NP.uint8).reshape(total_pixels, 3).astype(_NP.int32)
        rgb_acc += rgb_arr * w[:, None]

    fb_arr = _NP.frombuffer(fallback_rgb, dtype=_NP.uint8).reshape(total_pixels, 3)
    nonzero = w_sum > 0
    safe_w = _NP.where(nonzero, w_sum, _NP.int32(1))
    half = safe_w >> _NP.int32(1)
    blended = ((rgb_acc + half[:, None]) // safe_w[:, None]).astype(_NP.uint8)
    out = _NP.where(nonzero[:, None], blended, fb_arr)
    return out.tobytes()


def _composite_regional_rgb_stdlib(
    width: int,
    height: int,
    feathered: list[tuple[bytes, bytes]],
    fallback_rgb: bytes,
) -> bytes:
    total_pixels = width * height
    all_ones = int.from_bytes(b"\xff" * total_pixels, "little")

    nz_ints: list[int] = []
    seen_i = 0
    overlap_i = 0
    for fmask, _ in feathered:
        fm_bytes = bytes(fmask) if not isinstance(fmask, bytes) else fmask
        nz_i = int.from_bytes(fm_bytes.translate(_NONZERO_TO_FF), "little")
        overlap_i |= seen_i & nz_i
        seen_i |= nz_i
        nz_ints.append(nz_i)

    unseen_i = all_ones ^ seen_i
    unique_mask_i = all_ones ^ overlap_i

    out_chs: list[bytearray] = []
    for c in range(3):
        ch_i = int.from_bytes(fallback_rgb[c::3], "little") & unseen_i
        for nz_i, (_, rgb) in zip(nz_ints, feathered):
            solo_i = nz_i & unique_mask_i
            if solo_i:
                ch_i |= int.from_bytes(rgb[c::3], "little") & solo_i
        out_chs.append(bytearray(ch_i.to_bytes(total_pixels, "little")))

    if overlap_i != 0:
        overlap_bytes = overlap_i.to_bytes(total_pixels, "little")
        overlap_count = overlap_bytes.count(255)
        out_r, out_g, out_b = out_chs
        if overlap_count <= total_pixels // 4:
            pos = overlap_bytes.find(255, 0)
            while pos != -1:
                rgb_off = pos * 3
                w_sum = 0
                r_acc = 0
                g_acc = 0
                b_acc = 0
                for fmask, rgb in feathered:
                    w = fmask[pos]
                    if w > 0:
                        w_sum += w
                        r_acc += rgb[rgb_off] * w
                        g_acc += rgb[rgb_off + 1] * w
                        b_acc += rgb[rgb_off + 2] * w
                half = w_sum >> 1
                out_r[pos] = (r_acc + half) // w_sum
                out_g[pos] = (g_acc + half) // w_sum
                out_b[pos] = (b_acc + half) // w_sum
                pos = overlap_bytes.find(255, pos + 1)
        else:
            for pos in range(total_pixels):
                if overlap_bytes[pos]:
                    rgb_off = pos * 3
                    w_sum = 0
                    r_acc = 0
                    g_acc = 0
                    b_acc = 0
                    for fmask, rgb in feathered:
                        w = fmask[pos]
                        if w > 0:
                            w_sum += w
                            r_acc += rgb[rgb_off] * w
                            g_acc += rgb[rgb_off + 1] * w
                            b_acc += rgb[rgb_off + 2] * w
                    half = w_sum >> 1
                    out_r[pos] = (r_acc + half) // w_sum
                    out_g[pos] = (g_acc + half) // w_sum
                    out_b[pos] = (b_acc + half) // w_sum

    out = bytearray(total_pixels * 3)
    out[0::3] = out_chs[0]
    out[1::3] = out_chs[1]
    out[2::3] = out_chs[2]
    return bytes(out)


def composite_regional_rgb(
    width: int,
    height: int,
    regional_passes: list[tuple[bytes, bytes]],
    *,
    fallback_rgb: bytes,
    feather_radius: int = 1,
) -> bytes:
    """Blend `(mask_weights, rgb_bytes)` regional passes using normalized feathered weights.

    Pixels where all regional weights sum to 0 fall back cleanly to `fallback_rgb`.
    """
    if not regional_passes:
        return fallback_rgb
    if len(regional_passes) == 1:
        return regional_passes[0][1]

    feathered = [
        (feather_mask_weights(mask, width, height, feather_radius), rgb)
        for mask, rgb in regional_passes
    ]
    if _NP is not None:
        return _composite_regional_rgb_numpy(width, height, feathered, fallback_rgb)
    return _composite_regional_rgb_stdlib(width, height, feathered, fallback_rgb)


def _pixel_l1_rgb(img_a: RgbaImage, img_b: RgbaImage, px: int) -> int:
    off = px * 4
    pa = img_a.pixels
    pb = img_b.pixels
    return abs(pa[off] - pb[off]) + abs(pa[off + 1] - pb[off + 1]) + abs(pa[off + 2] - pb[off + 2])


def analyze_material_swap(
    base_payload: dict[str, Any],
    run_generate: Callable[[dict[str, Any]], RgbaImage],
    *,
    capabilities: dict[str, Any] | None = None,
    same_color: bool = False,
) -> dict[str, Any]:
    """Compare normal vs swapped wood/metal prompts and quantify interior delta vs seam bleed.

    Returns machine-readable metrics proving:
    - Swapping material prompts changes output inside both masked regions.
    - Transparent background pixels (`A == 0`) remain `(0, 0, 0, 0)`.
    - Straight alpha is preserved on every pixel (including semi-transparent boundaries).
    - Pixels outside `region_mask_png_base64` (when present) have 0 changed pixels.
    - Seam/boundary coordinates where adjacent material masks touch are explicitly identified.
    """
    caps = capabilities or default_mock_capabilities(server_kind="gpu", mock_fault_injection=False)
    normal_payload = copy.deepcopy(base_payload)
    if same_color and len(normal_payload.get("materials", [])) >= 2:
        shared_color = normal_payload["materials"][0]["color"]
        for m in normal_payload["materials"]:
            m["color"] = shared_color
            m["palette_colors"] = [shared_color]

    swapped_payload = copy.deepcopy(normal_payload)
    mats = swapped_payload.get("materials", [])
    if len(mats) < 2:
        raise ValueError("analyze_material_swap requires at least 2 materials")

    # Swap prompts (and colors unless same_color=True) while keeping masks fixed at their spatial regions
    mats[0]["prompt"], mats[1]["prompt"] = mats[1]["prompt"], mats[0]["prompt"]
    mats[0]["name"], mats[1]["name"] = mats[1]["name"], mats[0]["name"]
    if not same_color:
        mats[0]["color"], mats[1]["color"] = mats[1]["color"], mats[0]["color"]
        mats[0]["palette_colors"], mats[1]["palette_colors"] = (
            mats[1].get("palette_colors", [mats[1]["color"]]),
            mats[0].get("palette_colors", [mats[0]["color"]]),
        )

    normal_payload["request_id"] = f"{base_payload.get('request_id', 'swap')}-normal"
    swapped_payload["request_id"] = f"{base_payload.get('request_id', 'swap')}-swapped"

    parsed = parse_generate_request(normal_payload, caps)
    in_img = parsed.image
    width, height = in_img.width, in_img.height
    m0_w = parsed.materials[0].mask_weights
    m1_w = parsed.materials[1].mask_weights
    region_w = parsed.region_mask_weights

    out_normal = run_generate(normal_payload)
    out_swapped = run_generate(swapped_payload)

    # Identify seam pixels: pixels in m0 adjacent (4-neighborhood) to m1, or vice versa
    seam_coords: list[tuple[int, int]] = []
    seam_set: set[int] = set()
    for y in range(height):
        for x in range(width):
            px = y * width + x
            in_m0 = m0_w[px] > 0
            in_m1 = m1_w[px] > 0
            if not (in_m0 or in_m1):
                continue
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < width and 0 <= ny < height:
                    npx = ny * width + nx
                    if (in_m0 and m1_w[npx] > 0) or (in_m1 and m0_w[npx] > 0):
                        seam_coords.append((x, y))
                        seam_set.add(px)
                        break

    m0_interior_diffs: list[int] = []
    m1_interior_diffs: list[int] = []
    seam_diffs: list[int] = []
    outside_region_changed = 0
    transparent_bg_changed = 0
    alpha_mismatches = 0

    for px in range(width * height):
        off = px * 4
        in_px = in_img.pixels[off : off + 4]
        n_px = out_normal.pixels[off : off + 4]
        s_px = out_swapped.pixels[off : off + 4]

        if n_px[3] != in_px[3] or s_px[3] != in_px[3]:
            alpha_mismatches += 1
        if in_px[3] == 0:
            if n_px != b"\x00\x00\x00\x00" or s_px != b"\x00\x00\x00\x00":
                transparent_bg_changed += 1
            continue
        if region_w is not None and region_w[px] == 0:
            if n_px != in_px or s_px != in_px:
                outside_region_changed += 1
            continue

        diff = _pixel_l1_rgb(out_normal, out_swapped, px)
        if px in seam_set:
            seam_diffs.append(diff)
        elif m0_w[px] > 0:
            m0_interior_diffs.append(diff)
        elif m1_w[px] > 0:
            m1_interior_diffs.append(diff)

    def _mean(vals: list[int]) -> float:
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    seam_xs = sorted({x for x, _ in seam_coords})
    seam_ys = sorted({y for _, y in seam_coords})
    return {
        "dimensions": {"width": width, "height": height},
        "same_color": same_color,
        "has_region_mask": region_w is not None,
        "material_0_id": parsed.materials[0].id,
        "material_1_id": parsed.materials[1].id,
        "material_0_interior_pixels": len(m0_interior_diffs),
        "material_1_interior_pixels": len(m1_interior_diffs),
        "material_0_interior_mean_l1_rgb_diff": _mean(m0_interior_diffs),
        "material_1_interior_mean_l1_rgb_diff": _mean(m1_interior_diffs),
        "seam_pixel_count": len(seam_coords),
        "seam_mean_l1_rgb_diff": _mean(seam_diffs),
        "seam_x_columns": seam_xs,
        "seam_y_range": [seam_ys[0], seam_ys[-1]] if seam_ys else [],
        "outside_region_changed_pixels": outside_region_changed,
        "transparent_bg_changed_pixels": transparent_bg_changed,
        "alpha_mismatched_pixels": alpha_mismatches,
    }


def _main() -> int:
    import threading
    from server.inference.base import InferenceEngineConfig
    from server.inference.stub_engine import StubInferenceEngine

    fixtures_dir = Path(__file__).resolve().parent.parent.parent / "fixtures" / "api"
    payload = json.loads((fixtures_dir / "request_whole_no_ref.json").read_text(encoding="utf-8"))
    engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
    engine.load()
    caps = default_mock_capabilities(server_kind="gpu", mock_fault_injection=False)

    def _run(req_dict: dict[str, Any]) -> RgbaImage:
        req = parse_generate_request(req_dict, caps)
        return engine.generate(req, cancel_event=threading.Event()).image

    report = {
        "wood_metal_swap_distinct_colors": analyze_material_swap(payload, _run, capabilities=caps, same_color=False),
        "wood_metal_swap_same_color_prompts_only": analyze_material_swap(payload, _run, capabilities=caps, same_color=True),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
