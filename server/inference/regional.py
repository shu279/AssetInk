"""Multi-material regional conditioning, soft boundary compositing, and swap diagnostics.

Implements Issue #11 regional material conditioning:
- Strictly separates `materials[]` semantic masks from `region_mask_png_base64` (lasso).
- Combines shared `global_prompt` with each active material's description so adjacent
  regions (e.g., wood handle + metal ornament) receive distinct texture prompts under
  one consistent overall illustration style.
- Composites per-region RGB passes with configurable seam feathering (`0..4` px) while
  guaranteeing zero bleed into transparent pixels (`A == 0`) or outside `region_mask`.
- Provides `analyze_material_swap()` (and CLI `python3 -m server.inference.regional`) to
  measure interior region delta, outside-region drift (`0`), alpha preservation (`0`),
  and exact boundary/seam pixels where cross-material blending occurs.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from server.png_codec import RgbaImage
from server.protocol import GenerateRequest, MaterialSpec, default_mock_capabilities, parse_generate_request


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

    @property
    def active_material_ids(self) -> tuple[str, ...]:
        return tuple(r.material_id for r in self.regions)

    @property
    def single_pass_prompt(self) -> str:
        if len(self.regions) == 1 and self.unassigned_pixel_count == 0:
            return self.regions[0].combined_prompt
        return self.global_prompt


def compose_material_prompt(global_prompt: str, mat: MaterialSpec) -> str:
    """Combine shared global style prompt with material-specific prompt without losing style."""
    g = global_prompt.strip()
    m = mat.prompt.strip() or mat.name.strip()
    parts: list[str] = []
    if g:
        parts.append(g)
    if m:
        parts.append(m)
    if not parts:
        return "clean stylized game asset illustration"
    return ", ".join(parts)


def build_regional_conditioning_plan(req: GenerateRequest) -> RegionalConditioningPlan:
    """Build per-material regional conditioning plan over active opaque/in-lasso pixels."""
    width = req.image.width
    height = req.image.height
    total_pixels = width * height
    src_pixels = req.image.pixels
    region_mask = req.region_mask_weights

    base_global = req.global_prompt.strip()
    if not base_global:
        base_global = "clean stylized game asset illustration"

    # Active mask: opaque/translucent pixels inside lasso region (if lasso is specified)
    active = bytearray(total_pixels)
    for px in range(total_pixels):
        if src_pixels[px * 4 + 3] > 0:
            if region_mask is None or region_mask[px] > 0:
                active[px] = 1

    # Track per-pixel coverage across materials so unassigned active pixels get base global prompt
    covered = bytearray(total_pixels)
    regions: list[MaterialRegionPlan] = []

    for mat in req.materials:
        mat_w = mat.mask_weights
        eff = bytearray(total_pixels)
        count = 0
        min_x = width
        min_y = height
        max_x = -1
        max_y = -1
        for px in range(total_pixels):
            if active[px]:
                w = mat_w[px]
                if w > 0:
                    eff[px] = w
                    covered[px] = max(covered[px], w)
                    count += 1
                    x = px % width
                    y = px // width
                    if x < min_x:
                        min_x = x
                    if x > max_x:
                        max_x = x
                    if y < min_y:
                        min_y = y
                    if y > max_y:
                        max_y = y

        if count > 0:
            regions.append(
                MaterialRegionPlan(
                    material_id=mat.id,
                    material_name=mat.name,
                    material_prompt=mat.prompt,
                    combined_prompt=compose_material_prompt(base_global, mat),
                    color=mat.color,
                    palette_colors=mat.palette_colors,
                    opacity=mat.opacity,
                    pixel_count=count,
                    bbox=(min_x, min_y, max_x + 1, max_y + 1),
                    mask_weights=bytes(eff),
                )
            )

    unassigned_weights = bytearray(total_pixels)
    unassigned_count = 0
    for px in range(total_pixels):
        if active[px] and covered[px] < 255:
            rem = 255 - covered[px]
            unassigned_weights[px] = rem
            unassigned_count += 1

    pass_count = len(regions) + (1 if (unassigned_count > 0 or not regions) else 0)
    strategy = "regional_multidiffusion" if (len(regions) >= 2 or (len(regions) == 1 and unassigned_count > 0)) else "single_pass"

    return RegionalConditioningPlan(
        mode=req.mode,
        global_prompt=base_global,
        negative_prompt=req.negative_prompt.strip(),
        regions=tuple(regions),
        unassigned_pixel_count=unassigned_count,
        unassigned_mask_weights=bytes(unassigned_weights) if unassigned_count > 0 else None,
        has_region_mask=region_mask is not None,
        has_reference_image=req.reference_image is not None,
        strategy=strategy,
    )


def feather_mask_weights(
    weights: bytes,
    width: int,
    height: int,
    radius: int,
) -> bytes:
    """Apply a fast separable box-blur feather of `radius` pixels (0 = exact binary mask)."""
    if radius <= 0:
        return weights
    # Horizontal pass
    horiz = bytearray(width * height)
    for y in range(height):
        row_off = y * width
        for x in range(width):
            x0 = 0 if x - radius < 0 else x - radius
            x1 = width - 1 if x + radius >= width else x + radius
            acc = 0
            for xi in range(x0, x1 + 1):
                acc += weights[row_off + xi]
            horiz[row_off + x] = acc // (x1 - x0 + 1)

    # Vertical pass
    out = bytearray(width * height)
    for y in range(height):
        y0 = 0 if y - radius < 0 else y - radius
        y1 = height - 1 if y + radius >= height else y + radius
        span = y1 - y0 + 1
        row_off = y * width
        for x in range(width):
            acc = 0
            for yi in range(y0, y1 + 1):
                acc += horiz[yi * width + x]
            out[row_off + x] = acc // span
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
    total_pixels = width * height
    out = bytearray(total_pixels * 3)

    for px in range(total_pixels):
        rgb_off = px * 3
        w_sum = 0
        r_acc = 0
        g_acc = 0
        b_acc = 0
        for fmask, rgb in feathered:
            w = fmask[px]
            if w > 0:
                w_sum += w
                r_acc += rgb[rgb_off] * w
                g_acc += rgb[rgb_off + 1] * w
                b_acc += rgb[rgb_off + 2] * w
        if w_sum == 0:
            out[rgb_off] = fallback_rgb[rgb_off]
            out[rgb_off + 1] = fallback_rgb[rgb_off + 1]
            out[rgb_off + 2] = fallback_rgb[rgb_off + 2]
        else:
            half = w_sum // 2
            out[rgb_off] = (r_acc + half) // w_sum
            out[rgb_off + 1] = (g_acc + half) // w_sum
            out[rgb_off + 2] = (b_acc + half) // w_sum

    return bytes(out)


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
