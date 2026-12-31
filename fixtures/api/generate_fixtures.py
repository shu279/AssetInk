"""Deterministic generator for the shared AssetInk API fixtures (`fixtures/api/`).

Run from repository root:
    python3 fixtures/api/generate_fixtures.py

Generates the 64x64 transparent wood-handle + metal-ornament RGBA sample agreed
between @canvas (#3/#5/#6) and @api (#4/#9/#11), along with canonical binary
material masks, a lasso region mask, an optional style reference image, three
request JSON payloads, and a checksum manifest.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server.png_codec import RgbaImage, mask_weights_to_rgba_image  # noqa: E402
from server.protocol import default_mock_capabilities, parse_generate_request  # noqa: E402

FIXTURES_DIR = Path(__file__).resolve().parent
WIDTH = 64
HEIGHT = 64


def build_wood_metal_sketch() -> RgbaImage:
    """Build 64x64 RGBA sketch: transparent bg, left wood handle, right metal ornament."""
    buf = bytearray(WIDTH * HEIGHT * 4)
    for y in range(16, 48):
        # Left region: wooden handle (x=8..31)
        for x in range(8, 32):
            idx = (y * WIDTH + x) * 4
            if x == 8:
                # Straight semi-transparent edge pixel (A=128)
                buf[idx : idx + 4] = bytes((139, 90, 43, 128))
            elif y % 5 == 0:
                buf[idx : idx + 4] = bytes((92, 58, 30, 255))  # #5C3A1E grain line
            elif (x + y) % 7 == 0:
                buf[idx : idx + 4] = bytes((193, 154, 107, 255))  # #C19A6B highlight
            else:
                buf[idx : idx + 4] = bytes((139, 90, 43, 255))  # #8B5A2B base wood

        # Right region: metal ornament (x=32..55)
        for x in range(32, 56):
            idx = (y * WIDTH + x) * 4
            if x == 55:
                # Straight semi-transparent edge pixel (A=160)
                buf[idx : idx + 4] = bytes((176, 184, 193, 160))
            elif y in (22, 23, 24) and 36 <= x <= 51:
                buf[idx : idx + 4] = bytes((230, 236, 242, 255))  # #E6ECF2 specular band
            elif y >= 42 or x == 32:
                buf[idx : idx + 4] = bytes((109, 118, 130, 255))  # #6D7682 shadow
            else:
                buf[idx : idx + 4] = bytes((176, 184, 193, 255))  # #B0B8C1 base metal

    return RgbaImage(width=WIDTH, height=HEIGHT, pixels=bytes(buf))


def build_rect_mask(x0: int, x1_exclusive: int, y0: int, y1_exclusive: int) -> RgbaImage:
    weights = bytearray(WIDTH * HEIGHT)
    for y in range(y0, y1_exclusive):
        for x in range(x0, x1_exclusive):
            weights[y * WIDTH + x] = 255
    return mask_weights_to_rgba_image(WIDTH, HEIGHT, bytes(weights))


def build_reference_style_image() -> RgbaImage:
    """Build a synthetic 64x64 pop-dark color-block style reference image."""
    buf = bytearray(WIDTH * HEIGHT * 4)
    for y in range(HEIGHT):
        for x in range(WIDTH):
            idx = (y * WIDTH + x) * 4
            if (x // 16 + y // 16) % 2 == 0:
                buf[idx : idx + 4] = bytes((38, 70, 83, 255))  # Deep teal
            elif y < HEIGHT // 2:
                buf[idx : idx + 4] = bytes((42, 157, 143, 255))  # Pop turquoise
            else:
                buf[idx : idx + 4] = bytes((231, 111, 81, 255))  # Warm coral accent
    return RgbaImage(width=WIDTH, height=HEIGHT, pixels=bytes(buf))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate_all() -> dict[str, object]:
    sketch = build_wood_metal_sketch()
    wood_mask = build_rect_mask(8, 32, 16, 48)
    metal_mask = build_rect_mask(32, 56, 16, 48)
    lasso_mask = build_rect_mask(32, 56, 16, 48)
    ref_style = build_reference_style_image()

    png_files = {
        "wood_metal_sketch.png": sketch.to_png_bytes(),
        "mat_wood_mask.png": wood_mask.to_png_bytes(),
        "mat_metal_mask.png": metal_mask.to_png_bytes(),
        "region_metal_lasso_mask.png": lasso_mask.to_png_bytes(),
        "reference_style.png": ref_style.to_png_bytes(),
    }
    for name, raw in png_files.items():
        (FIXTURES_DIR / name).write_bytes(raw)

    materials_json = [
        {
            "id": "mat_wood",
            "name": "木の柄",
            "prompt": "warm carved cedar wood handle, matte grain, crisp edges",
            "color": "#8B5A2B",
            "palette_colors": ["#8B5A2B", "#C19A6B", "#5C3A1E"],
            "opacity": 1.0,
            "mask_png_base64": wood_mask.to_base64(),
        },
        {
            "id": "mat_metal",
            "name": "金属の飾り",
            "prompt": "brushed silver metal ornament, clean cel-shaded specular highlights",
            "color": "#B0B8C1",
            "palette_colors": ["#B0B8C1", "#6D7682", "#E6ECF2"],
            "opacity": 1.0,
            "mask_png_base64": metal_mask.to_base64(),
        },
    ]

    request_full_with_ref = {
        "request_id": "req-fixture-full-001",
        "layer_id": "layer_01",
        "edit_revision": 1,
        "mode": "finish",
        "image_png_base64": sketch.to_base64(),
        "global_prompt": "pop dark illustration, clean vector shading, game prop asset",
        "negative_prompt": "photorealistic, blurry, watermark, text, lowres",
        "materials": materials_json,
        "region_mask_png_base64": lasso_mask.to_base64(),
        "reference_image": {
            "image_png_base64": ref_style.to_base64(),
            "mode": "style",
            "weight": 0.6,
        },
        "settings": {
            "steps": 24,
            "strength": 0.65,
            "guidance_scale": 7.0,
            "seed": 42,
        },
    }

    request_whole_no_ref = {
        "request_id": "req-fixture-preview-001",
        "layer_id": "layer_01",
        "edit_revision": 1,
        "mode": "preview",
        "image_png_base64": sketch.to_base64(),
        "global_prompt": "pop dark illustration, clean vector shading, game prop asset",
        "negative_prompt": "photorealistic, blurry, watermark, text",
        "materials": materials_json,
        "region_mask_png_base64": None,
        "reference_image": None,
        "settings": {
            "steps": 4,
            "strength": 0.55,
            "guidance_scale": 1.5,
            "seed": 42,
        },
    }

    request_finish_lasso_no_ref = {
        "request_id": "req-fixture-lasso-001",
        "layer_id": "layer_01",
        "edit_revision": 2,
        "mode": "finish",
        "image_png_base64": sketch.to_base64(),
        "global_prompt": "pop dark illustration, clean vector shading, game prop asset",
        "negative_prompt": "photorealistic, blurry, watermark, text",
        "materials": materials_json,
        "region_mask_png_base64": lasso_mask.to_base64(),
        "settings": {
            "steps": 24,
            "strength": 0.65,
            "guidance_scale": 7.0,
            "seed": 42,
        },
    }

    # Validate every generated fixture against the canonical protocol validator
    caps = default_mock_capabilities()
    for fixture_obj in (request_full_with_ref, request_whole_no_ref, request_finish_lasso_no_ref):
        parse_generate_request(fixture_obj, caps)

    json_files = {
        "request_full_with_ref.json": request_full_with_ref,
        "request_whole_no_ref.json": request_whole_no_ref,
        "request_finish_lasso_no_ref.json": request_finish_lasso_no_ref,
    }
    for name, obj in json_files.items():
        (FIXTURES_DIR / name).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    manifest = {
        "contract_version": "0.1.0",
        "coordinate_system": {
            "origin": "top_left",
            "pixel_center_offset": 0.5,
            "alpha_mode": "straight",
            "image_format": "png_rgba_8bit",
            "mask_format": "png_rgba_white_alpha_binary",
        },
        "dimensions": {"width": WIDTH, "height": HEIGHT},
        "sample_pixels": {
            "transparent_bg_0_0": list(sketch.get_pixel(0, 0)),
            "wood_semitransparent_8_20": list(sketch.get_pixel(8, 20)),
            "wood_opaque_16_24": list(sketch.get_pixel(16, 24)),
            "metal_opaque_40_24": list(sketch.get_pixel(40, 24)),
            "metal_semitransparent_55_20": list(sketch.get_pixel(55, 20)),
        },
        "pixel_counts": {
            "total": WIDTH * HEIGHT,
            "transparent_bg": WIDTH * HEIGHT - 1536,
            "opaque_or_translucent": 1536,
            "mat_wood_mask": 768,
            "mat_metal_mask": 768,
            "material_overlap": 0,
            "region_metal_lasso_mask": 768,
        },
        "sha256": {name: _sha256_bytes(raw) for name, raw in png_files.items()},
    }
    (FIXTURES_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    summary = generate_all()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
