"""End-to-end HTTP server, multi-material translucency, compositing, and PNG integrity tests for Issue #77.

Spawns real ephemeral loopback `AssetInkGpuServer` instances on port 0 with
`--backend stub --interior-alpha-mode auto` and `--interior-alpha-mode preserve`
and verifies:
1. CLI argument parsing and `/health` + `/capabilities` advertisement.
2. Multi-material Japanese-prompted canvas (`128x64`) containing:
   - Material 1 (Lace): `美しいふんわりしたレース。花柄の刺繍と網目。` with opaque white
     threads, a 1px pure-white highlight spine, and interior openwork openings.
   - Material 2 (Tinted glass): `透明な青いガラスの薬瓶` with blue tint, dark bottle
     rim, and bright white specular highlight pixels.
   - Material 3 (Opaque metal): `光沢のある金色の金属` with bright white metallic
     highlight pixels and semi-transparent edge pixels.
   - Material 4 (Opaque wood): `木目の濃い茶色` with bright white highlight pixels and
     semi-transparent edge pixels.
3. Under `auto`:
   - Lace develops clean interior openings (`0 <= A < 255`, cores canonical `(0,0,0,0)`)
     while bright white thread pixels and 1px highlights stay high alpha (`A >= 220`).
   - Tinted glass interior becomes translucent (`0 < A < 255`), preserving blue tint,
     bright white specular highlight (`A >= 220`), and dark rim (`A >= 200`).
   - Wood & metal have ZERO unintended holes (`alpha == input_alpha` for every pixel).
   - Multi-background fringe check (`check_multi_background_fringe`) across white, black,
     dark slate, and green confirms zero halo contamination and zero transparent bleed.
4. Under `preserve`:
   - ALL pixels' alpha values match input alpha byte-for-byte.
   - Per-request overrides (`auto` <-> `preserve`) work cleanly in both directions.
5. With `region_mask_png_base64` (lasso):
   - 0 changed pixels outside lasso (`RGBA` byte-for-byte identical).
   - Transparent `A == 0` pixels remain canonical `(0, 0, 0, 0)`.
6. Layer compositing & PNG export integrity:
   - Compositing the generated translucent upper layer over a patterned lower layer
     reveals the lower pattern strictly through lace openings and tinted glass while
     completely occluding it behind opaque wood and metal.
   - 8-bit straight-alpha RGBA PNG round-trip preserves every byte identically.
"""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from typing import Any

from server.gpu_server import AssetInkGpuServer, GpuServerRuntime, build_arg_parser
from server.inference.base import InferenceEngineConfig
from server.inference.interior_alpha import (
    VALID_INTERIOR_ALPHA_MODES,
    check_multi_background_fringe,
)
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import parse_generate_response

MULTI_BACKGROUNDS: tuple[tuple[int, int, int], ...] = (
    (255, 255, 255),  # white
    (0, 0, 0),        # black
    (17, 24, 39),     # dark slate
    (34, 197, 94),    # green
)


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, str], Any]:
    url = base_url.rstrip("/") + path
    headers: dict[str, str] = {}
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return (
                resp.status,
                {k.lower(): v for k, v in resp.headers.items()},
                json.loads(raw.decode("utf-8")) if raw else None,
            )
    except urllib.error.HTTPError as err:
        raw = err.read()
        return (
            err.code,
            {k.lower(): v for k, v in err.headers.items()},
            json.loads(raw.decode("utf-8")) if raw else None,
        )


def _make_rect_mask(
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    weight: int = 255,
) -> bytes:
    buf = bytearray(width * height)
    row = bytes((weight,)) * (x1 - x0)
    for y in range(y0, y1):
        off = y * width + x0
        buf[off : off + len(row)] = row
    return bytes(buf)


def _composite_straight_over_rgb(top: RgbaImage, lower_rgb: bytes) -> bytes:
    """Composite straight-alpha `top` over an opaque RGB lower layer."""
    n = top.width * top.height
    out = bytearray(n * 3)
    tp = top.pixels
    for i in range(n):
        off4 = i * 4
        off3 = i * 3
        a = tp[off4 + 3]
        inv = 255 - a
        out[off3] = (tp[off4] * a + lower_rgb[off3] * inv + 127) // 255
        out[off3 + 1] = (tp[off4 + 1] * a + lower_rgb[off3 + 1] * inv + 127) // 255
        out[off3 + 2] = (tp[off4 + 2] * a + lower_rgb[off3 + 2] * inv + 127) // 255
    return bytes(out)


def _make_patterned_lower_rgb(
    width: int,
    height: int,
    *,
    cell: int = 4,
    color_a: tuple[int, int, int] = (232, 52, 132),
    color_b: tuple[int, int, int] = (32, 196, 96),
) -> bytes:
    """Create a high-contrast magenta/green checkerboard lower layer."""
    out = bytearray(width * height * 3)
    for y in range(height):
        for x in range(width):
            c = color_a if (((x // cell) + (y // cell)) % 2 == 0) else color_b
            off = (y * width + x) * 3
            out[off] = c[0]
            out[off + 1] = c[1]
            out[off + 2] = c[2]
    return bytes(out)


def _make_solid_rgb(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    return bytes(rgb) * (width * height)


def _build_four_material_scene(
    width: int = 128,
    height: int = 64,
    *,
    backdrop_rgb: tuple[int, int, int] = (255, 255, 255),
) -> dict[str, Any]:
    """Construct a 128x64 multi-material RGBA scene matching Issue #77 criteria.

    Layout inside y in [8..56) (transparent (0,0,0,0) border outside):
    - `mat_lace`:  x in [4..36)   — ivory-white threads, 1px pure-white highlight spine,
                                    4x4 interior openings matching `backdrop_rgb`.
    - `mat_glass`: x in [36..68)  — tinted blue glass body, dark bottle rim,
                                    bright white specular highlight patch.
    - `mat_metal`: x in [68..96)  — gold metallic body, bright white metallic highlight,
                                    semi-transparent right edge (alpha=180 at x=95).
    - `mat_wood`:  x in [96..124) — dark brown wood grain body, bright white highlight,
                                    semi-transparent right edge (alpha=160 at x=123).
    """
    pixels = bytearray(width * height * 4)
    br, bg, bb = backdrop_rgb

    # Ivory-white lace thread keeps high brightness while staying clearly distinct from
    # pure-white studio backdrop even under stub LUT contrast expansion.
    lace_thread_rgb = (218, 212, 204)

    # Tinted blue glass (true blue tint composited ~52% over backdrop)
    glass_tint = (32, 132, 238)
    glass_comp = (
        int(round(0.52 * glass_tint[0] + 0.48 * br)),
        int(round(0.52 * glass_tint[1] + 0.48 * bg)),
        int(round(0.52 * glass_tint[2] + 0.48 * bb)),
    )

    lace_hole_coords: list[tuple[int, int]] = []
    lace_thread_coords: list[tuple[int, int]] = []
    lace_highlight_coords: list[tuple[int, int]] = []

    glass_interior_coords: list[tuple[int, int]] = []
    glass_specular_coords: list[tuple[int, int]] = []
    glass_rim_coords: list[tuple[int, int]] = []

    metal_coords: list[tuple[int, int]] = []
    metal_highlight_coords: list[tuple[int, int]] = []
    wood_coords: list[tuple[int, int]] = []
    wood_highlight_coords: list[tuple[int, int]] = []
    transparent_coords: list[tuple[int, int]] = []

    # 1. Material 1: Lace [4..36) x [8..56)
    for y in range(8, 56):
        for x in range(4, 36):
            off = (y * width + x) * 4
            is_border = x < 6 or x >= 34 or y < 10 or y >= 54
            lx = (x - 6) % 12
            ly = (y - 10) % 12
            if not is_border and 4 <= lx <= 7 and 4 <= ly <= 7:
                pixels[off : off + 4] = bytes((br, bg, bb, 255))
                lace_hole_coords.append((x, y))
            elif not is_border and lx == 1 and 14 <= y <= 50 and ly in (2, 3, 4, 9, 10):
                # 1px pure-white bright thread highlight spine (must stay opaque!)
                pixels[off : off + 4] = b"\xff\xff\xff\xff"
                lace_highlight_coords.append((x, y))
            else:
                pixels[off : off + 4] = bytes((lace_thread_rgb[0], lace_thread_rgb[1], lace_thread_rgb[2], 255))
                lace_thread_coords.append((x, y))

    # 2. Material 2: Tinted blue glass [36..68) x [8..56)
    for y in range(8, 56):
        for x in range(36, 68):
            off = (y * width + x) * 4
            is_rim = x in (36, 37, 66, 67) or y in (8, 9, 54, 55)
            is_spec = 43 <= x <= 48 and 15 <= y <= 19
            if is_rim:
                pixels[off : off + 4] = b"\x14\x24\x44\xff"
                glass_rim_coords.append((x, y))
            elif is_spec:
                pixels[off : off + 4] = b"\xff\xff\xff\xff"
                glass_specular_coords.append((x, y))
            else:
                pixels[off : off + 4] = bytes((glass_comp[0], glass_comp[1], glass_comp[2], 255))
                # Exclude 1px adjacency to rim/specular when checking pure glass interior
                if (
                    39 <= x <= 64
                    and 11 <= y <= 52
                    and not (42 <= x <= 49 and 14 <= y <= 20)
                ):
                    glass_interior_coords.append((x, y))

    # 3. Material 3: Opaque gold metal [68..96) x [8..56)
    for y in range(8, 56):
        for x in range(68, 96):
            off = (y * width + x) * 4
            alpha = 180 if x == 95 else 255
            if 75 <= x <= 81 and 18 <= y <= 24:
                pixels[off : off + 4] = bytes((255, 255, 255, alpha))
                metal_highlight_coords.append((x, y))
            else:
                pixels[off : off + 4] = bytes((212, 175, 55, alpha))
            metal_coords.append((x, y))

    # 4. Material 4: Opaque dark brown wood [96..124) x [8..56)
    for y in range(8, 56):
        for x in range(96, 124):
            off = (y * width + x) * 4
            alpha = 160 if x == 123 else 255
            if 104 <= x <= 110 and 20 <= y <= 26:
                pixels[off : off + 4] = bytes((255, 255, 255, alpha))
                wood_highlight_coords.append((x, y))
            else:
                pixels[off : off + 4] = bytes((92, 58, 30, alpha))
            wood_coords.append((x, y))

    for y in range(height):
        for x in range(width):
            if not (8 <= y < 56 and 4 <= x < 124):
                transparent_coords.append((x, y))

    masks = {
        "mat_lace": _make_rect_mask(width, height, 4, 8, 36, 56),
        "mat_glass": _make_rect_mask(width, height, 36, 8, 68, 56),
        "mat_metal": _make_rect_mask(width, height, 68, 8, 96, 56),
        "mat_wood": _make_rect_mask(width, height, 96, 8, 124, 56),
    }

    return {
        "image": RgbaImage(width=width, height=height, pixels=bytes(pixels)),
        "masks": masks,
        "lace_hole_coords": lace_hole_coords,
        "lace_thread_coords": lace_thread_coords,
        "lace_highlight_coords": lace_highlight_coords,
        "glass_interior_coords": glass_interior_coords,
        "glass_specular_coords": glass_specular_coords,
        "glass_rim_coords": glass_rim_coords,
        "metal_coords": metal_coords,
        "metal_highlight_coords": metal_highlight_coords,
        "wood_coords": wood_coords,
        "wood_highlight_coords": wood_highlight_coords,
        "transparent_coords": transparent_coords,
    }


def _build_four_material_payload(
    *,
    request_id: str,
    scene: dict[str, Any],
    mode: str = "finish",
    interior_alpha_mode: str | None = None,
    region_mask_weights: bytes | None = None,
) -> dict[str, Any]:
    img: RgbaImage = scene["image"]
    masks: dict[str, bytes] = scene["masks"]
    w, h = img.width, img.height

    settings: dict[str, Any] = {
        "steps": 6,
        "strength": 0.45,
        "guidance_scale": 7.0,
        "seed": 77,
    }
    if interior_alpha_mode is not None:
        settings["interior_alpha_mode"] = interior_alpha_mode

    payload: dict[str, Any] = {
        "request_id": request_id,
        "layer_id": "layer_02",
        "edit_revision": 3,
        "mode": mode,
        "image_png_base64": img.to_base64(),
        "global_prompt": "stylized fantasy game item illustration, crisp edges",
        "negative_prompt": "blurry, watermark, lowres",
        "materials": [
            {
                "id": "mat_lace",
                "name": "レース",
                "prompt": "美しいふんわりしたレース。花柄の刺繍と網目。",
                "color": "#DAD4CC",
                "opacity": 1.0,
                "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_lace"]).to_base64(),
            },
            {
                "id": "mat_glass",
                "name": "ガラス薬瓶",
                "prompt": "透明な青いガラスの薬瓶",
                "color": "#2084EE",
                "opacity": 0.65,
                "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_glass"]).to_base64(),
            },
            {
                "id": "mat_metal",
                "name": "金色金属",
                "prompt": "光沢のある金色の金属",
                "color": "#D4AF37",
                "opacity": 1.0,
                "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_metal"]).to_base64(),
            },
            {
                "id": "mat_wood",
                "name": "濃い木目",
                "prompt": "木目の濃い茶色",
                "color": "#5C3A1E",
                "opacity": 1.0,
                "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_wood"]).to_base64(),
            },
        ],
        "settings": settings,
    }
    if region_mask_weights is not None:
        payload["region_mask_png_base64"] = mask_weights_to_rgba_image(
            w, h, region_mask_weights
        ).to_base64()
    return payload


class TestInteriorAlphaExportE2E(unittest.TestCase):
    """Real loopback HTTP E2E tests for Issue #77 interior material translucency."""

    def _start_server(
        self,
        *,
        interior_alpha_mode: str,
        background_rgb: tuple[int, int, int] = (255, 255, 255),
    ) -> tuple[AssetInkGpuServer, GpuServerRuntime, str]:
        cfg = InferenceEngineConfig(
            backend="stub",
            device="cpu",
            interior_alpha_mode=interior_alpha_mode,
            background_rgb=background_rgb,
        )
        engine = StubInferenceEngine(cfg)
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        server = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = server.server_address[:2]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, runtime, f"http://{host}:{port}"

    def _stop_server(self, server: AssetInkGpuServer, runtime: GpuServerRuntime) -> None:
        server.shutdown()
        server.server_close()
        runtime.shutdown()

    def test_cli_flags_and_capabilities_for_auto_and_preserve_servers(self) -> None:
        parser = build_arg_parser()
        args_auto = parser.parse_args(["--backend", "stub", "--interior-alpha-mode", "auto"])
        args_pres = parser.parse_args(["--backend", "stub", "--interior-alpha-mode", "preserve"])
        self.assertEqual(args_auto.backend, "stub")
        self.assertEqual(args_auto.interior_alpha_mode, "auto")
        self.assertEqual(args_pres.backend, "stub")
        self.assertEqual(args_pres.interior_alpha_mode, "preserve")

        srv_auto, rt_auto, url_auto = self._start_server(interior_alpha_mode="auto")
        srv_pres, rt_pres, url_pres = self._start_server(interior_alpha_mode="preserve")
        try:
            st_h1, _, h1 = _http_request(url_auto, "GET", "/health")
            self.assertEqual(st_h1, 200)
            self.assertEqual(h1["status"], "ready")

            st_c1, _, c1 = _http_request(url_auto, "GET", "/capabilities")
            self.assertEqual(st_c1, 200)
            self.assertEqual(c1["interior_alpha_mode"], "auto")
            self.assertEqual(c1["interior_alpha_modes"], list(VALID_INTERIOR_ALPHA_MODES))
            self.assertTrue(c1["features"]["interior_alpha_translucency"])

            st_c2, _, c2 = _http_request(url_pres, "GET", "/capabilities")
            self.assertEqual(st_c2, 200)
            self.assertEqual(c2["interior_alpha_mode"], "preserve")
            self.assertEqual(c2["interior_alpha_modes"], list(VALID_INTERIOR_ALPHA_MODES))
            self.assertTrue(c2["features"]["interior_alpha_translucency"])
        finally:
            self._stop_server(srv_auto, rt_auto)
            self._stop_server(srv_pres, rt_pres)

    def test_four_material_auto_vs_preserve_and_multi_background_fringe(self) -> None:
        scene = _build_four_material_scene()
        img: RgbaImage = scene["image"]
        masks: dict[str, bytes] = scene["masks"]

        srv_auto, rt_auto, url_auto = self._start_server(interior_alpha_mode="auto")
        srv_pres, rt_pres, url_pres = self._start_server(interior_alpha_mode="preserve")
        try:
            # --- A. Server with --interior-alpha-mode auto (preview + finish) ---
            for gen_mode in ("preview", "finish"):
                with self.subTest(server="auto", mode=gen_mode):
                    st, _, body = _http_request(
                        url_auto,
                        "POST",
                        "/generate",
                        body=_build_four_material_payload(
                            request_id=f"e2e-77-auto-{gen_mode}",
                            scene=scene,
                            mode=gen_mode,
                        ),
                    )
                    self.assertEqual(st, 200, f"Unexpected HTTP {st}: {body}")
                    resp = parse_generate_response(body)
                    out = resp.image
                    aset = resp.applied_settings

                    self.assertEqual(aset["interior_alpha_mode"], "auto")
                    self.assertTrue(aset["interior_alpha_applied"])
                    self.assertFalse(aset["alpha_preserved"])
                    self.assertEqual(
                        aset["material_interior_alpha_modes"],
                        {
                            "mat_lace": "lace_mesh",
                            "mat_glass": "tinted_glass",
                            "mat_metal": "preserve",
                            "mat_wood": "preserve",
                        },
                    )

                    # 1. Material 1 (Lace): interior openings become transparent (0 <= A < 255,
                    #    cores canonical (0,0,0,0)) while bright white threads & 1px highlights stay high alpha.
                    hole_alphas = [out.get_pixel(x, y)[3] for x, y in scene["lace_hole_coords"]]
                    self.assertGreater(len(hole_alphas), 0)
                    self.assertTrue(
                        all(0 <= a < 255 for a in hole_alphas),
                        f"Expected lace openings to have 0 <= A < 255, got range {min(hole_alphas)}..{max(hole_alphas)}",
                    )
                    self.assertEqual(
                        sum(1 for x, y in scene["lace_hole_coords"] if out.get_pixel(x, y) == (0, 0, 0, 0)),
                        len(scene["lace_hole_coords"]),
                        "All lace opening core pixels must be canonical transparent (0, 0, 0, 0)",
                    )

                    for x, y in scene["lace_highlight_coords"]:
                        r, g, b, a = out.get_pixel(x, y)
                        self.assertGreaterEqual(
                            a,
                            220,
                            f"1px bright white lace highlight at ({x},{y}) lost alpha: {(r, g, b, a)}",
                        )
                    high_alpha_threads = sum(
                        1 for x, y in scene["lace_thread_coords"] if out.get_pixel(x, y)[3] >= 220
                    )
                    self.assertGreater(
                        high_alpha_threads / len(scene["lace_thread_coords"]),
                        0.90,
                        "Lace thread pixels must remain high alpha",
                    )

                    # 2. Material 2 (Tinted glass): interior is translucent (0 < A < 255),
                    #    preserves blue tint, and keeps bright white specular highlight high alpha.
                    glass_alphas = [out.get_pixel(x, y)[3] for x, y in scene["glass_interior_coords"]]
                    self.assertGreater(len(glass_alphas), 100)
                    self.assertTrue(
                        all(0 < a < 255 for a in glass_alphas),
                        f"Expected glass interior 0 < A < 255, got {min(glass_alphas)}..{max(glass_alphas)}",
                    )
                    mean_glass_a = sum(glass_alphas) / len(glass_alphas)
                    self.assertGreaterEqual(mean_glass_a, 40.0)
                    self.assertLessEqual(mean_glass_a, 210.0)

                    # Verify blue tint is genuinely preserved on decontaminated glass RGB
                    blue_dominant = sum(
                        1
                        for x, y in scene["glass_interior_coords"]
                        if (px := out.get_pixel(x, y))[2] > px[0] + 25 and px[2] > px[1]
                    )
                    self.assertEqual(
                        blue_dominant,
                        len(scene["glass_interior_coords"]),
                        "Tinted blue glass must preserve blue hue after background decontamination",
                    )

                    # Bright white specular highlight stays bright and high alpha
                    for x, y in scene["glass_specular_coords"]:
                        r, g, b, a = out.get_pixel(x, y)
                        self.assertGreaterEqual(
                            a,
                            220,
                            f"Glass specular highlight at ({x},{y}) should remain high alpha, got {(r, g, b, a)}",
                        )
                        self.assertGreaterEqual(
                            min(r, g, b),
                            225,
                            f"Glass specular highlight at ({x},{y}) should stay bright white, got {(r, g, b, a)}",
                        )

                    # Dark rim stays crisp high alpha
                    for x, y in scene["glass_rim_coords"]:
                        self.assertGreaterEqual(out.get_pixel(x, y)[3], 200)

                    # 3. Material 3 (Metal) & Material 4 (Wood): ZERO unintended holes!
                    #    Every pixel (including pure-white specular patches & semi-transparent edge)
                    #    matches input alpha byte-for-byte.
                    for x, y in scene["metal_coords"]:
                        self.assertEqual(
                            out.get_pixel(x, y)[3],
                            img.get_pixel(x, y)[3],
                            f"Metal alpha altered at ({x},{y})",
                        )
                    for x, y in scene["metal_highlight_coords"]:
                        self.assertEqual(out.get_pixel(x, y)[3], 255)
                    for x, y in scene["wood_coords"]:
                        self.assertEqual(
                            out.get_pixel(x, y)[3],
                            img.get_pixel(x, y)[3],
                            f"Wood alpha altered at ({x},{y})",
                        )
                    for x, y in scene["wood_highlight_coords"]:
                        self.assertEqual(out.get_pixel(x, y)[3], 255)

                    # 4. Transparent exterior border remains canonical (0, 0, 0, 0)
                    for x, y in scene["transparent_coords"]:
                        self.assertEqual(out.get_pixel(x, y), (0, 0, 0, 0))

                    # 5. Multi-background fringe check against white / black / dark slate / green
                    #    Build a glass body mask excluding the intentional bright-white specular patch
                    #    so we can verify strictly 0 fringe pixels on both lace and tinted glass body,
                    #    plus full-canvas cleanliness (passed=True, 0 transparent bleed, low ratio).
                    glass_body_mask = bytearray(masks["mat_glass"])
                    for sx, sy in scene["glass_specular_coords"]:
                        glass_body_mask[sy * img.width + sx] = 0

                    for label, mask_w, expect_zero_fringe in (
                        ("lace", masks["mat_lace"], True),
                        ("glass_body", bytes(glass_body_mask), True),
                        ("glass", masks["mat_glass"], False),
                        ("full", None, False),
                    ):
                        fringe = check_multi_background_fringe(
                            out,
                            mask_w,
                            MULTI_BACKGROUNDS,
                            backdrop_rgb=(255, 255, 255),
                        )
                        self.assertTrue(fringe["passed"], f"{label} fringe check failed: {fringe}")
                        self.assertEqual(fringe["non_canonical_transparent_pixels"], 0)
                        self.assertEqual(fringe["max_transparent_bleed"], 0.0)
                        if expect_zero_fringe:
                            self.assertEqual(
                                fringe["fringe_pixel_count"],
                                0,
                                f"{label} should have zero halo contamination: {fringe}",
                            )
                        else:
                            # Only the intentional bright-white high-alpha glass specular patch sits near
                            # backdrop white; halo ratio stays well below 5% across the entire image.
                            self.assertLessEqual(
                                fringe["fringe_pixel_count"],
                                len(scene["glass_specular_coords"]),
                                f"{label} unexpected halo pixels beyond specular patch: {fringe}",
                            )
                            self.assertLessEqual(fringe["fringe_ratio"], 0.05)
                        self.assertEqual(len(fringe["per_background"]), len(MULTI_BACKGROUNDS))
                        for bg_report in fringe["per_background"]:
                            self.assertEqual(bg_report["transparent_max_error"], 0.0)

            # --- B. Server with --interior-alpha-mode preserve ---
            st_p, _, body_p = _http_request(
                url_pres,
                "POST",
                "/generate",
                body=_build_four_material_payload(
                    request_id="e2e-77-preserve-default",
                    scene=scene,
                    mode="finish",
                ),
            )
            self.assertEqual(st_p, 200, f"Unexpected HTTP {st_p}: {body_p}")
            resp_p = parse_generate_response(body_p)
            self.assertEqual(resp_p.applied_settings["interior_alpha_mode"], "preserve")
            self.assertFalse(resp_p.applied_settings["interior_alpha_applied"])
            self.assertTrue(resp_p.applied_settings["alpha_preserved"])
            # ALL pixels' alpha values match input alpha byte-for-byte
            self.assertEqual(resp_p.image.pixels[3::4], img.pixels[3::4])
            for x, y in scene["transparent_coords"]:
                self.assertEqual(resp_p.image.get_pixel(x, y), (0, 0, 0, 0))

            # --- C. Explicit per-request overrides on both servers ---
            # Override preserve server -> auto
            st_p2a, _, body_p2a = _http_request(
                url_pres,
                "POST",
                "/generate",
                body=_build_four_material_payload(
                    request_id="e2e-77-preserve-override-auto",
                    scene=scene,
                    mode="finish",
                    interior_alpha_mode="auto",
                ),
            )
            self.assertEqual(st_p2a, 200)
            resp_p2a = parse_generate_response(body_p2a)
            self.assertTrue(resp_p2a.applied_settings["interior_alpha_applied"])
            self.assertEqual(
                resp_p2a.image.get_pixel(*scene["lace_hole_coords"][0]),
                (0, 0, 0, 0),
            )

            # Override auto server -> preserve
            st_a2p, _, body_a2p = _http_request(
                url_auto,
                "POST",
                "/generate",
                body=_build_four_material_payload(
                    request_id="e2e-77-auto-override-preserve",
                    scene=scene,
                    mode="finish",
                    interior_alpha_mode="preserve",
                ),
            )
            self.assertEqual(st_a2p, 200)
            resp_a2p = parse_generate_response(body_a2p)
            self.assertFalse(resp_a2p.applied_settings["interior_alpha_applied"])
            self.assertEqual(resp_a2p.image.pixels[3::4], img.pixels[3::4])
        finally:
            self._stop_server(srv_auto, rt_auto)
            self._stop_server(srv_pres, rt_pres)

    def test_lasso_region_mask_zero_outside_changes_and_canonical_transparent(self) -> None:
        scene = _build_four_material_scene()
        img: RgbaImage = scene["image"]
        w, h = img.width, img.height

        # Lasso covers lace [4..36), left half of glass [36..52), AND top transparent margin [0..8)
        # while leaving right half of glass [52..68), all metal, all wood, and bottom/side margins OUTSIDE.
        lasso_mask = _make_rect_mask(w, h, 4, 0, 52, 56)

        srv_auto, rt_auto, url_auto = self._start_server(interior_alpha_mode="auto")
        srv_pres, rt_pres, url_pres = self._start_server(interior_alpha_mode="preserve")
        try:
            for server_label, url in (("auto", url_auto), ("preserve", url_pres)):
                with self.subTest(server=server_label):
                    st, _, body = _http_request(
                        url,
                        "POST",
                        "/generate",
                        body=_build_four_material_payload(
                            request_id=f"e2e-77-lasso-{server_label}",
                            scene=scene,
                            mode="finish",
                            region_mask_weights=lasso_mask,
                        ),
                    )
                    self.assertEqual(st, 200, f"Unexpected HTTP {st}: {body}")
                    resp = parse_generate_response(body)
                    out = resp.image
                    self.assertTrue(resp.applied_settings["region_mask_applied"])

                    # 1. Strict 0 changed pixels outside lasso (RGBA byte-for-byte identical)
                    outside_diffs = 0
                    for idx, mw in enumerate(lasso_mask):
                        if mw != 0:
                            continue
                        off = idx * 4
                        if out.pixels[off : off + 4] != img.pixels[off : off + 4]:
                            outside_diffs += 1
                    self.assertEqual(
                        outside_diffs,
                        0,
                        f"Expected 0 changed pixels outside lasso on {server_label}, found {outside_diffs}",
                    )

                    # 2. All originally transparent pixels (including inside lasso top margin y in [0..8))
                    #    remain canonical (0, 0, 0, 0)
                    for x, y in scene["transparent_coords"]:
                        self.assertEqual(
                            out.get_pixel(x, y),
                            (0, 0, 0, 0),
                            f"Transparent pixel leaked at ({x},{y}) on {server_label}",
                        )

                    # 3. Verify inside-vs-outside translucency split under `auto`
                    if server_label == "auto":
                        for x, y in scene["lace_hole_coords"]:
                            self.assertEqual(out.get_pixel(x, y), (0, 0, 0, 0))
                        inside_glass = [
                            out.get_pixel(x, y)[3]
                            for x, y in scene["glass_interior_coords"]
                            if x < 52
                        ]
                        outside_glass = [
                            out.get_pixel(x, y)[3]
                            for x, y in scene["glass_interior_coords"]
                            if x >= 52
                        ]
                        self.assertGreater(len(inside_glass), 20)
                        self.assertGreater(len(outside_glass), 20)
                        self.assertTrue(all(0 < a < 255 for a in inside_glass))
                        self.assertTrue(all(a == 255 for a in outside_glass))
                    else:
                        self.assertEqual(out.pixels[3::4], img.pixels[3::4])
        finally:
            self._stop_server(srv_auto, rt_auto)
            self._stop_server(srv_pres, rt_pres)

    def test_compositing_over_patterned_lower_layer_and_png_roundtrip(self) -> None:
        scene = _build_four_material_scene()
        img: RgbaImage = scene["image"]
        w, h = img.width, img.height

        srv_auto, rt_auto, url_auto = self._start_server(interior_alpha_mode="auto")
        try:
            st, _, body = _http_request(
                url_auto,
                "POST",
                "/generate",
                body=_build_four_material_payload(
                    request_id="e2e-77-composite-lower",
                    scene=scene,
                    mode="finish",
                ),
            )
            self.assertEqual(st, 200)
            resp = parse_generate_response(body)
            upper = resp.image

            # Verify lossless 8-bit straight-alpha RGBA PNG round-trip
            png_bytes = upper.to_png_bytes()
            decoded = RgbaImage.from_png_bytes(png_bytes)
            self.assertEqual(decoded.width, w)
            self.assertEqual(decoded.height, h)
            self.assertEqual(decoded.pixels, upper.pixels)

            # Build patterned magenta/green checkerboard lower layer + solid white/black/green backdrops
            lower_checker = _make_patterned_lower_rgb(w, h, cell=4)
            lower_white = _make_solid_rgb(w, h, (255, 255, 255))
            lower_black = _make_solid_rgb(w, h, (0, 0, 0))
            lower_green = _make_solid_rgb(w, h, (34, 197, 94))

            comp_checker = _composite_straight_over_rgb(decoded, lower_checker)
            comp_white = _composite_straight_over_rgb(decoded, lower_white)
            comp_black = _composite_straight_over_rgb(decoded, lower_black)
            comp_green = _composite_straight_over_rgb(decoded, lower_green)

            # 1. Through lace openings: lower-layer pattern shows through 100% identically!
            for x, y in scene["lace_hole_coords"]:
                off3 = (y * w + x) * 3
                self.assertEqual(
                    comp_checker[off3 : off3 + 3],
                    lower_checker[off3 : off3 + 3],
                    f"Lace opening at ({x},{y}) did not reveal lower checkerboard cleanly",
                )
                self.assertEqual(comp_white[off3 : off3 + 3], bytes((255, 255, 255)))
                self.assertEqual(comp_black[off3 : off3 + 3], bytes((0, 0, 0)))
                self.assertEqual(comp_green[off3 : off3 + 3], bytes((34, 197, 94)))

            # 2. Through tinted glass interior: lower-layer magenta vs green cells both shine through
            #    with strong visible contrast while preserving blue glass tint!
            cell_a_pixels: list[tuple[int, int, int]] = []
            cell_b_pixels: list[tuple[int, int, int]] = []
            for x, y in scene["glass_interior_coords"]:
                off3 = (y * w + x) * 3
                rgb = (comp_checker[off3], comp_checker[off3 + 1], comp_checker[off3 + 2])
                if ((x // 4) + (y // 4)) % 2 == 0:
                    cell_a_pixels.append(rgb)
                else:
                    cell_b_pixels.append(rgb)
            self.assertGreater(len(cell_a_pixels), 30)
            self.assertGreater(len(cell_b_pixels), 30)

            mean_a = tuple(sum(c[k] for c in cell_a_pixels) / len(cell_a_pixels) for k in range(3))
            mean_b = tuple(sum(c[k] for c in cell_b_pixels) / len(cell_b_pixels) for k in range(3))
            # Magenta cells have much higher R than green cells; green cells have much higher G!
            self.assertGreater(
                mean_a[0] - mean_b[0],
                50.0,
                f"Lower-layer red/magenta pattern not visible through tinted glass: {mean_a} vs {mean_b}",
            )
            self.assertGreater(
                mean_b[1] - mean_a[1],
                35.0,
                f"Lower-layer green pattern not visible through tinted glass: {mean_a} vs {mean_b}",
            )
            # Glass tint keeps blue channel elevated over both magenta and green lower cells
            self.assertGreater(mean_a[2], 140.0)
            self.assertGreater(mean_b[2], 140.0)

            # 3. Behind opaque wood and metal (excluding semi-transparent 1px right edge):
            #    lower-layer checkerboard/white/black/green are 100% hidden (0 pixel leak!).
            opaque_coords = [
                (x, y)
                for x, y in (scene["metal_coords"] + scene["wood_coords"])
                if img.get_pixel(x, y)[3] == 255
            ]
            self.assertGreater(len(opaque_coords), 1500)
            for x, y in opaque_coords:
                off3 = (y * w + x) * 3
                r, g, b, a = decoded.get_pixel(x, y)
                self.assertEqual(a, 255)
                expected_rgb = bytes((r, g, b))
                self.assertEqual(comp_checker[off3 : off3 + 3], expected_rgb)
                self.assertEqual(comp_white[off3 : off3 + 3], expected_rgb)
                self.assertEqual(comp_black[off3 : off3 + 3], expected_rgb)
                self.assertEqual(comp_green[off3 : off3 + 3], expected_rgb)
        finally:
            self._stop_server(srv_auto, rt_auto)

    def test_pure_white_lace_threads_over_dark_backdrop_stay_opaque(self) -> None:
        """Pure-white (255,255,255) lace threads over dark studio backdrop keep high alpha while openings punch cleanly."""
        w, h = 64, 64
        dark_bg = (38, 44, 56)
        pixels = bytearray(w * h * 4)
        holes: list[tuple[int, int]] = []
        threads: list[tuple[int, int]] = []

        for y in range(8, 56):
            for x in range(8, 56):
                off = (y * w + x) * 4
                is_border = x < 10 or x >= 54 or y < 10 or y >= 54
                lx = (x - 10) % 12
                ly = (y - 10) % 12
                if not is_border and 4 <= lx <= 7 and 4 <= ly <= 7:
                    pixels[off : off + 4] = bytes((dark_bg[0], dark_bg[1], dark_bg[2], 255))
                    holes.append((x, y))
                else:
                    pixels[off : off + 4] = b"\xff\xff\xff\xff"
                    threads.append((x, y))

        img = RgbaImage(width=w, height=h, pixels=bytes(pixels))
        lace_mask = _make_rect_mask(w, h, 8, 8, 56, 56)

        srv, rt, url = self._start_server(interior_alpha_mode="auto", background_rgb=dark_bg)
        try:
            st, _, body = _http_request(
                url,
                "POST",
                "/generate",
                body={
                    "request_id": "e2e-77-white-lace-dark-bg",
                    "layer_id": "layer_02",
                    "edit_revision": 1,
                    "mode": "finish",
                    "image_png_base64": img.to_base64(),
                    "global_prompt": "crisp white lace trim",
                    "materials": [
                        {
                            "id": "mat_lace_white",
                            "name": "白いレース",
                            "prompt": "美しいふんわりしたレース。花柄の刺繍と網目。",
                            "color": "#FFFFFF",
                            "opacity": 1.0,
                            "mask_png_base64": mask_weights_to_rgba_image(
                                w, h, lace_mask
                            ).to_base64(),
                        }
                    ],
                    "settings": {"steps": 6, "strength": 0.45, "guidance_scale": 7.0, "seed": 77},
                },
            )
            self.assertEqual(st, 200, f"Unexpected HTTP {st}: {body}")
            resp = parse_generate_response(body)
            out = resp.image

            for x, y in holes:
                self.assertEqual(out.get_pixel(x, y), (0, 0, 0, 0))
            for x, y in threads:
                r, g, b, a = out.get_pixel(x, y)
                self.assertGreaterEqual(a, 220, f"Pure-white thread lost alpha at ({x},{y}): {(r,g,b,a)}")
                self.assertGreaterEqual(min(r, g, b), 220)

            fringe = check_multi_background_fringe(
                out,
                lace_mask,
                MULTI_BACKGROUNDS,
                backdrop_rgb=dark_bg,
            )
            self.assertTrue(fringe["passed"], f"Dark-backdrop lace fringe failed: {fringe}")
            self.assertEqual(fringe["non_canonical_transparent_pixels"], 0)
            self.assertEqual(fringe["max_transparent_bleed"], 0.0)
        finally:
            self._stop_server(srv, rt)


if __name__ == "__main__":
    unittest.main()
