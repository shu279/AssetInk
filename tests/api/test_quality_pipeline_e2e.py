"""Combined live-HTTP E2E test suite for AssetInk's stacked quality pipeline
(Issues #70, #73, #74, #76, #77, #79, and #86) on `AssetInkGpuServer`.

Spawns ephemeral loopback `AssetInkGpuServer` instances on port 0 with strict
`finally` teardown, zero external dependencies, and zero GPU requirements, and
verifies cross-feature composition invariants over real HTTP/JSON:

1. `#73` + `#74` + `#79` combined:
   - Japanese multi-material prompts (`美しいふんわりしたレース。花柄の刺繍。`,
     blank prompt with Japanese `name: "木目の濃い茶色"`, negated
     `模様のない無地の布`, plus metallic sibling) with user `strength` sweep
     (`0.35`, `0.55`, `0.75`) across finish & preview modes.
   - Per-material reference on Lace ONLY while Metal (and other siblings)
     inherit the global reference image.
   - Exact `applied_settings` telemetry (`effective_steps`, translated English
     prompts, blank-prompt `name` fallback, negation hints isolated per
     material, `material` vs `global` reference sources), 0px bleed between
     materials on reference swap/clear, and 0 residual leak on sequential
     post-reference text-only requests.
2. `#76` (`crop_detail_mode=auto/force`) + `#77` (`interior_alpha_mode=auto`)
   + Lasso (`region_mask_png_base64`) stacked:
   - Small lace trim + small glass vial + large opaque metal inside and outside
     lasso -> HTTP 200, valid 8-bit straight-alpha RGBA PNG (IHDR verified),
     0px outside-lasso diff, canonical `(0, 0, 0, 0)` transparent pixels,
     multi-background fringe cleanliness, and accurate `applied_settings`
     telemetry for both `crop_detail_*` and `interior_alpha_*`.
3. `#86` (`synthesis_mode=layout_guided`) + `#73` (JP blank-prompt `name`
   fallback + negation `模様のない丸いガラスの薬瓶`) + `#79` (per-material
   reference + `None` sibling fallback to global reference) + Lasso:
   - Exercises PR #127 + PR #132 end-to-end over live HTTP with
     `layout_guided_applied=True`, `layout_object_count=2`, deterministic
     `layout_fingerprints` (across repeated calls and preview/finish),
     protruding bottle cork/neck preservation, 0px outside-lasso diff, and
     strictly zero Base64 leakage in server logs or `applied_settings`.
4. `#70` (`silhouette_mode=refine`) + `#73` + `#74` + `#76` + `#77` + `#79`
   + `#86` stacked on mocked-CUDA `DiffusersInferenceEngine` over live HTTP:
   - Verifies single-resident model (`model_load_count == 1`), `try/finally`
     IP-Adapter isolation (`load_ip_adapter` == `unload_ip_adapter`), actual
     per-pass prompts/negation hints/references delivered to the pipeline,
     and 0px outside-lasso invariance.
5. Error & protocol boundaries:
   - Invalid `crop_detail_mode`, invalid `synthesis_mode`, invalid
     `interior_alpha_mode`, invalid per-material reference mode/weight/PNG,
     duplicate active `request_id`, unknown/finished cancel, and mid-flight
     `/jobs/{request_id}/cancel` under BOTH `layout_guided` and `crop_detail`
     return exact HTTP 422/409/400/404 codes with zero Base64 leakage and
     never wedge the FIFO worker queue for subsequent requests.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
import zlib
from contextlib import contextmanager
from typing import Any, Iterator

from server.gpu_server import AssetInkGpuServer, GpuServerRuntime
from server.inference.base import InferenceEngine, InferenceEngineConfig
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.interior_alpha import check_multi_background_fringe
from server.inference.layout_synthesis import build_object_synthesis_plan_from_request
from server.inference.prompt_i18n import contains_japanese
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import PNG_SIGNATURE, RgbaImage, mask_weights_to_rgba_image
from server.protocol import (
    default_mock_capabilities,
    parse_generate_request,
    parse_generate_response,
)

# ---------------------------------------------------------------------------
# HTTP & Server Lifecycle Helpers
# ---------------------------------------------------------------------------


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
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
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


@contextmanager
def _live_gpu_server(
    engine: InferenceEngine,
) -> Iterator[tuple[str, GpuServerRuntime, list[str]]]:
    """Start an ephemeral loopback `AssetInkGpuServer` on port 0 with clean teardown."""
    logs: list[str] = []
    runtime = GpuServerRuntime(engine, log_sink=logs.append, quiet=False)
    runtime.start(load_sync=True)
    server = AssetInkGpuServer(("127.0.0.1", 0), runtime)
    host, port = server.server_address[:2]
    thread = threading.Thread(
        target=server.serve_forever,
        name=f"assetink-test-http-{port}",
        daemon=True,
    )
    thread.start()
    try:
        yield f"http://{host}:{port}", runtime, logs
    finally:
        server.shutdown()
        server.server_close()
        runtime.shutdown()
        thread.join(timeout=5.0)


def _wait_for_health(
    base_url: str,
    predicate: Any,
    *,
    timeout_s: float = 5.0,
    poll_s: float = 0.005,
) -> dict[str, Any]:
    """Poll `GET /health` until `predicate(body)` is truthy (no flaky blind sleeps)."""
    deadline = time.perf_counter() + timeout_s
    last_body: dict[str, Any] = {}
    while time.perf_counter() < deadline:
        _, _, body = _http_request(base_url, "GET", "/health", timeout=5.0)
        if isinstance(body, dict):
            last_body = body
            if predicate(body):
                return body
        time.sleep(poll_s)
    raise AssertionError(f"Timed out waiting for /health predicate; last snapshot: {last_body}")


# ---------------------------------------------------------------------------
# PNG, Mask, Reference, and Pixel-Invariant Helpers
# ---------------------------------------------------------------------------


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


def _make_pattern_ref_b64(pattern: str, size: int = 64) -> str:
    """Create a deterministic 64x64 8-bit straight-alpha RGBA reference PNG."""
    px = bytearray(size * size * 4)
    for y in range(size):
        for x in range(size):
            o = (y * size + x) * 4
            if pattern == "floral":
                ang = math.atan2(y - size * 0.5, x - size * 0.5)
                rad = math.hypot(x - size * 0.5, y - size * 0.5)
                petal = math.cos(5.0 * ang) * math.sin(rad * 0.35)
                if petal > 0.2:
                    px[o : o + 4] = bytes((245, 195, 78, 255))
                else:
                    px[o : o + 4] = bytes((72, 128, 198, 255))
            elif pattern == "vertical_stripes":
                v = 238 if (x // 4) % 2 == 0 else 44
                px[o : o + 4] = bytes((v, min(255, v + 12), 210 if (x // 4) % 2 == 0 else 70, 255))
            elif pattern == "crimson_grid":
                hi = ((x // 4) + (y // 4)) % 2 == 0
                px[o : o + 4] = bytes((228, 42, 58, 255) if hi else (140, 24, 36, 255))
            elif pattern == "emerald_wave":
                wave = math.sin((x + y) * 0.3) > 0
                px[o : o + 4] = bytes((48, 196, 118, 255) if wave else (24, 112, 72, 255))
            else:
                px[o : o + 4] = bytes((180, 90, 210, 255))
    return RgbaImage(width=size, height=size, pixels=bytes(px)).to_base64()


def _pack_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(chunk_type)) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _make_rgb_png_base64(width: int = 32, height: int = 32) -> str:
    """Create a valid 8-bit RGB (color_type=2, non-RGBA) PNG to test strict RGBA rejection."""
    row = b"\x00" + bytes((120, 140, 160)) * width
    idat = zlib.compress(row * height)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        PNG_SIGNATURE
        + _pack_png_chunk(b"IHDR", ihdr)
        + _pack_png_chunk(b"IDAT", idat)
        + _pack_png_chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def _assert_valid_8bit_rgba_png(
    test: unittest.TestCase,
    image_png_base64: str,
    expected_w: int,
    expected_h: int,
) -> RgbaImage:
    """Decode raw Base64 PNG and assert exact 8-bit straight-alpha RGBA IHDR + pixel integrity."""
    raw_png = base64.b64decode(image_png_base64, validate=True)
    test.assertTrue(raw_png.startswith(PNG_SIGNATURE))
    ihdr_len = struct.unpack(">I", raw_png[8:12])[0]
    test.assertEqual(raw_png[12:16], b"IHDR")
    test.assertEqual(ihdr_len, 13)
    w, h, bit_depth, color_type, compression, filter_m, interlace = struct.unpack(
        ">IIBBBBB", raw_png[16:29]
    )
    test.assertEqual((w, h), (expected_w, expected_h))
    test.assertEqual(bit_depth, 8)
    test.assertEqual(color_type, 6)  # 8-bit RGBA
    test.assertEqual((compression, filter_m, interlace), (0, 0, 0))
    img = RgbaImage.from_png_bytes(raw_png)
    test.assertEqual(img.source_bit_depth, 8)
    test.assertEqual(img.source_color_type, 6)
    test.assertEqual(_count_invalid_transparent_pixels(img), 0)
    return img


def _diff_pixels_in_mask(img_a: RgbaImage, img_b: RgbaImage, mask_weights: bytes) -> int:
    changed = 0
    pa, pb = img_a.pixels, img_b.pixels
    for idx, mw in enumerate(mask_weights):
        if mw == 0:
            continue
        o = idx * 4
        if pa[o : o + 4] != pb[o : o + 4]:
            changed += 1
    return changed


def _diff_pixels_outside_mask(img_a: RgbaImage, img_b: RgbaImage, mask_weights: bytes) -> int:
    changed = 0
    pa, pb = img_a.pixels, img_b.pixels
    for idx, mw in enumerate(mask_weights):
        if mw != 0:
            continue
        o = idx * 4
        if pa[o : o + 4] != pb[o : o + 4]:
            changed += 1
    return changed


def _mean_l1_rgb_in_mask(img_a: RgbaImage, img_b: RgbaImage, mask_weights: bytes) -> float:
    total = 0
    count = 0
    pa, pb = img_a.pixels, img_b.pixels
    for idx, mw in enumerate(mask_weights):
        if mw == 0:
            continue
        o = idx * 4
        if pa[o + 3] == 0 and pb[o + 3] == 0:
            continue
        total += abs(pa[o] - pb[o]) + abs(pa[o + 1] - pb[o + 1]) + abs(pa[o + 2] - pb[o + 2])
        count += 3
    return (total / float(count)) if count > 0 else 0.0


def _count_invalid_transparent_pixels(img: RgbaImage) -> int:
    bad = 0
    px = img.pixels
    for o in range(0, len(px), 4):
        if px[o + 3] == 0 and px[o : o + 4] != b"\x00\x00\x00\x00":
            bad += 1
    return bad


def _assert_no_base64_leak(
    test: unittest.TestCase,
    b64_values: list[str],
    *,
    applied_settings: dict[str, Any] | None = None,
    error_body: dict[str, Any] | None = None,
    server_logs: list[str] | None = None,
) -> None:
    """Assert zero Base64 PNG snippets leak into telemetry, error bodies, or server logs."""
    haystacks: list[tuple[str, str]] = []
    if applied_settings is not None:
        haystacks.append(("applied_settings", json.dumps(applied_settings, ensure_ascii=False)))
    if error_body is not None:
        haystacks.append(("error_body", json.dumps(error_body, ensure_ascii=False)))
    if server_logs is not None:
        haystacks.append(("server_logs", "\n".join(server_logs)))

    for idx, raw_b64 in enumerate(b64_values):
        snippet = raw_b64[:24]
        mid_snippet = raw_b64[24:48] if len(raw_b64) >= 48 else ""
        for name, text in haystacks:
            test.assertNotIn(
                snippet,
                text,
                f"Base64 prefix #{idx} leaked into {name}",
            )
            if mid_snippet:
                test.assertNotIn(
                    mid_snippet,
                    text,
                    f"Base64 payload fragment #{idx} leaked into {name}",
                )
            test.assertNotIn("iVBORw0KGgo", text, f"PNG Base64 header leaked into {name}")


# ---------------------------------------------------------------------------
# Scene Builders
# ---------------------------------------------------------------------------


def _build_four_material_jp_scene(
    width: int = 96,
    height: int = 64,
) -> tuple[RgbaImage, dict[str, bytes], bytes]:
    """96x64 scene with 4 directly adjacent materials + unassigned strip + transparent border.

    - `mat_lace`:   x in [4..26),  y in [8..56)  (with semi-transparent left edge at x=4)
    - `mat_wood`:   x in [26..48), y in [8..56)
    - `mat_cloth`:  x in [48..70), y in [8..56)
    - `mat_metal`:  x in [70..88), y in [8..56)
    - `unassigned`: x in [88..92), y in [8..56)  (opaque pixels outside all material masks)
    """
    px = bytearray(width * height * 4)
    for y in range(8, 56):
        for x in range(4, 92):
            o = (y * width + x) * 4
            alpha = 168 if x == 4 else 255
            if x < 26:
                px[o : o + 4] = bytes((244, 212, 218, alpha))
            elif x < 48:
                px[o : o + 4] = bytes((112, 72, 42, alpha))
            elif x < 70:
                px[o : o + 4] = bytes((188, 178, 162, alpha))
            elif x < 88:
                px[o : o + 4] = bytes((178, 186, 198, alpha))
            else:
                px[o : o + 4] = bytes((98, 134, 168, alpha))

    img = RgbaImage(width=width, height=height, pixels=bytes(px))
    masks = {
        "mat_lace": _make_rect_mask(width, height, 4, 8, 26, 56),
        "mat_wood": _make_rect_mask(width, height, 26, 8, 48, 56),
        "mat_cloth": _make_rect_mask(width, height, 48, 8, 70, 56),
        "mat_metal": _make_rect_mask(width, height, 70, 8, 88, 56),
    }
    unassigned = _make_rect_mask(width, height, 88, 8, 92, 56)
    return img, masks, unassigned


def _build_crop_and_translucency_lasso_scene(
    width: int = 128,
    height: int = 128,
    *,
    backdrop_rgb: tuple[int, int, int] = (255, 255, 255),
) -> dict[str, Any]:
    """128x128 scene with small lace trim + small glass vial + large opaque metal inside & outside lasso.

    Lasso covers x in [0..96), y in [0..128):
    - Inside lasso:
      * `mat_lace`:  x in [6..30), y in [16..36)   -> 24x20 = 480 px (2.9% <= 20% auto cap)
        with 2px ivory thread border + 4x4 white backdrop openwork holes.
      * `mat_glass`: x in [6..30), y in [52..76)   -> 24x24 = 576 px (3.5% <= 20% auto cap)
        with dark rim + bright specular glint + tinted blue glass interior.
      * `mat_metal`: x in [36..92), y in [12..116) -> 56x104 = 5824 px (35.5% > 20% auto cap)
        with bright metallic highlight + semi-transparent edge (A=180 at x=36).
    - Outside lasso (x >= 96):
      * Outside patches for `mat_lace`, `mat_glass`, and `mat_metal` (must have 0px change!).
    """
    px = bytearray(width * height * 4)
    br, bg, bb = backdrop_rgb
    m_lace = bytearray(width * height)
    m_glass = bytearray(width * height)
    m_metal = bytearray(width * height)
    lasso = _make_rect_mask(width, height, 0, 0, 96, height)

    lace_in_holes: list[tuple[int, int]] = []
    lace_in_threads: list[tuple[int, int]] = []
    glass_in_interior: list[tuple[int, int]] = []
    glass_in_rim: list[tuple[int, int]] = []
    glass_in_specular: list[tuple[int, int]] = []

    def _paint_lace(x0: int, y0: int, x1: int, y1: int, record: bool) -> None:
        for y in range(y0, y1):
            for x in range(x0, x1):
                idx = y * width + x
                m_lace[idx] = 255
                is_border = x < x0 + 2 or x >= x1 - 2 or y < y0 + 2 or y >= y1 - 2
                lx = (x - (x0 + 2)) % 10
                ly = (y - (y0 + 2)) % 10
                if not is_border and 3 <= lx <= 6 and 3 <= ly <= 6:
                    px[idx * 4 : idx * 4 + 4] = bytes((br, bg, bb, 255))
                    if record:
                        lace_in_holes.append((x, y))
                else:
                    px[idx * 4 : idx * 4 + 4] = bytes((218, 212, 204, 255))
                    if record:
                        lace_in_threads.append((x, y))

    _paint_lace(6, 16, 30, 36, record=True)
    _paint_lace(100, 16, 122, 36, record=False)

    glass_tint = (32, 132, 238)
    glass_comp = (
        int(round(0.52 * glass_tint[0] + 0.48 * br)),
        int(round(0.52 * glass_tint[1] + 0.48 * bg)),
        int(round(0.52 * glass_tint[2] + 0.48 * bb)),
    )

    def _paint_glass(x0: int, y0: int, x1: int, y1: int, record: bool) -> None:
        for y in range(y0, y1):
            for x in range(x0, x1):
                idx = y * width + x
                m_glass[idx] = 255
                is_rim = x < x0 + 2 or x >= x1 - 2 or y < y0 + 2 or y >= y1 - 2
                is_spec = (x0 + 5 <= x <= x0 + 8) and (y0 + 4 <= y <= y0 + 6)
                if is_rim:
                    px[idx * 4 : idx * 4 + 4] = bytes((20, 36, 68, 255))
                    if record:
                        glass_in_rim.append((x, y))
                elif is_spec:
                    px[idx * 4 : idx * 4 + 4] = bytes((255, 255, 255, 255))
                    if record:
                        glass_in_specular.append((x, y))
                else:
                    px[idx * 4 : idx * 4 + 4] = bytes((glass_comp[0], glass_comp[1], glass_comp[2], 255))
                    if record and x0 + 3 <= x < x1 - 3 and y0 + 3 <= y < y1 - 3:
                        glass_in_interior.append((x, y))

    _paint_glass(6, 52, 30, 76, record=True)
    _paint_glass(100, 52, 122, 76, record=False)

    # Large opaque gold metal inside lasso (> 20%) + patch outside lasso
    for y in range(12, 116):
        for x in range(36, 92):
            idx = y * width + x
            m_metal[idx] = 255
            alpha = 180 if x == 36 else 255
            if 52 <= x <= 58 and 30 <= y <= 36:
                px[idx * 4 : idx * 4 + 4] = bytes((255, 255, 255, alpha))
            else:
                px[idx * 4 : idx * 4 + 4] = bytes((212, 175, 55, alpha))

    for y in range(88, 112):
        for x in range(100, 122):
            idx = y * width + x
            m_metal[idx] = 255
            px[idx * 4 : idx * 4 + 4] = bytes((212, 175, 55, 255))

    return {
        "image": RgbaImage(width=width, height=height, pixels=bytes(px)),
        "masks": {
            "mat_lace": bytes(m_lace),
            "mat_glass": bytes(m_glass),
            "mat_metal": bytes(m_metal),
        },
        "lasso": lasso,
        "lace_in_holes": lace_in_holes,
        "lace_in_threads": lace_in_threads,
        "glass_in_interior": glass_in_interior,
        "glass_in_rim": glass_in_rim,
        "glass_in_specular": glass_in_specular,
    }


def _build_layout_guided_lasso_scene(
    width: int = 160,
    height: int = 160,
) -> tuple[RgbaImage, dict[str, bytes], bytes]:
    """160x160 scene with 2 same-color objects inside lasso + 1 object strictly outside lasso.

    - `mat_potion`:  circle centered at (38, 98), r=18, light-blue `#7DC3EB` (inside lasso x < 118)
    - `mat_crystal`: circle centered at (88, 98), r=18, identical `#7DC3EB` (inside lasso x < 118)
    - `mat_outside`: circle centered at (138, 98), r=14, gold `#D2A050` (strictly outside lasso)
    """
    px = bytearray(width * height * 4)
    m_potion = bytearray(width * height)
    m_crystal = bytearray(width * height)
    m_outside = bytearray(width * height)
    lasso = _make_rect_mask(width, height, 0, 0, 118, height)

    for y in range(height):
        for x in range(width):
            idx = y * width + x
            dx_p, dy_p = (x + 0.5) - 38.0, (y + 0.5) - 98.0
            dx_c, dy_c = (x + 0.5) - 88.0, (y + 0.5) - 98.0
            dx_o, dy_o = (x + 0.5) - 138.0, (y + 0.5) - 98.0
            if math.hypot(dx_p, dy_p) <= 18.0:
                px[idx * 4 : idx * 4 + 4] = bytes((125, 195, 235, 255))
                m_potion[idx] = 255
            elif math.hypot(dx_c, dy_c) <= 18.0:
                px[idx * 4 : idx * 4 + 4] = bytes((125, 195, 235, 255))
                m_crystal[idx] = 255
            elif math.hypot(dx_o, dy_o) <= 14.0:
                px[idx * 4 : idx * 4 + 4] = bytes((210, 160, 80, 255))
                m_outside[idx] = 255

    img = RgbaImage(width=width, height=height, pixels=bytes(px))
    return (
        img,
        {
            "mat_potion": bytes(m_potion),
            "mat_crystal": bytes(m_crystal),
            "mat_outside": bytes(m_outside),
        },
        lasso,
    )


# ---------------------------------------------------------------------------
# Mocked CUDA Stack for Cross-Feature Diffusers (#70..#86) Live-HTTP Check
# ---------------------------------------------------------------------------


def _build_mock_cuda_stack() -> tuple[Any, Any, Any, dict[str, Any]]:
    """Zero-GPU mocked CUDA/Diffusers/PIL stack recording pipe & IP-Adapter calls."""
    state: dict[str, Any] = {
        "from_pretrained_calls": 0,
        "load_ip_adapter_count": 0,
        "unload_ip_adapter_count": 0,
        "ip_adapter_loaded": False,
        "pipe_calls": [],
    }

    class FakeOutOfMemoryError(RuntimeError):
        pass

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.recorded = False

        def record(self) -> None:
            self.recorded = True

        def elapsed_time(self, other: "FakeEvent") -> float:
            return 12.0

    class FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.seed = 0

        def manual_seed(self, seed: int) -> "FakeGenerator":
            self.seed = seed
            return self

    class FakeInferenceMode:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> bool:
            return False

    fake_cuda = types.SimpleNamespace(
        OutOfMemoryError=FakeOutOfMemoryError,
        is_available=lambda: True,
        get_device_name=lambda idx=0: "NVIDIA A100-SXM4-40GB",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=40 * 1024**3),
        synchronize=lambda idx=0: None,
        reset_peak_memory_stats=lambda idx=0: None,
        memory_allocated=lambda idx=0: 8 * 1024**3,
        memory_reserved=lambda idx=0: 10 * 1024**3,
        max_memory_allocated=lambda idx=0: 12 * 1024**3,
        max_memory_reserved=lambda idx=0: 14 * 1024**3,
        empty_cache=lambda: None,
        Event=FakeEvent,
    )
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=fake_cuda,
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
        ),
        Generator=FakeGenerator,
        inference_mode=FakeInferenceMode,
    )

    class FakePilImage:
        def __init__(self, mode: str, size: tuple[int, int], data: bytes) -> None:
            self.mode = mode
            self.size = size
            self._data = data

        def convert(self, mode: str) -> "FakePilImage":
            return self

        def resize(self, new_size: tuple[int, int], resample: Any = None) -> "FakePilImage":
            nw, nh = new_size
            ow, oh = self.size
            ch = 3 if self.mode == "RGB" else 1
            out = bytearray(nw * nh * ch)
            for y in range(nh):
                sy = min(oh - 1, int(y * oh / max(1, nh)))
                for x in range(nw):
                    sx = min(ow - 1, int(x * ow / max(1, nw)))
                    so = (sy * ow + sx) * ch
                    do = (y * nw + x) * ch
                    out[do : do + ch] = self._data[so : so + ch]
            return FakePilImage(self.mode, (nw, nh), bytes(out))

        def tobytes(self) -> bytes:
            return self._data

    fake_pil = types.SimpleNamespace(
        BILINEAR=2,
        LANCZOS=1,
        Resampling=types.SimpleNamespace(BILINEAR=2, LANCZOS=1),
        frombytes=lambda mode, size, data: FakePilImage(mode, size, data),
    )

    def _sched_cls(name: str) -> Any:
        class _S:
            scheduler_name = name

            def __init__(self) -> None:
                self.config = {"scheduler_name": name}

            @classmethod
            def from_config(cls, cfg: Any, **kwargs: Any) -> "_S":
                return cls()

        return _S

    class FakePipe:
        def __init__(self) -> None:
            self.scheduler = _sched_cls("euler")()
            self._commit_hash = "fake-e2e-70-86"
            self._interrupt = False

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakePipe":
            state["from_pretrained_calls"] += 1
            return cls()

        def to(self, device: str | None = None, dtype: Any = None) -> "FakePipe":
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            pass

        def load_lora_weights(self, repo: str, **kwargs: Any) -> None:
            pass

        def enable_lora(self) -> None:
            pass

        def disable_lora(self) -> None:
            pass

        def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
            pass

        def load_ip_adapter(self, repo: str, **kwargs: Any) -> None:
            state["ip_adapter_loaded"] = True
            state["load_ip_adapter_count"] += 1

        def set_ip_adapter_scale(self, scale: Any) -> None:
            pass

        def unload_ip_adapter(self) -> None:
            state["ip_adapter_loaded"] = False
            state["unload_ip_adapter_count"] += 1

        def __call__(
            self,
            *,
            prompt: str,
            negative_prompt: str | None = None,
            image: FakePilImage,
            strength: float = 0.6,
            num_inference_steps: int = 12,
            guidance_scale: float = 7.5,
            generator: FakeGenerator | None = None,
            callback_on_step_end: Any = None,
            ip_adapter_image: FakePilImage | None = None,
        ) -> Any:
            ref_digest = (
                hashlib.sha256(ip_adapter_image.tobytes()).hexdigest()[:16]
                if ip_adapter_image is not None
                else None
            )
            state["pipe_calls"].append(
                {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "strength": strength,
                    "num_inference_steps": num_inference_steps,
                    "ip_adapter_loaded": state["ip_adapter_loaded"],
                    "ref_digest": ref_digest,
                }
            )
            sig = hashlib.sha256(
                f"{prompt}|{negative_prompt}|{ref_digest}|{strength:.3f}|{generator.seed if generator else 0}".encode(
                    "utf-8"
                )
            ).digest()
            shifts = [((sig[c] % 29) - 14) for c in range(3)]
            src = image.tobytes()
            w, h = image.size
            bg = (src[0], src[1], src[2]) if len(src) >= 3 else (255, 255, 255)
            luts = [
                bytes(v if v == bg[c] else max(0, min(255, v + shifts[c])) for v in range(256))
                for c in range(3)
            ]
            out = bytearray(len(src))
            out[0::3] = src[0::3].translate(luts[0])
            out[1::3] = src[1::3].translate(luts[1])
            out[2::3] = src[2::3].translate(luts[2])
            return types.SimpleNamespace(images=[FakePilImage("RGB", (w, h), bytes(out))])

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakePipe,
        EulerDiscreteScheduler=_sched_cls("euler"),
        EulerAncestralDiscreteScheduler=_sched_cls("euler_a"),
        DPMSolverMultistepScheduler=_sched_cls("dpmpp_2m"),
        DDIMScheduler=_sched_cls("ddim"),
        LCMScheduler=_sched_cls("lcm"),
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
    )
    return fake_torch, fake_diffusers, fake_pil, state


# ---------------------------------------------------------------------------
# E2E Test Suite
# ---------------------------------------------------------------------------


class TestQualityPipelineCombinedE2E(unittest.TestCase):
    """Combined live-HTTP E2E verification of Issues #70, #73, #74, #76, #77, #79, and #86."""

    def test_73_74_79_japanese_prompts_strength_sweep_per_material_ref_and_zero_leak(
        self,
    ) -> None:
        """#73 + #74 + #79 combined: JP prompts/name-fallback/negation + strength sweep + Lace-only ref + Metal global ref."""
        img, masks, unassigned = _build_four_material_jp_scene()
        w, h = img.width, img.height
        img_b64 = img.to_base64()
        mask_b64s = {
            mid: mask_weights_to_rgba_image(w, h, mw).to_base64()
            for mid, mw in masks.items()
        }
        ref_lace_floral_b64 = _make_pattern_ref_b64("floral", size=64)
        ref_lace_crimson_b64 = _make_pattern_ref_b64("crimson_grid", size=64)
        ref_global_stripes_b64 = _make_pattern_ref_b64("vertical_stripes", size=64)

        def _make_payload(
            *,
            request_id: str,
            strength: float,
            mode: str = "finish",
            steps: int = 20,
            guidance_scale: float = 7.5,
            lace_ref: dict[str, Any] | None = None,
            global_ref: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            mat_lace: dict[str, Any] = {
                "id": "mat_lace",
                "name": "レース",
                "prompt": "美しいふんわりしたレース。花柄の刺繍。",
                "color": "#F4D4DA",
                "opacity": 1.0,
                "mask_png_base64": mask_b64s["mat_lace"],
            }
            if lace_ref is not None:
                mat_lace["reference"] = lace_ref

            payload: dict[str, Any] = {
                "request_id": request_id,
                "layer_id": "layer_jp_73_74_79",
                "edit_revision": 1,
                "mode": mode,
                "image_png_base64": img_b64,
                "global_prompt": "",
                "negative_prompt": "blurry, watermark",
                "materials": [
                    mat_lace,
                    {
                        "id": "mat_wood",
                        "name": "木目の濃い茶色",
                        "prompt": "",  # Blank prompt -> must fall back to Japanese name!
                        "color": "#70482A",
                        "opacity": 1.0,
                        "mask_png_base64": mask_b64s["mat_wood"],
                    },
                    {
                        "id": "mat_cloth",
                        "name": "布地",
                        "prompt": "模様のない無地の布",  # Negated JP material prompt!
                        "color": "#BCB2A2",
                        "opacity": 1.0,
                        "mask_png_base64": mask_b64s["mat_cloth"],
                    },
                    {
                        "id": "mat_metal",
                        "name": "銀の金属飾り",
                        "prompt": "光沢のある銀色の金属飾り",
                        "color": "#B2BAC6",
                        "opacity": 1.0,
                        "mask_png_base64": mask_b64s["mat_metal"],
                    },
                ],
                "settings": {
                    "steps": steps,
                    "strength": strength,
                    "guidance_scale": guidance_scale,
                    "seed": 42,
                },
            }
            if global_ref is not None:
                payload["reference_image"] = global_ref
            return payload

        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        with _live_gpu_server(engine) as (base_url, _runtime, logs):
            # 1) Pre-reference text-only baseline (for post-reference zero-leak comparison)
            st0, _, body0 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_payload(request_id="req-73-74-79-baseline-before", strength=0.55),
            )
            self.assertEqual(st0, 200, f"Baseline failed: {body0}")
            resp_before = parse_generate_response(body0)
            self.assertFalse(resp_before.applied_settings["reference_image_applied"])
            self.assertFalse(resp_before.applied_settings["global_reference_applied"])
            self.assertEqual(resp_before.applied_settings["per_material_reference_count"], 0)

            # 2) Strength sweep (0.35, 0.55, 0.75) with Lace per-material ref + global ref
            lace_ref_floral = {
                "image_png_base64": ref_lace_floral_b64,
                "mode": "pattern",
                "weight": 0.8,
            }
            global_ref_stripes = {
                "image_png_base64": ref_global_stripes_b64,
                "mode": "style",
                "weight": 0.55,
            }

            sweep_responses: dict[float, Any] = {}
            effective_steps_seen: list[int] = []
            for strength, expected_eff_steps in ((0.35, 7), (0.55, 11), (0.75, 15)):
                st, _, body = _http_request(
                    base_url,
                    "POST",
                    "/generate",
                    body=_make_payload(
                        request_id=f"req-73-74-79-s{int(strength * 100)}",
                        strength=strength,
                        steps=20,
                        lace_ref=lace_ref_floral,
                        global_ref=global_ref_stripes,
                    ),
                )
                self.assertEqual(st, 200, f"Sweep strength={strength} failed: {body}")
                out_img = _assert_valid_8bit_rgba_png(self, body["image_png_base64"], w, h)
                resp = parse_generate_response(body)
                sweep_responses[strength] = resp
                aset = resp.applied_settings

                # Exact #74 strength & effective_steps telemetry
                self.assertEqual(aset["steps"], 20)
                self.assertAlmostEqual(aset["strength"], strength, places=6)
                self.assertEqual(aset["effective_steps"], expected_eff_steps)
                effective_steps_seen.append(aset["effective_steps"])

                # Exact #73 Japanese translation, blank-prompt name fallback, & negation hints
                i18n = aset["prompt_i18n"]
                self.assertTrue(i18n["translated"])
                for mid in ("mat_lace", "mat_wood", "mat_cloth", "mat_metal"):
                    applied_prompt = aset["material_prompts_applied"][mid]
                    self.assertFalse(
                        contains_japanese(applied_prompt),
                        f"Untranslated Japanese leaked into prompt for {mid}: {applied_prompt}",
                    )
                    self.assertTrue(i18n["materials"][mid]["translated"])

                lace_prompt_low = aset["material_prompts_applied"]["mat_lace"].lower()
                self.assertIn("lace", lace_prompt_low)
                self.assertIn("floral", lace_prompt_low)
                self.assertIn("embroidery", lace_prompt_low)
                self.assertFalse(i18n["materials"]["mat_lace"]["used_name_fallback"])

                wood_prompt_low = aset["material_prompts_applied"]["mat_wood"].lower()
                self.assertIn("wood grain", wood_prompt_low)
                self.assertIn("brown", wood_prompt_low)
                self.assertTrue(i18n["materials"]["mat_wood"]["used_name_fallback"])
                self.assertEqual(i18n["materials"]["mat_wood"]["original"], "木目の濃い茶色")

                cloth_prompt_low = aset["material_prompts_applied"]["mat_cloth"].lower()
                self.assertIn("unpatterned", cloth_prompt_low)
                self.assertIn("fabric", cloth_prompt_low)
                cloth_hints = i18n["materials"]["mat_cloth"]["negative_hints"]
                for hint in ("patterned", "floral pattern", "printed pattern", "embroidery", "lace"):
                    self.assertIn(hint, cloth_hints)
                    self.assertIn(hint, aset["material_negative_prompts_applied"]["mat_cloth"])
                # Negation hints MUST stay scoped to mat_cloth and never contaminate mat_lace or mat_metal
                self.assertEqual(aset["material_negative_prompts_applied"]["mat_lace"], "blurry, watermark")
                self.assertEqual(aset["material_negative_prompts_applied"]["mat_metal"], "blurry, watermark")
                self.assertEqual(aset["material_negative_prompts_applied"]["mat_wood"], "blurry, watermark")
                self.assertTrue(aset["negative_prompt_applied"])

                metal_prompt_low = aset["material_prompts_applied"]["mat_metal"].lower()
                self.assertIn("silver", metal_prompt_low)
                self.assertIn("metal", metal_prompt_low)

                # Exact #79 per-material vs global reference source audit
                self.assertTrue(aset["reference_image_applied"])
                self.assertTrue(aset["global_reference_applied"])
                self.assertEqual(aset["per_material_reference_count"], 1)
                self.assertEqual(
                    aset["material_references_applied"]["mat_lace"],
                    {"source": "material", "mode": "pattern", "weight": 0.8},
                )
                for inherited_mid in ("mat_metal", "mat_wood", "mat_cloth"):
                    self.assertEqual(
                        aset["material_references_applied"][inherited_mid],
                        {"source": "global", "mode": "style", "weight": 0.55},
                    )
                self.assertEqual(
                    aset["unassigned_reference"],
                    {"source": "global", "mode": "style", "weight": 0.55},
                )

                # Straight-alpha preserved byte-for-byte on standard preserve mode & pixels actively stylized
                self.assertEqual(out_img.pixels[3::4], img.pixels[3::4])
                for mid in ("mat_lace", "mat_wood", "mat_cloth", "mat_metal"):
                    self.assertGreater(_mean_l1_rgb_in_mask(img, out_img, masks[mid]), 0.0)

            # Effective denoising steps strictly increase across 0.35 -> 0.55 -> 0.75 & produce distinct outputs
            self.assertEqual(effective_steps_seen, [7, 11, 15])
            self.assertNotEqual(sweep_responses[0.35].image.pixels, sweep_responses[0.55].image.pixels)
            self.assertNotEqual(sweep_responses[0.55].image.pixels, sweep_responses[0.75].image.pixels)
            self.assertNotEqual(sweep_responses[0.35].image.pixels, sweep_responses[0.75].image.pixels)

            # Preview mode sweep (steps=8, guidance_scale=1.5) + single-resident model check
            for strength, expected_eff_steps in ((0.35, 2), (0.55, 4), (0.75, 6)):
                st_p, _, body_p = _http_request(
                    base_url,
                    "POST",
                    "/generate",
                    body=_make_payload(
                        request_id=f"req-73-74-79-prev-s{int(strength * 100)}",
                        strength=strength,
                        mode="preview",
                        steps=8,
                        guidance_scale=1.5,
                        lace_ref=lace_ref_floral,
                        global_ref=global_ref_stripes,
                    ),
                )
                self.assertEqual(st_p, 200, f"Preview sweep failed: {body_p}")
                aset_p = body_p["applied_settings"]
                self.assertEqual(aset_p["effective_steps"], expected_eff_steps)
                self.assertEqual(aset_p["model_load_count"], 1)
                self.assertFalse(aset_p["weights_reloaded"])

            # 3) 0px bleed between materials when Lace's per-material reference is swapped or cleared
            resp_s55 = sweep_responses[0.55]
            st_swap, _, body_swap = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_payload(
                    request_id="req-73-74-79-lace-swap",
                    strength=0.55,
                    steps=20,
                    lace_ref={
                        "image_png_base64": ref_lace_crimson_b64,
                        "mode": "texture",
                        "weight": 0.9,
                    },
                    global_ref=global_ref_stripes,
                ),
            )
            self.assertEqual(st_swap, 200)
            resp_swap = parse_generate_response(body_swap)
            self.assertEqual(
                resp_swap.applied_settings["material_references_applied"]["mat_lace"],
                {"source": "material", "mode": "texture", "weight": 0.9},
            )
            self.assertEqual(
                resp_swap.applied_settings["material_references_applied"]["mat_metal"],
                {"source": "global", "mode": "style", "weight": 0.55},
            )
            self.assertGreater(
                _diff_pixels_in_mask(resp_s55.image, resp_swap.image, masks["mat_lace"]), 0
            )
            for untouched in ("mat_wood", "mat_cloth", "mat_metal"):
                self.assertEqual(
                    _diff_pixels_in_mask(resp_s55.image, resp_swap.image, masks[untouched]),
                    0,
                    f"Swapping Lace reference bled into {untouched}",
                )
            self.assertEqual(
                _diff_pixels_in_mask(resp_s55.image, resp_swap.image, unassigned), 0
            )

            # Clear Lace's per-material reference -> Lace falls back to global ref with 0px bleed
            st_clr, _, body_clr = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_payload(
                    request_id="req-73-74-79-lace-cleared",
                    strength=0.55,
                    steps=20,
                    lace_ref=None,
                    global_ref=global_ref_stripes,
                ),
            )
            self.assertEqual(st_clr, 200)
            resp_clr = parse_generate_response(body_clr)
            self.assertEqual(resp_clr.applied_settings["per_material_reference_count"], 0)
            self.assertEqual(
                resp_clr.applied_settings["material_references_applied"]["mat_lace"],
                {"source": "global", "mode": "style", "weight": 0.55},
            )
            self.assertGreater(
                _diff_pixels_in_mask(resp_s55.image, resp_clr.image, masks["mat_lace"]), 0
            )
            for untouched in ("mat_wood", "mat_cloth", "mat_metal"):
                self.assertEqual(
                    _diff_pixels_in_mask(resp_s55.image, resp_clr.image, masks[untouched]),
                    0,
                    f"Clearing Lace reference bled into {untouched}",
                )

            # Drop global reference while keeping Lace's per-material ref ->
            # proves Metal/Wood/Cloth genuinely inherited global ref while Lace stayed isolated (0px diff)!
            st_ng, _, body_ng = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_payload(
                    request_id="req-73-74-79-lace-only-no-global",
                    strength=0.55,
                    steps=20,
                    lace_ref=lace_ref_floral,
                    global_ref=None,
                ),
            )
            self.assertEqual(st_ng, 200)
            resp_ng = parse_generate_response(body_ng)
            self.assertFalse(resp_ng.applied_settings["global_reference_applied"])
            self.assertEqual(resp_ng.applied_settings["per_material_reference_count"], 1)
            self.assertEqual(
                resp_ng.applied_settings["material_references_applied"]["mat_lace"],
                {"source": "material", "mode": "pattern", "weight": 0.8},
            )
            self.assertEqual(
                resp_ng.applied_settings["material_references_applied"]["mat_metal"]["source"],
                "none",
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_s55.image, resp_ng.image, masks["mat_lace"]), 0
            )
            for inherited_mid in ("mat_wood", "mat_cloth", "mat_metal"):
                self.assertGreater(
                    _diff_pixels_in_mask(resp_s55.image, resp_ng.image, masks[inherited_mid]), 0
                )

            # 4) Sequential post-reference text-only request has 0 residual leak (byte-for-byte!)
            st_after, _, body_after = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_payload(request_id="req-73-74-79-baseline-after", strength=0.55),
            )
            self.assertEqual(st_after, 200)
            resp_after = parse_generate_response(body_after)
            self.assertEqual(resp_after.image.pixels, resp_before.image.pixels)
            self.assertFalse(resp_after.applied_settings["reference_image_applied"])
            self.assertFalse(resp_after.applied_settings["global_reference_applied"])
            self.assertEqual(resp_after.applied_settings["per_material_reference_count"], 0)
            for mid in ("mat_lace", "mat_wood", "mat_cloth", "mat_metal"):
                self.assertEqual(
                    resp_after.applied_settings["material_references_applied"][mid]["source"],
                    "none",
                )

            # 5) Zero Base64 leakage across applied_settings and captured server logs
            _assert_no_base64_leak(
                self,
                [img_b64, ref_lace_floral_b64, ref_lace_crimson_b64, ref_global_stripes_b64],
                applied_settings=resp_s55.applied_settings,
                server_logs=logs,
            )

    def test_76_77_lasso_crop_detail_and_interior_alpha_stacked(self) -> None:
        """#76 (`crop_detail_mode=auto/force`) + #77 (`interior_alpha_mode=auto`) + Lasso stacked."""
        scene = _build_crop_and_translucency_lasso_scene()
        img: RgbaImage = scene["image"]
        masks: dict[str, bytes] = scene["masks"]
        lasso: bytes = scene["lasso"]
        w, h = img.width, img.height

        img_b64 = img.to_base64()
        lasso_b64 = mask_weights_to_rgba_image(w, h, lasso).to_base64()
        mask_b64s = {
            mid: mask_weights_to_rgba_image(w, h, mw).to_base64()
            for mid, mw in masks.items()
        }

        def _make_payload(request_id: str, crop_detail_mode: str) -> dict[str, Any]:
            return {
                "request_id": request_id,
                "layer_id": "layer_76_77_lasso",
                "edit_revision": 2,
                "mode": "finish",
                "image_png_base64": img_b64,
                "global_prompt": "clean stylized game asset illustration",
                "negative_prompt": "blurry",
                "materials": [
                    {
                        "id": "mat_lace",
                        "name": "レース",
                        "prompt": "美しいふんわりしたレース。花柄の刺繍。",
                        "color": "#DAD4CC",
                        "opacity": 1.0,
                        "mask_png_base64": mask_b64s["mat_lace"],
                    },
                    {
                        "id": "mat_glass",
                        "name": "ガラスの薬瓶",
                        "prompt": "透明な青いガラスの薬瓶",
                        "color": "#8BBFF6",
                        "opacity": 0.65,
                        "mask_png_base64": mask_b64s["mat_glass"],
                    },
                    {
                        "id": "mat_metal",
                        "name": "金属",
                        "prompt": "光沢のある金色の金属",
                        "color": "#D4AF37",
                        "opacity": 1.0,
                        "mask_png_base64": mask_b64s["mat_metal"],
                    },
                ],
                "region_mask_png_base64": lasso_b64,
                "settings": {
                    "steps": 12,
                    "strength": 0.6,
                    "guidance_scale": 7.5,
                    "seed": 42,
                    "crop_detail_mode": crop_detail_mode,
                    "interior_alpha_mode": "auto",
                },
            }

        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        with _live_gpu_server(engine) as (base_url, _runtime, logs):
            # Verify /capabilities advertises both #76 and #77 features
            st_cap, _, caps = _http_request(base_url, "GET", "/capabilities")
            self.assertEqual(st_cap, 200)
            self.assertEqual(caps["crop_detail_modes"], ["off", "auto", "force"])
            self.assertEqual(
                caps["interior_alpha_modes"],
                ["preserve", "lace_mesh", "tinted_glass", "auto"],
            )
            self.assertTrue(caps["features"]["crop_detail_refinement"])
            self.assertTrue(caps["features"]["interior_alpha_translucency"])

            outputs: dict[str, tuple[RgbaImage, dict[str, Any]]] = {}
            for cdm, exp_applied, exp_rois in (
                ("off", False, 0),
                ("auto", True, 2),   # small lace + small glass inside lasso; skips large metal
                ("force", True, 3),  # small lace + small glass + large metal inside lasso
            ):
                st, _, body = _http_request(
                    base_url,
                    "POST",
                    "/generate",
                    body=_make_payload(f"req-76-77-{cdm}", cdm),
                )
                self.assertEqual(st, 200, f"crop_detail_mode={cdm} failed: {body}")
                out_img = _assert_valid_8bit_rgba_png(self, body["image_png_base64"], w, h)
                resp = parse_generate_response(body)
                aset = resp.applied_settings
                outputs[cdm] = (out_img, aset)

                # Accurate telemetry for BOTH crop_detail_* and interior_alpha_*
                self.assertEqual(aset["crop_detail_mode"], cdm)
                self.assertEqual(aset["crop_detail_applied"], exp_applied)
                self.assertEqual(aset["crop_detail_rois_processed"], exp_rois)
                self.assertEqual(aset["interior_alpha_mode"], "auto")
                self.assertTrue(aset["interior_alpha_applied"])
                self.assertEqual(
                    aset["material_interior_alpha_modes"],
                    {
                        "mat_lace": "lace_mesh",
                        "mat_glass": "tinted_glass",
                        "mat_metal": "preserve",
                    },
                )
                self.assertFalse(aset["alpha_preserved"])
                self.assertTrue(aset["region_mask_applied"])

                # Strictly 0px change outside lasso (including outside lace, glass, metal patches)
                self.assertEqual(_diff_pixels_outside_mask(img, out_img, lasso), 0)
                # Canonical (0,0,0,0) transparent pixels everywhere
                self.assertEqual(_count_invalid_transparent_pixels(out_img), 0)

                # Lace openwork holes stay genuinely carved inside lasso under both off
                # and crop_detail-resampled modes (all hole pixels A < 128, with central
                # hole cores at A == 0), while threads remain solid (A >= 220).
                hole_alphas = [out_img.get_pixel(x, y)[3] for x, y in scene["lace_in_holes"]]
                self.assertEqual(
                    sum(1 for a in hole_alphas if a < 128),
                    len(scene["lace_in_holes"]),
                )
                self.assertGreaterEqual(sum(1 for a in hole_alphas if a == 0), 12)
                solid_threads = sum(
                    1 for x, y in scene["lace_in_threads"] if out_img.get_pixel(x, y)[3] >= 220
                )
                self.assertGreater(solid_threads, int(len(scene["lace_in_threads"]) * 0.85))

                # Glass vial interior translucent (0 < A < 255) while dark rim & specular stay high alpha
                glass_semi = sum(
                    1
                    for x, y in scene["glass_in_interior"]
                    if 0 < out_img.get_pixel(x, y)[3] < 255
                )
                self.assertEqual(glass_semi, len(scene["glass_in_interior"]))
                for x, y in scene["glass_in_specular"]:
                    self.assertGreaterEqual(out_img.get_pixel(x, y)[3], 210)
                for x, y in scene["glass_in_rim"]:
                    self.assertGreaterEqual(out_img.get_pixel(x, y)[3], 160)

                # Opaque metal keeps exact input alpha (including A=180 left edge), 0 unintended holes
                metal_alpha_diffs = sum(
                    1
                    for idx, mw in enumerate(masks["mat_metal"])
                    if mw > 0 and out_img.pixels[idx * 4 + 3] != img.pixels[idx * 4 + 3]
                )
                self.assertEqual(metal_alpha_diffs, 0)

                # Multi-background fringe check confirms 0 transparent bleed
                fringe = check_multi_background_fringe(
                    out_img,
                    backgrounds=((255, 255, 255), (0, 0, 0), (17, 24, 39), (34, 197, 94)),
                )
                self.assertEqual(fringe["max_transparent_bleed"], 0)

            # Cross-mode isolation: auto refines lace & glass ONLY (0px change on large metal vs off);
            # force refines all 3; straight-alpha is byte-for-byte preserved across off/auto/force.
            img_off = outputs["off"][0]
            img_auto = outputs["auto"][0]
            img_force = outputs["force"][0]

            lace_in_lasso = bytes(a & b for a, b in zip(masks["mat_lace"], lasso))
            glass_in_lasso = bytes(a & b for a, b in zip(masks["mat_glass"], lasso))
            metal_in_lasso = bytes(a & b for a, b in zip(masks["mat_metal"], lasso))

            self.assertGreater(_diff_pixels_in_mask(img_off, img_auto, lace_in_lasso), 0)
            self.assertGreater(_diff_pixels_in_mask(img_off, img_auto, glass_in_lasso), 0)
            self.assertEqual(_diff_pixels_in_mask(img_off, img_auto, metal_in_lasso), 0)

            self.assertGreater(_diff_pixels_in_mask(img_off, img_force, lace_in_lasso), 0)
            self.assertGreater(_diff_pixels_in_mask(img_off, img_force, glass_in_lasso), 0)
            self.assertGreater(_diff_pixels_in_mask(img_off, img_force, metal_in_lasso), 0)

            # Under the PR #207 execution order (crop_detail -> interior_alpha), crop_detail
            # refines straight-alpha input for small lace & glass before interior translucency
            # is carved, so lace pores & glass interior have enhanced detail while auto vs force
            # share identical refined alpha for lace/glass; opaque metal keeps exact input alpha (0 diffs).
            self.assertEqual(img_auto.pixels[3::4], img_force.pixels[3::4])
            metal_alpha_diffs_auto = sum(
                1
                for idx, mw in enumerate(masks["mat_metal"])
                if mw > 0 and img_off.pixels[idx * 4 + 3] != img_auto.pixels[idx * 4 + 3]
            )
            self.assertEqual(metal_alpha_diffs_auto, 0)

            # Verify interior_alpha_mode="preserve" + crop_detail_mode="auto" + Lasso keeps exact input alpha
            preserve_payload = _make_payload("req-76-auto-77-preserve", "auto")
            preserve_payload["settings"]["interior_alpha_mode"] = "preserve"
            st_pr, _, body_pr = _http_request(base_url, "POST", "/generate", body=preserve_payload)
            self.assertEqual(st_pr, 200)
            img_pr = _assert_valid_8bit_rgba_png(self, body_pr["image_png_base64"], w, h)
            self.assertEqual(img_pr.pixels[3::4], img.pixels[3::4])
            self.assertEqual(_diff_pixels_outside_mask(img, img_pr, lasso), 0)
            self.assertTrue(body_pr["applied_settings"]["crop_detail_applied"])
            self.assertEqual(body_pr["applied_settings"]["crop_detail_rois_processed"], 2)
            self.assertFalse(body_pr["applied_settings"]["interior_alpha_applied"])
            self.assertTrue(body_pr["applied_settings"]["alpha_preserved"])

            _assert_no_base64_leak(
                self,
                [img_b64, lasso_b64, *mask_b64s.values()],
                applied_settings=outputs["force"][1],
                server_logs=logs,
            )

    def test_86_73_79_lasso_layout_guided_negation_ref_fallback_and_log_hygiene(
        self,
    ) -> None:
        """#86 (`layout_guided`) + #73 (JP blank-prompt name fallback + negation) + #79 (per-mat ref + None sibling fallback) + Lasso."""
        canvas, masks, lasso = _build_layout_guided_lasso_scene()
        w, h = canvas.width, canvas.height
        canvas_b64 = canvas.to_base64()
        lasso_b64 = mask_weights_to_rgba_image(w, h, lasso).to_base64()
        mask_b64s = {
            mid: mask_weights_to_rgba_image(w, h, mw).to_base64()
            for mid, mw in masks.items()
        }
        ref_floral_b64 = _make_pattern_ref_b64("floral", size=64)
        ref_crimson_b64 = _make_pattern_ref_b64("crimson_grid", size=64)
        ref_global_stripes_b64 = _make_pattern_ref_b64("vertical_stripes", size=64)

        def _make_payload(
            *,
            request_id: str,
            mode: str = "finish",
            potion_ref: dict[str, Any] | None = None,
            crystal_ref: dict[str, Any] | None = None,
            global_ref: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "request_id": request_id,
                "layer_id": "layer_86_73_79_lasso",
                "edit_revision": 3,
                "mode": mode,
                "image_png_base64": canvas_b64,
                "global_prompt": "",
                "negative_prompt": "blurry",
                "materials": [
                    {
                        "id": "mat_potion",
                        "name": "模様のない丸いガラスの薬瓶",
                        "prompt": "",  # Blank prompt -> JP name fallback + negation + object-shape enrichment!
                        "color": "#7DC3EB",
                        "opacity": 1.0,
                        "mask_png_base64": mask_b64s["mat_potion"],
                        "reference": potion_ref,
                    },
                    {
                        "id": "mat_crystal",
                        "name": "六角柱の水晶",
                        "prompt": "",  # Blank prompt -> JP name fallback!
                        "color": "#7DC3EB",  # Identical color to mat_potion -> separated strictly by material.id
                        "opacity": 1.0,
                        "mask_png_base64": mask_b64s["mat_crystal"],
                        "reference": crystal_ref,  # Explicit None -> falls back cleanly to global reference!
                    },
                    {
                        "id": "mat_outside",
                        "name": "金色の金属飾り",
                        "prompt": "",
                        "color": "#D2A050",
                        "opacity": 1.0,
                        "mask_png_base64": mask_b64s["mat_outside"],
                    },
                ],
                "region_mask_png_base64": lasso_b64,
                "settings": {
                    "steps": 12 if mode == "finish" else 6,
                    "strength": 0.6,
                    "guidance_scale": 7.5 if mode == "finish" else 1.5,
                    "seed": 42,
                    "synthesis_mode": "layout_guided",
                    "crop_detail_mode": "force",  # Suppressed cleanly when synthesis_mode == layout_guided
                },
            }
            if global_ref is not None:
                payload["reference_image"] = global_ref
            return payload

        potion_ref_floral = {
            "image_png_base64": ref_floral_b64,
            "mode": "pattern",
            "weight": 0.75,
        }
        global_ref_stripes = {
            "image_png_base64": ref_global_stripes_b64,
            "mode": "style",
            "weight": 0.6,
        }

        # Verify PR #132 plan invariants directly on the exact parsed request
        caps = default_mock_capabilities(server_kind="gpu", mock_fault_injection=False)
        p_main = _make_payload(
            request_id="req-86-main-1",
            potion_ref=potion_ref_floral,
            crystal_ref=None,
            global_ref=global_ref_stripes,
        )
        parsed_req = parse_generate_request(p_main, caps)
        obj_plan = build_object_synthesis_plan_from_request(parsed_req)
        self.assertEqual([it.material_id for it in obj_plan.items], ["mat_potion", "mat_crystal"])
        it_potion = obj_plan.get_item("mat_potion")
        it_crystal = obj_plan.get_item("mat_crystal")
        assert it_potion is not None and it_crystal is not None
        self.assertEqual(it_potion.prompt_source, "name")
        self.assertEqual(it_crystal.prompt_source, "name")
        for hint in ("patterned", "floral pattern", "printed pattern", "embroidery", "lace"):
            self.assertIn(hint, it_potion.negative_prompt)
            self.assertNotIn(hint, it_crystal.negative_prompt)
        self.assertIsNotNone(it_potion.reference_image)
        self.assertEqual(it_potion.reference_image.mode, "pattern")
        self.assertIsNotNone(it_crystal.reference_image)
        self.assertEqual(it_crystal.reference_image.mode, "style")

        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        with _live_gpu_server(engine) as (base_url, _runtime, logs):
            # 1) Live HTTP POST /generate exercising PR #127 + PR #132 end-to-end
            st1, _, body1 = _http_request(base_url, "POST", "/generate", body=p_main)
            self.assertEqual(st1, 200, f"Layout-guided combined failed: {body1}")
            img1 = _assert_valid_8bit_rgba_png(self, body1["image_png_base64"], w, h)
            resp1 = parse_generate_response(body1)
            aset1 = resp1.applied_settings

            self.assertEqual(aset1["synthesis_mode"], "layout_guided")
            self.assertTrue(aset1["layout_guided_applied"])
            self.assertEqual(aset1["layout_object_count"], 2)
            self.assertEqual(aset1["regional_conditioning_strategy"], "layout_guided_per_object")
            self.assertFalse(aset1["crop_detail_applied"])
            self.assertEqual(aset1["crop_detail_rois_processed"], 0)
            self.assertTrue(aset1["region_mask_applied"])

            fps1 = aset1["layout_fingerprints"]
            self.assertEqual(sorted(fps1.keys()), ["mat_crystal", "mat_potion"])
            for fp in fps1.values():
                self.assertEqual(len(fp), 64)
                int(fp, 16)  # Valid hex SHA-256

            # JP blank-prompt name fallback + object shape enrichment + negation hints
            self.assertTrue(aset1["prompt_i18n"]["materials"]["mat_potion"]["used_name_fallback"])
            self.assertTrue(aset1["prompt_i18n"]["materials"]["mat_crystal"]["used_name_fallback"])
            p_potion = aset1["material_prompts_applied"]["mat_potion"]
            p_crystal = aset1["material_prompts_applied"]["mat_crystal"]
            self.assertFalse(contains_japanese(p_potion))
            self.assertFalse(contains_japanese(p_crystal))
            self.assertIn("potion bottle", p_potion.lower())
            self.assertIn("unpatterned", p_potion.lower())
            self.assertIn("glass", p_potion.lower())
            self.assertIn("hexagonal", p_crystal.lower())
            self.assertIn("crystal", p_crystal.lower())
            for hint in ("patterned", "floral pattern", "printed pattern", "embroidery", "lace"):
                self.assertIn(hint, aset1["prompt_i18n"]["materials"]["mat_potion"]["negative_hints"])
                self.assertIn(hint, aset1["material_negative_prompts_applied"]["mat_potion"])
                self.assertNotIn(hint, aset1["material_negative_prompts_applied"]["mat_crystal"])

            # Per-material ref on mat_potion + None sibling fallback to global ref on mat_crystal
            self.assertTrue(aset1["reference_image_applied"])
            self.assertTrue(aset1["global_reference_applied"])
            self.assertEqual(aset1["per_material_reference_count"], 1)
            self.assertEqual(
                aset1["material_references_applied"]["mat_potion"],
                {"source": "material", "mode": "pattern", "weight": 0.75},
            )
            self.assertEqual(
                aset1["material_references_applied"]["mat_crystal"],
                {"source": "global", "mode": "style", "weight": 0.6},
            )

            # Strictly 0px outside-lasso diff (including mat_outside!)
            self.assertEqual(_diff_pixels_outside_mask(canvas, img1, lasso), 0)
            self.assertEqual(_diff_pixels_in_mask(canvas, img1, masks["mat_outside"]), 0)
            # Protruding cork/neck above mat_potion's rough circle (cy=98, r=18 -> top at y=80; y=73 outside)
            self.assertEqual(canvas.get_pixel(38, 73)[3], 0)
            self.assertEqual(img1.get_pixel(38, 73)[3], 255)

            # 2) Determinism: repeated finish call AND preview call yield identical fingerprints
            st1_rep, _, body1_rep = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_payload(
                    request_id="req-86-main-repeat",
                    mode="finish",
                    potion_ref=potion_ref_floral,
                    crystal_ref=None,
                    global_ref=global_ref_stripes,
                ),
            )
            self.assertEqual(st1_rep, 200)
            resp1_rep = parse_generate_response(body1_rep)
            self.assertEqual(resp1_rep.applied_settings["layout_fingerprints"], fps1)
            self.assertEqual(resp1_rep.image.pixels, img1.pixels)

            st_prev, _, body_prev = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_payload(
                    request_id="req-86-preview",
                    mode="preview",
                    potion_ref=potion_ref_floral,
                    crystal_ref=None,
                    global_ref=global_ref_stripes,
                ),
            )
            self.assertEqual(st_prev, 200)
            self.assertEqual(body_prev["applied_settings"]["layout_fingerprints"], fps1)

            # 3) Swap ONLY mat_potion per-material ref -> mat_crystal fingerprint & pixels untouched (0px bleed!)
            st_swap, _, body_swap = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_payload(
                    request_id="req-86-potion-ref-swap",
                    potion_ref={
                        "image_png_base64": ref_crimson_b64,
                        "mode": "texture",
                        "weight": 0.85,
                    },
                    crystal_ref=None,
                    global_ref=global_ref_stripes,
                ),
            )
            self.assertEqual(st_swap, 200)
            resp_swap = parse_generate_response(body_swap)
            self.assertNotEqual(
                resp_swap.applied_settings["layout_fingerprints"]["mat_potion"],
                fps1["mat_potion"],
            )
            self.assertEqual(
                resp_swap.applied_settings["layout_fingerprints"]["mat_crystal"],
                fps1["mat_crystal"],
            )
            self.assertGreater(
                _diff_pixels_in_mask(img1, resp_swap.image, masks["mat_potion"]), 20
            )
            self.assertEqual(
                _diff_pixels_in_mask(img1, resp_swap.image, masks["mat_crystal"]), 0
            )
            self.assertEqual(_diff_pixels_outside_mask(canvas, resp_swap.image, lasso), 0)

            # 4) Drop global_reference while keeping mat_potion per-material ref ->
            #    proves mat_crystal genuinely fell back to global_reference in request #1!
            st_noglb, _, body_noglb = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_payload(
                    request_id="req-86-no-global-ref",
                    potion_ref=potion_ref_floral,
                    crystal_ref=None,
                    global_ref=None,
                ),
            )
            self.assertEqual(st_noglb, 200)
            resp_noglb = parse_generate_response(body_noglb)
            self.assertEqual(
                resp_noglb.applied_settings["material_references_applied"]["mat_crystal"]["source"],
                "none",
            )
            self.assertEqual(
                resp_noglb.applied_settings["material_references_applied"]["mat_potion"]["source"],
                "material",
            )
            self.assertGreater(
                _diff_pixels_in_mask(img1, resp_noglb.image, masks["mat_crystal"]), 20
            )
            self.assertEqual(
                _diff_pixels_in_mask(img1, resp_noglb.image, masks["mat_potion"]), 0
            )

            # 5) Zero Base64 leakage AND zero raw JP prompt leakage in server logs & applied_settings
            _assert_no_base64_leak(
                self,
                [
                    canvas_b64,
                    lasso_b64,
                    ref_floral_b64,
                    ref_crimson_b64,
                    ref_global_stripes_b64,
                    *mask_b64s.values(),
                ],
                applied_settings=aset1,
                server_logs=logs,
            )
            joined_logs = "\n".join(logs)
            self.assertNotIn("模様のない丸いガラスの薬瓶", joined_logs)
            self.assertNotIn("六角柱の水晶", joined_logs)

    def test_70_diffusers_silhouette_refine_stacked_with_73_74_76_77_79_86_over_http(
        self,
    ) -> None:
        """#70 (`silhouette_mode=refine`) stacked with #73/#74/#76/#77/#79 and #86 over live HTTP (mocked CUDA)."""
        fake_torch, fake_diffusers, fake_pil, state = _build_mock_cuda_stack()
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                silhouette_mode="refine",
            ),
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )

        scene = _build_crop_and_translucency_lasso_scene()
        img: RgbaImage = scene["image"]
        masks: dict[str, bytes] = scene["masks"]
        lasso: bytes = scene["lasso"]
        w, h = img.width, img.height
        ref_floral_b64 = _make_pattern_ref_b64("floral", size=64)
        ref_global_b64 = _make_pattern_ref_b64("vertical_stripes", size=64)

        with _live_gpu_server(engine) as (base_url, _runtime, logs):
            # A) #70 refine + #73 + #74 + #76 auto + #77 auto + #79 per-mat/global ref + Lasso
            payload_a = {
                "request_id": "req-diffusers-70-79-stack",
                "layer_id": "layer_diff_a",
                "edit_revision": 1,
                "mode": "finish",
                "image_png_base64": img.to_base64(),
                "global_prompt": "",
                "negative_prompt": "blurry",
                "materials": [
                    {
                        "id": "mat_lace",
                        "name": "レース",
                        "prompt": "美しいふんわりしたレース。花柄の刺繍。",
                        "color": "#DAD4CC",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_lace"]).to_base64(),
                        "reference": {
                            "image_png_base64": ref_floral_b64,
                            "mode": "pattern",
                            "weight": 0.8,
                        },
                    },
                    {
                        "id": "mat_glass",
                        "name": "透明な青いガラスの薬瓶",
                        "prompt": "",
                        "color": "#8BBFF6",
                        "opacity": 0.65,
                        "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_glass"]).to_base64(),
                    },
                    {
                        "id": "mat_metal",
                        "name": "金属",
                        "prompt": "光沢のある金色の金属",
                        "color": "#D4AF37",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_metal"]).to_base64(),
                    },
                ],
                "region_mask_png_base64": mask_weights_to_rgba_image(w, h, lasso).to_base64(),
                "reference_image": {
                    "image_png_base64": ref_global_b64,
                    "mode": "style",
                    "weight": 0.55,
                },
                "settings": {
                    "steps": 20,
                    "strength": 0.55,
                    "guidance_scale": 7.5,
                    "seed": 42,
                    "crop_detail_mode": "auto",
                    "interior_alpha_mode": "auto",
                },
            }
            st_a, _, body_a = _http_request(base_url, "POST", "/generate", body=payload_a)
            self.assertEqual(st_a, 200, f"Diffusers #70-#79 stack failed: {body_a}")
            out_a = _assert_valid_8bit_rgba_png(self, body_a["image_png_base64"], w, h)
            aset_a = body_a["applied_settings"]

            self.assertEqual(aset_a["silhouette_mode"], "refine")
            self.assertEqual(aset_a["effective_steps"], 11)
            self.assertTrue(aset_a["crop_detail_applied"])
            self.assertEqual(aset_a["crop_detail_rois_processed"], 2)
            self.assertTrue(aset_a["interior_alpha_applied"])
            self.assertEqual(aset_a["model_load_count"], 1)
            self.assertEqual(state["from_pretrained_calls"], 1)
            self.assertEqual(_diff_pixels_outside_mask(img, out_a, lasso), 0)
            self.assertFalse(state["ip_adapter_loaded"])
            self.assertEqual(state["load_ip_adapter_count"], state["unload_ip_adapter_count"])
            self.assertGreater(state["load_ip_adapter_count"], 0)

            # B) #86 layout_guided + #73 negation/name fallback + #79 ref fallback on Diffusers over HTTP
            state["pipe_calls"].clear()
            lg_canvas, lg_masks, lg_lasso = _build_layout_guided_lasso_scene()
            lw, lh = lg_canvas.width, lg_canvas.height
            payload_b = {
                "request_id": "req-diffusers-86-pr132",
                "layer_id": "layer_diff_b",
                "edit_revision": 2,
                "mode": "finish",
                "image_png_base64": lg_canvas.to_base64(),
                "global_prompt": "",
                "negative_prompt": "blurry",
                "materials": [
                    {
                        "id": "mat_potion",
                        "name": "模様のない丸いガラスの薬瓶",
                        "prompt": "",
                        "color": "#7DC3EB",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(lw, lh, lg_masks["mat_potion"]).to_base64(),
                        "reference": {
                            "image_png_base64": ref_floral_b64,
                            "mode": "pattern",
                            "weight": 0.75,
                        },
                    },
                    {
                        "id": "mat_crystal",
                        "name": "六角柱の水晶",
                        "prompt": "",
                        "color": "#7DC3EB",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(lw, lh, lg_masks["mat_crystal"]).to_base64(),
                        "reference": None,
                    },
                    {
                        "id": "mat_outside",
                        "name": "金色の金属飾り",
                        "prompt": "",
                        "color": "#D2A050",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(lw, lh, lg_masks["mat_outside"]).to_base64(),
                    },
                ],
                "region_mask_png_base64": mask_weights_to_rgba_image(lw, lh, lg_lasso).to_base64(),
                "reference_image": {
                    "image_png_base64": ref_global_b64,
                    "mode": "style",
                    "weight": 0.6,
                },
                "settings": {
                    "steps": 12,
                    "strength": 0.6,
                    "guidance_scale": 7.5,
                    "seed": 42,
                    "synthesis_mode": "layout_guided",
                },
            }
            st_b, _, body_b = _http_request(base_url, "POST", "/generate", body=payload_b)
            self.assertEqual(st_b, 200, f"Diffusers #86 stack failed: {body_b}")
            out_b = _assert_valid_8bit_rgba_png(self, body_b["image_png_base64"], lw, lh)
            aset_b = body_b["applied_settings"]

            self.assertTrue(aset_b["layout_guided_applied"])
            self.assertEqual(aset_b["layout_object_count"], 2)
            self.assertEqual(_diff_pixels_outside_mask(lg_canvas, out_b, lg_lasso), 0)
            self.assertEqual(len(state["pipe_calls"]), 2)

            call_potion, call_crystal = state["pipe_calls"]
            # Actual pipeline calls received PR #132 negation hints & distinct per-mat vs global refs
            self.assertIn("potion bottle", call_potion["prompt"].lower())
            self.assertIn("patterned", (call_potion["negative_prompt"] or "").lower())
            self.assertIn("floral pattern", (call_potion["negative_prompt"] or "").lower())
            self.assertIn("hexagonal", call_crystal["prompt"].lower())
            self.assertNotIn("floral pattern", (call_crystal["negative_prompt"] or "").lower())
            self.assertIsNotNone(call_potion["ref_digest"])
            self.assertIsNotNone(call_crystal["ref_digest"])
            self.assertNotEqual(call_potion["ref_digest"], call_crystal["ref_digest"])
            # Strict try/finally IP-Adapter teardown after every pass & single resident model
            self.assertFalse(state["ip_adapter_loaded"])
            self.assertEqual(state["load_ip_adapter_count"], state["unload_ip_adapter_count"])
            self.assertEqual(state["from_pretrained_calls"], 1)

            _assert_no_base64_leak(
                self,
                [ref_floral_b64, ref_global_b64],
                applied_settings=aset_b,
                server_logs=logs,
            )

    def test_error_protocol_boundaries_and_midflight_cancel_never_wedge_queue(self) -> None:
        """Invalid modes (422/400) and mid-flight cancel under layout_guided & crop_detail (409) never wedge FIFO queue."""
        scene = _build_crop_and_translucency_lasso_scene()
        img: RgbaImage = scene["image"]
        masks: dict[str, bytes] = scene["masks"]
        lasso: bytes = scene["lasso"]
        w, h = img.width, img.height
        img_b64 = img.to_base64()
        lasso_b64 = mask_weights_to_rgba_image(w, h, lasso).to_base64()
        mask_b64s = {
            mid: mask_weights_to_rgba_image(w, h, mw).to_base64()
            for mid, mw in masks.items()
        }
        ref_b64 = _make_pattern_ref_b64("floral", size=64)
        non_rgba_b64 = _make_rgb_png_base64(32, 32)

        def _base_payload(
            request_id: str,
            *,
            steps: int = 12,
            strength: float = 0.6,
            crop_detail_mode: Any = "off",
            synthesis_mode: Any = "standard",
            interior_alpha_mode: Any = "preserve",
            lace_ref: Any = None,
        ) -> dict[str, Any]:
            mat_lace: dict[str, Any] = {
                "id": "mat_lace",
                "name": "レース",
                "prompt": "美しいふんわりしたレース。花柄の刺繍。",
                "color": "#DAD4CC",
                "opacity": 1.0,
                "mask_png_base64": mask_b64s["mat_lace"],
            }
            if lace_ref is not None:
                mat_lace["reference"] = lace_ref
            return {
                "request_id": request_id,
                "layer_id": "layer_err_cancel",
                "edit_revision": 1,
                "mode": "finish",
                "image_png_base64": img_b64,
                "global_prompt": "clean stylized game asset illustration",
                "negative_prompt": "blurry",
                "materials": [
                    mat_lace,
                    {
                        "id": "mat_glass",
                        "name": "ガラスの薬瓶",
                        "prompt": "透明な青いガラスの薬瓶",
                        "color": "#8BBFF6",
                        "opacity": 0.65,
                        "mask_png_base64": mask_b64s["mat_glass"],
                    },
                    {
                        "id": "mat_metal",
                        "name": "金属",
                        "prompt": "光沢のある金色の金属",
                        "color": "#D4AF37",
                        "opacity": 1.0,
                        "mask_png_base64": mask_b64s["mat_metal"],
                    },
                ],
                "region_mask_png_base64": lasso_b64,
                "settings": {
                    "steps": steps,
                    "strength": strength,
                    "guidance_scale": 7.5,
                    "seed": 42,
                    "crop_detail_mode": crop_detail_mode,
                    "synthesis_mode": synthesis_mode,
                    "interior_alpha_mode": interior_alpha_mode,
                },
            }

        engine = StubInferenceEngine(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                stub_step_delay_ms=30,
            )
        )
        with _live_gpu_server(engine) as (base_url, _runtime, logs):
            # 1) Protocol validation errors -> exact HTTP 422 / 400 with zero Base64 leakage
            invalid_422_cases: list[tuple[str, dict[str, Any], str, list[str]]] = [
                (
                    "err-invalid-crop-detail",
                    _base_payload("err-invalid-crop-detail", crop_detail_mode="ultra"),
                    "settings.crop_detail_mode",
                    ["off", "auto", "force"],
                ),
                (
                    "err-invalid-synthesis",
                    _base_payload("err-invalid-synthesis", synthesis_mode="hybrid"),
                    "settings.synthesis_mode",
                    ["standard", "layout_guided"],
                ),
                (
                    "err-invalid-interior-alpha",
                    _base_payload("err-invalid-interior-alpha", interior_alpha_mode="frosted_glass"),
                    "settings.interior_alpha_mode",
                    ["preserve", "lace_mesh", "tinted_glass", "auto"],
                ),
                (
                    "err-invalid-mat-ref-mode",
                    _base_payload(
                        "err-invalid-mat-ref-mode",
                        lace_ref={
                            "image_png_base64": ref_b64,
                            "mode": "palette",
                            "weight": 0.7,
                        },
                    ),
                    "materials[mat_lace].reference_image.mode",
                    ["pattern", "style", "texture"],
                ),
            ]
            for req_id, payload, expected_field, expected_modes in invalid_422_cases:
                st, _, err_body = _http_request(base_url, "POST", "/generate", body=payload)
                self.assertEqual(st, 422, f"{req_id} expected 422, got {st}: {err_body}")
                self.assertEqual(err_body["error_code"], "UNSUPPORTED_SETTING")
                self.assertEqual(err_body["request_id"], req_id)
                self.assertEqual(err_body["details"]["field"], expected_field)
                self.assertEqual(err_body["details"]["supported_modes"], expected_modes)
                _assert_no_base64_leak(
                    self, [img_b64, ref_b64], error_body=err_body, server_logs=logs
                )

            # Out-of-range per-material ref weight -> 422; data-URI -> 400; non-RGBA RGB PNG -> 400
            st_w, _, err_w = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_base_payload(
                    "err-bad-ref-weight",
                    lace_ref={"image_png_base64": ref_b64, "mode": "texture", "weight": 1.5},
                ),
            )
            self.assertEqual(st_w, 422)
            self.assertEqual(err_w["error_code"], "UNSUPPORTED_SETTING")

            st_uri, _, err_uri = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_base_payload(
                    "err-data-uri-ref",
                    lace_ref={
                        "image_png_base64": f"data:image/png;base64,{ref_b64}",
                        "mode": "texture",
                        "weight": 0.5,
                    },
                ),
            )
            self.assertEqual(st_uri, 400)
            self.assertEqual(err_uri["error_code"], "INVALID_BASE64")
            _assert_no_base64_leak(self, [ref_b64], error_body=err_uri, server_logs=logs)

            st_rgb, _, err_rgb = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_base_payload(
                    "err-rgb-non-rgba-ref",
                    lace_ref={
                        "image_png_base64": non_rgba_b64,
                        "mode": "style",
                        "weight": 0.5,
                    },
                ),
            )
            self.assertEqual(st_rgb, 400)
            self.assertEqual(err_rgb["error_code"], "INVALID_PNG")
            _assert_no_base64_leak(self, [non_rgba_b64], error_body=err_rgb, server_logs=logs)

            # 2) Mid-flight /jobs/{request_id}/cancel under `layout_guided` while a follow-up job is queued
            lg_cancel_id = "cancel-running-layout-guided"
            lg_followup_id = "followup-after-layout-cancel"
            res_lg_cancel: dict[str, Any] = {}
            res_lg_followup: dict[str, Any] = {}

            def _run_req(payload: dict[str, Any], out: dict[str, Any]) -> None:
                st, _, body = _http_request(base_url, "POST", "/generate", body=payload, timeout=20.0)
                out["status"] = st
                out["body"] = body

            th_lg = threading.Thread(
                target=_run_req,
                args=(
                    _base_payload(
                        lg_cancel_id,
                        steps=28,
                        strength=1.0,
                        synthesis_mode="layout_guided",
                    ),
                    res_lg_cancel,
                ),
            )
            th_lg.start()
            _wait_for_health(base_url, lambda b: b.get("status") == "busy" and b.get("active_jobs") == 1)

            # Duplicate active request_id while running -> 409 DUPLICATE_REQUEST_ID
            st_dup, _, err_dup = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_base_payload(lg_cancel_id, steps=10, strength=0.5),
            )
            self.assertEqual(st_dup, 409)
            self.assertEqual(err_dup["error_code"], "DUPLICATE_REQUEST_ID")

            # Enqueue healthy follow-up behind running layout_guided job
            th_follow = threading.Thread(
                target=_run_req,
                args=(
                    _base_payload(
                        lg_followup_id,
                        steps=10,
                        strength=0.1,
                        synthesis_mode="layout_guided",
                    ),
                    res_lg_followup,
                ),
            )
            th_follow.start()
            _wait_for_health(base_url, lambda b: b.get("queued_jobs") == 1)

            # Cancel running layout_guided job -> 200 cancel ack + 409 JOB_CANCELLED on /generate
            st_c1, _, body_c1 = _http_request(base_url, "POST", f"/jobs/{lg_cancel_id}/cancel", body={})
            self.assertEqual(st_c1, 200)
            self.assertTrue(body_c1["cancelled"])
            self.assertEqual(body_c1["previous_state"], "running")

            th_lg.join(timeout=10.0)
            th_follow.join(timeout=10.0)
            self.assertFalse(th_lg.is_alive())
            self.assertFalse(th_follow.is_alive())

            self.assertEqual(res_lg_cancel["status"], 409)
            self.assertEqual(res_lg_cancel["body"]["error_code"], "JOB_CANCELLED")
            self.assertEqual(res_lg_cancel["body"]["details"]["cancelled_from"], "running")
            self.assertEqual(res_lg_cancel["body"]["request_id"], lg_cancel_id)

            # Queued follow-up job ran cleanly without FIFO queue wedging!
            self.assertEqual(res_lg_followup["status"], 200)
            self.assertTrue(res_lg_followup["body"]["applied_settings"]["layout_guided_applied"])

            # Cancelling an already-finished job -> 409 JOB_ALREADY_FINISHED; unknown -> 404 JOB_NOT_FOUND
            st_fin, _, err_fin = _http_request(
                base_url, "POST", f"/jobs/{lg_followup_id}/cancel", body={}
            )
            self.assertEqual(st_fin, 409)
            self.assertEqual(err_fin["error_code"], "JOB_ALREADY_FINISHED")

            st_unk, _, err_unk = _http_request(
                base_url, "POST", "/jobs/nonexistent-job-id/cancel", body={}
            )
            self.assertEqual(st_unk, 404)
            self.assertEqual(err_unk["error_code"], "JOB_NOT_FOUND")

            # 3) Mid-flight /jobs/{request_id}/cancel under `crop_detail` (running + queued cancel)
            cd_running_id = "cancel-running-crop-detail"
            cd_queued_id = "cancel-queued-crop-detail"
            res_cd_run: dict[str, Any] = {}
            res_cd_q: dict[str, Any] = {}

            th_cd_run = threading.Thread(
                target=_run_req,
                args=(
                    _base_payload(
                        cd_running_id,
                        steps=28,
                        strength=1.0,
                        crop_detail_mode="force",
                        interior_alpha_mode="auto",
                    ),
                    res_cd_run,
                ),
            )
            th_cd_run.start()
            _wait_for_health(base_url, lambda b: b.get("status") == "busy" and b.get("active_jobs") == 1)

            th_cd_q = threading.Thread(
                target=_run_req,
                args=(
                    _base_payload(
                        cd_queued_id,
                        steps=12,
                        strength=0.5,
                        crop_detail_mode="auto",
                        interior_alpha_mode="auto",
                    ),
                    res_cd_q,
                ),
            )
            th_cd_q.start()
            _wait_for_health(base_url, lambda b: b.get("queued_jobs") == 1)

            # Cancel queued job first -> 200 ack (previous_state=queued) + 409 JOB_CANCELLED
            st_cq, _, body_cq = _http_request(base_url, "POST", f"/jobs/{cd_queued_id}/cancel", body={})
            self.assertEqual(st_cq, 200)
            self.assertTrue(body_cq["cancelled"])
            self.assertEqual(body_cq["previous_state"], "queued")

            # Cancel running crop_detail job -> 200 ack (previous_state=running) + 409 JOB_CANCELLED
            st_cr, _, body_cr = _http_request(
                base_url, "POST", f"/jobs/{cd_running_id}/cancel", body={}
            )
            self.assertEqual(st_cr, 200)
            self.assertTrue(body_cr["cancelled"])
            self.assertEqual(body_cr["previous_state"], "running")

            th_cd_q.join(timeout=10.0)
            th_cd_run.join(timeout=10.0)
            self.assertFalse(th_cd_q.is_alive())
            self.assertFalse(th_cd_run.is_alive())

            self.assertEqual(res_cd_q["status"], 409)
            self.assertEqual(res_cd_q["body"]["error_code"], "JOB_CANCELLED")
            self.assertEqual(res_cd_q["body"]["details"]["cancelled_from"], "queued")

            self.assertEqual(res_cd_run["status"], 409)
            self.assertEqual(res_cd_run["body"]["error_code"], "JOB_CANCELLED")
            self.assertEqual(res_cd_run["body"]["details"]["cancelled_from"], "running")

            # 4) Subsequent stacked request succeeds cleanly & /health returns ready/0 active/0 queued
            st_ok, _, body_ok = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_base_payload(
                    "healthy-after-all-errors-and-cancels",
                    steps=10,
                    strength=0.1,
                    crop_detail_mode="auto",
                    interior_alpha_mode="auto",
                ),
            )
            self.assertEqual(st_ok, 200, f"Post-cancel recovery failed: {body_ok}")
            out_ok = _assert_valid_8bit_rgba_png(self, body_ok["image_png_base64"], w, h)
            self.assertEqual(_diff_pixels_outside_mask(img, out_ok, lasso), 0)
            self.assertTrue(body_ok["applied_settings"]["crop_detail_applied"])
            self.assertTrue(body_ok["applied_settings"]["interior_alpha_applied"])

            st_h, _, health = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["status"], "ready")
            self.assertEqual(health["active_jobs"], 0)
            self.assertEqual(health["queued_jobs"], 0)
            self.assertEqual(health["model_load_count"], 1)

            _assert_no_base64_leak(
                self,
                [img_b64, lasso_b64, ref_b64, non_rgba_b64],
                server_logs=logs,
            )


if __name__ == "__main__":
    unittest.main()
