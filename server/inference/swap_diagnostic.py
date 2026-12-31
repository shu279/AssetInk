"""Standalone CLI for Issue #11 adjacent wood/metal material-swap diagnostics.

Usage:
    # Local CPU stub diagnostic (zero external packages):
    python3 -m server.inference.swap_diagnostic

    # Against a running mock or A100/H100 GPU server:
    python3 -m server.inference.swap_diagnostic --base-url http://127.0.0.1:18000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading
import urllib.request
from typing import Any

from server.inference.base import InferenceEngineConfig
from server.inference.presets import build_capabilities_from_presets, load_inference_presets
from server.inference.regional import analyze_material_swap
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage
from server.protocol import parse_generate_request, parse_generate_response

FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures" / "api"


def _http_json(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Issue #11 adjacent wood/metal material-swap diagnostic."
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional live server base URL (e.g. http://127.0.0.1:18000). Defaults to local stub engine.",
    )
    parser.add_argument(
        "--feather-radius",
        type=int,
        default=1,
        help="Feather radius in px for local stub mode (default: 1).",
    )
    args = parser.parse_args(argv)

    whole_payload = json.loads((FIXTURES_DIR / "request_whole_no_ref.json").read_text(encoding="utf-8"))
    lasso_payload = json.loads((FIXTURES_DIR / "request_finish_lasso_no_ref.json").read_text(encoding="utf-8"))

    if args.base_url:
        base = args.base_url.rstrip("/")
        caps = _http_json(f"{base}/capabilities")

        def _runner(req_dict: dict[str, Any]) -> RgbaImage:
            body = _http_json(f"{base}/generate", method="POST", payload=req_dict)
            return parse_generate_response(body).image
    else:
        engine = StubInferenceEngine(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                regional_feather_radius_px=max(0, min(4, args.feather_radius)),
            )
        )
        engine.load()
        caps = build_capabilities_from_presets(load_inference_presets(), server_kind="gpu", mock_fault_injection=False)

        def _runner(req_dict: dict[str, Any]) -> RgbaImage:
            parsed = parse_generate_request(req_dict, caps)
            return engine.generate(parsed, cancel_event=threading.Event()).image

    report = {
        "target": args.base_url or "local_stub",
        "wood_metal_swap_distinct_colors": analyze_material_swap(
            whole_payload, _runner, capabilities=caps, same_color=False
        ),
        "wood_metal_swap_same_color_prompts_only": analyze_material_swap(
            whole_payload, _runner, capabilities=caps, same_color=True
        ),
        "lasso_metal_only_outside_region_check": analyze_material_swap(
            lasso_payload, _runner, capabilities=caps, same_color=False
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
