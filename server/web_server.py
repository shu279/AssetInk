"""Lightweight stdlib web server with built-in cross-origin API probe page.

Usage:
    python3 -m server.web_server --host 127.0.0.1 --port 4173

Serves static files from `--directory` (default: `web` when present) and exposes
`/api-probe` plus read-only `/fixtures/api/<file>` so Mac Chrome and Safari can
verify cross-origin `GET /health`, `GET /capabilities`, `POST /generate`,
out-of-order responses, mid-flight `POST /jobs/{request_id}/cancel`, and fault
simulation against `http://127.0.0.1:18000` without disabling browser security.
"""

from __future__ import annotations

import argparse
import functools
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "fixtures" / "api"

API_PROBE_HTML = """<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AssetInk API Cross-Origin Probe (#4)</title>
  <style>
    :root { color-scheme: light dark; font-family: -apple-system, BlinkMacSystemFont, sans-serif; }
    body { max-width: 960px; margin: 24px auto; padding: 0 16px; line-height: 1.5; }
    .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 12px 0; }
    input[type="text"] { width: 320px; padding: 6px 8px; }
    button { padding: 6px 12px; cursor: pointer; }
    .previews { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin: 16px 0; }
    .card { border: 1px solid #8884; border-radius: 8px; padding: 12px; }
    canvas {
      width: 192px; height: 192px; image-rendering: pixelated; border: 1px solid #8886;
      background-image: linear-gradient(45deg, #ccc 25%, transparent 25%),
                        linear-gradient(-45deg, #ccc 25%, transparent 25%),
                        linear-gradient(45deg, transparent 75%, #ccc 75%),
                        linear-gradient(-45deg, transparent 75%, #ccc 75%);
      background-size: 16px 16px;
      background-position: 0 0, 0 8px, 8px -8px, -8px 0;
    }
    pre { background: #1112; padding: 12px; border-radius: 6px; overflow: auto; max-height: 360px; font-size: 12px; }
  </style>
</head>
<body>
  <h1>AssetInk API ブラウザ疎通確認ページ</h1>
  <p>このページ (<code><span id="origin"></span></code>) から別オリジンの API サーバーへ <code>fetch()</code> を送り、ブラウザの保護機能を有効にしたまま CORS・画像往復・逆順応答・停止・切断を確認します。</p>
  <div class="row">
    <label for="apiUrl">API URL:</label>
    <input id="apiUrl" type="text" value="http://127.0.0.1:18000" />
    <button id="btnHealth">1. GET /health</button>
    <button id="btnCaps">2. GET /capabilities</button>
  </div>
  <div class="row">
    <button id="btnGenerate">3. POST /generate (64x64 共通サンプル)</button>
    <button id="btnOutOfOrder">4. 逆順応答 (rev1=500ms, rev2=40ms)</button>
    <button id="btnCancel">5. 実行中ジョブを途中停止</button>
    <button id="btnDrop">6. 切断シミュレーション</button>
  </div>
  <div class="previews">
    <div class="card">
      <div><strong>入力 PNG (64x64)</strong></div>
      <canvas id="cvIn" width="64" height="64"></canvas>
    </div>
    <div class="card">
      <div><strong>生成結果 PNG (64x64)</strong></div>
      <canvas id="cvOut" width="64" height="64"></canvas>
    </div>
  </div>
  <pre id="log">準備完了。上のボタンを押してください。</pre>
  <script>
    const logEl = document.getElementById("log");
    const apiUrlEl = document.getElementById("apiUrl");
    document.getElementById("origin").textContent = window.location.origin;

    function log(msg) {
      const ts = new Date().toISOString().slice(11, 23);
      logEl.textContent = `[${ts}] ${msg}\\n` + logEl.textContent;
    }

    function baseUrl() {
      return apiUrlEl.value.trim().replace(/\\/+$/, "");
    }

    async function drawBase64Png(canvasId, b64) {
      const img = new Image();
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = reject;
        img.src = "data:image/png;base64," + b64;
      });
      const cv = document.getElementById(canvasId);
      cv.width = img.width;
      cv.height = img.height;
      const ctx = cv.getContext("2d");
      ctx.clearRect(0, 0, cv.width, cv.height);
      ctx.drawImage(img, 0, 0);
    }

    async function loadFixture() {
      const res = await fetch("/fixtures/api/request_full_with_ref.json");
      if (!res.ok) throw new Error("Failed to load fixture: HTTP " + res.status);
      return await res.json();
    }

    document.getElementById("btnHealth").onclick = async () => {
      try {
        const res = await fetch(`${baseUrl()}/health`);
        const data = await res.json();
        log(`GET /health -> HTTP ${res.status} status=${data.status} server=${data.server_kind}`);
      } catch (e) {
        log(`GET /health FAILED: ${e}`);
      }
    };

    document.getElementById("btnCaps").onclick = async () => {
      try {
        const res = await fetch(`${baseUrl()}/capabilities`);
        const data = await res.json();
        log(`GET /capabilities -> HTTP ${res.status} modes=${Object.keys(data.modes).join(",")} max=${data.resolution.max_width}x${data.resolution.max_height}`);
      } catch (e) {
        log(`GET /capabilities FAILED: ${e}`);
      }
    };

    document.getElementById("btnGenerate").onclick = async () => {
      try {
        const req = await loadFixture();
        req.request_id = `browser-gen-${Date.now()}`;
        await drawBase64Png("cvIn", req.image_png_base64);
        const res = await fetch(`${baseUrl()}/generate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req),
        });
        const data = await res.json();
        if (!res.ok) {
          log(`POST /generate -> HTTP ${res.status} ${data.error_code}: ${data.message}`);
          return;
        }
        await drawBase64Png("cvOut", data.image_png_base64);
        log(`POST /generate -> HTTP 200 req=${data.request_id} layer=${data.layer_id} rev=${data.edit_revision} ${data.width}x${data.height} total=${data.timings.total_ms}ms`);
      } catch (e) {
        log(`POST /generate FAILED: ${e}`);
      }
    };

    document.getElementById("btnOutOfOrder").onclick = async () => {
      try {
        const base = await loadFixture();
        const r1 = { ...base, request_id: `browser-ooo-rev1-${Date.now()}`, edit_revision: 1, mock: { delay_ms: 500 } };
        const r2 = { ...base, request_id: `browser-ooo-rev2-${Date.now()}`, edit_revision: 2, mock: { delay_ms: 40 } };
        const order = [];
        const send = async (payload) => {
          const res = await fetch(`${baseUrl()}/generate`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const data = await res.json();
          order.push(`rev=${data.edit_revision}(${data.request_id})`);
          log(`到着: layer=${data.layer_id} rev=${data.edit_revision} gpu=${data.timings.gpu_ms}ms`);
        };
        await Promise.all([send(r1), send(r2)]);
        log(`逆順到着完了: [${order.join(" -> ")}]`);
      } catch (e) {
        log(`Out-of-order test FAILED: ${e}`);
      }
    };

    document.getElementById("btnCancel").onclick = async () => {
      try {
        const req = await loadFixture();
        const reqId = `browser-cancel-${Date.now()}`;
        req.request_id = reqId;
        req.mock = { delay_ms: 3000 };
        const genPromise = fetch(`${baseUrl()}/generate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req),
        }).then(async (res) => ({ status: res.status, body: await res.json() }));

        await new Promise((r) => setTimeout(r, 150));
        const cancelRes = await fetch(`${baseUrl()}/jobs/${encodeURIComponent(reqId)}/cancel`, {
          method: "POST",
        });
        const cancelData = await cancelRes.json();
        const genResult = await genPromise;
        log(`CANCEL -> HTTP ${cancelRes.status} (${cancelData.previous_state}->${cancelData.status}); GENERATE -> HTTP ${genResult.status} (${genResult.body.error_code})`);
      } catch (e) {
        log(`Cancel test FAILED: ${e}`);
      }
    };

    document.getElementById("btnDrop").onclick = async () => {
      try {
        const req = await loadFixture();
        req.request_id = `browser-drop-${Date.now()}`;
        req.mock = { fault: "drop_connection" };
        await fetch(`${baseUrl()}/generate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req),
        });
        log("予期せず成功しました");
      } catch (e) {
        log(`切断シミュレーション確認 (fetch reject): ${e}`);
      }
    };
  </script>
</body>
</html>
"""


class AssetInkWebHandler(SimpleHTTPRequestHandler):
    quiet: bool = False

    def log_message(self, format: str, *args: Any) -> None:
        if not self.quiet:
            super().log_message(format, *args)

    def end_headers(self) -> None:
        if getattr(self.server, "studio", None):
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def do_POST(self) -> None:
        from .studio.http import handle
        handle(self)

    def do_GET(self) -> None:
        if self.path.startswith("/studio/"):
            from .studio.http import handle
            handle(self)
            return
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/canvas/sidecar":
            port = self.server.server_port
            size = self.headers.get("X-AssetInk-Screen")
            if (self.client_address[0] != "127.0.0.1"
                    or self.headers.get("Host") not in {f"localhost:{port}", f"127.0.0.1:{port}"}
                    or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"
                    or not size):
                self.send_error(403)
                return
            from .sidecar import is_sidecar
            body = json.dumps({"sidecar": is_sidecar(size)}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if path in ("/api-probe", "/api-probe/"):
            body = API_PROBE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if path.startswith("/fixtures/api/"):
            rel = path[len("/fixtures/api/") :]
            if not rel or "/" in rel or "\\" in rel or rel in (".", ".."):
                self.send_error(404, "Fixture not found")
                return
            target = (FIXTURES_DIR / rel).resolve()
            if target.parent != FIXTURES_DIR.resolve() or not target.is_file():
                self.send_error(404, "Fixture not found")
                return
            data = target.read_bytes()
            ctype = "application/json; charset=utf-8" if target.suffix == ".json" else "image/png"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        super().do_GET()


class AssetInkWebServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve AssetInk static files and /api-probe for Mac browser verification."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4173)
    default_dir = str(REPO_ROOT / "web") if (REPO_ROOT / "web").is_dir() else str(REPO_ROOT)
    parser.add_argument("--directory", default=default_dir)
    parser.add_argument("--gpu-project", help="Enable the local Studio A100 controller for this GCP project")
    parser.add_argument("--gpu-max-minutes", type=int, default=720, help="Cloud stop limit (1–720)")
    args = parser.parse_args(argv)
    if args.gpu_project and (args.host != "127.0.0.1" or Path(args.directory).resolve() != REPO_ROOT / "web"):
        parser.error("GPU control requires 127.0.0.1 and the bundled web directory")

    handler_cls: Any = functools.partial(AssetInkWebHandler, directory=args.directory)
    server = AssetInkWebServer((args.host, args.port), handler_cls)
    if args.gpu_project:
        from .studio.session import Session
        server.studio = Session(args.gpu_project, args.gpu_max_minutes)
    actual_host, actual_port = server.server_address[:2]
    print(
        json.dumps(
            {
                "url": f"http://{actual_host}:{actual_port}/",
                "api_probe_url": f"http://{actual_host}:{actual_port}/api-probe",
                "directory": args.directory,
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if args.gpu_project:
            server.studio.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
