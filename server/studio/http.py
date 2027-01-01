"""Local-only API. Never accept project, zone, URL or shell arguments from the browser."""
import json
import secrets


def handle(handler):
    session = getattr(handler.server, "studio", None)
    host = "127.0.0.1:" + str(handler.server.server_port)
    if not session:
        handler.send_error(404)
        return
    origin = handler.headers.get("Origin")
    if (handler.headers.get("Host") != host or handler.client_address[0] != "127.0.0.1"
            or (origin and origin != "http://" + host)
            or handler.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"):
        handler.send_error(403)
        return
    status = 200
    if handler.command == "POST":
        if (origin != "http://" + host or handler.headers.get("Content-Length", "0") != "0"
                or "Transfer-Encoding" in handler.headers
                or not secrets.compare_digest(handler.headers.get("X-AssetInk-Token", "").encode(),
                                              session.nonce.encode())):
            handler.send_error(403)
            return
        action = handler.path.removeprefix("/studio/")
        if not session.action(action, handler.headers.get("X-AssetInk-Session")):
            status = 409
    elif handler.path != "/studio/status":
        handler.send_error(404)
        return
    data = json.dumps(session.snapshot()).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)
