"""Local-only screen matching. No real display or Studio session required."""
import http.client
import json
import threading
import unittest
from unittest.mock import patch

from server.sidecar import is_sidecar
from server.web_server import AssetInkWebHandler, AssetInkWebServer


class SidecarTest(unittest.TestCase):
    @patch("server.sidecar.sys.platform", "darwin")
    @patch("server.sidecar._active_displays")
    def test_match_requires_unique_size_and_ipad(self, displays):
        displays.return_value = [
            ("1512x982", 0x610, 0xA05E),
            ("1069x744", 0x6161706C, 0x69506164),
        ]
        self.assertTrue(is_sidecar("1069x744"))
        self.assertFalse(is_sidecar("1512x982"))
        self.assertFalse(is_sidecar("900x650"))
        displays.return_value.append(("1069x744", 0x610, 0xA05E))
        self.assertFalse(is_sidecar("1069x744"))
        displays.side_effect = OSError()
        self.assertFalse(is_sidecar("1069x744"))

    @patch("server.sidecar.sys.platform", "linux")
    @patch("server.sidecar._active_displays")
    def test_no_core_graphics_outside_macos(self, displays):
        self.assertFalse(is_sidecar("1069x744"))
        displays.assert_not_called()

    @patch("server.sidecar.is_sidecar", return_value=True)
    def test_only_responds_to_local_requests_with_screen_header(self, probe):
        with AssetInkWebServer(("127.0.0.1", 0), AssetInkWebHandler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def get(headers):
                    conn = http.client.HTTPConnection(*server.server_address, timeout=3)
                    try:
                        conn.request("GET", "/canvas/sidecar", headers=headers)
                        response = conn.getresponse()
                        return response.status, response.read()
                    finally:
                        conn.close()

                screen = {"X-AssetInk-Screen": "1069x744"}
                self.assertEqual(403, get({})[0])
                self.assertEqual(403, get({**screen, "Host": "example.org"})[0])
                self.assertEqual(403, get({**screen, "Sec-Fetch-Site": "cross-site"})[0])
                status, body = get(screen)
                self.assertEqual(200, status)
                self.assertEqual({"sidecar": True}, json.loads(body))
                probe.assert_called_once_with("1069x744")
            finally:
                server.shutdown()
                thread.join()
