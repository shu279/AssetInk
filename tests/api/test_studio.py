"""No cloud access. Exercise a controllable clock and the actual local HTTP boundary."""
import http.client
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

from server.studio.gce import Compute, MACHINE, NAME, PLANNER, StudioError, ZONE, create_args
from server.studio.session import Session
from server.web_server import AssetInkWebHandler, AssetInkWebServer

PROJECT = "assetink-test"
OWNER = "1" * 24


def machine():
    return dict(id="1234", name=NAME, zone="zones/" + ZONE, machineType="types/" + MACHINE,
                status="TERMINATED", scheduling=dict(instanceTerminationAction="STOP",
                                                     maxRunDuration={"seconds": "7200"}),
                labels=dict(app="assetink", role="diffusion", temporary="false", studio=OWNER),
                guestAccelerators=[dict(acceleratorCount=1, acceleratorType="card/nvidia-tesla-a100")],
                disks=[dict(boot=True, autoDelete=True, source="disks/" + NAME)])


class Safety(unittest.TestCase):
    def test_plans_are_isolated(self):
        studio = create_args(PROJECT, OWNER, 120)
        self.assertIn("--no-service-account", studio)
        self.assertIn("--instance-termination-action=STOP", studio)
        self.assertIn("--max-run-duration=120m", studio)
        meta = next(x for x in studio if x.startswith("--metadata-from-file"))
        self.assertIn("--on-active=30min", Path(meta.split("=", 2)[2]).read_text())
        normal = subprocess.check_output([
            sys.executable, PLANNER, "--name", "assetink-gpu-one", "--project", PROJECT,
            "--gpu", "a100", "--zone", ZONE, "--minutes", "20", "--provisioning", "standard"
        ], text=True)
        self.assertIn("--instance-termination-action=DELETE", normal)
        self.assertNotIn("studio=", normal)

    def test_other_resources_are_never_stopped(self):
        for key, val in (("id", "55"), ("labels", {}), ("disks", []), ("machineType", "other")):
            cloud = Compute(PROJECT, OWNER, 120)
            cloud.inventory = lambda: [dict(machine(), **{key: val, "status": "RUNNING"})]
            cloud.run = Mock()
            with self.assertRaises(StudioError):
                cloud.power_off("1234")
            cloud.run.assert_not_called()

    def test_no_duplicate_or_adoption(self):
        cloud = Compute(PROJECT, OWNER, 120)
        cloud.run = Mock()
        for vms in ([machine(), machine()], [dict(machine(), status="RUNNING")], [dict(machine(), labels={})]):
            cloud.inventory = lambda: vms
            with self.assertRaises(StudioError):
                cloud.preflight(None)
        cloud.run.assert_not_called()


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now = 10000
        self.cloud = Mock()
        self.cloud.preflight.return_value = None
        self.cloud.owned.return_value = machine()
        self.cloud.ready.return_value = True
        self.cloud.power_off.return_value = "1234"
        self.session = Session(PROJECT, 120, directory=Path(self.tmp.name),
                               factory=lambda *_: self.cloud, clock=lambda: self.now)
        self.addCleanup(self.session.close)

    def wait(self, expected):
        for _ in range(200):
            snap = self.session.snapshot()
            if snap["state"] == expected:
                return snap
            time.sleep(.012)
        self.fail(str(snap))

    def test_idle_and_cost(self):
        s = self.session
        s.action("start", None)
        ticket = self.wait("ready")["session"]
        self.assertFalse(s.action("start", None))
        self.now += 1700
        self.assertTrue(s.action("activity", ticket))
        self.now += 1799
        self.assertFalse(s.action("activity", "old"))
        self.assertFalse(s.action("stop", "old"))
        self.assertEqual(s.snapshot()["remaining"], 1)
        self.now += 1
        off = self.wait("off")
        self.assertEqual(off["reason"], "idle")
        self.assertAlmostEqual(off["estimatedUsd"], 3.9375)
        self.now += 100
        self.assertEqual(off["seconds"], s.snapshot()["seconds"])
        self.cloud.power_off.assert_called_once_with("1234")

    def test_expired_on_wake(self):
        self.session.action("start", None)
        token = self.wait("ready")["session"]
        self.now += 36000
        self.assertFalse(self.session.action("activity", token))
        snap = self.wait("off")
        self.assertEqual(snap["reason"], "idle")
        self.assertEqual(snap["seconds"], 7200)
        self.cloud.renew.assert_called_once()
        self.cloud.power_off.assert_called_once_with("1234")

    def test_hard_limit_during_active_use(self):
        self.session.action("start", None)
        token = self.wait("ready")["session"]
        for _ in range(7):
            self.now += 1000
            self.assertTrue(self.session.action("activity", token))
        self.now += 200
        self.assertEqual(self.wait("off")["reason"], "limit")

    def test_recovery_only_stops(self):
        self.session.record.update(active=True, since=self.now, id="1234")
        self.session._save()
        self.session.close()
        self.session = Session(PROJECT, 120, directory=Path(self.tmp.name),
                               factory=lambda *_: self.cloud, clock=lambda: self.now)
        self.addCleanup(self.session.close)
        self.assertTrue(self.wait("off")["cached"])
        self.cloud.power_on.assert_not_called()
        self.cloud.power_off.assert_called_once_with("1234")

    def test_stop_and_resume(self):
        s = self.session
        for i in range(2):
            s.action("start", None)
            s.action("stop", self.wait("ready")["session"])
            self.assertTrue(self.wait("off")["cached"])
            self.cloud.preflight.return_value = machine()
        self.cloud.preflight.assert_called_with("1234")
        self.cloud.power_on.assert_called_with(machine())

    def test_setup_failure_stops_vm(self):
        self.cloud.boot.side_effect = StudioError("driver failed")
        self.session.action("start", None)
        self.assertEqual(self.wait("error")["message"], "driver failed")
        self.cloud.power_off.assert_called_once_with("1234")

    def test_failed_preflight_does_not_manage_running_vm(self):
        self.cloud.preflight.side_effect = StudioError("conflict")
        self.session.action("start", None)
        self.wait("error")
        self.cloud.power_on.assert_not_called()
        self.cloud.power_off.assert_not_called()

    def test_cancel_during_boot(self):
        self.cloud.boot.side_effect = lambda wait, phase: (phase("driver"), wait(3))
        self.session.action("start", None)
        self.session.action("stop", self.wait("driver")["session"])
        self.wait("off")
        self.cloud.forward.assert_not_called()
        self.cloud.power_off.assert_called_once_with("1234")

    def test_lock(self):
        with self.assertRaises(StudioError):
            Session(PROJECT, directory=Path(self.tmp.name))

    def test_local_http(self):
        class Quiet(AssetInkWebHandler):
            quiet = True
        with AssetInkWebServer(("127.0.0.1", 0), Quiet) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            host = f"127.0.0.1:{server.server_port}"

            def request(method="GET", action="status", **headers):
                conn = http.client.HTTPConnection(host)
                try:
                    conn.request(method, "/studio/" + action, headers=headers)
                    response = conn.getresponse()
                    return response.status
                finally:
                    conn.close()

            try:
                self.assertEqual(request(), 404)
                server.studio = self.session
                self.assertEqual(request(Host="unrelated.local"), 403)
                self.assertEqual(request(Origin="https://example.org"), 403)
                self.assertEqual(request(), 200)
                self.assertEqual(request(action="start"), 404)
                self.assertEqual(request("POST", "start", Origin="http://" + host), 403)
                self.assertEqual(request("POST", "start", Origin="http://" + host,
                                         **{"X-AssetInk-Token": "é"}), 403)
                self.cloud.power_on.assert_not_called()
                headers = {"Origin": "http://" + host, "X-AssetInk-Token": self.session.nonce}
                self.assertEqual(request("POST", "start", **headers), 200)
                self.assertEqual(request("POST", "start", **headers), 409)
                self.assertEqual(request("POST", "stop", **headers), 409)
                headers["X-AssetInk-Session"] = self.wait("ready")["session"]
                self.assertEqual(request("POST", "stop", **headers), 200)
                self.wait("off")
            finally:
                server.shutdown()
