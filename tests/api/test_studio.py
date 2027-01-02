"""No cloud access. Exercise a controllable clock and the actual local HTTP boundary."""
import http.client
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from unittest.mock import Mock, patch

from server.gpu_server import build_arg_parser
from server.studio.gce import Compute, MACHINE, NAME, PLANNER, StudioError, URL, ZONE, create_args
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

    def test_check_rejects_malformed_json_fields_with_studio_error(self):
        cloud = Compute(PROJECT, OWNER, 120)
        missing_scheduling = machine()
        del missing_scheduling["scheduling"]
        malformed_vms = [
            None,
            [],
            {},
            missing_scheduling,
            dict(machine(), scheduling=None),
            dict(machine(), scheduling=[]),
            dict(machine(), scheduling="STOP"),
            dict(machine(), labels=None),
            dict(machine(), labels=[]),
            dict(machine(), zone=None),
            dict(machine(), machineType=None),
            dict(machine(), id=None),
            dict(machine(), disks=None),
            dict(machine(), disks=[{}]),
            dict(machine(), disks=[None]),
            dict(machine(), disks=[{"boot": True, "autoDelete": True, "source": None}]),
            dict(machine(), guestAccelerators=None),
            dict(machine(), guestAccelerators=[{}]),
            dict(machine(), guestAccelerators=[None]),
            dict(machine(), guestAccelerators=[{"acceleratorCount": 1, "acceleratorType": None}]),
            dict(machine(), guestAccelerators=[{"acceleratorCount": True, "acceleratorType": "card/nvidia-tesla-a100"}]),
        ]
        for bad_vm in malformed_vms:
            with self.assertRaises(StudioError):
                cloud.check(bad_vm, None)

        # Stopped VM missing maxRunDuration safely re-applies set-scheduling before start.
        cloud.run = Mock()
        stopped_without_limit = dict(machine(), scheduling={"instanceTerminationAction": "STOP"})
        cloud.power_on(stopped_without_limit)
        self.assertEqual(cloud.run.call_count, 2)
        self.assertEqual(cloud.run.call_args_list[0].args[:3], ("compute", "instances", "set-scheduling"))
        self.assertEqual(cloud.run.call_args_list[1].args[:3], ("compute", "instances", "start"))

    def test_ready_handles_malformed_503_and_200_json_with_studio_error(self):
        cloud = Compute(PROJECT, OWNER, 120)
        tunnel = Mock()
        tunnel.poll.return_value = None
        cloud.tunnel = tunnel

        opener = Mock()
        with patch("server.studio.gce.urllib.request.build_opener", return_value=opener):
            # Valid 503 starting payload keeps polling.
            opener.open.side_effect = urllib.error.HTTPError(
                URL + "/health", 503, "Service Unavailable", hdrs={}, fp=io.BytesIO(b'{"status": "starting"}')
            )
            self.assertFalse(cloud.ready())

            # Malformed, empty, non-UTF8, non-dict, or non-starting 503 bodies raise StudioError.
            for payload in (
                b"<html>503 Service Unavailable</html>",
                b"",
                b'{"status":',
                b"\xff\xfe",
                b'["starting"]',
                b"null",
                b'"starting"',
                b'{"status": "failed"}',
            ):
                opener.open.side_effect = urllib.error.HTTPError(
                    URL + "/health", 503, "Service Unavailable", hdrs={}, fp=io.BytesIO(payload)
                )
                with self.assertRaisesRegex(StudioError, "Model loading failed"):
                    cloud.ready()

            # Malformed or schema-invalid 200 bodies raise StudioError instead of raw decode/type errors.
            class _Response:
                def __init__(self, raw: bytes):
                    self._buf = io.BytesIO(raw)

                def read(self, *args):
                    return self._buf.read(*args)

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self._buf.close()
                    return False

            opener.open.side_effect = None
            for payload in (
                b"not json",
                b"[]",
                b'{"server_kind": "gpu", "gpu": null}',
                b'{"server_kind": "gpu", "gpu": {"available": true, "device_name": null}}',
            ):
                opener.open.return_value = _Response(payload)
                with self.assertRaisesRegex(StudioError, "not an A100 inference server"):
                    cloud.ready()

    def test_prepare_script_studio_defaults_parse_cleanly(self):
        prepare_path = Path(__file__).resolve().parent.parent.parent / "server" / "studio" / "prepare.sh"
        prepare_text = prepare_path.read_text(encoding="utf-8")
        self.assertIn("--host 127.0.0.1 --port 8000", prepare_text)
        self.assertIn("--backend diffusers", prepare_text)
        self.assertIn("--dtype bf16", prepare_text)
        self.assertIn("--presets-path experiments/presets/mvp_inference_presets.json", prepare_text)
        self.assertIn("--preload-ip-adapter background", prepare_text)
        self.assertIn("--preview-preset nonlcm_karras_fast", prepare_text)
        self.assertIn("--enable-texture-prior", prepare_text)
        self.assertIn('"$@"', prepare_text)

        args = build_arg_parser().parse_args([
            "--host", "127.0.0.1",
            "--port", "8000",
            "--backend", "diffusers",
            "--dtype", "bf16",
            "--presets-path", "experiments/presets/mvp_inference_presets.json",
            "--preload-ip-adapter", "background",
            "--preview-preset", "nonlcm_karras_fast",
            "--enable-texture-prior",
        ])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8000)
        self.assertEqual(args.backend, "diffusers")
        self.assertEqual(args.dtype, "bf16")
        self.assertEqual(args.preload_ip_adapter, "background")
        self.assertEqual(args.preview_preset, "nonlcm_karras_fast")
        self.assertTrue(args.enable_texture_prior)


class Lifecycle(unittest.TestCase):
    def _assert_no_lingering_workers(self):
        alive = [t for t in threading.enumerate() if t.name == "studio-gpu" and t.is_alive()]
        self.assertEqual(alive, [])

    def setUp(self):
        self.addCleanup(self._assert_no_lingering_workers)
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

    def test_stop_reason_survives_restart_and_resets_on_next_start(self):
        self.assertEqual(self.session.snapshot()["reason"], "")
        self.session.action("start", None)
        self.wait("ready")
        self.now += 1800
        self.assertEqual(self.wait("off")["reason"], "idle")
        self.session.close()
        self.session = Session(PROJECT, 120, directory=Path(self.tmp.name),
                               factory=lambda *_: self.cloud, clock=lambda: self.now)
        self.addCleanup(self.session.close)
        self.assertEqual(self.session.snapshot()["reason"], "idle")
        self.assertEqual(self.cloud.power_on.call_count, 1)
        self.session.action("start", None)
        ready = self.wait("ready")
        self.assertEqual(ready["reason"], "")
        self.session.action("stop", ready["session"])
        self.assertEqual(self.wait("off")["reason"], "manual")

    def test_unrecognized_stop_reason_is_not_returned(self):
        self.session.record.update(stop_reason="untrusted value")
        self.session._save()
        self.session.close()
        self.session = Session(PROJECT, 120, directory=Path(self.tmp.name),
                               factory=lambda *_: self.cloud, clock=lambda: self.now)
        self.addCleanup(self.session.close)
        self.assertEqual(self.session.snapshot()["reason"], "")
        self.cloud.power_on.assert_not_called()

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

    def test_stop_between_preflight_and_lock_never_clobbers_state_or_calls_power_off(self):
        for preflight_vm in (None, machine()):
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            in_preflight = threading.Event()
            release_preflight = threading.Event()
            self.addCleanup(release_preflight.set)
            cloud = Mock()

            def _preflight(_id, vm=preflight_vm, entered=in_preflight, release=release_preflight):
                entered.set()
                release.wait(timeout=2.0)
                return vm

            cloud.preflight.side_effect = _preflight
            session = Session(PROJECT, 120, directory=Path(tmp.name),
                              factory=lambda *_: cloud, clock=lambda: self.now)
            self.addCleanup(session.close)
            save_snapshots = []
            orig_save = session._save

            def _record_save(orig=orig_save, sess=session, out=save_snapshots):
                out.append((sess.state, sess.record["active"]))
                orig()

            session._save = _record_save
            self.assertTrue(session.action("start", None))
            self.assertTrue(in_preflight.wait(timeout=2.0))
            ticket = session.snapshot()["session"]

            # Hold session.lock across preflight return so worker blocks directly on `with self.lock:`.
            with session.lock:
                release_preflight.set()
                time.sleep(0.03)
                self.assertTrue(session.action("stop", ticket))
                self.assertEqual(session.state, "stopping")

            session.worker.join(timeout=2.0)
            self.assertFalse(session.worker.is_alive())
            self.assertEqual(session.snapshot()["state"], "off")
            self.assertFalse(session.record["active"])
            self.assertEqual(save_snapshots, [])
            self.assertFalse(session.path.exists())
            cloud.power_on.assert_not_called()
            cloud.power_off.assert_not_called()

    def test_shutdown_locks_state_mutations_without_holding_lock_across_io(self):
        close_entered = threading.Event()
        release_close = threading.Event()
        off1_entered = threading.Event()
        release_off1 = threading.Event()
        off2_entered = threading.Event()
        release_off2 = threading.Event()
        for ev in (release_close, release_off1, release_off2):
            self.addCleanup(ev.set)

        attempts = 0

        def _blocking_close():
            close_entered.set()
            release_close.wait(timeout=2.0)

        def _flaky_power_off(vm_id):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                off1_entered.set()
                release_off1.wait(timeout=2.0)
                raise StudioError("Waiting for Compute Engine to confirm shutdown.")
            off2_entered.set()
            release_off2.wait(timeout=2.0)
            return vm_id

        self.cloud.close.side_effect = _blocking_close
        self.cloud.power_off.side_effect = _flaky_power_off

        real_sleep = time.sleep
        with patch("server.studio.session.time.sleep",
                   side_effect=lambda s: None if s == 12 else real_sleep(s)):
            self.session.action("start", None)
            ticket = self.wait("ready")["session"]
            self.assertTrue(self.session.action("stop", ticket))

            # Lock must NOT be held during cloud.close().
            self.assertTrue(close_entered.wait(timeout=2.0))
            acquired = self.session.lock.acquire(blocking=False)
            self.assertTrue(acquired)
            self.session.lock.release()
            self.assertEqual(self.session.snapshot()["state"], "stopping")
            release_close.set()

            # Lock must NOT be held during cloud.power_off(), and unconfirmed writes wait on lock.
            self.assertTrue(off1_entered.wait(timeout=2.0))
            acquired = self.session.lock.acquire(blocking=False)
            self.assertTrue(acquired)
            self.session.lock.release()

            with self.session.lock:
                release_off1.set()
                time.sleep(0.03)
                self.assertEqual(self.session.state, "stopping")
                self.assertEqual(self.session.error, "")

            self.assertTrue(off2_entered.wait(timeout=2.0))
            snap = self.session.snapshot()
            self.assertEqual(snap["state"], "unconfirmed")
            self.assertIn("Stop not confirmed", snap["message"])

            # Final record/state update in _shutdown() also waits for session.lock.
            with self.session.lock:
                release_off2.set()
                time.sleep(0.03)
                self.assertEqual(self.session.state, "unconfirmed")
                self.assertTrue(self.session.record["active"])

            self.session.worker.join(timeout=2.0)
            self.assertFalse(self.session.worker.is_alive())
            final = self.session.snapshot()
            self.assertEqual(final["state"], "off")
            self.assertEqual(final["message"], "")
            self.assertFalse(self.session.record["active"])

    def test_close_retains_lockfile_while_worker_is_alive_and_releases_on_exit(self):
        in_retry = threading.Event()
        release_power_off = threading.Event()
        self.addCleanup(release_power_off.set)
        attempts = 0

        def _stuck_power_off(vm_id):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise StudioError("Waiting for Compute Engine to confirm shutdown.")
            in_retry.set()
            release_power_off.wait(timeout=2.0)
            return vm_id

        self.cloud.power_off.side_effect = _stuck_power_off
        real_sleep = time.sleep
        with patch("server.studio.session.time.sleep",
                   side_effect=lambda s: None if s == 12 else real_sleep(s)):
            self.session.action("start", None)
            ticket = self.wait("ready")["session"]
            self.assertTrue(self.session.action("stop", ticket))
            self.assertTrue(in_retry.wait(timeout=2.0))
            self.assertEqual(self.session.snapshot()["state"], "unconfirmed")

            # close() timing out while worker is still alive must NOT release lockfile.
            self.session.close(timeout=0.05)
            self.assertTrue(self.session.worker.is_alive())
            self.assertFalse(self.session.lockfile.closed)
            self.assertFalse(self.session.action("start", None))
            with self.assertRaisesRegex(StudioError, "Another Studio controller is already running"):
                Session(PROJECT, directory=Path(self.tmp.name), factory=lambda *_: Mock())

            # Once worker confirms shutdown and finishes, lockfile is released cleanly.
            release_power_off.set()
            self.session.worker.join(timeout=2.0)
            self.assertFalse(self.session.worker.is_alive())
            self.assertTrue(self.session.lockfile.closed)
            self.assertEqual(self.session.snapshot()["state"], "off")
            self.assertFalse(self.session.record["active"])

            reopened = Session(PROJECT, directory=Path(self.tmp.name), factory=lambda *_: Mock())
            self.addCleanup(reopened.close)
            self.assertEqual(reopened.snapshot()["state"], "off")

    def test_missing_cloud_run_limit_in_owned_vm_fails_cleanly(self):
        self.cloud.owned.return_value = dict(machine(), scheduling={"instanceTerminationAction": "STOP"})
        self.session.action("start", None)
        err = self.wait("error")
        self.assertEqual(err["message"], "Cloud run limit does not match the approved session.")
        self.cloud.power_off.assert_called_once_with("1234")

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
