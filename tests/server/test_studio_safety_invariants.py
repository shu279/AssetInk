"""Comprehensive mocked safety & lifecycle regression suite for Studio GPU manager.

Covers Issue #66 and Issue #93 invariants across `server/studio/{gce,session,http}.py`,
`server/studio/{prepare,watchdog}.sh`, and `server/web_server.py` with 100% mocked
`gcloud`, SSH, socket, and loopback inference-endpoint boundaries (zero real cloud
commands, zero external network access, zero lingering threads or subprocesses).

Invariants verified:
1. VM Scope Protection:
   - Studio ONLY ever targets `assetink-gpu-studio-a100` (`temporary=false`,
     `asia-northeast1-c`, `a2-highgpu-1g`, owned by the local 24-hex studio owner).
   - Refuses to start and refuses to stop non-studio VMs (`temporary=true` experiment
     VMs such as `assetink-gpu-20270101-061957`, non-AssetInk VMs, wrong-zone
     namesakes, wrong-owner VMs, mismatched GPU/disk/scheduling VMs).
   - Never issues `gcloud compute instances delete`.
2. Disk Preservation & Billing Separation:
   - Stopping Studio executes `instances stop` (never `delete`), verifies `TERMINATED`
     status while preserving the model boot disk (`instanceTerminationAction=STOP`,
     `/disks/assetink-gpu-studio-a100`, `cached=True`), and resumes via `instances start`.
   - Reports session GPU estimate (`estimatedUsd`, `hourlyUsd`) strictly separately from
     monthly stopped-disk storage estimate (`diskMonthlyUsd`); GPU cost freezes on stop
     and caps at `maxMinutes`, while `diskMonthlyUsd` continues independently.
   - Preserves active GPU session identity and cost meter across passive status polling
     (Issue #93 GPU-preserving project switches).
3. Duplicate / Concurrent Start & Stop Guard:
   - Multi-threaded concurrent `start` storms (direct & over local HTTP) serialize
     cleanly so strictly one session/VM starts with zero crashes or duplicates.
   - Multi-threaded concurrent `stop` storms serialize cleanly with single `power_off`.
   - Cross-process lockfile (`<project>.lock`) prevents dual controllers and never leaks
     locks on init failure.
4. Idle Timer Hygiene:
   - Passive `snapshot()`, `GET /studio/status`, and 15-second background `/health`
     checks NEVER extend the 30-minute (`IDLE_SECONDS=1800`) idle timer or renew the
     guest `assetink-idle.timer`.
   - Explicit user `activity` refreshes the timer and coalesces guest SSH renewal
     (>= 45s); stale tokens and post-expiry wake events are rejected; exceeding idle
     threshold triggers clean stop (`reason="idle"`).
5. Secret & Log Hygiene:
   - Sanitized `StudioError`, `snapshot()`, HTTP responses, persisted state JSON, and
     upload `archive()` NEVER leak OAuth tokens, GCP credentials, private SSH keys/paths,
     raw `Authorization` headers, `gcloud` stderr/stdout, local paths, `owner` ID, or
     raw VM numeric IDs.
   - Local HTTP boundary enforces `127.0.0.1`, `Host`, `Origin`, `Sec-Fetch-Site`,
     constant-time `X-AssetInk-Token`, empty body (`Content-Length: 0`), no
     `Transfer-Encoding`, `Cache-Control: no-store`, `X-Frame-Options: DENY`, and
     `X-Content-Type-Options: nosniff`; CLI refuses non-loopback `--gpu-project`.
6. Failure Recovery & Resource Cleanliness:
   - Quota errors, resource exhaustion, billing disabled, busy local port, SSH timeouts,
     boot/driver/phase failures, startup timeout, unexpected non-zero `gcloud` exit
     codes, malformed JSON, dead SSH tunnel, non-A100/CPU endpoints, tunnel close
     `OSError`, transient `power_off` failures (`unconfirmed` -> retry recovery), and
     restart crash recovery all surface clean structured state without dangling
     `studio-gpu` threads or corrupt state.
"""

from __future__ import annotations

import http.client
import io
import json
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, Mock, patch
import urllib.error
import urllib.request

from server.studio.gce import (
    Compute,
    MACHINE,
    NAME,
    PLANNER,
    PORT,
    ROOT,
    StudioError,
    URL,
    ZONE,
    archive,
    create_args,
)
from server.studio.http import handle as studio_http_handle
from server.studio.session import (
    DISK_MONTHLY_USD,
    HOURLY_USD,
    IDLE_SECONDS,
    Session,
)
from server.web_server import (
    AssetInkWebHandler,
    AssetInkWebServer,
    main as web_server_main,
)

PROJECT = "assetink-safety-test"
OWNER = "a1b2c3d4e5f60718293a4b5c"
OTHER_OWNER = "f0e1d2c3b4a5968778695a4b"
VM_ID = "8844220011335577"
EXPERIMENT_VM_NAME = "assetink-gpu-20270101-061957"


def make_studio_vm(
    *,
    vm_id: str = VM_ID,
    name: str = NAME,
    zone: str = f"https://www.googleapis.com/compute/v1/projects/{PROJECT}/zones/{ZONE}",
    machine_type: str = f"zones/{ZONE}/machineTypes/{MACHINE}",
    status: str = "TERMINATED",
    owner: str = OWNER,
    temporary: str = "false",
    app: str = "assetink",
    role: str = "diffusion",
    max_run_seconds: int = 7200,
    termination_action: str = "STOP",
    accelerator_type: str = f"zones/{ZONE}/acceleratorTypes/nvidia-tesla-a100",
    accelerator_count: int = 1,
    disk_source: str | None = None,
    disk_boot: bool = True,
    disk_auto_delete: bool = True,
    extra_disks: list[dict] | None = None,
    labels_override: dict | None = None,
) -> dict:
    """Build a realistic GCE instance JSON payload matching Studio safety rules."""
    labels = (
        dict(labels_override)
        if labels_override is not None
        else {
            "app": app,
            "role": role,
            "temporary": temporary,
            "studio": owner,
        }
    )
    disks = [
        {
            "boot": disk_boot,
            "autoDelete": disk_auto_delete,
            "source": disk_source
            if disk_source is not None
            else f"projects/{PROJECT}/zones/{ZONE}/disks/{name}",
        }
    ]
    if extra_disks:
        disks.extend(extra_disks)
    return {
        "id": vm_id,
        "name": name,
        "zone": zone,
        "machineType": machine_type,
        "status": status,
        "labels": labels,
        "scheduling": {
            "instanceTerminationAction": termination_action,
            "maxRunDuration": {"seconds": str(max_run_seconds)},
        },
        "guestAccelerators": [
            {
                "acceleratorCount": accelerator_count,
                "acceleratorType": accelerator_type,
            }
        ],
        "disks": disks,
    }


def make_experiment_vm(
    name: str = EXPERIMENT_VM_NAME,
    *,
    status: str = "RUNNING",
    vm_id: str = "9999000011112222",
) -> dict:
    """Build a temporary experiment VM (`temporary=true`, `DELETE`) like Issue #2/#66."""
    return {
        "id": vm_id,
        "name": name,
        "zone": f"projects/{PROJECT}/zones/{ZONE}",
        "machineType": f"zones/{ZONE}/machineTypes/{MACHINE}",
        "status": status,
        "labels": {
            "app": "assetink",
            "role": "diffusion",
            "temporary": "true",
        },
        "scheduling": {
            "instanceTerminationAction": "DELETE",
            "maxRunDuration": {"seconds": "3600"},
        },
        "guestAccelerators": [
            {
                "acceleratorCount": 1,
                "acceleratorType": f"zones/{ZONE}/acceleratorTypes/nvidia-tesla-a100",
            }
        ],
        "disks": [
            {
                "boot": True,
                "autoDelete": True,
                "source": f"projects/{PROJECT}/zones/{ZONE}/disks/{name}",
            }
        ],
    }


def make_unrelated_vm(
    name: str = "prod-analytics-cpu-01",
    *,
    status: str = "RUNNING",
    vm_id: str = "5555666677778888",
) -> dict:
    """Build a non-AssetInk GCE VM that Studio must never touch."""
    return {
        "id": vm_id,
        "name": name,
        "zone": f"projects/{PROJECT}/zones/{ZONE}",
        "machineType": f"zones/{ZONE}/machineTypes/e2-standard-8",
        "status": status,
        "labels": {"env": "production", "team": "data"},
        "scheduling": {"instanceTerminationAction": "STOP"},
        "guestAccelerators": [],
        "disks": [
            {
                "boot": True,
                "autoDelete": False,
                "source": f"projects/{PROJECT}/zones/{ZONE}/disks/{name}",
            }
        ],
    }


_ORIG_SUBPROCESS_RUN = subprocess.run
_ORIG_SUBPROCESS_POPEN = subprocess.Popen


def _completed(stdout: str = "", stderr: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=["gcloud"], returncode=returncode, stdout=stdout, stderr=stderr)


class _FastTickEvent(threading.Event):
    """Real threading.Event whose wait() caps real wall-clock sleep for fast deterministic tests."""

    def __init__(self, cap_seconds: float = 0.005):
        super().__init__()
        self._cap = cap_seconds

    def wait(self, timeout: float | None = None) -> bool:
        if timeout is None:
            return super().wait(None)
        return super().wait(min(timeout, self._cap))


class _FakeHttpResponse:
    """Context-manager response stub for urllib.request.build_opener().open()."""

    def __init__(self, payload: dict):
        self._raw = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self, *args, **kwargs):
        return self._raw.read(*args, **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self._raw.close()
        return False


class _StudioTestCase(unittest.TestCase):
    """Base test case asserting zero lingering `studio-gpu` threads after every test."""

    def _studio_threads(self) -> list[threading.Thread]:
        return [t for t in threading.enumerate() if t.name == "studio-gpu" and t.is_alive()]

    def setUp(self) -> None:
        super().setUp()
        self.assertEqual(
            self._studio_threads(),
            [],
            "Pre-existing studio-gpu thread found before test start",
        )

    def tearDown(self) -> None:
        # Give freshly exited daemon threads a brief moment to finish unwinding.
        deadline = time.monotonic() + 2.0
        while self._studio_threads() and time.monotonic() < deadline:
            time.sleep(0.01)
        leftovers = self._studio_threads()
        self.assertEqual(
            leftovers,
            [],
            f"Dangling studio-gpu thread(s) left alive after test: {leftovers}",
        )
        super().tearDown()

    def wait_state(self, session: Session, expected: str, *, timeout: float = 4.0) -> dict:
        deadline = time.monotonic() + timeout
        snap = session.snapshot()
        while snap["state"] != expected and time.monotonic() < deadline:
            time.sleep(0.008)
            snap = session.snapshot()
        self.assertEqual(
            snap["state"],
            expected,
            f"Expected state {expected!r}, got snapshot: {snap}",
        )
        return snap


class _MockedGceHarness:
    """Stateful in-memory GCE / SSH / HTTP / socket mock for `Compute` tests.

    Intercepts `subprocess.run`, `subprocess.Popen`, `urllib.request.build_opener`,
    `socket.socket`, and `os.killpg` inside `server.studio.gce` so NO real `gcloud`,
    SSH, or network call can ever occur.
    """

    def __init__(
        self,
        *,
        initial_vms: list[dict] | None = None,
        billing_enabled: bool = True,
        a100_quota_limit: int = 1,
        a100_quota_usage: int = 0,
        port_in_use: bool = False,
        health_payload: dict | None = None,
    ):
        self.vms: list[dict] = [json.loads(json.dumps(v)) for v in (initial_vms or [])]
        self.billing_enabled = billing_enabled
        self.a100_quota_limit = a100_quota_limit
        self.a100_quota_usage = a100_quota_usage
        self.port_in_use = port_in_use
        self.health_payload = health_payload or {
            "status": "ready",
            "server_kind": "gpu",
            "model_loaded": True,
            "gpu": {"available": True, "device_name": "NVIDIA A100-SXM4-40GB"},
        }
        self.commands: list[list[str]] = []
        self.run_kwargs: list[dict] = []
        self.popen_commands: list[list[str]] = []
        self.killed_signals: list[tuple[int, int]] = []
        self.health_calls: int = 0
        self.ssh_commands: list[str] = []
        self.boot_id = "boot-uuid-initial-001"
        self.phase_sequence = ["driver", "packages", "model"]
        self._phase_idx = 0
        self.next_vm_id = VM_ID
        self.stop_leaves_status = "TERMINATED"

    def _find_studio_vm(self) -> dict | None:
        for vm in self.vms:
            if vm["name"] == NAME and vm["zone"].endswith("/" + ZONE):
                return vm
        return None

    def fake_run(self, cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
        # Allow local pure-Python plan_gpu_vm.py CLI (called by create_args via subprocess.check_output).
        if len(cmd) >= 2 and cmd[0] == sys.executable and cmd[1] == str(PLANNER):
            return _ORIG_SUBPROCESS_RUN(cmd, **kwargs)
        self.commands.append(list(cmd))
        self.run_kwargs.append(dict(kwargs))
        assert cmd[0] == "gcloud", f"Unexpected non-gcloud command: {cmd}"
        assert kwargs.get("shell", False) is False
        assert kwargs.get("stdin") is subprocess.DEVNULL
        assert kwargs.get("env", {}).get("CLOUDSDK_CORE_DISABLE_PROMPTS") == "1"

        sub = cmd[1:4]
        if sub == ["compute", "instances", "list"]:
            return _completed(stdout=json.dumps(self.vms))

        if sub == ["billing", "projects", "describe"]:
            proj = cmd[4]
            return _completed(
                stdout=json.dumps({"billingEnabled": self.billing_enabled, "projectId": proj})
            )

        if sub == ["compute", "regions", "describe"]:
            return _completed(
                stdout=json.dumps(
                    {
                        "quotas": [
                            {
                                "metric": "NVIDIA_A100_GPUS",
                                "limit": self.a100_quota_limit,
                                "usage": self.a100_quota_usage,
                            }
                        ]
                    }
                )
            )

        if sub == ["compute", "instances", "create"]:
            vm_name = cmd[4]
            owner = ""
            max_seconds = 7200
            term_action = "STOP"
            for arg in cmd:
                if arg.startswith("--labels="):
                    for part in arg.split("=", 1)[1].split(","):
                        k, v = part.split("=", 1)
                        if k == "studio":
                            owner = v
                elif arg.startswith("--max-run-duration="):
                    max_seconds = int(arg.split("=", 1)[1].rstrip("m")) * 60
                elif arg.startswith("--instance-termination-action="):
                    term_action = arg.split("=", 1)[1]
            vm = make_studio_vm(
                vm_id=self.next_vm_id,
                name=vm_name,
                status="RUNNING",
                owner=owner,
                max_run_seconds=max_seconds,
                termination_action=term_action,
            )
            self.vms.append(vm)
            return _completed(stdout="")

        if sub == ["compute", "instances", "set-scheduling"]:
            vm = self._find_studio_vm()
            assert vm is not None
            for arg in cmd:
                if arg.startswith("--max-run-duration="):
                    mins = int(arg.split("=", 1)[1].rstrip("m"))
                    vm["scheduling"]["maxRunDuration"] = {"seconds": str(mins * 60)}
                elif arg.startswith("--instance-termination-action="):
                    vm["scheduling"]["instanceTerminationAction"] = arg.split("=", 1)[1]
            return _completed(stdout="")

        if sub == ["compute", "instances", "start"]:
            vm = self._find_studio_vm()
            assert vm is not None
            vm["status"] = "RUNNING"
            return _completed(stdout="")

        if sub == ["compute", "instances", "describe"]:
            vm = self._find_studio_vm()
            if vm is None:
                return _completed(returncode=1, stderr="ERROR: resource was not found")
            return _completed(stdout=json.dumps(vm))

        if sub == ["compute", "instances", "stop"]:
            vm_name = cmd[4]
            assert vm_name == NAME, f"Refusing mocked stop of non-studio VM {vm_name}"
            vm = self._find_studio_vm()
            assert vm is not None
            vm["status"] = self.stop_leaves_status
            return _completed(stdout="")

        if cmd[1:3] == ["compute", "scp"]:
            return _completed(stdout="")

        if cmd[1:3] == ["compute", "ssh"]:
            remote_cmd = next(
                (a.split("=", 1)[1] for a in cmd if a.startswith("--command=")), ""
            )
            self.ssh_commands.append(remote_cmd)
            if "boot_id" in remote_cmd:
                return _completed(stdout=self.boot_id)
            if ".phase" in remote_cmd and remote_cmd.startswith("cat "):
                phase = self.phase_sequence[min(self._phase_idx, len(self.phase_sequence) - 1)]
                self._phase_idx += 1
                return _completed(stdout=phase)
            return _completed(stdout="")

        raise AssertionError(f"Unhandled mocked gcloud command: {cmd}")

    def fake_popen(self, cmd: list[str], **kwargs):
        if len(cmd) >= 2 and cmd[0] == sys.executable and cmd[1] == str(PLANNER):
            return _ORIG_SUBPROCESS_POPEN(cmd, **kwargs)
        self.popen_commands.append(list(cmd))
        proc = Mock()
        proc.pid = 424242
        proc.poll.return_value = None

        def _wait(timeout=None):
            proc.poll.return_value = 0
            return 0

        proc.wait.side_effect = _wait
        return proc

    def fake_killpg(self, pid: int, sig: int) -> None:
        self.killed_signals.append((pid, sig))

    def fake_build_opener(self, *handlers):
        # Verify proxy handler is explicitly empty (no proxy bypass/leakage).
        proxy_handlers = [h for h in handlers if isinstance(h, urllib.request.ProxyHandler)]
        assert proxy_handlers and proxy_handlers[0].proxies == {}

        harness = self

        class _Opener:
            def open(self, url, timeout=None):
                assert url == URL + "/health", f"Unexpected URL accessed: {url}"
                harness.health_calls += 1
                return _FakeHttpResponse(harness.health_payload)

        return _Opener()

    def fake_socket(self, *args, **kwargs):
        harness = self

        class _Sock:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def bind(self, addr):
                assert addr == ("127.0.0.1", PORT)
                if harness.port_in_use:
                    raise OSError("Address already in use")

        return _Sock()

    def patches(self):
        return (
            patch("server.studio.gce.subprocess.run", side_effect=self.fake_run),
            patch("server.studio.gce.subprocess.Popen", side_effect=self.fake_popen),
            patch("server.studio.gce.os.killpg", side_effect=self.fake_killpg),
            patch("server.studio.gce.urllib.request.build_opener", side_effect=self.fake_build_opener),
            patch("server.studio.gce.socket.socket", side_effect=self.fake_socket),
        )


# ---------------------------------------------------------------------------
# 1. VM Scope Protection
# ---------------------------------------------------------------------------


class TestVmScopeProtection(_StudioTestCase):
    def test_studio_constants_are_pinned(self):
        self.assertEqual(NAME, "assetink-gpu-studio-a100")
        self.assertEqual(ZONE, "asia-northeast1-c")
        self.assertEqual(MACHINE, "a2-highgpu-1g")
        self.assertEqual(PORT, 18008)
        self.assertEqual(URL, "http://127.0.0.1:18008")

    def test_compute_rejects_malformed_or_injection_config(self):
        bad_projects = [
            "",
            "short",
            "UPPERCASE-PROJ",
            "proj_with_underscore",
            "--project=evil",
            "proj;rm -rf /",
            "a" * 31,
            "-leading-dash",
            "trailing-dash-",
        ]
        for proj in bad_projects:
            with self.subTest(project=proj):
                with self.assertRaises(ValueError):
                    Compute(proj, OWNER, 60)

        for bad_minutes in (0, -10, 721, 9999):
            with self.subTest(minutes=bad_minutes):
                with self.assertRaises(ValueError):
                    Compute(PROJECT, OWNER, bad_minutes)

        for bad_owner in ("", "1234", "G" * 24, "1" * 23, "1" * 25, "a" * 23 + ";"):
            with self.subTest(owner=bad_owner):
                with self.assertRaises(ValueError):
                    Compute(PROJECT, bad_owner, 60)

    def test_create_args_enforces_studio_scope_and_rejects_tampered_plans(self):
        args = create_args(PROJECT, OWNER, 90)
        self.assertEqual(args[:5], ["gcloud", "compute", "instances", "create", NAME])
        self.assertIn(f"--project={PROJECT}", args)
        self.assertIn(f"--zone={ZONE}", args)
        self.assertIn(f"--machine-type={MACHINE}", args)
        self.assertIn("--provisioning-model=STANDARD", args)
        self.assertIn("--instance-termination-action=STOP", args)
        self.assertIn("--max-run-duration=90m", args)
        self.assertIn("--no-service-account", args)
        self.assertIn("--no-scopes", args)
        self.assertIn("--boot-disk-auto-delete", args)
        self.assertIn(
            f"--labels=app=assetink,role=diffusion,temporary=false,studio={OWNER}",
            args,
        )
        self.assertNotIn("--instance-termination-action=DELETE", args)

        tampered_outputs = [
            # Wrong VM name (experiment VM)
            f"gcloud compute instances create {EXPERIMENT_VM_NAME} --instance-termination-action=STOP --max-run-duration=90m",
            # Termination action DELETE instead of STOP
            f"gcloud compute instances create {NAME} --instance-termination-action=DELETE --max-run-duration=90m",
            # Wrong max run duration
            f"gcloud compute instances create {NAME} --instance-termination-action=STOP --max-run-duration=180m",
            # Different subcommand
            f"gcloud compute instances delete {NAME} --instance-termination-action=STOP --max-run-duration=90m",
        ]
        for fake_out in tampered_outputs:
            with self.subTest(fake_out=fake_out):
                with patch("server.studio.gce.subprocess.check_output", return_value=fake_out):
                    with self.assertRaisesRegex(StudioError, "Invalid Studio VM plan"):
                        create_args(PROJECT, OWNER, 90)

    def test_preflight_refuses_experiment_non_assetink_and_non_matching_vms(self):
        cases = [
            ("only_temporary_experiment_vm", [make_experiment_vm()], None),
            (
                "studio_plus_experiment_vm",
                [make_studio_vm(status="TERMINATED"), make_experiment_vm()],
                VM_ID,
            ),
            ("non_assetink_vm", [make_unrelated_vm()], None),
            (
                "namesake_in_other_zone",
                [make_studio_vm(zone=f"projects/{PROJECT}/zones/us-central1-a")],
                None,
            ),
            (
                "studio_name_with_temporary_true",
                [make_studio_vm(temporary="true")],
                None,
            ),
            (
                "studio_name_owned_by_other_user",
                [make_studio_vm(owner=OTHER_OWNER)],
                None,
            ),
            (
                "studio_name_wrong_app_label",
                [make_studio_vm(app="other-app")],
                None,
            ),
            (
                "studio_name_wrong_role_label",
                [make_studio_vm(role="training")],
                None,
            ),
            (
                "studio_name_wrong_machine_type",
                [make_studio_vm(machine_type=f"zones/{ZONE}/machineTypes/a3-highgpu-1g")],
                None,
            ),
            (
                "studio_name_wrong_gpu_type",
                [make_studio_vm(accelerator_type=f"zones/{ZONE}/acceleratorTypes/nvidia-h100-80gb")],
                None,
            ),
            (
                "studio_name_two_gpus",
                [make_studio_vm(accelerator_count=2)],
                None,
            ),
            (
                "studio_name_mismatched_saved_id",
                [make_studio_vm(vm_id="1111222233334444")],
                VM_ID,
            ),
            (
                "studio_name_already_running",
                [make_studio_vm(status="RUNNING")],
                VM_ID,
            ),
            (
                "studio_name_staging",
                [make_studio_vm(status="STAGING")],
                VM_ID,
            ),
            (
                "saved_vm_missing_from_inventory",
                [],
                VM_ID,
            ),
        ]
        for label, vms, saved_id in cases:
            with self.subTest(case=label):
                harness = _MockedGceHarness(initial_vms=vms)
                cloud = Compute(PROJECT, OWNER, 120)
                with patch("server.studio.gce.subprocess.run", side_effect=harness.fake_run), patch(
                    "server.studio.gce.socket.socket", side_effect=harness.fake_socket
                ):
                    with self.assertRaises(StudioError):
                        cloud.preflight(saved_id)
                # Only inventory list was queried; no mutating commands ever ran.
                self.assertEqual(len(harness.commands), 1)
                self.assertEqual(harness.commands[0][1:4], ["compute", "instances", "list"])
                self.assertIn("--filter=labels.app=assetink OR name~^assetink-gpu-", harness.commands[0])

    def test_power_off_ignores_experiment_and_non_assetink_vms_and_never_deletes(self):
        # Case A: Inventory contains ONLY temporary experiment VM + non-AssetInk VM.
        harness = _MockedGceHarness(
            initial_vms=[
                make_experiment_vm(EXPERIMENT_VM_NAME, status="RUNNING"),
                make_unrelated_vm("prod-db-01", status="RUNNING"),
                make_studio_vm(zone=f"projects/{PROJECT}/zones/us-central1-a", status="RUNNING"),
            ]
        )
        cloud = Compute(PROJECT, OWNER, 120)
        with patch("server.studio.gce.subprocess.run", side_effect=harness.fake_run):
            result = cloud.power_off(None)
        self.assertIsNone(result)
        self.assertEqual(len(harness.commands), 1)
        self.assertEqual(harness.commands[0][1:4], ["compute", "instances", "list"])
        # All non-studio VMs remain untouched and RUNNING.
        self.assertTrue(all(v["status"] == "RUNNING" for v in harness.vms))

        # Case B: Inventory contains owned Studio VM alongside experiment + unrelated VMs.
        studio_vm = make_studio_vm(status="RUNNING")
        exp_vm = make_experiment_vm(EXPERIMENT_VM_NAME, status="RUNNING")
        other_vm = make_unrelated_vm("prod-db-01", status="RUNNING")
        harness2 = _MockedGceHarness(initial_vms=[exp_vm, other_vm, studio_vm])
        with patch("server.studio.gce.subprocess.run", side_effect=harness2.fake_run):
            stopped_id = cloud.power_off(VM_ID)
        self.assertEqual(stopped_id, VM_ID)
        stop_cmds = [c for c in harness2.commands if c[1:4] == ["compute", "instances", "stop"]]
        delete_cmds = [c for c in harness2.commands if "delete" in c]
        self.assertEqual(len(stop_cmds), 1)
        self.assertEqual(stop_cmds[0][4], NAME)
        self.assertIn(f"--zone={ZONE}", stop_cmds[0])
        self.assertEqual(delete_cmds, [])
        # Only Studio VM transitioned to TERMINATED; experiment and unrelated VMs untouched.
        statuses = {v["name"]: v["status"] for v in harness2.vms}
        self.assertEqual(statuses[NAME], "TERMINATED")
        self.assertEqual(statuses[EXPERIMENT_VM_NAME], "RUNNING")
        self.assertEqual(statuses["prod-db-01"], "RUNNING")

    def test_power_off_refuses_namesake_with_temporary_true_or_wrong_owner(self):
        for label, bad_vm in (
            ("temporary_true", make_studio_vm(status="RUNNING", temporary="true")),
            ("other_owner", make_studio_vm(status="RUNNING", owner=OTHER_OWNER)),
            ("wrong_id", make_studio_vm(status="RUNNING", vm_id="9999999999999999")),
            ("termination_delete", make_studio_vm(status="RUNNING", termination_action="DELETE")),
            ("wrong_disk_source", make_studio_vm(status="RUNNING", disk_source=f"projects/{PROJECT}/zones/{ZONE}/disks/{EXPERIMENT_VM_NAME}")),
        ):
            with self.subTest(case=label):
                harness = _MockedGceHarness(initial_vms=[bad_vm])
                cloud = Compute(PROJECT, OWNER, 120)
                with patch("server.studio.gce.subprocess.run", side_effect=harness.fake_run):
                    with self.assertRaises(StudioError):
                        cloud.power_off(VM_ID)
                self.assertEqual(len(harness.commands), 1)
                self.assertEqual(harness.vms[0]["status"], "RUNNING")


# ---------------------------------------------------------------------------
# 2. Disk Preservation & Billing Separation
# ---------------------------------------------------------------------------


class TestDiskPreservationAndBillingSeparation(_StudioTestCase):
    def test_check_enforces_disk_and_stop_termination_invariants(self):
        cloud = Compute(PROJECT, OWNER, 120)
        # Valid Studio VM passes.
        valid = make_studio_vm()
        self.assertIs(cloud.check(valid, VM_ID), valid)

        invalid_variants = [
            ("delete_on_termination", make_studio_vm(termination_action="DELETE")),
            ("disk_auto_delete_false", make_studio_vm(disk_auto_delete=False)),
            ("disk_not_boot", make_studio_vm(disk_boot=False)),
            ("wrong_disk_source", make_studio_vm(disk_source=f"projects/{PROJECT}/zones/{ZONE}/disks/other-disk")),
            (
                "extra_attached_disk",
                make_studio_vm(
                    extra_disks=[
                        {"boot": False, "autoDelete": False, "source": f"projects/{PROJECT}/zones/{ZONE}/disks/extra"}
                    ]
                ),
            ),
        ]
        for label, vm in invalid_variants:
            with self.subTest(case=label):
                with self.assertRaisesRegex(StudioError, "VM identity or safety settings differ"):
                    cloud.check(vm, VM_ID)

    def test_stop_transitions_to_terminated_preserves_disk_and_resumes_without_recreating(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        harness = _MockedGceHarness(initial_vms=[])
        now = [10000.0]

        with harness.patches()[0], harness.patches()[1], harness.patches()[2], harness.patches()[3], harness.patches()[4]:
            session = Session(
                PROJECT,
                120,
                directory=Path(tmp.name),
                factory=Compute,
                clock=lambda: now[0],
            )
            self.addCleanup(session.close)
            session.cancel = _FastTickEvent(0.002)

            # Session 1: creates Studio VM once, boots, forwards, reaches ready.
            self.assertTrue(session.action("start", None))
            ready1 = self.wait_state(session, "ready")
            self.assertEqual(ready1["url"], URL)
            self.assertTrue(ready1["cached"])

            # Stop session 1 -> TERMINATED, disk preserved, never deleted.
            now[0] += 1800  # 30 minutes of GPU runtime
            self.assertTrue(session.action("stop", ready1["session"]))
            off1 = self.wait_state(session, "off")
            self.assertTrue(off1["cached"])
            self.assertEqual(off1["seconds"], 1800)
            self.assertAlmostEqual(off1["estimatedUsd"], round(1800 * HOURLY_USD / 3600, 4))
            self.assertEqual(off1["diskMonthlyUsd"], DISK_MONTHLY_USD)

            studio_vm = harness._find_studio_vm()
            self.assertIsNotNone(studio_vm)
            self.assertEqual(studio_vm["status"], "TERMINATED")
            self.assertEqual(studio_vm["scheduling"]["instanceTerminationAction"], "STOP")
            self.assertEqual(len(studio_vm["disks"]), 1)
            self.assertTrue(studio_vm["disks"][0]["source"].endswith("/disks/" + NAME))

            # Advance clock while stopped: GPU cost stays frozen; disk monthly rate remains separate.
            now[0] += 86400
            snap_after_day = session.snapshot()
            self.assertEqual(snap_after_day["seconds"], 1800)
            self.assertEqual(snap_after_day["estimatedUsd"], off1["estimatedUsd"])
            self.assertEqual(snap_after_day["diskMonthlyUsd"], DISK_MONTHLY_USD)
            self.assertEqual(snap_after_day["hourlyUsd"], HOURLY_USD)

            # Session 2 with different maxMinutes: updates scheduling (STOP) & calls `start` (NOT `create`).
            session.minutes = 60
            session.cloud.minutes = 60
            harness._phase_idx = 0
            self.assertTrue(session.action("start", None))
            ready2 = self.wait_state(session, "ready")
            self.assertEqual(ready2["maxMinutes"], 60)
            self.assertTrue(ready2["cached"])
            self.assertTrue(session.action("stop", ready2["session"]))
            self.wait_state(session, "off")

        create_cmds = [c for c in harness.commands if c[1:4] == ["compute", "instances", "create"]]
        start_cmds = [c for c in harness.commands if c[1:4] == ["compute", "instances", "start"]]
        stop_cmds = [c for c in harness.commands if c[1:4] == ["compute", "instances", "stop"]]
        sched_cmds = [c for c in harness.commands if c[1:4] == ["compute", "instances", "set-scheduling"]]
        delete_cmds = [c for c in harness.commands if "delete" in c]

        self.assertEqual(len(create_cmds), 1)
        self.assertEqual(len(start_cmds), 1)
        self.assertEqual(len(stop_cmds), 2)
        self.assertEqual(len(sched_cmds), 1)
        self.assertIn("--max-run-duration=60m", sched_cmds[0])
        self.assertIn("--instance-termination-action=STOP", sched_cmds[0])
        self.assertEqual(delete_cmds, [])

    def test_power_off_requires_confirmed_terminated_status(self):
        harness = _MockedGceHarness(initial_vms=[make_studio_vm(status="RUNNING")])
        harness.stop_leaves_status = "STOPPING"
        cloud = Compute(PROJECT, OWNER, 120)
        with patch("server.studio.gce.subprocess.run", side_effect=harness.fake_run):
            with self.assertRaisesRegex(StudioError, "Waiting for Compute Engine to confirm shutdown"):
                cloud.power_off(VM_ID)
        # Once GCE reaches TERMINATED, subsequent power_off confirms cleanly without extra stop.
        harness.vms[0]["status"] = "TERMINATED"
        with patch("server.studio.gce.subprocess.run", side_effect=harness.fake_run):
            self.assertEqual(cloud.power_off(VM_ID), VM_ID)

    def test_billing_separation_clock_clamp_and_hard_cap(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        now = [50000.0]
        cloud = Mock()
        cloud.preflight.return_value = None
        cloud.owned.return_value = make_studio_vm(max_run_seconds=3600)
        cloud.ready.return_value = True
        cloud.power_off.return_value = VM_ID

        session = Session(
            PROJECT,
            60,
            directory=Path(tmp.name),
            factory=lambda *_: cloud,
            clock=lambda: now[0],
        )
        self.addCleanup(session.close)
        session.cancel = _FastTickEvent(0.005)

        initial = session.snapshot()
        self.assertEqual(initial["seconds"], 0)
        self.assertEqual(initial["estimatedUsd"], 0.0)
        self.assertEqual(initial["hourlyUsd"], HOURLY_USD)
        self.assertEqual(initial["diskMonthlyUsd"], DISK_MONTHLY_USD)
        self.assertFalse(initial["cached"])

        session.action("start", None)
        ready = self.wait_state(session, "ready")

        # Clock skew backwards must never yield negative seconds or negative USD.
        now[0] -= 500
        skewed = session.snapshot()
        self.assertEqual(skewed["seconds"], 0)
        self.assertEqual(skewed["estimatedUsd"], 0.0)
        self.assertEqual(skewed["diskMonthlyUsd"], DISK_MONTHLY_USD)

        # Normal 18-minute progression: estimatedUsd tracks ONLY GPU time, not disk storage.
        now[0] = 50000.0 + 1080
        mid = session.snapshot()
        self.assertEqual(mid["seconds"], 1080)
        self.assertAlmostEqual(mid["estimatedUsd"], round(1080 * HOURLY_USD / 3600, 4))
        self.assertEqual(mid["diskMonthlyUsd"], DISK_MONTHLY_USD)

        # Issue #93 GPU-preserving project switch: passive status snapshots preserve session/url/cost.
        for _ in range(10):
            polled = session.snapshot()
            self.assertEqual(polled["state"], "ready")
            self.assertEqual(polled["session"], ready["session"])
            self.assertEqual(polled["url"], URL)

        # Simulate long laptop sleep (10 hours) -> capped at 60m hard limit, stops cleanly.
        now[0] = 50000.0 + 36000
        off = self.wait_state(session, "off")
        self.assertEqual(off["seconds"], 3600)
        self.assertAlmostEqual(off["estimatedUsd"], round(HOURLY_USD, 4))
        self.assertEqual(off["diskMonthlyUsd"], DISK_MONTHLY_USD)
        self.assertTrue(off["cached"])

    def test_mismatched_cloud_run_limit_aborts_and_stops_vm(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cloud = Mock()
        cloud.preflight.return_value = None
        # Requested 60m (3600s) but cloud returned 120m (7200s) -> must abort and stop.
        cloud.owned.return_value = make_studio_vm(max_run_seconds=7200)
        cloud.power_off.return_value = VM_ID

        session = Session(
            PROJECT,
            60,
            directory=Path(tmp.name),
            factory=lambda *_: cloud,
            clock=lambda: 1000.0,
        )
        self.addCleanup(session.close)
        session.action("start", None)
        err = self.wait_state(session, "error")
        self.assertIn("Cloud run limit does not match", err["message"])
        cloud.boot.assert_not_called()
        cloud.forward.assert_not_called()
        cloud.power_off.assert_called_once_with(VM_ID)


# ---------------------------------------------------------------------------
# 3. Duplicate / Concurrent Start & Stop Guard
# ---------------------------------------------------------------------------


class TestConcurrentStartStopGuard(_StudioTestCase):
    def test_concurrent_start_storm_spawns_only_one_session_and_vm(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        gate = threading.Event()
        preflight_calls = 0
        power_on_calls = 0
        counter_lock = threading.Lock()

        cloud = Mock()

        def _preflight(vm_id):
            nonlocal preflight_calls
            with counter_lock:
                preflight_calls += 1
            gate.wait(timeout=2.0)
            return None

        def _power_on(vm):
            nonlocal power_on_calls
            with counter_lock:
                power_on_calls += 1

        cloud.preflight.side_effect = _preflight
        cloud.power_on.side_effect = _power_on
        cloud.owned.return_value = make_studio_vm(status="RUNNING")
        cloud.ready.return_value = True
        cloud.power_off.return_value = VM_ID

        session = Session(
            PROJECT,
            120,
            directory=Path(tmp.name),
            factory=lambda *_: cloud,
            clock=lambda: 10000.0,
        )
        self.addCleanup(session.close)
        session.cancel = _FastTickEvent(0.005)

        n_threads = 16
        barrier = threading.Barrier(n_threads)
        results: list[bool] = []
        res_lock = threading.Lock()

        def _attempt():
            barrier.wait(timeout=2.0)
            ok = session.action("start", None)
            with res_lock:
                results.append(ok)

        threads = [threading.Thread(target=_attempt) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3.0)

        self.assertEqual(results.count(True), 1)
        self.assertEqual(results.count(False), n_threads - 1)
        self.assertEqual(len(self._studio_threads()), 1)

        # Even while checking, another start is refused.
        self.assertFalse(session.action("start", None))

        gate.set()
        ready = self.wait_state(session, "ready")
        self.assertEqual(preflight_calls, 1)
        self.assertEqual(power_on_calls, 1)

        # Concurrent stop storm while ready -> serializes cleanly, single power_off.
        stop_barrier = threading.Barrier(12)
        stop_results: list[bool] = []

        def _stop_attempt(token):
            stop_barrier.wait(timeout=2.0)
            ok = session.action("stop", token)
            with res_lock:
                stop_results.append(ok)

        stop_threads = [
            threading.Thread(
                target=_stop_attempt,
                args=(ready["session"] if i < 8 else "wrong-session",),
            )
            for i in range(12)
        ]
        for t in stop_threads:
            t.start()
        for t in stop_threads:
            t.join(timeout=3.0)

        self.assertGreaterEqual(stop_results.count(True), 1)
        self.assertGreaterEqual(stop_results.count(False), 4)
        self.wait_state(session, "off")
        cloud.power_off.assert_called_once_with(VM_ID)

    def test_start_blocked_while_stopping_in_flight(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        in_power_off = threading.Event()
        release_power_off = threading.Event()
        self.addCleanup(release_power_off.set)

        cloud = Mock()
        cloud.preflight.return_value = None
        cloud.owned.return_value = make_studio_vm(status="RUNNING")
        cloud.ready.return_value = True

        def _slow_power_off(vid):
            in_power_off.set()
            release_power_off.wait(timeout=2.0)
            return vid

        cloud.power_off.side_effect = _slow_power_off
        session = Session(
            PROJECT, 120, directory=Path(tmp.name), factory=lambda *_: cloud, clock=lambda: 10000.0
        )
        self.addCleanup(session.close)
        session.cancel = _FastTickEvent(0.004)
        session.action("start", None)
        ticket = self.wait_state(session, "ready")["session"]
        session.action("stop", ticket)

        self.assertTrue(in_power_off.wait(timeout=2.0))
        self.assertEqual(session.snapshot()["state"], "stopping")
        # Concurrent starts during stopping must all be rejected.
        for _ in range(5):
            self.assertFalse(session.action("start", None))
        self.assertEqual(len(self._studio_threads()), 1)

        release_power_off.set()
        self.wait_state(session, "off")
        cloud.power_on.assert_called_once()
        cloud.power_off.assert_called_once_with(VM_ID)

    def test_concurrent_http_start_storm_returns_single_200_and_409_for_duplicates(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        gate = threading.Event()
        cloud = Mock()
        cloud.preflight.side_effect = lambda _id: (gate.wait(timeout=2.0), None)[1]
        cloud.owned.return_value = make_studio_vm(status="RUNNING")
        cloud.ready.return_value = True
        cloud.power_off.return_value = VM_ID

        session = Session(
            PROJECT,
            120,
            directory=Path(tmp.name),
            factory=lambda *_: cloud,
            clock=lambda: 10000.0,
        )
        self.addCleanup(session.close)
        session.cancel = _FastTickEvent(0.005)

        class _Quiet(AssetInkWebHandler):
            quiet = True

        with AssetInkWebServer(("127.0.0.1", 0), _Quiet) as server:
            server.studio = session
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            host = f"127.0.0.1:{server.server_port}"
            headers = {
                "Origin": "http://" + host,
                "X-AssetInk-Token": session.nonce,
            }
            n_req = 10
            barrier = threading.Barrier(n_req)
            statuses: list[int] = []
            lock = threading.Lock()

            def _post_start():
                conn = http.client.HTTPConnection(host, timeout=5)
                try:
                    barrier.wait(timeout=3.0)
                    conn.request("POST", "/studio/start", headers=headers)
                    resp = conn.getresponse()
                    resp.read()
                    with lock:
                        statuses.append(resp.status)
                finally:
                    conn.close()

            try:
                workers = [threading.Thread(target=_post_start) for _ in range(n_req)]
                for w in workers:
                    w.start()
                for w in workers:
                    w.join(timeout=5.0)
                self.assertEqual(statuses.count(200), 1)
                self.assertEqual(statuses.count(409), n_req - 1)

                gate.set()
                ready = self.wait_state(session, "ready")
                cloud.power_on.assert_called_once()
                self.assertTrue(session.action("stop", ready["session"]))
                self.wait_state(session, "off")
            finally:
                server.shutdown()
                srv_thread.join(timeout=3.0)

    def test_cancel_during_preflight_never_calls_power_on_or_power_off(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        entered = threading.Event()
        release = threading.Event()
        cloud = Mock()

        def _preflight(_id):
            entered.set()
            release.wait(timeout=2.0)
            return None

        cloud.preflight.side_effect = _preflight
        session = Session(
            PROJECT,
            120,
            directory=Path(tmp.name),
            factory=lambda *_: cloud,
            clock=lambda: 1000.0,
        )
        self.addCleanup(session.close)
        session.action("start", None)
        self.assertTrue(entered.wait(timeout=2.0))
        ticket = session.snapshot()["session"]
        self.assertTrue(session.action("stop", ticket))
        release.set()
        self.wait_state(session, "off")
        cloud.power_on.assert_not_called()
        cloud.power_off.assert_not_called()

    def test_process_lockfile_blocks_duplicate_controller_and_releases_on_error_or_close(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)

        # If factory raises during __init__, lockfile must be closed so next Session succeeds.
        def _boom(*_args):
            raise ValueError("bad config")

        with self.assertRaises(ValueError):
            Session(PROJECT, 120, directory=Path(tmp.name), factory=_boom)

        # Now real Session acquires lock cleanly.
        s1 = Session(PROJECT, 120, directory=Path(tmp.name), factory=lambda *_: Mock())
        with self.assertRaisesRegex(StudioError, "Another Studio controller is already running"):
            Session(PROJECT, 120, directory=Path(tmp.name), factory=lambda *_: Mock())

        s1.close()
        # After close, lock is released and a new Session can initialize cleanly.
        s2 = Session(PROJECT, 120, directory=Path(tmp.name), factory=lambda *_: Mock())
        self.addCleanup(s2.close)
        self.assertEqual(s2.snapshot()["state"], "off")


# ---------------------------------------------------------------------------
# 4. Idle Timer Hygiene
# ---------------------------------------------------------------------------


class TestIdleTimerHygiene(_StudioTestCase):
    def test_passive_status_and_health_polling_never_extend_30m_idle_timer(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        now = [20000.0]
        health_checks = 0

        cloud = Mock()
        cloud.preflight.return_value = None
        cloud.owned.return_value = make_studio_vm(status="RUNNING")
        cloud.power_off.return_value = VM_ID

        def _ready():
            nonlocal health_checks
            health_checks += 1
            return True

        cloud.ready.side_effect = _ready

        session = Session(
            PROJECT,
            120,
            directory=Path(tmp.name),
            factory=lambda *_: cloud,
            clock=lambda: now[0],
        )
        self.addCleanup(session.close)
        session.cancel = _FastTickEvent(0.004)

        class _Quiet(AssetInkWebHandler):
            quiet = True

        with AssetInkWebServer(("127.0.0.1", 0), _Quiet) as server:
            server.studio = session
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            host = f"127.0.0.1:{server.server_port}"
            try:
                self.assertTrue(session.action("start", None))
                self.wait_state(session, "ready")
                initial_ready_checks = health_checks
                self.assertEqual(cloud.renew.call_count, 1)

                # Step through 1785 seconds in 15-second increments while polling
                # GET /studio/status and triggering _monitor()'s 15s /health checks.
                prev_remaining = IDLE_SECONDS
                for step in range(1, 120):  # 119 * 15 = 1785s < 1800s
                    now[0] = 20000.0 + step * 15
                    if step % 10 == 0:
                        conn = http.client.HTTPConnection(host, timeout=5)
                        try:
                            conn.request("GET", "/studio/status")
                            resp = conn.getresponse()
                            body = json.loads(resp.read().decode("utf-8"))
                            self.assertEqual(resp.status, 200)
                            self.assertEqual(body["state"], "ready")
                            self.assertLess(body["remaining"], prev_remaining)
                            prev_remaining = body["remaining"]
                        finally:
                            conn.close()
                    if step % 20 == 0:
                        time.sleep(0.015)  # allow _monitor() ticks & 15s /health polls

                # Confirm background /health checks actually ran during passive wait.
                self.assertGreater(health_checks, initial_ready_checks)
                # Passive /health & /studio/status MUST NEVER call renew() again!
                self.assertEqual(cloud.renew.call_count, 1)
                self.assertEqual(session.snapshot()["remaining"], 15)

                # Crossing the 30-minute (1800s) idle threshold stops the VM cleanly.
                now[0] = 20000.0 + IDLE_SECONDS
                off = self.wait_state(session, "off")
                self.assertEqual(off["reason"], "idle")
                self.assertEqual(cloud.renew.call_count, 1)
                cloud.close.assert_called_once()
                cloud.power_off.assert_called_once_with(VM_ID)
            finally:
                server.shutdown()
                srv_thread.join(timeout=3.0)

    def test_explicit_activity_refreshes_timer_coalesces_guest_renew_and_stops_when_idle(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        now = [30000.0]
        cloud = Mock()
        cloud.preflight.return_value = None
        cloud.owned.return_value = make_studio_vm(status="RUNNING")
        cloud.ready.return_value = True
        cloud.power_off.return_value = VM_ID

        session = Session(
            PROJECT,
            120,
            directory=Path(tmp.name),
            factory=lambda *_: cloud,
            clock=lambda: now[0],
        )
        self.addCleanup(session.close)
        session.cancel = _FastTickEvent(0.004)

        # Activity rejected when session is off.
        self.assertFalse(session.action("activity", None))

        session.action("start", None)
        ticket = self.wait_state(session, "ready")["session"]
        self.assertEqual(cloud.renew.call_count, 1)

        # User activity at t+20s refreshes remaining to 1800, but renew() is coalesced (<45s).
        now[0] = 30020.0
        self.assertTrue(session.action("activity", ticket))
        self.assertEqual(session.snapshot()["remaining"], IDLE_SECONDS)
        time.sleep(0.02)
        self.assertEqual(cloud.renew.call_count, 1)

        # Rapid burst of activity before t+45s does not spam guest SSH renew().
        now[0] = 30040.0
        for _ in range(5):
            self.assertTrue(session.action("activity", ticket))
        time.sleep(0.02)
        self.assertEqual(cloud.renew.call_count, 1)

        # At t+45s, _monitor() coalesces pending activity into a single guest renew().
        now[0] = 30045.0
        deadline = time.monotonic() + 2.0
        while cloud.renew.call_count < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(cloud.renew.call_count, 2)

        # Wrong/missing session token cannot refresh idle timer.
        now[0] = 31000.0
        before_rem = session.snapshot()["remaining"]
        self.assertFalse(session.action("activity", None))
        self.assertFalse(session.action("activity", "stale-ticket"))
        self.assertEqual(session.snapshot()["remaining"], before_rem)

        # Verify HTTP POST /studio/activity enforces session token & refreshes remaining.
        class _Quiet(AssetInkWebHandler):
            quiet = True

        with AssetInkWebServer(("127.0.0.1", 0), _Quiet) as server:
            server.studio = session
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            host = f"127.0.0.1:{server.server_port}"
            try:
                base_headers = {"Origin": "http://" + host, "X-AssetInk-Token": session.nonce}
                conn = http.client.HTTPConnection(host, timeout=5)
                try:
                    conn.request("POST", "/studio/activity", headers={**base_headers, "X-AssetInk-Session": "wrong"})
                    r_bad = conn.getresponse()
                    bad_body = json.loads(r_bad.read().decode("utf-8"))
                    self.assertEqual(r_bad.status, 409)
                    self.assertEqual(bad_body["remaining"], before_rem)
                finally:
                    conn.close()

                conn = http.client.HTTPConnection(host, timeout=5)
                try:
                    conn.request("POST", "/studio/activity", headers={**base_headers, "X-AssetInk-Session": ticket})
                    r_ok = conn.getresponse()
                    ok_body = json.loads(r_ok.read().decode("utf-8"))
                    self.assertEqual(r_ok.status, 200)
                    self.assertEqual(ok_body["remaining"], IDLE_SECONDS)
                finally:
                    conn.close()
            finally:
                server.shutdown()
                srv_thread.join(timeout=3.0)

        # After 1800s from last valid HTTP input (31000 + 1800 = 32800), late activity is
        # rejected and Studio stops cleanly for idle without renewing guest timer.
        now[0] = 31000.0 + IDLE_SECONDS
        self.assertFalse(session.action("activity", ticket))
        off = self.wait_state(session, "off")
        self.assertEqual(off["reason"], "idle")
        cloud.power_off.assert_called_once_with(VM_ID)

    def test_guest_watchdog_and_renew_command_contract(self):
        watchdog_text = (ROOT / "server/studio/watchdog.sh").read_text(encoding="utf-8")
        self.assertIn("assetink-idle.timer", watchdog_text)
        self.assertIn("--on-active=30min", watchdog_text)
        self.assertIn("/usr/bin/systemctl poweroff", watchdog_text)

        harness = _MockedGceHarness()
        cloud = Compute(PROJECT, OWNER, 120)
        with patch("server.studio.gce.subprocess.run", side_effect=harness.fake_run):
            cloud.renew()
        self.assertEqual(len(harness.commands), 1)
        self.assertEqual(harness.commands[0][:4], ["gcloud", "compute", "ssh", NAME])
        self.assertIn("assetink-idle.timer", harness.ssh_commands[0])
        self.assertIn("restart assetink-idle.timer", harness.ssh_commands[0])


# ---------------------------------------------------------------------------
# 5. Secret & Log Hygiene
# ---------------------------------------------------------------------------


class TestSecretAndLogHygiene(_StudioTestCase):
    TOXIC_SECRETS = (
        "ya29.a0ARrdaM9_SUPER_SECRET_OAUTH_TOKEN",
        "Authorization: Bearer sk-live-secret-99999",
        "/Users/alice/.ssh/google_compute_engine",
        "/Users/alice/.ssh/id_ed25519",
        "BEGIN OPENSSH PRIVATE KEY",
        "BEGIN PRIVATE KEY",
        "/Users/alice/.config/gcloud/service-account.json",
        "alice@corp-secret.example",
        "34.84.201.99",
        "ghp_SUPERSECRETGITHUBTOKEN12345",
    )

    def _assert_no_secrets(self, text: str) -> None:
        for secret in self.TOXIC_SECRETS:
            self.assertNotIn(secret, text, f"Leaked sensitive substring {secret!r} in: {text!r}")

    def test_compute_run_never_leaks_credentials_tokens_or_ssh_paths(self):
        toxic_blob = "\n".join(self.TOXIC_SECRETS)
        cloud = Compute(PROJECT, OWNER, 120)

        failure_cases = [
            ("generic_nonzero", _completed(stdout=toxic_blob, stderr=f"ERROR: {toxic_blob}", returncode=1)),
            ("quota_with_secrets", _completed(stderr=f"QUOTA_EXCEEDED {toxic_blob}", returncode=1)),
            (
                "exhausted_with_secrets",
                _completed(stderr=f"RESOURCE_POOL_EXHAUSTED {toxic_blob}", returncode=1),
            ),
            (
                "not_enough_resources_with_secrets",
                _completed(stderr=f"Zone does not have enough resources: {toxic_blob}", returncode=1),
            ),
        ]
        for label, completed in failure_cases:
            with self.subTest(case=label):
                with patch("server.studio.gce.subprocess.run", return_value=completed):
                    with self.assertRaises(StudioError) as ctx:
                        cloud.run("compute", "ssh", NAME, "--command=secret-flag")
                self._assert_no_secrets(str(ctx.exception))
                self.assertNotIn("secret-flag", str(ctx.exception))

        # TimeoutExpired carrying sensitive command/output/stderr must also be sanitized.
        timeout_exc = subprocess.TimeoutExpired(
            cmd=["gcloud", "compute", "ssh", toxic_blob],
            timeout=30,
            output=toxic_blob,
            stderr=toxic_blob,
        )
        with patch("server.studio.gce.subprocess.run", side_effect=timeout_exc):
            with self.assertRaises(StudioError) as ctx:
                cloud.run("compute", "ssh", NAME)
        self._assert_no_secrets(str(ctx.exception))

        # OSError carrying sensitive path must also be sanitized.
        with patch(
            "server.studio.gce.subprocess.run",
            side_effect=OSError(f"cannot open {self.TOXIC_SECRETS[2]}"),
        ):
            with self.assertRaises(StudioError) as ctx:
                cloud.run("compute", "instances", "list")
        self._assert_no_secrets(str(ctx.exception))

    def test_snapshot_http_responses_and_state_file_hygiene(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        state_dir = Path(tmp.name) / "studio-state"
        toxic_stderr = "ERROR: " + " | ".join(self.TOXIC_SECRETS)

        harness = _MockedGceHarness()

        session = Session(
            PROJECT,
            120,
            directory=state_dir,
            factory=lambda p, o, m: Compute(p, o, m),
            clock=lambda: 10000.0,
        )
        self.addCleanup(session.close)
        session.cancel = _FastTickEvent(0.005)
        owner_secret = session.record["owner"]

        # Verify state directory permissions are owner-only (0o700).
        self.assertEqual(stat.S_IMODE(state_dir.stat().st_mode), 0o700)

        captured_logs: list[str] = []

        class _CapturingHandler(AssetInkWebHandler):
            quiet = False

            def log_message(self, format: str, *args) -> None:
                captured_logs.append(format % args)

        with AssetInkWebServer(("127.0.0.1", 0), _CapturingHandler) as server:
            server.studio = session
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            host = f"127.0.0.1:{server.server_port}"
            try:
                # 1. Start fails with toxic stderr from gcloud -> sanitized HTTP snapshot.
                with patch(
                    "server.studio.gce.subprocess.run",
                    return_value=_completed(stderr=toxic_stderr, returncode=1),
                ):
                    conn = http.client.HTTPConnection(host, timeout=5)
                    try:
                        conn.request(
                            "POST",
                            "/studio/start",
                            headers={
                                "Origin": "http://" + host,
                                "X-AssetInk-Token": session.nonce,
                                "Authorization": "Bearer sk-live-secret-99999",
                                "Cookie": "sid=super-secret-cookie",
                            },
                        )
                        resp = conn.getresponse()
                        start_body = resp.read().decode("utf-8")
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.getheader("Cache-Control"), "no-store")
                        self.assertEqual(resp.getheader("X-Frame-Options"), "DENY")
                        self.assertEqual(resp.getheader("X-Content-Type-Options"), "nosniff")
                    finally:
                        conn.close()

                    self.wait_state(session, "error")

                # Fetch status with sensitive headers -> never reflected; owner/paths/secrets absent.
                conn = http.client.HTTPConnection(host, timeout=5)
                try:
                    conn.request(
                        "GET",
                        "/studio/status",
                        headers={
                            "Authorization": "Bearer sk-live-secret-99999",
                            "Cookie": "sid=super-secret-cookie",
                        },
                    )
                    resp = conn.getresponse()
                    status_raw = resp.read().decode("utf-8")
                    self.assertEqual(resp.status, 200)
                finally:
                    conn.close()

                for payload_text in (start_body, status_raw):
                    self._assert_no_secrets(payload_text)
                    self.assertNotIn("super-secret-cookie", payload_text)
                    self.assertNotIn(owner_secret, payload_text)
                    self.assertNotIn(str(state_dir), payload_text)
                    self.assertNotIn(VM_ID, payload_text)

                # 2. Successful run saves state JSON; verify state file never stores nonce/session/tokens.
                with harness.patches()[0], harness.patches()[1], harness.patches()[2], harness.patches()[3], harness.patches()[4]:
                    self.assertTrue(session.action("start", None))
                    ready = self.wait_state(session, "ready")
                    raw_ready = json.dumps(ready)
                    self.assertNotIn(owner_secret, raw_ready)
                    self.assertNotIn(VM_ID, raw_ready)
                    self.assertTrue(ready["cached"])
                    self.assertTrue(session.action("stop", ready["session"]))
                    self.wait_state(session, "off")

                persisted = json.loads((state_dir / f"{PROJECT}.json").read_text(encoding="utf-8"))
                self.assertEqual(
                    set(persisted.keys()),
                    {"owner", "id", "active", "elapsed", "since", "limit", "stop_reason"},
                )
                self.assertEqual(persisted["stop_reason"], "manual")
                persisted_raw = json.dumps(persisted)
                self.assertNotIn(session.nonce, persisted_raw)
                self._assert_no_secrets(persisted_raw)

                # Verify HTTP access logs never record Authorization, Cookie, nonce, or secrets.
                self.assertGreaterEqual(len(captured_logs), 2)
                joined_logs = "\n".join(captured_logs)
                self._assert_no_secrets(joined_logs)
                self.assertNotIn("super-secret-cookie", joined_logs)
                self.assertNotIn(session.nonce, joined_logs)
                self.assertNotIn(owner_secret, joined_logs)
            finally:
                server.shutdown()
                srv_thread.join(timeout=3.0)

    def test_http_boundary_blocks_csrf_cross_origin_bodies_and_param_injection(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cloud = Mock()
        session = Session(PROJECT, 120, directory=Path(tmp.name), factory=lambda *_: cloud)
        self.addCleanup(session.close)

        class _Quiet(AssetInkWebHandler):
            quiet = True

        with AssetInkWebServer(("127.0.0.1", 0), _Quiet) as server:
            server.studio = session
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            host = f"127.0.0.1:{server.server_port}"

            def _send(method, path, body=b"", headers=None):
                conn = http.client.HTTPConnection(host, timeout=5)
                try:
                    conn.request(method, path, body=body, headers=headers or {})
                    resp = conn.getresponse()
                    resp.read()
                    return resp.status
                finally:
                    conn.close()

            valid_headers = {
                "Origin": "http://" + host,
                "X-AssetInk-Token": session.nonce,
            }
            try:
                # Cross-site Sec-Fetch-Site rejected on GET and POST.
                self.assertEqual(_send("GET", "/studio/status", headers={"Sec-Fetch-Site": "cross-site"}), 403)
                self.assertEqual(_send("GET", "/studio/status", headers={"Sec-Fetch-Site": "same-site"}), 403)
                self.assertEqual(_send("GET", "/studio/status", headers={"Sec-Fetch-Site": "none"}), 403)
                # Non-zero body trying to pass cloud parameters -> 403.
                self.assertEqual(
                    _send("POST", "/studio/start", body=b'{"project":"evil"}', headers=valid_headers),
                    403,
                )
                # Transfer-Encoding header -> 403.
                self.assertEqual(
                    _send(
                        "POST",
                        "/studio/start",
                        headers={**valid_headers, "Transfer-Encoding": "chunked"},
                    ),
                    403,
                )
                # Missing Origin on POST -> 403.
                self.assertEqual(
                    _send("POST", "/studio/start", headers={"X-AssetInk-Token": session.nonce}),
                    403,
                )
                # Query-string injection / unknown action -> 409 (never executes).
                self.assertEqual(
                    _send("POST", "/studio/start?project=evil&zone=us-central1-a", headers=valid_headers),
                    409,
                )
                self.assertEqual(_send("POST", "/studio/delete", headers=valid_headers), 409)
                self.assertEqual(_send("GET", "/studio/stop"), 404)
                cloud.preflight.assert_not_called()
                cloud.power_on.assert_not_called()
            finally:
                server.shutdown()
                srv_thread.join(timeout=3.0)

        # Direct handler test for non-127.0.0.1 client_address -> 403.
        fake_handler = MagicMock()
        fake_handler.server.studio = session
        fake_handler.server.server_port = 4173
        fake_handler.client_address = ("192.168.1.50", 54321)
        fake_handler.headers = {"Host": "127.0.0.1:4173", "Sec-Fetch-Site": "same-origin"}
        fake_handler.command = "GET"
        fake_handler.path = "/studio/status"
        studio_http_handle(fake_handler)
        fake_handler.send_error.assert_called_once_with(403)

    def test_web_server_cli_refuses_gpu_project_on_non_loopback_or_custom_dir(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit) as ctx1:
                web_server_main(["--gpu-project", PROJECT, "--host", "0.0.0.0"])
            self.assertEqual(ctx1.exception.code, 2)

            with self.assertRaises(SystemExit) as ctx2:
                web_server_main(["--gpu-project", PROJECT, "--host", "127.0.0.1", "--directory", tmp.name])
            self.assertEqual(ctx2.exception.code, 2)

    def test_upload_archive_contains_only_runtime_files_and_excludes_secrets_and_symlinks(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        bundle = Path(tmp.name) / "studio.tar.gz"
        archive(bundle)
        with tarfile.open(bundle, "r:gz") as tar:
            members = tar.getmembers()
            names = [m.name for m in members]
        self.assertIn("server/gpu_server.py", names)
        self.assertIn("server/studio/prepare.sh", names)
        self.assertIn("experiments/presets/mvp_inference_presets.json", names)
        for member in members:
            self.assertFalse(member.issym() or member.islnk(), f"Symlink in bundle: {member.name}")
            self.assertFalse(
                member.name.startswith((".git", ".agents", "web/", "tests/", "docs/", "fixtures/")),
                f"Unexpected non-runtime file in bundle: {member.name}",
            )
            self.assertNotIn("studio/gce.py", member.name)
            self.assertNotIn("studio/session.py", member.name)
            self.assertNotIn(".env", member.name)
            self.assertNotIn(".ssh", member.name)
            self.assertNotIn("credential", member.name.lower())

        # Verify remote prepare.sh enforces loopback-only GPU server, telemetry off, flock,
        # Studio safety invariants, and Wave 6 performance/quality defaults (#66/#149/#75).
        prepare_text = (ROOT / "server/studio/prepare.sh").read_text(encoding="utf-8")
        self.assertIn("--host 127.0.0.1 --port 8000", prepare_text)
        self.assertIn("--backend diffusers", prepare_text)
        self.assertIn("--dtype bf16", prepare_text)
        self.assertIn("--presets-path experiments/presets/mvp_inference_presets.json", prepare_text)
        self.assertIn("--preload-ip-adapter background", prepare_text)
        self.assertIn("--preview-preset nonlcm_karras_fast", prepare_text)
        self.assertNotIn("--enable-texture-prior", prepare_text)
        self.assertIn('"$@"', prepare_text)
        self.assertIn("HF_HUB_DISABLE_TELEMETRY=1", prepare_text)
        self.assertIn("flock -n 9", prepare_text)
        self.assertIn("NVIDIA A100", prepare_text)
        self.assertIn("sha256sum experiments/requirements-gpu.txt server/studio/prepare.sh | sha256sum", prepare_text)
        for ph in ("driver", "reboot", "packages", "model", "failed"):
            self.assertIn(ph, prepare_text)


# ---------------------------------------------------------------------------
# 6. Failure Recovery & Resource Cleanliness
# ---------------------------------------------------------------------------


class TestFailureRecovery(_StudioTestCase):
    def test_preflight_quota_billing_port_failures_recover_cleanly_on_retry(self):
        cases = [
            ("billing_disabled", dict(billing_enabled=False), "Billing is not enabled"),
            ("no_a100_quota", dict(a100_quota_limit=1, a100_quota_usage=1), "No available A100 quota"),
            ("port_in_use", dict(port_in_use=True), f"Local port {PORT} is in use"),
        ]
        for label, harness_kwargs, expected_msg in cases:
            with self.subTest(case=label):
                tmp = tempfile.TemporaryDirectory()
                self.addCleanup(tmp.cleanup)
                harness = _MockedGceHarness(**harness_kwargs)
                with harness.patches()[0], harness.patches()[1], harness.patches()[2], harness.patches()[3], harness.patches()[4]:
                    session = Session(
                        PROJECT,
                        120,
                        directory=Path(tmp.name),
                        factory=Compute,
                        clock=lambda: 10000.0,
                    )
                    self.addCleanup(session.close)
                    session.cancel = _FastTickEvent(0.004)

                    self.assertTrue(session.action("start", None))
                    err = self.wait_state(session, "error")
                    self.assertIn(expected_msg, err["message"])
                    self.assertIsNone(err["session"])
                    self.assertFalse(session.record["active"])
                    # Ensure no create/start/stop ever happened.
                    mutating = [
                        c for c in harness.commands if c[1:4] in (
                            ["compute", "instances", "create"],
                            ["compute", "instances", "start"],
                            ["compute", "instances", "stop"],
                        )
                    ]
                    self.assertEqual(mutating, [])

                    # Wait for failed worker to unwind, then fix condition and retry start!
                    if session.worker:
                        session.worker.join(timeout=2.0)
                    harness.billing_enabled = True
                    harness.a100_quota_usage = 0
                    harness.port_in_use = False

                    self.assertTrue(session.action("start", None))
                    ready = self.wait_state(session, "ready")
                    self.assertEqual(ready["message"], "")
                    self.assertTrue(session.action("stop", ready["session"]))
                    self.wait_state(session, "off")

    def test_quota_exceeded_and_resource_exhausted_during_power_on_clean_shutdown(self):
        for label, stderr_text, expected in (
            ("quota_exceeded", "ERROR: QUOTA_EXCEEDED for NVIDIA_A100_GPUS", "Insufficient Compute Engine quota."),
            ("pool_exhausted", "ERROR: RESOURCE_POOL_EXHAUSTED in asia-northeast1-c", "No A100 is available in Tokyo. Try again later."),
            ("unexpected_exit_code", "INTERNAL_FAULT code=42", "gcloud failed at compute instances. Check access and connectivity."),
        ):
            with self.subTest(case=label):
                tmp = tempfile.TemporaryDirectory()
                self.addCleanup(tmp.cleanup)
                harness = _MockedGceHarness()
                orig_run = harness.fake_run

                def _failing_create(cmd, **kwargs):
                    if cmd[1:4] == ["compute", "instances", "create"]:
                        return _completed(stderr=stderr_text, returncode=1)
                    return orig_run(cmd, **kwargs)

                with patch("server.studio.gce.subprocess.run", side_effect=_failing_create), patch(
                    "server.studio.gce.subprocess.Popen", side_effect=harness.fake_popen
                ), patch("server.studio.gce.os.killpg", side_effect=harness.fake_killpg), patch(
                    "server.studio.gce.urllib.request.build_opener", side_effect=harness.fake_build_opener
                ), patch("server.studio.gce.socket.socket", side_effect=harness.fake_socket):
                    session = Session(
                        PROJECT,
                        120,
                        directory=Path(tmp.name),
                        factory=Compute,
                        clock=lambda: 10000.0,
                    )
                    self.addCleanup(session.close)
                    session.cancel = _FastTickEvent(0.004)
                    session.action("start", None)
                    err = self.wait_state(session, "error")
                    self.assertEqual(err["message"], expected)
                    self.assertFalse(session.record["active"])
                    self.assertIsNone(err["session"])

    def test_ssh_timeout_boot_phase_failed_and_reboot_loop_stop_vm(self):
        # Case A: SSH times out all 32 attempts during boot().
        cloud = Compute(PROJECT, OWNER, 120)
        waits: list[int] = []
        with patch(
            "server.studio.gce.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["gcloud"], timeout=30),
        ):
            with self.assertRaisesRegex(StudioError, "SSH or the idle timer did not start"):
                cloud.boot(lambda s: waits.append(s), lambda p: None)
        self.assertEqual(len(waits), 32)

        # Case B: .phase reports "failed" -> raises StudioError & Session stops VM cleanly.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        harness = _MockedGceHarness()
        harness.phase_sequence = ["driver", "failed"]
        with harness.patches()[0], harness.patches()[1], harness.patches()[2], harness.patches()[3], harness.patches()[4]:
            session = Session(
                PROJECT, 120, directory=Path(tmp.name), factory=Compute, clock=lambda: 10000.0
            )
            self.addCleanup(session.close)
            session.cancel = _FastTickEvent(0.001)
            session.action("start", None)
            err = self.wait_state(session, "error")
            self.assertIn("GPU setup failed", err["message"])
            self.assertEqual(harness._find_studio_vm()["status"], "TERMINATED")
            self.assertFalse(session.record["active"])

        # Case C: VM reboots twice (driver never becomes available after reboot).
        cloud2 = Compute(PROJECT, OWNER, 120)
        harness2 = _MockedGceHarness()
        harness2.phase_sequence = ["reboot", "reboot"]
        boot_ids = iter(["boot-1", "boot-2"])
        orig_run = harness2.fake_run

        def _two_reboots(cmd, **kwargs):
            if cmd[1:3] == ["compute", "ssh"] and any("boot_id" in a for a in cmd):
                return _completed(stdout=next(boot_ids))
            return orig_run(cmd, **kwargs)

        phases_seen: list[str] = []
        with patch("server.studio.gce.subprocess.run", side_effect=_two_reboots):
            with self.assertRaisesRegex(StudioError, "driver did not become available after reboot"):
                cloud2.boot(lambda s: None, lambda p: phases_seen.append(p))
        self.assertEqual(phases_seen, ["reboot", "reboot"])

    def test_startup_20_minute_timeout_stops_vm_cleanly(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        now = [1000.0]
        cloud = Mock()
        cloud.preflight.return_value = None
        cloud.owned.return_value = make_studio_vm(status="RUNNING")
        cloud.power_off.return_value = VM_ID

        def _slow_boot(wait, phase):
            phase("packages")
            now[0] += 20 * 60  # Exceed 20-minute startup deadline
            wait(0)

        cloud.boot.side_effect = _slow_boot
        session = Session(
            PROJECT,
            120,
            directory=Path(tmp.name),
            factory=lambda *_: cloud,
            clock=lambda: now[0],
        )
        self.addCleanup(session.close)
        session.action("start", None)
        err = self.wait_state(session, "error")
        self.assertEqual(err["message"], "Startup timed out.")
        cloud.forward.assert_not_called()
        cloud.power_off.assert_called_once_with(VM_ID)

    def test_compute_ready_handles_starting_503_errors_dead_tunnel_and_non_a100(self):
        cloud = Compute(PROJECT, OWNER, 120)

        # Dead / absent tunnel -> StudioError.
        with self.assertRaisesRegex(StudioError, "SSH forwarding ended"):
            cloud.ready()

        dead_proc = Mock()
        dead_proc.poll.return_value = 255
        cloud.tunnel = dead_proc
        with self.assertRaisesRegex(StudioError, "SSH forwarding ended"):
            cloud.ready()

        live_proc = Mock()
        live_proc.poll.return_value = None
        cloud.tunnel = live_proc

        # HTTP 503 with {"status": "starting"} -> False (keep polling).
        starting_err = urllib.error.HTTPError(
            URL + "/health",
            503,
            "Service Unavailable",
            hdrs={},
            fp=io.BytesIO(b'{"status": "starting"}'),
        )
        opener = Mock()
        opener.open.side_effect = starting_err
        with patch("server.studio.gce.urllib.request.build_opener", return_value=opener):
            self.assertFalse(cloud.ready())

        # HTTP 500 -> StudioError("Model loading failed...").
        fatal_err = urllib.error.HTTPError(
            URL + "/health",
            500,
            "Internal Server Error",
            hdrs={},
            fp=io.BytesIO(b'{"status": "failed"}'),
        )
        opener.open.side_effect = fatal_err
        with patch("server.studio.gce.urllib.request.build_opener", return_value=opener):
            with self.assertRaisesRegex(StudioError, "Model loading failed"):
                cloud.ready()

        # Connection refused / OSError -> False (tunnel still coming up).
        opener.open.side_effect = ConnectionRefusedError("refused")
        with patch("server.studio.gce.urllib.request.build_opener", return_value=opener):
            self.assertFalse(cloud.ready())

        # Non-A100 or CPU stub server -> StudioError.
        for bad_payload in (
            {"status": "ready", "server_kind": "mock", "model_loaded": True, "gpu": {"available": False, "device_name": "cpu"}},
            {"status": "ready", "server_kind": "gpu", "model_loaded": True, "gpu": {"available": True, "device_name": "NVIDIA Tesla T4"}},
        ):
            opener.open.side_effect = None
            opener.open.return_value = _FakeHttpResponse(bad_payload)
            with patch("server.studio.gce.urllib.request.build_opener", return_value=opener):
                with self.assertRaisesRegex(StudioError, "not an A100 inference server"):
                    cloud.ready()

        # Valid A100 ready / busy -> True.
        opener.open.return_value = _FakeHttpResponse(
            {
                "status": "busy",
                "server_kind": "gpu",
                "model_loaded": True,
                "gpu": {"available": True, "device_name": "NVIDIA A100-SXM4-40GB"},
            }
        )
        with patch("server.studio.gce.urllib.request.build_opener", return_value=opener):
            self.assertTrue(cloud.ready())

    def test_compute_close_escalates_sigterm_to_sigkill_and_handles_missing_process(self):
        cloud = Compute(PROJECT, OWNER, 120)

        # Escalates SIGTERM -> SIGKILL when wait(timeout=6) times out.
        stubborn = Mock()
        stubborn.pid = 77777
        stubborn.poll.return_value = None
        stubborn.wait.side_effect = [subprocess.TimeoutExpired(cmd="ssh", timeout=6), 0]
        cloud.tunnel = stubborn
        signals: list[tuple[int, int]] = []
        with patch("server.studio.gce.os.killpg", side_effect=lambda p, s: signals.append((p, s))):
            cloud.close()
        self.assertIsNone(cloud.tunnel)
        self.assertEqual(signals, [(77777, signal.SIGTERM), (77777, signal.SIGKILL)])

        # ProcessLookupError is swallowed cleanly.
        gone = Mock()
        gone.pid = 88888
        gone.poll.return_value = None
        cloud.tunnel = gone
        with patch("server.studio.gce.os.killpg", side_effect=ProcessLookupError):
            cloud.close()
        self.assertIsNone(cloud.tunnel)

    def test_malformed_gcloud_json_and_mid_session_disconnect_or_renew_failure_stop_vm(self):
        # Case A: Malformed JSON from gcloud -> safe generic error, no raw traceback.
        tmp1 = tempfile.TemporaryDirectory()
        self.addCleanup(tmp1.cleanup)
        with patch(
            "server.studio.gce.subprocess.run",
            return_value=_completed(stdout="<html>502 Bad Gateway</html>", returncode=0),
        ):
            s1 = Session(PROJECT, 120, directory=Path(tmp1.name), factory=Compute, clock=lambda: 1000.0)
            self.addCleanup(s1.close)
            s1.action("start", None)
            err1 = self.wait_state(s1, "error")
            self.assertEqual(
                err1["message"],
                "Unexpected startup or connection error. Check Studio and Compute Engine.",
            )
            self.assertNotIn("502", err1["message"])

        # Case B: Mid-session /health loss at 15s check -> stops VM cleanly.
        tmp2 = tempfile.TemporaryDirectory()
        self.addCleanup(tmp2.cleanup)
        now = [10000.0]
        cloud2 = Mock()
        cloud2.preflight.return_value = None
        cloud2.owned.return_value = make_studio_vm(status="RUNNING")
        cloud2.ready.side_effect = [True, False]
        cloud2.power_off.return_value = VM_ID
        s2 = Session(PROJECT, 120, directory=Path(tmp2.name), factory=lambda *_: cloud2, clock=lambda: now[0])
        self.addCleanup(s2.close)
        s2.cancel = _FastTickEvent(0.004)
        s2.action("start", None)
        self.wait_state(s2, "ready")
        now[0] += 15
        err2 = self.wait_state(s2, "error")
        self.assertEqual(err2["message"], "Lost the GPU connection.")
        cloud2.close.assert_called_once()
        cloud2.power_off.assert_called_once_with(VM_ID)

        # Case C: Mid-session cloud.close() raises OSError -> STILL stops paid VM!
        tmp3 = tempfile.TemporaryDirectory()
        self.addCleanup(tmp3.cleanup)
        cloud3 = Mock()
        cloud3.preflight.return_value = None
        cloud3.owned.return_value = make_studio_vm(status="RUNNING")
        cloud3.ready.return_value = True
        cloud3.close.side_effect = OSError("tunnel kill permission denied")
        cloud3.power_off.return_value = VM_ID
        s3 = Session(PROJECT, 120, directory=Path(tmp3.name), factory=lambda *_: cloud3, clock=lambda: 10000.0)
        self.addCleanup(s3.close)
        s3.cancel = _FastTickEvent(0.004)
        s3.action("start", None)
        ticket3 = self.wait_state(s3, "ready")["session"]
        s3.action("stop", ticket3)
        err3 = self.wait_state(s3, "error")
        self.assertEqual(err3["message"], "Could not close the SSH tunnel.")
        cloud3.power_off.assert_called_once_with(VM_ID)

        # Case D: Mid-session guest timer renew() SSH timeout -> closes tunnel & stops VM.
        tmp4 = tempfile.TemporaryDirectory()
        self.addCleanup(tmp4.cleanup)
        now4 = [10000.0]
        cloud4 = Mock()
        cloud4.preflight.return_value = None
        cloud4.owned.return_value = make_studio_vm(status="RUNNING")
        cloud4.ready.return_value = True
        cloud4.renew.side_effect = [None, StudioError("Could not run gcloud. Check the installation and network.")]
        cloud4.power_off.return_value = VM_ID
        s4 = Session(PROJECT, 120, directory=Path(tmp4.name), factory=lambda *_: cloud4, clock=lambda: now4[0])
        self.addCleanup(s4.close)
        s4.cancel = _FastTickEvent(0.004)
        s4.action("start", None)
        ticket4 = self.wait_state(s4, "ready")["session"]
        now4[0] += 10
        self.assertTrue(s4.action("activity", ticket4))
        now4[0] += 40  # >= 45s since initial renew -> triggers second renew()
        err4 = self.wait_state(s4, "error")
        self.assertEqual(err4["message"], "Could not run gcloud. Check the installation and network.")
        cloud4.close.assert_called_once()
        cloud4.power_off.assert_called_once_with(VM_ID)

    def test_transient_power_off_failure_enters_unconfirmed_and_recovers_cleanly(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        entered_unconfirmed = threading.Event()
        allow_recovery = threading.Event()
        attempts = 0
        sleep_args: list[float] = []

        cloud = Mock()
        cloud.preflight.return_value = None
        cloud.owned.return_value = make_studio_vm(status="RUNNING")
        cloud.ready.return_value = True

        def _flaky_power_off(vm_id):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise StudioError("Waiting for Compute Engine to confirm shutdown.")
            return vm_id

        cloud.power_off.side_effect = _flaky_power_off

        real_sleep = time.sleep
        self.addCleanup(allow_recovery.set)

        def _selective_sleep(seconds):
            if seconds == 12:
                sleep_args.append(seconds)
                entered_unconfirmed.set()
                allow_recovery.wait(timeout=2.0)
            else:
                real_sleep(seconds)

        with patch("server.studio.session.time.sleep", side_effect=_selective_sleep):
            session = Session(
                PROJECT,
                120,
                directory=Path(tmp.name),
                factory=lambda *_: cloud,
                clock=lambda: 10000.0,
            )
            self.addCleanup(session.close)
            session.cancel = _FastTickEvent(0.004)
            session.action("start", None)
            ticket = self.wait_state(session, "ready")["session"]
            session.action("stop", ticket)

            self.assertTrue(entered_unconfirmed.wait(timeout=2.0))
            unconfirmed = session.snapshot()
            self.assertEqual(unconfirmed["state"], "unconfirmed")
            self.assertIn("Stop not confirmed", unconfirmed["message"])
            self.assertIn(NAME, unconfirmed["message"])
            # Duplicate start must be blocked while shutdown is unconfirmed!
            self.assertFalse(session.action("start", None))

            allow_recovery.set()
            off = self.wait_state(session, "off")
            self.assertEqual(off["message"], "")
            self.assertFalse(session.record["active"])
            self.assertTrue(off["cached"])

        self.assertEqual(attempts, 3)
        self.assertEqual(sleep_args, [12, 12])

    def test_unconfirmed_shutdown_preserves_original_startup_error_after_recovery(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        attempts = 0
        cloud = Mock()
        cloud.preflight.return_value = None
        cloud.owned.return_value = make_studio_vm(status="RUNNING")
        cloud.boot.side_effect = StudioError("GPU setup failed. Check ~/studio-server.log on the VM.")

        def _flaky_off(vid):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise StudioError("Waiting for Compute Engine to confirm shutdown.")
            return vid

        cloud.power_off.side_effect = _flaky_off
        real_sleep = time.sleep
        with patch(
            "server.studio.session.time.sleep",
            side_effect=lambda s: None if s == 12 else real_sleep(s),
        ):
            session = Session(
                PROJECT, 120, directory=Path(tmp.name), factory=lambda *_: cloud, clock=lambda: 10000.0
            )
            self.addCleanup(session.close)
            session.action("start", None)
            err = self.wait_state(session, "error")
            self.assertEqual(err["message"], "GPU setup failed. Check ~/studio-server.log on the VM.")
            self.assertFalse(session.record["active"])
        self.assertEqual(attempts, 2)

    def test_restart_recovery_blocks_start_until_previous_active_vm_stops(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        state_path = Path(tmp.name) / f"{PROJECT}.json"
        state_path.write_text(
            json.dumps(
                {
                    "owner": OWNER,
                    "id": VM_ID,
                    "active": True,
                    "since": 9700.0,
                    "limit": 7200,
                    "elapsed": 0,
                }
            ),
            encoding="utf-8",
        )
        gate = threading.Event()
        cloud = Mock()
        cloud.power_off.side_effect = lambda vid: (gate.wait(timeout=2.0), vid)[1]

        session = Session(
            PROJECT,
            120,
            directory=Path(tmp.name),
            factory=lambda *_: cloud,
            clock=lambda: 10000.0,
        )
        self.addCleanup(session.close)

        # Immediately enters stopping and blocks start while recovering.
        self.assertEqual(session.snapshot()["state"], "stopping")
        self.assertFalse(session.action("start", None))

        gate.set()
        off = self.wait_state(session, "off")
        self.assertTrue(off["cached"])
        self.assertEqual(off["seconds"], 300)
        self.assertFalse(session.record["active"])
        cloud.power_on.assert_not_called()
        cloud.power_off.assert_called_once_with(VM_ID)


if __name__ == "__main__":
    unittest.main()
