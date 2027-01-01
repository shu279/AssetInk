"""Single-machine Google Compute Engine adapter. No cloud arguments come from HTTP."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
PLANNER = ROOT / ".agents/skills/manage-gpu-resources/scripts/plan_gpu_vm.py"
ZONE = "asia-northeast1-c"
NAME = "assetink-gpu-studio-a100"
MACHINE = "a2-highgpu-1g"
PORT = 18008
URL = f"http://127.0.0.1:{PORT}"


class StudioError(Exception):
    """Safe error message for the local operator."""


def create_args(project, owner, minutes):
    command = subprocess.check_output([
        sys.executable, str(PLANNER), "--project", project, "--name", NAME,
        "--zone", ZONE, "--minutes", str(minutes), "--gpu", "a100",
        "--provisioning", "standard", "--studio-owner", owner,
    ], text=True)
    args = shlex.split(command)
    if (args[:5] != ["gcloud", "compute", "instances", "create", NAME]
            or "--instance-termination-action=STOP" not in args
            or f"--max-run-duration={minutes}m" not in args):
        raise StudioError("Invalid Studio VM plan. No VM started.")
    return args


def archive(target):
    """Upload the inference runtime only. Never include projects, logs or user files."""
    with tarfile.open(target, "w:gz") as tar:
        for pattern in ("server/*.py", "server/inference/*.py", "server/studio/prepare.sh",
                        "experiments/__init__.py", "experiments/hf_revision.py",
                        "experiments/requirements-gpu.txt", "experiments/presets/mvp_inference_presets.json"):
            for path in ROOT.glob(pattern):
                if path.is_file() and not path.is_symlink():
                    tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)


def _max_run_seconds(vm):
    if not isinstance(vm, dict):
        return None
    scheduling = vm.get("scheduling")
    if not isinstance(scheduling, dict):
        return None
    duration = scheduling.get("maxRunDuration")
    if not isinstance(duration, dict):
        return None
    seconds = duration.get("seconds")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, str)):
        return None
    try:
        return int(seconds)
    except ValueError:
        return None


class Compute:
    def __init__(self, project, owner, minutes):
        if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", project):
            raise ValueError("Invalid project ID")
        if not 1 <= minutes <= 720 or not re.fullmatch("[a-f0-9]{24}", owner):
            raise ValueError("Invalid Studio configuration")
        self.project, self.owner, self.minutes = project, owner, minutes
        self.flags = [f"--project={project}", f"--zone={ZONE}", "--quiet"]
        self.tunnel = None

    def run(self, *args, timeout=90):
        try:
            result = subprocess.run(
                ["gcloud", *args], timeout=timeout, text=True, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ,
                "CLOUDSDK_CORE_DISABLE_PROMPTS": "1"})
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise StudioError("Could not run gcloud. Check the installation and network.") from exc
        if result.returncode:
            # gcloud errors can contain credentials, account details and SSH commands.
            if "RESOURCE_POOL_EXHAUSTED" in result.stderr or "does not have enough resources" in result.stderr:
                raise StudioError("No A100 is available in Tokyo. Try again later.")
            if "QUOTA_EXCEEDED" in result.stderr:
                raise StudioError("Insufficient Compute Engine quota.")
            raise StudioError("gcloud failed at " + " ".join(args[:2]) + ". Check access and connectivity.")
        return result.stdout.strip()

    def inventory(self):
        return json.loads(self.run(
            "compute", "instances", "list", self.flags[0],
            "--filter=labels.app=assetink OR name~^assetink-gpu-",
            "--format=json(name,zone,machineType,status,labels,id,scheduling,disks,guestAccelerators)"))

    def check(self, vm, vm_id):
        if not isinstance(vm, dict):
            raise StudioError("VM identity or safety settings differ. Check Compute Engine.")
        labels = vm.get("labels")
        disks = vm.get("disks")
        cards = vm.get("guestAccelerators")
        scheduling = vm.get("scheduling")
        zone = vm.get("zone")
        machine_type = vm.get("machineType")
        disk = disks[0] if isinstance(disks, list) and len(disks) == 1 and isinstance(disks[0], dict) else None
        card = cards[0] if isinstance(cards, list) and len(cards) == 1 and isinstance(cards[0], dict) else None
        disk_source = disk.get("source") if disk else None
        card_type = card.get("acceleratorType") if card else None
        card_count = card.get("acceleratorCount") if card else None
        if not (vm.get("name") == NAME
                and isinstance(zone, str) and zone.endswith("/" + ZONE)
                and isinstance(machine_type, str) and machine_type.endswith("/" + MACHINE)
                and isinstance(labels, dict)
                and labels.get("app") == "assetink" and labels.get("role") == "diffusion"
                and labels.get("temporary") == "false" and labels.get("studio") == self.owner
                and isinstance(vm.get("id"), str) and vm["id"] and (not vm_id or vm["id"] == vm_id)
                and card is not None and not isinstance(card_count, bool) and card_count == 1
                and isinstance(card_type, str) and card_type.endswith("/nvidia-tesla-a100")
                and disk is not None and disk.get("boot") is True and disk.get("autoDelete") is True
                and isinstance(disk_source, str) and disk_source.endswith("/disks/" + NAME)
                and isinstance(scheduling, dict)
                and scheduling.get("instanceTerminationAction") == "STOP"):
            raise StudioError("VM identity or safety settings differ. Check Compute Engine.")
        return vm

    def owned(self, vm_id):
        vm = json.loads(self.run("compute", "instances", "describe", NAME, *self.flags,
                                 "--format=json(id,name,status,labels,machineType,zone,disks,guestAccelerators,scheduling)"))
        return self.check(vm, vm_id)

    def preflight(self, vm_id):
        machines = self.inventory()
        if not isinstance(machines, list):
            raise StudioError("Unexpected Compute Engine response. No VM started.")
        if len(machines) > 1 or any(not isinstance(vm, dict) or vm.get("name") != NAME for vm in machines):
            raise StudioError("Another AssetInk GPU VM exists. No VM started.")
        vm = self.check(machines[0], vm_id) if machines else None
        if vm and vm.get("status") != "TERMINATED":
            raise StudioError("VM already running or changing state. Check Compute Engine.")
        if not vm and vm_id:
            raise StudioError("Saved VM missing. Check the project before resetting Studio.")
        billing = json.loads(self.run("billing", "projects", "describe", self.project,
                                      "--format=json(billingEnabled,projectId)"))
        if billing != {"billingEnabled": True, "projectId": self.project}:
            raise StudioError("Billing is not enabled for this project.")
        region = json.loads(self.run("compute", "regions", "describe", ZONE[:-2], self.flags[0],
                                     "--format=json(quotas)"))
        quota = region.get("quotas") if isinstance(region, dict) else None
        if not isinstance(quota, list) or not any(
            isinstance(q, dict) and q.get("metric") == "NVIDIA_A100_GPUS"
            and isinstance(q.get("limit"), (int, float)) and not isinstance(q.get("limit"), bool)
            and isinstance(q.get("usage"), (int, float)) and not isinstance(q.get("usage"), bool)
            and q["limit"] - q["usage"] >= 1
            for q in quota
        ):
            raise StudioError("No available A100 quota in Tokyo.")
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", PORT))
            except OSError as exc:
                raise StudioError(f"Local port {PORT} is in use.") from exc
        return vm

    def power_on(self, vm):
        if vm:
            if _max_run_seconds(vm) != self.minutes * 60:
                self.run("compute", "instances", "set-scheduling", NAME, *self.flags,
                         f"--max-run-duration={self.minutes}m", "--instance-termination-action=STOP")
            self.run("compute", "instances", "start", NAME, *self.flags, timeout=180)
        else:
            self.run(*create_args(self.project, self.owner, self.minutes)[1:], "--quiet", timeout=180)

    def power_off(self, vm_id):
        # Never touch a namesake or another user's VM, even on error recovery.
        machines = self.inventory()
        if not isinstance(machines, list):
            raise StudioError("Waiting for Compute Engine to confirm shutdown.")
        matches = [
            v for v in machines
            if isinstance(v, dict) and v.get("name") == NAME
            and isinstance(v.get("zone"), str) and v["zone"].endswith("/" + ZONE)
        ]
        if not matches:
            return None
        vm = self.check(matches[0], vm_id)
        if vm.get("status") == "RUNNING":
            self.run("compute", "instances", "stop", NAME, *self.flags, timeout=180)
            vm = self.owned(vm["id"])
        if vm.get("status") != "TERMINATED":
            raise StudioError("Waiting for Compute Engine to confirm shutdown.")
        return vm["id"]

    def ssh(self, command):
        return self.run("compute", "ssh", NAME, *self.flags, "--command=" + command,
                        "--ssh-flag=-o ConnectTimeout=8", timeout=30)

    def renew(self):
        self.ssh("sudo systemctl is-active --quiet assetink-idle.timer && "
                 "sudo systemctl restart assetink-idle.timer")

    def boot(self, wait, phase):
        """Check the remote dead man timer after both initial boot and driver reboot."""
        previous = ""
        for attempt in range(2):
            for _ in range(32):
                wait(2)
                try:
                    boot = self.ssh("systemctl is-active --quiet assetink-idle.timer && "
                                    "cat /proc/sys/kernel/random/boot_id")
                except StudioError:
                    continue
                if boot and boot != previous:
                    break
            else:
                raise StudioError("SSH or the idle timer did not start.")
            if not previous:
                with tempfile.TemporaryDirectory() as tmp:
                    bundle = Path(tmp) / "studio.tar.gz"
                    archive(bundle)
                    self.run("compute", "scp", *self.flags, str(bundle), NAME + ":~/studio.tar.gz")
            self.ssh("set -e; mkdir -p ~/AssetInk; cd ~/AssetInk; "
                     "tar -xzf ~/studio.tar.gz; echo setup > .phase; "
                     "nohup bash server/studio/prepare.sh > ~/studio-server.log 2>&1 </dev/null &")
            while True:
                wait(6)
                try:
                    step = self.ssh("cat ~/AssetInk/.phase")
                except StudioError:
                    if attempt:
                        raise
                    step = "reboot"
                if step == "failed":
                    raise StudioError("GPU setup failed. Check ~/studio-server.log on the VM.")
                if step == "reboot":
                    previous = boot
                    phase("reboot")
                    break
                if step in ("driver", "packages", "model"):
                    phase(step)
                if step == "model":
                    return
        raise StudioError("The GPU driver did not become available after reboot.")

    def forward(self):
        self.close()
        self.tunnel = subprocess.Popen([
            "gcloud", "compute", "ssh", NAME, *self.flags, "--", "-N",
            "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3", "-L", f"127.0.0.1:{PORT}:127.0.0.1:8000",
        ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True)

    def ready(self):
        if self.tunnel is None or self.tunnel.poll() is not None:
            raise StudioError("SSH forwarding ended.")
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                    URL + "/health", timeout=4) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                if exc.code == 503:
                    try:
                        body = json.load(exc)
                    except (ValueError, UnicodeDecodeError, OSError):
                        body = None
                    if isinstance(body, dict) and body.get("status") == "starting":
                        return False
                raise StudioError("Model loading failed. Check ~/studio-server.log.") from exc
            finally:
                exc.close()
        except OSError:
            return False
        except (ValueError, UnicodeDecodeError) as exc:
            raise StudioError("The endpoint is not an A100 inference server.") from exc
        gpu = data.get("gpu") if isinstance(data, dict) else None
        device = gpu.get("device_name") if isinstance(gpu, dict) else None
        if not (isinstance(data, dict) and data.get("server_kind") == "gpu"
                and isinstance(gpu, dict) and gpu.get("available") is True
                and isinstance(device, str) and "A100" in device):
            raise StudioError("The endpoint is not an A100 inference server.")
        return data.get("status") in ("ready", "busy") and bool(data.get("model_loaded"))

    def close(self):
        proc, self.tunnel = self.tunnel, None
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass
