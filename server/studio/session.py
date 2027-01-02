"""One billable session per Mac/project. Polling never extends a session."""
from __future__ import annotations

import json
from pathlib import Path
import secrets
import threading
import time

from .gce import Compute, NAME, URL, ZONE, StudioError, _max_run_seconds

IDLE_SECONDS = 1800
# Tokyo on-demand estimates in USD. Display storage independently of GPU uptime.
HOURLY_USD = 4.05
DISK_MONTHLY_USD = 13.00
STOP_REASONS = ("manual", "idle", "limit")


class Stopped(Exception):
    pass


class Session:
    def __init__(self, project, minutes=720, *, directory=None, factory=Compute, clock=time.time):
        import fcntl

        self.clock, self.minutes = clock, minutes
        self.nonce = secrets.token_urlsafe(24)
        self.project = project
        self.root = directory or Path.home() / ".local/state/assetink"
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lockfile = (self.root / f"{project}.lock").open("a")
        try:
            fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lockfile.close()
            raise StudioError("Another Studio controller is already running.") from None
        self.path = self.root / f"{project}.json"
        try:
            self.record = json.loads(self.path.read_text()) if self.path.exists() else {
                "owner": secrets.token_hex(12), "id": None, "active": False, "elapsed": 0
            }
            self.cloud = factory(project, self.record["owner"], minutes)
        except Exception:
            self.lockfile.close()
            raise
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.worker = None
        self._closing = False
        self.state = "off"
        self.error = ""
        # Older records have usage counters but no known stop reason.
        last_reason = self.record.pop("stop_reason", "")
        self.reason = last_reason if not self.record["active"] and last_reason in STOP_REASONS else ""
        self.session = None
        self.last_input = 0
        # A web server restart must not silently resume billing or leave a VM unattended.
        if self.record["active"]:
            self.state = "stopping"
            self._worker(self._shutdown)

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.record, indent=2))
        tmp.replace(self.path)

    def _worker(self, target):
        self.worker = threading.Thread(target=target, name="studio-gpu", daemon=True)
        self.worker.start()

    def _phase(self, name):
        with self.lock:
            if not self.cancel.is_set():
                self.state = name

    def _seconds(self):
        if self.record["active"]:
            # The Mac may have been asleep well beyond the enforced GCE deadline.
            return min(self.record.get("limit", self.minutes * 60),
                       max(0, int(self.clock() - self.record["since"])))
        return self.record["elapsed"]

    def snapshot(self):
        with self.lock:
            elapsed = self._seconds()
            return {
                "project": self.project, "zone": ZONE, "name": NAME,
                "state": self.state, "message": self.error, "reason": self.reason,
                "nonce": self.nonce, "session": self.session, "cached": bool(self.record["id"]),
                "url": URL if self.state == "ready" else None, "seconds": elapsed,
                "estimatedUsd": round(elapsed * HOURLY_USD / 3600, 4),
                "hourlyUsd": HOURLY_USD, "diskMonthlyUsd": DISK_MONTHLY_USD,
                "idleSeconds": IDLE_SECONDS, "maxMinutes": self.minutes,
                "remaining": max(0, int(self.last_input + IDLE_SECONDS - self.clock()))
                if self.state == "ready" else None,
            }

    def action(self, action, session):
        with self.lock:
            if action == "start":
                if self._closing or self.state not in ("off", "error"):
                    return False
                self.cancel.clear()
                self.session = secrets.token_hex(12)
                self.error = self.reason = ""
                self.record["elapsed"] = 0
                self.state = "checking"
                self._worker(self._run)
            elif not self.session or session != self.session:
                return False
            elif action == "stop" and self.state not in ("off", "error"):
                if not self.reason:
                    self.reason = "manual"
                self.state = "stopping"
                self.cancel.set()
            elif action == "activity" and self.state == "ready":
                now = self.clock()
                # A delayed browser event on wake must not revive an expired session.
                if now - self.last_input >= IDLE_SECONDS or self._seconds() >= self.minutes * 60:
                    return False
                self.last_input = now
            else:
                return False
            return True

    def _wait(self, seconds):
        if self.cancel.wait(seconds):
            raise Stopped
        with self.lock:
            elapsed = self._seconds()
        if elapsed >= min(self.minutes * 60, 20 * 60):
            raise StudioError("Startup timed out.")

    def _run(self):
        try:
            with self.lock:
                vm_id = self.record["id"]
            vm = self.cloud.preflight(vm_id)
            with self.lock:
                if self.cancel.is_set():
                    raise Stopped
                self.state = "starting" if vm else "creating"
                self.record.pop("stop_reason", None)
                self.record.update(active=True, since=self.clock(), limit=self.minutes * 60)
                self._save()
            self._wait(0)
            self.cloud.power_on(vm)
            with self.lock:
                vm_id = self.record["id"]
            vm = self.cloud.owned(vm_id)
            with self.lock:
                self.record["id"] = vm["id"]
                self._save()
            if _max_run_seconds(vm) != self.minutes * 60:
                raise StudioError("Cloud run limit does not match the approved session.")
            self._phase("ssh")
            self.cloud.boot(self._wait, self._phase)
            self._wait(0)
            self.cloud.forward()
            while not self.cloud.ready():
                self._wait(3)
            self.cloud.renew()
            with self.lock:
                if not self.cancel.is_set():
                    self.last_input = self.clock()
                    self.state = "ready"
            self._monitor()
        except Stopped:
            pass
        except StudioError as exc:
            with self.lock:
                self.error = str(exc)
        except Exception:
            with self.lock:
                self.error = "Unexpected startup or connection error. Check Studio and Compute Engine."
        finally:
            self._shutdown()

    def _monitor(self):
        renewed = checked = self.clock()
        while not self.cancel.wait(1):
            now = self.clock()
            with self.lock:
                last_input = self.last_input
                elapsed = self._seconds()
            if now - last_input >= IDLE_SECONDS:
                with self.lock:
                    self.reason = "idle"
                return
            if elapsed >= self.minutes * 60:
                with self.lock:
                    self.reason = "limit"
                return
            if now - checked >= 15:
                checked = now
                if not self.cloud.ready():
                    raise StudioError("Lost the GPU connection.")
            # Only real input can renew the guest's independent shutdown timer.
            with self.lock:
                last_input = self.last_input
            if last_input > renewed and now - renewed >= 45:
                self.cloud.renew()
                renewed = now

    def _shutdown(self):
        with self.lock:
            self.state = "stopping"
        try:
            self.cloud.close()
        except OSError:
            with self.lock:
                self.error = "Could not close the SSH tunnel."
        with self.lock:
            active = self.record["active"]
            previous = self.error
            vm_id = self.record["id"]
        if active:
            while True:
                try:
                    vm_id = self.cloud.power_off(vm_id)
                    break
                except Exception:
                    with self.lock:
                        self.state = "unconfirmed"
                        self.error = f"Stop not confirmed. Check {NAME} in Compute Engine. Retrying…"
                    time.sleep(12)
        with self.lock:
            try:
                if active:
                    self.error = previous
                    self.record.update(elapsed=self._seconds(), active=False, id=vm_id)
                    if not self.error and self.reason in STOP_REASONS:
                        self.record["stop_reason"] = self.reason
                    self._save()
            finally:
                self.session = None
                self.state = "error" if self.error else "off"
                if self._closing and not self.lockfile.closed:
                    self.lockfile.close()

    def close(self, timeout=200):
        with self.lock:
            self._closing = True
            self.cancel.set()
            worker = self.worker
        if worker:
            worker.join(timeout=timeout)
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                return
            if not self.lockfile.closed:
                self.lockfile.close()
