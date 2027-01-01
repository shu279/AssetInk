"""Unit and safety-invariant tests for plan_gpu_vm.py (including 2x H100 a3-highgpu-2g).

All tests run strictly offline against the local pure-Python command planner script.
No real GCE VM or gcloud command is ever executed.
"""

from __future__ import annotations

import ast
from pathlib import Path
import shlex
import subprocess
import sys
import unittest

from server.studio.gce import MACHINE as STUDIO_MACHINE, NAME as STUDIO_NAME, ZONE as STUDIO_ZONE, create_args

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".agents/skills/manage-gpu-resources/scripts/plan_gpu_vm.py"
GPU_PLAN_DOC = ROOT / "experiments/gpu_plan.md"
PROJECT = "gcp-samples-ic0"
ZONE = "asia-northeast1-c"
STUDIO_OWNER = "a1b2c3d4e5f60718293a4b5c"


def run_planner(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


class TestPlanGpuVmSafetyInvariants(unittest.TestCase):
    def test_planner_script_only_prints_and_never_imports_execution_or_network_modules(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(SCRIPT))

        forbidden_modules = {
            "subprocess",
            "os",
            "urllib",
            "http",
            "socket",
            "requests",
            "google",
            "shutil",
            "pty",
        }
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".", 1)[0])
        self.assertEqual(imported & forbidden_modules, set())

        forbidden_calls = {"eval", "exec", "system", "popen", "Popen", "check_output"}
        called: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    called.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    called.add(node.func.attr)
        self.assertEqual(called & forbidden_calls, set())


class TestPlanGpuVmBackwardCompatibility(unittest.TestCase):
    def test_existing_a100_1gpu_flags_and_defaults_unchanged(self) -> None:
        res = run_planner(
            "--project", PROJECT,
            "--zone", ZONE,
            "--name", "assetink-gpu-issue2-a100",
            "--gpu", "a100",
            "--provisioning", "standard",
            "--minutes", "90",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.stderr, "")
        tokens = shlex.split(res.stdout.strip())
        self.assertEqual(tokens[:5], ["gcloud", "compute", "instances", "create", "assetink-gpu-issue2-a100"])
        self.assertIn("--machine-type=a2-highgpu-1g", tokens)
        self.assertIn("--boot-disk-size=100GB", tokens)
        self.assertIn("--boot-disk-auto-delete", tokens)
        self.assertIn("--no-service-account", tokens)
        self.assertIn("--no-scopes", tokens)
        self.assertIn("--maintenance-policy=TERMINATE", tokens)
        self.assertIn("--no-restart-on-failure", tokens)
        self.assertIn("--provisioning-model=STANDARD", tokens)
        self.assertIn("--max-run-duration=90m", tokens)
        self.assertIn("--instance-termination-action=DELETE", tokens)
        self.assertIn("--labels=app=assetink,role=diffusion,temporary=true", tokens)
        self.assertIn("--subnet=default", tokens)
        self.assertNotIn("--no-address", tokens)

        # Explicit --gpu-count 1 and --profile a100-1g match the legacy command identically.
        res_count = run_planner(
            "--project", PROJECT, "--zone", ZONE, "--name", "assetink-gpu-issue2-a100",
            "--gpu", "a100", "--gpu-count", "1", "--provisioning", "standard", "--minutes", "90",
        )
        res_profile = run_planner(
            "--project", PROJECT, "--zone", ZONE, "--name", "assetink-gpu-issue2-a100",
            "--profile", "a100-1g", "--provisioning", "standard", "--minutes", "90",
        )
        self.assertEqual(res_count.returncode, 0, res_count.stderr)
        self.assertEqual(res_profile.returncode, 0, res_profile.stderr)
        self.assertEqual(res_count.stdout, res.stdout)
        self.assertEqual(res_profile.stdout, res.stdout)

    def test_existing_h100_1gpu_flags_and_defaults_unchanged(self) -> None:
        for provisioning, expected_model in (("flex-start", "FLEX_START"), ("spot", "SPOT")):
            with self.subTest(provisioning=provisioning):
                res = run_planner(
                    "--project", PROJECT,
                    "--zone", ZONE,
                    "--name", f"assetink-gpu-h100-1g-{provisioning}",
                    "--gpu", "h100",
                    "--provisioning", provisioning,
                    "--minutes", "90",
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                tokens = shlex.split(res.stdout.strip())
                self.assertIn("--machine-type=a3-highgpu-1g", tokens)
                self.assertIn(f"--provisioning-model={expected_model}", tokens)
                self.assertIn("--max-run-duration=90m", tokens)
                self.assertIn("--instance-termination-action=DELETE", tokens)
                self.assertIn("--boot-disk-auto-delete", tokens)
                self.assertIn("--labels=app=assetink,role=diffusion,temporary=true", tokens)
                self.assertIn("--network-interface=subnet=default,nic-type=GVNIC", tokens)
                if provisioning == "flex-start":
                    self.assertIn("--request-valid-for-duration=90s", tokens)
                    self.assertIn("--reservation-affinity=none", tokens)
                else:
                    self.assertNotIn("--request-valid-for-duration=90s", tokens)
                    self.assertNotIn("--reservation-affinity=none", tokens)

                res_count = run_planner(
                    "--project", PROJECT, "--zone", ZONE,
                    "--name", f"assetink-gpu-h100-1g-{provisioning}",
                    "--gpu", "h100", "--gpu-count", "1",
                    "--provisioning", provisioning, "--minutes", "90",
                )
                res_profile = run_planner(
                    "--project", PROJECT, "--zone", ZONE,
                    "--name", f"assetink-gpu-h100-1g-{provisioning}",
                    "--profile", "h100-1g",
                    "--provisioning", provisioning, "--minutes", "90",
                )
                self.assertEqual(res_count.stdout, res.stdout)
                self.assertEqual(res_profile.stdout, res.stdout)


class TestPlanGpuVmH100DualGpu(unittest.TestCase):
    def test_h100_2gpu_flex_start_via_gpu_count_and_profile(self) -> None:
        by_count = run_planner(
            "--project", PROJECT,
            "--zone", ZONE,
            "--name", "assetink-gpu-issue159-h100-2g-flex",
            "--gpu", "h100",
            "--gpu-count", "2",
            "--provisioning", "flex-start",
            "--minutes", "90",
            "--disk-gb", "100",
        )
        by_profile = run_planner(
            "--project", PROJECT,
            "--zone", ZONE,
            "--name", "assetink-gpu-issue159-h100-2g-flex",
            "--profile", "h100-2g",
            "--provisioning", "flex-start",
            "--minutes", "90",
            "--disk-gb", "100",
        )
        consistent = run_planner(
            "--project", PROJECT,
            "--zone", ZONE,
            "--name", "assetink-gpu-issue159-h100-2g-flex",
            "--profile", "h100-2g",
            "--gpu", "h100",
            "--gpu-count", "2",
            "--provisioning", "flex-start",
            "--minutes", "90",
            "--disk-gb", "100",
        )
        self.assertEqual(by_count.returncode, 0, by_count.stderr)
        self.assertEqual(by_profile.returncode, 0, by_profile.stderr)
        self.assertEqual(consistent.returncode, 0, consistent.stderr)
        self.assertEqual(by_profile.stdout, by_count.stdout)
        self.assertEqual(consistent.stdout, by_count.stdout)

        tokens = shlex.split(by_count.stdout.strip())
        self.assertEqual(
            tokens[:5],
            ["gcloud", "compute", "instances", "create", "assetink-gpu-issue159-h100-2g-flex"],
        )
        self.assertIn(f"--project={PROJECT}", tokens)
        self.assertIn(f"--zone={ZONE}", tokens)
        self.assertIn("--machine-type=a3-highgpu-2g", tokens)
        self.assertIn("--boot-disk-type=pd-balanced", tokens)
        self.assertIn("--boot-disk-size=100GB", tokens)
        self.assertIn("--boot-disk-auto-delete", tokens)
        self.assertIn("--no-service-account", tokens)
        self.assertIn("--no-scopes", tokens)
        self.assertIn("--maintenance-policy=TERMINATE", tokens)
        self.assertIn("--no-restart-on-failure", tokens)
        self.assertIn("--provisioning-model=FLEX_START", tokens)
        self.assertIn("--max-run-duration=90m", tokens)
        self.assertIn("--instance-termination-action=DELETE", tokens)
        self.assertIn("--labels=app=assetink,role=diffusion,temporary=true", tokens)
        self.assertIn("--request-valid-for-duration=90s", tokens)
        self.assertIn("--reservation-affinity=none", tokens)
        self.assertIn("--network-interface=subnet=default,nic-type=GVNIC", tokens)
        self.assertNotIn("--provisioning-model=STANDARD", tokens)
        self.assertNotIn("--instance-termination-action=STOP", tokens)
        self.assertFalse(any("studio=" in tok for tok in tokens))

    def test_h100_2gpu_spot_with_private_networking_and_custom_disk(self) -> None:
        by_count = run_planner(
            "--project", PROJECT,
            "--zone", ZONE,
            "--name", "assetink-gpu-issue159-h100-2g-spot",
            "--gpu", "h100",
            "--gpu-count", "2",
            "--provisioning", "spot",
            "--minutes", "120",
            "--disk-gb", "200",
            "--subnet", "gpu-private",
            "--no-address",
        )
        by_profile = run_planner(
            "--project", PROJECT,
            "--zone", ZONE,
            "--name", "assetink-gpu-issue159-h100-2g-spot",
            "--profile", "h100-2g",
            "--provisioning", "spot",
            "--minutes", "120",
            "--disk-gb", "200",
            "--subnet", "gpu-private",
            "--no-address",
        )
        self.assertEqual(by_count.returncode, 0, by_count.stderr)
        self.assertEqual(by_profile.returncode, 0, by_profile.stderr)
        self.assertEqual(by_profile.stdout, by_count.stdout)

        tokens = shlex.split(by_count.stdout.strip())
        self.assertIn("--machine-type=a3-highgpu-2g", tokens)
        self.assertIn("--provisioning-model=SPOT", tokens)
        self.assertIn("--max-run-duration=120m", tokens)
        self.assertIn("--boot-disk-size=200GB", tokens)
        self.assertIn("--boot-disk-auto-delete", tokens)
        self.assertIn("--instance-termination-action=DELETE", tokens)
        self.assertIn("--labels=app=assetink,role=diffusion,temporary=true", tokens)
        self.assertIn("--network-interface=subnet=gpu-private,nic-type=GVNIC,no-address", tokens)
        self.assertNotIn("--subnet=gpu-private", tokens)
        self.assertNotIn("--no-address", tokens)
        self.assertNotIn("--request-valid-for-duration=90s", tokens)
        self.assertNotIn("--reservation-affinity=none", tokens)

    def test_h100_strictly_rejects_standard_provisioning_without_fallback(self) -> None:
        cases = [
            ("--gpu", "h100", "--gpu-count", "2"),
            ("--profile", "h100-2g"),
            ("--gpu", "h100"),
            ("--gpu", "h100", "--gpu-count", "1"),
            ("--profile", "h100-1g"),
        ]
        for extra in cases:
            with self.subTest(flags=extra):
                res = run_planner(
                    "--project", PROJECT,
                    "--zone", ZONE,
                    "--name", "assetink-gpu-issue159-bad",
                    *extra,
                    "--provisioning", "standard",
                    "--minutes", "90",
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertEqual(res.stdout, "")
                self.assertIn("flex-start or spot", res.stderr)

    def test_missing_provisioning_never_defaults_to_standard(self) -> None:
        res = run_planner(
            "--project", PROJECT,
            "--zone", ZONE,
            "--name", "assetink-gpu-issue159-missing-prov",
            "--profile", "h100-2g",
            "--minutes", "90",
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(res.stdout, "")

    def test_invalid_gpu_counts_and_conflicting_flags_are_rejected(self) -> None:
        bad_cases = [
            # Neither --gpu nor --profile
            ("--minutes", "90", "--provisioning", "flex-start"),
            ("--gpu-count", "2", "--minutes", "90", "--provisioning", "flex-start"),
            # Unsupported GPU counts
            ("--gpu", "a100", "--gpu-count", "2", "--minutes", "90", "--provisioning", "standard"),
            ("--gpu", "a100", "--gpu-count", "0", "--minutes", "90", "--provisioning", "standard"),
            ("--gpu", "h100", "--gpu-count", "0", "--minutes", "90", "--provisioning", "flex-start"),
            ("--gpu", "h100", "--gpu-count", "3", "--minutes", "90", "--provisioning", "flex-start"),
            ("--gpu", "h100", "--gpu-count", "4", "--minutes", "90", "--provisioning", "flex-start"),
            ("--gpu", "h100", "--gpu-count", "8", "--minutes", "90", "--provisioning", "spot"),
            ("--gpu", "h100", "--gpu-count", "-2", "--minutes", "90", "--provisioning", "spot"),
            # Conflicting --profile with --gpu or --gpu-count
            ("--profile", "h100-2g", "--gpu", "a100", "--minutes", "90", "--provisioning", "flex-start"),
            ("--profile", "h100-2g", "--gpu-count", "1", "--minutes", "90", "--provisioning", "flex-start"),
            ("--profile", "h100-1g", "--gpu-count", "2", "--minutes", "90", "--provisioning", "flex-start"),
            ("--profile", "a100-1g", "--gpu", "h100", "--minutes", "90", "--provisioning", "flex-start"),
            # Unknown profile
            ("--profile", "h100-4g", "--minutes", "90", "--provisioning", "flex-start"),
            # Flex-start duration limits (10m..7d) for 2x H100
            ("--profile", "h100-2g", "--minutes", "9", "--provisioning", "flex-start"),
            ("--profile", "h100-2g", "--minutes", str(7 * 24 * 60 + 1), "--provisioning", "flex-start"),
            # Spot duration limits (1m..120d) for 2x H100
            ("--profile", "h100-2g", "--minutes", "0", "--provisioning", "spot"),
            ("--profile", "h100-2g", "--minutes", str(120 * 24 * 60 + 1), "--provisioning", "spot"),
            # Disk minimum
            ("--profile", "h100-2g", "--minutes", "90", "--provisioning", "spot", "--disk-gb", "9"),
        ]
        for extra in bad_cases:
            with self.subTest(extra=extra):
                res = run_planner(
                    "--project", PROJECT,
                    "--zone", ZONE,
                    "--name", "assetink-gpu-issue159-invalid",
                    *extra,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertEqual(res.stdout, "")

    def test_flex_start_boundary_durations_for_2x_h100(self) -> None:
        for minutes in (10, 7 * 24 * 60):
            with self.subTest(minutes=minutes):
                res = run_planner(
                    "--project", PROJECT,
                    "--zone", ZONE,
                    "--name", "assetink-gpu-issue159-bounds",
                    "--profile", "h100-2g",
                    "--provisioning", "flex-start",
                    "--minutes", str(minutes),
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn(f"--max-run-duration={minutes}m", shlex.split(res.stdout.strip()))


class TestStudioA100Preservation(unittest.TestCase):
    def test_studio_a100_plan_is_strictly_preserved(self) -> None:
        args = create_args(PROJECT, STUDIO_OWNER, 120)
        self.assertEqual(args[:5], ["gcloud", "compute", "instances", "create", STUDIO_NAME])
        self.assertIn(f"--zone={STUDIO_ZONE}", args)
        self.assertIn(f"--machine-type={STUDIO_MACHINE}", args)
        self.assertIn("--provisioning-model=STANDARD", args)
        self.assertIn("--instance-termination-action=STOP", args)
        self.assertIn("--max-run-duration=120m", args)
        self.assertIn("--boot-disk-auto-delete", args)
        self.assertIn(
            f"--labels=app=assetink,role=diffusion,temporary=false,studio={STUDIO_OWNER}",
            args,
        )
        self.assertNotIn("--machine-type=a3-highgpu-2g", args)
        self.assertNotIn("--instance-termination-action=DELETE", args)

    def test_studio_owner_cannot_be_combined_with_h100_2gpu_or_non_standard(self) -> None:
        rejected_cases = [
            ("--gpu", "h100", "--gpu-count", "2", "--provisioning", "flex-start"),
            ("--gpu", "h100", "--gpu-count", "2", "--provisioning", "spot"),
            ("--gpu", "h100", "--gpu-count", "2", "--provisioning", "standard"),
            ("--profile", "h100-2g", "--provisioning", "flex-start"),
            ("--profile", "h100-1g", "--provisioning", "spot"),
            ("--gpu", "a100", "--gpu-count", "2", "--provisioning", "standard"),
            ("--gpu", "a100", "--provisioning", "flex-start"),
            ("--gpu", "a100", "--provisioning", "spot"),
        ]
        for extra in rejected_cases:
            with self.subTest(extra=extra):
                res = run_planner(
                    "--project", PROJECT,
                    "--zone", STUDIO_ZONE,
                    "--name", STUDIO_NAME,
                    "--minutes", "120",
                    "--studio-owner", STUDIO_OWNER,
                    *extra,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertEqual(res.stdout, "")

    def test_temporary_vm_cannot_collide_with_reserved_studio_a100_name(self) -> None:
        for extra in (
            ("--gpu", "h100", "--gpu-count", "2", "--provisioning", "flex-start"),
            ("--profile", "h100-2g", "--provisioning", "spot"),
            ("--gpu", "h100", "--provisioning", "flex-start"),
            ("--gpu", "a100", "--provisioning", "standard"),
        ):
            with self.subTest(extra=extra):
                res = run_planner(
                    "--project", PROJECT,
                    "--zone", STUDIO_ZONE,
                    "--name", STUDIO_NAME,
                    "--minutes", "90",
                    *extra,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertEqual(res.stdout, "")
                self.assertIn(STUDIO_NAME, res.stderr)


class TestGpuPlanDocumentationSync(unittest.TestCase):
    def test_gpu_plan_doc_includes_exact_generated_h100_2gpu_commands(self) -> None:
        doc = GPU_PLAN_DOC.read_text(encoding="utf-8")
        self.assertIn("a3-highgpu-2g", doc)
        self.assertIn("--gpu h100 --gpu-count 2", doc)
        self.assertIn("--profile h100-2g", doc)
        self.assertIn(STUDIO_NAME, doc)

        for name, prov in (
            ("assetink-gpu-issue159-h100-2g-flex", "flex-start"),
            ("assetink-gpu-issue159-h100-2g-spot", "spot"),
        ):
            res = run_planner(
                "--project", PROJECT,
                "--zone", ZONE,
                "--name", name,
                "--profile", "h100-2g",
                "--provisioning", prov,
                "--minutes", "90",
                "--disk-gb", "100",
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(res.stdout.strip(), doc)


if __name__ == "__main__":
    unittest.main()
