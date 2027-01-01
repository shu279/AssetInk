"""Tests that the Studio GCE runtime archive boots cleanly in an isolated directory (Issue #66)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

from server.studio.gce import archive


class TestStudioArchiveBoot(unittest.TestCase):
    """Verify `server.studio.gce.archive` produces a self-contained runtime bundle."""

    def _build_and_extract_archive(self, tmp_dir: str) -> tuple[Path, dict[str, str]]:
        tmp_path = Path(tmp_dir)
        bundle = tmp_path / "studio.tar.gz"
        archive(bundle)

        extracted_dir = tmp_path / "extracted"
        extracted_dir.mkdir()
        with tarfile.open(bundle, "r:gz") as tar:
            tar.extractall(extracted_dir, filter="data")

        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")
        }
        env["PYTHONPATH"] = str(extracted_dir)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return extracted_dir, env

    def test_gpu_server_help_boots_from_extracted_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            extracted_dir, env = self._build_and_extract_archive(tmp_dir)
            result = subprocess.run(
                [sys.executable, "-B", "-m", "server.gpu_server", "--help"],
                cwd=extracted_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(
                result.returncode,
                0,
                f"server.gpu_server --help failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
            )
            self.assertNotIn("ModuleNotFoundError", result.stderr)

    def test_gpu_server_and_stub_engine_import_from_extracted_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            extracted_dir, env = self._build_and_extract_archive(tmp_dir)
            script = (
                "from pathlib import Path; "
                "import server.gpu_server as gs; "
                "from server.inference import StubInferenceEngine; "
                "from server.inference import stream_preview; "
                "engine = StubInferenceEngine(); "
                "print(Path(gs.__file__).resolve()); "
                "print(type(engine).__name__)"
            )
            result = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=extracted_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(
                result.returncode,
                0,
                f"Import/instantiation failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
            )
            self.assertNotIn("ModuleNotFoundError", result.stderr)
            lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            self.assertGreaterEqual(len(lines), 2)
            self.assertTrue(
                lines[0].startswith(str(extracted_dir.resolve())),
                f"Expected import from {extracted_dir.resolve()}, got {lines[0]}",
            )
            self.assertEqual(lines[1], "StubInferenceEngine")


if __name__ == "__main__":
    unittest.main()
