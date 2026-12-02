import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.tools import package


def stage_release(directory):
    """The release runtime, staged from its allowlisted source files."""
    root = directory / "source"
    stage = directory / "stage"
    stage.mkdir()
    for folder, names in (
        ("install", package.INSTALL_FILES),
        ("install/completions", package.COMPLETION_FILES),
    ):
        (root / folder).mkdir(parents=True)
        for name in names:
            shutil.copy2(package.ROOT / folder / name, root / folder / name)
    (root / "build").mkdir()
    for name in package.ENGINE_FILES:
        (root / "build" / name).write_bytes(b"native engine fixture")
    server = root / "server-rs/target/release" / package.SERVER_FILE
    server.parent.mkdir(parents=True)
    server.write_text("#!/bin/sh\nprintf 'splash-server serve\\n'\n")
    server.chmod(0o755)
    for name in package.LICENSE_FILES:
        shutil.copy2(package.ROOT / name, root / name)
    with mock.patch.object(package, "ROOT", root):
        package.stage_runtime(stage, "test")
    return stage


class PackagedServerTests(unittest.TestCase):
    def test_release_contains_the_rust_server_without_python_server_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = stage_release(Path(directory))
            server = stage / "engine" / package.SERVER_FILE
            self.assertTrue(server.is_file())
            self.assertTrue(server.stat().st_mode & 0o111)
            self.assertFalse((stage / "server").exists())
            result = subprocess.run(
                [str(server), "--help"], capture_output=True, text=True, check=True
            )
            self.assertIn("splash-server", result.stdout)

    def test_staged_launcher_validates_origins_without_optional_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = stage_release(Path(directory))
            result = subprocess.run(
                [
                    sys.executable,
                    "-E",
                    "-S",
                    "install/launcher.py",
                    "serve",
                    "--model",
                    "owner/repo",
                    "--allowed-origin",
                    "tauri://*",
                ],
                cwd=stage,
                text=True,
                capture_output=True,
                timeout=40,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(
                "tauri://* is not an origin: only a bare '*' admits every origin",
                result.stderr,
            )


if __name__ == "__main__":
    unittest.main()
