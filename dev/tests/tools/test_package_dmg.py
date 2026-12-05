import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.tools import package_dmg


class CreateDmgTests(unittest.TestCase):
    def test_the_image_is_converted_from_a_read_write_master_to_lzfse(self):
        # Creating the compressed image from the folder in one call leaves the
        # volume's free space in the file; the master and conversion encode
        # only what the volume holds, and LZFSE is the format Sparkle
        # recommends (package_app.build_image).
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            app = root / "Splash Desktop.app"
            (app / "Contents/MacOS").mkdir(parents=True)
            (app / "Contents/MacOS/SplashDesktop").write_bytes(b"binary")
            destination = root / "dist"
            destination.mkdir()
            commands = []

            def run(command, **options):
                commands.append([str(part) for part in command])
                if command[1] == "convert":
                    Path(command[-1]).write_bytes(b"disk image")
                return subprocess.CompletedProcess(command, 0)

            with mock.patch.object(package_dmg.subprocess, "run", side_effect=run):
                dmg = package_dmg.create_dmg(app, "1.5.0", destination)

            self.assertEqual(dmg, destination / "Splash-Desktop-1.5.0.dmg")
            self.assertEqual(dmg.read_bytes(), b"disk image")
            self.assertEqual(
                (destination / "Splash-Desktop-1.5.0.dmg.sha256").read_text(),
                f"{hashlib.sha256(b'disk image').hexdigest()}  "
                "Splash-Desktop-1.5.0.dmg\n",
            )
            create, convert = commands
            self.assertEqual(create[:2], ["hdiutil", "create"])
            self.assertIn("UDRW", create)
            self.assertTrue(create[-1].endswith("master.dmg"))
            self.assertEqual(convert[:2], ["hdiutil", "convert"])
            self.assertIn("ULFO", convert)
            self.assertEqual(convert[convert.index("-o") + 1], str(dmg))
