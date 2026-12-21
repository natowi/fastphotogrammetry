# Copyright (c) 2026 natowi
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts import build_plugin


class PluginPackagingTests(unittest.TestCase):
    def test_archive_includes_license_and_supplied_notices(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binaries = root / "binaries"
            binaries.mkdir()
            for name in build_plugin.BINARIES:
                (binaries / name).write_bytes(b"binary")
            report = root / "notices.html"
            report.write_text("rawloader LGPL", encoding="utf-8")
            rust_report = root / "rust.html"
            rust_report.write_text("Rust standard library notices", encoding="utf-8")

            with patch.object(build_plugin, "binaryDir", return_value=binaries):
                plugin = build_plugin.assemble("x86_64-unknown-linux-gnu", None, "release", root, report, rust_report)
            archive = root / "plugin.zip"
            build_plugin.pack(plugin, archive)

            with zipfile.ZipFile(archive) as packed:
                self.assertEqual(packed.read("fast_photogrammetry/LICENSE"), (build_plugin.ROOT / "LICENSE").read_bytes())
                self.assertEqual(packed.read("fast_photogrammetry/THIRD_PARTY_LICENSES.html"), b"rawloader LGPL")
                self.assertEqual(packed.read("fast_photogrammetry/RUST_LICENSES.html"), b"Rust standard library notices")
                self.assertEqual(packed.read("fast_photogrammetry/NOTICE"), (build_plugin.ROOT / "NOTICE").read_bytes())
                readme = packed.read("fast_photogrammetry/README.md")
                self.assertIn(b"fast_photogrammetry-source.zip", readme)
                self.assertIn(f"{build_plugin.REPOSITORY}/releases/tag/v{build_plugin.workspaceVersion()}".encode(), readme)
                self.assertFalse(any(name.startswith("fast_photogrammetry/MINGW_LICENSES/") for name in packed.namelist()))

    def test_mingw_build_includes_runtime_licenses(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binaries = root / "binaries"
            binaries.mkdir()
            for name in build_plugin.BINARIES:
                (binaries / f"{name}.exe").write_bytes(b"binary")
            report = root / "notices.html"
            report.write_text("notices", encoding="utf-8")
            rust_report = root / "rust.html"
            rust_report.write_text("rust", encoding="utf-8")
            mingw = root / "winpthreads" / "COPYING"
            mingw.parent.mkdir()
            mingw.write_text("winpthreads license", encoding="utf-8")

            with patch.object(build_plugin, "binaryDir", return_value=binaries):
                plugin = build_plugin.assemble("x86_64-pc-windows-gnu", "x86_64-pc-windows-gnu", "release", root,
                                               report, rust_report, [mingw])
                copied = list((plugin / "MINGW_LICENSES").iterdir())
                self.assertEqual([c.read_text(encoding="utf-8") for c in copied], ["winpthreads license"])
                with patch.object(build_plugin, "MINGW_LICENSE_CANDIDATES", []), self.assertRaises(FileNotFoundError):
                    build_plugin.assemble("x86_64-pc-windows-gnu", "x86_64-pc-windows-gnu", "release", root,
                                          report, rust_report)

    def test_missing_license_report_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binaries = root / "binaries"
            binaries.mkdir()
            for name in build_plugin.BINARIES:
                (binaries / name).write_bytes(b"binary")

            with patch.object(build_plugin, "binaryDir", return_value=binaries), self.assertRaises(FileNotFoundError):
                build_plugin.assemble("x86_64-unknown-linux-gnu", None, "release", root, root / "missing.html", None)

    def test_source_archive_handles_old_vendored_timestamps(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            old_file = source / "dependency.txt"
            old_file.write_text("source", encoding="utf-8")
            os.utime(old_file, (1, 1))
            archive = root / "source.zip"

            subprocess.run([sys.executable, str(build_plugin.ROOT / "scripts" / "pack_source.py"),
                            str(source), str(archive)], check=True)
            with zipfile.ZipFile(archive) as packed:
                self.assertEqual(packed.read("dependency.txt"), b"source")


if __name__ == "__main__":
    unittest.main()
