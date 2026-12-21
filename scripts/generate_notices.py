#!/usr/bin/env python3
# Copyright (c) 2026 natowi
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generate the license report and include license files shipped in Cargo packages."""

import html
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUPPLEMENTED_VERSIONS = {
    "naga": "23.1.0",
    "zune-inflate": "0.2.54",
}
LICENSE_FILE_PREFIXES = ("LICENSE", "LICENCE", "COPYING", "COPYRIGHT", "NOTICE", "PATENTS", "UNLICENSE")


def main() -> None:
    output = Path(sys.argv[1])
    report = subprocess.run(
        ["cargo", "about", "generate", "--workspace", "--locked", "--fail", "about.hbs"],
        cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True,
    ).stdout
    metadata = subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1"],
        cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True,
    )
    packages = json.loads(metadata.stdout)["packages"]
    for package in packages:
        expected = SUPPLEMENTED_VERSIONS.get(package["name"])
        if expected and package["version"] != expected:
            raise ValueError(f'Update the supplemental license notice for {package["name"]} {package["version"]}')
    sections = [
        "<h1>Additional license files included in dependency packages</h1>",
        "<p>These files are included for reference; the report above identifies the selected licenses.</p>",
    ]
    for package in sorted(packages, key=lambda p: (p["name"], p["version"])):
        if not package["source"]:
            continue
        directory = Path(package["manifest_path"]).parent
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.name.upper().startswith(LICENSE_FILE_PREFIXES):
                label = f'{package["name"]} {package["version"]}: {path.name}'
                sections.append(f"<h2>{html.escape(label)}</h2><pre>{html.escape(path.read_text(encoding='utf-8'))}</pre>")
    if report.count("</body>") != 1:
        raise ValueError("license report template must contain exactly one closing body tag")
    output.write_text(report.replace("</body>", "\n".join(sections) + "\n</body>"), encoding="utf-8")


if __name__ == "__main__":
    main()
