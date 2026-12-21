#!/usr/bin/env python3
# Copyright (c) 2026 natowi
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Pack a source tree, including vendored files with pre-1980 timestamps."""

import sys
import zipfile
from pathlib import Path

source = Path(sys.argv[1])
archive = Path(sys.argv[2])
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, strict_timestamps=False) as packed:
    for path in sorted(source.rglob("*")):
        if path.is_file():
            packed.write(path, path.relative_to(source))
