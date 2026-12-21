#!/usr/bin/env python3
# Copyright (c) 2026 natowi
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Builds the Meshroom plugin folder `fast_photogrammetry` (and optionally a zip archive).

    python scripts/build_plugin.py                       # build for this machine
    python scripts/build_plugin.py --zip                 # ... and pack dist/fast_photogrammetry-<version>-<platform>.zip
    python scripts/build_plugin.py --target aarch64-apple-darwin
    python scripts/build_plugin.py --skip-build          # only reassemble from existing binaries

Result (dist/fast_photogrammetry):
    bin/        fast_incrementalSfM, fast_depthMapEstimation, fast_meshing (+ .exe on Windows)
    meshroom/   node descriptions, pipeline template, config.json
    README.md, LICENSE, NOTICE, THIRD_PARTY_LICENSES.html, RUST_LICENSES.html
    MINGW_LICENSES/  (only *-windows-gnu builds) license files of the MinGW-w64 runtime

Copy that folder into <Meshroom>/plugins/ and restart Meshroom.
"""

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_SRC = ROOT / "plugin"
PLUGIN_NAME = "fast_photogrammetry"
BINARIES = ["fast_incrementalSfM", "fast_depthMapEstimation", "fast_meshing"]
REPOSITORY = "https://github.com/natowi/fastphotogrammetry"
RELEASES_TEXT = f"({REPOSITORY}/releases, release with the same\nversion tag as this plugin)"

# License files of a MinGW-w64 installation (Debian/Ubuntu packages, MSYS2). Builds for *-windows-gnu link parts
# of the MinGW-w64 runtime (winpthreads, mingwex) and of libgcc statically.
MINGW_LICENSE_CANDIDATES = [
    "/usr/share/doc/mingw-w64-common/copyright",
    "/usr/share/doc/mingw-w64-x86-64-dev/copyright",
    "/usr/share/doc/gcc-mingw-w64-base/copyright",
    "/usr/share/doc/gcc-mingw-w64-x86-64-posix-runtime/copyright",
    "/usr/share/doc/gcc-mingw-w64-x86-64-win32-runtime/copyright",
]
for prefix in ("C:/msys64/ucrt64", "C:/msys64/mingw64", "/ucrt64", "/mingw64"):
    MINGW_LICENSE_CANDIDATES += [
        f"{prefix}/share/licenses/crt/COPYING.MinGW-w64-runtime.txt",
        f"{prefix}/share/licenses/crt/COPYING.MinGW-w64.txt",
        f"{prefix}/share/licenses/winpthreads/COPYING",
        f"{prefix}/share/licenses/mingw-w64-libraries/COPYING",
        f"{prefix}/share/licenses/gcc-libs/COPYING.RUNTIME",
        f"{prefix}/share/licenses/gcc-libs/RUNTIME.LIBRARY.EXCEPTION",
    ]


def workspaceVersion() -> str:
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r'^\s*version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return match.group(1) if match else "0.0.0"


def hostTriple() -> str:
    output = subprocess.run(["rustc", "-vV"], check=True, capture_output=True, text=True).stdout
    for line in output.splitlines():
        if line.startswith("host:"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError("cannot determine the Rust host target")


def platformName(triple: str) -> str:
    system = "windows" if "windows" in triple else "macos" if "apple" in triple else "linux" if "linux" in triple else triple
    arch = "arm64" if triple.startswith("aarch64") else "x86_64" if triple.startswith("x86_64") else triple.split("-")[0]
    return f"{system}-{arch}"


def buildEnvironment(triple: str) -> dict:
    """Windows: static C runtime (no Visual C++ redistributable needed); MinGW linker for cross builds."""
    env = dict(os.environ)
    key = "CARGO_TARGET_" + triple.upper().replace("-", "_")
    if "windows" in triple:
        flags = env.get(f"{key}_RUSTFLAGS", "")
        if "crt-static" not in flags:
            env[f"{key}_RUSTFLAGS"] = (flags + " -C target-feature=+crt-static").strip()
    if triple == "x86_64-pc-windows-gnu" and platform.system() != "Windows":
        env.setdefault(f"{key}_LINKER", "x86_64-w64-mingw32-gcc")
    return env


def build(target, triple: str, profile: str, cargoArgs) -> None:
    command = ["cargo", "build", "--profile", profile, "--locked"]
    for name in BINARIES:
        command += ["--bin", name]
    if target:
        command += ["--target", target]
    command += cargoArgs
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT, env=buildEnvironment(triple))


def binaryDir(target, profile: str) -> Path:
    targetDir = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    if not targetDir.is_absolute():
        targetDir = ROOT / targetDir
    if target:
        targetDir = targetDir / target
    return targetDir / ("debug" if profile == "dev" else profile)


def mingwLicenseFiles(explicit) -> list:
    if explicit:
        missing = [str(p) for p in explicit if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"MinGW license file(s) not found: {', '.join(missing)}")
        return [Path(p) for p in explicit]
    found = [Path(p) for p in MINGW_LICENSE_CANDIDATES if Path(p).is_file()]
    if not found:
        raise FileNotFoundError("no MinGW-w64 license files found; pass them with --mingw-license <file> "
                                "(e.g. the copyright files of the mingw-w64 and gcc-mingw-w64 packages)")
    return found


def assemble(triple: str, target, profile: str, outDir: Path, licenseReport, rustLicenseReport,
             mingwLicenses=None) -> Path:
    exeSuffix = ".exe" if "windows" in triple else ""
    pluginDir = outDir / PLUGIN_NAME
    if pluginDir.exists():
        shutil.rmtree(pluginDir)
    (pluginDir / "bin").mkdir(parents=True)

    sourceBin = binaryDir(target, profile)
    for name in BINARIES:
        source = sourceBin / f"{name}{exeSuffix}"
        if not source.is_file():
            raise FileNotFoundError(f"{source} not found (build first or drop --skip-build)")
        destination = pluginDir / "bin" / source.name
        shutil.copy2(source, destination)
        if not exeSuffix:
            destination.chmod(0o755)

    shutil.copytree(PLUGIN_SRC / "meshroom", pluginDir / "meshroom",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    readme = (PLUGIN_SRC / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    if RELEASES_TEXT not in readme:
        raise ValueError("plugin/README.md: release link text not found")
    readme = readme.replace(RELEASES_TEXT, f"({REPOSITORY}/releases/tag/v{workspaceVersion()})")
    (pluginDir / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    shutil.copy2(ROOT / "LICENSE", pluginDir / "LICENSE")
    shutil.copy2(ROOT / "NOTICE", pluginDir / "NOTICE")
    if triple.endswith("-windows-gnu") or triple.endswith("-windows-gnullvm"):
        mingwDir = pluginDir / "MINGW_LICENSES"
        mingwDir.mkdir()
        for index, source in enumerate(mingwLicenseFiles(mingwLicenses)):
            name = "_".join(part for part in source.parts[-3:] if part not in ("/", "\\")).replace(":", "")
            shutil.copy2(source, mingwDir / f"{index:02d}_{name}")
    if licenseReport:
        shutil.copy2(licenseReport, pluginDir / "THIRD_PARTY_LICENSES.html")
    else:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_notices.py"),
                        str(pluginDir / "THIRD_PARTY_LICENSES.html")], check=True, cwd=ROOT)
    if not rustLicenseReport:
        sysroot = subprocess.run(["rustc", "--print", "sysroot"], check=True, capture_output=True, text=True).stdout.strip()
        rustLicenseReport = Path(sysroot) / "share" / "doc" / "rust" / "COPYRIGHT-library.html"
    if not rustLicenseReport.is_file():
        raise FileNotFoundError(f"{rustLicenseReport} not found; install Rust documentation with rustup component add rust-docs")
    shutil.copy2(rustLicenseReport, pluginDir / "RUST_LICENSES.html")
    return pluginDir


def pack(pluginDir: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(pluginDir.rglob("*")):
            if path.is_dir():
                continue
            info = zipfile.ZipInfo.from_file(path, path.relative_to(pluginDir.parent).as_posix())
            if path.parent.name == "bin":
                info.external_attr = 0o100755 << 16
            with path.open("rb") as handle:
                zf.writestr(info, handle.read(), compress_type=zipfile.ZIP_DEFLATED)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the fast_photogrammetry Meshroom plugin folder.")
    parser.add_argument("--target", help="Rust target triple (default: this machine)")
    parser.add_argument("--profile", default="release", help="Cargo profile (default: release)")
    parser.add_argument("--out", default=str(ROOT / "dist"), help="output folder (default: dist)")
    parser.add_argument("--skip-build", action="store_true", help="reuse already built binaries")
    parser.add_argument("--zip", action="store_true", help="also create a zip archive of the plugin folder")
    parser.add_argument("--license-report", type=Path, help="use a pre-generated cargo-about license report")
    parser.add_argument("--rust-license-report", type=Path, help="use a pre-generated Rust standard library license report")
    parser.add_argument("--mingw-license", type=Path, action="append", default=[],
                        help="MinGW-w64 / GCC runtime license file for *-windows-gnu targets (repeatable)")
    parser.add_argument("cargo_args", nargs=argparse.REMAINDER, help="extra arguments for cargo after --")
    args = parser.parse_args()

    cargoArgs = [a for a in args.cargo_args if a != "--"]
    triple = args.target or hostTriple()
    if not args.skip_build:
        build(args.target, triple, args.profile, cargoArgs)

    outDir = Path(args.out).resolve()
    outDir.mkdir(parents=True, exist_ok=True)
    pluginDir = assemble(triple, args.target, args.profile, outDir, args.license_report, args.rust_license_report,
                         args.mingw_license)
    print(f"plugin folder: {pluginDir}")

    if args.zip:
        archive = outDir / f"{PLUGIN_NAME}-{workspaceVersion()}-{platformName(triple)}.zip"
        pack(pluginDir, archive)
        print(f"archive: {archive}")

    if "apple" in triple:
        print("note: macOS needs a Vulkan loader with MoltenVK (Vulkan SDK) at runtime.")
    if platform.system() == "Windows" and "windows" not in triple:
        print("note: the binaries were built for another platform.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
