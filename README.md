<p align="center"><img src="assets/icon.svg" alt="FastPhotogrammetry icon" width="128"></p>

# FastPhotogrammetry

GPU-accelerated replacements for three photogrammetry steps of [Meshroom](https://github.com/alicevision/Meshroom),
written in Rust and computed with Vulkan, packaged as a Meshroom plugin.

| Meshroom node | Executable | Replaces | Documentation |
|---|---|---|---|
| StructureFromMotionFast | `fast_incrementalSfM` | StructureFromMotion | [docs/fast_incrementalSfM.md](docs/fast_incrementalSfM.md) |
| DepthMapFast | `fast_depthMapEstimation` | DepthMap | [docs/fast_depthMapEstimation.md](docs/fast_depthMapEstimation.md) |
| MeshingFast | `fast_meshing` | Meshing | [docs/fast_meshing.md](docs/fast_meshing.md) |

The executables read and write the same file formats as the corresponding AliceVision programs, so the nodes can
be combined freely with all other Meshroom nodes. The plugin also adds the pipeline template
**Photogrammetry Fast**: the standard *Photogrammetry* pipeline with the three nodes above.

- GPU only (Vulkan 1.1), no CUDA; several GPUs are used together by the depth map step.
- Each node exposes the parameters the executable evaluates; its documentation tab explains which parameters to
  change for speed, for quality, and for very large or very small image sets.

> **Note:** `fast_meshing` (node **MeshingFast**) is currently **experimental**. For better results, replace
> MeshingFast with the standard Meshroom **Meshing** node; its inputs and outputs are compatible, so the
> remaining pipeline stays unchanged.

## Installation

Download the archive for your platform from the [releases](https://github.com/natowi/fastphotogrammetry/releases), unpack it and copy the folder `fast_photogrammetry`
into `<Meshroom>/plugins/` (Meshroom 2025.1.x). Restart Meshroom.

| Platform | Status |
|---|---|
| Windows x86_64 | supported |
| Linux x86_64 | supported |
| macOS arm64 | experimental; needs a Vulkan loader with MoltenVK (LunarG Vulkan SDK) |

## Building

Requirements: Rust (stable toolchain; tested with 1.97), the `rust-docs` Rust component, Python 3, and
[`cargo-about`](https://github.com/EmbarkStudios/cargo-about) 0.8.4 for license notices.

    cargo install cargo-about --version 0.8.4 --locked
    rustup component add rust-docs

    python scripts/build_plugin.py --zip

builds the three executables in release mode and writes `dist/fast_photogrammetry/` and
`dist/fast_photogrammetry-<version>-<platform>.zip`. Options:

| Option | |
|---|---|
| `--target <triple>` | cross target, e.g. `x86_64-pc-windows-gnu` or `aarch64-apple-darwin` |
| `--skip-build` | only reassemble the plugin folder |
| `--out <folder>` | output folder (default `dist`) |
| `--license-report <file>` | use an existing cargo-about report instead of generating one |
| `--rust-license-report <file>` | use an existing Rust standard library copyright report |
| `--mingw-license <file>` | MinGW-w64 / GCC runtime license file for `*-windows-gnu` builds (repeatable) |

The Vulkan loader is opened at runtime, so no Vulkan SDK is needed for building. WGSL shaders are compiled to
SPIR-V at build time and embedded in the executables. On Windows the C runtime is linked statically, so
no Visual C++ redistributable is needed.

Cross build Linux -> Windows with MinGW:

    rustup target add x86_64-pc-windows-gnu
    sudo apt install gcc-mingw-w64-x86-64
    python scripts/build_plugin.py --target x86_64-pc-windows-gnu --zip

Such a build links parts of the MinGW-w64 runtime (winpthreads) and of libgcc statically. `build_plugin.py`
therefore copies the license files of the MinGW-w64 installation into `MINGW_LICENSES/` of the plugin folder; it finds
them in the usual Debian/Ubuntu and MSYS2 locations, or takes them from `--mingw-license <file>` (repeatable), and stops
if none are found. The official releases are built with MSVC.

The GitHub workflow in `.github/workflows/build.yml` builds and tests on Windows, Linux and macOS (arm64) and
attaches the plugin archives and corresponding vendored source archive to releases for tags `v*`. The source archive
includes instructions for rebuilding with a modified copy of the LGPL-2.1 rawloader library.

## Repository layout

```
crates/
  fast-sfm/          fast_incrementalSfM, sfm-compare
  fast-depthmap/     fast_depthMapEstimation, depth map tools
  fast-meshing/      fast_meshing, meshing-synth
  shared/            modules used by several crates (SfMData / Alembic I/O, camera models, Vulkan setup,
                     shader build script)
plugin/              Meshroom plugin sources (node descriptions, pipeline template, config.json)
scripts/             build_plugin.py (plugin folder and archive), generate_notices.py (third-party license
                     report), pack_source.py (source archive)
.github/workflows/   GitHub Actions workflow (build, tests, release with plugin and source archives)
tests/               synthetic SfM dataset generator, packaging tests
docs/                documentation of the three programs
assets/              project icon and GitHub social preview image
LICENSE, NOTICE      MPL 2.0 license text; copyright notices and files derived from Meshroom / AliceVision
about.toml           cargo-about configuration of the third-party license report
about.hbs            template of the third-party license report
```

## Tests

    cargo test --workspace --release --locked
    python -m unittest discover -s tests -p test_packaging.py

GPU tests of the depth map kernels: `FAST_GPU_TESTS=1` (on machines without GPU additionally
`FAST_VULKAN_ALLOW_CPU_DEVICE=1` with a software Vulkan driver such as lavapipe). Tests against a real Meshroom
`sfm.abc`: set `FAST_TEST_SFM_ABC` to its path.

## License and third-party notices

FastPhotogrammetry is a Meshroom community plugin, Copyright (c) 2026 natowi, distributed under the
[Mozilla Public License 2.0](LICENSE). [NOTICE](NOTICE) lists the copyright notices and the files that are derived
from Meshroom or based on AliceVision (both Copyright (c) AliceVision contributors, MPL 2.0).

The node descriptions and the pipeline template in `plugin/meshroom` are derived from the AliceVision / Meshroom
node definitions, also distributed under the MPL 2.0. Release plugin archives include the MPL license, `NOTICE`,
third-party dependency notices (every package with its complete license expression; dual-licensed packages with
all their licenses), and Rust standard-library notices. The `fast_incrementalSfM` executable uses `rawloader`, which
is licensed under LGPL-2.1; the corresponding vendored source and rebuild instructions are included in each release.
