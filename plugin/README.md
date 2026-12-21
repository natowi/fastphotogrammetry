# fast_photogrammetry – Meshroom plugin

GPU (Vulkan) replacements for three Meshroom photogrammetry nodes:

| Node | Executable | Replaces |
|---|---|---|
| StructureFromMotionFast | `fast_incrementalSfM` | StructureFromMotion |
| DepthMapFast | `fast_depthMapEstimation` | DepthMap |
| MeshingFast | `fast_meshing` | Meshing |

and the pipeline template **Photogrammetry Fast** (File > New Pipeline), which is the standard
*Photogrammetry* pipeline with these three nodes in place of the originals.

> **Note:** `fast_meshing` (node **MeshingFast**) is currently **experimental**. For better results, replace
> MeshingFast with the standard Meshroom **Meshing** node; its inputs and outputs are compatible, so the
> remaining pipeline stays unchanged.

## Installation

1. Copy this folder into `<Meshroom>/plugins/` (Meshroom 2025.1.x).
2. Restart Meshroom.

Requirements: a GPU with a Vulkan 1.1 driver. On macOS a Vulkan loader with MoltenVK
(e.g. from the LunarG Vulkan SDK) is needed.

## License and source

FastPhotogrammetry is a Meshroom community plugin, Copyright (c) 2026 natowi, distributed under
the Mozilla Public License 2.0; see `LICENSE`. Source code: https://github.com/natowi/fastphotogrammetry

The node descriptions and pipeline template are derived from Meshroom, and parts of the programs
are based on AliceVision, both Copyright (c) AliceVision contributors, also distributed under the
MPL 2.0; `NOTICE` lists these files. Third-party licenses and notices are in
`THIRD_PARTY_LICENSES.html` and `RUST_LICENSES.html` (and `MINGW_LICENSES/` in builds made with
MinGW-w64).

`fast_incrementalSfM` uses rawloader, distributed under the GNU Lesser General Public License
version 2.1. You may modify the work for your own use and reverse engineer it to debug those
modifications. The corresponding source, including rawloader, and instructions to rebuild with
a modified library are in `fast_photogrammetry-source.zip` alongside the binary archives on the
same GitHub release (https://github.com/natowi/fastphotogrammetry/releases, release with the same
version tag as this plugin). If you redistribute this plugin, provide recipients with those source
materials and preserve the applicable license notices.

## Layout

```
fast_photogrammetry/
  bin/                 executables, put in front of PATH for the plugin nodes
  meshroom/
    config.json        environment variables for the nodes (only set if not already defined)
    photogrammetryFast.mg
    fastPhotogrammetry/  node descriptions
  LICENSE, NOTICE, THIRD_PARTY_LICENSES.html, RUST_LICENSES.html
```

`config.json` sets `ALICEVISION_BIN` to `<Meshroom>/aliceVision/bin`. `fast_meshing` uses
`aliceVision_convertSfMFormat` from there to read Alembic SfM files, and `fast_incrementalSfM`
uses `aliceVision_sfmColorizing` for image formats it cannot decode itself (e.g. HEIC).
