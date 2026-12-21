# fast_meshing

Meshing by depth map fusion on the GPU (Vulkan) in Rust. It reads and writes the same files as the Meshroom
*Meshing* node and is used by the **MeshingFast** node. The algorithm differs from AliceVision (TSDF fusion and
Surface Nets instead of Delaunay tetrahedralization and graph cut); inputs and outputs are compatible.

## Inputs and outputs

| | |
|---|---|
| `--input` | SfMData (`sfm.abc`, `.sfm`, `.json`) |
| `--depthMapsFolder` | `<viewId>_depthMap.exr` / `<viewId>_simMap.exr` (DepthMapFilter) |
| `--outputMesh` | `mesh.obj` (same axis convention as `sfm.abc`) |
| `--output` | `densePointCloud.abc` with per-vertex visibilities (for Texturing) |

Also written: `boundingBox.txt` next to the mesh.

Alembic SfM input: views, intrinsics and poses are converted with `aliceVision_convertSfMFormat`, the landmarks
are read directly. `.sfm` / `.json` input is read directly.

## Pipeline

1. Depth and similarity maps are loaded in parallel; the camera comes from the EXR header, otherwise from the SfM.
   The similarity gives the per-pixel weight.
2. Reconstruction space: `--boundingBox`, otherwise `estimateSpaceFromSfM` (landmarks with at least
   `estimateSpaceMinObservations` observations and `estimateSpaceMinObservationAngle`), otherwise a percentile
   (`universePercentile`) of the depth points.
3. Start voxel = `voxelFactor` x median pixel footprint; sparse 8^3 blocks around all depth samples.
4. TSDF fusion on the GPU: every voxel tests all views of a batch, truncation
   max(`truncVoxels` x voxel, `truncPixels` x pixel size), free-space carving.
5. Sparse Surface Nets, small components removed, normals oriented towards the cameras.
6. The voxel size is adapted until the observed surface has about `maxTriangles` triangles.
7. Visibility per vertex -> `densePointCloud.abc`.

### Surface modes (`--surfaceMode`)

| Mode | Result |
|---|---|
| `visibility` (default) | detailed measured surface; closure only where no camera sees through; real holes stay open; floaters removed per voxel |
| `open` | observed surface only |
| `shell` | watertight shell around all observed blocks |

`visibility` mode:

1. Free-space voting on the GPU, once, on a coarse cell grid (cell size `visCellSize` or 16 x start voxel,
   at most `visMaxCells` cells): every `visRayStep`-th depth pixel casts a ray; cells in front of the depth are
   free (with a direction bin), the depth point is a hit, cells up to `visBehindCells` behind are "behind".
2. Confirmed free cells (real holes): at least `visMinFreeRays` rays from `visMinDirections` directions and
   free > `visFloaterRatio` x hits. Inside cells: at least `visMinBehindRays` rays end in front and no hit.
3. Floaters: a surface voxel is removed if at least `visFloaterMinViews` views see through it and that is more
   than `visFloaterRatio` x the views that confirm it (`visRemoveFloaters`).
4. Inside/outside field: harmonic interpolation (multigrid, `visIterations` per level), surface at `visThreshold`.
5. The closure surface is extracted coarsely (cell resolution) only in cells without measurement
   (`visClosureMinHits`) and at most `visClosureRange` cells away from measured surface, and appended to the fine
   mesh. It is not stitched to the fine surface; small gaps or overlaps of cell size are possible at the seams.

## Command line

All options of the Meshroom *Meshing* node are accepted; unknown options are ignored.

Used: `input`, `depthMapsFolder`, `output`, `outputMesh`, `boundingBox`, `estimateSpaceFromSfM`,
`estimateSpaceMinObservations`, `estimateSpaceMinObservationAngle`, `maxPoints`, `minStep`, `minVis`,
`nPixelSizeBehind` (open / shell), `maxCoresAvailable`.

Not supported (warning): `colorizeOutput`, `addLandmarksToTheDensePointCloud`, `saveRawDensePointCloud`,
`exportDebugTetrahedralization`, `addMaskHelperPoints`. The Delaunay / graph-cut options are ignored.

Additional (also as environment variables `FAST_MESHING_<NAME>`):

| Option | Environment variable | Default |
|---|---|---|
| `surfaceMode` | `FAST_MESHING_MODE` | visibility |
| `maxTriangles` | `FAST_MESHING_MAX_TRIANGLES` | 2.5e6 |
| `universePercentile` | - | 0.999 |
| `voxelFactor` | `FAST_MESHING_VOXEL_FACTOR` | 1.25 |
| `truncVoxels` / `truncPixels` | `FAST_MESHING_TRUNC_VOXELS` / `_TRUNC_PIXELS` | 2.5 / 3 |
| `visThreshold` | `FAST_MESHING_VIS_THRESHOLD` | 0.5 |
| `visClosureRange` | `FAST_MESHING_VIS_CLOSURE_RANGE` | 6 cells |
| `visClosureMinHits` | `FAST_MESHING_VIS_CLOSURE_MIN_HITS` | 1 |
| `visCellSize` | `FAST_MESHING_VIS_CELL_SIZE` | 0 (auto) |
| `visMaxCells` | `FAST_MESHING_VIS_MAX_CELLS` | 32e6 |
| `visRemoveFloaters` | `FAST_MESHING_VIS_REMOVE_FLOATERS` | 1 |
| `visFloaterMinViews` | `FAST_MESHING_VIS_FLOATER_MIN_VIEWS` | 2 |
| `visFloaterRatio` | `FAST_MESHING_VIS_FLOATER_RATIO` | 4 |
| `visRayStep` | `FAST_MESHING_VIS_RAY_STEP` | 4 |
| `visMinFreeRays` | `FAST_MESHING_VIS_MIN_FREE` | 3 |
| `visMinDirections` | `FAST_MESHING_VIS_MIN_DIRS` | 2 |
| `visMinBehindRays` | `FAST_MESHING_VIS_MIN_BEHIND` | 2 |
| `visBehindCells` | `FAST_MESHING_VIS_BEHIND_CELLS` | 2 |
| `visIterations` | `FAST_MESHING_VIS_ITERATIONS` | 40 |
| `watertight` (legacy) | `FAST_MESHING_WATERTIGHT` | 1 = shell, 0 = open, if no surface mode is given |

Further environment variables: `FAST_MESHING_GPU_INDEX` (Vulkan device), `FAST_MESHING_VOXEL_SIZE` (fixed voxel
size), `FAST_MESHING_FREE_WEIGHT`, `FAST_MESHING_NO_SIM=1` (ignore similarity weights), `FAST_MESHING_DEBUG=1`,
`FAST_MESHING_KEEP_TMP=1` (keep the converted SfM file), `FAST_VULKAN_ALLOW_CPU_DEVICE=1` (testing only),
`ALICEVISION_BIN` (folder with `aliceVision_convertSfMFormat`).

## Tools

`meshing-synth <cameras.sfm> <outFolder> [noise] [downscale]` renders depth maps of an analytic scene (sphere and
box) for the cameras of an SfMData file, for tests without real data.

## Validation

Synthetic (6 real camera poses, sphere + box, 0.2 % depth noise): mean distance to the exact surface 1.4 mm.
`visibility` mode with 5 mm depth noise: mean 1.7 mm, about 3 s in total on a software Vulkan device.
On a 41-image dataset the closure computation in fine resolution took 58 s; computing the closure coarsely
reduced it to a few seconds in the synthetic test.

## Known limitations and open points

- `aliceVision_convertSfMFormat` is searched only in `ALICEVISION_BIN` and in the folder of the executable,
  not in `PATH`. When the executable does not sit in the AliceVision `bin` folder (e.g. in the Meshroom plugin),
  `ALICEVISION_BIN` must point there; the plugin's `config.json` sets it. Planned: also search `PATH` and
  `ALICEVISION_ROOT/bin`, or read the Alembic views, intrinsics and poses directly.
- Only OBJ output. Colouring, raw dense point cloud and debug tetrahedralization are not available.
- The closure surface is not stitched to the fine surface.
- Unseen back sides are closed as plausible, but guessed surfaces.

## History

1. GPU TSDF fusion, Surface Nets, visibilities, native Alembic output.
2. Mesh in the Alembic/viewer frame, finer voxels, optional watertight shell.
3. Voxel size controlled by the real triangle count (`maxTriangles`), open surface as default.
4. `visibility` mode: GPU free-space voting, real holes stay open, floater removal, closure of unseen areas.
5. Per-voxel floater detection, triangle budget only for observed surface, narrower truncation band.
6. Voting once on a coarse grid, coarse closure surface only near measured surface, fine surface unchanged.
