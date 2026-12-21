# fast_depthMapEstimation

Multi-view stereo depth map estimation (plane-sweep SGM + refinement) in Rust, computed entirely on the GPU
through Vulkan. It reads and writes the same files as the Meshroom *DepthMap* node and is used by the
**DepthMapFast** node. No CUDA is required; any GPU with a Vulkan 1.1 driver works, several GPUs are used together.

## Inputs and outputs

| | |
|---|---|
| `--input` | SfMData (`sfm.abc`, `.sfm`, `.json`) |
| `--imagesFolder` | prepared images from PrepareDenseScene (`<viewId>.exr`, ...) |
| `--output` | folder for `<viewId>_depthMap.exr` and `<viewId>_simMap.exr` |
| `--rangeStart` / `--rangeSize` | view range of the Meshroom chunk |

The EXR files carry the same camera metadata as AliceVision (`AliceVision:CArr`, `AliceVision:iCamArr`,
`AliceVision:P`, downscale), so *DepthMapFilter*, *Meshing* and *Texturing* use them unchanged.

## Pipeline

1. Neighbour selection from SfM landmarks (`minViewAngle`, `maxViewAngle`, `maxTCams`).
2. Per tile: depth plane list from the SfM seeds around the tile (upper bound `sgmMaxDepths`).
3. GPU-resident cost volume: one invocation per pixel and depth plane, images as textures (hardware bilinear
   filtering, Lab + luma), best / second-best fusion over the target cameras, SGM aggregation along X/Y paths
   with P2 adapted to the colour discontinuity, best depth selection; one readback per tile.
4. Edge-preserving interpolation of the SGM depth, refinement on the refine raster
   (`refineScale` x `refineStepXY`) with `refineWSH`, `refineGammaC/P`, `refineHalfNbDepths`, `refineSubsampling`.
5. Quality filters on the refined buffers (range boundary rejection, local support filter, optional multi-view
   consistency), then a single readback and EXR output.

Shaders are WGSL, compiled to SPIR-V at build time (`crates/shared/build_shaders.rs`) and embedded.
A persistent Vulkan pipeline cache is kept in the temporary folder (`fast_depthmap/`).

### Multi-GPU scheduling

With `--nbGPUs 0` (all devices) or more than one selected device, the process starts one persistent worker per
GPU (`--nativePipelineSlots 2` for two per GPU). Each worker owns its Vulkan device, pipelines and an image cache
and receives single views:

- largest estimated work first, view-level work stealing;
- the scheduler sends the view order to every worker, which decodes the images in the background;
- tail control: a free device does not take one of the last views if a faster one would finish it earlier;
- failures: the view is retried (preferably on the other device), the device is downgraded and its worker
  restarted, two consecutive failures quarantine the device, the node fails after `--nativeMaxViewAttempts`;
- stalls: no timeouts; after `--nativeStallFactor` x the predicted time (at least `--nativeStallMinSeconds`)
  a speculative copy runs on a free device;
- at the end every worker releases its GPU resources; the scheduler waits at most
  `--nativeWorkerExitGraceSeconds`.

## Command line

All options of the Meshroom *DepthMap* node are accepted; unknown options are ignored.

Used: `input`, `output`, `imagesFolder`, `rangeStart`, `rangeSize`, `downscale`, `minViewAngle`, `maxViewAngle`,
`maxTCams`, `tileBufferWidth`, `tileBufferHeight`, `tilePadding`, `sgmScale`, `sgmStepXY`, `sgmMaxTCamsPerTile`,
`sgmWSH`, `sgmGammaC`, `sgmGammaP`, `sgmP1`, `sgmP2Weighting`, `sgmMaxDepths` (max. 2048), `sgmMaxSimilarity`,
`sgmFilteringAxes`, `refineEnabled`, `refineScale`, `refineStepXY`, `refineMaxTCamsPerTile`, `refineSubsampling`,
`refineHalfNbDepths` (max. 32), `refineWSH` (max. 7), `refineGammaC`, `refineGammaP`, `nbGPUs`, `verboseLevel`
(`debug`/`trace` enables the trace output).

Additional:

| Option | Default | Effect |
|---|---|---|
| `minDepth` / `maxDepth` | from SfM | fixed depth range |
| `nativeQualityFilters` | 1 | all quality filters on/off |
| `nativeRejectRangeBoundary` | 1 | reject SGM minima on the first/last depth plane |
| `nativeSgmMinMargin` | 0 | minimum margin between best and second best SGM cost (0 = off) |
| `nativeMinConsistentViews` | 0 | neighbour views that must confirm a refined depth (0 = off) |
| `nativeConsistencyNcc` | 0.2 | NCC threshold of the consistency check |
| `nativeInterpTolerance` | 0.01 | relative tolerance of the edge-preserving interpolation |
| `nativeOutlierMinSupport` | 5 | supporting neighbours (5x5) to keep a depth |
| `nativeOutlierTolerance` | 0.01 | relative depth tolerance for support |
| `nativePipelineSlots` | 1 | workers per GPU (1 or 2) |
| `nativeMicrotilePreflightMinViews` | 50 | views per chunk from which the microtile preflight runs (> 512 planes) |
| `nativeMaxViewAttempts` | 3 | attempts per view |
| `nativeSpeculativeRetry` | 1 | speculative copy of stalled views |
| `nativeStallFactor` | 4 | stall detection factor |
| `nativeStallMinSeconds` | 120 | minimum time before a view counts as stalled |
| `nativeWorkerExitGraceSeconds` | 20 | wait for workers to exit |

## Environment variables

| Variable | Effect |
|---|---|
| `FAST_DEPTHMAP_IMAGE_CACHE_MB` | image cache per worker (default 3072) |
| `FAST_DEPTHMAP_TRACE=1` | detailed trace output |
| `FAST_DEPTHMAP_WRITE_STATUS=1` | write `0.status` / `0.statistics` (standalone benchmarks only; inside Meshroom these files belong to Meshroom) |
| `FAST_DEPTHMAP_SEED_MARGIN` | margin of the SfM seed area around a tile (default 0) |
| `FAST_DEPTHMAP_SGM_MAX_VOLUME_MB` | upper limit of one SGM volume (split into bands above) |
| `FAST_DEPTHMAP_TILE_IN_FLIGHT`, `FAST_DEPTHMAP_MICROTILE_WIDTH` | dispatch tuning |
| `FAST_DEPTHMAP_REFINE_BAND_WORK`, `FAST_DEPTHMAP_REFINE_BANDS_PER_SUBMIT` | refine band size |
| `FAST_DEPTHMAP_LEGACY_COST=1`, `FAST_DEPTHMAP_LEGACY_REFINE=1` | previous cost volume / refine path for A/B measurements |
| `FAST_VULKAN_ALLOW_CPU_DEVICE=1` | allow software Vulkan devices (testing only) |
| `FAST_GPU_TESTS=1` | enable the GPU unit tests (`cargo test`) |

`FAST_DEPTHMAP_WORKER`, `FAST_DEPTHMAP_SERVE`, `FAST_DEPTHMAP_VULKAN_DEVICE`, `FAST_DEPTHMAP_MICROTILE_PROBE`,
`FAST_DEPTHMAP_PROBE_*` and `FAST_DEPTHMAP_TEST_*` are set internally for worker processes and tests.

## Tools

| Tool | Purpose |
|---|---|
| `depthmap-quality <reference.exr> <candidate.exr>` | valid pixels, error statistics, outliers > 1 % / 5 %, roughness |
| `depthmap-benchmark` | statistics of several depth maps |
| `exr-compare`, `exr-stats` | compare / inspect single EXR maps |
| `inspect-exr-camera`, `inspect-alembic-camera` | camera metadata of prepared images / Alembic scenes |

## Validation

Against an AliceVision depth map (2016 x 1512, downscale 2): the median relative error dropped from 4.6 % of the
first GPU version to 0.87 % after the SGM scan order fix and the refinement on the full refine raster. The
GPU-resident cost volume reproduces the previous path (99.6 % bit-identical pixels, identical validity mask).

## Known limitations

- `sgmMaxDepths` is limited to 2048, `refineHalfNbDepths` to 32, `refineWSH` to 7.
- Custom patch patterns, colour optimisation and intermediate exports of AliceVision are not implemented.
- The multi-view consistency filter removes many pixels on small datasets and is therefore off by default.

## History

1. GPU cost volume, SGM aggregation and refinement on the CPU.
2. SGM aggregation and depth selection on the GPU, corrected SGM scan order, refinement on the GPU on the
   refine raster, quality filters, fault-tolerant multi-GPU scheduler.
3. Natural number of depth planes per tile, persistent workers per GPU with image cache and prefetch,
   tail control, speculative retries.
4. GPU-resident cost volume and SGM with texture sampling, refine with textures and in-place filtering,
   driver-side fence waits, SPIR-V compiled at build time, persistent pipeline cache.
5. Explicit GPU release at the end, reserved prefetch per worker, phase timing.
6. Prefetch of the complete view order per worker, Meshroom status files left to Meshroom.
