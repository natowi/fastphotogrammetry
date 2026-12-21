# fast_incrementalSfM

Incremental Structure-from-Motion in Rust with GPU (Vulkan) scored robust estimation.
It reads and writes the same files as the Meshroom *StructureFromMotion* node and is used by the
**StructureFromMotionFast** node.

## Inputs and outputs

| | |
|---|---|
| `--input` | SfMData from CameraInit (`.sfm` / `.json`) |
| `--featuresFolders` | `.feat` files (`<viewId>.<describer>.feat`) |
| `--matchesFolders` | `*.matches.txt` |
| `--output` | `sfm.abc` (Alembic, written directly) or `.sfm` / `.json` |
| `--outputViewsAndPoses` | `cameras.sfm` |
| `--extraInfoFolder` | `sfm_report.html`, `residuals_histogram.svg`, `sfm_log.html`, `bundle_adjustment.csv`, `intrinsics_history.csv`, `stats.json`, `cloud_and_poses<interFileExtension>`, `sfm_native_report.txt` |

The Alembic writer produces the same object and property layout as AliceVision 3.3, so Meshroom,
AliceVision tools and any Alembic reader can open the file.

## Pipeline

| Step | Implementation |
|---|---|
| Load features / matches | parallel |
| Tracks | union-find over pairwise matches; `minInputTrackLength`; `filterTrackForks` (off: forked tracks keep one feature per view) |
| Match filter | `minNumberOfMatches` / `maxNumberOfMatches` per image pair and describer type |
| Initial pair | best image pairs, 8-point hypotheses scored in one GPU batch (Sampson / MSAC), local optimisation, pose and triangulation angle check; manual pair with `initialPairA/B` |
| Resection | P3P hypotheses scored on the GPU (all views of a group together), adaptive stop, a-contrario threshold per view (capped at 4 x `maxReprojectionError`), non-linear pose refinement |
| Triangulation | multi-view DLT with reprojection and angle checks, per-view thresholds, track extension of existing landmarks |
| Bundle adjustment | Levenberg-Marquardt with Schur complement, exact derivatives (jets), Huber loss (`observationConstraint=Scale`: residuals divided by the feature scale) |
| Outliers | reprojection > `maxReprojectionError`, angle < `minAngleForLandmark`, repeated BA while more than `bundleAdjustmentMaxOutliers` outliers are removed |
| Track completion | final completion pass + global BA (`--trackCompletion 0` disables it) |
| Alignment | `useAutoTransform`: Y axis from the camera X axes (EXIF orientation aware), GPS scale and north if available, ground level from the point cloud |
| Colors | JPEG, PNG, TIFF, EXR (the AliceVision image file types) and camera RAW decoded directly; other formats (WebP, BMP, HEIC/HEIF, CR3, ...) via `aliceVision_sfmColorizing` (next to the executable, in `ALICEVISION_BIN` or in `PATH`) |

The first `nbFirstUnstableCameras` cameras are added one by one with a global BA, then groups of up to
`maxImagesPerGroup` with local BA (`useLocalBA`), and a final global BA.

### Camera models

| Family | Distortion | Undistortion |
|---|---|---|
| pinhole | none, radialk1, radialk3, radialk3pt, brown, fisheye4, fisheye1 | none, radialk3, 3deanamorphic4, 3declassicld, 3deradial4 |
| equidistant (fisheye, also > 180 deg) | none, radialk3pt and the above | - |
| equirectangular (360 deg) | - | - |

All geometry works on unit bearing vectors, so fisheye lenses beyond 180 deg and panoramas are supported.
Undistortion models are applied once and kept constant; written observations keep the original pixel coordinates.

## Command line

All options of the Meshroom *StructureFromMotion* node are accepted; unknown options are ignored.

Used: `input`, `output`, `outputViewsAndPoses`, `extraInfoFolder`, `featuresFolders`, `matchesFolders`,
`describerTypes`, `observationConstraint`, `localizerEstimatorError` (0 = a-contrario per view),
`localizerEstimatorMaxIterations`, `useLocalBA`, `nbFirstUnstableCameras`, `maxImagesPerGroup`,
`bundleAdjustmentMaxOutliers`, `maxNumberOfMatches`, `minNumberOfMatches`, `minInputTrackLength`,
`minNumberOfObservationsForTriangulation`, `minAngleForTriangulation`, `minAngleForLandmark`,
`maxReprojectionError`, `minAngleInitialPair`, `maxAngleInitialPair`, `useOnlyMatchesFromInputFolder`,
`lockAllIntrinsics`, `minNbCamerasToRefinePrincipalPoint`, `filterTrackForks`, `computeStructureColor`,
`useAutoTransform`, `initialPairA`, `initialPairB` (view id or file name), `interFileExtension`,
`maxCoresAvailable`.

Additional: `trackCompletion` (default 1), `randomSeed` (default 5489).

Not supported: rig constraints (`useRigConstraint`, `rigMinNbCamerasForCalibration`; views of a rig are solved
independently), `lockScenePreviouslyReconstructed`, `localizerEstimator`, `localBAGraphDistance`,
`logIntermediateSteps`.

## Environment variables

| Variable | Effect |
|---|---|
| `FAST_SFM_GPU_INDEX` | use the Vulkan device with this index (default: first discrete GPU) |
| `FAST_VULKAN_ALLOW_CPU_DEVICE=1` | allow software Vulkan devices (testing only) |
| `ALICEVISION_BIN` | folder with `aliceVision_sfmColorizing` |

## Validation

Real dataset (41 images, Meshroom default parameters), compared with AliceVision 3.3.0:

| | fast_incrementalSfM | AliceVision 3.3.0 |
|---|---|---|
| Cameras | 41/41 | 41/41 |
| Landmarks | 80 776 | 80 764 |
| Observations | 347 062 | 353 959 |
| RMSE per component | 1.171 px | 1.236 px |

Camera deviation: centers 0.02 %, rotations 0.011 deg after similarity alignment; 1.1 cm / 0.21 deg without
alignment. AliceVision needed 254 s for this SfM on 16 cores; the first GPU version ran in 12.6 s on 2 cores with
a software Vulkan device.

Synthetic end-to-end tests (`tests/sfm_gen_synthetic.py`, 14 cameras, 4000 points, 0.3 px noise, outlier
matches, focal length 3 % off): all camera models within 0.0035 % camera center error (equirectangular 0.010 %).

    python tests/sfm_gen_synthetic.py out/brown brown
    fast_incrementalSfM --input out/brown/cameraInit.sfm --featuresFolders out/brown/feat \
        --matchesFolders out/brown/match --describerTypes dspsift --output out/sfm.abc \
        --outputViewsAndPoses out/cameras.sfm --extraInfoFolder out
    sfm-compare out/brown/gt.sfm out/cameras.sfm

## Known limitations and open points

- Rig constraints, continuing an existing reconstruction, markers and surveys are not implemented.
- `localBAGraphDistance` is fixed (new views + neighbours with at least 50 common landmarks).
- Unstable poses are not removed again (`minPointsPerPose`).
- Initial pair: 8-point + Sampson threshold is stricter than AliceVision's 5-point AC-RANSAC; about 2 % fewer
  observations than AliceVision on the reference dataset.
- Bundle adjustment is the largest time share and still runs on the CPU.
- RAW colors: local demosaicing and camera-to-sRGB matrix, EXIF orientation of RAW files not applied.

## History

1. GPU-scored initial pair and resection, own bundle adjustment, pinhole camera models.
2. Alignment like AliceVision (`useAutoTransform`, GPS), all AliceVision camera models on bearing vectors.
3. `observationConstraint` Basic/Scale, direct color decoding incl. RAW, per-view a-contrario thresholds,
   track extension and completion, match filters, `filterTrackForks`, native Alembic writer,
   extra info outputs (report, histogram, statistics).
