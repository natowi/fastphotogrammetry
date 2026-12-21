# Copyright (c) 2026 natowi
# Portions of this file are derived from Meshroom (https://github.com/alicevision/Meshroom),
# Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

__version__ = "1.0"

from meshroom.core import desc
from meshroom.core.utils import DESCRIBER_TYPES, VERBOSE_LEVEL


class StructureFromMotionFast(desc.AVCommandLineNode):
    """Incremental Structure-from-Motion on the GPU (Vulkan), executable: fast_incrementalSfM."""

    commandLine = "fast_incrementalSfM {allParams}"
    size = desc.DynamicNodeSize("input")
    gpu = desc.Level.NORMAL
    cpu = desc.Level.INTENSIVE
    ram = desc.Level.NORMAL

    category = "Sparse Reconstruction"
    documentation = """
Incremental Structure-from-Motion with GPU-accelerated robust estimation (Rust + Vulkan).

Same inputs and outputs as the *StructureFromMotion* node (SfMData, features, matches -> sfm.abc,
cameras.sfm and the extra info folder with report and statistics), so it can replace it 1:1 in any pipeline.
Pose and essential-matrix hypotheses are scored on the GPU through Vulkan. A Vulkan capable GPU is required.

Differences to *StructureFromMotion*:
- Rig constraints are not supported (views of a rig are solved independently).
- Structure colors are computed directly (JPEG, PNG, TIFF, EXR, RAW); other formats (e.g. WebP, HEIC)
  fall back to `aliceVision_sfmColorizing` of the Meshroom installation.

## Tuning

**Faster**
- *Maximum Number Of Matches*: 5000-10000 limits the matches per image pair; usually no visible loss.
- *Localizer Max Ransac Iterations*: 10000-20000 instead of 50000.
- *Track Completion*: off skips the final completion pass and global bundle adjustment.
- *Min Input Track Length*: 3 drops weak two-view tracks early.
- *Local Bundle Adjustment*: keep on.

**More accurate**
- *Observation Constraint*: Scale (default) weights residuals by the feature scale.
- *Min Observations For Triangulation*: 3 gives a cleaner point cloud (slightly fewer cameras may be solved).
- *Max Reprojection Error*: 2-3 px for sharp, well calibrated images.
- *Filter Track Forks*: on removes inconsistent tracks.
- *Lock All Intrinsic Camera Parameters*: on if the cameras are already calibrated.

**Many images (several hundred and more)**
- Keep *Local Bundle Adjustment* on and limit *Maximum Number Of Matches*.
- *Max Images Per Group*: 50 and more reduces the number of global bundle adjustments.

**Few images (less than about 20)**
- *Min Angle Initial Pair*: 2-3 deg and *Min Angle For Triangulation*: 2 deg if no initial pair is found;
  alternatively set *Initial Pair A/B* manually.
- *Min Nb Cameras To Refine Principal Point*: keep at 3 or higher (the principal point is unstable with few views).
- Keep *Min Input Track Length* and *Min Observations For Triangulation* at 2.
"""

    inputs = [
        desc.File(
            name="input",
            label="SfMData",
            description="Input SfMData file.",
            value="",
        ),
        desc.ListAttribute(
            elementDesc=desc.File(
                name="featuresFolder",
                label="Features Folder",
                description="",
                value="",
            ),
            name="featuresFolders",
            label="Features Folders",
            description="Folder(s) containing the extracted features and descriptors.",
            exposed=True,
        ),
        desc.ListAttribute(
            elementDesc=desc.File(
                name="matchesFolder",
                label="Matches Folder",
                description="",
                value="",
            ),
            name="matchesFolders",
            label="Matches Folders",
            description="Folder(s) in which the computed matches are stored.",
            exposed=True,
        ),
        desc.ChoiceParam(
            name="describerTypes",
            label="Describer Types",
            description="Describer types used to describe an image.",
            values=DESCRIBER_TYPES,
            value=["dspsift"],
            exclusive=False,
            joinChar=",",
            exposed=True,
        ),
        desc.ChoiceParam(
            name="observationConstraint",
            label="Observation Constraint",
            description="Observation constraint mode used in the optimization:\n"
                        " - Basic: Use standard reprojection error in pixel coordinates.\n"
                        " - Scale: Use reprojection error in pixel coordinates but relative to the feature scale\n"
                        "   (residuals divided by the feature scale in BA and outlier removal, Huber threshold 16).",
            value="Scale",
            values=["Basic", "Scale"],
            advanced=True,
        ),
        desc.IntParam(
            name="localizerEstimatorMaxIterations",
            label="Localizer Max Ransac Iterations",
            description="Maximum number of RANSAC hypotheses for camera resectioning (scored on the GPU).",
            value=50000,
            range=(1, 100000, 1),
            advanced=True,
        ),
        desc.FloatParam(
            name="localizerEstimatorError",
            label="Localizer Max Ransac Error",
            description="Maximum error (in pixels) allowed for camera localization (resectioning).\n"
                        "If set to 0, an a-contrario threshold is selected per view (capped at 4 x Max Reprojection Error).",
            value=0.0,
            range=(0.0, 100.0, 0.1),
            advanced=True,
        ),
        desc.BoolParam(
            name="useLocalBA",
            label="Local Bundle Adjustment",
            description="Only optimize the region around newly added cameras during the incremental steps.\n"
                        "Reduces the reconstruction time, especially for large datasets.",
            value=True,
        ),
        desc.IntParam(
            name="nbFirstUnstableCameras",
            label="First Unstable Cameras Nb",
            description="Number of cameras for which the bundle adjustment is performed every single time a camera is added.\n"
                        "Past this number, the bundle adjustment will only be performed once for N added cameras.",
            value=30,
            range=(0, 100, 1),
            advanced=True,
        ),
        desc.IntParam(
            name="maxImagesPerGroup",
            label="Max Images Per Group",
            description="Maximum number of cameras that can be added before the bundle adjustment has to be performed again.",
            value=30,
            range=(0, 100, 1),
            advanced=True,
        ),
        desc.IntParam(
            name="bundleAdjustmentMaxOutliers",
            label="Max Nb Of Outliers After BA",
            description="Threshold for the maximum number of outliers allowed at the end of a bundle adjustment iteration.",
            value=50,
            range=(-1, 1000, 1),
            advanced=True,
        ),
        desc.IntParam(
            name="maxNumberOfMatches",
            label="Maximum Number Of Matches",
            description="Maximum number of matches per image pair (and per feature type).\n"
                        "0 means no limit.",
            value=0,
            range=(0, 50000, 1),
        ),
        desc.IntParam(
            name="minNumberOfMatches",
            label="Minimum Number Of Matches",
            description="Minimum number of matches per image pair (and per feature type).\n"
                        "0 means no limit.",
            value=0,
            range=(0, 50000, 1),
        ),
        desc.IntParam(
            name="minInputTrackLength",
            label="Min Input Track Length",
            description="Minimum track length in input of SfM.",
            value=2,
            range=(2, 10, 1),
        ),
        desc.IntParam(
            name="minNumberOfObservationsForTriangulation",
            label="Min Observations For Triangulation",
            description="Minimum number of observations to triangulate a point.\n"
                        "Setting it to 3 (or more) reduces the noise in the point cloud.",
            value=2,
            range=(2, 10, 1),
            advanced=True,
        ),
        desc.FloatParam(
            name="minAngleForTriangulation",
            label="Min Angle For Triangulation",
            description="Minimum angle for triangulation (degrees).",
            value=3.0,
            range=(0.1, 10.0, 0.1),
            advanced=True,
        ),
        desc.FloatParam(
            name="minAngleForLandmark",
            label="Min Angle For Landmark",
            description="Minimum angle for landmark (degrees).",
            value=2.0,
            range=(0.1, 10.0, 0.1),
            advanced=True,
        ),
        desc.FloatParam(
            name="maxReprojectionError",
            label="Max Reprojection Error",
            description="Maximum reprojection error (pixels).",
            value=4.0,
            range=(0.1, 10.0, 0.1),
            advanced=True,
        ),
        desc.FloatParam(
            name="minAngleInitialPair",
            label="Min Angle Initial Pair",
            description="Minimum angle for the initial pair (degrees).",
            value=5.0,
            range=(0.1, 10.0, 0.1),
            advanced=True,
        ),
        desc.FloatParam(
            name="maxAngleInitialPair",
            label="Max Angle Initial Pair",
            description="Maximum angle for the initial pair (degrees).",
            value=40.0,
            range=(0.1, 60.0, 0.1),
            advanced=True,
        ),
        desc.BoolParam(
            name="useOnlyMatchesFromInputFolder",
            label="Use Only Matches From Input Folder",
            description="Use only matches from the input matchesFolder parameter.\n"
                        "Matches folders previously added to the SfMData file will be ignored.",
            value=False,
            invalidate=False,
            advanced=True,
        ),
        desc.BoolParam(
            name="lockAllIntrinsics",
            label="Lock All Intrinsic Camera Parameters",
            description="Keep all the intrinsic parameters of the cameras (focal length, principal point, distortion)\n"
                        "constant during the reconstruction.",
            value=False,
        ),
        desc.IntParam(
            name="minNbCamerasToRefinePrincipalPoint",
            label="Min Nb Cameras To Refine Principal Point",
            description="Minimum number of cameras to refine the principal point of the cameras.\n"
                        "If minNbCamerasToRefinePrincipalPoint <= 0, the principal point is never refined.",
            value=3,
            range=(0, 20, 1),
            advanced=True,
        ),
        desc.BoolParam(
            name="filterTrackForks",
            label="Filter Track Forks",
            description="Enable/Disable the track forks removal. A track contains a fork when incoherent matches\n"
                        "lead to multiple features in the same image for a single track.\n"
                        "Disabled: forked tracks are kept with one feature per view (Meshroom default).",
            value=False,
        ),
        desc.BoolParam(
            name="trackCompletion",
            label="Track Completion",
            description="Final track completion pass followed by a global bundle adjustment.\n"
                        "Adds observations of already reconstructed landmarks that were not used during the incremental steps.",
            value=True,
            advanced=True,
        ),
        desc.BoolParam(
            name="computeStructureColor",
            label="Compute Structure Color",
            description="Enable/Disable color computation of every 3D point.",
            value=True,
        ),
        desc.BoolParam(
            name="useAutoTransform",
            label="Automatic Alignment",
            description="Enable/Disable automatic alignment of the 3D reconstruction\n"
                        "(scene orientation from the cameras' X axis, ground level from the point cloud).",
            value=True,
        ),
        desc.File(
            name="initialPairA",
            label="Initial Pair A",
            description="View ID or filename of the first image (either with or without the full path).",
            value="",
        ),
        desc.File(
            name="initialPairB",
            label="Initial Pair B",
            description="View ID or filename of the second image (either with or without the full path).",
            value="",
        ),
        desc.IntParam(
            name="randomSeed",
            label="Random Seed",
            description="Seed of the random generator used for the robust estimation (deterministic results).",
            value=5489,
            range=(0, 100000, 1),
            advanced=True,
        ),
        desc.ChoiceParam(
            name="interFileExtension",
            label="Inter File Extension",
            description="Extension of the intermediate file export (cloud_and_poses in the extra info folder).",
            value=".abc",
            values=[".abc", ".ply", ".sfm", ".json"],
            invalidate=False,
            advanced=True,
        ),
        desc.ChoiceParam(
            name="verboseLevel",
            label="Verbose Level",
            description="Verbosity level (fatal, error, warning, info, debug, trace).",
            values=VERBOSE_LEVEL,
            value="info",
        ),
    ]

    outputs = [
        desc.File(
            name="output",
            label="SfMData",
            description="Path to the output SfM point cloud file (in SfMData format).",
            value="{nodeCacheFolder}/sfm.abc",
        ),
        desc.File(
            name="outputViewsAndPoses",
            label="Views And Poses",
            description="Path to the output SfMData file with cameras (views and poses).",
            value="{nodeCacheFolder}/cameras.sfm",
        ),
        desc.File(
            name="extraInfoFolder",
            label="Folder",
            description="Folder for intermediate reconstruction files and additional reconstruction information files\n"
                        "(sfm_report.html, residuals_histogram.svg, sfm_log.html, bundle_adjustment.csv, stats.json, ...).",
            value="{nodeCacheFolder}",
        ),
    ]
