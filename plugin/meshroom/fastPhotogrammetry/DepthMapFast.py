# Copyright (c) 2026 natowi
# Portions of this file are derived from Meshroom (https://github.com/alicevision/Meshroom),
# Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

__version__ = "1.0"

from meshroom.core import desc
from meshroom.core.utils import VERBOSE_LEVEL


class DepthMapFast(desc.AVCommandLineNode):
    """Multi-view stereo depth map estimation on the GPU (Vulkan), executable: fast_depthMapEstimation."""

    commandLine = "fast_depthMapEstimation {allParams}"
    gpu = desc.Level.INTENSIVE
    size = desc.DynamicNodeSize("input")
    parallelization = desc.Parallelization(blockSize=12)
    commandLineRange = "--rangeStart {rangeStart} --rangeSize {rangeBlockSize}"

    category = "Dense Reconstruction"
    documentation = """
Depth map estimation (plane-sweep SGM + refinement) fully on the GPU (Rust + Vulkan, no CUDA required).

Same inputs and outputs as the *DepthMap* node (`<VIEW_ID>_depthMap.exr`, `<VIEW_ID>_simMap.exr`),
so *DepthMapFilter*, *Meshing* / *MeshingFast* and *Texturing* can be connected unchanged.

Multi-GPU: with *Number Of GPUs* = 0 all Vulkan devices are used (e.g. a dedicated and an integrated GPU),
with one persistent worker process per device and view-level work stealing.

## Tuning

**Faster**
- *Downscale*: 4 instead of 2 (4x fewer pixels; good for previews and large images).
- *SGM > Max Depths*: 512-1024 instead of 1500 (fewer depth planes).
- *SGM > Max Nb Neighbour Cameras Per Tile* and *Refine > Max Nb Neighbour Cameras Per Tile*: 3 instead of 4.
- *Refine > Half Number Of Depths*: 8-10 instead of 15; *Refine > Enable*: off for quick previews.
- *Number Of GPUs*: 0 (all GPUs). *Tiling > Buffer Width/Height*: 2048 on GPUs with enough memory.

**Better quality**
- *Downscale*: 1 for sharp images from good optics (about 4x the work of 2).
- *SGM > Max Depths*: up to 2048 for deep scenes; *SGM > Downscale Factor* / *Step XY*: 1 for fine structures.
- *Max Nb Neighbour Cameras Per Tile* (SGM and Refine): 5-6.
- *Quality Filters > Min Consistent Views*: 2 for cleaner maps (removes weakly supported pixels).
- *Quality Filters > Outlier Min Support*: 6-8 against isolated noise.

**Many images (several hundred and more)**
- *Max Nb Neighbour Cameras*: 6-8 is enough with dense coverage and saves time.
- Larger chunks use the GPUs better; the microtile preflight (only for more than 512 depth planes) runs
  automatically from *Microtile Preflight Min Views* views per chunk.

**Few images (less than about 20) or wide baselines**
- *Max View Angle*: 80-90 deg so that distant neighbours are still used.
- *Quality Filters > Outlier Min Support*: 3-4 and keep *Min Consistent Views* at 0, otherwise too many pixels are removed.
- *Max Nb Neighbour Cameras*: number of images minus one.
"""

    inputs = [
        desc.File(
            name="input",
            label="SfMData",
            description="Input SfMData file.",
            value="",
        ),
        desc.File(
            name="imagesFolder",
            label="Images Folder",
            description="Use images from a specific folder instead of those specified in the SfMData file.\n"
                        "Filename should be the image UID.",
            value="",
        ),
        desc.ChoiceParam(
            name="downscale",
            label="Downscale",
            description="Downscale the input images to compute the depth map.\n"
                        "Full resolution (downscale = 1) gives the best result,\n"
                        "but using a larger downscale will reduce computation time at the expense of quality.",
            value=2,
            values=[1, 2, 4, 8, 16],
        ),
        desc.FloatParam(
            name="minViewAngle",
            label="Min View Angle",
            description="Minimum angle between two views (neighbour camera selection).",
            value=2.0,
            range=(0.0, 10.0, 0.1),
            advanced=True,
        ),
        desc.FloatParam(
            name="maxViewAngle",
            label="Max View Angle",
            description="Maximum angle between two views (neighbour camera selection).",
            value=70.0,
            range=(10.0, 120.0, 1.0),
            advanced=True,
        ),
        desc.IntParam(
            name="maxTCams",
            label="Max Nb Neighbour Cameras",
            description="Maximum number of neighbour cameras per image.",
            value=10,
            range=(1, 20, 1),
        ),
        desc.BoolParam(
            name="useDepthRange",
            label="Custom Depth Range",
            description="Use a fixed depth range instead of the range estimated from the SfM landmarks.",
            value=False,
            group="",  # not exported on the command line
            advanced=True,
        ),
        desc.FloatParam(
            name="minDepth",
            label="Min Depth",
            description="Minimum depth (scene units) of the plane sweep.",
            value=0.1,
            range=(0.0, 1000.0, 0.01),
            advanced=True,
            enabled=lambda node: node.useDepthRange.value,
        ),
        desc.FloatParam(
            name="maxDepth",
            label="Max Depth",
            description="Maximum depth (scene units) of the plane sweep.",
            value=100.0,
            range=(0.0, 10000.0, 0.1),
            advanced=True,
            enabled=lambda node: node.useDepthRange.value,
        ),
        desc.GroupAttribute(
            name="tiling",
            label="Tiling",
            description="Tiles are used to split the computation into fixed buffers to fit the GPU best.",
            group=None,
            groupDesc=[
                desc.IntParam(
                    name="tileBufferWidth",
                    label="Buffer Width",
                    description="Maximum tile buffer width.",
                    value=1024,
                    range=(32, 4096, 32),
                ),
                desc.IntParam(
                    name="tileBufferHeight",
                    label="Buffer Height",
                    description="Maximum tile buffer height.",
                    value=1024,
                    range=(32, 4096, 32),
                ),
                desc.IntParam(
                    name="tilePadding",
                    label="Padding",
                    description="Buffer padding for overlapping tiles.",
                    value=64,
                    range=(0, 500, 1),
                ),
            ],
        ),
        desc.GroupAttribute(
            name="sgm",
            label="SGM",
            description="The Semi-Global Matching (SGM) step computes a similarity volume and extracts the initial "
                        "low-resolution depth map.",
            group=None,
            groupDesc=[
                desc.IntParam(
                    name="sgmScale",
                    label="Downscale Factor",
                    description="Downscale factor applied on source images for the SGM step "
                                "(in addition to the global downscale).",
                    value=2,
                    range=(1, 10, 1),
                ),
                desc.IntParam(
                    name="sgmStepXY",
                    label="Step XY",
                    description="The step is used to compute the similarity volume for one pixel over N "
                                "(in the XY image plane).",
                    value=2,
                    range=(1, 10, 1),
                ),
                desc.IntParam(
                    name="sgmMaxTCamsPerTile",
                    label="Max Nb Neighbour Cameras Per Tile",
                    description="Maximum number of neighbour cameras used per tile.",
                    value=4,
                    range=(1, 20, 1),
                ),
                desc.IntParam(
                    name="sgmWSH",
                    label="WSH",
                    description="Half-size of the patch used to compute the similarity. Patch width is wsh*2+1.",
                    value=4,
                    range=(1, 8, 1),
                    advanced=True,
                ),
                desc.FloatParam(
                    name="sgmMaxSimilarity",
                    label="Max Similarity",
                    description="Maximum similarity threshold (between 0 and 1) used to filter out poorly supported "
                                "depth values.",
                    value=1.0,
                    range=(0.0, 1.0, 0.01),
                    advanced=True,
                ),
                desc.FloatParam(
                    name="sgmGammaC",
                    label="GammaC",
                    description="GammaC threshold used for similarity computation.",
                    value=5.5,
                    range=(0.0, 30.0, 0.5),
                    advanced=True,
                ),
                desc.FloatParam(
                    name="sgmGammaP",
                    label="GammaP",
                    description="GammaP threshold used for similarity computation.",
                    value=8.0,
                    range=(0.0, 30.0, 0.5),
                    advanced=True,
                ),
                desc.FloatParam(
                    name="sgmP1",
                    label="P1",
                    description="P1 parameter for SGM filtering.",
                    value=10.0,
                    range=(0.0, 255.0, 0.5),
                    advanced=True,
                ),
                desc.FloatParam(
                    name="sgmP2Weighting",
                    label="P2 Weighting",
                    description="P2 weighting parameter for SGM filtering.",
                    value=100.0,
                    range=(-255.0, 255.0, 0.5),
                    advanced=True,
                ),
                desc.IntParam(
                    name="sgmMaxDepths",
                    label="Max Depths",
                    description="Maximum number of depth planes in the similarity volume (upper limit: 2048).",
                    value=1500,
                    range=(2, 2048, 1),
                    advanced=True,
                ),
                desc.StringParam(
                    name="sgmFilteringAxes",
                    label="Filtering Axes",
                    description="Define axes for the filtering of the similarity volume (X, Y or YX).",
                    value="YX",
                    advanced=True,
                ),
            ],
        ),
        desc.GroupAttribute(
            name="refine",
            label="Refine",
            description="The refine step computes a similarity volume in higher resolution but with a small depth "
                        "range around the SGM depth map (sub-pixel accuracy).",
            group=None,
            groupDesc=[
                desc.BoolParam(
                    name="refineEnabled",
                    label="Enable",
                    description="Enable depth/similarity map refinement process.",
                    value=True,
                ),
                desc.IntParam(
                    name="refineScale",
                    label="Downscale Factor",
                    description="Downscale factor applied on source images for the Refine step "
                                "(in addition to the global downscale).",
                    value=1,
                    range=(1, 10, 1),
                    enabled=lambda node: node.refine.refineEnabled.value,
                ),
                desc.IntParam(
                    name="refineStepXY",
                    label="Step XY",
                    description="The step is used to compute the refine volume for one pixel over N (in the XY image plane).",
                    value=1,
                    range=(1, 10, 1),
                    enabled=lambda node: node.refine.refineEnabled.value,
                ),
                desc.IntParam(
                    name="refineMaxTCamsPerTile",
                    label="Max Nb Neighbour Cameras Per Tile",
                    description="Maximum number of neighbour cameras used per tile.",
                    value=4,
                    range=(1, 20, 1),
                    enabled=lambda node: node.refine.refineEnabled.value,
                ),
                desc.IntParam(
                    name="refineSubsampling",
                    label="Number Of Subsamples",
                    description="The number of subsamples used to extract the best depth from the refine volume.",
                    value=10,
                    range=(1, 30, 1),
                    advanced=True,
                    enabled=lambda node: node.refine.refineEnabled.value,
                ),
                desc.IntParam(
                    name="refineHalfNbDepths",
                    label="Half Number Of Depths",
                    description="The thickness of the refine area around the initial depth map\n"
                                "(number of depths in front of and behind the initial value, upper limit: 32).",
                    value=15,
                    range=(1, 32, 1),
                    advanced=True,
                    enabled=lambda node: node.refine.refineEnabled.value,
                ),
                desc.IntParam(
                    name="refineWSH",
                    label="WSH",
                    description="Half-size of the patch used to compute the similarity. Patch width is wsh*2+1.",
                    value=3,
                    range=(1, 7, 1),
                    advanced=True,
                    enabled=lambda node: node.refine.refineEnabled.value,
                ),
                desc.FloatParam(
                    name="refineGammaC",
                    label="GammaC",
                    description="GammaC threshold used for similarity computation.",
                    value=15.5,
                    range=(0.0, 30.0, 0.5),
                    advanced=True,
                    enabled=lambda node: node.refine.refineEnabled.value,
                ),
                desc.FloatParam(
                    name="refineGammaP",
                    label="GammaP",
                    description="GammaP threshold used for similarity computation.",
                    value=8.0,
                    range=(0.0, 30.0, 0.5),
                    advanced=True,
                    enabled=lambda node: node.refine.refineEnabled.value,
                ),
            ],
        ),
        desc.GroupAttribute(
            name="qualityFilters",
            label="Quality Filters",
            description="Additional depth map quality filters.",
            group=None,
            groupDesc=[
                desc.BoolParam(
                    name="nativeQualityFilters",
                    label="Enable",
                    description="Enable the quality filters (range boundary rejection, outlier filter, "
                                "consistency checks).",
                    value=True,
                ),
                desc.BoolParam(
                    name="nativeRejectRangeBoundary",
                    label="Reject Range Boundary",
                    description="Reject SGM depths that lie on the first/last depth plane of the sweep range.",
                    value=True,
                    advanced=True,
                    enabled=lambda node: node.qualityFilters.nativeQualityFilters.value,
                ),
                desc.FloatParam(
                    name="nativeSgmMinMargin",
                    label="SGM Min Margin",
                    description="Minimum cost margin between the best and the second best SGM depth (0 = off).",
                    value=0.0,
                    range=(0.0, 1.0, 0.01),
                    advanced=True,
                    enabled=lambda node: node.qualityFilters.nativeQualityFilters.value,
                ),
                desc.IntParam(
                    name="nativeMinConsistentViews",
                    label="Min Consistent Views",
                    description="Minimum number of neighbour views that must confirm a refined depth (0 = off).\n"
                                "Strong filter: on small datasets it can reject a large part of the pixels.",
                    value=0,
                    range=(0, 10, 1),
                    advanced=True,
                    enabled=lambda node: node.qualityFilters.nativeQualityFilters.value,
                ),
                desc.FloatParam(
                    name="nativeConsistencyNcc",
                    label="Consistency NCC",
                    description="NCC threshold used by the multi-view consistency check.",
                    value=0.2,
                    range=(-1.0, 1.0, 0.01),
                    advanced=True,
                    enabled=lambda node: node.qualityFilters.nativeQualityFilters.value,
                ),
                desc.FloatParam(
                    name="nativeInterpTolerance",
                    label="Interpolation Tolerance",
                    description="Relative depth tolerance for the refine interpolation.",
                    value=0.01,
                    range=(0.0, 0.2, 0.001),
                    advanced=True,
                    enabled=lambda node: node.qualityFilters.nativeQualityFilters.value,
                ),
                desc.IntParam(
                    name="nativeOutlierMinSupport",
                    label="Outlier Min Support",
                    description="Minimum number of supporting neighbours (5x5 window) to keep a depth value.",
                    value=5,
                    range=(0, 25, 1),
                    advanced=True,
                    enabled=lambda node: node.qualityFilters.nativeQualityFilters.value,
                ),
                desc.FloatParam(
                    name="nativeOutlierTolerance",
                    label="Outlier Tolerance",
                    description="Relative depth tolerance for a neighbour to count as support.",
                    value=0.01,
                    range=(0.0, 0.2, 0.001),
                    advanced=True,
                    enabled=lambda node: node.qualityFilters.nativeQualityFilters.value,
                ),
            ],
        ),
        desc.GroupAttribute(
            name="gpuScheduler",
            label="GPU Scheduler",
            description="Multi-GPU worker scheduling (used when more than one "
                        "Vulkan device is selected).",
            group=None,
            advanced=True,
            groupDesc=[
                desc.IntParam(
                    name="nativePipelineSlots",
                    label="Workers Per Device",
                    description="Number of persistent worker processes per GPU (1 or 2).",
                    value=1,
                    range=(1, 2, 1),
                    invalidate=False,
                    advanced=True,
                ),
                desc.IntParam(
                    name="nativeMicrotilePreflightMinViews",
                    label="Microtile Preflight Min Views",
                    description="Run the microtile preflight benchmark (only for > 512 depth planes) when at least\n"
                                "this many views are processed in one chunk (0 = always).",
                    value=50,
                    range=(0, 1000, 1),
                    invalidate=False,
                    advanced=True,
                ),
                desc.IntParam(
                    name="nativeMaxViewAttempts",
                    label="Max View Attempts",
                    description="Maximum number of attempts per view before the node fails (device loss / timeout).",
                    value=3,
                    range=(1, 10, 1),
                    invalidate=False,
                    advanced=True,
                ),
                desc.BoolParam(
                    name="nativeSpeculativeRetry",
                    label="Speculative Retry",
                    description="Start a stalled view speculatively on another device.",
                    value=True,
                    invalidate=False,
                    advanced=True,
                ),
                desc.FloatParam(
                    name="nativeStallFactor",
                    label="Stall Factor",
                    description="A view is considered stalled after this factor x its predicted duration.",
                    value=4.0,
                    range=(1.5, 20.0, 0.5),
                    invalidate=False,
                    advanced=True,
                ),
                desc.FloatParam(
                    name="nativeStallMinSeconds",
                    label="Stall Min Seconds",
                    description="Minimum duration (s) before a view can be considered stalled.",
                    value=120.0,
                    range=(10.0, 3600.0, 10.0),
                    invalidate=False,
                    advanced=True,
                ),
                desc.IntParam(
                    name="nativeWorkerExitGraceSeconds",
                    label="Worker Exit Grace Seconds",
                    description="Time (s) given to the worker processes to exit cleanly at the end.",
                    value=20,
                    range=(0, 300, 1),
                    invalidate=False,
                    advanced=True,
                ),
            ],
        ),
        desc.IntParam(
            name="nbGPUs",
            label="Number Of GPUs",
            description="Number of Vulkan GPUs to use (0 means that all the available GPUs will be used).",
            value=0,
            range=(0, 5, 1),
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
            label="Folder",
            description="Output folder for generated depth maps.",
            value="{nodeCacheFolder}",
        ),
        # These attributes only describe the output image sequences (used by the 2D viewer).
        desc.File(
            name="depth",
            label="Depth Maps",
            description="Generated depth maps.",
            semantic="image",
            value="{nodeCacheFolder}/<VIEW_ID>_depthMap.exr",
            group="",  # do not export on the command line
        ),
        desc.File(
            name="sim",
            label="Sim Maps",
            description="Generated sim maps.",
            semantic="image",
            value="{nodeCacheFolder}/<VIEW_ID>_simMap.exr",
            group="",  # do not export on the command line
        ),
    ]
