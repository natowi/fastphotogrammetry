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


def _isVisibility(node):
    return node.surfaceMode.value == "visibility"


class MeshingFast(desc.AVCommandLineNode):
    """Depth map fusion and surface extraction on the GPU (Vulkan), executable: fast_meshing."""

    commandLine = "fast_meshing {allParams}"

    gpu = desc.Level.INTENSIVE
    cpu = desc.Level.NORMAL
    ram = desc.Level.INTENSIVE

    category = "Dense Reconstruction"
    documentation = """
**Note:** MeshingFast is currently **experimental**. For better results, replace it with the standard
Meshroom *Meshing* node; its inputs and outputs are compatible, so the remaining pipeline stays unchanged.

Meshing by depth map fusion on the GPU (Rust + Vulkan).

The depth maps are fused on the GPU into a TSDF volume and the surface is extracted with Surface Nets.
Same inputs and outputs as the *Meshing* node (mesh.obj + densePointCloud.abc), so *MeshFiltering* and
*Texturing* can be connected unchanged.

Surface modes:
- **visibility** (default): detailed measured surface; plausible closure only where no camera sees through,
  real holes (seen through by several cameras) stay open, floaters are removed per voxel.
- **open**: only the observed surface, no closure.
- **shell**: watertight shell around all observed blocks.

## Tuning

**Faster**
- *Max Triangles*: 1M instead of 2.5M (coarser voxels, less memory).
- *Min Step*: 3-4 reads fewer depth samples.
- *Visibility Closure > Ray Step*: 8 instead of 4; *Smoothing Iterations*: 20.
- *Surface Mode*: open skips the free-space voting and the closure completely.

**Better quality**
- *Max Triangles*: 5-10M for finer voxels (more GPU memory and time).
- *Min Step*: 1 uses every depth sample.
- *TSDF Fusion > Truncation (Voxels)*: 2.0 for sharper edges with clean depth maps;
  3.0 or more with noisy depth maps.
- *TSDF Fusion > Voxel Factor*: 1.0 starts with finer voxels.
- *Visibility Closure > Closure Threshold*: 0.6-0.7 if too much is closed, 0.4 if holes should be closed more.
- *Visibility Closure > Floater Ratio*: 2 if floaters remain.

**Many images (several hundred and more)**
- *Min Step*: 3-4 and *Max Points* higher; the closure grid adapts through *Max Cells*.

**Few images (less than about 20)**
- *Visibility Closure > Min Directions*: 1 (few viewing directions are available).
- *Visibility Closure > Min Free Rays*: 2 so that real holes are still recognised.
- *Min Observations*: 1 if parts are seen by only one depth map.
- *Surface Mode*: open if the closure of unseen areas is not wanted.
"""

    inputs = [
        desc.File(
            name="input",
            label="SfmData",
            description="Input SfMData file.",
            value="",
        ),
        desc.File(
            name="depthMapsFolder",
            label="Depth Maps Folder",
            description="Input depth maps folder.",
            value="",
        ),
        desc.ChoiceParam(
            name="outputMeshFileType",
            label="Mesh Type",
            description="File type for the output mesh (OBJ).",
            value="obj",
            values=["obj"],
            group="",
        ),
        desc.ChoiceParam(
            name="surfaceMode",
            label="Surface Mode",
            description="visibility: detailed surface + plausible closure keeping real holes (default).\n"
                        "open: observed surface only.\n"
                        "shell: watertight shell around all observed blocks.",
            value="visibility",
            values=["visibility", "open", "shell"],
        ),
        desc.IntParam(
            name="maxTriangles",
            label="Max Triangles",
            description="Target number of triangles of the observed surface. The voxel size is adapted to reach it\n"
                        "(closure triangles are not counted, so the final mesh can be larger).",
            value=2500000,
            range=(1000, 50000000, 1000),
        ),
        desc.BoolParam(
            name="useBoundingBox",
            label="Custom Bounding Box",
            description="Edit the meshing bounding box.\n"
                        "If enabled, it takes priority over the 'Estimate Space From SfM' option.\n"
                        "Parameters can be adjusted in advanced settings.",
            value=False,
            group="",
        ),
        desc.GroupAttribute(
            name="boundingBox",
            label="Bounding Box Settings",
            description="Translation, rotation and scale of the bounding box.",
            groupDesc=[
                desc.GroupAttribute(
                    name="bboxTranslation",
                    label="Translation",
                    description="Position in space.",
                    groupDesc=[
                        desc.FloatParam(
                            name="x", label="x", description="X offset.",
                            value=0.0,
                            range=(-20.0, 20.0, 0.01),
                        ),
                        desc.FloatParam(
                            name="y", label="y", description="Y offset.",
                            value=0.0,
                            range=(-20.0, 20.0, 0.01),
                        ),
                        desc.FloatParam(
                            name="z", label="z", description="Z offset.",
                            value=0.0,
                            range=(-20.0, 20.0, 0.01),
                        ),
                    ],
                    joinChar=",",
                ),
                desc.GroupAttribute(
                    name="bboxRotation",
                    label="Euler Rotation",
                    description="Rotation in Euler degrees.",
                    groupDesc=[
                        desc.FloatParam(
                            name="x", label="x", description="Euler X rotation.",
                            value=0.0,
                            range=(-90.0, 90.0, 1.0),
                        ),
                        desc.FloatParam(
                            name="y", label="y", description="Euler Y rotation.",
                            value=0.0,
                            range=(-180.0, 180.0, 1.0),
                        ),
                        desc.FloatParam(
                            name="z", label="z", description="Euler Z rotation.",
                            value=0.0,
                            range=(-180.0, 180.0, 1.0),
                        ),
                    ],
                    joinChar=",",
                ),
                desc.GroupAttribute(
                    name="bboxScale",
                    label="Scale",
                    description="Scale of the bounding box.",
                    groupDesc=[
                        desc.FloatParam(
                            name="x", label="x", description="X scale.",
                            value=1.0,
                            range=(0.0, 20.0, 0.01),
                        ),
                        desc.FloatParam(
                            name="y", label="y", description="Y scale.",
                            value=1.0,
                            range=(0.0, 20.0, 0.01),
                        ),
                        desc.FloatParam(
                            name="z", label="z", description="Z scale.",
                            value=1.0,
                            range=(0.0, 20.0, 0.01),
                        ),
                    ],
                    joinChar=",",
                ),
            ],
            joinChar=",",
            enabled=lambda node: node.useBoundingBox.value,
        ),
        desc.BoolParam(
            name="estimateSpaceFromSfM",
            label="Estimate Space From SfM",
            description="Estimate the 3D space from the SfM landmarks.",
            value=True,
            advanced=True,
        ),
        desc.IntParam(
            name="estimateSpaceMinObservations",
            label="Min Observations For SfM Space Estimation",
            description="Minimum number of observations for the space estimation from the SfM.",
            value=3,
            range=(0, 100, 1),
            advanced=True,
            enabled=lambda node: node.estimateSpaceFromSfM.value,
        ),
        desc.FloatParam(
            name="estimateSpaceMinObservationAngle",
            label="Min Observations Angle For SfM Space Estimation",
            description="Minimum angle between two observations for the space estimation from the SfM.",
            value=10.0,
            range=(0.0, 120.0, 1.0),
            enabled=lambda node: node.estimateSpaceFromSfM.value,
        ),
        desc.FloatParam(
            name="universePercentile",
            label="Universe Percentile",
            description="Percentile of the depth map points used to estimate the space when no SfM landmarks\n"
                        "are available (fallback).",
            value=0.999,
            range=(0.9, 1.0, 0.001),
            advanced=True,
        ),
        desc.IntParam(
            name="maxPoints",
            label="Max Points",
            description="Maximum points of the fused dense point cloud.",
            value=5000000,
            range=(100000, 10000000, 1000),
        ),
        desc.IntParam(
            name="minStep",
            label="Min Step",
            description="Pixel step used to read the depth maps (1 = every pixel).",
            value=2,
            range=(1, 20, 1),
            advanced=True,
        ),
        desc.IntParam(
            name="minVis",
            label="Min Observations",
            description="Filter points based on their number of observations.",
            value=2,
            range=(1, 20, 1),
            advanced=True,
        ),
        desc.FloatParam(
            name="nPixelSizeBehind",
            label="Nb Pixel Size Behind",
            description="Truncation band behind the surface in pixel size units (modes open and shell).",
            value=4.0,
            range=(1.0, 10.0, 0.1),
            advanced=True,
            enabled=lambda node: not _isVisibility(node),
        ),
        desc.GroupAttribute(
            name="tsdfFusion",
            label="TSDF Fusion",
            description="Voxel fusion settings of the visibility mode.",
            group=None,
            groupDesc=[
                desc.FloatParam(
                    name="voxelFactor",
                    label="Voxel Factor",
                    description="Start voxel size = factor x median pixel footprint (then adapted to Max Triangles).",
                    value=1.25,
                    range=(0.25, 10.0, 0.05),
                    advanced=True,
                    enabled=_isVisibility,
                ),
                desc.FloatParam(
                    name="truncVoxels",
                    label="Truncation (Voxels)",
                    description="TSDF truncation band in voxels: max(truncVoxels x voxel, truncPixels x pixel size).\n"
                                "Smaller = sharper edges, larger = more robust against noisy depth maps.",
                    value=2.5,
                    range=(1.0, 10.0, 0.1),
                    advanced=True,
                    enabled=_isVisibility,
                ),
                desc.FloatParam(
                    name="truncPixels",
                    label="Truncation (Pixels)",
                    description="TSDF truncation band in pixel size units.",
                    value=3.0,
                    range=(0.5, 10.0, 0.1),
                    advanced=True,
                    enabled=_isVisibility,
                ),
            ],
        ),
        desc.GroupAttribute(
            name="visibilityClosure",
            label="Visibility Closure",
            description="Free-space voting and closure settings of the visibility mode.",
            group=None,
            groupDesc=[
                desc.FloatParam(
                    name="visThreshold",
                    label="Closure Threshold",
                    description="Threshold on the inside/outside field (higher = less closure, e.g. 0.6-0.7).",
                    value=0.5,
                    range=(0.05, 0.95, 0.01),
                    enabled=_isVisibility,
                ),
                desc.FloatParam(
                    name="visClosureRange",
                    label="Closure Range",
                    description="Maximum distance (in cells) of the closure surface to measured surface.",
                    value=6.0,
                    range=(0.0, 100.0, 0.5),
                    enabled=_isVisibility,
                ),
                desc.IntParam(
                    name="visClosureMinHits",
                    label="Closure Min Hits",
                    description="Cells with at least this many depth hits count as measured (no closure there).",
                    value=1,
                    range=(1, 100, 1),
                    advanced=True,
                    enabled=_isVisibility,
                ),
                desc.FloatParam(
                    name="visCellSize",
                    label="Cell Size",
                    description="Size (scene units) of the coarse voting cells. 0 = automatic\n"
                                "(16 x start voxel, at least so large that Max Cells is respected).",
                    value=0.0,
                    range=(0.0, 10.0, 0.001),
                    advanced=True,
                    enabled=_isVisibility,
                ),
                desc.IntParam(
                    name="visMaxCells",
                    label="Max Cells",
                    description="Upper limit for the number of coarse cells.",
                    value=32000000,
                    range=(100000, 200000000, 100000),
                    advanced=True,
                    enabled=_isVisibility,
                ),
                desc.IntParam(
                    name="visRemoveFloaters",
                    label="Remove Floaters",
                    description="Remove surface voxels that several cameras see through (1 = on, 0 = off).",
                    value=1,
                    range=(0, 1, 1),
                    enabled=_isVisibility,
                ),
                desc.IntParam(
                    name="visFloaterMinViews",
                    label="Floater Min Views",
                    description="Minimum number of views that must see through a voxel to delete it.",
                    value=2,
                    range=(1, 20, 1),
                    advanced=True,
                    enabled=lambda node: _isVisibility(node) and node.visibilityClosure.visRemoveFloaters.value,
                ),
                desc.FloatParam(
                    name="visFloaterRatio",
                    label="Floater Ratio",
                    description="See-through views must exceed this factor x confirming views (smaller = more aggressive).",
                    value=4.0,
                    range=(0.5, 20.0, 0.5),
                    advanced=True,
                    enabled=_isVisibility,
                ),
                desc.IntParam(
                    name="visRayStep",
                    label="Ray Step",
                    description="Pixel spacing of the voting rays (smaller = more accurate, slower).",
                    value=4,
                    range=(1, 32, 1),
                    advanced=True,
                    enabled=_isVisibility,
                ),
                desc.IntParam(
                    name="visMinFreeRays",
                    label="Min Free Rays",
                    description="Minimum number of rays to mark a cell as confirmed free.",
                    value=3,
                    range=(1, 50, 1),
                    advanced=True,
                    enabled=_isVisibility,
                ),
                desc.IntParam(
                    name="visMinDirections",
                    label="Min Directions",
                    description="Minimum number of direction bins (~45 deg) for a confirmed free cell (real hole).",
                    value=2,
                    range=(1, 32, 1),
                    advanced=True,
                    enabled=_isVisibility,
                ),
                desc.IntParam(
                    name="visMinBehindRays",
                    label="Min Behind Rays",
                    description="Minimum number of rays ending in front of a cell to mark it as inside.",
                    value=2,
                    range=(1, 50, 1),
                    advanced=True,
                    enabled=_isVisibility,
                ),
                desc.FloatParam(
                    name="visBehindCells",
                    label="Behind Cells",
                    description="Depth of the inside evidence behind the surface (cells).",
                    value=2.0,
                    range=(0.0, 20.0, 0.5),
                    advanced=True,
                    enabled=_isVisibility,
                ),
                desc.IntParam(
                    name="visIterations",
                    label="Smoothing Iterations",
                    description="Smoothing iterations per multigrid level of the inside/outside field.",
                    value=40,
                    range=(1, 500, 1),
                    advanced=True,
                    enabled=_isVisibility,
                ),
            ],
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
            name="outputMesh",
            label="Mesh",
            description="Output mesh.",
            value="{nodeCacheFolder}/mesh.{outputMeshFileTypeValue}",
        ),
        desc.File(
            name="output",
            label="Dense SfMData",
            description="Output dense point cloud with visibilities (SfMData file format).",
            value="{nodeCacheFolder}/densePointCloud.abc",
        ),
    ]
