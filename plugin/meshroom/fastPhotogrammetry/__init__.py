# Copyright (c) 2026 natowi
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Fast Photogrammetry nodes for Meshroom 2025.1.x

Nodes: StructureFromMotionFast, DepthMapFast, MeshingFast (Rust/Vulkan executables in ../../bin).

Meshroom 2025.1 identifies some viewers by hard-coded node type names (e.g. the SfM statistics / reprojection
overlay and the "reconstructed" badges in the image gallery only follow "StructureFromMotion", the depth map
viewer only "DepthMap"). When this plugin is loaded inside the Meshroom GUI, the Fast nodes are added to the
same UI categories so that they behave like their AliceVision counterparts. Outside the GUI (meshroom_batch,
meshroom_compute) nothing is changed.
"""

import logging
import sys

_UI_CATEGORIES = {
    "sfm": ["StructureFromMotionFast"],
    "sfmData": ["StructureFromMotionFast"],
    "featureProvider": ["StructureFromMotionFast"],
    "matchProvider": ["StructureFromMotionFast"],
    "allDepthMap": ["DepthMapFast"],
}


def _registerUiCategories():
    module = sys.modules.get("meshroom.ui.reconstruction")
    if module is None:
        return
    try:
        categories = module.Reconstruction.activeNodeCategories
        for category, nodeTypes in _UI_CATEGORIES.items():
            if category not in categories:
                continue
            for nodeType in nodeTypes:
                if nodeType not in categories[category]:
                    categories[category].append(nodeType)
    except Exception as exc:  # never prevent the nodes from loading
        logging.warning(f"[fastPhotogrammetry] UI categories not registered: {exc}")


_registerUiCategories()
