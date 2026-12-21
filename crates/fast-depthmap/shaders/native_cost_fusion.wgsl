// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

@group(0) @binding(0) var<storage, read> cost0: array<f32>;
@group(0) @binding(1) var<storage, read> cost1: array<f32>;
@group(0) @binding(2) var<storage, read> cost2: array<f32>;
@group(0) @binding(3) var<storage, read> cost3: array<f32>;
@group(0) @binding(4) var<storage, read_write> fused: array<f32>;
@group(0) @binding(5) var<storage, read> params: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    let total = u32(params[0]) * u32(params[1]);
    if (index >= total) { return; }
    let targets = min(u32(params[2]), 4u);
    var first = 255.0;
    var second = 255.0;
    if (targets > 0u) { let value = cost0[index]; if (value < first) { second = first; first = value; } else if (value < second) { second = value; } }
    if (targets > 1u) { let value = cost1[index]; if (value < first) { second = first; first = value; } else if (value < second) { second = value; } }
    if (targets > 2u) { let value = cost2[index]; if (value < first) { second = first; first = value; } else if (value < second) { second = value; } }
    if (targets > 3u) { let value = cost3[index]; if (value < first) { second = first; first = value; } else if (value < second) { second = value; } }
    fused[index] = select(first, second, second < 255.0);
}
