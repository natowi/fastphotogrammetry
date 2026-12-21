// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Sparse TSDF integration of a batch of depth maps.
// One invocation = one voxel of an allocated 8x8x8 block; it visits every depth map of the batch,
// projects its centre, compares with the measured depth and accumulates a truncated signed distance.
// Positions are relative to the grid origin (f32 precision stays at the voxel scale).
struct View { p0: vec4<f32>, p1: vec4<f32>, p2: vec4<f32>, c: vec4<f32>, info: vec4<u32> };
struct PC { origin: vec4<f32>, params: vec4<f32>, counts: vec4<u32> };

@group(0) @binding(0) var<storage, read> views: array<View>;
@group(0) @binding(1) var<storage, read> blocks: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> dm: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> vox: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> cnt: array<u32>;
@group(0) @binding(5) var<storage, read_write> fre: array<u32>;
var<push_constant> pc: PC;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let g = pc.counts.w + (wg.x + wg.y * 65535u) * 64u + li;
    if (g >= pc.counts.x) { return; }
    let vs = pc.origin.w;
    let mu_min = pc.params.x;
    let n_behind = pc.params.y;
    let free_w = pc.params.z;
    let b = blocks[g >> 9u];
    let l = g & 511u;
    let lv = vec3<i32>(i32(l & 7u), i32((l >> 3u) & 7u), i32(l >> 6u));
    let X = (vec3<f32>(b.xyz * 8 + lv) + vec3<f32>(0.5)) * vs;
    var acc = vox[g];
    var n = cnt[g];
    var nf = fre[g];
    for (var i = 0u; i < pc.counts.y; i = i + 1u) {
        let v = views[i];
        let pz = dot(v.p2.xyz, X) + v.p2.w;
        if (pz <= 0.0) { continue; }
        let u = (dot(v.p0.xyz, X) + v.p0.w) / pz;
        let w = (dot(v.p1.xyz, X) + v.p1.w) / pz;
        let px = i32(floor(u + 0.5));
        let py = i32(floor(w + 0.5));
        if (px < 0 || py < 0 || px >= i32(v.info.x) || py >= i32(v.info.y)) { continue; }
        let s = dm[v.info.z + u32(py) * v.info.x + u32(px)];
        let d = s.x;
        if (d <= 0.0) { continue; }
        var dist = length(X - v.c.xyz);
        if (pc.counts.z == 1u) { dist = pz; }
        let sdf = d - dist;
        let mu = max(mu_min, n_behind * d / v.c.w);
        if (sdf < -mu) { continue; }
        let t = min(1.0, sdf / mu);
        var wt = s.y;
        if (sdf > mu) {
            wt = wt * free_w;
            nf = nf + 1u;
        } else {
            n = n + 1u;
        }
        let W = acc.y + wt;
        acc = vec2<f32>((acc.x * acc.y + t * wt) / W, W);
    }
    vox[g] = acc;
    cnt[g] = n;
    fre[g] = nf;
}
