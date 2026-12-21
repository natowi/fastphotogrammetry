// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Batched relative-pose scoring (essential matrix hypotheses, Sampson error).
// One workgroup evaluates one essential matrix against all matches of its image pair.
// corr[2k] = unit bearing in view 1, corr[2k+1] = unit bearing in view 2 (any camera model)
// error = squared angular distances to both epipolar planes, scaled to pixels
// info = (first match, count, bitcast(focal px), bitcast(threshold^2 px^2))
// out  = (inlier count, truncated squared error sum (MSAC), 0, 0)
struct Hyp { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, info: vec4<u32> };

@group(0) @binding(0) var<storage, read> hyps: array<Hyp>;
@group(0) @binding(1) var<storage, read> corr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> outv: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> hmeta: array<u32>;

var<workgroup> s_in: array<f32, 256>;
var<workgroup> s_cost: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x + wg.y * 65535u;
    let valid = h < hmeta[0];
    let hh = select(0u, h, valid);
    let hyp = hyps[hh];
    let off = hyp.info.x;
    let count = select(0u, hyp.info.y, valid);
    let f = bitcast<f32>(hyp.info.z);
    let thr2 = bitcast<f32>(hyp.info.w);
    let f2 = f * f;
    var inl = 0.0;
    var cost = 0.0;
    var k = li;
    loop {
        if (k >= count) { break; }
        let x1 = corr[2u * (off + k)].xyz;
        let x2 = corr[2u * (off + k) + 1u].xyz;
        let ex1 = vec3<f32>(dot(hyp.r0.xyz, x1), dot(hyp.r1.xyz, x1), dot(hyp.r2.xyz, x1));
        let etx2 = hyp.r0.xyz * x2.x + hyp.r1.xyz * x2.y + hyp.r2.xyz * x2.z;
        let num = dot(x2, ex1);
        let d1 = dot(ex1, ex1);
        let d2 = dot(etx2, etx2);
        var e2 = thr2;
        if (d1 > 1e-20 && d2 > 1e-20) {
            e2 = num * num * (1.0 / d1 + 1.0 / d2) * f2;
        }
        if (e2 < thr2) {
            inl = inl + 1.0;
            cost = cost + e2;
        } else {
            cost = cost + thr2;
        }
        k = k + 256u;
    }
    s_in[li] = inl;
    s_cost[li] = cost;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (li < stride) {
            s_in[li] = s_in[li] + s_in[li + stride];
            s_cost[li] = s_cost[li] + s_cost[li + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (li == 0u && valid) {
        outv[h] = vec4<f32>(s_in[0], s_cost[0], 0.0, 0.0);
    }
}
