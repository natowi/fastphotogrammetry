// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Free-space / visibility voting on the coarse cell grid.
// One invocation = one sub-sampled depth pixel. The ray is clipped to the grid box and marched:
//   camera .. depth-mu        -> free[cell] += 1, dirs[cell] |= direction bin   (seen through)
//   depth                     -> hit[cell]  += 1                                (surface sample)
//   depth+mu .. +behind_len   -> behind[cell] += 1                              (occupied behind)
struct RV { i0: vec4<f32>, i1: vec4<f32>, i2: vec4<f32>, c: vec4<f32>, info: vec4<u32> };
struct PC { grid: vec4<f32>, dims: vec4<u32>, prm: vec4<f32>, cnt: vec4<u32> };

@group(0) @binding(0) var<storage, read> views: array<RV>;
@group(0) @binding(1) var<storage, read> dm: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> free: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> dirs: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> hit: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> behind: array<atomic<u32>>;
var<push_constant> pc: PC;

fn cell_of(p: vec3<f32>) -> i32 {
    let q = floor(p / pc.grid.w);
    if (q.x < 0.0 || q.y < 0.0 || q.z < 0.0 || q.x >= f32(pc.dims.x) || q.y >= f32(pc.dims.y) || q.z >= f32(pc.dims.z)) { return -1; }
    return i32(u32(q.x) + pc.dims.x * (u32(q.y) + pc.dims.y * u32(q.z)));
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r = pc.cnt.w + (wg.x + wg.y * 65535u) * 64u + li;
    if (r >= pc.cnt.x) { return; }
    // find the view of this ray
    var vi = 0u;
    for (var i = 1u; i < pc.cnt.y; i = i + 1u) {
        if (views[i].info.w <= r) { vi = i; }
    }
    let v = views[vi];
    let step = pc.dims.w;
    let nx = (v.info.x + step - 1u) / step;
    let k = r - v.info.w;
    let px = (k % nx) * step;
    let py = (k / nx) * step;
    if (py >= v.info.y) { return; }
    let s = dm[v.info.z + py * v.info.x + px];
    let d = s.x;
    if (d <= 0.0) { return; }
    let fp = vec3<f32>(f32(px), f32(py), 1.0);
    let dir = normalize(vec3<f32>(dot(v.i0.xyz, fp), dot(v.i1.xyz, fp), dot(v.i2.xyz, fp)));
    let o = v.c.xyz;
    let mu = max(pc.prm.x, pc.prm.y * d / v.c.w);
    let cs = pc.grid.w;
    // clip [0, d + mu + behind] to the grid box
    let ext = vec3<f32>(pc.dims.xyz) * cs;
    let inv = 1.0 / dir;
    let ta = (vec3<f32>(0.0) - o) * inv;
    let tb = (ext - o) * inv;
    let t0 = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), max(min(ta.z, tb.z), 0.0));
    let t1 = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
    // direction bin: 8 azimuth x 4 elevation
    let az = u32(clamp((atan2(dir.y, dir.x) + 3.14159265) / 6.2831853 * 8.0, 0.0, 7.0));
    let el = u32(clamp((asin(clamp(dir.z, -1.0, 1.0)) + 1.5707963) / 3.14159265 * 4.0, 0.0, 3.0));
    let bit = 1u << (az * 4u + el);
    var last = -1;
    let hs = cs * 0.5;
    let t_free = min(d - mu, t1);
    var t = t0;
    var n = 0u;
    loop {
        if (t >= t_free || n > 8192u) { break; }
        let c = cell_of(o + dir * t);
        if (c >= 0 && c != last) {
            atomicAdd(&free[c], 1u);
            atomicOr(&dirs[c], bit);
            last = c;
        }
        t = t + hs;
        n = n + 1u;
    }
    let ch = cell_of(o + dir * d);
    if (ch >= 0) { atomicAdd(&hit[ch], 1u); }
    last = ch;
    t = d + mu;
    let t_end = min(d + mu + pc.prm.z, t1);
    loop {
        if (t >= t_end) { break; }
        let c = cell_of(o + dir * t);
        if (c >= 0 && c != last) {
            atomicAdd(&behind[c], 1u);
            last = c;
        }
        t = t + hs;
    }
}
