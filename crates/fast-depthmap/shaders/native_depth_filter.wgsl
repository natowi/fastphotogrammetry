// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Local geometric support filter (GPU speckle/outlier removal).
//
// A valid depth sample is kept when at least `min_support` samples of its
// (2r+1)^2 neighbourhood lie on the same surface, i.e. differ by at most
// `relative_tolerance * depth * chebyshev_distance`.  Isolated spikes and
// small floating islands -- the main source of "pock-marked" meshes -- have
// no such support and are invalidated.  Continuous (also slanted) surfaces
// and both sides of a depth edge keep their support.

struct Pc {
  width: u32,
  height: u32,
  radius: u32,
  min_support: u32,
  relative_tolerance: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read> in_depth: array<f32>;
@group(0) @binding(1) var<storage, read> in_sim: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_depth: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_sim: array<f32>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 64u) + gid.x;
  if (i >= pc.width * pc.height) { return; }
  let d = in_depth[i];
  if (!(d > 0.0) || d > 1.0e30) { out_depth[i] = 0.0; out_sim[i] = 1.0; return; }
  let x = i32(i % pc.width);
  let y = i32(i / pc.width);
  let r = i32(pc.radius);
  var support = 0u;
  var available = 0u;
  for (var dy = -r; dy <= r; dy++) {
    for (var dx = -r; dx <= r; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let qx = x + dx; let qy = y + dy;
      if (qx < 0 || qy < 0 || qx >= i32(pc.width) || qy >= i32(pc.height)) { continue; }
      available += 1u;
      let q = in_depth[u32(qy) * pc.width + u32(qx)];
      let cheb = f32(max(abs(dx), abs(dy)));
      if (q > 0.0 && abs(q - d) <= pc.relative_tolerance * d * cheb) { support += 1u; }
    }
  }
  let required = min(pc.min_support, available / 3u);
  if (support < required) {
    out_depth[i] = 0.0; out_sim[i] = 1.0;
    atomicAdd(&stats[1], 1u);
    return;
  }
  out_depth[i] = d;
  out_sim[i] = in_sim[i];
  atomicAdd(&stats[0], 1u);
}
