// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Best-depth retrieval from the aggregated SGM volume (port of
// `sgm::result_from_cost_with_depths_impl`, plus optional robustness tests).
//
// Output depth is the Euclidean distance along the pixel ray (AliceVision
// convention): fronto-parallel plane value / cos(angle to optical axis).
// Invalid pixels are written as depth 0 / similarity 1.

struct Pc {
  width: u32,
  height: u32,
  planes: u32,
  flags: u32,          // bit0: reject minima on the first/last plane, bit1: reject ambiguous minima
  direction_count: f32,
  max_cost: f32,
  fx: f32,
  fy: f32,
  cx: f32,
  cy: f32,
  min_margin: f32,     // minimum (second - best) aggregated cost when bit1 is set
  pad0: f32,
};

var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read> aggregated: array<f32>;
@group(0) @binding(1) var<storage, read> plane_values: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_depth: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_sim: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_stats: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 64u) + gid.x;
  if (i >= pc.width * pc.height) { return; }
  let x = i % pc.width;
  let y = i / pc.width;
  let n = pc.planes;
  let base = i * n;
  var best = 0u;
  var best_v = aggregated[base] / pc.direction_count;
  var second = 3.0e38;
  for (var d = 1u; d < n; d = d + 1u) {
    let c = aggregated[base + d] / pc.direction_count;
    if (c < best_v) { second = best_v; best_v = c; best = d; }
    else { second = min(second, c); }
  }
  let rx = (f32(x) - pc.cx) / pc.fx;
  let ry = (f32(y) - pc.cy) / pc.fy;
  let norm = sqrt(rx * rx + ry * ry + 1.0);
  let dot_axis = 1.0 / norm;
  var depth = plane_values[best] / dot_axis;
  var sim = clamp((best_v / 255.0) * 2.0 - 1.0, -1.0, 1.0);
  var valid = !(n < 2u) && best_v <= pc.max_cost && best_v < 255.0;
  if (valid && (pc.flags & 1u) != 0u && n > 2u && (best == 0u || best == n - 1u)) {
    valid = false;
    atomicAdd(&out_stats[1], 1u);
  }
  if (valid && (pc.flags & 2u) != 0u && (second - best_v) < pc.min_margin) {
    valid = false;
    atomicAdd(&out_stats[2], 1u);
  }
  if (!(depth > 0.0) || depth > 1.0e30) { valid = false; }
  if (!valid) { depth = 0.0; sim = 1.0; } else { atomicAdd(&out_stats[0], 1u); }
  out_depth[i] = depth;
  out_sim[i] = sim;
}
