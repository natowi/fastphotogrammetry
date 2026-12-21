// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// GPU SGM path aggregation (one scan direction per dispatch).
//
// One workgroup owns one scan line (a row for X paths, a column for Y
// paths) and walks it sequentially.  The 256 invocations of the group share
// the plane dimension, so the previous path vector and its minimum stay in
// workgroup memory.  The recurrence is identical to `sgm::aggregate_guided`
// (cost domain 0..255, 255 = invalid sentinel on the first slice):
//
//   L(p,d) = clamp(C(p,d) + min(L(p-r,d), L(p-r,d±1)+P1, minL(p-r)+P2(p)) - minL(p-r), 0, 255)
//
// The result is accumulated into `aggregated`; the caller clears it before
// the first direction and divides by the direction count in the selection
// kernel.  Directions: 0 = +X (predecessor x-1), 1 = -X, 2 = +Y, 3 = -Y.

struct Pc {
  width: u32,
  height: u32,
  planes: u32,
  direction: u32,
  guidance_channels: u32,
  p1: f32,
  p2: f32,
  guide_stride: u32,   // guidance raster width (full-image guidance)
  guide_x0: u32,       // tile origin inside the guidance raster
  guide_y0: u32,
};

var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read> cost: array<f32>;
@group(0) @binding(1) var<storage, read> guidance: array<f32>;
@group(0) @binding(2) var<storage, read_write> aggregated: array<f32>;

const MAX_PLANES: u32 = 2048u;
const GROUP: u32 = 256u;
const PER_THREAD: u32 = 8u;

var<workgroup> prev_path: array<f32, 2048>;
var<workgroup> reduce_buf: array<f32, 256>;

fn guidance_delta(pix: u32, prev: u32) -> f32 {
  if (pc.guidance_channels == 3u) {
    let dr = (guidance[pix * 3u] - guidance[prev * 3u]) * 255.0;
    let dg = (guidance[pix * 3u + 1u] - guidance[prev * 3u + 1u]) * 255.0;
    let db = (guidance[pix * 3u + 2u] - guidance[prev * 3u + 2u]) * 255.0;
    return clamp(sqrt(dr * dr + dg * dg + db * db), 0.0, 255.0);
  }
  return clamp(abs(guidance[pix] - guidance[prev]) * 255.0, 0.0, 255.0);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let n = min(pc.planes, MAX_PLANES);
  let horizontal = pc.direction < 2u;
  let forward = pc.direction == 0u || pc.direction == 2u;
  let line = wg.x;
  let line_count = select(pc.width, pc.height, horizontal);
  let len = select(pc.height, pc.width, horizontal);
  if (line >= line_count) { return; }

  var min_prev = 255.0;
  for (var s = 0u; s < len; s = s + 1u) {
    let t = select(len - 1u - s, s, forward);
    let x = select(line, t, horizontal);
    let y = select(t, line, horizontal);
    let pix = y * pc.width + x;
    let base = pix * n;
    if (s == 0u) {
      for (var d = tid; d < n; d = d + GROUP) {
        prev_path[d] = 255.0;
        aggregated[base + d] = aggregated[base + d] + 255.0;
      }
      min_prev = 255.0;
      workgroupBarrier();
      continue;
    }
    let pt = select(t + 1u, t - 1u, forward);
    let px = select(line, pt, horizontal);
    let py = select(pt, line, horizontal);
    var dyn_p2 = pc.p2;
    if (pc.guidance_channels > 0u) {
      let gpix = (y + pc.guide_y0) * pc.guide_stride + x + pc.guide_x0;
      let gprev = (py + pc.guide_y0) * pc.guide_stride + px + pc.guide_x0;
      let delta = guidance_delta(gpix, gprev);
      dyn_p2 = 80.0 + (255.0 - 80.0) / (1.0 + exp(10.0 * (delta - pc.p2) / 80.0));
    }
    var vals: array<f32, 8>;
    var local_min = 3.0e38;
    var k = 0u;
    for (var d = tid; d < n; d = d + GROUP) {
      let same = prev_path[d];
      var best = same;
      if (d > 0u) { best = min(best, prev_path[d - 1u] + pc.p1); }
      if (d + 1u < n) { best = min(best, prev_path[d + 1u] + pc.p1); }
      best = min(best, min_prev + dyn_p2);
      let v = clamp(cost[base + d] + best - min_prev, 0.0, 255.0);
      if (k < PER_THREAD) { vals[k] = v; }
      k = k + 1u;
      local_min = min(local_min, v);
      aggregated[base + d] = aggregated[base + d] + v;
    }
    workgroupBarrier();
    k = 0u;
    for (var d = tid; d < n; d = d + GROUP) {
      if (k < PER_THREAD) { prev_path[d] = vals[k]; }
      k = k + 1u;
    }
    reduce_buf[tid] = local_min;
    workgroupBarrier();
    for (var stride = GROUP / 2u; stride > 0u; stride = stride / 2u) {
      if (tid < stride) { reduce_buf[tid] = min(reduce_buf[tid], reduce_buf[tid + stride]); }
      workgroupBarrier();
    }
    min_prev = reduce_buf[0];
    workgroupBarrier();
  }
}
