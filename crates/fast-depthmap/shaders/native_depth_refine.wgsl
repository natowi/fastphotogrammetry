// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Vulkan depth refinement (AliceVision "Refine and fuse" + one-shot
// optimisation), evaluated at the refine raster (default: prepared image
// resolution, i.e. refineScale = refineStepXY = 1).
//
// Per refine pixel:
//   1. Upsample the SGM depth: bilinear inside continuous surfaces, nearest
//      across depth discontinuities (no mixing of fore- and background).
//   2. Evaluate 2*H+1 depth candidates around it along the pixel ray (step =
//      pixelSize / refineSubsampling) with a 3D-oriented, bilateral-weighted
//      NCC patch, summed over the refine target cameras.
//   3. Pick the best candidate with a parabolic sub-sample fit.
//   4. Optional multi-view photometric consistency test at the refined depth.
//
// Depth is the Euclidean distance along the normalised pixel ray (the
// AliceVision depth-map convention, identical to the SGM output).
// Invalid pixels: depth 0, similarity 1.

struct Pc {
  row_offset: u32,
  row_count: u32,
  width: u32,
  height: u32,
  sgm_width: u32,
  sgm_height: u32,
  target_count: u32,
  half_depths: u32,
  radius: u32,
  min_consistent: u32,     // 0 disables the consistency test
  subsampling: f32,
  gamma_c: f32,
  gamma_p: f32,
  ncc_threshold: f32,
  interp_tolerance: f32,   // relative depth jump that still counts as continuous
  pad0: f32,
};

var<push_constant> pc: Pc;

// Images are sampled through the texture units (R8_UNORM luma,
// hardware bilinear filtering).  Up to 8 refine target cameras.
@group(0) @binding(0) var ref_tex: texture_2d<f32>;
@group(0) @binding(1) var tgt0: texture_2d<f32>;
@group(0) @binding(2) var tgt1: texture_2d<f32>;
@group(0) @binding(3) var tgt2: texture_2d<f32>;
@group(0) @binding(4) var tgt3: texture_2d<f32>;
@group(0) @binding(5) var tgt4: texture_2d<f32>;
@group(0) @binding(6) var tgt5: texture_2d<f32>;
@group(0) @binding(7) var tgt6: texture_2d<f32>;
@group(0) @binding(8) var tgt7: texture_2d<f32>;
@group(0) @binding(9) var lin: sampler;
@group(0) @binding(10) var<storage, read> target_info: array<u32>;   // unused, width, height per target
@group(0) @binding(11) var<storage, read> cameras: array<f32>;       // 16 floats: fx fy cx cy C[3] R[9] (R = world->camera, row-major); 0 = reference
@group(0) @binding(12) var<storage, read> rough_depth: array<f32>;
@group(0) @binding(13) var<storage, read> rough_similarity: array<f32>;
@group(0) @binding(14) var<storage, read_write> output_depth: array<f32>;
@group(0) @binding(15) var<storage, read_write> output_similarity: array<f32>;
@group(0) @binding(16) var<storage, read_write> stats: array<atomic<u32>>;

const INVALID_NCC: f32 = -2.0;

fn cam(c: u32, i: u32) -> f32 { return cameras[c * 16u + i]; }
fn cam_center(c: u32) -> vec3<f32> { return vec3<f32>(cam(c, 4u), cam(c, 5u), cam(c, 6u)); }
fn world_to_cam(c: u32, w: vec3<f32>) -> vec3<f32> {
  let q = w - cam_center(c);
  return vec3<f32>(
    cam(c, 7u) * q.x + cam(c, 8u) * q.y + cam(c, 9u) * q.z,
    cam(c, 10u) * q.x + cam(c, 11u) * q.y + cam(c, 12u) * q.z,
    cam(c, 13u) * q.x + cam(c, 14u) * q.y + cam(c, 15u) * q.z);
}
fn cam_to_world_dir(c: u32, q: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    cam(c, 7u) * q.x + cam(c, 10u) * q.y + cam(c, 13u) * q.z,
    cam(c, 8u) * q.x + cam(c, 11u) * q.y + cam(c, 14u) * q.z,
    cam(c, 9u) * q.x + cam(c, 12u) * q.y + cam(c, 15u) * q.z);
}
fn project(c: u32, w: vec3<f32>) -> vec3<f32> {
  let q = world_to_cam(c, w);
  if (q.z <= 1e-6) { return vec3<f32>(-1e9, -1e9, 0.0); }
  return vec3<f32>(cam(c, 0u) * q.x / q.z + cam(c, 2u), cam(c, 1u) * q.y / q.z + cam(c, 3u), 1.0);
}
fn pixel_ray(c: u32, x: f32, y: f32) -> vec3<f32> {
  return normalize(cam_to_world_dir(c, vec3<f32>((x - cam(c, 2u)) / cam(c, 0u), (y - cam(c, 3u)) / cam(c, 1u), 1.0)));
}

fn sample_reference(uv: vec2<f32>) -> f32 {
  return textureSampleLevel(ref_tex, lin, (uv + vec2<f32>(0.5, 0.5)) / vec2<f32>(f32(pc.width), f32(pc.height)), 0.0).r * 255.0;
}
fn sample_target(t: u32, uv: vec2<f32>) -> f32 {
  let n = (uv + vec2<f32>(0.5, 0.5)) / vec2<f32>(f32(target_info[t * 3u + 1u]), f32(target_info[t * 3u + 2u]));
  var v = 0.0;
  switch t {
    case 0u: { v = textureSampleLevel(tgt0, lin, n, 0.0).r; }
    case 1u: { v = textureSampleLevel(tgt1, lin, n, 0.0).r; }
    case 2u: { v = textureSampleLevel(tgt2, lin, n, 0.0).r; }
    case 3u: { v = textureSampleLevel(tgt3, lin, n, 0.0).r; }
    case 4u: { v = textureSampleLevel(tgt4, lin, n, 0.0).r; }
    case 5u: { v = textureSampleLevel(tgt5, lin, n, 0.0).r; }
    case 6u: { v = textureSampleLevel(tgt6, lin, n, 0.0).r; }
    default: { v = textureSampleLevel(tgt7, lin, n, 0.0).r; }
  }
  return v * 255.0;
}
fn ref_texel(x: u32, y: u32) -> f32 { return textureLoad(ref_tex, vec2<i32>(i32(x), i32(y)), 0).r * 255.0; }

// Bilateral-weighted NCC of a 3D patch oriented between the reference and
// target viewing directions.  Single pass on centre-shifted values (the
// shift keeps the variance terms well conditioned in f32).
fn ncc(t: u32, point: vec3<f32>, pixel_step: f32) -> f32 {
  let tc = t + 1u;
  let rp = project(0u, point);
  let tp = project(tc, point);
  let r = i32(pc.radius);
  let margin = f32(max(r - 1, 0));
  let tw = f32(target_info[t * 3u + 1u]); let th = f32(target_info[t * 3u + 2u]);
  if (rp.z < 0.5 || tp.z < 0.5) { return INVALID_NCC; }
  if (tp.x < margin || tp.y < margin || tp.x + margin >= tw || tp.y + margin >= th) { return INVALID_NCC; }
  let v1 = normalize(cam_center(0u) - point);
  let v2 = normalize(cam_center(tc) - point);
  let y_raw = cross(v1, v2); let y_len = length(y_raw);
  if (y_len < 1e-6) { return INVALID_NCC; }
  let y_axis = y_raw / y_len;
  let x_raw = cross(y_axis, normalize(v1 + v2)); let x_len = length(x_raw);
  if (x_len < 1e-6) { return INVALID_NCC; }
  let x_axis = x_raw / x_len;
  let ref_c = sample_reference(rp.xy);
  let tgt_c = sample_target(t, tp.xy);
  let inv_gc = 1.0 / max(pc.gamma_c, 1e-6);
  let inv_gp = 1.0 / max(pc.gamma_p, 1e-6);
  var sw = 0.0; var sa = 0.0; var sb = 0.0; var saa = 0.0; var sbb = 0.0; var sab = 0.0;
  for (var yp = -r; yp <= r; yp = yp + 1) {
    for (var xp = -r; xp <= r; xp = xp + 1) {
      let sp = point + x_axis * (pixel_step * f32(xp)) + y_axis * (pixel_step * f32(yp));
      let ru = project(0u, sp); let tu = project(tc, sp);
      if (ru.z < 0.5 || tu.z < 0.5) { continue; }
      let a = sample_reference(ru.xy) - ref_c;
      let b = sample_target(t, tu.xy) - tgt_c;
      let dist = sqrt(f32(xp * xp + yp * yp));
      let w = exp(-(abs(a) + abs(b)) * inv_gc - 2.0 * dist * inv_gp);
      sw += w; sa += w * a; sb += w * b; saa += w * a * a; sbb += w * b * b; sab += w * a * b;
    }
  }
  if (sw <= 1e-6) { return INVALID_NCC; }
  let vr = saa - sa * sa / sw;
  let vt = sbb - sb * sb / sw;
  if (vr <= 1e-4 || vt <= 1e-4) { return INVALID_NCC; }
  return clamp((sab - sa * sb / sw) / sqrt(vr * vt), -1.0, 1.0);
}

fn rough_at(sx: i32, sy: i32) -> f32 {
  let x = u32(clamp(sx, 0, i32(pc.sgm_width) - 1));
  let y = u32(clamp(sy, 0, i32(pc.sgm_height) - 1));
  return rough_depth[y * pc.sgm_width + x];
}

fn sigmoid(zero: f32, end: f32, width_value: f32, midpoint: f32, x: f32) -> f32 {
  return zero + (end - zero) / (1.0 + exp(10.0 * (x - midpoint) / max(width_value, 1e-6)));
}

fn patch_variance(x: i32, y: i32) -> f32 {
  var sum = 0.0; var sum_sq = 0.0; var count = 0.0;
  let c = ref_texel(u32(x), u32(y));
  for (var dy = -2; dy <= 2; dy++) { for (var dx = -2; dx <= 2; dx++) {
    let xx = u32(clamp(x + dx, 0, i32(pc.width) - 1)); let yy = u32(clamp(y + dy, 0, i32(pc.height) - 1));
    let v = ref_texel(xx, yy) - c;
    sum += v; sum_sq += v * v; count += 1.0;
  }}
  let mean = sum / count; return max(sum_sq / count - mean * mean, 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let local = gid.x;
  if (local >= pc.row_count * pc.width) { return; }
  let index = pc.row_offset * pc.width + local;
  if (index >= pc.width * pc.height) { return; }
  let x = index % pc.width;
  let y = index / pc.width;

  // 1. SGM depth upsampling.
  let scale_x = f32(pc.sgm_width) / f32(pc.width);
  let scale_y = f32(pc.sgm_height) / f32(pc.height);
  let nx = i32(min((x * pc.sgm_width) / pc.width, pc.sgm_width - 1u));
  let ny = i32(min((y * pc.sgm_height) / pc.height, pc.sgm_height - 1u));
  let nearest = rough_at(nx, ny);
  let rough_sim = rough_similarity[u32(ny) * pc.sgm_width + u32(nx)];
  if (!(nearest > 0.0) || nearest > 1.0e30) {
    output_depth[index] = 0.0; output_similarity[index] = 1.0; return;
  }
  let fxs = (f32(x) + 0.5) * scale_x - 0.5;
  let fys = (f32(y) + 0.5) * scale_y - 0.5;
  let x0 = i32(floor(fxs)); let y0 = i32(floor(fys));
  let ax = fxs - f32(x0); let ay = fys - f32(y0);
  let d00 = rough_at(x0, y0); let d10 = rough_at(x0 + 1, y0);
  let d01 = rough_at(x0, y0 + 1); let d11 = rough_at(x0 + 1, y0 + 1);
  let dmin = min(min(d00, d10), min(d01, d11));
  let dmax = max(max(d00, d10), max(d01, d11));
  var rough = nearest;
  if (dmin > 0.0 && dmax <= dmin * (1.0 + pc.interp_tolerance)) {
    rough = mix(mix(d00, d10, ax), mix(d01, d11, ax), ay);
  }

  // 2. Candidate sweep along the pixel ray.
  let ray = pixel_ray(0u, f32(x), f32(y));
  let center = cam_center(0u);
  let pixel_size = max(rough / max(cam(0u, 0u), 1.0), 1e-6);
  let step = pixel_size / max(pc.subsampling, 1.0);
  let h = i32(min(pc.half_depths, 32u));
  let n = 2 * h + 1;
  var scores: array<f32, 65>;
  var best_score = -1000.0;
  var best_slot = 0;
  for (var k = -h; k <= h; k++) {
    let slot = k + h;
    let candidate = max(rough + f32(k) * step, 1e-6);
    let point = center + ray * candidate;
    let pstep = candidate / max(cam(0u, 0u), 1.0);
    var score = 0.0; var valid_views = 0u;
    for (var t = 0u; t < pc.target_count; t++) {
      let v = ncc(t, point, pstep);
      if (v > INVALID_NCC) { score += v; valid_views += 1u; }
    }
    if (valid_views == 0u) { score = -1000.0; }
    scores[slot] = score;
    if (score > best_score) { best_score = score; best_slot = slot; }
  }
  if (best_score <= -999.0) {
    // Nothing can be matched: keep the (upsampled) SGM result unchanged.
    output_depth[index] = rough; output_similarity[index] = rough_sim;
    atomicAdd(&stats[1], 1u);
    return;
  }
  var fine = rough + f32(best_slot - h) * step;
  if (best_slot > 0 && best_slot + 1 < n) {
    let left = scores[best_slot - 1]; let right = scores[best_slot + 1];
    if (left > -999.0 && right > -999.0) {
      let den = left - 2.0 * best_score + right;
      if (abs(den) > 1e-6) { fine += clamp((left - right) / (2.0 * den), -0.5, 0.5) * step; }
    }
  }

  // 3. One-shot form of AliceVision's depth/sim optimisation weights.
  let refine_similarity = -best_score;
  var depth_energy = 0.0;
  for (var nb = 0u; nb < 4u; nb++) {
    var qx = nx; var qy = ny;
    if (nb == 0u) { qx -= 1; } else if (nb == 1u) { qx += 1; } else if (nb == 2u) { qy -= 1; } else { qy += 1; }
    if (qx >= 0 && qy >= 0 && qx < i32(pc.sgm_width) && qy < i32(pc.sgm_height)) {
      let nd = rough_depth[u32(qy) * pc.sgm_width + u32(qx)];
      if (nd > 0.0) { depth_energy = max(depth_energy, min(abs(nd - rough) / (pixel_size / max(scale_x, 1e-6)), 180.0)); }
    }
  }
  let weighted_color_variance = sigmoid(5.0, 30.0, 40.0, 20.0, patch_variance(i32(x), i32(y)));
  let fine_sim_weight = sigmoid(0.0, 1.0, 0.7, -0.7, refine_similarity);
  let energy_weight = sigmoid(0.0, 1.0, 30.0, weighted_color_variance, depth_energy);
  let close_weight = 1.0 - sigmoid(0.0, 1.0, 10.0, 17.0, abs(rough - fine) / pixel_size);
  let blend = (1.0 - close_weight) * energy_weight * fine_sim_weight;
  let depth = rough + clamp(blend, 0.0, 1.0) * (fine - rough);
  var sim = clamp((1.0 - close_weight) * (energy_weight * fine_sim_weight * refine_similarity + (1.0 - energy_weight) * (depth_energy / 20.0)), -32.0, 9.0);

  // 4. Multi-view photometric consistency at the final depth.
  if (pc.min_consistent > 0u) {
    let point = center + ray * depth;
    let pstep = depth / max(cam(0u, 0u), 1.0);
    var visible = 0u; var consistent = 0u;
    for (var t = 0u; t < pc.target_count; t++) {
      let v = ncc(t, point, pstep);
      if (v > INVALID_NCC) { visible += 1u; if (v >= pc.ncc_threshold) { consistent += 1u; } }
    }
    let required = min(pc.min_consistent, max(visible, 1u));
    if (consistent < required) {
      output_depth[index] = 0.0; output_similarity[index] = 1.0;
      atomicAdd(&stats[2], 1u);
      return;
    }
  }
  if (!(depth > 0.0) || depth > 1.0e30 || !(sim == sim)) {
    output_depth[index] = 0.0; output_similarity[index] = 1.0; return;
  }
  output_depth[index] = depth;
  output_similarity[index] = sim;
  atomicAdd(&stats[0], 1u);
}
