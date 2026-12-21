// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// GPU photometric hypothesis evaluation for one calibrated target view.
// Parameters use the same world-to-camera convention as AliceVision's
// PinholeCamera. The shader writes only hypothesis costs; selection and
// propagation remain separate passes.

struct Hypothesis {
  depth: f32,
  nx: f32,
  ny: f32,
  nz: f32,
  cost: f32,
  confidence: f32,
  valid: u32,
  _padding: u32,
};

@group(0) @binding(0) var<storage, read> p: array<f32>;
@group(0) @binding(1) var<storage, read> reference_image: array<f32>;
@group(0) @binding(2) var<storage, read> target_image: array<f32>;
@group(0) @binding(3) var<storage, read_write> hypotheses: array<Hypothesis>;

fn ref_to_world(q: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    p[14] * q.x + p[17] * q.y + p[20] * q.z + p[23],
    p[15] * q.x + p[18] * q.y + p[21] * q.z + p[24],
    p[16] * q.x + p[19] * q.y + p[22] * q.z + p[25]);
}

fn world_to_target(world: vec3<f32>) -> vec2<f32> {
  let q = world - vec3<f32>(p[35], p[36], p[37]);
  let z = p[32] * q.x + p[33] * q.y + p[34] * q.z;
  if (z <= 1.0e-6) { return vec2<f32>(-1.0e9, -1.0e9); }
  let x = p[26] * q.x + p[27] * q.y + p[28] * q.z;
  let y = p[29] * q.x + p[30] * q.y + p[31] * q.z;
  return vec2<f32>(p[10] * x / z + p[12], p[11] * y / z + p[13]);
}

fn sample_target(uv: vec2<f32>, width: u32, height: u32) -> f32 {
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x > f32(width - 1u) || uv.y > f32(height - 1u)) { return -1.0; }
  let x0 = u32(floor(uv.x));
  let y0 = u32(floor(uv.y));
  let x1 = min(x0 + 1u, width - 1u);
  let y1 = min(y0 + 1u, height - 1u);
  let fx = uv.x - f32(x0);
  let fy = uv.y - f32(y0);
  let a = mix(target_image[y0 * width + x0], target_image[y0 * width + x1], fx);
  let b = mix(target_image[y1 * width + x0], target_image[y1 * width + x1], fx);
  return mix(a, b, fy);
}

fn sample_reference(uv: vec2<f32>, width: u32, height: u32) -> f32 {
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x > f32(width - 1u) || uv.y > f32(height - 1u)) { return -1.0; }
  let x0 = u32(floor(uv.x));
  let y0 = u32(floor(uv.y));
  let x1 = min(x0 + 1u, width - 1u);
  let y1 = min(y0 + 1u, height - 1u);
  let fx = uv.x - f32(x0);
  let fy = uv.y - f32(y0);
  let a = mix(reference_image[y0 * width + x0], reference_image[y0 * width + x1], fx);
  let b = mix(reference_image[y1 * width + x0], reference_image[y1 * width + x1], fx);
  return mix(a, b, fy);
}

fn robust(value: f32) -> f32 {
  let x = abs(value);
  return sqrt(x * x + 0.0025);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let pixel = id.x;
  let width = u32(p[0]);
  let height = u32(p[1]);
  let planes = u32(p[2]);
  let radius = i32(p[3]);
  if (pixel >= width * height) { return; }
  let x = pixel % width;
  let y = pixel / width;
  let center = reference_image[pixel];
  let ref_center = vec3<f32>(p[23], p[24], p[25]);
  for (var slot = 0u; slot < planes; slot += 1u) {
    let index = pixel * planes + slot;
    var h = hypotheses[index];
    if (h.valid == 0u || !(h.depth > 0.0)) { h.cost = 3.402823e+38; hypotheses[index] = h; continue; }
    var total = 0.0;
    var samples = 0.0;
    for (var dy = -radius; dy <= radius; dy += 1) {
      for (var dx = -radius; dx <= radius; dx += 1) {
        let sample_x = clamp(i32(x) + dx, 0, i32(width) - 1);
        let sample_y = clamp(i32(y) + dy, 0, i32(height) - 1);
        let q = vec3<f32>((f32(sample_x) - p[8]) / p[4],
                          (f32(sample_y) - p[9]) / p[5], 1.0);
        // AliceVision's depth is the distance along the normalized camera
        // ray, not the camera-space Z coordinate.
        let world = ref_to_world(normalize(q) * h.depth);
        let value = sample_target(world_to_target(world), u32(p[6]), u32(p[7]));
        if (value >= 0.0) {
          let ref_value = sample_reference(vec2<f32>(f32(sample_x), f32(sample_y)), width, height);
          total += robust(ref_value - value);
          samples += 1.0;
        }
      }
    }
    h.cost = select(3.402823e+38, total / samples, samples > 0.0);
    h.confidence = select(0.0, 1.0 / (1.0 + h.cost), samples > 0.0);
    hypotheses[index] = h;
  }
}
