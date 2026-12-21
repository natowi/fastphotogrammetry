// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Native GPU depth-map estimator: hypothesis initialization/evaluation stage.
// This shader is original project code. It intentionally keeps all hypothesis
// state on the device; later propagation/refinement passes consume the same
// buffers.

struct Params {
  width: u32,
  height: u32,
  target_count: u32,
  hypothesis_count: u32,
  min_inverse_depth: f32,
  max_inverse_depth: f32,
  patch_radius: u32,
  seed_count: u32,
};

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

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> sfm_seeds: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> hypotheses: array<Hypothesis>;

fn hash_u32(v: u32) -> u32 {
  var x = v;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

fn unit_random(pixel: u32, slot: u32) -> f32 {
  return f32(hash_u32(pixel * 0x9e3779b9u + slot * 0x85ebca6bu)) / 4294967296.0;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let pixel = id.x;
  let pixels = p.width * p.height;
  if (pixel >= pixels) { return; }

  let seed = sfm_seeds[pixel];
  for (var slot = 0u; slot < p.hypothesis_count; slot += 1u) {
    let index = pixel * p.hypothesis_count + slot;
    var depth = mix(p.min_inverse_depth, p.max_inverse_depth,
                    unit_random(pixel, slot));
    var valid = 1u;
    if (seed.w > 0.0 && slot == 0u) {
      depth = max(seed.z, 1.0e-6);
    }
    if (!(depth > 0.0) || depth != depth) {
      depth = 0.0;
      valid = 0u;
    }
    hypotheses[index] = Hypothesis(
      depth, 0.0, 0.0, 1.0, 3.402823e+38, 0.0, valid, 0u);
  }
}
