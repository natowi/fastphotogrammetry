// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Checkerboard PatchMatch propagation. Input and output are separate buffers
// so neighboring invocations never race while reading/writing hypotheses.

struct Params {
  width: u32,
  height: u32,
  phase: u32,
  hypothesis_count: u32,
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
@group(0) @binding(1) var<storage, read> input_hypotheses: array<Hypothesis>;
@group(0) @binding(2) var<storage, read_write> output_hypotheses: array<Hypothesis>;

fn better(a: Hypothesis, b: Hypothesis) -> Hypothesis {
  if (a.valid != 0u && (b.valid == 0u || a.cost < b.cost)) { return a; }
  return b;
}

fn index(x: u32, y: u32, slot: u32) -> u32 {
  return ((y * p.width + x) * p.hypothesis_count) + slot;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.width || id.y >= p.height) { return; }
  // Keep the first integrated pass conservative: every invocation first
  // copies the complete local hypothesis set. Neighbor selection is applied
  // below only for the active checkerboard color.
  for (var local_slot = 0u; local_slot < p.hypothesis_count; local_slot += 1u) {
    output_hypotheses[index(id.x, id.y, local_slot)] = input_hypotheses[index(id.x, id.y, local_slot)];
  }
  if (((id.x + id.y) & 1u) != p.phase) {
    return;
  }

  var best = input_hypotheses[index(id.x, id.y, 0u)];
  for (var slot = 1u; slot < p.hypothesis_count; slot += 1u) {
    best = better(input_hypotheses[index(id.x, id.y, slot)], best);
  }

  // Two neighbors per checkerboard phase keep the pass compact and avoid
  // divergent dynamic neighbor arrays on older Vulkan drivers.
  var nx = i32(id.x) - 1;
  var ny = i32(id.y);
  if (nx >= 0) {
    for (var slot = 0u; slot < p.hypothesis_count; slot += 1u) {
      best = better(input_hypotheses[index(u32(nx), u32(ny), slot)], best);
    }
  }
  nx = i32(id.x);
  ny = i32(id.y) - 1;
  if (ny >= 0) {
    for (var slot = 0u; slot < p.hypothesis_count; slot += 1u) {
      best = better(input_hypotheses[index(u32(nx), u32(ny), slot)], best);
    }
  }
  output_hypotheses[index(id.x, id.y, 0u)] = best;
}
