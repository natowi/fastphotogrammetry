// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// AliceVision best/second-best fusion: the SGM input is the second-best
// cost over all target cameras where it exists, otherwise the best one.
// Written in place into the `best` volume.
struct Pc { count: u32, pad0: u32, pad1: u32, pad2: u32 };
var<push_constant> pc: Pc;
@group(0) @binding(0) var<storage, read_write> best: array<f32>;
@group(0) @binding(1) var<storage, read> second: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.y * (nwg.x * 64u) + gid.x;
  if (i >= pc.count) { return; }
  let s = second[i];
  if (s < 255.0) { best[i] = s; }
}
