// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// GPU-resident SGM cost volume.
//
// One invocation per (tile pixel, depth plane) and target camera.  Images are
// sampled through the texture units (hardware bilinear filtering, texture
// cache) instead of manual bilinear loads from storage buffers.  The result is
// folded directly into the device-resident best / second-best volumes of the
// tile; nothing is read back to the host.
//
// Matching cost: identical to native_cost_legacy.wgsl (3D patch oriented
// between the reference and target viewing rays, bilateral weights with
// gammaC = 5.5 / gammaP = 8, single-pass weighted NCC, cost = (1 - NCC)/2 * 254,
// 255 = invalid).  Texture texel layout: (L, a, b, luma), all in 0..1.

struct Pc {
  img_w: u32, img_h: u32,
  tile_x0: u32, tile_y0: u32, tile_w: u32, tile_h: u32,
  row_offset: u32, row_count: u32,
  planes: u32, target_index: u32, radius: u32, use_color: u32,
  tgt_w: u32, tgt_h: u32, pad0: u32, pad1: u32,
};
var<push_constant> pc: Pc;

@group(0) @binding(0) var ref_tex: texture_2d<f32>;
@group(0) @binding(1) var tgt_tex: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
@group(0) @binding(3) var<storage, read> cams: array<f32>;      // 16 floats per camera: fx fy cx cy R[9] (world->camera, row-major) C[3]; 0 = reference
@group(0) @binding(4) var<storage, read> planes: array<f32>;
@group(0) @binding(5) var<storage, read_write> best: array<f32>;
@group(0) @binding(6) var<storage, read_write> second: array<f32>;

fn cam(c: u32, i: u32) -> f32 { return cams[c * 16u + i]; }
fn center(c: u32) -> vec3<f32> { return vec3<f32>(cam(c, 13u), cam(c, 14u), cam(c, 15u)); }
fn to_world_dir(c: u32, q: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(cam(c, 4u) * q.x + cam(c, 7u) * q.y + cam(c, 10u) * q.z,
                   cam(c, 5u) * q.x + cam(c, 8u) * q.y + cam(c, 11u) * q.z,
                   cam(c, 6u) * q.x + cam(c, 9u) * q.y + cam(c, 12u) * q.z);
}
fn project(c: u32, w: vec3<f32>) -> vec2<f32> {
  let q = w - center(c);
  let z = cam(c, 10u) * q.x + cam(c, 11u) * q.y + cam(c, 12u) * q.z;
  if (z <= 0.000001) { return vec2<f32>(-1e5, -1e5); }
  let xx = cam(c, 4u) * q.x + cam(c, 5u) * q.y + cam(c, 6u) * q.z;
  let yy = cam(c, 7u) * q.x + cam(c, 8u) * q.y + cam(c, 9u) * q.z;
  return vec2<f32>(cam(c, 0u) * xx / z + cam(c, 2u), cam(c, 1u) * yy / z + cam(c, 3u));
}
fn ref_ray(x: f32, y: f32) -> vec3<f32> {
  return normalize(to_world_dir(0u, vec3<f32>((x - cam(0u, 2u)) / cam(0u, 0u), (y - cam(0u, 3u)) / cam(0u, 1u), 1.0)));
}
fn sample_ref(p: vec2<f32>) -> vec4<f32> {
  return textureSampleLevel(ref_tex, lin, (p + vec2<f32>(0.5, 0.5)) / vec2<f32>(f32(pc.img_w), f32(pc.img_h)), 0.0);
}
fn sample_tgt(p: vec2<f32>) -> vec4<f32> {
  return textureSampleLevel(tgt_tex, lin, (p + vec2<f32>(0.5, 0.5)) / vec2<f32>(f32(pc.tgt_w), f32(pc.tgt_h)), 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let e = gid.y * (nwg.x * 64u) + gid.x;
  let n = pc.planes;
  if (e >= pc.row_count * pc.tile_w * n) { return; }
  let didx = e % n;
  let lp = e / n;
  let ly = lp / pc.tile_w + pc.row_offset;
  let lx = lp % pc.tile_w;
  if (ly >= pc.tile_h) { return; }
  let x = pc.tile_x0 + lx;
  let y = pc.tile_y0 + ly;
  let out = (ly * pc.tile_w + lx) * n + didx;
  let r = i32(pc.radius);
  let margin = max(r - 1, 0);
  if (x < u32(margin) || y < u32(margin) || x + u32(margin) >= pc.img_w || y + u32(margin) >= pc.img_h) { return; }
  let use_color = pc.use_color != 0u;
  let t = pc.target_index + 1u;
  let rc0 = textureLoad(ref_tex, vec2<i32>(i32(x), i32(y)), 0);
  let center_ref = select(rc0.w, rc0.x, use_color);
  let ref_color = rc0.xyz;
  let rcen = center(0u);
  let tcen = center(t);
  let ray = ref_ray(f32(x), f32(y));
  let ray_z = max(dot(ray, vec3<f32>(cam(0u, 10u), cam(0u, 11u), cam(0u, 12u))), 1e-6);
  let z = planes[didx];
  let p = rcen + ray * (z / ray_z);
  let uv = project(t, p);
  if (uv.x < f32(margin) || uv.y < f32(margin) || uv.x + f32(margin) >= f32(pc.tgt_w) || uv.y + f32(margin) >= f32(pc.tgt_h)) { return; }
  let v1 = normalize(rcen - p);
  let v2 = normalize(tcen - p);
  let yraw = cross(v1, v2); let yn = length(yraw); if (yn < 1e-6) { return; }
  let ya = yraw / yn;
  let xraw = cross(ya, normalize(v1 + v2)); let xn = length(xraw); if (xn < 1e-6) { return; }
  let xa = xraw / xn;
  let ray1 = ref_ray(f32(x + 1u), f32(y));
  let pd = length(cross(p - rcen, ray1));
  let tc0 = sample_tgt(uv);
  let center_tgt = select(tc0.w, tc0.x, use_color);
  let tgt_color = tc0.xyz;
  let inv_gc = 1.0 / 5.5; let inv_gp = 1.0 / 8.0;
  var sw = 0.0; var sa = 0.0; var sb = 0.0; var saa = 0.0; var sbb = 0.0; var sab = 0.0;
  for (var dy = -r; dy <= r; dy++) {
    for (var dx = -r; dx <= r; dx++) {
      let sp = p + xa * (pd * f32(dx)) + ya * (pd * f32(dy));
      let rs = sample_ref(project(0u, sp));
      let ts = sample_tgt(project(t, sp));
      var a = 0.0; var b = 0.0; var dc = 0.0; var dt = 0.0;
      if (use_color) { a = rs.x; b = ts.x; dc = length((rs.xyz - ref_color) * 255.0); dt = length((ts.xyz - tgt_color) * 255.0); }
      else { a = rs.w; b = ts.w; }
      let dist = sqrt(f32(dx * dx + dy * dy));
      let w = exp(-(dc + dt) * inv_gc - 2.0 * dist * inv_gp);
      a = a - center_ref; b = b - center_tgt;
      sw += w; sa += w * a; sb += w * b; saa += w * a * a; sbb += w * b * b; sab += w * a * b;
    }
  }
  if (sw <= 1e-6) { return; }
  let vr = saa - sa * sa / sw;
  let vt = sbb - sb * sb / sw;
  if (vr <= 1e-8 || vt <= 1e-8) { return; }
  let ncc = (sab - sa * sb / sw) / sqrt(vr * vt);
  let c = min(254.0, max(0.0, (1.0 - ncc) * 0.5 * 254.0));
  let b0 = best[out];
  if (c < b0) { second[out] = b0; best[out] = c; }
  else if (c < second[out]) { second[out] = c; }
}
