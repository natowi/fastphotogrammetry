// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Synthetic validation data: renders depth maps of an analytic scene (sphere + box) for the views
//! of an SfMData JSON (pinhole, from the SfM poses), with optional relative noise.
//! usage: meshing-synth <cameras.sfm> <outFolder> [noise=0.002] [downscale=2]
use exr::prelude::*;
use serde_json::Value;

fn num(v: &Value) -> f64 { v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())).unwrap_or(0.0) }

pub const SPHERE: ([f64; 3], f64) = ([1.0, -1.55, 2.32], 0.45);
pub const BOX: ([f64; 3], [f64; 3]) = ([0.6, -1.25, 2.0], [1.4, -0.9, 2.7]);

fn hit(o: [f64; 3], d: [f64; 3]) -> Option<f64> {
    let mut best: Option<f64> = None;
    let (c, r) = SPHERE;
    let oc = [o[0] - c[0], o[1] - c[1], o[2] - c[2]];
    let b = oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2];
    let cc = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - r * r;
    let disc = b * b - cc;
    if disc > 0.0 { let t = -b - disc.sqrt(); if t > 0.0 { best = Some(t); } }
    let (lo, hi) = BOX;
    let (mut t0, mut t1) = (0.0f64, f64::MAX);
    for k in 0..3 {
        let inv = 1.0 / d[k];
        let (mut a, mut bb) = ((lo[k] - o[k]) * inv, (hi[k] - o[k]) * inv);
        if a > bb { std::mem::swap(&mut a, &mut bb); }
        t0 = t0.max(a); t1 = t1.min(bb);
    }
    if t0 < t1 && t0 > 0.0 && best.map(|b| t0 < b).unwrap_or(true) { best = Some(t0); }
    best
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let root: Value = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let out = std::path::PathBuf::from(&a[2]);
    std::fs::create_dir_all(&out).unwrap();
    let noise: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.002);
    let ds: f64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let k = &root["intrinsics"][0];
    let (w, h) = (num(&k["width"]), num(&k["height"]));
    let f = num(&k["focalLength"]) * w / num(&k["sensorWidth"]);
    let pp = [w / 2.0 + num(&k["principalPoint"][0]), h / 2.0 + num(&k["principalPoint"][1])];
    let mut seed = 12345u64;
    let mut rnd = move || { // Box-Muller
        let mut u = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 11) as f64 / (1u64 << 53) as f64 };
        let (a, b) = (u().max(1e-12), u());
        (-2.0 * a.ln()).sqrt() * (6.283185307 * b).cos()
    };
    for p in root["poses"].as_array().unwrap() {
        let id = p["poseId"].as_str().unwrap().to_string();
        let r: Vec<f64> = p["pose"]["transform"]["rotation"].as_array().unwrap().iter().map(num).collect();
        let c: Vec<f64> = p["pose"]["transform"]["center"].as_array().unwrap().iter().map(num).collect();
        // column-major world-to-camera R; camera-to-world = R^T: row i of R^T = column i of R
        let rm = [[r[0], r[3], r[6]], [r[1], r[4], r[7]], [r[2], r[5], r[8]]];
        let (dw, dh) = ((w / ds) as usize, (h / ds) as usize);
        let mut depth = vec![-1f32; dw * dh];
        for y in 0..dh { for x in 0..dw {
            let xc = [(x as f64 * ds - pp[0]) / f, (y as f64 * ds - pp[1]) / f, 1.0];
            let mut d = [0.0; 3];
            for i in 0..3 { d[i] = rm[0][i] * xc[0] + rm[1][i] * xc[1] + rm[2][i] * xc[2]; }
            let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            for v in d.iter_mut() { *v /= n; }
            if let Some(t) = hit([c[0], c[1], c[2]], d) { depth[y * dw + x] = (t * (1.0 + noise * rnd())) as f32; }
        }}
        for (name, data) in [("depthMap", depth.clone()), ("simMap", vec![-0.8f32; dw * dh])] {
            let ch = AnyChannel::new("Y", FlatSamples::F32(data));
            let img = Image::from_channels((dw, dh), AnyChannels::sort(smallvec::smallvec![ch]));
            img.write().to_file(out.join(format!("{id}_{name}.exr"))).unwrap();
        }
        eprintln!("view {id} rendered");
    }
}
