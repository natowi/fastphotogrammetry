// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Compare two SfMData JSON files (e.g. native cameras.sfm vs AliceVision cameras.sfm):
//! similarity-aligns the camera centers (Umeyama) and reports position / rotation deviation
//! and intrinsic differences.  Usage: sfm-compare reference.sfm candidate.sfm

use serde_json::Value;
use std::collections::HashMap;

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

fn f(v: &Value) -> f64 {
    v.as_str().and_then(|s| s.parse().ok()).or_else(|| v.as_f64()).unwrap_or(f64::NAN)
}

fn load(p: &str) -> (HashMap<String, (M3, V3)>, Vec<Value>, HashMap<String, String>) {
    let j: Value = serde_json::from_str(&std::fs::read_to_string(p).expect("read")).expect("json");
    let mut pose_of: HashMap<String, (M3, V3)> = HashMap::new();
    for p in j["poses"].as_array().cloned().unwrap_or_default() {
        let r: Vec<f64> = p["pose"]["transform"]["rotation"].as_array().unwrap().iter().map(f).collect();
        let c: Vec<f64> = p["pose"]["transform"]["center"].as_array().unwrap().iter().map(f).collect();
        // column-major (Eigen) -> world->camera rotation
        pose_of.insert(p["poseId"].as_str().unwrap().to_string(), ([[r[0], r[3], r[6]], [r[1], r[4], r[7]], [r[2], r[5], r[8]]], [c[0], c[1], c[2]]));
    }
    let mut view_pose = HashMap::new();
    let mut names = HashMap::new();
    for v in j["views"].as_array().cloned().unwrap_or_default() {
        let vid = v["viewId"].as_str().unwrap().to_string();
        let pid = v["poseId"].as_str().unwrap().to_string();
        names.insert(vid.clone(), v["path"].as_str().unwrap_or("").to_string());
        if let Some(p) = pose_of.get(&pid) {
            view_pose.insert(vid, *p);
        }
    }
    (view_pose, j["intrinsics"].as_array().cloned().unwrap_or_default(), names)
}

fn sym_eig3(a: [[f64; 3]; 3]) -> ([f64; 3], M3) {
    let mut m = a;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..60 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if m[p][q].abs() < 1e-300 {
                continue;
            }
            let th = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
            let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
            let t = if th == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (a1, a2) = (m[k][p], m[k][q]);
                m[k][p] = c * a1 - s * a2;
                m[k][q] = s * a1 + c * a2;
            }
            for k in 0..3 {
                let (a1, a2) = (m[p][k], m[q][k]);
                m[p][k] = c * a1 - s * a2;
                m[q][k] = s * a1 + c * a2;
            }
            for k in 0..3 {
                let (a1, a2) = (v[k][p], v[k][q]);
                v[k][p] = c * a1 - s * a2;
                v[k][q] = s * a1 + c * a2;
            }
        }
    }
    ([m[0][0], m[1][1], m[2][2]], v)
}

fn mm(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}
fn tr(a: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[j][i];
        }
    }
    r
}
fn mv(a: &M3, x: V3) -> V3 {
    [0, 1, 2].map(|i| a[i][0] * x[0] + a[i][1] * x[1] + a[i][2] * x[2])
}
fn det(a: &M3) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Umeyama: find s, R, t with b ≈ s R a + t
fn umeyama(a: &[V3], b: &[V3]) -> (f64, M3, V3) {
    let n = a.len() as f64;
    let ma = [0, 1, 2].map(|k| a.iter().map(|x| x[k]).sum::<f64>() / n);
    let mb = [0, 1, 2].map(|k| b.iter().map(|x| x[k]).sum::<f64>() / n);
    let mut cov = [[0.0; 3]; 3];
    let mut va = 0.0;
    for (x, y) in a.iter().zip(b) {
        let da = [x[0] - ma[0], x[1] - ma[1], x[2] - ma[2]];
        let db = [y[0] - mb[0], y[1] - mb[1], y[2] - mb[2]];
        va += da.iter().map(|v| v * v).sum::<f64>();
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += db[i] * da[j] / n;
            }
        }
    }
    va /= n;
    // SVD of cov via eig of cov^T cov
    let (ev, v) = sym_eig3(mm(&tr(&cov), &cov));
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&i, &j| ev[j].partial_cmp(&ev[i]).unwrap());
    let vs: M3 = [0, 1, 2].map(|r| [v[r][idx[0]], v[r][idx[1]], v[r][idx[2]]]);
    let sv: [f64; 3] = idx.map(|i| ev[i].max(0.0).sqrt());
    let mut u = [[0.0; 3]; 3];
    for c in 0..3 {
        let col = mv(&cov, [vs[0][c], vs[1][c], vs[2][c]]);
        let nrm = (col[0] * col[0] + col[1] * col[1] + col[2] * col[2]).sqrt().max(1e-300);
        for r in 0..3 {
            u[r][c] = col[r] / nrm;
        }
    }
    // third left singular vector: from cov*v3 unless (nearly) rank deficient (planar cameras)
    if sv[2] <= 1e-9 * sv[0].max(1e-300) {
        let c3 = [u[1][0] * u[2][1] - u[2][0] * u[1][1], u[2][0] * u[0][1] - u[0][0] * u[2][1], u[0][0] * u[1][1] - u[1][0] * u[0][1]];
        for r in 0..3 {
            u[r][2] = c3[r];
        }
    }
    let mut d = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if det(&mm(&u, &tr(&vs))) < 0.0 {
        d[2][2] = -1.0;
    }
    let r = mm(&mm(&u, &d), &tr(&vs));
    let s = (sv[0] + sv[1] + sv[2] * d[2][2]) / va;
    let rma = mv(&r, ma);
    let t = [mb[0] - s * rma[0], mb[1] - s * rma[1], mb[2] - s * rma[2]];
    (s, r, t)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: sfm-compare reference.sfm candidate.sfm");
        std::process::exit(2);
    }
    let (refp, refk, names) = load(&a[1]);
    let (canp, cank, _) = load(&a[2]);
    let common: Vec<&String> = {
        let mut v: Vec<&String> = refp.keys().filter(|k| canp.contains_key(*k)).collect();
        v.sort();
        v
    };
    println!("reference cameras: {}, candidate cameras: {}, common: {}", refp.len(), canp.len(), common.len());
    for k in refp.keys() {
        if !canp.contains_key(k) {
            println!("  missing in candidate: {} {}", k, names.get(k).cloned().unwrap_or_default());
        }
    }
    if common.len() < 3 {
        return;
    }
    // raw comparison (same world frame expected, e.g. both with useAutoTransform)
    {
        let mut pe = Vec::new();
        let mut re = Vec::new();
        for k in &common {
            let (rc, cc) = canp[*k];
            let (rr, cr) = refp[*k];
            pe.push(((cc[0] - cr[0]).powi(2) + (cc[1] - cr[1]).powi(2) + (cc[2] - cr[2]).powi(2)).sqrt());
            let d = mm(&rc, &tr(&rr));
            re.push(((d[0][0] + d[1][1] + d[2][2] - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees());
        }
        let rms = |v: &Vec<f64>| (v.iter().map(|e| e * e).sum::<f64>() / v.len() as f64).sqrt();
        let mx = |v: &Vec<f64>| v.iter().cloned().fold(0.0, f64::max);
        println!("RAW (no alignment): camera center RMS {:.5} (max {:.5}), rotation RMS {:.4} deg (max {:.4} deg)", rms(&pe), mx(&pe), rms(&re), mx(&re));
    }
    let ca: Vec<V3> = common.iter().map(|k| canp[*k].1).collect();
    let cb: Vec<V3> = common.iter().map(|k| refp[*k].1).collect();
    let (s, r, t) = umeyama(&ca, &cb);
    let mb = [0, 1, 2].map(|k| cb.iter().map(|x| x[k]).sum::<f64>() / cb.len() as f64);
    let mut extent: Vec<f64> = cb.iter().map(|x| ((x[0] - mb[0]).powi(2) + (x[1] - mb[1]).powi(2) + (x[2] - mb[2]).powi(2)).sqrt()).collect();
    extent.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let scene = extent[extent.len() / 2];
    let mut perr = Vec::new();
    let mut rerr = Vec::new();
    for k in &common {
        let (rc, cc) = canp[*k];
        let (rr, cr) = refp[*k];
        let x = mv(&r, cc);
        let p = [s * x[0] + t[0], s * x[1] + t[1], s * x[2] + t[2]];
        perr.push(((p[0] - cr[0]).powi(2) + (p[1] - cr[1]).powi(2) + (p[2] - cr[2]).powi(2)).sqrt());
        // candidate rotation in reference frame: Rc * R^T
        let ra = mm(&rc, &tr(&r));
        let d = mm(&ra, &tr(&rr));
        let tr_ = (d[0][0] + d[1][1] + d[2][2] - 1.0) * 0.5;
        rerr.push(tr_.clamp(-1.0, 1.0).acos().to_degrees());
    }
    let rms = (perr.iter().map(|e| e * e).sum::<f64>() / perr.len() as f64).sqrt();
    let maxp = perr.iter().cloned().fold(0.0, f64::max);
    let rmsr = (rerr.iter().map(|e| e * e).sum::<f64>() / rerr.len() as f64).sqrt();
    let maxr = rerr.iter().cloned().fold(0.0, f64::max);
    println!("similarity scale cand->ref: {:.6}", s);
    println!("camera center RMSE: {:.6} (max {:.6}) = {:.4}% (max {:.4}%) of median camera distance to centroid {:.4}", rms, maxp, 100.0 * rms / scene, 100.0 * maxp / scene, scene);
    println!("camera rotation error: RMS {:.4} deg, max {:.4} deg", rmsr, maxr);
    for (x, y) in refk.iter().zip(cank.iter()) {
        println!(
            "intrinsic {}: focal ref {} cand {} | pp ref {:?} cand {:?} | dist ref {:?} cand {:?}",
            x["intrinsicId"],
            x["focalLength"],
            y["focalLength"],
            x["principalPoint"],
            y["principalPoint"],
            x["distortionParams"],
            y["distortionParams"]
        );
    }
}
