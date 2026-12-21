// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! `useAutoTransform`: same coordinate frame as AliceVision incrementalSfM
//! (sfm::computeNewCoordinateSystemAuto + computeNewCoordinateSystemGroundAuto):
//!  1. Y axis from the camera X axes (EXIF orientation aware): the camera X axes span the
//!     horizontal plane, its normal becomes Y (pointing like the image "down" direction),
//!  2. camera centers centered and scaled to unit RMS,
//!  3. with >= 10 GPS-tagged cameras: metric scale from GPS and north alignment (yaw),
//!  4. ground: Y shifted so the lowest landmark below the cameras lies at Y = 0.

use crate::geometry::Pose;
use crate::io::{Landmark, View};
use crate::linalg::*;
use crate::log;

fn meta<'a>(v: &'a View, name: &str) -> Option<&'a str> {
    let m = v.json.get("metadata")?.as_object()?;
    if let Some(x) = m.get(name).and_then(|x| x.as_str()) {
        return Some(x);
    }
    let lname = name.to_ascii_lowercase();
    for (k, val) in m {
        let lk = k.to_ascii_lowercase();
        if lk == lname || lk.ends_with(&format!(":{lname}")) {
            return val.as_str();
        }
    }
    None
}

/// EXIF orientation -> in-plane image rotation (degrees, CCW), AliceVision orientationToRotationDegree.
fn orientation_deg(v: &View) -> f64 {
    let o = meta(v, "Exif:Orientation").or_else(|| meta(v, "Orientation")).and_then(|s| s.trim().parse::<i32>().ok()).unwrap_or(-1);
    match o {
        8 => 90.0,
        6 => 270.0,
        3 => 180.0,
        _ => 0.0,
    }
}

fn parse_gps_coord(deg: &str, r#ref: &str) -> Option<f64> {
    if !matches!(r#ref, "W" | "E" | "N" | "S") {
        return None;
    }
    let mut c = 0.0;
    for (i, part) in deg.split(',').enumerate() {
        let d: f64 = part.trim().parse().ok()?;
        c += d * 60f64.powi(-(i as i32));
    }
    Some(if r#ref == "S" || r#ref == "W" { -c } else { c })
}

/// WGS84 (lat, lon, alt) -> ECEF cartesian, AliceVision WGS84ToCartesian.
pub fn wgs84_to_cartesian(lat: f64, lon: f64, alt: f64) -> V3 {
    let equ = 6378137.0;
    let fl = 1.0 / 298.257222101;
    let e2 = fl * (2.0 - fl);
    let (lat, lon) = (lat.to_radians(), lon.to_radians());
    let n = equ / (1.0 - e2 * lat.sin() * lat.sin()).sqrt();
    [(n + alt) * lat.cos() * lon.cos(), (n + alt) * lat.cos() * lon.sin(), (n * (1.0 - e2) + alt) * lat.sin()]
}

fn gps_position(v: &View) -> Option<V3> {
    let lat = parse_gps_coord(meta(v, "GPS:Latitude")?, meta(v, "GPS:LatitudeRef")?.trim())?;
    let lon = parse_gps_coord(meta(v, "GPS:Longitude")?, meta(v, "GPS:LongitudeRef")?.trim())?;
    let alt_ref = meta(v, "GPS:AltitudeRef")?.trim();
    if !matches!(alt_ref, "0" | "1") {
        return None;
    }
    let alt: f64 = meta(v, "GPS:Altitude")?.trim().parse().ok()?;
    let alt = if alt_ref == "1" { -alt } else { alt };
    Some(wgs84_to_cartesian(lat, lon, alt))
}

/// Rotation taking direction a onto direction b (Eigen Quaternion::setFromTwoVectors).
fn rot_from_two(a: V3, b: V3) -> M3 {
    let a = normalize(a);
    let b = normalize(b);
    let c = dot(a, b);
    let ax = cross(a, b);
    let s = norm(ax);
    if s < 1e-12 {
        if c > 0.0 {
            return I3;
        }
        // 180°: any axis orthogonal to a
        let mut o = cross(a, [1.0, 0.0, 0.0]);
        if norm(o) < 1e-6 {
            o = cross(a, [0.0, 1.0, 0.0]);
        }
        return exp_so3(scale(normalize(o), std::f64::consts::PI));
    }
    exp_so3(scale(ax, s.atan2(c) / s))
}

/// Least-squares similarity b ≈ s R a + t (Umeyama).
pub fn umeyama(a: &[V3], b: &[V3]) -> Option<(f64, M3, V3)> {
    let n = a.len() as f64;
    if a.len() < 3 {
        return None;
    }
    let ma = scale(a.iter().fold([0.0; 3], |acc, x| add(acc, *x)), 1.0 / n);
    let mb = scale(b.iter().fold([0.0; 3], |acc, x| add(acc, *x)), 1.0 / n);
    let mut cov = [[0.0; 3]; 3];
    let mut va = 0.0;
    for (x, y) in a.iter().zip(b) {
        let da = sub(*x, ma);
        let db = sub(*y, mb);
        va += dot(da, da) / n;
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += db[i] * da[j] / n;
            }
        }
    }
    if va <= 0.0 {
        return None;
    }
    let (u, sv, v) = svd3(&cov);
    let mut d = [1.0, 1.0, 1.0];
    if det(&u) * det(&v) < 0.0 {
        d[2] = -1.0;
    }
    let mut ud = u;
    for row in ud.iter_mut() {
        for c in 0..3 {
            row[c] *= d[c];
        }
    }
    let r = mm(&ud, &transpose(&v));
    let s = (sv[0] * d[0] + sv[1] * d[1] + sv[2] * d[2]) / va;
    let t = sub(mb, scale(mv(&r, ma), s));
    Some((s, r, t))
}

/// Robust similarity (least median of squares over 3-point samples, then least squares on
/// the inliers) – replaces AliceVision's ACRansac_FindRTS + Refine_RTS.
fn robust_similarity(a: &[V3], b: &[V3]) -> Option<(f64, M3, V3)> {
    let n = a.len();
    if n < 4 {
        return None;
    }
    let resid = |m: &(f64, M3, V3), i: usize| -> f64 {
        let p = add(scale(mv(&m.1, a[i]), m.0), m.2);
        let d = sub(p, b[i]);
        dot(d, d)
    };
    let mut best: Option<((f64, M3, V3), f64)> = None;
    let mut rng: u64 = 0x2545F4914F6CDD1D;
    let samples = 2000.min(n * (n - 1) * (n - 2) / 6);
    for _ in 0..samples {
        let mut idx = [0usize; 3];
        let mut k = 0;
        while k < 3 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let i = (rng % n as u64) as usize;
            if !idx[..k].contains(&i) {
                idx[k] = i;
                k += 1;
            }
        }
        let sa: Vec<V3> = idx.iter().map(|&i| a[i]).collect();
        let sb: Vec<V3> = idx.iter().map(|&i| b[i]).collect();
        let Some(m) = umeyama(&sa, &sb) else { continue };
        let mut r: Vec<f64> = (0..n).map(|i| resid(&m, i)).collect();
        let mid = n / 2;
        let med = *r.select_nth_unstable_by(mid, |x, y| x.partial_cmp(y).unwrap()).1;
        if best.as_ref().map(|bm| med < bm.1).unwrap_or(true) {
            best = Some((m, med));
        }
    }
    let (m, med) = best?;
    let sigma = 1.4826 * (1.0 + 5.0 / (n as f64 - 3.0).max(1.0)) * med.sqrt();
    let thr2 = (2.5 * sigma).powi(2).max(1e-12);
    let inl: Vec<usize> = (0..n).filter(|&i| resid(&m, i) <= thr2).collect();
    if inl.len() < 3 {
        return Some(m);
    }
    let ia: Vec<V3> = inl.iter().map(|&i| a[i]).collect();
    let ib: Vec<V3> = inl.iter().map(|&i| b[i]).collect();
    umeyama(&ia, &ib).or(Some(m))
}

fn apply(poses: &mut [(usize, Pose)], lms: &mut [Landmark], s: f64, r: &M3, t: V3) {
    for (_, p) in poses.iter_mut() {
        let c = add(scale(mv(r, p.center()), s), t);
        let rot = mm(&p.r, &transpose(r));
        *p = Pose::from_center(rot, c);
    }
    for l in lms.iter_mut() {
        l.x = add(scale(mv(r, l.x), s), t);
    }
}

pub fn auto_transform(views: &[View], poses: &mut [(usize, Pose)], lms: &mut [Landmark]) {
    if poses.is_empty() {
        return;
    }
    // ---- 1. X axis alignment (computeNewCoordinateSystemFromCamerasXAxis)
    let n = poses.len() as f64;
    let mut mean_rx = [0.0; 3];
    let mut mean_ry = [0.0; 3];
    let mut mean_c = [0.0; 3];
    let mut rxs = Vec::new();
    for (v, p) in poses.iter() {
        let ri = exp_so3([0.0, 0.0, orientation_deg(&views[*v]).to_radians()]);
        let ox = mv(&ri, [1.0, 0.0, 0.0]);
        let oy = mv(&ri, [0.0, 1.0, 0.0]);
        let rx = mtv(&p.r, ox);
        let ry = mtv(&p.r, oy);
        mean_rx = add(mean_rx, rx);
        mean_ry = add(mean_ry, ry);
        mean_c = add(mean_c, p.center());
        rxs.push(rx);
    }
    mean_rx = scale(mean_rx, 1.0 / n);
    mean_ry = scale(mean_ry, 1.0 / n);
    mean_c = scale(mean_c, 1.0 / n);
    let mut c = vec![0.0; 9];
    for rx in &rxs {
        let d = sub(*rx, mean_rx);
        for i in 0..3 {
            for j in 0..3 {
                c[i * 3 + j] += d[i] * d[j];
            }
        }
    }
    if rxs.len() > 1 {
        c.iter_mut().for_each(|x| *x /= (rxs.len() - 1) as f64);
    }
    let (ev, evec) = sym_eigen(&c, 3); // ascending
    let unicity = (ev[2] / ev[0]) / (ev[2] / ev[1]);
    let largest = ev[2].abs();
    let mut nullest = [evec[0], evec[3], evec[6]];
    if !(unicity.abs() >= 10.0) || largest < 1e-2 {
        nullest = mean_ry;
    }
    let y = [0.0, 1.0, 0.0];
    let mut r = rot_from_two(nullest, y);
    if dot(normalize(mv(&r, mean_ry)), y) < 0.0 {
        nullest = scale(nullest, -1.0);
        r = rot_from_two(nullest, y);
    }
    log::info(&format!("X axis rotation: [{:.6} {:.6} {:.6}; {:.6} {:.6} {:.6}; {:.6} {:.6} {:.6}]", r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]));

    // ---- 2. center + unit RMS
    let mut tr = 0.0;
    for (_, p) in poses.iter() {
        let d = sub(p.center(), mean_c);
        tr += dot(d, d);
    }
    let rms = (tr / n).sqrt();
    let mut s = if rms < 1e-12 { 1.0 } else { 1.0 / rms };
    log::info(&format!("Initial point cloud center: {:.6} {:.6} {:.6}", mean_c[0], mean_c[1], mean_c[2]));
    log::info(&format!("Initial point cloud scale: {:.6}", rms));

    // ---- 3. GPS
    let pairs: Vec<(V3, V3)> = poses.iter().filter_map(|(v, p)| gps_position(&views[*v]).map(|g| (p.center(), g))).collect();
    if pairs.is_empty() {
        log::info("No GPS information available to use it.");
    } else if pairs.len() < 10 {
        log::info(&format!("Not enough GPS information available to use it (GPS image pairs: {}, minimal GPS measures count: 10).", pairs.len()));
    } else {
        let m = pairs.len() as f64;
        let mc = scale(pairs.iter().fold([0.0; 3], |a, p| add(a, p.0)), 1.0 / m);
        let mg = scale(pairs.iter().fold([0.0; 3], |a, p| add(a, p.1)), 1.0 / m);
        let cam_tr: f64 = pairs.iter().map(|p| dot(sub(p.0, mc), sub(p.0, mc))).sum();
        let gps_tr: f64 = pairs.iter().map(|p| dot(sub(p.1, mg), sub(p.1, mg))).sum();
        if gps_tr < 8.0 {
            log::info(&format!("Scene is too small to use GPS information (dataset variance: {gps_tr}, min variance: 8)."));
        } else {
            log::info(&format!("GPS point cloud scale: {gps_tr}"));
            log::info(&format!("Linked cameras centers scale: {cam_tr}"));
            s = gps_tr.sqrt() / cam_tr.sqrt();
            let a: Vec<V3> = pairs.iter().map(|p| p.0).collect();
            let b: Vec<V3> = pairs.iter().map(|p| p.1).collect();
            if let Some((gs, gr, gt)) = robust_similarity(&a, &b) {
                let north = wgs84_to_cartesian(90.0, 0.0, 0.0);
                let cam_np = scale(mtv(&gr, sub(north, gt)), 1.0 / gs);
                let mut al = mv(&r, cam_np);
                al[1] = 0.0;
                let al = normalize(al);
                let angle = al[0].atan2(al[2]);
                let nullify_x = exp_so3([0.0, -angle, 0.0]);
                r = mm(&nullify_x, &r);
                log::info(&format!("North alignment: yaw {:.3} deg (GPS scale {:.4})", angle.to_degrees(), gs));
            }
        }
    }
    let t = scale(mv(&r, mean_c), -s);
    apply(poses, lms, s, &r, t);

    // ---- 4. ground (computeNewCoordinateSystemGroundAuto); +Y points to the ground
    let centers: std::collections::HashMap<usize, V3> = poses.iter().map(|(v, p)| (*v, p.center())).collect();
    let mut ys: Vec<f64> = lms
        .iter()
        .filter(|l| l.obs.len() >= 3)
        .filter(|l| l.obs.iter().any(|o| centers.get(&o.0).map(|c| l.x[1] > c[1]).unwrap_or(false)))
        .map(|l| l.x[1])
        .collect();
    if ys.is_empty() {
        log::warn("Ground detection failed as there is no valid point");
        return;
    }
    let idx = (ys.len() as f64 * 1e-4) as usize;
    let yg = *ys.select_nth_unstable_by(idx, |a, b| b.partial_cmp(a).unwrap()).1;
    apply(poses, lms, 1.0, &I3, [0.0, -yg, 0.0]);
    log::info(&format!("Auto transform: scale {:.6}, ground at Y = {:.6}", s, yg));
}
