// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Minimal solvers and multi-view geometry: P3P (polynomial elimination), Kabsch,
//! 8-point essential matrix, essential decomposition, DLT triangulation.

use crate::linalg::*;

/// Camera pose: X_cam = R * X_world + t
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub r: M3,
    pub t: V3,
}

impl Pose {
    #[inline]
    pub fn apply(&self, x: V3) -> V3 {
        add(mv(&self.r, x), self.t)
    }
    pub fn center(&self) -> V3 {
        scale(mtv(&self.r, self.t), -1.0)
    }
    pub fn from_center(r: M3, c: V3) -> Self {
        Pose { r, t: scale(mv(&r, c), -1.0) }
    }
}

// --- polynomial helpers (coefficients lowest degree first) ---
fn pmul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut r = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            r[i + j] += x * y;
        }
    }
    r
}
fn padd(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len().max(b.len());
    (0..n).map(|i| a.get(i).copied().unwrap_or(0.0) + b.get(i).copied().unwrap_or(0.0)).collect()
}
fn pscale(a: &[f64], s: f64) -> Vec<f64> {
    a.iter().map(|x| x * s).collect()
}
fn peval(a: &[f64], x: f64) -> f64 {
    a.iter().rev().fold(0.0, |acc, c| acc * x + c)
}

/// Kabsch: rotation/translation mapping world points onto camera points (cam = R w + t).
pub fn kabsch(world: &[V3], cam: &[V3]) -> Option<Pose> {
    let n = world.len() as f64;
    let mut cw = [0.0; 3];
    let mut cc = [0.0; 3];
    for i in 0..world.len() {
        cw = add(cw, world[i]);
        cc = add(cc, cam[i]);
    }
    cw = scale(cw, 1.0 / n);
    cc = scale(cc, 1.0 / n);
    let mut h = [[0.0; 3]; 3];
    for i in 0..world.len() {
        let a = sub(world[i], cw);
        let b = sub(cam[i], cc);
        for r in 0..3 {
            for c in 0..3 {
                h[r][c] += a[r] * b[c];
            }
        }
    }
    let (u, _s, v) = svd3(&h);
    let mut r = mm(&v, &transpose(&u));
    if det(&r) < 0.0 {
        let mut v2 = v;
        for row in v2.iter_mut() {
            row[2] = -row[2];
        }
        r = mm(&v2, &transpose(&u));
    }
    if !r.iter().flatten().all(|x| x.is_finite()) {
        return None;
    }
    let t = sub(cc, mv(&r, cw));
    Some(Pose { r, t })
}

/// P3P: unit bearing vectors f[i] observing world points x[i]. Up to 4 poses.
pub fn p3p(f: &[V3; 3], x: &[V3; 3]) -> Vec<Pose> {
    let d12 = norm(sub(x[0], x[1]));
    let d13 = norm(sub(x[0], x[2]));
    let d23 = norm(sub(x[1], x[2]));
    if d12 < 1e-12 || d13 < 1e-12 || d23 < 1e-12 {
        return vec![];
    }
    let c12 = dot(f[0], f[1]);
    let c13 = dot(f[0], f[2]);
    let c23 = dot(f[1], f[2]);
    // lambda2 = u*lambda1, lambda3 = v*lambda1
    // (A) u^2 - 2 c12 u + a0(v) = 0,  a0 = 1 - r (v^2 - 2 c13 v + 1), r = d12^2/d13^2
    // (B) u^2 + b1(v) u + b0(v) = 0,  b1 = -2 c23 v, b0 = v^2 - s (v^2 - 2 c13 v + 1), s = d23^2/d13^2
    let r = d12 * d12 / (d13 * d13);
    let s = d23 * d23 / (d13 * d13);
    let q = [1.0, -2.0 * c13, 1.0]; // v^2 - 2c13 v + 1 (low->high)
    let a1 = [-2.0 * c12];
    let a0 = padd(&[1.0], &pscale(&q, -r));
    let b1 = [0.0, -2.0 * c23];
    let b0 = padd(&[0.0, 0.0, 1.0], &pscale(&q, -s));
    // u = (b0 - a0) / (a1 - b1)
    let num = padd(&b0, &pscale(&a0, -1.0));
    let den = padd(&a1, &pscale(&b1, -1.0));
    // (A)*den^2: num^2 + a1*num*den + a0*den^2 = 0
    let poly = padd(&padd(&pmul(&num, &num), &pmul(&pscale(&num, a1[0]), &den)), &pmul(&a0, &pmul(&den, &den)));
    let hi_first: Vec<f64> = poly.iter().rev().copied().collect();
    let mut out = Vec::new();
    for v in real_roots(&hi_first) {
        if !(v > 0.0) {
            continue;
        }
        let dv = peval(&den, v);
        if dv.abs() < 1e-14 {
            continue;
        }
        let u = peval(&num, v) / dv;
        if !(u > 0.0) {
            continue;
        }
        let k = u * u + 1.0 - 2.0 * u * c12;
        if k <= 0.0 {
            continue;
        }
        let l1 = d12 / k.sqrt();
        let cam = [scale(f[0], l1), scale(f[1], u * l1), scale(f[2], v * l1)];
        // consistency check on the third distance
        let e = (norm(sub(cam[1], cam[2])) - d23).abs() / d23;
        if e > 1e-3 {
            continue;
        }
        if let Some(p) = kabsch(x, &cam) {
            out.push(p);
        }
    }
    out
}

/// Linear (8-point) essential matrix from unit bearing correspondences (b2^T E b1 = 0),
/// projected on the essential manifold. Works for any camera model (incl. > 180° FOV).
pub fn essential_8pt(x1: &[V3], x2: &[V3]) -> Option<M3> {
    if x1.len() < 8 {
        return None;
    }
    let rows: Vec<Vec<f64>> = x1
        .iter()
        .zip(x2)
        .map(|(a, b)| vec![b[0] * a[0], b[0] * a[1], b[0] * a[2], b[1] * a[0], b[1] * a[1], b[1] * a[2], b[2] * a[0], b[2] * a[1], b[2] * a[2]])
        .collect();
    let e = null_vector(&rows, 9);
    let m = [[e[0], e[1], e[2]], [e[3], e[4], e[5]], [e[6], e[7], e[8]]];
    let (u, s, v) = svd3(&m);
    if !(s[0] + s[1] > 0.0) {
        return None;
    }
    let mut us = u;
    for row in us.iter_mut() {
        row[2] = 0.0;
    }
    Some(mm(&us, &transpose(&v)))
}

/// Squared angular distances (radians²) of a bearing correspondence to the epipolar planes.
#[inline]
pub fn epipolar_err2(e: &M3, b1: V3, b2: V3) -> f64 {
    let ex1 = mv(e, b1);
    let etx2 = mtv(e, b2);
    let num = dot(b2, ex1);
    num * num * (1.0 / dot(ex1, ex1).max(1e-300) + 1.0 / dot(etx2, etx2).max(1e-300))
}

/// The four (R, t) candidates of an essential matrix (cam2 = R cam1 + t, |t| = 1).
pub fn decompose_essential(e: &M3) -> Vec<Pose> {
    let (mut u, _s, mut v) = svd3(e);
    if det(&u) < 0.0 {
        for row in u.iter_mut() {
            row[2] = -row[2];
        }
    }
    if det(&v) < 0.0 {
        for row in v.iter_mut() {
            row[2] = -row[2];
        }
    }
    let w = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let r1 = mm(&mm(&u, &w), &transpose(&v));
    let r2 = mm(&mm(&u, &transpose(&w)), &transpose(&v));
    let t = [u[0][2], u[1][2], u[2][2]];
    vec![
        Pose { r: r1, t },
        Pose { r: r1, t: scale(t, -1.0) },
        Pose { r: r2, t },
        Pose { r: r2, t: scale(t, -1.0) },
    ]
}

/// Linear triangulation from unit bearings and poses: b × (R X + t) = 0 for every view.
pub fn triangulate(obs: &[(V3, &Pose)]) -> Option<V3> {
    if obs.len() < 2 {
        return None;
    }
    let mut rows = Vec::with_capacity(obs.len() * 3);
    for (b, p) in obs {
        let pr = |i: usize| [p.r[i][0], p.r[i][1], p.r[i][2], p.t[i]];
        let (r0, r1, r2) = (pr(0), pr(1), pr(2));
        rows.push((0..4).map(|k| b[1] * r2[k] - b[2] * r1[k]).collect::<Vec<f64>>());
        rows.push((0..4).map(|k| b[2] * r0[k] - b[0] * r2[k]).collect::<Vec<f64>>());
        rows.push((0..4).map(|k| b[0] * r1[k] - b[1] * r0[k]).collect::<Vec<f64>>());
    }
    let h = null_vector(&rows, 4);
    if h[3].abs() < 1e-14 {
        return None;
    }
    let x = [h[0] / h[3], h[1] / h[3], h[2] / h[3]];
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

/// Point lies in front of the camera along the observed ray.
#[inline]
pub fn in_front(xc: V3, bearing: V3) -> bool {
    dot(xc, bearing) > 0.0
}

/// Angle (degrees) between the rays from two camera centers to a point.
pub fn ray_angle_deg(c1: V3, c2: V3, x: V3) -> f64 {
    let a = normalize(sub(x, c1));
    let b = normalize(sub(x, c2));
    dot(a, b).clamp(-1.0, 1.0).acos().to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rand_pose(seed: f64) -> Pose {
        let r = exp_so3([0.3 * seed, -0.2, 0.5 * seed.sin()]);
        Pose { r, t: [0.4, -0.3 * seed, 5.0] }
    }
    #[test]
    fn p3p_recovers_pose() {
        for k in 0..20 {
            let gt = rand_pose(k as f64 * 0.37 + 0.1);
            let pts = [[0.5, 0.2, 0.3], [-0.7, 0.4, -0.2], [0.1, -0.6, 0.8]];
            let pts = pts.map(|p| add(p, [0.1 * k as f64, 0.0, 0.0]));
            let f = pts.map(|p| normalize(gt.apply(p)));
            let sols = p3p(&f, &pts);
            assert!(!sols.is_empty(), "no solution k={k}");
            let best = sols
                .iter()
                .map(|s| {
                    let mut e = norm(sub(s.t, gt.t));
                    for i in 0..3 {
                        e += norm(sub(s.r[i], gt.r[i]));
                    }
                    e
                })
                .fold(f64::MAX, f64::min);
            assert!(best < 1e-6, "k={k} err {best}");
        }
    }
    #[test]
    fn essential_and_triangulation() {
        let p1 = Pose { r: I3, t: [0.0; 3] };
        let p2 = Pose { r: exp_so3([0.05, 0.2, -0.03]), t: normalize([1.0, 0.1, 0.05]) };
        let mut x1 = vec![];
        let mut x2 = vec![];
        let mut pts = vec![];
        for i in 0..30 {
            let fi = i as f64;
            let p = [(fi * 0.37).sin() * 2.0, (fi * 0.73).cos() * 1.5, 6.0 + (fi * 1.3).sin()];
            let a = p1.apply(p);
            let b = p2.apply(p);
            x1.push(normalize(a));
            x2.push(normalize(b));
            pts.push(p);
        }
        let e = essential_8pt(&x1, &x2).unwrap();
        let cands = decompose_essential(&e);
        let mut found = false;
        for c in cands {
            let mut ok = 0;
            for i in 0..30 {
                if let Some(x) = triangulate(&[(x1[i], &p1), (x2[i], &c)]) {
                    if in_front(p1.apply(x), x1[i]) && in_front(c.apply(x), x2[i]) {
                        ok += 1;
                    }
                }
            }
            if ok == 30 {
                let dr: f64 = (0..3).map(|i| norm(sub(c.r[i], p2.r[i]))).sum();
                assert!(dr < 1e-6 && norm(sub(c.t, p2.t)) < 1e-6);
                found = true;
            }
        }
        assert!(found);
        let x = triangulate(&[(x1[3], &p1), (x2[3], &p2)]).unwrap();
        assert!(norm(sub(x, pts[3])) < 1e-8);
    }
}
