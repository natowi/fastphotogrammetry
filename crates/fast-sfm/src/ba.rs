// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Bundle adjustment: Levenberg–Marquardt with Schur complement (points eliminated),
//! exact derivatives via forward-mode jets, Huber loss, parallel over landmarks (rayon).
//! The reduced camera system is dense (poses + intrinsics) and solved by Cholesky.

use crate::camera::{Intrinsic, Jet, Real};
use crate::geometry::Pose;
use crate::linalg::*;
use rayon::prelude::*;

const NJ: usize = 17; // 6 pose + 3 point + up to 8 intrinsic parameters

pub struct BaOptions {
    pub huber_px: f64,
    pub max_iterations: usize,
    pub function_tolerance: f64,
}

impl Default for BaOptions {
    fn default() -> Self {
        BaOptions { huber_px: 4.0, max_iterations: 50, function_tolerance: 1e-6 }
    }
}

#[derive(Debug, Default, Clone)]
pub struct BaStats {
    pub iterations: usize,
    pub successful: usize,
    pub initial_rmse: f64,
    pub final_rmse: f64,
    /// ceres-style cost 0.5*sum(rho(weighted residual^2)) before / after
    pub initial_cost: f64,
    pub final_cost: f64,
    pub residuals: usize,
    pub n_cam_params: usize,
    pub seconds: f64,
}

/// Observation of a point: (view index, pixel, weight). The residual (and Jacobian) is
/// multiplied by the weight (AliceVision observationConstraint=Scale: 1/feature scale).
pub type Obs = (usize, [f64; 2], f64);

#[inline]
fn eval_w(pose: &Pose, intr: &Intrinsic, x: V3, obs: [f64; 2], w: f64) -> Option<([f64; 2], [[f64; NJ]; 2])> {
    let (mut r, mut jac) = eval_obs(pose, intr, x, obs)?;
    if w != 1.0 {
        r[0] *= w;
        r[1] *= w;
        for row in jac.iter_mut() {
            for v in row.iter_mut() {
                *v *= w;
            }
        }
    }
    Some((r, jac))
}

pub struct Problem<'a> {
    pub poses: &'a mut [Option<Pose>],
    pub view_intrinsic: &'a [usize],
    pub intrinsics: &'a mut [Intrinsic],
    pub pose_free: &'a [bool],
    /// per intrinsic: which parameters of its block are free
    pub intr_free: &'a [Vec<bool>],
    pub points: &'a mut [V3],
    pub point_obs: &'a [Vec<Obs>],
    pub point_free: &'a [bool],
    /// points that take part at all (free or observed by a free camera)
    pub point_active: &'a [bool],
}

struct Layout {
    n: usize,
    pose_col: Vec<Option<usize>>,
    intr_col: Vec<Vec<Option<usize>>>,
}

fn layout(p: &Problem) -> Layout {
    let mut n = 0;
    let mut pose_col = vec![None; p.poses.len()];
    for (v, free) in p.pose_free.iter().enumerate() {
        if *free && p.poses[v].is_some() {
            pose_col[v] = Some(n);
            n += 6;
        }
    }
    let mut intr_col = Vec::new();
    for (i, mask) in p.intr_free.iter().enumerate() {
        let mut cols = vec![None; p.intrinsics[i].n_block()];
        for (k, f) in mask.iter().enumerate() {
            if *f && k < cols.len() {
                cols[k] = Some(n);
                n += 1;
            }
        }
        intr_col.push(cols);
    }
    Layout { n, pose_col, intr_col }
}

/// Residual (pixels) and Jacobian for one observation.
/// Returns (r, jac[2][NJ]) with columns: 0..3 rot, 3..6 trans, 6..9 point, 9.. intrinsics.
/// Projection derivatives (w.r.t. camera point and intrinsics) come from an 11-lane jet;
/// pose / point derivatives are chained analytically.
#[inline]
fn eval_obs(pose: &Pose, intr: &Intrinsic, x: V3, obs: [f64; 2]) -> Option<([f64; 2], [[f64; NJ]; 2])> {
    type K = Jet<11>;
    let rx = mv(&pose.r, x);
    let xc = add(rx, pose.t);
    if !intr.visible(xc) {
        return None;
    }
    let (blk, nb) = intr.block_arr();
    let xj = [K::var(xc[0], 0), K::var(xc[1], 1), K::var(xc[2], 2)];
    let mut b = [K::c(0.0); 11];
    for k in 0..nb {
        b[k] = K::var(blk[k], 3 + k);
    }
    let p = intr.project_block(&b[..nb], xj);
    let r = [p[0].a - obs[0], p[1].a - obs[1]];
    if !(r[0].is_finite() && r[1].is_finite()) {
        return None;
    }
    // d xc / d omega = -[rx]_x
    let m = [[0.0, rx[2], -rx[1]], [-rx[2], 0.0, rx[0]], [rx[1], -rx[0], 0.0]];
    let mut jac = [[0.0; NJ]; 2];
    for i in 0..2 {
        let a = [p[i].d[0], p[i].d[1], p[i].d[2]];
        for k in 0..3 {
            jac[i][k] = a[0] * m[0][k] + a[1] * m[1][k] + a[2] * m[2][k];
            jac[i][3 + k] = a[k];
            jac[i][6 + k] = a[0] * pose.r[0][k] + a[1] * pose.r[1][k] + a[2] * pose.r[2][k];
        }
        for k in 0..nb {
            jac[i][9 + k] = p[i].d[3 + k];
        }
    }
    Some((r, jac))
}

#[inline]
fn huber(s2: f64, a: f64) -> (f64, f64) {
    // returns (rho, weight)
    if s2 <= a * a {
        (s2, 1.0)
    } else {
        let s = s2.sqrt();
        (2.0 * a * s - a * a, a / s)
    }
}

fn total_cost(p: &Problem, poses: &[Option<Pose>], intr: &[Intrinsic], pts: &[V3], a: f64) -> (f64, f64, usize) {
    let res: (f64, f64, usize) = (0..pts.len())
        .into_par_iter()
        .filter(|&i| p.point_active[i])
        .map(|i| {
            let mut c = 0.0;
            let mut sq = 0.0;
            let mut n = 0;
            for &(v, o, w) in &p.point_obs[i] {
                let Some(pose) = poses[v].as_ref() else { continue };
                let k = &intr[p.view_intrinsic[v]];
                let xc = pose.apply(pts[i]);
                if !k.visible(xc) {
                    c += 4.0 * a * a;
                    n += 1;
                    continue;
                }
                let pr = k.project(xc);
                let s2 = (pr[0] - o[0]).powi(2) + (pr[1] - o[1]).powi(2);
                c += huber(s2 * w * w, a).0;
                sq += s2;
                n += 1;
            }
            (c, sq, n)
        })
        .reduce(|| (0.0, 0.0, 0), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2));
    res
}

/// Fixed-capacity vectors (pose 6 + intrinsics up to 8 columns) to avoid heap allocation.
#[derive(Clone, Copy)]
struct SmallVec<T: Copy + Default, const C: usize> {
    v: [T; C],
    n: usize,
}
impl<T: Copy + Default, const C: usize> SmallVec<T, C> {
    #[inline]
    fn new() -> Self {
        SmallVec { v: [T::default(); C], n: 0 }
    }
    #[inline]
    fn push(&mut self, x: T) {
        self.v[self.n] = x;
        self.n += 1;
    }
    #[inline]
    fn len(&self) -> usize {
        self.n
    }
    #[inline]
    fn iter(&self) -> std::slice::Iter<'_, T> {
        self.v[..self.n].iter()
    }
}
impl<T: Copy + Default, const C: usize> std::ops::Index<usize> for SmallVec<T, C> {
    type Output = T;
    #[inline]
    fn index(&self, i: usize) -> &T {
        &self.v[i]
    }
}
/// Linearised observation (camera side) of one landmark.
struct ObsLin {
    pose: Option<usize>,
    ki: usize,
    jpose: [[f64; 2]; 6],
    icols: SmallVec<(usize, [f64; 2]), 8>,
    wp: [[f64; 3]; 6],
    wi: [[f64; 3]; 8],
}

struct Accum {
    s: Vec<f64>,
    rhs: Vec<f64>,
    diag: Vec<f64>,
}

pub fn solve(p: &mut Problem, opts: &BaOptions) -> BaStats {
    let t0 = std::time::Instant::now();
    let lay = layout(p);
    let n = lay.n;
    let a = opts.huber_px;
    let (mut cost, sq0, nres) = total_cost(p, p.poses, p.intrinsics, p.points, a);
    let mut stats = BaStats { initial_rmse: (sq0 / nres.max(1) as f64).sqrt(), initial_cost: 0.5 * cost, residuals: nres, n_cam_params: n, ..Default::default() };
    let mut lambda = 1e-4;
    let active: Vec<usize> = (0..p.points.len()).filter(|&i| p.point_active[i]).collect();
    let threads = rayon::current_num_threads().max(1);
    // limit dense accumulator memory (~1.5 GB)
    let max_chunks = ((1.5e9 / 8.0) / ((n * n).max(1) as f64)).floor().max(1.0) as usize;
    let chunks = threads.min(max_chunks).max(1);
    let chunk_len = active.len().div_ceil(chunks).max(1);
    for _it in 0..opts.max_iterations {
        stats.iterations += 1;
        // ---- build reduced camera system ----
        let poses_ref: &[Option<Pose>] = p.poses;
        let intr_ref: &[Intrinsic] = p.intrinsics;
        let pts_ref: &[V3] = p.points;
        let lam = lambda;
        let build = |idx: &[usize]| -> Accum {
            let mut acc = Accum { s: vec![0.0; n * n], rhs: vec![0.0; n], diag: vec![0.0; n] };
            let mut ob: Vec<ObsLin> = Vec::new();
            for &i in idx {
                ob.clear();
                let mut v = [[0.0; 3]; 3];
                let mut gp = [0.0; 3];
                for &(vi, o, ow) in &p.point_obs[i] {
                    let Some(pose) = poses_ref[vi].as_ref() else { continue };
                    let ki = p.view_intrinsic[vi];
                    let Some((r, jac)) = eval_w(pose, &intr_ref[ki], pts_ref[i], o, ow) else { continue };
                    let (_rho, w) = huber(r[0] * r[0] + r[1] * r[1], a);
                    let mut l = ObsLin { pose: lay.pose_col[vi], ki, jpose: [[0.0; 2]; 6], icols: SmallVec::new(), wp: [[0.0; 3]; 6], wi: [[0.0; 3]; 8] };
                    for k in 0..6 {
                        l.jpose[k] = [jac[0][k], jac[1][k]];
                    }
                    for (k, col) in lay.intr_col[ki].iter().enumerate() {
                        if let Some(col) = col {
                            l.icols.push((*col, [jac[0][9 + k], jac[1][9 + k]]));
                        }
                    }
                    let jp = [[jac[0][6], jac[0][7], jac[0][8]], [jac[1][6], jac[1][7], jac[1][8]]];
                    // ---- U = Jc^T W Jc and gc
                    if let Some(pb) = l.pose {
                        for x in 0..6 {
                            let jx = l.jpose[x];
                            acc.rhs[pb + x] += w * (jx[0] * r[0] + jx[1] * r[1]);
                            let row = &mut acc.s[(pb + x) * n..(pb + x + 1) * n];
                            for y in 0..6 {
                                let jy = l.jpose[y];
                                row[pb + y] += w * (jx[0] * jy[0] + jx[1] * jy[1]);
                            }
                            for &(c, jy) in l.icols.iter() {
                                row[c] += w * (jx[0] * jy[0] + jx[1] * jy[1]);
                            }
                            acc.diag[pb + x] += w * (jx[0] * jx[0] + jx[1] * jx[1]);
                        }
                    }
                    for &(cx, jx) in l.icols.iter() {
                        acc.rhs[cx] += w * (jx[0] * r[0] + jx[1] * r[1]);
                        let row = &mut acc.s[cx * n..(cx + 1) * n];
                        if let Some(pb) = l.pose {
                            for y in 0..6 {
                                let jy = l.jpose[y];
                                row[pb + y] += w * (jx[0] * jy[0] + jx[1] * jy[1]);
                            }
                        }
                        for &(cy, jy) in l.icols.iter() {
                            row[cy] += w * (jx[0] * jy[0] + jx[1] * jy[1]);
                        }
                        acc.diag[cx] += w * (jx[0] * jx[0] + jx[1] * jx[1]);
                    }
                    if p.point_free[i] {
                        for x in 0..3 {
                            gp[x] += w * (jp[0][x] * r[0] + jp[1][x] * r[1]);
                            for y in 0..3 {
                                v[x][y] += w * (jp[0][x] * jp[0][y] + jp[1][x] * jp[1][y]);
                            }
                        }
                        // W = w Jc^T Jp
                        for x in 0..6 {
                            let jx = l.jpose[x];
                            for y in 0..3 {
                                l.wp[x][y] = w * (jx[0] * jp[0][y] + jx[1] * jp[1][y]);
                            }
                        }
                        for (k, &(_c, jx)) in l.icols.iter().enumerate() {
                            for y in 0..3 {
                                l.wi[k][y] = w * (jx[0] * jp[0][y] + jx[1] * jp[1][y]);
                            }
                        }
                        ob.push(l);
                    }
                }
                if !p.point_free[i] || ob.is_empty() {
                    continue;
                }
                for x in 0..3 {
                    v[x][x] += lam * v[x][x] + 1e-12;
                }
                let Some(vinv) = inv3(&v) else { continue };
                let vg = mv(&vinv, gp);
                // T = W Vinv (Vinv symmetric)
                let tp: Vec<[[f64; 3]; 6]> = ob.iter().map(|l| l.wp.map(|row| mtv(&vinv, row))).collect();
                // per-intrinsic sums of Wi and Ti (all observations of an intrinsic share its columns)
                let mut groups: Vec<(usize, [[f64; 3]; 8], [[f64; 3]; 8], usize)> = Vec::new(); // (ki, sumW, sumT, first obs)
                for (o, l) in ob.iter().enumerate() {
                    if l.icols.len() == 0 {
                        continue;
                    }
                    let gi = match groups.iter().position(|g| g.0 == l.ki) {
                        Some(g) => g,
                        None => {
                            groups.push((l.ki, [[0.0; 3]; 8], [[0.0; 3]; 8], o));
                            groups.len() - 1
                        }
                    };
                    for k in 0..l.icols.len() {
                        let t = mtv(&vinv, l.wi[k]);
                        for y in 0..3 {
                            groups[gi].1[k][y] += l.wi[k][y];
                            groups[gi].2[k][y] += t[y];
                        }
                    }
                }
                for (o1, l1) in ob.iter().enumerate() {
                    // rhs
                    if let Some(p1) = l1.pose {
                        for x in 0..6 {
                            acc.rhs[p1 + x] -= dot(l1.wp[x], vg);
                        }
                        // pose-pose blocks (symmetric: o2 >= o1)
                        for o2 in o1..ob.len() {
                            let Some(p2) = ob[o2].pose else { continue };
                            for x in 0..6 {
                                for y in 0..6 {
                                    let val = dot(tp[o1][x], ob[o2].wp[y]);
                                    acc.s[(p1 + x) * n + p2 + y] -= val;
                                    if o2 != o1 {
                                        acc.s[(p2 + y) * n + p1 + x] -= val;
                                    }
                                }
                            }
                        }
                        // pose-intrinsic blocks via group sums
                        for g in &groups {
                            let cols = &ob[g.3].icols;
                            for x in 0..6 {
                                for k in 0..cols.len() {
                                    let c = cols[k].0;
                                    let val = dot(tp[o1][x], g.1[k]);
                                    acc.s[(p1 + x) * n + c] -= val;
                                    acc.s[c * n + p1 + x] -= val;
                                }
                            }
                        }
                    }
                    for k in 0..l1.icols.len() {
                        acc.rhs[l1.icols[k].0] -= dot(l1.wi[k], vg);
                    }
                }
                // intrinsic-intrinsic blocks
                for g1 in &groups {
                    let c1 = &ob[g1.3].icols;
                    for g2 in &groups {
                        let c2 = &ob[g2.3].icols;
                        for x in 0..c1.len() {
                            for y in 0..c2.len() {
                                acc.s[c1[x].0 * n + c2[y].0] -= dot(g1.2[x], g2.1[y]);
                            }
                        }
                    }
                }
            }
            acc
        };
        let acc = active
            .par_chunks(chunk_len)
            .map(build)
            .reduce_with(|mut a1, a2| {
                a1.s.iter_mut().zip(&a2.s).for_each(|(x, y)| *x += y);
                a1.rhs.iter_mut().zip(&a2.rhs).for_each(|(x, y)| *x += y);
                a1.diag.iter_mut().zip(&a2.diag).for_each(|(x, y)| *x += y);
                a1
            });
        let Some(mut acc) = acc else { break };
        for i in 0..n {
            acc.s[i * n + i] += lam * acc.diag[i].max(1e-9) + 1e-12;
        }
        let mut dc: Vec<f64> = acc.rhs.iter().map(|x| -x).collect();
        if n > 0 && !cholesky_solve_par(&mut acc.s, &mut dc, n) {
            lambda *= 10.0;
            if lambda > 1e12 {
                break;
            }
            continue;
        }
        // ---- back substitution for points ----
        let dpts: Vec<(usize, V3)> = active
            .par_iter()
            .filter(|&&i| p.point_free[i])
            .filter_map(|&i| {
                let mut v = [[0.0; 3]; 3];
                let mut g = [0.0; 3];
                for &(vi, o, ow) in &p.point_obs[i] {
                    let Some(pose) = poses_ref[vi].as_ref() else { continue };
                    let ki = p.view_intrinsic[vi];
                    let Some((r, jac)) = eval_w(pose, &intr_ref[ki], pts_ref[i], o, ow) else { continue };
                    let (_rho, w) = huber(r[0] * r[0] + r[1] * r[1], a);
                    let jp = [[jac[0][6], jac[0][7], jac[0][8]], [jac[1][6], jac[1][7], jac[1][8]]];
                    // r_lin = r + Jc dc
                    let mut rl = r;
                    if let Some(base) = lay.pose_col[vi] {
                        for k in 0..6 {
                            rl[0] += jac[0][k] * dc[base + k];
                            rl[1] += jac[1][k] * dc[base + k];
                        }
                    }
                    for (k, col) in lay.intr_col[ki].iter().enumerate() {
                        if let Some(col) = col {
                            rl[0] += jac[0][9 + k] * dc[*col];
                            rl[1] += jac[1][9 + k] * dc[*col];
                        }
                    }
                    for x in 0..3 {
                        g[x] += w * (jp[0][x] * rl[0] + jp[1][x] * rl[1]);
                        for y in 0..3 {
                            v[x][y] += w * (jp[0][x] * jp[0][y] + jp[1][x] * jp[1][y]);
                        }
                    }
                }
                for x in 0..3 {
                    v[x][x] += lam * v[x][x] + 1e-12;
                }
                let vinv = inv3(&v)?;
                let d = scale(mv(&vinv, g), -1.0);
                Some((i, d))
            })
            .collect();
        // ---- candidate update ----
        let mut new_poses: Vec<Option<Pose>> = p.poses.to_vec();
        for (vi, col) in lay.pose_col.iter().enumerate() {
            if let (Some(base), Some(pose)) = (col, new_poses[vi].as_mut()) {
                let dw = [dc[*base], dc[base + 1], dc[base + 2]];
                pose.r = mm(&exp_so3(dw), &pose.r);
                pose.t = add(pose.t, [dc[base + 3], dc[base + 4], dc[base + 5]]);
            }
        }
        let mut new_intr: Vec<Intrinsic> = p.intrinsics.to_vec();
        for (ki, cols) in lay.intr_col.iter().enumerate() {
            let mut b = new_intr[ki].block();
            for (k, col) in cols.iter().enumerate() {
                if let Some(col) = col {
                    b[k] += dc[*col];
                }
            }
            new_intr[ki].set_block(&b);
        }
        let mut new_pts: Vec<V3> = p.points.to_vec();
        for (i, d) in &dpts {
            new_pts[*i] = add(new_pts[*i], *d);
        }
        let (new_cost, _sq, _n) = total_cost(p, &new_poses, &new_intr, &new_pts, a);
        if new_cost.is_finite() && new_cost < cost {
            let rel = (cost - new_cost) / cost.max(1e-300);
            p.poses.clone_from_slice(&new_poses);
            p.intrinsics.clone_from_slice(&new_intr);
            p.points.copy_from_slice(&new_pts);
            cost = new_cost;
            stats.successful += 1;
            lambda = (lambda / 3.0).max(1e-10);
            if rel < opts.function_tolerance {
                break;
            }
        } else {
            lambda *= 4.0;
            if lambda > 1e10 {
                break;
            }
        }
    }
    // keep rotations orthonormal
    for pose in p.poses.iter_mut().flatten() {
        pose.r = orthonormalize(&pose.r);
    }
    let (c_end, sq, nres) = total_cost(p, p.poses, p.intrinsics, p.points, a);
    stats.final_cost = 0.5 * c_end;
    stats.final_rmse = (sq / nres.max(1) as f64).sqrt();
    stats.seconds = t0.elapsed().as_secs_f64();
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Distortion;
    #[test]
    fn ba_converges_from_noise() {
        let mut k0 = crate::camera::tests::make(crate::camera::Model::Pinhole, Distortion::RadialK3, vec![0.05, -0.1, 0.02]);
        k0.width = 2000;
        k0.height = 1500;
        k0.fx = 1800.0;
        k0.offset = [5.0, -3.0];
        let mut intr = vec![k0];
        let gt_intr = intr[0].clone();
        let mut gt_poses = vec![];
        for k in 0..6 {
            let a = k as f64 * 0.25;
            let c = [a.sin() * 4.0, 0.3 * k as f64, -a.cos() * 4.0];
            let r = exp_so3([0.0, a, 0.0]);
            gt_poses.push(Some(Pose::from_center(r, c)));
        }
        let mut pts = vec![];
        let mut obs = vec![];
        for i in 0..400 {
            let f = i as f64;
            let x = [(f * 0.31).sin() * 1.5, (f * 0.17).cos() * 1.2, (f * 0.53).sin() * 1.3];
            let mut o = vec![];
            for (v, p) in gt_poses.iter().enumerate() {
                let xc = p.unwrap().apply(x);
                o.push((v, gt_intr.project(xc), 1.0));
            }
            pts.push(x);
            obs.push(o);
        }
        let mut poses = gt_poses.clone();
        for (k, p) in poses.iter_mut().enumerate().skip(1) {
            let p = p.as_mut().unwrap();
            p.r = mm(&exp_so3([0.01 * k as f64, -0.005, 0.008]), &p.r);
            p.t = add(p.t, [0.02, -0.01, 0.015]);
        }
        let mut noisy: Vec<V3> = pts.iter().enumerate().map(|(i, x)| add(*x, [0.01 * ((i % 7) as f64 - 3.0) / 3.0, 0.005, -0.008])).collect();
        intr[0].fx = 1750.0;
        intr[0].dparams = vec![0.0, 0.0, 0.0];
        let free = vec![true; 6];
        let mut pose_free = free.clone();
        pose_free[0] = false;
        let ifree = vec![vec![true; 6]];
        let pf = vec![true; 400];
        let vi = vec![0usize; 6];
        let mut prob = Problem {
            poses: &mut poses,
            view_intrinsic: &vi,
            intrinsics: &mut intr,
            pose_free: &pose_free,
            intr_free: &ifree,
            points: &mut noisy,
            point_obs: &obs,
            point_free: &pf,
            point_active: &pf,
        };
        let st = solve(&mut prob, &BaOptions { max_iterations: 100, function_tolerance: 1e-12, ..Default::default() });
        assert!(st.final_rmse < 1e-3, "{:?}", st);
    }
}
