// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Incremental Structure-from-Motion engine.
//!
//! Pipeline (same structure as AliceVision ReconstructionEngine_sequentialSfM):
//!   tracks -> initial pair (GPU-scored essential RANSAC) -> repeat {
//!     next-view selection (pyramid score) -> robust resection (P3P, GPU-scored LO-RANSAC)
//!     -> triangulation of new tracks -> bundle adjustment (global / local) -> outlier removal }
//!   -> final global bundle adjustment.
//! Main differences to AliceVision: AC-RANSAC (up to 50 000 sequential hypotheses per view) is
//! replaced by GPU batch scoring + local optimisation with adaptive stopping, and the
//! bundle adjustment uses an own parallel Schur-complement LM solver.

use crate::ba::{self, BaOptions, Obs};
use crate::camera::Intrinsic;
use crate::geometry::{self, Pose};
use crate::gpu::{GpuHyp, GpuScorer, Kernel};
use crate::io::{Keypoints, View};
use crate::linalg::*;
use crate::log;
use crate::tracks::Track;
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

pub struct Params {
    pub max_reproj: f64,
    pub min_angle_landmark: f64,
    pub min_angle_triangulation: f64,
    pub min_angle_initial_pair: f64,
    pub max_angle_initial_pair: f64,
    pub nb_first_unstable: usize,
    pub max_images_per_group: usize,
    pub use_local_ba: bool,
    pub lock_all_intrinsics: bool,
    pub min_cams_principal_point: usize,
    pub localizer_error: f64,
    pub localizer_max_iterations: usize,
    pub ba_max_outliers: usize,
    pub seed: u64,
    pub initial_pair: (String, String),
    pub min_obs_triangulation: usize,
    /// observationConstraint=Scale: residuals weighted by 1/feature scale (BA, outlier removal)
    pub scale_constraint: bool,
    /// final pass: triangulate all remaining tracks + extend all landmarks, then global BA
    pub track_completion: bool,
}

/// One bundle adjustment run (row of bundle_adjustment.csv).
#[derive(Clone, Debug, Default)]
pub struct BaRecord {
    pub seconds: f64,
    pub refined_pose: usize,
    pub const_pose: usize,
    pub ignored_pose: usize,
    pub refined_pts: usize,
    pub const_pts: usize,
    pub ignored_pts: usize,
    pub refined_k: usize,
    pub const_k: usize,
    pub ignored_k: usize,
    pub residual_blocks: usize,
    pub success_iter: usize,
    pub bad_iter: usize,
    pub init_rmse: f64,
    pub final_rmse: f64,
    /// number of cameras per graph distance (-1 ..= 10, index 0 = d=-1, index 11 = 10+)
    pub dist: [usize; 12],
}

/// Robust estimation of the initial pair (sfm_log.html)
#[derive(Clone, Debug, Default)]
pub struct InitPairInfo {
    pub a: usize,
    pub b: usize,
    pub threshold: f64,
    pub n_used: usize,
    pub n_valid: usize,
    pub hist: (Vec<f64>, Vec<usize>),
}

/// Robust resection of one view (sfm_log.html)
#[derive(Clone, Debug)]
pub struct ResectionInfo {
    pub v: usize,
    pub threshold: f64,
    pub ok: bool,
    pub n_used: usize,
    pub n_valid: usize,
}

pub struct Lm {
    pub x: V3,
    pub track: u32,
    pub obs: Vec<u32>, // view indices
    pub alive: bool,
}

pub struct Engine<'a> {
    pub views: &'a [View],
    pub intr: Vec<Intrinsic>,
    pub view_intr: Vec<Option<usize>>,
    pub kp: &'a [Vec<Keypoints>],
    pub tracks: &'a [Track],
    pub view_tracks: Vec<Vec<(u32, u32)>>, // (track, feature)
    pub poses: Vec<Option<Pose>>,
    pub lm_of_track: Vec<u32>,
    pub lms: Vec<Lm>,
    pub gpu: &'a GpuScorer,
    pub p: Params,
    pub resection_id: HashMap<usize, u32>,
    pub ref_view: usize,
    rng: u64,
    pub ba_seconds: f64,
    pub resection_seconds: f64,
    pub triangulation_seconds: f64,
    pub ba_log: Vec<String>,
    /// a-contrario residual threshold per view (px), NaN until estimated
    pub ac: Vec<f64>,
    pub ba_records: Vec<BaRecord>,
    /// per BA: per intrinsic (#poses, fx, constant)
    pub intr_history: Vec<Vec<(usize, f64, bool)>>,
    pub init_info: Option<InitPairInfo>,
    pub resections: Vec<ResectionInfo>,
}

const NONE: u32 = u32::MAX;
const MIN_RESECTION_INLIERS: usize = 12;
const MIN_CORRESPONDENCES: usize = 12;
/// upper bound of a-contrario thresholds, in multiples of maxReprojectionError
/// (AliceVision's thresholds on real data stay well below 4x; an unbounded threshold can
/// swallow the outlier tail of a weakly constrained early pose)
const AC_MAX_FACTOR: f64 = 4.0;

impl<'a> Engine<'a> {
    pub fn new(views: &'a [View], intr: Vec<Intrinsic>, kp: &'a [Vec<Keypoints>], tracks: &'a [Track], gpu: &'a GpuScorer, p: Params) -> Self {
        let id_to_k: HashMap<u32, usize> = intr.iter().enumerate().map(|(i, k)| (k.id, i)).collect();
        let view_intr = views.iter().map(|v| id_to_k.get(&v.intrinsic_id).copied()).collect();
        let mut view_tracks = vec![Vec::new(); views.len()];
        for (t, tr) in tracks.iter().enumerate() {
            for &(v, f) in &tr.obs {
                view_tracks[v as usize].push((t as u32, f));
            }
        }
        let seed = p.seed;
        Engine {
            views,
            view_intr,
            kp,
            tracks,
            view_tracks,
            poses: vec![None; views.len()],
            lm_of_track: vec![NONE; tracks.len()],
            lms: Vec::new(),
            gpu,
            p,
            resection_id: HashMap::new(),
            ref_view: 0,
            rng: seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03,
            ba_seconds: 0.0,
            resection_seconds: 0.0,
            triangulation_seconds: 0.0,
            ba_log: Vec::new(),
            ac: vec![f64::NAN; views.len()],
            ba_records: Vec::new(),
            intr_history: vec![intr.iter().map(|k| (0, k.fx, k.locked)).collect()],
            init_info: None,
            resections: Vec::new(),
            intr,
        }
    }

    fn next_u64(&mut self) -> u64 {
        // splitmix64
        self.rng = self.rng.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn pixel(&self, view: usize, track: u32, feat: u32) -> [f32; 3] {
        let d = self.tracks[track as usize].desc as usize;
        self.kp[view][d][feat as usize]
    }

    fn feat_of(&self, track: u32, view: usize) -> Option<u32> {
        let obs = &self.tracks[track as usize].obs;
        obs.binary_search_by_key(&(view as u32), |o| o.0).ok().map(|i| obs[i].1)
    }

    pub fn n_reconstructed(&self) -> usize {
        self.poses.iter().filter(|p| p.is_some()).count()
    }

    pub fn n_alive(&self) -> usize {
        self.lms.iter().filter(|l| l.alive).count()
    }

    /// BA weight of an observation: 1/scale with observationConstraint=Scale, else 1.
    #[inline]
    pub fn obs_weight(&self, view: usize, track: u32, feat: u32) -> f64 {
        if !self.p.scale_constraint {
            return 1.0;
        }
        let s = self.pixel(view, track, feat)[2] as f64;
        if s > 1e-12 {
            1.0 / s
        } else {
            1.0
        }
    }

    /// Residual acceptance threshold of a view for triangulation (its a-contrario threshold).
    #[inline]
    fn tri_thr(&self, v: usize) -> f64 {
        let a = self.ac[v];
        if a.is_finite() {
            a
        } else {
            self.p.max_reproj
        }
    }

    /// Residual vectors (pixel) of all alive landmark observations: (view, landmark, residual).
    pub fn residuals(&self) -> Vec<(usize, usize, [f64; 2])> {
        let per: Vec<Vec<(usize, usize, [f64; 2])>> = (0..self.lms.len())
            .into_par_iter()
            .filter(|&l| self.lms[l].alive)
            .map(|l| {
                let lm = &self.lms[l];
                lm.obs
                    .iter()
                    .map(|&v| {
                        let v = v as usize;
                        let f = self.feat_of(lm.track, v).unwrap();
                        let p = self.pixel(v, lm.track, f);
                        let pr = self.view_intrinsic(v).project(self.poses[v].as_ref().unwrap().apply(lm.x));
                        (v, l, [pr[0] - p[0] as f64, pr[1] - p[1] as f64])
                    })
                    .collect()
            })
            .collect();
        per.into_iter().flatten().collect()
    }

    fn view_intrinsic(&self, v: usize) -> &Intrinsic {
        &self.intr[self.view_intr[v].unwrap()]
    }

    fn threshold(&self) -> f64 {
        if self.p.localizer_error > 0.0 {
            self.p.localizer_error
        } else {
            self.p.max_reproj
        }
    }

    // ------------------------------------------------------------------ initial pair
    pub fn initial_pair(&mut self) -> Result<()> {
        let t0 = std::time::Instant::now();
        // support: shared tracks per view pair
        let mut support: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (t, tr) in self.tracks.iter().enumerate() {
            let vs: Vec<u32> = tr.obs.iter().map(|o| o.0).filter(|&v| self.view_intr[v as usize].is_some()).collect();
            for i in 0..vs.len() {
                for j in (i + 1)..vs.len() {
                    support.entry((vs[i], vs[j])).or_default().push(t as u32);
                }
            }
        }
        let mut pairs: Vec<((u32, u32), Vec<u32>)> = support.into_iter().collect();
        pairs.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));
        let find_view = |s: &str| -> Option<u32> {
            if s.is_empty() {
                return None;
            }
            self.views.iter().position(|v| v.id.to_string() == s || v.path.ends_with(s) || v.path.replace('\\', "/").rsplit('/').next() == Some(s)).map(|i| i as u32)
        };
        let (ia, ib) = (find_view(&self.p.initial_pair.0), find_view(&self.p.initial_pair.1));
        let candidates: Vec<((u32, u32), Vec<u32>)> = match (ia, ib) {
            (Some(a), Some(b)) => pairs.into_iter().filter(|(k, _)| *k == (a.min(b), a.max(b))).collect(),
            (Some(a), None) | (None, Some(a)) => pairs.into_iter().filter(|(k, _)| k.0 == a || k.1 == a).take(40).collect(),
            _ => pairs.into_iter().filter(|(_, t)| t.len() >= 50).take(48).collect(),
        };
        if candidates.is_empty() {
            bail!("no image pair with enough matches for the initial reconstruction");
        }
        let thr = self.threshold();
        // normalized correspondences per candidate
        struct Cand {
            a: usize,
            b: usize,
            tracks: Vec<u32>,
            x1: Vec<V3>,
            x2: Vec<V3>,
            focal: f64,
        }
        let cands: Vec<Cand> = candidates
            .par_iter()
            .map(|((a, b), ts)| {
                let (a, b) = (*a as usize, *b as usize);
                let ka = self.view_intrinsic(a);
                let kb = self.view_intrinsic(b);
                let mut x1 = Vec::with_capacity(ts.len());
                let mut x2 = Vec::with_capacity(ts.len());
                for &t in ts {
                    let pa = self.pixel(a, t, self.feat_of(t, a).unwrap());
                    let pb = self.pixel(b, t, self.feat_of(t, b).unwrap());
                    x1.push(ka.bearing([pa[0] as f64, pa[1] as f64]));
                    x2.push(kb.bearing([pb[0] as f64, pb[1] as f64]));
                }
                Cand { a, b, tracks: ts.clone(), x1, x2, focal: 0.5 * (ka.angular_focal() + kb.angular_focal()) }
            })
            .collect();
        // hypotheses (8-point on random samples), scored on the GPU in one batch
        const HYP_PER_PAIR: usize = 1024;
        let seeds: Vec<u64> = (0..cands.len()).map(|_| self.next_u64()).collect();
        let hyps_per: Vec<Vec<M3>> = cands
            .par_iter()
            .zip(seeds.par_iter())
            .map(|(c, &seed)| {
                let mut rng = seed | 1;
                let mut out = Vec::with_capacity(HYP_PER_PAIR);
                let n = c.x1.len();
                for _ in 0..HYP_PER_PAIR {
                    let idx = sample_distinct(&mut rng, n, 8);
                    let s1: Vec<V3> = idx.iter().map(|&i| c.x1[i]).collect();
                    let s2: Vec<V3> = idx.iter().map(|&i| c.x2[i]).collect();
                    if let Some(e) = geometry::essential_8pt(&s1, &s2) {
                        out.push(e);
                    }
                }
                out
            })
            .collect();
        let mut corr: Vec<[f32; 4]> = Vec::new();
        let mut hyps: Vec<GpuHyp> = Vec::new();
        let mut owner: Vec<usize> = Vec::new();
        for (ci, c) in cands.iter().enumerate() {
            let first = (corr.len() / 2) as u32;
            for i in 0..c.x1.len() {
                corr.push([c.x1[i][0] as f32, c.x1[i][1] as f32, c.x1[i][2] as f32, 0.0]);
                corr.push([c.x2[i][0] as f32, c.x2[i][1] as f32, c.x2[i][2] as f32, 0.0]);
            }
            for e in &hyps_per[ci] {
                // scale-normalize E (Sampson error is scale invariant, keeps f32 well conditioned)
                let nrm = e.iter().flatten().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
                let m = [0, 1, 2].map(|r| [(e[r][0] / nrm) as f32, (e[r][1] / nrm) as f32, (e[r][2] / nrm) as f32, 0.0]);
                hyps.push(GpuHyp { m, first, count: c.x1.len() as u32, focal: c.focal as f32, thr2: (thr * thr) as f32 });
                owner.push(ci);
            }
        }
        let scores = self.gpu.score(Kernel::Essential, &hyps, &corr)?;
        let mut best: Vec<Option<(f64, usize)>> = vec![None; cands.len()];
        let mut k = 0;
        for (ci, hs) in hyps_per.iter().enumerate() {
            for (hi, _) in hs.iter().enumerate() {
                let s = scores[k];
                k += 1;
                if best[ci].map(|b| s.cost < b.0).unwrap_or(true) {
                    best[ci] = Some((s.cost, hi));
                }
            }
        }
        let _ = owner;
        // per pair: local optimisation, pose recovery, triangulation quality
        struct Eval {
            ac: f64,
            score: usize,
            median_angle: f64,
            pose: Pose,
            valid: Vec<(u32, V3)>,
        }
        let p = &self.p;
        let evals: Vec<Option<Eval>> = cands
            .par_iter()
            .enumerate()
            .map(|(ci, c)| {
                let (_, hi) = best[ci]?;
                let mut e = hyps_per[ci][hi];
                let f2 = c.focal * c.focal;
                let thr2 = thr * thr;
                let sampson = |e: &M3, i: usize| -> f64 { geometry::epipolar_err2(e, c.x1[i], c.x2[i]) * f2 };
                let mut inl: Vec<usize> = (0..c.x1.len()).filter(|&i| sampson(&e, i) < thr2).collect();
                for _ in 0..3 {
                    let s1: Vec<V3> = inl.iter().map(|&i| c.x1[i]).collect();
                    let s2: Vec<V3> = inl.iter().map(|&i| c.x2[i]).collect();
                    let Some(e2) = geometry::essential_8pt(&s1, &s2) else { break };
                    let inl2: Vec<usize> = (0..c.x1.len()).filter(|&i| sampson(&e2, i) < thr2).collect();
                    if inl2.len() > inl.len() {
                        e = e2;
                        inl = inl2;
                    } else {
                        break;
                    }
                }
                if inl.len() < 50 {
                    return None;
                }
                // a-contrario threshold of the essential matrix (point-to-line error, 5-point
                // sample / 10 models as AliceVision's AC-RANSAC); widens the inlier set
                let ka0 = self.view_intrinsic(c.a);
                let area = (ka0.width.max(1) * ka0.height.max(1)) as f64;
                let diag = (ka0.width as f64).hypot(ka0.height as f64);
                let err2: Vec<f64> = (0..c.x1.len()).map(|i| 0.5 * sampson(&e, i)).collect();
                let ac = ac_threshold(&err2, 5, 10.0, (2.0 * diag / area).log10(), 0.5, AC_MAX_FACTOR * self.p.max_reproj).unwrap_or(thr).max(1e-3);
                let ac2 = ac * ac;
                let inl: Vec<usize> = (0..c.x1.len()).filter(|&i| err2[i] < ac2).collect();
                let p1 = Pose { r: I3, t: [0.0; 3] };
                let mut best_pose: Option<(usize, Pose)> = None;
                for cand in geometry::decompose_essential(&e) {
                    let mut front = 0;
                    for &i in inl.iter().step_by((inl.len() / 200).max(1)) {
                        if let Some(x) = geometry::triangulate(&[(c.x1[i], &p1), (c.x2[i], &cand)]) {
                            if geometry::in_front(p1.apply(x), c.x1[i]) && geometry::in_front(cand.apply(x), c.x2[i]) {
                                front += 1;
                            }
                        }
                    }
                    if best_pose.as_ref().map(|b| front > b.0).unwrap_or(true) {
                        best_pose = Some((front, cand));
                    }
                }
                let (_, pose) = best_pose?;
                let ka = self.view_intrinsic(c.a);
                let kb = self.view_intrinsic(c.b);
                let c1 = p1.center();
                let c2 = pose.center();
                let mut valid = Vec::new();
                let mut angles = Vec::new();
                for &i in &inl {
                    let Some(x) = geometry::triangulate(&[(c.x1[i], &p1), (c.x2[i], &pose)]) else { continue };
                    let xa = p1.apply(x);
                    let xb = pose.apply(x);
                    if !geometry::in_front(xa, c.x1[i]) || !geometry::in_front(xb, c.x2[i]) || !ka.visible(xa) || !kb.visible(xb) {
                        continue;
                    }
                    let t = c.tracks[i];
                    let pa = self.pixel(c.a, t, self.feat_of(t, c.a).unwrap());
                    let pb = self.pixel(c.b, t, self.feat_of(t, c.b).unwrap());
                    let ea = dist2(ka.project(xa), pa);
                    let eb = dist2(kb.project(xb), pb);
                    if ea > ac2 || eb > ac2 {
                        continue;
                    }
                    let ang = geometry::ray_angle_deg(c1, c2, x);
                    angles.push(ang);
                    if ang >= p.min_angle_triangulation {
                        valid.push((t, x));
                    }
                }
                if angles.is_empty() {
                    return None;
                }
                angles.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let median = angles[angles.len() / 2];
                if median < p.min_angle_initial_pair || median > p.max_angle_initial_pair {
                    return None;
                }
                Some(Eval { ac, score: valid.len(), median_angle: median, pose, valid })
            })
            .collect();
        let mut best_ci = None;
        for (ci, e) in evals.iter().enumerate() {
            if let Some(e) = e {
                if best_ci.map(|b: usize| e.score > evals[b].as_ref().unwrap().score).unwrap_or(true) {
                    best_ci = Some(ci);
                }
            }
        }
        let Some(ci) = best_ci else { bail!("initial pair selection failed: no pair with valid baseline (min angle {}°)", self.p.min_angle_initial_pair) };
        let ev = evals[ci].as_ref().unwrap();
        let c = &cands[ci];
        log::info(&format!(
            "Initial pair: [A] {} [B] {} - {} shared tracks, {} triangulated, median angle {:.2}°, a-contrario threshold {:.3}px ({} pairs evaluated, {} GPU hypotheses, {:.2}s)",
            self.views[c.a].path,
            self.views[c.b].path,
            c.tracks.len(),
            ev.score,
            ev.median_angle,
            ev.ac,
            cands.len(),
            hyps.len(),
            t0.elapsed().as_secs_f64()
        ));
        self.ref_view = c.a;
        self.poses[c.a] = Some(Pose { r: I3, t: [0.0; 3] });
        self.poses[c.b] = Some(ev.pose);
        self.resection_id.insert(c.a, 0);
        self.resection_id.insert(c.b, 0);
        self.ac[c.a] = ev.ac;
        self.ac[c.b] = ev.ac;
        let (n_used, ac_pair, a, b) = (c.tracks.len(), ev.ac, c.a, c.b);
        for &(t, x) in &ev.valid {
            self.lm_of_track[t as usize] = self.lms.len() as u32;
            let mut obs = vec![c.a as u32, c.b as u32];
            obs.sort_unstable();
            self.lms.push(Lm { x, track: t, obs, alive: true });
        }
        let n_valid = self.lms.len();
        self.bundle(None)?;
        let norms: Vec<f64> = self.residuals().iter().map(|r| r.2[0].hypot(r.2[1])).collect();
        self.init_info = Some(InitPairInfo { a, b, threshold: ac_pair, n_used, n_valid, hist: residual_histogram(&norms) });
        Ok(())
    }

    // ------------------------------------------------------------------ next views
    fn next_views(&self, failed: &HashMap<usize, usize>) -> Vec<(usize, f64, usize)> {
        let mut out: Vec<(usize, f64, usize)> = (0..self.views.len())
            .into_par_iter()
            .filter(|&v| self.poses[v].is_none() && self.view_intr[v].is_some())
            .filter_map(|v| {
                let k = self.view_intrinsic(v);
                let mut pts = Vec::new();
                for &(t, f) in &self.view_tracks[v] {
                    let l = self.lm_of_track[t as usize];
                    if l != NONE && self.lms[l as usize].alive {
                        let px = self.pixel(v, t, f);
                        pts.push(px);
                    }
                }
                let count = pts.len();
                if count < MIN_CORRESPONDENCES {
                    return None;
                }
                if let Some(&prev) = failed.get(&v) {
                    if (count as f64) < prev as f64 * 1.2 + 1.0 {
                        return None;
                    }
                }
                // pyramid score (AliceVision PyramidScore-like coverage measure)
                let mut score = 0.0;
                for level in 1..=6u32 {
                    let cells = 1u32 << level;
                    let mut occ = HashSet::new();
                    for p in &pts {
                        let cx = ((p[0] as f64 / k.width.max(1) as f64) * cells as f64).clamp(0.0, cells as f64 - 1.0) as u32;
                        let cy = ((p[1] as f64 / k.height.max(1) as f64) * cells as f64).clamp(0.0, cells as f64 - 1.0) as u32;
                        occ.insert(cy * cells + cx);
                    }
                    score += occ.len() as f64 * cells as f64;
                }
                Some((v, score, count))
            })
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        out
    }

    // ------------------------------------------------------------------ resection
    /// Robust absolute pose of several views at once; hypotheses of all views share GPU batches.
    fn resect(&mut self, group: &[usize]) -> Result<Vec<(usize, Pose, Vec<u32>)>> {
        let base = self.p.max_reproj;
        let thr = self.threshold();
        let thr2 = thr * thr;
        struct Job {
            v: usize,
            tracks: Vec<u32>,
            xw: Vec<V3>,
            nrm: Vec<V3>, // unit bearings
            px: Vec<[f64; 2]>,
            c0: V3,
            best: Option<(f64, u32, Pose)>,
            samples: usize,
            needed: usize,
        }
        let mut jobs: Vec<Job> = group
            .iter()
            .map(|&v| {
                let k = self.view_intrinsic(v);
                let mut tracks = Vec::new();
                let mut xw = Vec::new();
                let mut nrm = Vec::new();
                let mut px = Vec::new();
                for &(t, f) in &self.view_tracks[v] {
                    let l = self.lm_of_track[t as usize];
                    if l == NONE || !self.lms[l as usize].alive {
                        continue;
                    }
                    let p = self.pixel(v, t, f);
                    let pp = [p[0] as f64, p[1] as f64];
                    tracks.push(t);
                    xw.push(self.lms[l as usize].x);
                    nrm.push(k.bearing(pp));
                    px.push(pp);
                }
                let mut c0 = [0.0; 3];
                for x in &xw {
                    c0 = add(c0, *x);
                }
                c0 = scale(c0, 1.0 / xw.len().max(1) as f64);
                Job { v, tracks, xw, nrm, px, c0, best: None, samples: 0, needed: self.p.localizer_max_iterations.max(100) }
            })
            .collect();
        // GPU correspondence buffer (static for all rounds)
        let mut corr: Vec<[f32; 4]> = Vec::new();
        let mut first = Vec::new();
        for j in &jobs {
            first.push((corr.len() / 2) as u32);
            for i in 0..j.xw.len() {
                let x = sub(j.xw[i], j.c0);
                corr.push([x[0] as f32, x[1] as f32, x[2] as f32, 0.0]);
                corr.push([j.nrm[i][0] as f32, j.nrm[i][1] as f32, j.nrm[i][2] as f32, 0.0]);
            }
        }
        const SAMPLES_PER_ROUND: usize = 256;
        let max_iter = self.p.localizer_max_iterations.max(SAMPLES_PER_ROUND);
        loop {
            let active: Vec<usize> = (0..jobs.len()).filter(|&i| jobs[i].samples < jobs[i].needed.min(max_iter) && jobs[i].xw.len() >= 6).collect();
            if active.is_empty() {
                break;
            }
            let seeds: Vec<u64> = active.iter().map(|_| self.next_u64()).collect();
            let gen: Vec<Vec<Pose>> = active
                .par_iter()
                .zip(seeds.par_iter())
                .map(|(&ji, &seed)| {
                    let j = &jobs[ji];
                    let mut rng = seed | 1;
                    let mut out = Vec::with_capacity(SAMPLES_PER_ROUND * 2);
                    for _ in 0..SAMPLES_PER_ROUND {
                        let idx = sample_distinct(&mut rng, j.xw.len(), 3);
                        let f = [0, 1, 2].map(|k| j.nrm[idx[k]]);
                        let x = [0, 1, 2].map(|k| j.xw[idx[k]]);
                        out.extend(geometry::p3p(&f, &x));
                    }
                    out
                })
                .collect();
            let mut hyps = Vec::new();
            for (ai, &ji) in active.iter().enumerate() {
                let j = &jobs[ji];
                let f = self.view_intrinsic(j.v).angular_focal();
                for pose in &gen[ai] {
                    let tc = add(mv(&pose.r, j.c0), pose.t);
                    let m = [0, 1, 2].map(|r| [pose.r[r][0] as f32, pose.r[r][1] as f32, pose.r[r][2] as f32, tc[r] as f32]);
                    hyps.push(GpuHyp { m, first: first[ji], count: j.xw.len() as u32, focal: f as f32, thr2: thr2 as f32 });
                }
            }
            let scores = self.gpu.score(Kernel::Resection, &hyps, &corr)?;
            let mut k = 0;
            for (ai, &ji) in active.iter().enumerate() {
                let j = &mut jobs[ji];
                for pose in &gen[ai] {
                    let s = scores[k];
                    k += 1;
                    if j.best.as_ref().map(|b| s.cost < b.0).unwrap_or(true) {
                        j.best = Some((s.cost, s.inliers, *pose));
                    }
                }
                j.samples += SAMPLES_PER_ROUND;
                if let Some((_, inl, _)) = j.best {
                    let w = (inl as f64 / j.xw.len() as f64).clamp(1e-6, 1.0);
                    let pw = w * w * w;
                    let needed = if pw >= 1.0 - 1e-12 { 1.0 } else { (1.0f64 - 0.9999).ln() / (1.0 - pw).ln() };
                    j.needed = (needed.ceil() as usize).max(SAMPLES_PER_ROUND);
                }
            }
        }
        // local optimisation (non-linear pose refinement on inliers) per view
        let lo: Vec<Option<(usize, Pose, Vec<u32>, f64)>> = jobs
            .par_iter()
            .map(|j| {
                let (_, _, mut pose) = j.best?;
                let k = self.view_intrinsic(j.v).clone();
                let inliers_of = |pose: &Pose| -> Vec<usize> {
                    (0..j.xw.len())
                        .filter(|&i| {
                            let xc = pose.apply(j.xw[i]);
                            k.visible(xc) && geometry::in_front(xc, j.nrm[i]) && dist2d(k.project(xc), j.px[i]) < thr2
                        })
                        .collect()
                };
                let mut inl = inliers_of(&pose);
                for _ in 0..3 {
                    if inl.len() < 6 {
                        break;
                    }
                    let refined = refine_pose(&k, &pose, inl.iter().map(|&i| (j.xw[i], j.px[i], 1.0)).collect(), thr);
                    let inl2 = inliers_of(&refined);
                    if inl2.len() >= inl.len() {
                        let done = inl2.len() == inl.len();
                        pose = refined;
                        inl = inl2;
                        if done {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if inl.len() < MIN_RESECTION_INLIERS {
                    return None;
                }
                // a-contrario threshold of the pose (point-to-point error, P3P: 3 points / 4 models)
                let err2 = |pose: &Pose| -> Vec<f64> {
                    (0..j.xw.len())
                        .map(|i| {
                            let xc = pose.apply(j.xw[i]);
                            if k.visible(xc) && geometry::in_front(xc, j.nrm[i]) {
                                dist2d(k.project(xc), j.px[i])
                            } else {
                                f64::INFINITY
                            }
                        })
                        .collect()
                };
                let area = (k.width.max(1) * k.height.max(1)) as f64;
                let e2 = err2(&pose);
                let mut ac = ac_threshold(&e2, 3, 4.0, (std::f64::consts::PI / area).log10(), 1.0, AC_MAX_FACTOR * self.p.max_reproj).unwrap_or(thr);
                if self.p.localizer_error > 0.0 {
                    ac = ac.min(self.p.localizer_error);
                }
                let mut inl: Vec<usize> = (0..e2.len()).filter(|&i| e2[i] < ac * ac).collect();
                if ac > thr && inl.len() >= 6 {
                    let refined = refine_pose(&k, &pose, inl.iter().map(|&i| (j.xw[i], j.px[i], 1.0)).collect(), thr);
                    let e2b = err2(&refined);
                    let inl2: Vec<usize> = (0..e2b.len()).filter(|&i| e2b[i] < ac * ac).collect();
                    if inl2.len() >= inl.len() {
                        pose = refined;
                        inl = inl2;
                    }
                }
                Some((j.v, pose, inl.iter().map(|&i| j.tracks[i]).collect::<Vec<u32>>(), ac))
            })
            .collect();
        let mut out = Vec::new();
        for (j, r) in jobs.iter().zip(lo) {
            match r {
                Some((v, pose, inl, ac)) => {
                    log::info(&format!(
                        "Resection of view {} ({}): {} / {} inliers, a-contrario threshold {:.3}px, {} hypotheses sampled",
                        self.views[v].id,
                        file_name(&self.views[v].path),
                        inl.len(),
                        j.xw.len(),
                        ac,
                        j.samples
                    ));
                    self.resections.push(ResectionInfo { v, threshold: ac, ok: true, n_used: j.xw.len(), n_valid: inl.len() });
                    self.ac[v] = ac;
                    out.push((v, pose, inl));
                }
                None => {
                    log::info(&format!("Resection of view {} failed ({} correspondences)", self.views[j.v].id, j.xw.len()));
                    self.resections.push(ResectionInfo { v: j.v, threshold: base, ok: false, n_used: j.xw.len(), n_valid: 0 });
                }
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------ triangulation
    /// Multi-view triangulation of a track; each observation must reproject within the
    /// a-contrario threshold of its view (AliceVision: residual < acThreshold of each view).
    fn triangulate_track(&self, t: u32) -> Option<(V3, Vec<u32>)> {
        let tr = &self.tracks[t as usize];
        let mut obs: Vec<(usize, V3, [f64; 2])> = Vec::new();
        for &(v, f) in &tr.obs {
            let v = v as usize;
            if self.poses[v].is_none() {
                continue;
            }
            let k = self.view_intrinsic(v);
            let p = self.kp[v][tr.desc as usize][f as usize];
            let px = [p[0] as f64, p[1] as f64];
            obs.push((v, k.bearing(px), px));
        }
        if obs.len() < self.p.min_obs_triangulation.max(2) {
            return None;
        }
        let mut use_obs: Vec<usize> = (0..obs.len()).collect();
        let mut result = None;
        for _ in 0..3 {
            let inp: Vec<(V3, &Pose)> = use_obs.iter().map(|&i| (obs[i].1, self.poses[obs[i].0].as_ref().unwrap())).collect();
            let x = geometry::triangulate(&inp)?;
            let good: Vec<usize> = (0..obs.len())
                .filter(|&i| {
                    let pose = self.poses[obs[i].0].as_ref().unwrap();
                    let xc = pose.apply(x);
                    let k = self.view_intrinsic(obs[i].0);
                    let thr = self.tri_thr(obs[i].0);
                    k.visible(xc) && geometry::in_front(xc, obs[i].1) && dist2(k.project(xc), [obs[i].2[0] as f32, obs[i].2[1] as f32, 0.0]) < thr * thr
                })
                .collect();
            if good.len() < 2 {
                // fall back to the best pair (largest angle among consistent pairs) is not worth it here
                return None;
            }
            if good == use_obs {
                result = Some((x, good));
                break;
            }
            use_obs = good;
            result = None;
        }
        let (x, good) = result?;
        if good.len() < self.p.min_obs_triangulation.max(2) {
            return None;
        }
        // angle check
        let centers: Vec<V3> = good.iter().map(|&i| self.poses[obs[i].0].as_ref().unwrap().center()).collect();
        let mut max_ang: f64 = 0.0;
        for a in 0..centers.len() {
            for b in (a + 1)..centers.len() {
                max_ang = max_ang.max(geometry::ray_angle_deg(centers[a], centers[b], x));
            }
        }
        if max_ang < self.p.min_angle_triangulation {
            return None;
        }
        let mut views: Vec<u32> = good.iter().map(|&i| obs[i].0 as u32).collect();
        views.sort_unstable();
        Some((x, views))
    }

    fn triangulate_new(&mut self, new_views: &[usize]) -> usize {
        let mut cand: Vec<u32> = new_views
            .iter()
            .flat_map(|&v| self.view_tracks[v].iter().map(|x| x.0))
            .filter(|&t| self.lm_of_track[t as usize] == NONE || !self.lms[self.lm_of_track[t as usize] as usize].alive)
            .collect();
        cand.sort_unstable();
        cand.dedup();
        self.triangulate_tracks(&cand)
    }

    fn triangulate_tracks(&mut self, cand: &[u32]) -> usize {
        let t0 = std::time::Instant::now();
        let res: Vec<(u32, V3, Vec<u32>)> = cand.par_iter().filter_map(|&t| self.triangulate_track(t).map(|(x, v)| (t, x, v))).collect();
        let n = res.len();
        for (t, x, obs) in res {
            let l = self.lm_of_track[t as usize];
            if l != NONE {
                let lm = &mut self.lms[l as usize];
                lm.x = x;
                lm.obs = obs;
                lm.alive = true;
            } else {
                self.lm_of_track[t as usize] = self.lms.len() as u32;
                self.lms.push(Lm { x, track: t, obs, alive: true });
            }
        }
        self.triangulation_seconds += t0.elapsed().as_secs_f64();
        n
    }

    /// Track extension: observations of already triangulated landmarks in reconstructed views
    /// that are not yet part of the landmark are added when they reproject within
    /// max(maxReprojectionError, acThreshold(view)) (AliceVision resection / triangulation rule).
    /// `views`: only landmarks seen by these views are checked (None: all landmarks).
    fn extend_tracks(&mut self, views: Option<&[usize]>) -> usize {
        let t0 = std::time::Instant::now();
        let mut cand: Vec<u32> = match views {
            Some(vs) => vs
                .iter()
                .flat_map(|&v| self.view_tracks[v].iter().map(|x| self.lm_of_track[x.0 as usize]))
                .filter(|&l| l != NONE && self.lms[l as usize].alive)
                .collect(),
            None => (0..self.lms.len() as u32).filter(|&l| self.lms[l as usize].alive).collect(),
        };
        cand.sort_unstable();
        cand.dedup();
        let adds: Vec<(u32, Vec<u32>)> = cand
            .par_iter()
            .filter_map(|&l| {
                let lm = &self.lms[l as usize];
                let tr = &self.tracks[lm.track as usize];
                if tr.obs.len() == lm.obs.len() {
                    return None;
                }
                let mut add = Vec::new();
                for &(v, f) in &tr.obs {
                    let vu = v as usize;
                    let Some(pose) = self.poses[vu].as_ref() else { continue };
                    if lm.obs.binary_search(&v).is_ok() {
                        continue;
                    }
                    let k = self.view_intrinsic(vu);
                    let xc = pose.apply(lm.x);
                    if !k.visible(xc) {
                        continue;
                    }
                    let p = self.kp[vu][tr.desc as usize][f as usize];
                    if !geometry::in_front(xc, k.bearing([p[0] as f64, p[1] as f64])) {
                        continue;
                    }
                    let thr = self.tri_thr(vu).max(self.p.max_reproj);
                    if dist2(k.project(xc), p) < thr * thr {
                        add.push(v);
                    }
                }
                if add.is_empty() {
                    None
                } else {
                    Some((l, add))
                }
            })
            .collect();
        let mut n = 0;
        for (l, add) in adds {
            let lm = &mut self.lms[l as usize];
            n += add.len();
            lm.obs.extend(add);
            lm.obs.sort_unstable();
        }
        self.triangulation_seconds += t0.elapsed().as_secs_f64();
        n
    }

    // ------------------------------------------------------------------ bundle adjustment
    fn intrinsic_mask(&self, i: usize) -> Vec<bool> {
        let k = &self.intr[i];
        let n_rec = (0..self.views.len()).filter(|&v| self.poses[v].is_some() && self.view_intr[v] == Some(i)).count();
        let base = !k.locked && !self.p.lock_all_intrinsics;
        let mut m = vec![false; k.n_block()];
        m[0] = base && !k.scale_locked && n_rec >= 2;
        let pp = base && !k.offset_locked && n_rec >= self.p.min_cams_principal_point.max(2);
        m[1] = pp;
        m[2] = pp;
        for x in m.iter_mut().skip(3) {
            *x = base && !k.distortion_locked && n_rec >= 2;
        }
        m
    }

    /// Bundle adjustment + outlier rejection. `local`: newly added views (local BA) or None (global).
    pub fn bundle(&mut self, local: Option<&[usize]>) -> Result<()> {
        let t0 = std::time::Instant::now();
        let nv = self.views.len();
        let mut pose_free = vec![false; nv];
        let mut intr_free: Vec<Vec<bool>> = self.intr.iter().map(|k| vec![false; k.n_block()]).collect();
        match local {
            None => {
                for v in 0..nv {
                    pose_free[v] = self.poses[v].is_some() && v != self.ref_view;
                }
                for (i, m) in intr_free.iter_mut().enumerate() {
                    *m = self.intrinsic_mask(i);
                }
            }
            Some(new) => {
                // new views + their neighbours in the view graph (graph distance 1)
                let newset: HashSet<usize> = new.iter().copied().collect();
                let mut shared = vec![0usize; nv];
                for l in self.lms.iter().filter(|l| l.alive) {
                    if l.obs.iter().any(|v| newset.contains(&(*v as usize))) {
                        for v in &l.obs {
                            shared[*v as usize] += 1;
                        }
                    }
                }
                for v in 0..nv {
                    pose_free[v] = self.poses[v].is_some() && v != self.ref_view && (newset.contains(&v) || shared[v] >= 50);
                }
            }
        }
        // AliceVision: HuberLoss(Square(4.0)) on the (scale-weighted) residual
        let opts = BaOptions { huber_px: 16.0, ..Default::default() };
        let newset: HashSet<usize> = local.map(|n| n.iter().copied().collect()).unwrap_or_default();
        for round in 0..4 {
            let t_round = std::time::Instant::now();
            let alive: Vec<usize> = (0..self.lms.len()).filter(|&l| self.lms[l].alive).collect();
            let mut pts: Vec<V3> = alive.iter().map(|&l| self.lms[l].x).collect();
            let obs: Vec<Vec<Obs>> = alive
                .par_iter()
                .map(|&l| {
                    let lm = &self.lms[l];
                    lm.obs
                        .iter()
                        .map(|&v| {
                            let f = self.feat_of(lm.track, v as usize).unwrap();
                            let p = self.pixel(v as usize, lm.track, f);
                            (v as usize, [p[0] as f64, p[1] as f64], self.obs_weight(v as usize, lm.track, f))
                        })
                        .collect()
                })
                .collect();
            let active: Vec<bool> = obs.iter().map(|o| o.iter().any(|(v, _, _)| pose_free[*v]) || local.is_none()).collect();
            let free = active.clone();
            let vi: Vec<usize> = self.view_intr.iter().map(|x| x.unwrap_or(0)).collect();
            let st = {
                let mut prob = ba::Problem {
                    poses: &mut self.poses,
                    view_intrinsic: &vi,
                    intrinsics: &mut self.intr,
                    pose_free: &pose_free,
                    intr_free: &intr_free,
                    points: &mut pts,
                    point_obs: &obs,
                    point_free: &free,
                    point_active: &active,
                };
                ba::solve(&mut prob, &opts)
            };
            for (i, &l) in alive.iter().enumerate() {
                self.lms[l].x = pts[i];
            }
            // statistics (bundle_adjustment.csv)
            {
                let mut used = vec![false; nv];
                for (i, o) in obs.iter().enumerate() {
                    if active[i] {
                        for (v, _, _) in o {
                            used[*v] = true;
                        }
                    }
                }
                let mut rec = BaRecord { seconds: t_round.elapsed().as_secs_f64(), ..Default::default() };
                for v in 0..nv {
                    if self.poses[v].is_none() {
                        continue;
                    }
                    if pose_free[v] {
                        rec.refined_pose += 1;
                    } else if used[v] {
                        rec.const_pose += 1;
                    } else {
                        rec.ignored_pose += 1;
                    }
                    if local.is_some() {
                        let d = if newset.contains(&v) {
                            0
                        } else if pose_free[v] {
                            1
                        } else if used[v] {
                            2
                        } else {
                            -1
                        };
                        rec.dist[(d + 1) as usize] += 1;
                    }
                }
                rec.refined_pts = active.iter().filter(|x| **x).count();
                rec.ignored_pts = alive.len() - rec.refined_pts;
                let mut kused = vec![false; self.intr.len()];
                for v in 0..nv {
                    if used[v] {
                        if let Some(k) = self.view_intr[v] {
                            kused[k] = true;
                        }
                    }
                }
                for (k, m) in intr_free.iter().enumerate() {
                    if m.iter().any(|x| *x) {
                        rec.refined_k += 1;
                    } else if kused[k] {
                        rec.const_k += 1;
                    } else {
                        rec.ignored_k += 1;
                    }
                }
                rec.residual_blocks = st.residuals;
                rec.success_iter = st.successful;
                rec.bad_iter = st.iterations - st.successful;
                let ncomp = (2 * st.residuals).max(1) as f64;
                rec.init_rmse = (st.initial_cost / ncomp).sqrt();
                rec.final_rmse = (st.final_cost / ncomp).sqrt();
                self.ba_records.push(rec);
                if self.p.use_local_ba {
                    let row = (0..self.intr.len())
                        .map(|k| {
                            let np = (0..nv).filter(|&v| self.poses[v].is_some() && self.view_intr[v] == Some(k)).count();
                            (np, self.intr[k].fx, !intr_free[k].first().copied().unwrap_or(false))
                        })
                        .collect();
                    self.intr_history.push(row);
                }
            }
            let removed = self.remove_outliers(if local.is_some() { Some(&active) } else { None }, &alive);
            let line = format!(
                "Bundle adjustment ({}): {} cams free, {} landmarks, {} residuals, {} params, iterations {} ({} ok), RMSE {:.4} -> {:.4} px (per component), {:.3}s, {} outlier obs removed",
                if local.is_some() { "local" } else { "global" },
                pose_free.iter().filter(|x| **x).count(),
                active.iter().filter(|x| **x).count(),
                st.residuals,
                st.n_cam_params,
                st.iterations,
                st.successful,
                st.initial_rmse / std::f64::consts::SQRT_2,
                st.final_rmse / std::f64::consts::SQRT_2,
                st.seconds,
                removed
            );
            log::info(&line);
            self.ba_log.push(line);
            if removed <= self.p.ba_max_outliers || round == 3 {
                break;
            }
        }
        self.ba_seconds += t0.elapsed().as_secs_f64();
        Ok(())
    }

    fn remove_outliers(&mut self, active: Option<&Vec<bool>>, alive: &[usize]) -> usize {
        let thr2 = self.p.max_reproj * self.p.max_reproj;
        let min_angle = self.p.min_angle_landmark;
        let checked: Vec<usize> = match active {
            Some(a) => alive.iter().enumerate().filter(|(i, _)| a[*i]).map(|(_, &l)| l).collect(),
            None => alive.to_vec(),
        };
        let updates: Vec<(usize, Vec<u32>, usize)> = checked
            .par_iter()
            .map(|&l| {
                let lm = &self.lms[l];
                let keep: Vec<u32> = lm
                    .obs
                    .iter()
                    .copied()
                    .filter(|&v| {
                        let pose = self.poses[v as usize].as_ref().unwrap();
                        let xc = pose.apply(lm.x);
                        if !self.view_intrinsic(v as usize).visible(xc) {
                            return false;
                        }
                        let f = self.feat_of(lm.track, v as usize).unwrap();
                        let p = self.pixel(v as usize, lm.track, f);
                        // observationConstraint=Scale: residual measured in units of the feature scale
                        let w = self.obs_weight(v as usize, lm.track, f);
                        dist2(self.view_intrinsic(v as usize).project(xc), p) * w * w < thr2
                    })
                    .collect();
                let removed = lm.obs.len() - keep.len();
                (l, keep, removed)
            })
            .collect();
        let mut removed = 0;
        for (l, keep, r) in updates {
            removed += r;
            let lm = &mut self.lms[l];
            lm.obs = keep;
            if lm.obs.len() < 2 {
                lm.alive = false;
                continue;
            }
        }
        // angle criterion
        let dead: Vec<usize> = checked
            .par_iter()
            .filter(|&&l| self.lms[l].alive)
            .filter(|&&l| {
                let lm = &self.lms[l];
                let cs: Vec<V3> = lm.obs.iter().map(|&v| self.poses[v as usize].as_ref().unwrap().center()).collect();
                let mut m: f64 = 0.0;
                for a in 0..cs.len() {
                    for b in (a + 1)..cs.len() {
                        m = m.max(geometry::ray_angle_deg(cs[a], cs[b], lm.x));
                        if m >= min_angle {
                            return false;
                        }
                    }
                }
                true
            })
            .copied()
            .collect();
        for l in dead {
            self.lms[l].alive = false;
        }
        removed
    }

    // ------------------------------------------------------------------ main loop
    pub fn run(&mut self) -> Result<()> {
        self.initial_pair()?;
        let mut failed: HashMap<usize, usize> = HashMap::new();
        let mut step = 0u32;
        loop {
            let cands = self.next_views(&failed);
            if cands.is_empty() {
                break;
            }
            let n_rec = self.n_reconstructed();
            let best = cands[0].1;
            let group: Vec<usize> = if n_rec < self.p.nb_first_unstable {
                vec![cands[0].0]
            } else {
                cands.iter().filter(|c| c.1 >= 0.75 * best).take(self.p.max_images_per_group.max(1)).map(|c| c.0).collect()
            };
            let t0 = std::time::Instant::now();
            let res = self.resect(&group)?;
            self.resection_seconds += t0.elapsed().as_secs_f64();
            let ok: HashSet<usize> = res.iter().map(|r| r.0).collect();
            for &v in &group {
                if !ok.contains(&v) {
                    let count = cands.iter().find(|c| c.0 == v).map(|c| c.2).unwrap_or(0);
                    failed.insert(v, count);
                }
            }
            if res.is_empty() {
                continue;
            }
            step += 1;
            let mut added = Vec::new();
            for (v, pose, inliers) in res {
                self.poses[v] = Some(pose);
                self.resection_id.insert(v, step);
                failed.remove(&v);
                for t in inliers {
                    let l = self.lm_of_track[t as usize];
                    if l != NONE && self.lms[l as usize].alive {
                        let lm = &mut self.lms[l as usize];
                        if let Err(pos) = lm.obs.binary_search(&(v as u32)) {
                            lm.obs.insert(pos, v as u32);
                        }
                    }
                }
                added.push(v);
            }
            let ntri = self.triangulate_new(&added);
            let next = self.extend_tracks(Some(&added));
            log::info(&format!(
                "Step {}: {} view(s) added, {} new/updated landmarks, {} observations added by track extension, {} cameras, {} landmarks",
                step,
                added.len(),
                ntri,
                next,
                self.n_reconstructed(),
                self.n_alive()
            ));
            let n_rec = self.n_reconstructed();
            if self.p.use_local_ba && n_rec > self.p.nb_first_unstable {
                self.bundle(Some(&added))?;
            } else {
                self.bundle(None)?;
            }
        }
        // final global adjustment
        log::info("Final global bundle adjustment");
        self.bundle(None)?;
        if self.p.track_completion {
            // track completion: tracks that could not be triangulated while the scene was
            // incomplete, observations of landmarks in views added later
            let cand: Vec<u32> = (0..self.tracks.len() as u32)
                .filter(|&t| {
                    let l = self.lm_of_track[t as usize];
                    (l == NONE || !self.lms[l as usize].alive) && self.tracks[t as usize].obs.iter().filter(|o| self.poses[o.0 as usize].is_some()).count() >= 2
                })
                .collect();
            let ntri = self.triangulate_tracks(&cand);
            let next = self.extend_tracks(None);
            log::info(&format!("Track completion: {} landmarks triangulated, {} observations added; global bundle adjustment", ntri, next));
            if ntri + next > 0 {
                self.bundle(None)?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------- helpers
#[inline]
fn dist2(a: [f64; 2], b: [f32; 3]) -> f64 {
    (a[0] - b[0] as f64).powi(2) + (a[1] - b[1] as f64).powi(2)
}
#[inline]
fn dist2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

/// A-contrario threshold (AC-RANSAC NFA criterion, Moisan & Stival) of a fitted model:
/// `err2` squared pixel residuals of all correspondences, `sample` minimal sample size,
/// `n_models` max models per sample, `logalpha0` log10 of the probability scale
/// (resection: pi/A, epipolar: 2D/A), `mult` exponent of the squared error (1 or 0.5).
/// Returns the residual (px) at the minimal NFA if that model is meaningful (NFA < 1).
pub fn ac_threshold(err2: &[f64], sample: usize, n_models: f64, logalpha0: f64, mult: f64, max_px: f64) -> Option<f64> {
    let mut e: Vec<f64> = err2.iter().copied().filter(|x| x.is_finite() && *x <= max_px * max_px).collect();
    let n_all = err2.len();
    if n_all <= sample + 1 || e.len() <= sample {
        return None;
    }
    e.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // log10 C(n, k) and log10 C(k, sample) via lgamma-free incremental sums
    let mut log10_fact = vec![0.0f64; n_all + 1];
    for i in 1..=n_all {
        log10_fact[i] = log10_fact[i - 1] + (i as f64).log10();
    }
    let logc = |n: usize, k: usize| log10_fact[n] - log10_fact[k] - log10_fact[n - k];
    let loge0 = (n_models * (n_all - sample) as f64).log10();
    let mut best: Option<(f64, f64)> = None;
    for k in (sample + 1)..=e.len() {
        let logalpha = logalpha0 + mult * (e[k - 1] + f64::EPSILON).log10();
        let nfa = loge0 + logalpha * (k - sample) as f64 + logc(n_all, k) + logc(k, sample);
        if best.map(|b| nfa < b.0).unwrap_or(true) {
            best = Some((nfa, e[k - 1]));
        }
    }
    let (nfa, e2) = best?;
    if nfa < 0.0 {
        Some(e2.sqrt())
    } else {
        None
    }
}

/// AliceVision residual histogram: bins over [0, clamp(ceil(max),1,30)], 5 bins per pixel.
pub fn residual_histogram(norms: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let max = norms.iter().copied().fold(0.0f64, f64::max);
    let maxv = (max.ceil() as usize).clamp(1, 30);
    histogram(norms, maxv as f64, maxv * 5)
}

/// utils::Histogram (Start=0): values > end are overflow; x-values are GetXbinsValue().
pub fn histogram(vals: &[f64], end: f64, bins: usize) -> (Vec<f64>, Vec<usize>) {
    let mut h = vec![0usize; bins.max(1)];
    let per = bins as f64 / end;
    for &x in vals {
        if x < 0.0 || x > end {
            continue;
        }
        let i = ((x * per) as usize).min(bins - 1);
        h[i] += 1;
    }
    let step = end / (bins.max(2) - 1) as f64;
    ((0..bins).map(|i| step * i as f64).collect(), h)
}

fn file_name(p: &str) -> &str {
    p.rsplit(['/', '\\']).next().unwrap_or(p)
}

fn xorshift(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

fn sample_distinct(rng: &mut u64, n: usize, k: usize) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::with_capacity(k);
    while out.len() < k.min(n) {
        let i = (xorshift(rng) % n as u64) as usize;
        if !out.contains(&i) {
            out.push(i);
        }
    }
    out
}

/// Pose-only refinement (all landmarks constant) through the generic BA solver.
pub fn refine_pose(k: &Intrinsic, pose: &Pose, corr: Vec<(V3, [f64; 2], f64)>, huber: f64) -> Pose {
    let mut poses = vec![Some(*pose)];
    let mut intr = vec![k.clone()];
    let mut pts: Vec<V3> = corr.iter().map(|c| c.0).collect();
    let obs: Vec<Vec<Obs>> = corr.iter().map(|c| vec![(0usize, c.1, c.2)]).collect();
    let n = pts.len();
    let fixed = vec![false; n];
    let active = vec![true; n];
    let vi = vec![0usize];
    let ifree = vec![vec![false; k.n_block()]];
    let pf = vec![true];
    let mut prob = ba::Problem {
        poses: &mut poses,
        view_intrinsic: &vi,
        intrinsics: &mut intr,
        pose_free: &pf,
        intr_free: &ifree,
        points: &mut pts,
        point_obs: &obs,
        point_free: &fixed,
        point_active: &active,
    };
    ba::solve(&mut prob, &BaOptions { huber_px: huber, max_iterations: 20, function_tolerance: 1e-8 });
    poses[0].unwrap()
}
