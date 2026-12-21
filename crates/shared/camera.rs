// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! AliceVision camera models (pinhole, equidistant, equirectangular) with all distortion
//! models and the 3DE / radial undistortion models, generic over the scalar type so the same
//! code yields values (f64) and exact derivatives (forward-mode Jet).

use std::ops::{Add, Div, Mul, Neg, Sub};

pub trait Real: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self> {
    fn c(v: f64) -> Self;
    fn v(&self) -> f64;
    fn sqrt(self) -> Self;
    fn atan(self) -> Self;
    fn tan(self) -> Self;
}

/// atan2 for generic scalars (exact derivatives away from the origin).
#[inline]
pub fn atan2_r<T: Real>(y: T, x: T) -> T {
    let (xv, yv) = (x.v(), y.v());
    if xv.abs() >= yv.abs() {
        let a = (y / x).atan();
        if xv >= 0.0 {
            a
        } else if yv >= 0.0 {
            a + T::c(std::f64::consts::PI)
        } else {
            a - T::c(std::f64::consts::PI)
        }
    } else {
        // atan2(y,x) = ±pi/2 - atan(x/y)
        let a = (x / y).atan();
        if yv > 0.0 {
            T::c(std::f64::consts::FRAC_PI_2) - a
        } else {
            T::c(-std::f64::consts::FRAC_PI_2) - a
        }
    }
}

/// asin for generic scalars, |u| < 1.
#[inline]
pub fn asin_r<T: Real>(u: T) -> T {
    atan2_r(u, (T::c(1.0) - u * u).sqrt())
}

impl Real for f64 {
    #[inline]
    fn c(v: f64) -> Self {
        v
    }
    #[inline]
    fn v(&self) -> f64 {
        *self
    }
    #[inline]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline]
    fn atan(self) -> Self {
        f64::atan(self)
    }
    #[inline]
    fn tan(self) -> Self {
        f64::tan(self)
    }
}

/// Forward-mode dual number with N partial derivatives.
#[derive(Clone, Copy, Debug)]
pub struct Jet<const N: usize> {
    pub a: f64,
    pub d: [f64; N],
}

impl<const N: usize> Jet<N> {
    #[inline]
    pub fn var(a: f64, i: usize) -> Self {
        let mut d = [0.0; N];
        d[i] = 1.0;
        Jet { a, d }
    }
}

impl<const N: usize> Add for Jet<N> {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        let mut d = self.d;
        for i in 0..N {
            d[i] += o.d[i];
        }
        Jet { a: self.a + o.a, d }
    }
}
impl<const N: usize> Sub for Jet<N> {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        let mut d = self.d;
        for i in 0..N {
            d[i] -= o.d[i];
        }
        Jet { a: self.a - o.a, d }
    }
}
impl<const N: usize> Mul for Jet<N> {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        let mut d = [0.0; N];
        for i in 0..N {
            d[i] = self.d[i] * o.a + self.a * o.d[i];
        }
        Jet { a: self.a * o.a, d }
    }
}
impl<const N: usize> Div for Jet<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        let inv = 1.0 / o.a;
        let a = self.a * inv;
        let mut d = [0.0; N];
        for i in 0..N {
            d[i] = (self.d[i] - a * o.d[i]) * inv;
        }
        Jet { a, d }
    }
}
impl<const N: usize> Neg for Jet<N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        let mut d = self.d;
        for x in d.iter_mut() {
            *x = -*x;
        }
        Jet { a: -self.a, d }
    }
}
impl<const N: usize> Real for Jet<N> {
    #[inline]
    fn c(v: f64) -> Self {
        Jet { a: v, d: [0.0; N] }
    }
    #[inline]
    fn v(&self) -> f64 {
        self.a
    }
    #[inline]
    fn sqrt(self) -> Self {
        let s = self.a.sqrt();
        let k = if s > 0.0 { 0.5 / s } else { 0.0 };
        let mut d = self.d;
        for x in d.iter_mut() {
            *x *= k;
        }
        Jet { a: s, d }
    }
    #[inline]
    fn atan(self) -> Self {
        let k = 1.0 / (1.0 + self.a * self.a);
        let mut d = self.d;
        for x in d.iter_mut() {
            *x *= k;
        }
        Jet { a: self.a.atan(), d }
    }
    #[inline]
    fn tan(self) -> Self {
        let t = self.a.tan();
        let k = 1.0 + t * t;
        let mut d = self.d;
        for x in d.iter_mut() {
            *x *= k;
        }
        Jet { a: t, d }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Distortion {
    None,
    RadialK1,
    RadialK3,
    RadialK3PT,
    Brown,
    Fisheye4,
    Fisheye1,
}

impl Distortion {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "none" | "" => Distortion::None,
            "radialk1" => Distortion::RadialK1,
            "radialk3" => Distortion::RadialK3,
            "radialk3pt" => Distortion::RadialK3PT,
            "brown" => Distortion::Brown,
            "fisheye" | "fisheye4" => Distortion::Fisheye4,
            "fisheye1" => Distortion::Fisheye1,
            _ => return None,
        })
    }
    pub fn n_params(self) -> usize {
        match self {
            Distortion::None => 0,
            Distortion::RadialK1 | Distortion::Fisheye1 => 1,
            Distortion::RadialK3 | Distortion::RadialK3PT => 3,
            Distortion::Brown => 5,
            Distortion::Fisheye4 => 4,
        }
    }
    /// Apply distortion to a normalized (undistorted) point.
    #[inline]
    pub fn add<T: Real>(self, p: [T; 2], k: &[T]) -> [T; 2] {
        let one = T::c(1.0);
        match self {
            Distortion::None => p,
            Distortion::RadialK1 => {
                let r2 = p[0] * p[0] + p[1] * p[1];
                let f = one + k[0] * r2;
                [p[0] * f, p[1] * f]
            }
            Distortion::RadialK3 => {
                let r2 = p[0] * p[0] + p[1] * p[1];
                let f = one + r2 * (k[0] + r2 * (k[1] + r2 * k[2]));
                [p[0] * f, p[1] * f]
            }
            Distortion::RadialK3PT => {
                let r2 = p[0] * p[0] + p[1] * p[1];
                let f = (one + r2 * (k[0] + r2 * (k[1] + r2 * k[2]))) / (one + k[0] + k[1] + k[2]);
                [p[0] * f, p[1] * f]
            }
            Distortion::Brown => {
                let (x, y) = (p[0], p[1]);
                let r2 = x * x + y * y;
                let kd = r2 * (k[0] + r2 * (k[1] + r2 * k[2]));
                let two = T::c(2.0);
                let tx = k[4] * (r2 + two * x * x) + two * k[3] * x * y;
                let ty = k[3] * (r2 + two * y * y) + two * k[4] * x * y;
                [x * (one + kd) + tx, y * (one + kd) + ty]
            }
            Distortion::Fisheye4 => {
                let r2 = p[0] * p[0] + p[1] * p[1];
                if r2.v() < 1e-16 {
                    return p;
                }
                let r = r2.sqrt();
                let th = r.atan();
                let t2 = th * th;
                let thd = th * (one + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
                let s = thd / r;
                [p[0] * s, p[1] * s]
            }
            Distortion::Fisheye1 => {
                // FOV model (AliceVision DistortionFisheye1): r_d = atan(2 r tan(k1/2)) / k1
                let r2 = p[0] * p[0] + p[1] * p[1];
                let r = r2.sqrt();
                if k[0].v() * r.v() < 1e-8 {
                    return p;
                }
                let coef = ((T::c(2.0) * r * (T::c(0.5) * k[0]).tan()).atan() / k[0]) / r;
                [p[0] * coef, p[1] * coef]
            }
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Distortion::None => "none",
            Distortion::RadialK1 => "radialk1",
            Distortion::RadialK3 => "radialk3",
            Distortion::RadialK3PT => "radialk3pt",
            Distortion::Brown => "brown",
            Distortion::Fisheye4 => "fisheye",
            Distortion::Fisheye1 => "fisheye1",
        }
    }
}

/// AliceVision undistortion models (pixel -> pixel maps, applied to the observations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UndistKind {
    Anamorphic4,
    ClassicLD,
    Radial4,
    RadialK3,
}

#[derive(Clone, Debug)]
pub struct Undistortion {
    pub kind: UndistKind,
    pub params: Vec<f64>,
    pub center: [f64; 2],
    pub offset: [f64; 2],
    pub diagonal: f64,
    pub pixel_aspect: f64,
    pub desqueezed: bool,
}

impl UndistKind {
    pub fn parse(s: &str) -> Option<Option<Self>> {
        Some(match s {
            "none" | "" => None,
            "3deanamorphic4" => Some(UndistKind::Anamorphic4),
            "3declassicld" => Some(UndistKind::ClassicLD),
            "3deradial4" => Some(UndistKind::Radial4),
            "radialk3" => Some(UndistKind::RadialK3),
            _ => return None,
        })
    }
    pub fn default_params(self) -> Vec<f64> {
        match self {
            UndistKind::Anamorphic4 => vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            UndistKind::ClassicLD => vec![0.0, 1.0, 0.0, 0.0, 0.0],
            UndistKind::Radial4 => vec![0.0; 8],
            UndistKind::RadialK3 => vec![0.0; 3],
        }
    }
}

impl Undistortion {
    /// AliceVision Undistortion(width, height) defaults (integer image center, half diagonal).
    pub fn new(kind: UndistKind, w: u32, h: u32) -> Self {
        let mut u = Undistortion {
            kind,
            params: kind.default_params(),
            center: [(w / 2) as f64, (h / 2) as f64],
            offset: [0.0, 0.0],
            diagonal: 1.0,
            pixel_aspect: 1.0,
            desqueezed: false,
        };
        u.reset_diagonal(w, h);
        u
    }
    pub fn reset_diagonal(&mut self, w: u32, h: u32) {
        let hh = if self.desqueezed { h as f64 } else { h as f64 / self.pixel_aspect };
        self.diagonal = ((w as f64).powi(2) + hh * hh).sqrt() * 0.5;
    }

    fn undistort_normalized(&self, p: [f64; 2]) -> [f64; 2] {
        let k = &self.params;
        match self.kind {
            UndistKind::RadialK3 => {
                let r2 = p[0] * p[0] + p[1] * p[1];
                let c = 1.0 + k[0] * r2 + k[1] * r2 * r2 + k[2] * r2 * r2 * r2;
                [p[0] * c, p[1] * c]
            }
            UndistKind::ClassicLD => {
                let (c2, sq, cx, cy, c4) = (k[0], k[1], k[2], k[3], k[4]);
                let (cxx, cxy, cxxx, cxxy, cxyy) = (c2 / sq, (c2 + cx) / sq, c4 / sq, 2.0 * c4 / sq, c4 / sq);
                let (cyx, cyy, cyxx, cyyx, cyyy) = (c2 + cy, c2, c4, 2.0 * c4, c4);
                let (x, y) = (p[0], p[1]);
                let (x2, y2) = (x * x, y * y);
                let (x4, y4, x2y2) = (x2 * x2, y2 * y2, x2 * y2);
                [
                    x * (1.0 + cxx * x2 + cxy * y2 + cxxx * x4 + cxxy * x2y2 + cxyy * y4),
                    y * (1.0 + cyx * x2 + cyy * y2 + cyxx * x4 + cyyx * x2y2 + cyyy * y4),
                ]
            }
            UndistKind::Radial4 => {
                let (c2, u1, v1, c4, u3, v3, phi, b) = (k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]);
                let q = (1.0 + b).sqrt();
                let (cp, sp) = (phi.cos(), phi.sin());
                let m11 = cp * cp * q + sp * sp / q;
                let m12 = (q - 1.0 / q) * cp * sp;
                let m21 = m12;
                let m22 = cp * cp / q + sp * sp * q;
                let (x, y) = (p[0], p[1]);
                let (x2, y2, xy) = (x * x, y * y, x * y);
                let r2 = x2 + y2;
                let r4 = r2 * r2;
                let rx = x * (1.0 + c2 * r2 + c4 * r4) + (r2 + 2.0 * x2) * (u1 + u3 * r2) + 2.0 * xy * (v1 + v3 * r2);
                let ry = y * (1.0 + c2 * r2 + c4 * r4) + (r2 + 2.0 * y2) * (v1 + v3 * r2) + 2.0 * xy * (u1 + u3 * r2);
                [m11 * rx + m12 * ry, m21 * rx + m22 * ry]
            }
            UndistKind::Anamorphic4 => {
                let (phi, sqx, sqy) = (k[10], k[11], k[12]);
                let pa = self.pixel_aspect;
                let xu = p[0] / pa;
                let yu = p[1];
                let (cp, sp) = (phi.cos(), phi.sin());
                let rot = [cp * xu - sp * yu, sp * xu + cp * yu];
                // base model
                let r2 = rot[0] * rot[0] + rot[1] * rot[1];
                let r4 = r2 * r2;
                let th = rot[1].atan2(rot[0]);
                let (c2t, c4t) = ((2.0 * th).cos(), (4.0 * th).cos());
                let bx = rot[0] * (1.0 + k[0] * r2 + k[4] * r4 + k[2] * r2 * c2t + k[6] * r4 * c2t + k[8] * r4 * c4t);
                let by = rot[1] * (1.0 + k[1] * r2 + k[5] * r4 + k[3] * r2 * c2t + k[7] * r4 * c2t + k[9] * r4 * c4t);
                let sx = bx * pa * sqx;
                let sy = by * sqy;
                [cp * sx + sp * sy, -sp * sx + cp * sy]
            }
        }
    }

    /// Distorted pixel -> undistorted pixel (AliceVision Undistortion::undistort).
    pub fn undistort(&self, p: [f64; 2]) -> [f64; 2] {
        let pa = if self.desqueezed { 1.0 } else { self.pixel_aspect };
        let c = [p[0] - self.center[0] - self.offset[0], p[1] - self.center[1] - self.offset[1]];
        let n = [c[0] / self.diagonal, c[1] / (pa * self.diagonal)];
        let u = self.undistort_normalized(n);
        [u[0] * self.diagonal + self.center[0] + self.offset[0], u[1] * self.diagonal * pa + self.center[1] + self.offset[1]]
    }
}

/// Projection family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Model {
    Pinhole,
    /// equidistant fisheye: image radius = circleRadius * dist(theta / (fov/2))
    Equidistant { circle_radius: f64, circle_center: [f64; 2] },
    Equirectangular,
}

#[derive(Clone, Debug)]
pub struct Intrinsic {
    pub id: u32,
    pub model: Model,
    pub width: u32,
    pub height: u32,
    pub sensor_width: f64,
    pub sensor_height: f64,
    pub fx: f64,
    /// fy / fx, fixed during optimization (pixel ratio locked)
    pub fy_ratio: f64,
    /// principal point offset from the image center (AliceVision "principalPoint")
    pub offset: [f64; 2],
    pub dist: Distortion,
    pub dparams: Vec<f64>,
    /// 3DE / radial undistortion model: applied once to the observations (kept constant)
    pub undist: Option<Undistortion>,
    pub locked: bool,
    pub scale_locked: bool,
    pub offset_locked: bool,
    pub distortion_locked: bool,
    #[allow(dead_code)]
    pub initial_focal_px: f64,
    pub json: serde_json::Value,
}

impl Intrinsic {
    /// Number of parameters in the BA parameter block: fx, ox, oy, distortion…
    pub fn n_block(&self) -> usize {
        3 + self.dist.n_params()
    }
    pub fn block(&self) -> Vec<f64> {
        let mut v = vec![self.fx, self.offset[0], self.offset[1]];
        v.extend_from_slice(&self.dparams);
        v
    }
    pub fn set_block(&mut self, b: &[f64]) {
        self.fx = b[0];
        self.offset = [b[1], b[2]];
        self.dparams.copy_from_slice(&b[3..]);
    }
    #[inline]
    pub fn pp(&self) -> [f64; 2] {
        [self.width as f64 * 0.5 + self.offset[0], self.height as f64 * 0.5 + self.offset[1]]
    }

    /// Equidistant: image-plane radius per radian of incidence angle, per unit of fx:
    /// radius = theta / (fov/2), fov = min(sw, sh) / (fx * sw / max(w, h)).
    #[inline]
    fn equi_k(&self) -> f64 {
        let rsensor = self.sensor_width.min(self.sensor_height);
        let rscale = self.sensor_width / self.width.max(self.height) as f64;
        2.0 * rscale / rsensor
    }

    /// Project a camera-frame point with a parameter block (generic for derivatives).
    #[inline]
    pub fn project_block<T: Real>(&self, b: &[T], xc: [T; 3]) -> [T; 2] {
        let cx = T::c(self.width as f64 * 0.5) + b[1];
        let cy = T::c(self.height as f64 * 0.5) + b[2];
        match self.model {
            Model::Pinhole => {
                let p = [xc[0] / xc[2], xc[1] / xc[2]];
                let d = self.dist.add(p, &b[3..]);
                let fx = b[0];
                let fy = fx * T::c(self.fy_ratio);
                [d[0] * fx + cx, d[1] * fy + cy]
            }
            Model::Equidistant { circle_radius, .. } => {
                let len2 = xc[0] * xc[0] + xc[1] * xc[1];
                // radius = theta * 2 fmm / rsensor ; fmm = fx * rscale
                let s = b[0] * T::c(self.equi_k());
                let p = if len2.v() < 1e-24 {
                    // limit theta/len -> 1/z
                    [xc[0] / xc[2] * s, xc[1] / xc[2] * s]
                } else {
                    let len = len2.sqrt();
                    let theta = atan2_r(len, xc[2]);
                    let k = theta * s / len;
                    [xc[0] * k, xc[1] * k]
                };
                let d = self.dist.add(p, &b[3..]);
                let r = T::c(circle_radius);
                [d[0] * r + cx, d[1] * r + cy]
            }
            Model::Equirectangular => {
                let n = (xc[0] * xc[0] + xc[1] * xc[1] + xc[2] * xc[2]).sqrt();
                let lon = atan2_r(xc[0], xc[2]);
                let lat = asin_r(xc[1] / n);
                let fx = b[0];
                let fy = fx * T::c(self.fy_ratio);
                [lon * fx + cx, lat * fy + cy]
            }
        }
    }

    /// Parameter block in a fixed-size array (no allocation): (values, length).
    #[inline]
    pub fn block_arr(&self) -> ([f64; 11], usize) {
        let mut a = [0.0; 11];
        a[0] = self.fx;
        a[1] = self.offset[0];
        a[2] = self.offset[1];
        let n = self.dparams.len().min(8);
        a[3..3 + n].copy_from_slice(&self.dparams[..n]);
        (a, 3 + n)
    }

    #[inline]
    pub fn project(&self, xc: [f64; 3]) -> [f64; 2] {
        let (b, n) = self.block_arr();
        self.project_block(&b[..n], xc)
    }

    /// Is a camera-frame point projectable (in front / inside the field of view)?
    #[inline]
    pub fn visible(&self, xc: [f64; 3]) -> bool {
        match self.model {
            Model::Pinhole => xc[2] > 1e-9,
            Model::Equidistant { .. } => {
                let fov = 2.0 / (self.fx * self.equi_k());
                let ang = (xc[0] * xc[0] + xc[1] * xc[1]).sqrt().atan2(xc[2]);
                ang <= (1.2 * 0.5 * fov).min(std::f64::consts::PI - 1e-6)
            }
            Model::Equirectangular => xc[0] * xc[0] + xc[1] * xc[1] + xc[2] * xc[2] > 1e-18,
        }
    }

    /// Pixels per radian at the image center (used for angular error thresholds on the GPU).
    pub fn angular_focal(&self) -> f64 {
        match self.model {
            Model::Pinhole | Model::Equirectangular => self.fx,
            Model::Equidistant { circle_radius, .. } => circle_radius * self.fx * self.equi_k(),
        }
    }

    fn remove_distortion(&self, d: [f64; 2]) -> [f64; 2] {
        if self.dist == Distortion::None {
            return d;
        }
        let k: Vec<Jet<2>> = self.dparams.iter().map(|&x| Jet::c(x)).collect();
        let mut p = d;
        for _ in 0..30 {
            let q = self.dist.add([Jet::<2>::var(p[0], 0), Jet::<2>::var(p[1], 1)], &k);
            let r = [q[0].a - d[0], q[1].a - d[1]];
            if r[0].abs() + r[1].abs() < 1e-13 {
                break;
            }
            let (a, b, c, dd) = (q[0].d[0], q[0].d[1], q[1].d[0], q[1].d[1]);
            let det = a * dd - b * c;
            if det.abs() < 1e-14 {
                break;
            }
            p[0] -= (dd * r[0] - b * r[1]) / det;
            p[1] -= (-c * r[0] + a * r[1]) / det;
        }
        p
    }

    /// Pixel (already undistorted by an undistortion model, if any) -> unit bearing vector.
    pub fn bearing(&self, px: [f64; 2]) -> [f64; 3] {
        let pp = self.pp();
        let norm3 = |v: [f64; 3]| {
            let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / n, v[1] / n, v[2] / n]
        };
        match self.model {
            Model::Pinhole => {
                let fy = self.fx * self.fy_ratio;
                let p = self.remove_distortion([(px[0] - pp[0]) / self.fx, (px[1] - pp[1]) / fy]);
                norm3([p[0], p[1], 1.0])
            }
            Model::Equidistant { circle_radius, .. } => {
                let p = self.remove_distortion([(px[0] - pp[0]) / circle_radius, (px[1] - pp[1]) / circle_radius]);
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let theta = r / (self.fx * self.equi_k());
                if r < 1e-15 {
                    return [0.0, 0.0, 1.0];
                }
                let s = theta.sin() / r;
                [p[0] * s, p[1] * s, theta.cos()]
            }
            Model::Equirectangular => {
                let fy = self.fx * self.fy_ratio;
                let lon = (px[0] - pp[0]) / self.fx;
                let lat = (px[1] - pp[1]) / fy;
                [lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()]
            }
        }
    }

    /// Focal length in mm as written by AliceVision (uses max(w,h)).
    pub fn focal_mm(&self) -> f64 {
        let max_size = self.width.max(self.height) as f64;
        self.fx * self.sensor_width / max_size * self.fy_ratio
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    pub fn make(model: Model, dist: Distortion, dparams: Vec<f64>) -> Intrinsic {
        Intrinsic {
            id: 1,
            model,
            width: 4000,
            height: 3000,
            sensor_width: 6.0,
            sensor_height: 4.5,
            fx: match model {
                Model::Equirectangular => 4000.0 / (2.0 * std::f64::consts::PI),
                Model::Equidistant { .. } => 1200.0,
                _ => 3300.0,
            },
            fy_ratio: 1.0,
            offset: [-10.0, 3.0],
            dist,
            dparams,
            undist: None,
            locked: false,
            scale_locked: false,
            offset_locked: false,
            distortion_locked: false,
            initial_focal_px: -1.0,
            json: serde_json::Value::Null,
        }
    }
    pub fn all_models() -> Vec<Intrinsic> {
        let eq = Model::Equidistant { circle_radius: 1400.0, circle_center: [2000.0, 1500.0] };
        vec![
            make(Model::Pinhole, Distortion::None, vec![]),
            make(Model::Pinhole, Distortion::RadialK1, vec![0.05]),
            make(Model::Pinhole, Distortion::RadialK3, vec![0.08, -0.29, 0.34]),
            make(Model::Pinhole, Distortion::RadialK3PT, vec![0.02, -0.01, 0.005]),
            make(Model::Pinhole, Distortion::Brown, vec![0.05, -0.02, 0.01, 0.001, -0.002]),
            make(Model::Pinhole, Distortion::Fisheye4, vec![0.02, -0.01, 0.003, -0.001]),
            make(Model::Pinhole, Distortion::Fisheye1, vec![0.9]),
            make(eq, Distortion::None, vec![]),
            make(eq, Distortion::RadialK3PT, vec![0.02, -0.01, 0.003]),
            make(Model::Equirectangular, Distortion::None, vec![]),
        ]
    }
    #[test]
    fn bearing_inverts_projection() {
        for k in all_models() {
            let dirs: Vec<[f64; 3]> = match k.model {
                Model::Pinhole => vec![[0.3, -0.2, 1.0], [-0.25, 0.15, 1.0], [0.0, 0.0, 1.0]],
                Model::Equidistant { .. } => vec![[0.3, -0.2, 1.0], [1.0, 0.5, 0.1], [0.8, -0.3, -0.2]],
                Model::Equirectangular => vec![[0.3, -0.2, 1.0], [1.0, 0.5, -0.9], [-0.8, -0.3, -0.2]],
            };
            for x in dirs {
                let n = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                let u = [x[0] / n, x[1] / n, x[2] / n];
                let px = k.project(x);
                let b = k.bearing(px);
                let e = (b[0] - u[0]).abs() + (b[1] - u[1]).abs() + (b[2] - u[2]).abs();
                assert!(e < 1e-8, "{:?} {:?}: {:?} vs {:?}", k.model, k.dist, b, u);
            }
        }
    }
    #[test]
    fn jet_derivatives_match_finite_differences() {
        for k in all_models() {
            let (blk, nb) = k.block_arr();
            let x = [0.4, -0.3, 1.1];
            let mut b = [Jet::<11>::c(0.0); 11];
            for i in 0..nb {
                b[i] = Jet::var(blk[i], 3 + i);
            }
            let xj = [Jet::<11>::var(x[0], 0), Jet::var(x[1], 1), Jet::var(x[2], 2)];
            let p = k.project_block(&b[..nb], xj);
            for lane in 0..(3 + nb) {
                let h = 1e-6 * (1.0 + if lane < 3 { x[lane].abs() } else { blk[lane - 3].abs() });
                let mut xp = x;
                let mut bp = blk;
                let mut xm = x;
                let mut bm = blk;
                if lane < 3 {
                    xp[lane] += h;
                    xm[lane] -= h;
                } else {
                    bp[lane - 3] += h;
                    bm[lane - 3] -= h;
                }
                let fp = k.project_block(&bp[..nb], xp);
                let fm = k.project_block(&bm[..nb], xm);
                for c in 0..2 {
                    let fd = (fp[c] - fm[c]) / (2.0 * h);
                    let an = p[c].d[lane];
                    assert!((fd - an).abs() < 1e-4 * (1.0 + fd.abs()), "{:?} {:?} lane {} c {}: fd {} an {}", k.model, k.dist, lane, c, fd, an);
                }
            }
        }
    }
    #[test]
    fn undistortion_identity_with_defaults() {
        for kind in [UndistKind::Anamorphic4, UndistKind::ClassicLD, UndistKind::Radial4, UndistKind::RadialK3] {
            let u = Undistortion::new(kind, 4000, 3000);
            let p = u.undistort([123.0, 2500.0]);
            assert!((p[0] - 123.0).abs() < 1e-9 && (p[1] - 2500.0).abs() < 1e-9, "{:?}", kind);
        }
    }
}
