// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Small dense linear algebra (f64) used by the geometry solvers and bundle adjustment.

pub type V3 = [f64; 3];
pub type M3 = [[f64; 3]; 3];

#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
#[inline]
pub fn normalize(a: V3) -> V3 {
    let n = norm(a);
    if n > 0.0 {
        scale(a, 1.0 / n)
    } else {
        a
    }
}
#[inline]
pub fn mv(m: &M3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}
#[inline]
pub fn mtv(m: &M3, v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}
pub fn mm(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}
pub fn transpose(a: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[j][i];
        }
    }
    r
}
pub fn det(a: &M3) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}
pub const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Rodrigues: rotation matrix of axis-angle vector w.
pub fn exp_so3(w: V3) -> M3 {
    let th = norm(w);
    let k = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
    let (a, b) = if th < 1e-10 { (1.0, 0.5) } else { (th.sin() / th, (1.0 - th.cos()) / (th * th)) };
    let k2 = mm(&k, &k);
    let mut r = I3;
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] += a * k[i][j] + b * k2[i][j];
        }
    }
    r
}

/// Re-orthonormalize a near-rotation via SVD.
pub fn orthonormalize(r: &M3) -> M3 {
    let (u, _s, v) = svd3(r);
    let mut res = mm(&u, &transpose(&v));
    if det(&res) < 0.0 {
        let mut u2 = u;
        for row in u2.iter_mut() {
            row[2] = -row[2];
        }
        res = mm(&u2, &transpose(&v));
    }
    res
}

/// Symmetric eigen decomposition (cyclic Jacobi). `a` is n×n row-major.
/// Returns (eigenvalues ascending, eigenvectors as columns in row-major n×n).
pub fn sym_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..100 {
        let mut off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                off += m[i * n + j] * m[i * n + j];
            }
        }
        let scale_ref: f64 = (0..n).map(|i| m[i * n + i] * m[i * n + i]).sum::<f64>().max(1e-300);
        if off <= 1e-30 * scale_ref {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let app = m[p * n + p];
                let aqq = m[q * n + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let mkp = m[k * n + p];
                    let mkq = m[k * n + q];
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let mpk = m[p * n + k];
                    let mqk = m[q * n + k];
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| m[a * n + a].partial_cmp(&m[b * n + b]).unwrap_or(std::cmp::Ordering::Equal));
    let vals = idx.iter().map(|&i| m[i * n + i]).collect();
    let mut vecs = vec![0.0; n * n];
    for (c, &i) in idx.iter().enumerate() {
        for r in 0..n {
            vecs[r * n + c] = v[r * n + i];
        }
    }
    (vals, vecs)
}

/// Eigenvector of the smallest eigenvalue of AᵀA, A given as rows of length n.
pub fn null_vector(rows: &[Vec<f64>], n: usize) -> Vec<f64> {
    let mut ata = vec![0.0; n * n];
    for r in rows {
        for i in 0..n {
            if r[i] == 0.0 {
                continue;
            }
            for j in i..n {
                ata[i * n + j] += r[i] * r[j];
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            ata[i * n + j] = ata[j * n + i];
        }
    }
    let (_vals, vecs) = sym_eigen(&ata, n);
    (0..n).map(|r| vecs[r * n]).collect()
}

/// SVD of a 3x3 matrix: A = U diag(s) Vᵀ, s descending, U and V orthogonal.
pub fn svd3(a: &M3) -> (M3, V3, M3) {
    let ata = mm(&transpose(a), a);
    let flat: Vec<f64> = ata.iter().flat_map(|r| r.iter().copied()).collect();
    let (vals, vecs) = sym_eigen(&flat, 3);
    // descending order
    let order = [2usize, 1, 0];
    let mut v = [[0.0; 3]; 3];
    let mut s = [0.0; 3];
    for (c, &k) in order.iter().enumerate() {
        s[c] = vals[k].max(0.0).sqrt();
        for r in 0..3 {
            v[r][c] = vecs[r * 3 + k];
        }
    }
    let col = |m: &M3, c: usize| [m[0][c], m[1][c], m[2][c]];
    let mut u = [[0.0; 3]; 3];
    let mut ucols: [V3; 3] = [[0.0; 3]; 3];
    for c in 0..3 {
        let av = mv(a, col(&v, c));
        ucols[c] = if s[c] > 1e-12 * s[0].max(1e-300) { scale(av, 1.0 / s[c]) } else { [0.0; 3] };
    }
    // Gram-Schmidt completion for rank-deficient cases
    if norm(ucols[0]) < 0.5 {
        ucols[0] = [1.0, 0.0, 0.0];
    }
    ucols[0] = normalize(ucols[0]);
    if norm(ucols[1]) < 0.5 {
        let cand = if ucols[0][0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        ucols[1] = cross(ucols[0], cand);
    }
    ucols[1] = normalize(sub(ucols[1], scale(ucols[0], dot(ucols[0], ucols[1]))));
    if norm(ucols[2]) < 0.5 {
        ucols[2] = cross(ucols[0], ucols[1]);
    }
    ucols[2] = sub(ucols[2], scale(ucols[0], dot(ucols[0], ucols[2])));
    ucols[2] = normalize(sub(ucols[2], scale(ucols[1], dot(ucols[1], ucols[2]))));
    for c in 0..3 {
        for r in 0..3 {
            u[r][c] = ucols[c][r];
        }
    }
    (u, s, v)
}

/// In-place Cholesky solve of a dense SPD system (row-major n×n). Returns false if not SPD.
pub fn cholesky_solve(a: &mut [f64], b: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if d <= 0.0 || !d.is_finite() {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        let inv = 1.0 / d;
        // rows below j
        let (top, bottom) = a.split_at_mut((j + 1) * n);
        let rowj = &top[j * n..j * n + j];
        bottom.chunks_mut(n).for_each(|rowi| {
            let mut s = rowi[j];
            for k in 0..j {
                s -= rowi[k] * rowj[k];
            }
            rowi[j] = s * inv;
        });
    }
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in (i + 1)..n {
            s -= a[k * n + i] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    true
}

/// Parallel variant for large reduced camera systems.
pub fn cholesky_solve_par(a: &mut [f64], b: &mut [f64], n: usize) -> bool {
    use rayon::prelude::*;
    if n < 400 {
        return cholesky_solve(a, b, n);
    }
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if d <= 0.0 || !d.is_finite() {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        let inv = 1.0 / d;
        let (top, bottom) = a.split_at_mut((j + 1) * n);
        let rowj = &top[j * n..j * n + j];
        bottom.par_chunks_mut(n).for_each(|rowi| {
            let mut s = rowi[j];
            for k in 0..j {
                s -= rowi[k] * rowj[k];
            }
            rowi[j] = s * inv;
        });
    }
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in (i + 1)..n {
            s -= a[k * n + i] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    true
}

/// Inverse of a symmetric 3x3 matrix (returns None if singular).
pub fn inv3(m: &M3) -> Option<M3> {
    let d = det(m);
    if d.abs() < 1e-300 || !d.is_finite() {
        return None;
    }
    let id = 1.0 / d;
    Some([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * id,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * id,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * id,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * id,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * id,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * id,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * id,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * id,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * id,
        ],
    ])
}

/// Real roots of a polynomial (coefficients highest degree first) via Aberth iteration.
pub fn real_roots(coeffs: &[f64]) -> Vec<f64> {
    // strip leading ~zeros
    let maxc = coeffs.iter().fold(0.0f64, |m, c| m.max(c.abs()));
    if maxc == 0.0 {
        return vec![];
    }
    let mut c: Vec<f64> = coeffs.to_vec();
    while c.len() > 1 && c[0].abs() < 1e-14 * maxc {
        c.remove(0);
    }
    let deg = c.len() - 1;
    if deg == 0 {
        return vec![];
    }
    let lead = c[0];
    let c: Vec<f64> = c.iter().map(|x| x / lead).collect();
    if deg == 1 {
        return vec![-c[1]];
    }
    // complex arithmetic
    #[derive(Clone, Copy)]
    struct C(f64, f64);
    let cmul = |a: C, b: C| C(a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let cdiv = |a: C, b: C| {
        let d = b.0 * b.0 + b.1 * b.1;
        C((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
    };
    let eval = |z: C| -> (C, C) {
        let mut p = C(c[0], 0.0);
        let mut dp = C(0.0, 0.0);
        for k in 1..c.len() {
            dp = cmul(dp, z);
            dp = C(dp.0 + p.0, dp.1 + p.1);
            p = cmul(p, z);
            p = C(p.0 + c[k], p.1);
        }
        (p, dp)
    };
    let bound = 1.0 + c[1..].iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let mut z: Vec<C> = (0..deg)
        .map(|k| {
            let a = 2.0 * std::f64::consts::PI * (k as f64) / (deg as f64) + 0.4;
            C(0.5 * bound * a.cos(), 0.5 * bound * a.sin())
        })
        .collect();
    for _ in 0..200 {
        let mut maxstep: f64 = 0.0;
        for i in 0..deg {
            let (p, dp) = eval(z[i]);
            if p.0 == 0.0 && p.1 == 0.0 {
                continue;
            }
            let ratio = cdiv(p, dp);
            let mut sum = C(0.0, 0.0);
            for j in 0..deg {
                if j != i {
                    let d = C(z[i].0 - z[j].0, z[i].1 - z[j].1);
                    let inv = cdiv(C(1.0, 0.0), d);
                    sum = C(sum.0 + inv.0, sum.1 + inv.1);
                }
            }
            let denom = C(1.0 - (ratio.0 * sum.0 - ratio.1 * sum.1), -(ratio.0 * sum.1 + ratio.1 * sum.0));
            let w = cdiv(ratio, denom);
            if !(w.0.is_finite() && w.1.is_finite()) {
                continue;
            }
            z[i] = C(z[i].0 - w.0, z[i].1 - w.1);
            maxstep = maxstep.max((w.0 * w.0 + w.1 * w.1).sqrt());
        }
        if maxstep < 1e-14 * bound {
            break;
        }
    }
    let mut out = Vec::new();
    for r in z {
        if r.1.abs() <= 1e-6 * (1.0 + r.0.abs()) {
            // Newton polish on the real line
            let mut x = r.0;
            for _ in 0..3 {
                let mut p = c[0];
                let mut dp = 0.0;
                for k in 1..c.len() {
                    dp = dp * x + p;
                    p = p * x + c[k];
                }
                if dp.abs() < 1e-300 {
                    break;
                }
                x -= p / dp;
            }
            out.push(x);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roots_quartic() {
        // (x-1)(x+2)(x-3)(x-0.5)
        let mut p = vec![1.0];
        for r in [1.0, -2.0, 3.0, 0.5] {
            let mut q = vec![0.0; p.len() + 1];
            for (i, c) in p.iter().enumerate() {
                q[i] += c;
                q[i + 1] -= c * r;
            }
            p = q;
        }
        let mut roots = real_roots(&p);
        roots.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(roots.len(), 4);
        for (a, b) in roots.iter().zip([-2.0, 0.5, 1.0, 3.0]) {
            assert!((a - b).abs() < 1e-9, "{roots:?}");
        }
    }
    #[test]
    fn svd_roundtrip() {
        let a = [[1.0, 2.0, 3.0], [-0.5, 4.0, 1.0], [2.0, 0.1, -1.0]];
        let (u, s, v) = svd3(&a);
        let mut us = u;
        for r in 0..3 {
            for c in 0..3 {
                us[r][c] *= s[c];
            }
        }
        let b = mm(&us, &transpose(&v));
        for r in 0..3 {
            for c in 0..3 {
                assert!((a[r][c] - b[r][c]).abs() < 1e-9);
            }
        }
    }
    #[test]
    fn chol() {
        let mut a = vec![4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let a0 = a.clone();
        let mut b = vec![1.0, 2.0, 3.0];
        assert!(cholesky_solve(&mut a, &mut b, 3));
        for i in 0..3 {
            let s: f64 = (0..3).map(|j| a0[i * 3 + j] * b[j]).sum();
            assert!((s - [1.0, 2.0, 3.0][i]).abs() < 1e-12);
        }
    }
}
