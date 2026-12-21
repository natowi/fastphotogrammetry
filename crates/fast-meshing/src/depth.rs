// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! AliceVision depth / similarity maps (`<viewId>_depthMap.exr`, `<viewId>_simMap.exr`) with the
//! camera stored in the EXR header (AliceVision:CArr, AliceVision:iCamArr, AliceVision:P).

use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::Path;

pub struct DepthMap {
    pub view_id: u32,
    pub w: usize,
    pub h: usize,
    /// depth (<= 0: invalid) and fusion weight per pixel
    pub data: Vec<[f32; 2]>,
    /// 3x4 projection (depth-map pixel coordinates)
    pub p: [[f64; 4]; 3],
    pub c: [f64; 3],
    /// pixel -> ray direction (not normalised)
    pub icam: [[f64; 3]; 3],
    /// focal length in depth-map pixels
    pub focal: f64,
}

impl DepthMap {
    #[inline]
    pub fn project(&self, x: [f64; 3]) -> Option<(f64, f64, f64)> {
        let p = &self.p;
        let z = p[2][0] * x[0] + p[2][1] * x[1] + p[2][2] * x[2] + p[2][3];
        if z <= 0.0 {
            return None;
        }
        let u = (p[0][0] * x[0] + p[0][1] * x[1] + p[0][2] * x[2] + p[0][3]) / z;
        let v = (p[1][0] * x[0] + p[1][1] * x[1] + p[1][2] * x[2] + p[1][3]) / z;
        Some((u, v, z))
    }
    #[inline]
    pub fn ray(&self, x: f64, y: f64) -> [f64; 3] {
        let m = &self.icam;
        let r = [m[0][0] * x + m[0][1] * y + m[0][2], m[1][0] * x + m[1][1] * y + m[1][2], m[2][0] * x + m[2][1] * y + m[2][2]];
        let n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        [r[0] / n, r[1] / n, r[2] / n]
    }
    #[inline]
    pub fn sample(&self, u: f64, v: f64) -> Option<[f32; 2]> {
        let x = (u + 0.5).floor();
        let y = (v + 0.5).floor();
        if x < 0.0 || y < 0.0 || x >= self.w as f64 || y >= self.h as f64 {
            return None;
        }
        let s = self.data[y as usize * self.w + x as usize];
        (s[0] > 0.0).then_some(s)
    }
}

/// Raw EXR header attributes (name -> (type, bytes)) of the first part.
pub fn exr_header(path: &Path) -> Result<HashMap<String, (String, Vec<u8>)>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 1 << 16];
    let mut n = 0;
    loop {
        let r = f.read(&mut buf[n..])?;
        n += r;
        if r == 0 || n == buf.len() {
            break;
        }
    }
    buf.truncate(n);
    if buf.len() < 8 || buf[..4] != [0x76, 0x2f, 0x31, 0x01] {
        bail!("{} is not an OpenEXR file", path.display());
    }
    let mut i = 8;
    let mut out = HashMap::new();
    let cstr = |i: &mut usize| -> Result<String> {
        let s = *i;
        while *i < buf.len() && buf[*i] != 0 {
            *i += 1;
        }
        if *i >= buf.len() {
            bail!("truncated EXR header");
        }
        let t = String::from_utf8_lossy(&buf[s..*i]).into_owned();
        *i += 1;
        Ok(t)
    };
    loop {
        if i >= buf.len() {
            bail!("EXR header larger than 64 KB");
        }
        if buf[i] == 0 {
            break;
        }
        let name = cstr(&mut i)?;
        let ty = cstr(&mut i)?;
        if i + 4 > buf.len() {
            bail!("truncated EXR header");
        }
        let sz = i32::from_le_bytes(buf[i..i + 4].try_into().unwrap()) as usize;
        i += 4;
        if i + sz > buf.len() {
            bail!("EXR header larger than 64 KB");
        }
        out.insert(name, (ty, buf[i..i + sz].to_vec()));
        i += sz;
    }
    Ok(out)
}

fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn f32s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()
}
fn attr_f(h: &HashMap<String, (String, Vec<u8>)>, name: &str) -> Option<Vec<f64>> {
    let (ty, b) = h.get(name)?;
    Some(match ty.as_str() {
        "v3d" | "m33d" | "m44d" | "double" => f64s(b),
        "v3f" | "m33f" | "m44f" | "float" => f32s(b),
        "int" => b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        _ => return None,
    })
}

/// Read the single (first) channel of an EXR as f32.
pub fn read_channel(path: &Path) -> Result<(usize, usize, Vec<f32>)> {
    use exr::prelude::*;
    let img = read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_file(path)
        .with_context(|| format!("cannot read {}", path.display()))?;
    let size = img.layer_data.size;
    let ch = img.layer_data.channel_data.list.first().context("EXR without channel")?;
    let data: Vec<f32> = ch.sample_data.values_as_f32().collect();
    Ok((size.0, size.1, data))
}

pub struct Weighting {
    pub use_sim: bool,
}

/// Load a depth map (+ similarity map if present) and its camera.
/// Camera from the SfM (used when the depth map carries no AliceVision camera metadata):
/// world-to-camera rotation, centre, pinhole (fx, fy, cx, cy) at full resolution, full width.
pub struct SfmCam {
    pub r: [[f64; 3]; 3],
    pub c: [f64; 3],
    pub k: [f64; 4],
    pub width: f64,
}

fn inv3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (c, e) = ((i + 1) % 3, (i + 2) % 3);
            o[i][j] = (m[a][c] * m[b][e] - m[a][e] * m[b][c]) / d;
        }
    }
    o
}

pub fn load(folder: &Path, view_id: u32, wcfg: &Weighting, sfm_cam: Option<&SfmCam>) -> Result<Option<DepthMap>> {
    let dpath = folder.join(format!("{view_id}_depthMap.exr"));
    if !dpath.exists() {
        return Ok(None);
    }
    let h = exr_header(&dpath)?;
    let (w, hgt, depth) = read_channel(&dpath)?;
    let (c, ic, pm, ds) = match (attr_f(&h, "AliceVision:CArr"), attr_f(&h, "AliceVision:iCamArr"), attr_f(&h, "AliceVision:P")) {
        (Some(c), Some(ic), Some(pm)) if c.len() >= 3 && ic.len() >= 9 && pm.len() >= 12 => {
            // P is stored for the full-resolution image, iCamArr for the depth-map resolution
            let ds = attr_f(&h, "AliceVision:downscale").and_then(|v| v.first().copied()).unwrap_or(1.0).max(1.0);
            (c, ic, pm, ds)
        }
        _ => {
            let sc = sfm_cam.with_context(|| format!("{}: no AliceVision camera metadata and no SfM pose", dpath.display()))?;
            let s = w as f64 / sc.width;
            let k = [[sc.k[0] * s, 0.0, sc.k[2] * s], [0.0, sc.k[1] * s, sc.k[3] * s], [0.0, 0.0, 1.0]];
            let mut kr = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    kr[i][j] = (0..3).map(|l| k[i][l] * sc.r[l][j]).sum();
                }
            }
            let mut pm = vec![0.0; 16];
            for i in 0..3 {
                for j in 0..3 {
                    pm[i * 4 + j] = kr[i][j];
                }
                pm[i * 4 + 3] = -(0..3).map(|j| kr[i][j] * sc.c[j]).sum::<f64>();
            }
            let ik = inv3(kr);
            let ic: Vec<f64> = ik.iter().flatten().copied().collect();
            (sc.c.to_vec(), ic, pm, 1.0)
        }
    };
    let spath = folder.join(format!("{view_id}_simMap.exr"));
    let sim = if wcfg.use_sim && spath.exists() {
        match read_channel(&spath) {
            Ok((sw, sh, s)) if sw == w && sh == hgt => Some(s),
            _ => None,
        }
    } else {
        None
    };
    let data: Vec<[f32; 2]> = depth
        .iter()
        .enumerate()
        .map(|(i, &d)| {
            if !(d > 0.0) || !d.is_finite() {
                return [-1.0, 0.0];
            }
            // AliceVision similarity: -1 (best) .. 1 (worst); filtered maps keep good pixels.
            let wt = match &sim {
                Some(s) => {
                    let v = s[i];
                    if v.is_finite() { (0.25 + 0.75 * ((1.0 - v) * 0.5).clamp(0.0, 1.0)).max(0.05) } else { 0.25 }
                }
                None => 1.0,
            };
            [d, wt]
        })
        .collect();
    // Imath matrices are stored row-major: m[r][c] = bytes[r*4 + c]. AliceVision writes P / iCam
    // transposed (Imath row-vector convention); the orientation is resolved by consistency below.
    let m44 = |t: bool| -> [[f64; 4]; 3] {
        let mut p = [[0.0; 4]; 3];
        for r in 0..3 {
            for cc in 0..4 {
                p[r][cc] = if t { pm[cc * 4 + r] } else { pm[r * 4 + cc] } / if r < 2 { ds } else { 1.0 };
            }
        }
        p
    };
    let m33 = |t: bool| -> [[f64; 3]; 3] {
        let mut m = [[0.0; 3]; 3];
        for r in 0..3 {
            for cc in 0..3 {
                m[r][cc] = if t { ic[cc * 3 + r] } else { ic[r * 3 + cc] };
            }
        }
        m
    };
    let mut best: Option<(f64, DepthMap)> = None;
    for tp in [true, false] {
        for ti in [true, false] {
            let dm = DepthMap { view_id, w, h: hgt, data: Vec::new(), p: m44(tp), c: [c[0], c[1], c[2]], icam: m33(ti), focal: 1.0 };
            // reproject a few pixels: C + ray*1 -> P -> pixel
            let mut err = 0.0;
            for (x, y) in [(0.25, 0.25), (0.75, 0.3), (0.5, 0.5), (0.2, 0.8), (0.9, 0.9)] {
                let (px, py) = (x * w as f64, y * hgt as f64);
                let r = dm.ray(px, py);
                let pt = [dm.c[0] + r[0], dm.c[1] + r[1], dm.c[2] + r[2]];
                err += match dm.project(pt) {
                    Some((u, v, _)) => (u - px).abs() + (v - py).abs(),
                    None => 1e9,
                };
            }
            if best.as_ref().map(|b| err < b.0).unwrap_or(true) {
                best = Some((err, dm));
            }
        }
    }
    let (err, mut dm) = best.unwrap();
    if err > 5.0 {
        bail!("{}: inconsistent camera attributes (reprojection error {err:.2} px)", dpath.display());
    }
    // focal (pixels): |row0 of K| ~ distance between the projections of two neighbouring rays
    let (cx, cy) = (w as f64 * 0.5, hgt as f64 * 0.5);
    let r0 = dm.ray(cx, cy);
    let r1 = dm.ray(cx + 1.0, cy);
    let ang = (r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2]).clamp(-1.0, 1.0).acos();
    dm.focal = 1.0 / ang.max(1e-12);
    dm.data = data;
    Ok(Some(dm))
}
