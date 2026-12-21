// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Structure colours (AliceVision sfmEngine.colorize / computeStructureColor).
//!
//! Every landmark takes the colour of its observation in one image; images are chosen greedily
//! (most observations first) so each image is decoded at most once.
//! Decoders, in order:
//!   1. image crate: JPEG, PNG, TIFF, EXR (the AliceVision image file types)
//!   2. native RAW (rawloader: CR2, NEF, ARW, DNG, ORF, RW2, RAF, PEF, SRW, ... ):
//!      local CFA demosaic at the feature, white balance, camera->sRGB matrix, sRGB gamma
//!   3. remaining images (e.g. WebP, BMP, HEIC/HEIF, CR3): aliceVision_sfmColorizing (Meshroom's own
//!      tool, next to this exe or in ALICEVISION_BIN / PATH) on a temporary SfMData.

use crate::io::{self, Landmark, View};
use crate::log;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const RAW_EXT: &[&str] = &[
    "cr2", "crw", "nef", "nrw", "arw", "srf", "sr2", "dng", "orf", "rw2", "raf", "pef", "srw", "3fr", "erf", "kdc", "dcs", "dcr", "mef", "mos", "mrw", "iiq", "rwl", "ari",
];

/// Returns the number of landmarks that could not be coloured natively and were handed to the
/// external colorizer (or left white if that failed).
pub fn compute_colors(views: &[View], lms: &mut [Landmark], fallback: Option<FallbackCtx>) -> usize {
    let mut count: HashMap<usize, usize> = HashMap::new();
    for l in lms.iter() {
        for o in &l.obs {
            *count.entry(o.0).or_default() += 1;
        }
    }
    let mut by_view: HashMap<usize, Vec<(usize, [f32; 3])>> = HashMap::new();
    for (i, l) in lms.iter().enumerate() {
        let Some(best) = l.obs.iter().max_by_key(|o| (count.get(&o.0).copied().unwrap_or(0), std::cmp::Reverse(o.0))) else { continue };
        by_view.entry(best.0).or_default().push((i, best.2));
    }
    let jobs: Vec<(usize, Vec<(usize, [f32; 3])>)> = by_view.into_iter().collect();
    let colors: Vec<Result<Vec<(usize, [u8; 3])>, String>> = jobs.par_iter().map(|(v, pts)| sample_view(&views[*v], pts)).collect();
    let mut failed_views = Vec::new();
    let mut failed_lms = Vec::new();
    for ((v, pts), r) in jobs.iter().zip(colors) {
        match r {
            Ok(list) => {
                for (i, c) in list {
                    lms[i].color = c;
                }
            }
            Err(e) => {
                failed_views.push((*v, e));
                failed_lms.extend(pts.iter().map(|p| p.0));
            }
        }
    }
    if failed_lms.is_empty() {
        return 0;
    }
    for (v, e) in failed_views.iter().take(3) {
        log::warn(&format!("native decoder cannot read {} ({e})", views[*v].path));
    }
    if failed_views.len() > 3 {
        log::warn(&format!("... and {} more image(s) not readable natively", failed_views.len() - 3));
    }
    match fallback {
        Some(ctx) => match external_colorize(&ctx, lms, &failed_lms) {
            Ok(n) => log::info(&format!("aliceVision_sfmColorizing coloured {n} landmarks of {} unsupported image(s)", failed_views.len())),
            Err(e) => log::warn(&format!("external colorizing failed: {e:#}; {} landmarks stay white", failed_lms.len())),
        },
        None => log::warn(&format!("{} landmarks stay white", failed_lms.len())),
    }
    failed_lms.len()
}

fn sample_view(view: &View, pts: &[(usize, [f32; 3])]) -> Result<Vec<(usize, [u8; 3])>, String> {
    let ext = Path::new(&view.path).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if RAW_EXT.contains(&ext.as_str()) {
        return sample_raw(view, pts);
    }
    match image::ImageReader::open(&view.path).and_then(|r| r.with_guessed_format()).map_err(|e| e.to_string())?.decode() {
        Ok(img) => {
            let img = img.to_rgb8();
            let (w, h) = img.dimensions();
            // features are in the coordinates of the (possibly differently sized) view
            let sx = w as f32 / view.width.max(1) as f32;
            let sy = h as f32 / view.height.max(1) as f32;
            Ok(pts
                .iter()
                .map(|(i, p)| {
                    let x = ((p[0] * sx).round() as i64).clamp(0, w as i64 - 1) as u32;
                    let y = ((p[1] * sy).round() as i64).clamp(0, h as i64 - 1) as u32;
                    (*i, img.get_pixel(x, y).0)
                })
                .collect())
        }
        Err(e) => {
            // unknown extension but maybe a RAW container
            sample_raw(view, pts).map_err(|e2| format!("{e}; raw: {e2}"))
        }
    }
}

/// Native RAW colour sampling: average of each CFA colour in a 4x4 neighbourhood of the
/// feature (local demosaic), black/white level normalisation, as-shot white balance,
/// camera -> linear sRGB (from the camera's XYZ->cam matrix) and sRGB transfer curve.
fn sample_raw(view: &View, pts: &[(usize, [f32; 3])]) -> Result<Vec<(usize, [u8; 3])>, String> {
    let raw = rawloader::decode_file(&view.path).map_err(|e| e.to_string())?;
    let (rw, rh) = (raw.width, raw.height);
    let crop = raw.crops; // top, right, bottom, left
    let aw = rw.saturating_sub(crop[1] + crop[3]).max(1);
    let ah = rh.saturating_sub(crop[0] + crop[2]).max(1);
    // features are in the (unrotated) sensor frame as read by AliceVision
    let (vw, vh) = (view.width, view.height);
    let sx = aw as f64 / vw.max(1) as f64;
    let sy = ah as f64 / vh.max(1) as f64;
    let get = |x: usize, y: usize, c: usize| -> f32 {
        match &raw.data {
            rawloader::RawImageData::Integer(d) => d[(y * rw + x) * raw.cpp + c] as f32,
            rawloader::RawImageData::Float(d) => d[(y * rw + x) * raw.cpp + c],
        }
    };
    let wb = {
        let g = if raw.wb_coeffs[1].is_finite() && raw.wb_coeffs[1] > 0.0 { raw.wb_coeffs[1] } else { 1.0 };
        let f = |x: f32| if x.is_finite() && x > 0.0 { x / g } else { 1.0 };
        [f(raw.wb_coeffs[0]), 1.0, f(raw.wb_coeffs[2]), f(if raw.wb_coeffs[3].is_finite() && raw.wb_coeffs[3] > 0.0 { raw.wb_coeffs[3] } else { raw.wb_coeffs[1] })]
    };
    let cam_to_srgb = cam_to_srgb(&raw.xyz_to_cam);
    let to8 = |v: f32| -> u8 {
        let v = v.clamp(0.0, 1.0);
        let s = if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
    };
    Ok(pts
        .iter()
        .map(|(i, p)| {
            let (fx, fy) = (p[0] as f64, p[1] as f64);
            let cx = ((fx * sx) as i64 + crop[3] as i64).clamp(0, rw as i64 - 1) as usize;
            let cy = ((fy * sy) as i64 + crop[0] as i64).clamp(0, rh as i64 - 1) as usize;
            let mut sum = [0.0f32; 4];
            let mut n = [0u32; 4];
            let x0 = cx.saturating_sub(1).min(rw.saturating_sub(4));
            let y0 = cy.saturating_sub(1).min(rh.saturating_sub(4));
            if raw.cpp >= 3 {
                for c in 0..3 {
                    sum[c] = get(cx, cy, c);
                    n[c] = 1;
                }
            } else {
                for y in y0..(y0 + 4).min(rh) {
                    for x in x0..(x0 + 4).min(rw) {
                        let c = raw.cfa.color_at(y, x).min(3);
                        sum[c] += get(x, y, 0);
                        n[c] += 1;
                    }
                }
            }
            let mut cam = [0.0f32; 3];
            for c in 0..4 {
                if n[c] == 0 {
                    continue;
                }
                let black = raw.blacklevels[c] as f32;
                let white = (raw.whitelevels[c] as f32).max(black + 1.0);
                let v = ((sum[c] / n[c] as f32 - black) / (white - black)).max(0.0) * wb[c];
                let ch = if c == 3 { 1 } else { c };
                if c == 3 && n[1] > 0 {
                    cam[1] = 0.5 * (cam[1] + v);
                } else {
                    cam[ch] = v;
                }
            }
            let rgb = match cam_to_srgb {
                Some(m) => [0, 1, 2].map(|r| m[r][0] * cam[0] + m[r][1] * cam[1] + m[r][2] * cam[2]),
                None => cam,
            };
            (*i, [to8(rgb[0]), to8(rgb[1]), to8(rgb[2])])
        })
        .collect())
}

/// cam->sRGB = inverse(xyz_to_cam * srgb_to_xyz) with rows normalised so white stays white
/// (dcraw convention).
fn cam_to_srgb(xyz_to_cam: &[[f32; 3]; 4]) -> Option<[[f32; 3]; 3]> {
    const SRGB_TO_XYZ: [[f64; 3]; 3] = [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]];
    let mut m = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = (0..3).map(|k| xyz_to_cam[r][k] as f64 * SRGB_TO_XYZ[k][c]).sum();
        }
        let s: f64 = m[r].iter().sum();
        if s.abs() < 1e-9 {
            return None;
        }
        for c in 0..3 {
            m[r][c] /= s;
        }
    }
    let inv = crate::linalg::inv3(&m)?;
    Some(inv.map(|r| r.map(|x| x as f32)))
}

pub struct FallbackCtx<'a> {
    pub input: &'a io::SfmInput,
    pub intrinsics: &'a [crate::camera::Intrinsic],
    pub poses: &'a [io::OutputPose],
    pub resection_ids: &'a HashMap<usize, u32>,
    pub desc_types: &'a [String],
    pub tmp_dir: PathBuf,
}

fn find_colorizer() -> Option<PathBuf> {
    let name = if cfg!(windows) { "aliceVision_sfmColorizing.exe" } else { "aliceVision_sfmColorizing" };
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            dirs.push(d.to_path_buf());
        }
    }
    if let Some(d) = std::env::var_os("ALICEVISION_BIN") {
        dirs.push(PathBuf::from(d));
    }
    if let Some(p) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&p));
    }
    dirs.into_iter().map(|d| d.join(name)).find(|p| p.is_file())
}

fn external_colorize(ctx: &FallbackCtx, lms: &mut [Landmark], which: &[usize]) -> anyhow::Result<usize> {
    use anyhow::Context;
    let exe = find_colorizer().context("aliceVision_sfmColorizing not found (next to the exe, ALICEVISION_BIN or PATH)")?;
    std::fs::create_dir_all(&ctx.tmp_dir).ok();
    let tin = ctx.tmp_dir.join("colorize_in.sfm");
    let tout = ctx.tmp_dir.join("colorize_out.sfm");
    let subset: Vec<Landmark> = which.iter().map(|&i| lms[i].clone()).collect();
    io::write_sfm(&tin, ctx.input, ctx.intrinsics, ctx.poses, ctx.resection_ids, Some((&subset, ctx.desc_types)), &[], &[])?;
    let st = std::process::Command::new(&exe).arg("--input").arg(&tin).arg("--output").arg(&tout).arg("--verboseLevel").arg("warning").status().with_context(|| format!("cannot start {}", exe.display()))?;
    anyhow::ensure!(st.success(), "{} exited with {st}", exe.display());
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tout)?)?;
    let mut n = 0;
    for s in v.get("structure").and_then(|s| s.as_array()).into_iter().flatten() {
        let id: usize = s.get("landmarkId").and_then(|x| x.as_str().and_then(|t| t.parse().ok()).or_else(|| x.as_u64().map(|u| u as usize))).unwrap_or(usize::MAX);
        let Some(c) = s.get("color").and_then(|c| c.as_array()) else { continue };
        let ch = |k: usize| c.get(k).and_then(|x| x.as_str().and_then(|t| t.parse::<u8>().ok()).or_else(|| x.as_u64().map(|u| u.min(255) as u8))).unwrap_or(255);
        if let Some(&li) = which.get(id) {
            lms[li].color = [ch(0), ch(1), ch(2)];
            n += 1;
        }
    }
    std::fs::remove_file(&tin).ok();
    std::fs::remove_file(&tout).ok();
    Ok(n)
}
