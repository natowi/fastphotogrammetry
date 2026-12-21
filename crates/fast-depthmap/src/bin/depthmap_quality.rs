// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Quality report of a candidate depth map against a reference depth map
//! (e.g. the original AliceVision/Meshroom output).  Resolutions may differ;
//! the reference is sampled with nearest neighbour at the candidate pixel.
//!
//! usage: depthmap_quality <reference_depthMap.exr> <candidate_depthMap.exr>
//!
//! Reports valid-pixel rates, error statistics on commonly valid pixels,
//! the outlier rate (relative error > 1% / > 5%) and the local roughness
//! (mean absolute second difference, a proxy for "pock-marked" surfaces).
use anyhow::{Context, Result};
use exr::image::read::read_first_flat_layer_from_file;
use std::{env, path::Path};

fn load(path: &str) -> Result<(usize, usize, Vec<f32>)> {
    let image = read_first_flat_layer_from_file(Path::new(path)).with_context(|| format!("cannot read {path}"))?;
    let channel = image.layer_data.channel_data.list.first().context("no channel")?;
    Ok((image.layer_data.size.width(), image.layer_data.size.height(), channel.sample_data.values_as_f32().collect()))
}

fn roughness(w: usize, h: usize, d: &[f32]) -> f64 {
    let (mut sum, mut n) = (0.0f64, 0usize);
    for y in 1..h - 1 { for x in 1..w - 1 {
        let c = d[y * w + x]; let l = d[y * w + x - 1]; let r = d[y * w + x + 1]; let u = d[(y - 1) * w + x]; let b = d[(y + 1) * w + x];
        if c > 0.0 && l > 0.0 && r > 0.0 && u > 0.0 && b > 0.0 {
            let lap = ((l + r - 2.0 * c).abs() + (u + b - 2.0 * c).abs()) / c;
            if lap < 0.05 { sum += lap as f64; n += 1; }
        }
    }}
    sum / n.max(1) as f64
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let reference = args.next().context("usage: depthmap_quality <reference.exr> <candidate.exr>")?;
    let candidate = args.next().context("usage: depthmap_quality <reference.exr> <candidate.exr>")?;
    let (rw, rh, r) = load(&reference)?;
    let (cw, ch, c) = load(&candidate)?;
    let (mut both, mut only_ref, mut only_cand) = (0usize, 0usize, 0usize);
    let mut rel = Vec::new();
    let mut abs_sum = 0.0f64;
    for y in 0..ch { for x in 0..cw {
        let rx = ((x * rw) / cw).min(rw - 1); let ry = ((y * rh) / ch).min(rh - 1);
        let a = r[ry * rw + rx]; let b = c[y * cw + x];
        let (va, vb) = (a > 0.0 && a.is_finite(), b > 0.0 && b.is_finite());
        match (va, vb) {
            (true, true) => { both += 1; let e = (b - a).abs(); abs_sum += e as f64; rel.push(e / a); }
            (true, false) => only_ref += 1,
            (false, true) => only_cand += 1,
            _ => {}
        }
    }}
    rel.sort_by(f32::total_cmp);
    let pct = |p: f64| rel.get(((rel.len() as f64 - 1.0) * p).round() as usize).copied().unwrap_or(f32::NAN);
    let over = |t: f32| rel.iter().filter(|v| **v > t).count() as f64 / rel.len().max(1) as f64 * 100.0;
    let n = (cw * ch) as f64;
    println!("candidate {cw}x{ch}, reference {rw}x{rh}");
    println!("valid: reference {:.2}%  candidate {:.2}%  both {:.2}%  only_reference {:.2}%  only_candidate {:.2}%", (both + only_ref) as f64 / n * 100.0, (both + only_cand) as f64 / n * 100.0, both as f64 / n * 100.0, only_ref as f64 / n * 100.0, only_cand as f64 / n * 100.0);
    println!("error on common pixels: MAE {:.5}  median_rel {:.4}%  p90_rel {:.4}%  p99_rel {:.3}%", abs_sum / both.max(1) as f64, pct(0.5) * 100.0, pct(0.9) * 100.0, pct(0.99) * 100.0);
    println!("outliers: rel>1% {:.3}%  rel>5% {:.3}%  rel>20% {:.3}%", over(0.01), over(0.05), over(0.20));
    if let Some(png) = args.next() {
        // Side-by-side visualisation: reference | candidate | relative error.
        let lo = 0.0f32; let hi = r.iter().copied().filter(|v| *v > 0.0).fold(0.0f32, f32::max);
        let mut img = image::RgbImage::new(cw as u32 * 3, ch as u32);
        for y in 0..ch { for x in 0..cw {
            let rx = ((x * rw) / cw).min(rw - 1); let ry = ((y * rh) / ch).min(rh - 1);
            let a = r[ry * rw + rx]; let b = c[y * cw + x];
            let g = |v: f32| if v > 0.0 { let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0); image::Rgb([(255.0 * t) as u8, (255.0 * (1.0 - (2.0 * t - 1.0).abs())) as u8, (255.0 * (1.0 - t)) as u8]) } else { image::Rgb([0, 0, 0]) };
            img.put_pixel(x as u32, y as u32, g(a));
            img.put_pixel((cw + x) as u32, y as u32, g(b));
            let e = if a > 0.0 && b > 0.0 { ((b - a).abs() / a / 0.05).min(1.0) } else { -1.0 };
            img.put_pixel((2 * cw + x) as u32, y as u32, if e < 0.0 { image::Rgb([40, 40, 40]) } else { image::Rgb([(255.0 * e) as u8, (255.0 * (1.0 - e)) as u8, 0]) });
        }}
        img.save(&png)?;
    }
    println!("roughness (mean |laplacian|/depth): reference {:.6}  candidate {:.6}", roughness(rw, rh, &r), roughness(cw, ch, &c));
    Ok(())
}
