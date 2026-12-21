// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use anyhow::{bail, Context, Result};
use exr::image::{read::read_first_flat_layer_from_file, FlatSamples};
use std::{env, path::Path};

#[derive(Debug)]
struct Map {
    width: usize,
    height: usize,
    values: Vec<f32>,
}

fn read_map(path: &Path) -> Result<Map> {
    let image = read_first_flat_layer_from_file(path)
        .with_context(|| format!("reading EXR {}", path.display()))?;
    let channel = image
        .layer_data
        .channel_data
        .list
        .first()
        .context("EXR contains no channels")?;
    let values: Vec<f32> = match &channel.sample_data {
        FlatSamples::F16(_) | FlatSamples::F32(_) | FlatSamples::U32(_) => {
            channel.sample_data.values_as_f32().collect()
        }
    };
    let width = image.layer_data.size.width();
    let height = image.layer_data.size.height();
    if values.len() != width * height {
        bail!("{}: {} samples for {}x{} image", path.display(), values.len(), width, height);
    }
    Ok(Map { width, height, values })
}

fn stats(map: &Map) -> (usize, f32, f32, f32, f32) {
    let mut finite: Vec<f32> = map.values.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
    finite.sort_by(|a, b| a.total_cmp(b));
    if finite.is_empty() {
        return (0, f32::NAN, f32::NAN, f32::NAN, f32::NAN);
    }
    let sum: f32 = finite.iter().sum();
    let median = finite[finite.len() / 2];
    (finite.len(), finite[0], finite[finite.len() - 1], sum / finite.len() as f32, median)
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 2 {
        bail!("usage: depthmap-benchmark <reference_depth.exr> <candidate_depth.exr>");
    }
    let reference = read_map(Path::new(&args[0]))?;
    let candidate = read_map(Path::new(&args[1]))?;
    let rs = stats(&reference);
    let cs = stats(&candidate);
    println!("reference: {}x{} valid={} min={:.6} max={:.6} mean={:.6} median={:.6}", reference.width, reference.height, rs.0, rs.1, rs.2, rs.3, rs.4);
    println!("candidate: {}x{} valid={} min={:.6} max={:.6} mean={:.6} median={:.6}", candidate.width, candidate.height, cs.0, cs.1, cs.2, cs.3, cs.4);
    if reference.width != candidate.width || reference.height != candidate.height {
        println!("comparison: dimension mismatch; pixelwise metrics intentionally not reported");
        return Ok(());
    }
    let mut invalid_bbox = (candidate.width, candidate.height, 0usize, 0usize);
    let mut invalid = 0usize;
    let mut max_invalid_row = 0usize;
    let mut row_counts = vec![0usize; candidate.height];
    let mut col_counts = vec![0usize; candidate.width];
    for y in 0..candidate.height {
        let mut row_invalid = 0usize;
        for x in 0..candidate.width {
            let value = candidate.values[y * candidate.width + x];
            if !(value.is_finite() && value > 0.0) {
                invalid += 1;
                row_invalid += 1;
                row_counts[y] += 1;
                col_counts[x] += 1;
                invalid_bbox.0 = invalid_bbox.0.min(x);
                invalid_bbox.1 = invalid_bbox.1.min(y);
                invalid_bbox.2 = invalid_bbox.2.max(x);
                invalid_bbox.3 = invalid_bbox.3.max(y);
            }
        }
        max_invalid_row = max_invalid_row.max(row_invalid);
    }
    println!("candidate_invalid: count={} bbox={}..{} x {}..{} max_invalid_in_row={}", invalid, invalid_bbox.0, invalid_bbox.2, invalid_bbox.1, invalid_bbox.3, max_invalid_row);
    let full_invalid_rows: Vec<usize> = row_counts.iter().enumerate().filter_map(|(y, count)| (*count == candidate.width).then_some(y)).collect();
    let full_invalid_cols: Vec<usize> = col_counts.iter().enumerate().filter_map(|(x, count)| (*count == candidate.height).then_some(x)).collect();
    println!("candidate_invalid_full_rows={:?} candidate_invalid_full_cols={:?}", full_invalid_rows, full_invalid_cols);
    let reference_invalid = reference.values.iter().filter(|v| !(v.is_finite() && **v > 0.0)).count();
    let reference_full_invalid_rows: Vec<usize> = (0..reference.height).filter(|y| (0..reference.width).all(|x| !(reference.values[y * reference.width + x].is_finite() && reference.values[y * reference.width + x] > 0.0))).collect();
    println!("reference_invalid: count={} full_invalid_rows={:?}", reference_invalid, reference_full_invalid_rows);
    let mut n = 0usize;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut sum_rel = 0.0f64;
    for (r, c) in reference.values.iter().zip(&candidate.values) {
        if r.is_finite() && *r > 0.0 && c.is_finite() && *c > 0.0 {
            let d = (*r as f64 - *c as f64).abs();
            sum_abs += d;
            sum_sq += d * d;
            sum_rel += d / (*r as f64).max(1e-6);
            n += 1;
        }
    }
    if n > 0 {
        println!("comparison: overlap={} MAE={:.6} RMSE={:.6} relative_MAE={:.6}", n, sum_abs / n as f64, (sum_sq / n as f64).sqrt(), sum_rel / n as f64);
    } else {
        println!("comparison: no overlapping valid pixels");
    }
    Ok(())
}
