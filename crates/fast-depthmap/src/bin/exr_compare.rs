// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use anyhow::{Context, Result};
use exr::image::{read::read_first_flat_layer_from_file, FlatSamples};
use std::{env, path::Path};

fn values(path: &str) -> Result<(usize, usize, Vec<f32>)> {
    let image = read_first_flat_layer_from_file(Path::new(path))?;
    let channel = image.layer_data.channel_data.list.first().context("no channel")?;
    let values = match &channel.sample_data {
        FlatSamples::F16(_) | FlatSamples::F32(_) | FlatSamples::U32(_) => channel.sample_data.values_as_f32().collect(),
    };
    Ok((image.layer_data.size.width(), image.layer_data.size.height(), values))
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let left = args.next().context("usage: exr_compare <left.exr> <right.exr>")?;
    let right = args.next().context("usage: exr_compare <left.exr> <right.exr>")?;
    let (lw, lh, a) = values(&left)?;
    let (rw, rh, b) = values(&right)?;
    if (lw, lh) != (rw, rh) || a.len() != b.len() { anyhow::bail!("dimension mismatch: {lw}x{lh} vs {rw}x{rh}"); }
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut different = 0usize;
    let mut over_1e4 = 0usize;
    let mut over_1e3 = 0usize;
    for (x, y) in a.iter().zip(&b) {
        let diff = (x - y).abs();
        max_abs = max_abs.max(diff);
        sum_abs += diff as f64;
        if diff > 0.0 { different += 1; }
        if diff > 1e-4 { over_1e4 += 1; }
        if diff > 1e-3 { over_1e3 += 1; }
    }
    println!("size={}x{} pixels={} different={} over_1e-4={} over_1e-3={} max_abs={} mean_abs={}", lw, lh, a.len(), different, over_1e4, over_1e3, max_abs, sum_abs / a.len().max(1) as f64);
    Ok(())
}
