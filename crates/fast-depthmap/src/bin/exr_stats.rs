// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use anyhow::{Context, Result};
use exr::image::{read::read_first_flat_layer_from_file, FlatSamples};
use std::{env, path::Path};

fn main() -> Result<()> {
    let path = env::args().nth(1).context("usage: exr-stats <map.exr>")?;
    let image = read_first_flat_layer_from_file(Path::new(&path))?;
    let channel = image.layer_data.channel_data.list.first().context("no channel")?;
    let values: Vec<f32> = match &channel.sample_data { FlatSamples::F16(_) | FlatSamples::F32(_) | FlatSamples::U32(_) => channel.sample_data.values_as_f32().collect() };
    println!("header display={:?} layer_position={:?} screen_center={:?} screen_width={} line_order={:?} blocks={:?}", image.attributes.display_window, image.layer_data.attributes.layer_position, image.layer_data.attributes.screen_window_center, image.layer_data.attributes.screen_window_width, image.layer_data.encoding.line_order, image.layer_data.encoding.blocks);
    let mut finite = values.iter().copied().filter(|v| v.is_finite()).collect::<Vec<_>>();
    finite.sort_by(f32::total_cmp);
    let zero = finite.iter().filter(|v| **v == 0.0).count();
    let positive = finite.iter().filter(|v| **v > 0.0).count();
    let negative = finite.iter().filter(|v| **v < 0.0).count();
    println!("size={}x{} finite={} negative={} zero={} positive={} min={} max={} mean={}", image.layer_data.size.width(), image.layer_data.size.height(), finite.len(), negative, zero, positive, finite.first().unwrap_or(&f32::NAN), finite.last().unwrap_or(&f32::NAN), finite.iter().sum::<f32>() / finite.len().max(1) as f32);
    Ok(())
}
