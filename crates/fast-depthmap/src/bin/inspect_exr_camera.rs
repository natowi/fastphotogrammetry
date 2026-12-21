// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use anyhow::{bail, Context, Result};
use exr::{image::read::read_first_flat_layer_from_file, meta::attribute::AttributeValue};
use std::{env, path::Path};

fn main() -> Result<()> {
    let path = env::args().nth(1).context("usage: inspect-exr-camera <prepared.exr>")?;
    let image = read_first_flat_layer_from_file(Path::new(&path)).with_context(|| format!("reading {path}"))?;
    let mut found = false;
    for (name, value) in image.attributes.other.iter().chain(image.layer_data.attributes.other.iter()) {
        let name = name.to_string();
        if name.starts_with("AliceVision:") {
            println!("{name}: {value:?}");
        }
        if name == "AliceVision:P" || name == "AliceVision:K" || name == "AliceVision:R" || name == "AliceVision:t" {
            match value {
                AttributeValue::Matrix4x4(matrix) => { println!("projection_row_major={matrix:?}"); found = true; }
                AttributeValue::Custom { bytes, .. } if bytes.len() >= 16 * 8 => {
                    let values = bytes.chunks_exact(8).take(16).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
                    println!("{name}_f64={values:?}");
                    found |= name == "AliceVision:P";
                }
                AttributeValue::Custom { bytes, .. } if bytes.len() >= 9 * 8 => {
                    let values = bytes.chunks_exact(8).take(9).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
                    println!("{name}_f64={values:?}");
                    found |= name == "AliceVision:P";
                }
                AttributeValue::Custom { bytes, .. } if bytes.len() >= 3 * 8 => {
                    let values = bytes.chunks_exact(8).take(3).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
                    println!("{name}_f64={values:?}");
                }
                _ => {}
            }
        }
    }
    if !found {
        bail!("AliceVision:P metadata not found in {path}");
    }
    println!("layer_size={}x{} display_window={:?} layer_position={:?}", image.layer_data.size.width(), image.layer_data.size.height(), image.attributes.display_window, image.layer_data.attributes.layer_position);
    Ok(())
}
