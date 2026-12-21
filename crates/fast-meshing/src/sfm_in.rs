// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! SfMData input for fast_meshing: JSON directly, Alembic via aliceVision_convertSfMFormat
//! (views / intrinsics / poses) plus native Ogawa reading of the landmarks (space estimation).

use crate::io::{read_sfm, SfmInput};
use crate::log;
use crate::ogawa::{Child, Group, OgawaFile};
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub struct SfmLandmark {
    pub x: [f64; 3],
    pub views: Vec<u32>,
}

fn alicevision_bin() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(b) = std::env::var("ALICEVISION_BIN") {
        v.push(PathBuf::from(b));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            v.push(d.to_path_buf());
        }
    }
    v
}

fn convert_tool() -> Option<PathBuf> {
    for d in alicevision_bin() {
        for n in ["aliceVision_convertSfMFormat.exe", "aliceVision_convertSfMFormat"] {
            let p = d.join(n);
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}

/// Load views / intrinsics / poses (and the landmarks for space estimation).
pub fn load(input: &Path, tmp_dir: &Path) -> Result<(SfmInput, Vec<SfmLandmark>)> {
    let ext = input.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "sfm" || ext == "json" {
        let sfm = read_sfm(input)?;
        let text = std::fs::read_to_string(input)?;
        let root: Value = serde_json::from_str(&text)?;
        let mut lms = json_landmarks(&root);
        if lms.is_empty() {
            // validation helper: landmarks from a separate Alembic file
            if let Ok(p) = std::env::var("FAST_MESHING_SFM_LANDMARKS") {
                lms = abc_landmarks(Path::new(&p))?;
            }
        }
        return Ok((sfm, lms));
    }
    if ext != "abc" {
        bail!("unsupported SfMData format: {}", input.display());
    }
    let tool = convert_tool().context("aliceVision_convertSfMFormat not found (set ALICEVISION_BIN to the AliceVision bin folder)")?;
    let tmp = tmp_dir.join("meshing_native_tmp_input.sfm");
    let mut run = |extra: &[&str]| -> Result<bool> {
        let mut cmd = std::process::Command::new(&tool);
        cmd.arg("--input").arg(input).arg("--output").arg(&tmp).args(extra).arg("--verboseLevel").arg("error");
        let out = cmd.output().with_context(|| format!("cannot run {}", tool.display()))?;
        Ok(out.status.success() && tmp.exists())
    };
    let t0 = std::time::Instant::now();
    if !run(&["--structure", "0", "--observations", "0"])? && !run(&[])? {
        bail!("aliceVision_convertSfMFormat failed to convert {}", input.display());
    }
    log::info(&format!("SfMData converted (views/intrinsics/poses) in {:.2} s", t0.elapsed().as_secs_f64()));
    let sfm = read_sfm(&tmp);
    if std::env::var("FAST_MESHING_KEEP_TMP").as_deref() != Ok("1") {
        let _ = std::fs::remove_file(&tmp);
    }
    let sfm = sfm?;
    let lms = match abc_landmarks(input) {
        Ok(l) => l,
        Err(e) => {
            log::warn(&format!("cannot read SfM landmarks from {}: {e:#}", input.display()));
            Vec::new()
        }
    };
    Ok((sfm, lms))
}

fn json_landmarks(root: &Value) -> Vec<SfmLandmark> {
    let num = |v: &Value| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok()));
    let mut out = Vec::new();
    for l in root.get("structure").and_then(|s| s.as_array()).into_iter().flatten() {
        let x: Vec<f64> = l.get("X").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(num).collect()).unwrap_or_default();
        if x.len() != 3 {
            continue;
        }
        let views = l
            .get("observations")
            .and_then(|o| o.as_array())
            .map(|a| a.iter().filter_map(|o| o.get("observationId").and_then(num)).map(|v| v as u32).collect())
            .unwrap_or_default();
        out.push(SfmLandmark { x: [x[0], x[1], x[2]], views });
    }
    out
}

fn arr_u32(g: &Group<'_>, name: &str) -> Option<Vec<u32>> {
    let (b, _) = g.array_property(name).ok().flatten()?;
    Some(b.chunks_exact(4).map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect())
}

/// Landmarks (position + observing view ids) from an AliceVision Alembic SfMData.
pub fn abc_landmarks(path: &Path) -> Result<Vec<SfmLandmark>> {
    let archive = OgawaFile::open(path)?;
    let mut out = Vec::new();
    let mut visited = HashSet::new();
    walk(&archive, archive.root(), &mut out, &mut visited)?;
    Ok(out)
}

fn walk<'a>(archive: &'a OgawaFile, group: Group<'a>, out: &mut Vec<SfmLandmark>, visited: &mut HashSet<u64>) -> Result<()> {
    if !visited.insert(group.offset()) {
        return Ok(());
    }
    let headers = group.property_headers().unwrap_or_default();
    let children = group.children()?;
    if headers.iter().any(|h| h.name == "P") && headers.iter().any(|h| h.name == ".pointIds") {
        let mut vis: Option<(Vec<u32>, Vec<u32>)> = None;
        for c in &children {
            if let Child::Group(o) = c {
                let g = archive.group(*o);
                if let (Some(sz), Some(ids)) = (arr_u32(&g, "mvg_visibilitySize"), arr_u32(&g, "mvg_visibilityViewId")) {
                    vis = Some((sz, ids));
                }
            }
        }
        if let Ok(Some((bytes, _))) = group.array_property("P") {
            let mut cursor = 0usize;
            for (i, xyz) in bytes.chunks_exact(12).enumerate() {
                let f = |k: usize| f32::from_le_bytes(xyz[k * 4..k * 4 + 4].try_into().unwrap()) as f64;
                // Alembic graphics frame -> AliceVision frame: diag(1,-1,-1)
                let x = [f(0), -f(1), -f(2)];
                let views = match &vis {
                    Some((sz, ids)) => {
                        let n = sz.get(i).copied().unwrap_or(0) as usize;
                        let v = ids.get(cursor..(cursor + n).min(ids.len())).map(|s| s.to_vec()).unwrap_or_default();
                        cursor += n;
                        v
                    }
                    None => Vec::new(),
                };
                if x.iter().all(|v| v.is_finite()) {
                    out.push(SfmLandmark { x, views });
                }
            }
        }
    }
    for c in children {
        if let Child::Group(o) = c {
            walk(archive, archive.group(o), out, visited)?;
        }
    }
    Ok(())
}
