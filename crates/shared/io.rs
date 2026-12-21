// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! AliceVision file formats: SfMData JSON (.sfm/.json), features (.feat), matches (.matches.txt).

use crate::camera::{Distortion, Intrinsic, Model, UndistKind, Undistortion};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct View {
    pub id: u32,
    pub pose_id: u32,
    pub intrinsic_id: u32,
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub json: Value,
}

#[allow(dead_code)]
pub struct SfmInput {
    pub version: Value,
    pub views: Vec<View>,
    pub intrinsics: Vec<Intrinsic>,
    pub features_folders: Vec<PathBuf>,
    pub matches_folders: Vec<PathBuf>,
    /// Existing poses (view id -> (R, center)) from the input file, if any.
    pub poses: HashMap<u32, ([[f64; 3]; 3], [f64; 3], bool)>,
    pub rigs: Option<Value>,
}

fn s2f(v: &Value) -> Option<f64> {
    match v {
        Value::String(s) => s.trim().parse().ok(),
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}
fn s2u(v: &Value) -> Option<u32> {
    match v {
        Value::String(s) => s.trim().parse::<u64>().ok().map(|x| x as u32),
        Value::Number(n) => n.as_u64().map(|x| x as u32),
        _ => None,
    }
}
fn s2b(v: Option<&Value>) -> bool {
    match v {
        Some(Value::String(s)) => matches!(s.to_ascii_lowercase().as_str(), "true" | "1"),
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
        _ => false,
    }
}
fn arr_f(v: Option<&Value>) -> Vec<f64> {
    v.and_then(|x| x.as_array()).map(|a| a.iter().filter_map(s2f).collect()).unwrap_or_default()
}
pub fn fstr(x: f64) -> Value {
    Value::String(format!("{}", x))
}

pub fn read_sfm(path: &Path) -> Result<SfmInput> {
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read SfMData {}", path.display()))?;
    let root: Value = serde_json::from_str(&text).with_context(|| format!("invalid SfMData JSON {}", path.display()))?;
    let base = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let mut views = Vec::new();
    for v in root.get("views").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
        let id = v.get("viewId").and_then(s2u).context("view without viewId")?;
        views.push(View {
            id,
            pose_id: v.get("poseId").and_then(s2u).unwrap_or(id),
            intrinsic_id: v.get("intrinsicId").and_then(s2u).unwrap_or(u32::MAX),
            path: v.get("path").and_then(|p| p.as_str()).unwrap_or("").to_string(),
            width: v.get("width").and_then(s2u).unwrap_or(0),
            height: v.get("height").and_then(s2u).unwrap_or(0),
            json: v,
        });
    }
    let mut intrinsics = Vec::new();
    for k in root.get("intrinsics").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
        let id = k.get("intrinsicId").and_then(s2u).context("intrinsic without id")?;
        let ty = k.get("type").and_then(|t| t.as_str()).unwrap_or("pinhole").to_ascii_lowercase();
        // camera family + (compatibility) distortion / undistortion, as AliceVision
        // EINTRINSIC_stringToEnum / compatibilityStringToEnums
        let (family, compat_dist, compat_undist) = match ty.as_str() {
            "pinhole" => ("pinhole", "none", "none"),
            "equidistant" => ("equidistant", "none", "none"),
            "equirectangular" => ("equirectangular", "none", "none"),
            "radial1" => ("pinhole", "radialk1", "none"),
            "radial3" => ("pinhole", "radialk3", "none"),
            "radial3pt" => ("pinhole", "radialk3pt", "none"),
            "brown" => ("pinhole", "brown", "none"),
            "fisheye4" => ("pinhole", "fisheye", "none"),
            "fisheye1" => ("pinhole", "fisheye1", "none"),
            "3deanamorphic4" => ("pinhole", "none", "3deanamorphic4"),
            "equidistant_r3" => ("equidistant", "radialk3pt", "none"),
            other => bail!("intrinsic {id}: unknown camera type '{other}'"),
        };
        let dist_name = k.get("distortionType").and_then(|t| t.as_str()).map(|s| s.to_ascii_lowercase()).unwrap_or_else(|| compat_dist.to_string());
        let undist_name = k.get("undistortionType").and_then(|t| t.as_str()).map(|s| s.to_ascii_lowercase()).unwrap_or_else(|| compat_undist.to_string());
        let dist = Distortion::parse(&dist_name).with_context(|| format!("intrinsic {id}: unknown distortion '{dist_name}'"))?;
        let undist_kind = UndistKind::parse(&undist_name).with_context(|| format!("intrinsic {id}: unknown undistortion '{undist_name}'"))?;
        let dist = if family == "equirectangular" { Distortion::None } else { dist };
        let width = k.get("width").and_then(s2u).unwrap_or(0);
        let height = k.get("height").and_then(s2u).unwrap_or(0);
        let sensor_width = k.get("sensorWidth").and_then(s2f).unwrap_or(36.0);
        let sensor_height = k.get("sensorHeight").and_then(s2f).unwrap_or(24.0);
        let fmm = k.get("focalLength").and_then(s2f).unwrap_or(-1.0);
        let pixel_ratio = k.get("pixelRatio").and_then(s2f).unwrap_or(1.0);
        let mut pp = arr_f(k.get("principalPoint"));
        if pp.len() != 2 {
            pp = vec![0.0, 0.0];
        }
        // AliceVision < 1.2.? stored the absolute principal point; the current one stores the offset.
        let version = arr_f(root.get("version"));
        let ver = (version.first().copied().unwrap_or(1.0), version.get(1).copied().unwrap_or(2.0), version.get(2).copied().unwrap_or(12.0));
        if ver < (1.0, 2.0, 1.0) {
            pp[0] -= width as f64 / 2.0;
            pp[1] -= height as f64 / 2.0;
        }
        // focal: mm -> px (setFocalLength, non-compatibility mode)
        let mm_to_px = width as f64 / sensor_width;
        let (mut fx, fy_ratio) = if ver < (1.0, 2.0, 2.0) {
            let pxf = arr_f(k.get("pxFocalLength"));
            let f0 = pxf.first().copied().or_else(|| k.get("pxFocalLength").and_then(s2f)).unwrap_or(-1.0);
            let f1 = pxf.get(1).copied().unwrap_or(f0);
            (f0, if f0 > 0.0 { f1 / f0 } else { 1.0 })
        } else if ver < (1.0, 2.0, 11.0) {
            // compatibility mode: fx = f_mm * w / sensorWidth, fy = fx * ratio
            (fmm * mm_to_px, pixel_ratio)
        } else {
            ((fmm / pixel_ratio) * mm_to_px, pixel_ratio)
        };
        let init_mm = k.get("initialFocalLength").and_then(s2f).unwrap_or(-1.0);
        let initial_focal_px = if init_mm > 0.0 { (init_mm / pixel_ratio) * mm_to_px } else { -1.0 };
        if !(fx.is_finite() && fx > 0.0) {
            // unknown focal: AliceVision default guess (1.2 * max(w, h))
            fx = if initial_focal_px > 0.0 { initial_focal_px } else { 1.2 * width.max(height) as f64 };
        }
        let mut dparams = arr_f(k.get("distortionParams"));
        dparams.resize(dist.n_params(), 0.0);
        // fisheye1 (FOV model) is even in k1: k1 = 0 is a stationary point with zero gradient,
        // the optimizer could never leave it -> start from a small field-of-view value.
        if dist == Distortion::Fisheye1 && dparams[0] == 0.0 && !s2b(k.get("distortionLocked")) && !s2b(k.get("locked")) {
            dparams[0] = 0.2;
        }
        let model = match family {
            "equidistant" => {
                let r = k.get("fisheyeCircleRadius").and_then(s2f).unwrap_or(1.0);
                // AliceVision constructor default (min(w,h)/2) applies when the field is 0
                let r = if r == 0.0 { width.min(height) as f64 * 0.5 } else { r };
                Model::Equidistant {
                    circle_radius: r,
                    circle_center: [k.get("fisheyeCircleCenterX").and_then(s2f).unwrap_or(0.0), k.get("fisheyeCircleCenterY").and_then(s2f).unwrap_or(0.0)],
                }
            }
            "equirectangular" => Model::Equirectangular,
            _ => Model::Pinhole,
        };
        // undistortion (pinhole only, like AliceVision createIntrinsic)
        let undist = match (undist_kind, model) {
            (Some(kind), Model::Pinhole) => {
                let mut u = Undistortion::new(kind, width, height);
                let params = arr_f(k.get("undistortionParams"));
                if params.len() == u.params.len() {
                    u.params = params;
                    let off = arr_f(k.get("undistortionOffset"));
                    if off.len() == 2 {
                        u.offset = [off[0], off[1]];
                    }
                    if ver >= (1.0, 2.0, 9.0) {
                        u.pixel_aspect = k.get("pixelAspectRatio").and_then(s2f).unwrap_or(1.0);
                        u.desqueezed = s2b(k.get("isDesqueezed"));
                        u.reset_diagonal(width, height);
                    }
                    if ver >= (1.0, 2.0, 7.0) {
                        if let Some(d) = k.get("undistortionDiagonal").and_then(s2f) {
                            u.diagonal = d;
                        }
                    }
                }
                Some(u)
            }
            _ => None,
        };
        let is_equirect = model == Model::Equirectangular;
        intrinsics.push(Intrinsic {
            id,
            model,
            undist,
            width,
            height,
            sensor_width,
            sensor_height,
            fx,
            fy_ratio,
            offset: [pp[0], pp[1]],
            dist,
            dparams,
            locked: s2b(k.get("locked")),
            // equirectangular: scale and center are defined by the panorama layout
            scale_locked: s2b(k.get("scaleLocked")) || is_equirect,
            offset_locked: s2b(k.get("offsetLocked")) || is_equirect,
            distortion_locked: s2b(k.get("distortionLocked")),
            initial_focal_px,
            json: k,
        });
    }
    let folders = |key: &str| -> Vec<PathBuf> {
        root.get(key)
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str()).map(|s| base.join(s.replace('\\', "/"))).collect())
            .unwrap_or_default()
    };
    let mut poses = HashMap::new();
    let mut pose_by_id: HashMap<u32, ([[f64; 3]; 3], [f64; 3], bool)> = HashMap::new();
    for p in root.get("poses").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
        let Some(pid) = p.get("poseId").and_then(s2u) else { continue };
        let tr = &p["pose"]["transform"];
        let r = arr_f(tr.get("rotation"));
        let c = arr_f(tr.get("center"));
        if r.len() == 9 && c.len() == 3 {
            // AliceVision stores Eigen matrices column-major
            let rm = [[r[0], r[3], r[6]], [r[1], r[4], r[7]], [r[2], r[5], r[8]]];
            pose_by_id.insert(pid, (rm, [c[0], c[1], c[2]], s2b(p["pose"].get("locked"))));
        }
    }
    for v in &views {
        if let Some(p) = pose_by_id.get(&v.pose_id) {
            poses.insert(v.id, *p);
        }
    }
    Ok(SfmInput {
        version: root.get("version").cloned().unwrap_or(json!(["1", "2", "12"])),
        views,
        intrinsics,
        features_folders: folders("featuresFolders"),
        matches_folders: folders("matchesFolders"),
        poses,
        rigs: root.get("rigs").cloned(),
    })
}

/// Keypoints of one view and describer type: (x, y, scale).
pub type Keypoints = Vec<[f32; 3]>;
/// Keypoints of one view for every describer type.
pub type Keypoints2 = Vec<Keypoints>;

fn parse_feat(text: &str) -> Keypoints {
    let mut out = Vec::with_capacity(text.len() / 32);
    for line in text.lines() {
        let mut it = line.split_ascii_whitespace();
        let (Some(x), Some(y)) = (it.next(), it.next()) else { continue };
        let s = it.next().and_then(|s| s.parse::<f32>().ok()).unwrap_or(1.0);
        if let (Ok(x), Ok(y)) = (x.parse::<f32>(), y.parse::<f32>()) {
            out.push([x, y, s]);
        }
    }
    out
}

/// Load the keypoints of every view for every describer type (parallel).
pub fn load_features(views: &[View], folders: &[PathBuf], desc_types: &[String]) -> Result<Vec<Vec<Keypoints>>> {
    let jobs: Vec<(usize, usize)> = (0..views.len()).flat_map(|v| (0..desc_types.len()).map(move |d| (v, d))).collect();
    let loaded: Vec<Result<Keypoints>> = jobs
        .par_iter()
        .map(|&(vi, di)| {
            let name = format!("{}.{}.feat", views[vi].id, desc_types[di]);
            for f in folders {
                let p = f.join(&name);
                if p.exists() {
                    let text = std::fs::read_to_string(&p).with_context(|| format!("cannot read {}", p.display()))?;
                    return Ok(parse_feat(&text));
                }
            }
            Ok(Vec::new())
        })
        .collect();
    let mut out = vec![vec![Vec::new(); desc_types.len()]; views.len()];
    for ((vi, di), r) in jobs.into_iter().zip(loaded) {
        out[vi][di] = r?;
    }
    Ok(out)
}

/// Pairwise matches: (view id A, view id B) -> list of (describer index, feature A, feature B).
pub type PairMatches = BTreeMap<(u32, u32), Vec<(u8, u32, u32)>>;

pub fn load_matches(folders: &[PathBuf], desc_types: &[String]) -> Result<PairMatches> {
    let mut files = Vec::new();
    for f in folders {
        let Ok(rd) = std::fs::read_dir(f) else { continue };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.ends_with("matches.txt") {
                files.push(e.path());
            }
        }
    }
    files.sort();
    if files.is_empty() {
        bail!("no *.matches.txt found in matches folders {:?}", folders);
    }
    let parsed: Vec<Result<Vec<((u32, u32), Vec<(u8, u32, u32)>)>>> = files
        .par_iter()
        .map(|p| {
            let text = std::fs::read_to_string(p).with_context(|| format!("cannot read {}", p.display()))?;
            let mut tok = text.split_ascii_whitespace();
            let mut res = Vec::new();
            let num = |t: Option<&str>| -> Result<u64> { t.context("truncated matches file")?.parse::<u64>().context("bad number in matches file") };
            while let Some(a) = tok.next() {
                let a: u32 = a.parse::<u64>().context("bad view id in matches file")? as u32;
                let b = num(tok.next())? as u32;
                let ndesc = num(tok.next())?;
                let mut list = Vec::new();
                for _ in 0..ndesc {
                    let dname = tok.next().context("truncated matches file")?;
                    let n = num(tok.next())?;
                    let di = desc_types.iter().position(|d| d == dname);
                    for _ in 0..n {
                        let i = num(tok.next())? as u32;
                        let j = num(tok.next())? as u32;
                        if let Some(di) = di {
                            list.push((di as u8, i, j));
                        }
                    }
                }
                res.push(((a, b), list));
            }
            Ok(res)
        })
        .collect();
    let mut out: PairMatches = BTreeMap::new();
    for r in parsed {
        for ((a, b), list) in r? {
            let (key, list) = if a <= b { ((a, b), list) } else { ((b, a), list.into_iter().map(|(d, i, j)| (d, j, i)).collect()) };
            out.entry(key).or_default().extend(list);
        }
    }
    Ok(out)
}

#[derive(Clone)]
pub struct Landmark {
    pub x: [f64; 3],
    pub desc: u8,
    pub color: [u8; 3],
    /// (view index, feature index, pixel x, pixel y, scale)
    pub obs: Vec<(usize, u32, [f32; 3])>,
}

pub struct OutputPose {
    pub view: usize,
    pub r: [[f64; 3]; 3],
    pub center: [f64; 3],
}

pub fn intrinsic_json(k: &Intrinsic) -> Value {
    let mut j = k.json.clone();
    if !j.is_object() {
        j = json!({});
    }
    let o = j.as_object_mut().unwrap();
    o.insert("intrinsicId".into(), Value::String(k.id.to_string()));
    o.insert("focalLength".into(), fstr(k.focal_mm()));
    o.insert("principalPoint".into(), json!([fstr(k.offset[0]), fstr(k.offset[1])]));
    o.insert("distortionParams".into(), Value::Array(k.dparams.iter().map(|&x| fstr(x)).collect()));
    if !o.contains_key("distortionType") {
        o.insert("distortionType".into(), Value::String(k.dist.name().into()));
    }
    j
}

pub fn rel_path(target: &Path, base: &Path) -> String {
    // simple relative path computation (same drive / prefix)
    let t: Vec<_> = target.components().collect();
    let b: Vec<_> = base.components().collect();
    let mut i = 0;
    while i < t.len() && i < b.len() && t[i] == b[i] {
        i += 1;
    }
    if i == 0 {
        return target.to_string_lossy().to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    for _ in i..b.len() {
        parts.push("..".into());
    }
    for c in &t[i..] {
        parts.push(c.as_os_str().to_string_lossy().to_string());
    }
    parts.join(if cfg!(windows) { "\\" } else { "/" })
}

#[allow(clippy::too_many_arguments)]
pub fn write_sfm(
    path: &Path,
    input: &SfmInput,
    intrinsics: &[Intrinsic],
    poses: &[OutputPose],
    resection_ids: &HashMap<usize, u32>,
    landmarks: Option<(&[Landmark], &[String])>,
    features_folders: &[PathBuf],
    matches_folders: &[PathBuf],
) -> Result<()> {
    let base = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let mut root = serde_json::Map::new();
    root.insert("version".into(), json!(["1", "2", "12"]));
    let ff: Vec<Value> = features_folders.iter().map(|f| Value::String(rel_path(f, &base))).collect();
    let mf: Vec<Value> = matches_folders.iter().map(|f| Value::String(rel_path(f, &base))).collect();
    if !ff.is_empty() {
        root.insert("featuresFolders".into(), Value::Array(ff));
    }
    if !mf.is_empty() {
        root.insert("matchesFolders".into(), Value::Array(mf));
    }
    let views: Vec<Value> = input
        .views
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let mut j = v.json.clone();
            if let (Some(o), Some(r)) = (j.as_object_mut(), resection_ids.get(&i)) {
                // keep AliceVision key order: insert resectionId after intrinsicId
                let mut n = serde_json::Map::new();
                for (k, val) in o.iter() {
                    if k == "resectionId" {
                        continue;
                    }
                    n.insert(k.clone(), val.clone());
                    if k == "intrinsicId" {
                        n.insert("resectionId".into(), Value::String(r.to_string()));
                    }
                }
                if !n.contains_key("resectionId") {
                    n.insert("resectionId".into(), Value::String(r.to_string()));
                }
                *o = n;
            }
            j
        })
        .collect();
    root.insert("views".into(), Value::Array(views));
    root.insert("intrinsics".into(), Value::Array(intrinsics.iter().map(intrinsic_json).collect()));
    if let Some(r) = &input.rigs {
        root.insert("rigs".into(), r.clone());
    }
    let poses_json: Vec<Value> = poses
        .iter()
        .map(|p| {
            let r = &p.r; // world->camera; serialized column-major like Eigen
            json!({
                "poseId": input.views[p.view].pose_id.to_string(),
                "pose": {
                    "transform": {
                        "rotation": [fstr(r[0][0]), fstr(r[1][0]), fstr(r[2][0]), fstr(r[0][1]), fstr(r[1][1]), fstr(r[2][1]), fstr(r[0][2]), fstr(r[1][2]), fstr(r[2][2])],
                        "center": [fstr(p.center[0]), fstr(p.center[1]), fstr(p.center[2])]
                    },
                    "locked": "false",
                    "rotationOnly": "false",
                    "removable": "true"
                }
            })
        })
        .collect();
    root.insert("poses".into(), Value::Array(poses_json));
    if let Some((lms, desc_types)) = landmarks {
        let structure: Vec<Value> = lms
            .par_iter()
            .enumerate()
            .map(|(id, l)| {
                let obs: Vec<Value> = l
                    .obs
                    .iter()
                    .map(|(vi, fid, x)| {
                        json!({
                            "observationId": input.views[*vi].id.to_string(),
                            "featureId": fid.to_string(),
                            "x": [fstr(x[0] as f64), fstr(x[1] as f64)],
                            "scale": fstr(x[2] as f64)
                        })
                    })
                    .collect();
                json!({
                    "landmarkId": id.to_string(),
                    "descType": desc_types[l.desc as usize],
                    "color": [l.color[0].to_string(), l.color[1].to_string(), l.color[2].to_string()],
                    "X": [fstr(l.x[0]), fstr(l.x[1]), fstr(l.x[2])],
                    "observations": obs
                })
            })
            .collect();
        root.insert("structure".into(), Value::Array(structure));
    }
    // the structure-carrying file is only an intermediate for convertSfMFormat: keep it compact
    let text = if landmarks.is_some() { serde_json::to_string(&Value::Object(root))? } else { serde_json::to_string_pretty(&Value::Object(root))? };
    std::fs::write(path, text).with_context(|| format!("cannot write {}", path.display()))?;
    Ok(())
}
