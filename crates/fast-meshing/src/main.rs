// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! fast_meshing: depth map fusion and surface extraction in Rust/Vulkan, usable in place of the
//! Meshroom Meshing node.
//!
//! Pipeline: depth/sim maps (DepthMapFilter) -> sparse TSDF fusion on the GPU -> sparse Surface Nets
//! -> small-component cleanup -> per-vertex visibility -> mesh.obj + densePointCloud.abc (+ boundingBox.txt).

#[path = "../../shared/abc_export.rs"]
mod abc_export;
#[path = "../../shared/alembic.rs"]
mod alembic;
#[allow(dead_code)]
#[path = "../../shared/camera.rs"]
mod camera;
mod depth;
mod fusion;
mod gpu;
#[allow(dead_code)]
#[path = "../../shared/io.rs"]
mod io;
#[path = "../../shared/log.rs"]
mod log;
#[path = "../../shared/vk_platform.rs"]
mod vk_platform;
#[allow(dead_code)]
#[path = "../../shared/ogawa.rs"]
mod ogawa;
mod sfm_in;
mod visibility;

use anyhow::{bail, Context, Result};
use fusion::Obb;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};

struct Args {
    map: BTreeMap<String, String>,
}

impl Args {
    fn parse() -> Result<Self> {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let mut map = BTreeMap::new();
        let mut i = 0;
        while i < raw.len() {
            let a = &raw[i];
            let Some(k) = a.strip_prefix("--").or_else(|| a.strip_prefix('-')) else {
                i += 1;
                continue;
            };
            if let Some((k, v)) = k.split_once('=') {
                map.insert(k.to_string(), v.to_string());
                i += 1;
            } else if i + 1 < raw.len() && !raw[i + 1].starts_with("--") {
                map.insert(k.to_string(), raw[i + 1].clone());
                i += 2;
            } else {
                map.insert(k.to_string(), "1".to_string());
                i += 1;
            }
        }
        Ok(Self { map })
    }
    fn s(&self, k: &str) -> Option<&str> {
        self.map.get(k).map(|s| s.as_str())
    }
    fn f(&self, k: &str, d: f64) -> f64 {
        self.s(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    fn b(&self, k: &str, d: bool) -> bool {
        match self.s(k).map(|v| v.to_ascii_lowercase()) {
            Some(v) => matches!(v.as_str(), "1" | "true" | "on" | "yes"),
            None => d,
        }
    }
}

fn env_f(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

/// Meshroom bounding box "tx,ty,tz,rx,ry,rz,sx,sy,sz" (rotation in degrees, Euler XYZ as AliceVision).
fn parse_bbox(s: &str) -> Option<Obb> {
    let v: Vec<f64> = s.split(|c| c == ',' || c == ' ').filter(|x| !x.is_empty()).filter_map(|x| x.parse().ok()).collect();
    if v.len() != 9 {
        return None;
    }
    let (rx, ry, rz) = (v[3].to_radians(), v[4].to_radians(), v[5].to_radians());
    let rxm = [[1.0, 0.0, 0.0], [0.0, rx.cos(), -rx.sin()], [0.0, rx.sin(), rx.cos()]];
    let rym = [[ry.cos(), 0.0, ry.sin()], [0.0, 1.0, 0.0], [-ry.sin(), 0.0, ry.cos()]];
    let rzm = [[rz.cos(), -rz.sin(), 0.0], [rz.sin(), rz.cos(), 0.0], [0.0, 0.0, 1.0]];
    let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
        let mut m = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            }
        }
        m
    };
    let r = mul(mul(rxm, rym), rzm);
    Some(Obb { t: [v[0], v[1], v[2]], r, s: [v[6].abs(), v[7].abs(), v[8].abs()] })
}

fn percentile_box(pts: &mut [[f64; 3]], q: f64) -> Option<Obb> {
    if pts.len() < 8 {
        return None;
    }
    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    for k in 0..3 {
        let mut v: Vec<f64> = pts.iter().map(|p| p[k]).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = v.len() - 1;
        lo[k] = v[((1.0 - q) * n as f64).round() as usize];
        hi[k] = v[(q * n as f64).round() as usize];
    }
    let t = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    let s = [(hi[0] - lo[0]) * 0.5, (hi[1] - lo[1]) * 0.5, (hi[2] - lo[2]) * 0.5];
    Some(Obb { t, r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], s })
}

fn write_obj(path: &Path, mesh: &fusion::Mesh) -> Result<()> {
    let f = std::fs::File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    let mut w = std::io::BufWriter::with_capacity(1 << 22, f);
    writeln!(w, "# File produced by fast_meshing (Rust/Vulkan)")?;
    writeln!(w, "# {} vertex positions", mesh.pts.len())?;
    // format in parallel chunks
    let vtxt: Vec<String> = mesh.pts.par_chunks(65536).map(|c| c.iter().map(|p| format!("v {:.9} {:.9} {:.9}\n", p[0], -p[1], -p[2])).collect()).collect();
    for s in vtxt {
        w.write_all(s.as_bytes())?;
    }
    writeln!(w, "# Mesh '' with {} faces", mesh.tris.len())?;
    let ftxt: Vec<String> = mesh.tris.par_chunks(65536).map(|c| c.iter().map(|t| format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1)).collect()).collect();
    for s in ftxt {
        w.write_all(s.as_bytes())?;
    }
    w.flush()?;
    Ok(())
}

fn run() -> Result<()> {
    log::init();
    log::timing("process start");
    let args = Args::parse()?;
    println!("Program called with the following parameters (fast_meshing):");
    for (k, v) in &args.map {
        println!(" * {k} = {v}");
    }
    let input = PathBuf::from(args.s("input").context("--input is required")?);
    let dm_folder = PathBuf::from(args.s("depthMapsFolder").context("--depthMapsFolder is required")?);
    let out_sfm = PathBuf::from(args.s("output").context("--output is required")?);
    let out_mesh = PathBuf::from(args.s("outputMesh").context("--outputMesh is required")?);
    let out_dir = out_mesh.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    std::fs::create_dir_all(&out_dir).ok();
    if let Some(d) = out_sfm.parent() {
        std::fs::create_dir_all(d).ok();
    }
    let ignored = ["colorizeOutput", "addLandmarksToTheDensePointCloud", "saveRawDensePointCloud", "exportDebugTetrahedralization", "addMaskHelperPoints"];
    for k in ignored {
        if args.b(k, false) {
            log::warn(&format!("{k} is not supported by fast_meshing and is ignored"));
        }
    }
    if let Some(n) = args.s("maxCoresAvailable").and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0) {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().ok();
    }

    // GPU first (fail fast, no CPU fallback)
    let gpu = gpu::Gpu::new()?;
    log::info(&format!("Vulkan device: {} ({:.1} GB device-local)", gpu.device_name, gpu.device_local_bytes as f64 / 1e9));

    let (sfm, sfm_lms) = sfm_in::load(&input, &out_dir)?;
    let posed: Vec<usize> = (0..sfm.views.len()).filter(|&i| sfm.poses.contains_key(&sfm.views[i].id)).collect();
    log::info(&format!("{} views, {} with pose, {} SfM landmarks", sfm.views.len(), posed.len(), sfm_lms.len()));
    log::timing("scene loaded");

    // depth maps
    let wcfg = depth::Weighting { use_sim: std::env::var("FAST_MESHING_NO_SIM").as_deref() != Ok("1") };
    let k_of: HashMap<u32, usize> = sfm.intrinsics.iter().enumerate().map(|(i, k)| (k.id, i)).collect();
    let loaded: Vec<Result<Option<depth::DepthMap>>> = posed
        .par_iter()
        .map(|&vi| {
            let v = &sfm.views[vi];
            let sc = sfm.poses.get(&v.id).zip(k_of.get(&v.intrinsic_id)).map(|(p, &ki)| {
                let k = &sfm.intrinsics[ki];
                let pp = k.pp();
                depth::SfmCam { r: p.0, c: p.1, k: [k.fx, k.fx * k.fy_ratio, pp[0], pp[1]], width: k.width as f64 }
            });
            depth::load(&dm_folder, v.id, &wcfg, sc.as_ref())
        })
        .collect();
    let mut maps = Vec::new();
    for r in loaded {
        if let Some(m) = r? {
            maps.push(m);
        }
    }
    if maps.is_empty() {
        bail!("No camera to make the reconstruction (no depth maps found in {})", dm_folder.display());
    }
    let npx: usize = maps.iter().map(|m| m.data.iter().filter(|s| s[0] > 0.0).count()).sum();
    log::info(&format!("{} depth maps loaded ({}x{}), {} valid depth samples", maps.len(), maps[0].w, maps[0].h, npx));
    log::timing("depth maps loaded");
    if std::env::var("FAST_MESHING_DEBUG").is_ok() {
        for m in &maps {
            let mut d: Vec<f32> = m.data.iter().filter(|s| s[0] > 0.0).map(|s| s[0]).collect();
            d.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut w: Vec<f32> = m.data.iter().filter(|s| s[0] > 0.0).map(|s| s[1]).collect();
            w.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (x, y) = (m.w / 2, m.h / 2);
            let r = m.ray(x as f64, y as f64);
            let a = &maps[0];
            for zc in [false, true] {
                let mut errs = vec![];
                for y in (0..a.h).step_by(16) {
                    for x in (0..a.w).step_by(16) {
                        let d = a.data[y * a.w + x][0] as f64;
                        if d <= 0.0 { continue; }
                        let r = a.ray(x as f64, y as f64);
                        let dd = if zc { let (_, _, z1) = a.project([a.c[0] + r[0], a.c[1] + r[1], a.c[2] + r[2]]).unwrap(); d / z1 } else { d };
                        let p = [a.c[0] + r[0] * dd, a.c[1] + r[1] * dd, a.c[2] + r[2] * dd];
                        if !std::ptr::eq(a, m) {
                            if let Some((u, v, z)) = m.project(p) {
                                if let Some(s) = m.sample(u, v) {
                                    let dist = if zc { z } else { ((p[0] - m.c[0]).powi(2) + (p[1] - m.c[1]).powi(2) + (p[2] - m.c[2]).powi(2)).sqrt() };
                                    errs.push(((s[0] as f64 - dist) / dist).abs());
                                }
                            }
                        }
                    }
                }
                if !errs.is_empty() {
                    errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    println!("pair 0-{} z={} n={} median rel err {:.4} frac<1% {:.3}", m.view_id, zc, errs.len(), errs[errs.len() / 2], errs.iter().filter(|&&e| e < 0.01).count() as f64 / errs.len() as f64);
                }
            }
            println!("view {} f={:.1} C={:?} depth p5/50/95 = {:?} {:?} {:?} weight p5/50/95 {:?} {:?} {:?} ray={:?}", m.view_id, m.focal, m.c, d[d.len() / 20], d[d.len() / 2], d[d.len() * 19 / 20], w[w.len() / 20], w[w.len() / 2], w[w.len() * 19 / 20], r);
        }
    }

    // depth convention check: Euclidean distance along the ray (AliceVision) vs. z
    let z_depth = std::env::var("FAST_MESHING_Z_DEPTH").as_deref() == Ok("1");

    // reconstruction space
    let view_center: HashMap<u32, [f64; 3]> = sfm.poses.iter().map(|(v, p)| (*v, p.1)).collect();
    let user_bbox = args.s("boundingBox").and_then(parse_bbox).filter(|b| b.s.iter().all(|&x| x > 0.0));
    let bbox = if let Some(b) = user_bbox {
        log::info("Using the user bounding box.");
        b
    } else {
        let mut b = None;
        if args.b("estimateSpaceFromSfM", true) && !sfm_lms.is_empty() {
            let min_obs = args.f("estimateSpaceMinObservations", 3.0) as usize;
            let min_ang = args.f("estimateSpaceMinObservationAngle", 10.0).to_radians();
            let mut pts: Vec<[f64; 3]> = sfm_lms
                .par_iter()
                .filter(|l| {
                    let cs: Vec<[f64; 3]> = l.views.iter().filter_map(|v| view_center.get(v)).copied().collect();
                    if cs.len() < min_obs {
                        return false;
                    }
                    let dirs: Vec<[f64; 3]> = cs
                        .iter()
                        .map(|c| {
                            let d = [c[0] - l.x[0], c[1] - l.x[1], c[2] - l.x[2]];
                            let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
                            [d[0] / n, d[1] / n, d[2] / n]
                        })
                        .collect();
                    let cmax = (min_ang).cos();
                    for i in 0..dirs.len() {
                        for j in i + 1..dirs.len() {
                            if dirs[i][0] * dirs[j][0] + dirs[i][1] * dirs[j][1] + dirs[i][2] * dirs[j][2] < cmax {
                                return true;
                            }
                        }
                    }
                    false
                })
                .map(|l| l.x)
                .collect();
            log::info(&format!("Estimate space from SfM: {} landmarks pass the observation filters", pts.len()));
            b = percentile_box(&mut pts, 1.0);
        }
        match b {
            Some(b) => b,
            None => {
                // fallback: depth-map points, universe percentile
                let q = args.f("universePercentile", 0.999);
                let mut pts: Vec<[f64; 3]> = maps
                    .iter()
                    .flat_map(|m| {
                        let mut v = Vec::new();
                        for y in (0..m.h).step_by(8) {
                            for x in (0..m.w).step_by(8) {
                                let d = m.data[y * m.w + x][0] as f64;
                                if d > 0.0 {
                                    let r = m.ray(x as f64, y as f64);
                                    v.push([m.c[0] + r[0] * d, m.c[1] + r[1] * d, m.c[2] + r[2] * d]);
                                }
                            }
                        }
                        v
                    })
                    .collect();
                log::info("Estimate space from the depth maps.");
                percentile_box(&mut pts, q).context("not enough depth samples to estimate the reconstruction space")?
            }
        }
    };
    log::info(&format!(
        "bounding Box : length: {:.6}, width: {:.6}, height: {:.6}",
        bbox.s[0] * 2.0,
        bbox.s[1] * 2.0,
        bbox.s[2] * 2.0
    ));
    {
        let mut f = std::fs::File::create(out_dir.join("boundingBox.txt"))?;
        let r = bbox.r;
        // Euler XYZ (degrees) of R = Rx*Ry*Rz
        let ry = r[0][2].clamp(-1.0, 1.0).asin();
        let (rx, rz) = if ry.cos().abs() > 1e-9 { ((-r[1][2]).atan2(r[2][2]), (-r[0][1]).atan2(r[0][0])) } else { (r[2][1].atan2(r[1][1]), 0.0) };
        for v in [bbox.t[0], bbox.t[1], bbox.t[2], rx.to_degrees(), ry.to_degrees(), rz.to_degrees(), bbox.s[0], bbox.s[1], bbox.s[2]] {
            writeln!(f, "{v:>8.6}")?;
        }
    }

    let prm = fusion::Params {
        step: args.f("minStep", 2.0).max(1.0) as usize,
        voxel_factor: env_f("FAST_MESHING_VOXEL_FACTOR").unwrap_or(1.25),
        n_pixel_behind: args.f("nPixelSizeBehind", 4.0).max(1.0),
        trunc_vox: 2.5,
        min_vis: args.f("minVis", 2.0).max(1.0) as u32,
        max_points: args.f("maxPoints", 5_000_000.0).max(1000.0) as usize,
        free_weight: env_f("FAST_MESHING_FREE_WEIGHT").unwrap_or(0.5) as f32,
        z_depth,
    };
    let fp = fusion::median_footprint(&maps, &bbox);
    let mut prm = prm;
    if fp <= 0.0 {
        bail!("no depth samples inside the reconstruction space");
    }
    let (lo, _) = bbox.aabb();
    let mut vs = fp * prm.voxel_factor;
    if let Some(v) = env_f("FAST_MESHING_VOXEL_SIZE") {
        vs = v;
    }
    let max_vox = (gpu.max_storage_range / 8).min(gpu.device_local_bytes / 64).max(1 << 20) as f64;
    // watertight (default) or open surface: FAST_MESHING_WATERTIGHT=0 / --watertight 0
    // surface mode: visibility (default, plausible closure keeping real holes), open (observed surface only), shell (watertight shell)
    let mode = args
        .s("surfaceMode")
        .map(|s| s.to_string())
        .or_else(|| std::env::var("FAST_MESHING_MODE").ok())
        .unwrap_or_else(|| if args.s("watertight").is_some() || std::env::var("FAST_MESHING_WATERTIGHT").is_ok() {
            if args.b("watertight", false) || std::env::var("FAST_MESHING_WATERTIGHT").as_deref() == Ok("1") { "shell".into() } else { "open".into() }
        } else {
            "visibility".into()
        })
        .to_ascii_lowercase();
    if !["visibility", "open", "shell"].contains(&mode.as_str()) {
        bail!("unknown --surfaceMode '{mode}' (visibility | open | shell)");
    }
    let pf = |name: &str, env: &str, d: f64| args.f(name, env_f(env).unwrap_or(d));
    let vp = visibility::VisParams {
        ray_step: pf("visRayStep", "FAST_MESHING_VIS_RAY_STEP", 4.0).max(1.0) as u32,
        min_free: pf("visMinFreeRays", "FAST_MESHING_VIS_MIN_FREE", 3.0).max(1.0) as u32,
        min_dirs: pf("visMinDirections", "FAST_MESHING_VIS_MIN_DIRS", 2.0).max(1.0) as u32,
        floater_ratio: pf("visFloaterRatio", "FAST_MESHING_VIS_FLOATER_RATIO", 4.0) as f32,
        min_behind: pf("visMinBehindRays", "FAST_MESHING_VIS_MIN_BEHIND", 2.0).max(1.0) as u32,
        behind_cells: pf("visBehindCells", "FAST_MESHING_VIS_BEHIND_CELLS", 2.0) as f32,
        threshold: pf("visThreshold", "FAST_MESHING_VIS_THRESHOLD", 0.5) as f32,
        iterations: pf("visIterations", "FAST_MESHING_VIS_ITERATIONS", 40.0).max(1.0) as usize,
        max_cells: pf("visMaxCells", "FAST_MESHING_VIS_MAX_CELLS", 32e6) as usize,
        floater_min_views: pf("visFloaterMinViews", "FAST_MESHING_VIS_FLOATER_MIN_VIEWS", 2.0).max(1.0) as u32,
        propagate_voxels: pf("visPropagateVoxels", "FAST_MESHING_VIS_PROPAGATE", 4.0).max(0.0) as u32,
        closure_range: pf("visClosureRange", "FAST_MESHING_VIS_CLOSURE_RANGE", 6.0) as f32,
        closure_min_hits: pf("visClosureMinHits", "FAST_MESHING_VIS_CLOSURE_MIN_HITS", 1.0).max(1.0) as u32,
        remove_floaters: pf("visRemoveFloaters", "FAST_MESHING_VIS_REMOVE_FLOATERS", 1.0) != 0.0,
    };
    if mode == "visibility" {
        // finer truncation band: keeps fine detail (open/shell keep the wider band)
        prm.trunc_vox = pf("truncVoxels", "FAST_MESHING_TRUNC_VOXELS", 2.5).max(1.0);
        prm.n_pixel_behind = pf("truncPixels", "FAST_MESHING_TRUNC_PIXELS", 3.0).max(0.5);
        if let Some(v) = env_f("FAST_MESHING_VOXEL_FACTOR").or(args.s("voxelFactor").and_then(|v| v.parse().ok())) {
            vs = fp * v;
        }
    }
    log::info(&format!("Surface mode: {mode}{}", if mode == "visibility" { format!(" {vp:?}") } else { String::new() }));
    let (_, hi) = bbox.aabb();
    let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    // target triangle count (AliceVision default pipeline: ~2 M); voxel size is adapted to the real result
    let target_tris = args.f("maxTriangles", env_f("FAST_MESHING_MAX_TRIANGLES").unwrap_or(2_500_000.0)).max(1000.0);
    // visibility: coarse free-space voting once (cell size independent of the fine voxel iterations)
    let coarse_once = if mode == "visibility" {
        let cs_min = pf("visCellSize", "FAST_MESHING_VIS_CELL_SIZE", 0.0);
        let cs_min = if cs_min > 0.0 { cs_min } else { (vs * 16.0).max((ext[0] * ext[1] * ext[2] / vp.max_cells as f64).cbrt()) };
        Some(visibility::build(&gpu, &maps, lo, ext, vs, cs_min, &prm, &vp)?)
    } else {
        None
    };
    let (mut mesh, mut vis) = loop {
        let mut blocks = fusion::allocate_blocks(&maps, &bbox, lo, vs, &prm);
        let mut coarse: Option<&visibility::Coarse> = None;
        let mut n_orig = blocks.len();
        if mode == "shell" {
            (blocks, n_orig) = fusion::dilate(&blocks);
        } else if mode == "visibility" {
            coarse = coarse_once.as_ref();
        }
        let nvox = blocks.len() as f64 * 512.0;
        log::info(&format!("voxel size {:.5} (pixel footprint {:.5}): {} blocks", vs, fp, blocks.len()));
        if nvox > max_vox {
            vs *= (nvox / max_vox).cbrt().max(1.05) * 1.02;
            continue;
        }
        let mut vol = fusion::integrate(&gpu, &maps, lo, vs, blocks, &prm)?;
        let raw = match &coarse {
            Some(_) => {
                let fl = visibility::remove_floaters(&mut vol, &vp);
                log::info(&format!("Floater voxels removed: {fl}"));
                fusion::extract(&vol, prm.min_vis, false, None)
            }
            None => {
                if mode == "shell" {
                    fusion::close(&mut vol, n_orig, prm.min_vis);
                }
                fusion::extract(&vol, prm.min_vis, mode == "shell", None)
            }
        };
        drop(vol);
        let (m, removed) = fusion::clean(raw, 0.0005, 50);
        log::info(&format!("Surface ({mode}): {} vertices, {} triangles ({} small components removed)", m.pts.len(), m.tris.len(), removed));
        // budget: only triangles of the observed surface count (closure patches are coarse-shaped anyway)
        let vis = fusion::visibility(&m, &maps, vs, &prm);
        let observed = m.tris.iter().filter(|t| t.iter().any(|&i| !vis[i as usize].is_empty())).count();
        if observed as f64 > target_tris * 1.15 {
            vs *= (observed as f64 / target_tris).sqrt() * 1.02;
            continue;
        }
        log::info(&format!("Observed-surface triangles: {observed} (target {target_tris:.0})"));
        break (m, vis);
    };
    if let Some(c) = &coarse_once {
        let t0 = std::time::Instant::now();
        let (cm, _) = fusion::clean(visibility::closure_mesh(c, lo, &vp), 0.0, 20);
        log::info(&format!("Closure mesh (coarse, {:.3} m cells): {} vertices, {} triangles, {:.2} s", c.cs, cm.pts.len(), cm.tris.len(), t0.elapsed().as_secs_f64()));
        let off = mesh.pts.len() as u32;
        mesh.pts.extend(cm.pts.iter().copied());
        mesh.tris.extend(cm.tris.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        vis.extend(std::iter::repeat_with(Vec::new).take(cm.pts.len()));
    }
    log::timing("surface extracted");
    if mesh.tris.is_empty() {
        bail!("empty mesh (no surface found in the depth maps)");
    }
    let facing = fusion::facing_ratio(&mesh, &vis, &maps);
    if facing < 0.5 {
        for t in mesh.tris.iter_mut() {
            t.swap(1, 2);
        }
    }
    log::info(&format!("Normals facing the cameras: {:.1} %", facing.max(1.0 - facing) * 100.0));
    log::timing("visibilities");

    // outputs
    write_obj(&out_mesh, &mesh)?;
    let view_index: HashMap<u32, usize> = sfm.views.iter().enumerate().map(|(i, v)| (v.id, i)).collect();
    let k_index: HashMap<u32, usize> = sfm.intrinsics.iter().enumerate().map(|(i, k)| (k.id, i)).collect();
    let landmarks: Vec<io::Landmark> = mesh
        .pts
        .par_iter()
        .zip(vis.par_iter())
        .filter(|(_, v)| !v.is_empty())
        .map(|(x, v)| {
            let obs = v
                .iter()
                .filter_map(|&mi| {
                    let vid = maps[mi as usize].view_id;
                    let vi = *view_index.get(&vid)?;
                    let (r, c, _) = sfm.poses.get(&vid)?;
                    let k = &sfm.intrinsics[*k_index.get(&sfm.views[vi].intrinsic_id)?];
                    let d = [x[0] - c[0], x[1] - c[1], x[2] - c[2]];
                    let xc = [0, 1, 2].map(|i| r[i][0] * d[0] + r[i][1] * d[1] + r[i][2] * d[2]);
                    let px = k.project(xc);
                    Some((vi, u32::MAX, [px[0] as f32, px[1] as f32, 0.0f32]))
                })
                .collect();
            io::Landmark { x: *x, desc: 0, color: [255, 255, 255], obs }
        })
        .collect();
    let poses: HashMap<usize, abc_export::ExportPose> = sfm
        .views
        .iter()
        .enumerate()
        .filter_map(|(i, v)| sfm.poses.get(&v.id).map(|p| (i, abc_export::ExportPose { r: p.0, center: p.1 })))
        .collect();
    let resection: HashMap<usize, u32> = sfm
        .views
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.json.get("resectionId").and_then(|r| r.as_str().and_then(|s| s.parse().ok()).or(r.as_u64().map(|x| x as u32))).map(|r| (i, r)))
        .collect();
    let desc = vec!["unknown".to_string()];
    let ff: Vec<String> = sfm.features_folders.iter().map(|p| p.to_string_lossy().into_owned()).collect();
    let mf: Vec<String> = sfm.matches_folders.iter().map(|p| p.to_string_lossy().into_owned()).collect();
    let content = abc_export::AbcContent {
        input: &sfm,
        intrinsics: &sfm.intrinsics,
        poses: &poses,
        resection_ids: &resection,
        landmarks: &landmarks,
        desc_types: &desc,
        features_folders: &ff,
        matches_folders: &mf,
    };
    let ext = out_sfm.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "abc" {
        std::fs::write(&out_sfm, abc_export::build(&content, true, false))?;
    } else {
        bail!("unsupported dense point cloud format '{ext}' (fast_meshing writes .abc)");
    }
    log::info(&format!("Dense point cloud: {} points with visibilities", landmarks.len()));
    log::timing("process end");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        println!("[fatal] {e:#}");
        eprintln!("[fatal] {e:#}");
        std::process::exit(1);
    }
}
