// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! fast_incrementalSfM: incremental Structure-from-Motion in Rust with Vulkan GPU-scored
//! robust estimation, usable in place of the Meshroom StructureFromMotion node. Reads the same inputs (SfMData JSON, .feat, .matches.txt)
//! and writes the same outputs (sfm.abc written natively, cameras.sfm, extraInfoFolder side
//! outputs: sfm_report.html, residuals_histogram.svg, sfm_log.html, bundle_adjustment.csv,
//! intrinsics_history.csv, stats.json, cloud_and_poses<interFileExtension>).

#[path = "../../shared/abc_export.rs"]
mod abc_export;
#[path = "../../shared/alembic.rs"]
mod alembic;
mod ba;
#[path = "../../shared/camera.rs"]
mod camera;
mod colorize;
mod geometry;
mod gpu;
#[path = "../../shared/io.rs"]
mod io;
mod linalg;
#[path = "../../shared/log.rs"]
mod log;
#[path = "../../shared/vk_platform.rs"]
mod vk_platform;
mod report;
mod sfm;
mod tracks;
mod transform;

use anyhow::{bail, Context, Result};

use rayon::prelude::*;
use std::collections::HashMap;
use std::path::PathBuf;

struct Args(HashMap<String, Vec<String>>);

impl Args {
    fn parse() -> Self {
        let mut map: HashMap<String, Vec<String>> = HashMap::new();
        let mut key: Option<String> = None;
        for a in std::env::args().skip(1) {
            if let Some(k) = a.strip_prefix("--") {
                if let Some((k, v)) = k.split_once('=') {
                    map.entry(k.to_string()).or_default().push(v.to_string());
                    key = None;
                } else {
                    map.entry(k.to_string()).or_default();
                    key = Some(k.to_string());
                }
            } else if let Some(k) = &key {
                map.entry(k.clone()).or_default().push(a);
            } else if a == "-v" {
                // ignored
            }
        }
        Args(map)
    }
    fn s(&self, k: &str) -> Option<String> {
        self.0.get(k).and_then(|v| v.first().cloned()).map(|s| s.trim_matches('"').to_string())
    }
    fn list(&self, k: &str) -> Vec<String> {
        self.0
            .get(k)
            .map(|v| v.iter().flat_map(|s| s.split(',')).map(|s| s.trim().trim_matches('"').to_string()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default()
    }
    fn f(&self, k: &str, d: f64) -> f64 {
        self.s(k).and_then(|s| s.parse().ok()).unwrap_or(d)
    }
    fn u(&self, k: &str, d: usize) -> usize {
        self.s(k).and_then(|s| s.parse::<f64>().ok()).map(|x| x.max(0.0) as usize).unwrap_or(d)
    }
    fn b(&self, k: &str, d: bool) -> bool {
        match self.s(k) {
            Some(s) => matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"),
            None => d,
        }
    }
}

fn main() {
    log::init();
    if let Err(e) = run() {
        eprintln!("[error] {e:#}");
        println!("[error] {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = Args::parse();
    if args.0.contains_key("help") || args.0.is_empty() {
        println!("fast_incrementalSfM {} (Rust/Vulkan incremental SfM)\nUsage: --input cameraInit.sfm --featuresFolders F.. --matchesFolders M.. --output sfm.abc [--outputViewsAndPoses cameras.sfm] [Meshroom StructureFromMotion options]", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    println!("Program called with the following parameters:");
    let mut keys: Vec<&String> = args.0.keys().collect();
    keys.sort();
    for k in keys {
        println!(" * {} = {}", k, args.0[k].join(" "));
    }
    log::info(&format!("fast_incrementalSfM {} (Rust + Vulkan)", env!("CARGO_PKG_VERSION")));
    if let Some(t) = args.s("maxCoresAvailable").and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0) {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
    }
    log::info(&format!("CPU threads: {}", rayon::current_num_threads()));

    let input = PathBuf::from(args.s("input").context("--input is required")?);
    let output = PathBuf::from(args.s("output").context("--output is required")?);
    let views_poses_out = args.s("outputViewsAndPoses").map(PathBuf::from);
    let extra_dir = args.s("extraInfoFolder").map(PathBuf::from);
    let mut desc_types = args.list("describerTypes");
    if desc_types.is_empty() {
        desc_types = vec!["dspsift".into()];
    }

    // ---------------------------------------------------------------- load
    let sfm_in = io::read_sfm(&input)?;
    let mut feat_folders: Vec<PathBuf> = sfm_in.features_folders.clone();
    feat_folders.extend(args.list("featuresFolders").into_iter().map(PathBuf::from));
    let mut match_folders: Vec<PathBuf> = if args.b("useOnlyMatchesFromInputFolder", false) { Vec::new() } else { sfm_in.matches_folders.clone() };
    match_folders.extend(args.list("matchesFolders").into_iter().map(PathBuf::from));
    if sfm_in.views.is_empty() {
        bail!("input SfMData has no views");
    }
    if sfm_in.views.iter().any(|v| v.json.get("rigId").is_some()) {
        log::warn("views are part of a rig: rig constraints are not supported by fast_incrementalSfM (views are solved independently)");
    }
    log::info(&format!("{} views, {} intrinsics, describer types: {}", sfm_in.views.len(), sfm_in.intrinsics.len(), desc_types.join(",")));
    // GPU first: fail fast if no Vulkan device is available
    let gpu = gpu::GpuScorer::new()?;
    log::info(&format!("Vulkan device: {}", gpu.device_name));
    log::timing("gpu ready");

    let kp = io::load_features(&sfm_in.views, &feat_folders, &desc_types)?;
    // Working keypoints: observations of intrinsics with an undistortion model (3DE / radialk3
    // undistortion) are mapped once to undistorted pixels; residuals are then measured there.
    // The written observations keep the original pixel coordinates.
    let kp_work: Vec<io::Keypoints2> = {
        let id_to_k: HashMap<u32, usize> = sfm_in.intrinsics.iter().enumerate().map(|(i, k)| (k.id, i)).collect();
        let mut n_und = 0;
        let out = kp
            .par_iter()
            .enumerate()
            .map(|(vi, per_desc)| {
                let und = id_to_k.get(&sfm_in.views[vi].intrinsic_id).and_then(|&k| sfm_in.intrinsics[k].undist.as_ref());
                per_desc
                    .iter()
                    .map(|pts| match und {
                        Some(u) => pts
                            .iter()
                            .map(|p| {
                                let q = u.undistort([p[0] as f64, p[1] as f64]);
                                [q[0] as f32, q[1] as f32, p[2]]
                            })
                            .collect(),
                        None => pts.clone(),
                    })
                    .collect()
            })
            .collect();
        for (vi, _) in kp.iter().enumerate() {
            if id_to_k.get(&sfm_in.views[vi].intrinsic_id).and_then(|&k| sfm_in.intrinsics[k].undist.as_ref()).is_some() {
                n_und += 1;
            }
        }
        if n_und > 0 {
            log::info(&format!("{} views use an undistortion model: observations undistorted once (model kept constant)", n_und));
        }
        out
    };
    for k in &sfm_in.intrinsics {
        log::info(&format!(
            "Intrinsic {}: {:?}, distortion {}, undistortion {}, {}x{}, f={:.3}px",
            k.id,
            k.model,
            k.dist.name(),
            k.undist.as_ref().map(|u| format!("{:?}", u.kind)).unwrap_or_else(|| "none".into()),
            k.width,
            k.height,
            k.fx
        ));
    }
    let nfeat: Vec<Vec<usize>> = kp.iter().map(|v| v.iter().map(|k| k.len()).collect()).collect();
    let total: usize = nfeat.iter().flatten().sum();
    log::info(&format!("Features loaded: {} keypoints", total));
    let mut matches = io::load_matches(&match_folders, &desc_types)?;
    let nmatch: usize = matches.values().map(|v| v.len()).sum();
    log::info(&format!("Matches loaded: {} pairs, {} matches", matches.len(), nmatch));
    {
        // AliceVision matching::filterTopMatches (maxNumberOfMatches / minNumberOfMatches)
        let max_m = args.f("maxNumberOfMatches", 0.0).max(0.0) as usize;
        let min_m = args.f("minNumberOfMatches", 0.0).max(0.0) as usize;
        if max_m > 0 && min_m > max_m {
            bail!("'minNumberOfMatches' ({min_m}) must be lower than or equal to 'maxNumberOfMatches' ({max_m})");
        }
        if min_m > 0 || max_m > 0 {
            let (cleared, removed) = tracks::filter_matches(&mut matches, min_m, max_m);
            log::info(&format!("Match filtering (min {min_m}, max {max_m}): {cleared} pair(s) cleared, {removed} matches removed"));
        }
    }
    let filter_forks = args.b("filterTrackForks", true);
    let scale_constraint = match args.s("observationConstraint").map(|s| s.to_ascii_lowercase()) {
        None => false,
        Some(s) if s == "basic" => false,
        Some(s) if s == "scale" => true,
        Some(s) => bail!("unknown observationConstraint '{s}' (Basic or Scale)"),
    };
    log::info(&format!(
        "Observation constraint: {}, filterTrackForks: {}",
        if scale_constraint { "Scale (residuals weighted by 1/feature scale)" } else { "Basic" },
        filter_forks
    ));
    log::timing("features+matches loaded");
    let view_index: HashMap<u32, usize> = sfm_in.views.iter().enumerate().map(|(i, v)| (v.id, i)).collect();
    let tracks = tracks::build_tracks(&matches, &nfeat, &view_index, args.u("minInputTrackLength", 2).max(2), filter_forks);
    drop(matches);
    {
        let mut hist: std::collections::BTreeMap<usize, usize> = Default::default();
        for t in &tracks {
            *hist.entry(t.obs.len()).or_default() += 1;
        }
        log::info(&format!("Fuse matches into tracks: {} tracks", tracks.len()));
        let h: Vec<String> = hist.iter().map(|(k, v)| format!("{k}:{v}")).collect();
        log::info(&format!("Track length histogram: {}", h.join(" ")));
    }
    log::timing("tracks built");

    // ---------------------------------------------------------------- reconstruct
    let params = sfm::Params {
        max_reproj: args.f("maxReprojectionError", 4.0),
        min_angle_landmark: args.f("minAngleForLandmark", 2.0),
        min_angle_triangulation: args.f("minAngleForTriangulation", 3.0),
        min_angle_initial_pair: args.f("minAngleInitialPair", 5.0),
        max_angle_initial_pair: args.f("maxAngleInitialPair", 40.0),
        nb_first_unstable: args.u("nbFirstUnstableCameras", 30),
        max_images_per_group: args.u("maxImagesPerGroup", 30),
        use_local_ba: args.b("useLocalBA", true),
        lock_all_intrinsics: args.b("lockAllIntrinsics", false),
        min_cams_principal_point: args.u("minNbCamerasToRefinePrincipalPoint", 3),
        localizer_error: args.f("localizerEstimatorError", 0.0),
        localizer_max_iterations: args.u("localizerEstimatorMaxIterations", 50000),
        ba_max_outliers: args.u("bundleAdjustmentMaxOutliers", 50),
        seed: args.u("randomSeed", 5489) as u64,
        initial_pair: (args.s("initialPairA").unwrap_or_default(), args.s("initialPairB").unwrap_or_default()),
        min_obs_triangulation: args.u("minNumberOfObservationsForTriangulation", 2),
        scale_constraint,
        track_completion: args.b("trackCompletion", true),
    };
    let t_sfm = std::time::Instant::now();
    let mut eng = sfm::Engine::new(&sfm_in.views, sfm_in.intrinsics.clone(), &kp_work, &tracks, &gpu, params);
    eng.run()?;
    let sfm_secs = t_sfm.elapsed().as_secs_f64();
    log::timing("reconstruction done");
    log::info(&format!(
        "Reconstruction: {} / {} cameras, {} landmarks; resection {:.2}s, triangulation {:.2}s, bundle adjustment {:.2}s; GPU: {} dispatches, {} hypotheses, {:.2}s",
        eng.n_reconstructed(),
        sfm_in.views.len(),
        eng.n_alive(),
        eng.resection_seconds,
        eng.triangulation_seconds,
        eng.ba_seconds,
        gpu.dispatches.load(std::sync::atomic::Ordering::Relaxed),
        gpu.hypotheses.load(std::sync::atomic::Ordering::Relaxed),
        gpu.gpu_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9
    ));
    for k in &eng.intr {
        log::info(&format!("Intrinsic {}: f={:.3}px ({:.4}mm) pp offset=({:.3},{:.3}) dist={:?}", k.id, k.fx, k.focal_mm(), k.offset[0], k.offset[1], k.dparams));
    }
    // residual statistics (AliceVision definition: per-component RMSE)
    let residuals = eng.residuals();
    let scene_rmse = report::rmse(&residuals);
    log::info(&format!("Structure from Motion statistics: {} observations, residual RMSE {} px", residuals.len(), report::g6(scene_rmse)));

    // ---------------------------------------------------------------- export structures
    let mut poses: Vec<(usize, geometry::Pose)> = eng.poses.iter().enumerate().filter_map(|(v, p)| p.map(|p| (v, p))).collect();
    let mut lms: Vec<io::Landmark> = eng
        .lms
        .iter()
        .filter(|l| l.alive)
        .map(|l| {
            let tr = &tracks[l.track as usize];
            io::Landmark {
                x: l.x,
                desc: tr.desc,
                color: [255, 255, 255],
                obs: l
                    .obs
                    .iter()
                    .map(|&v| {
                        let f = tr.obs[tr.obs.binary_search_by_key(&v, |o| o.0).unwrap()].1;
                        let mut p = kp[v as usize][tr.desc as usize][f as usize];
                        if !scale_constraint {
                            // AliceVision stores scale 0 for observationConstraint=Basic
                            p[2] = 0.0;
                        }
                        (v as usize, f, p)
                    })
                    .collect(),
            }
        })
        .collect();
    if args.b("useAutoTransform", true) {
        transform::auto_transform(&sfm_in.views, &mut poses, &mut lms);
    }
    let out_poses: Vec<io::OutputPose> = poses.iter().map(|(v, p)| io::OutputPose { view: *v, r: p.r, center: p.center() }).collect();
    if args.b("computeStructureColor", true) {
        let tmp_dir = extra_dir.clone().unwrap_or_else(|| output.parent().map(|p| p.to_path_buf()).unwrap_or_default());
        let ctx = colorize::FallbackCtx { input: &sfm_in, intrinsics: &eng.intr, poses: &out_poses, resection_ids: &eng.resection_id, desc_types: &desc_types, tmp_dir };
        colorize::compute_colors(&sfm_in.views, &mut lms, Some(ctx));
        log::timing("structure colored");
    }

    // ---------------------------------------------------------------- write
    if let Some(dir) = output.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    let ext = output.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let out_dir = output.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let rel = |list: &[PathBuf]| -> Vec<String> { list.iter().map(|f| io::rel_path(f, &out_dir)).collect() };
    let rel_feat = rel(&feat_folders);
    let rel_match = rel(&match_folders);
    let pose_map: HashMap<usize, abc_export::ExportPose> = out_poses.iter().map(|p| (p.view, abc_export::ExportPose { r: p.r, center: p.center })).collect();
    let abc_content = abc_export::AbcContent {
        input: &sfm_in,
        intrinsics: &eng.intr,
        poses: &pose_map,
        resection_ids: &eng.resection_id,
        landmarks: &lms,
        desc_types: &desc_types,
        features_folders: &rel_feat,
        matches_folders: &rel_match,
    };
    if ext == "abc" {
        let bytes = abc_export::build(&abc_content, true, true);
        std::fs::write(&output, bytes).with_context(|| format!("cannot write {}", output.display()))?;
        log::timing("alembic written");
    } else {
        io::write_sfm(&output, &sfm_in, &eng.intr, &out_poses, &eng.resection_id, Some((&lms, &desc_types)), &feat_folders, &match_folders)?;
    }
    if let Some(vp) = &views_poses_out {
        io::write_sfm(vp, &sfm_in, &eng.intr, &out_poses, &eng.resection_id, None, &feat_folders, &match_folders)?;
    }
    if let Some(dir) = &extra_dir {
        std::fs::create_dir_all(dir).ok();
        let valid: Vec<bool> = (0..sfm_in.views.len()).map(|v| eng.poses[v].is_some() && eng.view_intr[v].is_some()).collect();
        let n_valid = valid.iter().filter(|x| **x).count();
        let track_lengths: Vec<usize> = lms.iter().map(|l| l.obs.len()).collect();
        let stats = report::SceneStats { views: &sfm_in.views, valid: &valid, n_poses: poses.len(), n_intrinsics: sfm_in.intrinsics.len(), n_landmarks: lms.len(), residuals: &residuals };
        let res = (|| -> Result<()> {
            report::write_sfm_report(dir, &stats)?;
            report::write_sfm_log(
                dir,
                &report::LogData {
                    views: &sfm_in.views,
                    init: eng.init_info.as_ref(),
                    resections: &eng.resections,
                    n_valid_views: n_valid,
                    n_poses: poses.len(),
                    n_landmarks: lms.len(),
                    elapsed: sfm_secs,
                    residuals: &residuals,
                    track_lengths: &track_lengths,
                },
            )?;
            report::write_ba_csv(dir, &eng.ba_records)?;
            if args.b("useLocalBA", true) {
                let ids: Vec<u32> = eng.intr.iter().map(|k| k.id).collect();
                report::write_intrinsics_history(dir, &ids, &eng.intr_history)?;
            }
            let input_tracks: Vec<usize> = tracks.iter().map(|t| t.obs.len()).collect();
            report::write_stats_json(dir, &input_tracks, sfm_in.views.len(), n_valid, poses.len(), lms.len(), scene_rmse, &track_lengths, sfm_secs)?;
            // cloud_and_poses<interFileExtension>: VIEWS | EXTRINSICS | INTRINSICS | STRUCTURE
            let ext = args.s("interFileExtension").unwrap_or_else(|| ".ply".into());
            let ext = if ext.starts_with('.') { ext } else { format!(".{ext}") };
            let cp = dir.join(format!("cloud_and_poses{ext}"));
            match ext.to_ascii_lowercase().as_str() {
                ".abc" => std::fs::write(&cp, abc_export::build(&abc_content, false, false))?,
                ".ply" => write_ply(&cp, &out_poses, &lms)?,
                _ => {
                    let no_obs: Vec<io::Landmark> = lms.iter().map(|l| io::Landmark { obs: Vec::new(), ..l.clone() }).collect();
                    io::write_sfm(&cp, &sfm_in, &eng.intr, &out_poses, &eng.resection_id, Some((&no_obs, &desc_types)), &feat_folders, &match_folders)?
                }
            }
            Ok(())
        })();
        if let Err(e) = res {
            log::warn(&format!("cannot write side outputs: {e:#}"));
        }
        log::timing("side outputs written");
        let mut rep = String::new();
        rep.push_str(&format!("fast_incrementalSfM {}\nviews {} reconstructed {} landmarks {} observations {} RMSE {}\n", env!("CARGO_PKG_VERSION"), sfm_in.views.len(), eng.n_reconstructed(), lms.len(), residuals.len(), report::g6(scene_rmse)));
        rep.push_str(&format!("sfm seconds {:.3} (resection {:.3}, triangulation {:.3}, BA {:.3})\n", sfm_secs, eng.resection_seconds, eng.triangulation_seconds, eng.ba_seconds));
        for l in &eng.ba_log {
            rep.push_str(l);
            rep.push('\n');
        }
        std::fs::write(dir.join("sfm_native_report.txt"), rep).ok();
    }
    println!("[{}][info] Structure from motion took (s): {:.3}", "native", sfm_secs);
    println!("Structure from Motion results:\n\t- # input images: {}\n\t- # cameras calibrated: {}\n\t- # poses: {}\n\t- # landmarks: {}", sfm_in.views.len(), eng.n_reconstructed(), poses.len(), lms.len());
    log::timing("process end");
    Ok(())
}

/// AliceVision savePLY (ascii): camera centres (green) followed by the landmarks.
fn write_ply(path: &std::path::Path, poses: &[io::OutputPose], lms: &[io::Landmark]) -> Result<()> {
    use std::fmt::Write as _;
    let mut s = String::new();
    let _ = write!(
        s,
        "ply\nformat ascii 1.0 \nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
        poses.len() + lms.len()
    );
    let mut ps: Vec<&io::OutputPose> = poses.iter().collect();
    ps.sort_by_key(|p| p.view);
    for p in ps {
        let _ = writeln!(s, "{} {} {} 0 255 0", report::g6(p.center[0]), report::g6(p.center[1]), report::g6(p.center[2]));
    }
    for l in lms {
        let _ = writeln!(s, "{} {} {} {} {} {}", report::g6(l.x[0]), report::g6(l.x[1]), report::g6(l.x[2]), l.color[0], l.color[1], l.color[2]);
    }
    std::fs::write(path, s)?;
    Ok(())
}
