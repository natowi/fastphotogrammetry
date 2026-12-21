// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use anyhow::{bail, Context, Result};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// Verbose per-dispatch tracing.  Off by default (it produced thousands of
/// log lines per view); enabled by `--verboseLevel trace|debug` or
/// FAST_DEPTHMAP_TRACE=1.
static TRACE_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn trace_enabled() -> bool { TRACE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) }
macro_rules! trace {
    ($($arg:tt)*) => { if crate::trace_enabled() { eprintln!("[fast_depthMapEstimation][trace] {}", format!($($arg)*)); } };
}

mod depth_map_core;
mod depth_map_scene;
#[path = "../../shared/ogawa.rs"]
mod ogawa;
#[path = "../../shared/vk_platform.rs"]
mod vk_platform;
mod vulkan_backend;
mod sgm;
mod native_shader;


static PROCESS_START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// Seconds since process start plus UTC wall clock, so the log can be
/// aligned with Meshroom's own chunk start/end times.
fn stamp() -> String {
    let since = PROCESS_START.get_or_init(Instant::now).elapsed().as_secs_f64();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let secs = now.as_secs() % 86_400;
    format!("t+{since:.2}s, {:02}:{:02}:{:02}.{:03} UTC", secs / 3600, (secs / 60) % 60, secs % 60, now.subsec_millis())
}

fn main() {
    PROCESS_START.get_or_init(Instant::now);
    let worker = std::env::var_os("FAST_DEPTHMAP_WORKER").is_some() || std::env::var_os("FAST_DEPTHMAP_MICROTILE_PROBE").is_some();
    if !worker { eprintln!("[fast_depthMapEstimation][timing] process start ({})", stamp()); }
    let result = run();
    if !worker { eprintln!("[fast_depthMapEstimation][timing] process end ({})", stamp()); }
    if let Err(error) = result {
        eprintln!("[fast_depthMapEstimation][error] {error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    {
        let args: Vec<String> = env::args().skip(1).collect();
        let verbose = option_value(&args, "verboseLevel").unwrap_or_default().to_ascii_lowercase();
        let enabled = env::var("FAST_DEPTHMAP_TRACE").as_deref() == Ok("1") || verbose == "trace" || verbose == "debug";
        TRACE_ENABLED.store(enabled, std::sync::atomic::Ordering::Relaxed);
    }
    if env::var("FAST_DEPTHMAP_MICROTILE_PROBE").as_deref() == Ok("1") {
        return run_microtile_probe();
    }
    let args: Vec<String> = env::args().skip(1).collect();
    let output = option_path(&args, "output")?.ok_or_else(|| anyhow::anyhow!("missing --output"))?;
    fs::create_dir_all(&output)?;
    if try_native_scene(&args, &output)? { return Ok(()); }
    bail!("native Vulkan depth-map node requires a usable JSON/SFM/ABC scene; the legacy CPU/reference path is intentionally disabled")
}

fn run_microtile_probe() -> Result<()> {
    let width = env::var("FAST_DEPTHMAP_PROBE_WIDTH").ok().and_then(|value| value.parse::<usize>().ok()).unwrap_or(128);
    let planes = env::var("FAST_DEPTHMAP_PROBE_PLANES").ok().and_then(|value| value.parse::<usize>().ok()).unwrap_or(1500);
    let targets = env::var("FAST_DEPTHMAP_PROBE_TARGETS").ok().and_then(|value| value.parse::<usize>().ok()).unwrap_or(2);
    let repetitions = env::var("FAST_DEPTHMAP_PROBE_REPETITIONS").ok().and_then(|value| value.parse::<usize>().ok()).unwrap_or(2);
    let gpu = vulkan_backend::VulkanPlaneSweep::new().context("microtile preflight could not create Vulkan device")?;
    eprintln!("[fast_depthMapEstimation][info] microtile preflight: device={}, width={}, planes={}, targets={}, repetitions={}", gpu.device_name(), width, planes, targets, repetitions);
    gpu.probe_microtile(width, planes, targets, repetitions).context("microtile preflight dispatch failed")
}

fn try_native_scene(args: &[String], output: &Path) -> Result<bool> {
    let Some(input) = option_path(args, "input")? else { return Ok(false); };
    let extension = input.extension().and_then(|v| v.to_str()).unwrap_or_default();
    if !(extension.eq_ignore_ascii_case("json") || extension.eq_ignore_ascii_case("sfm") || extension.eq_ignore_ascii_case("abc")) { return Ok(false); }
    let scene = if extension.eq_ignore_ascii_case("abc") { depth_map_scene::SceneFile::load_alembic(&input)? } else { depth_map_scene::SceneFile::load(&input)? };
    if !scene.usable() { return Ok(false); }
    let is_worker = std::env::var_os("FAST_DEPTHMAP_WORKER").is_some();
    if !is_worker { eprintln!("[fast_depthMapEstimation][timing] scene loaded: {} views, {} landmarks ({})", scene.views.len(), scene.landmarks.len(), stamp()); }
    let started = Instant::now();
    let images_folder = option_path(args, "imagesFolder")?;
    let start = option_value(args, "rangeStart").and_then(|v| v.parse::<isize>().ok()).filter(|v| *v >= 0).map(|v| v as usize).unwrap_or(0).min(scene.views.len());
    let requested = option_value(args, "rangeSize").and_then(|v| v.parse::<isize>().ok()).filter(|v| *v >= 0).map(|v| v as usize).unwrap_or(scene.views.len());
    let end = (start.saturating_add(requested)).min(scene.views.len());
    let estimated_view_costs = estimate_view_costs(&scene, args);
    if std::env::var_os("FAST_DEPTHMAP_WORKER").is_none() {
        if let Some(processed) = run_multi_gpu_workers(args, start, end, &estimated_view_costs)? {
            write_native_status(output, args, started.elapsed(), scene.views.len(), processed)?;
            eprintln!("[fast_depthMapEstimation][timing] node work finished ({})", stamp());
            return Ok(true);
        }
    }
    let pipeline = std::sync::Arc::new(ViewPipeline::new(args, scene, images_folder)?);
    if std::env::var("FAST_DEPTHMAP_SERVE").as_deref() == Ok("1") {
        return pipeline.serve().map(|_| true);
    }
    pipeline.init_gpu()?;
    // Batch mode (single device or explicit range): decode every image the
    // range needs once, in parallel, then process the views in order.
    let load_started = Instant::now();
    let needed = (start..end).flat_map(|index| pipeline.needed_images(index)).collect::<std::collections::BTreeSet<_>>();
    pipeline.cache.ensure(&needed.iter().copied().collect::<Vec<_>>())?;
    eprintln!("[fast_depthMapEstimation][timing] image load: {} views decoded in {:.3}s", needed.len(), load_started.elapsed().as_secs_f64());
    for index in start..end {
        pipeline.process_view(index, output)?;
    }
    write_native_status(output, args, started.elapsed(), pipeline.scene.views.len(), end.saturating_sub(start))?;
    Ok(true)
}

/// Everything a worker needs to compute depth maps for any view of the
/// scene: parsed parameters, cameras, the Vulkan device and an image cache.
/// A persistent worker keeps one instance alive for many views, so Vulkan
/// initialisation, shader compilation and image decoding are paid once.
struct ViewPipeline {
    scene: depth_map_scene::SceneFile,
    vulkan: std::sync::OnceLock<vulkan_backend::VulkanPlaneSweep>,
    cache: std::sync::Arc<ImageCache>,
    dims: Vec<(u32, u32)>,
    cameras: Vec<depth_map_core::PinholeCamera>,
    downscale: u32, sgm_scale: u32, sgm_xy_step: u32, planes: usize,
    tile_width: u32, tile_height: u32, tile_padding: u32,
    min_depth_arg: Option<f32>, max_depth_arg: Option<f32>, min_angle: f32, max_angle: f32,
    max_targets: usize, sgm_max_targets: usize, patch_radius: u32,
    sgm_params: sgm::SgmParams,
    refine_enabled: bool, refine_options: vulkan_backend::kernels::RefineOptions, refine_max_targets: usize,
    quality: QualitySettings, filter_options: vulkan_backend::kernels::FilterOptions,
}

impl ViewPipeline {
    fn new(args: &[String], scene: depth_map_scene::SceneFile, images_folder: Option<PathBuf>) -> Result<Self> {
        let downscale = option_value(args, "downscale").and_then(|v| v.parse::<u32>().ok()).unwrap_or(1).max(1);
        let sgm_scale = option_value(args, "sgmScale").and_then(|v| v.parse::<u32>().ok()).unwrap_or(1).max(1);
        let sgm_step_xy = option_value(args, "sgmStepXY").and_then(|v| v.parse::<u32>().ok()).unwrap_or(1).max(1);
        let sgm_xy_step = sgm_scale.saturating_mul(sgm_step_xy).max(1);
        let planes = option_value(args, "sgmMaxDepths").and_then(|v| v.parse::<usize>().ok()).unwrap_or(128).clamp(2, 2048);
        let tile_width = option_value(args, "tileBufferWidth").and_then(|v| v.parse::<u32>().ok()).unwrap_or(1024).max(32);
        let tile_height = option_value(args, "tileBufferHeight").and_then(|v| v.parse::<u32>().ok()).unwrap_or(1024).max(32);
        let tile_padding = option_value(args, "tilePadding").and_then(|v| v.parse::<u32>().ok()).unwrap_or(64);
        let min_depth_arg = option_value(args, "minDepth").and_then(|v| v.parse::<f32>().ok());
        let max_depth_arg = option_value(args, "maxDepth").and_then(|v| v.parse::<f32>().ok());
        let min_angle = option_value(args, "minViewAngle").and_then(|v| v.parse::<f32>().ok()).unwrap_or(2.0);
        let max_angle = option_value(args, "maxViewAngle").and_then(|v| v.parse::<f32>().ok()).unwrap_or(70.0);
        let max_targets = option_value(args, "maxTCams").and_then(|v| v.parse::<usize>().ok()).unwrap_or(10).max(1);
        // AliceVision keeps a global candidate list, then limits the actual SGM
        // volume per tile.  Do not multiply a 1500-plane run by all maxTCams.
        let sgm_max_targets = option_value(args, "sgmMaxTCamsPerTile").and_then(|v| v.parse::<usize>().ok()).unwrap_or(4).max(1);
        let patch_radius = option_value(args, "sgmWSH").and_then(|v| v.parse::<u32>().ok()).unwrap_or(4).clamp(1, 8);
        let axes = option_value(args, "sgmFilteringAxes").unwrap_or_else(|| "YX".to_string()).to_ascii_uppercase();
        let sgm_params = sgm::SgmParams {
            p1: option_value(args, "sgmP1").and_then(|v| v.parse::<f32>().ok()).unwrap_or(10.0),
            p2: option_value(args, "sgmP2Weighting").and_then(|v| v.parse::<f32>().ok()).unwrap_or(100.0),
            gamma_c: option_value(args, "sgmGammaC").and_then(|v| v.parse::<f32>().ok()).unwrap_or(5.5),
            gamma_p: option_value(args, "sgmGammaP").and_then(|v| v.parse::<f32>().ok()).unwrap_or(8.0),
            directions: if axes.contains('X') && axes.contains('Y') { 4 } else { 2 },
            max_similarity: option_value(args, "sgmMaxSimilarity").and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0),
            filter_x: axes.contains('X') || !axes.contains('Y'),
            filter_y: axes.contains('Y') || !axes.contains('X'),
        };
        let refine_enabled = option_bool(args, "refineEnabled").unwrap_or(true);
        let quality = QualitySettings::from_args(args);
        vulkan_backend::kernels::set_sgm_select_options(vulkan_backend::kernels::SgmSelectOptions { reject_range_boundary: quality.enabled && quality.reject_range_boundary, min_margin: if quality.enabled { quality.sgm_min_margin } else { 0.0 } });
        let refine_options = vulkan_backend::kernels::RefineOptions {
            half_nb_depths: option_value(args, "refineHalfNbDepths").and_then(|v| v.parse::<u32>().ok()).unwrap_or(15).clamp(1, 32),
            subsampling: option_value(args, "refineSubsampling").and_then(|v| v.parse::<f32>().ok()).unwrap_or(10.0).max(1.0),
            wsh: option_value(args, "refineWSH").and_then(|v| v.parse::<u32>().ok()).unwrap_or(3).clamp(1, 7),
            gamma_c: option_value(args, "refineGammaC").and_then(|v| v.parse::<f32>().ok()).unwrap_or(15.5),
            gamma_p: option_value(args, "refineGammaP").and_then(|v| v.parse::<f32>().ok()).unwrap_or(8.0),
            min_consistent_views: if quality.enabled { quality.min_consistent_views } else { 0 },
            ncc_threshold: quality.consistency_ncc,
            interp_tolerance: quality.interp_tolerance,
        };
        let refine_max_targets = option_value(args, "refineMaxTCamsPerTile").and_then(|v| v.parse::<usize>().ok()).unwrap_or(4).max(1);
        // AliceVision refines at the prepared-image raster divided by
        // refineScale * refineStepXY (Meshroom default 1 x 1).
        let refine_div = option_value(args, "refineScale").and_then(|v| v.parse::<u32>().ok()).unwrap_or(1).max(1)
            .saturating_mul(option_value(args, "refineStepXY").and_then(|v| v.parse::<u32>().ok()).unwrap_or(1).max(1))
            .min(sgm_xy_step);
        let filter_options = vulkan_backend::kernels::FilterOptions { radius: 2, min_support: quality.filter_min_support, relative_tolerance: quality.filter_tolerance };
        eprintln!("[fast_depthMapEstimation][info] quality filters: {:?}", quality);
        let vulkan = std::sync::OnceLock::new();
        // Cameras only need image dimensions; read them from the image headers
        // so a worker never decodes views it does not use.
        let dims = scene.views.iter().map(|view| -> Result<(u32, u32)> {
            let path = view.image_path(images_folder.as_deref());
            let (w, h) = image::ImageReader::open(&path)?.with_guessed_format()?.into_dimensions().with_context(|| format!("cannot read image header {}", path.display()))?;
            Ok(((w / downscale).max(1), (h / downscale).max(1)))
        }).collect::<Result<Vec<_>>>()?;
        let cameras = scene.views.iter().zip(&dims).map(|(view, &(w, h))| if sgm_xy_step > 1 { view.camera((w / sgm_xy_step).max(1), (h / sgm_xy_step).max(1)) } else { view.camera(w, h) }).collect::<Vec<_>>();
        let paths = scene.views.iter().map(|view| view.image_path(images_folder.as_deref())).collect::<Vec<_>>();
        let cache_mb = env::var("FAST_DEPTHMAP_IMAGE_CACHE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(3072);
        let cache = std::sync::Arc::new(ImageCache::new(paths, downscale, sgm_xy_step, refine_div, cache_mb));
        Ok(Self { scene, vulkan, cache, dims, cameras, downscale, sgm_scale, sgm_xy_step, planes, tile_width, tile_height, tile_padding, min_depth_arg, max_depth_arg, min_angle, max_angle, max_targets, sgm_max_targets, patch_radius, sgm_params, refine_enabled, refine_options, refine_max_targets, quality, filter_options })
    }

    /// Create the Vulkan device (once).  Workers call this in a background
    /// thread so image decoding of the first views overlaps the driver and
    /// pipeline initialisation.
    fn init_gpu(&self) -> Result<()> {
        if self.vulkan.get().is_some() { return Ok(()); }
        let gpu = vulkan_backend::VulkanPlaneSweep::new().context("GPU-only node cannot start without a Vulkan compute device")?;
        eprintln!("[fast_depthMapEstimation][info] Vulkan compute backend: available ({})", gpu.device_name());
        let _ = self.vulkan.set(gpu);
        Ok(())
    }

    fn gpu(&self) -> &vulkan_backend::VulkanPlaneSweep { self.vulkan.get().expect("Vulkan device initialised before processing") }

    fn targets(&self, index: usize) -> Vec<usize> {
        select_neighbors(index, &self.cameras, &self.scene.views, &self.scene.landmark_views, self.min_angle, self.max_angle, self.max_targets)
    }

    fn needed_images(&self, index: usize) -> Vec<usize> {
        let mut needed = vec![index];
        needed.extend(self.targets(index).into_iter().take(self.sgm_max_targets.max(self.refine_max_targets)));
        needed
    }

    /// Persistent worker loop.  Protocol on stdin (one command per line):
    /// `VIEW <index> <output folder>`, `HINT <index>` (prefetch images),
    /// `EXIT`.  Replies on stdout: `READY`, `DONE <index>`, `FAIL <index> <msg>`.
    /// After a failure the process exits: the Vulkan device state is no
    /// longer trustworthy and the scheduler starts a fresh worker.
    fn serve(self: std::sync::Arc<Self>) -> Result<()> {
        use std::io::{BufRead, Write};
        // Commands are read on their own thread so HINTs (image prefetch)
        // are honoured while the Vulkan device is still being created.
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        std::thread::spawn(move || { for line in std::io::stdin().lock().lines() { match line { Ok(l) => { if tx.send(l).is_err() { break; } } Err(_) => break } } });
        let gpu_init = { let me = self.clone(); std::thread::spawn(move || me.init_gpu().map_err(|e| format!("{e:#}"))) };
        let mut gpu_init = Some(gpu_init);
        let mut stdout = std::io::stdout();
        writeln!(stdout, "READY")?; stdout.flush()?;
        for line in rx {
            let mut parts = line.splitn(3, ' ');
            match parts.next().unwrap_or_default() {
                "EXIT" => {
                    // Free the Vulkan device explicitly and leave
                    // the process immediately, so the GPU is handed back to
                    // the system as soon as the node is done (no lingering
                    // helper threads, no deferred teardown).
                    let device = self.vulkan.get().map(|g| g.device_name().to_string()).unwrap_or_default();
                    let started = Instant::now();
                    if let Some(gpu) = self.vulkan.get() { gpu.release_all(); }
                    eprintln!("[fast_depthMapEstimation][info] worker on {device}: GPU resources released in {:.3}s, exiting", started.elapsed().as_secs_f64());
                    let _ = stdout.flush();
                    std::process::exit(0);
                }
                "HINT" => {
                    if let Some(index) = parts.next().and_then(|v| v.parse::<usize>().ok()).filter(|i| *i < self.scene.views.len()) {
                        let needed = self.needed_images(index);
                        let cache = self.cache.clone();
                        std::thread::spawn(move || { let _ = cache.ensure(&needed); });
                    }
                }
                "PREFETCH" => {
                    // Decode the images of every view this worker
                    // is likely to receive, in that order, on one background
                    // thread, so decoding stays ahead of the GPU instead of
                    // only one view ahead.  Bounded by half the cache budget.
                    let order = parts.next().unwrap_or_default().split(',').filter_map(|v| v.parse::<usize>().ok()).filter(|i| *i < self.scene.views.len()).collect::<Vec<_>>();
                    let me = self.clone();
                    std::thread::spawn(move || {
                        let mut seen = std::collections::HashSet::new();
                        for view in order {
                            for image in me.needed_images(view) {
                                if !seen.insert(image) { continue; }
                                if me.cache.loaded_bytes() * 2 > me.cache.budget_bytes { return; }
                                let _ = me.cache.get(image);
                            }
                        }
                    });
                }
                "VIEW" => {
                    let Some(index) = parts.next().and_then(|v| v.parse::<usize>().ok()).filter(|i| *i < self.scene.views.len()) else { continue; };
                    let out = PathBuf::from(parts.next().unwrap_or_default());
                    let ready = match gpu_init.take() { Some(handle) => handle.join().map_err(|_| "Vulkan initialisation panicked".to_string()).and_then(|r| r), None => Ok(()) };
                    let result = ready.map_err(|e| anyhow::anyhow!(e))
                        .and_then(|_| fs::create_dir_all(&out).map_err(anyhow::Error::from))
                        .and_then(|_| { let t = Instant::now(); let r = self.cache.ensure(&self.needed_images(index)); let waited = t.elapsed().as_secs_f64(); if waited > 0.05 { eprintln!("[fast_depthMapEstimation][timing] view index {index}: waited {waited:.3}s for image decoding"); } r })
                        .and_then(|_| self.process_view(index, &out));
                    match result {
                        Ok(()) => { writeln!(stdout, "DONE {index}")?; stdout.flush()?; }
                        Err(error) => {
                            eprintln!("[fast_depthMapEstimation][error] worker: view index {index} failed: {error:#}");
                            writeln!(stdout, "FAIL {index} {}", format!("{error:#}").replace('\n', " "))?; stdout.flush()?;
                            std::process::exit(3);
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn process_view(&self, index: usize, output: &Path) -> Result<()> {
        let scene = &self.scene;
        let cameras = &self.cameras;
        let vulkan = self.gpu();
        let target_indices = self.targets(index);
        if target_indices.is_empty() {
            eprintln!("[fast_depthMapEstimation][warn] view {} has no usable target camera; no depth map written", scene.views[index].view_id);
            return Ok(());
        }
        let view_name = scene.views[index].view_id.clone();
        let view_started = Instant::now();
        validation_fault_injection(index, &output.to_path_buf())?;
        vulkan.trim_textures(64);
        let _ = vulkan.take_gpu_wait_secs();
        let mut needed = vec![index];
        needed.extend(target_indices.iter().take(self.sgm_max_targets.max(self.refine_max_targets)).copied());
        let images = needed.iter().map(|&i| self.cache.get(i).map(|img| (i, img))).collect::<Result<std::collections::HashMap<_, _>>>()?;
        let reference = &images[&index];
        let reference_camera = cameras[index];
        let view_id = view_name.parse::<u32>().unwrap_or(index as u32);
        let (default_min_depth, default_max_depth) = estimate_view_depth_range(&reference_camera, cameras, &scene.landmarks, &scene.landmark_views, view_id, index);
        let min_depth = self.min_depth_arg.unwrap_or(default_min_depth);
        let max_depth = self.max_depth_arg.unwrap_or(default_max_depth);
        let target_cameras = target_indices.iter().map(|&t| cameras[t]).collect::<Vec<_>>();
        let depth_planes: &'static [f32] = Box::leak(sgm::build_depth_planes_alicevision(&reference_camera, &target_cameras, min_depth, max_depth, self.planes, self.downscale, self.min_angle, self.max_angle).into_boxed_slice());
        let config = depth_map_core::PlaneSweepConfig { min_depth, max_depth, planes: self.planes, patch_radius: self.patch_radius, depth_planes: Some(depth_planes), output_roi: None };
        let gpu_started = Instant::now();
        let sgm_target_indices = target_indices.iter().copied().take(self.sgm_max_targets).collect::<Vec<_>>();
        let tiled_targets = sgm_target_indices.iter().map(|&t| (&images[&t].luma, cameras[t], Some((&reference.rgb, &images[&t].rgb)))).collect::<Vec<_>>();
        let target_view_ids = sgm_target_indices.iter().map(|&t| scene.views[t].view_id.parse::<u32>().unwrap_or(t as u32)).collect::<Vec<_>>();
        let (downscale, sgm_xy_step, sgm_scale) = (self.downscale, self.sgm_xy_step, self.sgm_scale);
        let sgm_result = vulkan.estimate_tiled_sgm_rgb(&reference.luma, &tiled_targets, reference_camera, config, &scene.landmarks, &scene.landmark_views, &scene.landmark_observations, view_id, &target_view_ids, (downscale * sgm_xy_step) as f32, sgm_scale as f32 / sgm_xy_step as f32, sgm_xy_step as f32, self.tile_width, self.tile_height, self.tile_padding, self.sgm_params)
            .map_err(|error| device_failure(vulkan, &view_name, "SGM", error))?;
        let gpu_elapsed = gpu_started.elapsed();
        let sgm_wait = vulkan.take_gpu_wait_secs();
        let sgm_valid = valid_ratio(&sgm_result.depth);
        let (output_width, output_height) = self.dims[index];
        let refine_started = Instant::now();
        let mut stage_log = String::new();
        let filter_on = self.quality.enabled && self.quality.filter_min_support > 0;
        let mut filter_done = false;
        let mut result = if self.refine_enabled {
            let refine_reference = reference.luma_refine.as_ref().context("refine image missing")?;
            let (rw, rh) = refine_reference.dimensions();
            let refine_camera = scene.views[index].camera(rw, rh);
            let refine_targets = target_indices.iter().take(self.refine_max_targets.min(8)).map(|&t| {
                let image = images[&t].luma_refine.as_ref().expect("refine image loaded for every target");
                (scene.views[t].view_id.parse::<u32>().unwrap_or(t as u32), image, scene.views[t].camera(image.width(), image.height()))
            }).collect::<Vec<_>>();
            // Fuse the outlier filter into the refine submission when the
            // refine raster is the output raster (Meshroom default).
            let fused_filter = (filter_on && (rw, rh) == (output_width, output_height)).then_some(self.filter_options);
            let (refined, stats, filter_stats) = if env::var("FAST_DEPTHMAP_LEGACY_REFINE").as_deref() == Ok("1") {
                let buffer_targets = refine_targets.iter().map(|(_, image, camera)| (*image, *camera)).collect::<Vec<_>>();
                vulkan.refine_map_gpu_buffers(&sgm_result, refine_reference, refine_camera, &buffer_targets, self.refine_options).map(|(r, s)| (r, s, None))
            } else {
                vulkan.refine_map_gpu(&sgm_result, view_id, refine_reference, refine_camera, &refine_targets, self.refine_options, fused_filter)
            }.map_err(|error| device_failure(vulkan, &view_name, "refine", error))?;
            stage_log.push_str(&format!(" refine_valid={} refine_unmatched={} consistency_rejected={}", stats.valid, stats.rejected_a, stats.rejected_b));
            if let Some(fs) = filter_stats { filter_done = true; stage_log.push_str(&format!(" filter_removed={}", fs.rejected_a)); }
            refined
        } else {
            sgm_result
        };
        let refine_elapsed = refine_started.elapsed();
        let refine_wait = vulkan.take_gpu_wait_secs();
        if result.width != output_width || result.height != output_height {
            result = upscale_result(result, output_width, output_height);
        }
        let filter_started = Instant::now();
        if filter_on && !filter_done {
            let before = valid_ratio(&result.depth);
            let (filtered, stats) = vulkan.filter_depth_gpu(&result, self.filter_options).map_err(|error| device_failure(vulkan, &view_name, "outlier filter", error))?;
            stage_log.push_str(&format!(" filter_removed={} ({:.2}% of valid)", stats.rejected_a, 100.0 * stats.rejected_a as f64 / (before * (result.depth.len() as f64)).max(1.0)));
            result = filtered;
        }
        let filter_elapsed = filter_started.elapsed();
        let write_started = Instant::now();
        let source_dimensions = Some((scene.views[index].width.as_ref().and_then(depth_map_scene::FlexibleU32::value).unwrap_or(result.width), scene.views[index].height.as_ref().and_then(depth_map_scene::FlexibleU32::value).unwrap_or(result.height)));
        let write_camera = scene.views[index].camera(result.width, result.height);
        depth_map_core::write_depth_maps_with_camera(&result, output, &view_name, Some(&write_camera), downscale, source_dimensions)?;
        eprintln!("[fast_depthMapEstimation][timing] view={view_name} device=\"{}\" sgm_gpu={:.3}s (gpu_wait {:.3}s) refine={:.3}s (gpu_wait {:.3}s) filter={:.3}s write={:.3}s total={:.3}s", vulkan.device_name(), gpu_elapsed.as_secs_f64(), sgm_wait, refine_elapsed.as_secs_f64(), refine_wait, filter_elapsed.as_secs_f64(), write_started.elapsed().as_secs_f64(), view_started.elapsed().as_secs_f64());
        eprintln!("[fast_depthMapEstimation][quality] view={view_name} sgm_valid={:.2}% final_valid={:.2}%{stage_log}", 100.0 * sgm_valid, 100.0 * valid_ratio(&result.depth));
        Ok(())
    }
}

/// Decoded view images shared between views (neighbours overlap heavily).
/// Every entry is decoded at most once; concurrent requests wait for the
/// first decoder.  Least-recently-used entries are dropped above the budget.
struct ImageCache {
    paths: Vec<PathBuf>, downscale: u32, sgm_xy_step: u32, refine_div: u32, budget_bytes: usize,
    slots: std::sync::Mutex<(std::collections::HashMap<usize, (std::sync::Arc<std::sync::OnceLock<Result<std::sync::Arc<ViewImages>, String>>>, u64)>, u64)>,
}

impl ImageCache {
    fn new(paths: Vec<PathBuf>, downscale: u32, sgm_xy_step: u32, refine_div: u32, budget_mb: usize) -> Self {
        Self { paths, downscale, sgm_xy_step, refine_div, budget_bytes: budget_mb.max(256) << 20, slots: std::sync::Mutex::new((std::collections::HashMap::new(), 0)) }
    }

    fn get(&self, index: usize) -> Result<std::sync::Arc<ViewImages>> {
        let slot = {
            let mut guard = self.slots.lock().expect("image cache poisoned");
            guard.1 += 1;
            let tick = guard.1;
            let entry = guard.0.entry(index).or_insert_with(|| (std::sync::Arc::new(std::sync::OnceLock::new()), tick));
            entry.1 = tick;
            entry.0.clone()
        };
        let value = slot.get_or_init(|| load_view_images(&self.paths[index], self.downscale, self.sgm_xy_step, self.refine_div).map(std::sync::Arc::new).map_err(|e| format!("{e:#}")));
        let result = value.clone().map_err(|e| anyhow::anyhow!(e));
        if result.is_err() { self.slots.lock().expect("image cache poisoned").0.remove(&index); }
        self.evict();
        result
    }

    fn loaded_bytes(&self) -> usize {
        let guard = self.slots.lock().expect("image cache poisoned");
        guard.0.values().filter_map(|(slot, _)| slot.get().and_then(|r| r.as_ref().ok()).map(|v| v.luma.as_raw().len() + v.rgb.as_raw().len() + v.luma_refine.as_ref().map_or(0, |i| i.as_raw().len()))).sum()
    }

    fn ensure(&self, indices: &[usize]) -> Result<()> {
        use rayon::prelude::*;
        indices.par_iter().map(|&i| self.get(i).map(|_| ())).collect::<Result<Vec<_>>>().map(|_| ())
    }

    fn evict(&self) {
        let mut guard = self.slots.lock().expect("image cache poisoned");
        let size_of = |v: &ViewImages| v.luma.as_raw().len() + v.rgb.as_raw().len() + v.luma_refine.as_ref().map_or(0, |i| i.as_raw().len());
        loop {
            let total: usize = guard.0.values().filter_map(|(slot, _)| slot.get().and_then(|r| r.as_ref().ok()).map(|v| size_of(v))).sum();
            if total <= self.budget_bytes || guard.0.len() <= 12 { break; }
            let Some((&oldest, _)) = guard.0.iter().filter(|(_, (slot, _))| slot.get().is_some()).min_by_key(|(_, (_, tick))| *tick) else { break; };
            guard.0.remove(&oldest);
        }
    }
}

/// Images of one view at the three rasters used by the pipeline.
struct ViewImages { luma: image::GrayImage, rgb: image::RgbImage, luma_refine: Option<image::GrayImage> }

/// Decode a prepared image once and derive the SGM luma/RGB rasters and the
/// refine luma raster.
fn load_view_images(path: &Path, downscale: u32, sgm_xy_step: u32, refine_div: u32) -> Result<ViewImages> {
    use image::imageops::{resize, FilterType};
    let decoded = image::ImageReader::open(path)?.with_guessed_format()?.decode().with_context(|| format!("cannot decode {}", path.display()))?;
    let shrink_luma = |image: image::GrayImage, div: u32| if div > 1 { resize(&image, (image.width() / div).max(1), (image.height() / div).max(1), FilterType::Triangle) } else { image };
    let shrink_rgb = |image: image::RgbImage, div: u32| if div > 1 { resize(&image, (image.width() / div).max(1), (image.height() / div).max(1), FilterType::Triangle) } else { image };
    let luma_full = shrink_luma(decoded.to_luma8(), downscale);
    let rgb_full = shrink_rgb(decoded.to_rgb8(), downscale);
    drop(decoded);
    let luma = shrink_luma(luma_full.clone(), sgm_xy_step);
    let rgb = shrink_rgb(rgb_full, sgm_xy_step);
    let luma_refine = Some(if refine_div == sgm_xy_step { luma.clone() } else { shrink_luma(luma_full, refine_div) });
    Ok(ViewImages { luma, rgb, luma_refine })
}

/// Scheduler validation hooks, only active together with the explicit
/// software-device validation switch.  Each fault fires once (marker file).
fn validation_fault_injection(index: usize, _output: &PathBuf) -> Result<()> {
    if !vulkan_backend::allow_cpu_validation_device() { return Ok(()); }
    let Ok(markers) = env::var("FAST_DEPTHMAP_TEST_MARKER_DIR") else { return Ok(()); };
    let fire = |kind: &str| -> bool {
        if env::var(format!("FAST_DEPTHMAP_TEST_{kind}_ONCE_VIEW")).ok().and_then(|v| v.parse::<usize>().ok()) != Some(index) { return false; }
        let marker = Path::new(&markers).join(format!("{kind}_{index}"));
        if marker.exists() { return false; }
        let _ = fs::write(&marker, b"1");
        true
    };
    if fire("FAIL") { bail!("validation fault injection: simulated device loss on view index {index}"); }
    if fire("STALL") { eprintln!("[fast_depthMapEstimation][warn] validation fault injection: stalling view index {index}"); std::thread::sleep(std::time::Duration::from_secs(100_000)); }
    Ok(())
}

fn valid_ratio(depth: &[f32]) -> f64 {
    depth.iter().filter(|d| **d > 0.0 && d.is_finite()).count() as f64 / depth.len().max(1) as f64
}

/// Attach the device, view and last Vulkan step to a GPU failure.  The
/// parent scheduler parses the `[device-failure]` line for its retry logic.
fn device_failure(gpu: &vulkan_backend::VulkanPlaneSweep, view: &str, stage: &str, error: anyhow::Error) -> anyhow::Error {
    let microtile = std::env::var("FAST_DEPTHMAP_MICROTILE_WIDTH").unwrap_or_else(|_| "default".into());
    let in_flight = std::env::var("FAST_DEPTHMAP_TILE_IN_FLIGHT").unwrap_or_else(|_| "3".into());
    eprintln!("[fast_depthMapEstimation][device-failure] device=\"{}\" view={view} stage={stage} microtile={microtile}x64 in_flight={in_flight} last_vulkan_step=\"{}\" error=\"{error:#}\"", gpu.device_name(), gpu.last_step());
    error.context(format!("view {view}: {stage} failed on {} (last Vulkan step: {})", gpu.device_name(), gpu.last_step()))
}

/// GPU-side robustness filters.  All are switchable from the command line so
/// performance can be measured with and without them (`--nativeQualityFilters 0`).
#[derive(Debug, Clone, Copy)]
struct QualitySettings {
    enabled: bool,
    reject_range_boundary: bool,
    sgm_min_margin: f32,
    min_consistent_views: u32,
    consistency_ncc: f32,
    interp_tolerance: f32,
    filter_min_support: u32,
    filter_tolerance: f32,
}

impl QualitySettings {
    fn from_args(args: &[String]) -> Self {
        let f = |name: &str, default: f32| option_value(args, name).and_then(|v| v.parse::<f32>().ok()).unwrap_or(default);
        let u = |name: &str, default: u32| option_value(args, name).and_then(|v| v.parse::<u32>().ok()).unwrap_or(default);
        Self {
            enabled: option_bool(args, "nativeQualityFilters").unwrap_or(true),
            reject_range_boundary: option_bool(args, "nativeRejectRangeBoundary").unwrap_or(true),
            sgm_min_margin: f("nativeSgmMinMargin", 0.0),
            min_consistent_views: u("nativeMinConsistentViews", 0), // opt-in: rejects ~35% of pixels on the 6-view set
            consistency_ncc: f("nativeConsistencyNcc", 0.2),
            interp_tolerance: f("nativeInterpTolerance", 0.01),
            filter_min_support: u("nativeOutlierMinSupport", 5),
            filter_tolerance: f("nativeOutlierTolerance", 0.01),
        }
    }
}

/// Split a Meshroom range over independent Vulkan processes.  Vulkan devices
/// are not interchangeable queue objects: each worker owns its own instance,
/// logical device, command pool and scratch allocator.  Process isolation also
/// avoids the external-synchronization requirements of sharing an ash queue
/// or command pool between Rust threads.
fn estimate_view_costs(scene: &depth_map_scene::SceneFile, args: &[String]) -> Vec<f64> {
    let downscale = option_value(args, "downscale").and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0).max(1.0);
    let sgm_scale = option_value(args, "sgmScale").and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0).max(1.0);
    let step_xy = option_value(args, "sgmStepXY").and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0).max(1.0);
    let planes = option_value(args, "sgmMaxDepths").and_then(|v| v.parse::<f64>().ok()).unwrap_or(128.0).max(2.0);
    let targets = option_value(args, "sgmMaxTCamsPerTile").and_then(|v| v.parse::<f64>().ok()).unwrap_or(4.0).max(1.0);
    let patch_radius = option_value(args, "sgmWSH").and_then(|v| v.parse::<f64>().ok()).unwrap_or(4.0).clamp(1.0, 8.0);
    let patch_area = (2.0 * patch_radius + 1.0).powi(2);
    scene.views.iter().map(|view| {
        let width = view.width.as_ref().and_then(depth_map_scene::FlexibleU32::value).unwrap_or(1920) as f64;
        let height = view.height.as_ref().and_then(depth_map_scene::FlexibleU32::value).unwrap_or(1080) as f64;
        let pixels = (width / (downscale * sgm_scale * step_xy)).max(1.0) * (height / (downscale * sgm_scale * step_xy)).max(1.0);
        // This is a relative work unit, not a predicted wall-clock time.
        // It captures the dominant terms before a view is rendered and is
        // refined online by the per-device EWMA throughput measurement.
        pixels * planes * targets * patch_area
    }).collect()
}

fn run_multi_gpu_workers(args: &[String], start: usize, end: usize, view_costs: &[f64]) -> Result<Option<usize>> {
    let requested = option_value(args, "nbGPUs").and_then(|v| v.parse::<usize>().ok());
    let Some(requested) = requested else { return Ok(None); };
    let devices = vulkan_backend::VulkanPlaneSweep::enumerate_devices()?;
    eprintln!("[fast_depthMapEstimation][timing] Vulkan devices enumerated: {} ({})", devices.len(), stamp());
    if devices.len() < 2 || end.saturating_sub(start) < 1 { return Ok(None); }
    let count = if requested == 0 { devices.len() } else { requested.min(devices.len()) };
    if count < 2 { return Ok(None); }
    let selected = &devices[..count];
    let plane_count = option_value(args, "sgmMaxDepths").and_then(|v| v.parse::<usize>().ok()).unwrap_or(128);
    let sgm_targets = option_value(args, "sgmMaxTCamsPerTile").and_then(|v| v.parse::<usize>().ok()).unwrap_or(4).max(1);
    let preflight_min_views = option_value(args, "nativeMicrotilePreflightMinViews")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(50);
    let view_count = end.saturating_sub(start);
    let run_preflight = plane_count > 512 && (preflight_min_views == 0 || view_count >= preflight_min_views);
    let microtile_widths = if run_preflight {
        preflight_microtiles(selected, plane_count, sgm_targets)?
    } else {
        selected.iter().map(|device| {
            let nvidia = device.name.to_ascii_lowercase().contains("nvidia");
            // Four target cameras multiply the cost of every microtile.  On
            // large depth volumes keep Intel at the same watchdog-safe width
            // as NVIDIA; with two or fewer targets its larger default remains
            // useful for throughput.
            if nvidia || (plane_count > 512 && sgm_targets >= 4) { 128usize } else { 256usize }
        }).collect::<Vec<_>>()
    };
    if plane_count > 512 {
        if run_preflight {
            eprintln!("[fast_depthMapEstimation][info] microtile preflight enabled for {} views (threshold={})", view_count, preflight_min_views);
        } else {
            eprintln!("[fast_depthMapEstimation][info] microtile preflight skipped for {} views (threshold={}); using robust per-device defaults", view_count, preflight_min_views);
        }
    }
    // One persistent worker per device.  (A second slot per device is still
    // available via --nativePipelineSlots 2 for experiments.)
    let pipeline_factor = option_value(args, "nativePipelineSlots").and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 2);
    let worker_count = selected.len().saturating_mul(pipeline_factor).min(end - start).max(1);
    let total_cpu_threads = std::thread::available_parallelism().map(|value| value.get()).unwrap_or(1);
    let worker_cpu_threads = (total_cpu_threads / worker_count).max(1);
    eprintln!("[fast_depthMapEstimation][info] nbGPUs={requested}: starting {worker_count} persistent Vulkan worker(s) ({pipeline_factor} per device, {worker_cpu_threads} CPU thread(s) each)");
    for device in selected {
        eprintln!("[fast_depthMapEstimation][info] Vulkan worker candidate {}: {} ({})", device.index, device.name, if device.discrete { "discrete" } else if device.integrated { "integrated" } else { "other" });
    }

    // Scheduling model
    // ----------------
    // * Persistent worker processes, one per device.  Each owns its Vulkan
    //   instance, compiled pipelines and an image cache, and receives single
    //   views over stdin.  Process isolation keeps a lost device contained.
    // * View-level work stealing (largest estimated work first).  While a
    //   worker computes, the scheduler sends a HINT for the view it will most
    //   likely receive next so its images are decoded in the background.
    // * Tail control: a free device does not take one of the last views if
    //   a faster device is predicted to finish it clearly earlier.
    // * Failures: the worker exits, its view is re-queued (preferably for the
    //   other device), the device is downshifted (smaller microtile, one
    //   dispatch in flight) and its worker restarted; two consecutive
    //   failures quarantine the device while another healthy one remains.
    //   A view fails the node after --nativeMaxViewAttempts attempts.
    // * Stalls are never aborted by a timeout: an idle device speculatively
    //   recomputes a view that runs far beyond its prediction into a
    //   temporary folder; only after one copy has finished is the other one
    //   terminated (and its worker restarted).
    let total = end - start;
    let output = option_path(args, "output")?.context("missing --output")?;
    let executable = env::current_exe().context("cannot locate depth-map executable for GPU workers")?;
    let mut base_args = Vec::with_capacity(args.len());
    let mut index = 0;
    while index < args.len() {
        let key = args[index].trim_start_matches('-');
        if key == "rangeStart" || key == "rangeSize" || key == "nbGPUs" { index += 2; continue; }
        base_args.push(args[index].clone());
        index += 1;
    }
    base_args.extend(["--nbGPUs".to_string(), "1".to_string()]);
    let max_attempts = option_value(args, "nativeMaxViewAttempts").and_then(|v| v.parse::<u32>().ok()).unwrap_or(3).max(1);
    let stall_factor = option_value(args, "nativeStallFactor").and_then(|v| v.parse::<f64>().ok()).unwrap_or(4.0).max(1.5);
    let stall_min_secs = option_value(args, "nativeStallMinSeconds").and_then(|v| v.parse::<f64>().ok()).unwrap_or(120.0).max(10.0);
    let speculation = option_bool(args, "nativeSpeculativeRetry").unwrap_or(true);
    const MICROTILE_STEPS: [usize; 6] = [256, 192, 160, 128, 96, 64];

    struct DeviceState { rate: f64, samples: u32, consecutive_failures: u32, quarantined: bool, microtile: usize, in_flight: usize }
    struct Task { view: usize, started: Instant, work: f64, tmp: Option<PathBuf>, backup_of: Option<usize> }
    struct Worker { device: usize, generation: u64, child: std::process::Child, stdin: std::process::ChildStdin, ready: bool, task: Option<Task>, has_backup_running: bool, reserved: Option<usize> }
    enum Event { Line(usize, u64, String), Closed(usize, u64) }

    let mut devices = selected.iter().zip(&microtile_widths).map(|(device, &microtile)| DeviceState {
        rate: if device.discrete { 1.20 } else if device.integrated { 0.85 } else { 1.0 }, samples: 0, consecutive_failures: 0, quarantined: false, microtile, in_flight: 3,
    }).collect::<Vec<_>>();
    let average_work = view_costs.get(start..end).unwrap_or(&[]).iter().sum::<f64>() / total.max(1) as f64;
    let work_of = |view: usize| view_costs.get(view).copied().unwrap_or(average_work).max(1.0);
    let (event_tx, event_rx) = std::sync::mpsc::channel::<Event>();
    let mut generation_counter = 0u64;
    let spawn_worker = |slot: usize, device: usize, state: &DeviceState, generation: u64| -> Result<Worker> {
        use std::io::BufRead;
        let mut child = Command::new(&executable)
            .args(&base_args)
            .env("FAST_DEPTHMAP_WORKER", "1")
            .env("FAST_DEPTHMAP_SERVE", "1")
            .env("FAST_DEPTHMAP_VULKAN_DEVICE", selected[device].index.to_string())
            .env("FAST_DEPTHMAP_MICROTILE_WIDTH", state.microtile.to_string())
            .env("FAST_DEPTHMAP_TILE_IN_FLIGHT", state.in_flight.to_string())
            .env("RAYON_NUM_THREADS", worker_cpu_threads.to_string())
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .with_context(|| format!("cannot start Vulkan worker on {}", selected[device].name))?;
        let stdin = child.stdin.take().context("worker stdin")?;
        let stdout = child.stdout.take().context("worker stdout")?;
        let tx = event_tx.clone();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(stdout).lines() {
                match line { Ok(line) => { if tx.send(Event::Line(slot, generation, line)).is_err() { return; } } Err(_) => break }
            }
            let _ = tx.send(Event::Closed(slot, generation));
        });
        Ok(Worker { device, generation, child, stdin, ready: false, task: None, has_backup_running: false, reserved: None })
    };
    let send = |worker: &mut Worker, line: String| -> bool { use std::io::Write; writeln!(worker.stdin, "{line}").and_then(|_| worker.stdin.flush()).is_ok() };

    // Largest estimated work first (classic LPT ordering for a short tail).
    let mut queue: std::collections::VecDeque<usize> = { let mut v = (start..end).collect::<Vec<_>>(); v.sort_by(|a, b| work_of(*b).total_cmp(&work_of(*a)).then(a.cmp(b))); v.into() };
    let mut workers: Vec<Option<Worker>> = Vec::with_capacity(worker_count);
    for slot in 0..worker_count {
        let device = slot % selected.len();
        generation_counter += 1;
        let mut worker = spawn_worker(slot, device, &devices[device], generation_counter)?;
        // Prefetch the view this worker will most likely receive first, while
        // it is still creating its Vulkan device.
        if let Some(&first) = queue.get(slot) { worker.reserved = Some(first); let _ = send(&mut worker, format!("HINT {first}")); }
        // Then everything else, the views this worker most likely gets
        // (every worker_count-th in LPT order) first.
        let mut order = queue.iter().skip(slot).step_by(worker_count).copied().collect::<Vec<_>>();
        order.extend(queue.iter().enumerate().filter(|(i, _)| *i < slot || (*i - slot) % worker_count != 0).map(|(_, v)| *v));
        let _ = send(&mut worker, format!("PREFETCH {}", order.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")));
        workers.push(Some(worker));
    }
    let shutdown = |workers: &mut Vec<Option<Worker>>, kill: bool| {
        // All results are written at this point.  Ask every worker to
        // release its device and exit; a worker that does not exit within
        // the grace period is terminated so no GPU stays occupied after the
        // node has finished.
        for worker in workers.iter_mut().flatten() {
            if kill { let _ = worker.child.kill(); } else { use std::io::Write; let _ = writeln!(worker.stdin, "EXIT"); let _ = worker.stdin.flush(); }
        }
        let grace = std::time::Duration::from_secs(option_value(args, "nativeWorkerExitGraceSeconds").and_then(|v| v.parse::<u64>().ok()).unwrap_or(20));
        let started = Instant::now();
        for worker in workers.iter_mut().flatten() {
            loop {
                match worker.child.try_wait() {
                    Ok(Some(_)) | Err(_) => break,
                    Ok(None) if started.elapsed() > grace => {
                        eprintln!("[fast_depthMapEstimation][warn] worker on {} did not exit within {}s after the last view; terminating it to release the GPU", selected[worker.device].name, grace.as_secs());
                        let _ = worker.child.kill(); let _ = worker.child.wait(); break;
                    }
                    Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
                }
            }
            if let Some(tmp) = worker.task.as_ref().and_then(|t| t.tmp.clone()) { let _ = fs::remove_dir_all(tmp); }
        }
        eprintln!("[fast_depthMapEstimation][info] all Vulkan workers exited ({:.2}s after the last view)", started.elapsed().as_secs_f64());
    };

    let mut retry: std::collections::VecDeque<(usize, Option<usize>)> = std::collections::VecDeque::new();
    let mut done = vec![false; total];
    let mut attempts = vec![0u32; total];
    let mut completed = 0usize;

    let schedule_started = Instant::now();
    let mut first_ready_logged = false;
    let result: Result<()> = (|| {
        loop {
            if completed == total { return Ok(()); }
            // ---- 1. Events.
            let first = event_rx.recv_timeout(std::time::Duration::from_millis(200));
            let mut events = Vec::new();
            if let Ok(event) = first { events.push(event); }
            while let Ok(event) = event_rx.try_recv() { events.push(event); }
            for event in events {
                let (slot, generation) = match &event { Event::Line(s, g, _) | Event::Closed(s, g) => (*s, *g) };
                let Some(worker) = workers[slot].as_mut() else { continue; };
                if worker.generation != generation { continue; }
                let device = worker.device;
                let name = selected[device].name.clone();
                let mut failed: Option<String> = None;
                match event {
                    Event::Line(_, _, line) if line == "READY" => {
                        worker.ready = true;
                        if !first_ready_logged { first_ready_logged = true; eprintln!("[fast_depthMapEstimation][timing] first worker ready after {:.2}s", schedule_started.elapsed().as_secs_f64()); }
                    }
                    Event::Line(_, _, line) if line.starts_with("DONE ") => {
                        let Some(task) = worker.task.take() else { continue; };
                        let elapsed = task.started.elapsed().as_secs_f64().max(0.001);
                        let state = &mut devices[device];
                        let measured = task.work / elapsed;
                        let alpha = if state.samples == 0 { 0.65 } else { 0.30 };
                        state.rate = alpha * measured + (1.0 - alpha) * state.rate;
                        state.samples += 1;
                        state.consecutive_failures = 0;
                        trace!("scheduler: {name} finished view index {} in {:.2}s ({:.3e} work/s, EWMA {:.3e}){}", task.view, elapsed, measured, state.rate, if task.backup_of.is_some() { " [speculative copy]" } else { "" });
                        if done[task.view - start] { if let Some(tmp) = task.tmp { let _ = fs::remove_dir_all(tmp); } continue; }
                        // Terminate the twin only now that a complete result exists.
                        for other_slot in 0..workers.len() {
                            if other_slot == slot { continue; }
                            let is_twin = workers[other_slot].as_ref().and_then(|w| w.task.as_ref()).map_or(false, |t| t.view == task.view);
                            if is_twin {
                                let mut twin = workers[other_slot].take().unwrap();
                                eprintln!("[fast_depthMapEstimation][warn] scheduler: view index {} finished on {name}; terminating the redundant copy on {} and restarting that worker", task.view, selected[twin.device].name);
                                let _ = twin.child.kill(); let _ = twin.child.wait();
                                if let Some(tmp) = twin.task.as_ref().and_then(|t| t.tmp.clone()) { let _ = fs::remove_dir_all(tmp); }
                                generation_counter += 1;
                                workers[other_slot] = Some(spawn_worker(other_slot, twin.device, &devices[twin.device], generation_counter)?);
                            }
                        }
                        let worker = workers[slot].as_mut().unwrap();
                        worker.has_backup_running = false;
                        if let Some(tmp) = task.tmp {
                            for entry in fs::read_dir(&tmp).with_context(|| format!("cannot read {}", tmp.display()))? {
                                let entry = entry?;
                                let file_name = entry.file_name();
                                let text = file_name.to_string_lossy().to_string();
                                if text.ends_with("_depthMap.exr") || text.ends_with("_simMap.exr") {
                                    let target = output.join(&file_name);
                                    if fs::rename(entry.path(), &target).is_err() { fs::copy(entry.path(), &target).with_context(|| format!("cannot move speculative result {text}"))?; }
                                }
                            }
                            let _ = fs::remove_dir_all(&tmp);
                        }
                        for w in workers.iter_mut().flatten() { if w.task.as_ref().map_or(false, |t| t.backup_of == Some(task.view)) { w.has_backup_running = false; } }
                        done[task.view - start] = true;
                        completed += 1;
                    }
                    Event::Line(_, _, line) if line.starts_with("FAIL ") => { failed = Some(line); }
                    Event::Line(_, _, _) => {}
                    Event::Closed(_, _) => { failed = Some("worker process exited".to_string()); }
                }
                if let Some(reason) = failed {
                    let mut worker = workers[slot].take().unwrap();
                    let _ = worker.child.kill(); let _ = worker.child.wait();
                    let state = &mut devices[device];
                    let task = worker.task.take();
                    eprintln!("[fast_depthMapEstimation][error] scheduler: worker on GPU {name} failed{}: microtile {}x64, in-flight {}: {reason}. See the worker's [device-failure] line for the last Vulkan step.", task.as_ref().map(|t| format!(" on view index {} after {:.1}s", t.view, t.started.elapsed().as_secs_f64())).unwrap_or_default(), state.microtile, state.in_flight);
                    state.consecutive_failures += 1;
                    let smaller = MICROTILE_STEPS.iter().copied().find(|&w| w < state.microtile).unwrap_or(64);
                    eprintln!("[fast_depthMapEstimation][warn] scheduler: downshifting {name} to microtile {smaller}x64 with 1 dispatch in flight");
                    state.microtile = smaller; state.in_flight = 1;
                    if let Some(task) = task {
                        if let Some(tmp) = &task.tmp { let _ = fs::remove_dir_all(tmp); }
                        let twin_running = workers.iter().flatten().any(|w| w.task.as_ref().map_or(false, |t| t.view == task.view));
                        if !done[task.view - start] && !twin_running {
                            attempts[task.view - start] += 1;
                            if attempts[task.view - start] >= max_attempts {
                                bail!("view index {} failed {} times (last on {name}); giving up. CPU fallback is disabled.", task.view, attempts[task.view - start]);
                            }
                            retry.push_back((task.view, Some(device)));
                        }
                        for w in workers.iter_mut().flatten() { if w.task.as_ref().map_or(false, |t| t.view == task.view) { w.has_backup_running = false; if let Some(t) = w.task.as_mut() { t.backup_of = None; } } }
                    }
                    let healthy_others = devices.iter().enumerate().any(|(i, d)| i != device && !d.quarantined);
                    if devices[device].consecutive_failures >= 2 && healthy_others {
                        devices[device].quarantined = true;
                        eprintln!("[fast_depthMapEstimation][error] scheduler: quarantining GPU {name} after {} consecutive failures; remaining work continues on the other device(s)", devices[device].consecutive_failures);
                    } else {
                        generation_counter += 1;
                        workers[slot] = Some(spawn_worker(slot, device, &devices[device], generation_counter)?);
                    }
                }
            }
            if devices.iter().all(|d| d.quarantined) { bail!("all Vulkan devices failed"); }
            if completed == total { return Ok(()); }

            // ---- 2. Assign work to idle, ready workers.
            let now = Instant::now();
            let predicted_free = |w: &Worker, devices: &Vec<DeviceState>| -> f64 {
                w.task.as_ref().map_or(0.0, |t| (t.work / devices[w.device].rate.max(1e-9) - now.duration_since(t.started).as_secs_f64()).max(0.0))
            };
            for slot in 0..workers.len() {
                let Some(worker) = workers[slot].as_ref() else { continue; };
                if !worker.ready || worker.task.is_some() || devices[worker.device].quarantined { continue; }
                let device = worker.device;
                let healthy_others = devices.iter().enumerate().any(|(i, d)| i != device && !d.quarantined);
                // a) retries
                let retry_pos = retry.iter().position(|(_, avoid)| *avoid != Some(device)).or_else(|| if healthy_others || retry.is_empty() { None } else { Some(0) });
                let mut assignment: Option<(usize, Option<PathBuf>, Option<usize>)> = None;
                if let Some(position) = retry_pos {
                    let (view, _) = retry.remove(position).unwrap();
                    eprintln!("[fast_depthMapEstimation][warn] scheduler: retrying view index {view} on {} (attempt {}, microtile {}x64)", selected[device].name, attempts[view - start] + 1, devices[device].microtile);
                    assignment = Some((view, None, None));
                } else if let Some(view) = {
                    // Prefer the view reserved (and prefetched)
                    // for this worker, then any view not reserved by another
                    // worker; steal a reservation only if nothing else is left.
                    let mine = workers[slot].as_ref().unwrap().reserved.filter(|r| queue.contains(r));
                    let others = workers.iter().enumerate().filter(|(i, _)| *i != slot).filter_map(|(_, w)| w.as_ref().and_then(|w| w.reserved)).collect::<Vec<_>>();
                    mine.or_else(|| queue.iter().copied().find(|v| !others.contains(v))).or_else(|| queue.front().copied())
                } {
                    // b) tail control: hand one of the last views to this
                    // device only if no other device would clearly finish it
                    // earlier.
                    let my_time = work_of(view) / devices[device].rate.max(1e-9);
                    let remaining = queue.len();
                    let healthy_workers = workers.iter().flatten().filter(|w| !devices[w.device].quarantined).count();
                    let better_elsewhere = remaining < healthy_workers && devices.iter().all(|d| d.samples > 0) && workers.iter().flatten().any(|w| {
                        w.device != device && !devices[w.device].quarantined && w.task.is_some()
                            && predicted_free(w, &devices) + work_of(view) / devices[w.device].rate.max(1e-9) < 0.85 * my_time
                    });
                    if !better_elsewhere { queue.retain(|v| *v != view); assignment = Some((view, None, None)); }
                } else if speculation && retry.is_empty() {
                    // c) speculative copy of a stalled view on another device
                    let known = devices.iter().filter(|d| d.samples > 0).map(|d| d.rate).collect::<Vec<_>>();
                    let mut best: Option<(usize, f64)> = None;
                    for other in workers.iter().flatten() {
                        if other.device == device || other.has_backup_running { continue; }
                        let Some(task) = other.task.as_ref() else { continue; };
                        if task.backup_of.is_some() { continue; }
                        let rate = if devices[other.device].samples > 0 { devices[other.device].rate } else if !known.is_empty() { known.iter().sum::<f64>() / known.len() as f64 } else { 0.0 };
                        let elapsed = task.started.elapsed().as_secs_f64();
                        let threshold = if rate > 0.0 { (stall_factor * task.work / rate).max(stall_min_secs) } else { 3.0 * stall_min_secs };
                        if elapsed > threshold && best.map_or(true, |(_, r)| elapsed / threshold > r) { best = Some((task.view, elapsed / threshold)); }
                    }
                    if let Some((view, _)) = best {
                        let tmp = output.join(format!(".native_speculative_{view}"));
                        let _ = fs::remove_dir_all(&tmp);
                        fs::create_dir_all(&tmp)?;
                        eprintln!("[fast_depthMapEstimation][warn] scheduler: view index {view} runs far beyond its prediction; starting a speculative copy on {}", selected[device].name);
                        for w in workers.iter_mut().flatten() { if w.task.as_ref().map_or(false, |t| t.view == view) { w.has_backup_running = true; } }
                        assignment = Some((view, Some(tmp), Some(view)));
                    }
                }
                let Some((view, tmp, backup_of)) = assignment else { continue; };
                let out = tmp.clone().unwrap_or_else(|| output.clone());
                let worker = workers[slot].as_mut().unwrap();
                worker.task = Some(Task { view, started: Instant::now(), work: work_of(view), tmp, backup_of });
                if !send(worker, format!("VIEW {view} {}", out.display())) {
                    // The reader thread will report the closed pipe; the
                    // failure path re-queues the view.
                    continue;
                }
                // Prefetch the most likely next view for this worker.
                worker.reserved = None;
                let reserved_by_others = (0..workers.len()).filter(|i| *i != slot).filter_map(|i| workers[i].as_ref().and_then(|w| w.reserved)).collect::<Vec<_>>();
                if let Some(next) = queue.iter().copied().find(|v| !reserved_by_others.contains(v)) {
                    let worker = workers[slot].as_mut().unwrap();
                    worker.reserved = Some(next);
                    let _ = send(worker, format!("HINT {next}"));
                }
            }
        }
    })();
    eprintln!("[fast_depthMapEstimation][timing] all {total} views computed after {:.2}s", schedule_started.elapsed().as_secs_f64());
    shutdown(&mut workers, result.is_err());
    result?;
    Ok(Some(total))
}

fn preflight_microtiles(selected: &[vulkan_backend::VulkanDeviceInfo], planes: usize, targets: usize) -> Result<Vec<usize>> {
    let executable = env::current_exe().context("cannot locate depth-map executable for microtile preflight")?;
    let mut chosen = Vec::with_capacity(selected.len());
    for device in selected {
        // NVIDIA's WDDM watchdog has proven sensitive to the resident
        // 1500-plane volume even when a short probe succeeds. Keep the
        // previously stable 128x64 ceiling there; Intel is probed from the
        // larger size because it has considerably more shared memory.
        let nvidia = device.name.to_ascii_lowercase().contains("nvidia");
        let candidates: &[usize] = if nvidia { &[128, 96, 64] } else { &[256, 192, 160, 128, 96, 64] };
        let mut stable = None;
        for width in candidates {
            eprintln!("[fast_depthMapEstimation][info] microtile preflight: testing {}x64 on {}", width, device.name);
            let status = Command::new(&executable)
                .env("FAST_DEPTHMAP_MICROTILE_PROBE", "1")
                .env("FAST_DEPTHMAP_MICROTILE_WIDTH", width.to_string())
                .env("FAST_DEPTHMAP_VULKAN_DEVICE", device.index.to_string())
                .env("FAST_DEPTHMAP_PROBE_WIDTH", width.to_string())
                .env("FAST_DEPTHMAP_PROBE_PLANES", planes.to_string())
                .env("FAST_DEPTHMAP_PROBE_TARGETS", targets.to_string())
                .env("FAST_DEPTHMAP_PROBE_REPETITIONS", "2")
                .status()
                .with_context(|| format!("cannot run microtile preflight on {}", device.name))?;
            if status.success() {
                stable = Some(width);
                eprintln!("[fast_depthMapEstimation][info] microtile preflight: {}x64 accepted on {}", width, device.name);
                break;
            }
            eprintln!("[fast_depthMapEstimation][warn] microtile preflight: {}x64 rejected on {} ({status})", width, device.name);
        }
        let width = stable.context("no stable Vulkan microtile size found")?;
        chosen.push(*width);
    }
    Ok(chosen)
}


fn estimate_depth_range(cameras: &[depth_map_core::PinholeCamera], landmarks: &[[f32; 3]]) -> (f32, f32) {
    if !landmarks.is_empty() {
        let mut samples = Vec::with_capacity(landmarks.len() * cameras.len());
        for camera in cameras {
            for &point in landmarks {
                let q = camera.world_to_camera(point);
                if q[2].is_finite() && q[2] > 0.0 { samples.push(q[2]); }
            }
        }
        if samples.len() >= 8 {
            samples.sort_by(f32::total_cmp);
            let lo = samples[((samples.len() as f32 * 0.001).floor() as usize).min(samples.len() - 1)];
            let hi = samples[((samples.len() as f32 * 0.999).ceil() as usize).min(samples.len() - 1)];
            let span = (hi - lo).max(0.01);
            let min_depth = (lo - span * 0.20).max(0.01);
            let max_depth = hi + span * 0.20;
            if max_depth > min_depth { return (min_depth, max_depth); }
        }
    }
    if cameras.len() < 2 { return (0.5, 10.0); }
    // AliceVision builds its SGM depth list from SfM geometry rather than
    // sweeping the complete camera-diameter range.  When the input ABC does
    // not expose landmarks, approximate the same scene support by
    // triangulating the optical axes of every camera pair.
    let mut samples = Vec::new();
    for (a, left) in cameras.iter().enumerate() {
        let dl = [left.rotation[6], left.rotation[7], left.rotation[8]];
        for right in cameras.iter().skip(a + 1) {
            let dr = [right.rotation[6], right.rotation[7], right.rotation[8]];
            let w = [right.center[0] - left.center[0], right.center[1] - left.center[1], right.center[2] - left.center[2]];
            let b = dl[0] * dr[0] + dl[1] * dr[1] + dl[2] * dr[2];
            let denom = 1.0 - b * b;
            if denom.abs() < 1e-4 { continue; }
            let d0 = w[0] * dl[0] + w[1] * dl[1] + w[2] * dl[2];
            let d1 = w[0] * dr[0] + w[1] * dr[1] + w[2] * dr[2];
            let t0 = (d0 - b * d1) / denom;
            let t1 = (b * d0 - d1) / denom;
            if t0 <= 0.0 || t1 <= 0.0 { continue; }
            let pl = [left.center[0] + dl[0] * t0, left.center[1] + dl[1] * t0, left.center[2] + dl[2] * t0];
            let pr = [right.center[0] + dr[0] * t1, right.center[1] + dr[1] * t1, right.center[2] + dr[2] * t1];
            let gap = ((pl[0] - pr[0]).powi(2) + (pl[1] - pr[1]).powi(2) + (pl[2] - pr[2]).powi(2)).sqrt();
            let scale = (left.center[0] - right.center[0]).powi(2) + (left.center[1] - right.center[1]).powi(2) + (left.center[2] - right.center[2]).powi(2);
            if gap <= scale.sqrt() * 0.35 {
                samples.push((t0 + t1) * 0.5);
            }
        }
    }
    if samples.len() >= 3 {
        samples.sort_by(f32::total_cmp);
        let lo = samples[samples.len() / 10];
        let hi = samples[(samples.len() * 9 / 10).min(samples.len() - 1)];
        let span = (hi - lo).max(0.1);
        let min_depth = (lo - span * 0.2).max(0.05);
        let max_depth = hi + span * 0.2;
        if max_depth > min_depth { return (min_depth, max_depth); }
    }
    let mut diameter = 0.0f32;
    for (a, left) in cameras.iter().enumerate() {
        for right in cameras.iter().skip(a + 1) {
            let dx = left.center[0] - right.center[0];
            let dy = left.center[1] - right.center[1];
            let dz = left.center[2] - right.center[2];
            diameter = diameter.max((dx * dx + dy * dy + dz * dz).sqrt());
        }
    }
    let max_depth = (diameter * 3.0).clamp(2.0, 100.0);
    let min_depth = (diameter * 0.05).clamp(0.05, 0.5);
    (min_depth, max_depth.max(min_depth + 1.0))
}

fn estimate_view_depth_range(camera: &depth_map_core::PinholeCamera, cameras: &[depth_map_core::PinholeCamera], landmarks: &[[f32; 3]], landmark_views: &[Vec<u32>], view_id: u32, reference_index: usize) -> (f32, f32) {
    // AliceVision does not derive the sweep interval from all cameras in the
    // scene.  It starts with the reference-camera SfM seeds and only keeps
    // seeds that can actually be supported by a target view.  The visibility
    // table from the ABC gives us the same common-observation test here.
    let mut common_samples = Vec::new();
    for (index, &point) in landmarks.iter().enumerate() {
        let Some(views) = landmark_views.get(index) else { continue; };
        if !views.contains(&view_id) || !views.iter().any(|id| *id != view_id) { continue; }
        let q = camera.world_to_camera(point);
        if q[2].is_finite() && q[2] > 0.0 { common_samples.push(q[2]); }
    }
    if common_samples.len() >= 8 {
        common_samples.sort_by(f32::total_cmp);
        let lo = common_samples[((common_samples.len() as f32 * 0.001).floor() as usize).min(common_samples.len() - 1)];
        let hi = common_samples[((common_samples.len() as f32 * 0.999).ceil() as usize).min(common_samples.len() - 1)];
        let span = (hi - lo).max(0.01);
        let seed_min = (lo - span * 0.20).max(0.01);
        let seed_max = hi + span * 0.20;
        let mut epipolar_min = f32::INFINITY;
        let mut epipolar_max = 0.0f32;
        for (target_index, target) in cameras.iter().enumerate() {
            if target_index == reference_index { continue; }
            if let Some((a, b)) = epipolar_depth_range(camera, target, seed_min, seed_max) {
                epipolar_min = epipolar_min.min(a);
                epipolar_max = epipolar_max.max(b);
            }
        }
        if epipolar_min.is_finite() && epipolar_max > epipolar_min {
            let min_depth = seed_min.max(epipolar_min);
            let max_depth = seed_max.min(epipolar_max);
            if max_depth > min_depth { return (min_depth, max_depth); }
        }
        if seed_max > seed_min { return (seed_min, seed_max); }
    }
    let mut samples = Vec::new();
    for (index, &point) in landmarks.iter().enumerate() {
        if !landmark_views.is_empty() && !landmark_views.get(index).map_or(false, |views| views.contains(&view_id)) { continue; }
        let q = camera.world_to_camera(point);
        if q[2] <= 0.0 { continue; }
        let x = camera.fx * q[0] / q[2] + camera.cx;
        let y = camera.fy * q[1] / q[2] + camera.cy;
        if x >= 0.0 && y >= 0.0 && x < camera.width as f32 && y < camera.height as f32 { samples.push(q[2]); }
    }
    if samples.len() >= 8 {
        samples.sort_by(f32::total_cmp);
        let lo = samples[((samples.len() as f32 * 0.001).floor() as usize).min(samples.len() - 1)];
        let hi = samples[((samples.len() as f32 * 0.999).ceil() as usize).min(samples.len() - 1)];
        let span = (hi - lo).max(0.01);
        let mut frustum_samples = Vec::new();
        for (target_index, target) in cameras.iter().enumerate() {
            if target_index == reference_index { continue; }
            for step in 0..=1024 {
                let depth = lo + (hi - lo) * step as f32 / 1024.0;
                let ray = [((camera.cx - camera.cx) / camera.fx), ((camera.cy - camera.cy) / camera.fy), 1.0];
                let world = camera.camera_to_world([ray[0] * depth, ray[1] * depth, depth]);
                if let Some((x, y)) = target.project(world) {
                    if x >= 0.0 && y >= 0.0 && x < target.width as f32 && y < target.height as f32 { frustum_samples.push(depth); }
                }
            }
        }
        if !frustum_samples.is_empty() {
            frustum_samples.sort_by(f32::total_cmp);
            let min_depth = (frustum_samples[frustum_samples.len() / 100] - span * 0.20).max(0.01);
            let max_depth = frustum_samples[(frustum_samples.len() * 99 / 100).min(frustum_samples.len() - 1)] + span * 0.20;
            if max_depth > min_depth { return (min_depth, max_depth); }
        }
    }
    estimate_depth_range(std::slice::from_ref(camera), landmarks)
}

// Sample the clipped principal-ray epipolar segment exactly in the target
// image and triangulate its samples.  This is the numerical equivalent of
// AliceVision's computeRcTcDepths path (the native implementation has no
// dependency on Eigen/AliceVision geometry types).
fn epipolar_depth_range(reference: &depth_map_core::PinholeCamera, target: &depth_map_core::PinholeCamera, min_depth: f32, max_depth: f32) -> Option<(f32, f32)> {
    let p0 = reference.camera_to_world([0.0, 0.0, min_depth]);
    let p1 = reference.camera_to_world([0.0, 0.0, max_depth]);
    let a = target.project(p0)?;
    let b = target.project(p1)?;
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let mut ts = vec![0.0f32, 1.0];
    for (value, delta, start) in [(0.0, dx, a.0), (limit_value(target.width), dx, a.0), (0.0, dy, a.1), (limit_value(target.height), dy, a.1)] {
        if delta.abs() < 1e-6 { continue; }
        let t = (value - start) / delta;
        if t >= 0.0 && t <= 1.0 {
            let x = a.0 + dx * t;
            let y = a.1 + dy * t;
            if x >= -1e-3 && y >= -1e-3 && x <= target.width as f32 && y <= target.height as f32 { ts.push(t); }
        }
    }
    ts.sort_by(f32::total_cmp);
    let t0 = *ts.first()?;
    let t1 = *ts.last()?;
    let length = (dx * dx + dy * dy).sqrt();
    let samples = (length / 2.0).ceil().clamp(8.0, 2048.0) as usize;
    let mut depths = Vec::with_capacity(samples);
    for i in 0..=samples {
        let t = t0 + (t1 - t0) * i as f32 / samples as f32;
        let pixel = (a.0 + dx * t, a.1 + dy * t);
        if let Some(point) = triangulate_two_rays(reference, target, (reference.cx, reference.cy), pixel) {
            let depth = reference.world_to_camera(point)[2];
            if depth.is_finite() && depth > 0.0 { depths.push(depth); }
        }
    }
    if depths.len() < 2 { return None; }
    depths.sort_by(f32::total_cmp);
    Some((*depths.first()?, *depths.last()?))
}

fn limit_value(value: u32) -> f32 { value as f32 - 1.0 }

fn triangulate_two_rays(reference: &depth_map_core::PinholeCamera, target: &depth_map_core::PinholeCamera, ref_pixel: (f32, f32), target_pixel: (f32, f32)) -> Option<[f32; 3]> {
    let ray = |camera: &depth_map_core::PinholeCamera, pixel: (f32, f32)| {
        let q = [(pixel.0 - camera.cx) / camera.fx, (pixel.1 - camera.cy) / camera.fy, 1.0];
        let p = camera.camera_to_world(q);
        let mut v = [p[0] - camera.center[0], p[1] - camera.center[1], p[2] - camera.center[2]];
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if n <= 1e-7 { return None; }
        v.iter_mut().for_each(|x| *x /= n);
        Some(v)
    };
    let u = ray(reference, ref_pixel)?;
    let v = ray(target, target_pixel)?;
    let w = [target.center[0] - reference.center[0], target.center[1] - reference.center[1], target.center[2] - reference.center[2]];
    let b = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let den = 1.0 - b * b;
    if den.abs() < 1e-6 { return None; }
    let d0 = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
    let d1 = w[0] * v[0] + w[1] * v[1] + w[2] * v[2];
    let s = (d0 - b * d1) / den;
    let t = (b * d0 - d1) / den;
    if s <= 0.0 || t <= 0.0 { return None; }
    Some([reference.center[0] + u[0] * s, reference.center[1] + u[1] * s, reference.center[2] + u[2] * s])
}

/// AliceVision computes SGM on a scale*stepXY grid but writes the merged map
/// at the prepared-image resolution.  Preserve the selected depth/similarity
/// sample for every output pixel, matching the map upsampling semantics used
/// by the tiled writer rather than silently exposing the low-resolution SGM
/// buffer to Meshroom.
fn upscale_result(result: depth_map_core::DepthMapResult, width: u32, height: u32) -> depth_map_core::DepthMapResult {
    if result.width == width && result.height == height { return result; }
    let mut depth = vec![0.0f32; (width * height) as usize];
    let mut similarity = vec![0.0f32; (width * height) as usize];
    for y in 0..height {
        let sy = ((y as u64 * result.height as u64) / height as u64).min(result.height.saturating_sub(1) as u64) as usize;
        for x in 0..width {
            let sx = ((x as u64 * result.width as u64) / width as u64).min(result.width.saturating_sub(1) as u64) as usize;
            let source = sy * result.width as usize + sx;
            let target = y as usize * width as usize + x as usize;
            depth[target] = result.depth[source];
            similarity[target] = result.similarity[source];
        }
    }
    depth_map_core::DepthMapResult { width, height, depth, similarity, cost_volume: None, cost_planes: 0 }
}

fn select_neighbors(
    index: usize,
    cameras: &[depth_map_core::PinholeCamera],
    views: &[depth_map_scene::SceneView],
    landmark_views: &[Vec<u32>],
    min_angle: f32,
    max_angle: f32,
    max_targets: usize,
) -> Vec<usize> {
    let reference = cameras[index];
    let reference_id = views.get(index)
        .and_then(|view| view.view_id.parse::<u32>().ok())
        .unwrap_or(index as u32);
    let forward = [reference.rotation[2], reference.rotation[5], reference.rotation[8]];
    let mut candidates = Vec::new();
    for (target_index, target) in cameras.iter().enumerate() {
        if target_index == index { continue; }
        let dx = target.center[0] - reference.center[0]; let dy = target.center[1] - reference.center[1]; let dz = target.center[2] - reference.center[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        if distance <= 1e-6 { continue; }
        let target_forward = [target.rotation[2], target.rotation[5], target.rotation[8]];
        let dot = (forward[0] * target_forward[0] + forward[1] * target_forward[1] + forward[2] * target_forward[2]).clamp(-1.0, 1.0);
        let angle = dot.acos().to_degrees();
        // AliceVision's nearest-camera selection is driven by landmark
        // co-visibility, with geometry used as a tie breaker.  Selecting by
        // baseline/angle alone can choose cameras that have no usable pixels
        // in the reference view, which changes both the invalid mask and the
        // fused SGM volume substantially.
        let target_id = views.get(target_index)
            .and_then(|view| view.view_id.parse::<u32>().ok())
            .unwrap_or(target_index as u32);
        let common_landmarks = landmark_views.iter()
            .filter(|ids| ids.contains(&reference_id) && ids.contains(&target_id))
            .count();
        let score = common_landmarks as f32 * 1000.0 + distance / (1.0 + angle);
        candidates.push((target_index, angle, score, common_landmarks));
    }
    let mut filtered = candidates.iter().copied()
        .filter(|(_, angle, _, _)| *angle >= min_angle && *angle <= max_angle)
        .collect::<Vec<_>>();
    if filtered.is_empty() { filtered = candidates; }
    filtered.sort_by(|a, b| {
        b.3.cmp(&a.3)
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
    });
    filtered.into_iter().take(max_targets).map(|(target, _, _, _)| target).collect()
}

fn option_bool(args: &[String], name: &str) -> Option<bool> { option_value(args, name).and_then(|value| match value.to_ascii_lowercase().as_str() { "1" | "true" | "yes" | "on" => Some(true), "0" | "false" | "no" | "off" => Some(false), _ => None }) }

/// `<chunk>.status` / `<chunk>.statistics` belong to Meshroom and live in the
/// same folder as the output, so they are only written on explicit request
/// (FAST_DEPTHMAP_WRITE_STATUS=1, standalone benchmarks without Meshroom).
fn write_native_status(output: &Path, args: &[String], elapsed: std::time::Duration, view_count: usize, processed_count: usize) -> Result<()> {
    if std::env::var("FAST_DEPTHMAP_WRITE_STATUS").as_deref() != Ok("1") { return Ok(()); }
    let command_line = args.join(" ");
    let status = serde_json::json!({ "nodeName": "DepthMap", "nodeType": "DepthMap", "packageName": "fast_photogrammetry", "packageVersion": serde_json::Value::Null, "mrNodeType": "COMMANDLINE", "execMode": "LOCAL", "status": "SUCCESS", "commandLine": format!("aliceVision_depthMapEstimation {command_line}"), "returnCode": 0, "elapsedTime": elapsed.as_secs_f64(), "elapsedTimeStr": format!("{}.{:03}s", elapsed.as_secs(), elapsed.subsec_millis()), "viewCount": view_count, "processedViewCount": processed_count });
    fs::write(output.join("0.status"), serde_json::to_vec_pretty(&status)?)?;
    let cpu_cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let statistics = serde_json::json!({ "fileVersion": 2.0, "computer": { "nbCores": cpu_cores, "gpuName": "", "gpuMemoryTotal": "", "curves": {} }, "process": { "duration": elapsed.as_secs_f64(), "curves": {} }, "times": [0.0, elapsed.as_secs_f64()], "interval": 10 });
    fs::write(output.join("0.statistics"), serde_json::to_vec_pretty(&statistics)?)?;
    Ok(())
}

fn option_value(args: &[String], name: &str) -> Option<String> { let key = format!("--{name}"); args.windows(2).find(|pair| pair[0] == key || pair[0] == format!("-{name}")).map(|pair| pair[1].clone()) }


fn option_path(args: &[String], name: &str) -> Result<Option<PathBuf>> {
    let key = format!("--{name}");
    for i in 0..args.len() {
        if args[i] == key || args[i] == format!("-{name}") {
            return Ok(args.get(i + 1).map(PathBuf::from));
        }
    }
    Ok(None)
}


