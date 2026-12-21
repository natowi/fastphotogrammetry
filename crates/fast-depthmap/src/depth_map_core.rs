// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use anyhow::{bail, Context, Result};
use image::GrayImage;
use rayon::prelude::*;
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy)]
pub struct PlaneSweepConfig {
    pub min_depth: f32,
    pub max_depth: f32,
    pub planes: usize,
    pub patch_radius: u32,
    pub depth_planes: Option<&'static [f32]>,
    /// Pixels of the reference crop whose cost volume is actually consumed
    /// ([x0, y0, x1, y1)).  Halo pixels outside it only provide image support
    /// and are skipped by the cost kernel.  None = whole crop.
    pub output_roi: Option<[u32; 4]>,
}

#[derive(Debug, Clone, Copy)]
pub struct TileConfig {
    pub width: u32,
    pub height: u32,
    pub padding: u32,
}

impl Default for TileConfig {
    fn default() -> Self { Self { width: 1024, height: 1024, padding: 64 } }
}

#[derive(Debug, Clone, Copy)]
pub struct BenchmarkResult {
    pub elapsed: Duration,
    pub valid_pixels: usize,
    pub mean_similarity: f32,
    pub tiles: usize,
}

impl Default for PlaneSweepConfig {
    fn default() -> Self { Self { min_depth: 0.5, max_depth: 100.0, planes: 128, patch_radius: 2, depth_planes: None, output_roi: None } }
}

#[derive(Debug, Clone)]
pub struct DepthMapResult {
    pub width: u32,
    pub height: u32,
    pub depth: Vec<f32>,
    pub similarity: Vec<f32>,
    pub cost_volume: Option<Vec<f32>>,
    pub cost_planes: usize,
}

pub fn fuse_results(results: &[DepthMapResult]) -> Result<DepthMapResult> {
    let first = results.first().context("cannot fuse empty depth result set")?;
    let count = (first.width * first.height) as usize;
    if results.iter().any(|result| result.width != first.width || result.height != first.height || result.depth.len() != count) { bail!("depth result dimensions differ during fusion"); }
    let mut depth = vec![0.0; count];
    let mut similarity = vec![0.0; count];
    for index in 0..count {
        let mut weighted_depth = 0.0f32;
        let mut weight_sum = 0.0f32;
        let mut best_depth = 0.0f32;
        let mut best_similarity = -1.0f32;
        for result in results {
            let score = result.similarity[index];
            let value = result.depth[index];
            if value > 0.0 && score > -1.0 {
                let weight = (score + 1.0).max(0.001).powi(2);
                weighted_depth += value * weight;
                weight_sum += weight;
                if score > best_similarity { best_similarity = score; best_depth = value; }
            }
        }
        if weight_sum > 0.0 { depth[index] = weighted_depth / weight_sum; similarity[index] = (best_similarity).clamp(-1.0, 1.0); }
        else if best_depth > 0.0 { depth[index] = best_depth; similarity[index] = best_similarity; }
    }
    Ok(DepthMapResult { width: first.width, height: first.height, depth, similarity, cost_volume: None, cost_planes: 0 })
}

/// A lightweight, portable SGM-style regularizer. It performs directional
/// dynamic smoothing on the selected depth while preserving strong similarity
/// discontinuities. This is deliberately kept on the CPU so the same result is
/// available on Vulkan, CUDA and CPU-only systems.
pub fn regularize_depth(result: &mut DepthMapResult, passes: usize, refine_radius: usize) {
    if result.width < 3 || result.height < 3 { return; }
    let width = result.width as usize;
    let height = result.height as usize;
    let passes = passes.max(1);
    for _ in 0..passes {
        for reverse in [false, true] {
            let y_iter: Box<dyn Iterator<Item = usize>> = if reverse { Box::new((0..height).rev()) } else { Box::new(0..height) };
            for y in y_iter {
                let x_iter: Box<dyn Iterator<Item = usize>> = if reverse { Box::new((0..width).rev()) } else { Box::new(0..width) };
                for x in x_iter {
                    let index = y * width + x;
                    if result.depth[index] <= 0.0 { continue; }
                    let center = result.depth[index];
                    let center_sim = result.similarity[index];
                    let mut sum = center * (0.5 + center_sim.max(0.0));
                    let mut weight_sum = 0.5 + center_sim.max(0.0);
                    for radius in 1..=refine_radius.max(1) {
                        for &(dx, dy) in &[(radius as isize, 0isize), (-(radius as isize), 0), (0, radius as isize), (0, -(radius as isize))] {
                            let nx = x as isize + dx; let ny = y as isize + dy;
                            if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize { continue; }
                            let neighbour = ny as usize * width + nx as usize;
                            let value = result.depth[neighbour];
                            if value <= 0.0 { continue; }
                            let contrast = (result.similarity[neighbour] - center_sim).abs();
                            let weight = (1.0 / radius as f32) * (1.0 - contrast.clamp(0.0, 1.0)) * 0.35;
                            sum += value * weight; weight_sum += weight;
                        }
                    }
                    result.depth[index] = sum / weight_sum.max(1e-6);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PinholeCamera {
    pub width: u32,
    pub height: u32,
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    /// AliceVision pose rotation: world-to-camera (c_R_w), row-major.
    pub rotation: [f32; 9],
    pub center: [f32; 3],
}

impl PinholeCamera {
    pub fn identity(width: u32, height: u32, focal: f32) -> Self {
        Self { width, height, fx: focal, fy: focal, cx: width as f32 * 0.5, cy: height as f32 * 0.5, rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], center: [0.0, 0.0, 0.0] }
    }

    pub fn camera_to_world(&self, p: [f32; 3]) -> [f32; 3] {
        [self.rotation[0] * p[0] + self.rotation[3] * p[1] + self.rotation[6] * p[2] + self.center[0], self.rotation[1] * p[0] + self.rotation[4] * p[1] + self.rotation[7] * p[2] + self.center[1], self.rotation[2] * p[0] + self.rotation[5] * p[1] + self.rotation[8] * p[2] + self.center[2]]
    }

    pub fn world_to_camera(&self, p: [f32; 3]) -> [f32; 3] {
        let q = [p[0] - self.center[0], p[1] - self.center[1], p[2] - self.center[2]];
        [self.rotation[0] * q[0] + self.rotation[1] * q[1] + self.rotation[2] * q[2], self.rotation[3] * q[0] + self.rotation[4] * q[1] + self.rotation[5] * q[2], self.rotation[6] * q[0] + self.rotation[7] * q[1] + self.rotation[8] * q[2]]
    }

    pub fn project(&self, p: [f32; 3]) -> Option<(f32, f32)> {
        let q = self.world_to_camera(p); if q[2] <= 1e-6 { return None; }
        Some((self.fx * q[0] / q[2] + self.cx, self.fy * q[1] / q[2] + self.cy))
    }
}

pub trait DepthMapBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn estimate(&self, reference: &GrayImage, target: &GrayImage, focal_px: f32, baseline: f32, config: PlaneSweepConfig) -> Result<DepthMapResult>;
}

pub fn write_depth_maps(result: &DepthMapResult, output: &Path, view_id: &str) -> Result<()> {
    write_depth_maps_with_camera(result, output, view_id, None, 1, None)
}

pub fn write_depth_maps_with_camera(result: &DepthMapResult, output: &Path, view_id: &str, camera: Option<&PinholeCamera>, downscale: u32, source_dimensions: Option<(u32, u32)>) -> Result<()> {
    let mut depth = result.depth.clone();
    // AliceVision's depth/sim buffers use 1.0 for invalid or masked pixels
    // (resetDepthSimMap and the refine kernel use this convention). The
    // merged tile map may contain zeros only where a tile contributes no
    // weight, but an invalid final depth must not be silently rewritten to
    // zero here.
    let mut similarity = vec![1.0f32; result.similarity.len()];
    for (index, value) in depth.iter_mut().enumerate() {
        // A score of exactly -1 is a valid NCC result for a low-texture or
        // weakly supported patch. It must not invalidate an otherwise valid
        // depth sample; AliceVision keeps that sample and stores the worst
        // similarity value separately.
        if *value > 0.0 {
            // AliceVision's final simMap is a weighted tile/refine output;
            // after refinement and tile merging it is not restricted to the
            // raw NCC interval. Preserve the value written by the estimator.
            similarity[index] = result.similarity[index];
        } else {
            *value = -2.0;
        }
    }
    write_float_exr(output.join(format!("{view_id}_depthMap.exr")), result.width, result.height, &depth, camera, downscale, source_dimensions, true)?;
    write_float_exr(output.join(format!("{view_id}_simMap.exr")), result.width, result.height, &similarity, camera, downscale, source_dimensions, false)?;
    Ok(())
}

fn write_float_exr(path: std::path::PathBuf, width: u32, height: u32, pixels: &[f32], camera: Option<&PinholeCamera>, downscale: u32, source_dimensions: Option<(u32, u32)>, is_depth: bool) -> Result<()> {
    use exr::prelude::*;
    use exr::meta::attribute::AttributeValue;
    if pixels.len() != (width * height) as usize { bail!("invalid EXR pixel buffer"); }
    let channels = SpecificChannels::build().with_channel::<f32>("Y").with_pixel_fn(|Vec2(x, y)| (pixels[y * width as usize + x],));
    let mut image = Image::from_channels((width as usize, height as usize), channels);
    // AliceVision writes these maps as increasing scanlines. exr's default
    // tiled encoding is valid OpenEXR, but Meshroom's viewer interprets the
    // tile layout differently and displays the map rotated/transposed.
    image.layer_data.encoding.blocks = Blocks::ScanLines;
    image.layer_data.encoding.line_order = LineOrder::Increasing;
    macro_rules! insert_i32 { ($name:expr, $value:expr) => { image.attributes.other.insert(Text::new_or_panic($name), AttributeValue::I32($value)); } }
    macro_rules! insert_f32 { ($name:expr, $value:expr) => { image.attributes.other.insert(Text::new_or_panic($name), AttributeValue::F32($value)); } }
    insert_i32!("AliceVision:downscale", downscale.max(1) as i32);
    insert_i32!("AliceVision:roiBeginX", 0);
    insert_i32!("AliceVision:roiBeginY", 0);
    insert_i32!("AliceVision:roiEndX", width as i32);
    insert_i32!("AliceVision:roiEndY", height as i32);
    insert_i32!("AliceVision:tileBufferWidth", 1024);
    insert_i32!("AliceVision:tileBufferHeight", 1024);
    insert_i32!("AliceVision:tilePadding", 64);
    image.attributes.other.insert(Text::new_or_panic("AliceVision:ColorSpace"), AttributeValue::Text(Text::new_or_panic("linear")));
    if is_depth {
        let valid = pixels.iter().copied().filter(|v| *v > 0.0).collect::<Vec<_>>();
        let min_depth = valid.iter().copied().fold(f32::INFINITY, f32::min);
        let max_depth = valid.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        insert_i32!("AliceVision:nbDepthValues", valid.len() as i32);
        insert_f32!("AliceVision:minDepth", if min_depth.is_finite() { min_depth } else { -1.0 });
        insert_f32!("AliceVision:maxDepth", if max_depth.is_finite() { max_depth } else { -1.0 });
    }
    if let Some(camera) = camera {
        let sx = width as f64 / camera.width.max(1) as f64;
        let sy = height as f64 / camera.height.max(1) as f64;
        let fx = camera.fx as f64 * sx;
        let fy = camera.fy as f64 * sy;
        let cx = camera.cx as f64 * sx;
        let cy = camera.cy as f64 * sy;
        let (source_width, source_height) = source_dimensions.unwrap_or((camera.width, camera.height));
        let source_sx = source_width as f64 / camera.width.max(1) as f64;
        let source_sy = source_height as f64 / camera.height.max(1) as f64;
        let pfx = camera.fx as f64 * source_sx;
        let pfy = camera.fy as f64 * source_sy;
        let pcx = camera.cx as f64 * source_sx;
        let pcy = camera.cy as f64 * source_sy;
        let r = camera.rotation;
        let t = [-(r[0] as f64 * camera.center[0] as f64 + r[1] as f64 * camera.center[1] as f64 + r[2] as f64 * camera.center[2] as f64),
                 -(r[3] as f64 * camera.center[0] as f64 + r[4] as f64 * camera.center[1] as f64 + r[5] as f64 * camera.center[2] as f64),
                 -(r[6] as f64 * camera.center[0] as f64 + r[7] as f64 * camera.center[1] as f64 + r[8] as f64 * camera.center[2] as f64)];
        let p = [pfx*r[0] as f64 + pcx*r[6] as f64, pfx*r[1] as f64 + pcx*r[7] as f64, pfx*r[2] as f64 + pcx*r[8] as f64, pfx*t[0] + pcx*t[2],
                 pfy*r[3] as f64 + pcy*r[6] as f64, pfy*r[4] as f64 + pcy*r[7] as f64, pfy*r[5] as f64 + pcy*r[8] as f64, pfy*t[1] + pcy*t[2],
                 r[6] as f64, r[7] as f64, r[8] as f64, t[2], 0.0, 0.0, 0.0, 1.0];
        let inv_k = [1.0/fx, 0.0, -cx/fx, 0.0, 1.0/fy, -cy/fy, 0.0, 0.0, 1.0];
        let i_cam = [r[0] as f64*inv_k[0] + r[3] as f64*inv_k[3] + r[6] as f64*inv_k[6], r[0] as f64*inv_k[1] + r[3] as f64*inv_k[4] + r[6] as f64*inv_k[7], r[0] as f64*inv_k[2] + r[3] as f64*inv_k[5] + r[6] as f64*inv_k[8],
                    r[1] as f64*inv_k[0] + r[4] as f64*inv_k[3] + r[7] as f64*inv_k[6], r[1] as f64*inv_k[1] + r[4] as f64*inv_k[4] + r[7] as f64*inv_k[7], r[1] as f64*inv_k[2] + r[4] as f64*inv_k[5] + r[7] as f64*inv_k[8],
                    r[2] as f64*inv_k[0] + r[5] as f64*inv_k[3] + r[8] as f64*inv_k[6], r[2] as f64*inv_k[1] + r[5] as f64*inv_k[4] + r[8] as f64*inv_k[7], r[2] as f64*inv_k[2] + r[5] as f64*inv_k[5] + r[8] as f64*inv_k[8]];
        let custom = |kind: &str, values: &[f64]| AttributeValue::Custom { kind: Text::new_or_panic(kind), bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        image.attributes.other.insert(Text::new_or_panic("AliceVision:P"), custom("m44d", &p));
        image.attributes.other.insert(Text::new_or_panic("AliceVision:CArr"), custom("v3d", &[camera.center[0] as f64, camera.center[1] as f64, camera.center[2] as f64]));
        image.attributes.other.insert(Text::new_or_panic("AliceVision:iCamArr"), custom("m33d", &i_cam));
    }
    image.write().to_file(path).map_err(|e| anyhow::anyhow!("EXR write failed: {e}"))?;
    Ok(())
}

#[derive(Debug, Default, Clone, Copy)]
pub struct CpuPlaneSweep;

impl DepthMapBackend for CpuPlaneSweep {
    fn name(&self) -> &'static str { "cpu-plane-sweep" }

    fn estimate(&self, reference: &GrayImage, target: &GrayImage, focal_px: f32, baseline: f32, config: PlaneSweepConfig) -> Result<DepthMapResult> {
        if reference.dimensions() != target.dimensions() { bail!("reference and target dimensions differ"); }
        if focal_px <= 0.0 || baseline <= 0.0 { bail!("focal length and baseline must be positive"); }
        if config.planes < 2 || config.min_depth <= 0.0 || config.max_depth <= config.min_depth { bail!("invalid plane sweep range"); }
        let (width, height) = reference.dimensions();
        let radius = config.patch_radius as i32;
        let mut depth = vec![0.0f32; (width * height) as usize];
        let mut similarity = vec![0.0f32; (width * height) as usize];
        let ref_raw = reference.as_raw();
        let target_raw = target.as_raw();
        let planes = config.planes;
        let min_depth = config.min_depth;
        let max_depth = config.max_depth;
        let generated_depths;
        let depth_list = match config.depth_planes {
            Some(values) if values.len() == planes => values,
            _ => { generated_depths = (0..planes).map(|plane| min_depth + (max_depth - min_depth) * plane as f32 / (planes - 1) as f32).collect::<Vec<_>>(); &generated_depths }
        };
        let stride = width as usize;
        depth.par_chunks_mut(stride).zip(similarity.par_chunks_mut(stride)).enumerate().for_each(|(y, (depth_row, sim_row))| {
            let y = y as i32;
            for x in radius..(width as i32 - radius) {
                let mut best_score = -2.0f32;
                let mut best_depth = 0.0f32;
                for plane in 0..planes {
                    let z = depth_list[plane];
                    let disparity = (focal_px * baseline / z).round() as i32;
                    let tx = x - disparity;
                    if tx < radius || tx >= width as i32 - radius { continue; }
                    let score = patch_ncc(ref_raw, target_raw, stride, x, y, tx, radius, width as i32, height as i32);
                    if score > best_score { best_score = score; best_depth = z; }
                }
                let index = x as usize;
                if best_score > -1.5 { depth_row[index] = best_depth; sim_row[index] = best_score.clamp(-1.0, 1.0); }
            }
        });
    Ok(DepthMapResult { width, height, depth, similarity, cost_volume: None, cost_planes: 0 })
    }
}

impl CpuPlaneSweep {
    pub fn estimate_camera_pair(&self, reference: &GrayImage, target: &GrayImage, reference_camera: PinholeCamera, target_camera: PinholeCamera, config: PlaneSweepConfig) -> Result<DepthMapResult> {
        if reference.dimensions() != (reference_camera.width, reference_camera.height) || target.dimensions() != (target_camera.width, target_camera.height) { bail!("image and camera dimensions differ"); }
        if config.planes < 2 || config.min_depth <= 0.0 || config.max_depth <= config.min_depth { bail!("invalid plane sweep range"); }
        let (width, height) = reference.dimensions(); let radius = config.patch_radius as i32; let stride = width as usize;
        let mut depth = vec![0.0f32; (width * height) as usize]; let mut similarity = vec![0.0f32; (width * height) as usize];
        let ref_raw = reference.as_raw(); let target_raw = target.as_raw(); let planes = config.planes; let min_depth = config.min_depth; let max_depth = config.max_depth;
        let generated_depths;
        let depth_list = match config.depth_planes {
            Some(values) if values.len() == planes => values,
            _ => { generated_depths = (0..planes).map(|plane| min_depth + (max_depth - min_depth) * plane as f32 / (planes - 1) as f32).collect::<Vec<_>>(); &generated_depths }
        };
        depth.par_chunks_mut(stride).zip(similarity.par_chunks_mut(stride)).enumerate().for_each(|(y, (depth_row, sim_row))| {
            let y = y as i32;
            for x in radius..(width as i32 - radius) {
                // AliceVision's depth maps store Euclidean distance on the
                // normalized camera ray (see get3DPointForPixelAndDepthFromRC),
                // not the camera-space z coordinate.
                let unnormalized = [(x as f32 - reference_camera.cx) / reference_camera.fx, (y as f32 - reference_camera.cy) / reference_camera.fy, 1.0];
                let ray_length = (unnormalized[0] * unnormalized[0] + unnormalized[1] * unnormalized[1] + 1.0).sqrt();
                let ray = [unnormalized[0] / ray_length, unnormalized[1] / ray_length, 1.0 / ray_length];
                let mut best_score = -2.0f32; let mut best_depth = 0.0f32;
                for plane in 0..planes {
                    let z = depth_list[plane];
                    let world = reference_camera.camera_to_world([ray[0] * z, ray[1] * z, ray[2] * z]);
                    let Some((u, v)) = target_camera.project(world) else { continue; };
                    let score = patch_ncc_bilinear(ref_raw, stride, width as i32, height as i32, target_raw, target_camera.width as usize, x, y, u, v, radius, target_camera.width as i32, target_camera.height as i32);
                    if score > best_score { best_score = score; best_depth = z; }
                }
                if best_score > -1.5 { depth_row[x as usize] = best_depth; sim_row[x as usize] = best_score.clamp(-1.0, 1.0); }
            }
        });
        Ok(DepthMapResult { width, height, depth, similarity, cost_volume: None, cost_planes: 0 })
    }

    pub fn estimate_camera_pair_tiled(&self, reference: &GrayImage, target: &GrayImage, reference_camera: PinholeCamera, target_camera: PinholeCamera, config: PlaneSweepConfig, tiles: TileConfig) -> Result<DepthMapResult> {
        if tiles.width == 0 || tiles.height == 0 { bail!("tile dimensions must be positive"); }
        let (width, height) = reference.dimensions();
        if width <= tiles.width && height <= tiles.height { return self.estimate_camera_pair(reference, target, reference_camera, target_camera, config); }
        let mut regions = Vec::new();
        let mut y = 0;
        while y < height { let mut x = 0; while x < width {
            let x1 = (x + tiles.width).min(width); let y1 = (y + tiles.height).min(height);
            let ex0 = x.saturating_sub(tiles.padding); let ey0 = y.saturating_sub(tiles.padding); let ex1 = (x1 + tiles.padding).min(width); let ey1 = (y1 + tiles.padding).min(height);
            regions.push((x, y, x1, y1, ex0, ey0, ex1, ey1)); x = x1;
        } y = (y + tiles.height).min(height); }
        let computed: Vec<Result<_>> = regions.par_iter().map(|&(x0, y0, x1, y1, ex0, ey0, ex1, ey1)| {
            let cropped = image::imageops::crop_imm(reference, ex0, ey0, ex1 - ex0, ey1 - ey0).to_image();
            let mut local_camera = reference_camera; local_camera.width = ex1 - ex0; local_camera.height = ey1 - ey0; local_camera.cx -= ex0 as f32; local_camera.cy -= ey0 as f32;
            let result = self.estimate_camera_pair(&cropped, target, local_camera, target_camera, config)?;
            Ok((x0, y0, x1, y1, ex0, ey0, result))
        }).collect();
        let mut depth = vec![0.0f32; (width * height) as usize]; let mut similarity = vec![0.0f32; (width * height) as usize];
        for item in computed { let (x0, y0, x1, y1, ex0, ey0, result) = item?; for y in y0..y1 { for x in x0..x1 {
            let src = ((y - ey0) * result.width + (x - ex0)) as usize; let dst = (y * width + x) as usize; depth[dst] = result.depth[src]; similarity[dst] = result.similarity[src];
        }}}
        Ok(DepthMapResult { width, height, depth, similarity, cost_volume: None, cost_planes: 0 })
    }

    pub fn benchmark_camera_pair_tiled(&self, reference: &GrayImage, target: &GrayImage, reference_camera: PinholeCamera, target_camera: PinholeCamera, config: PlaneSweepConfig, tiles: TileConfig) -> Result<BenchmarkResult> {
        let started = Instant::now(); let result = self.estimate_camera_pair_tiled(reference, target, reference_camera, target_camera, config, tiles)?;
        let mut valid = 0usize; let mut sum = 0.0f32; for (&d, &s) in result.depth.iter().zip(&result.similarity) { if d > 0.0 { valid += 1; sum += s; }}
        let tile_count = ((reference.width() + tiles.width.max(1) - 1) / tiles.width.max(1)) as usize * ((reference.height() + tiles.height.max(1) - 1) / tiles.height.max(1)) as usize;
        Ok(BenchmarkResult { elapsed: started.elapsed(), valid_pixels: valid, mean_similarity: if valid == 0 { 0.0 } else { sum / valid as f32 }, tiles: tile_count })
    }
}

fn patch_ncc(reference: &[u8], target: &[u8], stride: usize, rx: i32, ry: i32, tx: i32, radius: i32, width: i32, height: i32) -> f32 {
    let mut sum_r = 0.0f32; let mut sum_t = 0.0f32; let mut count = 0.0f32;
    for dy in -radius..=radius { for dx in -radius..=radius {
        let y = (ry + dy).clamp(0, height - 1) as usize;
        let xr = (rx + dx).clamp(0, width - 1) as usize;
        let xt = (tx + dx).clamp(0, width - 1) as usize;
        sum_r += reference[y * stride + xr] as f32;
        sum_t += target[y * stride + xt] as f32;
        count += 1.0;
    }}
    let mean_r = sum_r / count; let mean_t = sum_t / count;
    let mut num = 0.0f32; let mut den_r = 0.0f32; let mut den_t = 0.0f32;
    for dy in -radius..=radius { for dx in -radius..=radius {
        let y = (ry + dy).clamp(0, height - 1) as usize;
        let xr = (rx + dx).clamp(0, width - 1) as usize;
        let xt = (tx + dx).clamp(0, width - 1) as usize;
        let r = reference[y * stride + xr] as f32 - mean_r;
        let t = target[y * stride + xt] as f32 - mean_t;
        num += r * t; den_r += r * r; den_t += t * t;
    }}
    if den_r <= 1e-6 || den_t <= 1e-6 { -1.0 } else { num / (den_r * den_t).sqrt() }
}

fn patch_ncc_bilinear(reference: &[u8], reference_stride: usize, reference_width: i32, reference_height: i32, target: &[u8], target_stride: usize, rx: i32, ry: i32, tx: f32, ty: f32, radius: i32, width: i32, height: i32) -> f32 {
    if tx < radius as f32 || ty < radius as f32 || tx >= (width - radius - 1) as f32 || ty >= (height - radius - 1) as f32 { return -1.0; }
    let mut ref_values = Vec::new(); let mut target_values = Vec::new();
    for dy in -radius..=radius { for dx in -radius..=radius {
        let xr = (rx + dx).clamp(0, reference_width - 1) as usize; let yr = (ry + dy).clamp(0, reference_height - 1) as usize;
        ref_values.push(reference[yr * reference_stride + xr] as f32);
        target_values.push(sample_bilinear(target, target_stride, tx + dx as f32, ty + dy as f32, width, height));
    }}
    ncc_values(&ref_values, &target_values)
}

fn sample_bilinear(image: &[u8], stride: usize, x: f32, y: f32, width: i32, height: i32) -> f32 {
    let x = x.clamp(0.0, (width - 1) as f32); let y = y.clamp(0.0, (height - 1) as f32);
    let x0 = x.floor() as usize; let y0 = y.floor() as usize; let x1 = (x0 + 1).min((width - 1) as usize); let y1 = (y0 + 1).min((height - 1) as usize);
    let fx = x - x0 as f32; let fy = y - y0 as f32;
    let a = image[y0 * stride + x0] as f32 * (1.0 - fx) + image[y0 * stride + x1] as f32 * fx;
    let b = image[y1 * stride + x0] as f32 * (1.0 - fx) + image[y1 * stride + x1] as f32 * fx;
    a * (1.0 - fy) + b * fy
}

fn ncc_values(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() { return -1.0; }
    let mean_a = a.iter().sum::<f32>() / a.len() as f32; let mean_b = b.iter().sum::<f32>() / b.len() as f32;
    let mut num = 0.0; let mut da = 0.0; let mut db = 0.0;
    for (&x, &y) in a.iter().zip(b) { let x = x - mean_a; let y = y - mean_b; num += x * y; da += x * x; db += y * y; }
    if da <= 1e-6 || db <= 1e-6 { -1.0 } else { num / (da * db).sqrt() }
}


#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    #[test]
    fn recovers_rectified_disparity() {
        let width = 96; let height = 48; let shift = 8u32;
        let reference = GrayImage::from_fn(width, height, |x, y| Luma([(((x * 17 + y * 13) ^ (x * y)) & 255) as u8]));
        let target = GrayImage::from_fn(width, height, |x, y| {
            let source_x = (x + shift).min(width - 1);
            *reference.get_pixel(source_x, y)
        });
        let result = CpuPlaneSweep.estimate(&reference, &target, 80.0, 1.0, PlaneSweepConfig { min_depth: 5.0, max_depth: 20.0, planes: 64, patch_radius: 2, depth_planes: None, output_roi: None }).unwrap();
        let expected = 80.0 / shift as f32;
        let mut errors = Vec::new();
        for y in 5..height - 5 { for x in 15..width - 15 { let value = result.depth[(y * width + x) as usize]; if value > 0.0 { errors.push((value - expected).abs()); } } }
        errors.sort_by(f32::total_cmp);
        assert!(!errors.is_empty());
        assert!(errors[errors.len() / 2] < 1.0, "median depth error too high");
    }

    #[test]
    fn writes_float_exr_maps() {
        let root = std::env::temp_dir().join(format!("fast-depthmap-test-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let result = DepthMapResult { width: 4, height: 3, depth: vec![1.0; 12], similarity: vec![0.5; 12], cost_volume: None, cost_planes: 0 };
        let camera = PinholeCamera::identity(4, 3, 8.0);
        write_depth_maps_with_camera(&result, &root, "test", Some(&camera), 2, Some((8, 6))).unwrap();
        assert!(root.join("test_depthMap.exr").is_file());
        assert!(root.join("test_simMap.exr").is_file());
        let image = exr::image::read::read_first_flat_layer_from_file(root.join("test_depthMap.exr")).unwrap();
        assert_eq!(image.layer_data.encoding.blocks, exr::image::Blocks::ScanLines);
        assert_eq!(image.layer_data.encoding.line_order, exr::meta::attribute::LineOrder::Increasing);
        let metadata = image.attributes.other.keys().chain(image.layer_data.attributes.other.keys()).map(|key| key.to_string()).collect::<Vec<_>>();
        assert!(metadata.iter().any(|key| key == "AliceVision:P"));
        assert!(metadata.iter().any(|key| key == "AliceVision:CArr"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn projects_general_pinhole_pair() {
        let width = 96; let height = 48; let reference = GrayImage::from_fn(width, height, |x, y| Luma([(((x * 19 + y * 7) ^ (x * y * 3)) & 255) as u8]));
        let target = GrayImage::from_fn(width, height, |x, y| *reference.get_pixel((x + 8).min(width - 1), y));
        let reference_camera = PinholeCamera::identity(width, height, 80.0);
        let mut target_camera = reference_camera; target_camera.center = [1.0, 0.0, 0.0];
        let result = CpuPlaneSweep.estimate_camera_pair(&reference, &target, reference_camera, target_camera, PlaneSweepConfig { min_depth: 5.0, max_depth: 20.0, planes: 64, patch_radius: 2, depth_planes: None, output_roi: None }).unwrap();
        let mut values = Vec::new(); for y in 6..height - 6 { for x in 15..width - 15 { let value = result.depth[(y * width + x) as usize]; if value > 0.0 { values.push(value); } } }
        values.sort_by(f32::total_cmp);
        assert!(!values.is_empty()); assert!((values[values.len() / 2] - 10.0).abs() < 1.0, "general camera depth mismatch");
    }

    #[test]
    fn tiled_projection_preserves_valid_depths() {
        let width = 96; let height = 48; let reference = GrayImage::from_fn(width, height, |x, y| Luma([(((x * 19 + y * 7) ^ (x * y * 3)) & 255) as u8]));
        let target = GrayImage::from_fn(width, height, |x, y| *reference.get_pixel((x + 8).min(width - 1), y));
        let camera = PinholeCamera::identity(width, height, 80.0); let mut target_camera = camera; target_camera.center = [1.0, 0.0, 0.0];
        let config = PlaneSweepConfig { min_depth: 5.0, max_depth: 20.0, planes: 32, patch_radius: 2, depth_planes: None, output_roi: None };
        let result = CpuPlaneSweep.estimate_camera_pair_tiled(&reference, &target, camera, target_camera, config, TileConfig { width: 32, height: 24, padding: 4 }).unwrap();
        let valid = result.depth.iter().filter(|v| **v > 0.0).count();
        assert!(valid > width as usize * height as usize / 3);
        let benchmark = CpuPlaneSweep.benchmark_camera_pair_tiled(&reference, &target, camera, target_camera, config, TileConfig { width: 32, height: 24, padding: 4 }).unwrap();
        assert_eq!(benchmark.tiles, 6); assert_eq!(benchmark.valid_pixels, valid);
    }
}
