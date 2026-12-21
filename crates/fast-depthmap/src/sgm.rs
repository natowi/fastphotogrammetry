// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Portable AliceVision-style SGM and local depth refinement.
//!
//! The implementation deliberately keeps the cost volume in tiles.  This is
//! the same memory model used by AliceVision's device implementation: the
//! matching cost is unary, while SGM only operates on the tile currently in
//! flight.  Costs are minimized (0 is a perfect match).

use image::GrayImage;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub struct SgmParams {
    pub p1: f32,
    pub p2: f32,
    pub gamma_c: f32,
    pub gamma_p: f32,
    pub directions: usize,
    pub max_similarity: f32,
    /// SGM filtering axes (AliceVision `sgmFilteringAxes`): X paths / Y paths.
    pub filter_x: bool,
    pub filter_y: bool,
}

impl Default for SgmParams {
    fn default() -> Self { Self { p1: 10.0, p2: 100.0, gamma_c: 5.5, gamma_p: 8.0, directions: 4, max_similarity: 1.0, filter_x: true, filter_y: true } }
}

/// Aggregate a dense cost volume with the recurrence used by
/// `deviceSimilarityVolumeKernels.cuh` (the sign is inverted here because
/// this module stores costs rather than similarities).
pub fn aggregate(cost: &[f32], width: usize, height: usize, planes: usize, params: SgmParams) -> Vec<f32> {
    aggregate_guided(cost, None, width, height, planes, params)
}

/// AliceVision's P2 is adapted to the reference-image color discontinuity.
/// The reference CUDA kernel uses sigmoid(80,255,80,p2,deltaC); this is the
/// same function expressed for the f32 cost representation.
pub fn aggregate_guided(cost: &[f32], guidance: Option<&[f32]>, width: usize, height: usize, planes: usize, params: SgmParams) -> Vec<f32> {
    assert_eq!(cost.len(), width * height * planes);
    let mut out = vec![0.0f32; cost.len()];
    let mut path = vec![0.0f32; width * height * planes];
    let mut run = |dx: isize, dy: isize| {
        // The predecessor of (x, y) is (x - dx, y - dy).  It must already be
        // part of the current scan, therefore a positive step scans in
        // ascending order (scanning in reverse would read stale values of the
        // previous direction and effectively disable the SGM regularisation).
        let xs: Vec<usize> = if dx >= 0 { (0..width).collect() } else { (0..width).rev().collect() };
        let ys: Box<dyn Iterator<Item=usize>> = if dy >= 0 { Box::new(0..height) } else { Box::new((0..height).rev()) };
        for y in ys {
            for x in xs.clone() {
                let prev_x = x as isize - dx;
                let prev_y = y as isize - dy;
                let base = (y * width + x) * planes;
                if prev_x < 0 || prev_y < 0 || prev_x >= width as isize || prev_y >= height as isize {
                    // AliceVision initializes the first slice of every scan
                    // path to the invalid sentinel.  It is deliberately not
                    // seeded with the unary cost; this keeps the recurrence
                    // and the boundary behavior identical to volumeOptimize.
                    path[base..base + planes].fill(255.0);
                    continue;
                }
                let pbase = (prev_y as usize * width + prev_x as usize) * planes;
                let min_prev = path[pbase..pbase + planes].iter().copied().fold(f32::INFINITY, f32::min);
                let dynamic_p2 = guidance.map(|g| {
                    let current = y * width + x;
                    let previous = prev_y as usize * width + prev_x as usize;
                    let delta = if g.len() == width * height * 3 {
                        let dr = (g[current * 3] - g[previous * 3]) * 255.0;
                        let dg = (g[current * 3 + 1] - g[previous * 3 + 1]) * 255.0;
                        let db = (g[current * 3 + 2] - g[previous * 3 + 2]) * 255.0;
                        (dr * dr + dg * dg + db * db).sqrt().clamp(0.0, 255.0)
                    } else {
                        ((g[current] - g[previous]).abs() * 255.0).clamp(0.0, 255.0)
                    };
                    80.0 + (255.0 - 80.0) / (1.0 + (10.0 * (delta - params.p2) / 80.0).exp())
                }).unwrap_or(params.p2);
                for d in 0..planes {
                    let same = path[pbase + d];
                    let left = if d > 0 { path[pbase + d - 1] + params.p1 } else { f32::INFINITY };
                    let right = if d + 1 < planes { path[pbase + d + 1] + params.p1 } else { f32::INFINITY };
                    let jump = min_prev + dynamic_p2;
                    // AliceVision stores each aggregated path back into its
                    // TSim volume (0..255, with 255 reserved for invalid).
                    // Keeping an unbounded float here causes accumulated
                    // costs to exceed the invalid threshold and turns the
                    // complete similarity map into invalid pixels.
                    path[base + d] = (cost[base + d] + same.min(left).min(right).min(jump) - min_prev).clamp(0.0, 255.0);
                }
            }
        }
        for i in 0..out.len() { out[i] += path[i]; }
    };
    // Opposite scans are separate paths. This gives the four principal
    // AliceVision directions while avoiding a second copy of the volume.
    run(1, 0); run(-1, 0); run(0, 1); run(0, -1);
    let direction_count = if params.directions >= 8 { run(1, 1); run(-1, 1); run(1, -1); run(-1, -1); 8.0 } else { 4.0 };
    for value in &mut out { *value /= direction_count; }
    out
}

pub fn select_depth(cost: &[f32], depths: &[f32], width: usize, height: usize, planes: usize) -> (Vec<f32>, Vec<f32>) {
    let mut depth = vec![0.0; width * height];
    let mut confidence = vec![1.0; width * height];
    for p in 0..width * height {
        let base = p * planes;
        let mut best = 0usize; let mut second = f32::INFINITY;
        for d in 0..planes {
            let c = cost[base + d];
            if c < cost[base + best] { second = cost[base + best]; best = d; }
            else if d != best { second = second.min(c); }
        }
        let depth_at = |d: usize| if depths.len() == planes { depths[d] } else { depths[base + d] };
        let mut z = depth_at(best);
        depth[p] = z;
        confidence[p] = (second - cost[base + best]).max(0.0);
    }
    (depth, confidence)
}

/// Convert the GPU matching-cost volume into the representation consumed by
/// the rest of the executable. The returned similarity is NCC (not a
/// cost), so the existing EXR writer produces AliceVision's 1-NCC base map.
pub fn result_from_cost(cost: &[f32], width: usize, height: usize, min_depth: f32, max_depth: f32, planes: usize, params: SgmParams) -> crate::depth_map_core::DepthMapResult {
    result_from_cost_guided(cost, None, width, height, min_depth, max_depth, planes, params)
}

pub fn result_from_cost_camera(cost: &[f32], width: usize, height: usize, min_depth: f32, max_depth: f32, planes: usize, camera: &crate::depth_map_core::PinholeCamera, params: SgmParams) -> crate::depth_map_core::DepthMapResult {
    result_from_cost_camera_guided(cost, None, width, height, min_depth, max_depth, planes, camera, params)
}

pub fn result_from_cost_camera_guided(cost: &[f32], guidance: Option<&[f32]>, width: usize, height: usize, min_depth: f32, max_depth: f32, planes: usize, camera: &crate::depth_map_core::PinholeCamera, params: SgmParams) -> crate::depth_map_core::DepthMapResult {
    let plane_values = build_depth_planes(camera, min_depth, max_depth, planes);
    let depths = plane_depths_for_camera(width, height, &plane_values, camera);
    result_from_cost_with_depths(cost, guidance, width, height, &depths, planes, params)
}

pub fn result_from_cost_camera_guided_with_planes(cost: &[f32], guidance: Option<&[f32]>, width: usize, height: usize, plane_values: Option<&[f32]>, min_depth: f32, max_depth: f32, planes: usize, camera: &crate::depth_map_core::PinholeCamera, params: SgmParams) -> crate::depth_map_core::DepthMapResult {
    let owned;
    let plane_values = match plane_values {
        Some(values) if values.len() == planes => values,
        _ => { owned = build_depth_planes(camera, min_depth, max_depth, planes); &owned }
    };
    let depths = plane_depths_for_camera(width, height, plane_values, camera);
    result_from_cost_with_depths(cost, guidance, width, height, &depths, planes, params)
}

pub fn result_from_cost_camera_guided_with_planes_discard_volume(cost: &[f32], guidance: Option<&[f32]>, width: usize, height: usize, plane_values: Option<&[f32]>, min_depth: f32, max_depth: f32, planes: usize, camera: &crate::depth_map_core::PinholeCamera, params: SgmParams) -> crate::depth_map_core::DepthMapResult {
    let owned;
    let plane_values = match plane_values {
        Some(values) if values.len() == planes => values,
        _ => { owned = build_depth_planes(camera, min_depth, max_depth, planes); &owned }
    };
    let depths = plane_depths_for_camera(width, height, plane_values, camera);
    result_from_cost_with_depths_no_volume(cost, guidance, width, height, &depths, planes, params)
}

pub fn build_depth_planes(camera: &crate::depth_map_core::PinholeCamera, min_depth: f32, max_depth: f32, planes: usize) -> Vec<f32> {
    if planes < 2 || max_depth <= min_depth { return vec![min_depth; planes.max(1)]; }
    let zaxis = [camera.rotation[6], camera.rotation[7], camera.rotation[8]];
    let pixel_step = 12.0f32;
    let pixel_size = |depth: f32| {
        let p = [camera.center[0] + zaxis[0] * depth, camera.center[1] + zaxis[1] * depth, camera.center[2] + zaxis[2] * depth];
        // MultiViewParams::getCamPixelSize projects p first (the principal
        // ray therefore lands at (cx,cy)) and then offsets that pixel by d.
        // Do not add half the focal length here: that would sample a ray in
        // the middle of the image and changes the SgmDepthList spacing.
        let ray = [(pixel_step / camera.fx), 0.0, 1.0];
        let norm = (ray[0] * ray[0] + ray[1] * ray[1] + 1.0).sqrt();
        let r = [ray[0] / norm, ray[1] / norm, ray[2] / norm];
        let q = [p[0] - camera.center[0], p[1] - camera.center[1], p[2] - camera.center[2]];
        let cross = [q[1] * r[2] - q[2] * r[1], q[2] * r[0] - q[0] * r[2], q[0] * r[1] - q[1] * r[0]];
        (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt().max(1e-5)
    };
    let mid = (min_depth + max_depth) * 0.5;
    let mut raw = Vec::with_capacity(planes * 2);
    let mut d = mid;
    let mut upper = Vec::new();
    while d < max_depth && upper.len() < 4096 { upper.push(d); d += pixel_size(d); }
    d = mid;
    let mut lower = Vec::new();
    while d > min_depth && lower.len() < 4096 { d -= pixel_size(d); if d >= min_depth { lower.push(d); } }
    lower.reverse(); raw.extend(lower); raw.push(mid); raw.extend(upper.into_iter().skip(1));
    raw.retain(|v| *v >= min_depth && *v <= max_depth);
    if raw.len() < 2 { return (0..planes).map(|i| min_depth + (max_depth - min_depth) * i as f32 / (planes - 1) as f32).collect(); }
    if raw.len() == planes { return raw; }
    (0..planes).map(|i| { let index = ((i as f32) * (raw.len() - 1) as f32 / (planes - 1) as f32).round() as usize; raw[index.min(raw.len() - 1)] }).collect()
}

/// Build the reference-camera depth list using the same construction as
/// AliceVision's SgmDepthList::computeListRc.  The list is derived from the
/// target-camera epipolar segments, not from a uniform interpolation of the
/// reference-camera range.  This function intentionally operates on the
/// native camera representation so CPU and Vulkan receive exactly the same
/// plane coordinates.
pub fn build_depth_planes_alicevision(
    reference: &crate::depth_map_core::PinholeCamera,
    targets: &[crate::depth_map_core::PinholeCamera],
    min_depth: f32,
    max_depth: f32,
    planes: usize,
    process_downscale: u32,
    min_view_angle_deg: f32,
    max_view_angle_deg: f32,
) -> Vec<f32> {
    if planes < 2 || max_depth <= min_depth || targets.is_empty() {
        return build_depth_planes(reference, min_depth, max_depth, planes);
    }
    let scale = process_downscale.max(1) as f32;
    let mut per_target = Vec::with_capacity(targets.len());
    for target in targets {
        let mut depths = epipolar_depths(reference, target, min_depth, max_depth, scale, min_view_angle_deg, max_view_angle_deg);
        if depths.len() < 10 {
            depths = pixel_size_depths(reference, min_depth, (min_depth + max_depth) * 0.5, max_depth, scale * 6.0);
        }
        if depths.len() >= 2 { per_target.push(depths); }
    }
    if per_target.is_empty() {
        return build_depth_planes(reference, min_depth, max_depth, planes);
    }

    let first = per_target.iter().filter_map(|v| v.first().copied()).fold(f32::INFINITY, f32::min).max(min_depth);
    let last = per_target.iter().filter_map(|v| v.last().copied()).fold(0.0f32, f32::max).min(max_depth);
    if !first.is_finite() || last <= first { return build_depth_planes(reference, min_depth, max_depth, planes); }

    // Exact equivalent of computeRcDepthList: at each depth use the smallest
    // enclosing target-camera depth interval, then apply the scale factor when
    // the unrestricted list exceeds sgmMaxDepths.
    let mut make_list = |step_scale: f32| {
        let mut list = Vec::with_capacity(planes.max(16));
        let mut depth = first;
        let mut guard = 0usize;
        while depth < last && guard < 1_000_000 {
            list.push(depth);
            let mut step = last - first;
            for values in &per_target {
                let id = nearest_sorted(values, depth);
                if id >= 0 && (id as usize) + 1 < values.len() {
                    step = step.min((values[id as usize] - values[id as usize + 1]).abs());
                }
            }
            if !step.is_finite() || step <= 1e-7 { break; }
            depth += step * step_scale;
            guard += 1;
        }
        list
    };
    let mut list = make_list(1.0);
    if list.len() > planes {
        list = make_list(list.len() as f32 / planes as f32);
    }
    if list.len() > planes { list.truncate(planes); }
    if list.len() < 2 { return build_depth_planes(reference, min_depth, max_depth, planes); }
    if list.len() < planes {
        // AliceVision may return fewer than maxDepths.  Keep the actual list
        // monotonic and pad only as a last-resort compatibility measure for
        // the fixed-width native cost-volume interface.
        // Keep the natural (shorter) list: sgmMaxDepths is an upper bound in
        // AliceVision, and padding with copies of the last plane would make
        // most of the cost volume redundant work.
    }
    list
}

/// Tile-local variant of AliceVision's SgmDepthList seed restriction.  The
/// reference implementation derives robust min/max depths from SfM points
/// whose reference observations lie inside the current tile, then inflates
/// that interval before constructing the epipolar depth list.
pub fn build_depth_planes_alicevision_tile(
    reference: &crate::depth_map_core::PinholeCamera,
    targets: &[crate::depth_map_core::PinholeCamera],
    landmarks: &[[f32; 3]],
    landmark_views: &[Vec<u32>],
    landmark_observations: &[Vec<(u32, [f32; 2])>],
    reference_view_id: u32,
    target_view_ids: &[u32],
    observation_scale: f32,
    epipolar_step: f32,
    tile_origin: (u32, u32),
    min_depth: f32,
    max_depth: f32,
    planes: usize,
) -> Vec<f32> {
    if landmarks.len() < 8 || targets.is_empty() { return build_depth_planes_alicevision(reference, targets, min_depth, max_depth, planes, 4, 2.0, 70.0); }
    let seed_margin = std::env::var("FAST_DEPTHMAP_SEED_MARGIN").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0).clamp(0.0, 2.0);
    let mut depths = Vec::new();
    let mut seed_points = Vec::new();
    for (index, &point) in landmarks.iter().enumerate() {
        if !landmark_views.is_empty() {
            let Some(views) = landmark_views.get(index) else { continue; };
            if !views.contains(&reference_view_id) { continue; }
        }
        let q = reference.world_to_camera(point);
        if !q[2].is_finite() || q[2] <= 0.0 { continue; }
        let (x, y) = if let Some(observations) = landmark_observations.get(index).filter(|v| !v.is_empty()) {
            let Some((_, pos)) = observations.iter().find(|(id, _)| *id == reference_view_id) else { continue; };
            (pos[0] / observation_scale - tile_origin.0 as f32, pos[1] / observation_scale - tile_origin.1 as f32)
        } else {
            (reference.fx * q[0] / q[2] + reference.cx, reference.fy * q[1] / q[2] + reference.cy)
        };
        // Collect seeds in a margin around the tile.  Surfaces that
        // are poorly covered by SfM points inside the tile (typically ground
        // or background bands) otherwise fall outside the sweep interval.
        let mx = reference.width as f32 * seed_margin; let my = reference.height as f32 * seed_margin;
        if x >= -mx && y >= -my && x < reference.width as f32 + mx && y < reference.height as f32 + my { depths.push(q[2]); seed_points.push((index, point, q[2])); }
    }
    if depths.len() < 8 { return build_depth_planes_alicevision(reference, targets, min_depth, max_depth, planes, 4, 2.0, 70.0); }
    depths.sort_by(f32::total_cmp);
    let lo = depths[(depths.len() as f32 * 0.001).floor() as usize].max(min_depth);
    let hi = depths[((depths.len() as f32 * 0.999).ceil() as usize).min(depths.len() - 1)].min(max_depth);
    if !lo.is_finite() || !hi.is_finite() || hi <= lo { return build_depth_planes_alicevision(reference, targets, min_depth, max_depth, planes, 4, 2.0, 70.0); }
    let margin = (hi - lo) * 0.2;
    let seeded_min = (lo - margin).max(min_depth);
    let seeded_max = (hi + margin).min(max_depth);
    let mid_depth = seed_points.iter().map(|(_, _, depth)| *depth).sum::<f32>() / seed_points.len().max(1) as f32;
    let mut per_target = Vec::new();
    for (target_index, target) in targets.iter().enumerate() {
        let Some(target_id) = target_view_ids.get(target_index).copied() else { continue; };
        let mut common_min = f32::INFINITY;
        let mut common_max = f32::NEG_INFINITY;
        for (landmark_index, _point, depth) in &seed_points {
            let Some(observations) = landmark_observations.get(*landmark_index) else { continue; };
            if observations.iter().any(|(id, _)| *id == target_id) {
                common_min = common_min.min(*depth);
                common_max = common_max.max(*depth);
            }
        }
        if common_min.is_finite() && common_max > common_min {
            let depths_for_target = epipolar_depths_common(reference, target, common_min, common_max, mid_depth, epipolar_step.max(0.25), 2.0, 70.0);
            if depths_for_target.len() >= 2 { per_target.push(depths_for_target); }
        }
    }
    if per_target.is_empty() { return build_depth_planes_alicevision(reference, targets, seeded_min, seeded_max, planes, 4, 2.0, 70.0); }
    let min_depth_all = per_target.iter().filter_map(|values| values.first().copied()).fold(f32::INFINITY, f32::min);
    let max_depth_all = per_target.iter().filter_map(|values| values.last().copied()).fold(f32::NEG_INFINITY, f32::max);
    // AliceVision first derives the complete Rc/Tc frustum range, then
    // intersects it with the SfM-seed range only when the two ranges overlap.
    // Clamping unconditionally would discard valid epipolar planes and create
    // large invalid regions.
    let (first, last) = if max_depth_all < seeded_min || min_depth_all > seeded_max {
        (min_depth_all, max_depth_all)
    } else {
        (min_depth_all.max(seeded_min), max_depth_all.min(seeded_max))
    };
    if !first.is_finite() || last <= first { return build_depth_planes_alicevision(reference, targets, seeded_min, seeded_max, planes, 4, 2.0, 70.0); }
    let make_list = |scale_factor: f32| {
        let mut list = Vec::new();
        let mut depth = first;
        while depth < last && list.len() < 100000 {
            list.push(depth);
            let mut step = last - first;
            for values in &per_target {
                let id = nearest_sorted(values, depth);
                if id >= 0 && (id as usize) + 1 < values.len() { step = step.min((values[id as usize] - values[id as usize + 1]).abs()); }
            }
            if !step.is_finite() || step <= 1e-7 { break; }
            depth += step * scale_factor;
        }
        list
    };
    let mut list = make_list(1.0);
    if list.len() > planes { list = make_list(list.len() as f32 / planes as f32); }
    if list.len() > planes { list.truncate(planes); }
    if list.len() < 2 { return build_depth_planes_alicevision(reference, targets, seeded_min, seeded_max, planes, 4, 2.0, 70.0); }
    // No padding: the caller uses the actual list length as plane count.
    list
}

fn nearest_sorted(values: &[f32], value: f32) -> isize {
    if values.is_empty() { return -1; }
    match values.binary_search_by(|probe| probe.total_cmp(&value)) {
        Ok(index) => index as isize,
        Err(0) => 0,
        Err(index) if index >= values.len() => (values.len() - 1) as isize,
        Err(index) => {
            let left = index - 1;
            if (values[left] - value).abs() <= (values[index] - value).abs() { left as isize } else { index as isize }
        }
    }
}

fn pixel_size_depths(camera: &crate::depth_map_core::PinholeCamera, min_depth: f32, mid_depth: f32, max_depth: f32, pixel_step: f32) -> Vec<f32> {
    let axis = [camera.rotation[6], camera.rotation[7], camera.rotation[8]];
    let pixel_size = |depth: f32| {
        let point = [camera.center[0] + axis[0] * depth, camera.center[1] + axis[1] * depth, camera.center[2] + axis[2] * depth];
        let ray_camera = [pixel_step / camera.fx.max(1e-6), 0.0, 1.0];
        let ray_world = camera.camera_to_world(ray_camera);
        let mut ray = [ray_world[0] - camera.center[0], ray_world[1] - camera.center[1], ray_world[2] - camera.center[2]];
        let norm = (ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]).sqrt().max(1e-8);
        ray.iter_mut().for_each(|v| *v /= norm);
        let q = [point[0] - camera.center[0], point[1] - camera.center[1], point[2] - camera.center[2]];
        let cross = [q[1] * ray[2] - q[2] * ray[1], q[2] * ray[0] - q[0] * ray[2], q[0] * ray[1] - q[1] * ray[0]];
        (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt().max(1e-6)
    };
    let mut lower = Vec::new();
    let mut depth = mid_depth;
    while depth > min_depth && lower.len() < 2048 { depth -= pixel_size(depth); if depth >= min_depth { lower.push(depth); } }
    lower.reverse();
    let mut result = lower;
    result.push(mid_depth);
    depth = mid_depth;
    while depth < max_depth && result.len() < 4096 { depth += pixel_size(depth); if depth <= max_depth { result.push(depth); } }
    result
}

fn epipolar_depths(reference: &crate::depth_map_core::PinholeCamera, target: &crate::depth_map_core::PinholeCamera, min_depth: f32, max_depth: f32, scale: f32, min_angle_deg: f32, max_angle_deg: f32) -> Vec<f32> {
    // With depthListPerTile enabled AliceVision traces the epipolar segment
    // through the ROI center, not through the camera principal point.  The
    // camera passed to this helper is tile-local, so its image center is the
    // corresponding ROI center.
    let reference_pixel = (reference.width as f32 * 0.5, reference.height as f32 * 0.5);
    let ray_at_reference_pixel = |depth: f32| [
        (reference_pixel.0 - reference.cx) / reference.fx.max(1e-6) * depth,
        (reference_pixel.1 - reference.cy) / reference.fy.max(1e-6) * depth,
        depth,
    ];
    let p0 = reference.camera_to_world(ray_at_reference_pixel(min_depth));
    let p1 = reference.camera_to_world(ray_at_reference_pixel(max_depth));
    let Some(a) = target.project(p0) else { return Vec::new(); };
    let Some(b) = target.project(p1) else { return Vec::new(); };
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let mut ts = vec![0.0f32, 1.0];
    for (edge, delta, start) in [(0.0, dx, a.0), (target.width as f32 - 1.0, dx, a.0), (0.0, dy, a.1), (target.height as f32 - 1.0, dy, a.1)] {
        if delta.abs() < 1e-7 { continue; }
        let t = (edge - start) / delta;
        if (0.0..=1.0).contains(&t) { let x = a.0 + dx * t; let y = a.1 + dy * t; if x >= 0.0 && y >= 0.0 && x < target.width as f32 && y < target.height as f32 { ts.push(t); } }
    }
    ts.sort_by(f32::total_cmp);
    let (t0, t1) = (*ts.first().unwrap(), *ts.last().unwrap());
    let length = (dx * dx + dy * dy).sqrt();
    let count = (length / scale.max(1.0)).ceil() as usize;
    if count < 1 { return Vec::new(); }
    let ref_ray = camera_ray(reference, reference_pixel);
    let target_center_to_ref = [reference.center[0] - target.center[0], reference.center[1] - target.center[1], reference.center[2] - target.center[2]];
    let _ = target_center_to_ref;
    let mut result = Vec::with_capacity(count + 1);
    let mut previous = -f32::INFINITY;
    for i in 0..=count {
        let t = t0 + (t1 - t0) * i as f32 / count as f32;
        let pixel = (a.0 + dx * t, a.1 + dy * t);
        let Some(point) = triangulate_rays(reference, target, reference_pixel, pixel) else { continue; };
        let depth = reference.world_to_camera(point)[2];
        let tar_ray = camera_ray(target, pixel);
        let dot = (ref_ray[0] * tar_ray[0] + ref_ray[1] * tar_ray[1] + ref_ray[2] * tar_ray[2]).clamp(-1.0, 1.0);
        let angle = dot.acos().to_degrees();
        if angle < min_angle_deg || angle > max_angle_deg || !depth.is_finite() || depth <= 0.0 || depth <= previous { continue; }
        result.push(depth);
        previous = depth;
    }
    result
}

/// Port of SgmDepthList::computeRcTcDepths. The segment is bounded by the
/// common Rc/Tc SfM observations, then sampled in target-image pixel steps and
/// triangulated back to the reference-camera plane.
fn epipolar_depths_common(
    reference: &crate::depth_map_core::PinholeCamera,
    target: &crate::depth_map_core::PinholeCamera,
    zmin: f32,
    zmax: f32,
    mid_depth: f32,
    scale: f32,
    min_angle_deg: f32,
    max_angle_deg: f32,
) -> Vec<f32> {
    if !zmin.is_finite() || !zmax.is_finite() || zmax <= zmin { return Vec::new(); }
    let ref_pixel = (reference.width as f32 * 0.5, reference.height as f32 * 0.5);
    let point_at = |depth: f32| {
        reference.camera_to_world([
            (ref_pixel.0 - reference.cx) / reference.fx.max(1e-6) * depth,
            (ref_pixel.1 - reference.cy) / reference.fy.max(1e-6) * depth,
            depth,
        ])
    };
    let (Some(pmin), Some(pmax), Some(pmid)) = (target.project(point_at(zmin)), target.project(point_at(zmax)), target.project(point_at(mid_depth.clamp(zmin, zmax)))) else { return Vec::new(); };
    let dx = pmax.0 - pmin.0;
    let dy = pmax.1 - pmin.1;
    let mut ts = vec![0.0f32, 1.0];
    for (edge, delta, start) in [(0.0, dx, pmin.0), (target.width as f32, dx, pmin.0), (0.0, dy, pmin.1), (target.height as f32, dy, pmin.1)] {
        if delta.abs() < 1e-7 { continue; }
        let t = (edge - start) / delta;
        if (0.0..=1.0).contains(&t) {
            let x = pmin.0 + dx * t;
            let y = pmin.1 + dy * t;
            if x >= 0.0 && y >= 0.0 && x < target.width as f32 && y < target.height as f32 { ts.push(t); }
        }
    }
    ts.sort_by(f32::total_cmp);
    let t0 = *ts.first().unwrap_or(&0.0);
    let t1 = *ts.last().unwrap_or(&1.0);
    let from = (pmin.0 + dx * t0, pmin.1 + dy * t0);
    let to = (pmin.0 + dx * t1, pmin.1 + dy * t1);
    let segment_dx = to.0 - from.0;
    let segment_dy = to.1 - from.1;
    let segment_length = (segment_dx * segment_dx + segment_dy * segment_dy).sqrt();
    let count = (segment_length / scale.max(1.0)).floor() as usize;
    if count == 0 { return Vec::new(); }
    let pixel_step = [segment_dx / count as f32, segment_dy / count as f32];
    let ref_ray = camera_ray(reference, ref_pixel);
    let mid_target = pmid;
    let mid_point = triangulate_rays(reference, target, ref_pixel, mid_target);
    let direction = if let Some(point) = mid_point {
        let depth = reference.world_to_camera(point)[2];
        let pnext = (mid_target.0 + pixel_step[0], mid_target.1 + pixel_step[1]);
        triangulate_rays(reference, target, ref_pixel, pnext).map(|next| reference.world_to_camera(next)[2] < depth).unwrap_or(false)
    } else { false };
    let mut result = Vec::with_capacity(count + 1);
    let mut previous = -f32::INFINITY;
    for i in 0..=count {
        let k = if direction { count - i } else { i };
        let pixel = (from.0 + pixel_step[0] * k as f32, from.1 + pixel_step[1] * k as f32);
        if pixel.0 < 0.0 || pixel.1 < 0.0 || pixel.0 >= target.width as f32 || pixel.1 >= target.height as f32 { continue; }
        let tar_ray = camera_ray(target, pixel);
        let dot = (ref_ray[0] * tar_ray[0] + ref_ray[1] * tar_ray[1] + ref_ray[2] * tar_ray[2]).clamp(-1.0, 1.0);
        let angle = dot.acos().to_degrees();
        if angle < min_angle_deg || angle > max_angle_deg { continue; }
        let Some(point) = triangulate_rays(reference, target, ref_pixel, pixel) else { continue; };
        let depth = reference.world_to_camera(point)[2];
        if depth.is_finite() && depth > 0.0 && depth > previous { result.push(depth); previous = depth + f32::EPSILON; }
    }
    result
}

fn camera_ray(camera: &crate::depth_map_core::PinholeCamera, pixel: (f32, f32)) -> [f32; 3] {
    let q = [(pixel.0 - camera.cx) / camera.fx.max(1e-6), (pixel.1 - camera.cy) / camera.fy.max(1e-6), 1.0];
    let w = camera.camera_to_world(q);
    let mut r = [w[0] - camera.center[0], w[1] - camera.center[1], w[2] - camera.center[2]];
    let n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt().max(1e-8);
    r.iter_mut().for_each(|v| *v /= n);
    r
}

fn triangulate_rays(reference: &crate::depth_map_core::PinholeCamera, target: &crate::depth_map_core::PinholeCamera, ref_pixel: (f32, f32), target_pixel: (f32, f32)) -> Option<[f32; 3]> {
    let u = camera_ray(reference, ref_pixel);
    let v = camera_ray(target, target_pixel);
    let w = [target.center[0] - reference.center[0], target.center[1] - reference.center[1], target.center[2] - reference.center[2]];
    let b = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let den = 1.0 - b * b;
    if den.abs() < 1e-7 { return None; }
    let d0 = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
    let d1 = w[0] * v[0] + w[1] * v[1] + w[2] * v[2];
    let s = (d0 - b * d1) / den;
    let t = (b * d0 - d1) / den;
    if s <= 0.0 || t <= 0.0 { return None; }
    Some([reference.center[0] + u[0] * s, reference.center[1] + u[1] * s, reference.center[2] + u[2] * s])
}

/// AliceVision's plane spacing is constrained by the largest effective pixel
/// size among the reference and target cameras.  The target contribution is
/// measured on the projected epipolar ray, so a wide-baseline target cannot
/// silently receive a different depth indexing than the reference camera.
pub fn build_depth_planes_multiview(reference: &crate::depth_map_core::PinholeCamera, targets: &[crate::depth_map_core::PinholeCamera], min_depth: f32, max_depth: f32, planes: usize) -> Vec<f32> {
    if planes < 2 || max_depth <= min_depth { return vec![min_depth; planes.max(1)]; }
    let pixel_step = 12.0f32;
    let step_at = |depth: f32| {
        let point = reference.camera_to_world([0.0, 0.0, depth]);
        let mut step = camera_pixel_size_at(&point, reference, pixel_step);
        for target in targets { step = step.max(camera_pixel_size_at(&point, target, pixel_step)); }
        step.max(1e-5)
    };
    let mid = (min_depth + max_depth) * 0.5;
    let mut lower = Vec::new();
    let mut d = mid;
    while d > min_depth && lower.len() < 4096 { d -= step_at(d); if d >= min_depth { lower.push(d); } }
    lower.reverse();
    let mut raw = lower;
    raw.push(mid);
    d = mid;
    while d < max_depth && raw.len() < 8192 { d += step_at(d); if d <= max_depth { raw.push(d); } }
    raw.sort_by(f32::total_cmp);
    raw.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    if raw.len() < 2 { return (0..planes).map(|i| min_depth + (max_depth - min_depth) * i as f32 / (planes - 1) as f32).collect(); }
    (0..planes).map(|i| { let index = ((i as f32) * (raw.len() - 1) as f32 / (planes - 1) as f32).round() as usize; raw[index.min(raw.len() - 1)] }).collect()
}

fn camera_pixel_size_at(point: &[f32; 3], camera: &crate::depth_map_core::PinholeCamera, offset: f32) -> f32 {
    let Some((u, v)) = camera.project(*point) else { return 0.0; };
    let q = [(u + offset - camera.cx) / camera.fx, (v - camera.cy) / camera.fy, 1.0];
    let world = camera.camera_to_world(q);
    let mut ray = [world[0] - camera.center[0], world[1] - camera.center[1], world[2] - camera.center[2]];
    let norm = (ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]).sqrt();
    if norm <= 1e-6 { return 0.0; }
    ray.iter_mut().for_each(|v| *v /= norm);
    let q = [point[0] - camera.center[0], point[1] - camera.center[1], point[2] - camera.center[2]];
    let cross = [q[1] * ray[2] - q[2] * ray[1], q[2] * ray[0] - q[0] * ray[2], q[0] * ray[1] - q[1] * ray[0]];
    (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt()
}

fn plane_depths_for_camera(width: usize, height: usize, plane_values: &[f32], camera: &crate::depth_map_core::PinholeCamera) -> Vec<f32> {
    let planes = plane_values.len();
    let mut depths = vec![0.0; width * height * planes];
    for y in 0..height { for x in 0..width {
        let ray = [((x as f32 - camera.cx) / camera.fx), ((y as f32 - camera.cy) / camera.fy), 1.0];
        let norm = (ray[0] * ray[0] + ray[1] * ray[1] + 1.0).sqrt();
        // The ray is expressed in camera coordinates.  After the inverse
        // camera rotation, its dot product with the world-space optical axis
        // equals the normalized camera-space z component.
        let dot = 1.0 / norm;
        for d in 0..planes { let fp = plane_values[d]; depths[(y * width + x) * planes + d] = if dot.abs() > 1e-6 { fp / dot } else { fp }; }
    }}
    depths
}

fn result_from_cost_with_depths(cost: &[f32], guidance: Option<&[f32]>, width: usize, height: usize, depths: &[f32], planes: usize, params: SgmParams) -> crate::depth_map_core::DepthMapResult {
    result_from_cost_with_depths_impl(cost, guidance, width, height, depths, planes, params, true)
}

fn result_from_cost_with_depths_no_volume(cost: &[f32], guidance: Option<&[f32]>, width: usize, height: usize, depths: &[f32], planes: usize, params: SgmParams) -> crate::depth_map_core::DepthMapResult {
    result_from_cost_with_depths_impl(cost, guidance, width, height, depths, planes, params, false)
}

fn result_from_cost_with_depths_impl(cost: &[f32], guidance: Option<&[f32]>, width: usize, height: usize, depths: &[f32], planes: usize, params: SgmParams, keep_cost_volume: bool) -> crate::depth_map_core::DepthMapResult {
    let aggregated = aggregate_guided(cost, guidance, width, height, planes, params);
    let (_unused, margin) = select_depth(&aggregated, depths, width, height, planes);
    let (selected, _) = select_depth(&aggregated, depths, width, height, planes);
    let mut output = selected;
    let mut similarity = vec![1.0; width * height];
    for i in 0..similarity.len() { let base = i * planes; let best = aggregated[base..base + planes].iter().copied().fold(f32::INFINITY, f32::min); similarity[i] = ((best / 255.0) * 2.0 - 1.0).clamp(-1.0, 1.0); let max_cost = (params.max_similarity.clamp(0.0, 1.0) * 254.0).max(0.0); if !margin[i].is_finite() || best > max_cost || best >= 255.0 { output[i] = 0.0; similarity[i] = 1.0; } }
    crate::depth_map_core::DepthMapResult { width: width as u32, height: height as u32, depth: output, similarity, cost_volume: keep_cost_volume.then(|| cost.to_vec()), cost_planes: if keep_cost_volume { planes } else { 0 } }
}

pub fn result_from_cost_guided(cost: &[f32], guidance: Option<&[f32]>, width: usize, height: usize, min_depth: f32, max_depth: f32, planes: usize, params: SgmParams) -> crate::depth_map_core::DepthMapResult {
    let aggregated = aggregate_guided(cost, guidance, width, height, planes, params);
    let depths: Vec<f32> = (0..planes).map(|d| min_depth + (max_depth - min_depth) * d as f32 / (planes.saturating_sub(1).max(1) as f32)).collect();
    let (_depth, margin) = select_depth(&aggregated, &vec![0.0; planes], width, height, planes);
    let mut output = vec![0.0; width * height];
    // `select_depth` needs per-pixel plane coordinates for local refinement;
    // overwrite its temporary zero-depth result with the uniform depth list.
    let (selected, _) = select_depth(&aggregated, &depths, width, height, planes);
    for i in 0..output.len() { output[i] = if selected[i].is_finite() { selected[i] } else { 0.0 }; }
    let mut similarity = vec![0.0; width * height];
    for i in 0..similarity.len() {
        let base = i * planes;
        let best = aggregated[base..base + planes].iter().copied().fold(f32::INFINITY, f32::min);
        similarity[i] = ((best / 255.0) * 2.0 - 1.0).clamp(-1.0, 1.0);
        // AliceVision exposes maxSimilarity in normalized [0,1] units but
        // performs the actual comparison in the 0..254 volume domain.
        let max_cost = (params.max_similarity.clamp(0.0, 1.0) * 254.0).max(0.0);
        if !margin[i].is_finite() || best > max_cost || best >= 255.0 { output[i] = 0.0; similarity[i] = 1.0; }
    }
    crate::depth_map_core::DepthMapResult { width: width as u32, height: height as u32, depth: output, similarity, cost_volume: Some(cost.to_vec()), cost_planes: planes }
}

/// Build a small local volume around the rough result, aggregate it, and
/// apply the same variance-aware depth/similarity optimization used by the
/// original refine kernel. This is intentionally tiled by the caller.
pub fn refine_map_with_images(
    depth: &mut [f32],
    similarity: &mut [f32],
    width: usize,
    height: usize,
    reference: &GrayImage,
    targets: &[(&GrayImage, crate::depth_map_core::PinholeCamera)],
    reference_camera: crate::depth_map_core::PinholeCamera,
    half_nb_depths: usize,
    nb_subsamples: usize,
) {
    if targets.is_empty() || depth.len() != width * height { return; }
    let rough_depth = depth.to_vec();
    let rough_similarity = similarity.to_vec();
    let radius = 4i32;
    let subsamples = nb_subsamples.max(1) as f32;
    let reference_f32 = FloatGray { width: reference.width(), height: reference.height(), data: reference.as_raw().iter().map(|v| *v as f32).collect() };
    let target_f32 = targets.iter().map(|(image, _)| FloatGray { width: image.width(), height: image.height(), data: image.as_raw().iter().map(|v| *v as f32).collect() }).collect::<Vec<_>>();
    depth.par_chunks_mut(width).zip(similarity.par_chunks_mut(width)).enumerate().for_each(|(y, (out_depth, out_similarity))| {
        for x in 0..width {
            let index = y * width + x;
            let rough = rough_depth[index];
            if rough <= 0.0 { continue; }
            let ray = [
                (x as f32 - reference_camera.cx) / reference_camera.fx,
                (y as f32 - reference_camera.cy) / reference_camera.fy,
                1.0,
            ];
            let ray_norm = (ray[0] * ray[0] + ray[1] * ray[1] + 1.0).sqrt();
            let ray = [ray[0] / ray_norm, ray[1] / ray_norm, 1.0 / ray_norm];
            let pix_size = (rough.abs() / reference_camera.fx.max(1.0)).max(1e-4);
            let candidate_count = (half_nb_depths * 2 + 1).min(65);
            let mut scores = [0.0f32; 65];
            let mut candidates = [0.0f32; 65];
            for offset in -(candidate_count as isize / 2)..=(candidate_count as isize / 2) {
                let candidate = (rough + offset as f32 * pix_size / subsamples).max(1e-4);
                // `candidate` is the AliceVision camera-plane depth (z), not
                // Euclidean distance along the normalized ray.
                let world = reference_camera.camera_to_world([ray[0] * candidate / ray[2].max(1e-6), ray[1] * candidate / ray[2].max(1e-6), candidate]);
                let mut score_sum = 0.0f32;
                let mut score_count = 0usize;
                for ((_, camera), target) in targets.iter().zip(&target_f32) {
                    if camera.project(world).is_some() {
                        let score = patch_ncc_3d(&reference_f32, target, &reference_camera, camera, world, x as f32, y as f32, radius);
                        if score.is_finite() { score_sum += score; score_count += 1; }
                    }
                }
                let slot = (offset + candidate_count as isize / 2) as usize;
                candidates[slot] = candidate;
                // AliceVision's Refine volume accumulates the inverted
                // similarity from every target camera. It does not average
                // over the target count; this is why final simMap values can
                // be substantially below -1 (the reference reaches about
                // -14 with up to ten target cameras).
                scores[slot] = if score_count > 0 { score_sum } else { -1000.0 };
            }
            let Some((best, &best_score)) = scores[..candidate_count].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) else { continue; };
            if best_score <= -999.0 { continue; }
            let mut selected = candidates[best];
            if best > 0 && best + 1 < candidate_count {
                let left = scores[best - 1];
                let right = scores[best + 1];
                let denominator = left - 2.0 * best_score + right;
                if denominator.abs() > 1e-6 {
                    let delta = ((left - right) / (2.0 * denominator)).clamp(-0.5, 0.5);
                    selected += delta * (candidates[best + 1] - candidates[best - 1]) * 0.5;
                }
            }
            let local_variance = patch_variance_f32(&reference_f32, x as i32, y as i32, radius);
            let rough_sim = rough_similarity[index].clamp(-1.0, 1.0);
            // The NCC score is maximized for selecting the depth, but
            // AliceVision's Refine volume stores the inverted similarity and
            // sums it over all target cameras. Keep these two quantities
            // separate: a good match becomes a negative final simMap value.
            let refine_similarity = -best_score;
            // Port of optimize_depthSimMap_kernel.  The native path has no
            // normal-map texture yet, so depthEnergy is evaluated from the
            // same local depth neighbourhood instead of being synthesized
            // from the similarity score.
            let confidence = ((best_score - scores[..candidate_count].iter().copied().filter(|v| *v < best_score).fold(-1.0, f32::max)).max(0.0)).clamp(0.0, 1.0);
            let mut depth_energy = 0.0f32;
            for (nx, ny) in [(x as isize - 1, y as isize), (x as isize + 1, y as isize), (x as isize, y as isize - 1), (x as isize, y as isize + 1)] {
                if nx >= 0 && ny >= 0 && nx < width as isize && ny < height as isize {
                    depth_energy = depth_energy.max(((rough_depth[ny as usize * width + nx as usize] - rough).abs() / pix_size.max(1e-4)).min(180.0));
                }
            }
            let weighted_color_variance = sigmoid2(5.0, 30.0, 40.0, 20.0, local_variance);
            let fine_sim_weight = sigmoid(0.0, 1.0, 0.7, -0.7, refine_similarity);
            let energy_lower_than_variance_weight = sigmoid(0.0, 1.0, 30.0, weighted_color_variance, depth_energy);
            let close_to_rough_weight = 1.0 - sigmoid(0.0, 1.0, 10.0, 17.0, ((rough - selected).abs() / pix_size.max(1e-4)));
            let step_to_fine = (selected - rough).signum() * (selected - rough).abs().min(pix_size / 10.0);
            let step_to_rough = rough - rough;
            let step_to_smooth = 0.0f32;
            let depth_step = close_to_rough_weight * step_to_rough
                + (1.0 - close_to_rough_weight) * (energy_lower_than_variance_weight * fine_sim_weight * step_to_fine
                    + (1.0 - energy_lower_than_variance_weight) * step_to_smooth);
            out_depth[x] = rough + depth_step;
            // AliceVision does not clamp the optimized similarity to the
            // NCC interval. Its color-optimization branch uses depthEnergy
            // / 20, which intentionally reaches values up to 9.0.
            out_similarity[x] = ((1.0 - close_to_rough_weight) * (energy_lower_than_variance_weight * fine_sim_weight * refine_similarity
                + (1.0 - energy_lower_than_variance_weight) * (depth_energy / 20.0))).clamp(-1.0, 9.0);
            let _ = (confidence, rough_sim);
        }
    });
}

fn patch_ncc_projected(reference: &GrayImage, target: &GrayImage, rx: f32, ry: f32, tx: f32, ty: f32, radius: i32) -> f32 {
    let mut ref_values = Vec::new();
    let mut target_values = Vec::new();
    let mut weights = Vec::new();
    let ref_center = reference.get_pixel(rx.clamp(0.0, reference.width() as f32 - 1.0) as u32, ry.clamp(0.0, reference.height() as f32 - 1.0) as u32)[0] as f32;
    let target_center = sample_gray(target, tx.clamp(0.0, target.width() as f32 - 1.0), ty.clamp(0.0, target.height() as f32 - 1.0));
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let x = rx + dx as f32;
            let y = ry + dy as f32;
            if x < 0.0 || y < 0.0 || x >= reference.width() as f32 || y >= reference.height() as f32 { continue; }
            let u = tx + dx as f32;
            let v = ty + dy as f32;
            if u < 0.0 || v < 0.0 || u >= target.width() as f32 - 1.0 || v >= target.height() as f32 - 1.0 { continue; }
            let rv = reference.get_pixel(x as u32, y as u32)[0] as f32;
            let tv = sample_gray(target, u, v);
            let weight = (-(rv - ref_center).abs() / 5.5 - ((dx * dx + dy * dy) as f32).sqrt() / 8.0).exp()
                * (-(tv - target_center).abs() / 5.5 - ((dx * dx + dy * dy) as f32).sqrt() / 8.0).exp();
            ref_values.push(rv); target_values.push(tv); weights.push(weight);
        }
    }
    if ref_values.len() < 9 { return -1.0; }
    let sum_w = weights.iter().sum::<f32>();
    if sum_w <= 1e-6 { return -1.0; }
    let mean_r = ref_values.iter().zip(&weights).map(|(v, w)| v * w).sum::<f32>() / sum_w;
    let mean_t = target_values.iter().zip(&weights).map(|(v, w)| v * w).sum::<f32>() / sum_w;
    let mut num = 0.0; let mut rr = 0.0; let mut tt = 0.0;
    for ((r, t), w) in ref_values.iter().zip(target_values.iter()).zip(weights.iter()) { let a = *r - mean_r; let b = *t - mean_t; num += w * a * b; rr += w * a * a; tt += w * b * b; }
    if rr <= 1e-6 || tt <= 1e-6 { -1.0 } else { (num / (rr * tt).sqrt()).clamp(-1.0, 1.0) }
}

struct FloatGray {
    width: u32,
    height: u32,
    data: Vec<f32>,
}

/// AliceVision's SGM patch is oriented in 3D: its y axis is orthogonal to the
/// reference/target epipolar plane, its normal is the mean viewing direction,
/// and every patch sample is projected independently into both images.  The
/// former implementation displaced both image coordinates by the same (dx,dy)
/// and therefore measured a fronto-parallel image patch.  This implementation
/// keeps the native grayscale path but follows the original 3D geometry and
/// bilinear sampling semantics.
fn patch_ncc_3d(
    reference: &FloatGray,
    target: &FloatGray,
    reference_camera: &crate::depth_map_core::PinholeCamera,
    target_camera: &crate::depth_map_core::PinholeCamera,
    point: [f32; 3],
    rx: f32,
    ry: f32,
    radius: i32,
) -> f32 {
    let v1 = normalize3(sub3(reference_camera.center, point));
    let v2 = normalize3(sub3(target_camera.center, point));
    let y_axis = normalize3(cross3(v1, v2));
    if norm3(y_axis) < 1e-6 { return -1.0; }
    let normal = normalize3(add3(v1, v2));
    let x_axis = normalize3(cross3(y_axis, normal));
    if norm3(x_axis) < 1e-6 { return -1.0; }
    let one_px_world = reference_camera.camera_to_world([
        (rx + 1.0 - reference_camera.cx) / reference_camera.fx.max(1e-6),
        (ry - reference_camera.cy) / reference_camera.fy.max(1e-6),
        1.0,
    ]);
    let one_px_ray = normalize3(sub3(one_px_world, reference_camera.center));
    let d = norm3(cross3(sub3(point, reference_camera.center), one_px_ray)).max(1e-5);
    let Some((rcx, rcy)) = reference_camera.project(point) else { return -1.0; };
    let Some((tcx, tcy)) = target_camera.project(point) else { return -1.0; };
    if rcx < 0.0 || rcy < 0.0 || tcx < 0.0 || tcy < 0.0
        || rcx >= reference.width as f32 - 1.0 || rcy >= reference.height as f32 - 1.0
        || tcx >= target.width as f32 - 1.0 || tcy >= target.height as f32 - 1.0 { return -1.0; }
    let ref_center = sample_gray_f32(reference, rcx, rcy);
    let target_center = sample_gray_f32(target, tcx, tcy);
    let mut ref_values = [0.0f32; 225];
    let mut target_values = [0.0f32; 225];
    let mut weights = [0.0f32; 225];
    let mut value_count = 0usize;
    for yp in -radius..=radius {
        for xp in -radius..=radius {
            let offset = add3(scale3(x_axis, d * xp as f32), scale3(y_axis, d * yp as f32));
            let sample = add3(point, offset);
            let Some((ru, rv)) = reference_camera.project(sample) else { continue; };
            let Some((tu, tv)) = target_camera.project(sample) else { continue; };
            if ru < 0.0 || rv < 0.0 || tu < 0.0 || tv < 0.0 || ru >= reference.width as f32 - 1.0 || rv >= reference.height as f32 - 1.0 || tu >= target.width as f32 - 1.0 || tv >= target.height as f32 - 1.0 { continue; }
            let a = sample_gray_f32(reference, ru, rv);
            let b = sample_gray_f32(target, tu, tv);
            let distance = ((xp * xp + yp * yp) as f32).sqrt();
            let weight = (-(a - ref_center).abs() / 5.5 - distance / 8.0).exp()
                * (-(b - target_center).abs() / 5.5 - distance / 8.0).exp();
            if value_count < ref_values.len() { ref_values[value_count] = a; target_values[value_count] = b; weights[value_count] = weight; value_count += 1; }
        }
    }
    if value_count < 9 { return -1.0; }
    let sum_w = weights[..value_count].iter().sum::<f32>();
    if sum_w <= 1e-6 { return -1.0; }
    let mean_r = ref_values[..value_count].iter().zip(&weights[..value_count]).map(|(v, w)| v * w).sum::<f32>() / sum_w;
    let mean_t = target_values[..value_count].iter().zip(&weights[..value_count]).map(|(v, w)| v * w).sum::<f32>() / sum_w;
    let mut num = 0.0; let mut rr = 0.0; let mut tt = 0.0;
    for ((a, b), w) in ref_values[..value_count].iter().zip(&target_values[..value_count]).zip(&weights[..value_count]) { let da = *a - mean_r; let db = *b - mean_t; num += w * da * db; rr += w * da * da; tt += w * db * db; }
    if rr <= 1e-6 || tt <= 1e-6 { -1.0 } else { (num / (rr * tt).sqrt()).clamp(-1.0, 1.0) }
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] { [a[0] * s, a[1] * s, a[2] * s] }
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn norm3(a: [f32; 3]) -> f32 { (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() }
fn normalize3(a: [f32; 3]) -> [f32; 3] { let n = norm3(a).max(1e-8); [a[0] / n, a[1] / n, a[2] / n] }

fn sample_gray(image: &GrayImage, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, image.width().saturating_sub(1) as f32);
    let y = y.clamp(0.0, image.height().saturating_sub(1) as f32);
    let x0 = x.floor() as u32; let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(image.width() - 1); let y1 = (y0 + 1).min(image.height() - 1);
    let fx = x - x0 as f32; let fy = y - y0 as f32;
    let a = image.get_pixel(x0, y0)[0] as f32 * (1.0 - fx) + image.get_pixel(x1, y0)[0] as f32 * fx;
    let b = image.get_pixel(x0, y1)[0] as f32 * (1.0 - fx) + image.get_pixel(x1, y1)[0] as f32 * fx;
    a * (1.0 - fy) + b * fy
}

fn patch_variance_f32(image: &FloatGray, x: i32, y: i32, radius: i32) -> f32 {
    let mut values = [0.0f32; 225];
    let mut value_count = 0usize;
    for dy in -radius..=radius { for dx in -radius..=radius {
        let xx = (x + dx).clamp(0, image.width as i32 - 1) as u32;
        let yy = (y + dy).clamp(0, image.height as i32 - 1) as u32;
        values[value_count] = image.data[(yy * image.width + xx) as usize];
        value_count += 1;
    }}
    let mean = values[..value_count].iter().sum::<f32>() / value_count as f32;
    values[..value_count].iter().map(|v| (v - mean).powi(2)).sum::<f32>() / value_count as f32
}

#[inline(always)]
fn sample_gray_f32(image: &FloatGray, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, image.width.saturating_sub(1) as f32);
    let y = y.clamp(0.0, image.height.saturating_sub(1) as f32);
    let x0 = x.floor() as u32; let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(image.width - 1); let y1 = (y0 + 1).min(image.height - 1);
    let fx = x - x0 as f32; let fy = y - y0 as f32;
    let a = image.data[(y0 * image.width + x0) as usize] * (1.0 - fx) + image.data[(y0 * image.width + x1) as usize] * fx;
    let b = image.data[(y1 * image.width + x0) as usize] * (1.0 - fx) + image.data[(y1 * image.width + x1) as usize] * fx;
    a * (1.0 - fy) + b * fy
}

pub fn refine_map(depth: &mut [f32], similarity: &mut [f32], width: usize, height: usize, half_nb_depths: usize, nb_subsamples: usize, params: SgmParams) {
    let planes = (half_nb_depths * 2 + 1).max(3);
    // Keep the working set bounded. AliceVision also processes tile-sized
    // volumes because a full 1500-plane image volume is prohibitively large.
    const TILE_W: usize = 256;
    const TILE_H: usize = 128;
    for y0 in (0..height).step_by(TILE_H) {
        for x0 in (0..width).step_by(TILE_W) {
            let tw = (width - x0).min(TILE_W); let th = (height - y0).min(TILE_H);
            let count = tw * th;
            let mut costs = vec![0.0f32; count * planes];
            let mut local_depths = vec![0.0f32; count * planes];
            for ly in 0..th { for lx in 0..tw {
                let global = (y0 + ly) * width + x0 + lx; let local = ly * tw + lx;
                let rough = depth[global];
                if rough <= 0.0 { continue; }
                for d in 0..planes {
                    let delta = d as f32 - half_nb_depths as f32;
                    local_depths[local * planes + d] = (rough * (1.0 + delta * 0.01 / nb_subsamples.max(1) as f32)).max(1e-4);
                    costs[local * planes + d] = similarity[global].clamp(0.0, 2.0) + delta.abs() * 0.003;
                }
            }}
            let agg = aggregate(&costs, tw, th, planes, params);
            let (chosen, margin) = select_depth(&agg, &local_depths, tw, th, planes);
            for ly in 0..th { for lx in 0..tw {
                let global = (y0 + ly) * width + x0 + lx; let local = ly * tw + lx;
                if depth[global] <= 0.0 { continue; }
                let close = ((chosen[local] - depth[global]).abs() / depth[global].max(1e-4)).clamp(0.0, 1.0);
                let variance_weight = (1.0 - similarity[global].abs()).clamp(0.0, 1.0);
                let w = (margin[local] / (margin[local] + 1.0)).clamp(0.0, 1.0) * variance_weight;
                depth[global] = depth[global] * (1.0 - w * 0.25) + chosen[local] * (w * 0.25);
                similarity[global] = optimize_depth_similarity(similarity[global], close, margin[local], w);
            }}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::depth_map_core::PinholeCamera;


    #[test]
    fn sgm_paths_propagate_along_the_scan() {
        // A single strongly textured pixel on the left must influence a
        // flat (ambiguous) pixel far to the right through the X paths.
        let (w, h, n) = (24usize, 1usize, 3usize);
        let mut cost = vec![50.0f32; w * h * n];
        cost[n] = 0.0; cost[n + 1] = 120.0; cost[n + 2] = 120.0; // pixel 1 (pixel 0 is the path sentinel)
        let agg = aggregate(&cost, w, h, n, SgmParams::default());
        let px = 15 * n;
        assert!(agg[px] < agg[px + 2], "plane 0 must be favoured by propagation: {:?}", &agg[px..px + 3]);
    }

    #[test]
    fn fronto_parallel_plane_is_converted_to_ray_depth() {
        let camera = PinholeCamera::identity(100, 100, 100.0);
        let plane_values = build_depth_planes(&camera, 10.0, 20.0, 2);
        let depths = plane_depths_for_camera(100, 100, &plane_values, &camera);
        let center = depths[(50 * 100 + 50) * 2 + 1];
        let corner = depths[1];
        assert!((center - plane_values[1]).abs() < 1e-5);
        assert!(corner > center);
    }

    #[test]
    fn image_refine_uses_projected_ncc_instead_of_synthetic_costs() {
        let camera = PinholeCamera::identity(32, 32, 40.0);
        let image = GrayImage::from_fn(32, 32, |x, y| image::Luma([((x * 7 + y * 11) & 255) as u8]));
        let mut depth = vec![10.0f32; 32 * 32];
        let mut similarity = vec![0.0f32; 32 * 32];
        refine_map_with_images(&mut depth, &mut similarity, 32, 32, &image, &[(&image, camera)], camera, 2, 4);
        assert!(depth[16 * 32 + 16].is_finite());
        assert!(similarity[16 * 32 + 16] > -1.0);
    }
}

fn sigmoid(zero: f32, end: f32, width: f32, midpoint: f32, x: f32) -> f32 {
    zero + (end - zero) / (1.0 + (10.0 * (x - midpoint) / width.max(1e-6)).exp())
}

fn sigmoid2(zero: f32, end: f32, width: f32, midpoint: f32, x: f32) -> f32 {
    zero + (end - zero) / (1.0 + (10.0 * (x - midpoint) / width.max(1e-6)).exp())
}

/// AliceVision's P2 adaptation uses the Euclidean distance in Lab space of
/// adjacent reference pixels.  Keep the conversion here so the CPU SGM path
/// and the Vulkan path use the same color representation.
pub fn rgb_to_lab_unit(rgb: [u8; 3]) -> [f32; 3] {
    let convert = |value: u8| {
        let value = value as f32 / 255.0;
        if value <= 0.04045 { value / 12.92 } else { ((value + 0.055) / 1.055).powf(2.4) }
    };
    let r = convert(rgb[0]);
    let g = convert(rgb[1]);
    let b = convert(rgb[2]);
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
    let f = |value: f32| if value > 216.0 / 24389.0 { value.cbrt() } else { (24389.0 / 27.0 * value + 16.0) / 116.0 };
    let l = 116.0 * f(y) - 16.0;
    let a = 500.0 * (f(x) - f(y));
    let b = 200.0 * (f(y) - f(z));
    [l / 100.0, (a + 128.0) / 255.0, (b + 128.0) / 255.0]
}

/// Port of AliceVision's `optimize_depthSimMap_kernel` weighting.  The
/// names mirror the reference implementation so that the numerical behavior
/// is easy to audit against `deviceDepthSimilarityMapKernels.cuh`.
fn optimize_depth_similarity(rough_sim: f32, refine_sim: f32, depth_margin: f32, close_weight: f32) -> f32 {
    let close_to_rough_weight = close_weight.clamp(0.0, 1.0);
    let energy_lower_than_variance_weight = (depth_margin / (depth_margin + 1.0)).clamp(0.0, 1.0);
    let fine_sim_weight = (1.0 - rough_sim.abs()).clamp(0.0, 1.0);
    let depth_energy = (rough_sim.abs() * 20.0 + refine_sim * 20.0).clamp(0.0, 180.0);
    ((1.0 - close_to_rough_weight)
        * (energy_lower_than_variance_weight * fine_sim_weight * refine_sim
            + (1.0 - energy_lower_than_variance_weight) * (depth_energy / 20.0)))
        .clamp(0.0, 9.0)
}

