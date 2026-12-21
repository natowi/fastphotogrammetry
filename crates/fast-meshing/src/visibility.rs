// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Visibility-based closure ("visibility" surface mode, default):
//! GPU free-space voting along all depth rays on a coarse cell grid (cell = k x k x k voxel blocks),
//! three states per cell (seen-through free / occupied behind a surface / unknown), floater detection,
//! and a smooth inside/outside field u (harmonic interpolation with fixed free/inside cells, multigrid
//! cascade). Unknown regions are closed with the smooth u = threshold surface; confirmed free space
//! (rays from several directions pass through) stays open, so real holes are kept.

use crate::depth::DepthMap;
use crate::fusion::{FxMap, Mesh, Params, Volume};
use crate::gpu::Gpu;
use crate::log;
use anyhow::Result;
use rayon::prelude::*;

const SPV_FREE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/free_space.spv"));

#[derive(Clone, Debug)]
pub struct VisParams {
    /// pixel step of the voting rays
    pub ray_step: u32,
    /// confirmed free space: at least this many rays ...
    pub min_free: u32,
    /// ... from at least this many direction bins (8 azimuth x 4 elevation, ~45 deg)
    pub min_dirs: u32,
    /// free rays must exceed floater_ratio x surface samples in the cell (else: it is a surface cell)
    pub floater_ratio: f32,
    /// inside: at least this many rays end in front of the cell (cell behind a surface)
    pub min_behind: u32,
    /// how far behind the surface rays vote "occupied" (in cells)
    pub behind_cells: f32,
    /// inside/outside threshold on u (0 = outside, 1 = inside); higher -> fewer closures
    pub threshold: f32,
    /// Jacobi iterations per multigrid level
    pub iterations: usize,
    /// maximum number of coarse cells
    pub max_cells: usize,
    /// remove surface samples in confirmed free space (floaters)
    pub remove_floaters: bool,
    /// floater voxel: at least this many see-through views
    pub floater_min_views: u32,
    /// observed sign is propagated this many voxels into unobserved space
    pub propagate_voxels: u32,
    /// closure only within this many coarse cells of measured surface
    pub closure_range: f32,
    /// a coarse cell with at least this many surface samples is covered by the fine mesh
    pub closure_min_hits: u32,
}

pub struct Coarse {
    pub k: i32,
    pub cs: f64,
    pub dims: [usize; 3],
    pub u: Vec<f32>,
    pub floater: Vec<bool>,
    pub threshold: f32,
    /// surface samples per cell (measured surface present)
    pub hit: Vec<u32>,
}

impl Coarse {
    #[inline]
    fn idx(&self, c: [i64; 3]) -> Option<usize> {
        if c.iter().zip(self.dims.iter()).all(|(&v, &d)| v >= 0 && (v as usize) < d) {
            Some(c[0] as usize + self.dims[0] * (c[1] as usize + self.dims[1] * c[2] as usize))
        } else {
            None
        }
    }
    #[inline]
    fn u_at(&self, c: [i64; 3]) -> f32 {
        self.idx(c).map(|i| self.u[i]).unwrap_or(0.0)
    }
    /// trilinear u at a point given in voxel units (relative to the grid origin)
    pub fn u_interp(&self, pv: [f64; 3]) -> f32 {
        let vpc = 8.0 * self.k as f64; // voxels per cell
        let q = [pv[0] / vpc - 0.5, pv[1] / vpc - 0.5, pv[2] / vpc - 0.5];
        let b = [q[0].floor(), q[1].floor(), q[2].floor()];
        let f = [(q[0] - b[0]) as f32, (q[1] - b[1]) as f32, (q[2] - b[2]) as f32];
        let mut acc = 0.0;
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let w = (if dx == 1 { f[0] } else { 1.0 - f[0] }) * (if dy == 1 { f[1] } else { 1.0 - f[1] }) * (if dz == 1 { f[2] } else { 1.0 - f[2] });
                    acc += w * self.u_at([b[0] as i64 + dx, b[1] as i64 + dy, b[2] as i64 + dz]);
                }
            }
        }
        acc
    }
    /// signed value for a voxel (global voxel coordinate): >0 outside, <0 inside
    pub fn tsdf_at(&self, g: [i32; 3]) -> f32 {
        let u = self.u_interp([g[0] as f64 + 0.5, g[1] as f64 + 0.5, g[2] as f64 + 0.5]);
        ((self.threshold - u) * 4.0).clamp(-1.0, 1.0)
    }
    pub fn cell_of_block(&self, b: [i32; 3]) -> Option<usize> {
        self.idx([b[0].div_euclid(self.k) as i64, b[1].div_euclid(self.k) as i64, b[2].div_euclid(self.k) as i64])
    }
}

/// Harmonic interpolation with Dirichlet cells (fixed) and u = 0 outside the grid; multigrid cascade.
fn solve(dims: [usize; 3], val: Vec<f32>, fixed: Vec<bool>, iters: usize) -> Vec<f32> {
    if dims.iter().any(|&d| d > 4) && dims.iter().product::<usize>() > 4096 {
        let cd = [dims[0].div_ceil(2), dims[1].div_ceil(2), dims[2].div_ceil(2)];
        let n = cd[0] * cd[1] * cd[2];
        let mut cv = vec![0f32; n];
        let mut cf = vec![false; n];
        let mut cn = vec![0u32; n];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let i = x + dims[0] * (y + dims[1] * z);
                    if fixed[i] {
                        let j = x / 2 + cd[0] * (y / 2 + cd[1] * (z / 2));
                        cv[j] += val[i];
                        cn[j] += 1;
                        cf[j] = true;
                    }
                }
            }
        }
        for j in 0..n {
            if cn[j] > 0 {
                cv[j] /= cn[j] as f32;
            }
        }
        let coarse = solve(cd, cv, cf, iters);
        let mut cur: Vec<f32> = (0..val.len())
            .into_par_iter()
            .map(|i| {
                if fixed[i] {
                    return val[i];
                }
                let (x, y, z) = (i % dims[0], (i / dims[0]) % dims[1], i / (dims[0] * dims[1]));
                coarse[x / 2 + cd[0] * (y / 2 + cd[1] * (z / 2))]
            })
            .collect();
        jacobi(dims, &mut cur, &fixed, iters);
        cur
    } else {
        let mut cur: Vec<f32> = val.iter().zip(&fixed).map(|(&v, &f)| if f { v } else { 0.5 }).collect();
        jacobi(dims, &mut cur, &fixed, iters * 10);
        cur
    }
}

fn jacobi(dims: [usize; 3], cur: &mut Vec<f32>, fixed: &[bool], iters: usize) {
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let mut next = cur.clone();
    for _ in 0..iters {
        next.par_iter_mut().enumerate().for_each(|(i, o)| {
            if fixed[i] {
                return;
            }
            let (x, y, z) = (i % nx, (i / nx) % ny, i / (nx * ny));
            let g = |xx: isize, yy: isize, zz: isize| -> f32 {
                if xx < 0 || yy < 0 || zz < 0 || xx >= nx as isize || yy >= ny as isize || zz >= nz as isize {
                    0.0
                } else {
                    cur[xx as usize + nx * (yy as usize + ny * zz as usize)]
                }
            };
            let (x, y, z) = (x as isize, y as isize, z as isize);
            *o = (g(x - 1, y, z) + g(x + 1, y, z) + g(x, y - 1, z) + g(x, y + 1, z) + g(x, y, z - 1) + g(x, y, z + 1)) / 6.0;
        });
        std::mem::swap(cur, &mut next);
    }
}

/// Free-space voting on the GPU + labelling. `ext` = grid extent (bbox AABB size), origin = block origin.
pub fn build(gpu: &Gpu, maps: &[DepthMap], origin: [f64; 3], ext: [f64; 3], vs: f64, cs_min: f64, prm: &Params, vp: &VisParams) -> Result<Coarse> {
    let t0 = std::time::Instant::now();
    let mut k = 1i32;
    let dims = loop {
        let cs = cs_min * k as f64;
        let d = [(ext[0] / cs).ceil() as usize + 1, (ext[1] / cs).ceil() as usize + 1, (ext[2] / cs).ceil() as usize + 1];
        if d[0] * d[1] * d[2] <= vp.max_cells && (d[0] * d[1] * d[2] * 4) as u64 <= gpu.max_storage_range {
            break d;
        }
        k *= 2;
    };
    let cs = cs_min * k as f64;
    let n = dims[0] * dims[1] * dims[2];
    let pipe = gpu.pipeline(SPV_FREE, 6, 64)?;
    let bufs: Vec<_> = (0..4).map(|_| gpu.buffer(n as u64 * 4, false)).collect::<Result<_>>()?;
    for b in &bufs {
        gpu.fill_zero(b)?;
    }
    // batches of depth maps (same policy as the TSDF integration)
    let budget = (gpu.device_local_bytes / 4).clamp(64 << 20, 1 << 30).min(gpu.max_storage_range);
    let mut batches: Vec<Vec<usize>> = vec![vec![]];
    let mut bytes = 0u64;
    for (i, m) in maps.iter().enumerate() {
        let b = (m.w * m.h * 8) as u64;
        let cur = batches.last_mut().unwrap();
        if !cur.is_empty() && (bytes + b > budget || cur.len() >= 16) {
            batches.push(vec![]);
            bytes = 0;
        }
        batches.last_mut().unwrap().push(i);
        bytes += b;
    }
    let max_bytes = batches.iter().map(|b| b.iter().map(|&i| (maps[i].w * maps[i].h * 8) as u64).sum::<u64>()).max().unwrap_or(16);
    let dbuf = gpu.buffer(max_bytes, false)?;
    let pbuf = gpu.buffer(16 * 80, true)?;
    let st = vp.ray_step.max(1);
    for batch in &batches {
        let mut vb = Vec::new();
        let (mut off, mut rays) = (0u32, 0u32);
        for &i in batch {
            let m = &maps[i];
            let px: &[u8] = unsafe { std::slice::from_raw_parts(m.data.as_ptr() as *const u8, m.data.len() * 8) };
            gpu.upload(&dbuf, off as u64 * 8, px)?;
            for r in 0..3 {
                for x in [m.icam[r][0] as f32, m.icam[r][1] as f32, m.icam[r][2] as f32, 0.0] {
                    vb.extend_from_slice(&x.to_le_bytes());
                }
            }
            for x in [(m.c[0] - origin[0]) as f32, (m.c[1] - origin[1]) as f32, (m.c[2] - origin[2]) as f32, m.focal as f32] {
                vb.extend_from_slice(&x.to_le_bytes());
            }
            for x in [m.w as u32, m.h as u32, off, rays] {
                vb.extend_from_slice(&x.to_le_bytes());
            }
            off += (m.w * m.h) as u32;
            rays += (m.w as u32).div_ceil(st) * (m.h as u32).div_ceil(st);
        }
        gpu.upload(&pbuf, 0, &vb)?;
        let chunk = 1u32 << 20;
        let mut start = 0u32;
        while start < rays {
            let end = (start + chunk).min(rays);
            let mut push = Vec::with_capacity(64);
            for x in [0f32, 0.0, 0.0, cs as f32] {
                push.extend_from_slice(&x.to_le_bytes());
            }
            for x in [dims[0] as u32, dims[1] as u32, dims[2] as u32, st] {
                push.extend_from_slice(&x.to_le_bytes());
            }
            for x in [(prm.trunc_vox * vs) as f32, prm.n_pixel_behind as f32, (vp.behind_cells as f64 * cs) as f32, 0.0] {
                push.extend_from_slice(&x.to_le_bytes());
            }
            for x in [end, batch.len() as u32, 0, start] {
                push.extend_from_slice(&x.to_le_bytes());
            }
            gpu.dispatch(&pipe, &[&pbuf, &dbuf, &bufs[0], &bufs[1], &bufs[2], &bufs[3]], &push, (end - start).div_ceil(64))?;
            start = end;
        }
    }
    let mut host: Vec<Vec<u32>> = Vec::new(); // free, dirs, hit, behind
    for b in &bufs {
        let mut v = vec![0u32; n];
        gpu.download(b, 0, unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) })?;
        host.push(v);
    }
    for b in bufs {
        gpu.free(b);
    }
    gpu.free(dbuf);
    gpu.free(pbuf);
    gpu.destroy_pipeline(pipe);
    let t_gpu = t0.elapsed().as_secs_f64();
    let (free, dirs, hit, behind) = (&host[0], &host[1], &host[2], &host[3]);
    let confirmed: Vec<bool> = (0..n)
        .into_par_iter()
        .map(|i| free[i] >= vp.min_free && dirs[i].count_ones() >= vp.min_dirs && free[i] as f32 > vp.floater_ratio * hit[i] as f32)
        .collect();
    let floater: Vec<bool> = (0..n).into_par_iter().map(|i| vp.remove_floaters && confirmed[i] && hit[i] > 0).collect();
    let mut val = vec![0f32; n];
    let mut fixed = vec![false; n];
    let (mut n_free, mut n_in, mut n_unknown) = (0usize, 0usize, 0usize);
    for i in 0..n {
        if confirmed[i] {
            fixed[i] = true;
            n_free += 1;
        } else if behind[i] >= vp.min_behind && behind[i] > free[i] && hit[i] == 0 {
            fixed[i] = true;
            val[i] = 1.0;
            n_in += 1;
        } else if free[i] == 0 && hit[i] == 0 && behind[i] == 0 {
            n_unknown += 1;
        }
    }
    let mut u = solve(dims, val, fixed, vp.iterations);
    // enclosed cavities: outside cells not connected to confirmed free space / the grid border -> inside
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let mut reach = vec![false; n];
    let mut stack: Vec<usize> = (0..n)
        .filter(|&i| {
            let (x, y, z) = (i % nx, (i / nx) % ny, i / (nx * ny));
            u[i] <= vp.threshold && (confirmed[i] || x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz)
        })
        .collect();
    for &i in &stack {
        reach[i] = true;
    }
    while let Some(i) = stack.pop() {
        let (x, y, z) = (i % nx, (i / nx) % ny, i / (nx * ny));
        let mut nb = |c: bool, j: usize| {
            if c && !reach[j] && u[j] <= vp.threshold {
                reach[j] = true;
                stack.push(j);
            }
        };
        nb(x > 0, i.wrapping_sub(1));
        nb(x + 1 < nx, i + 1);
        nb(y > 0, i.wrapping_sub(nx));
        nb(y + 1 < ny, i + nx);
        nb(z > 0, i.wrapping_sub(nx * ny));
        nb(z + 1 < nz, i + nx * ny);
    }
    let mut n_cav = 0;
    for i in 0..n {
        if u[i] <= vp.threshold && !reach[i] {
            u[i] = 1.0;
            n_cav += 1;
        }
    }
    log::info(&format!("Visibility: {n_cav} enclosed cavity cells filled"));
    let n_floater = floater.iter().filter(|&&f| f).count();
    log::info(&format!(
        "Visibility: {}x{}x{} cells ({:.3} m, {} blocks/axis), free {} / inside {} / unknown {}, floater cells {}, GPU voting {:.2} s, total {:.2} s",
        dims[0], dims[1], dims[2], cs, k, n_free, n_in, n_unknown, n_floater, t_gpu, t0.elapsed().as_secs_f64()
    ));
    let hit = host.swap_remove(2);
    Ok(Coarse { k, cs, dims, u, floater, threshold: vp.threshold, hit })
}

/// Blocks to add so that the closure surface (u = threshold) is covered.
pub fn closure_blocks(c: &Coarse, blocks: &[[i32; 3]]) -> Vec<[i32; 3]> {
    let have: FxMap<[i32; 3], ()> = blocks.iter().map(|b| (*b, ())).collect();
    let (nx, ny, nz) = (c.dims[0], c.dims[1], c.dims[2]);
    let inside = |x: i64, y: i64, z: i64| c.u_at([x, y, z]) > c.threshold;
    let cells: Vec<[i64; 3]> = (0..nx * ny * nz)
        .into_par_iter()
        .filter_map(|i| {
            let (x, y, z) = ((i % nx) as i64, ((i / nx) % ny) as i64, (i / (nx * ny)) as i64);
            let s = inside(x, y, z);
            let b = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)].iter().any(|d| inside(x + d.0, y + d.1, z + d.2) != s);
            b.then_some([x, y, z])
        })
        .collect();
    let mut out = Vec::new();
    for cc in cells {
        for dz in 0..c.k {
            for dy in 0..c.k {
                for dx in 0..c.k {
                    let b = [cc[0] as i32 * c.k + dx, cc[1] as i32 * c.k + dy, cc[2] as i32 * c.k + dz];
                    if !have.contains_key(&b) {
                        out.push(b);
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Per-voxel floater removal: occupied voxels that other views see through.
pub fn remove_floaters(vol: &mut Volume, vp: &VisParams) -> usize {
    if !vp.remove_floaters {
        return 0;
    }
    let fre = std::mem::take(&mut vol.fre);
    let removed = std::sync::atomic::AtomicUsize::new(0);
    vol.vox.par_chunks_mut(512).zip(vol.cnt.par_chunks(512)).enumerate().for_each(|(bi, (vx, cn))| {
        for l in 0..512usize {
            let v = &mut vx[l];
            let f = fre[bi * 512 + l];
            if v[1] > 0.0 && v[0] < 0.0 && f >= vp.floater_min_views && f as f32 > vp.floater_ratio * cn[l] as f32 {
                *v = [1.0, v[1]];
                removed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    });
    removed.into_inner()
}

/// Closure surface at coarse resolution: Surface Nets on the u field (u = threshold), only in cells without
/// measured surface (the fine mesh covers those) and within `closure_range` cells of measured surface.
pub fn closure_mesh(c: &Coarse, origin: [f64; 3], vp: &VisParams) -> Mesh {
    let [nx, ny, nz] = c.dims;
    let n = nx * ny * nz;
    let id = |x: i64, y: i64, z: i64| -> Option<usize> {
        (x >= 0 && y >= 0 && z >= 0 && (x as usize) < nx && (y as usize) < ny && (z as usize) < nz).then(|| x as usize + nx * (y as usize + ny * z as usize))
    };
    let f = |x: i64, y: i64, z: i64| -> f32 { c.threshold - id(x, y, z).map(|i| c.u[i]).unwrap_or(0.0) };
    let surf = |i: usize| c.hit[i] >= vp.closure_min_hits;
    // distance (cells) to measured surface, limited BFS
    let mut dist = vec![u16::MAX; n];
    let mut q = std::collections::VecDeque::new();
    for i in 0..n {
        if surf(i) {
            dist[i] = 0;
            q.push_back(i);
        }
    }
    while let Some(i) = q.pop_front() {
        if dist[i] as f32 >= vp.closure_range {
            continue;
        }
        let (x, y, z) = ((i % nx) as i64, ((i / nx) % ny) as i64, (i / (nx * ny)) as i64);
        for d in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
            if let Some(j) = id(x + d.0, y + d.1, z + d.2) {
                if dist[j] == u16::MAX {
                    dist[j] = dist[i] + 1;
                    q.push_back(j);
                }
            }
        }
    }
    let keep = |i: Option<usize>| i.map(|i| !surf(i) && (dist[i] as f32) <= vp.closure_range).unwrap_or(false);
    const CORNERS: [[i64; 3]; 8] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    const EDGES: [(usize, usize); 12] = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];
    // dual cells (min node) in [-1, n-1]
    let (dx, dy, dz) = (nx + 1, ny + 1, nz + 1);
    let cells: Vec<(usize, [f64; 3])> = (0..dx * dy * dz)
        .into_par_iter()
        .filter_map(|ci| {
            let (x, y, z) = ((ci % dx) as i64 - 1, ((ci / dx) % dy) as i64 - 1, (ci / (dx * dy)) as i64 - 1);
            let t: Vec<f32> = CORNERS.iter().map(|o| f(x + o[0], y + o[1], z + o[2])).collect();
            let neg = t.iter().filter(|&&v| v < 0.0).count();
            if neg == 0 || neg == 8 {
                return None;
            }
            let (mut acc, mut m) = ([0f64; 3], 0.0);
            for &(a, b) in &EDGES {
                if (t[a] < 0.0) != (t[b] < 0.0) {
                    let s = (t[a] / (t[a] - t[b])) as f64;
                    for k in 0..3 {
                        acc[k] += CORNERS[a][k] as f64 + s * (CORNERS[b][k] - CORNERS[a][k]) as f64;
                    }
                    m += 1.0;
                }
            }
            let p = [0, 1, 2].map(|k| origin[k] + ([x, y, z][k] as f64 + 0.5 + acc[k] / m) * c.cs);
            Some((ci, p))
        })
        .collect();
    let index_of = |x: i64, y: i64, z: i64| -> Option<u32> {
        if x < -1 || y < -1 || z < -1 || x >= nx as i64 || y >= ny as i64 || z >= nz as i64 {
            return None;
        }
        let ci = (x + 1) as usize + dx * ((y + 1) as usize + dy * (z + 1) as usize);
        cells.binary_search_by_key(&ci, |e| e.0).ok().map(|p| p as u32)
    };
    let pts: Vec<[f64; 3]> = cells.iter().map(|e| e.1).collect();
    let tris: Vec<[u32; 3]> = (0..n)
        .into_par_iter()
        .flat_map_iter(|i| {
            let (x, y, z) = ((i % nx) as i64, ((i / nx) % ny) as i64, (i / (nx * ny)) as i64);
            let mut out = Vec::new();
            let v0 = f(x, y, z);
            for axis in 0..3 {
                let mut e = [0i64; 3];
                e[axis] = 1;
                let (x1, y1, z1) = (x + e[0], y + e[1], z + e[2]);
                if (v0 < 0.0) == (f(x1, y1, z1) < 0.0) || !(keep(Some(i)) && keep(id(x1, y1, z1)) || keep(Some(i)) && id(x1, y1, z1).is_none()) {
                    continue;
                }
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let cell = |du: i64, dv: i64| {
                    let mut g = [x, y, z];
                    g[u] -= du;
                    g[v] -= dv;
                    index_of(g[0], g[1], g[2])
                };
                let (Some(c00), Some(c10), Some(c11), Some(c01)) = (cell(1, 1), cell(0, 1), cell(0, 0), cell(1, 0)) else { continue };
                let q = if v0 < 0.0 { [c00, c10, c11, c01] } else { [c00, c01, c11, c10] };
                out.push([q[0], q[1], q[2]]);
                out.push([q[0], q[2], q[3]]);
            }
            out
        })
        .collect();
    Mesh { pts, tris }
}
