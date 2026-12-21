// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Depth-map fusion (sparse TSDF on the GPU) and surface extraction (sparse Surface Nets).

use crate::depth::DepthMap;
use crate::gpu::Gpu;
use crate::log;
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

const SPV_TSDF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tsdf_integrate.spv"));

#[derive(Default)]
pub struct FxHasher(u64);
impl Hasher for FxHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0.rotate_left(5) ^ x as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}
pub type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Oriented box: point inside if |R^T (x - t)| <= s on every axis.
#[derive(Clone, Copy, Debug)]
pub struct Obb {
    pub t: [f64; 3],
    pub r: [[f64; 3]; 3],
    pub s: [f64; 3],
}

impl Obb {
    pub fn contains(&self, x: [f64; 3]) -> bool {
        let d = [x[0] - self.t[0], x[1] - self.t[1], x[2] - self.t[2]];
        (0..3).all(|a| (self.r[0][a] * d[0] + self.r[1][a] * d[1] + self.r[2][a] * d[2]).abs() <= self.s[a])
    }
    pub fn aabb(&self) -> ([f64; 3], [f64; 3]) {
        let mut lo = [f64::MAX; 3];
        let mut hi = [f64::MIN; 3];
        for i in 0..8 {
            let sg = [if i & 1 == 0 { -1.0 } else { 1.0 }, if i & 2 == 0 { -1.0 } else { 1.0 }, if i & 4 == 0 { -1.0 } else { 1.0 }];
            for k in 0..3 {
                let v = self.t[k] + (0..3).map(|a| self.r[k][a] * sg[a] * self.s[a]).sum::<f64>();
                lo[k] = lo[k].min(v);
                hi[k] = hi[k].max(v);
            }
        }
        (lo, hi)
    }
}

pub struct Params {
    pub step: usize,
    pub voxel_factor: f64,
    pub n_pixel_behind: f64,
    /// minimum truncation in voxels
    pub trunc_vox: f64,
    pub min_vis: u32,
    pub max_points: usize,
    pub free_weight: f32,
    pub z_depth: bool,
}

#[inline]
fn key(b: [i32; 3]) -> u64 {
    (((b[0] + (1 << 20)) as u64) << 42) | (((b[1] + (1 << 20)) as u64) << 21) | ((b[2] + (1 << 20)) as u64)
}
#[inline]
fn unkey(k: u64) -> [i32; 3] {
    [((k >> 42) & 0x1fffff) as i32 - (1 << 20), ((k >> 21) & 0x1fffff) as i32 - (1 << 20), (k & 0x1fffff) as i32 - (1 << 20)]
}

/// Median pixel footprint (world units) of the valid depth samples inside the box.
pub fn median_footprint(maps: &[DepthMap], bbox: &Obb) -> f64 {
    let mut fp: Vec<f64> = maps
        .par_iter()
        .flat_map_iter(|m| {
            let mut v = Vec::new();
            let st = 8;
            for y in (0..m.h).step_by(st) {
                for x in (0..m.w).step_by(st) {
                    let d = m.data[y * m.w + x][0] as f64;
                    if d <= 0.0 {
                        continue;
                    }
                    let r = m.ray(x as f64, y as f64);
                    let p = [m.c[0] + r[0] * d, m.c[1] + r[1] * d, m.c[2] + r[2] * d];
                    if bbox.contains(p) {
                        v.push(d / m.focal);
                    }
                }
            }
            v
        })
        .collect();
    if fp.is_empty() {
        return 0.0;
    }
    let mid = fp.len() / 2;
    fp.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
    fp[mid]
}

fn mu_of(d: f64, focal: f64, vs: f64, prm: &Params) -> f64 {
    (prm.trunc_vox * vs).max(prm.n_pixel_behind * d / focal)
}

/// Allocate all 8^3 voxel blocks touched by the truncation band around the depth samples.
pub fn allocate_blocks(maps: &[DepthMap], bbox: &Obb, origin: [f64; 3], vs: f64, prm: &Params) -> Vec<[i32; 3]> {
    let bs = vs * 8.0;
    let mut keys: Vec<u64> = maps
        .par_iter()
        .flat_map_iter(|m| {
            let mut v = Vec::new();
            for y in (0..m.h).step_by(prm.step) {
                for x in (0..m.w).step_by(prm.step) {
                    let d = m.data[y * m.w + x][0] as f64;
                    if d <= 0.0 {
                        continue;
                    }
                    let r = m.ray(x as f64, y as f64);
                    let p = [m.c[0] + r[0] * d, m.c[1] + r[1] * d, m.c[2] + r[2] * d];
                    if !bbox.contains(p) {
                        continue;
                    }
                    let mu = mu_of(d, m.focal, vs, prm);
                    let lo: Vec<i32> = (0..3).map(|k| ((p[k] - mu - origin[k]) / bs).floor() as i32).collect();
                    let hi: Vec<i32> = (0..3).map(|k| ((p[k] + mu - origin[k]) / bs).floor() as i32).collect();
                    for bz in lo[2]..=hi[2] {
                        for by in lo[1]..=hi[1] {
                            for bx in lo[0]..=hi[0] {
                                v.push(key([bx, by, bz]));
                            }
                        }
                    }
                }
            }
            v.sort_unstable();
            v.dedup();
            v
        })
        .collect();
    keys.par_sort_unstable();
    keys.dedup();
    keys.into_iter().map(unkey).collect()
}

/// count marker of voxels whose value comes from the closure (not observed)
pub const FILLED: u32 = u32::MAX - 1;

pub struct Volume {
    pub origin: [f64; 3],
    pub vs: f64,
    pub blocks: Vec<[i32; 3]>,
    pub map: FxMap<u64, u32>,
    /// per voxel: (tsdf, weight)
    pub vox: Vec<[f32; 2]>,
    pub cnt: Vec<u32>,
    /// per voxel: views that see through it (measured surface well behind it)
    pub fre: Vec<u32>,
}

/// Integrate all depth maps into the allocated blocks on the GPU.
pub fn integrate(gpu: &Gpu, maps: &[DepthMap], origin: [f64; 3], vs: f64, blocks: Vec<[i32; 3]>, prm: &Params) -> Result<Volume> {
    let nvox = blocks.len() * 512;
    if nvox as u64 * 8 > gpu.max_storage_range {
        bail!("voxel volume ({nvox} voxels) exceeds the GPU storage buffer limit");
    }
    let t0 = std::time::Instant::now();
    let pipe = gpu.pipeline(SPV_TSDF, 6, 48)?;
    let bbytes: Vec<u8> = blocks.iter().flat_map(|b| [b[0], b[1], b[2], 0].into_iter().flat_map(|x| x.to_le_bytes())).collect();
    let bbuf = gpu.buffer(bbytes.len() as u64, false)?;
    gpu.upload(&bbuf, 0, &bbytes)?;
    let vbuf = gpu.buffer(nvox as u64 * 8, false)?;
    let cbuf = gpu.buffer(nvox as u64 * 4, false)?;
    let fbuf = gpu.buffer(nvox as u64 * 4, false)?;
    gpu.fill_zero(&fbuf)?;
    gpu.fill_zero(&vbuf)?;
    gpu.fill_zero(&cbuf)?;
    // depth batches: bounded by memory, storage range and per-dispatch work (TDR safety)
    let budget = (gpu.device_local_bytes / 4).clamp(64 << 20, 1 << 30).min(gpu.max_storage_range);
    let mut batches: Vec<Vec<usize>> = vec![];
    let mut cur = vec![];
    let mut cur_bytes = 0u64;
    for (i, m) in maps.iter().enumerate() {
        let b = (m.w * m.h * 8) as u64;
        if !cur.is_empty() && (cur_bytes + b > budget || cur.len() >= 16) {
            batches.push(std::mem::take(&mut cur));
            cur_bytes = 0;
        }
        cur.push(i);
        cur_bytes += b;
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    let max_batch_bytes = batches.iter().map(|b| b.iter().map(|&i| (maps[i].w * maps[i].h * 8) as u64).sum::<u64>()).max().unwrap_or(16);
    let dbuf = gpu.buffer(max_batch_bytes, false)?;
    let pbuf = gpu.buffer(16 * 80, true)?;
    let mu_min = (prm.trunc_vox * vs) as f32;
    let chunk = 1usize << 22; // voxels per dispatch
    let mut upload_s = 0.0;
    for batch in &batches {
        let tu = std::time::Instant::now();
        let mut off = 0u32;
        let mut vbytes = Vec::new();
        for &i in batch {
            let m = &maps[i];
            let px: &[u8] = unsafe { std::slice::from_raw_parts(m.data.as_ptr() as *const u8, m.data.len() * 8) };
            gpu.upload(&dbuf, off as u64 * 8, px)?;
            let mut rows = [[0f32; 4]; 3];
            for r in 0..3 {
                let p = &m.p[r];
                let t = p[3] + p[0] * origin[0] + p[1] * origin[1] + p[2] * origin[2];
                rows[r] = [p[0] as f32, p[1] as f32, p[2] as f32, t as f32];
            }
            for r in rows {
                for x in r {
                    vbytes.extend_from_slice(&x.to_le_bytes());
                }
            }
            for x in [(m.c[0] - origin[0]) as f32, (m.c[1] - origin[1]) as f32, (m.c[2] - origin[2]) as f32, m.focal as f32] {
                vbytes.extend_from_slice(&x.to_le_bytes());
            }
            for x in [m.w as u32, m.h as u32, off, 0] {
                vbytes.extend_from_slice(&x.to_le_bytes());
            }
            off += (m.w * m.h) as u32;
        }
        gpu.upload(&pbuf, 0, &vbytes)?;
        upload_s += tu.elapsed().as_secs_f64();
        let mut start = 0usize;
        while start < nvox {
            let end = (start + chunk).min(nvox);
            let mut push = Vec::with_capacity(48);
            for x in [0f32, 0.0, 0.0, vs as f32, mu_min, prm.n_pixel_behind as f32, prm.free_weight, 0.0] {
                push.extend_from_slice(&x.to_le_bytes());
            }
            for x in [end as u32, batch.len() as u32, prm.z_depth as u32, start as u32] {
                push.extend_from_slice(&x.to_le_bytes());
            }
            gpu.dispatch(&pipe, &[&pbuf, &bbuf, &dbuf, &vbuf, &cbuf, &fbuf], &push, ((end - start) as u32).div_ceil(64))?;
            start = end;
        }
    }
    let mut vox = vec![[0f32; 2]; nvox];
    let mut cnt = vec![0u32; nvox];
    gpu.download(&vbuf, 0, unsafe { std::slice::from_raw_parts_mut(vox.as_mut_ptr() as *mut u8, nvox * 8) })?;
    gpu.download(&cbuf, 0, unsafe { std::slice::from_raw_parts_mut(cnt.as_mut_ptr() as *mut u8, nvox * 4) })?;
    let mut fre = vec![0u32; nvox];
    gpu.download(&fbuf, 0, unsafe { std::slice::from_raw_parts_mut(fre.as_mut_ptr() as *mut u8, nvox * 4) })?;
    for b in [bbuf, vbuf, cbuf, fbuf, dbuf, pbuf] {
        gpu.free(b);
    }
    gpu.destroy_pipeline(pipe);
    log::info(&format!(
        "TSDF integration on GPU: {} views in {} batches, {} voxels, {:.2} s (uploads {:.2} s)",
        maps.len(),
        batches.len(),
        nvox,
        t0.elapsed().as_secs_f64(),
        upload_s
    ));
    let map: FxMap<u64, u32> = blocks.iter().enumerate().map(|(i, b)| (key(*b), i as u32)).collect();
    Ok(Volume { origin, vs, blocks, map, vox, cnt, fre })
}

impl Volume {
    #[inline]
    pub fn index(&self, g: [i32; 3]) -> Option<usize> {
        let b = [g[0].div_euclid(8), g[1].div_euclid(8), g[2].div_euclid(8)];
        let bi = *self.map.get(&key(b))? as usize;
        let l = [g[0].rem_euclid(8), g[1].rem_euclid(8), g[2].rem_euclid(8)];
        Some(bi * 512 + (l[0] + l[1] * 8 + l[2] * 64) as usize)
    }
    #[inline]
    fn at(&self, bi: usize, b: [i32; 3], l: [i32; 3]) -> Option<usize> {
        if (0..8).contains(&l[0]) && (0..8).contains(&l[1]) && (0..8).contains(&l[2]) {
            Some(bi * 512 + (l[0] + l[1] * 8 + l[2] * 64) as usize)
        } else {
            self.index([b[0] * 8 + l[0], b[1] * 8 + l[1], b[2] * 8 + l[2]])
        }
    }
}

pub struct Mesh {
    pub pts: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
}

/// Sparse Surface Nets: one vertex per sign-changing cell, one quad per sign-changing voxel edge.
/// Watertight mode: add one layer of neighbour blocks around the observed blocks.
pub fn dilate(blocks: &[[i32; 3]]) -> (Vec<[i32; 3]>, usize) {
    let mut keys: Vec<u64> = blocks.par_iter().flat_map_iter(|b| {
        let mut v = Vec::with_capacity(27);
        for dz in -1..=1 { for dy in -1..=1 { for dx in -1..=1 { v.push(key([b[0] + dx, b[1] + dy, b[2] + dz])); } } }
        v
    }).collect();
    keys.par_sort_unstable();
    keys.dedup();
    let orig: std::collections::HashSet<u64, BuildHasherDefault<FxHasher>> = blocks.iter().map(|b| key(*b)).collect();
    // original blocks first, then the shell
    let mut out: Vec<[i32; 3]> = blocks.to_vec();
    out.extend(keys.into_iter().filter(|k| !orig.contains(k)).map(unkey));
    (out, blocks.len())
}

/// Watertight closure: unobserved voxels of observed blocks are inside, the shell blocks outside.
pub fn close(vol: &mut Volume, n_orig: usize, min_vis: u32) {
    let split = n_orig * 512;
    let (inner, shell) = vol.vox.split_at_mut(split);
    let (ci, cs) = vol.cnt.split_at_mut(split);
    inner.par_iter_mut().zip(ci.par_iter_mut()).for_each(|(v, c)| {
        if v[1] <= 1e-6 {
            *v = [-1.0, 1.0];
            *c = (*c).max(min_vis);
        }
    });
    shell.par_iter_mut().zip(cs.par_iter_mut()).for_each(|(v, c)| {
        *v = [1.0, 1.0];
        *c = min_vis;
    });
}

pub fn extract(vol: &Volume, min_vis: u32, watertight: bool, missing: Option<&(dyn Fn([i32; 3]) -> f32 + Sync)>) -> Mesh {
    let wmin = 1e-6f32;
    const CORNERS: [[i32; 3]; 8] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    const EDGES: [(usize, usize); 12] = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];
    // pass 1: vertices per block (sorted by local cell index)
    let per_block: Vec<(Vec<u16>, Vec<[f64; 3]>)> = (0..vol.blocks.len())
        .into_par_iter()
        .map(|bi| {
            let b = vol.blocks[bi];
            let mut ids = Vec::new();
            let mut pos = Vec::new();
            'cell: for lc in 0..512i32 {
                let l = [lc & 7, (lc >> 3) & 7, lc >> 6];
                let mut t = [0f32; 8];
                let mut maxc = 0u32;
                for (k, c) in CORNERS.iter().enumerate() {
                    let Some(i) = vol.at(bi, b, [l[0] + c[0], l[1] + c[1], l[2] + c[2]]) else {
                        if let Some(f) = missing {
                            t[k] = f([b[0] * 8 + l[0] + c[0], b[1] * 8 + l[1] + c[1], b[2] * 8 + l[2] + c[2]]);
                            maxc = maxc.max(min_vis);
                            continue;
                        }
                        if watertight {
                            t[k] = 1.0;
                            maxc = maxc.max(min_vis);
                            continue;
                        }
                        continue 'cell;
                    };
                    let v = vol.vox[i];
                    if v[1] <= wmin {
                        continue 'cell;
                    }
                    t[k] = v[0];
                    maxc = maxc.max(vol.cnt[i]);
                }
                let neg = t.iter().filter(|&&x| x < 0.0).count();
                if neg == 0 || neg == 8 || maxc < min_vis {
                    continue;
                }
                let mut acc = [0f64; 3];
                let mut n = 0.0;
                for &(a, bb) in &EDGES {
                    if (t[a] < 0.0) != (t[bb] < 0.0) {
                        let s = (t[a] / (t[a] - t[bb])) as f64;
                        for k in 0..3 {
                            acc[k] += CORNERS[a][k] as f64 + s * (CORNERS[bb][k] - CORNERS[a][k]) as f64;
                        }
                        n += 1.0;
                    }
                }
                ids.push(lc as u16);
                let g = [b[0] * 8 + l[0], b[1] * 8 + l[1], b[2] * 8 + l[2]];
                pos.push([
                    vol.origin[0] + (g[0] as f64 + 0.5 + acc[0] / n) * vol.vs,
                    vol.origin[1] + (g[1] as f64 + 0.5 + acc[1] / n) * vol.vs,
                    vol.origin[2] + (g[2] as f64 + 0.5 + acc[2] / n) * vol.vs,
                ]);
            }
            (ids, pos)
        })
        .collect();
    let mut offsets = Vec::with_capacity(per_block.len() + 1);
    let mut total = 0u32;
    for (ids, _) in &per_block {
        offsets.push(total);
        total += ids.len() as u32;
    }
    let vert_of = |g: [i32; 3]| -> Option<u32> {
        let bk = [g[0].div_euclid(8), g[1].div_euclid(8), g[2].div_euclid(8)];
        let bi = *vol.map.get(&key(bk))? as usize;
        let lc = (g[0].rem_euclid(8) + g[1].rem_euclid(8) * 8 + g[2].rem_euclid(8) * 64) as u16;
        let ids = &per_block[bi].0;
        ids.binary_search(&lc).ok().map(|p| offsets[bi] + p as u32)
    };
    let pts: Vec<[f64; 3]> = per_block.iter().flat_map(|(_, p)| p.iter().copied()).collect();
    // pass 2: quads
    let tris: Vec<[u32; 3]> = (0..vol.blocks.len())
        .into_par_iter()
        .flat_map_iter(|bi| {
            let b = vol.blocks[bi];
            let mut out = Vec::new();
            for lc in 0..512i32 {
                let l = [lc & 7, (lc >> 3) & 7, lc >> 6];
                let i0 = bi * 512 + lc as usize;
                let v0 = vol.vox[i0];
                if v0[1] <= wmin {
                    continue;
                }
                let g = [b[0] * 8 + l[0], b[1] * 8 + l[1], b[2] * 8 + l[2]];
                for axis in 0..3 {
                    let mut e = [0i32; 3];
                    e[axis] = 1;
                    let Some(i1) = vol.at(bi, b, [l[0] + e[0], l[1] + e[1], l[2] + e[2]]) else { continue };
                    let v1 = vol.vox[i1];
                    if v1[1] <= wmin || (v0[0] < 0.0) == (v1[0] < 0.0) || (!watertight && (v0[0] - v1[0]).abs() > 1.0) {
                        continue;
                    }
                    if !watertight && vol.cnt[i0].min(vol.cnt[i1]) == 0 {
                        continue;
                    }
                    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                    let mut cell = |du: i32, dv: i32| {
                        let mut c = g;
                        c[u] -= du;
                        c[v] -= dv;
                        vert_of(c)
                    };
                    let (Some(c00), Some(c10), Some(c11), Some(c01)) = (cell(1, 1), cell(0, 1), cell(0, 0), cell(1, 0)) else { continue };
                    let q = if v0[0] < 0.0 { [c00, c10, c11, c01] } else { [c00, c01, c11, c10] };
                    let d = |a: u32, b: u32| {
                        let (p, r) = (pts[a as usize], pts[b as usize]);
                        (p[0] - r[0]).powi(2) + (p[1] - r[1]).powi(2) + (p[2] - r[2]).powi(2)
                    };
                    if d(q[0], q[2]) <= d(q[1], q[3]) {
                        out.push([q[0], q[1], q[2]]);
                        out.push([q[0], q[2], q[3]]);
                    } else {
                        out.push([q[0], q[1], q[3]]);
                        out.push([q[1], q[2], q[3]]);
                    }
                }
            }
            out
        })
        .collect();
    Mesh { pts, tris }
}

fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        p[x as usize] = p[p[x as usize] as usize];
        x = p[x as usize];
    }
    x
}

/// Remove small connected components and unreferenced vertices.
pub fn clean(mesh: Mesh, min_tris_ratio: f64, min_tris_abs: usize) -> (Mesh, usize) {
    let n = mesh.pts.len();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    for t in &mesh.tris {
        let a = find(&mut parent, t[0]);
        for &x in &t[1..] {
            let b = find(&mut parent, x);
            if a != b {
                parent[b as usize] = a;
            }
        }
    }
    let roots: Vec<u32> = (0..n as u32).map(|i| find(&mut parent, i)).collect();
    let mut comp_tris: FxMap<u32, usize> = FxMap::default();
    for t in &mesh.tris {
        *comp_tris.entry(roots[t[0] as usize]).or_default() += 1;
    }
    let thr = ((mesh.tris.len() as f64 * min_tris_ratio) as usize).max(min_tris_abs);
    let removed = comp_tris.values().filter(|&&c| c < thr).count();
    let keep_tri: Vec<bool> = mesh.tris.iter().map(|t| comp_tris[&roots[t[0] as usize]] >= thr).collect();
    let mut remap = vec![u32::MAX; n];
    let mut pts = Vec::new();
    let mut tris = Vec::new();
    for (t, k) in mesh.tris.iter().zip(keep_tri) {
        if !k || t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            continue;
        }
        let mut nt = [0u32; 3];
        for j in 0..3 {
            let v = t[j] as usize;
            if remap[v] == u32::MAX {
                remap[v] = pts.len() as u32;
                pts.push(mesh.pts[v]);
            }
            nt[j] = remap[v];
        }
        tris.push(nt);
    }
    (Mesh { pts, tris }, removed)
}

/// For every vertex: depth maps whose measured depth agrees with the vertex (visibility).
pub fn visibility(mesh: &Mesh, maps: &[DepthMap], vs: f64, prm: &Params) -> Vec<Vec<u32>> {
    mesh.pts
        .par_iter()
        .map(|&x| {
            let mut vis = Vec::new();
            for (mi, m) in maps.iter().enumerate() {
                let Some((u, v, z)) = m.project(x) else { continue };
                let Some(s) = m.sample(u, v) else { continue };
                let d = s[0] as f64;
                let dist = if prm.z_depth { z } else { ((x[0] - m.c[0]).powi(2) + (x[1] - m.c[1]).powi(2) + (x[2] - m.c[2]).powi(2)).sqrt() };
                if (d - dist).abs() <= mu_of(d, m.focal, vs, prm) {
                    vis.push(mi as u32);
                }
            }
            vis
        })
        .collect()
}

/// Fraction of (vertex, visible camera) pairs whose triangle normals face the camera.
pub fn facing_ratio(mesh: &Mesh, vis: &[Vec<u32>], maps: &[DepthMap]) -> f64 {
    let step = (mesh.tris.len() / 20000).max(1);
    let (mut good, mut all) = (0usize, 0usize);
    for t in mesh.tris.iter().step_by(step) {
        let p: Vec<[f64; 3]> = t.iter().map(|&i| mesh.pts[i as usize]).collect();
        let a = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let b = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        for &mi in &vis[t[0] as usize] {
            let c = maps[mi as usize].c;
            let d = [c[0] - p[0][0], c[1] - p[0][1], c[2] - p[0][2]];
            all += 1;
            if n[0] * d[0] + n[1] * d[1] + n[2] * d[2] > 0.0 {
                good += 1;
            }
        }
    }
    if all == 0 {
        1.0
    } else {
        good as f64 / all as f64
    }
}
