// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Additional GPU stages of the native depth-map pipeline:
//!
//! * SGM path aggregation and best-depth selection (`native_sgm_*.wgsl`)
//! * depth refinement at the refine raster (`native_depth_refine.wgsl`)
//! * local geometric-support outlier filter (`native_depth_filter.wgsl`)
//!
//! All kernels take their scalar parameters as push constants and operate on
//! device-local storage buffers.  Large buffers are pooled per worker so the
//! per-tile cost is a memcpy into mapped staging memory plus the dispatches.
//! Every submission is waited for through the shared fence polling routine
//! (no wall-clock timeout); the last recorded step is kept for diagnostics.

use super::{BufferResource, VulkanPlaneSweep};
use crate::depth_map_core::{DepthMapResult, PinholeCamera};
use anyhow::{bail, Context, Result};
use ash::vk;
use image::GrayImage;
use std::ffi::CString;
use std::collections::HashMap;

pub const SGM_AGGREGATE_WGSL: &str = include_str!("../shaders/native_sgm_aggregate.wgsl");
pub const SGM_SELECT_WGSL: &str = include_str!("../shaders/native_sgm_select.wgsl");
pub const REFINE_WGSL: &str = include_str!("../shaders/native_depth_refine.wgsl");
pub const FILTER_WGSL: &str = include_str!("../shaders/native_depth_filter.wgsl");

pub struct Kernel {
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    bindings: u32,
}

pub struct GpuKernels {
    pub sgm_aggregate: Kernel,
    pub sgm_select: Kernel,
    pub refine: Kernel,
    pub filter: Kernel,
    pub cost_volume: Kernel,
    pub refine_buffer: Kernel,
    pub cost_finalize: Kernel,
    pub sampler: vk::Sampler,
}

/// SPIR-V compiled from `shaders/<name>.wgsl` by build.rs.
macro_rules! spirv { ($name:literal) => { include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")) }; }
pub(crate) use spirv;

pub fn spirv_words(bytes: &[u8]) -> Vec<u32> { bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

pub fn compile_wgsl(source: &str, label: &str) -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| anyhow::anyhow!("{label}: invalid WGSL: {}", e.emit_to_string(source)))?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| anyhow::anyhow!("{label}: WGSL validation failed: {}", e.emit_to_string(source)))?;
    naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), Some(&naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() }))
        .with_context(|| format!("{label}: WGSL to SPIR-V conversion failed"))
}

fn create_kernel(device: &ash::Device, cache: vk::PipelineCache, spv: &[u8], label: &str, bindings: u32, push_bytes: u32) -> Result<Kernel> {
    create_kernel_typed(device, cache, spv, label, &vec![vk::DescriptorType::STORAGE_BUFFER; bindings as usize], push_bytes)
}

fn create_kernel_typed(device: &ash::Device, cache: vk::PipelineCache, spv: &[u8], label: &str, types: &[vk::DescriptorType], push_bytes: u32) -> Result<Kernel> {
    let bindings = types.len() as u32;
    let code = spirv_words(spv);
    let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }?;
    let binding_list = types.iter().enumerate().map(|(b, t)| vk::DescriptorSetLayoutBinding::default().binding(b as u32).descriptor_type(*t).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect::<Vec<_>>();
    let set_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding_list), None) }?;
    let range = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(push_bytes);
    let layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&set_layout)).push_constant_ranges(std::slice::from_ref(&range)), None) }?;
    let entry = CString::new("main")?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(&entry);
    let pipeline = unsafe { device.create_compute_pipelines(cache, std::slice::from_ref(&vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)), None) }
        .map_err(|(_, e)| anyhow::anyhow!("{label} pipeline: {e:?}"))?[0];
    Ok(Kernel { module, set_layout, layout, pipeline, bindings })
}

impl GpuKernels {
    pub fn new(device: &ash::Device, cache: vk::PipelineCache) -> Result<Self> {
        Ok(Self {
            sgm_aggregate: create_kernel(device, cache, spirv!("native_sgm_aggregate"), "SGM aggregation", 3, 40)?,
            sgm_select: create_kernel(device, cache, spirv!("native_sgm_select"), "SGM selection", 5, 48)?,
            refine: create_kernel_typed(device, cache, spirv!("native_depth_refine"), "depth refine", &[vec![vk::DescriptorType::SAMPLED_IMAGE; 9], vec![vk::DescriptorType::SAMPLER], vec![vk::DescriptorType::STORAGE_BUFFER; 7]].concat(), 64)?,
            filter: create_kernel(device, cache, spirv!("native_depth_filter"), "depth filter", 5, 32)?,
            cost_volume: create_kernel_typed(device, cache, spirv!("native_cost_volume"), "cost volume", &[vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorType::SAMPLER, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER], 64)?,
            refine_buffer: create_kernel(device, cache, spirv!("native_depth_refine_buffer"), "depth refine (buffers)", 9, 64)?,
            cost_finalize: create_kernel(device, cache, spirv!("native_cost_finalize"), "cost finalize", 2, 16)?,
            sampler: unsafe { device.create_sampler(&vk::SamplerCreateInfo::default().mag_filter(vk::Filter::LINEAR).min_filter(vk::Filter::LINEAR).mipmap_mode(vk::SamplerMipmapMode::NEAREST).address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE).address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE).address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE).max_lod(0.0), None) }?,
        })
    }

    pub fn destroy(&self, device: &ash::Device) {
        unsafe { device.destroy_sampler(self.sampler, None); }
        for k in [&self.sgm_aggregate, &self.sgm_select, &self.refine, &self.filter, &self.cost_volume, &self.cost_finalize, &self.refine_buffer] {
            unsafe {
                device.destroy_pipeline(k.pipeline, None);
                device.destroy_pipeline_layout(k.layout, None);
                device.destroy_descriptor_set_layout(k.set_layout, None);
                device.destroy_shader_module(k.module, None);
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SgmAggregatePc { width: u32, height: u32, planes: u32, direction: u32, guidance_channels: u32, p1: f32, p2: f32, guide_stride: u32, guide_x0: u32, guide_y0: u32 }

#[repr(C)]
#[derive(Clone, Copy)]
struct SgmSelectPc { width: u32, height: u32, planes: u32, flags: u32, direction_count: f32, max_cost: f32, fx: f32, fy: f32, cx: f32, cy: f32, min_margin: f32, pad0: f32 }

#[repr(C)]
#[derive(Clone, Copy)]
struct RefinePc {
    row_offset: u32, row_count: u32, width: u32, height: u32, sgm_width: u32, sgm_height: u32, target_count: u32, half_depths: u32,
    radius: u32, min_consistent: u32, subsampling: f32, gamma_c: f32, gamma_p: f32, ncc_threshold: f32, interp_tolerance: f32, pad0: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FilterPc { width: u32, height: u32, radius: u32, min_support: u32, relative_tolerance: f32, pad0: f32, pad1: f32, pad2: f32 }

fn pod_bytes<T: Copy>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(value as *const T as *const u8, std::mem::size_of::<T>()) }
}

/// Robustness options of the SGM selection.
#[derive(Debug, Clone, Copy)]
pub struct SgmSelectOptions {
    /// Reject minima on the first or last depth plane (the true minimum lies
    /// outside the sweep interval; these pixels are a typical outlier source).
    pub reject_range_boundary: bool,
    /// Reject minima whose margin to the second-best plane is below this
    /// aggregated-cost value (0 disables the test).
    pub min_margin: f32,
}

/// Parameters of the GPU refinement.
#[derive(Debug, Clone, Copy)]
pub struct RefineOptions {
    pub half_nb_depths: u32,
    pub subsampling: f32,
    pub wsh: u32,
    pub gamma_c: f32,
    pub gamma_p: f32,
    /// Minimum number of target views with NCC >= `ncc_threshold` at the
    /// final depth (clamped to the number of views that see the point);
    /// 0 disables the multi-view consistency test.
    pub min_consistent_views: u32,
    pub ncc_threshold: f32,
    /// Relative depth spread of the four SGM neighbours up to which the SGM
    /// depth is bilinearly interpolated instead of taken from the nearest.
    pub interp_tolerance: f32,
}

/// Parameters of the local geometric support filter.
#[derive(Debug, Clone, Copy)]
pub struct FilterOptions { pub radius: u32, pub min_support: u32, pub relative_tolerance: f32 }

static SGM_SELECT_OPTIONS: std::sync::OnceLock<SgmSelectOptions> = std::sync::OnceLock::new();

/// Process-wide SGM selection options (set once from the command line).
pub fn set_sgm_select_options(options: SgmSelectOptions) { let _ = SGM_SELECT_OPTIONS.set(options); }
pub fn sgm_select_options() -> SgmSelectOptions { SGM_SELECT_OPTIONS.get().copied().unwrap_or(SgmSelectOptions { reject_range_boundary: true, min_margin: 0.0 }) }

#[derive(Debug, Default, Clone, Copy)]
pub struct StageStats { pub valid: u32, pub rejected_a: u32, pub rejected_b: u32 }

const STORAGE_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw());
const STAGING_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw());

/// A pooled device buffer with its host staging companion.
struct Pair { device: BufferResource, staging: Option<BufferResource> }

impl VulkanPlaneSweep {
    pub(super) fn set_step(&self, step: impl Into<String>) {
        if let Ok(mut guard) = self.last_step.lock() { *guard = step.into(); }
    }

    /// Last Vulkan step recorded by this worker (for device-lost reports).
    pub fn last_step(&self) -> String { self.last_step.lock().map(|g| g.clone()).unwrap_or_default() }

    fn take_pooled(&self, name: &'static str, bytes: u64, with_staging: bool) -> Result<Pair> {
        let bytes = bytes.max(16);
        let mut pool = self.pooled.lock().expect("Vulkan buffer pool poisoned");
        if let Some((device, staging)) = pool.remove(name) {
            if device.size >= bytes && (!with_staging || staging.map_or(false, |s| s.size >= bytes)) {
                return Ok(Pair { device, staging: if with_staging { staging } else { if let Some(s) = staging { self.destroy_buffer(s); } None } });
            }
            self.destroy_buffer(device);
            if let Some(s) = staging { self.destroy_buffer(s); }
        }
        drop(pool);
        let device = self.buffer(bytes, STORAGE_USAGE, vk::MemoryPropertyFlags::DEVICE_LOCAL).with_context(|| format!("cannot allocate {} MiB device buffer '{name}'", bytes >> 20))?;
        let staging = if with_staging { Some(self.buffer(bytes, STAGING_USAGE, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT).with_context(|| format!("cannot allocate {} MiB staging buffer '{name}'", bytes >> 20))?) } else { None };
        Ok(Pair { device, staging })
    }

    fn give_pooled(&self, name: &'static str, pair: Pair) {
        let mut pool = self.pooled.lock().expect("Vulkan buffer pool poisoned");
        if let Some((d, s)) = pool.insert(name, (pair.device, pair.staging)) {
            self.destroy_buffer(d);
            if let Some(s) = s { self.destroy_buffer(s); }
        }
    }

    pub(super) fn destroy_pooled(&self) {
        let drained = self.pooled.lock().map(|mut p| p.drain().collect::<Vec<_>>()).unwrap_or_default();
        for (_, (d, s)) in drained { self.destroy_buffer(d); if let Some(s) = s { self.destroy_buffer(s); } }
    }

    fn write_staging_f32(&self, pair: &Pair, values: &[f32]) -> Result<()> { self.upload(pair.staging.as_ref().context("missing staging buffer")?, values) }
    fn write_staging_u32(&self, pair: &Pair, values: &[u32]) -> Result<()> { self.upload_bytes(pair.staging.as_ref().context("missing staging buffer")?, super::bytemuck_like_u32_bytes(values)) }

    /// Record, submit and wait for one command buffer on the worker queue.
    fn submit_wait(&self, label: &str, record: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        self.set_step(format!("{label}: record"));
        let command = {
            let _guard = self.command_pool_mutex.lock().expect("Vulkan command pool poisoned");
            unsafe { self.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.command_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }?[0]
        };
        unsafe { self.device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?; }
        record(command);
        unsafe { self.device.end_command_buffer(command)?; }
        let fence = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None)? };
        self.set_step(format!("{label}: submit"));
        let submit = { let _q = self.queue_submit_mutex.lock().expect("Vulkan queue poisoned"); unsafe { self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&command))], fence) } };
        let result = match submit {
            Ok(()) => { self.set_step(format!("{label}: wait")); self.wait_for_fence(fence) }
            Err(error) => Err(anyhow::anyhow!("queue submit failed: {error:?}")),
        };
        unsafe { self.device.destroy_fence(fence, None); }
        { let _guard = self.command_pool_mutex.lock().expect("Vulkan command pool poisoned"); unsafe { self.device.free_command_buffers(self.command_pool, &[command]); } }
        result.with_context(|| format!("Vulkan stage '{label}' failed on {}", self.device_name))?;
        self.set_step(format!("{label}: complete"));
        Ok(())
    }

    fn descriptor_set(&self, kernel: &Kernel, buffers: &[vk::Buffer]) -> Result<(vk::DescriptorPool, vk::DescriptorSet)> {
        if buffers.len() != kernel.bindings as usize { bail!("descriptor binding count mismatch"); }
        let size = vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(kernel.bindings);
        let pool = unsafe { self.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(std::slice::from_ref(&size)), None) }?;
        let set = unsafe { self.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(std::slice::from_ref(&kernel.set_layout))) }?[0];
        let infos = buffers.iter().map(|b| vk::DescriptorBufferInfo::default().buffer(*b).range(vk::WHOLE_SIZE)).collect::<Vec<_>>();
        let writes = (0..kernel.bindings).map(|b| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&infos[b as usize]))).collect::<Vec<_>>();
        unsafe { self.device.update_descriptor_sets(&writes, &[]); }
        Ok((pool, set))
    }

    fn cmd_upload(&self, command: vk::CommandBuffer, pair: &Pair, bytes: u64) {
        unsafe { self.device.cmd_copy_buffer(command, pair.staging.as_ref().unwrap().buffer, pair.device.buffer, &[vk::BufferCopy::default().size(bytes.max(4))]); }
    }
    fn cmd_download(&self, command: vk::CommandBuffer, pair: &Pair, bytes: u64) {
        unsafe { self.device.cmd_copy_buffer(command, pair.device.buffer, pair.staging.as_ref().unwrap().buffer, &[vk::BufferCopy::default().size(bytes.max(4))]); }
    }
    fn cmd_barrier(&self, command: vk::CommandBuffer, src_stage: vk::PipelineStageFlags, src: vk::AccessFlags, dst_stage: vk::PipelineStageFlags, dst: vk::AccessFlags) {
        let barrier = vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst);
        unsafe { self.device.cmd_pipeline_barrier(command, src_stage, dst_stage, vk::DependencyFlags::empty(), &[barrier], &[], &[]); }
    }
    fn cmd_dispatch_kernel(&self, command: vk::CommandBuffer, kernel: &Kernel, set: vk::DescriptorSet, push: &[u8], groups: u32) {
        let (gx, gy) = if groups <= 65535 { (groups.max(1), 1) } else { (65535, (groups + 65534) / 65535) };
        unsafe {
            self.device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
            self.device.cmd_bind_descriptor_sets(command, vk::PipelineBindPoint::COMPUTE, kernel.layout, 0, &[set], &[]);
            self.device.cmd_push_constants(command, kernel.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            self.device.cmd_dispatch(command, gx, gy, 1);
        }
    }

    fn read_stats(&self, pair: &Pair) -> Result<StageStats> {
        let raw = self.download_bytes(pair.staging.as_ref().unwrap(), 16)?;
        let v = |i: usize| u32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
        Ok(StageStats { valid: v(0), rejected_a: v(1), rejected_b: v(2) })
    }

    /// SGM aggregation + best-depth selection of one logical tile on the GPU.
    /// `cost` is the fused unary volume (pixel-major, `planes` per pixel,
    /// 0..255 with 255 = invalid), `guidance` the Lab (3 channels) or luma
    /// (1 channel) reference tile in 0..1.  Returns depth/similarity at tile
    /// resolution with the same conventions as the former CPU path.
    pub fn sgm_select_gpu(&self, cost: &[f32], guidance: &[f32], width: u32, height: u32, planes: usize, plane_values: &[f32], camera: &PinholeCamera, params: crate::sgm::SgmParams, axes: (bool, bool), options: SgmSelectOptions) -> Result<(DepthMapResult, StageStats)> {
        let count = (width * height) as usize;
        if planes == 0 || planes > 2048 { bail!("GPU SGM supports 1..2048 planes (got {planes})"); }
        if cost.len() != count * planes || plane_values.len() != planes { bail!("GPU SGM input dimensions differ"); }
        let guidance_channels = if guidance.len() == count * 3 { 3u32 } else if guidance.len() == count { 1 } else { 0 };
        let volume_bytes = (cost.len() * 4) as u64;
        self.set_step(format!("SGM tile {width}x{height}x{planes}: allocate"));
        let cost_buf = self.take_pooled("sgm_cost", volume_bytes, true)?;
        let agg_buf = self.take_pooled("sgm_aggregated", volume_bytes, false)?;
        let guide_buf = self.take_pooled("sgm_guidance", (guidance.len().max(1) * 4) as u64, true)?;
        let plane_buf = self.take_pooled("sgm_planes", (planes * 4) as u64, true)?;
        let depth_buf = self.take_pooled("sgm_depth", (count * 4) as u64, true)?;
        let sim_buf = self.take_pooled("sgm_sim", (count * 4) as u64, true)?;
        let stats_buf = self.take_pooled("sgm_stats", 16, true)?;
        let run = (|| -> Result<(DepthMapResult, StageStats)> {
            self.set_step(format!("SGM tile {width}x{height}x{planes}: upload"));
            self.write_staging_f32(&cost_buf, cost)?;
            if guidance_channels > 0 { self.write_staging_f32(&guide_buf, guidance)?; }
            self.write_staging_f32(&plane_buf, plane_values)?;
            let (pool_a, set_a) = self.descriptor_set(&self.kernels.sgm_aggregate, &[cost_buf.device.buffer, guide_buf.device.buffer, agg_buf.device.buffer])?;
            let (pool_s, set_s) = self.descriptor_set(&self.kernels.sgm_select, &[agg_buf.device.buffer, plane_buf.device.buffer, depth_buf.device.buffer, sim_buf.device.buffer, stats_buf.device.buffer])?;
            let mut directions = Vec::new();
            if axes.0 { directions.extend([0u32, 1]); }
            if axes.1 { directions.extend([2u32, 3]); }
            if directions.is_empty() { directions.extend([0u32, 1, 2, 3]); }
            let result = (|| -> Result<()> {
                // Upload + clear.  Each direction is its own submission: the
                // scan of one direction is short, but separate submissions
                // keep every GPU packet far below the WDDM watchdog.
                self.submit_wait("SGM upload", |c| {
                    self.cmd_upload(c, &cost_buf, volume_bytes);
                    if guidance_channels > 0 { self.cmd_upload(c, &guide_buf, (guidance.len() * 4) as u64); }
                    self.cmd_upload(c, &plane_buf, (planes * 4) as u64);
                    unsafe {
                        self.device.cmd_fill_buffer(c, agg_buf.device.buffer, 0, volume_bytes, 0);
                        self.device.cmd_fill_buffer(c, stats_buf.device.buffer, 0, 16, 0);
                    }
                    self.cmd_barrier(c, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                })?;
                for &direction in &directions {
                    let pc = SgmAggregatePc { width, height, planes: planes as u32, direction, guidance_channels, p1: params.p1, p2: params.p2, guide_stride: width, guide_x0: 0, guide_y0: 0 };
                    let lines = if direction < 2 { height } else { width };
                    self.submit_wait(&format!("SGM aggregate direction {direction}"), |c| {
                        self.cmd_dispatch_kernel(c, &self.kernels.sgm_aggregate, set_a, pod_bytes(&pc), lines);
                        self.cmd_barrier(c, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                    })?;
                }
                let flags = (options.reject_range_boundary as u32) | if options.min_margin > 0.0 { 2 } else { 0 };
                let max_cost = (params.max_similarity.clamp(0.0, 1.0) * 254.0).max(0.0);
                let pc = SgmSelectPc { width, height, planes: planes as u32, flags, direction_count: directions.len() as f32, max_cost, fx: camera.fx, fy: camera.fy, cx: camera.cx, cy: camera.cy, min_margin: options.min_margin, pad0: 0.0 };
                self.submit_wait("SGM select", |c| {
                    self.cmd_dispatch_kernel(c, &self.kernels.sgm_select, set_s, pod_bytes(&pc), ((count as u32) + 63) / 64);
                    self.cmd_barrier(c, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ);
                    self.cmd_download(c, &depth_buf, (count * 4) as u64);
                    self.cmd_download(c, &sim_buf, (count * 4) as u64);
                    self.cmd_download(c, &stats_buf, 16);
                })?;
                Ok(())
            })();
            unsafe { self.device.destroy_descriptor_pool(pool_a, None); self.device.destroy_descriptor_pool(pool_s, None); }
            result?;
            let depth = self.download(depth_buf.staging.as_ref().unwrap(), count)?;
            let similarity = self.download(sim_buf.staging.as_ref().unwrap(), count)?;
            let stats = self.read_stats(&stats_buf)?;
            Ok((DepthMapResult { width, height, depth, similarity, cost_volume: None, cost_planes: 0 }, stats))
        })();
        for (name, pair) in [("sgm_cost", cost_buf), ("sgm_aggregated", agg_buf), ("sgm_guidance", guide_buf), ("sgm_planes", plane_buf), ("sgm_depth", depth_buf), ("sgm_sim", sim_buf), ("sgm_stats", stats_buf)] { self.give_pooled(name, pair); }
        run
    }

    /// Refine an SGM depth map on the GPU at the resolution of `reference`
    /// (the refine raster).  `rough` is the SGM result (any resolution);
    /// cameras must be expressed for the images they are paired with.
    /// Images are textures (cached per worker by view id), and the
    /// optional outlier filter runs on the refined buffers before the single
    /// readback.  Returns (map, refine stats, filter stats).
    pub fn refine_map_gpu(&self, rough: &DepthMapResult, reference_id: u32, reference: &GrayImage, reference_camera: PinholeCamera, targets: &[(u32, &GrayImage, PinholeCamera)], options: RefineOptions, filter: Option<FilterOptions>) -> Result<(DepthMapResult, StageStats, Option<StageStats>)> {
        if targets.is_empty() { bail!("GPU refine needs at least one target camera"); }
        let targets = &targets[..targets.len().min(8)];
        let (width, height) = reference.dimensions();
        let count = (width * height) as usize;
        if rough.depth.len() != (rough.width * rough.height) as usize { bail!("GPU refine: rough map dimensions differ"); }
        let luma8 = |img: &GrayImage| img.as_raw().clone();
        let ref_tex = self.texture(reference_id, TEX_LUMA8, width, height, || luma8(reference))?;
        let mut target_tex = Vec::with_capacity(8);
        let mut target_info = Vec::with_capacity(targets.len() * 3);
        for (id, image, _) in targets {
            target_tex.push(self.texture(*id, TEX_LUMA8, image.width(), image.height(), || luma8(image))?);
            target_info.extend([0u32, image.width(), image.height()]);
        }
        let dummy = self.texture(u32::MAX, TEX_LUMA8, 1, 1, || vec![0u8])?;
        while target_tex.len() < 8 { target_tex.push(dummy); }
        let mut cameras = Vec::with_capacity((targets.len() + 1) * 16);
        for camera in std::iter::once(&reference_camera).chain(targets.iter().map(|(_, _, c)| c)) {
            cameras.extend([camera.fx, camera.fy, camera.cx, camera.cy]);
            cameras.extend(camera.center);
            cameras.extend(camera.rotation);
        }
        self.set_step(format!("refine {width}x{height} ({} targets): allocate", targets.len()));
        let names = ["refine_target_info", "refine_cameras", "refine_rough_depth", "refine_rough_sim", "refine_depth", "refine_sim", "refine_stats", "filter_out_depth", "filter_out_sim", "filter_stats"];
        let sizes = [(target_info.len() * 4) as u64, (cameras.len() * 4) as u64, (rough.depth.len() * 4) as u64, (rough.similarity.len() * 4) as u64, (count * 4) as u64, (count * 4) as u64, 16, (count * 4) as u64, (count * 4) as u64, 16];
        let mut pairs = Vec::with_capacity(names.len());
        for (name, bytes) in names.iter().zip(sizes) { pairs.push(self.take_pooled(name, bytes, true)?); }
        let run = (|| -> Result<(DepthMapResult, StageStats, Option<StageStats>)> {
            self.write_staging_u32(&pairs[0], &target_info)?;
            self.write_staging_f32(&pairs[1], &cameras)?;
            self.write_staging_f32(&pairs[2], &rough.depth)?;
            self.write_staging_f32(&pairs[3], &rough.similarity)?;
            let pool_sizes = [
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(9),
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLER).descriptor_count(1),
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(7 + 5),
            ];
            let pool = unsafe { self.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&pool_sizes), None) }?;
            let result = (|| -> Result<(DepthMapResult, StageStats, Option<StageStats>)> {
                let sets = unsafe { self.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[self.kernels.refine.set_layout, self.kernels.filter.set_layout])) }?;
                let (set, filter_set) = (sets[0], sets[1]);
                let image_infos = std::iter::once(ref_tex.view).chain(target_tex.iter().map(|t| t.view)).map(|v| [vk::DescriptorImageInfo::default().image_view(v).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]).collect::<Vec<_>>();
                let sampler_info = [vk::DescriptorImageInfo::default().sampler(self.kernels.sampler)];
                let buffer_infos = (0..7).map(|i| [vk::DescriptorBufferInfo::default().buffer(pairs[i].device.buffer).range(vk::WHOLE_SIZE)]).collect::<Vec<_>>();
                let mut writes = Vec::new();
                for (i, info) in image_infos.iter().enumerate() { writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(info)); }
                writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(9).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&sampler_info));
                for (i, info) in buffer_infos.iter().enumerate() { writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(10 + i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(info)); }
                let filter_infos = [pairs[4].device.buffer, pairs[5].device.buffer, pairs[7].device.buffer, pairs[8].device.buffer, pairs[9].device.buffer].map(|b| [vk::DescriptorBufferInfo::default().buffer(b).range(vk::WHOLE_SIZE)]);
                for (i, info) in filter_infos.iter().enumerate() { writes.push(vk::WriteDescriptorSet::default().dst_set(filter_set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(info)); }
                unsafe { self.device.update_descriptor_sets(&writes, &[]); }
                self.submit_wait("refine upload", |c| {
                    for i in 0..4 { self.cmd_upload(c, &pairs[i], sizes[i]); }
                    unsafe { self.device.cmd_fill_buffer(c, pairs[6].device.buffer, 0, 16, 0); self.device.cmd_fill_buffer(c, pairs[9].device.buffer, 0, 16, 0); }
                    self.cmd_barrier(c, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                })?;
                // Bound the work of one dispatch (watchdog): the per-pixel
                // cost scales with candidates x targets x patch area.  The
                // default budget corresponds to ~256k pixels of the AliceVision
                // default (31 candidates, 4 targets, 7x7 patch).  Several
                // bands are grouped into one submission to save round trips.
                let per_pixel = ((2 * options.half_nb_depths + 1) as u64) * targets.len() as u64 * ((2 * options.wsh + 1) as u64).pow(2);
                let budget = std::env::var("FAST_DEPTHMAP_REFINE_BAND_WORK").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(262_144 * 31 * 4 * 49);
                let band_pixels = (budget / per_pixel.max(1)).clamp(width as u64, 4_000_000);
                let band_rows = ((band_pixels / width as u64) as u32).clamp(1, height).min(65535 * 64 / width.max(1)).max(1);
                let bands_per_submit = std::env::var("FAST_DEPTHMAP_REFINE_BANDS_PER_SUBMIT").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(2).max(1);
                let mut row = 0u32;
                while row < height {
                    let first_row = row;
                    let mut pcs = Vec::new();
                    while row < height && (pcs.len() as u32) < bands_per_submit {
                        let rows = band_rows.min(height - row);
                        pcs.push(RefinePc {
                            row_offset: row, row_count: rows, width, height, sgm_width: rough.width, sgm_height: rough.height,
                            target_count: targets.len() as u32, half_depths: options.half_nb_depths.min(32), radius: options.wsh.clamp(1, 7),
                            min_consistent: options.min_consistent_views, subsampling: options.subsampling.max(1.0), gamma_c: options.gamma_c, gamma_p: options.gamma_p,
                            ncc_threshold: options.ncc_threshold, interp_tolerance: options.interp_tolerance, pad0: 0.0,
                        });
                        row += rows;
                    }
                    self.submit_wait(&format!("refine rows {first_row}..{row}"), |c| {
                        for pc in &pcs { self.cmd_dispatch_kernel(c, &self.kernels.refine, set, pod_bytes(pc), (pc.row_count * width + 63) / 64); }
                    })?;
                }
                let filter_pc = filter.map(|f| FilterPc { width, height, radius: f.radius.clamp(1, 4), min_support: f.min_support, relative_tolerance: f.relative_tolerance, pad0: 0.0, pad1: 0.0, pad2: 0.0 });
                self.submit_wait("refine finish", |c| {
                    self.cmd_barrier(c, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ);
                    if let Some(pc) = filter_pc.as_ref() { self.cmd_dispatch_kernel(c, &self.kernels.filter, filter_set, pod_bytes(pc), ((count as u32) + 63) / 64); }
                    self.cmd_barrier(c, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ);
                    let (d, si) = if filter_pc.is_some() { (7, 8) } else { (4, 5) };
                    self.cmd_download(c, &pairs[d], (count * 4) as u64);
                    self.cmd_download(c, &pairs[si], (count * 4) as u64);
                    self.cmd_download(c, &pairs[6], 16);
                    self.cmd_download(c, &pairs[9], 16);
                })?;
                let (d, si) = if filter_pc.is_some() { (7, 8) } else { (4, 5) };
                let depth = self.download(pairs[d].staging.as_ref().unwrap(), count)?;
                let similarity = self.download(pairs[si].staging.as_ref().unwrap(), count)?;
                let stats = self.read_stats(&pairs[6])?;
                let filter_stats = if filter_pc.is_some() { Some(self.read_stats(&pairs[9])?) } else { None };
                Ok((DepthMapResult { width, height, depth, similarity, cost_volume: None, cost_planes: 0 }, stats, filter_stats))
            })();
            unsafe { self.device.destroy_descriptor_pool(pool, None); }
            result
        })();
        for (name, pair) in names.iter().zip(pairs) { self.give_pooled(name, pair); }
        run
    }

    /// Storage-buffer refine, kept for A/B measurements
    /// (FAST_DEPTHMAP_LEGACY_REFINE=1).
    /// Refine an SGM depth map on the GPU at the resolution of `reference`
    /// (the refine raster).  `rough` is the SGM result (any resolution);
    /// cameras must be expressed for the images they are paired with.
    pub fn refine_map_gpu_buffers(&self, rough: &DepthMapResult, reference: &GrayImage, reference_camera: PinholeCamera, targets: &[(&GrayImage, PinholeCamera)], options: RefineOptions) -> Result<(DepthMapResult, StageStats)> {
        if targets.is_empty() { bail!("GPU refine needs at least one target camera"); }
        let (width, height) = reference.dimensions();
        let count = (width * height) as usize;
        if rough.depth.len() != (rough.width * rough.height) as usize { bail!("GPU refine: rough map dimensions differ"); }
        let reference_values = reference.as_raw().iter().map(|v| *v as f32).collect::<Vec<_>>();
        let mut target_values = Vec::new();
        let mut target_info = Vec::with_capacity(targets.len() * 3);
        for (image, _) in targets {
            target_info.extend([target_values.len() as u32, image.width(), image.height()]);
            target_values.extend(image.as_raw().iter().map(|v| *v as f32));
        }
        let mut cameras = Vec::with_capacity((targets.len() + 1) * 16);
        for camera in std::iter::once(&reference_camera).chain(targets.iter().map(|(_, c)| c)) {
            cameras.extend([camera.fx, camera.fy, camera.cx, camera.cy]);
            cameras.extend(camera.center);
            cameras.extend(camera.rotation);
        }
        self.set_step(format!("refine {width}x{height} ({} targets): allocate", targets.len()));
        let bufs = [
            ("refine_reference", (reference_values.len() * 4) as u64),
            ("refine_targets", (target_values.len() * 4) as u64),
            ("refine_target_info", (target_info.len() * 4) as u64),
            ("refine_cameras", (cameras.len() * 4) as u64),
            ("refine_rough_depth", (rough.depth.len() * 4) as u64),
            ("refine_rough_sim", (rough.similarity.len() * 4) as u64),
            ("refine_depth", (count * 4) as u64),
            ("refine_sim", (count * 4) as u64),
            ("refine_stats", 16),
        ];
        let mut pairs = Vec::with_capacity(bufs.len());
        for (name, bytes) in bufs { pairs.push(self.take_pooled(name, bytes, true)?); }
        let run = (|| -> Result<(DepthMapResult, StageStats)> {
            self.write_staging_f32(&pairs[0], &reference_values)?;
            self.write_staging_f32(&pairs[1], &target_values)?;
            self.write_staging_u32(&pairs[2], &target_info)?;
            self.write_staging_f32(&pairs[3], &cameras)?;
            self.write_staging_f32(&pairs[4], &rough.depth)?;
            self.write_staging_f32(&pairs[5], &rough.similarity)?;
            let handles = pairs.iter().map(|p| p.device.buffer).collect::<Vec<_>>();
            let (pool, set) = self.descriptor_set(&self.kernels.refine_buffer, &handles)?;
            let result = (|| -> Result<()> {
                self.submit_wait("refine upload", |c| {
                    for (index, (_, bytes)) in bufs.iter().enumerate().take(6) { self.cmd_upload(c, &pairs[index], *bytes); }
                    unsafe { self.device.cmd_fill_buffer(c, pairs[8].device.buffer, 0, 16, 0); }
                    self.cmd_barrier(c, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                })?;
                // Bound the work of one submission: the per-pixel cost scales
                // with candidates x targets x patch area.  The default budget
                // corresponds to ~64k pixels of the AliceVision default
                // (31 candidates, 4 targets, 7x7 patch).
                let per_pixel = ((2 * options.half_nb_depths + 1) as u64) * targets.len() as u64 * ((2 * options.wsh + 1) as u64).pow(2);
                let budget = std::env::var("FAST_DEPTHMAP_REFINE_BAND_WORK").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(65_536 * 31 * 4 * 49);
                let band_pixels = (budget / per_pixel.max(1)).clamp(width as u64, 4_000_000);
                let band_rows = ((band_pixels / width as u64) as u32).clamp(1, height).min(65535 * 64 / width.max(1)).max(1);
                let mut row = 0u32;
                while row < height {
                    let rows = band_rows.min(height - row);
                    let pc = RefinePc {
                        row_offset: row, row_count: rows, width, height, sgm_width: rough.width, sgm_height: rough.height,
                        target_count: targets.len() as u32, half_depths: options.half_nb_depths.min(32), radius: options.wsh.clamp(1, 7),
                        min_consistent: options.min_consistent_views, subsampling: options.subsampling.max(1.0), gamma_c: options.gamma_c, gamma_p: options.gamma_p,
                        ncc_threshold: options.ncc_threshold, interp_tolerance: options.interp_tolerance, pad0: 0.0,
                    };
                    self.submit_wait(&format!("refine rows {row}..{}", row + rows), |c| {
                        self.cmd_dispatch_kernel(c, &self.kernels.refine_buffer, set, pod_bytes(&pc), (rows * width + 63) / 64);
                    })?;
                    row += rows;
                }
                self.submit_wait("refine download", |c| {
                    self.cmd_barrier(c, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ);
                    self.cmd_download(c, &pairs[6], (count * 4) as u64);
                    self.cmd_download(c, &pairs[7], (count * 4) as u64);
                    self.cmd_download(c, &pairs[8], 16);
                })?;
                Ok(())
            })();
            unsafe { self.device.destroy_descriptor_pool(pool, None); }
            result?;
            let depth = self.download(pairs[6].staging.as_ref().unwrap(), count)?;
            let similarity = self.download(pairs[7].staging.as_ref().unwrap(), count)?;
            let stats = self.read_stats(&pairs[8])?;
            Ok((DepthMapResult { width, height, depth, similarity, cost_volume: None, cost_planes: 0 }, stats))
        })();
        for ((name, _), pair) in bufs.iter().zip(pairs) { self.give_pooled(name, pair); }
        run
    }

    /// Local geometric support filter (outlier/speckle removal) on the GPU.
    pub fn filter_depth_gpu(&self, map: &DepthMapResult, options: FilterOptions) -> Result<(DepthMapResult, StageStats)> {
        let (width, height) = (map.width, map.height);
        let count = (width * height) as usize;
        if map.depth.len() != count || map.similarity.len() != count { bail!("GPU filter: map dimensions differ"); }
        let names = ["filter_in_depth", "filter_in_sim", "filter_out_depth", "filter_out_sim", "filter_stats"];
        let sizes = [(count * 4) as u64, (count * 4) as u64, (count * 4) as u64, (count * 4) as u64, 16];
        let mut pairs = Vec::with_capacity(5);
        for (name, bytes) in names.iter().zip(sizes) { pairs.push(self.take_pooled(name, bytes, true)?); }
        let run = (|| -> Result<(DepthMapResult, StageStats)> {
            self.write_staging_f32(&pairs[0], &map.depth)?;
            self.write_staging_f32(&pairs[1], &map.similarity)?;
            let handles = pairs.iter().map(|p| p.device.buffer).collect::<Vec<_>>();
            let (pool, set) = self.descriptor_set(&self.kernels.filter, &handles)?;
            let pc = FilterPc { width, height, radius: options.radius.clamp(1, 4), min_support: options.min_support, relative_tolerance: options.relative_tolerance, pad0: 0.0, pad1: 0.0, pad2: 0.0 };
            let result = self.submit_wait("outlier filter", |c| {
                self.cmd_upload(c, &pairs[0], sizes[0]);
                self.cmd_upload(c, &pairs[1], sizes[1]);
                unsafe { self.device.cmd_fill_buffer(c, pairs[4].device.buffer, 0, 16, 0); }
                self.cmd_barrier(c, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                self.cmd_dispatch_kernel(c, &self.kernels.filter, set, pod_bytes(&pc), ((count as u32) + 63) / 64);
                self.cmd_barrier(c, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ);
                self.cmd_download(c, &pairs[2], sizes[2]);
                self.cmd_download(c, &pairs[3], sizes[3]);
                self.cmd_download(c, &pairs[4], 16);
            });
            unsafe { self.device.destroy_descriptor_pool(pool, None); }
            result?;
            let depth = self.download(pairs[2].staging.as_ref().unwrap(), count)?;
            let similarity = self.download(pairs[3].staging.as_ref().unwrap(), count)?;
            let stats = self.read_stats(&pairs[4])?;
            Ok((DepthMapResult { width, height, depth, similarity, cost_volume: None, cost_planes: 0 }, stats))
        })();
        for (name, pair) in names.iter().zip(pairs) { self.give_pooled(name, pair); }
        run
    }
}

// ---------------------------------------------------------------------------
// Textures and the GPU-resident cost volume
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct GpuImage { image: vk::Image, memory: vk::DeviceMemory, view: vk::ImageView, pub width: u32, pub height: u32 }

/// Sampled images of the views used by a worker, keyed by (view id, kind,
/// width, height).  Neighbouring views share their targets, so most textures
/// are uploaded once per worker.  Least-recently-used entries are released
/// (only between views, never while a view is being processed).
#[derive(Default)]
pub struct TextureCache { map: HashMap<(u32, u32, u32, u32), (GpuImage, u64)>, tick: u64 }

/// Texel formats used by the pipeline.
pub const TEX_LAB_LUMA: u32 = 1;   // RGBA16F: L, a, b, luma (0..1) for the cost volume
pub const TEX_LUMA8: u32 = 2;      // R8_UNORM: refine luma

fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mut mant = bits & 0x7f_ffff;
    if exp == 0xff { return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 }; }
    let e = exp - 127 + 15;
    if e >= 0x1f { return sign | 0x7c00; }
    if e <= 0 {
        if e < -10 { return sign; }
        mant |= 0x80_0000;
        let shift = (14 - e) as u32;
        let half = mant >> shift;
        let rem = mant & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half & 1) == 1) { half + 1 } else { half };
        return sign | rounded as u16;
    }
    let half = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) { half + 1 } else { half };
    sign | rounded as u16
}

/// Data needed by every tile of one reference view.
pub struct ResidentView {
    ref_view: vk::ImageView,
    target_views: Vec<(vk::ImageView, u32, u32)>,
    img_w: u32, img_h: u32,
    use_color: bool,
    guide_channels: u32,
    cams: Pair,
    guide: Pair,
}

pub struct ResidentTarget<'a> { pub id: u32, pub luma: &'a GrayImage, pub rgb: Option<&'a image::RgbImage>, pub camera: PinholeCamera }

impl VulkanPlaneSweep {
    fn create_texture(&self, width: u32, height: u32, format: vk::Format, bytes: &[u8]) -> Result<GpuImage> {
        let image = unsafe { self.device.create_image(&vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(format).extent(vk::Extent3D { width, height, depth: 1 }).mip_levels(1).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST).sharing_mode(vk::SharingMode::EXCLUSIVE).initial_layout(vk::ImageLayout::UNDEFINED), None) }?;
        let requirements = unsafe { self.device.get_image_memory_requirements(image) };
        let memory_props = unsafe { self.instance.get_physical_device_memory_properties(self.physical_device) };
        let index = (0..memory_props.memory_type_count).find(|i| requirements.memory_type_bits & (1 << i) != 0 && memory_props.memory_types[*i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
            .or_else(|| (0..memory_props.memory_type_count).find(|i| requirements.memory_type_bits & (1 << i) != 0)).context("no Vulkan memory type for image")?;
        let memory = unsafe { self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(requirements.size).memory_type_index(index), None) }?;
        unsafe { self.device.bind_image_memory(image, memory, 0) }?;
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let view = unsafe { self.device.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range), None) }?;
        let staging = self.buffer(bytes.len() as u64, STAGING_USAGE, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        self.upload_bytes(&staging, bytes)?;
        let result = self.submit_wait("texture upload", |c| unsafe {
            let to_dst = vk::ImageMemoryBarrier::default().src_access_mask(vk::AccessFlags::empty()).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED).image(image).subresource_range(range);
            self.device.cmd_pipeline_barrier(c, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
            let region = vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1)).image_extent(vk::Extent3D { width, height, depth: 1 });
            self.device.cmd_copy_buffer_to_image(c, staging.buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
            let to_read = vk::ImageMemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ).old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED).image(image).subresource_range(range);
            self.device.cmd_pipeline_barrier(c, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[], &[to_read]);
        });
        self.destroy_buffer(staging);
        if let Err(error) = result { unsafe { self.device.destroy_image_view(view, None); self.device.destroy_image(image, None); self.device.free_memory(memory, None); } return Err(error); }
        Ok(GpuImage { image, memory, view, width, height })
    }

    /// Release every pooled buffer and texture of this worker (called before
    /// the worker exits).
    pub fn release_all(&self) {
        let _ = unsafe { self.device.device_wait_idle() };
        self.destroy_pooled();
        self.destroy_textures();
    }

    pub(super) fn destroy_textures(&self) {
        let drained = self.textures.lock().map(|mut t| t.map.drain().collect::<Vec<_>>()).unwrap_or_default();
        for (_, (img, _)) in drained { unsafe { self.device.destroy_image_view(img.view, None); self.device.destroy_image(img.image, None); self.device.free_memory(img.memory, None); } }
    }

    /// Return the cached texture or create it with `make` (texel bytes).
    pub fn texture(&self, id: u32, kind: u32, width: u32, height: u32, make: impl FnOnce() -> Vec<u8>) -> Result<GpuImage> {
        let key = (id, kind, width, height);
        {
            let mut cache = self.textures.lock().expect("texture cache poisoned");
            cache.tick += 1;
            let tick = cache.tick;
            if let Some(entry) = cache.map.get_mut(&key) { entry.1 = tick; return Ok(entry.0); }
        }
        let format = if kind == TEX_LUMA8 { vk::Format::R8_UNORM } else { vk::Format::R16G16B16A16_SFLOAT };
        let created = self.create_texture(width, height, format, &make())?;
        let mut cache = self.textures.lock().expect("texture cache poisoned");
        cache.tick += 1;
        let tick = cache.tick;
        cache.map.insert(key, (created, tick));
        Ok(created)
    }

    /// Release least-recently-used textures beyond `keep` entries.  Call
    /// only between views.
    pub fn trim_textures(&self, keep: usize) {
        let mut victims = Vec::new();
        {
            let mut cache = self.textures.lock().expect("texture cache poisoned");
            while cache.map.len() > keep {
                let Some((&key, _)) = cache.map.iter().min_by_key(|(_, (_, tick))| *tick) else { break; };
                if let Some((img, _)) = cache.map.remove(&key) { victims.push(img); }
            }
        }
        if !victims.is_empty() { let _ = unsafe { self.device.queue_wait_idle(self.queue) }; }
        for img in victims { unsafe { self.device.destroy_image_view(img.view, None); self.device.destroy_image(img.image, None); self.device.free_memory(img.memory, None); } }
    }

    fn lab_luma_texels(luma: &GrayImage, rgb: Option<&image::RgbImage>) -> Vec<u8> {
        let mut out = Vec::with_capacity(luma.as_raw().len() * 8);
        for (index, l) in luma.as_raw().iter().enumerate() {
            let lab = rgb.map(|img| { let p = &img.as_raw()[index * 3..index * 3 + 3]; super::rgb_to_lab([p[0], p[1], p[2]]) }).unwrap_or([0.0; 3]);
            for v in [lab[0] / 255.0, lab[1] / 255.0, lab[2] / 255.0, *l as f32 / 255.0] { out.extend(f32_to_f16(v).to_le_bytes()); }
        }
        out
    }

    /// Upload the per-view inputs of the resident cost volume.
    pub fn prepare_resident_view(&self, reference_id: u32, reference: &GrayImage, reference_rgb: Option<&image::RgbImage>, reference_camera: &PinholeCamera, targets: &[ResidentTarget]) -> Result<ResidentView> {
        let (img_w, img_h) = reference.dimensions();
        let use_color = reference_rgb.is_some() && targets.iter().all(|t| t.rgb.is_some());
        let ref_tex = self.texture(reference_id, TEX_LAB_LUMA, img_w, img_h, || Self::lab_luma_texels(reference, reference_rgb))?;
        let mut target_views = Vec::with_capacity(targets.len());
        for t in targets {
            let (w, h) = t.luma.dimensions();
            let tex = self.texture(t.id, TEX_LAB_LUMA, w, h, || Self::lab_luma_texels(t.luma, t.rgb))?;
            target_views.push((tex.view, w, h));
        }
        let mut cams = Vec::with_capacity((targets.len() + 1) * 16);
        for c in std::iter::once(reference_camera).chain(targets.iter().map(|t| &t.camera)) {
            cams.extend([c.fx, c.fy, c.cx, c.cy]);
            cams.extend(c.rotation);
            cams.extend(c.center);
        }
        // SGM P2 guidance: Lab of the complete reference raster (the former
        // per-tile CPU extraction is replaced by an offset in the shader).
        let guidance = match reference_rgb {
            Some(rgb) => rgb.pixels().flat_map(|p| crate::sgm::rgb_to_lab_unit(p.0)).collect::<Vec<_>>(),
            None => reference.as_raw().iter().map(|v| *v as f32 / 255.0).collect::<Vec<_>>(),
        };
        let guide_channels = if reference_rgb.is_some() { 3 } else { 1 };
        let cams_pair = self.take_pooled("rv_cams", (cams.len() * 4) as u64, true)?;
        let guide_pair = self.take_pooled("rv_guide", (guidance.len() * 4) as u64, true)?;
        self.write_staging_f32(&cams_pair, &cams)?;
        self.write_staging_f32(&guide_pair, &guidance)?;
        let (cb, gb) = ((cams.len() * 4) as u64, (guidance.len() * 4) as u64);
        let result = self.submit_wait("view upload", |c| {
            self.cmd_upload(c, &cams_pair, cb);
            self.cmd_upload(c, &guide_pair, gb);
            self.cmd_barrier(c, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ);
        });
        if let Err(error) = result { self.give_pooled("rv_cams", cams_pair); self.give_pooled("rv_guide", guide_pair); return Err(error); }
        Ok(ResidentView { ref_view: ref_tex.view, target_views, img_w, img_h, use_color, guide_channels, cams: cams_pair, guide: guide_pair })
    }

    pub fn release_resident_view(&self, view: ResidentView) {
        self.give_pooled("rv_cams", view.cams);
        self.give_pooled("rv_guide", view.guide);
    }

    /// Cost volume + fusion + SGM + depth selection of one logical tile, all
    /// on the GPU.  Only the depth/similarity tile is read back.
    pub fn resident_tile(&self, view: &ResidentView, x0: u32, y0: u32, tw: u32, th: u32, plane_values: &[f32], tile_camera: &PinholeCamera, radius: u32, params: crate::sgm::SgmParams, axes: (bool, bool), options: SgmSelectOptions, work_budget: u64) -> Result<(DepthMapResult, StageStats)> {
        let n = plane_values.len();
        let count = (tw * th) as usize;
        let volume_bytes = (count * n * 4) as u64;
        self.set_step(format!("resident tile ({x0},{y0}) {tw}x{th}x{n}: allocate"));
        let plane_buf = self.take_pooled("rt_planes", (n * 4) as u64, true)?;
        let best = self.take_pooled("rt_best", volume_bytes, false)?;
        let second = self.take_pooled("rt_second", volume_bytes, false)?;
        let agg = self.take_pooled("rt_agg", volume_bytes, false)?;
        let depth_buf = self.take_pooled("rt_depth", (count * 4) as u64, true)?;
        let sim_buf = self.take_pooled("rt_sim", (count * 4) as u64, true)?;
        let stats_buf = self.take_pooled("rt_stats", 16, true)?;
        let run = (|| -> Result<(DepthMapResult, StageStats)> {
            self.write_staging_f32(&plane_buf, plane_values)?;
            // Descriptor sets: one cost set per target + finalize + aggregate + select.
            let targets = view.target_views.len() as u32;
            let sizes = [
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(2 * targets),
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLER).descriptor_count(targets),
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(4 * targets + 2 + 3 + 5),
            ];
            let pool = unsafe { self.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(targets + 3).pool_sizes(&sizes), None) }?;
            let result = (|| -> Result<(DepthMapResult, StageStats)> {
                let mut layouts = vec![self.kernels.cost_volume.set_layout; targets as usize];
                layouts.extend([self.kernels.cost_finalize.set_layout, self.kernels.sgm_aggregate.set_layout, self.kernels.sgm_select.set_layout]);
                let sets = unsafe { self.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)) }?;
                let sampler_info = [vk::DescriptorImageInfo::default().sampler(self.kernels.sampler)];
                for (t, (tview, _, _)) in view.target_views.iter().enumerate() {
                    let set = sets[t];
                    let ref_info = [vk::DescriptorImageInfo::default().image_view(view.ref_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                    let tgt_info = [vk::DescriptorImageInfo::default().image_view(*tview).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                    let bufs = [view.cams.device.buffer, plane_buf.device.buffer, best.device.buffer, second.device.buffer].map(|b| [vk::DescriptorBufferInfo::default().buffer(b).range(vk::WHOLE_SIZE)]);
                    let mut writes = vec![
                        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&ref_info),
                        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&tgt_info),
                        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(2).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&sampler_info),
                    ];
                    for (i, b) in bufs.iter().enumerate() { writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(3 + i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(b)); }
                    unsafe { self.device.update_descriptor_sets(&writes, &[]); }
                }
                let write_storage = |set: vk::DescriptorSet, buffers: &[vk::Buffer]| {
                    let infos = buffers.iter().map(|b| [vk::DescriptorBufferInfo::default().buffer(*b).range(vk::WHOLE_SIZE)]).collect::<Vec<_>>();
                    let writes = infos.iter().enumerate().map(|(i, info)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(info)).collect::<Vec<_>>();
                    unsafe { self.device.update_descriptor_sets(&writes, &[]); }
                };
                let (set_fin, set_agg, set_sel) = (sets[targets as usize], sets[targets as usize + 1], sets[targets as usize + 2]);
                write_storage(set_fin, &[best.device.buffer, second.device.buffer]);
                write_storage(set_agg, &[best.device.buffer, view.guide.device.buffer, agg.device.buffer]);
                write_storage(set_sel, &[agg.device.buffer, plane_buf.device.buffer, depth_buf.device.buffer, sim_buf.device.buffer, stats_buf.device.buffer]);

                // 1. upload planes, initialise volumes (255.0f32 = 0x437F0000).
                self.submit_wait("tile init", |c| unsafe {
                    self.cmd_upload(c, &plane_buf, (n * 4) as u64);
                    self.device.cmd_fill_buffer(c, best.device.buffer, 0, volume_bytes, 0x437F_0000);
                    self.device.cmd_fill_buffer(c, second.device.buffer, 0, volume_bytes, 0x437F_0000);
                    self.device.cmd_fill_buffer(c, agg.device.buffer, 0, volume_bytes, 0);
                    self.device.cmd_fill_buffer(c, stats_buf.device.buffer, 0, 16, 0);
                    self.cmd_barrier(c, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                })?;
                // 2. cost volume, one submission per target (and per
                // watchdog-sized row band).  Targets update the same
                // best/second volumes, hence the barrier between them.
                let rows_per_dispatch = ((work_budget / (tw as u64 * n.max(1) as u64)).max(1) as u32).min(th);
                for (t, (_, tgt_w, tgt_h)) in view.target_views.iter().enumerate() {
                    let mut row = 0u32;
                    while row < th {
                        let rows = rows_per_dispatch.min(th - row);
                        let pc = CostPc { img_w: view.img_w, img_h: view.img_h, tile_x0: x0, tile_y0: y0, tile_w: tw, tile_h: th, row_offset: row, row_count: rows, planes: n as u32, target: t as u32, radius, use_color: view.use_color as u32, tgt_w: *tgt_w, tgt_h: *tgt_h, pad0: 0, pad1: 0 };
                        let elements = rows * tw * n as u32;
                        self.submit_wait(&format!("cost volume tile ({x0},{y0}) target {t} rows {row}..{}", row + rows), |c| {
                            self.cmd_barrier(c, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                            self.cmd_dispatch_kernel(c, &self.kernels.cost_volume, sets[t], pod_bytes(&pc), (elements + 63) / 64);
                        })?;
                        row += rows;
                    }
                }
                // 3. fusion + SGM (all directions) + selection + readback.
                let mut directions = Vec::new();
                if axes.0 { directions.extend([0u32, 1]); }
                if axes.1 { directions.extend([2u32, 3]); }
                if directions.is_empty() { directions.extend([0u32, 1, 2, 3]); }
                let flags = (options.reject_range_boundary as u32) | if options.min_margin > 0.0 { 2 } else { 0 };
                let max_cost = (params.max_similarity.clamp(0.0, 1.0) * 254.0).max(0.0);
                let select_pc = SgmSelectPc { width: tw, height: th, planes: n as u32, flags, direction_count: directions.len() as f32, max_cost, fx: tile_camera.fx, fy: tile_camera.fy, cx: tile_camera.cx, cy: tile_camera.cy, min_margin: options.min_margin, pad0: 0.0 };
                let fin_pc = FinalizePc { count: (count * n) as u32, pad0: 0, pad1: 0, pad2: 0 };
                let compute_barrier = |c: vk::CommandBuffer| self.cmd_barrier(c, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                self.submit_wait(&format!("SGM tile ({x0},{y0})"), |c| {
                    compute_barrier(c);
                    self.cmd_dispatch_kernel(c, &self.kernels.cost_finalize, set_fin, pod_bytes(&fin_pc), (fin_pc.count + 63) / 64);
                    for &direction in &directions {
                        compute_barrier(c);
                        let pc = SgmAggregatePc { width: tw, height: th, planes: n as u32, direction, guidance_channels: view.guide_channels, p1: params.p1, p2: params.p2, guide_stride: view.img_w, guide_x0: x0, guide_y0: y0 };
                        self.cmd_dispatch_kernel(c, &self.kernels.sgm_aggregate, set_agg, pod_bytes(&pc), if direction < 2 { th } else { tw });
                    }
                    compute_barrier(c);
                    self.cmd_dispatch_kernel(c, &self.kernels.sgm_select, set_sel, pod_bytes(&select_pc), ((count as u32) + 63) / 64);
                    self.cmd_barrier(c, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ);
                    self.cmd_download(c, &depth_buf, (count * 4) as u64);
                    self.cmd_download(c, &sim_buf, (count * 4) as u64);
                    self.cmd_download(c, &stats_buf, 16);
                })?;
                let depth = self.download(depth_buf.staging.as_ref().unwrap(), count)?;
                let similarity = self.download(sim_buf.staging.as_ref().unwrap(), count)?;
                let stats = self.read_stats(&stats_buf)?;
                Ok((DepthMapResult { width: tw, height: th, depth, similarity, cost_volume: None, cost_planes: 0 }, stats))
            })();
            unsafe { self.device.destroy_descriptor_pool(pool, None); }
            result
        })();
        for (name, pair) in [("rt_planes", plane_buf), ("rt_best", best), ("rt_second", second), ("rt_agg", agg), ("rt_depth", depth_buf), ("rt_sim", sim_buf), ("rt_stats", stats_buf)] { self.give_pooled(name, pair); }
        run
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CostPc { img_w: u32, img_h: u32, tile_x0: u32, tile_y0: u32, tile_w: u32, tile_h: u32, row_offset: u32, row_count: u32, planes: u32, target: u32, radius: u32, use_color: u32, tgt_w: u32, tgt_h: u32, pad0: u32, pad1: u32 }

#[repr(C)]
#[derive(Clone, Copy)]
struct FinalizePc { count: u32, pad0: u32, pad1: u32, pad2: u32 }

#[cfg(test)]
mod tests {
    #[test]
    fn new_kernels_compile() {
        for (src, name) in [(super::SGM_AGGREGATE_WGSL, "agg"), (super::SGM_SELECT_WGSL, "sel"), (super::REFINE_WGSL, "refine"), (super::FILTER_WGSL, "filter")] {
            super::compile_wgsl(src, name).unwrap();
        }
    }
}

/// GPU validation tests. They need a Vulkan device; run with
/// `FAST_GPU_TESTS=1` (and, without a GPU, lavapipe plus
/// `FAST_VULKAN_ALLOW_CPU_DEVICE=1`).
#[cfg(test)]
mod gpu_tests {
    use super::*;

    fn gpu() -> Option<VulkanPlaneSweep> {
        if std::env::var("FAST_GPU_TESTS").as_deref() != Ok("1") { return None; }
        Some(VulkanPlaneSweep::new().expect("Vulkan device"))
    }

    fn lcg(state: &mut u64) -> f32 { *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((*state >> 33) as f32) / (1u64 << 31) as f32 }

    #[test]
    fn gpu_sgm_matches_cpu_reference() {
        let Some(gpu) = gpu() else { return; };
        let (w, h, n) = (41u32, 27u32, 300usize);
        let mut seed = 7u64;
        let count = (w * h) as usize;
        // Smooth surface + noise: a realistic, non-degenerate volume.
        let mut cost = vec![0.0f32; count * n];
        for y in 0..h as usize { for x in 0..w as usize {
            let true_d = 60.0 + 40.0 * ((x as f32) * 0.1).sin() + y as f32;
            for d in 0..n { cost[(y * w as usize + x) * n + d] = (((d as f32 - true_d).abs() * 2.0).min(200.0) + 60.0 * lcg(&mut seed)).min(254.0); }
            if (x + y) % 37 == 0 { for d in 0..n { cost[(y * w as usize + x) * n + d] = 255.0; } }
        }}
        let guidance = (0..count * 3).map(|_| lcg(&mut seed)).collect::<Vec<_>>();
        let planes = (0..n).map(|i| 1.0 + i as f32 * 0.01).collect::<Vec<_>>();
        let camera = PinholeCamera { width: w, height: h, fx: 50.0, fy: 50.0, cx: 20.0, cy: 13.0, rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], center: [0.0; 3] };
        let params = crate::sgm::SgmParams::default();
        let (gpu_result, _) = gpu.sgm_select_gpu(&cost, &guidance, w, h, n, &planes, &camera, params, (true, true), SgmSelectOptions { reject_range_boundary: false, min_margin: 0.0 }).unwrap();
        let cpu = crate::sgm::result_from_cost_camera_guided_with_planes_discard_volume(&cost, Some(&guidance), w as usize, h as usize, Some(&planes), 1.0, 4.0, n, &camera, params);
        let mut depth_mismatch = 0; let mut max_sim = 0.0f32;
        for i in 0..count {
            if (gpu_result.depth[i] - cpu.depth[i]).abs() > 1e-4 * cpu.depth[i].abs().max(1.0) { depth_mismatch += 1; }
            max_sim = max_sim.max((gpu_result.similarity[i] - cpu.similarity[i]).abs());
        }
        eprintln!("GPU/CPU SGM: depth mismatches {depth_mismatch}/{count}, max |dsim| {max_sim}");
        assert!(depth_mismatch * 200 <= count, "too many depth mismatches: {depth_mismatch}");
        assert!(max_sim < 1e-2);
    }

    #[test]
    fn gpu_filter_removes_isolated_spikes() {
        let Some(gpu) = gpu() else { return; };
        let (w, h) = (32u32, 24u32);
        let mut depth = vec![10.0f32; (w * h) as usize];
        depth[(12 * w + 16) as usize] = 14.0;
        let map = DepthMapResult { width: w, height: h, depth, similarity: vec![-0.5; (w * h) as usize], cost_volume: None, cost_planes: 0 };
        let (out, stats) = gpu.filter_depth_gpu(&map, FilterOptions { radius: 2, min_support: 5, relative_tolerance: 0.01 }).unwrap();
        assert_eq!(out.depth[(12 * w + 16) as usize], 0.0);
        assert_eq!(out.depth[(5 * w + 5) as usize], 10.0);
        assert_eq!(stats.rejected_a, 1);
    }
}
