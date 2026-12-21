// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Vulkan compute backend for the robust-estimation hot spot of SfM:
//! scoring thousands of pose / essential-matrix hypotheses against all correspondences.
//! (AC-RANSAC hypothesis evaluation took ~70 % of the AliceVision SfM runtime.)
//!
//! Same device policy as fast_depthMapEstimation: GPU only, discrete GPU preferred, CPU
//! (software) Vulkan devices are skipped unless FAST_VULKAN_ALLOW_CPU_DEVICE=1.
//! FAST_SFM_GPU_INDEX selects a specific Vulkan device index.

use anyhow::{bail, Context, Result};
use ash::{vk, Entry, Instance};
use std::ffi::{CStr, CString};
use std::sync::Mutex;

const SPV_RESECTION: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/score_resection.spv"));
const SPV_ESSENTIAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/score_essential.spv"));

pub fn allow_cpu_validation_device() -> bool {
    std::env::var("FAST_VULKAN_ALLOW_CPU_DEVICE").as_deref() == Ok("1")
}

/// One hypothesis: 3x4 matrix (rows r0..r2 = [m00 m01 m02 m03]) + its correspondence range.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuHyp {
    pub m: [[f32; 4]; 3],
    pub first: u32,
    pub count: u32,
    pub focal: f32,
    pub thr2: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HypScore {
    pub inliers: u32,
    pub cost: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    Resection,
    Essential,
}

struct Buf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

struct Pipe {
    module: vk::ShaderModule,
    pipeline: vk::Pipeline,
}

struct Scratch {
    hyps: Option<Buf>,
    corr: Option<Buf>,
    out: Option<Buf>,
    meta: Option<Buf>,
}

pub struct GpuScorer {
    _entry: Entry,
    instance: Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    dset_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    desc_pool: vk::DescriptorPool,
    dset: vk::DescriptorSet,
    resection: Pipe,
    essential: Pipe,
    fence: vk::Fence,
    cmd: vk::CommandBuffer,
    scratch: Mutex<Scratch>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    pub device_name: String,
    pub dispatches: std::sync::atomic::AtomicU64,
    pub hypotheses: std::sync::atomic::AtomicU64,
    pub gpu_ns: std::sync::atomic::AtomicU64,
}

unsafe impl Send for GpuScorer {}
unsafe impl Sync for GpuScorer {}

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl GpuScorer {
    pub fn new() -> Result<Self> {
        let entry = unsafe { Entry::load().context("cannot load the Vulkan loader")? };
        let name = CString::new("fast_incrementalSfM")?;
        let app = vk::ApplicationInfo::default().application_name(&name).engine_name(&name).api_version(vk::API_VERSION_1_1);
        let instance = crate::vk_platform::create_instance(&entry, &app)?;
        let devices = unsafe { instance.enumerate_physical_devices() }.context("cannot enumerate Vulkan devices")?;
        let wanted: Option<usize> = std::env::var("FAST_SFM_GPU_INDEX").ok().and_then(|v| v.parse().ok());
        let mut selected: Option<(vk::PhysicalDevice, u32, bool)> = None;
        for (index, dev) in devices.iter().enumerate() {
            let props = unsafe { instance.get_physical_device_properties(*dev) };
            if props.device_type == vk::PhysicalDeviceType::CPU && !allow_cpu_validation_device() {
                continue;
            }
            let family = unsafe { instance.get_physical_device_queue_family_properties(*dev) }
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE));
            if let Some(family) = family {
                let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
                let choose = match wanted {
                    Some(w) => w == index,
                    None => selected.is_none() || (discrete && !selected.unwrap().2),
                };
                if choose {
                    selected = Some((*dev, family as u32, discrete));
                }
            }
        }
        let (physical, family, _) = selected.context("no Vulkan compute device available (GPU required, no CPU fallback)")?;
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
        let priority = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priority)];
        let device = crate::vk_platform::create_device(&instance, physical, &qinfo)?;
        let queue = unsafe { device.get_device_queue(family, 0) };
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }?;
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..4)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dset_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }?;
        let layouts = [dset_layout];
        let pipe_layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None) }?;
        let make_pipe = |spv: &[u8]| -> Result<Pipe> {
            let words = spv_words(spv);
            let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }?;
            let entry_name = CString::new("main").unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(&entry_name);
            let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(pipe_layout)];
            let pipeline = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }
                .map_err(|(_, e)| e)
                .context("cannot create compute pipeline")?[0];
            Ok(Pipe { module, pipeline })
        };
        let resection = make_pipe(SPV_RESECTION)?;
        let essential = make_pipe(SPV_ESSENTIAL)?;
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(4)];
        let desc_pool = unsafe { device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) }?;
        let dset = unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(desc_pool).set_layouts(&layouts)) }?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let cmd = unsafe {
            device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1))
        }?[0];
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        Ok(Self {
            _entry: entry,
            instance,
            physical,
            device,
            queue,
            pool,
            dset_layout,
            pipe_layout,
            desc_pool,
            dset,
            resection,
            essential,
            fence,
            cmd,
            scratch: Mutex::new(Scratch { hyps: None, corr: None, out: None, meta: None }),
            mem_props,
            device_name,
            dispatches: Default::default(),
            hypotheses: Default::default(),
            gpu_ns: Default::default(),
        })
    }

    fn create_buf(&self, size: u64) -> Result<Buf> {
        let size = size.max(256).next_power_of_two();
        let buffer = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::STORAGE_BUFFER).sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // Prefer device-local + host-visible (ReBAR / UMA), fall back to plain host-visible.
        let pick = |extra: vk::MemoryPropertyFlags| {
            (0..self.mem_props.memory_type_count).find(|i| {
                req.memory_type_bits & (1 << i) != 0 && self.mem_props.memory_types[*i as usize].property_flags.contains(want | extra)
            })
        };
        let index = pick(vk::MemoryPropertyFlags::DEVICE_LOCAL).or_else(|| pick(vk::MemoryPropertyFlags::empty())).context("no host-visible Vulkan memory")?;
        let memory = unsafe { self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(index), None) };
        let memory = match memory {
            Ok(m) => m,
            Err(_) => {
                // ReBAR heaps can be small: retry with plain host-visible memory.
                let index = pick(vk::MemoryPropertyFlags::empty()).context("no host-visible Vulkan memory")?;
                unsafe { self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(index), None) }?
            }
        };
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }?;
        Ok(Buf { buffer, memory, size })
    }

    fn ensure(&self, slot: &mut Option<Buf>, size: u64) -> Result<()> {
        if slot.as_ref().map(|b| b.size >= size).unwrap_or(false) {
            return Ok(());
        }
        if let Some(b) = slot.take() {
            unsafe {
                self.device.destroy_buffer(b.buffer, None);
                self.device.free_memory(b.memory, None);
            }
        }
        *slot = Some(self.create_buf(size)?);
        Ok(())
    }

    fn write(&self, b: &Buf, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 > b.size {
            bail!("GPU upload exceeds buffer");
        }
        unsafe {
            let p = self.device.map_memory(b.memory, 0, bytes.len().max(4) as u64, vk::MemoryMapFlags::empty())? as *mut u8;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
            self.device.unmap_memory(b.memory);
        }
        Ok(())
    }

    /// Score all hypotheses. `corr` holds vec4 elements (resection: 2 per correspondence,
    /// essential: 1 per match); hypothesis ranges index correspondences, not vec4s.
    pub fn score(&self, kernel: Kernel, hyps: &[GpuHyp], corr: &[[f32; 4]]) -> Result<Vec<HypScore>> {
        if hyps.is_empty() {
            return Ok(Vec::new());
        }
        let t0 = std::time::Instant::now();
        let mut s = self.scratch.lock().unwrap();
        let hyp_bytes: Vec<u8> = hyps
            .iter()
            .flat_map(|h| {
                let mut v = Vec::with_capacity(64);
                for r in &h.m {
                    for x in r {
                        v.extend_from_slice(&x.to_le_bytes());
                    }
                }
                v.extend_from_slice(&h.first.to_le_bytes());
                v.extend_from_slice(&h.count.to_le_bytes());
                v.extend_from_slice(&h.focal.to_bits().to_le_bytes());
                v.extend_from_slice(&h.thr2.to_bits().to_le_bytes());
                v
            })
            .collect();
        let corr_bytes: &[u8] = unsafe { std::slice::from_raw_parts(corr.as_ptr() as *const u8, corr.len() * 16) };
        let meta = [hyps.len() as u32, 0, 0, 0];
        let meta_bytes: &[u8] = unsafe { std::slice::from_raw_parts(meta.as_ptr() as *const u8, 16) };
        let out_size = (hyps.len() * 16) as u64;
        {
            let Scratch { hyps: h, corr: c, out: o, meta: m } = &mut *s;
            self.ensure(h, hyp_bytes.len() as u64)?;
            self.ensure(c, corr_bytes.len().max(16) as u64)?;
            self.ensure(o, out_size)?;
            self.ensure(m, 16)?;
        }
        let (hb, cb, ob, mb) = (s.hyps.as_ref().unwrap(), s.corr.as_ref().unwrap(), s.out.as_ref().unwrap(), s.meta.as_ref().unwrap());
        self.write(hb, &hyp_bytes)?;
        if !corr_bytes.is_empty() {
            self.write(cb, corr_bytes)?;
        }
        self.write(mb, meta_bytes)?;
        let infos = [
            [vk::DescriptorBufferInfo::default().buffer(hb.buffer).offset(0).range(vk::WHOLE_SIZE)],
            [vk::DescriptorBufferInfo::default().buffer(cb.buffer).offset(0).range(vk::WHOLE_SIZE)],
            [vk::DescriptorBufferInfo::default().buffer(ob.buffer).offset(0).range(vk::WHOLE_SIZE)],
            [vk::DescriptorBufferInfo::default().buffer(mb.buffer).offset(0).range(vk::WHOLE_SIZE)],
        ];
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.dset)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        let pipe = match kernel {
            Kernel::Resection => &self.resection,
            Kernel::Essential => &self.essential,
        };
        let n = hyps.len() as u32;
        let gx = n.min(65535);
        let gy = n.div_ceil(65535);
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
            self.device.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            self.device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            self.device.cmd_bind_descriptor_sets(self.cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_layout, 0, &[self.dset], &[]);
            self.device.cmd_dispatch(self.cmd, gx, gy, 1);
            let barrier = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            self.device.cmd_pipeline_barrier(self.cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &barrier, &[], &[]);
            self.device.end_command_buffer(self.cmd)?;
            let cmds = [self.cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            self.device.reset_fences(&[self.fence])?;
            self.device.queue_submit(self.queue, &submit, self.fence)?;
            self.device.wait_for_fences(&[self.fence], true, u64::MAX).context("GPU scoring timed out")?;
        }
        let mut raw = vec![0f32; hyps.len() * 4];
        unsafe {
            let p = self.device.map_memory(ob.memory, 0, out_size, vk::MemoryMapFlags::empty())? as *const u8;
            std::ptr::copy_nonoverlapping(p, raw.as_mut_ptr() as *mut u8, out_size as usize);
            self.device.unmap_memory(ob.memory);
        }
        self.dispatches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.hypotheses.fetch_add(hyps.len() as u64, std::sync::atomic::Ordering::Relaxed);
        self.gpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(raw.chunks_exact(4).map(|c| HypScore { inliers: c[0].round() as u32, cost: c[1] as f64 }).collect())
    }
}

impl Drop for GpuScorer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            let s = self.scratch.get_mut().unwrap();
            for b in [s.hyps.take(), s.corr.take(), s.out.take(), s.meta.take()].into_iter().flatten() {
                self.device.destroy_buffer(b.buffer, None);
                self.device.free_memory(b.memory, None);
            }
            self.device.destroy_fence(self.fence, None);
            for p in [&self.resection, &self.essential] {
                self.device.destroy_pipeline(p.pipeline, None);
                self.device.destroy_shader_module(p.module, None);
            }
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_pipeline_layout(self.pipe_layout, None);
            self.device.destroy_descriptor_set_layout(self.dset_layout, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
            let _ = self.physical;
        }
    }
}
