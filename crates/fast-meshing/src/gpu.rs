// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Minimal Vulkan compute backend for fast_meshing: device-local storage buffers,
//! staging uploads/downloads and compute pipelines with push constants.
//!
//! Device policy as in fast_depthMapEstimation / fast_incrementalSfM: GPU only, discrete GPU preferred, CPU
//! (software) Vulkan devices are skipped unless FAST_VULKAN_ALLOW_CPU_DEVICE=1.
//! FAST_MESHING_GPU_INDEX selects a specific Vulkan device index.

use anyhow::{bail, Context, Result};
use ash::{vk, Entry, Instance};
use std::ffi::{CStr, CString};

pub fn allow_cpu_validation_device() -> bool {
    std::env::var("FAST_VULKAN_ALLOW_CPU_DEVICE").as_deref() == Ok("1")
}

pub struct Buf {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    host: bool,
}

pub struct Pipe {
    module: vk::ShaderModule,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    dset_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    dset: vk::DescriptorSet,
    nbind: u32,
}

pub struct Gpu {
    _entry: Entry,
    instance: Instance,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    pub device_name: String,
    pub max_storage_range: u64,
    pub device_local_bytes: u64,
}

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let entry = unsafe { Entry::load().context("cannot load the Vulkan loader")? };
        let name = CString::new("fast_meshing")?;
        let app = vk::ApplicationInfo::default().application_name(&name).engine_name(&name).api_version(vk::API_VERSION_1_1);
        let instance = crate::vk_platform::create_instance(&entry, &app)?;
        let devices = unsafe { instance.enumerate_physical_devices() }.context("cannot enumerate Vulkan devices")?;
        let wanted: Option<usize> = std::env::var("FAST_MESHING_GPU_INDEX").ok().and_then(|v| v.parse().ok());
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
        let cmd = unsafe {
            device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1))
        }?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        let mut device_local_bytes = 0u64;
        for i in 0..mem_props.memory_heap_count as usize {
            let h = mem_props.memory_heaps[i];
            if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                device_local_bytes = device_local_bytes.max(h.size);
            }
        }
        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            pool,
            cmd,
            fence,
            mem_props,
            device_name,
            max_storage_range: props.limits.max_storage_buffer_range as u64,
            device_local_bytes,
        })
    }

    fn mem_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count)
            .find(|i| bits & (1 << i) != 0 && self.mem_props.memory_types[*i as usize].property_flags.contains(flags))
    }

    /// Storage buffer; `host` = host-visible (staging / small parameter buffers).
    pub fn buffer(&self, size: u64, host: bool) -> Result<Buf> {
        let size = size.max(16).div_ceil(16) * 16;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let buffer = unsafe {
            self.device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE), None)
        }?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let index = if host {
            self.mem_type(req.memory_type_bits, hv | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|| self.mem_type(req.memory_type_bits, hv))
        } else {
            self.mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).or_else(|| self.mem_type(req.memory_type_bits, hv))
        }
        .context("no suitable Vulkan memory type")?;
        let memory = unsafe { self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(index), None) }
            .with_context(|| format!("GPU memory allocation of {:.1} MB failed", size as f64 / 1e6))?;
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }?;
        let host_mapped = self.mem_props.memory_types[index as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        Ok(Buf { buffer, memory, size, host: host_mapped && host })
    }

    pub fn free(&self, b: Buf) {
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    fn submit<F: FnOnce(vk::CommandBuffer)>(&self, record: F) -> Result<()> {
        unsafe {
            self.device.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            record(self.cmd);
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)];
            self.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
            self.device.end_command_buffer(self.cmd)?;
            let cmds = [self.cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            self.device.reset_fences(&[self.fence])?;
            self.device.queue_submit(self.queue, &submit, self.fence)?;
            self.device.wait_for_fences(&[self.fence], true, u64::MAX).context("GPU submission timed out")?;
        }
        Ok(())
    }

    /// Upload bytes into `dst` at byte offset `offset` (through a staging buffer if needed).
    pub fn upload(&self, dst: &Buf, offset: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        if offset + bytes.len() as u64 > dst.size {
            bail!("GPU upload exceeds buffer");
        }
        if dst.host {
            unsafe {
                let p = self.device.map_memory(dst.memory, offset, bytes.len() as u64, vk::MemoryMapFlags::empty())? as *mut u8;
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
                self.device.unmap_memory(dst.memory);
            }
            return Ok(());
        }
        const CHUNK: usize = 64 << 20;
        let stage = self.buffer(bytes.len().min(CHUNK) as u64, true)?;
        let mut done = 0usize;
        while done < bytes.len() {
            let n = (bytes.len() - done).min(CHUNK);
            self.upload(&stage, 0, &bytes[done..done + n])?;
            let region = [vk::BufferCopy::default().src_offset(0).dst_offset(offset + done as u64).size(n as u64)];
            self.submit(|cmd| unsafe { self.device.cmd_copy_buffer(cmd, stage.buffer, dst.buffer, &region) })?;
            done += n;
        }
        self.free(stage);
        Ok(())
    }

    pub fn fill_zero(&self, dst: &Buf) -> Result<()> {
        self.submit(|cmd| unsafe { self.device.cmd_fill_buffer(cmd, dst.buffer, 0, vk::WHOLE_SIZE, 0) })
    }

    pub fn download(&self, src: &Buf, offset: u64, out: &mut [u8]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        if src.host {
            unsafe {
                let p = self.device.map_memory(src.memory, offset, out.len() as u64, vk::MemoryMapFlags::empty())? as *const u8;
                std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len());
                self.device.unmap_memory(src.memory);
            }
            return Ok(());
        }
        const CHUNK: usize = 64 << 20;
        let stage = self.buffer(out.len().min(CHUNK) as u64, true)?;
        let mut done = 0usize;
        while done < out.len() {
            let n = (out.len() - done).min(CHUNK);
            let region = [vk::BufferCopy::default().src_offset(offset + done as u64).dst_offset(0).size(n as u64)];
            self.submit(|cmd| unsafe { self.device.cmd_copy_buffer(cmd, src.buffer, stage.buffer, &region) })?;
            self.download(&stage, 0, &mut out[done..done + n])?;
            done += n;
        }
        self.free(stage);
        Ok(())
    }

    pub fn pipeline(&self, spv: &[u8], nbind: u32, push_bytes: u32) -> Result<Pipe> {
        let d = &self.device;
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..nbind)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dset_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }?;
        let layouts = [dset_layout];
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(push_bytes)];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges), None) }?;
        let words = spv_words(spv);
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }?;
        let entry_name = CString::new("main").unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(&entry_name);
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let pipeline = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }
            .map_err(|(_, e)| e)
            .context("cannot create compute pipeline")?[0];
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(nbind)];
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) }?;
        let dset = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)) }?[0];
        Ok(Pipe { module, pipeline, layout, dset_layout, pool, dset, nbind })
    }

    /// Bind buffers (binding i = bufs[i]) and dispatch `groups` workgroups (split into x/y).
    pub fn dispatch(&self, p: &Pipe, bufs: &[&Buf], push: &[u8], groups: u32) -> Result<()> {
        if bufs.len() as u32 != p.nbind {
            bail!("pipeline binding count mismatch");
        }
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
            bufs.iter().map(|b| [vk::DescriptorBufferInfo::default().buffer(b.buffer).offset(0).range(vk::WHOLE_SIZE)]).collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| vk::WriteDescriptorSet::default().dst_set(p.dset).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(info))
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        let gx = groups.clamp(1, 65535);
        let gy = groups.div_ceil(65535).max(1);
        self.submit(|cmd| unsafe {
            self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            self.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, p.layout, 0, &[p.dset], &[]);
            if !push.is_empty() {
                self.device.cmd_push_constants(cmd, p.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            self.device.cmd_dispatch(cmd, gx, gy, 1);
        })
    }

    pub fn destroy_pipeline(&self, p: Pipe) {
        unsafe {
            self.device.destroy_pipeline(p.pipeline, None);
            self.device.destroy_shader_module(p.module, None);
            self.device.destroy_pipeline_layout(p.layout, None);
            self.device.destroy_descriptor_pool(p.pool, None);
            self.device.destroy_descriptor_set_layout(p.dset_layout, None);
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
