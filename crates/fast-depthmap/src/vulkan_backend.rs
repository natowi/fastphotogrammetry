// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use anyhow::{bail, Context, Result};
use ash::{vk, Entry, Instance};
use image::{GrayImage, RgbImage};
use std::ffi::{CStr, CString};
use std::ptr;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::depth_map_core::{DepthMapResult, PinholeCamera, PlaneSweepConfig};

#[path = "vulkan_kernels.rs"]
pub mod kernels;

/// Software Vulkan implementations (lavapipe/SwiftShader) are never used in
/// production. They can be enabled explicitly for automated validation of the
/// shaders on machines without a GPU; this is not a fallback path.
pub fn allow_cpu_validation_device() -> bool { std::env::var("FAST_VULKAN_ALLOW_CPU_DEVICE").as_deref() == Ok("1") }

static LAB_CACHE: OnceLock<Mutex<HashMap<usize, Vec<f32>>>> = OnceLock::new();

fn cached_target_lab(image: &RgbImage) -> Vec<f32> {
    let key = image.as_raw().as_ptr() as usize;
    let cache = LAB_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(values) = cache.lock().expect("lab cache poisoned").get(&key) {
        return values.clone();
    }
    let values = image.pixels().flat_map(|pixel| rgb_to_lab(pixel.0).into_iter().map(|v| v / 255.0)).collect::<Vec<_>>();
    cache.lock().expect("lab cache poisoned").insert(key, values.clone());
    values
}

const SHADER: &str = r#"
struct Params { values: array<f32> };
@group(0) @binding(0) var<storage, read> reference: array<f32>;
@group(0) @binding(1) var<storage, read> target_image: array<f32>;
@group(0) @binding(2) var<storage, read_write> costs: array<f32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(4) var<storage, read> p: Params;
@group(0) @binding(5) var<storage, read> depth_planes: array<f32>;
@group(0) @binding(6) var<storage, read> color_images: array<f32>;
fn sample_target(uv:vec2<f32>)->f32{let w=u32(p.values[10]);let h=u32(p.values[11]);let x=clamp(uv.x,0.0,f32(w-1u));let y=clamp(uv.y,0.0,f32(h-1u));let x0=u32(floor(x));let y0=u32(floor(y));let x1=min(x0+1u,w-1u);let y1=min(y0+1u,h-1u);let fx=x-f32(x0);let fy=y-f32(y0);let a=target_image[y0*w+x0];let b=target_image[y0*w+x1];let c=target_image[y1*w+x0];let d=target_image[y1*w+x1];return mix(mix(a,b,fx),mix(c,d,fx),fy);}
fn project(w:vec3<f32>)->vec2<f32>{let q=w-vec3<f32>(p.values[37],p.values[38],p.values[39]);let z=p.values[34]*q.x+p.values[35]*q.y+p.values[36]*q.z;if(z<=0.000001){return vec2<f32>(-1e5,-1e5);}let x=p.values[28]*q.x+p.values[29]*q.y+p.values[30]*q.z;let y=p.values[31]*q.x+p.values[32]*q.y+p.values[33]*q.z;return vec2<f32>(p.values[12]*x/z+p.values[14],p.values[13]*y/z+p.values[15]);}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){let i=id.x;let w=u32(p.values[0]);let h=u32(p.values[1]);let n=u32(p.values[2]);let r=i32(p.values[3]);if(i>=w*h){return;}let x=i%w;let y=i/w;if(x<u32(r)||y<u32(r)||x+u32(r)>=w||y+u32(r)>=h){for(var d=0u;d<n;d=d+1u){costs[i*n+d]=255.0;}return;}let ray=normalize(vec3<f32>((f32(x)-p.values[8])/p.values[6],(f32(y)-p.values[9])/p.values[7],1.0));for(var d=0u;d<n;d=d+1u){let fp=depth_planes[d];let depth=fp/max(ray.z,1e-6);let q=ray*depth;let world=vec3<f32>(p.values[16]*q.x+p.values[19]*q.y+p.values[22]*q.z+p.values[25],p.values[17]*q.x+p.values[20]*q.y+p.values[23]*q.z+p.values[26],p.values[18]*q.x+p.values[21]*q.y+p.values[24]*q.z+p.values[27]);let uv=project(world);if(uv.x<f32(r)||uv.y<f32(r)||uv.x+f32(r)>=p.values[10]||uv.y+f32(r)>=p.values[11]){costs[i*n+d]=255.0;continue;}var sw=0.0;var sr=0.0;var st=0.0;let rc0=color_images[i*3u];let rc1=color_images[i*3u+1u];let rc2=color_images[i*3u+2u];let tcx0=u32(clamp(round(uv.x),0.0,f32(u32(p.values[10])-1u)));let tcy0=u32(clamp(round(uv.y),0.0,f32(u32(p.values[11])-1u)));let tci=(u32(p.values[0])*u32(p.values[1])+tcy0*u32(p.values[10])+tcx0)*3u;let tc0=color_images[tci];let tc1=color_images[tci+1u];let tc2=color_images[tci+2u];for(var dy=-r;dy<=r;dy=dy+1){for(var dx=-r;dx<=r;dx=dx+1){let rx=i32(x)+dx;let ry=i32(y)+dy;if(rx>=0&&ry>=0&&rx<i32(w)&&ry<i32(h)){let rv=reference[u32(ry)*w+u32(rx)];let tv=sample_target(uv+vec2<f32>(f32(dx),f32(dy)));let tx=u32(clamp(round(uv.x)+f32(dx),0.0,f32(u32(p.values[10])-1u)));let ty=u32(clamp(round(uv.y)+f32(dy),0.0,f32(u32(p.values[11])-1u)));let ci=(u32(p.values[0])*u32(p.values[1])+ty*u32(p.values[10])+tx)*3u;let cr0=color_images[u32(ry)*w*3u+u32(rx)*3u];let cr1=color_images[u32(ry)*w*3u+u32(rx)*3u+1u];let cr2=color_images[u32(ry)*w*3u+u32(rx)*3u+2u];let ct0=color_images[ci];let ct1=color_images[ci+1u];let ct2=color_images[ci+2u];let dc=sqrt((cr0-rc0)*(cr0-rc0)+(cr1-rc1)*(cr1-rc1)+(cr2-rc2)*(cr2-rc2))*255.0/5.5+sqrt((ct0-tc0)*(ct0-tc0)+(ct1-tc1)*(ct1-tc1)+(ct2-tc2)*(ct2-tc2))*255.0/5.5;let ww=exp(-dc-sqrt(f32(dx*dx+dy*dy))/8.0);sw=sw+ww;sr=sr+ww*rv;st=st+ww*tv;}}}let mr=sr/max(sw,1e-6);let mt=st/max(sw,1e-6);var num=0.0;var vr=0.0;var vt=0.0;for(var dy=-r;dy<=r;dy=dy+1){for(var dx=-r;dx<=r;dx=dx+1){let rx=i32(x)+dx;let ry=i32(y)+dy;if(rx>=0&&ry>=0&&rx<i32(w)&&ry<i32(h)){let rv=reference[u32(ry)*w+u32(rx)];let tv=sample_target(uv+vec2<f32>(f32(dx),f32(dy)));let tx=u32(clamp(round(uv.x)+f32(dx),0.0,f32(u32(p.values[10])-1u)));let ty=u32(clamp(round(uv.y)+f32(dy),0.0,f32(u32(p.values[11])-1u)));let ci=(u32(p.values[0])*u32(p.values[1])+ty*u32(p.values[10])+tx)*3u;let cr0=color_images[u32(ry)*w*3u+u32(rx)*3u];let cr1=color_images[u32(ry)*w*3u+u32(rx)*3u+1u];let cr2=color_images[u32(ry)*w*3u+u32(rx)*3u+2u];let ct0=color_images[ci];let ct1=color_images[ci+1u];let ct2=color_images[ci+2u];let dc=sqrt((cr0-rc0)*(cr0-rc0)+(cr1-rc1)*(cr1-rc1)+(cr2-rc2)*(cr2-rc2))*255.0/5.5+sqrt((ct0-tc0)*(ct0-tc0)+(ct1-tc1)*(ct1-tc1)+(ct2-tc2)*(ct2-tc2))*255.0/5.5;let ww=exp(-dc-sqrt(f32(dx*dx+dy*dy))/8.0);let aa=rv-mr;let bb=tv-mt;num=num+ww*aa*bb;vr=vr+ww*aa*aa;vt=vt+ww*bb*bb;}}}if(vr<=1e-6||vt<=1e-6){costs[i*n+d]=255.0;}else{costs[i*n+d]=(1.0-num/sqrt(vr*vt))*255.0;}}}
"#;

// Geometry-faithful grayscale kernel.  This is kept separate from the
// historical shader above while it is validated, so the implementation can
// be switched atomically without changing the descriptor ABI.  Every patch
// sample is generated in 3D and projected independently into both cameras,
// matching AliceVision's computeRotCSEpip/compNCCby3Dpts structure.
const SHADER_3D: &str = include_str!("../shaders/native_cost_legacy.wgsl");

#[derive(Debug, Clone)]
pub struct VulkanDeviceInfo {
    pub index: usize,
    pub name: String,
    pub discrete: bool,
    pub integrated: bool,
    pub compute_family: u32,
}

pub struct VulkanPlaneSweep { _entry: Entry, instance: Instance, physical_device: vk::PhysicalDevice, device: ash::Device, queue: vk::Queue, queue_family: u32, command_pool: vk::CommandPool, command_pool_mutex: Mutex<()>, flight_pools: Mutex<Vec<vk::CommandPool>>, persistent_targets: Mutex<HashMap<usize, BufferResource>>, queue_submit_mutex: Mutex<()>, shader_module: vk::ShaderModule, descriptor_layout: vk::DescriptorSetLayout, pipeline_layout: vk::PipelineLayout, pipeline: vk::Pipeline, fusion_shader_module: vk::ShaderModule, fusion_descriptor_layout: vk::DescriptorSetLayout, fusion_pipeline_layout: vk::PipelineLayout, fusion_pipeline: vk::Pipeline, kernels: kernels::GpuKernels, max_storage_buffer_range: u64, gpu_wait_ns: std::sync::atomic::AtomicU64, textures: Mutex<kernels::TextureCache>, last_step: Mutex<String>, pooled: Mutex<HashMap<&'static str, (BufferResource, Option<BufferResource>)>>, device_name: String, microtile_width: Option<usize>, scratch: Mutex<Vec<PairResources>> }
#[derive(Clone, Copy)]
struct BufferResource { buffer: vk::Buffer, memory: vk::DeviceMemory, size: u64 }
struct PairResources { storage: Vec<BufferResource>, staging: Vec<BufferResource>, active_lengths: [u64; 7] }

impl VulkanPlaneSweep {
    /// Wait until the queue signals completion.  A long-running compute
    /// dispatch is valid and must not be confused with a device failure, so
    /// there is deliberately no wall-clock timeout here.  Vulkan reports an
    /// actual queue/device failure through get_fence_status itself.
    fn wait_for_fence(&self, fence: vk::Fence) -> Result<()> {
        // Block in the driver with a short, repeated timeout instead of
        // sleeping between status polls (polling adds latency to every
        // submission, and there are hundreds per view).
        // There is still no overall wall-clock limit: VK_TIMEOUT only means
        // "not yet", real failures (DEVICE_LOST) are reported.
        let started = std::time::Instant::now();
        loop {
            match unsafe { self.device.wait_for_fences(&[fence], true, 20_000_000) } {
                Ok(()) => { self.gpu_wait_ns.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); return Ok(()); }
                Err(vk::Result::TIMEOUT) => continue,
                Err(error) => bail!("Vulkan fence failed: {error:?}"),
            }
        }
    }

    /// Total time spent waiting for GPU work (seconds); used for the
    /// host/GPU split in the timing log.
    pub fn take_gpu_wait_secs(&self) -> f64 { self.gpu_wait_ns.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9 }

    pub fn enumerate_devices() -> Result<Vec<VulkanDeviceInfo>> {
        let entry = unsafe { Entry::load().context("cannot load Vulkan loader")? };
        let name = CString::new("fast_depthMapEstimation")?;
        let app = vk::ApplicationInfo::default().application_name(&name).engine_name(&name).api_version(vk::API_VERSION_1_1);
        let instance = crate::vk_platform::create_instance(&entry, &app)?;
        let devices = unsafe { instance.enumerate_physical_devices() }.context("cannot enumerate Vulkan devices")?;
        let mut result = Vec::new();
        for (index, device) in devices.iter().enumerate() {
            let properties = unsafe { instance.get_physical_device_properties(*device) };
            if properties.device_type == vk::PhysicalDeviceType::CPU && !allow_cpu_validation_device() { continue; }
            let family = unsafe { instance.get_physical_device_queue_family_properties(*device) }.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE));
            if let Some(compute_family) = family {
                let device_name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }.to_string_lossy().into_owned();
                result.push(VulkanDeviceInfo {
                    index,
                    name: device_name,
                    discrete: properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
                    integrated: properties.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
                    compute_family: compute_family as u32,
                });
            }
        }
        unsafe { instance.destroy_instance(None); }
        // Validation hook (lavapipe only): expose the single software device
        // twice so the multi-device scheduler can be exercised without GPUs.
        if allow_cpu_validation_device() && std::env::var("FAST_DEPTHMAP_TEST_DUPLICATE_DEVICES").as_deref() == Ok("1") {
            if let Some(first) = result.first().cloned() { result.push(VulkanDeviceInfo { name: format!("{} (validation copy)", first.name), ..first }); }
        }
        result.sort_by_key(|device| (!device.discrete, !device.integrated, device.index));
        Ok(result)
    }

    pub fn new() -> Result<Self> {
        let wanted = std::env::var("FAST_DEPTHMAP_VULKAN_DEVICE").ok().and_then(|v| v.parse::<usize>().ok());
        Self::new_for_device(wanted)
    }

    pub fn new_for_device(wanted: Option<usize>) -> Result<Self> {
        let entry = unsafe { Entry::load().context("cannot load Vulkan loader")? };
        let name = CString::new("fast_depthMapEstimation")?;
        let app = vk::ApplicationInfo::default().application_name(&name).engine_name(&name).api_version(vk::API_VERSION_1_1);
        let instance = crate::vk_platform::create_instance(&entry, &app)?;
        let devices = unsafe { instance.enumerate_physical_devices() }.context("cannot enumerate Vulkan devices")?;
        let mut selected: Option<(vk::PhysicalDevice, u32, bool)> = None;
        for (index, device) in devices.iter().enumerate() {
            let properties = unsafe { instance.get_physical_device_properties(*device) };
            if properties.device_type == vk::PhysicalDeviceType::CPU && !allow_cpu_validation_device() { continue; }
            let family = unsafe { instance.get_physical_device_queue_family_properties(*device) }.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE));
            if let Some(family) = family {
                let discrete = properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
                let choose = match wanted { Some(w) => w == index, None => selected.is_none() || (discrete && !selected.unwrap().2) };
                if choose { selected = Some((*device, family as u32, discrete)); }
            }
        }
        let (physical_device, family, _) = selected.context("no Vulkan compute device available")?;
        let properties = unsafe { instance.get_physical_device_properties(physical_device) };
        let device_name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }.to_string_lossy().into_owned();
        let priority = [1.0];
        let queue_info = vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priority);
        let device = crate::vk_platform::create_device(&instance, physical_device, std::slice::from_ref(&queue_info))?;
        let queue = unsafe { device.get_device_queue(family, 0) };
        let command_pool = unsafe { device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }?;
        // Persistent pipeline cache: driver-compiled pipelines are
        // reused across worker starts.  A corrupt or foreign cache file is
        // ignored by the driver (header check) and simply rewritten.
        let cache_path = std::env::temp_dir().join("fast_depthmap").join(format!("pipelines_{:04x}_{:04x}_{:08x}.bin", properties.vendor_id, properties.device_id, properties.driver_version));
        let cache_data = std::fs::read(&cache_path).unwrap_or_default();
        let pipeline_cache = unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&cache_data), None) }
            .or_else(|_| unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) })?;
        let code = kernels::spirv_words(kernels::spirv!("native_cost_legacy"));
        let shader_module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }?;
        let bindings = (0..7).map(|binding| vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect::<Vec<_>>();
        let descriptor_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }?;
        let pipeline_layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&descriptor_layout)), None) }?;
        let entry_name = CString::new("main")?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader_module).name(&entry_name);
        let pipeline = unsafe { device.create_compute_pipelines(pipeline_cache, std::slice::from_ref(&vk::ComputePipelineCreateInfo::default().stage(stage).layout(pipeline_layout)), None) }.map_err(|(_, error)| anyhow::anyhow!("pipeline: {error:?}"))?[0];
        let fusion_code = kernels::spirv_words(kernels::spirv!("native_cost_fusion"));
        let fusion_shader_module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fusion_code), None) }?;
        let fusion_bindings = (0..6).map(|binding| vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect::<Vec<_>>();
        let fusion_descriptor_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&fusion_bindings), None) }?;
        let fusion_pipeline_layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&fusion_descriptor_layout)), None) }?;
        let fusion_stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(fusion_shader_module).name(&entry_name);
        let fusion_pipeline = unsafe { device.create_compute_pipelines(pipeline_cache, std::slice::from_ref(&vk::ComputePipelineCreateInfo::default().stage(fusion_stage).layout(fusion_pipeline_layout)), None) }.map_err(|(_, error)| anyhow::anyhow!("cost fusion pipeline: {error:?}"))?[0];
        let kernels = kernels::GpuKernels::new(&device, pipeline_cache)?;
        if let Ok(data) = unsafe { device.get_pipeline_cache_data(pipeline_cache) } {
            if data != cache_data { if let Some(dir) = cache_path.parent() { let _ = std::fs::create_dir_all(dir); } let tmp = cache_path.with_extension(format!("tmp{}", std::process::id())); if std::fs::write(&tmp, &data).is_ok() { let _ = std::fs::rename(&tmp, &cache_path); } }
        }
        unsafe { device.destroy_pipeline_cache(pipeline_cache, None); }
        trace!("GPU SGM/refine/filter pipelines ready");
        let microtile_width = std::env::var("FAST_DEPTHMAP_MICROTILE_WIDTH").ok().and_then(|value| value.parse::<usize>().ok()).filter(|value| [64, 96, 128, 160, 192, 256].contains(value));
        Ok(Self { _entry: entry, instance, physical_device, device, queue, queue_family: family, command_pool, command_pool_mutex: Mutex::new(()), flight_pools: Mutex::new(Vec::new()), persistent_targets: Mutex::new(HashMap::new()), queue_submit_mutex: Mutex::new(()), shader_module, descriptor_layout, pipeline_layout, pipeline, fusion_shader_module, fusion_descriptor_layout, fusion_pipeline_layout, fusion_pipeline, kernels, max_storage_buffer_range: properties.limits.max_storage_buffer_range as u64, gpu_wait_ns: std::sync::atomic::AtomicU64::new(0), textures: Mutex::new(kernels::TextureCache::default()), last_step: Mutex::new(String::from("device created")), pooled: Mutex::new(HashMap::new()), device_name, microtile_width, scratch: Mutex::new(Vec::new()) })
    }

    pub fn device_name(&self) -> &str { &self.device_name }

    /// Upload one full target image once per worker. This method is called
    /// before the scoped Microtile threads are started, so the cache is never
    /// populated concurrently with compute submissions.
    fn ensure_persistent_target(&self, key: usize, values: &[f32]) -> Result<()> {
        if self.persistent_targets.lock().expect("Vulkan target cache poisoned").get(&key).is_some() { return Ok(()); }
        let storage = self.buffer((values.len().max(1) * 4) as u64, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let staging = self.buffer((values.len().max(1) * 4) as u64, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        self.upload(&staging, values)?;
        let _pool_guard = self.command_pool_mutex.lock().expect("Vulkan command pool poisoned");
        let command = unsafe { self.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.command_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }?[0];
        unsafe {
            self.device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
            self.device.cmd_copy_buffer(command, staging.buffer, storage.buffer, &[vk::BufferCopy::default().size(storage.size)]);
            let barrier = [vk::BufferMemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ).buffer(storage.buffer).size(vk::WHOLE_SIZE)];
            self.device.cmd_pipeline_barrier(command, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &barrier, &[]);
            self.device.end_command_buffer(command)?;
        }
        let fence = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let submit = { let _queue_guard = self.queue_submit_mutex.lock().expect("Vulkan queue poisoned"); unsafe { self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&command))], fence) } };
        let completed = submit.is_ok() && self.wait_for_fence(fence).is_ok();
        unsafe { self.device.destroy_fence(fence, None); self.device.free_command_buffers(self.command_pool, &[command]); }
        if !completed { self.destroy_buffer(storage); self.destroy_buffer(staging); bail!("persistent target upload did not complete"); }
        self.destroy_buffer(staging);
        self.persistent_targets.lock().expect("Vulkan target cache poisoned").insert(key, storage);
        Ok(())
    }

    /// Run a small, representative tiled SGM workload. This is deliberately
    /// called from a short-lived probe process: a Windows driver reset can
    /// invalidate the logical device, so the parent must be able to discard
    /// the process and retry with a smaller tile without losing the job.
    pub fn probe_microtile(&self, width: usize, planes: usize, target_count: usize, repetitions: usize) -> Result<()> {
        let image_width = (width as u32).max(64);
        // One complete microtile per probe is sufficient. Keeping this at
        // 64 rows avoids turning calibration into a miniature full render.
        let image_height = 64u32;
        let reference = GrayImage::from_fn(image_width, image_height, |x, y| image::Luma([((x + y) & 255) as u8]));
        let reference_color = RgbImage::from_fn(image_width, image_height, |x, y| {
            let v = ((x.wrapping_mul(3) + y.wrapping_mul(5)) & 255) as u8;
            image::Rgb([v, v.saturating_add(17), v.saturating_sub(11)])
        });
        let target_gray = GrayImage::from_fn(image_width, image_height, |x, y| image::Luma([((x.wrapping_add(y).wrapping_mul(2)) & 255) as u8]));
        let target_color = RgbImage::from_fn(image_width, image_height, |x, y| {
            let v = ((x.wrapping_mul(7) + y.wrapping_mul(2)) & 255) as u8;
            image::Rgb([v, v.saturating_add(9), v.saturating_sub(5)])
        });
        let camera = PinholeCamera::identity(image_width, image_height, image_width as f32 * 0.9);
        let depth_planes: &'static [f32] = Box::leak((0..planes.max(2)).map(|index| 0.5 + index as f32 * 0.01).collect::<Vec<_>>().into_boxed_slice());
        let config = PlaneSweepConfig { min_depth: depth_planes[0], max_depth: *depth_planes.last().unwrap(), planes: depth_planes.len(), patch_radius: 4, depth_planes: Some(depth_planes), output_roi: None };
        let mut targets = Vec::with_capacity(target_count.max(1));
        for _ in 0..target_count.max(1) { targets.push((&target_gray, camera, Some((&reference_color, &target_color)))); }
        for _ in 0..repetitions.max(1) {
            // This is intentionally one direct cost-volume submission. The
            // production tiler is not part of the preflight: its border
            // handling would turn a small synthetic image into hundreds of
            // tiny dispatches and make calibration meaningless.
            let _ = self.estimate_camera_pairs_single(&reference, &targets, camera, config.clone())?;
        }
        Ok(())
    }

    pub fn estimate_camera_pair(&self, reference: &GrayImage, target: &GrayImage, reference_camera: PinholeCamera, target_camera: PinholeCamera, config: PlaneSweepConfig) -> Result<DepthMapResult> { self.estimate_camera_pairs(reference, &[(target, target_camera, None)], reference_camera, config)?.into_iter().next().context("empty Vulkan result") }
    pub fn estimate_camera_pair_rgb(&self, reference: &GrayImage, target: &GrayImage, reference_color: &RgbImage, target_color: &RgbImage, reference_camera: PinholeCamera, target_camera: PinholeCamera, config: PlaneSweepConfig) -> Result<DepthMapResult> { self.estimate_camera_pairs(reference, &[(target, target_camera, Some((reference_color, target_color)))], reference_camera, config)?.into_iter().next().context("empty Vulkan result") }

    /// Run matching, cost fusion and SGM independently for each image tile.
    /// AliceVision keeps the similarity volume tile-local; returning a full
    /// cost volume here would both lose that behavior and make the 1500-plane
    /// graph exceed host/VRAM limits.
    pub fn estimate_tiled_sgm_rgb(&self, reference: &GrayImage, targets: &[(&GrayImage, PinholeCamera, Option<(&RgbImage, &RgbImage)>)], reference_camera: PinholeCamera, config: PlaneSweepConfig, landmarks: &[[f32; 3]], landmark_views: &[Vec<u32>], landmark_observations: &[Vec<(u32, [f32; 2])>], reference_view_id: u32, target_view_ids: &[u32], observation_scale: f32, epipolar_step: f32, process_scale: f32, tile_buffer_width: u32, tile_buffer_height: u32, tile_padding: u32, sgm_params: crate::sgm::SgmParams) -> Result<DepthMapResult> {
        if targets.is_empty() { return Err(anyhow::anyhow!("no target cameras for tiled SGM")); }
        // Dispatch tiles are intentionally small for watchdog safety, but
        // AliceVision's SfM depth list is defined on the logical tile (the
        // default tile buffer is 1024x1024).  Keep those two coordinate
        // systems separate so small GPU tiles do not lose their SfM seeds.
        let full_w = reference.width();
        let full_h = reference.height();
        // Tile ROIs are defined by AliceVision in the prepared/output image
        // space.  The SGM image may already be reduced by scale*stepXY, so
        // deriving the tile grid from `full_w/full_h` would collapse the
        // graph's 3x2 tiles into one tile.  Keep the output-space grid and
        // map its ROI origins back to the processing raster below.
        let process_scale = process_scale.max(1.0);
        let process_scale_i = process_scale.round().max(1.0) as u32;
        let tile_space_w = (full_w as f32 * process_scale).round() as u32;
        let tile_space_h = (full_h as f32 * process_scale).round() as u32;
        // Reproduce mvsUtils::getTileRoiList in the processed-image
        // coordinate system.  Dispatch tiles remain small, but SfM seeds
        // and epipolar depth lists use the AliceVision logical ROI.
        let effective_w = tile_buffer_width.saturating_sub(2 * tile_padding).max(1);
        let effective_h = tile_buffer_height.saturating_sub(2 * tile_padding).max(1);
        let tiles_x = (tile_space_w + effective_w - 1) / effective_w;
        let tiles_y = (tile_space_h + effective_h - 1) / effective_h;
        let logical_w_base = (tile_space_w + tiles_x - 1) / tiles_x;
        let logical_h_base = (tile_space_h + tiles_y - 1) / tiles_y;
        let logical_padding_w = tile_padding.min(tile_space_w);
        let logical_padding_h = tile_padding.min(tile_space_h);
        // The logical tile is the SGM boundary.  Cost-volume dispatches may
        // be split further for a watchdog-safe GPU launch, but the result
        // must not be optimized independently for every micro-dispatch.
        let logical_sgm_tile_w = ((logical_w_base + process_scale_i - 1) / process_scale_i).max(1);
        let logical_sgm_tile_h = ((logical_h_base + process_scale_i - 1) / process_scale_i).max(1);
        let (sgm_tile_w, sgm_tile_h) = (logical_sgm_tile_w, logical_sgm_tile_h);
        // maxStorageBufferRange is respected per tile below (SGM bands), using
        // the actual plane count of the tile instead of sgmMaxDepths.
        let volume_limit = self.max_storage_buffer_range.min(std::env::var("FAST_DEPTHMAP_SGM_MAX_VOLUME_MB").ok().and_then(|v| v.parse::<u64>().ok()).map(|mb| mb << 20).unwrap_or(u64::MAX));
        let full_count = (full_w * full_h) as usize;
        let mut output = DepthMapResult { width: full_w, height: full_h, depth: vec![0.0; full_count], similarity: vec![1.0; full_count], cost_volume: None, cost_planes: 0 };
        let guidance = reference.as_raw().iter().map(|v| *v as f32 / 255.0).collect::<Vec<_>>();
        let color_guidance = targets.iter().find_map(|(_, _, colors)| colors.map(|(reference_color, _)| reference_color));
        // Target images are reused by every microtile of this reference
        // view. Convert the luma buffers once so each dispatch only uploads
        // the small reference crop and its output volume.
        // GPU-resident path (textures, cost volume, fusion and SGM stay on the
        // device).  The microtile/host-merge path is kept only for A/B
        // validation (FAST_DEPTHMAP_LEGACY_COST=1).
        let legacy = std::env::var("FAST_DEPTHMAP_LEGACY_COST").as_deref() == Ok("1");
        let resident = if legacy { None } else {
            let reference_rgb = targets.first().and_then(|(_, _, colors)| colors.map(|(r, _)| r));
            let resident_targets = targets.iter().enumerate().map(|(i, (luma, camera, colors))| kernels::ResidentTarget { id: target_view_ids.get(i).copied().unwrap_or(u32::MAX - i as u32), luma, rgb: colors.map(|(_, t)| t), camera: *camera }).collect::<Vec<_>>();
            Some(self.prepare_resident_view(reference_view_id, reference, reference_rgb, &reference_camera, &resident_targets)?)
        };
        let resident_budget = { let base_w = self.microtile_width.unwrap_or(if self.device_name.to_ascii_lowercase().contains("nvidia") { 128 } else { 256 }) as u64; base_w * 64 * 1500 };
        let target_luma_cache = if legacy { targets.iter().map(|(image, _, _)| image.as_raw().iter().map(|v| *v as f32 / 255.0).collect::<Vec<_>>()).collect::<Vec<_>>() } else { Vec::new() };
        for (index, (image, _, _)) in targets.iter().enumerate().filter(|_| legacy) {
            self.ensure_persistent_target(image.as_raw().as_ptr() as usize, &target_luma_cache[index])?;
        }
        let result = (|| -> Result<()> {
        // Keep one SGM tile in flight while the main thread prepares and
        // submits the next GPU tile.  The capacity is deliberately one:
        // larger queues would retain several large cost volumes and increase
        // memory pressure without improving the single-GPU queue's throughput.
        for y0 in (0..full_h).step_by(sgm_tile_h as usize) {
            for x0 in (0..full_w).step_by(sgm_tile_w as usize) {
                let tw = (full_w - x0).min(sgm_tile_w);
                let th = (full_h - y0).min(sgm_tile_h);
                let tile_camera = PinholeCamera { width: tw, height: th, cx: reference_camera.cx - x0 as f32, cy: reference_camera.cy - y0 as f32, ..reference_camera };
                let tile_target_cameras = targets.iter().map(|(_, camera, _)| *camera).collect::<Vec<_>>();
                let output_x = x0.saturating_mul(process_scale_i);
                let output_y = y0.saturating_mul(process_scale_i);
                let depth_x0_space = (output_x / logical_w_base) * logical_w_base;
                let depth_y0_space = (output_y / logical_h_base) * logical_h_base;
                let depth_x0 = depth_x0_space / process_scale_i;
                let depth_y0 = depth_y0_space / process_scale_i;
                let logical_width_space = (tile_space_w - depth_x0_space).min(logical_w_base + logical_padding_w);
                let logical_height_space = (tile_space_h - depth_y0_space).min(logical_h_base + logical_padding_h);
                let logical_width = (logical_width_space + process_scale_i - 1) / process_scale_i;
                let logical_height = (logical_height_space + process_scale_i - 1) / process_scale_i;
                let logical_camera = PinholeCamera {
                    width: logical_width,
                    height: logical_height,
                    cx: reference_camera.cx - depth_x0 as f32,
                    cy: reference_camera.cy - depth_y0 as f32,
                    ..reference_camera
                };
                let tile_planes: &'static [f32] = Box::leak(crate::sgm::build_depth_planes_alicevision_tile(&logical_camera, &tile_target_cameras, landmarks, landmark_views, landmark_observations, reference_view_id, target_view_ids, observation_scale, epipolar_step, (depth_x0, depth_y0), config.min_depth, config.max_depth, config.planes).into_boxed_slice());
                let tile_min_depth = tile_planes.first().copied().unwrap_or(config.min_depth);
                let tile_max_depth = tile_planes.last().copied().unwrap_or(config.max_depth);
                trace!("tile ({x0},{y0}) {tw}x{th}: depth list [{tile_min_depth:.3}, {tile_max_depth:.3}]");
                let tile_plane_count = tile_planes.len().max(1);
                let tile_config = PlaneSweepConfig { min_depth: tile_min_depth, max_depth: tile_max_depth, planes: tile_plane_count, depth_planes: Some(tile_planes), ..config };
                if let Some(view) = resident.as_ref() {
                    if (tw as u64) * (th as u64) * (tile_plane_count as u64) * 4 <= volume_limit {
                        let sgm_started = std::time::Instant::now();
                        let (tile_result, stats) = self.resident_tile(view, x0, y0, tw, th, tile_planes, &tile_camera, config.patch_radius, sgm_params, (sgm_params.filter_x, sgm_params.filter_y), kernels::sgm_select_options(), resident_budget)
                            .with_context(|| format!("GPU-resident SGM failed for tile ({x0},{y0}) {tw}x{th}x{tile_plane_count} on {}", self.device_name))?;
                        trace!("GPU-resident tile ({x0},{y0}) {tw}x{th}x{tile_plane_count}: {:.3}s, valid={} boundary_rejected={}", sgm_started.elapsed().as_secs_f64(), stats.valid, stats.rejected_a);
                        copy_tile_result(&mut output, &tile_result, x0, y0);
                        continue;
                    }
                }
                // AliceVision keeps the best and second-best similarity per
                // depth plane over all target cameras.  The second volume is
                // the input to SGM (uninitialized entries are replaced by
                // the best volume), which is deliberately different from a
                // simple minimum fusion.
                let mut best = vec![255.0f32; (tw * th) as usize * tile_plane_count];
                let mut second = vec![255.0f32; (tw * th) as usize * tile_plane_count];
                // Split only the unary-cost generation.  Submit all target
                // cameras for one microtile together; queue_wait_idle is
                // performed once per microtile rather than once per pair.
                // Keep individual dispatches below the Windows watchdog while
                // retaining the logical tile as the SGM boundary.  The
                // reusable Vulkan scratch pool makes these submissions cheap
                // without reintroducing the old per-dispatch SGM seams.
                // NVIDIA is more sensitive to the resident 1500-plane
                // volume size on this WDDM setup. Keep its large dispatches
                // at 128x64; Intel has enough headroom for 256x64.
                let nvidia_device = self.device_name.to_ascii_lowercase().contains("nvidia");
                // Watchdog budget: the per-dispatch work that was validated on
                // both GPUs is (microtile width x 64 px x 1500 planes).  With
                // the natural (much shorter) depth list the same budget covers
                // far more pixels, so the microtile grows instead of issuing
                // many tiny submissions.
                let base_w = self.microtile_width.unwrap_or(if nvidia_device { 128 } else { 256 });
                let budget_px = ((base_w * 64 * 1500) / tile_plane_count.max(1)).max(base_w * 64);
                let mut micro_w = (tw as usize).min(base_w).max(1);
                let mut micro_h = (budget_px / micro_w).min(th as usize).max(1);
                if micro_h >= th as usize { micro_w = (budget_px / micro_h).min(tw as usize).max(1); micro_h = th as usize; }
                // Each in-flight submission owns a separate command pool.
                // Keep the queue bounded to avoid excessive VRAM pressure;
                // the value remains overrideable for diagnostics.
                let in_flight = std::env::var("FAST_DEPTHMAP_TILE_IN_FLIGHT").ok().and_then(|value| value.parse::<usize>().ok()).unwrap_or(3).clamp(1, 3);
                let target_luma_cache_ref = &target_luma_cache;
                std::thread::scope(|scope| -> Result<()> {
                    let mut pending_gpu = Vec::new();
                    for my in (0..th).step_by(micro_h) {
                        for mx in (0..tw).step_by(micro_w) {
                            let mw = (tw - mx).min(micro_w as u32);
                            let mh = (th - my).min(micro_h as u32);
                            let gx = x0 + mx;
                            let gy = y0 + my;
                            let halo = config.patch_radius.saturating_add(2);
                            let sx = gx.saturating_sub(halo);
                            let sy = gy.saturating_sub(halo);
                            let ex = (gx + mw + halo).min(full_w);
                            let ey = (gy + mh + halo).min(full_h);
                            let match_w = ex - sx;
                            let match_h = ey - sy;
                            let left = gx - sx;
                            let top = gy - sy;
                            let micro_ref = image::imageops::crop_imm(reference, sx, sy, match_w, match_h).to_image();
                            let micro_camera = PinholeCamera { width: match_w, height: match_h, cx: reference_camera.cx - sx as f32, cy: reference_camera.cy - sy as f32, ..reference_camera };
                            let mut color_crops = Vec::with_capacity(targets.len());
                            for &(_, _, colors) in targets {
                                color_crops.push(colors.map(|(ref_color, _)| image::imageops::crop_imm(ref_color, sx, sy, match_w, match_h).to_image()));
                            }
                            let target_specs = targets.iter().map(|&(target, target_camera, colors)| (target, target_camera, colors.map(|(_, target_color)| target_color))).collect::<Vec<_>>();
                            let handle = scope.spawn(move || -> Result<Vec<DepthMapResult>> {
                                let mut micro_targets = Vec::with_capacity(target_specs.len());
                                for (target_index, &(target, target_camera, target_color)) in target_specs.iter().enumerate() {
                                    let micro_colors = color_crops[target_index].as_ref().map(|ref_color| (ref_color, target_color.unwrap()));
                                    micro_targets.push((target, target_camera, micro_colors));
                                }
                                let micro_config = PlaneSweepConfig { output_roi: Some([left, top, left + mw, top + mh]), ..tile_config };
                                self.estimate_camera_pairs_single_cached(&micro_ref, &micro_targets, micro_camera, micro_config, Some(target_luma_cache_ref), true)
                            });
                            pending_gpu.push((handle, (mx as usize, my as usize, mw as usize, mh as usize, left as usize, top as usize, match_w as usize)));
                            if pending_gpu.len() >= in_flight {
                                let (handle, meta) = pending_gpu.remove(0);
                                let results = handle.join().map_err(|_| anyhow::anyhow!("GPU tile worker panicked"))??;
                                merge_microtile_results(&mut best, &mut second, tw as usize, tile_plane_count, meta, &results)?;
                            }
                        }
                    }
                    for (handle, meta) in pending_gpu {
                        let results = handle.join().map_err(|_| anyhow::anyhow!("GPU tile worker panicked"))??;
                        merge_microtile_results(&mut best, &mut second, tw as usize, tile_plane_count, meta, &results)?;
                    }
                    Ok(())
                })?;
                let fused = best.iter().zip(second.iter()).map(|(&first, &second)| if second < 255.0 { second } else { first }).collect::<Vec<_>>();
                let tile_guidance = if let Some(color_image) = color_guidance {
                    let mut values = Vec::with_capacity((tw * th * 3) as usize);
                    for ty in 0..th as usize {
                        for tx in 0..tw as usize {
                            values.extend(crate::sgm::rgb_to_lab_unit(color_image.get_pixel(x0 + tx as u32, y0 + ty as u32).0));
                        }
                    }
                    values
                } else {
                    (0..th as usize).flat_map(|ty| {
                        let row = &guidance[(y0 as usize + ty) * full_w as usize + x0 as usize..(y0 as usize + ty) * full_w as usize + x0 as usize + tw as usize];
                        row.iter().copied()
                    }).collect::<Vec<_>>()
                };
                drop(best);
                drop(second);
                // SGM aggregation and best-depth retrieval run on the GPU.
                // Only the depth/similarity tile is read back; the former CPU
                // aggregation (and its stale-path scan order bug) is gone.
                let owned_planes;
                let tile_planes: &[f32] = match tile_config.depth_planes { Some(values) if values.len() == tile_plane_count => values, _ => { owned_planes = crate::sgm::build_depth_planes(&tile_camera, tile_config.min_depth, tile_config.max_depth, tile_plane_count); &owned_planes } };
                let sgm_started = std::time::Instant::now();
                let n = tile_plane_count;
                let guide_channels = if tile_guidance.len() == (tw * th) as usize * 3 { 3usize } else { 1 };
                let rows_per_band = ((volume_limit / ((tw as u64) * (n as u64) * 4)).max(1) as u32).min(th);
                if rows_per_band < th { eprintln!("[fast_depthMapEstimation][info] SGM tile ({x0},{y0}) split into bands of {rows_per_band} rows (maxStorageBufferRange {} MiB)", volume_limit >> 20); }
                let mut valid = 0u32; let mut boundary = 0u32; let mut ambiguous = 0u32;
                let mut r0 = 0u32;
                while r0 < th {
                    let rows = rows_per_band.min(th - r0);
                    let band_cost = &fused[(r0 * tw) as usize * n..((r0 + rows) * tw) as usize * n];
                    let band_guide = &tile_guidance[(r0 * tw) as usize * guide_channels..((r0 + rows) * tw) as usize * guide_channels];
                    let band_camera = PinholeCamera { height: rows, cy: tile_camera.cy - r0 as f32, ..tile_camera };
                    let (band_result, stats) = self.sgm_select_gpu(band_cost, band_guide, tw, rows, n, tile_planes, &band_camera, sgm_params, (sgm_params.filter_x, sgm_params.filter_y), kernels::sgm_select_options())
                        .with_context(|| format!("GPU SGM failed for tile ({x0},{}) {tw}x{rows}x{n} on {}", y0 + r0, self.device_name))?;
                    valid += stats.valid; boundary += stats.rejected_a; ambiguous += stats.rejected_b;
                    copy_tile_result(&mut output, &band_result, x0, y0 + r0);
                    r0 += rows;
                }
                drop(fused);
                trace!("GPU SGM tile ({x0},{y0}) {tw}x{th}x{n}: {:.3}s, valid={valid} boundary_rejected={boundary} ambiguous_rejected={ambiguous}", sgm_started.elapsed().as_secs_f64());
            }
        }
        Ok(())
        })();
        if let Some(view) = resident { self.release_resident_view(view); }
        result?;
        Ok(output)
    }

    pub fn estimate_camera_pairs(&self, reference: &GrayImage, targets: &[(&GrayImage, PinholeCamera, Option<(&RgbImage, &RgbImage)>)], reference_camera: PinholeCamera, config: PlaneSweepConfig) -> Result<Vec<DepthMapResult>> {
        // A full-resolution dispatch with the default patch and 128 planes
        // exceeds watchdog/VRAM limits on mobile and workstation GPUs.  Run
        // the same kernel over cropped reference tiles and stitch only the
        // cost volume on the host.  Camera principal points are translated
        // into tile coordinates, so the projected 3D geometry is unchanged.
        let pixels = (reference.width() as usize) * (reference.height() as usize);
        if pixels > 256 * 128 {
            return self.estimate_camera_pairs_tiled(reference, targets, reference_camera, config);
        }
        self.estimate_camera_pairs_single(reference, targets, reference_camera, config)
    }

    fn estimate_camera_pairs_tiled(&self, reference: &GrayImage, targets: &[(&GrayImage, PinholeCamera, Option<(&RgbImage, &RgbImage)>)], reference_camera: PinholeCamera, config: PlaneSweepConfig) -> Result<Vec<DepthMapResult>> {
        // Keep each dispatch comfortably below Windows' GPU watchdog and bound
        // the temporary cost volume to a few MiB even at the largest depth count.
        const TILE_W: u32 = 512;
        const TILE_H: u32 = 256;
        let full_w = reference.width();
        let full_h = reference.height();
        let full_count = (full_w * full_h) as usize;
        let mut stitched = targets.iter().map(|_| DepthMapResult {
            width: full_w, height: full_h, depth: vec![0.0; full_count], similarity: vec![0.0; full_count],
            cost_volume: Some(vec![255.0; full_count * config.planes]), cost_planes: config.planes,
        }).collect::<Vec<_>>();
        for y0 in (0..full_h).step_by(TILE_H as usize) {
            for x0 in (0..full_w).step_by(TILE_W as usize) {
                let tw = (full_w - x0).min(TILE_W); let th = (full_h - y0).min(TILE_H);
                let tile_ref = image::imageops::crop_imm(reference, x0, y0, tw, th).to_image();
                let tile_camera = PinholeCamera { width: tw, height: th, cx: reference_camera.cx - x0 as f32, cy: reference_camera.cy - y0 as f32, ..reference_camera };
                for (target_index, &(target, target_camera, colors)) in targets.iter().enumerate() {
                    let tile_color = colors.map(|(ref_color, _)| image::imageops::crop_imm(ref_color, x0, y0, tw, th).to_image());
                    let tile_colors = tile_color.as_ref().map(|ref_color| (ref_color, colors.unwrap().1));
                    let tile_target = [(target, target_camera, tile_colors)];
                    let result = self.estimate_camera_pairs_single(&tile_ref, &tile_target, tile_camera, config)?.into_iter().next().context("empty tiled Vulkan result")?;
                    let src = result.cost_volume.as_ref().context("tiled Vulkan result has no cost volume")?;
                    let dst = stitched[target_index].cost_volume.as_mut().unwrap();
                    for ty in 0..th as usize { for tx in 0..tw as usize {
                        let src_pixel = ty * tw as usize + tx; let dst_pixel = (y0 as usize + ty) * full_w as usize + x0 as usize + tx;
                        dst[dst_pixel * config.planes..(dst_pixel + 1) * config.planes].copy_from_slice(&src[src_pixel * config.planes..(src_pixel + 1) * config.planes]);
                    }}
                }
            }
        }
        Ok(stitched)
    }

    fn estimate_camera_pairs_single(&self, reference: &GrayImage, targets: &[(&GrayImage, PinholeCamera, Option<(&RgbImage, &RgbImage)>)], reference_camera: PinholeCamera, config: PlaneSweepConfig) -> Result<Vec<DepthMapResult>> {
        self.estimate_camera_pairs_single_cached(reference, targets, reference_camera, config, None, false)
    }

    fn estimate_camera_pairs_single_cached(&self, reference: &GrayImage, targets: &[(&GrayImage, PinholeCamera, Option<(&RgbImage, &RgbImage)>)], reference_camera: PinholeCamera, config: PlaneSweepConfig, target_luma_cache: Option<&[Vec<f32>]>, gpu_fusion: bool) -> Result<Vec<DepthMapResult>> {
        if targets.is_empty() { return Ok(Vec::new()); }
        trace!("Vulkan dispatch prepare: {}x{}x{} for {} target(s)", reference.width(), reference.height(), config.planes, targets.len());
        // This function is called with watchdog-sized tiles (128x64).  The
        // old 128-plane limit was inherited from the full-image path and
        // caused a 1500-plane graph to be split into twelve submissions per
        // camera and tile.  A complete tile volume is bounded and fits in
        // ordinary workstation VRAM, so keep the tile atomic and let the
        // caller's tile size—not an arbitrary plane chunk—bound memory.
        const MAX_PLANES: usize = 2048;
        if config.planes > MAX_PLANES {
            let last = config.planes - 1;
            let mut chunks = (0..targets.len()).map(|_| Vec::new()).collect::<Vec<Vec<DepthMapResult>>>();
            let mut start = 0;
            while start <= last {
                let end = (start + MAX_PLANES - 1).min(last);
                let mut chunk_config = config;
                if let Some(full) = config.depth_planes { chunk_config.min_depth = full[start]; chunk_config.max_depth = full[end]; chunk_config.depth_planes = Some(&full[start..=end]); }
                else { chunk_config.min_depth = config.min_depth + (config.max_depth - config.min_depth) * start as f32 / last as f32; chunk_config.max_depth = config.min_depth + (config.max_depth - config.min_depth) * end as f32 / last as f32; }
                chunk_config.planes = end - start + 1;
                for (index, result) in self.estimate_camera_pairs_single_cached(reference, targets, reference_camera, chunk_config, target_luma_cache, gpu_fusion)?.into_iter().enumerate() { chunks[index].push(result); }
                if end == last { break; }
                start = end;
            }
            return chunks.into_iter().map(|parts| {
                let count = (reference.width() * reference.height()) as usize;
                let mut full = vec![255.0f32; count * config.planes];
                let mut offset = 0;
                for (chunk_index, part) in parts.into_iter().enumerate() {
                    if let Some(costs) = part.cost_volume { let skip = if chunk_index == 0 { 0 } else { 1 }; for pixel in 0..count { for plane in skip..part.cost_planes { let dst = pixel * config.planes + offset + plane; if dst < full.len() { full[dst] = costs[pixel * part.cost_planes + plane]; } } } offset += part.cost_planes - skip; }
                }
                Ok(DepthMapResult { width: reference.width(), height: reference.height(), depth: vec![0.0; count], similarity: vec![0.0; count], cost_volume: Some(full), cost_planes: config.planes })
            }).collect();
        }
        let count = (reference.width() * reference.height()) as usize;
        let generated;
        let depth_planes = match config.depth_planes { Some(values) if values.len() == config.planes => values, _ => { generated = crate::sgm::build_depth_planes(&reference_camera, config.min_depth, config.max_depth, config.planes); &generated } };
        let reference_data = reference.as_raw().iter().map(|v| *v as f32 / 255.0).collect::<Vec<_>>();
        let mut jobs = Vec::new();
        for (target_index, &(target, target_camera, colors)) in targets.iter().enumerate() {
            trace!("Vulkan resources: target {}/{}", target_index + 1, targets.len());
            if reference.dimensions() != (reference_camera.width, reference_camera.height) || target.dimensions() != (target_camera.width, target_camera.height) { bail!("image and camera dimensions differ"); }
            let mut params = vec![0.0f32; 45];
            params[0] = reference.width() as f32; params[1] = reference.height() as f32; params[2] = config.planes as f32; params[3] = config.patch_radius as f32; params[4] = config.min_depth; params[5] = config.max_depth; params[6] = reference_camera.fx; params[7] = reference_camera.fy; params[8] = reference_camera.cx; params[9] = reference_camera.cy; params[10] = target.width() as f32; params[11] = target.height() as f32; params[12] = target_camera.fx; params[13] = target_camera.fy; params[14] = target_camera.cx; params[15] = target_camera.cy; params[16..25].copy_from_slice(&reference_camera.rotation); params[25..28].copy_from_slice(&reference_camera.center); params[28..37].copy_from_slice(&target_camera.rotation); params[37..40].copy_from_slice(&target_camera.center); params[40] = if colors.is_some() { 1.0 } else { 0.0 }; let roi = config.output_roi.unwrap_or([0, 0, reference.width(), reference.height()]); params[41] = roi[0] as f32; params[42] = roi[1] as f32; params[43] = roi[2] as f32; params[44] = roi[3] as f32;
            let generated_target_data;
            let target_data: &[f32] = if let Some(cache) = target_luma_cache.and_then(|cache| cache.get(target_index)) {
                cache.as_slice()
            } else {
                generated_target_data = target.as_raw().iter().map(|v| *v as f32 / 255.0).collect::<Vec<_>>();
                generated_target_data.as_slice()
            };
            let color_data = colors.map(|(reference_color, target_color)| {
                let mut values = Vec::with_capacity(count * 6);
                for pixel in reference_color.pixels() { values.extend(rgb_to_lab(pixel.0).into_iter().map(|v| v / 255.0)); }
                // Target images are reused for every microtile. Cache their
                // Lab conversion; recomputing a complete image for every
                // Vulkan submission otherwise dominates the stitcher's time.
                values.extend(cached_target_lab(target_color));
                values
            }).unwrap_or_else(|| {
                // A grayscale job must use AliceVision's plain luma/NCC
                // path.  Supplying replicated luma as RGB would accidentally
                // activate the Lab/color support weighting in the shader and
                // changes the cost function even though no color image was
                // requested.  The shader only reads this buffer for the
                // optional color weighting, so zeros disable that term.
                vec![0.0; count * 6]
            });
            let lengths = [reference_data.len(), target_data.len(), count * config.planes, count, params.len(), depth_planes.len(), color_data.len()];
            let resources = self.acquire_pair_resources(&lengths)?;
            trace!("Vulkan resources ready: target {}", target_index + 1);
            self.upload(&resources.staging[0], &reference_data)?; self.upload(&resources.staging[1], target_data)?; self.upload(&resources.staging[4], &params)?; self.upload(&resources.staging[5], depth_planes)?; self.upload(&resources.staging[6], &color_data)?;
            jobs.push(resources);
        }
        let fusion_enabled = gpu_fusion && targets.len() >= 2 && targets.len() <= 4;
        let mut fusion_storage = None;
        let mut fusion_staging = None;
        let mut fusion_params_storage = None;
        let mut fusion_params_staging = None;
        if fusion_enabled {
            let bytes = (count * config.planes * 4).max(4) as u64;
            fusion_storage = Some(self.buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::DEVICE_LOCAL)?);
            fusion_staging = Some(self.buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?);
            fusion_params_storage = Some(self.buffer(12, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::DEVICE_LOCAL)?);
            fusion_params_staging = Some(self.buffer(12, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?);
            self.upload(fusion_params_staging.as_ref().unwrap(), &[count as f32, config.planes as f32, targets.len() as f32])?;
        }
        let descriptor_count = jobs.len() * 7 + if fusion_enabled { 6 } else { 0 };
        let pool_size = vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(descriptor_count as u32);
        let pool = unsafe { self.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets((jobs.len() + if fusion_enabled { 1 } else { 0 }) as u32).pool_sizes(std::slice::from_ref(&pool_size)), None) }?;
        let mut layouts = vec![self.descriptor_layout; jobs.len()];
        if fusion_enabled { layouts.push(self.fusion_descriptor_layout); }
        let sets = unsafe { self.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)) }?;
        let isolated_flight = std::env::var("FAST_DEPTHMAP_TILE_IN_FLIGHT").ok().and_then(|value| value.parse::<usize>().ok()).unwrap_or(3) > 1;
        let flight_pool = if isolated_flight { Some(self.acquire_flight_pool()?) } else { None };
        let active_pool = flight_pool.unwrap_or(self.command_pool);
        let mut command_buffers = Vec::new();
        for (job_index, (job, &set)) in jobs.iter().zip(&sets).enumerate() {
            let persistent_target = self.persistent_targets.lock().expect("Vulkan target cache poisoned").get(&(targets[job_index].0.as_raw().as_ptr() as usize)).copied();
            let infos = (0..7).map(|index| { let buffer = if index == 1 { persistent_target.unwrap_or(job.storage[1]) } else { job.storage[index] }; vk::DescriptorBufferInfo::default().buffer(buffer.buffer).range(vk::WHOLE_SIZE) }).collect::<Vec<_>>();
            let writes = (0..7).map(|binding| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&infos[binding as usize]))).collect::<Vec<_>>();
            unsafe { self.device.update_descriptor_sets(&writes, &[]); }
            let command = if isolated_flight {
                unsafe { self.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(active_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }?[0]
            } else {
                let _command_pool_guard = self.command_pool_mutex.lock().expect("Vulkan command pool poisoned");
                let command = unsafe { self.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(active_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }?[0];
                drop(_command_pool_guard);
                command
            };
            unsafe {
                self.device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
                for index in [0usize, 4, 5, 6] { self.device.cmd_copy_buffer(command, job.staging[index].buffer, job.storage[index].buffer, &[vk::BufferCopy::default().size(job.active_lengths[index])]); }
                if persistent_target.is_none() { self.device.cmd_copy_buffer(command, job.staging[1].buffer, job.storage[1].buffer, &[vk::BufferCopy::default().size(job.active_lengths[1])]); }
                let barriers = (0..7).filter(|index| *index != 2 && *index != 3 && (persistent_target.is_some() || *index != 1)).map(|index| vk::BufferMemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ).buffer(job.storage[index].buffer).size(vk::WHOLE_SIZE)).collect::<Vec<_>>();
                self.device.cmd_pipeline_barrier(command, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &barriers, &[]);
                self.device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, self.pipeline); self.device.cmd_bind_descriptor_sets(command, vk::PipelineBindPoint::COMPUTE, self.pipeline_layout, 0, &[set], &[]); self.device.cmd_dispatch(command, ((count as u32) + 63) / 64, 1, 1);
                let barrier = [vk::BufferMemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(if fusion_enabled { vk::AccessFlags::SHADER_READ } else { vk::AccessFlags::TRANSFER_READ }).buffer(job.storage[2].buffer).size(vk::WHOLE_SIZE)];
                self.device.cmd_pipeline_barrier(command, vk::PipelineStageFlags::COMPUTE_SHADER, if fusion_enabled { vk::PipelineStageFlags::COMPUTE_SHADER } else { vk::PipelineStageFlags::TRANSFER }, vk::DependencyFlags::empty(), &[], &barrier, &[]);
                if !fusion_enabled { self.device.cmd_copy_buffer(command, job.storage[2].buffer, job.staging[2].buffer, &[vk::BufferCopy::default().size(job.active_lengths[2])]); }
                self.device.end_command_buffer(command)?;
            }
            command_buffers.push(command);
        }
        if fusion_enabled {
            let fusion_set = sets[jobs.len()];
            let mut fusion_infos = Vec::with_capacity(6);
            for index in 0..4 { let source = jobs[index.min(jobs.len() - 1)].storage[2]; fusion_infos.push(vk::DescriptorBufferInfo::default().buffer(source.buffer).range(vk::WHOLE_SIZE)); }
            fusion_infos.push(vk::DescriptorBufferInfo::default().buffer(fusion_storage.as_ref().unwrap().buffer).range(vk::WHOLE_SIZE));
            fusion_infos.push(vk::DescriptorBufferInfo::default().buffer(fusion_params_storage.as_ref().unwrap().buffer).range(vk::WHOLE_SIZE));
            let writes = (0..6).map(|binding| vk::WriteDescriptorSet::default().dst_set(fusion_set).dst_binding(binding).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&fusion_infos[binding as usize]))).collect::<Vec<_>>();
            unsafe { self.device.update_descriptor_sets(&writes, &[]); }
            let command = if isolated_flight { unsafe { self.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(active_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }?[0] } else { let _guard = self.command_pool_mutex.lock().expect("Vulkan command pool poisoned"); let value = unsafe { self.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(active_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }?[0]; drop(_guard); value };
            unsafe {
                self.device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
                self.device.cmd_copy_buffer(command, fusion_params_staging.as_ref().unwrap().buffer, fusion_params_storage.as_ref().unwrap().buffer, &[vk::BufferCopy::default().size(12)]);
                let params_barrier = [vk::BufferMemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ).buffer(fusion_params_storage.as_ref().unwrap().buffer).size(vk::WHOLE_SIZE)];
                self.device.cmd_pipeline_barrier(command, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &params_barrier, &[]);
                self.device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, self.fusion_pipeline);
                self.device.cmd_bind_descriptor_sets(command, vk::PipelineBindPoint::COMPUTE, self.fusion_pipeline_layout, 0, &[fusion_set], &[]);
                self.device.cmd_dispatch(command, (((count * config.planes) as u32) + 63) / 64, 1, 1);
                let output_barrier = [vk::BufferMemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ).buffer(fusion_storage.as_ref().unwrap().buffer).size(vk::WHOLE_SIZE)];
                self.device.cmd_pipeline_barrier(command, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &output_barrier, &[]);
                self.device.cmd_copy_buffer(command, fusion_storage.as_ref().unwrap().buffer, fusion_staging.as_ref().unwrap().buffer, &[vk::BufferCopy::default().size((count * config.planes * 4) as u64)]);
                self.device.end_command_buffer(command)?;
            }
            command_buffers.push(command);
        }
        trace!("Vulkan queue submit: {} command buffer(s)", command_buffers.len());
        let fence = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let _queue_guard = self.queue_submit_mutex.lock().expect("Vulkan queue poisoned");
        let submit_result = unsafe { self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&command_buffers)], fence) };
        drop(_queue_guard);
        let wait_result = if submit_result.is_ok() {
            // Poll fence status instead of calling wait_for_fences/queue_wait_idle:
            // several WDDM drivers have been observed to block those calls
            // indefinitely after a lost Vulkan queue.  get_fence_status is a
            // non-blocking query and lets us report the failure to the caller.
            self.wait_for_fence(fence).map_err(|_| vk::Result::ERROR_DEVICE_LOST)
        } else {
            submit_result
        };
        unsafe { self.device.destroy_fence(fence, None); }
        if let Err(error) = wait_result {
            if isolated_flight {
                unsafe { self.device.free_command_buffers(active_pool, &command_buffers); }
                self.release_flight_pool(active_pool);
            } else {
                let _command_pool_guard = self.command_pool_mutex.lock().expect("Vulkan command pool poisoned");
                unsafe { self.device.free_command_buffers(active_pool, &command_buffers); }
                drop(_command_pool_guard);
            }
            unsafe { self.device.destroy_descriptor_pool(pool, None); }
            for job in jobs { self.recycle_pair_resources(job); }
            bail!("Vulkan compute submission did not complete: {error:?}");
        }
        trace!("Vulkan dispatch complete");
        if fusion_enabled {
            let fusion_command = command_buffers.pop().unwrap();
            if isolated_flight { unsafe { self.device.free_command_buffers(active_pool, &[fusion_command]); } } else { let _command_pool_guard = self.command_pool_mutex.lock().expect("Vulkan command pool poisoned"); unsafe { self.device.free_command_buffers(active_pool, &[fusion_command]); } drop(_command_pool_guard); }
            let costs = self.download(fusion_staging.as_ref().unwrap(), count * config.planes)?;
            for (index, job) in jobs.into_iter().enumerate() {
                if isolated_flight { unsafe { self.device.free_command_buffers(active_pool, &[command_buffers[index]]); } } else { let _command_pool_guard = self.command_pool_mutex.lock().expect("Vulkan command pool poisoned"); unsafe { self.device.free_command_buffers(active_pool, &[command_buffers[index]]); } drop(_command_pool_guard); }
                self.recycle_pair_resources(job);
            }
            unsafe { self.device.destroy_descriptor_pool(pool, None); }
            self.destroy_buffer(fusion_storage.take().unwrap());
            self.destroy_buffer(fusion_staging.take().unwrap());
            self.destroy_buffer(fusion_params_storage.take().unwrap());
            self.destroy_buffer(fusion_params_staging.take().unwrap());
            if isolated_flight { self.release_flight_pool(active_pool); }
            return Ok(vec![DepthMapResult { width: reference.width(), height: reference.height(), depth: vec![0.0; count], similarity: vec![0.0; count], cost_volume: Some(costs), cost_planes: config.planes }]);
        }
        let mut output = Vec::new();
        for (index, job) in jobs.into_iter().enumerate() { let costs = self.download(&job.staging[2], count * config.planes)?; if isolated_flight { unsafe { self.device.free_command_buffers(active_pool, &[command_buffers[index]]); } } else { let _command_pool_guard = self.command_pool_mutex.lock().expect("Vulkan command pool poisoned"); unsafe { self.device.free_command_buffers(active_pool, &[command_buffers[index]]); } drop(_command_pool_guard); } output.push(DepthMapResult { width: reference.width(), height: reference.height(), depth: vec![0.0; count], similarity: vec![0.0; count], cost_volume: Some(costs), cost_planes: config.planes }); self.recycle_pair_resources(job); }
        unsafe { self.device.destroy_descriptor_pool(pool, None); }
        if isolated_flight { self.release_flight_pool(active_pool); }
        Ok(output)
    }

    fn acquire_flight_pool(&self) -> Result<vk::CommandPool> {
        if let Some(pool) = self.flight_pools.lock().expect("Vulkan flight pool poisoned").pop() { return Ok(pool); }
        Ok(unsafe { self.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)? })
    }

    fn release_flight_pool(&self, pool: vk::CommandPool) {
        self.flight_pools.lock().expect("Vulkan flight pool poisoned").push(pool);
    }

    fn acquire_pair_resources(&self, lengths: &[usize; 7]) -> Result<PairResources> {
        let active_lengths = lengths.map(|length| (length as u64 * 4).max(4));
        let mut pool = self.scratch.lock().expect("Vulkan scratch pool poisoned");
        if let Some(index) = pool.iter().position(|resources| resources.storage.len() == 7 && resources.staging.len() == 7 && resources.storage.iter().zip(resources.staging.iter()).zip(active_lengths.iter()).all(|((storage, staging), length)| storage.size >= *length && staging.size >= *length)) {
            let mut resources = pool.swap_remove(index);
            drop(pool);
            resources.active_lengths = active_lengths;
            return Ok(resources);
        }
        drop(pool);
        let mut storage = Vec::with_capacity(7); let mut staging = Vec::with_capacity(7);
        for length in lengths { let bytes = (*length * 4) as u64; storage.push(self.buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::DEVICE_LOCAL)?); staging.push(self.buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?); }
        Ok(PairResources { storage, staging, active_lengths })
    }
    fn recycle_pair_resources(&self, resources: PairResources) { self.scratch.lock().expect("Vulkan scratch pool poisoned").push(resources); }
    fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, properties: vk::MemoryPropertyFlags) -> Result<BufferResource> { let buffer = unsafe { self.device.create_buffer(&vk::BufferCreateInfo::default().size(size.max(4)).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE), None) }?; let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) }; let memory = unsafe { self.instance.get_physical_device_memory_properties(self.physical_device) }; let index = (0..memory.memory_type_count).find(|i| requirements.memory_type_bits & (1 << i) != 0 && memory.memory_types[*i as usize].property_flags.contains(properties)).context("no Vulkan memory type")?; let allocation = unsafe { self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(requirements.size).memory_type_index(index), None) }?; unsafe { self.device.bind_buffer_memory(buffer, allocation, 0) }?; Ok(BufferResource { buffer, memory: allocation, size: size.max(4) }) }
    fn upload(&self, buffer: &BufferResource, values: &[f32]) -> Result<()> { self.upload_bytes(buffer, bytemuck_like_f32_bytes(values)) }
    fn upload_bytes(&self, buffer: &BufferResource, bytes: &[u8]) -> Result<()> { if bytes.len() as u64 > buffer.size { bail!("Vulkan upload exceeds buffer size"); } unsafe { let ptr = self.device.map_memory(buffer.memory, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())? as *mut u8; ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()); self.device.unmap_memory(buffer.memory); } Ok(()) }
    fn download(&self, buffer: &BufferResource, count: usize) -> Result<Vec<f32>> { let mut values = vec![0.0f32; count]; unsafe { let ptr = self.device.map_memory(buffer.memory, 0, (count * 4) as u64, vk::MemoryMapFlags::empty())? as *const u8; ptr::copy_nonoverlapping(ptr, values.as_mut_ptr() as *mut u8, count * 4); self.device.unmap_memory(buffer.memory); } Ok(values) }
    fn download_bytes(&self, buffer: &BufferResource, count: usize) -> Result<Vec<u8>> { let mut values = vec![0u8; count]; unsafe { let ptr = self.device.map_memory(buffer.memory, 0, count as u64, vk::MemoryMapFlags::empty())? as *const u8; ptr::copy_nonoverlapping(ptr, values.as_mut_ptr(), count); self.device.unmap_memory(buffer.memory); } Ok(values) }
    fn destroy_buffer(&self, resource: BufferResource) { unsafe { self.device.destroy_buffer(resource.buffer, None); self.device.free_memory(resource.memory, None); } }
    fn destroy(&self, resources: PairResources) { for resource in resources.storage.into_iter().chain(resources.staging) { unsafe { self.device.destroy_buffer(resource.buffer, None); self.device.free_memory(resource.memory, None); } } }
}

fn merge_microtile_results(best: &mut [f32], second: &mut [f32], tile_width: usize, planes: usize, meta: (usize, usize, usize, usize, usize, usize, usize), results: &[DepthMapResult]) -> Result<()> {
    let (mx, my, mw, mh, left, top, match_width) = meta;
    for result in results {
        let costs = result.cost_volume.as_ref().context("tiled Vulkan result has no cost volume")?;
        for ty in 0..mh {
            for tx in 0..mw {
                let dst_base = (((my + ty) * tile_width) + mx + tx) * planes;
                let src_base = ((ty + top) * match_width + tx + left) * planes;
                for plane in 0..planes {
                    let best_cost = &mut best[dst_base + plane];
                    let second_cost = &mut second[dst_base + plane];
                    let value = costs[src_base + plane];
                    if value < *best_cost { *second_cost = *best_cost; *best_cost = value; }
                    else if value < *second_cost { *second_cost = value; }
                }
            }
        }
    }
    Ok(())
}

fn copy_tile_result(output: &mut DepthMapResult, tile_result: &DepthMapResult, x0: u32, y0: u32) {
    let full_w = output.width as usize;
    let tw = tile_result.width as usize;
    let th = tile_result.height as usize;
    for ty in 0..th {
        for tx in 0..tw {
            let src = ty * tw + tx;
            let dst = (y0 as usize + ty) * full_w + x0 as usize + tx;
            output.depth[dst] = tile_result.depth[src];
            output.similarity[dst] = tile_result.similarity[src];
        }
    }
}

impl Drop for VulkanPlaneSweep { fn drop(&mut self) { unsafe { let _ = self.device.device_wait_idle(); let cached = self.scratch.get_mut().map(std::mem::take).unwrap_or_default(); for resources in cached { self.destroy(resources); } self.destroy_pooled(); self.destroy_textures(); self.kernels.destroy(&self.device); self.device.destroy_pipeline(self.pipeline, None); self.device.destroy_pipeline_layout(self.pipeline_layout, None); self.device.destroy_descriptor_set_layout(self.descriptor_layout, None); self.device.destroy_shader_module(self.shader_module, None); self.device.destroy_command_pool(self.command_pool, None); self.device.destroy_device(None); self.instance.destroy_instance(None); } } }

fn rgb_to_lab(rgb: [u8; 3]) -> [f32; 3] {
    let convert = |v: u8| { let x = v as f32 / 255.0; if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) } };
    let r = convert(rgb[0]); let g = convert(rgb[1]); let b = convert(rgb[2]);
    let x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;
    let f = |v: f32| { if v > 216.0 / 24389.0 { v.cbrt() } else { (24389.0 / 27.0 * v + 16.0) / 116.0 } };
    let fx = f(x / 0.95047); let fy = f(y); let fz = f(z / 1.08883);
    [((116.0 * fy - 16.0) * 2.55), (500.0 * (fx - fy) * 2.55), (200.0 * (fy - fz) * 2.55)]
}

fn bytemuck_like_u32_bytes(values: &[u32]) -> &[u8] { unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) } }
fn bytemuck_like_f32_bytes(values: &[f32]) -> &[u8] { unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) } }

fn compile_shader() -> Result<Vec<u32>> { let module = naga::front::wgsl::parse_str(SHADER_3D).context("invalid Vulkan WGSL shader")?; let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).context("Vulkan WGSL validation failed")?; naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), Some(&naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() })).context("WGSL to SPIR-V conversion failed") }
