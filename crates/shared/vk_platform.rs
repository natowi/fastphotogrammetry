// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Platform specifics of Vulkan instance and device creation.
//!
//! On macOS Vulkan is provided by MoltenVK, a Vulkan portability implementation: the instance
//! has to be created with `VK_KHR_portability_enumeration` (otherwise the loader lists no
//! device), and a device that exposes `VK_KHR_portability_subset` has to enable it.
//! On Windows and Linux no extension is added.

use anyhow::{Context, Result};
use ash::{vk, Entry, Instance};
use std::ffi::{c_char, CStr};

const PORTABILITY_ENUMERATION: &CStr = c"VK_KHR_portability_enumeration";
const PORTABILITY_SUBSET: &CStr = c"VK_KHR_portability_subset";

/// Creates the Vulkan instance for `app`, enabling portability enumeration where required.
pub fn create_instance(entry: &Entry, app: &vk::ApplicationInfo) -> Result<Instance> {
    let mut extensions: Vec<*const c_char> = Vec::new();
    let mut flags = vk::InstanceCreateFlags::empty();
    if cfg!(target_os = "macos") {
        let available = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        if available.iter().any(|e| e.extension_name_as_c_str() == Ok(PORTABILITY_ENUMERATION)) {
            extensions.push(PORTABILITY_ENUMERATION.as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
    }
    let info = vk::InstanceCreateInfo::default().application_info(app).enabled_extension_names(&extensions).flags(flags);
    unsafe { entry.create_instance(&info, None) }.context("cannot create Vulkan instance")
}

/// Creates a logical device with the given queues, enabling the portability subset where required.
pub fn create_device(instance: &Instance, physical: vk::PhysicalDevice, queues: &[vk::DeviceQueueCreateInfo]) -> Result<ash::Device> {
    let mut extensions: Vec<*const c_char> = Vec::new();
    if cfg!(target_os = "macos") {
        let available = unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
        if available.iter().any(|e| e.extension_name_as_c_str() == Ok(PORTABILITY_SUBSET)) {
            extensions.push(PORTABILITY_SUBSET.as_ptr());
        }
    }
    let info = vk::DeviceCreateInfo::default().queue_create_infos(queues).enabled_extension_names(&extensions);
    unsafe { instance.create_device(physical, &info, None) }.context("cannot create Vulkan device")
}
