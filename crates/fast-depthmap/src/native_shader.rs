// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use anyhow::{Context, Result};

pub const PATCHMATCH_INIT_WGSL: &str = include_str!("../shaders/native_patchmatch_init.wgsl");
pub const PATCHMATCH_PROPAGATE_WGSL: &str = include_str!("../shaders/native_patchmatch_propagate.wgsl");
pub const PATCHMATCH_COST_WGSL: &str = include_str!("../shaders/native_patchmatch_cost.wgsl");
pub const DEPTH_REFINE_WGSL: &str = include_str!("../shaders/native_depth_refine.wgsl");
pub const COST_FUSION_WGSL: &str = include_str!("../shaders/native_cost_fusion.wgsl");

pub fn compile_cost_fusion() -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(COST_FUSION_WGSL).context("invalid cost fusion WGSL")?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).context("cost fusion WGSL validation failed")?;
    naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), Some(&naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() })).context("cost fusion WGSL to SPIR-V conversion failed")
}

pub fn compile_patchmatch_init() -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(PATCHMATCH_INIT_WGSL)
        .context("invalid native PatchMatch initialization WGSL")?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .context("native PatchMatch initialization WGSL validation failed")?;
    naga::back::spv::write_vec(
        &module,
        &info,
        &naga::back::spv::Options::default(),
        Some(&naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: "main".into(),
        }),
    )
    .context("native PatchMatch initialization WGSL to SPIR-V conversion failed")
}

pub fn compile_patchmatch_propagate() -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(PATCHMATCH_PROPAGATE_WGSL)
        .context("invalid native PatchMatch propagation WGSL")?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .context("native PatchMatch propagation WGSL validation failed")?;
    naga::back::spv::write_vec(
        &module,
        &info,
        &naga::back::spv::Options::default(),
        Some(&naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: "main".into(),
        }),
    )
    .context("native PatchMatch propagation WGSL to SPIR-V conversion failed")
}

pub fn compile_patchmatch_cost() -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(PATCHMATCH_COST_WGSL)
        .context("invalid native PatchMatch cost WGSL")?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .context("native PatchMatch cost WGSL validation failed")?;
    naga::back::spv::write_vec(
        &module,
        &info,
        &naga::back::spv::Options::default(),
        Some(&naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: "main".into(),
        }),
    )
    .context("native PatchMatch cost WGSL to SPIR-V conversion failed")
}

pub fn compile_depth_refine() -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(DEPTH_REFINE_WGSL)
        .context("invalid native depth refine WGSL")?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .context("native depth refine WGSL validation failed")?;
    naga::back::spv::write_vec(
        &module,
        &info,
        &naga::back::spv::Options::default(),
        Some(&naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: "main".into(),
        }),
    )
    .context("native depth refine WGSL to SPIR-V conversion failed")
}

#[cfg(test)]
mod tests {
    #[test]
    fn patchmatch_initialization_shader_compiles() {
        super::compile_patchmatch_init().expect("native PatchMatch initialization shader must compile");
    }

    #[test]
    fn patchmatch_propagation_shader_compiles() {
        super::compile_patchmatch_propagate().expect("native PatchMatch propagation shader must compile");
    }

    #[test]
    fn patchmatch_cost_shader_compiles() {
        super::compile_patchmatch_cost().expect("native PatchMatch cost shader must compile");
    }

    #[test]
    fn depth_refine_shader_compiles() {
        super::compile_depth_refine().expect("native depth refine shader must compile");
    }
}
