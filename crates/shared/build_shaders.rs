// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Build script: validates every WGSL compute shader in `shaders/` and compiles it to
//! SPIR-V at build time. The executable embeds the SPIR-V, so a shader error fails the
//! build instead of the Meshroom node.
use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    for entry in fs::read_dir("shaders").expect("shaders directory") {
        let path = entry.expect("shader entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("wgsl") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        let source = fs::read_to_string(&path).expect("read shader");
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}: {}", path.display(), e.emit_to_string(&source)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}: {}", path.display(), e.emit_to_string(&source)));
        let words = naga::back::spv::write_vec(
            &module,
            &info,
            &naga::back::spv::Options::default(),
            Some(&naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() }),
        )
        .unwrap_or_else(|e| panic!("{}: SPIR-V generation failed: {e}", path.display()));
        let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        fs::write(out.join(format!("{name}.spv")), bytes).expect("write SPIR-V");
    }
}
