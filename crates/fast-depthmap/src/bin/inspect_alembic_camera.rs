// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#[path = "../depth_map_core.rs"] mod depth_map_core;
#[path = "../../../shared/ogawa.rs"] mod ogawa;
#[path = "../depth_map_scene.rs"] mod depth_map_scene;

use anyhow::{Context, Result};
use std::path::Path;

fn main() -> Result<()> {
    let path = std::env::args().nth(1).context("usage: inspect-alembic-camera <sfm.abc>")?;
    let scene = depth_map_scene::SceneFile::load_alembic(Path::new(&path))?;
    for view in scene.views.iter().take(2) {
        let camera = view.camera.as_ref().unwrap();
        println!("view={} path={} size={:?}x{:?} fx={} fy={:?} cx={:?} cy={:?} rotation={:?} center={:?}", view.view_id, view.path, view.width.as_ref().and_then(|v| v.value()), view.height.as_ref().and_then(|v| v.value()), camera.fx, camera.fy, camera.cx, camera.cy, camera.rotation, camera.center);
    }
    Ok(())
}
