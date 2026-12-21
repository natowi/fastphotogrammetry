// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};

use crate::depth_map_core::PinholeCamera;
use crate::ogawa::{Child, Group, OgawaFile};
use std::collections::HashSet;

#[derive(Debug, Deserialize)]
pub struct SceneFile {
    pub views: Vec<SceneView>,
    #[serde(default)]
    pub landmarks: Vec<[f32; 3]>,
    #[serde(default)]
    pub landmark_views: Vec<Vec<u32>>,
    #[serde(default)]
    pub landmark_observations: Vec<Vec<(u32, [f32; 2])>>,
}

#[derive(Debug, Deserialize)]
pub struct SceneView {
    #[serde(alias = "viewId", alias = "id")]
    pub view_id: String,
    pub path: String,
    pub width: Option<FlexibleU32>,
    pub height: Option<FlexibleU32>,
    pub camera: Option<SceneCamera>,
}

#[derive(Debug, Deserialize)]
pub struct SceneCamera {
    pub fx: f32,
    pub fy: Option<f32>,
    pub cx: Option<f32>,
    pub cy: Option<f32>,
    pub rotation: [f32; 9],
    pub center: [f32; 3],
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum FlexibleU32 { Number(u32), Text(String) }
impl FlexibleU32 { pub fn value(&self) -> Option<u32> { match self { Self::Number(v) => Some(*v), Self::Text(v) => v.parse().ok() } } }

impl SceneFile {
    pub fn load(path: &Path) -> Result<Self> { serde_json::from_slice(&fs::read(path).with_context(|| format!("cannot read scene {}", path.display()))?).context("invalid native depthmap JSON scene") }
    pub fn usable(&self) -> bool { self.views.len() >= 2 && self.views.iter().all(|v| v.camera.is_some()) }

    pub fn load_alembic(path: &Path) -> Result<Self> {
        let archive = OgawaFile::open(path).context("invalid AliceVision Ogawa/Alembic scene")?;
        let mut views = Vec::new();
        let mut landmarks = Vec::new();
        let mut landmark_views = Vec::new();
        let mut landmark_observations = Vec::new();
        collect_alicevision_cameras(&archive, archive.root(), &mut views, &mut landmarks, &mut landmark_views, &mut landmark_observations, &mut HashSet::new())?;
        Ok(Self { views, landmarks, landmark_views, landmark_observations })
    }
}

fn collect_alicevision_cameras<'a>(archive: &'a OgawaFile, group: Group<'a>, views: &mut Vec<SceneView>, landmarks: &mut Vec<[f32; 3]>, landmark_views: &mut Vec<Vec<u32>>, landmark_observations: &mut Vec<Vec<(u32, [f32; 2])>>, visited: &mut HashSet<u64>) -> Result<()> {
    if !visited.insert(group.offset()) { return Ok(()); }
    let children = group.children()?;
    let headers = group.property_headers().unwrap_or_default();
    if headers.iter().any(|header| header.name == "P") && headers.iter().any(|header| header.name == ".pointIds") {
        let visibility = group.children()?.into_iter().filter_map(|child| { let Child::Group(offset) = child else { return None }; let child_group = archive.group(offset); let headers = child_group.property_headers().ok()?; if headers.iter().any(|header| header.name == "mvg_visibilityViewId") { Some(child_group) } else { None } }).next().and_then(|visibility_group| { let ids = visibility_group.array_property("mvg_visibilityViewId").ok().flatten()?.0.chunks_exact(4).map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>(); let sizes = visibility_group.array_property("mvg_visibilitySize").ok().flatten()?.0.chunks_exact(4).map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>(); let positions = visibility_group.array_property("mvg_visibilityFeatPos").ok().flatten().map(|(bytes,_)| bytes.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>()); let mut result = Vec::with_capacity(sizes.len()); let mut obs = Vec::with_capacity(sizes.len()); let mut cursor = 0usize; let mut pos_cursor = 0usize; for size in sizes { let end = cursor.saturating_add(size as usize).min(ids.len()); result.push(ids[cursor..end].to_vec()); let mut current = Vec::new(); for id in &ids[cursor..end] { if let Some(pos) = positions.as_ref().and_then(|p| { let i=pos_cursor; if i+1<p.len() { Some([p[i],p[i+1]]) } else { None } }) { current.push((*id,pos)); } pos_cursor += 2; } obs.push(current); cursor = end; } Some((result,obs)) });
        if let Ok(Some((bytes, _dims))) = group.array_property("P") {
            if bytes.len() % 12 == 0 {
                for (index, xyz) in bytes.chunks_exact(12).enumerate() {
                    // Alembic stores the PointCloud in the graphics frame.
                    // Match the camera importer conversion M=diag(1,-1,-1)
                    // before using the points for SfM depth ranges.
                    let point = [
                        f32::from_le_bytes(xyz[0..4].try_into().unwrap()),
                        -f32::from_le_bytes(xyz[4..8].try_into().unwrap()),
                        -f32::from_le_bytes(xyz[8..12].try_into().unwrap()),
                    ];
                    if point.iter().all(|value| value.is_finite()) { landmarks.push(point); landmark_views.push(visibility.as_ref().map(|v| v.0.get(index).cloned().unwrap_or_default()).unwrap_or_default()); landmark_observations.push(visibility.as_ref().map(|v| v.1.get(index).cloned().unwrap_or_default()).unwrap_or_default()); }
                }
            }
        }
    }
    if let Some(name) = object_name(&group) {
        if name.starts_with("camera_") {
            if let Some(props) = find_property_group(group)? {
                let view_id = scalar_u32(&props, "mvg_viewId").unwrap_or(views.len() as u32);
                let path = scalar_string(&props, "mvg_imagePath").unwrap_or_default();
                let dims = array_u32(&props, "mvg_sensorSizePix").unwrap_or_default();
                let params = array_f64(&props, "mvg_intrinsicParams").unwrap_or_default();
                if !path.is_empty() && dims.len() >= 2 && params.len() >= 4 {
                    let (rotation, center) = find_xform(group).unwrap_or(([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0; 3]));
                    views.push(SceneView {
                        view_id: view_id.to_string(), path,
                        width: Some(FlexibleU32::Number(dims[0])), height: Some(FlexibleU32::Number(dims[1])),
                        camera: Some(SceneCamera { fx: params[0] as f32, fy: Some(params[1] as f32), cx: Some(params[2] as f32), cy: Some(params[3] as f32), rotation, center }),
                    });
                }
            }
        }
    }
    for child in children { if let Child::Group(offset) = child { collect_alicevision_cameras(archive, archive.group(offset), views, landmarks, landmark_views, landmark_observations, visited)?; } }
    Ok(())
}

fn find_property_group<'a>(group: Group<'a>) -> Result<Option<Group<'a>>> {
    if let Ok(headers) = group.property_headers() {
        if headers.iter().any(|header| header.name == "mvg_imagePath") { return Ok(Some(group)); }
    }
    for child in group.children()? { if let Child::Group(offset) = child { if let Some(found) = find_property_group(group.file().group(offset))? { return Ok(Some(found)); } } }
    Ok(None)
}

fn find_xform<'a>(group: Group<'a>) -> Option<([f32; 9], [f32; 3])> {
    if let Ok(headers) = group.property_headers() {
        if headers.iter().any(|header| header.name == ".vals") {
            if let Ok(Some(bytes)) = group.scalar_property(".vals") {
                let values = bytes.chunks_exact(8).map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()) as f32).collect::<Vec<_>>();
                if values.len() >= 16 {
                    // Alembic stores the camera xform in the graphics
                    // convention. This is the same conversion performed by
                    // AliceVision's AlembicImporter for version >= 1.2.3:
                    // R_cv = M * R_graphics^T * M, C_cv = M * t_graphics,
                    // with M = diag(1,-1,-1).
                    // The Alembic graphics transform is converted to the
                    // AliceVision world-to-camera rotation. Keep this in
                    // row-major form: P = K * R * [I|-R*C]. The previous
                    // importer returned the transpose (camera-to-world),
                    // which preserved the center but spatially warped every
                    // projected target sample.
                    let rotation = [
                        values[0], -values[1], -values[2],
                        -values[4], values[5], values[6],
                        -values[8], values[9], values[10],
                    ];
                    let center = [values[12], -values[13], -values[14]];
                    return Some((rotation, center));
                }
            }
        }
    }
    for child in group.children().ok()? { if let Child::Group(offset) = child { if let Some(found) = find_xform(group.file().group(offset)) { return Some(found); } } }
    None
}

fn object_name(group: &Group<'_>) -> Option<String> {
    let children = group.children().ok()?;
    let Child::Data(offset) = children.last().copied()? else { return None };
    let data = group.file().data(offset).ok()?;
    if data.len() < 13 { return None; }
    let size = u32::from_le_bytes(data[0..4].try_into().ok()?) as usize;
    if size == 0 || size + 5 > data.len().saturating_sub(32) { return None; }
    Some(String::from_utf8_lossy(&data[4..4 + size]).into_owned())
}

fn scalar_string(group: &Group<'_>, name: &str) -> Option<String> { group.scalar_property(name).ok().flatten().map(|bytes| String::from_utf8_lossy(bytes).trim_end_matches('\0').to_owned()) }
fn scalar_u32(group: &Group<'_>, name: &str) -> Option<u32> { group.scalar_property(name).ok().flatten().and_then(|bytes| bytes.get(..4).map(|v| u32::from_le_bytes(v.try_into().unwrap()))) }
fn array_u32(group: &Group<'_>, name: &str) -> Option<Vec<u32>> { let (bytes, _) = group.array_property(name).ok().flatten()?; Some(bytes.chunks_exact(4).map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect()) }
fn array_f64(group: &Group<'_>, name: &str) -> Option<Vec<f64>> { let (bytes, _) = group.array_property(name).ok().flatten()?; Some(bytes.chunks_exact(8).map(|v| f64::from_le_bytes(v.try_into().unwrap())).collect()) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn imports_camera_views_from_ogawa() {
        // Optional check against a real Meshroom `sfm.abc`: set FAST_TEST_SFM_ABC to its path.
        let Some(path) = std::env::var_os("FAST_TEST_SFM_ABC").map(std::path::PathBuf::from).filter(|p| p.is_file()) else { return; };
        let scene = SceneFile::load_alembic(&path).unwrap();
        assert!(!scene.views.is_empty());
        assert!(!scene.landmarks.is_empty());
        assert!(scene.views.iter().all(|view| view.camera.is_some()));
    }

}

impl SceneView {
    pub fn image_path(&self, images_folder: Option<&Path>) -> PathBuf {
        let path = PathBuf::from(self.path.replace("\\/", "/"));
        // AliceVision's --imagesFolder is authoritative for dense processing:
        // PrepareDenseScene stores the undistorted/prepared image under the
        // view id (for example 568007421.exr), even when the SfM file keeps an
        // absolute path to the original JPEG.
        if let Some(folder) = images_folder {
            for extension in ["exr", "png", "jpg", "JPG", "tif"] {
                let candidate = folder.join(format!("{}.{}", self.view_id, extension));
                if candidate.is_file() { return candidate; }
            }
            if !path.is_absolute() {
                let candidate = folder.join(&path);
                if candidate.is_file() { return candidate; }
            }
        }
        if path.is_absolute() { path } else { images_folder.map(|p| p.join(&path)).unwrap_or(path) }
    }
    pub fn camera(&self, actual_width: u32, actual_height: u32) -> PinholeCamera {
        let c = self.camera.as_ref().expect("validated scene camera");
        let width = self.width.as_ref().and_then(FlexibleU32::value).unwrap_or(actual_width);
        let height = self.height.as_ref().and_then(FlexibleU32::value).unwrap_or(actual_height);
        let sx = actual_width as f32 / width.max(1) as f32; let sy = actual_height as f32 / height.max(1) as f32;
        // AliceVision's mvg_intrinsicParams stores principal-point offsets
        // relative to the image centre, not absolute pixel coordinates.
        // Convert them to the pixel-space principal point after downscale.
        PinholeCamera { width: actual_width, height: actual_height, fx: c.fx * sx, fy: c.fy.unwrap_or(c.fx) * sy, cx: (width as f32 * 0.5 + c.cx.unwrap_or(0.0)) * sx, cy: (height as f32 * 0.5 + c.cy.unwrap_or(0.0)) * sy, rotation: c.rotation, center: c.center }
    }
}
