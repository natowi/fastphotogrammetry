// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! SfMData -> Alembic, same object/property layout as AliceVision 3.3 AlembicExporter
//! (sfm.abc = ALL, cloud_and_poses.abc = VIEWS|EXTRINSICS|INTRINSICS|STRUCTURE).

use crate::alembic::*;
use crate::camera::{Intrinsic, Model};
use crate::io::{Landmark, SfmInput};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

pub struct ExportPose {
    pub r: [[f64; 3]; 3],
    pub center: [f64; 3],
}

pub struct AbcContent<'a> {
    pub input: &'a SfmInput,
    pub intrinsics: &'a [Intrinsic],
    pub poses: &'a HashMap<usize, ExportPose>,
    pub resection_ids: &'a HashMap<usize, u32>,
    pub landmarks: &'a [Landmark],
    pub desc_types: &'a [String],
    pub features_folders: &'a [String],
    pub matches_folders: &'a [String],
}

pub fn describer_enum(name: &str) -> u32 {
    match name {
        "sift" => 10,
        "sift_float" => 11,
        "sift_upright" => 12,
        "dspsift" => 13,
        "akaze" => 20,
        "akaze_liop" => 21,
        "akaze_mldb" => 22,
        "cctag3" => 30,
        "cctag4" => 31,
        "sift_ocv" => 40,
        "akaze_ocv" => 41,
        "tag16h5" => 50,
        _ => 0,
    }
}

fn jstr(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(b)) => b.to_string(),
        _ => String::new(),
    }
}
fn jbool(v: Option<&Value>, d: bool) -> bool {
    match v {
        Some(Value::String(s)) => matches!(s.to_ascii_lowercase().as_str(), "true" | "1"),
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
        _ => d,
    }
}
fn jf64(v: Option<&Value>, d: f64) -> f64 {
    match v {
        Some(Value::String(s)) => s.trim().parse().unwrap_or(d),
        Some(Value::Number(n)) => n.as_f64().unwrap_or(d),
        _ => d,
    }
}
fn ju32(v: Option<&Value>) -> Option<u32> {
    match v {
        Some(Value::String(s)) => s.trim().parse::<u64>().ok().map(|x| x as u32),
        Some(Value::Number(n)) => n.as_u64().map(|x| x as u32),
        _ => None,
    }
}

/// File stem of a path with '/' or '\' separators (std::filesystem::path::stem).
fn stem(p: &str) -> String {
    let name = p.rsplit(['/', '\\']).next().unwrap_or(p);
    match name.rfind('.') {
        Some(i) if i > 0 => name[..i].to_string(),
        _ => name.to_string(),
    }
}

/// Imath M44d of the camera xform: (M T M)^-1 with M = diag(1,-1,-1,1), stored transposed.
fn camera_matrix(r: &[[f64; 3]; 3], c: [f64; 3]) -> [f64; 16] {
    // T^-1 = [R^T | C]; M T^-1 M flips rows/cols 1 and 2
    let s = [1.0, -1.0, -1.0];
    let mut t2 = [[0.0; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            t2[i][j] = s[i] * r[j][i] * s[j];
        }
        t2[i][3] = s[i] * c[i];
    }
    t2[3][3] = 1.0;
    let mut m = [0.0; 16];
    for i in 0..4 {
        for j in 0..4 {
            m[j * 4 + i] = t2[i][j];
        }
    }
    m
}

fn camera_props(view: &Value, view_id: u32, pose_id: u32, intrinsic_id: u32, resection: u32, intr: Option<&Intrinsic>, has_pose: bool) -> (Vec<Prop>, Option<[f64; 16]>) {
    let mut u = Vec::new();
    if has_pose {
        u.push(s_bool("mvg_poseLocked", false));
        u.push(s_bool("mvg_rotationOnly", false));
        u.push(s_bool("mvg_removable", true));
    }
    let path = jstr(view.get("path"));
    if !path.is_empty() {
        u.push(s_str("mvg_imagePath", &path));
    }
    u.push(s_u32("mvg_viewId", view_id));
    u.push(s_u32("mvg_poseId", pose_id));
    u.push(s_u32("mvg_intrinsicId", intrinsic_id));
    u.push(s_u32("mvg_resectionId", resection));
    if let (Some(rig), Some(sub)) = (ju32(view.get("rigId")), ju32(view.get("subPoseId"))) {
        u.push(s_u32("mvg_rigId", rig));
        u.push(s_u32("mvg_subPoseId", sub));
    }
    if let Some(f) = ju32(view.get("frameId")) {
        u.push(s_u32("mvg_frameId", f));
    }
    if view.get("isPoseIndependant").is_some() && !jbool(view.get("isPoseIndependant"), true) {
        u.push(s_bool("mvg_poseIndependant", false));
    }
    // metadata: std::map order (byte-wise sorted keys)
    let mut md: BTreeMap<String, String> = BTreeMap::new();
    if let Some(m) = view.get("metadata").and_then(|m| m.as_object()) {
        for (k, v) in m {
            md.insert(k.clone(), jstr(Some(v)));
        }
    }
    let raw: Vec<String> = md.into_iter().flat_map(|(k, v)| [k, v]).collect();
    u.push(a_str("mvg_metadata", &raw));
    let ancestors: Vec<u32> = view.get("ancestors").and_then(|a| a.as_array()).map(|a| a.iter().filter_map(|x| ju32(Some(x))).collect()).unwrap_or_default();
    u.push(a_u32("mvg_ancestorsParams", &ancestors));
    let mut core = None;
    if let Some(k) = intr {
        let j = &k.json;
        let fx = k.fx;
        let fy = k.fx * k.fy_ratio;
        let img_w = k.width as f32;
        let img_h = k.height as f32;
        let sw = k.sensor_width as f32;
        let sh = k.sensor_height as f32;
        let sw_pix = img_w.max(img_h);
        let fxp = fx as f32;
        let fyp = fy as f32;
        let focal_mm = sw * fxp / sw_pix;
        let squeeze = fxp / fyp;
        let pix2mm = sw / sw_pix;
        let hap = (0.1 * img_w as f64 * pix2mm as f64) as f32;
        let vap = (0.1 * img_h as f64 * pix2mm as f64) as f32;
        let offx = (0.1 * k.offset[0] * pix2mm as f64) as f32;
        let offy = (0.1 * (-k.offset[1]) * pix2mm as f64) as f32;
        let mut c = default_camera_core();
        c[0] = focal_mm as f64;
        c[1] = hap as f64;
        c[2] = offx as f64;
        c[3] = vap as f64;
        c[4] = offy as f64;
        c[5] = squeeze as f64;
        core = Some(c);
        u.push(a_u32("mvg_sensorSizePix", &[k.width, k.height]));
        u.push(a_f64("mvg_sensorSizeMm", &[sw as f64, sh as f64]));
        let ty = match k.model {
            Model::Pinhole => "pinhole",
            Model::Equidistant { .. } => "equidistant",
            Model::Equirectangular => "equirectangular",
        };
        u.push(s_str("mvg_intrinsicType", ty));
        let init_mode = jstr(j.get("initializationMode"));
        u.push(s_str("mvg_intrinsicInitializationMode", if init_mode.is_empty() { "calibrated" } else { &init_mode }));
        u.push(s_f64("mvg_initialFocalLength", jf64(j.get("initialFocalLength"), -1.0)));
        u.push(s_str("mvg_intrinsicSerialNumber", &jstr(j.get("serialNumber"))));
        u.push(s_bool("mvg_intrinsicLocked", k.locked));
        u.push(s_bool("mvg_intrinsicPixelRatioLocked", jbool(j.get("pixelRatioLocked"), true)));
        u.push(s_bool("mvg_intrinsicOffsetLocked", jbool(j.get("offsetLocked"), false)));
        u.push(s_bool("mvg_intrinsicScaleLocked", jbool(j.get("scaleLocked"), false)));
        let dim = jstr(j.get("distortionInitializationMode"));
        u.push(s_str("mvg_intrinsicDistortionInitializationMode", if dim.is_empty() { "none" } else { &dim }));
        u.push(a_f64("mvg_intrinsicParams", &[fx, fy, k.offset[0], k.offset[1]]));
        if k.dist != crate::camera::Distortion::None {
            u.push(a_f64("mvg_distortionParams", &k.dparams));
            u.push(s_bool("mvg_distortionLocked", k.distortion_locked));
        }
        if let Some(un) = &k.undist {
            u.push(a_f64("mvg_undistortionParams", &un.params));
            u.push(s_f64("mvg_undistortionOffsetX", un.offset[0]));
            u.push(s_f64("mvg_undistortionOffsetY", un.offset[1]));
            u.push(s_f64("mvg_undistortionDiagonal", un.diagonal));
            u.push(s_f64("mvg_undistortionPixelAspectRatio", un.pixel_aspect));
            u.push(s_bool("mvg_undistortionDesqueezed", un.desqueezed));
            u.push(s_bool("mvg_undistortionLocked", jbool(j.get("isLocked"), true)));
        }
        u.push(s_str("mvg_distortionType", k.dist.name()));
        let ut = match k.undist.as_ref().map(|x| x.kind) {
            None => "none",
            Some(crate::camera::UndistKind::Anamorphic4) => "3deanamorphic4",
            Some(crate::camera::UndistKind::ClassicLD) => "3declassicld",
            Some(crate::camera::UndistKind::Radial4) => "3deradial4",
            Some(crate::camera::UndistKind::RadialK3) => "radialk3",
        };
        u.push(s_str("mvg_undistortionType", ut));
        if let Model::Equidistant { circle_radius, circle_center } = k.model {
            u.push(s_f64("mvg_fisheyeCircleCenterX", circle_center[0]));
            u.push(s_f64("mvg_fisheyeCircleCenterY", circle_center[1]));
            u.push(s_f64("mvg_fisheyeCircleRadius", circle_radius));
        }
    }
    (u, core)
}

/// Build the archive. `with_observations`: landmarks visibility + features (sfm.abc),
/// `with_surveys`: empty survey points object (sfm.abc written with ESfMData::ALL).
pub fn build(c: &AbcContent, with_observations: bool, with_surveys: bool) -> Vec<u8> {
    let id_to_k: HashMap<u32, usize> = c.intrinsics.iter().enumerate().map(|(i, k)| (k.id, i)).collect();
    // ---- point cloud
    let mut cloud_children = Vec::new();
    {
        let mut pc_children = Vec::new();
        if !c.landmarks.is_empty() {
            let pos: Vec<[f32; 3]> = c.landmarks.iter().map(|l| [l.x[0] as f32, (-l.x[1]) as f32, (-l.x[2]) as f32]).collect();
            let col: Vec<[f32; 3]> = c.landmarks.iter().map(|l| [l.color[0] as f32 / 255.0, l.color[1] as f32 / 255.0, l.color[2] as f32 / 255.0]).collect();
            let desc: Vec<u32> = c.landmarks.iter().map(|l| describer_enum(&c.desc_types[l.desc as usize]) as u8 as u32).collect();
            let mut user = vec![a_u32("mvg_describerType", &desc)];
            if with_observations {
                let mut vis_size = Vec::with_capacity(c.landmarks.len());
                let mut vis_view = Vec::new();
                let mut vis_feat = Vec::new();
                let mut feat_pos = Vec::new();
                let mut feat_scale = Vec::new();
                for l in c.landmarks {
                    vis_size.push(l.obs.len() as u32);
                    let mut obs: Vec<(u32, u32, [f32; 3])> = l.obs.iter().map(|(vi, f, x)| (c.input.views[*vi].id, *f, *x)).collect();
                    obs.sort_by_key(|o| o.0);
                    for (vid, f, x) in obs {
                        vis_view.push(vid);
                        vis_feat.push(f);
                        feat_pos.push(x[0]);
                        feat_pos.push(x[1]);
                        feat_scale.push(x[2]);
                    }
                }
                user.push(a_u32("mvg_visibilitySize", &vis_size));
                user.push(a_u32("mvg_visibilityViewId", &vis_view));
                user.push(a_u32("mvg_visibilityFeatId", &vis_feat));
                user.push(a_f32("mvg_visibilityFeatPos", &feat_pos));
                user.push(a_f32("mvg_visibilityFeatScale", &feat_scale));
            }
            pc_children.push(points("particleShape1", &pos, Some(&col), user));
        }
        cloud_children.push(xform("mvgPointCloud", None, vec![], pc_children));
        let mut sv_children = Vec::new();
        if with_surveys {
            sv_children.push(points("surveys", &[], None, vec![a_u32("mvg_surveyIds", &[]), a_f64("mvg_surveyData", &[])]));
        }
        cloud_children.push(xform("mvgSurveys", None, vec![], sv_children));
    }
    // ---- cameras (views in viewId order)
    let mut order: Vec<usize> = (0..c.input.views.len()).collect();
    order.sort_by_key(|&i| c.input.views[i].id);
    let mut defined = Vec::new();
    let mut undefined = Vec::new();
    for vi in order {
        let v = &c.input.views[vi];
        let intr = id_to_k.get(&v.intrinsic_id).map(|&k| &c.intrinsics[k]);
        let pose = c.poses.get(&vi);
        let resection = c.resection_ids.get(&vi).copied().unwrap_or(u32::MAX);
        let name = stem(&v.path);
        let label = format!("camxform_{:05}_{}_{}_{}", resection, v.pose_id, name, v.id);
        let (user, core) = camera_props(&v.json, v.id, v.pose_id, v.intrinsic_id, resection, intr, pose.is_some());
        let cam = camera(&format!("camera_{label}"), core, user);
        let defined_cam = pose.is_some() && intr.is_some();
        let matrix = pose.map(|p| camera_matrix(&p.r, p.center));
        let extra = if defined_cam { vec![] } else { vec![visibility_hidden()] };
        let obj = xform(&label, matrix, extra, vec![cam]);
        if defined_cam {
            defined.push(obj);
        } else {
            undefined.push(obj);
        }
    }
    let root_props = vec![
        a_u32("mvg_ABC_version", &[1, 2, 12]),
        a_u32("mvg_aliceVision_version", &[3, 3, 0]),
        a_str("mvg_featuresFolders", c.features_folders),
        a_str("mvg_matchesFolders", c.matches_folders),
    ];
    let root = xform(
        "mvgRoot",
        None,
        root_props,
        vec![
            xform("mvgCameras", None, vec![], defined),
            xform("mvgCamerasUndefined", None, vec![visibility_hidden()], undefined),
            xform("mvgCloud", None, vec![], cloud_children),
            xform("mvgAncestors", None, vec![], vec![]),
        ],
    );
    write_archive(&[root], "Alembic 1.8.8 (fast_photogrammetry)")
}
