// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Side outputs of aliceVision_incrementalSfM in the extraInfoFolder, same file names and
//! layout as AliceVision 3.3.0:
//!   sfm_report.html + residuals_histogram.svg   (sfm::generateSfMReport)
//!   sfm_log.html                                 (ReconstructionEngine_sequentialSfM html log)
//!   bundle_adjustment.csv                        (BundleAdjustmentCeres::Statistics::exportToFile)
//!   intrinsics_history.csv                       (LocalBundleAdjustmentGraph::exportIntrinsicsHistory)
//!   stats.json                                   (ReconstructionEngine_sequentialSfM::exportStatistics)
//! Numbers are printed like C++ iostreams (6 significant digits, `%g` style); on Windows lines
//! end with CRLF like files written by AliceVision in text mode.

use crate::io::View;
use crate::sfm::{histogram, residual_histogram, BaRecord, InitPairInfo, ResectionInfo};
use anyhow::Result;
use std::fmt::Write as _;
use std::path::Path;

/// C++ `operator<<(double)` with default precision 6 (`%g`).
pub fn g6(x: f64) -> String {
    gp(x, 6)
}

pub fn gp(x: f64, prec: usize) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    if !x.is_finite() {
        return if x.is_nan() { "nan".into() } else if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let p = prec.max(1);
    let sci = format!("{:.*e}", p - 1, x);
    let (mant, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if exp < -4 || exp >= p as i32 {
        let m = trim_zeros(mant);
        format!("{}e{}{:02}", m, if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        let dec = (p as i32 - 1 - exp).max(0) as usize;
        trim_zeros(&format!("{:.*}", dec, x)).to_string()
    }
}

fn trim_zeros(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

fn write_text(path: &Path, text: &str) -> Result<()> {
    let t = if cfg!(windows) { text.replace('\n', "\r\n") } else { text.to_string() };
    std::fs::write(path, t)?;
    Ok(())
}

// ------------------------------------------------------------------ html helpers
fn markup(tag: &str, text: &str) -> String {
    format!("<{tag}>{text}</{tag}>\n")
}

fn html_head(title: &str) -> String {
    markup(
        "head",
        &format!(
            "\n<link rel=\"stylesheet\" type=\"text/css\" href=\"http://jsxgraph.uni-bayreuth.de/distrib/jsxgraph.css\" />\n<link rel=\"stylesheet\" type=\"text/css\" href=\"http://imagine.enpc.fr/~moulonp/style.css\" /><script type=\"text/javascript\" src=\"http://cdnjs.cloudflare.com/ajax/libs/jsxgraph/0.93/jsxgraphcore.js\"></script>\n{}",
            markup("title", title)
        ),
    )
}

/// htmlDocument::JSXGraphWrapper chart (line,point), optional vertical line, auto viewport.
fn jsx_chart(name: &str, x: &[f64], y: &[usize], vline: Option<(f64, f64)>) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "\n<div id=\"{name}\" class=\"jxgbox\" style=\"width:600px; height:300px;\"></div>\n<script type=\"text/javascript\">\nvar board = JXG.JSXGraph.initBoard('{name}', {{boundingbox: [-10, 10, 10, -10], axis:true,showCopyright:false}});\nboard.suspendUpdate();\n"
    ));
    s.push_str("var data0= [");
    for v in x {
        let _ = write!(s, "{:.5},", v);
    }
    s.push_str("];\nvar data1= [");
    for v in y {
        let _ = write!(s, "{:.5},", *v as f64);
    }
    s.push_str("];\n");
    s.push_str("board.createElement('chart', [ data0,data1], {chartStyle:'line,point',labels:[ data0,data1],strokeColor:'#0000ff',highlightStrokeColor:'#0000ff'});\n");
    if let Some((x0, y1)) = vline {
        let _ = write!(
            s,
            "var p2 = board.create('point',[{:.5},{:.5}], {{fixed:true}});\nvar p3 = board.create('point',[{:.5},{:.5}], {{fixed:true}});\nvar li = board.create('line',[p2,p3], {{strokeColor:'00ff00',strokeWidth:2}});\n",
            x0, 0.0, x0, y1
        );
    }
    s.push_str("board.unsuspendUpdate();\n");
    if !x.is_empty() && x.len() == y.len() {
        let (minx, maxx) = (x.iter().copied().fold(f64::INFINITY, f64::min), x.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let (miny, maxy) = (*y.iter().min().unwrap() as f64, *y.iter().max().unwrap() as f64);
        let (rx, ry) = (maxx - minx, maxy - miny);
        let _ = writeln!(s, "board.setBoundingBox([{:.5},{:.5},{:.5},{:.5}]);", -0.2 * rx + minx, 0.2 * ry + maxy, 0.2 * rx + maxx, -0.2 * ry + miny);
    } else {
        s.push_str("board.setBoundingBox([0.00000,0.00000,0.00000,0.00000]);\n");
    }
    s.push_str("</script>\n");
    s
}

fn file_stem(p: &str) -> String {
    let name = p.rsplit(['/', '\\']).next().unwrap_or(p);
    match name.rfind('.') {
        Some(i) if i > 0 => name[..i].to_string(),
        _ => name.to_string(),
    }
}

fn image_path(p: &str) -> String {
    p.replace('\\', "/")
}

// ------------------------------------------------------------------ sfm_report.html
pub struct SceneStats<'a> {
    pub views: &'a [View],
    /// per view index: pose and intrinsic defined
    pub valid: &'a [bool],
    pub n_poses: usize,
    pub n_intrinsics: usize,
    pub n_landmarks: usize,
    /// (view index, landmark, residual) of every observation
    pub residuals: &'a [(usize, usize, [f64; 2])],
}

/// Per-component RMSE as AliceVision (sqrt(sum(rx^2+ry^2) / (2N))).
pub fn rmse(res: &[(usize, usize, [f64; 2])]) -> f64 {
    if res.is_empty() {
        return 0.0;
    }
    let s: f64 = res.iter().map(|r| r.2[0] * r.2[0] + r.2[1] * r.2[1]).sum();
    (s / (2 * res.len()) as f64).sqrt()
}

pub fn write_sfm_report(dir: &Path, st: &SceneStats) -> Result<()> {
    let mut per_view: Vec<Vec<f64>> = vec![Vec::new(); st.views.len()];
    for r in st.residuals {
        per_view[r.0].push(r.2[0].abs());
        per_view[r.0].push(r.2[1].abs());
    }
    let mut body = String::new();
    body.push_str(&markup("h1", "[report] SfM reconstruction"));
    body.push_str("<hr>");
    body.push_str("Dataset info:<br>");
    let _ = write!(
        body,
        "#views: {}<br> #valid views: {}<br> #poses: {}<br> #intrinsics: {}<br> #tracks: {}<br> #residuals: {}<br>",
        st.views.len(),
        st.valid.iter().filter(|x| **x).count(),
        st.n_poses,
        st.n_intrinsics,
        st.n_landmarks,
        st.residuals.len()
    );
    body.push_str("<hr>");
    body.push_str("<table border=\"1\">");
    body.push_str("<tr><td>IdView</td><td>Basename</td><td>#Observations</td><td>Residuals min</td><td>Residuals median</td><td>Residuals mean</td><td>Residuals max</td></tr>");
    let mut order: Vec<usize> = (0..st.views.len()).collect();
    order.sort_by_key(|&i| st.views[i].id);
    for &i in &order {
        let v = &st.views[i];
        let _ = write!(body, "<tr><td>{}</td><td>{}</td>", v.id, file_stem(&v.path));
        if st.valid[i] && !per_view[i].is_empty() {
            let mut r = per_view[i].clone();
            r.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean = r.iter().sum::<f64>() / r.len() as f64;
            let _ = write!(body, "<td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td>", r.len() / 2, g6(r[0]), g6(r[r.len() / 2]), g6(mean), g6(*r.last().unwrap()));
        }
        body.push_str("</tr>");
    }
    body.push_str("</table>");
    body.push_str("<hr>");
    // all residual components, concatenated per view (view id order)
    let mut all: Vec<f64> = Vec::new();
    for &i in &order {
        all.extend_from_slice(&per_view[i]);
    }
    if !all.is_empty() {
        let rm = (all.iter().map(|x| x * x).sum::<f64>() / all.len() as f64).sqrt();
        let _ = write!(body, "<hr>SfM Scene RMSE: {}<hr>", g6(rm));
        let max = all.iter().copied().fold(0.0f64, f64::max);
        let (_, hist) = histogram(&all, max, 100);
        write_text(&dir.join("residuals_histogram.svg"), &svg_histogram(&hist, (0.0, max as f32), 600.0, 200.0))?;
        body.push_str("<br>Residuals histogram<br><img src=\"residuals_histogram.svg\" height=\"300\" width =\"800\">\n");
    }
    let doc = markup("html", &(html_head("[report] SfM reconstruction") + &body));
    write_text(&dir.join("sfm_report.html"), &doc)
}

/// svg::svgHisto::draw
fn svg_histogram(hist: &[usize], range: (f32, f32), w: f32, h: f32) -> String {
    let mut s = String::from("<?xml version=\"1.0\" standalone=\"yes\"?>\n<!-- SVG graphic -->\n<svg xmlns='http://www.w3.org/2000/svg' xmlns:xlink='http://www.w3.org/1999/xlink'\n version=\"1.1\">\n");
    let maxi = hist.iter().copied().max().unwrap_or(0).max(1);
    let n = hist.len();
    let sy = h / maxi as f32;
    let sx = w / n as f32;
    let f = |x: f32| g6(x as f64);
    for (i, &v) in hist.iter().enumerate() {
        let tip = range.0 + i as f32 / n as f32 * (range.1 - range.0);
        let _ = write!(
            s,
            "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" stroke=\"black\" stroke-width=\"1\" fill=\"blue\" tooltip=\"enable\"><title>({},{})</title></rect>",
            f(sx * i as f32),
            f(h - v as f32 * sy),
            f(sx),
            f(v as f32 * sy),
            f(tip),
            v
        );
    }
    let _ = writeln!(s, "<text x=\"{}\" y=\"{}\" font-size=\"{}\" fill=\"black\">{}</text>", f(0.05 * w), f(1.2 * h), f(0.1 * h), f(range.0));
    let _ = writeln!(s, "<text x=\"{}\" y=\"{}\" font-size=\"{}\" fill=\"black\">{}</text>", f(w), f(1.2 * h), f(0.1 * h), f(range.1));
    let _ = writeln!(s, "<polyline points=\"0,{},{},{}\" stroke=\"black\" stroke-width=\"1\" fill=\"none\"/>", f(1.1 * h), f(w), f(1.1 * h));
    let _ = writeln!(s, "<text x=\"{}\" y=\"{}\" font-size=\"{}\" fill=\"black\">{}</text>", f(1.2 * w), f(0.1 * h), f(0.1 * h), maxi);
    let _ = writeln!(s, "<text x=\"{}\" y=\"{}\" font-size=\"{}\" fill=\"black\">0</text>", f(1.2 * w), f(h), f(0.1 * h));
    let _ = writeln!(s, "<polyline points=\"{},0,{},{}\" stroke=\"black\" stroke-width=\"1\" fill=\"none\"/>", f(1.1 * w), f(1.1 * w), f(h));
    s.push_str("</svg>\n");
    s
}

// ------------------------------------------------------------------ sfm_log.html
pub struct LogData<'a> {
    pub views: &'a [View],
    pub init: Option<&'a InitPairInfo>,
    pub resections: &'a [ResectionInfo],
    pub n_valid_views: usize,
    pub n_poses: usize,
    pub n_landmarks: usize,
    pub elapsed: f64,
    pub residuals: &'a [(usize, usize, [f64; 2])],
    pub track_lengths: &'a [usize],
}

pub fn write_sfm_log(dir: &Path, d: &LogData) -> Result<()> {
    let mut b = String::new();
    b.push_str(&markup("h1", "[log] Sequential SfM reconstruction"));
    b.push_str("<hr>");
    b.push_str("Dataset info:");
    let _ = write!(b, "Views count: {}<br>", d.views.len());
    if let Some(ip) = d.init {
        let (va, vb) = (&d.views[ip.a], &d.views[ip.b]);
        b.push_str(&markup("h3", "Essential Matrix."));
        let _ = write!(
            b,
            "\n<b>Robust Essential matrix:</b><br>-> View I:<br>id: {}<br>image path: {}<br>-> View J:<br>id: {}<br>image path: {}<br><br>- Threshold: {}<br>- Resection status: OK<br>- # points used for robust Essential matrix estimation: {}<br>- # points validated by robust estimation: {}<br>- % points validated: {}<br>",
            va.id,
            image_path(&va.path),
            vb.id,
            image_path(&vb.path),
            g6(ip.threshold),
            ip.n_used,
            ip.n_valid,
            g6((ip.n_valid as f32 / ip.n_used.max(1) as f32) as f64)
        );
        b.push_str(&markup("h3", &format!("Initial triangulation - Residual of the robust estimation.<br>Thresholded at: {}", g6(ip.threshold))));
        b.push_str(&markup("h3", "Histogram of residuals"));
        b.push_str(&jsx_chart("InitialPairTriangulationKeptInfo", &ip.hist.0, &ip.hist.1, Some((ip.threshold, ip.hist.1.first().copied().unwrap_or(0) as f64))));
        b.push_str("<hr>");
    }
    for r in d.resections {
        let v = &d.views[r.v];
        b.push_str(&markup("h4", &format!("Robust resection of view {}: <br>", v.id)));
        let _ = write!(
            b,
            "\n- Image path: {}<br>- Threshold (error max): {}<br>- Resection status: {}<br>- # points used for Resection: {}<br>- # points validated by robust estimation: {}<br>- % points validated: {}<br>",
            image_path(&v.path),
            g6(r.threshold),
            if r.ok { "OK" } else { "FAILED" },
            r.n_used,
            r.n_valid,
            g6((r.n_valid as f32 / r.n_used.max(1) as f32) as f64)
        );
    }
    b.push_str("<hr>");
    b.push_str(&markup("h3", "Structure from Motion process finished."));
    let _ = write!(
        b,
        "Structure from Motion statistics:<br>- # input images: {}<br>- # camera calibrated: {}<br>- # poses: {}\n<br>- # landmarks: {}<br>- elapsed time: {}<br>- residual RMSE: {}",
        d.views.len(),
        d.n_valid_views,
        d.n_poses,
        d.n_landmarks,
        g6(d.elapsed),
        g6(rmse(d.residuals))
    );
    b.push_str(&markup("h2", "Histogram of reprojection-residuals"));
    let norms: Vec<f64> = d.residuals.iter().map(|r| r.2[0].hypot(r.2[1])).collect();
    if !norms.is_empty() {
        let (x, h) = residual_histogram(&norms);
        b.push_str(&jsx_chart("3DtoImageResiduals", &x, &h, None));
    } else {
        b.push_str(&jsx_chart("3DtoImageResiduals", &[], &[], None));
    }
    if !d.track_lengths.is_empty() {
        let maxv = (d.track_lengths.iter().copied().max().unwrap_or(0) + 1).clamp(1, 1000);
        let vals: Vec<f64> = d.track_lengths.iter().map(|&x| x as f64).collect();
        let (x, h) = histogram(&vals, maxv as f64, maxv);
        b.push_str(&jsx_chart("3DtoTracksSize", &x, &h, None));
    }
    let doc = markup("html", &(html_head("[log] Sequential SfM reconstruction") + &b));
    write_text(&dir.join("sfm_log.html"), &doc)
}

// ------------------------------------------------------------------ csv
pub fn write_ba_csv(dir: &Path, recs: &[BaRecord]) -> Result<()> {
    let mut s = String::from("Time/BA(s);RefinedPose;ConstPose;IgnoredPose;RefinedPts;ConstPts;IgnoredPts;RefinedK;ConstK;IgnoredK;ResidualBlocks;SuccessIteration;BadIteration;InitRMSE;FinalRMSE;d=-1;d=0;d=1;d=2;d=3;d=4;d=5;d=6;d=7;d=8;d=9;d=10+;\n");
    for r in recs {
        let _ = write!(
            s,
            "{};{};{};{};{};{};{};{};{};{};{};{};{};{};{};",
            g6(r.seconds),
            r.refined_pose,
            r.const_pose,
            r.ignored_pose,
            r.refined_pts,
            r.const_pts,
            r.ignored_pts,
            r.refined_k,
            r.const_k,
            r.ignored_k,
            r.residual_blocks,
            r.success_iter,
            r.bad_iter,
            g6(r.init_rmse),
            g6(r.final_rmse)
        );
        for v in r.dist {
            let _ = write!(s, "{};", v);
        }
        s.push('\n');
    }
    write_text(&dir.join("bundle_adjustment.csv"), &s)
}

pub fn write_intrinsics_history(dir: &Path, ids: &[u32], hist: &[Vec<(usize, f64, bool)>]) -> Result<()> {
    // std::map order = ascending intrinsic id
    let mut order: Vec<usize> = (0..ids.len()).collect();
    order.sort_by_key(|&i| ids[i]);
    let mut s = String::new();
    for &i in &order {
        let _ = write!(s, "{};;;;", ids[i]);
    }
    s.push('\n');
    for _ in &order {
        s.push_str("#poses;f;isConstant;;");
    }
    s.push('\n');
    for row in hist {
        for &i in &order {
            let (n, f, c) = row[i];
            let _ = write!(s, "{};{};{};;", n, g6(f), c as u8);
        }
        s.push('\n');
    }
    write_text(&dir.join("intrinsics_history.csv"), &s)
}

/// stats.json (boost property tree style: all values as strings)
pub fn write_stats_json(dir: &Path, input_tracks: &[usize], views: usize, valid: usize, poses: usize, points: usize, residual: f64, obs_lengths: &[usize], time: f64) -> Result<()> {
    use serde_json::{json, Map, Value};
    let hist = |lens: &[usize]| -> Map<String, Value> {
        let mut h: std::collections::BTreeMap<usize, usize> = Default::default();
        for &l in lens {
            *h.entry(l).or_default() += 1;
        }
        let mut m = Map::new();
        for (k, v) in h {
            m.insert(k.to_string(), json!(v.to_string()));
        }
        m
    };
    // observation histogram: entries 2 ..= max track length
    let mut oh = Map::new();
    let maxl = obs_lengths.iter().copied().max().unwrap_or(0);
    for k in 2..=maxl {
        oh.insert(k.to_string(), json!(obs_lengths.iter().filter(|&&l| l == k).count().to_string()));
    }
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let v = json!({
        "sfm": {
            "inputtracks_histogram": hist(input_tracks),
            "views": views.to_string(),
            "validViews": valid.to_string(),
            "poses": poses.to_string(),
            "points": points.to_string(),
            "residual": format!("{}", residual),
            "observationsHistogram": oh,
            "time": g6(time),
        },
        "hardware": { "cpu": { "cores": threads.to_string() } }
    });
    write_text(&dir.join("stats.json"), &serde_json::to_string_pretty(&v)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn g6_matches_iostream() {
        assert_eq!(g6(0.0300759123), "0.0300759");
        assert_eq!(g6(3289.9123), "3289.91");
        assert_eq!(g6(2.32017e-05), "2.32017e-05");
        assert_eq!(g6(0.000124048), "0.000124048");
        assert_eq!(g6(245.2271), "245.227");
        assert_eq!(g6(200.0), "200");
        assert_eq!(g6(0.00179788), "0.00179788");
        assert_eq!(g6(1234567.0), "1.23457e+06");
        assert_eq!(g6(14.435), "14.435");
    }
}
