// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Minimal AliceVision-style logging: "[HH:MM:SS.ffffff][info] message" (UTC wall clock)
//! plus elapsed process time for profiling.

use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static START: OnceLock<Instant> = OnceLock::new();

pub fn init() {
    START.get_or_init(Instant::now);
}

pub fn elapsed() -> f64 {
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

fn stamp() -> String {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let s = d.as_secs() % 86400;
    format!("{:02}:{:02}:{:02}.{:06}", s / 3600, (s / 60) % 60, s % 60, d.subsec_micros())
}

pub fn info(msg: &str) {
    println!("[{}][info] {}", stamp(), msg);
}

pub fn warn(msg: &str) {
    println!("[{}][warning] {}", stamp(), msg);
}

pub fn timing(label: &str) {
    println!("[{}][info] [timing] {:<28} t={:8.3}s", stamp(), label, elapsed());
}
