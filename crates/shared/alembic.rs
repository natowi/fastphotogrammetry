// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Native Alembic (Ogawa) writer for AliceVision SfMData, byte-compatible in structure with
//! AliceVision's AlembicExporter (Alembic 1.8 / AbcCoreOgawa):
//!  * Ogawa container (groups / data blocks, little endian)
//!  * AbcCoreOgawa object / property headers, indexed metadata, time sampling
//!  * sample keys (MurmurHash3 x64-128) and property / object hashes (SpookyHash V2)
//!  * AbcGeom schemas used by AliceVision: Xform, Camera, Points (+ arbGeomParams color)
//! so the files are read by AliceVision (AlembicImporter), Meshroom and any Alembic reader.

use std::collections::HashMap;

// ---------------------------------------------------------------- hashing
pub fn murmur3_x64_128(data: &[u8]) -> [u64; 2] {
    let c1: u64 = 0x87c37b91114253d5;
    let c2: u64 = 0x4cf5ad432745937f;
    let len = data.len();
    let nblocks = len / 16;
    let (mut h1, mut h2) = (0u64, 0u64);
    for i in 0..nblocks {
        let mut k1 = u64::from_le_bytes(data[i * 16..i * 16 + 8].try_into().unwrap());
        let mut k2 = u64::from_le_bytes(data[i * 16 + 8..i * 16 + 16].try_into().unwrap());
        k1 = k1.wrapping_mul(c1).rotate_left(31).wrapping_mul(c2);
        h1 ^= k1;
        h1 = h1.rotate_left(27).wrapping_add(h2).wrapping_mul(5).wrapping_add(0x52dce729);
        k2 = k2.wrapping_mul(c2).rotate_left(33).wrapping_mul(c1);
        h2 ^= k2;
        h2 = h2.rotate_left(31).wrapping_add(h1).wrapping_mul(5).wrapping_add(0x38495ab5);
    }
    let tail = &data[nblocks * 16..];
    let (mut k1, mut k2) = (0u64, 0u64);
    let r = len & 15;
    if r > 8 {
        for i in (8..r).rev() {
            k2 ^= (tail[i] as u64) << ((i - 8) * 8);
        }
        k2 = k2.wrapping_mul(c2).rotate_left(33).wrapping_mul(c1);
        h2 ^= k2;
    }
    if r > 0 {
        for i in (0..r.min(8)).rev() {
            k1 ^= (tail[i] as u64) << (i * 8);
        }
        k1 = k1.wrapping_mul(c1).rotate_left(31).wrapping_mul(c2);
        h1 ^= k1;
    }
    h1 ^= len as u64;
    h2 ^= len as u64;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    let fmix = |mut k: u64| {
        k ^= k >> 33;
        k = k.wrapping_mul(0xff51afd7ed558ccd);
        k ^= k >> 33;
        k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
        k ^= k >> 33;
        k
    };
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    [h1, h2]
}

const SC_NUMVARS: usize = 12;
const SC_BLOCKSIZE: usize = SC_NUMVARS * 8;
const SC_BUFSIZE: usize = 2 * SC_BLOCKSIZE;
const SC_CONST: u64 = 0xdeadbeefdeadbeef;

/// SpookyHash V2 (Bob Jenkins), exact port of Alembic's Util::SpookyHash incl. the
/// buffer side effects of Final() (Alembic keeps updating after Final).
#[derive(Clone)]
pub struct Spooky {
    data: [u8; SC_BUFSIZE],
    state: [u64; SC_NUMVARS],
    length: usize,
    remainder: u8,
}

#[inline]
fn rd64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap())
}

#[inline]
fn mix(d: &[u8], s: &mut [u64; 12]) {
    let w = |i: usize| rd64(d, i);
    macro_rules! step {
        ($i:expr, $a:expr, $b:expr, $c:expr, $r:expr, $e:expr, $f:expr) => {
            s[$i] = s[$i].wrapping_add(w($i));
            s[$a] ^= s[$b];
            s[$c] ^= s[$i];
            s[$i] = s[$i].rotate_left($r);
            s[$e] = s[$e].wrapping_add(s[$f]);
        };
    }
    step!(0, 2, 10, 11, 11, 11, 1);
    step!(1, 3, 11, 0, 32, 0, 2);
    step!(2, 4, 0, 1, 43, 1, 3);
    step!(3, 5, 1, 2, 31, 2, 4);
    step!(4, 6, 2, 3, 17, 3, 5);
    step!(5, 7, 3, 4, 28, 4, 6);
    step!(6, 8, 4, 5, 39, 5, 7);
    step!(7, 9, 5, 6, 57, 6, 8);
    step!(8, 10, 6, 7, 55, 7, 9);
    step!(9, 11, 7, 8, 54, 8, 10);
    step!(10, 0, 8, 9, 22, 9, 11);
    step!(11, 1, 9, 10, 46, 10, 0);
}

#[inline]
fn end_partial(h: &mut [u64; 12]) {
    macro_rules! e {
        ($a:expr, $b:expr, $c:expr, $d:expr, $r:expr) => {
            h[$a] = h[$a].wrapping_add(h[$b]);
            h[$c] ^= h[$a];
            h[$b] = h[$b].rotate_left($r);
            let _ = $d;
        };
    }
    // h11+= h1; h2 ^= h11; h1 = Rot64(h1,44); ...
    e!(11, 1, 2, 0, 44);
    e!(0, 2, 3, 0, 15);
    e!(1, 3, 4, 0, 34);
    e!(2, 4, 5, 0, 21);
    e!(3, 5, 6, 0, 38);
    e!(4, 6, 7, 0, 33);
    e!(5, 7, 8, 0, 10);
    e!(6, 8, 9, 0, 13);
    e!(7, 9, 10, 0, 38);
    e!(8, 10, 11, 0, 53);
    e!(9, 11, 0, 0, 42);
    e!(10, 0, 1, 0, 54);
}

#[inline]
fn end(d: &[u8], h: &mut [u64; 12]) {
    for i in 0..12 {
        h[i] = h[i].wrapping_add(rd64(d, i));
    }
    end_partial(h);
    end_partial(h);
    end_partial(h);
}

#[inline]
fn short_mix(h: &mut [u64; 4]) {
    macro_rules! m {
        ($a:expr, $r:expr, $b:expr, $c:expr) => {
            h[$a] = h[$a].rotate_left($r);
            h[$a] = h[$a].wrapping_add(h[$b]);
            h[$c] ^= h[$a];
        };
    }
    m!(2, 50, 3, 0);
    m!(3, 52, 0, 1);
    m!(0, 30, 1, 2);
    m!(1, 41, 2, 3);
    m!(2, 54, 3, 0);
    m!(3, 48, 0, 1);
    m!(0, 38, 1, 2);
    m!(1, 37, 2, 3);
    m!(2, 62, 3, 0);
    m!(3, 34, 0, 1);
    m!(0, 5, 1, 2);
    m!(1, 36, 2, 3);
}

#[inline]
pub fn short_end(h: &mut [u64; 4]) {
    macro_rules! e {
        ($a:expr, $b:expr, $r:expr) => {
            h[$a] ^= h[$b];
            h[$b] = h[$b].rotate_left($r);
            h[$a] = h[$a].wrapping_add(h[$b]);
        };
    }
    e!(3, 2, 15);
    e!(0, 3, 52);
    e!(1, 0, 26);
    e!(2, 1, 51);
    e!(3, 2, 28);
    e!(0, 3, 9);
    e!(1, 0, 47);
    e!(2, 1, 54);
    e!(3, 2, 32);
    e!(0, 3, 25);
    e!(1, 0, 63);
}

fn spooky_short(msg: &[u8], h1: &mut u64, h2: &mut u64) {
    let length = msg.len();
    let mut remainder = length % 32;
    let mut h = [*h1, *h2, SC_CONST, SC_CONST];
    let mut p = 0usize;
    let r64 = |o: usize| u64::from_le_bytes(msg[o..o + 8].try_into().unwrap());
    if length > 15 {
        let end = (length / 32) * 32;
        while p < end {
            h[2] = h[2].wrapping_add(r64(p));
            h[3] = h[3].wrapping_add(r64(p + 8));
            short_mix(&mut h);
            h[0] = h[0].wrapping_add(r64(p + 16));
            h[1] = h[1].wrapping_add(r64(p + 24));
            p += 32;
        }
        if remainder >= 16 {
            h[2] = h[2].wrapping_add(r64(p));
            h[3] = h[3].wrapping_add(r64(p + 8));
            short_mix(&mut h);
            p += 16;
            remainder -= 16;
        }
    }
    h[3] = h[3].wrapping_add((length as u64) << 56);
    let b = |i: usize| msg[p + i] as u64;
    let r32 = |o: usize| u32::from_le_bytes(msg[p + o..p + o + 4].try_into().unwrap()) as u64;
    match remainder {
        12..=15 => {
            if remainder >= 15 {
                h[3] = h[3].wrapping_add(b(14) << 48);
            }
            if remainder >= 14 {
                h[3] = h[3].wrapping_add(b(13) << 40);
            }
            if remainder >= 13 {
                h[3] = h[3].wrapping_add(b(12) << 32);
            }
            h[3] = h[3].wrapping_add(r32(8));
            h[2] = h[2].wrapping_add(r64(p));
        }
        8..=11 => {
            if remainder >= 11 {
                h[3] = h[3].wrapping_add(b(10) << 16);
            }
            if remainder >= 10 {
                h[3] = h[3].wrapping_add(b(9) << 8);
            }
            if remainder >= 9 {
                h[3] = h[3].wrapping_add(b(8));
            }
            h[2] = h[2].wrapping_add(r64(p));
        }
        4..=7 => {
            if remainder >= 7 {
                h[2] = h[2].wrapping_add(b(6) << 48);
            }
            if remainder >= 6 {
                h[2] = h[2].wrapping_add(b(5) << 40);
            }
            if remainder >= 5 {
                h[2] = h[2].wrapping_add(b(4) << 32);
            }
            h[2] = h[2].wrapping_add(r32(0));
        }
        1..=3 => {
            if remainder >= 3 {
                h[2] = h[2].wrapping_add(b(2) << 16);
            }
            if remainder >= 2 {
                h[2] = h[2].wrapping_add(b(1) << 8);
            }
            h[2] = h[2].wrapping_add(b(0));
        }
        _ => {
            h[2] = h[2].wrapping_add(SC_CONST);
            h[3] = h[3].wrapping_add(SC_CONST);
        }
    }
    short_end(&mut h);
    *h1 = h[0];
    *h2 = h[1];
}

impl Spooky {
    pub fn new() -> Self {
        Spooky { data: [0; SC_BUFSIZE], state: [0; SC_NUMVARS], length: 0, remainder: 0 }
    }
    pub fn update(&mut self, msg: &[u8]) {
        let length = msg.len();
        let new_length = length + self.remainder as usize;
        if new_length < SC_BUFSIZE {
            let r = self.remainder as usize;
            self.data[r..r + length].copy_from_slice(msg);
            self.length += length;
            self.remainder = new_length as u8;
            return;
        }
        let mut h = [0u64; 12];
        if self.length < SC_BUFSIZE {
            h[0] = self.state[0];
            h[3] = self.state[0];
            h[6] = self.state[0];
            h[9] = self.state[0];
            h[1] = self.state[1];
            h[4] = self.state[1];
            h[7] = self.state[1];
            h[10] = self.state[1];
            h[2] = SC_CONST;
            h[5] = SC_CONST;
            h[8] = SC_CONST;
            h[11] = SC_CONST;
        } else {
            h = self.state;
        }
        self.length += length;
        let mut off = 0usize;
        let mut len = length;
        if self.remainder != 0 {
            let r = self.remainder as usize;
            let prefix = SC_BUFSIZE - r;
            self.data[r..].copy_from_slice(&msg[..prefix]);
            let d = self.data;
            mix(&d[..SC_BLOCKSIZE], &mut h);
            mix(&d[SC_BLOCKSIZE..], &mut h);
            off = prefix;
            len -= prefix;
        }
        let nblocks = len / SC_BLOCKSIZE;
        for b in 0..nblocks {
            mix(&msg[off + b * SC_BLOCKSIZE..off + (b + 1) * SC_BLOCKSIZE], &mut h);
        }
        let end = off + nblocks * SC_BLOCKSIZE;
        let rem = length - end;
        self.remainder = rem as u8;
        self.data[..rem].copy_from_slice(&msg[end..]);
        self.state = h;
    }
    /// Final (mutates the internal buffer exactly like the C++ version).
    pub fn finalize(&mut self) -> [u64; 2] {
        if self.length < SC_BUFSIZE {
            let (mut a, mut b) = (self.state[0], self.state[1]);
            let d = self.data;
            spooky_short(&d[..self.length], &mut a, &mut b);
            return [a, b];
        }
        let mut h = self.state;
        let mut remainder = self.remainder as usize;
        let mut base = 0usize;
        if remainder >= SC_BLOCKSIZE {
            let d = self.data;
            mix(&d[..SC_BLOCKSIZE], &mut h);
            base = SC_BLOCKSIZE;
            remainder -= SC_BLOCKSIZE;
        }
        for i in remainder..SC_BLOCKSIZE {
            self.data[base + i] = 0;
        }
        self.data[base + SC_BLOCKSIZE - 1] = remainder as u8;
        let d = self.data;
        end(&d[base..base + SC_BLOCKSIZE], &mut h);
        [h[0], h[1]]
    }
}

fn digest_bytes(d: [u64; 2]) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&d[0].to_le_bytes());
    b[8..].copy_from_slice(&d[1].to_le_bytes());
    b
}

// ---------------------------------------------------------------- Ogawa container
const EMPTY_DATA: u64 = 0x8000000000000000;

struct Ogawa {
    buf: Vec<u8>,
}

impl Ogawa {
    fn new() -> Self {
        let mut buf = Vec::with_capacity(1 << 20);
        buf.extend_from_slice(b"Ogawa");
        buf.push(0); // frozen flag, set at the end
        buf.extend_from_slice(&[0, 1]);
        buf.extend_from_slice(&[0u8; 8]);
        Ogawa { buf }
    }
    /// Data block; returns the child reference (position | data bit).
    fn data(&mut self, parts: &[&[u8]]) -> u64 {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        if total == 0 {
            return EMPTY_DATA;
        }
        let pos = self.buf.len() as u64;
        self.buf.extend_from_slice(&(total as u64).to_le_bytes());
        for p in parts {
            self.buf.extend_from_slice(p);
        }
        pos | EMPTY_DATA
    }
    /// Group; returns the child reference (position, 0 = empty group).
    fn group(&mut self, children: &[u64]) -> u64 {
        if children.is_empty() {
            return 0;
        }
        let pos = self.buf.len() as u64;
        self.buf.extend_from_slice(&(children.len() as u64).to_le_bytes());
        for c in children {
            self.buf.extend_from_slice(&c.to_le_bytes());
        }
        pos
    }
    fn finish(mut self, root: u64) -> Vec<u8> {
        self.buf[8..16].copy_from_slice(&root.to_le_bytes());
        self.buf[5] = 0xff;
        self.buf
    }
}

// ---------------------------------------------------------------- Abc model
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pod {
    Bool = 0,
    U8 = 1,
    I8 = 2,
    U32 = 5,
    U64 = 7,
    F32 = 10,
    F64 = 11,
    Str = 12,
}

pub enum Value {
    /// raw little-endian values (extent * pod size bytes)
    Scalar { pod: Pod, extent: u8, bytes: Vec<u8> },
    ScalarStr(String),
    Array { pod: Pod, extent: u8, bytes: Vec<u8>, points: u64 },
    ArrayStr(Vec<String>),
}

pub enum PropKind {
    Compound(Vec<Prop>),
    Value(Value),
}

pub struct Prop {
    pub name: String,
    pub meta: Vec<(&'static str, String)>,
    pub kind: PropKind,
}

pub struct Obj {
    pub name: String,
    pub meta: Vec<(&'static str, String)>,
    pub props: Vec<Prop>,
    pub children: Vec<Obj>,
}

fn ser_meta(m: &[(&'static str, String)]) -> String {
    let mut v: Vec<&(&'static str, String)> = m.iter().collect();
    v.sort_by(|a, b| a.0.cmp(b.0));
    v.iter().map(|(k, val)| format!("{k}={val}")).collect::<Vec<_>>().join(";")
}

// convenience constructors
pub fn compound(name: &str, meta: Vec<(&'static str, String)>, props: Vec<Prop>) -> Prop {
    Prop { name: name.into(), meta, kind: PropKind::Compound(props) }
}
pub fn scalar(name: &str, pod: Pod, extent: u8, bytes: Vec<u8>) -> Prop {
    Prop { name: name.into(), meta: vec![], kind: PropKind::Value(Value::Scalar { pod, extent, bytes }) }
}
pub fn s_bool(name: &str, v: bool) -> Prop {
    scalar(name, Pod::Bool, 1, vec![v as u8])
}
pub fn s_u32(name: &str, v: u32) -> Prop {
    scalar(name, Pod::U32, 1, v.to_le_bytes().to_vec())
}
pub fn s_f64(name: &str, v: f64) -> Prop {
    scalar(name, Pod::F64, 1, v.to_le_bytes().to_vec())
}
pub fn s_str(name: &str, v: &str) -> Prop {
    Prop { name: name.into(), meta: vec![], kind: PropKind::Value(Value::ScalarStr(v.to_string())) }
}
pub fn a_u32(name: &str, v: &[u32]) -> Prop {
    let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    Prop { name: name.into(), meta: vec![], kind: PropKind::Value(Value::Array { pod: Pod::U32, extent: 1, bytes, points: v.len() as u64 }) }
}
pub fn a_f64(name: &str, v: &[f64]) -> Prop {
    let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    Prop { name: name.into(), meta: vec![], kind: PropKind::Value(Value::Array { pod: Pod::F64, extent: 1, bytes, points: v.len() as u64 }) }
}
pub fn a_f32(name: &str, v: &[f32]) -> Prop {
    let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    Prop { name: name.into(), meta: vec![], kind: PropKind::Value(Value::Array { pod: Pod::F32, extent: 1, bytes, points: v.len() as u64 }) }
}
pub fn a_str(name: &str, v: &[String]) -> Prop {
    Prop { name: name.into(), meta: vec![], kind: PropKind::Value(Value::ArrayStr(v.to_vec())) }
}

// ---------------------------------------------------------------- AbcCoreOgawa writer
struct Writer {
    og: Ogawa,
    meta_map: HashMap<String, u32>,
    meta_order: Vec<String>,
    written: HashMap<([u64; 2], u64, bool), u64>,
}

fn push_hint(v: &mut Vec<u8>, val: u32, hint: u32) {
    let b = val.to_le_bytes();
    match hint {
        0 => v.push(b[0]),
        1 => v.extend_from_slice(&b[..2]),
        _ => v.extend_from_slice(&b),
    }
}

impl Writer {
    fn meta_index(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        if s.len() < 256 {
            if let Some(i) = self.meta_map.get(s) {
                return i + 1;
            }
            if self.meta_map.len() < 254 {
                let i = self.meta_map.len() as u32;
                self.meta_map.insert(s.to_string(), i);
                self.meta_order.push(s.to_string());
                return i + 1;
            }
        }
        255
    }

    /// Writes one sample block (16-byte key + payload) with de-duplication; returns child ref.
    fn write_sample(&mut self, digest: [u64; 2], payload: &[u8], is_str: bool) -> u64 {
        let key = (digest, payload.len() as u64, is_str);
        if payload.is_empty() {
            return EMPTY_DATA;
        }
        if let Some(&r) = self.written.get(&key) {
            return r;
        }
        let r = self.og.data(&[&digest_bytes(digest), payload]);
        self.written.insert(key, r);
        r
    }

    fn header_hash_bytes(name: &str, meta: &str, value: Option<(Pod, u8, bool)>) -> Vec<u8> {
        let mut d = Vec::new();
        d.extend_from_slice(name.as_bytes());
        d.extend_from_slice(meta.as_bytes());
        if let Some((pod, extent, is_scalar)) = value {
            d.push(pod as u8);
            d.push(extent);
            if is_scalar {
                d.push(0);
            }
            d.extend_from_slice(&1.0f64.to_le_bytes()); // time per cycle (identity sampling)
            push_hint(&mut d, 1, 2); // stored times
            d.extend_from_slice(&0.0f64.to_le_bytes());
        }
        d
    }

    /// Writes a value property group; returns (group ref, header bytes, hash).
    fn write_value(&mut self, name: &str, meta: &str, v: &Value) -> (u64, Vec<u8>, [u64; 2]) {
        let (is_scalar, pod, extent, digest, children, scalar_like) = match v {
            Value::Scalar { pod, extent, bytes } => {
                let dg = murmur3_x64_128(bytes);
                let r = self.write_sample(dg, bytes, false);
                (true, *pod, *extent, dg, vec![r], true)
            }
            Value::ScalarStr(s) => {
                let mut b = s.as_bytes().to_vec();
                b.push(0);
                let dg = murmur3_x64_128(&b);
                let r = self.write_sample(dg, &b, true);
                (true, Pod::Str, 1, dg, vec![r], true)
            }
            Value::Array { pod, extent, bytes, points } => {
                let dg = murmur3_x64_128(bytes);
                let r = self.write_sample(dg, bytes, false);
                // rank-1 non-string dims are not stored
                (false, *pod, *extent, dims_hash(dg, *points), vec![r, EMPTY_DATA], *points == 1)
            }
            Value::ArrayStr(list) => {
                let mut b = Vec::new();
                for s in list {
                    b.extend_from_slice(s.as_bytes());
                    b.push(0);
                }
                let dg = murmur3_x64_128(&b);
                let r = self.write_sample(dg, &b, true);
                let dims = self.og.data(&[&(list.len() as u64).to_le_bytes()]);
                (false, Pod::Str, 1, dims_hash(dg, list.len() as u64), vec![r, dims], list.len() == 1)
            }
        };
        let group = self.og.group(&children);
        // property hash: header + sample digest
        let mut h = Spooky::new();
        h.update(&Self::header_hash_bytes(name, meta, Some((pod, extent, is_scalar))));
        h.update(&digest_bytes(digest));
        let hash = h.finalize();
        // header (WritePropertyInfo), one constant sample
        let num_samples = 1u32;
        let max_size = (meta.len() as u32).max(name.len() as u32).max(num_samples);
        let hint = if max_size > 255 && max_size < 65536 {
            1
        } else if max_size >= 65536 {
            2
        } else {
            0
        };
        let mut info: u32 = 0x000c & (hint << 2);
        let mi = self.meta_index(meta);
        info |= 0xff00000 & (mi << 20);
        let ptype: u32 = if is_scalar { 1 } else { 2 };
        info |= 0x0003 & ptype;
        info |= scalar_like as u32;
        info |= 0x00f0 & ((pod as u32) << 4);
        info |= 0x800; // first == last changed == 0 (constant)
        info |= 0xff000 & ((extent as u32) << 12);
        info |= 0x400; // homogenous
        let mut hd = Vec::new();
        push_hint(&mut hd, info, 2);
        push_hint(&mut hd, num_samples, hint);
        push_hint(&mut hd, name.len() as u32, hint);
        hd.extend_from_slice(name.as_bytes());
        if mi == 0xff {
            push_hint(&mut hd, meta.len() as u32, hint);
            hd.extend_from_slice(meta.as_bytes());
        }
        (group, hd, hash)
    }

    /// Writes the children of a compound; returns (group ref, child hashes concatenated).
    fn write_compound_body(&mut self, props: &[Prop]) -> (u64, Vec<u8>) {
        let mut refs = Vec::new();
        let mut headers = Vec::new();
        let mut hashes = Vec::new();
        for p in props {
            let meta = ser_meta(&p.meta);
            match &p.kind {
                PropKind::Value(v) => {
                    let (g, hd, h) = self.write_value(&p.name, &meta, v);
                    refs.push(g);
                    headers.extend_from_slice(&hd);
                    hashes.extend_from_slice(&h[0].to_le_bytes());
                    hashes.extend_from_slice(&h[1].to_le_bytes());
                }
                PropKind::Compound(children) => {
                    let (g, child_hashes) = self.write_compound_body(children);
                    let mut h = Spooky::new();
                    if !child_hashes.is_empty() {
                        h.update(&child_hashes);
                    }
                    h.update(&Self::header_hash_bytes(&p.name, &meta, None));
                    let ch = h.finalize();
                    refs.push(g);
                    // compound header
                    let max_size = (meta.len() as u32).max(p.name.len() as u32);
                    let hint = if max_size > 255 && max_size < 65536 {
                        1
                    } else if max_size >= 65536 {
                        2
                    } else {
                        0
                    };
                    let mi = self.meta_index(&meta);
                    let info: u32 = (0x000c & (hint << 2)) | (0xff00000 & (mi << 20));
                    push_hint(&mut headers, info, 2);
                    push_hint(&mut headers, p.name.len() as u32, hint);
                    headers.extend_from_slice(p.name.as_bytes());
                    if mi == 0xff {
                        push_hint(&mut headers, meta.len() as u32, hint);
                        headers.extend_from_slice(meta.as_bytes());
                    }
                    hashes.extend_from_slice(&ch[0].to_le_bytes());
                    hashes.extend_from_slice(&ch[1].to_le_bytes());
                }
            }
        }
        if !headers.is_empty() {
            let d = self.og.data(&[&headers]);
            refs.push(d);
        }
        (self.og.group(&refs), hashes)
    }

    /// Writes an object group (properties, children, headers); returns (group ref, the
    /// "ioHash" state after writeHeaders) for the parent hash computation.
    fn write_object_body(&mut self, props: &[Prop], children: &[Obj]) -> (u64, Spooky) {
        let (pgroup, prop_hashes) = self.write_compound_body(props);
        let mut refs = vec![pgroup];
        let mut child_headers = Vec::new();
        let mut child_hashes = Vec::new();
        for c in children {
            let meta = ser_meta(&c.meta);
            let (g, mut h) = self.write_object_body(&c.props, &c.children);
            refs.push(g);
            if !meta.is_empty() {
                h.update(meta.as_bytes());
            }
            h.update(c.name.as_bytes());
            let oh = h.finalize();
            child_hashes.extend_from_slice(&oh[0].to_le_bytes());
            child_hashes.extend_from_slice(&oh[1].to_le_bytes());
            push_hint(&mut child_headers, c.name.len() as u32, 2);
            child_headers.extend_from_slice(c.name.as_bytes());
            let mi = self.meta_index(&meta);
            push_hint(&mut child_headers, mi, 0);
            if mi == 0xff {
                push_hint(&mut child_headers, meta.len() as u32, 2);
                child_headers.extend_from_slice(meta.as_bytes());
            }
        }
        // hashes: [data hash (properties), children hash]
        let mut dh = Spooky::new();
        if !prop_hashes.is_empty() {
            dh.update(&prop_hashes);
        }
        let d = dh.finalize();
        let mut io = Spooky::new();
        let c = if !child_hashes.is_empty() {
            io.update(&child_hashes);
            io.finalize()
        } else {
            [0, 0]
        };
        let mut hb = Vec::with_capacity(32);
        for x in [d[0], d[1], c[0], c[1]] {
            hb.extend_from_slice(&x.to_le_bytes());
        }
        io.update(&hb[..16]);
        child_headers.extend_from_slice(&hb);
        refs.push(self.og.data(&[&child_headers]));
        (self.og.group(&refs), io)
    }
}

fn dims_hash(digest: [u64; 2], points: u64) -> [u64; 2] {
    let mut h = Spooky::new();
    h.update(&points.to_le_bytes());
    h.update(&digest_bytes(digest));
    h.finalize()
}

/// Serialize an archive whose top object has the given children.
pub fn write_archive(top_children: &[Obj], app_meta: &str) -> Vec<u8> {
    let mut w = Writer { og: Ogawa::new(), meta_map: HashMap::new(), meta_order: Vec::new(), written: HashMap::new() };
    let v0 = w.og.data(&[&0i32.to_le_bytes()]); // ALEMBIC_OGAWA_FILE_VERSION
    let v1 = w.og.data(&[&10808i32.to_le_bytes()]); // library version 1.8.8
    let (top, _) = w.write_object_body(&[], top_children);
    let archive_meta = format!("_ai_AlembicVersion={app_meta}");
    let md = w.og.data(&[archive_meta.as_bytes()]);
    // time sampling 0: identity, max 1 sample
    let mut ts = Vec::new();
    push_hint(&mut ts, 1, 2);
    ts.extend_from_slice(&1.0f64.to_le_bytes());
    push_hint(&mut ts, 1, 2);
    ts.extend_from_slice(&0.0f64.to_le_bytes());
    let tsd = w.og.data(&[&ts]);
    let mm = if w.meta_order.is_empty() {
        EMPTY_DATA
    } else {
        let mut b = Vec::new();
        for s in &w.meta_order {
            b.push(s.len() as u8);
            b.extend_from_slice(s.as_bytes());
        }
        w.og.data(&[&b])
    };
    let root = w.og.group(&[v0, v1, top, md, tsd, mm]);
    w.og.finish(root)
}

// ---------------------------------------------------------------- AbcGeom helpers
fn xform_meta() -> Vec<(&'static str, String)> {
    vec![("schema", "AbcGeom_Xform_v3".into()), ("schemaObjTitle", "AbcGeom_Xform_v3:.xform".into())]
}

/// Xform object; `matrix`: Imath M44d values (row-major in memory), None = no sample.
pub fn xform(name: &str, matrix: Option<[f64; 16]>, extra_props: Vec<Prop>, children: Vec<Obj>) -> Obj {
    let mut xp = Vec::new();
    if let Some(m) = matrix {
        xp.push(s_bool(".inherits", true));
        xp.push(scalar(".ops", Pod::U8, 1, vec![48])); // kMatrixOperation, hint 0
        xp.push(scalar(".vals", Pod::F64, 16, m.iter().flat_map(|x| x.to_le_bytes()).collect()));
        let ident = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        if m.iter().zip(ident.iter()).any(|(a, b)| (a - b).abs() > 1e-12) {
            xp.push(s_bool("isNotConstantIdentity", true));
        }
    }
    let mut props = vec![compound(".xform", vec![("schema", "AbcGeom_Xform_v3".into())], xp)];
    props.extend(extra_props);
    Obj { name: name.into(), meta: xform_meta(), props, children }
}

pub fn visibility_hidden() -> Prop {
    scalar("visible", Pod::I8, 1, vec![0])
}

pub fn camera(name: &str, core: Option<[f64; 16]>, user: Vec<Prop>) -> Obj {
    let mut geom = Vec::new();
    match core {
        Some(c) => geom.push(scalar(".core", Pod::F64, 16, c.iter().flat_map(|x| x.to_le_bytes()).collect())),
        None => {
            // AliceVision always sets a sample; keep a default one
            let d = default_camera_core();
            geom.push(scalar(".core", Pod::F64, 16, d.iter().flat_map(|x| x.to_le_bytes()).collect()))
        }
    }
    geom.push(compound(".userProperties", vec![], user));
    Obj {
        name: name.into(),
        meta: vec![("schema", "AbcGeom_Camera_v1".into()), ("schemaObjTitle", "AbcGeom_Camera_v1:.geom".into())],
        props: vec![compound(".geom", vec![("schema", "AbcGeom_Camera_v1".into())], geom)],
        children: vec![],
    }
}

pub fn default_camera_core() -> [f64; 16] {
    [35.0, 3.6, 0.0, 2.4, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 5.6, 5.0, 0.0, 0.020833333333333332, 0.1, 100000.0]
}

/// Points object (AbcGeom_Points_v1) with optional color geom param and user properties.
pub fn points(name: &str, pos: &[[f32; 3]], colors: Option<&[[f32; 3]]>, user: Vec<Prop>) -> Obj {
    let mut bmin = [f64::MAX; 3];
    let mut bmax = [-f64::MAX; 3];
    for p in pos {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k] as f64);
            bmax[k] = bmax[k].max(p[k] as f64);
        }
    }
    let bnds: Vec<u8> = bmin.iter().chain(bmax.iter()).flat_map(|x| x.to_le_bytes()).collect();
    let pbytes: Vec<u8> = pos.iter().flat_map(|p| p.iter().flat_map(|x| x.to_le_bytes())).collect();
    let ids: Vec<u8> = (0..pos.len() as u64).flat_map(|i| i.to_le_bytes()).collect();
    let mut geom = vec![
        Prop { name: ".selfBnds".into(), meta: vec![("interpretation", "box".into())], kind: PropKind::Value(Value::Scalar { pod: Pod::F64, extent: 6, bytes: bnds }) },
        Prop {
            name: "P".into(),
            meta: vec![("geoScope", "var".into()), ("interpretation", "point".into())],
            kind: PropKind::Value(Value::Array { pod: Pod::F32, extent: 3, bytes: pbytes, points: pos.len() as u64 }),
        },
        Prop { name: ".pointIds".into(), meta: vec![("geoScope", "var".into())], kind: PropKind::Value(Value::Array { pod: Pod::U64, extent: 1, bytes: ids, points: pos.len() as u64 }) },
    ];
    if let Some(c) = colors {
        let cb: Vec<u8> = c.iter().flat_map(|p| p.iter().flat_map(|x| x.to_le_bytes())).collect();
        geom.push(compound(
            ".arbGeomParams",
            vec![],
            vec![Prop {
                name: "color".into(),
                meta: vec![
                    ("arrayExtent", "1".into()),
                    ("geoScope", "vtx".into()),
                    ("interpretation", "rgb".into()),
                    ("isGeomParam", "true".into()),
                    ("podExtent", "3".into()),
                    ("podName", "float32_t".into()),
                ],
                kind: PropKind::Value(Value::Array { pod: Pod::F32, extent: 3, bytes: cb, points: c.len() as u64 }),
            }],
        ));
    }
    geom.push(compound(".userProperties", vec![], user));
    Obj {
        name: name.into(),
        meta: vec![
            ("schema", "AbcGeom_Points_v1".into()),
            ("schemaBaseType", "AbcGeom_GeomBase_v1".into()),
            ("schemaObjTitle", "AbcGeom_Points_v1:.geom".into()),
        ],
        props: vec![compound(".geom", vec![("schema", "AbcGeom_Points_v1".into()), ("schemaBaseType", "AbcGeom_GeomBase_v1".into())], geom)],
        children: vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hex(d: [u64; 2]) -> String {
        digest_bytes(d).iter().map(|b| format!("{b:02x}")).collect()
    }
    #[test]
    fn murmur_matches_alembic_key() {
        // mvg_ABC_version = [1, 2, 12] in AliceVision sfm.abc has key 49fc93ca3971e3de60852d0730e31df8
        let b: Vec<u8> = [1u32, 2, 12].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(hex(murmur3_x64_128(&b)), "49fc93ca3971e3de60852d0730e31df8");
    }
}
