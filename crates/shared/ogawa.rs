// Copyright (c) 2026 natowi
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use anyhow::{bail, Context, Result};
use std::fs;
use std::path::Path;

const DATA_FLAG: u64 = 1 << 63;
const OFFSET_MASK: u64 = DATA_FLAG - 1;

#[derive(Debug, Clone, Copy)]
pub enum Child { Group(u64), Data(u64) }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertyKind { Compound, Scalar, Array }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PodType { Boolean, Uint8, Int8, Uint16, Int16, Uint32, Int32, Uint64, Int64, Float16, Float32, Float64, String, Wstring }

#[derive(Debug, Clone)]
pub struct PropertyHeader {
    pub name: String,
    pub kind: PropertyKind,
    pub pod: Option<PodType>,
    pub extent: u8,
    pub next_sample: u32,
    pub first_changed: u32,
    pub last_changed: u32,
    pub size_hint: u8,
}

pub struct OgawaFile { bytes: Vec<u8>, root: u64 }

impl OgawaFile {
    pub fn open(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("cannot read Ogawa file {}", path.display()))?;
        if bytes.len() < 16 || &bytes[..5] != b"Ogawa" || bytes[5] != 0xff || bytes[6] != 0 || bytes[7] != 1 { bail!("invalid or unsupported Ogawa header"); }
        let root = read_u64(&bytes, 8)?; if root as usize >= bytes.len() { bail!("Ogawa root offset outside file"); }
        Ok(Self { bytes, root })
    }

    pub fn root(&self) -> Group<'_> { Group { file: self, offset: self.root } }
    pub fn group(&self, offset: u64) -> Group<'_> { Group { file: self, offset } }
    pub fn data(&self, offset: u64) -> Result<&[u8]> { data_at(&self.bytes, offset) }
}

#[derive(Clone, Copy)]
pub struct Group<'a> { file: &'a OgawaFile, offset: u64 }
impl<'a> Group<'a> {
    pub fn offset(&self) -> u64 { self.offset }
    pub fn file(&self) -> &'a OgawaFile { self.file }
    pub fn children(&self) -> Result<Vec<Child>> {
        if self.offset == 0 { return Ok(Vec::new()); }
        let count = read_u64(&self.file.bytes, self.offset)? as usize;
        let table = self.offset.checked_add(8).and_then(|v| v.checked_add((count as u64).saturating_mul(8))).context("Ogawa group table overflow")?;
        if table as usize > self.file.bytes.len() { bail!("Ogawa group table outside file"); }
        let mut result = Vec::with_capacity(count);
        for index in 0..count { let raw = read_u64(&self.file.bytes, self.offset + 8 + index as u64 * 8)?; result.push(if raw & DATA_FLAG != 0 { Child::Data(raw & OFFSET_MASK) } else { Child::Group(raw) }); }
        Ok(result)
    }
    pub fn child_group(&self, index: usize) -> Result<Group<'a>> { match self.children()?.get(index).copied() { Some(Child::Group(offset)) => Ok(Group { file: self.file, offset }), _ => bail!("Ogawa child is not a group") } }
    pub fn child_data(&self, index: usize) -> Result<&'a [u8]> { match self.children()?.get(index).copied() { Some(Child::Data(offset)) => self.file.data(offset), _ => bail!("Ogawa child is not data") } }

    /// AliceVision/Alembic stores the property-header stream as the last data
    /// child of a compound property group.  This follows Alembic's
    /// ReadPropertyHeaders implementation and is intentionally independent of
    /// the native Alembic DLL.
    pub fn property_headers(&self) -> Result<Vec<PropertyHeader>> {
        let children = self.children()?;
        let Some(Child::Data(offset)) = children.last().copied() else { return Ok(Vec::new()); };
        parse_property_headers(self.file.data(offset)?)
    }

    pub fn scalar_sample(&self, sample: usize) -> Result<&'a [u8]> {
        match self.children()?.get(sample).copied() {
            Some(Child::Data(offset)) => {
                let data = self.file.data(offset)?;
                Ok(if data.len() >= 16 { &data[16..] } else { &[] })
            }
            _ => bail!("Ogawa scalar sample is not data"),
        }
    }

    pub fn array_sample(&self, sample: usize) -> Result<(&'a [u8], &'a [u8])> {
        let children = self.children()?;
        let data_index = sample.checked_mul(2).context("array sample index overflow")?;
        let dims_index = data_index + 1;
        let Child::Data(data_offset) = children.get(data_index).copied().context("missing array sample")? else { bail!("array sample data is not data") };
        let Child::Data(dims_offset) = children.get(dims_index).copied().context("missing array dimensions")? else { bail!("array sample dimensions are not data") };
        let data = self.file.data(data_offset)?;
        let dims = self.file.data(dims_offset)?;
        Ok((if data.len() >= 16 { &data[16..] } else { &[] }, dims))
    }

    pub fn property_group(&self, name: &str) -> Result<Option<Group<'a>>> {
        let headers = self.property_headers()?;
        let Some(index) = headers.iter().position(|header| header.name == name) else { return Ok(None); };
        match self.children()?.get(index).copied() {
            Some(Child::Group(offset)) => Ok(Some(Group { file: self.file, offset })),
            _ => bail!("Alembic property '{}' has no backing group", name),
        }
    }

    pub fn scalar_property(&self, name: &str) -> Result<Option<&'a [u8]>> {
        let Some(group) = self.property_group(name)? else { return Ok(None); };
        Ok(Some(group.scalar_sample(0)?))
    }

    pub fn array_property(&self, name: &str) -> Result<Option<(&'a [u8], &'a [u8])>> {
        let Some(group) = self.property_group(name)? else { return Ok(None); };
        Ok(Some(group.array_sample(0)?))
    }
}

fn parse_property_headers(bytes: &[u8]) -> Result<Vec<PropertyHeader>> {
    let mut pos = 0usize;
    let mut headers = Vec::new();
    while pos < bytes.len() {
        let info = read_u32(bytes, &mut pos)?;
        let kind = match info & 3 { 0 => PropertyKind::Compound, 1 => PropertyKind::Scalar, _ => PropertyKind::Array };
        let size_hint = ((info >> 2) & 3) as u8;
        let (pod, extent, next_sample, first_changed, last_changed) = if kind == PropertyKind::Compound {
            (None, 1, 0, 0, 0)
        } else {
            let pod = pod_from_nibble(((info >> 4) & 0xf) as u8)?;
            let extent = ((info >> 12) & 0xff) as u8;
            let next = read_hint_u32(bytes, &mut pos, size_hint)?;
            let (first, last) = if info & 0x200 != 0 {
                (read_hint_u32(bytes, &mut pos, size_hint)?, read_hint_u32(bytes, &mut pos, size_hint)?)
            } else if info & 0x800 != 0 { (0, 0) } else { (1, next.saturating_sub(1)) };
            if info & 0x100 != 0 { let _ = read_hint_u32(bytes, &mut pos, size_hint)?; }
            (Some(pod), extent, next, first, last)
        };
        let name_len = read_hint_u32(bytes, &mut pos, size_hint)? as usize;
        if name_len == 0 || pos.checked_add(name_len).map_or(true, |v| v > bytes.len()) { bail!("invalid Alembic property name length") }
        let name = String::from_utf8_lossy(&bytes[pos..pos + name_len]).into_owned();
        pos += name_len;
        let metadata_index = (info >> 20) & 0xff;
        if metadata_index == 0xff { let metadata_len = read_hint_u32(bytes, &mut pos, size_hint)? as usize; pos = pos.checked_add(metadata_len).context("metadata overflow")?; if pos > bytes.len() { bail!("invalid Alembic property metadata") } }
        headers.push(PropertyHeader { name, kind, pod: pod, extent, next_sample, first_changed, last_changed, size_hint });
    }
    Ok(headers)
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    if *pos + 4 > bytes.len() { bail!("truncated Alembic property header") }
    let value = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap()); *pos += 4; Ok(value)
}

fn read_hint_u32(bytes: &[u8], pos: &mut usize, hint: u8) -> Result<u32> {
    match hint { 0 => { if *pos >= bytes.len() { bail!("truncated Alembic compact integer") }; let v = bytes[*pos] as u32; *pos += 1; Ok(v) },
        1 => { if *pos + 2 > bytes.len() { bail!("truncated Alembic compact integer") }; let v = u16::from_le_bytes(bytes[*pos..*pos + 2].try_into().unwrap()) as u32; *pos += 2; Ok(v) },
        2 => read_u32(bytes, pos), _ => bail!("invalid Alembic property size hint") }
}

fn pod_from_nibble(value: u8) -> Result<PodType> {
    Ok(match value { 0 => PodType::Boolean, 1 => PodType::Uint8, 2 => PodType::Int8, 3 => PodType::Uint16, 4 => PodType::Int16, 5 => PodType::Uint32, 6 => PodType::Int32, 7 => PodType::Uint64, 8 => PodType::Int64, 9 => PodType::Float16, 10 => PodType::Float32, 11 => PodType::Float64, 12 => PodType::String, 13 => PodType::Wstring, _ => bail!("invalid Alembic POD type {value}") })
}

fn read_u64(bytes: &[u8], offset: u64) -> Result<u64> { let start = offset as usize; let end = start.checked_add(8).context("Ogawa offset overflow")?; if end > bytes.len() { bail!("Ogawa read outside file"); } Ok(u64::from_le_bytes(bytes[start..end].try_into().unwrap())) }
fn data_at(bytes: &[u8], offset: u64) -> Result<&[u8]> { if offset == 0 { return Ok(&[]); } let size = read_u64(bytes, offset)?; let start = (offset + 8) as usize; let end = start.checked_add(size as usize).context("Ogawa data size overflow")?; if end > bytes.len() { bail!("Ogawa data outside file"); } Ok(&bytes[start..end]) }

#[cfg(test)]
mod tests {
    use super::*;

    /// Optional check against a real Meshroom `sfm.abc`: set FAST_TEST_SFM_ABC to its path.
    fn sample_archive() -> Option<std::path::PathBuf> {
        std::env::var_os("FAST_TEST_SFM_ABC").map(std::path::PathBuf::from).filter(|p| p.is_file())
    }

    #[test]
    fn reads_ogawa_header() {
        let Some(path) = sample_archive() else { return; };
        let archive = OgawaFile::open(&path).unwrap(); let root = archive.root(); let children = root.children().unwrap();
        assert!(children.len() >= 6); assert!(matches!(children[0], Child::Data(_))); assert!(matches!(children[2], Child::Group(_))); assert_eq!(root.child_data(0).unwrap().len(), 4);
    }
}
