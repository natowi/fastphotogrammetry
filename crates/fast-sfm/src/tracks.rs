// Copyright (c) 2026 natowi
// Portions of this file are based on AliceVision (https://github.com/alicevision/AliceVision),
// Copyright (c) AliceVision contributors, licensed under the MPL 2.0.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Track building (union-find over pairwise matches), equivalent to AliceVision TracksBuilder:
//! filterTrackForks=true: tracks containing two different features of the same view ("forks")
//! are discarded; filterTrackForks=false: forked tracks are kept with one feature per view.
//! Tracks observed in fewer than minInputTrackLength views are discarded.
//! Also: per-pair match count filtering (minNumberOfMatches / maxNumberOfMatches).

use crate::io::PairMatches;
use std::collections::HashMap;

pub struct Track {
    pub desc: u8,
    /// (view index, feature index), sorted by view index, at most one per view
    pub obs: Vec<(u32, u32)>,
}

struct Dsu {
    p: Vec<u32>,
    r: Vec<u8>,
}
impl Dsu {
    fn new(n: usize) -> Self {
        Dsu { p: (0..n as u32).collect(), r: vec![0; n] }
    }
    fn find(&mut self, mut x: u32) -> u32 {
        while self.p[x as usize] != x {
            let gp = self.p[self.p[x as usize] as usize];
            self.p[x as usize] = gp;
            x = gp;
        }
        x
    }
    fn union(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        if a == b {
            return;
        }
        let (ra, rb) = (self.r[a as usize], self.r[b as usize]);
        if ra < rb {
            self.p[a as usize] = b;
        } else if ra > rb {
            self.p[b as usize] = a;
        } else {
            self.p[b as usize] = a;
            self.r[a as usize] += 1;
        }
    }
}

/// `nfeat[view][desc]` = number of features; `view_index` maps view id -> index.
pub fn build_tracks(matches: &PairMatches, nfeat: &[Vec<usize>], view_index: &HashMap<u32, usize>, min_len: usize, filter_forks: bool) -> Vec<Track> {
    let ndesc = nfeat.first().map(|v| v.len()).unwrap_or(0);
    // node offset per (view, desc)
    let mut offset = vec![vec![0u32; ndesc]; nfeat.len()];
    let mut total: u64 = 0;
    for v in 0..nfeat.len() {
        for d in 0..ndesc {
            offset[v][d] = total as u32;
            total += nfeat[v][d] as u64;
        }
    }
    let mut dsu = Dsu::new(total as usize);
    let mut used = vec![false; total as usize];
    for (&(a, b), list) in matches {
        let (Some(&va), Some(&vb)) = (view_index.get(&a), view_index.get(&b)) else { continue };
        for &(d, i, j) in list {
            let d = d as usize;
            if (i as usize) >= nfeat[va][d] || (j as usize) >= nfeat[vb][d] {
                continue;
            }
            let na = offset[va][d] + i;
            let nb = offset[vb][d] + j;
            used[na as usize] = true;
            used[nb as usize] = true;
            dsu.union(na, nb);
        }
    }
    // node -> (view, desc, feat)
    let mut node_info = Vec::with_capacity(total as usize);
    for v in 0..nfeat.len() {
        for d in 0..ndesc {
            for f in 0..nfeat[v][d] {
                node_info.push((v as u32, d as u8, f as u32));
            }
        }
    }
    let mut groups: HashMap<u32, Vec<u32>> = HashMap::new();
    for n in 0..total as u32 {
        if used[n as usize] {
            let r = dsu.find(n);
            groups.entry(r).or_default().push(n);
        }
    }
    let mut roots: Vec<u32> = groups.keys().copied().collect();
    roots.sort_unstable();
    let mut tracks = Vec::new();
    for r in roots {
        let nodes = &groups[&r];
        let mut obs: Vec<(u32, u32)> = nodes.iter().map(|&n| (node_info[n as usize].0, node_info[n as usize].2)).collect();
        obs.sort_unstable();
        let fork = obs.windows(2).any(|w| w[0].0 == w[1].0);
        if fork {
            if filter_forks {
                continue;
            }
            // keep one feature per view (obs is sorted: smallest feature index first)
            obs.dedup_by_key(|o| o.0);
        }
        if obs.len() < min_len {
            continue;
        }
        tracks.push(Track { desc: node_info[nodes[0] as usize].1, obs });
    }
    tracks
}

/// AliceVision matching::filterTopMatches: per image pair and describer type, pairs with fewer
/// than `min` matches are cleared, pairs with more than `max` keep their first `max` matches
/// (file order = best matches first). 0 disables a bound. Returns (pairs cleared, matches removed).
pub fn filter_matches(matches: &mut PairMatches, min: usize, max: usize) -> (usize, usize) {
    if min == 0 && max == 0 {
        return (0, 0);
    }
    let mut cleared = 0;
    let mut removed = 0;
    for list in matches.values_mut() {
        let mut descs: Vec<u8> = list.iter().map(|m| m.0).collect();
        descs.sort_unstable();
        descs.dedup();
        let mut keep = Vec::with_capacity(list.len());
        for d in descs {
            let sub: Vec<(u8, u32, u32)> = list.iter().copied().filter(|m| m.0 == d).collect();
            if min > 0 && sub.len() < min {
                cleared += 1;
                removed += sub.len();
            } else if max > 0 && sub.len() > max {
                removed += sub.len() - max;
                keep.extend_from_slice(&sub[..max]);
            } else {
                keep.extend(sub);
            }
        }
        *list = keep;
    }
    matches.retain(|_, l| !l.is_empty());
    (cleared, removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn forks_and_filter() {
        // view0 f0 <-> view1 f0, view0 f0 <-> view1 f1 (fork in view1), view1 f1 <-> view2 f0
        let mut m: PairMatches = Default::default();
        m.insert((0, 1), vec![(0, 0, 0), (0, 0, 1)]);
        m.insert((1, 2), vec![(0, 1, 0)]);
        let vi: HashMap<u32, usize> = (0..3).map(|i| (i, i as usize)).collect();
        let nf = vec![vec![4], vec![4], vec![4]];
        assert_eq!(build_tracks(&m, &nf, &vi, 2, true).len(), 0);
        let t = build_tracks(&m, &nf, &vi, 2, false);
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].obs, vec![(0, 0), (1, 0), (2, 0)]);
        let mut m2 = m.clone();
        assert_eq!(filter_matches(&mut m2, 2, 0), (1, 1));
        assert_eq!(m2.len(), 1);
        let mut m3 = m.clone();
        assert_eq!(filter_matches(&mut m3, 0, 1), (0, 1));
        assert_eq!(m3[&(0, 1)], vec![(0, 0, 0)]);
    }
}
