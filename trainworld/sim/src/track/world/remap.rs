//! One remap carrying every positional reference (path entry, platform, waypoint, run stop) across a split,
//! a join or an anchor cut (T-5532, R3/R22/R25/R32).

use super::*;
use crate::track::net::{entry_part, path_dir, path_edge, path_key, path_part, with_part, with_piece, LineData, Network, PathEntry, PlatformAt, Where};
use crate::track::runs::RunStop;
use crate::track::tracks::{Tracks, MAX_TRACKS};
use crate::track::vias::Via;

/// One piece carried onto a joined piece, with its offset, cut base, track-key map and anchor stations.
#[derive(Clone, Debug, PartialEq)]
pub struct JoinPart {
    pub(crate) piece: u32,
    pub(crate) flip: bool,
    pub(crate) len: f64,
    pub(crate) off: f64,
    pub(crate) base: u32,
    pub(crate) keys: [u8; MAX_TRACKS],
    pub(crate) stations: Vec<u32>,
}

impl JoinPart {
    pub(crate) fn new(net: &Network, onto: &Tracks, piece: u32, flip: bool, off: f64, base: u32) -> Self {
        let len = net.edge_len[piece as usize];
        let stations: Vec<u32> = net.stops_cut_on(piece).collect();
        let mut keys = std::array::from_fn(|i| i as u8);
        let recs = &net.edge_recs[piece as usize];
        for r in recs.recs() {
            if let Some(slot) = keys.get_mut(r.key as usize) {
                *slot = onto.joined_key(recs, r.key, flip);
            }
        }
        Self { piece, flip, len, off, base, keys, stations }
    }

    pub(crate) fn key(&self, k: u8) -> u8 {
        self.keys.get(k as usize).copied().unwrap_or(k)
    }
}

/// How one structural edit renames pieces, track keys, parts and chainage.
pub(crate) enum TrackRemap {
    Split { edge: u32, new_edge: u32, len1: f64, c: u32 },
    #[cfg_attr(not(any(test, feature = "track-api")), allow(dead_code))]
    Cut { edge: u32, k: u32 },
    #[cfg_attr(not(any(test, feature = "track-api")), allow(dead_code))]
    Uncut { edge: u32, k: u32 },
    Join { onto: u32, parts: Vec<JoinPart> },
}

impl TrackRemap {
    fn has_piece(&self, piece: u32) -> bool {
        match self {
            Self::Split { edge, .. } | Self::Cut { edge, .. } | Self::Uncut { edge, .. } => piece == *edge,
            Self::Join { parts, .. } => parts.iter().any(|p| p.piece == piece),
        }
    }

    /// Split and Cut share one part-splitting rule: part `c` becomes two parts in running order, and parts past `c`
    /// shift onto `into` from `base`.
    fn cut(p: PathEntry, edge: u32, c: u32, into: u32, base: u32) -> (PathEntry, Option<PathEntry>) {
        let j = path_part(p);
        if path_edge(p) != edge || j < c {
            (p, None)
        } else if j > c {
            (with_part(with_piece(p, into), base + j - c), None)
        } else {
            let second = with_part(with_piece(p, into), base);
            if path_dir(p) == 0 { (p, Some(second)) } else { (second, Some(p)) }
        }
    }

    /// One path entry remapped into one entry, or two in running order across a new split or cut.
    pub(crate) fn entry(&self, p: PathEntry) -> (PathEntry, Option<PathEntry>) {
        match self {
            Self::Split { edge, new_edge, c, .. } => Self::cut(p, *edge, *c, *new_edge, 0),
            Self::Cut { edge, k } => Self::cut(p, *edge, *k, *edge, k + 1),
            Self::Uncut { edge, k } => {
                let j = path_part(p);
                if path_edge(p) == *edge && j > *k { (with_part(p, j - 1), None) } else { (p, None) }
            }
            Self::Join { onto, parts } => {
                let pe = path_edge(p);
                let Some(part) = parts.iter().find(|x| x.piece == pe) else { return (p, None) };
                let j = path_part(p);
                let cuts = part.stations.len() as u32;
                let np = part.base + if part.flip { cuts.saturating_sub(j) } else { j };
                (entry_part(*onto, part.key(path_key(p)), np, path_dir(p) ^ part.flip as u32), None)
            }
        }
    }

    /// A path remapped, deduplicating consecutive equal entries (collapsing parts across a removed cut or joined joint).
    pub(crate) fn path(&self, entries: &[PathEntry]) -> Vec<PathEntry> {
        let mut out = Vec::with_capacity(entries.len() + 1);
        for &p in entries {
            let (a, b) = self.entry(p);
            if out.last() != Some(&a) {
                out.push(a);
            }
            if let Some(b) = b {
                if out.last() != Some(&b) {
                    out.push(b);
                }
            }
        }
        out
    }

    /// One positional place `(piece, key, s)` remapped as `(new_piece, new_key, new_s, flipped)`.
    pub(crate) fn place(&self, piece: u32, key: u8, s: f64) -> Option<(u32, u8, f64, bool)> {
        match self {
            Self::Split { edge, new_edge, len1, .. } if piece == *edge && s >= *len1 => {
                Some((*new_edge, key, s - *len1, false))
            }
            Self::Join { onto, parts } => {
                let p = parts.iter().find(|p| p.piece == piece)?;
                Some((*onto, p.key(key), p.off + if p.flip { p.len - s } else { s }, p.flip))
            }
            _ => None,
        }
    }

    /// A platform carried across the remap; returns whether it changed.
    pub(crate) fn platform(&self, a: &mut PlatformAt) -> bool {
        let PlatformAt::On { piece, key, along: Where::Mid(mid), face } = a else { return false };
        let Some((np, nk, nm, flip)) = self.place(*piece, *key, *mid) else { return false };
        let nf = if flip { net::spread_face_swap(*face) } else { *face };
        if np == *piece && nk == *key && nm == *mid && nf == *face {
            return false;
        }
        (*piece, *key, *mid, *face) = (np, nk, nm, nf);
        true
    }

    /// A waypoint carried across the remap; returns whether it changed.
    pub(crate) fn via(&self, v: &mut Via) -> bool {
        let Some((np, nk, ns, _)) = self.place(v.piece, v.key, v.s as f64) else { return false };
        let ns = ns as f32;
        if np == v.piece && nk == v.key && ns == v.s {
            return false;
        }
        (v.piece, v.key, v.s) = (np, nk, ns);
        true
    }

    /// A run stop carried across a join; returns whether it changed.
    pub(crate) fn stop(&self, s: &mut RunStop) -> bool {
        let Self::Join { parts, .. } = self else { return false };
        if s.side >= 2 {
            return false;
        }
        let Some(p) = parts.iter().find(|p| p.stations.contains(&s.node)) else { return false };
        let mut changed = false;
        if p.flip {
            s.side ^= 1;
            changed = true;
        }
        if let Some(k) = s.place {
            let nk = p.key(k);
            if nk != k {
                s.place = Some(nk);
                changed = true;
            }
        }
        changed
    }

    /// Every reference on a line carried across the remap; returns whether anything changed.
    pub(crate) fn line(&self, d: &mut LineData) -> bool {
        let mut changed = false;
        let next = self.path(&d.path);
        if next != d.path {
            d.path = next;
            changed = true;
        }
        if let Some(b) = &mut d.back {
            let next = self.path(&b.path);
            if next != b.path {
                b.path = next;
                changed = true;
            }
        }
        for v in &mut d.vias {
            changed |= self.via(v);
        }
        for s in d.runs.iter_mut().flatten() {
            changed |= self.stop(s);
        }
        changed
    }

    /// Whether line `l` in `net` holds any reference this remap may rewrite.
    pub(crate) fn touches(&self, net: &Network, l: u32) -> bool {
        if net.line_path(l).iter().any(|&p| self.has_piece(path_edge(p))) {
            return true;
        }
        if net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| b.path.iter().any(|&p| self.has_piece(path_edge(p)))) {
            return true;
        }
        if net.line_vias(l).iter().any(|v| self.has_piece(v.piece)) {
            return true;
        }
        if let Self::Join { parts, .. } = self {
            if net.line_runs(l).iter().flatten().any(|s| s.side < 2 && parts.iter().any(|p| p.stations.contains(&s.node))) {
                return true;
            }
        }
        false
    }

    /// `Op::Station` for each station in `nodes` whose platforms changed.
    pub(crate) fn station_ops(&self, net: &Network, nodes: impl IntoIterator<Item = u32>) -> Vec<Op> {
        let mut ops = vec![];
        for m in nodes {
            let Some(mut d) = net.station_data(m) else { continue };
            let mut changed = false;
            for a in d.at.all_mut() {
                changed |= self.platform(a);
            }
            if changed {
                ops.push(Op::Station { node: m, data: Some(d) });
            }
        }
        ops
    }

    /// `station_ops` over every station carried by a `Join`.
    pub(crate) fn carried_stations(&self, net: &Network) -> Vec<Op> {
        match self {
            Self::Join { parts, .. } => self.station_ops(net, parts.iter().flat_map(|p| p.stations.iter().copied())),
            _ => vec![],
        }
    }
}

/// Carry every line touched by `remaps` in one pass, reading lines already rewritten in `prior` from `prior`.
pub(crate) fn carry_lines(net: &Network, ops: &mut Vec<Op>, prior: &[Op], remaps: &[TrackRemap]) {
    if remaps.is_empty() {
        return;
    }
    ops::lines_renamed(
        net,
        ops,
        prior,
        |l| remaps.iter().any(|r| r.touches(net, l)),
        |d| remaps.iter().fold(false, |any, r| r.line(d) | any),
    );
}

#[cfg(test)]
#[path = "remap_tests.rs"]
mod tests;
