//! One remap carrying every positional reference (path entry, platform, waypoint, run stop) across a split,
//! a join or an anchor cut (T-5532, R3/R22/R25/R32).

use super::*;
use crate::track::net::{entry_part, path_dir, path_edge, path_key, path_part, with_part, with_piece, LineData, Network, PathEntry, PlatformAt, PlatformsAt, Where};
use crate::track::runs::RunStop;
use crate::track::tracks::{Tracks, MAX_TRACKS};
use crate::track::vias::Via;

/// One piece carried onto a joined piece, with its offset, cut base, track-key map, anchor cut count and stations.
#[derive(Clone, Debug, PartialEq)]
pub struct JoinPart {
    pub(crate) piece: u32,
    pub(crate) flip: bool,
    pub(crate) len: f64,
    pub(crate) off: f64,
    pub(crate) base: u32,
    pub(crate) keys: [u8; MAX_TRACKS],
    pub(crate) cuts: u32,
    pub(crate) stations: Vec<u32>,
}

impl JoinPart {
    pub(crate) fn new(net: &Network, onto: &Tracks, piece: u32, flip: bool, off: f64, base: u32) -> Self {
        let len = net.edge_len[piece as usize];
        let mut stations: Vec<u32> = net.stops_cut_on(piece).collect();
        let cuts = stations.len() as u32;
        for n in net.homed_ends(piece) {
            if !stations.contains(&n) {
                stations.push(n);
            }
        }
        let mut keys = std::array::from_fn(|i| i as u8);
        let recs = &net.edge_recs[piece as usize];
        for r in recs.recs() {
            if let Some(slot) = keys.get_mut(r.key as usize) {
                *slot = onto.joined_key(recs, r.key, flip);
            }
        }
        Self { piece, flip, len, off, base, keys, cuts, stations }
    }

    pub(crate) fn key(&self, k: u8) -> u8 {
        self.keys.get(k as usize).copied().unwrap_or(k)
    }
}

/// How one structural edit renames pieces, track keys, parts and chainage.
#[derive(Clone, Debug)]
pub(crate) enum TrackRemap {
    Split { edge: u32, new_edge: u32, len1: f64, c: u32 },
    #[cfg_attr(not(any(test, feature = "track-api")), allow(dead_code))]
    Cut { edge: u32, k: u32 },
    #[cfg_attr(not(any(test, feature = "track-api")), allow(dead_code))]
    Uncut { edge: u32, k: u32 },
    Join { onto: u32, parts: Vec<JoinPart> },
    /// T-5914: station at `node` handed from deleted home piece `from` (`End(end)`) to `to` (if any), with `flip`
    /// where both pieces meet at the same end and therefore run opposite ways.
    Hand { node: u32, from: u32, end: u8, to: Option<(u32, u8)>, flip: bool, keys: [Option<u8>; MAX_TRACKS] },
    /// T-5861: station at `node` given its home piece, with `flip` where that piece runs against the node's axis as it
    /// was, and `keys` naming each old axis slot's track on the home piece (all None for a station by its node's axis).
    Home { node: u32, flip: bool, keys: [Option<u8>; MAX_TRACKS] },
}

impl TrackRemap {
    /// Build a `Hand` remap for station `node` whose home piece `from` is about to be deleted (while `from` is live).
    pub(crate) fn hand(net: &Network, node: u32, from: u32) -> Self {
        let end = match net.home_of(node) {
            Some((p, Where::End(i))) if p == from => i,
            _ => u8::from(net.edge_b[from as usize] == node),
        };
        let to = net.node_ports.get(node as usize).and_then(|p| {
            p.ends()
                .iter()
                .copied()
                .map(|c| (c >> 1, (c & 1) as u8))
                .find(|&(o, w)| o != from && net.edge_ok(o) && net.end_node(o, u32::from(w)) == node)
        });
        // (with no piece to take it, its stops' sides go into the frame `node_axis` points any track drawn back in:
        // the way `one_for_travel` calls along)
        let flip = match to {
            Some((_, w)) => end == w,
            None => crate::track::net::one_for_travel(net.node_heading[node as usize]) == 2,
        };
        let mut keys = [None; MAX_TRACKS];
        if let Some((to_edge, to_end)) = to {
            let c_from = from << 1 | u32::from(end);
            let c_to = to_edge << 1 | u32::from(to_end);
            let to_recs = net.edge_recs[to_edge as usize].recs();
            for (s, r) in net.edge_recs[from as usize].recs().iter().enumerate() {
                if let Some(mate) = net.home_mate(node, c_from, s, c_to) {
                    if let Some(tr) = to_recs.get(mate) {
                        if let Some(slot) = keys.get_mut(r.key as usize) {
                            *slot = Some(tr.key);
                        }
                    }
                }
            }
        }
        Self::Hand { node, from, end, to, flip, keys }
    }

    /// T-5861: station `n` on track with no home piece given one (`Network::home_at` for one by its node's axis, else
    /// each `PlatformAt::Slot` onto its track on the piece `home_pick` picks), and its platforms there.
    pub(crate) fn home(net: &Network, n: u32) -> Option<(Self, PlatformsAt)> {
        if let Some(p) = net.home_at(n) {
            return Some((Self::Home { node: n, flip: p.flip, keys: [None; MAX_TRACKS] }, p.at));
        }
        let (piece, end, flip, _) = net.home_pick(n)?;
        let d = net.station_data(n)?;
        let recs = net.edge_recs[piece as usize].recs();
        let mut keys = [None; MAX_TRACKS];
        let mut at = Vec::with_capacity(d.at.len());
        for &a in d.at.all() {
            let PlatformAt::Slot(s) = a else { return None };
            let key = recs.get(net.slot_on(n, piece, a)? as usize)?.key;
            *keys.get_mut(s as usize)? = Some(key);
            at.push(PlatformAt::On { piece, key, along: Where::End(end), face: 0 });
        }
        (!at.is_empty()).then_some((Self::Home { node: n, flip, keys }, PlatformsAt(at)))
    }

    /// Whether the remap moves track (pieces, parts, keys along them), not only a station's own names.
    fn moves_track(&self) -> bool {
        !matches!(self, Self::Hand { .. } | Self::Home { .. })
    }

    fn has_piece(&self, piece: u32) -> bool {
        match self {
            Self::Split { edge, .. } | Self::Cut { edge, .. } | Self::Uncut { edge, .. } => piece == *edge,
            Self::Join { parts, .. } => parts.iter().any(|p| p.piece == piece),
            Self::Hand { .. } | Self::Home { .. } => false,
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
                let cuts = part.cuts;
                let np = part.base + if part.flip { cuts.saturating_sub(j) } else { j };
                (entry_part(*onto, part.key(path_key(p)), np, path_dir(p) ^ part.flip as u32), None)
            }
            Self::Hand { .. } | Self::Home { .. } => (p, None),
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

    /// One end-station place `(piece, key, End(i))` remapped as `(new_piece, new_key, new_along, flipped)`.
    fn end(&self, piece: u32, key: u8, i: u8) -> Option<(u32, u8, Where, bool)> {
        match self {
            Self::Split { edge, new_edge, .. } if piece == *edge && i == 1 => {
                Some((*new_edge, key, Where::End(1), false))
            }
            Self::Join { onto, parts } => {
                let (idx, p) = parts.iter().enumerate().find(|(_, p)| p.piece == piece)?;
                let j = i ^ p.flip as u8;
                let along = if (idx == 0 && j == 0) || (idx + 1 == parts.len() && j == 1) {
                    Where::End(j)
                } else {
                    Where::Mid(p.off + f64::from(j) * p.len)
                };
                Some((*onto, p.key(key), along, p.flip))
            }
            Self::Hand { from, end, to, flip, keys, .. } if piece == *from && i == *end => {
                let (to_edge, to_end) = (*to)?;
                let nk = keys.get(key as usize).copied().flatten()?;
                Some((to_edge, nk, Where::End(to_end), *flip))
            }
            _ => None,
        }
    }

    /// A platform carried across the remap; returns whether it changed.
    pub(crate) fn platform(&self, a: &mut PlatformAt) -> bool {
        let PlatformAt::On { piece, key, along, face } = a else { return false };
        let mapped = match *along {
            Where::Mid(mid) => self.place(*piece, *key, mid).map(|(np, nk, nm, flip)| (np, nk, Where::Mid(nm), flip)),
            Where::End(i) => self.end(*piece, *key, i),
        };
        let Some((np, nk, na, flip)) = mapped else { return false };
        let nf = if flip { net::spread_face_swap(*face) } else { *face };
        if np == *piece && nk == *key && na == *along && nf == *face {
            return false;
        }
        (*piece, *key, *along, *face) = (np, nk, na, nf);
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

    /// Rename `(side, place)` for a stop at `node` (`side < 2`), shared by `stop` and `Frozen::carry`.
    pub(crate) fn stop_place(&self, node: u32, side: u8, place: Option<u8>) -> Option<(u8, Option<u8>)> {
        if side >= 2 {
            return None;
        }
        match self {
            Self::Join { parts, .. } => {
                let p = parts.iter().find(|p| p.stations.contains(&node))?;
                Some((side ^ p.flip as u8, place.map(|k| p.key(k))))
            }
            Self::Hand { node: n, flip, keys, .. } | Self::Home { node: n, flip, keys } if *n == node => {
                Some((side ^ *flip as u8, place.and_then(|k| keys.get(k as usize).copied().flatten())))
            }
            _ => None,
        }
    }

    /// A run stop carried across a join or hand-over; returns whether it changed.
    pub(crate) fn stop(&self, s: &mut RunStop) -> bool {
        let Some((ns, np)) = self.stop_place(s.node, s.side, s.place) else { return false };
        if ns == s.side && np == s.place {
            return false;
        }
        (s.side, s.place) = (ns, np);
        true
    }

    /// Every reference on a line carried across the remap; returns whether anything changed.
    pub(crate) fn line(&self, d: &mut LineData) -> bool {
        let mut changed = false;
        if self.moves_track() {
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
        }
        for s in d.runs.iter_mut().flatten() {
            changed |= self.stop(s);
        }
        changed
    }

    /// Whether line `l` in `net` holds any reference this remap may rewrite.
    pub(crate) fn touches(&self, net: &Network, l: u32) -> bool {
        if let Self::Hand { node, .. } | Self::Home { node, .. } = self {
            return net.line_runs(l).iter().flatten().any(|s| s.node == *node);
        }
        if net.line_path(l).iter().any(|&p| self.has_piece(path_edge(p))) {
            return true;
        }
        if net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| b.path.iter().any(|&p| self.has_piece(path_edge(p)))) {
            return true;
        }
        if net.line_vias(l).iter().any(|v| self.has_piece(v.piece)) {
            return true;
        }
        match self {
            Self::Join { parts, .. } => {
                net.line_runs(l).iter().flatten().any(|s| s.side < 2 && parts.iter().any(|p| p.stations.contains(&s.node)))
            }
            _ => false,
        }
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

/// T-5861: `carry_lines` for station remaps alone (`Home`), any number at once, as a load gives every station its
/// home: each line's stops renamed by their own station's remap, in one pass over the lines.
pub(crate) fn carry_stations(net: &Network, remaps: &[TrackRemap]) -> Vec<Op> {
    let mut at: Vec<Option<usize>> = vec![None; net.node_count()];
    for (i, r) in remaps.iter().enumerate() {
        if let TrackRemap::Hand { node, .. } | TrackRemap::Home { node, .. } = r {
            at[*node as usize] = Some(i);
        }
    }
    let of = |n: u32| at.get(n as usize).copied().flatten();
    let mut ops = vec![];
    for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && net.line_runs(l).iter().flatten().any(|s| of(s.node).is_some())) {
        let Some(mut d) = net.line_data(l) else { continue };
        let mut changed = false;
        for s in d.runs.iter_mut().flatten() {
            if let Some(i) = of(s.node) {
                changed |= remaps[i].stop(s);
            }
        }
        if changed {
            ops.push(Op::Line { id: l, data: Some(d) });
        }
    }
    ops
}

/// T-5861: the `Op::Station` putting station `n`, on track with no home piece, onto its home piece
/// (`TrackRemap::home`), and the remap naming its lines' stops there.
pub(crate) fn homed(net: &Network, n: u32) -> Option<(Op, TrackRemap)> {
    let (r, at) = TrackRemap::home(net, n)?;
    let d = net.station_data(n)?;
    Some((Op::Station { node: n, data: Some(StationData { at, ..d }) }, r))
}

/// `homed` for each of `nodes`, then every line stopping at them renamed in the same ops; and the remaps.
pub(crate) fn home_ops(net: &Network, nodes: impl IntoIterator<Item = u32>) -> (Vec<Op>, Vec<TrackRemap>) {
    let (mut ops, homes): (Vec<Op>, Vec<TrackRemap>) = nodes.into_iter().filter_map(|n| homed(net, n)).unzip();
    carry_lines(net, &mut ops, &[], &homes);
    (ops, homes)
}

#[cfg(test)]
#[path = "remap_tests.rs"]
mod tests;
