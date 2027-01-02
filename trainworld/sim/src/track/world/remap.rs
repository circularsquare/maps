//! One remap carrying every positional reference (path entry, platform, waypoint, run stop) across a split,
//! a join or an anchor cut (T-5532, R3/R25/R32).

use super::*;
use crate::track::lateral::beside_s;
use crate::track::net::{entry_part, path_dir, path_edge, path_key, path_part, path_span, with_part, with_piece, with_span, LineData, Network, PathEntry, PlatformAt, PlatformsAt, Where};
use crate::track::runs::{RunStop, EXACT_ONLY};
use crate::track::tracks::{Tracks, MAX_TRACKS};
use crate::track::vias::TrackSpot;
use std::collections::BTreeMap;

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
    /// How its line runs along the joined one, where its own ended beside that (`lateral::beside_s`).
    pub(crate) along: Vec<[f64; 2]>,
    /// How far left of the joined line its own runs, m.
    pub(crate) aside: f64,
}

impl JoinPart {
    /// Where chainage `s` of the piece lies on the joined one.
    pub(crate) fn at(&self, s: f64) -> f64 {
        self.off + beside_s(&self.along, if self.flip { self.len - s } else { s })
    }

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
        Self { piece, flip, len, off, base, keys, cuts, stations, along: vec![], aside: 0.0 }
    }

    pub(crate) fn key(&self, k: u8) -> u8 {
        self.keys.get(k as usize).copied().unwrap_or(k)
    }
}

/// What an `Op::Carve` made, each with what it was part of.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CarvedFrom {
    pub(crate) piece: BTreeMap<u32, u32>,
    pub(crate) node: BTreeMap<u32, u32>,
}

impl CarvedFrom {
    /// The piece and the node `e` and `n` were.
    pub(crate) fn piece(&self, e: u32) -> u32 { self.piece.get(&e).copied().unwrap_or(e) }
    pub(crate) fn node(&self, n: u32) -> u32 { self.node.get(&n).copied().unwrap_or(n) }

    /// `issue` with the pieces and nodes there were before.
    pub(crate) fn rename(&self, issue: &mut Issue) {
        issue.rename(|e| self.piece(e), |n| self.node(n));
    }
}

/// How one structural edit renames pieces, track keys, parts and chainage.
#[derive(Clone, Debug)]
pub(crate) enum TrackRemap {
    Split { edge: u32, new_edge: u32, len1: f64, c: u32, before: u32, shift: u32 },
    Plan { edge: u32, i: u32 },
    Unplan { edge: u32, i: u32 },
    Cut { edge: u32, k: u32, before: u32 },
    Uncut { edge: u32, k: u32 },
    Join { onto: u32, parts: Vec<JoinPart> },
    /// T-5914: station at `node` handed from deleted home piece `from` (`End(end)`) to `to` (if any), with `flip`
    /// where both pieces meet at the same end and therefore run opposite ways.
    Hand { node: u32, from: u32, end: u8, to: Option<(u32, u8)>, flip: bool, keys: [Option<u8>; MAX_TRACKS] },
    /// T-5861: station at `node` given its home piece, with `flip` where that piece runs against the node's axis as it
    /// was, and `keys` naming each old axis slot's track on the home piece (all None for a station by its node's axis).
    Home { node: u32, flip: bool, keys: [Option<u8>; MAX_TRACKS] },
    /// T-8607: the tracks in `tracks` (each piece, the piece they are on afterwards, and a bit per key) taken out of their
    /// bundles, keeping their keys. `stops`: each stop node that gave them only some of its platforms, the node those are at
    /// now, and a bit per place among them; `whole` are the stop nodes all of whose platforms are theirs. Only the lines on them follow.
    Carve { tracks: Vec<(u32, u32, u16)>, stops: Vec<(u32, u32, u16)>, whole: Vec<u32> },
}

impl TrackRemap {
    pub(crate) fn anchor(net: &Network, edge: u32, k: u32, mid: f64) -> Self {
        let before = net.edge_recs[edge as usize].blueprint_nodes().partition_point(|b| b.chainage() < mid) as u32;
        Self::Cut { edge, k, before }
    }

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

    /// T-5861 / T-6062: station `n` on track with no home piece given one (each saved bundle-0 slot in `slots` mirrored
    /// when `turned` and mapped onto the `home_pick` piece through `axis_swap`, else `Network::home_at` by its node's
    /// axis), and its platforms there (`None` when it has no home piece and stays by axis, returning the remap only when
    /// `turned` or `slots` was given).
    pub(crate) fn home(net: &Network, n: u32, slots: &[u8], turned: bool) -> Option<(Self, Option<PlatformsAt>)> {
        if !slots.is_empty() {
            if let Some((piece, end, flip, _)) = net.home_pick(n) {
                let count = net.edge_recs[(net.node_ports[n as usize].end[0] >> 1) as usize].n();
                let recs = net.edge_recs[piece as usize].recs();
                let mut keys = [None; MAX_TRACKS];
                let mut at = Vec::with_capacity(slots.len());
                let mapped = slots.iter().all(|&s| {
                    let ms = if turned {
                        if s >= count { return false; }
                        count - 1 - s
                    } else {
                        s
                    };
                    let Some(key) = net.axis_swap(n, piece, ms).and_then(|on| recs.get(on as usize)).map(|r| r.key) else {
                        return false;
                    };
                    let Some(dst) = keys.get_mut(s as usize) else { return false };
                    *dst = Some(key);
                    at.push(PlatformAt::On { piece, key, along: Where::End(end), face: 0 });
                    true
                });
                if mapped && !at.is_empty() {
                    return Some((Self::Home { node: n, flip: flip ^ turned, keys }, Some(PlatformsAt(at))));
                }
            }
        }
        if let Some(p) = net.home_at(n) {
            return Some((Self::Home { node: n, flip: p.flip ^ turned, keys: [None; MAX_TRACKS] }, Some(p.at)));
        }
        if turned || !slots.is_empty() {
            let keys = if net.home_of(n).is_some() { std::array::from_fn(|i| Some(i as u8)) } else { [None; MAX_TRACKS] };
            return Some((Self::Home { node: n, flip: turned, keys }, None));
        }
        None
    }

    /// Whether the remap moves track (pieces, parts, keys along them), not only a station's own names.
    fn moves_track(&self) -> bool {
        !matches!(self, Self::Hand { .. } | Self::Home { .. })
    }

    fn has_piece(&self, piece: u32) -> bool {
        match self {
            Self::Split { edge, .. } | Self::Cut { edge, .. } | Self::Uncut { edge, .. } | Self::Plan { edge, .. } | Self::Unplan { edge, .. } => piece == *edge,
            Self::Join { parts, .. } => parts.iter().any(|p| p.piece == piece),
            Self::Carve { tracks, .. } => tracks.iter().any(|t| t.0 == piece),
            Self::Hand { .. } | Self::Home { .. } => false,
        }
    }

    /// The piece a `Carve` puts track `key` of `piece` on, None where the track stays.
    pub(crate) fn carved(&self, piece: u32, key: u8) -> Option<u32> {
        let Self::Carve { tracks, .. } = self else { return None };
        tracks.iter().find(|t| t.0 == piece && t.2 >> key & 1 != 0).map(|t| t.1)
    }

    /// Whether a `Carve` takes line `d` along: its way is on the taken tracks, or it has no way and every platform its stops
    /// have is on them.
    fn takes(&self, d: &LineData) -> bool {
        let Self::Carve { whole, .. } = self else { return true };
        if d.path.is_empty() {
            return !d.stops.is_empty() && d.stops.iter().all(|n| whole.contains(n));
        }
        // (any of it: a broken line's way can name track that is gone)
        d.path.iter().any(|&p| self.carved(path_edge(p), path_key(p)).is_some())
    }

    /// Split and Cut share one part-splitting rule: part `c` becomes two parts in running order, and parts past `c`
    /// shift onto `into` from `base`.
    fn cut(p: PathEntry, edge: u32, c: u32, into: u32, base: u32, before: u32, shift: u32) -> (PathEntry, Option<PathEntry>) {
        let j = path_part(p);
        let [a, b] = path_span(p);
        if path_edge(p) != edge || j < c || (j == c && b != 0 && b <= before) {
            (p, None)
        } else if j == c && shift > before && b == shift {
            (with_span(p, [a, 0]), None)
        } else if j > c || a > before {
            let q = with_part(with_piece(p, into), base + j - c);
            (with_span(q, [a.saturating_sub(shift), b.saturating_sub(shift)]), None)
        } else {
            let first = with_span(p, [a, 0]);
            let second = with_span(with_part(with_piece(p, into), base), [0, b.saturating_sub(shift)]);
            if path_dir(p) == 0 { (first, Some(second)) } else { (second, Some(first)) }
        }
    }

    /// One path entry remapped into one entry, or two in running order across a new split or cut.
    pub(crate) fn entry(&self, p: PathEntry) -> (PathEntry, Option<PathEntry>) {
        #[cfg(test)]
        if matches!(self, Self::Cut { .. } | Self::Uncut { .. } | Self::Join { .. }) && self.has_piece(path_edge(p)) {
            assert_eq!(path_span(p), [0, 0]);
        }
        match self {
            Self::Split { edge, new_edge, c, before, shift, .. } => Self::cut(p, *edge, *c, *new_edge, 0, *before, *shift),
            Self::Cut { edge, k, before } => Self::cut(p, *edge, *k, *edge, k + 1, *before, 0),
            Self::Plan { edge, i } | Self::Unplan { edge, i } => {
                let shift = |x: u32| match x.cmp(i) {
                    std::cmp::Ordering::Less => x,
                    _ if matches!(self, Self::Plan { .. }) => x + 1,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => x - 1,
                };
                (if path_edge(p) == *edge { with_span(p, path_span(p).map(shift)) } else { p }, None)
            }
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
            Self::Carve { .. } => (self.carved(path_edge(p), path_key(p)).map_or(p, |to| with_piece(p, to)), None),
            Self::Hand { .. } | Self::Home { .. } => (p, None),
        }
    }

    /// A path remapped, deduplicating consecutive equal entries (collapsing parts across a removed cut or joined joint).
    pub(crate) fn path(&self, entries: &[PathEntry]) -> Vec<PathEntry> {
        let mut out = Vec::with_capacity(entries.len() + 1);
        for &p in entries {
            let (a, b) = match self {
                Self::Cut { edge, k, before } if path_edge(p) == *edge && path_span(p) != [0, 0] => {
                    Self::cut(p, *edge, *k, *edge, k + 1, *before, 0)
                }
                Self::Uncut { edge, .. } if path_edge(p) == *edge && path_span(p) != [0, 0] => {
                    (with_span(self.entry(with_span(p, [0, 0])).0, path_span(p)), None)
                }
                _ => self.entry(p),
            };
            if let (Self::Uncut { edge, k }, Some(last)) = (self, out.last_mut()) {
                if path_edge(a) == *edge && path_part(a) == *k && with_span(*last, [0, 0]) == with_span(a, [0, 0]) {
                    let dir = path_dir(a) as usize;
                    let mut span = path_span(*last);
                    span[1 - dir] = path_span(a)[1 - dir];
                    *last = with_span(a, span);
                    continue;
                }
            }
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
                Some((*onto, p.key(key), p.at(s), p.flip))
            }
            Self::Carve { .. } => self.carved(piece, key).map(|to| (to, key, s, false)),
            _ => None,
        }
    }

    /// One end-station place `(piece, key, End(i))` remapped as `(new_piece, new_key, new_along, flipped)`.
    pub(crate) fn end(&self, piece: u32, key: u8, i: u8) -> Option<(u32, u8, Where, bool)> {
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
                    Where::Mid(p.at(f64::from(i) * p.len))
                };
                Some((*onto, p.key(key), along, p.flip))
            }
            Self::Hand { from, end, to, flip, keys, .. } if piece == *from && i == *end => {
                let (to_edge, to_end) = (*to)?;
                let nk = keys.get(key as usize).copied().flatten()?;
                Some((to_edge, nk, Where::End(to_end), *flip))
            }
            Self::Carve { .. } => self.carved(piece, key).map(|to| (to, key, Where::End(i), false)),
            _ => None,
        }
    }

    /// Map each split-off piece back to its pre-cut piece id.
    pub(crate) fn cut_roots(splits: &[(u32, u32)], cuts: &[Self]) -> std::collections::HashMap<u32, u32> {
        let mut root = std::collections::HashMap::new();
        for (edge, new_edge) in splits.iter().copied().chain(cuts.iter().filter_map(|c| match *c {
            Self::Split { edge, new_edge, .. } => Some((edge, new_edge)),
            _ => None,
        })) {
            root.insert(new_edge, root.get(&edge).copied().unwrap_or(edge));
        }
        root
    }

    /// A platform carried across the remap; returns whether it changed.
    pub(crate) fn platform(&self, a: &mut PlatformAt) -> bool {
        let PlatformAt::On { piece, key, along, face } = a;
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
    pub(crate) fn via(&self, v: &mut TrackSpot) -> bool {
        let Some((np, nk, ns, _)) = self.place(v.piece, v.key, v.s as f64) else { return false };
        let ns = ns as f32;
        if np == v.piece && nk == v.key && ns == v.s {
            return false;
        }
        (v.piece, v.key, v.s) = (np, nk, ns);
        true
    }

    /// Rename `(side, place)` for a stop at `node` (`side < 2`).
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
        let was = *s;
        // (the list's platforms are renamed even where it has no side yet)
        let lit = (0..MAX_TRACKS as u8).filter(|&p| s.lights(p)).map(|p| self.stop_place(s.node, 0, Some(p)).map_or(Some(p), |x| x.1));
        let lit = lit.flatten().fold(0, |keys, p| keys | 1 << p);
        if let Some((side, place)) = self.stop_place(s.node, s.side, s.place) {
            s.put(s.node, side, place);
        }
        s.lit = 0;
        s.light(lit);
        *s != was
    }

    /// Every reference on a line carried across the remap; returns whether anything changed.
    pub(crate) fn line(&self, d: &mut LineData) -> bool {
        let mut changed = false;
        if let Self::Carve { stops, .. } = self {
            let takes = self.takes(d);
            let at = |n: u32| stops.iter().find(|s| s.0 == n);
            d.circuit.each_stop(|s| {
                let was = *s;
                if let Some(&(_, to, places)) = at(s.node) {
                    let here = if takes { places } else { !places };
                    s.keep_listed(here);
                    // Only a line with no way can have a stop at a platform of the other half.
                    if s.keys() & here == 0 && s.keys() != 0 {
                        s.put(s.node, EXACT_ONLY, None);
                    }
                    if takes {
                        s.node = to;
                    }
                }
                if let (true, Some(x)) = (takes, at(s.serves)) {
                    s.serves = x.1;
                }
                changed |= *s != was;
            });
            if !takes {
                return changed;
            }
            for n in d.stops.iter_mut().chain(d.only.iter_mut().map(|o| &mut o.0)) {
                if let Some(x) = at(*n) {
                    *n = x.1;
                    changed = true;
                }
            }
        }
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
            d.circuit.each_spot(|v| changed |= self.via(v));
        }
        d.circuit.each_stop(|s| changed |= self.stop(s));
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
        if net.circuit(l).all_vias().any(|(_, _, v)| self.has_piece(v.piece)) {
            return true;
        }
        match self {
            Self::Join { parts, .. } => {
                net.line_runs(l).iter().flatten().any(|s| (s.side < 2 || s.lit != 0) && parts.iter().any(|p| p.stations.contains(&s.node)))
            }
            // (a stop on another platform of the station has no piece here)
            Self::Carve { stops, .. } => net.line_runs(l).iter().flatten().any(|s| stops.iter().any(|x| x.0 == s.node || x.0 == s.serves)),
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
            ops.extend(self.marks_op(net, m));
        }
        ops
    }

    /// `Op::Marks` for stop node `m` where this moves a platform an older save marked.
    pub(crate) fn marks_op(&self, net: &Network, m: u32) -> Option<Op> {
        let mut marks = net.load_table.marks.get(&m)?.clone();
        let changed = marks.iter_mut().fold(false, |any, (at, _)| self.platform(at) | any);
        changed.then_some(Op::Marks { node: m, marks })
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
    // Span indices start at one. No old path names an appended node, even for two new ends.
    if remaps.iter().all(|r| matches!(r, TrackRemap::Plan { edge, i } if *i as usize > net.edge_recs[*edge as usize].blueprint_nodes().len())) {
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

/// T-6062: convert every old-save station on load, right after the first derive: takes `load_table.stations`
/// and `axes_old`, folds any pre-`AXIS_LEVEL` turn into `TrackRemap::home`, sets each homed station in place, renames
/// every live line's `line_runs` and `load_table.lines` rows in place, and derives once if anything changed.
pub(super) fn home_saved(net: &mut Network) {
    let mut saved_stations = std::mem::take(&mut net.load_table.stations);
    let axes_old = std::mem::take(&mut net.axes_old);
    let mut found = [0u32; 2];
    let mut homes = vec![];
    let mut changed = false;
    for n in 0..net.node_count() as u32 {
        if !net.node_ok(n) {
            continue;
        }
        let p = &net.node_ports[n as usize];
        if p.n == 0 {
            continue;
        }
        let turned = if axes_old {
            let bearing = |k: usize| net.end_bearing(p.end[k]).unwrap_or(0.0);
            let old = bearing(0);
            let t = (old - net.node_heading[n as usize]).cos() < 0.0;
            if (0..p.n as usize).any(|k| (crate::track::net::end_side(bearing(k), old) ^ t as u8) != p.side[k]) {
                found[1] += 1;
            }
            t
        } else {
            false
        };
        if !net.is_station(n) {
            continue;
        }
        if turned {
            found[0] += 1;
        }
        let slots = saved_stations.remove(&n).unwrap_or_default();
        let Some((remap, at)) = TrackRemap::home(net, n, &slots, turned) else { continue };
        if let Some(at) = at {
            if let Some(d) = net.station_data(n) {
                if net.set_station(n, Some(StationData { at, ..d })).is_ok() {
                    homes.push(remap);
                    changed = true;
                    continue;
                }
            }
            if turned || !slots.is_empty() {
                homes.push(TrackRemap::Home { node: n, flip: turned, keys: [None; MAX_TRACKS] });
            }
        } else {
            homes.push(remap);
        }
    }
    if axes_old {
        net.axes_turned = found;
    }
    if !homes.is_empty() {
        let mut at: Vec<Option<usize>> = vec![None; net.node_count()];
        for (i, r) in homes.iter().enumerate() {
            if let TrackRemap::Home { node, .. } = r {
                at[*node as usize] = Some(i);
            }
        }
        let of = |n: u32| at.get(n as usize).copied().flatten();
        for l in 0..net.line_count() {
            if !net.line_ok(l as u32) {
                continue;
            }
            let mut line_changed = false;
            net.each_line_stop(l as u32, |s| {
                if let Some(i) = of(s.node) {
                    line_changed |= homes[i].stop(s);
                }
            });
            if let Some(row) = net.load_table.lines.get_mut(l) {
                for x in row.ones.iter_mut() {
                    if let Some((ns, _)) = of(x.0).and_then(|i| homes[i].stop_place(x.0, x.1, None)) {
                        if ns != x.1 {
                            x.1 = ns;
                            line_changed = true;
                        }
                    }
                }
                let before = row.plats.len();
                row.plats.retain_mut(|x| {
                    let Some(i) = of(x.0) else { return true };
                    match homes[i].stop_place(x.0, x.1, Some(x.2)) {
                        Some((ns, Some(np))) => {
                            if ns != x.1 || np != x.2 {
                                (x.1, x.2) = (ns, np);
                                line_changed = true;
                            }
                            true
                        }
                        Some((_, None)) => false,
                        None => true,
                    }
                });
                if row.plats.len() != before {
                    line_changed = true;
                }
            }
            if line_changed {
                net.touch.lines.push(l as u32);
                changed = true;
            }
        }
    }
    if changed {
        let t = net.take_touch();
        net.derive(&t);
    }
}

/// T-5861: the `Op::Station` putting station `n`, on track with no home piece, onto its home piece
/// (`TrackRemap::home`), and the remap naming its lines' stops there.
pub(crate) fn homed(net: &Network, n: u32) -> Option<(Op, TrackRemap)> {
    let d = net.station_data(n)?;
    let (r, Some(at)) = TrackRemap::home(net, n, &[], false)? else { return None };
    Some((Op::Station { node: n, data: Some(StationData { at, ..d }) }, r))
}

/// `homed` for each of `nodes`, then every line stopping at them renamed in the same ops.
pub(crate) fn home_ops(net: &Network, nodes: impl IntoIterator<Item = u32>) -> Vec<Op> {
    let (mut ops, homes): (Vec<Op>, Vec<TrackRemap>) = nodes.into_iter().filter_map(|n| homed(net, n)).unzip();
    carry_lines(net, &mut ops, &[], &homes);
    ops
}

#[cfg(test)]
#[path = "remap_tests.rs"]
mod tests;
