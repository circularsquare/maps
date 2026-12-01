//! T-4929: rail waypoints, points a rail line passes through without stopping (docs/track-and-service.md "Waypoints").
//! A waypoint sits on one single track, a piece's track by its key at a chainage, and belongs to one hop of the line,
//! named by the stops either side of it (`Via::hop`). A fresh route of that hop goes through it (`Network::find_hop`,
//! by `HopEnds::vias`); the stored path wins, as for platform picks: after every edit each waypoint takes the hop its
//! path passes it in, and one the path no longer passes goes (`Network::vias_now`, `TrackWorld::via_ops`).

use super::geom;
use super::net::{path_edge, path_key, path_part, Network, PathEntry};

/// Most waypoints one hop goes through: `HopEnds` holds them by value, as a hop memo's key.
pub const MAX_HOP_VIAS: usize = 4;

/// One waypoint of a rail line (`LineData::vias`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Via {
    pub piece: u32,
    /// Its track's key in the piece (`TrackRec::key`).
    pub key: u8,
    /// Metres along the piece from its end a.
    pub s: f32,
    /// The stops either side of it, in the line's order.
    pub hop: (u32, u32),
}

/// A waypoint as a hop's search carries it (`HopEnds::vias`): piece, key and chainage in decimetres.
pub type HopVia = (u32, u8, u32);

impl Via {
    pub fn hop_via(&self) -> HopVia {
        (self.piece, self.key, (self.s.max(0.0) * 10.0).round() as u32)
    }
}

/// `vias`' waypoints on the hop from `from` to `to`, in running order (`vias` as `Network::hop_vias` leaves them: each on a hop of
/// the list being routed). At most `MAX_HOP_VIAS`.
pub fn hop_vias_of(vias: &[Via], from: u32, to: u32) -> [Option<HopVia>; MAX_HOP_VIAS] {
    let mut out = [None; MAX_HOP_VIAS];
    for (o, v) in out.iter_mut().zip(vias.iter().filter(|v| v.hop == (from, to))) {
        *o = Some(v.hop_via());
    }
    out
}

impl Network {
    /// Waypoint `v`'s track is there: its piece live and holding a track keyed so.
    pub fn via_live(&self, v: &Via) -> bool {
        self.hop_via_live(v.hop_via())
    }

    pub(crate) fn hop_via_live(&self, (piece, key, _): HopVia) -> bool {
        self.edge_ok(piece) && self.edge_recs[piece as usize].slot_of(key).is_some()
    }

    /// What a search matches a waypoint by: its piece, key and the part of the piece it lies in (the stations on the
    /// piece cut it, `part_nodes`), so a hop never takes it for passed a station early.
    pub(crate) fn via_target(&self, (piece, key, dm): HopVia) -> (u32, u8, u32) {
        let s = dm as f64 / 10.0;
        (piece, key, self.anchors_by_record(piece).iter().filter(|a| a.1 < s).count() as u32)
    }

    /// Whether path entry `p` runs over the waypoint `target` names (`via_target`): on its track, or on that track's partner,
    /// the other of its pair, whose run the other way then takes the track itself (`partner_back`).
    pub(crate) fn via_hits(&self, (piece, key, part): (u32, u8, u32), p: PathEntry) -> bool {
        if path_edge(p) != piece || path_part(p) != part {
            return false;
        }
        path_key(p) == key || self.track_of(p).and_then(|t| self.track(t).partner).is_some_and(|q| self.track(q).key == key)
    }

    /// Where waypoint `v` is, in the plane.
    pub fn via_xy(&self, v: &Via) -> (f64, f64) {
        let e = v.piece as usize;
        let pcs = self.edge_pieces(v.piece);
        if pcs.is_empty() {
            let (a, b) = (self.edge_a[e] as usize, self.edge_b[e] as usize);
            return ((self.node_x[a] + self.node_x[b]) / 2.0, (self.node_y[a] + self.node_y[b]) / 2.0);
        }
        let (x, y, _) = geom::pos_at(pcs, (v.s as f64).clamp(0.0, self.edge_len[e]));
        (x, y)
    }

    /// `vias` with each on a hop of `stops` (a list routed hop by hop: a line's, or the reverse of one): its own where its two
    /// stops stand side by side, else that hop the other way round (a reversed list: its waypoints there run last first,
    /// so a list holding both ways round, a balloon, keeps each on its own hop). Where a stop was put in or taken out of its hop since: the hop after
    /// its first stop where only that one is left, before its second where only that one is; with both left, of the hops
    /// between them the one it adds least straight distance to (the ferry rule, docs/ui-building.md "Waypoints"), and of
    /// every hop with neither. Those whose track is gone are left out.
    pub fn hop_vias(&self, stops: &[u32], vias: &[Via]) -> Vec<Via> {
        let n = stops.len();
        if n < 2 || vias.is_empty() {
            return vec![];
        }
        let pair = |k: usize| (stops[k], stops[k + 1]);
        let mut out: Vec<(Via, bool)> = Vec::with_capacity(vias.len());
        for v in vias.iter().filter(|v| self.via_live(v)) {
            let (a, b) = v.hop;
            if (0..n - 1).any(|k| pair(k) == (a, b)) {
                out.push((*v, false));
                continue;
            }
            if (0..n - 1).any(|k| pair(k) == (b, a)) {
                let at = out.iter().position(|o| o.1 && o.0.hop == (b, a)).unwrap_or(out.len());
                out.insert(at, (Via { hop: (b, a), ..*v }, true));
                continue;
            }
            let (ia, ib) = (stops.iter().position(|&s| s == a), stops.iter().position(|&s| s == b));
            let (lo, hi) = match (ia, ib) {
                (Some(i), Some(j)) => (i.min(j), i.max(j)),
                (Some(i), None) => (i.min(n - 2), i.min(n - 2) + 1),
                (None, Some(j)) => (j.saturating_sub(1).min(n - 2), j.saturating_sub(1).min(n - 2) + 1),
                (None, None) => (0, n - 1),
            };
            let (x, y) = self.via_xy(v);
            let at = |s: u32| (self.node_x[s as usize], self.node_y[s as usize]);
            let d = |p: (f64, f64), q: (f64, f64)| (p.0 - q.0).hypot(p.1 - q.1);
            let added = |k: usize| {
                let (p, q) = (at(stops[k]), at(stops[k + 1]));
                d(p, (x, y)) + d((x, y), q) - d(p, q)
            };
            let k = (lo..hi.max(lo + 1)).min_by(|&i, &j| added(i).total_cmp(&added(j))).unwrap_or(lo);
            out.push((Via { hop: pair(k), ..*v }, false));
        }
        out.into_iter().map(|o| o.0).collect()
    }

    /// Line `l`'s waypoints (`LineData::vias`).
    pub fn line_vias(&self, l: u32) -> &[Via] {
        self.line_vias.get(l as usize).map_or(&[], |v| &v[..])
    }

    /// The waypoints line `l` keeps after an edit, read from its stored path ("the path wins", as `plats_now`): each on the
    /// hop its path passes it in, in running order; one the path does not pass (its track gone, or routed round it) goes.
    /// Where the path does not match its stops (a broken line) they stay as they are but those whose track is gone.
    pub fn vias_now(&self, l: u32) -> Vec<Via> {
        let vias = self.line_vias(l);
        if vias.is_empty() {
            return vec![];
        }
        let (stops, path) = (self.line_stops(l), self.line_path(l));
        let sn = self.stop_nodes_for(path, stops);
        let matched = (stops.len() >= 2).then(|| self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), self.line_rules(l), &sn.arr)).flatten();
        let Some((at, _)) = matched else { return vias.iter().copied().filter(|v| self.via_live(v)).collect() };
        let mut out: Vec<(usize, Via)> = vec![];
        for v in vias.iter().filter(|v| self.via_live(v)) {
            let t = self.via_target(v.hop_via());
            // entry i runs from node i to node i + 1: it is in the hop of the last stop at or before node i
            let hop_of = |i: usize| (0..stops.len() - 1).rev().find(|&k| at[k] <= i).unwrap_or(0);
            // a path passing the track twice (a balloon, out and back): the pass in the hop it was named in, else the first
            let hits: Vec<usize> = (0..path.len()).filter(|&i| self.via_hits(t, path[i])).collect();
            let Some(&i) = hits.iter().find(|&&i| { let k = hop_of(i); (stops[k], stops[k + 1]) == v.hop }).or(hits.first()) else { continue };
            let k = hop_of(i);
            let s = v.s.clamp(0.0, self.edge_len[v.piece as usize] as f32);
            out.push((i, Via { hop: (stops[k], stops[k + 1]), s, ..*v }));
        }
        out.sort_by_key(|x| x.0);
        out.into_iter().map(|x| x.1).collect()
    }
}
