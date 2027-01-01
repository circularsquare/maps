//! T-4929: rail waypoints, points a rail line passes through without stopping (docs/track-and-service.md "Waypoints").
//! A waypoint sits on one single track, a piece's track by its key at a chainage, and stands among its run's stops in the
//! line's own lists (`Circuit`). A fresh route goes through it between the two stops it stands between
//! (`Network::route_cycle`). One whose track is gone is dropped (`TrackWorld::gone_ops`).

use super::circuit::{laps_with, Circuit, Entry};
use super::compile::{WAY_AB, WAY_BA};
use super::geom;
use super::net::{path_dir, path_edge, path_key, run_stop_nodes, LineData, Network, PathEntry, StopRules};
use super::runs::{serve_walk, service_rows, stand_list, Stand};
use super::world::Op;
use std::ops::Range;

/// Where a waypoint is on the track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackSpot {
    pub piece: u32,
    /// Its track's key in the piece (`TrackRec::key`).
    pub key: u8,
    /// Metres along the piece from its end a.
    pub s: f32,
}

#[cfg(test)]
pub(crate) use rows::Via;

/// A line's waypoints one by one, each with the stops it is between, for tests to compare and to set.
#[cfg(test)]
mod rows {
    use super::{laps_with, Circuit, Network, TrackSpot};

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Via {
        pub(crate) spot: TrackSpot,
        pub(crate) hop: (u32, u32),
        pub(crate) hop_idx: u32,
        pub(crate) run: u8,
    }

    impl std::ops::Deref for Via {
        type Target = TrackSpot;
        fn deref(&self) -> &TrackSpot {
            &self.spot
        }
    }

    impl Circuit {
        pub(crate) fn rows(&self) -> Vec<Via> {
            let node = |r: usize, i: usize| self.runs()[r].get(i).map_or(u32::MAX, |s| s.node);
            self.all_vias().map(|(r, k, spot)| Via { spot, hop: (node(r, k), node(r, k + 1)), hop_idx: k as u32, run: r as u8 }).collect()
        }

        pub(crate) fn set_vias(&mut self, vias: &[Via]) {
            *self = Circuit::of(laps_with(self.runs(), vias.iter().map(|v| (v.run as usize, v.hop_idx as usize, v.spot))));
        }
    }

    impl Network {
        pub(crate) fn line_vias(&self, l: u32) -> Vec<Via> {
            self.circuit(l).rows()
        }
    }
}

/// A waypoint as the cycle router carries it: piece, key and chainage in decimetres.
pub type HopVia = (u32, u8, u32);

impl TrackSpot {
    pub fn hop_via(&self) -> HopVia {
        (self.piece, self.key, (self.s.max(0.0) * 10.0).round() as u32)
    }

    /// This spot after the cuts in `ops`. Read in decimetres as a search reads it (`CycleInput::past_splits`): a crossover
    /// may start right at a waypoint, which both must then have on the same side of the cut.
    pub(crate) fn past_splits(mut self, ops: &[Op]) -> TrackSpot {
        let (piece, _, dm) = self.hop_via();
        let (now, s) = after_splits(ops, piece, dm as f64 / 10.0);
        if now != piece {
            (self.piece, self.s) = (now, s as f32);
        }
        self
    }
}

/// Where the spot `s` m along `piece` is once the splits in `ops` have cut it, for what no cut carries: an edit still being
/// tried. The lines on the map are carried by the cut itself (`TrackRemap`).
pub(crate) fn after_splits(ops: &[Op], piece: u32, s: f64) -> (u32, f64) {
    ops.iter().fold((piece, s), |(piece, s), op| match *op {
        Op::Split { edge, s: cut, new_edge, .. } if edge == piece && s >= cut => (new_edge, s - cut),
        _ => (piece, s),
    })
}

impl Network {
    /// Waypoint `v`'s track is there: its piece live and holding a track keyed so.
    pub fn via_live(&self, v: &TrackSpot) -> bool {
        self.hop_via_live(v.hop_via())
    }

    pub(crate) fn hop_via_live(&self, (piece, key, _): HopVia) -> bool {
        self.edge_ok(piece) && self.edge_recs[piece as usize].slot_of(key).is_some()
    }

    /// Whether waypoint `v`'s compiled track runs both ways (`WAY_AB | WAY_BA`).
    pub fn via_two_way(&self, v: &TrackSpot) -> bool {
        if !self.edge_ok(v.piece) {
            return false;
        }
        self.piece_tracks(v.piece).find(|&t| self.track(t).key == v.key).is_some_and(|t| {
            let w = self.track(t).way;
            w & WAY_AB != 0 && w & WAY_BA != 0
        })
    }

    /// Whether a train of a run over `stops` that shunts `e` m in (`shunt_m`) passes waypoint `via` on `path[i]`: on the
    /// waypoint's own track, along the stretch it runs there (`travelled`). A waypoint right at a cut is on the part before.
    pub(crate) fn via_hits(&self, (piece, key, dm): HopVia, e: f64, stops: &[u32], path: &[PathEntry], i: usize) -> bool {
        let p = path[i];
        path_edge(p) == piece && path_key(p) == key && {
            let s = (dm as f64 / 10.0).min(self.edge_len[piece as usize]);
            self.travelled(e, stops, path, i).is_some_and(|(a, b)| (a < s || a <= 0.0) && s <= b)
        }
    }

    /// Whether `path` (matching `stops`, its trains shunting `e` m in) passes each of `vias` within its own hop.
    pub fn path_hits_vias_in_hop(&self, e: f64, stops: &[u32], path: &[PathEntry], rules: StopRules, vias: &[(usize, HopVia)]) -> bool {
        if vias.is_empty() {
            return true;
        }
        let sn = self.stop_nodes_for(path, stops);
        let Some((at, _)) = self.match_run(&sn.nodes, stops, &self.stop_turns(e, &sn, path), rules, &sn.arr) else {
            return false;
        };
        vias.iter().all(|&(k, via)| (at[k]..at[k + 1].min(path.len())).any(|i| self.via_hits(via, e, stops, path, i)))
    }

    /// Where waypoint `v` is, in the plane.
    pub fn via_xy(&self, v: &TrackSpot) -> (f64, f64) {
        let e = v.piece as usize;
        let pcs = self.edge_pieces(v.piece);
        if pcs.is_empty() {
            let (a, b) = (self.edge_a[e] as usize, self.edge_b[e] as usize);
            return ((self.node_x[a] + self.node_x[b]) / 2.0, (self.node_y[a] + self.node_y[b]) / 2.0);
        }
        let (x, y, _) = geom::pos_at(pcs, (v.s as f64).clamp(0.0, self.edge_len[e]));
        (x, y)
    }

    /// Straight-line distance `(x, y)` adds to the hop `(a, b)`, m.
    pub(crate) fn via_hop_added_m(&self, xy: (f64, f64), a: u32, b: u32) -> f64 {
        self.added_m(xy, self.stop_xy(a), self.stop_xy(b))
    }

    /// Straight-line distance `xy` adds between two entries of a line's list, m.
    pub(crate) fn added_between_m(&self, xy: (f64, f64), a: Entry, b: Entry) -> f64 {
        let at = |e: Entry| match e {
            Entry::Stop(s) => self.stop_xy(s.node),
            Entry::Via(v) => self.via_live(&v).then(|| self.via_xy(&v)),
        };
        self.added_m(xy, at(a), at(b))
    }

    fn stop_xy(&self, n: u32) -> Option<(f64, f64)> {
        self.node_ok(n).then(|| (self.node_x[n as usize], self.node_y[n as usize]))
    }

    fn added_m(&self, xy: (f64, f64), a: Option<(f64, f64)>, b: Option<(f64, f64)>) -> f64 {
        let (Some(p), Some(q)) = (a, b) else { return f64::INFINITY };
        let d = |u: (f64, f64), v: (f64, f64)| (u.0 - v.0).hypot(u.1 - v.1);
        d(p, xy) + d(xy, q) - d(p, q)
    }

    /// `d`'s lists with the waypoints of each hop in the order its route passes them. None where they are in it, or have no
    /// route to say. A route is found and checked by the piece a train is on, so it says nothing of two on one stretch.
    pub(crate) fn passing_order(&self, d: &LineData) -> Option<Circuit> {
        let shares_hop = |r: usize| d.circuit.vias(r).zip(d.circuit.vias(r).skip(1)).any(|(a, b)| a.0 == b.0);
        if !shares_hop(0) && !shares_hop(1) {
            return None;
        }
        let own = run_stop_nodes(d);
        let e = self.shunt_m(&own);
        let paths = [&d.path[..], d.back.as_ref().map_or(&[], |b| &b.path[..])];
        let sorted = [0, 1].map(|r| {
            let mut vias: Vec<_> = d.circuit.vias(r).collect();
            self.sort_passed(e, &stand_list(&own[r], &d.circuit.runs()[r]), paths[r], &mut vias);
            vias
        });
        if (0..2).all(|r| d.circuit.vias(r).eq(sorted[r].iter().copied())) {
            return None;
        }
        let vias = sorted.into_iter().enumerate().flat_map(|(r, vias)| vias.into_iter().map(move |(hop, v)| (r, hop, v)));
        Some(Circuit::of(laps_with(d.circuit.runs(), vias)))
    }

    /// Put `vias` (hop, waypoint) of a run standing at `stands` in the order its `path` passes them, its trains shunting `e` m
    /// in. Each is passed where the list says, as a search takes them; one the list puts too late, in a save whose track was cut
    /// while its waypoints were the wrong way round, where the hop first passes it. A hop with one it never passes stays as it is.
    fn sort_passed(&self, e: f64, stands: &[Stand], path: &[PathEntry], vias: &mut [(usize, TrackSpot)]) {
        let stops: Vec<u32> = stands.iter().map(|s| s.node).collect();
        let listed: Vec<_> = vias.iter().filter(|x| self.via_live(&x.1)).map(|(k, v)| (*k, v.hop_via())).collect();
        let served = |vias: &[(usize, HopVia)]| Some(serve_walk(self, stands, vias, e, path)).filter(|v| !v.served.contains(&false));
        let Some(visits) = served(&listed).or_else(|| served(&[])) else { return };
        for hop in vias.chunk_by_mut(|a, b| a.0 == b.0) {
            let Some(&[start, end]) = visits.at.get(hop[0].0..hop[0].0 + 2) else { continue };
            let pass = |v: &TrackSpot, from: usize| (from..end as usize).find(|&i| self.via_hits(v.hop_via(), e, &stops, path, i));
            let mut at = start as usize;
            let passed: Option<Vec<_>> = hop.iter().map(|&(k, v)| {
                let on = match pass(&v, at) {
                    Some(i) => {
                        at = i;
                        i
                    }
                    None => pass(&v, start as usize)?,
                };
                Some((on, if path_dir(path[on]) == 0 { v.s } else { -v.s }, (k, v)))
            }).collect();
            let Some(mut passed) = passed else { continue };
            passed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
            hop.iter_mut().zip(passed).for_each(|(x, p)| *x = p.2);
        }
    }

    /// Run `r`'s waypoints as a search over `stops` goes through them, (hop, waypoint) in running order: those whose
    /// track is there.
    pub(crate) fn cycle_vias<'c>(&self, stops: &[u32], circuit: impl Into<Option<&'c Circuit>>, r: usize) -> Vec<(usize, HopVia)> {
        let Some(circuit) = circuit.into() else { return vec![] };
        circuit.vias_along(self, r, stops).into_iter().filter(|x| self.via_live(&x.1)).map(|(k, v)| (k, v.hop_via())).collect()
    }

    /// The rows the service has for run `run` of `d`: each row's stop, and which of the run's own stops are in it.
    pub(crate) fn service_table(&self, d: &LineData, run: usize) -> (Vec<u32>, Vec<Range<usize>>) {
        if run == 0 { service_rows(&d.circuit.runs()[0], &d.stops, false) } else { d.return_rows() }
    }

    /// The row of the list a save has for run `run` of `d` that a waypoint in hop `hop` comes after: of the rows its hop
    /// spans, the one it lies nearest to. None where the list has under two stops.
    pub(crate) fn via_row(&self, d: &LineData, (run, hop, spot): (usize, usize, TrackSpot)) -> Option<u32> {
        let (nodes, rows) = self.service_table(d, run);
        // (without a way back stored, it is read as the line's list turned round)
        let turned = run == 1 && d.back.is_none();
        if rows.len() < 2 || turned && !nodes.iter().eq(d.stops.iter().rev()) {
            let listed: Vec<u32> = if turned { d.stops.iter().rev().copied().collect() } else if run == 1 { nodes } else { d.stops.clone() };
            let alone = Circuit::of(laps_with(d.circuit.runs(), [(run, hop, spot)]));
            return alone.vias_along(self, run, &listed).pop().map(|x| x.0 as u32);
        }
        let last = rows.len() - 2;
        let lo = rows.iter().rposition(|r| !r.is_empty() && r.start <= hop).unwrap_or(0).min(last);
        let hi = rows.iter().position(|r| !r.is_empty() && r.end > hop + 1).unwrap_or(last + 1);
        let added = |k: usize| self.via_hop_added_m(self.via_xy(&spot), nodes[k], nodes[k + 1]);
        (lo..hi.max(lo + 1)).min_by(|&i, &j| added(i).total_cmp(&added(j))).map(|k| k as u32)
    }

    /// Which hop of its list a waypoint of `d` shows after: an exact line's list has the run's own stops.
    pub(crate) fn via_gap(&self, d: &LineData, via: (usize, usize, TrackSpot)) -> Option<u32> {
        if d.exact { Some(via.1 as u32) } else { self.via_row(d, via) }
    }

    /// The key that what sits on track `key` of piece `e` (a waypoint, a picked platform) takes after a running-side
    /// switch: on one-way track, the key `rekeyed` gives an entry on that track run the way it ran before the switch
    /// (the opposite of its way now). Two-way track keeps its key, as does one whose old way no track runs.
    pub(crate) fn switched_key(&self, e: u32, key: u8) -> u8 {
        if !self.edge_ok(e) {
            return key;
        }
        let Some(t) = self.piece_tracks(e).find(|&t| self.track(t).key == key) else {
            return key;
        };
        let old_dir = match self.track(t).way {
            WAY_AB => 1,
            WAY_BA => 0,
            _ => return key,
        };
        // Ignore stub legs (`widened = true`): it goes by the track's own running direction, not a terminal stub.
        self.rekeyed_on(self.track_entry(t, old_dir), true).map_or(key, path_key)
    }
}
