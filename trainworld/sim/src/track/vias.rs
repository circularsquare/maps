//! T-4929: rail waypoints, points a rail line passes through without stopping (docs/track-and-service.md "Waypoints").
//! A waypoint sits on one single track, a piece's track by its key at a chainage, and stands among its run's stops in the
//! line's own lists (`Circuit`). A fresh route goes through it between the two stops it stands between
//! (`Network::route_cycle`). One whose track is gone is dropped (`TrackWorld::gone_ops`).

use super::circuit::{laps_with, Circuit};
use super::compile::{WAY_AB, WAY_BA};
use super::geom;
use super::net::{entry, line_runs_once, path_dir, path_edge, path_key, LineData, Network, PathEntry, StopRules};
use super::runs::service_rows;
use std::ops::Range;

/// Most waypoints one hop goes through.
pub const MAX_HOP_VIAS: usize = 4;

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

/// The rows a line with stops `stops` lists for run `run`: its stops, or its stored return's list.
pub(crate) fn listed_stops(stops: &[u32], back: Option<&super::net::RoutedBack>, run: usize) -> Vec<u32> {
    match back {
        _ if run == 0 => stops.to_vec(),
        Some(b) => b.stops.clone(),
        None => stops.iter().rev().copied().collect(),
    }
}

/// A waypoint as the cycle router carries it: piece, key and chainage in decimetres.
pub type HopVia = (u32, u8, u32);

impl TrackSpot {
    pub fn hop_via(&self) -> HopVia {
        (self.piece, self.key, (self.s.max(0.0) * 10.0).round() as u32)
    }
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

    /// Where a waypoint asked for at `v` goes on line `d` (R53). On a line that runs once, where its trains pass `v` but
    /// never the way `v`'s track runs, it goes on the track they do use: no other run could take it as it is.
    pub(crate) fn on_own_rail(&self, d: &LineData, v: TrackSpot) -> TrackSpot {
        if !line_runs_once(d) {
            return v;
        }
        let at = |p: PathEntry| path_edge(p) == v.piece && self.path_window(p).is_some_and(|(a, b)| (a..=b).contains(&f64::from(v.s)));
        let passes: Vec<PathEntry> = d.path.iter().copied().filter(|&p| at(p)).collect();
        match passes.first() {
            Some(&own) if !passes.iter().any(|&p| self.track_of(entry(v.piece, v.key, path_dir(p))).is_some()) => TrackSpot { key: path_key(own), ..v },
            _ => v,
        }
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
        let Some((at, _)) = self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), rules, &sn.arr) else {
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
        if !self.node_ok(a) || !self.node_ok(b) {
            return f64::INFINITY;
        }
        let p = (self.node_x[a as usize], self.node_y[a as usize]);
        let q = (self.node_x[b as usize], self.node_y[b as usize]);
        let d = |u: (f64, f64), v: (f64, f64)| (u.0 - v.0).hypot(u.1 - v.1);
        d(p, xy) + d(xy, q) - d(p, q)
    }

    /// Run `r`'s waypoints as a search over `stops` goes through them, (hop, waypoint) in running order: those whose
    /// track is there.
    pub(crate) fn cycle_vias<'c>(&self, stops: &[u32], circuit: impl Into<Option<&'c Circuit>>, r: usize) -> Vec<(usize, HopVia)> {
        let Some(circuit) = circuit.into() else { return vec![] };
        circuit.vias_along(self, r, stops).into_iter().filter(|x| self.via_live(&x.1)).map(|(k, v)| (k, v.hop_via())).collect()
    }

    /// The rows the service has for run `run` of `d`: each row's stop, and which of the run's own stops are in it.
    pub(crate) fn service_table(&self, d: &LineData, run: usize) -> (Vec<u32>, Vec<Range<usize>>) {
        if run == 0 { service_rows(&d.circuit.runs()[0], &d.stops, false) } else { d.return_rows(self) }
    }

    /// The row of the line's list (`listed_stops`) that a waypoint in hop `hop` of run `run` of `d` comes after: of the
    /// rows its hop spans, the one it lies nearest to. None where the list has under two stops.
    pub(crate) fn via_row(&self, d: &LineData, (run, hop, spot): (usize, usize, TrackSpot)) -> Option<u32> {
        let listed = listed_stops(&d.stops, d.back.as_ref(), run);
        let (nodes, rows) = self.service_table(d, run);
        if rows.len() < 2 || run == 1 && nodes != listed {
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

    /// Key of `v` after a running-side switch: on one-way track, the key `rekeyed` gives an entry on `v`'s track run
    /// the way it ran before the switch (the opposite of its way now). Two-way and unpaired tracks keep their key.
    pub(crate) fn rekeyed_via(&self, v: &TrackSpot) -> u8 {
        if !self.edge_ok(v.piece) {
            return v.key;
        }
        let Some(t) = self.piece_tracks(v.piece).find(|&t| self.track(t).key == v.key) else {
            return v.key;
        };
        let old_dir = match self.track(t).way {
            WAY_AB => 1,
            WAY_BA => 0,
            _ => return v.key,
        };
        // Ignore stub legs (`widened = true`): a waypoint sits on the track's own running direction, not a terminal stub.
        self.rekeyed_on(self.track_entry(t, old_dir), true).map_or(v.key, path_key)
    }
}
