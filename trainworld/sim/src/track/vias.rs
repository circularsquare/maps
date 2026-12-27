//! T-4929: rail waypoints, points a rail line passes through without stopping (docs/track-and-service.md "Waypoints").
//! A waypoint sits on one single track, a piece's track by its key at a chainage, and belongs to one hop of the line,
//! named by its run and its place among that run's own stops (`Via::hop_idx`). A fresh route of that hop goes through it
//! (`Network::route_cycle`). The place is set when the line's stops are written (`Network::place_vias`), never from a
//! route; one whose track is gone is dropped (`TrackWorld::gone_ops`).

use super::compile::{WAY_AB, WAY_BA};
use super::geom;
use super::net::{path_edge, path_key, run_stop_nodes, LineData, Network, PathEntry, StopRules};
use super::runs::{service_rows, Stand};
use std::ops::Range;

/// Most waypoints one hop goes through.
pub const MAX_HOP_VIAS: usize = 4;

/// One waypoint of a rail line (`LineData::vias`), bound to an exact hop occurrence (`hop_idx`) and run direction
/// (`run`: 0 out, 1 back). `hop` holds the two stops of that hop, which find it again when stops are inserted or removed
/// around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Via {
    pub piece: u32,
    /// Its track's key in the piece (`TrackRec::key`).
    pub key: u8,
    /// Metres along the piece from its end a.
    pub s: f32,
    /// The stops either side of it, in its run's order.
    pub hop: (u32, u32),
    /// Its hop among its run's own stops (`run_stop_nodes`), from 0. A save counts it in the line's rows instead
    /// (`Network::via_row`), which also list stops only the other run makes.
    pub hop_idx: u32,
    /// Which run this waypoint belongs to: 0 out, 1 back.
    pub run: u8,
}

/// The rows a line with stops `stops` lists for run `run`: its stops, or its stored return's list.
pub(crate) fn listed_stops(stops: &[u32], back: Option<&super::net::RoutedBack>, run: u8) -> Vec<u32> {
    match back {
        _ if run == 0 => stops.to_vec(),
        Some(b) => b.stops.clone(),
        None => stops.iter().rev().copied().collect(),
    }
}

/// A waypoint as the cycle router carries it: piece, key and chainage in decimetres.
pub type HopVia = (u32, u8, u32);

impl Via {
    pub fn hop_via(&self) -> HopVia {
        (self.piece, self.key, (self.s.max(0.0) * 10.0).round() as u32)
    }
}

/// Nearest forward `(ia < ib)` span of `(a, b)` in `stops` to `(idx, idx + 1)`, preferring narrower spans on ties (so
/// an adjacent shifted `(a, b)` beats a wider span, while inserting a stop inside hop `idx` on a stop-twice line stays
/// between `a` and `b` instead of jumping to another occurrence). On a closed loop with no adjacent `(a, b)`, if
/// `(b, a)` is adjacent, returns `None` so the repeated start/end stop never fakes a forward span for the reversed way.
fn fwd_span(stops: &[u32], a: u32, b: u32, idx: usize) -> Option<(usize, usize)> {
    let n = stops.len();
    if n < 2 {
        return None;
    }
    let has_adj = (0..n - 1).any(|k| (stops[k], stops[k + 1]) == (a, b));
    if !has_adj && super::runs::stops_closed(stops) && (0..n - 1).any(|k| (stops[k], stops[k + 1]) == (b, a)) {
        return None;
    }
    let mut best: Option<(usize, usize, usize)> = None;
    for ia in (0..n).filter(|&i| stops[i] == a) {
        for ib in (ia + 1..n).filter(|&j| stops[j] == b) {
            let score = ia.abs_diff(idx) + ib.abs_diff(idx + 1);
            if best.map_or(true, |bf| score < bf.0 || (score == bf.0 && (ib - ia) < (bf.2 - bf.1))) {
                best = Some((score, ia, ib));
            }
        }
    }
    best.map(|(_, ia, ib)| (ia, ib))
}

impl Network {
    /// Waypoint `v`'s track is there: its piece live and holding a track keyed so.
    pub fn via_live(&self, v: &Via) -> bool {
        self.hop_via_live(v.hop_via())
    }

    pub(crate) fn hop_via_live(&self, (piece, key, _): HopVia) -> bool {
        self.edge_ok(piece) && self.edge_recs[piece as usize].slot_of(key).is_some()
    }

    /// Whether waypoint `v`'s compiled track runs both ways (`WAY_AB | WAY_BA`).
    pub fn via_two_way(&self, v: &Via) -> bool {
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
        let Some((at, _)) = self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), rules, &sn.arr) else {
            return false;
        };
        vias.iter().all(|&(k, via)| (at[k]..at[k + 1].min(path.len())).any(|i| self.via_hits(via, e, stops, path, i)))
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

    /// `vias` belonging to `run` (0 forward, 1 return) resolved to exact hop indices of `stops`:
    /// exact `(hop_idx, hop)` first; else nearest matching `(a, b)` side-by-side (when stops shifted); else if `a` and
    /// `b` still appear in forward order `ia < ib`, the hop between them adding least straight distance (e.g. a stop
    /// inserted inside its hop); else reversed `(b, a)` in reversed order when the waypoint's track runs both ways; else
    /// the nearest hop between `a` and `b`, after `a`, before `b`, or overall (so a one-way waypoint whose hop reversed
    /// stays on its run and must be passed or refuse the edit). Those of the other run or whose track is gone are left
    /// out. `stops` are the run's own. In running order; the order within a hop stays, but for those a loop's lost first
    /// stop leaves at the end of its closing hop.
    pub fn hop_vias(&self, stops: &[u32], vias: &[Via], run: u8) -> Vec<Via> {
        let n = stops.len();
        if n < 2 || vias.is_empty() {
            return vec![];
        }
        let n_hops = n - 1;
        let pair = |k: usize| (stops[k], stops[k + 1]);
        let best_dist = |v: &Via, lo: usize, hi: usize| -> usize {
            let xy = self.via_xy(v);
            let end = hi.max(lo + 1).min(n_hops);
            (lo.min(n_hops - 1)..end)
                .min_by(|&i, &j| self.via_hop_added_m(xy, stops[i], stops[i + 1]).total_cmp(&self.via_hop_added_m(xy, stops[j], stops[j + 1])))
                .unwrap_or(lo.min(n_hops - 1))
        };
        let mut out: Vec<(Via, bool, bool)> = Vec::with_capacity(vias.len());
        for v in vias.iter().filter(|v| v.run == run && self.via_live(v)) {
            let (a, b) = v.hop;
            let idx = v.hop_idx as usize;
            if idx < n_hops && pair(idx) == (a, b) {
                out.push((Via { hop_idx: idx as u32, hop: (a, b), run, ..*v }, false, false));
                continue;
            }
            if let Some((ia, ib)) = fwd_span(stops, a, b, idx) {
                let k = if ib == ia + 1 { ia } else { best_dist(v, ia, ib) };
                out.push((Via { hop_idx: k as u32, hop: pair(k), run, ..*v }, false, false));
                continue;
            }
            // Reversed stop list: flip onto `(b, a)` in reversed order when the waypoint's track runs both ways;
            // a one-way waypoint falls through to the nearest hop so the route must pass it or refuse the edit.
            if self.via_two_way(v) {
                let mirror = n_hops.saturating_sub(1).saturating_sub(idx);
                if let Some(k) = (0..n_hops).filter(|&k| pair(k) == (b, a)).min_by_key(|&k| k.abs_diff(mirror)) {
                    let at = out.iter().position(|o| o.1 && o.0.hop_idx == k as u32).unwrap_or(out.len());
                    out.insert(at, (Via { hop_idx: k as u32, hop: (b, a), run, ..*v }, true, false));
                    continue;
                }
            }
            // A loop's first stop is its last too: a hop leaves the first and arrives at the last. The other way round
            // only for an open line that lost the stop past its end.
            let ia = (0..n - 1).filter(|&i| stops[i] == a).min_by_key(|&i| i.abs_diff(idx)).or((stops[n - 1] == a).then_some(n - 1));
            let ib = (1..n).filter(|&i| stops[i] == b).min_by_key(|&i| i.abs_diff(idx + 1)).or((stops[0] == b).then_some(0));
            let (lo, hi) = match (ia, ib) {
                (Some(i), Some(j)) => (j.min(i), j.max(i)),
                (Some(i), None) => (i.min(n_hops - 1), i.min(n_hops - 1) + 1),
                (None, Some(j)) => (j.saturating_sub(1).min(n_hops - 1), j.saturating_sub(1).min(n_hops - 1) + 1),
                (None, None) => (0, n_hops),
            };
            let k = best_dist(v, lo, hi);
            let wrapped = ia.is_none() && ib == Some(n - 1);
            out.push((Via { hop_idx: k as u32, hop: pair(k), run, ..*v }, false, wrapped));
        }
        out.sort_by_key(|o| (o.0.hop_idx, o.2));
        out.into_iter().map(|o| o.0).collect()
    }

    /// Set every waypoint's place among its run's own stops (`hop_vias`), in running order. Those on a run of
    /// under two stops or whose track is gone stay as they are, behind their run's others.
    pub(crate) fn place_vias(&self, d: &mut LineData) {
        if d.circuit.vias().is_empty() {
            return;
        }
        let own = run_stop_nodes(d);
        let vias = [0u8, 1].into_iter().flat_map(|run| {
            let own = &own[usize::from(run)];
            let mut placed = self.hop_vias(own, d.circuit.vias(), run);
            placed.extend(d.circuit.vias().iter().filter(|v| v.run == run && (own.len() < 2 || !self.via_live(v))));
            placed
        }).collect();
        d.circuit.set_vias(vias);
    }

    /// The rows the service has for run `run` of `d`: each row's stop, and which of the run's own stops are in it.
    fn service_table(&self, d: &LineData, run: u8) -> (Vec<u32>, Vec<Range<usize>>) {
        if run == 0 { service_rows(&d.circuit.runs()[0], &d.stops, false) } else { d.return_rows(self) }
    }

    /// The hop of its run's own stops that waypoint `v` of `d` is in, `v` counted in the line's rows (`listed_stops`).
    /// None on a run of under two stops.
    pub(crate) fn own_hop(&self, d: &LineData, v: &Via) -> Option<Via> {
        let own = &run_stop_nodes(d)[usize::from(v.run == 1)];
        let (_, rows) = self.service_table(d, v.run);
        if own.len() < 2 {
            return None;
        }
        if rows.len() != listed_stops(&d.stops, d.back.as_ref(), v.run).len() {
            return self.hop_vias(own, std::slice::from_ref(v), v.run).pop();
        }
        let k = rows.iter().take(v.hop_idx as usize + 1).filter(|r| !r.is_empty()).last().map_or(0, |r| r.end - 1).min(own.len() - 2);
        Some(Via { hop: (own[k], own[k + 1]), hop_idx: k as u32, ..*v })
    }

    /// The row of the line's list (`listed_stops`) that waypoint `v` of `d` comes after: of the rows its hop spans, the
    /// one it lies nearest to. None where the list has under two stops.
    pub(crate) fn via_row(&self, d: &LineData, v: &Via) -> Option<u32> {
        if self.vias_in_rows {
            return Some(v.hop_idx);
        }
        let listed = listed_stops(&d.stops, d.back.as_ref(), v.run);
        let (nodes, rows) = self.service_table(d, v.run);
        if rows.len() < 2 || v.run == 1 && nodes != listed {
            return self.hop_vias(&listed, std::slice::from_ref(v), v.run).pop().map(|v| v.hop_idx);
        }
        let hop = v.hop_idx as usize;
        let last = rows.len() - 2;
        let lo = rows.iter().rposition(|r| !r.is_empty() && r.start <= hop).unwrap_or(0).min(last);
        let hi = rows.iter().position(|r| !r.is_empty() && r.end > hop + 1).unwrap_or(last + 1);
        let added = |k: usize| self.via_hop_added_m(self.via_xy(v), nodes[k], nodes[k + 1]);
        (lo..hi.max(lo + 1)).min_by(|&i, &j| added(i).total_cmp(&added(j))).map(|k| k as u32)
    }

    /// Which hop of its list waypoint `v` of `d` shows after: an exact line's list has the run's own stops.
    pub(crate) fn via_gap(&self, d: &LineData, v: &Via) -> Option<u32> {
        if d.exact { Some(v.hop_idx) } else { self.via_row(d, v) }
    }

    /// Turn the waypoints of a decoded save, counted in each line's rows, into places among their runs' own stops. Once,
    /// when the lines' runs are known and before any line is written.
    pub(crate) fn own_vias(&mut self) {
        if !std::mem::take(&mut self.vias_in_rows) {
            return;
        }
        for l in 0..self.line_count() as u32 {
            if !self.line_ok(l) || self.line_vias(l).is_empty() {
                continue;
            }
            let Some(d) = self.line_data(l) else { continue };
            self.set_line_vias(l, d.circuit.vias().iter().map(|v| self.own_hop(&d, v).unwrap_or(*v)).collect());
        }
    }

    /// Set each live waypoint's run once from `d`'s runs (`run_stop_nodes`):
    /// - A one-way waypoint whose own run no longer passes its hop's stops in forward order moves to the
    ///   other run when that run does; if its own run still holds both stops in reversed order and the other run does
    ///   not pass them in order, returns `false` so the reorder is refused.
    /// - On a runs-once line (one-way loop or balloon), a live two-way return-run waypoint moves onto run 0.
    /// Returns `false` if a runs-once line still has a live `run == 1` waypoint that could not move onto run 0, or if
    /// a one-way waypoint's stops are reversed on its run and not forward on the other run.
    pub fn set_via_runs(&self, d: &mut LineData) -> bool {
        if d.circuit.vias().is_empty() {
            return true;
        }
        let runs = run_stop_nodes(d);
        let runs_once = super::net::line_runs_once(d);
        let mut ok = true;
        d.circuit.update_vias(|vias| for v in vias {
            if !self.via_live(v) {
                continue;
            }
            let r = v.run as usize;
            if !self.via_two_way(v) {
                let (a, b) = v.hop;
                let idx = v.hop_idx as usize;
                if fwd_span(&runs[r], a, b, idx).is_none() {
                    let other_idx = if r == 1 { runs[0].len().saturating_sub(2).saturating_sub(idx) } else { idx };
                    if let Some((k, _)) = fwd_span(&runs[1 - r], a, b, other_idx) {
                        v.run = (1 - r) as u8;
                        v.hop_idx = k as u32;
                    } else if runs[r].contains(&a) && runs[r].contains(&b) {
                        ok = false;
                    }
                }
            } else if runs_once && r == 1 {
                v.run = 0;
            }
        });
        ok && !(runs_once && d.circuit.vias().iter().any(|v| v.run == 1 && self.via_live(v)))
    }

    /// Line `l`'s waypoints (`LineData::vias`).
    pub fn line_vias(&self, l: u32) -> &[Via] {
        self.line_circuit.get(l as usize).map_or(&[], |c| c.vias())
    }

    /// Where a run's stored path `p`, at its own stops `st` at path indices `at`, passes waypoint `v` on its own track, the
    /// run shunting `e` m in.
    fn via_in_run(&self, v: &Via, e: f64, st: &[u32], p: &[PathEntry], at: &[usize]) -> Option<(usize, Via)> {
        if st.len() < 2 {
            return None;
        }
        let hop_of = |i: usize| (0..st.len() - 1).rev().find(|&k| at[k] <= i).unwrap_or(0);
        let hits: Vec<usize> = (0..p.len()).filter(|&i| self.via_hits(v.hop_via(), e, st, p, i)).collect();
        if hits.is_empty() {
            return None;
        }
        let idx = v.hop_idx as usize;
        let i = hits
            .iter()
            .copied()
            .min_by_key(|&i| {
                let k = hop_of(i);
                let p_eq = (st[k], st[k + 1]) == v.hop;
                let d = k.abs_diff(idx);
                let tier: u8 = if k == idx && p_eq {
                    0
                } else if p_eq && d <= 1 {
                    1
                } else if d <= 1 && (st[k] == v.hop.0 || st[k + 1] == v.hop.1) {
                    2
                } else if p_eq {
                    3
                } else {
                    4
                };
                (tier, d)
            })
            .unwrap();
        let k = hop_of(i);
        let s = v.s.clamp(0.0, self.edge_len[v.piece as usize] as f32);
        Some((i, Via { hop: (st[k], st[k + 1]), hop_idx: k as u32, s, ..*v }))
    }

    /// Where run `rules.run`'s own stops `st` are on its path `p` (`match_rows`), its trains standing at `stands`.
    fn rows_at(&self, st: &[u32], stands: &[Vec<Stand>; 2], p: &[PathEntry], rules: StopRules) -> Option<Vec<usize>> {
        if st.len() < 2 || p.is_empty() {
            return None;
        }
        let sn = self.stop_nodes_for(p, st);
        self.match_rows(&sn.nodes, st, stands, &self.stop_turns(&sn, p), rules, &sn.arr).map(|m| m.0)
    }

    /// Key of `v` after a running-side switch: on one-way track, the key `rekeyed` gives an entry on `v`'s track run
    /// the way it ran before the switch (the opposite of its way now). Two-way and unpaired tracks keep their key.
    pub(crate) fn rekeyed_via(&self, v: &Via) -> u8 {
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

    /// Load conversion for old saves: on a two-run line, move any waypoint whose own run's stored path does not pass
    /// its track onto the other run when that run's stored path does; on a runs-once line (one-way loop), move a
    /// waypoint run 0 misses onto its track's partner when run 0's stored path passes that partner in the same hop.
    /// Returns whether any line changed.
    pub fn vias_to_passing_run(&mut self) -> bool {
        let mut changed = false;
        for l in 0..self.line_count() as u32 {
            if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) || self.line_vias(l).is_empty() {
                continue;
            }
            let runs_once = self.line_runs_once(l);
            let (own, stands) = (self.line_run_stops(l), self.line_stands(l));
            let paths = [self.line_path(l).to_vec(), self.back_path(l).unwrap_or_default()];
            let at = [0, 1].map(|r| self.rows_at(&own[r], &stands, &paths[r], self.line_rules(l).for_run(r as u8)));
            let e = self.shunt_m(&own);
            let passed = |v: &Via, r: usize| at[r].as_ref().and_then(|at| self.via_in_run(v, e, &own[r], &paths[r], at));
            let vias = self.line_vias(l);
            let mut moved = false;
            let mut out: Vec<(u8, usize, Via)> = Vec::with_capacity(vias.len());
            for (k, v) in vias.iter().enumerate() {
                if !self.via_live(v) {
                    out.push((v.run, usize::MAX - vias.len() + k, *v));
                    continue;
                }
                if runs_once {
                    if let Some((pos, _)) = passed(v, 0) {
                        out.push((v.run, pos, *v));
                        continue;
                    }
                    let partner_key = self
                        .piece_tracks(v.piece)
                        .find(|&t| self.track(t).key == v.key)
                        .and_then(|t| self.track(t).partner)
                        .map(|q| self.track(q).key)
                        .filter(|&pk| pk != v.key);
                    if let Some((pos, nv)) = partner_key.and_then(|pk| {
                        passed(&Via { key: pk, ..*v }, 0).filter(|(_, nv)| nv.hop == v.hop && nv.hop_idx == v.hop_idx)
                    }) {
                        moved = true;
                        out.push((v.run, pos, nv));
                    } else {
                        out.push((v.run, usize::MAX - vias.len() + k, *v));
                    }
                    continue;
                }
                let r = (v.run as usize).min(1);
                if let Some((pos, _)) = passed(v, r) {
                    out.push((v.run, pos, *v));
                    continue;
                }
                let other = 1 - r;
                if let Some((pos, nv)) = passed(v, other) {
                    moved = true;
                    out.push((other as u8, pos, Via { run: other as u8, ..nv }));
                } else {
                    out.push((v.run, usize::MAX - vias.len() + k, *v));
                }
            }
            if moved {
                out.sort_by_key(|x| (x.0, x.1));
                if let Some(mut d) = self.line_data(l) {
                    d.circuit.set_vias(out.into_iter().map(|x| x.2).collect());
                    changed |= self.set_line(l, Some(d)).is_ok();
                }
            }
        }
        changed
    }
}
