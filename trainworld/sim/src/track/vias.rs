//! T-4929: rail waypoints, points a rail line passes through without stopping (docs/track-and-service.md "Waypoints").
//! A waypoint sits on one single track, a piece's track by its key at a chainage, and belongs to one hop of the line,
//! named by the stops either side of it (`Via::hop`). A fresh route of that hop goes through it (`Network::route_cycle`);
//! after every edit each waypoint takes the hop its path passes it in, one whose track is gone is
//! dropped, and a live waypoint its path does not pass stays as it is (`Network::vias_now`, `TrackWorld::gone_ops`).

use super::compile::{WAY_AB, WAY_BA};
use super::geom;
use super::net::{path_edge, path_key, path_part, Network, PathEntry, StopRules};

/// Most waypoints one hop goes through.
pub const MAX_HOP_VIAS: usize = 4;

/// One waypoint of a rail line (`LineData::vias`), bound to an exact hop occurrence (`hop_idx`) and run direction
/// (`run`: 0 forward along `stops`, 1 return along `back_run`). `hop` holds the two stop stations of that hop as a
/// fallback when stops are inserted or removed around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Via {
    pub piece: u32,
    /// Its track's key in the piece (`TrackRec::key`).
    pub key: u8,
    /// Metres along the piece from its end a.
    pub s: f32,
    /// The stops either side of it, in its run's order.
    pub hop: (u32, u32),
    /// Exact 0-based hop index in its run's stop list (`stops` for run 0, return stops for run 1).
    pub hop_idx: u32,
    /// Which run this waypoint belongs to: 0 = forward (`stops`), 1 = return (`back_run`).
    pub run: u8,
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

    /// What a search matches a waypoint by: its piece, key and the part of the piece it lies in (the stations on the
    /// piece cut it, `part_nodes`), so a hop never takes it for passed a station early.
    pub(crate) fn via_target(&self, (piece, key, dm): HopVia) -> (u32, u8, u32) {
        let s = dm as f64 / 10.0;
        (piece, key, self.anchors_by_record(piece).iter().filter(|a| a.1 < s).count() as u32)
    }

    /// Whether path entry `p` runs over the waypoint `target` names (`via_target`): on the waypoint's own track only.
    pub(crate) fn via_hits(&self, (piece, key, part): (u32, u8, u32), p: PathEntry) -> bool {
        path_edge(p) == piece && path_part(p) == part && path_key(p) == key
    }

    /// Whether `path` (matching `stops`) hits waypoint `target` specifically within hop `hop_idx`.
    pub fn path_hits_via_in_hop(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, hop_idx: u32, target: (u32, u8, u32)) -> bool {
        self.path_hits_vias_in_hop(stops, path, rules, hop_idx, &[target])
    }

    /// Whether `path` (matching `stops`) hits every target in `targets` specifically within hop `hop_idx`.
    pub fn path_hits_vias_in_hop(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, hop_idx: u32, targets: &[(u32, u8, u32)]) -> bool {
        let k = hop_idx as usize;
        if stops.len() < 2 || k + 1 >= stops.len() || path.is_empty() {
            return false;
        }
        let sn = self.stop_nodes_for(path, stops);
        let Some((at, _)) = self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), rules, &sn.arr) else {
            return false;
        };
        let (a, b) = (at[k].min(path.len()), at[k + 1].min(path.len()));
        targets.iter().all(|&target| path[a..b].iter().any(|&p| self.via_hits(target, p)))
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
    /// out.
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
        let mut out: Vec<(Via, bool)> = Vec::with_capacity(vias.len());
        for v in vias.iter().filter(|v| v.run == run && self.via_live(v)) {
            let (a, b) = v.hop;
            let idx = v.hop_idx as usize;
            if idx < n_hops && pair(idx) == (a, b) {
                out.push((Via { hop_idx: idx as u32, hop: (a, b), run, ..*v }, false));
                continue;
            }
            if let Some((ia, ib)) = fwd_span(stops, a, b, idx) {
                let k = if ib == ia + 1 { ia } else { best_dist(v, ia, ib) };
                out.push((Via { hop_idx: k as u32, hop: pair(k), run, ..*v }, false));
                continue;
            }
            // Reversed stop list: flip onto `(b, a)` in reversed order when the waypoint's track runs both ways;
            // a one-way waypoint falls through to the nearest hop so the route must pass it or refuse the edit.
            if self.via_two_way(v) {
                let mirror = n_hops.saturating_sub(1).saturating_sub(idx);
                if let Some(k) = (0..n_hops).filter(|&k| pair(k) == (b, a)).min_by_key(|&k| k.abs_diff(mirror)) {
                    let at = out.iter().position(|o| o.1 && o.0.hop_idx == k as u32).unwrap_or(out.len());
                    out.insert(at, (Via { hop_idx: k as u32, hop: (b, a), run, ..*v }, true));
                    continue;
                }
            }
            let ia = (0..n).filter(|&i| stops[i] == a).min_by_key(|&i| i.abs_diff(idx));
            let ib = (0..n).filter(|&i| stops[i] == b).min_by_key(|&i| i.abs_diff(idx + 1));
            let (lo, hi) = match (ia, ib) {
                (Some(i), Some(j)) => (j.min(i), j.max(i)),
                (Some(i), None) => (i.min(n_hops - 1), i.min(n_hops - 1) + 1),
                (None, Some(j)) => (j.saturating_sub(1).min(n_hops - 1), j.saturating_sub(1).min(n_hops - 1) + 1),
                (None, None) => (0, n_hops),
            };
            let k = best_dist(v, lo, hi);
            out.push((Via { hop_idx: k as u32, hop: pair(k), run, ..*v }, false));
        }
        out.into_iter().map(|o| o.0).collect()
    }

    /// Set each live waypoint's run once from `d`'s runs (`run_stop_nodes`):
    /// - A one-way waypoint whose own run no longer passes its hop's stops in forward order moves to the
    ///   other run when that run does; if its own run still holds both stops in reversed order and the other run does
    ///   not pass them in order, returns `false` so the reorder is refused.
    /// - On a runs-once line (one-way loop or balloon), a live two-way return-run waypoint moves onto run 0.
    /// Returns `false` if a runs-once line still has a live `run == 1` waypoint that could not move onto run 0, or if
    /// a one-way waypoint's stops are reversed on its run and not forward on the other run.
    pub fn set_via_runs(&self, d: &mut super::net::LineData) -> bool {
        if d.vias.is_empty() {
            return true;
        }
        let runs = super::net::run_stop_nodes(d);
        let runs_once = super::net::line_runs_once(d);
        let mut ok = true;
        for v in &mut d.vias {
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
        }
        ok && !(runs_once && d.vias.iter().any(|v| v.run == 1 && self.via_live(v)))
    }

    /// Line `l`'s waypoints (`LineData::vias`).
    pub fn line_vias(&self, l: u32) -> &[Via] {
        self.line_vias.get(l as usize).map_or(&[], |v| &v[..])
    }

    /// Where a run's stored path `p` (matching stops `st` at path indices `at`) passes waypoint `v` on its own track.
    fn via_in_run(&self, v: &Via, st: &[u32], p: &[PathEntry], at: &[usize]) -> Option<(usize, Via)> {
        if st.len() < 2 {
            return None;
        }
        let t = self.via_target(v.hop_via());
        let hop_of = |i: usize| (0..st.len() - 1).rev().find(|&k| at[k] <= i).unwrap_or(0);
        let hits: Vec<usize> = (0..p.len()).filter(|&i| self.via_hits(t, p[i])).collect();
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

    /// Where the rows `st` of a run stopping at `own` stand on its path `p` (`match_rows`).
    fn rows_at(&self, st: &[u32], own: &[u32], p: &[PathEntry], rules: StopRules) -> Option<Vec<usize>> {
        if st.len() < 2 || p.is_empty() {
            return None;
        }
        let sn = self.stop_nodes_for(p, own);
        self.match_rows(&sn.nodes, st, own, &self.stop_turns(&sn, p), rules, &sn.arr).map(|m| m.0)
    }

    /// Put each waypoint of `d` on the hop its run's path passes it in, once `stops` and `back` list their stops in
    /// another order. One whose track is gone, or whose path misses it, stays as it is.
    pub(crate) fn rehop_vias(&self, d: &mut super::net::LineData, rules: StopRules) {
        if d.vias.is_empty() {
            return;
        }
        let own = super::net::run_stop_nodes(d);
        let fwd = self.rows_at(&super::runs::run_nodes(&d.runs, &d.stops, 0), &own[0], &d.path, rules).map(|at| (&d.stops, &d.path, at));
        let back = d.back.as_ref().and_then(|b| Some((&b.stops, &b.path, self.rows_at(&b.stops, &own[1], &b.path, rules.for_run(1))?)));
        let runs = [fwd, back];
        d.vias = d.vias.iter().map(|v| {
            runs[usize::from(v.run == 1)].as_ref()
                .filter(|_| self.via_live(v))
                .and_then(|(st, p, at)| self.via_in_run(v, st, p, at))
                .map_or(*v, |x| x.1)
        }).collect();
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
            let (stops, path) = (self.line_stops(l), self.line_path(l));
            let fwd_nodes = crate::track::runs::run_nodes(self.line_runs(l), stops, 0);
            let own = self.line_run_stops(l);
            let fwd = self.rows_at(&fwd_nodes, &own[0], path, self.line_rules(l)).map(|at0| {
                let st0 = if fwd_nodes.len() == stops.len() { stops.to_vec() } else { fwd_nodes };
                (st0, path.to_vec(), at0)
            });
            let back = (!runs_once)
                .then(|| self.back_run(l))
                .flatten()
                .and_then(|(bs, bp)| {
                    let at1 = self.rows_at(&bs, &own[1], &bp, self.line_rules(l).for_run(1))?;
                    Some((bs, bp, at1))
                });
            let runs = [fwd, back];
            let vias = self.line_vias(l);
            let mut moved = false;
            let mut out: Vec<(u8, usize, Via)> = Vec::with_capacity(vias.len());
            for (k, v) in vias.iter().enumerate() {
                if !self.via_live(v) {
                    out.push((v.run, usize::MAX - vias.len() + k, *v));
                    continue;
                }
                if runs_once {
                    if let Some((pos, _)) = runs[0].as_ref().and_then(|(st, p, at)| self.via_in_run(v, st, p, at)) {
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
                        let pv = Via { key: pk, ..*v };
                        runs[0]
                            .as_ref()
                            .and_then(|(st, p, at)| self.via_in_run(&pv, st, p, at))
                            .filter(|(_, nv)| nv.hop == v.hop && nv.hop_idx == v.hop_idx)
                    }) {
                        moved = true;
                        out.push((v.run, pos, nv));
                    } else {
                        out.push((v.run, usize::MAX - vias.len() + k, *v));
                    }
                    continue;
                }
                let r = (v.run as usize).min(1);
                let own_hit = runs[r].as_ref().and_then(|(st, p, at)| self.via_in_run(v, st, p, at));
                if let Some((pos, _)) = own_hit {
                    out.push((v.run, pos, *v));
                    continue;
                }
                let other = 1 - r;
                if let Some((pos, nv)) = runs[other].as_ref().and_then(|(st, p, at)| self.via_in_run(v, st, p, at)) {
                    moved = true;
                    out.push((other as u8, pos, Via { run: other as u8, ..nv }));
                } else {
                    out.push((v.run, usize::MAX - vias.len() + k, *v));
                }
            }
            if moved {
                out.sort_by_key(|x| (x.0, x.1));
                if let Some(mut d) = self.line_data(l) {
                    d.vias = out.into_iter().map(|x| x.2).collect();
                    changed |= self.set_line(l, Some(d)).is_ok();
                }
            }
        }
        changed
    }

    /// The waypoints line `l` keeps after an edit, read from its stored path and return run: each on the exact hop and
    /// run its path passes it in, in running order; only waypoints whose track is gone (`!via_live`) are dropped, while
    /// a live waypoint its run's path no longer passes stays as it is.
    pub fn vias_now(&self, l: u32) -> Vec<Via> {
        let vias = self.line_vias(l);
        if vias.is_empty() {
            return vec![];
        }
        let (stops, path) = (self.line_stops(l), self.line_path(l));
        let fwd = crate::track::runs::run_nodes(self.line_runs(l), stops, 0);
        let own = self.line_run_stops(l);
        let Some(at0) = self.rows_at(&fwd, &own[0], path, self.line_rules(l)) else {
            return vias.iter().copied().filter(|v| self.via_live(v)).collect();
        };
        let back = (!self.line_runs_once(l)).then(|| self.back_run(l)).flatten().and_then(|(bs, bp)| {
            let at1 = self.rows_at(&bs, &own[1], &bp, self.line_rules(l).for_run(1))?;
            Some((bs, bp, at1))
        });
        let mut out: Vec<(u8, usize, Via)> = vec![];
        for (k, v) in vias.iter().enumerate().filter(|(_, v)| self.via_live(v)) {
            if v.run == 0 {
                if let Some((i, nv)) = self.via_in_run(v, stops, path, &at0) {
                    out.push((0, i, nv));
                } else {
                    out.push((0, path.len() + k, *v));
                }
            } else if let Some((bs, bp, at1)) = &back {
                if let Some((i, nv)) = self.via_in_run(v, bs, bp, at1) {
                    out.push((1, i, nv));
                } else {
                    out.push((1, bp.len() + k, *v));
                }
            } else {
                out.push((1, path.len() + k, *v));
            }
        }
        out.sort_by_key(|x| (x.0, x.1));
        out.into_iter().map(|x| x.2).collect()
    }
}
