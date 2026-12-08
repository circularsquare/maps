//! T-4929: rail waypoints, points a rail line passes through without stopping (docs/track-and-service.md "Waypoints").
//! A waypoint sits on one single track, a piece's track by its key at a chainage, and belongs to one hop of the line,
//! named by the stops either side of it (`Via::hop`). A fresh route of that hop goes through it (`Network::find_hop`,
//! by `HopEnds::vias`); the stored path wins, as for platform picks: after every edit each waypoint takes the hop its
//! path passes it in, and one the path no longer passes goes (`Network::vias_now`, `TrackWorld::via_ops`).

use super::compile::{WAY_AB, WAY_BA};
use super::geom;
use super::net::{path_edge, path_key, path_part, Network, PathEntry, StopRules};

/// Most waypoints one hop goes through: `HopEnds` holds them by value, as a hop memo's key.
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

/// A waypoint as a hop's search carries it (`HopEnds::vias`): piece, key and chainage in decimetres.
pub type HopVia = (u32, u8, u32);

impl Via {
    pub fn hop_via(&self) -> HopVia {
        (self.piece, self.key, (self.s.max(0.0) * 10.0).round() as u32)
    }
}

/// `vias`' waypoints on hop `hop_idx`, in running order (`vias` as `Network::hop_vias` leaves them: each resolved to an
/// exact hop index of the stop list being routed). At most `MAX_HOP_VIAS`.
pub fn hop_vias_of(vias: &[Via], hop_idx: u32) -> [Option<HopVia>; MAX_HOP_VIAS] {
    let mut out = [None; MAX_HOP_VIAS];
    for (o, v) in out.iter_mut().zip(vias.iter().filter(|v| v.hop_idx == hop_idx)) {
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

    /// Whether waypoint `v`'s compiled track has a partner track running the opposite way (two-way single track pairs
    /// with itself at compile time; a paired bundle track pairs with the opposite-way track; a 1-way unpaired track
    /// has None).
    pub fn via_has_partner(&self, v: &Via) -> bool {
        if !self.edge_ok(v.piece) {
            return false;
        }
        let Some(t) = self.piece_tracks(v.piece).find(|&t| self.track(t).key == v.key) else {
            return false;
        };
        let tr = self.track(t);
        let Some(p) = tr.partner else {
            return false;
        };
        let pr = self.track(p);
        let opp = ((tr.way & WAY_AB) << 1) | ((tr.way & WAY_BA) >> 1);
        pr.way & opp != 0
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

    /// T-5175: refresh `hop` on loaded return-run (`run == 1`) waypoints once the network is derived, so a line whose
    /// partner return stops at a picked stand-in station (`line_back == None`) carries the return run's own stop pair.
    pub fn sync_back_vias(&mut self) {
        for l in 0..self.line_count() as u32 {
            if !self.line_ok(l) || !self.line_vias(l).iter().any(|v| v.run == 1) {
                continue;
            }
            let back_stops = match self.line_back[l as usize].as_ref() {
                Some(b) => b.stops.clone(),
                None => self.back_own(self.line_stops(l), self.line_path(l), self.line_rules(l), self.line_picks(l)),
            };
            for v in &mut self.line_vias[l as usize] {
                let idx = v.hop_idx as usize;
                if v.run == 1 && idx + 1 < back_stops.len() {
                    v.hop = (back_stops[idx], back_stops[idx + 1]);
                }
            }
        }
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

    /// `vias` resolved to exact hop indices of `stops` for `run` (0 forward, 1 return):
    /// - For waypoints of this `run`: exact `(hop_idx, hop)` first; else nearest matching `(a, b)` side-by-side (when
    ///   stops shifted); else if `a` and `b` still appear in forward order `ia < ib`, the hop between them adding least
    ///   straight distance (e.g. a stop inserted inside its hop); else reversed `(b, a)` ONLY when the waypoint's track
    ///   has a partner; else the hop after `a`, before `b`, or nearest overall.
    /// - For waypoints of the opposite run: NEVER flip a 1-way waypoint with no partner, and never flip an explicit
    ///   return-run waypoint (`v.run == 1`) onto run 0. A forward waypoint (`v.run == 0`) with a partner flips onto the
    ///   mirror hop of run 1 (in reversed order) unless run 1 already holds explicit waypoints on that hop.
    /// Those whose track is gone are left out.
    pub fn hop_vias(&self, stops: &[u32], vias: &[Via], run: u8) -> Vec<Via> {
        let n = stops.len();
        if n < 2 || vias.is_empty() {
            return vec![];
        }
        let n_hops = n - 1;
        let pair = |k: usize| (stops[k], stops[k + 1]);
        let best_dist = |v: &Via, lo: usize, hi: usize| -> usize {
            let (x, y) = self.via_xy(v);
            let at = |s: u32| (self.node_x[s as usize], self.node_y[s as usize]);
            let d = |p: (f64, f64), q: (f64, f64)| (p.0 - q.0).hypot(p.1 - q.1);
            let added = |k: usize| {
                let (p, q) = (at(stops[k]), at(stops[k + 1]));
                d(p, (x, y)) + d((x, y), q) - d(p, q)
            };
            let end = hi.max(lo + 1).min(n_hops);
            (lo.min(n_hops - 1)..end).min_by(|&i, &j| added(i).total_cmp(&added(j))).unwrap_or(lo.min(n_hops - 1))
        };
        let mut out: Vec<(Via, bool)> = Vec::with_capacity(vias.len());
        for v in vias.iter().filter(|v| self.via_live(v)) {
            let (a, b) = v.hop;
            if v.run == run {
                let idx = v.hop_idx as usize;
                if idx < n_hops && pair(idx) == (a, b) {
                    out.push((Via { hop_idx: idx as u32, hop: (a, b), run, ..*v }, false));
                    continue;
                }
                // Find the forward `(ia < ib)` occurrence of `(a, b)` closest to `(idx, idx + 1)`, preferring narrower
                // spans on ties (so an adjacent shifted `(a, b)` beats a wider span, while inserting a stop inside hop
                // `idx` on a stop-twice line stays between `a` and `b` instead of jumping to another occurrence).
                let mut best_fwd: Option<(usize, usize, usize)> = None;
                for ia in (0..n).filter(|&i| stops[i] == a) {
                    for ib in (ia + 1..n).filter(|&j| stops[j] == b) {
                        let score = ia.abs_diff(idx) + ib.abs_diff(idx + 1);
                        if best_fwd.map_or(true, |bf| score < bf.0 || (score == bf.0 && (ib - ia) < (bf.2 - bf.1))) {
                            best_fwd = Some((score, ia, ib));
                        }
                    }
                }
                if let Some((_, ia, ib)) = best_fwd {
                    let k = if ib == ia + 1 { ia } else { best_dist(v, ia, ib) };
                    out.push((Via { hop_idx: k as u32, hop: pair(k), run, ..*v }, false));
                    continue;
                }
                // Reversed stop list: only flip onto `(b, a)` when the waypoint's track has a partner.
                let mirror = n_hops.saturating_sub(1).saturating_sub(idx);
                if let Some(k) = (0..n_hops).filter(|&k| pair(k) == (b, a)).min_by_key(|&k| k.abs_diff(mirror)) {
                    if self.via_has_partner(v) {
                        let at = out.iter().position(|o| o.1 && o.0.hop_idx == k as u32).unwrap_or(out.len());
                        out.insert(at, (Via { hop_idx: k as u32, hop: (b, a), run, ..*v }, true));
                    }
                    continue;
                }
                let ia = (0..n).filter(|&i| stops[i] == a).min_by_key(|&i| i.abs_diff(idx));
                let ib = (0..n).filter(|&i| stops[i] == b).min_by_key(|&i| i.abs_diff(idx + 1));
                let (lo, hi) = match (ia, ib) {
                    (Some(i), Some(j)) => {
                        if !self.via_has_partner(v) {
                            continue;
                        }
                        (j.min(i), j.max(i))
                    }
                    (Some(i), None) => (i.min(n_hops - 1), i.min(n_hops - 1) + 1),
                    (None, Some(j)) => (j.saturating_sub(1).min(n_hops - 1), j.saturating_sub(1).min(n_hops - 1) + 1),
                    (None, None) => (0, n_hops),
                };
                let k = best_dist(v, lo, hi);
                out.push((Via { hop_idx: k as u32, hop: pair(k), run, ..*v }, false));
            } else {
                // Opposite run: never flip a 1-way waypoint without a partner, and never flip an explicit return-run
                // waypoint (`v.run == 1`) onto run 0.
                if v.run != 0 || run != 1 || !self.via_has_partner(v) {
                    continue;
                }
                let mirror = n_hops.saturating_sub(1).saturating_sub(v.hop_idx as usize);
                let same_st = |x: u32, y: u32| x == y || self.station_of(x).is_some_and(|s| self.station_of(y) == Some(s));
                let k = if mirror < n_hops && pair(mirror) == (b, a) {
                    Some(mirror)
                } else {
                    (0..n_hops)
                        .filter(|&k| pair(k) == (b, a))
                        .min_by_key(|&k| k.abs_diff(mirror))
                        .or_else(|| (0..n_hops).filter(|&k| pair(k) == (a, b)).min_by_key(|&k| k.abs_diff(mirror)))
                        .or_else(|| {
                            (mirror < n_hops && {
                                let (p0, p1) = pair(mirror);
                                p0 == b || p1 == a || (same_st(p0, b) && same_st(p1, a))
                            })
                            .then_some(mirror)
                        })
                };
                if let Some(k) = k {
                    if vias.iter().any(|o| o.run == 1 && o.hop_idx == k as u32 && self.via_live(o)) {
                        continue;
                    }
                    let at = out.iter().position(|o| o.1 && o.0.hop_idx == k as u32).unwrap_or(out.len());
                    out.insert(at, (Via { hop_idx: k as u32, hop: pair(k), run: 1, ..*v }, true));
                }
            }
        }
        out.into_iter().map(|o| o.0).collect()
    }

    /// Line `l`'s waypoints (`LineData::vias`).
    pub fn line_vias(&self, l: u32) -> &[Via] {
        self.line_vias.get(l as usize).map_or(&[], |v| &v[..])
    }

    /// The waypoints line `l` keeps after an edit, read from its stored path and return run ("the path wins", as
    /// `plats_now`): each on the exact hop and run its path passes it in, in running order; one its run's path no
    /// longer passes goes. Where the path does not match its stops (a broken line) they stay as they are but those
    /// whose track is gone.
    pub fn vias_now(&self, l: u32) -> Vec<Via> {
        let vias = self.line_vias(l);
        if vias.is_empty() {
            return vec![];
        }
        let (stops, path) = (self.line_stops(l), self.line_path(l));
        let sn = self.stop_nodes_for(path, stops);
        let matched = (stops.len() >= 2).then(|| self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), self.line_rules(l), &sn.arr)).flatten();
        let Some((at0, _)) = matched else { return vias.iter().copied().filter(|v| self.via_live(v)).collect() };
        let resolve = |v: &Via, st: &[u32], p: &[PathEntry], at: &[usize]| -> Option<(usize, Via)> {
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
        };
        let mut out: Vec<(u8, usize, Via)> = vec![];
        for v in vias.iter().filter(|v| v.run == 0 && self.via_live(v)) {
            if let Some((i, nv)) = resolve(v, stops, path, &at0) {
                out.push((0, i, nv));
            }
        }
        if vias.iter().any(|v| v.run == 1 && self.via_live(v)) && !self.line_runs_once(l) {
            match self.back_run(l) {
                Some((bs, bp)) if bs.len() >= 2 => {
                    let sn1 = self.stop_nodes_for(&bp, &bs);
                    if let Some((at1, _)) = self.match_run(&sn1.nodes, &bs, &self.stop_turns(&sn1, &bp), self.line_rules(l).for_run(1), &sn1.arr) {
                        for v in vias.iter().filter(|v| v.run == 1 && self.via_live(v)) {
                            if let Some((i, nv)) = resolve(v, &bs, &bp, &at1) {
                                out.push((1, i, nv));
                            }
                        }
                    } else {
                        for (k, v) in vias.iter().enumerate().filter(|(_, v)| v.run == 1 && self.via_live(v)) {
                            out.push((1, k, *v));
                        }
                    }
                }
                _ => {
                    for (k, v) in vias.iter().enumerate().filter(|(_, v)| v.run == 1 && self.via_live(v)) {
                        out.push((1, k, *v));
                    }
                }
            }
        }
        out.sort_by_key(|x| (x.0, x.1));
        out.into_iter().map(|x| x.2).collect()
    }
}
