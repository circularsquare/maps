//! T-5543 / T-5348 (R27): a shunt, a train reversing partway right past a switch on two-way or one-way track. A line's
//! path holds it as `[a, h, h back, b]`: in through switch X on `a` onto `h`, back out on `h`'s own track the other way,
//! and on through X onto `b`. The train reverses `shunt_m` in from X, so `h` and its way back each run that far, not
//! their whole part: the router, the line check, timing, capacity and every reader of a run's windows take it from here.

use super::net::{entry, part_field, path_dir, path_edge, path_key, path_part, path_span, with_field, with_part, with_span, Network, PathEntry, View};
use super::pair_walk::placement::{pair_on, Walk};
use super::params::{BARE_END_CLEAR_M, CAR_LEN};
use super::throat::{Fit, THROAT_MAX_M};

pub(in crate::track) const WALK_LEGS: usize = 16;

/// One piece visited while walking out from a platform end along the line's own tracks within `THROAT_MAX_M`.
pub(in crate::track) struct WalkStep {
    pub edge: u32,
    pub start_s: f64,
    pub fwd: bool,
    pub slots: [usize; 2],
    pub dist: f64,
    pub host: bool,
}

/// A stretch of piece `edge` between two nodes that a crossover lies along: its chainages and the nodes there, a to b.
#[derive(Clone, Copy, Debug)]
pub(in crate::track) struct XoStretch {
    pub edge: u32,
    pub span: [f64; 2],
    pub nodes: [u32; 2],
}

/// Control returned by a caller's per-piece visitor in `Network::walk_turnback_side`.
pub(in crate::track) enum WalkAction<T> {
    Continue,
    Stop,
    Take(T),
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct LapBan {
    pub nodes: (u32, u32),
    pub piece: Option<u32>,
}

#[derive(Clone, Copy)]
pub(super) struct FarTurn<'a> {
    pub shunt_m: f64,
    pub tram: bool,
    pub mirror: &'a [LapBan],
}

impl FarTurn<'_> {
    pub fn barred(self, net: &Network, p: PathEntry) -> bool {
        let piece = path_edge(p);
        if net.edge_barred(piece, self.tram) {
            return true;
        }
        if self.mirror.is_empty() {
            return false;
        }
        let hit = |q: PathEntry| {
            let nodes = net.path_nodes(q);
            self.mirror.iter().any(|ban| ban.nodes == nodes && ban.piece.is_none_or(|e| e == piece))
        };
        if net.edge_recs[piece as usize].blueprint_nodes().is_empty() {
            hit(p)
        } else {
            net.stretches(&[p]).into_iter().any(|st| hit(st.entry))
        }
    }
}

/// What a stored reversal is (`Network::reversal`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reversal {
    /// A shunt whose legs are the `span` entries before the reversal and the `span` after it, reversing `rem` m into the
    /// last of them.
    Shunt { span: usize, rem: f64 },
    /// A shunt with too little track past its switch: no train turns there.
    ShortShunt,
    /// A stop's or a track end's own turn, or no reversal at all.
    Other,
}

impl Network {
    /// How many cars the shortest platform of stations `plats` holds, at least one: a line's longest train.
    pub fn cars_fit(&self, plats: impl IntoIterator<Item = u32>) -> u32 {
        let min_plat = plats.into_iter().map(|s| self.platform_len(s)).min().unwrap_or(0) as f64;
        (min_plat / CAR_LEN).floor().max(1.0) as u32
    }

    /// How far in from its switch a train of a line reverses in a shunt (E), m: the longest train the platforms of both
    /// `runs`' own stops (`run_stop_nodes`) take, with `BARE_END_CLEAR_M` clear of the switch behind it and again ahead of
    /// it. The router, the check, timing and drawing all pass both runs, whichever run or lap they look at, so they agree
    /// whatever cars the line runs. The trains fit in it, except on an exact line whose way back alone uses a shorter
    /// stand-in platform: `rail_line` leaves that platform out of the train's length.
    pub fn shunt_m(&self, runs: &[impl AsRef<[u32]>; 2]) -> f64 {
        self.cars_fit(runs.iter().flat_map(|run| run.as_ref()).copied()) as f64 * CAR_LEN + 2.0 * BARE_END_CLEAR_M
    }

    pub(super) fn shunt_track(&self, from: u32, e: u32) -> bool {
        self.edge_built[e as usize] && !self.edge_busway(e) && (!self.edge_tram(e) || self.edge_tram(from))
    }

    /// Where a past-the-platform turnback walk starts from stop `n` arrived on `(e, dir)` with `slots`:
    /// `(piece, toward, s, slots)` where `toward` is the end it runs toward (`1` = forward) and `s` is the chainage
    /// at the platform's far end.
    pub(super) fn past_platform_start(
        &self, n: u32, e: u32, dir: u32, slots: [usize; 2],
    ) -> Option<(u32, usize, f64, [usize; 2])> {
        let reach = self.platform_reach(n);
        if let Some((ae, mid)) = self.anchor_of(n).filter(|a| a.0 == e) {
            let s = if dir == 0 { mid + reach } else { mid - reach };
            return Some((ae, 1 - dir as usize, s, slots));
        }
        // Station node `n` has `platform_len(n) > 0`, which stops `Walk::Throat` (`track_on_past_crossover`);
        // `track_partner_past_crossover` uses the same pairing without stopping at `n` itself.
        let end = 1 - dir as usize;
        let (o0, w0, s0) = self.track_partner_past_crossover(e, end, slots[0])?;
        let (o1, w1, s1) = self.track_partner_past_crossover(e, end, slots[1])?;
        if o0 != o1 || w0 != w1 {
            return None;
        }
        let len = self.edge_len[o0 as usize];
        let s = if w0 == 0 { reach.min(len) } else { (len - reach).max(0.0) };
        Some((o0, 1 - w0, s, [s0, s1]))
    }

    /// Walk out from `(edge, start_s, fwd, slots)` up to `THROAT_MAX_M` along `walk`, invoking `visit` on each
    /// visited piece (plain or crossover host) until `visit` returns `Take` or `Stop`, `THROAT_MAX_M` is passed,
    /// a cycle is hit, or `walk.step` ends. Both proposer (`far_cand`) and placer (`spot_on_side`) use this walk.
    pub(in crate::track) fn walk_turnback_side<T>(
        &self,
        mut edge: u32,
        mut start_s: f64,
        mut fwd: bool,
        mut slots: [usize; 2],
        walk: Walk<'_>,
        mut visit: impl FnMut(WalkStep) -> WalkAction<T>,
    ) -> Option<T> {
        let mut dist = walk.from_m();
        let mut seen = vec![edge];
        for _ in 0..WALK_LEGS {
            let len = self.edge_len[edge as usize];
            if self.edge_tracks[edge as usize] < 2 || !(0.0..=len).contains(&start_s) {
                return None;
            }
            let host = self.is_crossover_host(edge);
            match visit(WalkStep { edge, start_s, fwd, slots, dist, host }) {
                WalkAction::Take(v) => return Some(v),
                WalkAction::Stop => return None,
                WalkAction::Continue => {}
            }
            dist += if fwd { len - start_s } else { start_s };
            if dist > THROAT_MAX_M + 1e-6 {
                return None;
            }
            let Some((oe, ow, nslots)) = walk.step(self, edge, fwd as u32, slots) else { return None };
            if seen.contains(&oe) {
                return None;
            }
            seen.push(oe);
            edge = oe;
            fwd = ow == 0;
            start_s = if fwd { 0.0 } else { self.edge_len[oe as usize] };
            slots = nslots;
        }
        None
    }

    /// The stretch crossover `x` lies along where that is one piece: the whole of it, or the part between planned junctions.
    pub(in crate::track) fn crossover_stretch(&self, x: u32) -> Option<XoStretch> {
        let run = self.crossover(x)?;
        let &[st] = run.chain.as_slice() else { return None };
        let lo = u32::from(!st.same_dir);
        Some(XoStretch { edge: st.piece, span: [st.lo, st.hi], nodes: [self.end_node(x, lo), self.end_node(x, 1 - lo)] })
    }

    /// The stretches of piece `e` that crossovers lie along (`crossover_stretch`), a to b.
    pub(in crate::track) fn crossover_stretches(&self, e: u32) -> Vec<XoStretch> {
        let mut out: Vec<XoStretch> = vec![];
        let planned = self.edge_recs[e as usize].blueprint_nodes().iter().map(|b| b.node);
        for n in std::iter::once(self.edge_a[e as usize]).chain(planned) {
            for &c in self.node_ports[n as usize].ends() {
                let (x, far) = (c >> 1, self.end_node(c >> 1, 1 - (c & 1)));
                if x == e || self.edge_tracks[x as usize] != 1 || (far != self.edge_b[e as usize] && self.host_at(far, e).is_none()) {
                    continue;
                }
                let st = self.crossover_stretch(x).filter(|st| st.edge == e && st.nodes[0] == n);
                out.extend(st.filter(|st| !out.iter().any(|o| o.nodes == st.nodes)));
            }
        }
        out
    }

    /// The nearest crossover stretch of `step`'s piece within `window` and the throat that takes another crossover
    /// (`parallel_host_slot_free`) with room past it for `turn`.
    pub(in crate::track) fn stretch_spot(
        &self, step: &WalkStep, window: (f64, f64), fit: Fit, from_hi: Option<bool>, turn: Option<FarTurn<'_>>,
    ) -> Option<XoStretch> {
        let mut all = self.crossover_stretches(step.edge);
        if !step.fwd {
            all.reverse();
        }
        all.into_iter().find(|st| {
            let [lo, hi] = st.span;
            lo >= window.0 - 1e-6 && hi <= window.1 + 1e-6
                && step.dist + (if step.fwd { lo } else { hi } - step.start_s).abs() <= THROAT_MAX_M + 1e-6
                && self.parallel_host_slot_free(st, step.slots, fit, from_hi)
                && self.host_room(st, step.fwd as u32, step.slots, turn)
        })
    }

    /// T-5181 / T-5462: whether crossover stretch `st` can take another crossover single between `slots` on its two
    /// nodes: a parallel one (4+ tracks) overlapping or sharing no track with the singles there, or, where `from_hi`
    /// gives its diagonal (its first node on `slots[1]` where true, else on `slots[0]`), the opposing leg of an X
    /// scissors on the same pair as the one single there.
    pub(in crate::track) fn parallel_host_slot_free(&self, st: &XoStretch, slots: [usize; 2], fit: Fit, from_hi: Option<bool>) -> bool {
        let (e, [lo, hi]) = (st.edge, st.span);
        let recs = &self.edge_recs[e as usize];
        let n = recs.n() as usize;
        if slots[0] == slots[1] || slots[0] >= n || slots[1] >= n || self.ramp_spans(e).into_iter().any(|(a, b)| a < hi && lo < b) {
            return false;
        }
        let (k0, k1) = (recs.recs()[slots[0]].key, recs.recs()[slots[1]].key);
        let d01 = self.track_off_at(e, k1, hi).gap(self.track_off_at(e, k0, lo)).abs();
        let d10 = self.track_off_at(e, k1, lo).gap(self.track_off_at(e, k0, hi)).abs();
        if hi - lo < fit.least_len(d01.max(d10), self.edge_kind[e as usize].spec().min_radius) - 1e-6 {
            return false;
        }
        // (at a planned junction the piece carries on as itself, and its ends there always have ids)
        let ends_ok = (0..2u32).all(|w| {
            self.host_at(st.nodes[w as usize], e).is_some()
                || pair_on(self, e, w, slots).is_some_and(|(o, ow, os)| {
                    let recs = self.edge_recs[o as usize].recs();
                    os.iter().all(|&s| recs.get(s).is_some_and(|r| r.join[ow as usize].is_link() && r.end[ow as usize] != 0))
                })
        });
        if !ends_ok {
            return false;
        }
        let (nlo, nhi) = (slots[0].min(slots[1]), slots[0].max(slots[1]));
        let x_n1 = from_hi.map(|hi| slots[hi as usize]);
        let mut x_mate = false;
        for c in self.crossovers_between(e, st.nodes) {
            let Some([ma, mb]) = self.crossed_slots(c, e) else { return false };
            let (elo, ehi) = (ma.min(mb), ma.max(mb));
            if nhi < elo || nlo > ehi {
                continue;
            }
            if x_mate || (elo, ehi) != (nlo, nhi) || x_n1.is_none_or(|x| x == ma) {
                return false;
            }
            x_mate = true;
        }
        // (an X leg follows its mate's S, so it may lie on any host; a parallel single copies the host's one straight piece)
        x_mate || (n >= 4 && self.edge_pieces(e).iter().filter(|p| p.s0 < hi - 1e-6 && lo + 1e-6 < p.s0 + p.len).count() == 1)
    }

    /// Before the crossover splits the piece there is no shunt entry to walk.
    pub(super) fn far_turn_run(
        &self, e: u32, s: f64, toward: usize, slots: [usize; 2], turn: FarTurn<'_>,
    ) -> Option<f64> {
        if self.edge_tracks[e as usize] < 2 {
            return None;
        }
        let part = self.cuts_of(e).partition_point(|c| c.1 < s || (toward == 1 && c.1 == s));
        let key = self.edge_recs[e as usize].recs()[slots[1]].key;
        let first = with_part(entry(e, key, 1 - toward as u32), part as u32);
        let mut distance = 0.0;
        let mut can_shunt = true;
        let mut facing_stub = true;
        let mut seen = vec![];
        let mut prev = None;
        for _ in 0..WALK_LEGS {
            let check = |away| {
                let o = path_edge(away);
                let back = with_part(entry(o, path_key(away), 1 - path_dir(away)), path_part(away));
                if seen.contains(&o) || turn.barred(self, away) || turn.barred(self, back) {
                    return None;
                }
                self.track_of(back)?;
                // The future switch supplies a missing outward leg only through consecutive wrong-way pieces.
                let facing = facing_stub && self.track_of(away).is_none();
                let reversible = self.shunt_track(prev.map_or(e, path_edge), o) && (facing || self.shunt_back(away) == Some(back));
                Some((away, facing, reversible))
            };
            let (away, facing, reversible) = match prev {
                None => check(first)?,
                Some(p) => self.shunt_next(p, View::Planned).filter(|&q| self.edge_tracks[path_edge(q) as usize] >= 2).find_map(check)?,
            };
            seen.push(path_edge(away));
            facing_stub = facing;
            can_shunt &= reversible;
            let o = path_edge(away);
            let fwd = path_dir(away) == 0;
            let len = self.edge_len[o as usize];
            let cuts = self.cuts_of(o);
            let part = path_part(away) as usize;
            let cut = if fwd { cuts.get(part) } else { cuts[..part].last() };
            let limit = cut.map_or(if fwd { len } else { 0.0 }, |c| c.1);
            let start = if prev.is_none() { s } else if fwd { 0.0 } else { len };
            distance += (limit - start).abs();
            if can_shunt && distance >= turn.shunt_m {
                return Some(turn.shunt_m);
            }
            if cut.is_none() && self.bare_end(self.path_nodes(away).1) {
                return Some(distance);
            }
            prev = Some(away);
        }
        None
    }

    pub(super) fn shunt_in(&self, p: PathEntry) -> impl Iterator<Item = PathEntry> + '_ {
        self.stub_shunt_in(p).chain(self.bp_through_from(p))
    }

    pub(super) fn shunt_out(&self, p: PathEntry) -> impl Iterator<Item = PathEntry> + '_ {
        self.stub_shunt_out(p).chain(self.bp_through_from(p))
    }

    pub(super) fn shunt_out_ok(&self, p: PathEntry, q: PathEntry) -> bool {
        self.stub_shunt_out_ok(p, q) || self.bp_through_from(p).any(|b| b == q)
    }

    /// The way back of a shunt run in on entry `h` (from `shunts_from`): `h` run the other way on its own track and
    /// part (which ends at the first station on it, so none lies within E). Resolves through `entry_track` so one-way
    /// track shunts on a stub leg (`stubturn.rs`). None where neither side has a leg.
    pub fn shunt_back(&self, h: PathEntry) -> Option<PathEntry> {
        let t = self.entry_track(h)?;
        let q = with_field(self.track_entry(t, 1 - path_dir(h)), part_field(h));
        (self.entry_track(q) == Some(t)).then_some(q)
    }

    fn shunt_onward(&self, e: u32, end: usize, slot: usize) -> impl Iterator<Item = PathEntry> + '_ {
        self.tracks_into(e, end, slot).into_iter().map(|(o, w, s)| {
            let key = self.edge_recs[o as usize].recs()[s].key;
            with_part(entry(o, key, w as u32), self.enter_part(o, w as u32))
        })
    }

    pub(super) fn shunt_next(&self, h: PathEntry, view: View) -> impl Iterator<Item = PathEntry> + '_ {
        let e = path_edge(h);
        let at_cut = self.at_cut(h);
        let past_cut = (!view.planned_stations && at_cut && !self.station_built(self.path_nodes(h).1) && self.entry_built(h)).then(|| {
            let dir = path_dir(h);
            let next_part = if dir == 0 { path_part(h) + 1 } else { path_part(h) - 1 };
            with_part(entry(e, path_key(h), dir), next_part)
        });
        let slot = (!at_cut).then(|| self.edge_recs[e as usize].slot_of(path_key(h))).flatten();
        past_cut.into_iter().chain(slot.into_iter().flat_map(move |s| self.shunt_onward(e, 1 - path_dir(h) as usize, s as usize)))
    }

    pub fn shunt_walk(&self, h0: PathEntry, e: f64, stop_nodes: &[u32], barred: impl Fn(PathEntry) -> bool) -> Option<(Vec<PathEntry>, f64)> {
        let usable = |h| !barred(h) && self.shunt_back(h).is_some_and(|back| !barred(back))
            && !stop_nodes.contains(&self.path_nodes(h).1);
        let mut legs = vec![];
        let rem = usable(h0).then(|| self.shunt_legs(h0, e, &usable, &mut legs))??;
        Some((legs, rem))
    }

    /// `shunt_walk` from `h` on with `rem` m to go, after `legs`: the first way on that holds them all. Leaves `legs` as
    /// it was where none does.
    fn shunt_legs(&self, h: PathEntry, rem: f64, usable: &impl Fn(PathEntry) -> bool, legs: &mut Vec<PathEntry>) -> Option<f64> {
        if legs.len() == WALK_LEGS {
            return None;
        }
        legs.push(h);
        let len = self.entry_len(h);
        if len >= rem {
            return Some(rem);
        }
        for p in self.shunt_next(h, View::AsBuilt) {
            let new = !legs.iter().any(|&q| path_edge(q) == path_edge(p) && part_field(q) == part_field(p));
            if new && self.shunt_track(path_edge(h), path_edge(p)) && usable(p) {
                if let Some(last) = self.shunt_legs(p, rem - len, usable, legs) {
                    return Some(last);
                }
            }
        }
        legs.pop();
        None
    }

    /// Whether a run over `stops` along `path` reverses between `path[k - 1]` and `path[k]` in a shunt: `shunt_shape`, and
    /// `h` ends at none of its stops (a reversal there is that stop's own turn).
    pub fn shunt_at(&self, stops: &[u32], path: &[PathEntry], k: usize) -> bool {
        self.shunt_shape(path, k) && !stops.contains(&self.path_nodes(path[k - 1]).1)
    }

    /// A mirrored return can pass several switches that all lead to the same turning piece.
    fn shunt_starts<'a>(&'a self, path: &'a [PathEntry], k: usize) -> impl Iterator<Item = usize> + 'a {
        let turns = k >= 2 && k < path.len() && path_edge(path[k]) == path_edge(path[k - 1])
            && self.shunt_back(path[k - 1]) == Some(path[k]);
        std::iter::successors(turns.then_some(1), move |&m| {
            let prev = path[k - m - 1];
            let next = path[k - m];
            (m < WALK_LEGS && k >= m + 2 && k + m < path.len()
                && self.shunt_back(prev) == Some(path[k + m])
                && self.shunt_track(path_edge(prev), path_edge(next))
                && self.shunt_next(prev, View::AsBuilt).any(|p| p == next)).then_some(m + 1)
        }).filter(move |&m| self.shunts_from(path[k - m - 1]).any(|p| p == path[k - m]))
    }

    /// On a mirrored return, the first switch with room on the turning piece gives the shortest run.
    pub fn reversal(&self, e: f64, stops: &[u32], path: &[PathEntry], k: usize) -> Reversal {
        let mut starts = self.shunt_starts(path, k);
        let Some(first) = starts.next() else { return Reversal::Other };
        let last = path[k - 1];
        let to = self.path_nodes(last).1;
        if stops.contains(&to) {
            return Reversal::Other;
        }
        let mut best = None;
        let mut rem = e;
        let mut end = k - 1;
        'starts: for span in std::iter::once(first).chain(starts) {
            for &p in path[k - span..end].iter().rev() {
                // A return that stays on the same track can turn beyond the station without crossing it in the shunt.
                if best.is_some() && self.at_cut(p) && self.shunt_back(path[k - span - 1]) == path.get(k + span).copied() {
                    break 'starts;
                }
                if stops.contains(&self.path_nodes(p).1) {
                    break 'starts;
                }
                rem -= self.entry_len(p);
            }
            if rem <= 0.0 {
                break;
            }
            end = k - span;
            if rem <= self.entry_len(last) {
                best = Some(Reversal::Shunt { span, rem });
            }
        }
        best.unwrap_or_else(|| if self.turn_end(to) { Reversal::Other } else { Reversal::ShortShunt })
    }

    /// Each shunt of `path` (`reversal`): its `k`, span and `rem`.
    fn each_shunt<'a>(&'a self, e: f64, stops: &'a [u32], path: &'a [PathEntry]) -> impl Iterator<Item = (usize, usize, f64)> + 'a {
        (2..path.len()).filter_map(move |k| match self.reversal(e, stops, path, k) {
            Reversal::Shunt { span, rem } => Some((k, span, rem)),
            _ => None,
        })
    }

    /// Each shunt `(k, m, rem)` of `path` (reversing between `path[k - 1]` and `path[k]`, spanning `m` pieces: in-legs `k - m..k`, out-legs `k..k + m`).
    pub fn shunt_spans(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> Vec<(usize, usize, f64)> {
        self.each_shunt(e, stops, path).collect()
    }

    /// The router runs a shunt as one step, even where a longer stub turn uses the same switch.
    pub(super) fn shunt_move(&self, spans: &[(usize, usize, f64)], i: usize, p: PathEntry, q: PathEntry) -> bool {
        spans.iter().any(|&(k, m, _)| (k - m - 1..k + m - 1).contains(&i) || (i == k + m - 1 && self.shunt_out_ok(p, q)))
    }

    /// Whether `path[k - 1] -> path[k]` is a shunt's reversal.
    fn shunt_shape(&self, path: &[PathEntry], k: usize) -> bool {
        self.shunt_starts(path, k).next().is_some()
    }

    /// Whether a train runs from `path[k - 1]` into `path[k]`: a step (`steps_on`), a shunt's reversal (`shunt_shape`;
    /// whether it is one, and its reach long enough, is the line check's, `shunt_short`), or a shunt's
    /// entry, continuation, or trailing exit (`shunt_out_ok`).
    pub fn steps_on_at(&self, path: &[PathEntry], k: usize) -> bool {
        if self.steps_on(path[k - 1], path[k]) || self.shunt_shape(path, k) {
            return true;
        }
        // Forward: step into a shunt or along its wrong-way in-legs towards reversal `r > k`.
        if let Some(r) = (k + 1..path.len()).find(|&r| self.shunt_back(path[r - 1]) == Some(path[r])) {
            if self.shunt_starts(path, r).any(|m| k >= r - m) {
                return true;
            }
        }
        // Backward: step along a shunt's wrong-way out-legs or trailing exit from reversal `r < k`.
        if let Some(r) = (2..k).rev().find(|&r| self.shunt_back(path[r - 1]) == Some(path[r])) {
            if self.shunt_starts(path, r).any(|m| k < r + m || (k == r + m && self.shunt_out_ok(path[k - 1], path[k]))) {
                return true;
            }
        }
        false
    }

    /// The `k` of each shunt of a run over `stops` along `path` for a train reversing `e` m in (`reversal`).
    pub fn shunts(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> Vec<usize> {
        self.each_shunt(e, stops, path).map(|(k, ..)| k).collect()
    }

    /// The first `k` where a run over `stops` along `path` reverses in a shunt too short for `e`: no train turns there.
    pub fn shunt_short(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> Option<usize> {
        (2..path.len()).find(|&k| self.reversal(e, stops, path, k) == Reversal::ShortShunt)
    }

    /// Path entry `p`'s running time (`entry_time`), or, as a leg of a shunt `e` m in, that share of it.
    pub fn shunt_time(&self, p: PathEntry, e: f64) -> f64 {
        self.entry_time(p) * (e / self.entry_len(p).max(1e-9)).min(1.0)
    }

    /// How far a run over `stops` along `path` goes on each entry, m, and its running time there (`entry_time`), s; on
    /// each reversal leg of its shunts `e` m in, a share of the entry's.
    pub fn entry_runs(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> Vec<(f64, f64)> {
        let sh: Vec<(usize, f64)> = self.each_shunt(e, stops, path).map(|(k, _, rem)| (k, rem)).collect();
        path.iter()
            .enumerate()
            .map(|(i, &p)| match sh.iter().find(|&&(k, _)| k == i + 1 || k == i) {
                Some(&(_, rem)) => (rem, self.shunt_time(p, rem)),
                None => (self.entry_len(p), self.entry_time(p)),
            })
            .collect()
    }

    /// The stretch of its piece a train of a run over `stops` that shunts `e` m in runs on `path[i]`: the entry's window
    /// (`path_window`), a shunt's reversal legs cut to where the train turns.
    pub fn travelled(&self, e: f64, stops: &[u32], path: &[PathEntry], i: usize) -> Option<(f64, f64)> {
        let x = self.d_entry(path[i])?;
        let turn = |k: usize, into: bool| match self.reversal(e, stops, path, k) {
            Reversal::Shunt { rem, .. } => Some((Some(into), rem)),
            _ => None,
        };
        let (leg, cut) = turn(i, false).or_else(|| turn(i + 1, true)).unwrap_or((None, e));
        let (a, b, _) = shunt_window(self.d_window(x.edge()), path_dir(path[i]), leg, cut);
        Some((a, b))
    }

    /// `path` with the way in and the way back of each turn cut to the same window, as building the drawn crossover that
    /// one of them runs past and the other uses will cut them. Until then such a turn doesn't read as a shunt (`reversal`).
    pub(super) fn turns_cut(&self, path: &[PathEntry]) -> Vec<PathEntry> {
        let mut out: Vec<PathEntry> = Vec::with_capacity(path.len() + 2);
        for &p in path {
            // (both windows' sides: `at` the turn, and `off` it, where 0 is the part's own end)
            let at = path_dir(p) as usize;
            let off = 1 - at;
            let turn = out.last().copied().filter(|&h| {
                self.shunt_back(h).is_some_and(|b| with_field(b, part_field(p)) == p && path_part(b) == path_part(p) && path_span(b)[at] == path_span(p)[at])
            });
            let Some(h) = turn.filter(|&h| path_span(h) != path_span(p)) else {
                out.push(p);
                continue;
            };
            let cut = match (path_span(h)[off], path_span(p)[off]) {
                (0, n) | (n, 0) => n,
                (x, y) => if at == 0 { x.min(y) } else { x.max(y) },
            };
            let split = |q: PathEntry| {
                let (mut near, mut rest) = (path_span(q), path_span(q));
                let longer = near[off] != cut;
                (near[off], rest[at]) = (cut, cut);
                (with_span(q, near), longer.then(|| with_span(q, rest)))
            };
            out.pop();
            let ((h, before), (p, after)) = (split(h), split(p));
            out.extend(before.into_iter().chain([h, p]).chain(after));
        }
        out
    }

    /// `travelled` on each entry of the `path` of line `l`'s run `r`.
    pub fn line_windows(&self, l: u32, r: usize, path: &[PathEntry]) -> Vec<Option<(f64, f64)>> {
        let own = self.line_run_stops(l);
        let e = self.shunt_m(&own);
        (0..path.len()).map(|i| self.travelled(e, &own[r], path, i)).collect()
    }

    /// How far line `l`'s run `r` goes over `path`, m: of a piece it reverses on, only the stretch it covers.
    pub fn line_run_m(&self, l: u32, r: usize, path: &[PathEntry]) -> f64 {
        self.line_run_over(l, r, path, &self.edge_len)
    }

    /// `line_run_m` with the pieces as long as in `lens`: the stretch run of a piece that has another length now is scaled.
    pub(crate) fn line_run_over(&self, l: u32, r: usize, path: &[PathEntry], lens: &[f64]) -> f64 {
        path.iter().zip(self.line_windows(l, r, path)).map(|(&p, w)| {
            let e = path_edge(p) as usize;
            let (now, then) = (self.edge_len[e], lens.get(e).copied().unwrap_or(self.edge_len[e]));
            w.map_or(then, |(a, b)| if then == now { b - a } else { (b - a) * then / now })
        }).sum()
    }
}

/// Whether entry `i` of a path with shunts `sh` (`Network::shunts`, each the index of its way back) is a leg of one:
/// Some(true) running in from the switch, Some(false) back out to it.
pub fn shunt_leg(sh: impl IntoIterator<Item = usize>, i: usize) -> Option<bool> {
    sh.into_iter().find_map(|k| if k == i + 1 { Some(true) } else if k == i { Some(false) } else { None })
}

/// `w`, the window of an entry running `dir` (`Network::d_window`), cut to the `e` m of it next to the switch where it is
/// a shunt's leg `leg` (`shunt_leg`): the in leg starts at the switch, the way back ends there.
pub fn shunt_window(w: (f64, f64, bool), dir: u32, leg: Option<bool>, e: f64) -> (f64, f64, bool) {
    match leg {
        None => w,
        Some(into) if (dir == 0) == into => (w.0, w.0 + e, false),
        Some(_) => (w.1 - e, w.1, false),
    }
}
