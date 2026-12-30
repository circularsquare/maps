//! T-5415 (Option B, notes/T-5415.md section 2): a train reverses on one-way track by physically running a short
//! wrong-way stretch W of one track, between the reversal point R and the crossover node X next to it. No track's way
//! changes and no train jumps sideways between tracks (`DECISIONS.md`: no hidden two-way flips, no teleports).
//!
//! **The rule.** A crossover single branches off a continuing track at each end or crosses a host bundle.
//! X is also where a two-way single meets one-way track; W starts at its first wrong-way leg and follows a track,
//! including a one-way single, from X to the first station
//! (R where the track has a platform) or track end (R a bare or tail end). Where the corridor stops at a
//! junction or change of track count, each connected track can lead back to a platform within `THROAT_MAX_M` of X.
//! A single that joins the track on the way (a crossover or a branch) is passed straight ahead, and the walk past it
//! ends `THROAT_MAX_M` from X too. It ends at the single where a train could turn within `THROAT_MAX_M` in both directions
//! past the two: the steps of the one turn and of the other would join into a run against the track's way from one
//! crossover to the other with no turn in it.
//! A wrong-way leg
//! inside the terminal throat (`throat::THROAT_MAX_M`) runs at the track's own speed; past it, running against the
//! track's way is capped at `params::WRONG_WAY_V` (40 km/h, R73). The router prices the cruise-speed seconds that cap
//! adds (`StubW::slow_s`), matching the router's own cruise-speed model, and `service::build::build_run` caps the run's
//! limits over the same stored stretch (`StubTurns::slow`).
//!
//! - **Arrival flavour** (the crossover behind the platform): the track runs from X towards R only. A train arrives at
//!   R on it, turns, runs back down it wrong-way to X and takes the crossover onto the other track.
//! - **Far flavour** (the crossover past the platform, or a tail): the track runs from R towards X only. A train
//!   crosses at X onto it against its way, runs wrong-way to R, turns, and comes back on it its own way.
//!
//! W's legs are the track's own derived edges entered the wrong way, so no derived edge is added, `track_of` stays
//! strict and no node table leads onto W: the moves into, along and out of W live only in `StubTurns`, which the route
//! searches, the line check (`steps_on`) and the readers of a path (`entry_track`) consult.

use super::compile::{TrackId, WAY_AB, WAY_BA};
use super::net::{entry, entry_field, part_field, path_dir, path_edge, path_key, path_part, with_part, with_span, Network, PathEntry, Through, View};

/// Something unbuilt a stub walk went past: a single track joining it (a crossover or a branch), or a station by its node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::track) enum Passed {
    Single(u32),
    Station(u32),
}

/// What a stub move goes past on every walk offering it: a station counts before a crossover.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::track) enum StubPast {
    Nothing,
    Crossover,
    Station,
}

impl StubPast {
    /// Whether it stands in the move's way in `view`.
    pub fn in_way(self, view: View) -> bool {
        view.planned_stations && self.counts(view)
    }

    /// `in_way` where unbuilt stations count as there, whether they do in `view` or not.
    pub fn counts(self, view: View) -> bool {
        match self {
            StubPast::Nothing => false,
            StubPast::Crossover => view.crossovers_in_way,
            StubPast::Station => true,
        }
    }
}

/// One single's contributions, or the sorted, deduplicated network table.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StubTurns {
    /// Each move a stub turn makes that no node table holds (into W, along it, the turn at R, out of it), sorted.
    moves: Vec<(PathEntry, PathEntry)>,
    /// Subset of `moves` offered only by a walk that passed an unbuilt station or unbuilt crossover on built track,
    /// never one a node table holds too: once per thing passed, a station by its node (`Passed`), sorted.
    past: Vec<((PathEntry, PathEntry), Passed)>,
    /// Facing first-leg wrong-way entries `(inn, p0)` from a crossover/Y single onto a one-way 2+ track piece.
    shunt_in: Vec<(PathEntry, PathEntry)>,
    /// Trailing first-leg wrong-way exits `(flip(p0), out)` from a one-way 2+ track piece onto a crossover/Y single.
    shunt_out: Vec<(PathEntry, PathEntry)>,
    /// Each wrong-way entry W runs on (or a shunt reverses on) and its track, sorted.
    legs: Vec<(PathEntry, TrackId)>,
    /// Each wrong-way stub leg's piece-chainage window `[a, b]` farther than `THROAT_MAX_M` from R, where the train is
    /// capped to `WRONG_WAY_V` (R73), sorted by entry. Shunt legs get none.
    slow: Vec<(PathEntry, [f64; 2])>,
    /// Each stub turn's move onto or off W's first wrong-way leg (out of W, or into it for the far flavour) and its W,
    /// sorted. Keyed there, not at R: walks from two seeds can share R's turn and differ in length.
    wrong: Vec<((PathEntry, PathEntry), StubW)>,
    /// Each far-flavour stub turn's wrong-way arrival at a node: `(node R, arrival side, track)`, sorted.
    arrivals: Vec<(u32, u8, TrackId)>,
}

impl StubTurns {
    fn passed(&self, m: (PathEntry, PathEntry)) -> impl Iterator<Item = Passed> + '_ {
        self.past[self.past.partition_point(|x| x.0 < m)..].iter().take_while(move |x| x.0 == m).map(|x| x.1)
    }
}

/// The places the other way from X where a walk could turn, each within `THROAT_MAX_M` of it.
struct Behind {
    /// Metres to the nearest: infinite where there is none.
    near: f64,
    /// `near` for the places that trains running now can turn at.
    built: f64,
    /// The unbuilt stations among them.
    planned: Vec<(u32, f64)>,
}

/// A stub walk about to run entry `p`, `m` metres from X.
struct StubLeg {
    p: PathEntry,
    m: f64,
    out: Vec<PathEntry>,
    /// It may go no further than the throat: it took a fork, passed a built single or a built track's end.
    forked: bool,
    /// Where it last passed a place to turn, m from X.
    turned: Option<f64>,
    /// `turned` for the places that trains running now can turn at.
    turned_built: Option<f64>,
    /// What unbuilt it passed that stands in its way.
    passed: Vec<Passed>,
    /// Planned singles it passed that stand in the way only of a turn past the throat.
    planned: Vec<Passed>,
}

/// A stub turn's W: the extra seconds its wrong-way legs past `THROAT_MAX_M` cost at `WRONG_WAY_V`, and R's node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StubW {
    pub slow_s: f64,
    pub r: u32,
}

/// Extra seconds to run `m` metres at `min(v, WRONG_WAY_V)` instead of `v` (R73).
pub(crate) fn wrong_way_extra_s(m: f64, v: f64) -> f64 {
    let cap = super::params::WRONG_WAY_V;
    if m <= 0.0 || v <= cap { 0.0 } else { m / cap - m / v }
}

/// For a walk's stretches `(metres, wrong_way)` in order toward its turn point R, the metres of each wrong-way stretch
/// that lie farther than `THROAT_MAX_M` from R (at its X end).
pub(crate) fn slow_metres(stretches: &[(f64, bool)]) -> Vec<f64> {
    let mut rem: f64 = stretches.iter().map(|x| x.0).sum();
    stretches
        .iter()
        .map(|&(m, wrong)| {
            let slow = if wrong { (rem - super::throat::THROAT_MAX_M).clamp(0.0, m.max(0.0)) } else { 0.0 };
            rem -= m;
            slow
        })
        .collect()
}

/// The entry `p` runs the other way: the same piece, track and part.
pub(in crate::track) fn flip(p: PathEntry) -> PathEntry {
    entry_field(path_edge(p), path_key(p), part_field(p), 1 - path_dir(p))
}

impl Network {
    /// Whether a train can turn back over link `s`, one the player drew between two tracks included.
    pub(super) fn stub_crossover(&self, s: u32, single: usize) -> bool {
        // Narrowing a host can keep its crossover but remove a straight continuation at one end.
        (0..2).all(|w| {
            let links = self.linked_ends(s << 1 | w, single);
            let &[(c, slot)] = links.as_slice() else { return false };
            self.linked_ends(c, slot).iter().any(|&(end, _)| end >> 1 != s)
        }) || self.crossover(s).is_some()
    }

    /// A stored branch or taper cannot chain two wrong-way walks unless it can start a stub turn itself.
    pub(super) fn stub_links(&self, s: u32, w: u32, single: usize, xo: bool) -> Vec<(u32, usize)> {
        let mut ends = self.linked_ends(s << 1 | w, single);
        if xo {
            ends.truncate(1);
        } else {
            // A stored pair survives a reversal even when trains can no longer run through it.
            let way = self.slot_way(s, single);
            if way != (WAY_AB | WAY_BA) {
                let away = (way == WAY_AB) == (w == 0);
                ends.retain(|&(c, slot)| super::ways::fits_single(away, (c & 1) as usize, self.slot_way(c >> 1, slot)));
            }
            if ends.len() < 2 {
                ends.clear();
            } else {
                let piece = ends[0].0 >> 1;
                let fork = ends.iter().any(|&(c, _)| c >> 1 != piece);
                if !fork && !super::loops::passing_loop_end(self, piece) {
                    ends.clear();
                }
            }
        }
        ends
    }

    fn stub_part(&self, s: u32) -> Option<StubTurns> {
        let mut slots = self.line_slots(s, false);
        if slots.len() != 1 {
            return None;
        }
        let single = slots.next()?;
        let mut st = StubTurns::default();
        let mut unmarked = Vec::new();
        let xo = self.stub_crossover(s, single);
        let two_way = self.slot_way(s, single) == (WAY_AB | WAY_BA);
        for w in 0..2 {
            let links = self.stub_links(s, w, single, xo);
            if !links.is_empty() {
                for (c, slot) in links {
                    self.stub_at(s, w, single, c, slot, &mut st, &mut unmarked);
                }
            } else if !xo && two_way && self.platform_len(self.end_node(s, w)) == 0 {
                for (c, slot) in self.linked_ends(s << 1 | w, single) {
                    if matches!(self.slot_way(c >> 1, slot), WAY_AB | WAY_BA) {
                        self.stub_walks_at(s, w, single, c, slot, &mut st, &mut unmarked);
                    }
                }
            }
        }
        if !st.past.is_empty() {
            unmarked.sort_unstable();
            unmarked.dedup();
            st.past.sort_unstable();
            st.past.dedup();
            // A walk's two-way legs are ordinary track, which trains run with or without the turn.
            st.past.retain(|(m, _)| unmarked.binary_search(m).is_err() && !self.move_ok(m.0, m.1) && !self.turn_ok(m.0, m.1));
        }
        (st != StubTurns::default()).then_some(st)
    }

    pub(super) fn update_stub_turns(&mut self, saved: StubTurns, reached: &[u32], edges: &[u32]) {
        let mut changed = false;
        for &e in edges {
            if !self.edge_ok(e) {
                changed |= self.stub_parts.remove(&e).is_some();
            }
        }
        for &s in reached {
            #[cfg(test)]
            if self.line_slots(s, false).len() == 1 {
                super::scans::count("stub_part", 1);
            }
            let next = self.stub_part(s);
            if self.stub_parts.get(&s) != next.as_ref() {
                changed = true;
                if let Some(part) = next {
                    self.stub_parts.insert(s, part);
                } else {
                    self.stub_parts.remove(&s);
                }
            }
        }
        // Single id order preserves the old input order for ties in the unstable sorts.
        self.stubs = if changed { Self::merge_stub_parts(self.stub_parts.values()) } else { saved };
    }

    #[cfg(test)]
    pub(super) fn compile_stub_turns(&self) -> StubTurns {
        let parts: Vec<_> = (0..self.edge_count() as u32).filter_map(|s| self.stub_part(s)).collect();
        Self::merge_stub_parts(&parts)
    }

    fn merge_stub_parts<'a>(parts: impl IntoIterator<Item = &'a StubTurns>) -> StubTurns {
        let mut st = StubTurns::default();
        let mut unmarked = Vec::new();
        for part in parts {
            st.moves.extend_from_slice(&part.moves);
            st.past.extend_from_slice(&part.past);
            if !part.past.is_empty() {
                unmarked.extend(part.moves.iter().copied().filter(|&m| part.passed(m).next().is_none()));
            } else {
                unmarked.extend_from_slice(&part.moves);
            }
            st.shunt_in.extend_from_slice(&part.shunt_in);
            st.shunt_out.extend_from_slice(&part.shunt_out);
            st.legs.extend_from_slice(&part.legs);
            st.slow.extend_from_slice(&part.slow);
            st.wrong.extend_from_slice(&part.wrong);
            st.arrivals.extend_from_slice(&part.arrivals);
        }
        st.moves.sort_unstable();
        st.moves.dedup();
        if !st.past.is_empty() {
            unmarked.sort_unstable();
            unmarked.dedup();
            st.past.sort_unstable();
            st.past.dedup();
            st.past.retain(|(m, _)| unmarked.binary_search(m).is_err());
        }
        st.shunt_in.sort_unstable();
        st.shunt_in.dedup();
        st.shunt_out.sort_unstable();
        st.shunt_out.dedup();
        st.legs.sort_unstable();
        st.legs.dedup_by_key(|x| x.0);
        // Walks sharing a wrong-way leg keep the longest slow stretch, as `wrong` does for slow_s.
        st.slow.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| (b.1[1] - b.1[0]).total_cmp(&(a.1[1] - a.1[0]))));
        st.slow.dedup_by_key(|x| x.0);
        // Forks share the move at X. Price it for the longer stretch under the wrong-way cap.
        st.wrong.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.slow_s.total_cmp(&a.1.slow_s)));
        st.wrong.dedup_by_key(|x| x.0);
        st.arrivals.sort_unstable();
        st.arrivals.dedup();
        st
    }

    /// Whether a stub walk can take track `slot` of piece `e`, `count` its tracks in use: a lone one only where it is one-way.
    fn stub_track(&self, e: u32, slot: usize, count: usize) -> bool {
        count >= 2 || (count == 1 && matches!(self.slot_way(e, slot), WAY_AB | WAY_BA))
    }

    fn stub_entry(&self, s: u32, w: u32, single: usize, c: u32, slot: usize) -> Option<(PathEntry, PathEntry, PathEntry, usize)> {
        let e = c >> 1;
        let count = self.line_slots(e, false).len();
        if !self.stub_track(e, slot, count) {
            return None;
        }
        let rec_key = self.edge_recs[e as usize].recs()[slot].key;
        let p0 = self.leaving_port(self.end_node(s, w), c, rec_key);
        self.key_track(p0)?;
        let key = self.edge_recs[s as usize].recs()[single].key;
        let part = self.enter_part(s, w);
        let (out, inn) = (with_part(entry(s, key, w), part), with_part(entry(s, key, 1 - w), part));
        Some((p0, inn, out, count))
    }

    /// The stub turns through single `s`'s end `w` (X), onto track end `c`'s track `slot` linked to it there.
    fn stub_at(&self, s: u32, w: u32, single: usize, c: u32, slot: usize, st: &mut StubTurns, unmarked: &mut Vec<(PathEntry, PathEntry)>) {
        let Some((p0, inn, out, count)) = self.stub_entry(s, w, single, c, slot) else { return };
        let runs = |p: PathEntry| self.track_of(p).is_some();
        // T-5348: first-leg wrong-way move for a shunt past this switch, even when `stub_walk` stops at a branch or
        // another crossover. Facing (`shunt_in`) and trailing (`shunt_out`) stay apart so a shunt's way back never
        // exits onto a facing wrong-way leg (e.g. at a Y junction).
        // Every wrong-way leg must resolve through entry_track even where stub_walk stops at a junction.
        let mut push_shunt_legs = |start: PathEntry, flip_leg: bool| {
            let wrong = |p| if flip_leg { flip(p) } else { p };
            let mut cur = start;
            let mut seen = vec![];
            for _ in 0..super::shunt::WALK_LEGS {
                let Some(t) = self.key_track(cur) else { break };
                st.legs.push((wrong(cur), t));
                seen.push((path_edge(cur), path_part(cur)));
                let Some(next) = self.shunt_next(cur, View::AsBuilt).find(|&p| {
                    let o = path_edge(p);
                    self.edge_tracks[o as usize] >= 2 && !seen.contains(&(o, path_part(p))) && self.shunt_track(path_edge(cur), o)
                        && !runs(wrong(p)) && runs(flip(wrong(p)))
                }) else { break };
                cur = next;
            }
        };
        if count >= 2 {
            if runs(p0) && !runs(flip(p0)) && runs(out) {
                st.shunt_out.push((flip(p0), out));
                push_shunt_legs(p0, true);
            } else if runs(flip(p0)) && !runs(p0) && runs(inn) {
                st.shunt_in.push((inn, p0));
                push_shunt_legs(p0, false);
            }
        }
        for (walk, passed) in self.stub_walk(p0) {
            self.stub_for_walk(&walk, &passed, inn, out, st, unmarked);
        }
    }

    fn stub_walks_at(&self, s: u32, w: u32, single: usize, c: u32, slot: usize, st: &mut StubTurns, unmarked: &mut Vec<(PathEntry, PathEntry)>) {
        let Some((p0, inn, out, _)) = self.stub_entry(s, w, single, c, slot) else { return };
        for (walk, passed) in self.stub_walk(p0) {
            self.stub_for_walk(&walk, &passed, inn, out, st, unmarked);
        }
    }

    fn stub_for_walk(
        &self, walk: &[PathEntry], passed: &[Passed], inn: PathEntry, out: PathEntry,
        st: &mut StubTurns, unmarked: &mut Vec<(PathEntry, PathEntry)>,
    ) {
        let runs = |p: PathEntry| self.track_of(p).is_some();
        let Some(first) = walk.iter().position(|&p| !runs(p) || !runs(flip(p))) else { return };
        let (inn, out) = if first > 0 { (walk[first - 1], flip(walk[first - 1])) } else { (inn, out) };
        let walk = &walk[first..];
        let Some(tracks) = walk.iter().map(|&p| self.key_track(p)).collect::<Option<Vec<_>>>() else { return };
        let last = *walk.last().expect("a walk holds its first leg");
        let last_t = *tracks.last().expect("a walk holds its first leg");
        // (W may be two-way in part: only its one-way pieces are wrong-way legs)
        let legs: Vec<(PathEntry, TrackId)> = walk.iter().copied().zip(&tracks).filter(|&(p, _)| !runs(p) || !runs(flip(p))).map(|(p, &t)| (p, t)).collect();
        if legs.is_empty() {
            return;
        }
        let arrival = walk.iter().all(|&p| runs(p)) && runs(out);
        let far = !arrival && walk.iter().all(|&p| runs(flip(p))) && runs(inn);
        if !arrival && !far {
            return;
        }
        let spans: Vec<(f64, f64, bool)> = walk
            .iter()
            .copied()
            .zip(&tracks)
            .map(|(p, &t)| {
                let (a, b) = self.d_of(t, part_field(p)).map_or_else(
                    || (0.0, self.edge_len[path_edge(p) as usize]),
                    |d| { let (a, b, _) = self.d_window(d); (a, b) },
                );
                (a, b, !runs(p) || !runs(flip(p)))
            })
            .collect();
        let stretches: Vec<(f64, bool)> = spans.iter().map(|&(a, b, w)| (b - a, w)).collect();
        let mut slow_s = 0.0;
        for ((&p, &(a, b, _)), sm) in walk.iter().zip(&spans).zip(slow_metres(&stretches)) {
            if sm > 1e-9 {
                let win = if path_dir(p) == 0 { [a, a + sm] } else { [b - sm, b] };
                st.slow.push((if arrival { flip(p) } else { p }, win));
                let e = path_edge(p);
                slow_s += self
                    .edge_limits(e, self.v_cap(e))
                    .iter()
                    .map(|l| wrong_way_extra_s((l.s1.min(win[1]) - l.s0.max(win[0])).max(0.0), l.v))
                    .sum::<f64>();
            }
        }
        let wrong = StubW { slow_s, r: self.path_nodes(last).1 };
        let start = st.moves.len();
        let whole = with_span(last, [0, 0]);
        if arrival {
            for p in self.windows_into(whole) {
                st.moves.push((p, flip(last)));
            }
            st.moves.extend(walk.windows(2).map(|x| (flip(x[1]), flip(x[0]))));
            st.moves.push((flip(walk[0]), out));
            st.wrong.push(((flip(walk[0]), out), wrong));
            st.legs.extend(legs.iter().map(|&(p, t)| (flip(p), t)));
        } else {
            st.moves.push((inn, walk[0]));
            st.wrong.push(((inn, walk[0]), wrong));
            st.moves.extend(walk.windows(2).map(|x| (x[0], x[1])));
            for q in self.windows_ahead(flip(whole)) {
                st.moves.push((last, q));
            }
            st.legs.extend(legs);
            if let Some(side) = self.arrive_side(last) {
                st.arrivals.push((wrong.r, side, last_t));
            }
        }
        if passed.is_empty() {
            unmarked.extend_from_slice(&st.moves[start..]);
        }
        for &u in passed {
            st.past.extend(st.moves[start..].iter().map(|&m| (m, u)));
        }
    }

    /// The slot of the track entry `p` runs on, where a stub walk can take it.
    fn stub_slot(&self, p: PathEntry) -> Option<usize> {
        let e = path_edge(p);
        let slot = self.edge_recs[e as usize].slot_of(path_key(p))? as usize;
        self.stub_track(e, slot, self.line_slots(e, false).len()).then_some(slot)
    }

    /// Whether a stub walk can turn at the end of entry `p`, and whether it goes on from there.
    fn stub_end(&self, p: PathEntry) -> (bool, bool) {
        let n = self.path_nodes(p).1;
        // (an anchor's cut is always a station's; an unbuilt station still offers its own turn for planned lines
        // while letting the walk continue past it so running lines keep their turn until Construct)
        if self.platform_len(n) > 0 {
            let stops = self.arrive_side(p).zip(self.key_track(p)).is_some_and(|(side, t)| self.stop_point(n, side, t).is_some());
            if self.station_built(n) || !self.entry_built(p) {
                return (stops, false);
            }
            if !self.at_cut(p) && self.turn_end(n) {
                return (true, false);
            }
            return (stops, true);
        }
        let end = self.turn_end(n);
        (end, !end || self.port_count(n) != 1)
    }

    /// Where a stub walk goes on from the end of entry `p` on its track `slot`, never onto a single track that links to it:
    /// each next entry with the singles it goes straight past there, and whether the track forks.
    fn stub_on(&self, p: PathEntry, slot: usize) -> (Vec<(PathEntry, Vec<u32>)>, bool) {
        let (e, end, key) = (path_edge(p), path_dir(p), path_key(p));
        if self.at_cut(p) {
            let next_part = if end == 0 { path_part(p) + 1 } else { path_part(p) - 1 };
            return (vec![(with_part(entry(e, key, end), next_part), vec![])], false);
        }
        let n = self.path_nodes(p).1;
        // (a node planned inside the piece: the walk back past a planned crossover starts there)
        if self.blueprint_host(n).is_some_and(|h| h.0 == e) {
            return (vec![(self.leaving_port(n, e << 1 | end, key), vec![])], false);
        }
        let ports = &self.ports_at(n);
        let w = 1 - end;
        let count = self.line_slots(e, false).len();
        let Some(mine) = ports.find(e, w) else { return (vec![], false) };
        let mut across = ports.ends().iter().enumerate().filter_map(|(j, &c)| {
            let o = c >> 1;
            (ports.side[j] != ports.side[mine] && self.line_slots(o, false).len() == count)
                .then_some((o, (c & 1) as usize))
        });
        // A straight continuation can bypass the platform on a diverging leg.
        let first = across.next();
        let next = if across.next().is_some() {
            None
        } else {
            self.track_step(e, w as usize, slot, Through::PastTurnout).or_else(|| {
                let (o, which) = first?;
                let dir_of = |q: u32, end: usize| {
                    let s = self.port_s(n, q << 1 | end as u32);
                    let (_, _, h) = super::geom::pos_at(self.edge_pieces(q), s);
                    let h = if end == 0 { h } else { h + std::f64::consts::PI };
                    (h.cos(), h.sin())
                };
                let (mx, my) = dir_of(e, w as usize);
                let (qx, qy) = dir_of(o, which);
                if qx * mx + qy * my < -0.95 {
                    self.joint_slot(e, w as usize, o, which, slot).map(|s| (o, which, s))
                } else {
                    None
                }
            })
        };
        let fork = next.is_none();
        let targets = next.map_or_else(|| self.tracks_into(e, w as usize, slot), |t| vec![t]);
        let on = targets.into_iter().filter_map(|(o, which, s)| {
            let c = o << 1 | which as u32;
            let singles: Vec<u32> = super::pair_walk::single_links(self, n, [(e << 1 | w, slot), (c, s)]).collect();
            (!singles.contains(&o)).then(|| (self.leaving_port(n, c, self.edge_recs[o as usize].recs()[s].key), singles))
        });
        (on.collect(), fork)
    }

    /// Whether the end of entry `p`, a place to turn (`stub_end`), is one for trains running now.
    fn turns_now(&self, p: PathEntry) -> bool {
        let n = self.path_nodes(p).1;
        self.entry_built(p) && (self.platform_len(n) == 0 || self.station_built(n) || !self.at_cut(p) && self.turn_end(n))
    }

    /// The places to turn the other way from X, where a stub walk starts with entry `start`.
    fn turn_behind(&self, start: PathEntry) -> Behind {
        let mut found = Behind { near: f64::INFINITY, built: f64::INFINITY, planned: vec![] };
        // (each entry with whether trains running now can get to it)
        let mut seen: Vec<(PathEntry, f64, bool)> = vec![];
        let mut pending = vec![(flip(start), 0.0, self.entry_built(start))];
        while let Some((p, m, built)) = pending.pop() {
            let Some(slot) = self.stub_slot(p) else { continue };
            if p != flip(start) {
                let (turns, on) = self.stub_end(p);
                if turns {
                    found.near = found.near.min(m);
                    let n = self.path_nodes(p).1;
                    if built && self.turns_now(p) {
                        found.built = found.built.min(m);
                    } else if self.platform_len(n) > 0 {
                        found.planned.push((n, m));
                    }
                }
                if !on {
                    continue;
                }
            }
            for (q, _) in self.stub_on(p, slot).0 {
                let (m, built) = (m + self.entry_len(q), built && self.entry_built(q));
                if m <= super::throat::THROAT_MAX_M && !seen.iter().any(|&(x, at, b)| x == q && at <= m && b >= built) {
                    seen.push((q, m, built));
                    pending.push((q, m, built));
                }
            }
        }
        found
    }

    /// The walks from `start`, its first entry past X, to each place a train could turn, with what unbuilt each passed that
    /// stands in its way now or once built.
    fn stub_walk(&self, start: PathEntry) -> Vec<(Vec<PathEntry>, Vec<Passed>)> {
        const THROAT: f64 = super::throat::THROAT_MAX_M;
        let mut walks = vec![];
        let behind = std::cell::OnceCell::new();
        // Whether a walk from a single `at` m along this one, back past X, could turn in the throat too, `turned` the last
        // turning place passed. Their steps would then join into a run between the two crossovers against the track's
        // way with no turn, so neither walk passes the other's.
        let behind = || behind.get_or_init(|| self.turn_behind(start));
        let meets = |at: f64, turned: Option<f64>| turned.map_or_else(|| at + behind().near, |t| at - t) <= THROAT;
        let mut pending = vec![StubLeg { p: start, m: 0.0, out: vec![], forked: false, turned: None, turned_built: None, passed: vec![], planned: vec![] }];
        while let Some(StubLeg { p, m, mut out, mut forked, mut turned, mut turned_built, mut passed, mut planned }) = pending.pop() {
            let e = path_edge(p);
            let Some(slot) = self.stub_slot(p) else { continue };
            if out.iter().any(|&q| path_edge(q) == e && part_field(q) == part_field(p)) {
                continue;
            }
            // T-8074: single track drawn on this piece doesn't cut it until it is built (T-7422), so what the walk passes
            // inside `p` is marked here; it goes on, for lines running already
            for q in self.windows_ahead(p).skip(1) {
                let to = if meets(m + self.entry_len(q), turned) { &mut passed } else { &mut planned };
                to.extend(super::pair_walk::single_links(self, self.path_nodes(q).1, [0, 1].map(|w| (e << 1 | w, slot))).map(Passed::Single));
            }
            // Forks share one price at X. Only a complete turn inside the throat has zero slow seconds.
            let m = m + self.entry_len(p);
            if forked && m > THROAT {
                continue;
            }
            out.push(p);
            let (turns, on) = self.stub_end(p);
            if turns {
                // (a planned single takes no turn inside the throat away, once built either)
                let far = planned.iter().filter(|_| m > THROAT);
                walks.push((out.clone(), passed.iter().chain(far).copied().collect()));
                turned = Some(m);
                if self.turns_now(p) {
                    turned_built = turned;
                }
            }
            if !on {
                continue;
            }
            let n = self.path_nodes(p).1;
            if self.platform_len(n) > 0 {
                passed.push(Passed::Station(n));
            } else if turns {
                // (blueprint goes on past the end of built track, for planned lines. From built track only inside the
                // throat, as at a fork, so running trains that turn here are not slowed by the longer walk.)
                forked |= self.entry_built(p);
            }
            let (next, fork) = self.stub_on(p, slot);
            if fork && m > THROAT {
                continue;
            }
            for (q, singles) in next {
                let blocks = !singles.is_empty() && meets(m, turned);
                let (waits, built): (Vec<u32>, Vec<u32>) = singles.into_iter().partition(|&x| self.edge_built[e as usize] && !self.edge_built[x as usize]);
                let mut in_way: Vec<Passed> = vec![];
                if blocks && !built.is_empty() {
                    // (an unbuilt station in the throat takes no running train's turn: the walk only goes past it)
                    let now = turned_built.map_or_else(|| m + behind().built, |t| m - t) <= THROAT;
                    if now || !self.edge_built[e as usize] {
                        continue;
                    }
                    if turned_built.is_none() {
                        in_way.extend(behind().planned.iter().filter(|x| m + x.1 <= THROAT).map(|x| Passed::Station(x.0)));
                    }
                }
                let mut leg = StubLeg { p: q, m, out: out.clone(), forked: forked || fork || !built.is_empty(), turned, turned_built, passed: passed.clone(), planned: planned.clone() };
                leg.passed.extend(in_way);
                if blocks { &mut leg.passed } else { &mut leg.planned }.extend(waits.into_iter().map(Passed::Single));
                pending.push(leg);
            }
        }
        walks
    }

    /// Two Ys can offer opposite halves of a stub turn on the same track. Between reversals a
    /// wrong-way leg must actually reach the single, even if part of the walk runs both ways.
    pub(crate) fn stubs_use_single(&self, reversed: impl Iterator<Item = PathEntry> + Clone) -> bool {
        // Only a leg against its track's way can need the single.
        if self.stubs.legs.is_empty() || reversed.clone().all(|p| self.track_of(p).is_some()) {
            return true;
        }
        enum Walk { Normal, NeedsSingle, HasSingle }
        let mut walk = Walk::Normal;
        let mut next = None;
        for p in reversed {
            let e = path_edge(p);
            let mut slots = self.line_slots(e, false);
            let runs = self.track_of(p).is_some();
            let single = runs && slots.len() == 1 && slots.any(|s| self.edge_recs[e as usize].recs()[s].key == path_key(p));
            if let Some((q, next_single)) = next {
                if self.stub_w(p, q).is_some() {
                    if !runs && matches!(walk, Walk::NeedsSingle) {
                        return false;
                    }
                    walk = if runs { Walk::Normal } else { Walk::HasSingle };
                } else if single {
                    if matches!(walk, Walk::NeedsSingle) && !self.stub_shunt_in_ok(p, q) {
                        return false;
                    }
                    walk = Walk::Normal;
                } else if next_single {
                    walk = if self.stub_shunt_out_ok(p, q) { Walk::HasSingle } else { Walk::Normal };
                } else if !matches!(walk, Walk::Normal) && self.turns_back(p, q) {
                    if matches!(walk, Walk::NeedsSingle) {
                        return false;
                    }
                    walk = Walk::Normal;
                }
            }
            if matches!(walk, Walk::Normal) && !runs {
                walk = Walk::NeedsSingle;
            }
            next = Some((p, single));
        }
        !matches!(walk, Walk::NeedsSingle)
    }

    /// The track path entry `p` runs on: its own (`track_of`), or where it is a stub turn's wrong-way leg, that leg's.
    /// What reads a path reads its tracks by this; only the node tables are built by the strict `track_of`.
    pub fn entry_track(&self, p: PathEntry) -> Option<TrackId> {
        self.track_of(p).or_else(|| self.stubs.legs.binary_search_by_key(&p, |x| x.0).ok().map(|i| self.stubs.legs[i].1))
    }

    /// Whether a stub turn runs from entry `p` into `q` (into W, along it, turning at R, or out of it).
    pub fn stub_move_ok(&self, p: PathEntry, q: PathEntry) -> bool {
        self.stubs.moves.binary_search(&(p, q)).is_ok()
    }

    /// Whether stub move `(p, q)` is offered only by a walk that passed an unbuilt station or unbuilt crossover on built
    /// track: never one `move_ok` or `turn_ok` holds too.
    pub fn stub_move_past(&self, p: PathEntry, q: PathEntry) -> bool {
        self.stub_move_passed(p, q).next().is_some()
    }

    /// What the walks offering past stub move `(p, q)` passed.
    pub(in crate::track) fn stub_move_passed(&self, p: PathEntry, q: PathEntry) -> impl Iterator<Item = Passed> + '_ {
        self.stubs.passed((p, q))
    }

    /// Whether `(p, q)` is a facing first-leg wrong-way entry into a shunt.
    pub fn stub_shunt_in_ok(&self, p: PathEntry, q: PathEntry) -> bool {
        self.stubs.shunt_in.binary_search(&(p, q)).is_ok()
    }

    /// Facing first-leg wrong-way entries reachable from `p` for entering a shunt (`shunts_from`).
    pub fn stub_shunt_in(&self, p: PathEntry) -> impl Iterator<Item = PathEntry> + '_ {
        let m = &self.stubs.shunt_in;
        m[m.partition_point(|x| x.0 < p)..].iter().take_while(move |x| x.0 == p).map(|x| x.1)
    }

    /// Whether `(p, q)` is a trailing first-leg wrong-way exit out of a shunt's way back.
    pub fn stub_shunt_out_ok(&self, p: PathEntry, q: PathEntry) -> bool {
        self.stubs.shunt_out.binary_search(&(p, q)).is_ok()
    }

    /// Trailing first-leg wrong-way exits reachable from `p` (a shunt's wrong-way way back).
    pub fn stub_shunt_out(&self, p: PathEntry) -> impl Iterator<Item = PathEntry> + '_ {
        let m = &self.stubs.shunt_out;
        m[m.partition_point(|x| x.0 < p)..].iter().take_while(move |x| x.0 == p).map(|x| x.1)
    }

    /// `StubW::slow_s` of each of a run's moves that has one, with the entry the move leads to, skipping the first-leg
    /// moves into and out of each shunt (`shunt::Network::shunt_spans`).
    pub fn wrong_cost<'a>(&'a self, e: f64, stops: &[u32], path: &'a [PathEntry]) -> impl Iterator<Item = (usize, f64)> + 'a {
        let sh = self.shunt_spans(e, stops, path);
        (0..path.len().saturating_sub(1))
            .filter(move |&i| {
                let (p, q) = (path[i], path[i + 1]);
                !sh.iter().any(|&(k, m)| (i + m + 1 == k && self.stub_shunt_in_ok(p, q)) || (i == k + m - 1 && self.stub_shunt_out_ok(p, q)))
            })
            .filter_map(|i| Some((i + 1, self.stub_w(path[i], path[i + 1])?.slow_s)))
    }

    /// The entries a stub turn runs on into from entry `p`.
    pub fn stub_from(&self, p: PathEntry) -> impl Iterator<Item = PathEntry> + '_ {
        let m = &self.stubs.moves;
        m[m.partition_point(|x| x.0 < p)..].iter().take_while(move |x| x.0 == p).map(|x| x.1)
    }

    pub(in crate::track) fn stub_past(&self, p: PathEntry, q: PathEntry) -> StubPast {
        let mut past = StubPast::Nothing;
        for u in self.stub_move_passed(p, q) {
            if matches!(u, Passed::Station(_)) {
                return StubPast::Station;
            }
            past = StubPast::Crossover;
        }
        past
    }

    /// `stub_from` for a search: each entry with its derived edge, what the move costs on top of running it (the turn
    /// at R `turn_s`, none where the train may not turn there; between W and its crossover W's `slow_s`), and what
    /// unbuilt it goes past.
    pub(in crate::track) fn stub_steps(&self, p: PathEntry, turn_s: Option<f64>) -> impl Iterator<Item = (PathEntry, u32, f64, StubPast)> + '_ {
        self.stub_from(p).filter_map(move |q| {
            let c = if self.turns_back(p, q) { turn_s? } else { self.stub_w(p, q).map_or(0.0, |w| w.slow_s) };
            Some((q, self.entry_d(q)?, c, self.stub_past(p, q)))
        })
    }

    /// The W of the stub turn whose move onto or off W's first wrong-way leg runs from `p` into `q`.
    pub fn stub_w(&self, p: PathEntry, q: PathEntry) -> Option<StubW> {
        let w = &self.stubs.wrong;
        w.binary_search_by_key(&(p, q), |x| x.0).ok().map(|i| w[i].1)
    }

    /// The piece-chainage window `[a, b]` where wrong-way entry `p` is capped to `WRONG_WAY_V` (R73).
    pub fn wrong_slow(&self, p: PathEntry) -> Option<[f64; 2]> {
        self.stubs.slow.binary_search_by_key(&p, |x| x.0).ok().map(|i| self.stubs.slow[i].1)
    }

    /// The entries a stub turn turns back from into entry `q` (at R): how a run leaving on `q` arrived to turn.
    pub fn stub_turns_into(&self, q: PathEntry) -> impl Iterator<Item = PathEntry> + '_ {
        self.stubs.moves.iter().filter(move |x| x.1 == q && self.turns_back(x.0, x.1)).map(|x| x.0)
    }

    /// Whether derived edge `d` carries a stub turn's leg: trains may hold it both ways (`throat::section_directed`).
    pub fn stub_leg_d(&self, d: u32) -> bool {
        self.stubs.legs.iter().any(|&(p, t)| self.d_of(t, part_field(p)) == Some(d))
    }

    /// Every stub turn's moves (tests).
    pub fn stub_moves(&self) -> &[(PathEntry, PathEntry)] {
        &self.stubs.moves
    }

    /// Tracks of far-flavour stub turns whose wrong-way last leg arrives at `n` from `side`.
    pub fn stub_arrivals(&self, n: u32, side: u8) -> impl Iterator<Item = TrackId> + '_ {
        let a = &self.stubs.arrivals;
        a[a.partition_point(|x| (x.0, x.1) < (n, side))..].iter().take_while(move |x| (x.0, x.1) == (n, side)).map(|x| x.2)
    }

    /// The track of piece `path_edge(p)` keyed `path_key(p)`, whichever way it runs.
    fn key_track(&self, p: PathEntry) -> Option<TrackId> {
        self.piece_tracks(path_edge(p)).find(|&t| self.track(t).key == path_key(p))
    }
}
