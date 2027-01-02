//! Crossover proposer: candidate generation, tie-break recounting, and clash resolution over `cycle::Pass`.

use super::*;
use crate::track::world::TrackRemap;

/// Where along its piece a candidate is laid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    /// On the part it is crossed in.
    OnPart,
    /// Past this stop, for a far-flavour stub turn that reverses beyond the crossover.
    PastStop(u32),
    /// Ending at this node, where a two-way single meets one track of the piece one way only.
    AtNode(u32),
}

/// An unbuilt crossover the cycle may use: its piece and part, the keys of the tracks it joins at its a and b ends
/// (which way the diagonal runs), the chainage it spans there, dm, and its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Candidate {
    pub piece: u32,
    pub part: u32,
    pub a_key: u8,
    pub b_key: u8,
    pub s0_dm: i32,
    pub s1_dm: i32,
    pub place: Place,
    /// True only in a relaxed (`any_room`) refusal search where `tight > room`.
    pub short: bool,
}

impl Candidate {
    pub fn past_stop(&self) -> bool {
        matches!(self.place, Place::PastStop(_))
    }

    /// For a candidate ending at a node: the node, the end of its piece there (as `Ports` packs it), and the keys of
    /// the track it meets there and of the one it leads to.
    pub fn at_node(&self, net: &Network) -> Option<(u32, u32, [u8; 2])> {
        let Place::AtNode(n) = self.place else { return None };
        let low = (net.port_s(n, self.piece << 1) * 10.0).round() as i32 == self.s0_dm;
        Some(if low { (n, self.piece << 1, [self.a_key, self.b_key]) } else { (n, self.piece << 1 | 1, [self.b_key, self.a_key]) })
    }

    /// The turn this is where a train arriving on `p` reverses over it; None where it arrives at no stop's track.
    pub(crate) fn turn_at(&self, net: &Network, p: PathEntry) -> Option<StopTurn> {
        let station = net.path_nodes(p).1;
        (net.platform_len(station) > 0).then(|| net.arrive_side(p)).flatten()
            .map(|side| StopTurn { station, side, keys: [self.a_key, self.b_key], past_stop: self.past_stop() })
    }

    /// Whether a train arriving on `p` and leaving on `q` over this turns by the facing leg; None where it is no turn on the
    /// arrival side, or known not to fit.
    pub(super) fn turn_leg(&self, p: PathEntry, q: PathEntry) -> Option<bool> {
        let turns = self.place == Place::OnPart && !self.short && path_dir(p) != path_dir(q);
        turns.then(|| (self.a_key == path_key(p)) != (path_dir(p) == 1))
    }

    /// Two candidates cannot both be laid: they overlap on one track, unless together they are a scissors (the same two
    /// tracks, diagonals the other way round, the same span).
    pub fn collides(&self, o: &Candidate) -> bool {
        let overlap = self.piece == o.piece && self.part == o.part && self.s0_dm < o.s1_dm && o.s0_dm < self.s1_dm;
        let share = [self.a_key, self.b_key].iter().any(|k| *k == o.a_key || *k == o.b_key);
        let scissors = (self.a_key, self.b_key) == (o.b_key, o.a_key) && (self.s0_dm, self.s1_dm) == (o.s0_dm, o.s1_dm);
        self != o && overlap && share && !scissors
    }

    /// This candidate once `cut` has cut its piece; None where the cut falls inside its span.
    pub(crate) fn past_cut(self, cut: &TrackRemap) -> Option<Self> {
        let TrackRemap::Split { edge, new_edge, len1, c, .. } = *cut else { return None };
        let at = (len1 * 10.0).round() as i32;
        if self.piece != edge || self.s1_dm <= at {
            return Some(self);
        }
        (self.s0_dm >= at).then(|| Self { piece: new_edge, part: self.part - c, s0_dm: self.s0_dm - at, s1_dm: self.s1_dm - at, ..self })
    }
}

/// A turn at a stop, known again once a laid crossover has split its piece: the station, the side trains arrive by, the keys
/// of the candidate's tracks, and whether it is past the stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopTurn {
    pub station: u32,
    pub side: u8,
    pub keys: [u8; 2],
    pub past_stop: bool,
}

#[derive(Clone, Debug, Default)]
pub enum MidPieces {
    #[default]
    Anywhere,
    Only(Vec<u32>),
    Nowhere,
}

impl MidPieces {
    pub fn refresh(&mut self, pieces: impl FnOnce() -> Vec<u32>) {
        if let Self::Only(ids) = self {
            *ids = pieces();
            ids.sort_unstable();
            ids.dedup();
        }
    }

    pub fn allows(&self, piece: u32) -> bool {
        match self {
            Self::Anywhere => true,
            Self::Only(pieces) => pieces.binary_search(&piece).is_ok(),
            Self::Nowhere => false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Candidates {
    pub disabled: Vec<Candidate>,
    /// Turns with a crossover laid for them already: another along the throat would serve them no better.
    pub laid_for: Vec<StopTurn>,
    pub mid: MidPieces,
    /// Keep crossovers whose tightest S exceeds `room`, marked `short`, to diagnose a refusal.
    pub any_room: bool,
    /// None where a train reverses partway off its stops, as at a bare track end.
    pub not_partway: bool,
}

impl Candidates {
    pub fn turnbacks() -> Self {
        Self { mid: MidPieces::Nowhere, ..Self::default() }
    }

    pub fn own_track() -> Self {
        Self { mid: MidPieces::Only(Vec::new()), ..Self::default() }
    }

    pub(super) fn has_laid(&self, net: &Network, p: PathEntry, cand: &Candidate) -> bool {
        !self.laid_for.is_empty() && cand.turn_at(net, p).is_some_and(|t| self.laid_for.contains(&t))
    }
}

/// A cycle proposed with candidate crossovers: the cycle (a candidate crossed shows as two entries of one piece and
/// part on different tracks) and the candidates it lays.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub cycle: Cycle,
    pub laid: Vec<Candidate>,
}

impl Proposal {
    /// This trip once its first crossover is laid, over the `cuts` that made. None where the trip
    /// can't be followed over them: a cut inside a crossover still to lay, or a planned node, which numbers the
    /// stretches of its piece anew. The path runs both tracks over all of a part that was cut where it changes track, so
    /// it no longer crosses there (`crossing_at`).
    pub(crate) fn after_first(mut self, cuts: &[TrackRemap]) -> Option<Self> {
        self.laid.remove(0);
        for cut in cuts {
            self.laid = self.laid.into_iter().map(|c| c.past_cut(cut)).collect::<Option<_>>()?;
            self.cycle.runs = self.cycle.runs.map(|r| cut.path(&r));
        }
        Some(self)
    }
}

/// A turn over a candidate on the arrival side: the entry arrived on, the candidate, and whether by its facing leg.
pub(super) type CandTurn = (PathEntry, Candidate, bool);

/// The turns on the ways to the labels `dropped` and on the trip `found`: its last label, and the candidate it closes over
/// with the entry that leads to. A turn without a spot can push out a slower way that a rule on the way so far would have
/// let through, so those on dropped ways count too.
pub(super) fn turns_on(labels: &Labels, dropped: &[usize], found: Option<(usize, Option<(Candidate, PathEntry)>)>) -> Vec<CandTurn> {
    let turn = |from: usize, c: Candidate, q| Some((labels[from].st.p, c, c.turn_leg(labels[from].st.p, q)?));
    let mut out: Vec<CandTurn> = found.and_then(|(i, last)| last.and_then(|(c, q)| turn(i, c, q))).into_iter().collect();
    let mut seen = HashSet::new();
    for i in dropped.iter().copied().chain(found.map(|f| f.0)).filter(|&i| labels[i].lays) {
        let way = labels.back_from(i).take_while(|&j| seen.insert(j));
        out.extend(way.filter_map(|j| turn(labels[j].prev()?, labels.cand(j)?.0, labels[j].st.p)));
    }
    out
}

/// What laying a crossover costs a trip over its running time, s, by what trains do there: carry on (`mid`) or turn.
pub(super) fn laying_s(mid: bool) -> f64 {
    if mid { MID_XO_S } else { XO_TIE_S }
}

/// The candidates a cycle crossing `uses` (in order, each with its `laying_s`) lays, and what it costs over what a pass
/// charged it: each laid one once, at its cheapest use, less the charge at each use of one not `prepaid`.
pub(super) fn recount(uses: &[(Candidate, f64)], prepaid: &[Candidate]) -> (Vec<Candidate>, f64) {
    let mut laid: Vec<(Candidate, f64)> = vec![];
    for &(c, s) in uses {
        match laid.iter_mut().find(|x| x.0 == c) {
            Some(x) => x.1 = x.1.min(s),
            None => laid.push((c, s)),
        }
    }
    let charged: f64 = uses.iter().filter(|x| !prepaid.contains(&x.0)).map(|x| x.1).sum();
    let more = laid.iter().map(|x| x.1).sum::<f64>() - charged;
    (laid.into_iter().map(|x| x.0).collect(), more)
}

/// A step over candidate `cand` onto entry `q`: `s` seconds before `q`'s own `time` (none where it does not turn, or
/// `q` leads nowhere), and for one past a stop, the metres it runs out before it reverses (as far again coming back),
/// else 0.
#[derive(Clone, Copy)]
pub(super) struct CandStep {
    pub q: PathEntry,
    pub s: f64,
    pub cand: Candidate,
    pub time: Option<f64>,
    pub out_m: f64,
}

impl<'a> Pass<'a> {
    /// The candidate crossovers from entry `p` onto each other track of its piece: on running the same way (`turn`
    /// false) at the start of `p`'s part, or turning back where `p` arrives (true; the caller prices the reversal).
    pub(super) fn cands<'b>(&self, parts: &'b mut Successors, p: PathEntry, turn: bool, off: &'b Candidates) -> impl Iterator<Item = CandStep> + 'b {
        // Clash retries disable different candidates on the same pass.
        let list = parts.candidates[turn as usize].get_or_insert_with(|| self.build_cands(p, turn, &Candidates::default()).into());
        list.iter().copied().filter(move |x| !off.disabled.contains(&x.cand))
    }

    /// Length, m, and running time, s, of an S moving a track `gap` m sideways on piece `e`: the fastest `room` m holds,
    /// or the tightest the piece's kind allows where even that is longer.
    fn s_run(&self, e: u32, gap: f64, room: f64) -> (f64, f64) {
        let v_min = geom::curve_speed(self.net.edge_kind[e as usize].spec().min_radius);
        let tight = geom::s_len(gap, v_min);
        if tight > room {
            return (tight, tight / v_min);
        }
        let v = self.net.v_cap(e).min(AUTO_XO_V).max(1.0);
        let fit = v.min(geom::curve_speed(geom::s_radius(room, gap)));
        let len = geom::s_len(gap, fit);
        (len, len / fit)
    }

    /// The steps from entry `p` through its node that a crossover ending there would give (T-7401): where a two-way
    /// single exchanges trains with one track of a double in one direction only, the double's other tracks reach it, or
    /// it them, over a crossover onto that track. Each with the entry it leads to and the running time of both.
    pub(super) fn join_cands<'b>(&self, parts: &'b mut Successors, p: PathEntry, off: &'b Candidates) -> impl Iterator<Item = (PathEntry, f64, Candidate)> + 'b {
        let list = parts.joins.get_or_insert_with(|| self.build_joins(p).into());
        list.iter().copied().filter(move |x| !off.disabled.contains(&x.2))
    }

    fn build_joins(&self, p: PathEntry) -> Vec<(PathEntry, f64, Candidate)> {
        let net = self.net;
        let n = net.path_nodes(p).1;
        if net.port_count(n) < 3 {
            return vec![];
        }
        let Some(a) = net.end_index(n, p, true) else { return vec![] };
        let nt = net.node_compiled(n);
        let has = |x: usize, y: usize| nt.moves.contains(&(x as u16, y as u16));
        let piece = |x: usize| net.track(nt.ends[x].track).piece;
        let tracks = |x: usize| net.edge_tracks[piece(x) as usize];
        let side = |x: usize| net.compiled_port_side(n, nt.ends[x].port);
        let mut out = vec![];
        for y in 0..nt.ends.len() {
            if !nt.ends[a].arrive || !nt.ends[y].leave || side(y) == side(a) || has(a, y) {
                continue;
            }
            let (single, other) = match (tracks(a), tracks(y)) {
                (1, 2..) => (a, y),
                (2.., 1) => (y, a),
                _ => continue,
            };
            let one_way = |h: usize| if single == a { has(h, a) && !has(a, h) } else { has(y, h) && !has(h, y) };
            let Some(met) = (0..nt.ends.len()).find(|&h| h != other && nt.ends[h].port == nt.ends[other].port && one_way(h)) else { continue };
            if !nt.ends[single].arrive || !nt.ends[single].leave || net.crossover(piece(single)).is_some() {
                continue;
            }
            let c = net.port_end(n, nt.ends[other].port).0;
            let e = c >> 1;
            let [k_met, k_other] = [met, other].map(|x| net.track(nt.ends[x].track).key);
            let recs = &net.edge_recs[e as usize];
            let (Some(s_met), Some(s_other)) = (recs.slot_of(k_met), recs.slot_of(k_other)) else { continue };
            let slots = [s_met as usize, s_other as usize];
            let room = *self.join_room.borrow_mut().entry((n, c, slots)).or_insert_with(|| net.join_room(n, c, slots));
            if room < net.xo_least(e, slots) {
                continue;
            }
            let gap = slots[0].abs_diff(slots[1]) as f64 * TRACK_PITCH_M;
            let tight = geom::s_len(gap, geom::curve_speed(net.edge_kind[e as usize].spec().min_radius));
            let (s, low) = (net.port_s(n, c), c & 1 == 0);
            let (s0, s1) = if low { (s, s + tight) } else { (s - tight, s) };
            let (a_key, b_key) = if low { (k_met, k_other) } else { (k_other, k_met) };
            let part = path_part(net.end_entry(n, &nt.ends[other], true));
            let cand = Candidate { piece: e, part, a_key, b_key, s0_dm: (s0 * 10.0).round() as i32, s1_dm: (s1 * 10.0).round() as i32, place: Place::AtNode(n), short: false };
            let (_, time) = self.s_run(e, gap, room);
            out.extend(
                net.windows_ahead(net.end_entry(n, &nt.ends[y], true))
                    .filter(|&q| net.d_of(nt.ends[y].track, part_field(q)).is_some() && !self.barred(q))
                    .map(|q| (q, time + net.entry_time(q), cand)),
            );
        }
        out
    }

    fn build_cands(&self, p: PathEntry, turn: bool, off: &Candidates) -> Vec<CandStep> {
        let net = self.net;
        let (e, part, dir) = (path_edge(p), path_part(p), path_dir(p));
        let (Some(t1), Some(d)) = (net.entry_track(p), net.entry_d(p)) else { return vec![] };
        if !net.can_propose_on(e) {
            return vec![];
        }
        let recs = &net.edge_recs[e as usize];
        let k1 = net.track(t1).key;
        let (w0, w1, _) = net.d_window(d);
        let (u, v_node) = net.path_nodes(p);
        let m = if turn { 1 - dir } else { dir };
        let mut out = vec![];
        for t2 in net.piece_tracks(e).filter(|&t| t != t1) {
            let q = with_part(net.track_entry(t2, m), part);
            if net.track_of(q) != Some(t2) || self.barred(q) {
                continue;
            }
            let time = (turn && net.entry_d(q).is_some()).then(|| net.entry_time(q));
            let k2 = net.track(t2).key;
            let slots = recs.slot_of(k1).zip(recs.slot_of(k2)).map(|(a, b)| [a as usize, b as usize]);
            let bounded = |n| net.turn_end(n) || slots.is_some_and(|pair| pair.into_iter().any(|s| net.slot_has_platform(n, e, s, false)));
            let room = if bounded(u) && bounded(v_node) {
                (w1 - w0 - net.platform_reach(u) - net.platform_reach(v_node)).max(0.0)
            } else {
                *self.room.borrow_mut().entry(e).or_insert_with(|| net.corridor_run(e).len)
            };
            let gap = slots.map_or(TRACK_PITCH_M, |[a, b]| a.abs_diff(b) as f64 * TRACK_PITCH_M);
            // (the fastest S the corridor holds, down to the kind's tightest; it spans only the tightest S, all the
            // placer is sure to need, so two turns in one short part do not collide where the placer fits both)
            let tight = geom::s_len(gap, geom::curve_speed(net.edge_kind[e as usize].spec().min_radius));
            let fits = if turn {
                tight <= room
            } else {
                slots.is_some_and(|sl| {
                    let key = (e, w0.to_bits(), w1.to_bits(), sl[0].min(sl[1]), sl[0].max(sl[1]));
                    let xr = *self.xo_room.borrow_mut().entry(key).or_insert_with(|| net.xo_room(e, (w0, w1), sl));
                    xr >= net.xo_least(e, sl)
                })
            };
            if fits || self.any_room {
                let short = !fits;
                let (_, s) = self.s_run(e, gap, if short { 0.0 } else { room });
                // (a run's crossover is laid where its part starts, so a train runs the part on `t2`, and `p`'s time on `t1` is
                // paid already. Onto a quicker track none is given back: the search counts on steps that cost no less than 0)
                let s = if turn { s } else { s + (net.entry_time(q) - net.entry_time(p)).max(0.0) };
                // (a turn's crossover lies behind where it arrives, a run's at the start of its part: either way at the end
                // of the part `q` leaves from)
                let (s0, s1) = if m == 1 { (w1 - tight, w1) } else { (w0, w0 + tight) };
                let (a_key, b_key) = if m == 0 { (k1, k2) } else { (k2, k1) };
                let cand = Candidate { piece: e, part, a_key, b_key, s0_dm: (s0 * 10.0).round() as i32, s1_dm: (s1 * 10.0).round() as i32, place: Place::OnPart, short };
                if !off.disabled.contains(&cand) {
                    out.push(CandStep { q, s, cand, time, out_m: 0.0 });
                }
            }
            if turn {
                out.extend(self.far_cand(p, t2, off).map(|(cand, s, out_m)| CandStep { q, s, cand, time, out_m }));
            }
        }
        out
    }

    /// Whether the placer has a spot for reversing candidate `cand`, on the arrival side of where `p` arrives
    /// (`Network::turn_has_spot`, memoised per pass). Where not to `ask`, true until it is known to have none.
    pub(super) fn turn_fits(&self, p: PathEntry, cand: Candidate, facing: bool, ask: bool) -> bool {
        let net = self.net;
        let (e, k_in) = (path_edge(p), path_key(p));
        let k_out = if cand.a_key == k_in { cand.b_key } else { cand.a_key };
        let recs = &net.edge_recs[e as usize];
        let (Some(s_in), Some(s_out)) = (recs.slot_of(k_in), recs.slot_of(k_out)) else { return false };
        let need = TurnNeed::at(net, net.path_nodes(p).1, e, path_dir(p), s_in as usize, s_out as usize);
        let key = (need.station, e, need.dir_in, need.slot_in, need.slot_out, facing);
        if !ask {
            return self.turn_spot.borrow().get(&key).copied().unwrap_or(true);
        }
        *self.turn_spot.borrow_mut().entry(key).or_insert_with(|| net.turn_has_spot(&need, facing))
    }

    /// Whether turns over `cand` are asked about on the way, as no found trip is there to check: in `cut_off`, in a
    /// diagnosis, and over a crossover of lap 0. Else `with_cands` asks about those a trip uses.
    pub(super) fn asks_ahead(&self, cand: &Candidate) -> bool {
        self.any_room || self.layers.is_empty() || self.fixed.contains(cand)
    }

    /// The outward diagonal puts the train on the leaving track before it reverses.
    /// The caller prices the reversal. Only the run beyond the S can be wrong-way. With its seconds out and back, and
    /// its metres one way.
    fn far_cand(&self, p: PathEntry, t2: TrackId, off: &Candidates) -> Option<(Candidate, f64, f64)> {
        use crate::track::pair_walk::placement::Walk;
        use crate::track::shunt::WalkAction;
        use crate::track::throat::Fit;
        let net = self.net;
        let (n, e, dir) = (net.path_nodes(p).1, path_edge(p), path_dir(p));
        let recs = &net.edge_recs[e as usize];
        let t1 = net.entry_track(p)?;
        let slots = [recs.slot_of(net.track(t1).key)? as usize, recs.slot_of(net.track(t2).key)? as usize];
        let (edge, toward, start_s, slots) = net.past_platform_start(n, e, dir, slots)?;
        let mut host_cand: Option<(Candidate, f64, f64)> = None;
        // Path entries number a piece's parts by its compiled cuts.
        let part_before = |e: u32, s: f64| {
            let part = net.blueprint_part(e, s);
            #[cfg(test)]
            if bound_mode() == Bound::Check {
                assert_eq!(part as usize, net.anchors_by_record(e).iter().filter(|a| a.1 < s).count(), "part of piece {e} before {s}");
            }
            part
        };
        // From its stop, not the platform's end, the train runs out over the S (`s_m` long, `s_s` s), `run` m on, and
        // back along the leaving track.
        let stop_to_start = net.platform_reach(n);
        let price = |cand: Candidate, dist: f64, (s_m, s_s): (f64, f64), run: f64, away: PathEntry| {
            let kind = net.track_kind(cand.piece, cand.a_key).slower(net.track_kind(cand.piece, cand.b_key));
            let v = net.v_cap_on(cand.piece, kind, net.edge_vert(cand.piece)).max(1.0);
            let slow = crate::track::stubturn::slow_metres(&[(run, net.track_of(away).is_none())])[0];
            let plain = stop_to_start + dist + run;
            (cand, s_s + (2.0 * plain + s_m) / v + crate::track::stubturn::wrong_way_extra_s(slow, v), plain + s_m)
        };
        let found = net.walk_turnback_side(edge, start_s, toward == 1, slots, Walk::PastJunction(None), |st| {
            let len = net.edge_len[st.edge as usize];
            let toward = st.fwd as usize;
            let room = if st.fwd { len - st.start_s } else { st.start_s };
            let r = &net.edge_recs[st.edge as usize].recs();
            let (k1, k2) = (r[st.slots[0]].key, r[st.slots[1]].key);
            let (a_key, b_key) = if st.fwd { (k1, k2) } else { (k2, k1) };
            let (window, obs) = net.turn_step_window(&st, n, Fit::Tight);
            let gap = st.slots[0].abs_diff(st.slots[1]) as f64 * TRACK_PITCH_M;
            if !st.host {
                let tight = geom::s_len(gap, geom::curve_speed(net.edge_kind[st.edge as usize].spec().min_radius));
                if room >= tight && net.xo_fits(st.edge, window, st.slots) {
                    let (s0, s1) = if st.fwd { (st.start_s, st.start_s + tight) } else { (st.start_s - tight, st.start_s) };
                    let part = part_before(st.edge, s0.min(s1) + 1e-6);
                    let cand = Candidate { piece: st.edge, part, a_key, b_key, s0_dm: (s0 * 10.0).round() as i32, s1_dm: (s1 * 10.0).round() as i32, place: Place::PastStop(n), short: false };
                    let far = if st.fwd { s1 } else { s0 };
                    if let Some(run) = net.far_turn_run(st.edge, far, toward, st.slots, self.far_turn()) {
                        let away = with_part(entry(st.edge, k2, 1 - toward as u32), part);
                        let priced = price(cand, st.dist, self.s_run(st.edge, gap, room), run, away);
                        return if !off.disabled.contains(&cand) { WalkAction::Take(priced) } else { WalkAction::Stop };
                    }
                }
            }
            let stretch = if host_cand.is_none() { net.stretch_spot(&st, window, Fit::Tight, Some(!st.fwd), None) } else { None };
            if let Some((xs, ((o, which, pair), run))) = stretch.and_then(|xs| Some((xs, net.stretch_far_run(&xs, toward as u32, st.slots, self.far_turn())?))) {
                let [s0, s1] = xs.span;
                let part = part_before(st.edge, s0 + 1e-6);
                let cand = Candidate { piece: st.edge, part, a_key, b_key, s0_dm: (s0 * 10.0).round() as i32, s1_dm: (s1 * 10.0).round() as i32, place: Place::PastStop(n), short: false };
                if !off.disabled.contains(&cand) {
                    let ok2 = net.edge_recs[o as usize].recs()[pair[1]].key;
                    let away = with_part(entry(o, ok2, which), if o == st.edge { part } else { net.enter_part(o, which) });
                    let ahead = st.dist + (if st.fwd { s0 } else { s1 } - st.start_s).abs();
                    host_cand = Some(price(cand, ahead, self.s_run(st.edge, gap, s1 - s0), run, away));
                }
            }
            let node = net.end_node(st.edge, toward as u32);
            if obs.is_some() || net.platform_len(node) > 0 || net.turn_end(node) { WalkAction::Stop } else { WalkAction::Continue }
        });
        found.or(host_cand)
    }

    /// A train on `st` reaching layer `ku`'s stop where only another track has its platform: it crosses onto that track
    /// behind the platform (the facing diagonal of the turn there), runs in against its way, stops, and leaves on it its
    /// own way. Each with the entry it leaves on, what the stop, the turn and the S cost, and the candidate.
    pub(super) fn into_cands(&self, parts: &mut Successors, st: PathEntry, ku: usize, off: &Candidates) -> Vec<(PathEntry, f64, Candidate)> {
        let Layer::Stop { stand, .. } = self.layers[ku] else { return vec![] };
        let end = ku == self.k0 || ku == self.layers.len() - 1;
        let stop_s = self.c.turn_s.of(Turn::at_stop(end)) + if end { self.c.turn_s.terminus_s } else { 0.0 };
        self.crossing_in(parts, st, &stand, off).into_iter().map(|(q, s, cand)| (q, stop_s + s, cand)).collect()
    }

    /// `into_cands` for a stop at `stand`, each with what the S alone costs.
    pub(super) fn crossing_in(&self, parts: &mut Successors, st: PathEntry, stand: &Stand, off: &Candidates) -> Vec<(PathEntry, f64, Candidate)> {
        let net = self.net;
        let node = net.path_nodes(st).1;
        let Some(side) = stand.matches_node(node).then(|| net.arrive_side(st)).flatten() else { return vec![] };
        self.cands(parts, st, true, &Candidates::default())
            .filter(|x| !x.cand.past_stop() && net.track_of(x.q)
                .and_then(|t| crate::track::runs::stand_on(net, stand, node, side, t)).is_some())
            .filter_map(|CandStep { q, s, cand: c, .. }| {
                let mut cand = Candidate { a_key: c.b_key, b_key: c.a_key, ..c };
                if off.has_laid(net, st, &cand) {
                    return None;
                }
                if !self.turn_fits(st, cand, true, self.asks_ahead(&cand)) {
                    if !self.any_room {
                        return None;
                    }
                    cand.short = true;
                }
                (!off.disabled.contains(&cand)).then_some((q, s, cand))
            })
            .collect()
    }

    /// The cheapest cycle with candidates under `ub` s: a pass charging each use,
    /// then reuse passes with the candidates found so far prepaid while they grow (section 1.4). A search that
    /// rests on a turn where the placer has no spot (`turns_on`) is made again without it, so this ends once none is left.
    fn with_cands(&mut self, starts: &[PathEntry], off: &Candidates, ub: f64) -> Option<Found> {
        let (mut prepaid, mut best): (Vec<Candidate>, Option<Found>) = (vec![], None);
        loop {
            let limit = best.as_ref().map_or(ub, |f| f.cost);
            let found = self.search(starts, Some(off), &prepaid, limit)
                .filter(|f| best.as_ref().is_none_or(|b| (f.past, f.cost) < (b.past, b.cost)));
            if self.turns.iter().filter(|&&(p, c, facing)| !self.turn_fits(p, c, facing, true)).count() > 0 {
                continue;
            }
            let Some(f) = found else { return best };
            let new: Vec<Candidate> = f.laid.iter().filter(|c| !prepaid.contains(c)).copied().collect();
            best = Some(f);
            if new.is_empty() {
                return best;
            }
            prepaid.extend(new);
        }
    }

    /// Resolve colliding candidates until a clash-free cycle under `ub` s is found or none beats `ub`.
    pub(super) fn propose_on(&mut self, starts: &[PathEntry], off: &mut Candidates, ub: f64) -> Option<Found> {
        let mut cur = self.with_cands(starts, off, ub);
        while let Some(f) = cur {
            // Diagnosis search: clash resolution between short candidates is unnecessary and costly.
            if off.any_room {
                return Some(f);
            }
            let clash = f.laid.iter().enumerate().find_map(|(i, a)| f.laid[i + 1..].iter().chain(&self.fixed).find(|b| a.collides(b)).map(|b| (*a, *b)));
            let Some((a, b)) = clash else {
                return Some(f);
            };
            // (one laid already, by lap 0, stays)
            if self.fixed.contains(&b) {
                off.disabled.push(a);
                cur = self.with_cands(starts, off, ub);
                continue;
            }
            // (of two that collide, the one whose cycle without it is cheaper goes, each judged by one pass)
            let mut without = |x: Candidate| {
                let o = Candidates { disabled: off.disabled.iter().copied().chain([x]).collect(), ..off.clone() };
                self.with_cands(starts, &o, ub)
            };
            let (fa, fb) = (without(a), without(b));
            let (wa, wb) = (
                fa.as_ref().map_or((true, f64::INFINITY), |y| (y.past, y.cost)),
                fb.as_ref().map_or((true, f64::INFINITY), |y| (y.past, y.cost)),
            );
            let (loser, next) = if wa <= wb { (a, fa) } else { (b, fb) };
            off.disabled.push(loser);
            #[cfg(test)]
            if bound_mode() == Bound::Check {
                let fresh = self.with_cands(starts, off, ub);
                assert_eq!(
                    next.as_ref().map(|y| (y.cost.to_bits(), &y.laid)),
                    fresh.as_ref().map(|y| (y.cost.to_bits(), &y.laid)),
                    "propose_on reused answer disagrees with fresh with_cands"
                );
            }
            cur = next;
        }
        None
    }
}

impl CycleRuns<'_> {
    /// The waypoints a trip of `c` passes (`append_layers`).
    fn targets<'b>(&'b self, net: &'b Network) -> impl Iterator<Item = HopVia> + 'b {
        (0..if self.one_way { 1 } else { 2 }).flat_map(move |r| (1..self.runs[r].len()).flat_map(move |i| hop_targets(net, self.vias[r], i - 1)))
    }

    /// Its stops without the lists of Auto ends, None where none has one. Only an arrival says who chose the list: the
    /// copy of it that the other run starts at is Auto either way.
    pub(in crate::track) fn unlisted(&self) -> Option<[Vec<RunStop>; 2]> {
        let listed = |r: usize| self.exact[r].last().is_some_and(|s| self.exact[r].len() > 1 && s.lit != 0 && !s.is_pinned());
        (listed(0) || listed(1)).then(|| {
            [0, 1].map(|r| {
                let mut run = self.exact[r].to_vec();
                if let Some(s) = run.last_mut().filter(|_| listed(r)) {
                    s.lit = 0;
                }
                if let Some(s) = run.first_mut().filter(|_| listed(1 - r)) {
                    s.lit = 0;
                }
                run
            })
        })
    }
}

impl Network {
    /// `route_cycle_search`, and where the lists of Auto ends leave no way, once more without them. A search `ub` cut short
    /// doesn't say there is none, so a way without the lists then counts only where a search without the bound finds none
    /// with them.
    pub(super) fn route_cycle_listed(&self, c: &CycleRuns, mut cands: Option<&mut Candidates>, cap: usize, ub: f64, cut: &mut bool) -> Option<Proposal> {
        let mut short = false;
        let found = self.route_cycle_search(c, cands.as_deref_mut(), cap, ub, &mut short);
        let Some([a, b]) = c.unlisted().filter(|_| found.is_none()) else {
            *cut |= short;
            return found;
        };
        let before = cands.as_deref().filter(|_| short).cloned();
        let mut free_short = false;
        let free = self.route_cycle_search(&CycleRuns { exact: [&a, &b], ..*c }, cands.as_deref_mut(), cap, ub, &mut free_short);
        let slower = short && (free.is_none() || self.route_cycle_search(c, before.clone().as_mut(), cap, f64::INFINITY, &mut false).is_some());
        *cut |= free_short || slower;
        if slower {
            if let Some((cands, before)) = cands.zip(before) {
                *cands = before;
            }
            return None;
        }
        free
    }

    /// The cheapest full cycle of `c` over existing track and the unbuilt crossovers it may lay
    /// (`Candidates::disabled` apart); None where no cycle closes. Auto stops are free to move so no crossover is laid
    /// just to keep one. For any line, a crossover leads onto unbuilt track only where no way over built track, with
    /// crossovers of its own, serves the stops.
    pub fn propose_cycle(&self, c: &CycleRuns, off: &mut Candidates) -> Option<Proposal> {
        self.propose_cycle_under(c, off, f64::INFINITY)
    }

    /// `propose_cycle` where only a trip able to tie one of `limit` real seconds is wanted; None where there is none.
    pub fn propose_cycle_under(&self, c: &CycleRuns, off: &mut Candidates, limit: f64) -> Option<Proposal> {
        #[cfg(test)]
        crate::track::scans::count("crossover plan", 1);
        let built = CycleRuns { view: View { built_only: true, ..c.view }, ..*c };
        // No way over built track serves an unbuilt stop or passes a waypoint on unbuilt track, and a search for one goes
        // on through all of it.
        if !c.view.built_only
            && c.runs.iter().copied().flatten().all(|&s| self.station_built(s))
            && !c.targets(self).any(|(e, key, _)| self.waits_on(built.line_view(), entry(e, key, 0)))
        {
            // Not bounded: a slower trip on built track still goes before a quicker one over unbuilt track.
            let mut tried = off.clone();
            if let Some(p) = self.route_cycle_in(&built, Some(&mut tried), CYCLE_SETTLE_MAX, f64::INFINITY).filter(|p| !p.cycle.past) {
                *off = tried;
                return Some(p);
            }
        }
        self.route_cycle_in(c, Some(off), CYCLE_SETTLE_MAX, c.search_ub(limit))
    }
}
