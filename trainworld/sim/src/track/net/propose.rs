//! Crossover proposer: candidate generation, tie-break recounting, and clash resolution over `cycle::Pass`.

use super::*;

/// An unbuilt crossover the cycle may use: its piece and part, the keys of the tracks it joins at its a and b ends
/// (which way the diagonal runs) and the chainage it spans there, dm. `far`: the stop a far-flavour stub turn lays it
/// past (section 2.6 of the note: the train runs on past the platform, crosses, and turns at a track end behind it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Candidate {
    pub piece: u32,
    pub part: u32,
    pub a_key: u8,
    pub b_key: u8,
    pub s0_dm: i32,
    pub s1_dm: i32,
    pub far: Option<u32>,
}

impl Candidate {
    /// Two candidates cannot both be laid: they overlap on one track, unless together they are a scissors (the same two
    /// tracks, diagonals the other way round, the same span).
    pub fn collides(&self, o: &Candidate) -> bool {
        let overlap = self.piece == o.piece && self.part == o.part && self.s0_dm < o.s1_dm && o.s0_dm < self.s1_dm;
        let share = [self.a_key, self.b_key].iter().any(|k| *k == o.a_key || *k == o.b_key);
        let scissors = (self.a_key, self.b_key) == (o.b_key, o.a_key) && (self.s0_dm, self.s1_dm) == (o.s0_dm, o.s1_dm);
        self != o && overlap && share && !scissors
    }
}

/// The candidates one call may not use (refused by the placer, or the costlier of two that collide),
/// and whether mid-run lane-change candidates are excluded (`turns_only`).
#[derive(Clone, Debug, Default)]
pub struct Candidates {
    pub disabled: Vec<Candidate>,
    pub turns_only: bool,
}

/// A cycle proposed with candidate crossovers: the cycle (a candidate crossed shows as two entries of one piece and
/// part on different tracks) and the candidates it lays.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub cycle: Cycle,
    pub laid: Vec<Candidate>,
}

/// The candidates a cycle crossing `uses` (in order) lays, and what it costs over what a pass charged it: each laid
/// one's tie once, less the `XO_TIE_S` charged at each use of one not `prepaid`.
pub(super) fn recount(uses: &[Candidate], prepaid: &[Candidate]) -> (Vec<Candidate>, f64) {
    let mut laid: Vec<Candidate> = vec![];
    for c in uses {
        if !laid.contains(c) {
            laid.push(*c);
        }
    }
    let charged = uses.iter().filter(|c| !prepaid.contains(c)).count();
    let more = (laid.len() as f64 - charged as f64) * XO_TIE_S;
    (laid, more)
}

impl<'a> Pass<'a> {
    /// The candidate crossovers from entry `p` onto each other track of its piece: on running the same way (`turn`
    /// false) at the start of `p`'s part, or turning back where `p` arrives (true; the caller prices the reversal).
    /// Each with the entry it leads to, its running time, and the candidate.
    pub(super) fn cands<'b>(&self, parts: &'b mut Successors, p: PathEntry, turn: bool, off: &'b Candidates) -> impl Iterator<Item = (PathEntry, f64, Candidate, Option<f64>)> + 'b {
        // Clash retries disable different candidates on the same pass.
        let list = parts.candidates[turn as usize].get_or_insert_with(|| {
            self.build_cands(p, turn, &Candidates::default()).into_iter().map(|(q, s, c)| {
                let time = (turn && self.net.entry_d(q).is_some()).then(|| self.net.entry_time(q));
                (q, s, c, time)
            }).collect()
        });
        list.iter().copied().filter(move |x| !off.disabled.contains(&x.2))
    }

    fn build_cands(&self, p: PathEntry, turn: bool, off: &Candidates) -> Vec<(PathEntry, f64, Candidate)> {
        let net = self.net;
        let (e, part, dir) = (path_edge(p), path_part(p), path_dir(p));
        let (Some(t1), Some(d)) = (net.entry_track(p), net.entry_d(p)) else { return vec![] };
        if net.edge_tracks[e as usize] < 2 {
            return vec![];
        }
        let recs = &net.edge_recs[e as usize];
        let (k1, v) = (net.track(t1).key, net.v_cap(e).min(AUTO_XO_V).max(1.0));
        let (w0, w1, _) = net.d_window(d);
        let (u, v_node) = net.path_nodes(p);
        let bounded = |n: u32| net.platform_len(n) > 0 || net.turn_end(n);
        let room = if bounded(u) && bounded(v_node) {
            (w1 - w0 - net.platform_reach(u) - net.platform_reach(v_node)).max(0.0)
        } else {
            *self.room.borrow_mut().entry(e).or_insert_with(|| net.corridor_run(e).len)
        };
        let m = if turn { 1 - dir } else { dir };
        let mut out = vec![];
        for t2 in net.piece_tracks(e).filter(|&t| t != t1) {
            let q = with_part(net.track_entry(t2, m), part);
            if net.track_of(q) != Some(t2) || self.barred(q) {
                continue;
            }
            let k2 = net.track(t2).key;
            let gap = recs.slot_of(k1).zip(recs.slot_of(k2)).map_or(TRACK_PITCH_M, |(a, b)| a.abs_diff(b) as f64 * TRACK_PITCH_M);
            // (the fastest S the corridor holds, down to the kind's tightest; it spans only the tightest S, all the
            // placer is sure to need, so two turns in one short part do not collide where the placer fits both)
            let r_min = net.edge_kind[e as usize].spec().min_radius;
            let tight = geom::s_len(gap, geom::curve_speed(r_min));
            if tight <= room {
                let fit = v.min(geom::curve_speed(geom::s_radius(room, gap)));
                let len = geom::s_len(gap, fit);
                // (a turn's crossover lies behind where it arrives, a run's at the start of its part: either way at the end
                // of the part `q` leaves from)
                let (s0, s1) = if m == 1 { (w1 - tight, w1) } else { (w0, w0 + tight) };
                let (a_key, b_key) = if m == 0 { (k1, k2) } else { (k2, k1) };
                let cand = Candidate { piece: e, part, a_key, b_key, s0_dm: (s0 * 10.0).round() as i32, s1_dm: (s1 * 10.0).round() as i32, far: None };
                if !off.disabled.contains(&cand) {
                    out.push((q, len / fit, cand));
                }
            }
            if turn {
                out.extend(self.far_cand(p, t2, off).map(|(c, s)| (q, s, c)));
            }
        }
        out
    }

    /// The far-flavour turn of a train arriving on `p` at its stop onto track `t2` there (section 2.6 of the note): it
    /// runs on past the platform, crosses onto `t2` against its way and runs it wrong-way to a track end R, turns, and
    /// comes back on it its own way. The candidate where the corridor past the platform first holds the tightest S, and
    /// the running there and back, over the S and wrong-way (`stubturn::slow_metres`; the reversal at R is the caller's).
    fn far_cand(&self, p: PathEntry, t2: TrackId, off: &Candidates) -> Option<(Candidate, f64)> {
        let net = self.net;
        let (n, e, dir) = (net.path_nodes(p).1, path_edge(p), path_dir(p));
        let recs = &net.edge_recs[e as usize];
        let t1 = net.entry_track(p)?;
        let mut slots = [recs.slot_of(net.track(t1).key)? as usize, recs.slot_of(net.track(t2).key)? as usize];
        let reach = net.platform_reach(n);
        // (where the walk starts: piece, the end it runs towards, chainage from the platform's far end)
        let (mut piece, mut toward, mut s) = match net.anchor_of(n) {
            Some((ae, mid)) if ae == e => (e, 1 - dir as usize, if dir == 0 { mid + reach } else { mid - reach }),
            _ => {
                let (o, which, a) = net.track_step(e, 1 - dir as usize, slots[0], Through::Plain)?;
                let (_, _, b) = net.track_step(e, 1 - dir as usize, slots[1], Through::Plain)?;
                slots = [a, b];
                let len = net.edge_len[o as usize];
                (o, 1 - which, if which == 0 { reach.min(len) } else { (len - reach).max(0.0) })
            }
        };
        let gap = slots[0].abs_diff(slots[1]) as f64 * TRACK_PITCH_M;
        let (mut dist, mut at, mut seen) = (0.0, None, vec![]);
        let mut stretches: Vec<(f64, bool)> = vec![];
        loop {
            let len = net.edge_len[piece as usize];
            if net.edge_tracks[piece as usize] < 2 || !(0.0..=len).contains(&s) || seen.contains(&piece) {
                return None;
            }
            seen.push(piece);
            let room = if toward == 1 { len - s } else { s };
            let tight = geom::s_len(gap, geom::curve_speed(net.edge_kind[piece as usize].spec().min_radius));
            let just_placed = at.is_none() && room >= tight;
            if just_placed {
                let (s0, s1) = if toward == 1 { (s, s + tight) } else { (s - tight, s) };
                let part = net.anchors_by_record(piece).iter().filter(|a| a.1 < s0.min(s1) + 1e-6).count() as u32;
                let r = &net.edge_recs[piece as usize].recs();
                let (k1, k2) = (r[slots[0]].key, r[slots[1]].key);
                let (a_key, b_key) = if toward == 1 { (k1, k2) } else { (k2, k1) };
                at = Some((Candidate { piece, part, a_key, b_key, s0_dm: (s0 * 10.0).round() as i32, s1_dm: (s1 * 10.0).round() as i32, far: Some(n) }, tight, net.v_cap(piece).max(1.0)));
            }
            dist += room;
            // (`t2` is run wrong-way only past the candidate crossover's end `s1`, matching `stub_at` after it is laid)
            if at.is_some() {
                let rem_room = if just_placed { room - tight } else { room };
                if rem_room > 0.0 {
                    let mid = if toward == 1 { len - rem_room / 2.0 } else { rem_room / 2.0 };
                    let part = net.anchors_by_record(piece).iter().filter(|a| a.1 < mid).count() as u32;
                    let away = with_part(entry(piece, net.edge_recs[piece as usize].recs()[slots[1]].key, 1 - toward as u32), part);
                    stretches.push((rem_room, net.track_of(away).is_none()));
                }
            }
            let node = net.end_node(piece, toward as u32);
            if net.platform_len(node) > 0 {
                return None;
            }
            if net.turn_end(node) {
                break;
            }
            let (o, which, a) = net.track_step(piece, toward, slots[0], Through::Plain)?;
            let (_, _, b) = net.track_step(piece, toward, slots[1], Through::Plain)?;
            (piece, toward, slots) = (o, 1 - which, [a, b]);
            s = if which == 0 { 0.0 } else { net.edge_len[o as usize] };
        }
        let (cand, len, v) = at?;
        let slow: f64 = crate::track::stubturn::slow_metres(&stretches)
            .into_iter()
            .map(|m| crate::track::stubturn::wrong_way_extra_s(m, v))
            .sum();
        (!off.disabled.contains(&cand)).then_some((cand, 2.0 * dist / v + len / v + slow))
    }

    /// A train on `st` reaching layer `ku`'s stop where only another track has its platform: it crosses onto that track
    /// behind the platform (the facing diagonal of the turn there), runs in against its way, stops, and leaves on it its
    /// own way. Each with the entry it leaves on, what the stop, the turn and the S cost, and the candidate.
    pub(super) fn into_cands(&self, parts: &mut Successors, st: PathEntry, ku: usize, off: &Candidates) -> Vec<(PathEntry, f64, Candidate)> {
        let net = self.net;
        let Layer::Stop { node: n, pinned: aim, .. } = self.layers[ku] else { return vec![] };
        let Some(side) = net.arrive_side(st).filter(|&s| net.path_nodes(st).1 == n && aim.is_none_or(|a| a.0 == s)) else { return vec![] };
        let end = ku == self.k0 || ku == self.layers.len() - 1;
        let stop_s = if end { self.c.turn_s.terminus_s } else { self.c.turn_s.change_ends(true) };
        self.cands(parts, st, true, &Candidates::default())
            .filter(|(q, _, c, _)| {
                c.far.is_none()
                    && net.track_of(*q).is_some_and(|t| {
                        net.stop_point(n, side, t).is_some() && aim.and_then(|a| a.1).is_none_or(|pl| net.arrive_place(n, side, t).is_none_or(|x| x == pl))
                    })
            })
            .map(|(q, s, c, _)| (q, stop_s + s, Candidate { a_key: c.b_key, b_key: c.a_key, ..c }))
            .filter(|(_, _, c)| !off.disabled.contains(c))
            .collect()
    }

    /// The cheapest cycle with candidates under `ub` s: a pass charging each use,
    /// then reuse passes with the candidates found so far prepaid while they grow (section 1.4).
    fn with_cands(&mut self, starts: &[PathEntry], off: &Candidates, ub: f64) -> Option<Found> {
        let (mut prepaid, mut best): (Vec<Candidate>, Option<Found>) = (vec![], None);
        loop {
            let limit = best.as_ref().map_or(ub, |f| f.cost);
            let found = self.search(starts, Some(off), &prepaid, limit).filter(|f| f.cost < limit);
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
        while let Some(f) = self.with_cands(starts, off, ub) {
            let clash = f.laid.iter().enumerate().find_map(|(i, a)| f.laid[i + 1..].iter().chain(&self.fixed).find(|b| a.collides(b)).map(|b| (*a, *b)));
            let Some((a, b)) = clash else {
                return Some(f);
            };
            // (one laid already, by lap 0, stays)
            if self.fixed.contains(&b) {
                off.disabled.push(a);
                continue;
            }
            // (of two that collide, the one whose cycle without it is cheaper goes, each judged by one pass)
            let mut without = |x: Candidate| {
                let o = Candidates { disabled: off.disabled.iter().copied().chain([x]).collect(), turns_only: off.turns_only };
                self.with_cands(starts, &o, ub).map_or(f64::INFINITY, |y| y.cost)
            };
            let (wa, wb) = (without(a), without(b));
            off.disabled.push(if wa <= wb { a } else { b });
        }
        None
    }
}

impl Network {
    /// The cheapest full cycle of `c` over existing track and the unbuilt crossovers it may lay
    /// (`Candidates::disabled` apart); None where no cycle closes. Auto stops are free to move so no crossover is laid
    /// just to keep one.
    pub fn propose_cycle(&self, c: &CycleRuns, off: &mut Candidates) -> Option<Proposal> {
        self.route_cycle_in(c, Some(off), CYCLE_SETTLE_MAX, f64::INFINITY)
    }
}
