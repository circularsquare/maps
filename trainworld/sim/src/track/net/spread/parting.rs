use super::*;

pub(super) const EVEN_M: f64 = 1e-3;

pub(super) enum Ahead {
    Station(u32),
    Loose(f64),
    Separate,
}

impl Ahead {
    fn together(&self, next: &Self) -> bool {
        match (self, next) {
            (Self::Station(a), Self::Station(b)) => a == b,
            (Self::Loose(a), Self::Loose(b)) => (a - b).abs() <= SPREAD_CLEAR_M,
            _ => false,
        }
    }
}

pub(super) fn inward(shift: &[f64], positive: bool) -> impl DoubleEndedIterator<Item = usize> + Clone + '_ {
    (0..shift.len()).filter_map(move |index| {
        let i = if positive { index } else { shift.len() - 1 - index };
        (if positive { shift[i] > 1e-6 } else { shift[i] < -1e-6 }).then_some(i)
    })
}

pub(super) struct Seams<'a> {
    shift: &'a [f64],
    lanes: Vec<(Ahead, bool)>,
    reach: f64,
}

impl<'a> Seams<'a> {
    pub(super) fn new(shift: &'a [f64]) -> Self {
        // An unmoved lane here can be moved at the other station. Both must see a break.
        Self { shift, lanes: shift.iter().map(|_| (Ahead::Separate, false)).collect(), reach: 0.0 }
    }

    pub(super) fn record(&mut self, index: usize, ahead: (Ahead, bool), reach: f64) {
        if ahead.1 { self.reach = self.reach.max(reach); }
        self.lanes[index] = ahead;
    }

    pub(super) fn extend(&mut self, index: usize, reach: f64, walk: impl FnOnce(f64) -> (WayOut, Stop, (Ahead, bool))) -> Option<(WayOut, Stop)> {
        if self.reach <= reach { return None; }
        let (way, stop, choice) = walk(self.reach);
        self.lanes[index] = choice;
        Some((way, stop))
    }

    pub(super) fn decide(&mut self) {
        let mut group_open = Vec::with_capacity(self.lanes.len());
        let mut open = false;
        for (i, (ahead, own)) in self.lanes.iter().enumerate() {
            open |= own;
            if !self.lanes.get(i + 1).is_some_and(|next| ahead.together(&next.0)) {
                group_open.resize(i + 1, open);
                open = false;
            }
        }
        // Holding a track inside a curving neighbour would squeeze the gap between them.
        for positive in [true, false] {
            let mut outside_open = true;
            for i in inward(self.shift, positive) {
                self.lanes[i].1 |= outside_open && group_open[i];
                outside_open = self.lanes[i].1;
            }
        }
    }

    pub(super) fn open(&self, index: usize) -> bool {
        self.lanes[index].1
    }
}

impl Network {
    pub(super) fn finish_branches(&self, way: &mut WayOut, stop: &mut Stop, allowed: Option<&Covered>,
        room: impl Fn(&Way) -> Stop) -> f64 {
        // Only the main track can stay open or seam to a neighbour. A short branch carries
        // the push to its loose end without shortening the other tracks' curve.
        for branch in way.branches.iter().filter(|b| b.admitted) {
            match room(branch) {
                Stop::Hard(d) | Stop::Station { dist: d, .. } if d < stop.dist() => *stop = Stop::Hard(d),
                _ => {}
            }
        }
        allowed.map_or(f64::INFINITY, |a| way.fork_limit(|branch| {
            let g = branch.legs[0];
            a.has_track(g.piece, self.edge_recs[g.piece as usize].recs()[g.slot].key)
        }))
    }

    pub(super) fn spread_walk(&self, piece: u32, slot: usize, from: f64, fwd: bool, reach: f64, allowed: Option<&Covered>,
        room: impl Fn(&Way) -> Stop) -> (WayOut, Stop, f64) {
        let mut way = self.way_out(piece, slot, from, fwd, reach);
        let mut stop = room(&way.main);
        let cap = self.finish_branches(&mut way, &mut stop, allowed, room);
        (way, stop, cap)
    }

    pub(super) fn seam_choice(&self, way: &Way, stop: Stop, dp: f64, fwd: bool, planned: bool, full: f64, least: f64) -> (Ahead, bool) {
        match stop {
            Stop::Station { dist, node, piece, key, span } => {
                let d = self.station_track_shift(node, piece, key, planned);
                let leg = way.legs.iter().find(|g| g.piece == piece).unwrap();
                if (d - leg.signed(dp, fwd)).abs() < EVEN_M {
                    let other = geom::s_len(d.abs(), self.spread_speed(piece, span[0], span[1]));
                    return (Ahead::Station(self.spread_node(node)), full + other > dist);
                }
            }
            Stop::Loose(end) => {
                let g = way.legs.last().unwrap();
                let connected = !self.is_loose_end(g.piece, g.fwd as usize, g.slot);
                return (Ahead::Loose(end), connected || (end - SPREAD_CLEAR_M).min(full) < least - 1e-9);
            }
            Stop::Hard(_) => {}
        }
        (Ahead::Separate, false)
    }
}

// The range includes both approaches when a track is reached from both ends.
fn even_push(ranges: impl Iterator<Item = Option<(f64, f64)>>) -> Option<f64> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut first = None;
    for range in ranges {
        let (a, b) = range?;
        first.get_or_insert(a);
        lo = lo.min(a);
        hi = hi.max(b);
        if hi - lo >= EVEN_M { return None; }
    }
    first
}

pub(super) fn fit_room(room: f64, d: f64, vt: f64, full: f64, least: f64, clamp_room: bool) -> Option<(f64, f64)> {
    if room >= least - 1e-9 {
        Some((room, if room < full { geom::s_speed(room, d.abs()).min(vt) } else { vt }))
    } else if clamp_room {
        let c = room.clamp(0.0, full);
        Some((c, if c > 0.0 { geom::s_speed(c, d.abs()).min(vt) } else { vt }))
    } else {
        None
    }
}

pub(super) fn even_profile(start: f64, stop: Stop, d: f64, vt: f64, full: f64, least: f64, clamp_room: bool) -> Option<(f64, f64, f64)> {
    if let Stop::Loose(end) = stop {
        return Some((end, 0.0, vt));
    }
    let room = stop.dist() - SPREAD_CLEAR_M;
    if let Some((length, speed)) = fit_room((room - start).min(full), d, vt, full, least, false) {
        return Some((room - length, length, speed));
    }
    if !clamp_room {
        return None;
    }
    let avail = (stop.dist() - start).clamp(0.0, full);
    let speed = if avail > 0.0 { geom::s_speed(avail, d.abs()).min(vt) } else { vt };
    Some((start, avail, speed))
}

pub(super) fn is_held(p: &Push, end: usize, s: f64) -> bool {
    p.d.abs() > 1e-6
        && (p.s[0] - 1e-6..=p.s[1] + 1e-6).contains(&s)
        && if end == 0 { s > p.s[0] + 1e-6 || p.l[0] <= 0.0 } else { s < p.s[1] - 1e-6 || p.l[1] <= 0.0 }
}

impl Network {
    pub(super) fn leaves_bundle(&self, piece: u32, end: usize, count: usize) -> bool {
        count < self.edge_recs[piece as usize].recs().len() || self.parts_at(piece, end)
    }

    /// The push a track holds at `s` looking out of `end` (0 toward a, 1 toward b) where the curve back has not begun.
    pub(super) fn held_push<'a>(&self, spreads: &'a Spreads, piece: u32, end: usize, key: u8, s: f64) -> Option<(u32, &'a Push)> {
        spreads.on(piece).iter().map(|&i| &spreads.pushes[i])
            .find(|(_, p)| p.key == key && is_held(p, end, s))
            .map(|(owner, p)| (*owner, p))
    }

    /// A loose continuation can carry one station's common shift, measured looking out of the joint.
    /// Held iff every new track leaves a track holding the same push from one station, and either
    /// the new tracks part from that bundle or the push already ran in over the piece's far end.
    pub(crate) fn even_hold(&self, tracks: impl ExactSizeIterator<Item = (u32, usize, usize)> + Clone, split: Option<f64>, one_to_one: bool) -> Option<f64> {
        let spreads = self.spread_all();
        let count = tracks.len();
        // In lateral order each fan repeats its source in adjacent slots.
        let one_to_one = one_to_one && !tracks.clone().zip(tracks.clone().skip(1)).any(|(a, b)| a == b);
        let mut station = None;
        even_push(tracks.map(|(e, end, slot)| {
            let len = self.edge_len[e as usize];
            let s = split.unwrap_or(if end == 0 { 0.0 } else { len });
            let key = self.edge_recs[e as usize].recs()[slot].key;
            let (owner, push) = self.held_push(&spreads, e, end, key, s)?;
            let ran_in = if end == 1 { push.s[0] < 0.0 } else { push.s[1] > len };
            let parts = !one_to_one || split.is_some() || self.leaves_bundle(e, end, count);
            if !parts && !ran_in { return None; }
            if *station.get_or_insert(owner) != owner { return None; }
            let d = if end == 0 { -push.d } else { push.d };
            Some((d, d))
        }))
    }

    pub(super) fn on_leg(&self, push: Push, g: &Leg, side: usize, end: f64) -> Push {
        let same = g.fwd == (side == 1);
        let at = |x: f64| if same { g.chain(0.0) + (x - end) } else { g.chain(0.0) - (x - end) };
        let [a, b] = push.s.map(at);
        let key = self.edge_recs[g.piece as usize].recs()[g.slot].key;
        if same {
            Push { piece: g.piece, key, s: [a, b], ..push }
        } else {
            Push { piece: g.piece, key, s: [b, a], d: -push.d, l: [push.l[1], push.l[0]], v: [push.v[1], push.v[0]] }
        }
    }

}

impl Leg {
    pub(super) fn signed(&self, d: f64, fwd: bool) -> f64 {
        if self.fwd == fwd { d } else { -d }
    }
}

// A slot reached from both ends counts once, but both pushes must agree.
#[derive(Default)]
pub(super) struct Leaving(std::collections::HashMap<(u32, usize), (f64, f64)>);

impl Leaving {
    pub(super) fn record(&mut self, way: &Way, stop: Stop, d: f64, fwd: bool) {
        for g in way.legs.iter().filter(|g| g.leaves && g.at < stop.dist()) {
            let push = g.signed(d, fwd);
            let range = self.0.entry((g.piece, g.slot)).or_insert((push, push));
            *range = (range.0.min(push), range.1.max(push));
        }
    }

    pub(super) fn first_even(&self, net: &Network, way: &Way, stop: Stop, full: f64) -> Option<usize> {
        way.legs.iter().position(|g| {
            if !g.leaves || g.at >= stop.dist() || g.at >= full + SPREAD_CLEAR_M { return false; }
            let slots = 0..net.edge_recs[g.piece as usize].recs().len();
            even_push(slots.map(|slot| self.0.get(&(g.piece, slot)).copied())).is_some()
        })
    }
}

pub(super) struct WayClaim<'a> {
    pub(super) lane: usize,
    pub(super) side: usize,
    pub(super) dp: f64,
    pub(super) way: &'a mut WayOut,
    pub(super) stop: &'a mut Stop,
    pub(super) joint_cap: &'a mut Option<f64>,
}

impl Network {
    pub(super) fn resolve_joint_claims(&self, claims: &mut [WayClaim<'_>], leaving: &mut Leaving) {
        struct Entrant {
            claim: usize,
            arm: usize,
            leg: usize,
            prev: Leg,
            target: Leg,
            push: f64,
        }
        // The two ends of the same piece on a ring are independent approaches.
        let mut targets = std::collections::BTreeMap::new();
        for (ci, c) in claims.iter().enumerate() {
            let arms = std::iter::once(&c.way.main).chain(&c.way.branches);
            for (arm, way) in arms.enumerate() {
                let parent = c.way.arm(way.parent);
                let mut prev = parent.legs.last().unwrap();
                for (leg, g) in way.legs.iter().enumerate() {
                    if g.at >= c.stop.dist() - 1e-6 { break; }
                    if arm != 0 || leg != 0 {
                        targets.entry((g.piece, g.slot, g.fwd)).or_insert_with(Vec::new).push(Entrant {
                            claim: ci, arm, leg, prev: *prev, target: *g, push: g.signed(c.dp, c.side == 1),
                        });
                    }
                    prev = g;
                }
            }
        }
        let mut contests: Vec<_> = targets.into_values().filter(|v| v.len() > 1).collect();
        // A way cut at an earlier merge cannot win a later one.
        contests.sort_by(|a, b| {
            let first = |v: &[Entrant]| v.iter().map(|e| e.target.at).fold(f64::INFINITY, f64::min);
            first(a).total_cmp(&first(b))
        });
        for mut entries in contests {
            entries.retain(|e| e.leg < claims[e.claim].way.arm(e.arm).legs.len());
            let rank = |e: &Entrant| {
                let c = &claims[e.claim];
                (self.joint_distance(&e.prev, &e.target), e.push.abs(), c.lane, c.side)
            };
            let Some(winner) = entries.iter().min_by(|a, b| {
                let (da, pa, la, sa) = rank(a);
                let (db, pb, lb, sb) = rank(b);
                let cmp = |x: f64, y: f64| if (x - y).abs() > EVEN_M { x.total_cmp(&y) } else { std::cmp::Ordering::Equal };
                cmp(da, db).then(cmp(pa, pb)).then((la, sa).cmp(&(lb, sb)))
            }) else { continue };
            // Equal pushes need the same obstacles beyond the joint to fit the same curve.
            for e in entries.iter().filter(|e| (e.push - winner.push).abs() >= EVEN_M) {
                let c = &mut claims[e.claim];
                if c.way.cut_at_merge(e.arm, e.leg) {
                    // Contests precede the stop, so its obstacle was beyond the lost merge.
                    *c.stop = Stop::Hard(f64::INFINITY);
                    *c.joint_cap = Some(e.target.at);
                }
            }
        }
        for c in claims {
            leaving.record(&c.way.main, *c.stop, c.dp, c.side == 1);
        }
    }

    fn joint_distance(&self, prev: &Leg, next: &Leg) -> f64 {
        // The receiving rail may already have an ease onto one of the incoming tracks.
        let pos = |g: &Leg, end: bool, laid: bool| {
            let s = if end { self.edge_len[g.piece as usize] } else { 0.0 };
            let (x, y, h) = geom::pos_at(self.edge_pieces(g.piece), s);
            let key = self.edge_recs[g.piece as usize].recs()[g.slot].key;
            let off = if laid { self.track_laid_at(g.piece, key, s) } else { self.track_own(g.piece, key) };
            let o = off * self.k_at(y);
            (x - h.sin() * o, y + h.cos() * o)
        };
        let (x, y) = pos(prev, prev.fwd, false);
        let (u, v) = pos(next, !next.fwd, true);
        (x - u).hypot(y - v)
    }
}
