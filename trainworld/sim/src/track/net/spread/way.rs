use super::*;
use crate::track::ends::LaidEnds;

/// T-4940: one piece along a moved track's way out from its platforms, through plain joints where the track carries on
/// (`Network::way_out`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Leg {
    pub(super) leaves: bool,
    pub(super) piece: u32,
    pub(super) slot: usize,
    /// Chainage where the way enters the piece (the platforms' end on the first).
    from: f64,
    /// The way runs toward the piece's b end.
    pub(super) fwd: bool,
    /// Metres of the way before this piece.
    pub(super) at: f64,
    /// Metres of the way on this piece.
    pub(super) len: f64,
}

#[derive(Default)]
pub(super) struct Way {
    pub(super) legs: Vec<Leg>,
    pub(super) ended: bool,
    pub(super) admitted: bool,
    // Beyond a held fork each arm has its own return, independent of its siblings.
    pub(super) profile: Option<(f64, f64, f64)>,
    // Index in main followed by branches, so a nested fork can cap its own incoming way.
    pub(super) parent: usize,
}

impl Way {
    fn end(&self) -> f64 {
        self.legs.last().map_or(0.0, |g| g.at + g.len)
    }
}

#[derive(Default)]
pub(super) struct WayOut {
    pub(super) main: Way,
    pub(super) branches: Vec<Way>,
}

impl WayOut {
    pub(super) fn arm(&self, index: usize) -> &Way {
        if index == 0 { &self.main } else { &self.branches[index - 1] }
    }

    pub(super) fn cut_at_merge(&mut self, index: usize, leg: usize) -> bool {
        let arm = if index == 0 { &mut self.main } else { &mut self.branches[index - 1] };
        arm.legs.truncate(leg);
        arm.ended = false;
        let end = arm.end();
        // Children start beyond their parent's last leg, or partway along one. Keep their indices stable for later contests.
        for i in 0..self.branches.len() {
            let parent = self.branches[i].parent;
            if parent == index && self.branches[i].legs.first().is_some_and(|g| g.at >= end) || self.arm(parent).legs.is_empty() {
                self.branches[i].legs.clear();
            }
            if self.branches[i].legs.is_empty() {
                self.branches[i].admitted = false;
            }
        }
        // A trailing merge is a fork with just one continuation in a normal walk.
        index == 0 || (leg == 0 && self.branches[index - 1].parent == 0
            && self.branches.iter().all(|b| b.parent != 0 || b.legs.is_empty()))
    }

    fn parent_admitted(&self, b: &Way) -> bool {
        b.parent == 0 || self.branches[b.parent - 1].admitted
    }

    /// An unpushed fork needs no margin, but the incoming curve must end by the node.
    pub(super) fn fork_limit(&mut self, covered: impl Fn(&Way) -> bool) -> f64 {
        let mut continued = vec![false; self.branches.len() + 1];
        // Parents precede children. A covered track beyond an unpushed arm cannot carry its push.
        for i in 0..self.branches.len() {
            let b = &self.branches[i];
            if b.legs.is_empty() { continue; }
            let admitted = self.parent_admitted(b) && covered(b);
            // (a track runs on past a planned branch partway along it)
            continued[b.parent] |= admitted || self.arm(b.parent).end() > b.legs[0].at;
            self.branches[i].admitted = admitted;
        }
        self.branches.iter()
            .filter(|b| !b.legs.is_empty() && !continued[b.parent] && self.parent_admitted(b))
            .map(|b| b.legs[0].at)
            .fold(f64::INFINITY, f64::min)
    }
}

#[test]
fn t6570_lost_merge_caps_only_the_last_continuation() {
    use crate::track::tests::{edge, edge_with, node, world};
    use crate::track::tracks::Tracks;
    let mut w = world();
    let [a, j, b] = [0.0, 1000.0, 2000.0].map(|x| node(&mut w, x, 0.0, 0));
    let wide = edge_with(&mut w, a, j, &[], 0, Tracks::new(4), true).unwrap();
    let narrow = edge(&mut w, j, b, &[], 0).unwrap();
    let approach = |slot| Leg { piece: wide, slot, leaves: false, from: 972.0, fwd: true, at: 0.0, len: 28.0 };
    let target = Leg { piece: narrow, slot: 0, leaves: false, from: 0.0, fwd: true, at: 28.0, len: 1000.0 };
    let arm = |legs| Way { legs, admitted: true, ..Way::default() };
    for (main, sibling) in [(true, false), (false, false), (false, true)] {
        let mut straight = WayOut { main: arm(vec![approach(1)]), branches: vec![arm(vec![target])] };
        let mut outer = WayOut { main: arm(vec![approach(0)]), branches: vec![] };
        if main {
            outer.main.legs.push(target);
        } else {
            outer.branches.push(arm(vec![target]));
        }
        if sibling {
            outer.branches.push(arm(vec![Leg { slot: 1, ..target }]));
        }
        // Legacy walks can carry the main through a merge up to the next platform.
        let mut stop = if main {
            Stop::Station { dist: 38.0, node: b, piece: narrow, key: 0, span: [10.0, 210.0] }
        } else { Stop::Hard(f64::INFINITY) };
        let mut cap = None;
        w.net.resolve_joint_claims(&mut [
            parting::WayClaim { lane: 0, side: 1, dp: 6.0, way: &mut outer, stop: &mut stop, joint_cap: &mut cap },
            parting::WayClaim { lane: 1, side: 1, dp: 0.0, way: &mut straight, stop: &mut Stop::Hard(f64::INFINITY), joint_cap: &mut None },
        ], &mut parting::Leaving::default());
        assert_eq!(cap, (!sibling).then_some(28.0));
        assert_eq!(stop.dist(), f64::INFINITY, "the removed platform cannot shorten the curve");
        assert_eq!(outer.main.legs.len(), 1);
        assert_eq!(outer.branches.iter().filter(|b| b.admitted).count(), usize::from(sibling));
        assert!(straight.branches[0].admitted);
    }
}

impl Leg {
    /// The piece's chainage `w` m along the way (the platforms' end is 0).
    pub(super) fn chain(&self, w: f64) -> f64 {
        if self.fwd { self.from + (w - self.at) } else { self.from - (w - self.at) }
    }
    /// How far along the way chainage `y` of the piece is.
    pub(super) fn along(&self, y: f64) -> f64 {
        self.at + if self.fwd { y - self.from } else { self.from - y }
    }
    /// The chainage of the piece the way covers, low to high.
    pub(super) fn span(&self) -> (f64, f64) {
        if self.fwd { (self.from, self.from + self.len) } else { (self.from - self.len, self.from) }
    }
}

impl Network {
    /// The planned branches that leave a way partway along `g`, each with how far along the way: Construct makes a joint there.
    fn arms_partway(&self, g: Leg) -> Vec<(f64, (u32, usize, usize))> {
        let (lo, hi) = g.span();
        let here = (g.piece, g.fwd as usize, g.slot);
        let cuts = self.edge_recs[g.piece as usize].blueprint_nodes().iter().filter(|b| b.chainage() > lo && b.chainage() < hi);
        cuts.flat_map(|b| {
            let pairs = self.node_at(b.node);
            let from = pairs.ends.iter().position(|x| (x.edge, x.w, x.slot) == here);
            let arms: Vec<_> = from.into_iter().flat_map(|i| &pairs.conn[i]).map(|&j| &pairs.ends[j]).map(|x| (x.edge, x.w, x.slot))
                .filter(|&x| x.0 != g.piece && !self.is_crossover_single(x.0) && !self.shift_at(b.node, here, x)).collect();
            arms.into_iter().map(move |x| (g.along(b.chainage()), x))
        }).collect()
    }

    fn walk_legs(
        &self,
        way: &mut Way,
        allow: impl Fn(u32, usize) -> bool,
        other_hit: impl Fn(&Leg) -> Option<Stop>,
        reach: f64,
        seen: &mut std::collections::HashSet<(u32, usize)>,
        pending: &mut Vec<Leg>,
    ) -> Stop {
        loop {
            let g = *way.legs.last().unwrap();
            if let Some(hit) = other_hit(&g) {
                if hit.dist() <= reach {
                    way.legs.last_mut().unwrap().len = (hit.dist() - g.at).max(0.0);
                    return hit;
                }
            }
            for (at, (piece, which, slot)) in self.arms_partway(g) {
                if at < reach && allow(piece, slot) && seen.insert((piece, slot)) {
                    let len = self.edge_len[piece as usize];
                    pending.push(Leg { piece, slot, fwd: which == 0, from: if which == 0 { 0.0 } else { len }, at, len, leaves: false });
                }
            }
            let at = g.at + g.len;
            if at >= reach { return Stop::Hard(reach); }
            let mut next = self.joined_ends(g.piece, g.fwd as usize, g.slot);
            next.retain(|&x| !self.is_crossover_single(x.0) && !self.holds_own_shift((g.piece, g.fwd as usize, g.slot), x));
            let loose = next.is_empty();
            next.retain(|&(piece, _, slot)| allow(piece, slot));
            if next.is_empty() {
                return if loose { Stop::Loose(at) } else { Stop::Hard(at) };
            }
            let fork = next.len() > 1;
            next.retain(|&(piece, _, slot)| seen.insert((piece, slot)));
            let legs = next.into_iter().map(|(piece, which, slot)| {
                let len = self.edge_len[piece as usize];
                Leg { piece, slot, fwd: which == 0, from: if which == 0 { 0.0 } else { len }, at, len, leaves: false }
            });
            if fork || legs.len() == 0 {
                pending.extend(legs);
                return Stop::Loose(at);
            }
            way.legs.extend(legs);
        }
    }

    // A station or fork added on held track must not pull the rails back to the centre.
    // A fresh station has no stored coverage, so it only claims the normal parting reach.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn even_stop(&self, out: &mut WayOut, first: usize, allowed: Option<&Covered>, full: f64,
        nodes: &[u32], dp: f64, fwd: bool,
        profile: impl Fn(f64, Stop) -> Result<(f64, f64, f64), Issue>) -> Result<Stop, Issue> {
        out.main.legs.truncate(first + 1);
        out.branches.clear();
        let spreads = self.spread_all();
        // Ignore pushes from stations already running where this walk starts (through-pushes).
        let g0 = out.main.legs[first];
        let g0_len = self.edge_len[g0.piece as usize];
        let through_owners: std::collections::HashSet<u32> = spreads.on(g0.piece).iter()
            .filter_map(|&i| {
                let (owner, p) = &spreads.pushes[i];
                (!nodes.contains(owner) && push_at(p, g0.from, g0_len).out() > 1e-6).then_some(*owner)
            })
            .collect();
        // Check all slots of `g.piece` so tracks leaving together share one stop.
        // A non-matching push ahead that leaves no room for a full curve never refuses or slows: hold past it.
        let other_hit = |g: &Leg, start: f64| -> Option<Stop> {
            let recs = self.edge_recs[g.piece as usize].recs();
            let len = self.edge_len[g.piece as usize];
            let want_d = g.signed(dp, fwd);
            let mut slot_hits: Vec<Option<(f64, bool)>> = Vec::with_capacity(recs.len());
            let mut min_at = f64::INFINITY;
            for r in recs {
                let mut best: Option<(f64, bool)> = None;
                for &i in spreads.on(g.piece) {
                    let (owner, p) = &spreads.pushes[i];
                    if nodes.contains(owner) || through_owners.contains(owner) || p.key != r.key || p.d.out() <= 1e-6 {
                        continue;
                    }
                    let [a, b] = p.held(len);
                    let (lo, hi) = (a - p.l[0], b + p.l[1]);
                    let (hit_s, same_held) = if g.fwd {
                        if hi <= g.from + 1e-6 || lo >= g.from + g.len - 1e-6 { continue; }
                        let s = lo.max(g.from);
                        (s, (p.d.own_line_m() - want_d).abs() < parting::EVEN_M && parting::is_held(p, 0, s, len))
                    } else {
                        if lo >= g.from - 1e-6 || hi <= g.from - g.len + 1e-6 { continue; }
                        let s = hi.min(g.from);
                        (s, (p.d.own_line_m() - want_d).abs() < parting::EVEN_M && parting::is_held(p, 1, s, len))
                    };
                    let at = g.along(hit_s);
                    if best.is_none_or(|(b, _)| at < b) {
                        best = Some((at, same_held));
                    }
                }
                if let Some((at, _)) = best {
                    min_at = min_at.min(at);
                }
                slot_hits.push(best);
            }
            if !min_at.is_finite() {
                return None;
            }
            let all_same_held = slot_hits.iter().all(|h| h.is_some_and(|(at, sh)| sh && (at - min_at).abs() < 1e-3));
            if all_same_held {
                Some(Stop::Loose(min_at))
            } else if min_at - SPREAD_OPEN_CLEAR_M - start >= full - 1e-9 {
                Some(Stop::Hard(min_at))
            } else {
                None
            }
        };
        let reach = if allowed.is_none() { out.main.legs[first].at + 4.0 * full + SPREAD_OPEN_CLEAR_M } else { f64::INFINITY };
        let mut seen: std::collections::HashSet<_> = out.main.legs.iter().map(|g| (g.piece, g.slot)).collect();
        let mut pending = Vec::new();
        let allow = |piece: u32, slot: usize| allowed.is_none_or(|a| a.has_track(piece, self.edge_recs[piece as usize].recs()[slot].key));
        let stop = self.walk_legs(&mut out.main, allow, |g| other_hit(g, 0.0), reach, &mut seen, &mut pending);
        while let Some(g) = pending.pop() {
            let start = g.at;
            let mut arm = Way { legs: vec![g], admitted: true, ..Way::default() };
            let end = self.walk_legs(&mut arm, allow, |leg| other_hit(leg, start), reach, &mut seen, &mut pending);
            let fit = profile(start, end);
            arm.profile = fit.as_ref().ok().copied();
            out.branches.push(arm);
            fit?;
        }
        Ok(stop)
    }

    /// The legs after any already emitted that a push moving its track `reach` m beyond the platforms' end runs on
    /// into: each whose piece the moved stretch enters, so one the platforms themselves run onto (entered before the
    /// way starts, across an inline node) even with no S beyond (T-5418).
    pub(super) fn pushed_legs<'a>(&'a self, way: &'a [Leg], reach: f64, skip: usize) -> impl Iterator<Item = &'a Leg> {
        way.iter().skip(skip).filter(move |g| g.along(if g.fwd { 0.0 } else { self.edge_len[g.piece as usize] }) < reach)
    }

    /// The pieces `pushed_legs` gives on the way out from `s` along track `slot` of `e`, to test it.
    #[cfg(test)]
    pub(crate) fn pushed_pieces(&self, e: u32, slot: usize, s: f64, fwd: bool, reach: f64) -> Vec<u32> {
        let way = self.way_out(e, slot, s, fwd, reach + 100.0, None);
        self.pushed_legs(&way.main.legs, reach, 1).map(|g| g.piece).collect()
    }

    /// A turnout's diamond can lie beyond a joint. An arm with its own shift still belongs to the fork even though the push
    /// stops there: one it stores, or one Construct lays at its end because the track it leaves is pushed there.
    pub(super) fn spread_siblings(&self, pushes: &[Push]) -> impl Fn(u32, u32) -> bool {
        use std::collections::{HashMap, HashSet};
        let mut arms: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        let forks: HashSet<_> = pushes.iter().flat_map(|p| self.piece_nodes(p.piece))
            .filter(|&n| self.port_count(n) >= 3).collect();
        if !forks.is_empty() {
            let pushed: HashSet<_> = pushes.iter().filter(|p| !self.is_crossover_single(p.piece))
                .filter_map(|p| self.edge_recs[p.piece as usize].slot_of(p.key).map(|s| (p.piece, s as usize))).collect();
            let mut nodes = HashMap::new();
            let mut pending = vec![];
            for n in forks {
                let pairs = nodes.entry(n).or_insert_with(|| self.node_at(n));
                for (i, x) in pairs.ends.iter().enumerate() {
                    if !pushed.contains(&(x.edge, x.slot)) { continue; }
                    let (key, s, len) = (self.edge_recs[x.edge as usize].recs()[x.slot].key, self.port_s(n, x.edge << 1 | x.w as u32), self.edge_len[x.edge as usize]);
                    let moves = pushes.iter().any(|p| (p.piece, p.key) == (x.edge, key) && push_at(p, s, len).out() > crate::track::ends::MEET_M);
                    let next = pairs.conn[i].iter().map(|&j| pairs.ends[j])
                        .filter(|y| pushed.contains(&(y.edge, y.slot))
                            || !self.is_crossover_single(y.edge) && (moves || self.shift_at(n, (x.edge, x.w, x.slot), (y.edge, y.w, y.slot))));
                    let mut probe = next.clone();
                    if let Some(first) = probe.next() {
                        if probe.any(|y| y.edge != first.edge) {
                            pending.extend(next.map(|y| (n, y.edge, y)));
                        }
                    }
                }
            }
            let mut seen = HashSet::new();
            while let Some((fork, arm, x)) = pending.pop() {
                if !seen.insert((fork, arm, x.edge, x.w, x.slot)) { continue; }
                let labels = arms.entry(x.edge).or_default();
                if !labels.contains(&(fork, arm)) {
                    labels.push((fork, arm));
                }
                let w = 1 - x.w;
                let n = self.end_node(x.edge, w as u32);
                let pairs = nodes.entry(n).or_insert_with(|| self.node_at(n));
                if let Some(i) = pairs.ends.iter().position(|y| (y.edge, y.w, y.slot) == (x.edge, w, x.slot)) {
                    pending.extend(pairs.conn[i].iter().map(|&j| pairs.ends[j])
                        .filter(|y| pushed.contains(&(y.edge, y.slot))).map(|y| (fork, arm, y)));
                }
            }
        }
        move |e, f| {
            let Some(left) = arms.get(&e) else { return false };
            let Some(right) = arms.get(&f) else { return false };
            left.iter().any(|(n, a)| right.iter().any(|(m, b)| n == m && a != b))
        }
    }

    pub(crate) fn holds_own_shift(&self, a: (u32, usize, usize), b: (u32, usize, usize)) -> bool {
        self.shift_at(self.end_node(a.0, a.1 as u32), a, b)
    }

    /// Under a platform the push owns the entire shift. Only the end entered by the walk
    /// should lose its copy, including on tracks pushed beside the platform tracks.
    /// `planned`: under its planned sides too.
    pub(crate) fn covered_shift_ends(&self, n: u32, planned: bool) -> LaidEnds {
        let mut laid = LaidEnds::default();
        let Some((e, mid)) = self.anchor_of(n) else { return laid };
        let mut keys = self.anchor_keys(n, e);
        keys.retain(|&k| self.node_platforms(n).any(|(_, p)| matches!(p.at(),
            Some(PlatformAt::On { piece, key, face, .. }) if piece == e && key == k && (planned || face_laid(face)))));
        if keys.is_empty() { return laid; }
        let half = self.platform_len(n) as f64 / 2.0;
        let Some(sides) = self.platform_walk_from(e, mid, &keys, half, self.over_crossovers(n)) else { return laid };
        for (side, walk) in sides.into_iter().enumerate() {
            // Until tracks part, every key has the same chain and shifts the same group of rails.
            let chains = if walk.split.is_some() { keys.len() } else { 1 };
            for key in keys.iter().take(chains) {
                let (mut piece, mut end) = (e, side);
                let mut carry = std::collections::HashMap::new();
                for hop in walk.hops.iter().filter(|h| h.own.contains(key)).map(Some).chain([None]) {
                    if hop.is_none() && carry.is_empty() {
                        break;
                    }
                    let node = self.end_node(piece, end as u32);
                    let group: Vec<_> = self.joined_at(node).into_iter().filter_map(|(a, b)| {
                        let (near, far) = if a.0 == piece { (a, b) } else { (b, a) };
                        if (near.0, near.1) != (piece, end) || !hop.map_or_else(
                            || carry.contains_key(&near.2), |h| (far.0, far.1) == (h.piece, h.end as usize)
                        ) {
                            return None;
                        }
                        let gap = self.laid_gap(node, near, far) + carry.get(&near.2).copied().unwrap_or(0.0);
                        Some((far, gap))
                    }).collect();
                    carry.clear();
                    // A copied shift can narrow the gap between rails even where one rail already meets.
                    if group.iter().any(|(_, gap)| gap.abs() > crate::track::ends::MEET_M) {
                        for (far, gap) in group {
                            let key = self.edge_recs[far.0 as usize].recs()[far.2].key;
                            let by = if far.1 == 0 { -gap } else { gap };
                            laid.moves.push((far.0 << 1 | far.1 as u32, key, LineOff::left(by)));
                            let len = self.edge_len[far.0 as usize];
                            if hop.is_some_and(|h| h.covered + len <= half) {
                                // A flat piece carries its new entry offset, even if its old ends differed.
                                let diff = self.track_laid_at(far.0, key, 0.0).gap(self.track_laid_at(far.0, key, len));
                                let carried = gap - diff;
                                if carried.abs() > crate::track::ends::MEET_M {
                                    carry.insert(far.2, carried);
                                }
                            }
                        }
                    }
                    let Some(hop) = hop else { break };
                    (piece, end) = (hop.piece, 1 - hop.end as usize);
                }
            }
        }
        laid
    }

    fn shift_at(&self, n: u32, a: (u32, usize, usize), b: (u32, usize, usize)) -> bool {
        self.laid_gap(n, a, b).abs() > crate::track::ends::MEET_M
    }

    fn laid_gap(&self, n: u32, a: (u32, usize, usize), b: (u32, usize, usize)) -> f64 {
        let past = |(piece, end, slot): (u32, usize, usize)| {
            let (key, c) = (self.edge_recs[piece as usize].recs()[slot].key, piece << 1 | end as u32);
            self.place_past(n, c, self.track_laid_at(piece, key, self.port_s(n, c)))
        };
        -(past(a) + past(b))
    }

    /// T-4940 / T-5169: the way out along track `slot` of piece `e` from chainage `s`, toward its b end (`fwd`) or its
    /// a end, piece after piece through the nodes the track carries on through (`track_step`: past crossovers; past
    /// turnouts too on legacy load), for `reach` m.
    /// Branches share the distance from the platform so the same S meets every outgoing rail at the node.
    pub(super) fn way_out(&self, e: u32, slot: usize, s: f64, fwd: bool, reach: f64, beside: Option<&Beside>) -> WayOut {
        let movable = |piece: u32, slot: usize| beside.is_none_or(|b| b.tracks.has_track(piece, self.edge_recs[piece as usize].recs()[slot].key));
        let mut out = WayOut::default();
        let mut way = &mut out.main;
        let mut pending = vec![];
        let mut current = 0;
        // A fork can reach several slots on one piece. Reserve each track once, even in a loop.
        let mut visited = std::collections::HashSet::from([(e, slot)]);
        let mut leaves = false;
        let (mut p, mut slot, mut from, mut fwd, mut at) = (e, slot, s, fwd, 0.0);
        let through = if !self.spreads_known { Through::PastTurnout } else { Through::PastCrossover };
        loop {
            let len = if fwd { self.edge_len[p as usize] - from } else { from }.max(0.0);
            let leg = Leg { piece: p, slot, from, fwd, at, len, leaves };
            way.legs.push(leg);
            for (at, (piece, which, slot)) in self.arms_partway(leg) {
                if at < reach && movable(piece, slot) && visited.insert((piece, slot)) {
                    pending.push((piece, slot, which == 0, if which == 0 { 0.0 } else { self.edge_len[piece as usize] }, at, current));
                }
            }
            at += len;
            if at < reach {
                let end = fwd as usize;
                let here = (p, end, slot);
                let over = if fwd { from - self.edge_len[p as usize] } else { -from }.max(0.0);
                if let Some((o, which, s)) = self.track_step(p, end, slot, through)
                    .filter(|&x| movable(x.0, x.2) && !self.holds_own_shift(here, x) && visited.insert((x.0, x.2)))
                {
                    leaves = self.leaves_bundle(p, end, self.edge_recs[o as usize].recs().len());
                    (p, slot, fwd) = (o, s, which == 0);
                    from = if fwd { over } else { self.edge_len[o as usize] - over };
                    continue;
                }
                let n = self.end_node(p, end as u32);
                way.ended = true;
                if self.platform_len(n) == 0 && !self.is_loose_end(p, end, slot) {
                    let pairs = self.node_at(n);
                    if let Some(i) = pairs.ends.iter().position(|x| (x.edge, x.w, x.slot) == (p, end, slot)) {
                        for &j in &pairs.conn[i] {
                            let x = &pairs.ends[j];
                            if movable(x.edge, x.slot) && !self.is_crossover_single(x.edge) && !self.holds_own_shift(here, (x.edge, x.w, x.slot)) && visited.insert((x.edge, x.slot)) {
                                pending.push((x.edge, x.slot, x.w == 0, self.port_s(n, x.edge << 1 | x.w as u32), at, current));
                                way.ended = false;
                            }
                        }
                    }
                }
            }
            let Some((next, track, forward, start, dist, parent)) = pending.pop() else { return out };
            (p, slot, fwd, at) = (next, track, forward, dist);
            from = start;
            leaves = false;
            out.branches.push(Way { parent, admitted: true, ..Way::default() });
            current = out.branches.len();
            way = out.branches.last_mut().unwrap();
        }
    }
}
