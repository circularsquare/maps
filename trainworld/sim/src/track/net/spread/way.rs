use super::*;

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
    parent: usize,
}

#[derive(Default)]
pub(super) struct WayOut {
    pub(super) main: Way,
    pub(super) branches: Vec<Way>,
}

impl WayOut {
    fn parent_admitted(&self, b: &Way) -> bool {
        b.parent == 0 || self.branches[b.parent - 1].admitted
    }

    /// An unpushed fork needs no margin, but the incoming curve must end by the node.
    pub(super) fn fork_limit(&mut self, covered: impl Fn(&Way) -> bool) -> f64 {
        let mut continued = vec![false; self.branches.len() + 1];
        // Parents precede children. A covered track beyond an unpushed arm cannot carry its push.
        for i in 0..self.branches.len() {
            let b = &self.branches[i];
            let admitted = self.parent_admitted(b) && covered(b);
            continued[b.parent] |= admitted;
            self.branches[i].admitted = admitted;
        }
        self.branches.iter()
            .filter(|b| !continued[b.parent] && self.parent_admitted(b))
            .map(|b| b.legs[0].at)
            .fold(f64::INFINITY, f64::min)
    }
}

#[test]
fn t6121_a_covered_child_needs_a_pushed_parent() {
    let branch = |piece, parent, at| Way {
        legs: vec![Leg { piece, slot: 0, leaves: false, from: 0.0, fwd: true, at, len: 10.0 }],
        parent,
        admitted: true,
        ..Way::default()
    };
    let mut way = WayOut {
        main: Way::default(),
        branches: vec![branch(1, 0, 10.0), branch(2, 1, 20.0), branch(3, 0, 10.0)],
    };
    assert_eq!(way.fork_limit(|b| b.legs[0].piece != 1), f64::INFINITY);
    assert_eq!(way.branches.iter().map(|b| b.admitted).collect::<Vec<_>>(), [false, false, true]);
    assert_eq!(way.fork_limit(|b| b.legs[0].piece != 2), 20.0);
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
    fn walk_legs(
        &self,
        way: &mut Way,
        allow: impl Fn(u32, usize) -> bool,
        reach: f64,
        seen: &mut std::collections::HashSet<(u32, usize)>,
        mut pending: Option<&mut Vec<Leg>>,
    ) -> Stop {
        loop {
            let g = *way.legs.last().unwrap();
            let at = g.at + g.len;
            if at >= reach { return Stop::Hard(reach); }
            let mut next = self.joined_ends(g.piece, g.fwd as usize, g.slot);
            next.retain(|&(piece, _, _)| !self.is_crossover_single(piece));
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
                if let Some(p) = pending.as_mut() {
                    p.extend(legs);
                    return Stop::Loose(at);
                }
                return Stop::Hard(at);
            }
            way.legs.extend(legs);
        }
    }

    // A station or fork added on held track must not pull the rails back to the centre.
    // A fresh station has no stored coverage, so it only claims the normal parting reach.
    pub(super) fn even_stop(&self, out: &mut WayOut, first: usize, allowed: Option<&Covered>, full: f64,
        profile: impl Fn(f64, Stop) -> Result<(f64, f64, f64), Issue>) -> Result<Stop, Issue> {
        out.main.legs.truncate(first + 1);
        out.branches.clear();
        let reach = if allowed.is_none() { out.main.legs[first].at + 4.0 * full + SPREAD_CLEAR_M } else { f64::INFINITY };
        let mut seen: std::collections::HashSet<_> = out.main.legs.iter().map(|g| (g.piece, g.slot)).collect();
        let mut pending = Vec::new();
        let allow = |piece: u32, slot: usize| allowed.is_none_or(|a| a.has_track(piece, self.edge_recs[piece as usize].recs()[slot].key));
        let stop = self.walk_legs(&mut out.main, allow, reach, &mut seen, Some(&mut pending));
        while let Some(g) = pending.pop() {
            let mut arm = Way { legs: vec![g], admitted: true, ..Way::default() };
            let end = self.walk_legs(&mut arm, allow, reach, &mut seen, Some(&mut pending));
            arm.profile = Some(profile(g.at, end)?);
            out.branches.push(arm);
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
        let way = self.way_out(e, slot, s, fwd, reach + 100.0);
        self.pushed_legs(&way.main.legs, reach, 1).map(|g| g.piece).collect()
    }

    /// A turnout's diamond can lie beyond a joint. Follow only the pushed tracks out
    /// of each fork so clearance treats both arms alike even when checking held plans.
    pub(super) fn spread_siblings(&self, pushes: &[Push]) -> impl Fn(u32, u32) -> bool {
        use std::collections::{HashMap, HashSet};
        let mut arms: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        let forks: HashSet<_> = pushes.iter().flat_map(|p| [self.edge_a[p.piece as usize], self.edge_b[p.piece as usize]])
            .filter(|&n| self.node_ports[n as usize].n >= 3).collect();
        if !forks.is_empty() {
            let pushed: HashSet<_> = pushes.iter().filter(|p| !self.is_crossover_single(p.piece))
                .filter_map(|p| self.edge_recs[p.piece as usize].slot_of(p.key).map(|s| (p.piece, s as usize))).collect();
            let mut nodes = HashMap::new();
            let mut pending = vec![];
            for n in forks {
                let pairs = nodes.entry(n).or_insert_with(|| self.node_at(n));
                for (i, x) in pairs.ends.iter().enumerate() {
                    if !pushed.contains(&(x.edge, x.slot)) { continue; }
                    let next = pairs.conn[i].iter().map(|&j| pairs.ends[j])
                        .filter(|y| y.edge != x.edge && pushed.contains(&(y.edge, y.slot)));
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

    /// Carry every push `owner` stores on each branched track's placed rail along its laid stroke,
    /// leaving placed track's stored pushes untouched.
    pub(crate) fn carried_pushes(&self, owner: u32, entries: &[crate::track::ends::BranchedSpread], runs: &[Vec<u32>]) -> Vec<Push> {
        let spreads = self.spread_all();
        let held_sum = |fe: u32, fw: usize, fslot: usize| -> Option<f64> {
            let len = self.edge_len[fe as usize];
            let s = if fw == 0 { 0.0 } else { len };
            let key = self.edge_recs[fe as usize].recs()[fslot].key;
            let (mut any, mut sum) = (false, 0.0);
            for &i in spreads.on(fe) {
                let (o, p) = &spreads.pushes[i];
                if *o == owner && p.key == key && parting::is_held(p, fw, s) {
                    any = true;
                    sum += if fw == 0 { -p.d } else { p.d };
                }
            }
            any.then_some(sum)
        };
        // A stroke end holds evenly iff every track on that piece end holds the same push from `owner`.
        let mut even_ends = std::collections::HashSet::new();
        for entry in entries {
            let (te, tw, _) = entry.to;
            if even_ends.contains(&(te, tw)) {
                continue;
            }
            let n_tracks = self.edge_recs[te as usize].recs().len();
            let mut slot_d = vec![None; n_tracks];
            for e in entries.iter().filter(|e| e.to.0 == te && e.to.1 == tw) {
                slot_d[e.to.2] = held_sum(e.from.0, e.from.1, e.from.2);
            }
            if let Some(first) = slot_d[0] {
                if slot_d.iter().all(|d| d.is_some_and(|v| (v - first).abs() < parting::EVEN_M)) {
                    even_ends.insert((te, tw));
                }
            }
        }
        let mut out = vec![];
        for entry in entries {
            let (fe, fw, fslot) = entry.from;
            let (te, tw, tslot) = entry.to;
            let fe_len = self.edge_len[fe as usize];
            let s_from = if fw == 0 { 0.0 } else { fe_len };
            let fkey = self.edge_recs[fe as usize].recs()[fslot].key;
            let pushes: Vec<&Push> = spreads.on(fe).iter().map(|&i| &spreads.pushes[i])
                .filter(|&&(o, ref p)| o == owner && p.key == fkey && push_at(p, s_from, fe_len).abs() > 1e-6)
                .map(|(_, p)| p)
                .collect();
            if pushes.is_empty() {
                continue;
            }
            let stroke: &[u32] = runs.iter().find(|r| r.contains(&te)).map_or(std::slice::from_ref(&te), |r| r.as_slice());
            let te_len = self.edge_len[te as usize];
            let fwd = tw == 0;
            let mut arm = Way {
                legs: vec![Leg { piece: te, slot: tslot, from: if fwd { 0.0 } else { te_len }, fwd, at: 0.0, len: te_len, leaves: false }],
                ..Way::default()
            };
            let mut seen = std::collections::HashSet::from([(te, tslot)]);
            let stop = self.walk_legs(&mut arm, |p, _| stroke.contains(&p), f64::INFINITY, &mut seen, None);
            let total_len = stop.dist();
            let loose = matches!(stop, Stop::Loose(_));
            let dir = if fw == 1 { 1.0 } else { -1.0 };

            for &p in &pushes {
                let mut q = *p;
                let vt = if q.v[fw] > 0.0 { q.v[fw] } else { self.v_cap(te) };
                let full = geom::s_len(q.d.abs(), vt);
                let least = geom::s_len(q.d.abs(), S_LEAST_V.min(vt));

                let reach = if parting::is_held(&q, fw, s_from) {
                    if even_ends.contains(&(te, tw)) {
                        let (hold, length, speed) = parting::even_profile(0.0, stop, q.d, vt, full, least, true).unwrap();
                        q.s[fw] = s_from + dir * hold;
                        q.l[fw] = length;
                        q.v[fw] = speed;
                        hold + length
                    } else {
                        let length = if !loose && total_len < full { total_len } else { full };
                        let speed = if length < full && length > 0.0 { geom::s_speed(length, q.d.abs()).min(vt) } else { vt };
                        q.s[fw] = s_from;
                        q.l[fw] = length;
                        q.v[fw] = speed;
                        length
                    }
                } else if (fw == 1 && s_from >= q.s[1] - 1e-6 && q.l[1] > 0.0)
                    || (fw == 0 && s_from <= q.s[0] + 1e-6 && q.l[0] > 0.0)
                {
                    let rem = (dir * (q.s[fw] - s_from) + q.l[fw]).max(0.0);
                    if rem <= 1e-6 {
                        continue;
                    }
                    if !loose && total_len < rem {
                        let cur_d = push_at(p, s_from, fe_len);
                        let speed = geom::s_speed(total_len, cur_d.abs()).min(q.v[fw]);
                        q.s = [s_from, s_from];
                        q.d = cur_d;
                        q.l = [0.0, 0.0];
                        q.l[fw] = total_len;
                        q.v[fw] = speed;
                        total_len
                    } else {
                        rem
                    }
                } else {
                    // Branch heads back toward the platform from a point on the opposite S-curve.
                    let cur_d = push_at(p, s_from, fe_len);
                    let cur_full = geom::s_len(cur_d.abs(), vt);
                    let length = if !loose && total_len < cur_full { total_len } else { cur_full };
                    let speed = if length < cur_full && length > 0.0 { geom::s_speed(length, cur_d.abs()).min(vt) } else { vt };
                    q.s = [s_from, s_from];
                    q.d = cur_d;
                    q.l = [0.0, 0.0];
                    q.l[fw] = length;
                    q.v = [vt, vt];
                    q.v[fw] = speed;
                    length
                };
                for g in self.pushed_legs(&arm.legs, reach, 0) {
                    out.push(self.on_leg(q, g, fw, s_from));
                }
            }
        }
        out
    }

    /// T-4940 / T-5169: the way out along track `slot` of piece `e` from chainage `s`, toward its b end (`fwd`) or its
    /// a end, piece after piece through the nodes the track carries on through (`track_step`: past crossovers; past
    /// turnouts too on legacy load), for `reach` m.
    /// Branches share the distance from the platform so the same S meets every outgoing rail at the node.
    pub(super) fn way_out(&self, e: u32, slot: usize, s: f64, fwd: bool, reach: f64) -> WayOut {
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
            way.legs.push(Leg { piece: p, slot, from, fwd, at, len, leaves });
            at += len;
            if at < reach {
                let end = fwd as usize;
                if let Some((o, which, s)) = self.track_step(p, end, slot, through).filter(|&(o, _, t)| visited.insert((o, t))) {
                    leaves = self.leaves_bundle(p, end, self.edge_recs[o as usize].recs().len());
                    // Platforms can extend across an inline joint into the next piece.
                    let over = if fwd { from - self.edge_len[p as usize] } else { -from }.max(0.0);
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
                            if !self.is_crossover_single(x.edge) && visited.insert((x.edge, x.slot)) {
                                pending.push((x.edge, x.slot, x.w == 0, at, current));
                                way.ended = false;
                            }
                        }
                    }
                }
            }
            let Some((next, track, forward, dist, parent)) = pending.pop() else { return out };
            (p, slot, fwd, at) = (next, track, forward, dist);
            from = if fwd { 0.0 } else { self.edge_len[p as usize] };
            leaves = false;
            out.branches.push(Way { parent, admitted: true, ..Way::default() });
            current = out.branches.len();
            way = out.branches.last_mut().unwrap();
        }
    }
}
