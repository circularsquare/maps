//! The joint where tracks of opposite directions meet and stop a line, looked for over `cycle::Pass`.

use super::*;
use crate::track::runs::stand_on;

/// Where tracks of opposite directions meet and alone keep a trip from its next stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpposedJoint {
    /// The hop it stops: from `CycleRuns::runs[run][stop]` to the stop after it. The joint may be on an earlier one.
    pub run: usize,
    pub stop: usize,
    /// The entry a train arrives at the joint on.
    pub into: PathEntry,
}

impl CycleInput {
    /// The opposed joint that alone stops live line `l`, were it to run `runs`.
    pub fn opposed_joint<'v>(net: &Network, l: u32, runs: &Runs, view: impl LineTrack<'v>) -> Option<OpposedJoint> {
        let d = net.line_data(l)?;
        let inp = Self::of(net, l, &LineData { circuit: d.circuit.with_runs(net, runs.clone()), ..d }, view)?;
        net.opposed_joint(&inp.runs())
    }
}

impl Network {
    /// `CycleInput::opposed_joint` of `c`, its loops looked at as `route_reach` does. None too past `OPPOSED_JOINT_MAX`
    /// states in all.
    fn opposed_joint(&self, c: &CycleRuns) -> Option<OpposedJoint> {
        let e = self.shunt_m(&c.runs);
        let starts = self.cycle_starts(*c.runs[0].first()?);
        let (trips, kinds) = trips(c);
        let mut left = OPPOSED_JOINT_MAX;
        let found = HopBounds::with(self, |bounds| {
            let mut deepest: Option<(Pass, Vec<Vec<At>>)> = None;
            for &circle in kinds {
                let pass = Pass::new(self, &trips[0], CYCLE_SETTLE_MAX, e, true, false, circle, &[], &[], bounds)?;
                let out = pass.set_out(&starts, &mut left)?;
                if deepest.as_ref().is_none_or(|(_, was)| out.len() > was.len()) {
                    deepest = Some((pass, out));
                }
            }
            let (pass, out) = deepest?;
            let into = pass.joint_before(&out, &mut left)?;
            let stops = pass.stop_layers();
            let run = pass.run(stops[out.len() - 1]);
            let stop = stops[..out.len() - 1].iter().filter(|&&k| pass.run(k) == run).count();
            Some(OpposedJoint { run, stop, into })
        });
        #[cfg(test)]
        SEARCH_COUNTS.with(|counts| {
            let (settled, stopped, proposals, most) = counts.get();
            counts.set((settled + OPPOSED_JOINT_MAX - left, stopped, proposals, most));
        });
        found
    }
}

impl Pass<'_> {
    /// The trains setting out on each hop of the trip, up to the first hop none of them gets to the end of. None where
    /// every stop is reached, or `left` runs out. Waypoints are left out.
    fn set_out(&self, starts: &[PathEntry], left: &mut usize) -> Option<Vec<Vec<At>>> {
        let mut out = vec![starts.iter().filter(|p| !self.barred(**p)).map(|&p| At::turned(self.net, p)).collect::<Vec<At>>()];
        for k in self.stop_layers() {
            let mut open = out[out.len() - 1].clone();
            let mut seen: HashSet<At> = open.iter().copied().collect();
            let mut there = vec![];
            while let Some(at) = open.pop() {
                *left = left.checked_sub(1)?;
                if !at.stands && at.way != Way::Owes && self.stops(at.p, self.layers[k]).is_some() {
                    there.push(At::stops(at.p));
                    continue;
                }
                let mut successors = self.successors.borrow_mut();
                open.extend(self.hop_steps(successors.entry(at.p).or_default(), at, k, None).into_iter().filter(|&to| seen.insert(to)));
            }
            if there.is_empty() {
                return Some(out);
            }
            there.sort_unstable();
            there.dedup();
            out.push(there);
        }
        None
    }

    /// The tracks a train arriving on `p`, with no way on across its node, is joined to there and can't run onto because
    /// they run only the other way. A crossover's ends are no such joint.
    fn opposed(&self, p: PathEntry) -> Vec<PathEntry> {
        let net = self.net;
        // (at a planned branch a train runs through on its own track)
        if net.track_of(p).is_none() || net.bp_through_from(p).next().is_some() || net.is_crossover_single(path_edge(p)) {
            return vec![];
        }
        let mut on = net.joined_ahead(p);
        on.retain(|&q| net.track_of(q).is_none() && !self.barred(q) && !net.is_crossover_single(path_edge(q)));
        on
    }

    /// Whether `q`, run against its track's arrows, ends at a platform of that track at the stop of `layer`.
    fn ends_at(&self, q: PathEntry, layer: Layer) -> bool {
        let Layer::Stop { stand, .. } = layer else { return false };
        let net = self.net;
        // (the platform's own side is the one trains arrive by the other way)
        net.piece_tracks(path_edge(q)).find(|&t| net.track(t).key == path_key(q)).is_some_and(|t| {
            (0..2).any(|side| stand_on(net, &stand, net.path_nodes(q).1, side, t).is_some())
        })
    }

    /// The opposed joint (`opposed`) that alone keeps the trains of `out` (`set_out`) from the stop they can't reach, as the
    /// entry arriving at it: the first on the way there over the fewest such joints, then the fewest metres against the
    /// arrows, then the lower node. The way runs over joints, and against the arrows past one, on a single hop: the last,
    /// or failing that the latest that has one. None where there is none, or `left` runs out.
    fn joint_before(&self, out: &[Vec<At>], left: &mut usize) -> Option<PathEntry> {
        let stops = self.stop_layers();
        let last = out.len() - 1;
        // Turning back at a run's end, only the way out counts: a joint before it would hide a missing crossover.
        let turning = last > 0 && stops[last - 1] == self.k0;
        for hop in (if turning { last } else { 0 }..=last).rev() {
            if let Some(joint) = self.joint_on(&out[hop], &stops, hop, last, left)? {
                return Some(joint);
            }
        }
        None
    }

    /// `joint_before` with its joints on hop `hop` of `stops`, for trains setting out at `from`; `Some(None)` where that
    /// hop has none.
    fn joint_on(&self, from: &[At], stops: &[usize], hop: usize, last: usize, left: &mut usize) -> Option<Option<PathEntry>> {
        /// The hop a train is on, where, and whether it runs against the arrows.
        type On = (usize, At, bool);
        /// Joints passed, metres against the arrows (bits), and the first joint's node and arriving entry.
        type Way = (u32, u64, Option<(u32, PathEntry)>);
        let net = self.net;
        let mut best: HashMap<On, Way> = HashMap::new();
        let mut open = BinaryHeap::new();
        let push = |best: &mut HashMap<On, Way>, open: &mut BinaryHeap<_>, on: On, way: Way| {
            if best.get(&on).is_none_or(|was| way < *was) {
                best.insert(on, way);
                open.push(std::cmp::Reverse((way, on)));
            }
        };
        for &at in from {
            push(&mut best, &mut open, (hop, at, false), (0, 0, None));
        }
        while let Some(std::cmp::Reverse((way, on))) = open.pop() {
            if best[&on] != way {
                continue;
            }
            *left = left.checked_sub(1)?;
            let (h, at, against) = on;
            let At { p, stands, .. } = at;
            let layer = self.layers[stops[h]];
            if !stands && if against { self.ends_at(p, layer) } else { self.stops(p, layer).is_some() } {
                if let Some((_, joint)) = way.2 {
                    if h == last {
                        return Some(Some(joint));
                    }
                    if !against {
                        push(&mut best, &mut open, (h + 1, At::stops(p), false), way);
                    }
                }
                continue;
            }
            let run_on = |q: PathEntry| {
                let against = net.track_of(q).is_none();
                let m = f64::from_bits(way.1) + if against { net.entry_len(q) } else { 0.0 };
                ((h, At::turned(net, q), against), (way.0, m.to_bits(), way.2))
            };
            if against {
                for (on, way) in net.joined_ahead(p).into_iter().filter(|&q| !self.barred(q)).map(run_on) {
                    push(&mut best, &mut open, on, way);
                }
                continue;
            }
            let mut successors = self.successors.borrow_mut();
            let parts = successors.entry(p).or_default();
            if h > hop {
                for at in self.hop_steps(parts, at, stops[h], None) {
                    push(&mut best, &mut open, (h, at, false), way);
                }
                continue;
            }
            let mut steps = self.next(parts, At { from_shunt: false, ..at }, stands.then_some(0.0), None, None);
            drop(successors);
            // (the arrows ahead aren't what stops a train that must turn back at its stop)
            if self.must_turn(at, stops[h]) {
                steps.retain(|x| x.leaves == Leaves::Back);
            } else if steps.iter().all(|x| x.leaves == Leaves::Back) {
                for (on, (joints, m, first)) in self.opposed(p).into_iter().map(run_on) {
                    push(&mut best, &mut open, on, (joints + 1, m, first.or(Some((net.path_nodes(p).1, p)))));
                }
            }
            for x in steps {
                push(&mut best, &mut open, (h, x.at(), false), way);
            }
        }
        Some(None)
    }
}
