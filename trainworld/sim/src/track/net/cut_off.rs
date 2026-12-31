//! Whether trains can come round at all: a line's whole trip, and from one station back to it by way of the line's stops.
//! Asked without pricing a route.

use super::*;
use crate::track::runs::{stand_at, RunStop, Stand};

impl Network {
    /// How far `c`'s cycle search reaches on existing track (T-7199). Loops search lap 0 only in each mode
    /// `c.lap` allows, keeping the deeper failure; either closing gives `Reach::Closes`.
    pub fn route_reach(&self, c: &CycleRuns, left: &mut usize) -> Option<Reach> {
        let free = c.unlisted();
        let c = &CycleRuns { exact: free.as_ref().map_or(c.exact, |[a, b]| [a, b]), ..*c };
        let e = self.shunt_m(&c.runs);
        let starts = self.cycle_starts(*c.runs[0].first()?);
        let (trips, kinds) = trips(c);
        HopBounds::with(self, |bounds| {
            let mut deepest: Option<(usize, Reach)> = None;
            for &circle in kinds {
                if *left == 0 {
                    return None;
                }
                let mut pass = Pass::new(self, &trips[0], *left, e, true, false, circle, &[], &[], bounds)?;
                let closes = pass.search(&starts, None, &[], f64::INFINITY).is_some();
                *left = left.saturating_sub(pass.labelled);
                if pass.stopped() {
                    return None;
                }
                if closes {
                    return Some(Reach::Closes);
                }
                let k = pass.reached.layer;
                if deepest.is_none_or(|(reached, _)| k > reached) {
                    let (run, stop, next, turn) = pass.last_stop(k);
                    let (next, turn) = if pass.reached.late { (stop + 1, false) } else { (next, turn) };
                    deepest = Some((k, Reach::Fails { run, stop, next, turn, late: pass.reached.late }));
                }
            }
            deepest.map(|(_, fail)| fail)
        })
    }
}

/// A train arriving on `p`: whether a shunt was just run to it, whether it stands at the stop there, and how its run stands.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct At {
    pub p: PathEntry,
    pub from_shunt: bool,
    pub stands: bool,
    pub way: Way,
}

impl At {
    pub fn on(p: PathEntry, way: Way) -> At {
        At { p, from_shunt: false, stands: false, way }
    }

    /// Standing at a stop, arrived on `p`: its run starts anew.
    pub fn stops(p: PathEntry) -> At {
        At { stands: true, ..At::on(p, Way::Own) }
    }

    /// Setting out on `p` after a turn.
    pub fn turned(net: &Network, p: PathEntry) -> At {
        At::on(p, net.way_turned(p))
    }
}

/// How much further from its goal a train counts in `comes_round` when it is time to work out new crossovers there, m.
/// They take far longer than steps on existing track, and most stops need none; any distance gives the same answer.
const NEW_XO_AWAY_M: f64 = 10_000.0;

/// A train on its way round, and whether it has stopped at one of the line's other stops since it left the new one.
type Round = (At, bool);

/// Whether `set` holds `at`, or the same with more done: that comes to every stop `at` does.
fn holds(set: &HashSet<Round>, (at, been): Round) -> bool {
    set.contains(&(at, true)) || (!been && set.contains(&(at, false)))
}

/// Everywhere a train gets to from one stop at the new station until it stops there again.
struct Walk {
    start: Round,
    open: BinaryHeap<std::cmp::Reverse<(u64, bool, Round)>>,
    seen: HashSet<Round>,
    /// The stops at the new station it came to, not gone on from yet.
    ends: Vec<Round>,
}

/// What `comes_round` asks: the new station's stops (`here`), the line's others (`there`), and by what track.
struct Asked<'b> {
    here: &'b [Stand],
    there: &'b [Stand],
    /// A stop that can be a run's end lends its turnaround (`Lends`): trains may turn at any turn point on the way.
    lends: bool,
    with: Option<&'b Candidates>,
}

impl<'a> Pass<'a> {
    /// The steps of a train on its way to the stop of layer `k`, with every turn a run's end could lend.
    pub(super) fn hop_steps(&self, parts: &mut Successors, at: At, k: usize, with: Option<(bool, &Candidates)>) -> Vec<At> {
        self.hop_onward(parts, at, k, with).iter().map(Onward::at).collect()
    }

    /// Whether a train on its way to layer `k` still stands at the stop before it, waypoints between them or not, and must
    /// turn back there (`RunStop::turns_here`).
    pub(super) fn must_turn(&self, at: At, k: usize) -> bool {
        let left = self.hop_start[k].checked_sub(1).unwrap_or(self.layers.len() - 1);
        at.stands && matches!(self.layers[left], Layer::Stop { turns: true, .. })
    }

    fn hop_onward(&self, parts: &mut Successors, at: At, k: usize, with: Option<(bool, &Candidates)>) -> Vec<Onward> {
        let locked = self.circle && (k <= self.first_stop || k >= self.last_stretch);
        let At { p, stands, .. } = at;
        let turns = stands || (!locked && (self.net.turn_end(self.net.path_nodes(p).1) || (self.lends[k] != 0 && self.net.turn_point(p))));
        let shunt = (!stands && !locked).then_some((self.run(k), 0.0));
        let mut steps = self.next(parts, at, turns.then_some(0.0), with, shunt);
        if self.must_turn(at, k) {
            steps.retain(|x| x.leaves == Leaves::Back);
        }
        steps
    }

    /// Even the fastest arrival from any platform must be late. Ignoring stands, turns and dependencies
    /// between hops can only make this proof miss a late hop, which the chosen lap still checks.
    pub(super) fn late_hop(&self, with: Option<&Candidates>) -> Option<usize> {
        if self.c.is_loop() {
            return None;
        }
        let stops = self.stop_layers();
        let mut j = *stops.last()?;
        for k in stops {
            if self.hop_start[k] == k {
                let seconds = self.fastest_hop(j, k, with);
                // Built track gives the most generous limit, even for a lap that ends up waiting on blueprint.
                if self.too_late(k, seconds, false) {
                    return Some(k);
                }
            }
            j = k;
        }
        None
    }

    fn fastest_hop(&self, j: usize, k: usize, with: Option<&Candidates>) -> f64 {
        use std::cmp::Reverse;
        let net = self.net;
        let Layer::Stop { stand, .. } = self.layers[j] else { unreachable!() };
        let Layer::Stop { stand: to, .. } = self.layers[k] else { unreachable!() };
        let v_top = self.aims[k].0.borrow().v_top;
        let priority = |at: At, time: f64| {
            let left = distance_to(net, net.path_nodes(at.p).1, [to.node, to.serves]) / v_top;
            Reverse(((time + left).to_bits(), time.to_bits(), at))
        };
        let mut open = BinaryHeap::new();
        let mut best = HashMap::new();
        let mut successors = self.successors.borrow_mut();
        let mut nodes = vec![stand.node, stand.serves];
        nodes.dedup();
        for a in nodes.into_iter().flat_map(|n| self.into_node(n)) {
            let stops = self.stops(a, self.layers[j]).is_some();
            if stops || with.is_some() {
                open.push(priority(At::stops(a), 0.0));
            }
            // A facing crossover behind the platform may fit even when the turn ahead does not.
            if let Some(off) = with.filter(|_| !stops) {
                for (q, ..) in self.into_cands(successors.entry(a).or_default(), a, j, off) {
                    open.push(priority(At::turned(net, q), net.entry_time(q)));
                }
            }
        }
        while let Some(Reverse((_, bits, at))) = open.pop() {
            // A free crossover may shorten the remaining distance. Allow a cheaper arrival to reopen the state.
            if best.get(&at).is_some_and(|&old| old <= bits) {
                continue;
            }
            best.insert(at, bits);
            let time = f64::from_bits(bits);
            let parts = successors.entry(at.p).or_default();
            if !at.stands && at.way != Way::Owes && self.stops(at.p, self.layers[k]).is_some() {
                return time;
            }
            if let Some(off) = with {
                if !at.stands && at.way.single().is_some() && !self.into_cands(parts, at.p, k, off).is_empty() {
                    return time;
                }
                for to in self.over_cands(parts, at, off) {
                    open.push(priority(to, time));
                }
            }
            for x in self.hop_onward(parts, at, k, with.map(|off| (true, off))) {
                let step = if at.stands { x.run_s.min(net.entry_time(x.q)) } else { x.run_s };
                open.push(priority(x.at(), time + step));
            }
        }
        f64::INFINITY
    }

    /// Proof that no round trip closes: the number of layers served before failure, or None
    /// where there may be a way. Works back from the end of the trip, asking which arrivals at each stop can reach an
    /// arrival at the next that can itself go on. Costs, waypoints and the track the trip began on are left out, and every
    /// turn a run's end could lend is allowed, so it can only err towards "may be".
    pub(super) fn broken_hop(&self, with: Option<&Candidates>) -> Option<usize> {
        let net = self.net;
        let stops = self.stop_layers();
        let last = stops.len() - 1;
        let mut good: Option<HashSet<PathEntry>> = None;
        // (the trip closes on its first stop, so the hop into its last layer is looked at again knowing what leads on)
        for i in (0..=last).rev().chain([last]) {
            let (k, j) = (stops[i], stops[(i + last) % (last + 1)]);
            let (layer, from_layer) = (self.layers[k], self.layers[j]);
            let (Layer::Stop { stand: to, .. }, Layer::Stop { stand, .. }) = (layer, from_layer) else { unreachable!() };
            let ends = end_turns((i > 0).then_some(j), self.k0, self.circle, self.lends[k]);
            let far = |p: PathEntry| distance_to(net, net.path_nodes(p).1, [to.node, to.serves]).to_bits();
            let mut nodes = vec![stand.node, stand.serves];
            nodes.dedup();
            let (stopping, passing): (Vec<_>, Vec<_>) =
                nodes.into_iter().flat_map(|n| self.into_node(n)).partition(|&a| self.stops(a, from_layer).is_some());
            // What was found to lead on, and what not, holds for every arrival at this stop.
            let (mut leads, mut dead): (HashSet<At>, HashSet<At>) = Default::default();
            let mut on = HashSet::new();
            for &a in &stopping {
                let mut from: HashMap<At, Option<At>> = HashMap::from([(At::stops(a), None)]);
                let mut open = BinaryHeap::from([std::cmp::Reverse((far(a), At::stops(a)))]);
                let mut hit = None;
                while let Some(std::cmp::Reverse((_, at))) = open.pop() {
                    let At { p, stands, .. } = at;
                    if leads.contains(&at) {
                        hit = Some(at);
                        break;
                    }
                    if dead.contains(&at) {
                        continue;
                    }
                    if !stands && at.way != Way::Owes && self.stops(p, layer).is_some() && good.as_ref().is_none_or(|g| g.contains(&p)) {
                        hit = Some(at);
                        break;
                    }
                    let turn_with = with.filter(|o| stands || ends || !o.not_partway).map(|o| (true, o));
                    let mut successors = self.successors.borrow_mut();
                    let parts = successors.entry(p).or_default();
                    let mut next = self.hop_steps(parts, at, k, turn_with);
                    if let Some(off) = with {
                        // (one crossed before the stop would take the train on past it)
                        if !self.must_turn(at, k) {
                            next.extend(self.over_cands(parts, at, off));
                        }
                        if !stands && !self.circle && at.way.single().is_some() && !self.into_cands(parts, p, k, off).is_empty() {
                            hit = Some(at);
                            break;
                        }
                    }
                    drop(successors);
                    for to in next {
                        if let std::collections::hash_map::Entry::Vacant(e) = from.entry(to) {
                            e.insert(Some(at));
                            open.push(std::cmp::Reverse((far(to.p), to)));
                        }
                    }
                }
                if hit.is_some() {
                    on.insert(a);
                    leads.extend(std::iter::successors(hit, |at| from[at]));
                } else {
                    dead.extend(from.into_keys());
                }
            }
            if on.is_empty() {
                // (a train that crossed in behind the platform leaves without having arrived on a track that stops)
                let crosses_in = with.filter(|_| !self.circle).is_some_and(|off| passing.iter().any(|&a| {
                    let mut successors = self.successors.borrow_mut();
                    !self.into_cands(successors.entry(a).or_default(), a, j, off).is_empty()
                }));
                if !crosses_in {
                    // A failed departure from the first stop belongs to the turn closing the return run.
                    if !self.c.one_way {
                        if i == last && good.is_some() {
                            return Some(k + 1);
                        }
                        if (j == self.k0 && !stopping.is_empty()) || j + 1 == self.layers.len() {
                            return Some(j + 1);
                        }
                    }
                    return Some(if stopping.is_empty() { j } else { k });
                }
            }
            good = (!on.is_empty()).then_some(on);
        }
        None
    }

    /// The steps trains may take under `c`, with no trip to search. Its shunts reverse `shunt_m` in.
    pub(super) fn bare(net: &'a Network, c: &'a CycleRuns<'a>, shunt_m: f64) -> Pass<'a> {
        Pass {
            net,
            c,
            layers: vec![],
            hop_start: vec![],
            k0: 0,
            first_stop: 0,
            last_stretch: 0,
            circle: false,
            mirror: vec![],
            fixed: vec![],
            lends: vec![],
            aims: vec![],
            plats: HashMap::new(),
            run_through_s: 0.0,
            shunt_m,
            room: RefCell::default(),
            xo_room: RefCell::default(),
            turn_spot: RefCell::default(),
            turns: vec![],
            join_room: RefCell::default(),
            successors: RefCell::default(),
            cap: 0,
            labelled: 0,
            settled: 0,
            reached: SearchEnd::default(),
            cut: false,
            met_blueprint: false,
            any_room: false,
        }
    }

    /// The entries a train on `p` carries on along over a crossover of `off`, on its piece or ending at the node ahead.
    pub(super) fn over_cands(&self, parts: &mut Successors, At { p, way, .. }: At, off: &Candidates) -> Vec<At> {
        if !off.mid.allows(path_edge(p)) || self.net.track_of(p).is_none() {
            return vec![];
        }
        let over = |q| Some(At::on(q, self.way_over(way, p, Leaves::Short, q)?));
        let mut out: Vec<At> = self.cands(parts, p, false, off).filter_map(|x| over(x.q)).collect();
        if matches!(off.mid, MidPieces::Anywhere) {
            out.extend(self.join_cands(parts, p, off).filter_map(|x| over(x.0)));
        }
        out
    }

    /// Whether a train that stops at `trip.here` may get to a stop of `trip.there` and back to where it stood, the way it
    /// stood. It goes on from each stop here it comes back to, until it is at one it was at before. Where nothing comes
    /// back from a stop, all that was seen on the way leads nowhere for the others either.
    fn comes_round(&self, trip: &Asked) -> bool {
        let mut dead: HashSet<Round> = HashSet::new();
        let mut round_from = |start: Round| {
            if holds(&dead, start) {
                return false;
            }
            let mut chain = vec![self.walk_from(trip, start, &dead)];
            while let Some(walk) = chain.last() {
                if walk.ends.iter().any(|end| chain.iter().any(|w| w.start == *end)) {
                    return true;
                }
                let walk = chain.last_mut().unwrap();
                if let Some(stop) = walk.ends.pop() {
                    if !holds(&dead, stop) {
                        chain.push(self.walk_from(trip, stop, &dead));
                    }
                } else if !self.look_on(trip, walk, &dead) {
                    dead.extend(chain.pop().unwrap().seen);
                }
            }
            false
        };
        let nearest = |stops: &mut Vec<Round>| stops.sort_by_key(|&(At { p, .. }, been)| (self.away(trip, p, been).to_bits(), p));
        let into: Vec<PathEntry> = trip.here.iter().flat_map(|s| self.into_node(s.node)).collect();
        let mut standing: Vec<Round> = into.iter().filter(|&&p| self.stands_at(trip.here, p)).map(|&p| (At::stops(p), self.stands_at(trip.there, p))).collect();
        nearest(&mut standing);
        if standing.into_iter().any(&mut round_from) {
            return true;
        }
        let Some(off) = trip.with else { return false };
        let mut crossed: Vec<Round> = into.iter().flat_map(|&p| self.crossed_in(self.successors.borrow_mut().entry(p).or_default(), trip, p, off).0).collect();
        nearest(&mut crossed);
        crossed.into_iter().any(round_from)
    }

    fn stands_at(&self, stops: &[Stand], p: PathEntry) -> bool {
        let n = self.net.path_nodes(p).1;
        stops.iter().any(|s| s.node == n && stand_at(self.net, s, p).is_some())
    }

    /// The stops here a train on `p` makes by crossing in behind their platform, each as the entry it leaves on, which it
    /// hasn't arrived on; and the entries it leaves on from such stops of `there`.
    fn crossed_in(&self, parts: &mut Successors, trip: &Asked, p: PathEntry, off: &Candidates) -> (Vec<Round>, Vec<At>) {
        let n = self.net.path_nodes(p).1;
        let mut leaves = |stops: &[Stand]| -> Vec<At> {
            stops.iter().filter(|s| s.node == n).flat_map(|s| self.crossing_in(parts, p, s, off)).map(|x| At::turned(self.net, x.0)).collect()
        };
        let (here, there) = (leaves(trip.here), leaves(trip.there));
        (here.into_iter().map(|at| (at, there.contains(&at))).collect(), there)
    }

    /// Metres in a straight line from where `p` arrives to the nearest stop the train is after.
    fn away(&self, trip: &Asked, p: PathEntry, been: bool) -> f64 {
        let n = self.net.path_nodes(p).1;
        let goal = if been { trip.here } else { trip.there };
        goal.iter().map(|s| self.net.passage_m(n, s.node)).fold(f64::INFINITY, f64::min)
    }

    fn walk_from(&self, trip: &Asked, start: Round, dead: &HashSet<Round>) -> Walk {
        let mut walk = Walk { start, open: BinaryHeap::new(), seen: HashSet::new(), ends: vec![] };
        let (at, been) = start;
        if at.stands {
            self.look_at(trip, &mut walk, dead, start);
        } else {
            self.arrive(trip, &mut walk, dead, at, been);
        }
        walk
    }

    fn look_at(&self, trip: &Asked, walk: &mut Walk, dead: &HashSet<Round>, round: Round) {
        if !holds(&walk.seen, round) && !holds(dead, round) {
            walk.seen.insert(round);
            walk.open.push(std::cmp::Reverse((self.away(trip, round.0.p, round.1).to_bits(), false, round)));
        }
    }

    /// The train may stop where it arrives, here or there, unless it owes a crossover, or run on past.
    fn arrive(&self, trip: &Asked, walk: &mut Walk, dead: &HashSet<Round>, at: At, been: bool) {
        let (p, stand) = (at.p, At { stands: true, way: Way::Own, ..at });
        let may = at.way != Way::Owes;
        let there = may && self.stands_at(trip.there, p);
        if there {
            self.look_at(trip, walk, dead, (stand, true));
        }
        if may && self.stands_at(trip.here, p) {
            if been || there {
                walk.ends.push((stand, there));
            } else {
                self.look_at(trip, walk, dead, (stand, false));
            }
        }
        self.look_at(trip, walk, dead, (At { stands: false, ..at }, been));
        // (the run starts anew at any stop of the line, on a track with no platform too)
        if may && [trip.here, trip.there].iter().any(|x| x.iter().any(|s| s.node == self.net.path_nodes(p).1)) {
            self.look_at(trip, walk, dead, (At { stands: false, way: Way::Own, ..at }, been));
        }
    }

    /// Takes the nearest train of `walk` one step on; false where none is left.
    fn look_on(&self, trip: &Asked, walk: &mut Walk, dead: &HashSet<Round>) -> bool {
        let Some(std::cmp::Reverse((away, over, round))) = walk.open.pop() else { return false };
        let (at, been) = round;
        let At { p, stands, .. } = at;
        if holds(dead, round) || (!been && walk.seen.contains(&(round.0, true))) {
            return true;
        }
        if trip.with.is_some() && !over {
            walk.open.push(std::cmp::Reverse(((f64::from_bits(away) + NEW_XO_AWAY_M).to_bits(), true, round)));
        }
        let with = trip.with.filter(|_| over);
        let turns = stands || self.net.turn_end(self.net.path_nodes(p).1) || (trip.lends && self.net.turn_point(p));
        let mut successors = self.successors.borrow_mut();
        let parts = successors.entry(p).or_default();
        for x in self.next(parts, at, turns.then_some(0.0), with.map(|off| (true, off)), (!stands).then_some((0, 0.0))) {
            self.arrive(trip, walk, dead, x.at(), been);
        }
        if let Some(off) = with.filter(|_| !stands) {
            for to in self.over_cands(parts, at, off) {
                self.arrive(trip, walk, dead, to, been);
            }
            let (here, there) = if at.way.single().is_some() { self.crossed_in(parts, trip, p, off) } else { Default::default() };
            for to in there {
                self.arrive(trip, walk, dead, to, true);
            }
            for stop in here {
                if been || stop.1 {
                    walk.ends.push(stop);
                } else {
                    self.arrive(trip, walk, dead, stop.0, false);
                }
            }
        }
        true
    }
}

#[derive(PartialEq)]
struct CutOffAsk {
    runs: crate::track::runs::Runs,
    stop: RunStop,
}

impl Network {
    /// `stops` and the other stations of their complexes, as a run may stop at any of them.
    fn with_mates(&self, stops: &[u32]) -> Vec<u32> {
        let mut all: Vec<u32> = stops.iter().flat_map(|&s| std::iter::once(s).chain(self.stand_nodes(s))).collect();
        all.sort_unstable();
        all.dedup();
        all
    }

    /// Every station line `d` may stand at.
    pub(in crate::track) fn stop_stations(&self, d: &LineData) -> Vec<u32> {
        let runs = d.circuit.runs().iter().flatten().flat_map(|s| [s.node, s.serves]);
        self.with_mates(&d.stops.iter().copied().chain(runs).collect::<Vec<_>>())
    }

    /// Whether a search among `stands` for a line of type `pick` takes tram track.
    pub(in crate::track) fn stands_tram(&self, stands: &[u32], pick: TrainType) -> bool {
        self.run_type([stands, &[]], pick) == TrainType::Tram
    }

    /// `cut_off` over existing track and any crossovers, as a step of the hover that asks; None where the hover pauses.
    pub(in crate::track) fn cut_off_step(&self, d: &LineData, stop: &RunStop) -> Option<bool> {
        self.hover.step(|| CutOffAsk { runs: d.circuit.runs().clone(), stop: *stop }, || self.cut_off(d, stop, Some(&Candidates::default())))
    }

    /// Proof that line `d` has no round trip with the new stop `stop`, wherever in its order it goes: no train that stops
    /// there can get to another stop and back to where it stood, the way it stood, over existing track and the crossovers
    /// of `with`. A pinned stop is made only at its platform, any other wherever its station has one.
    /// The place isn't known, so whatever depends on it is taken at its loosest, and it only errs towards false.
    pub fn cut_off(&self, d: &LineData, stop: &RunStop, with: Option<&Candidates>) -> bool {
        let stands = |nodes: Vec<u32>| nodes.into_iter().map(|n| RunStop::auto(n).stand()).collect::<Vec<_>>();
        let here = if stop.is_pinned() { vec![stop.stand()] } else { stands(self.with_mates(&[stop.node])) };
        let there = stands(self.stop_stations(d));
        let [own, others] = [&here, &there].map(|x| x.iter().map(|s| s.node).collect::<Vec<u32>>());
        let nodes: Vec<u32> = d.circuit.runs().iter().flatten().chain([stop]).map(|s| s.node).collect();
        let c = CycleRuns {
            // (none named, so a shunt may pass any station)
            runs: [&[], &[]],
            vias: [&[], &[]],
            one_way: false,
            tram: self.stands_tram(&[own.as_slice(), &others].concat(), d.pick),
            motion: self.run_type([&d.stops, &nodes], d.pick).spec().motion(),
            line: None,
            turn_s: TurnCosts { terminus_s: 0.0, dwell_s: 0.0 },
            exact: [&[], &[]],
            lap: LapMode::Either,
            no_partway: false,
            is_exact: false,
            view: View::Planned,
            own: [&[], &[]],
        };
        let pass = Pass::bare(self, &c, self.shunt_m(&[&own, &others]));
        // Only a run's end lends (`Lends`): with the new stop in, that is the new stop or an end the line has now, and each
        // run has its own. `d` is without any stop the same edit takes out, so its ends are the ones that stay.
        let run_ends = d.circuit.runs().iter().flat_map(|r| [r.first(), r.last()]).flatten().flat_map(|s| [s.node, s.serves]);
        let ends: Vec<u32> = run_ends.chain([d.stops.first(), d.stops.last()].into_iter().flatten().copied()).chain([stop.node]).collect();
        let lends = self.with_mates(&ends).into_iter().any(|n| self.turnless(n));
        !pass.comes_round(&Asked { here: &here, there: &there, lends, with })
    }
}
