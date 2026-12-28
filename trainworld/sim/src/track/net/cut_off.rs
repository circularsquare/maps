//! Whether a train that stops at a station can come round to it again by way of a line's stops, asked before any route is
//! priced.

use super::*;
use crate::track::runs::{stand_at, RunStop, Stand};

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
            reached: 0,
            cut: false,
            met_blueprint: false,
            any_room: false,
        }
    }

    /// The entries a train on `p` carries on along over a crossover of `off`, on its piece or ending at the node ahead.
    pub(super) fn over_cands(&self, parts: &mut Successors, p: PathEntry, off: &Candidates) -> Vec<PathEntry> {
        if !off.mid.allows(path_edge(p)) || self.net.track_of(p).is_none() {
            return vec![];
        }
        let mut out: Vec<PathEntry> = self.cands(parts, p, false, off).map(|x| x.q).collect();
        if matches!(off.mid, MidPieces::Anywhere) {
            out.extend(self.join_cands(parts, p, off).map(|x| x.0));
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
        let nearest = |stops: &mut Vec<Round>| stops.sort_by_key(|&((p, ..), been)| (self.away(trip, p, been).to_bits(), p));
        let into: Vec<PathEntry> = trip.here.iter().flat_map(|s| self.into_node(s.node)).collect();
        let mut standing: Vec<Round> = into.iter().filter(|&&p| self.stands_at(trip.here, p)).map(|&p| ((p, false, true), self.stands_at(trip.there, p))).collect();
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
    fn crossed_in(&self, parts: &mut Successors, trip: &Asked, p: PathEntry, off: &Candidates) -> (Vec<Round>, Vec<PathEntry>) {
        let n = self.net.path_nodes(p).1;
        let mut leaves = |stops: &[Stand]| -> Vec<PathEntry> {
            stops.iter().filter(|s| s.node == n).flat_map(|s| self.crossing_in(parts, p, s, off)).map(|x| x.0).collect()
        };
        let (here, there) = (leaves(trip.here), leaves(trip.there));
        (here.into_iter().map(|q| ((q, false, false), there.contains(&q))).collect(), there)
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
        if at.2 {
            self.look_at(trip, &mut walk, dead, start);
        } else {
            self.arrive(trip, &mut walk, dead, at, been);
        }
        walk
    }

    fn look_at(&self, trip: &Asked, walk: &mut Walk, dead: &HashSet<Round>, round: Round) {
        if !holds(&walk.seen, round) && !holds(dead, round) {
            walk.seen.insert(round);
            walk.open.push(std::cmp::Reverse((self.away(trip, round.0 .0, round.1).to_bits(), false, round)));
        }
    }

    /// The train may stop where it arrives, here or there, or run on past.
    fn arrive(&self, trip: &Asked, walk: &mut Walk, dead: &HashSet<Round>, (p, from_shunt, _): At, been: bool) {
        let stand = (p, from_shunt, true);
        let there = self.stands_at(trip.there, p);
        if there {
            self.look_at(trip, walk, dead, (stand, true));
        }
        if self.stands_at(trip.here, p) {
            if been || there {
                walk.ends.push((stand, there));
            } else {
                self.look_at(trip, walk, dead, (stand, false));
            }
        }
        self.look_at(trip, walk, dead, ((p, from_shunt, false), been));
    }

    /// Takes the nearest train of `walk` one step on; false where none is left.
    fn look_on(&self, trip: &Asked, walk: &mut Walk, dead: &HashSet<Round>) -> bool {
        let Some(std::cmp::Reverse((away, over, round))) = walk.open.pop() else { return false };
        let ((p, from_shunt, stands), been) = round;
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
        for x in self.next(parts, p, turns.then_some(0.0), with.map(|off| (true, off)), (!stands).then_some((0, 0.0)), from_shunt) {
            let shunt = matches!(x.leaves, Leaves::Beyond(..)) && x.cand.is_none();
            self.arrive(trip, walk, dead, (x.q, shunt, false), been);
        }
        if let Some(off) = with.filter(|_| !stands) {
            for q in self.over_cands(parts, p, off) {
                self.arrive(trip, walk, dead, (q, false, false), been);
            }
            let (here, there) = self.crossed_in(parts, trip, p, off);
            for q in there {
                self.arrive(trip, walk, dead, (q, false, false), true);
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

    /// Whether a search among `stands` for a line running `path` takes tram track. Any tram stop does it: a
    /// platform of a higher family among them would outrank it in `stops_tram`.
    pub(in crate::track) fn stands_tram(&self, stands: &[u32], path: &[PathEntry]) -> bool {
        stands.iter().any(|&n| self.tram_stop(n)) || self.path_tram(path)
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
        let c = CycleRuns {
            // (none named, so a shunt may pass any station)
            runs: [&[], &[]],
            vias: [&[], &[]],
            one_way: false,
            tram: self.stands_tram(&[own.as_slice(), &others].concat(), &d.path),
            motion: self.run_type([&d.stops, &[]], d.pick).spec().motion(),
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
