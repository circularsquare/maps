//! Whether trains that stop at a station can run to and from a line's stops at all, asked before any route is priced.

use super::*;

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
            turn_room: RefCell::default(),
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

    /// Every entry leaving node `n`.
    fn out_of_node(&self, n: u32) -> Vec<PathEntry> {
        let net = self.net;
        let mut out = vec![];
        net.undirected_steps(n, |p, _| {
            out.extend(net.piece_tracks(path_edge(p)).map(|t| with_field(net.track_entry(t, path_dir(p)), part_field(p))).filter(|&q| net.entry_d(q).is_some()));
        });
        out
    }

    /// Whether a train that stops at one of nodes `from` may get to one of `to`. `lends`: a run end may lend its
    /// turnaround (`Lends`), so trains may turn at any turn point on the way.
    fn gets_to(&self, from: &[u32], to: &[u32], lends: bool, with: Option<&Candidates>) -> bool {
        let net = self.net;
        let queued = |at: At| {
            let n = net.path_nodes(at.0).1;
            std::cmp::Reverse((to.iter().map(|&t| net.passage_m(n, t)).fold(f64::INFINITY, f64::min).to_bits(), at))
        };
        let mut open: BinaryHeap<_> = from.iter().flat_map(|&n| self.into_node(n)).map(|p| queued((p, false, true))).collect();
        let mut seen: HashSet<At> = HashSet::new();
        // (a train that crossed in behind a platform leaves without having arrived on the track it leaves on)
        let mut next: Vec<At> = from.iter().flat_map(|&n| self.out_of_node(n)).map(|p| (p, false, false)).collect();
        loop {
            for at in next.drain(..) {
                if to.contains(&net.path_nodes(at.0).1) {
                    return true;
                }
                if seen.insert(at) {
                    open.push(queued(at));
                }
            }
            let Some(std::cmp::Reverse((_, (p, from_shunt, stands)))) = open.pop() else { return false };
            let turns = stands || net.turn_end(net.path_nodes(p).1) || (lends && net.turn_point(p));
            let mut successors = self.successors.borrow_mut();
            let parts = successors.entry(p).or_default();
            let steps = self.next(parts, p, turns.then_some(0.0), with.map(|off| (true, off)), (!stands).then_some((0, 0.0)), from_shunt);
            next.extend(steps.into_iter().map(|x| (x.q, matches!(x.leaves, Leaves::Beyond(..)) && x.cand.is_none(), false)));
            if let Some(off) = with {
                next.extend(self.over_cands(parts, p, off).into_iter().map(|q| (q, false, false)));
            }
        }
    }
}

impl Network {
    /// Proof that line `d` has no round trip with a stop at `station`, wherever in its order it goes: trains that stop
    /// there can't get to any other stop, or can't come in from one, over existing track and the crossovers of `with`.
    /// The place isn't known, so whatever depends on it is taken at its loosest, and it only errs towards false.
    pub fn cut_off(&self, d: &LineData, station: u32, with: Option<&Candidates>) -> bool {
        // (a run may stop at another station of the complex)
        let nodes = |stops: &[u32]| {
            let mut all: Vec<u32> = stops.iter().flat_map(|&s| std::iter::once(s).chain(self.stand_nodes(s))).collect();
            all.sort_unstable();
            all.dedup();
            all
        };
        let own = nodes(&[station]);
        let others = nodes(&d.stops.iter().copied().chain(d.runs.iter().flatten().flat_map(|s| [s.node, s.serves])).collect::<Vec<_>>());
        let c = CycleRuns {
            // (none named, so a shunt may pass any station)
            runs: [&[], &[]],
            vias: [&[], &[]],
            one_way: false,
            tram: self.stops_tram(&own) || self.stops_tram(&others) || self.path_tram(&d.path),
            motion: self.run_type([&d.stops, &[]], d.fast).spec().motion(),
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
        let lends = own.iter().chain(&others).any(|&n| self.turnless(n));
        !pass.gets_to(&own, &others, lends, with) || !pass.gets_to(&others, &own, lends, with)
    }
}
