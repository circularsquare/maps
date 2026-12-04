//! T-5415 (notes/T-5415.md section 1): one full-cycle route search in effective seconds, over existing track and the
//! crossovers that could be laid on it.
//!
//! **The rule.** A line's route is the cheapest whole cycle `run 0 -> turn -> run 1 -> turn`, its cost the running
//! time plus what each reversal really costs a train (the line's turnaround at each run's end, where it stands whether
//! it reverses there or further on; its dwell and `TURN_MIN_S` partway; `TURN_MIN_S` at a bare or tail end), plus
//! `XO_TIE_S` once for each unbuilt crossover it needs. No fixed penalty stands in for any of them, so an existing
//! turnback wins every near-tie inside 20 s and a distant one is just a costlier cycle, never refused. A circle never
//! turns: each of its runs is a lap closing back onto the entry it left on, carrying straight on, with no turnaround
//! (a one-way circle has one lap, a two-way circle one each way round).
//!
//! One layered Dijkstra over (entry, layer) states: the layers are the cycle's stops and waypoints in order, so the
//! track and side a train takes at each terminus belong to the whole cycle, not to one hop. It runs once per choice of
//! entries leaving the first stop (one per lap), existing track only first: that cost bounds the pass with candidates.
//! A label carries the candidates laid on its way, so each one's tie is charged at its first use only and every cost
//! the search compares is the cycle's true cost. The Terminal arrival-side scissors are a Rule 1 obligation laid
//! before this search runs (T-5415b), so they are existing track here.

use super::*;
use crate::track::vias::HopVia;
use std::collections::HashMap;

/// What reversing costs a cycle, s (section 1.4 of the note).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnCosts {
    /// At the end of a run: the line's turnaround (`LineData::turnaround_s`).
    pub terminus_s: f64,
    /// The line's dwell at a stop: reversing partway costs it and `TURN_MIN_S`.
    pub dwell_s: f64,
}

impl TurnCosts {
    pub fn line(net: &Network, l: u32) -> TurnCosts {
        TurnCosts { terminus_s: net.line_turn[l as usize] as f64, dwell_s: net.line_dwell[l as usize] as f64 }
    }
}

/// A line's cycle to search: each run's stops in its own order, and the waypoints of each run with the index of the
/// stop before each. A circle's runs each end at their first stop; a one-way circle has no run 1 (`one_way`).
pub struct CycleRuns<'a> {
    pub runs: [&'a [u32]; 2],
    pub vias: [&'a [(usize, HopVia)]; 2],
    pub one_way: bool,
    pub tram: bool,
    pub line: Option<u32>,
    pub turn_s: TurnCosts,
}

/// An unbuilt crossover the cycle may use: its piece and part, the keys of the tracks it joins at its a and b ends
/// (which way the diagonal runs) and the chainage it spans there, dm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Candidate {
    pub piece: u32,
    pub part: u32,
    pub a_key: u8,
    pub b_key: u8,
    pub s0_dm: i32,
    pub s1_dm: i32,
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

/// The candidates one call may not use (refused by the placer, or the costlier of two that collide).
#[derive(Clone, Debug, Default)]
pub struct Candidates {
    pub disabled: Vec<Candidate>,
}

/// The cheapest cycle: each run's path (a candidate crossed shows as two entries of one piece and part on different
/// tracks), its true cost, the candidates it lays, and whether the settle cap cut a search short.
#[derive(Clone, Debug, PartialEq)]
pub struct Cycle {
    pub runs: [Vec<PathEntry>; 2],
    pub cost_s: f64,
    pub laid: Vec<Candidate>,
    pub capped: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Layer {
    Stop(u32),
    Via((u32, u8, u32)),
}

type State = (PathEntry, u16);

/// A state reached at `cost` with the candidates `laid` on the way there (each one's tie in `cost` once), and the
/// label it came from.
struct Label {
    cost: f64,
    st: State,
    laid: Vec<Candidate>,
    prev: Option<usize>,
    dead: bool,
}

/// `XO_TIE_S` for crossing candidate `c` after `laid`: only its first use lays it.
fn tie(laid: &[Candidate], c: Option<Candidate>) -> f64 {
    c.filter(|c| !laid.contains(c)).map_or(0.0, |_| XO_TIE_S)
}

/// Whether a label at (`c1`, `l1`) is no dearer than one at (`c2`, `l2`) whatever the rest of the cycle, even one that
/// uses every candidate `l2` has paid for and `l1` has not.
fn dominates(c1: f64, l1: &[Candidate], c2: f64, l2: &[Candidate]) -> bool {
    c1 + l2.iter().filter(|x| !l1.contains(x)).count() as f64 * XO_TIE_S <= c2
}

/// One search's best closed cycle: its true cost, the path with each entry's layer, and the candidates it lays.
struct Found {
    cost: f64,
    path: Vec<State>,
    laid: Vec<Candidate>,
}

struct Heap(f64, u64, PathEntry, u16, usize);
impl PartialEq for Heap {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Heap {}
impl PartialOrd for Heap {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Heap {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1)).then(o.3.cmp(&self.3)).then(o.4.cmp(&self.4))
    }
}

/// One route_cycle call's fixed inputs.
struct Pass<'a> {
    net: &'a Network,
    c: &'a CycleRuns<'a>,
    layers: Vec<Layer>,
    /// The layer of run 0's last stop.
    k0: usize,
    /// A circle: no run turns, and each closes onto its own first entry.
    circle: bool,
    /// The layer each lap closes at: the last only for an out-and-back cycle, each run's last stop for a circle.
    laps: Vec<usize>,
    /// The most states one search settles.
    cap: usize,
    /// The states the last search settled.
    settled: usize,
    capped: bool,
}

impl<'a> Pass<'a> {
    fn new(net: &'a Network, c: &'a CycleRuns<'a>, cap: usize) -> Option<Pass<'a>> {
        let circle = c.one_way || (c.runs[0].len() > 1 && c.runs[0].first() == c.runs[0].last());
        let (mut layers, mut laps) = (vec![], vec![]);
        for r in 0..if c.one_way { 1 } else { 2 } {
            if circle && c.runs[r].first() != c.runs[0].first() {
                return None;
            }
            for (i, &s) in c.runs[r].iter().enumerate().skip(1) {
                layers.extend(c.vias[r].iter().filter(|v| v.0 + 1 == i && net.hop_via_live(v.1)).map(|v| Layer::Via(net.via_target(v.1))));
                layers.push(Layer::Stop(s));
            }
            laps.push(layers.len().checked_sub(1)?);
        }
        let first = *c.runs[0].first()?;
        if layers.last() != Some(&Layer::Stop(first)) || !net.node_ok(first) {
            return None;
        }
        let k0 = laps[0];
        if !circle {
            laps.remove(0);
        }
        Some(Pass { net, c, layers, k0, circle, laps, cap, settled: 0, capped: false })
    }

    fn barred(&self, p: PathEntry) -> bool {
        self.net.edge_barred(path_edge(p), self.c.tram) || !self.net.open_to(p, self.c.line)
    }

    /// `k` moved on past the waypoints entry `p` runs over.
    fn past_vias(&self, p: PathEntry, mut k: usize) -> usize {
        while let Some(Layer::Via(t)) = self.layers.get(k) {
            if !self.net.via_hits(*t, p) {
                break;
            }
            k += 1;
        }
        k
    }

    /// The candidate crossovers from entry `p` onto each other track of its piece: on running the same way (`turn`
    /// false) at the start of `p`'s part, or turning back where `p` arrives (true). Each with the entry it leads to, its
    /// running time, and the candidate.
    fn cands(&self, p: PathEntry, turn: bool, off: &Candidates) -> Vec<(PathEntry, f64, Candidate)> {
        let net = self.net;
        let (e, part, dir) = (path_edge(p), path_part(p), path_dir(p));
        let (Some(t1), Some(d)) = (net.entry_track(p), net.entry_d(p)) else { return vec![] };
        if net.edge_tracks[e as usize] < 2 {
            return vec![];
        }
        let recs = &net.edge_recs[e as usize];
        let (k1, v) = (net.track(t1).key, net.v_cap(e).max(1.0));
        let (w0, w1, _) = net.d_window(d);
        let room = net.corridor_run(e).len;
        let m = if turn { 1 - dir } else { dir };
        let mut out = vec![];
        for t2 in net.piece_tracks(e).filter(|&t| t != t1) {
            let q = with_part(net.track_entry(t2, m), part);
            if net.track_of(q) != Some(t2) || self.barred(q) {
                continue;
            }
            let k2 = net.track(t2).key;
            let gap = recs.slot_of(k1).zip(recs.slot_of(k2)).map_or(TRACK_PITCH_M, |(a, b)| a.abs_diff(b) as f64 * TRACK_PITCH_M);
            let len = geom::s_len(gap, v);
            if len > room {
                continue;
            }
            // (a turn's crossover lies behind where it arrives, a run's at the start of its part: either way at the end
            // of the part `q` leaves from)
            let (s0, s1) = if m == 1 { (w1 - len, w1) } else { (w0, w0 + len) };
            let (a_key, b_key) = if m == 0 { (k1, k2) } else { (k2, k1) };
            let cand = Candidate { piece: e, part, a_key, b_key, s0_dm: (s0 * 10.0).round() as i32, s1_dm: (s1 * 10.0).round() as i32 };
            if !off.disabled.contains(&cand) {
                out.push((q, len / v, cand));
            }
        }
        out
    }

    /// Where a train arriving on `st` goes on through its node and what each costs on top of running it, as (entry,
    /// cost, candidate). At a stop of the cycle (`stop_turn` its reversal cost): every move, turn and stub turn, and the
    /// candidate turns. Partway: the moves and a stub turn's moves, turning only at a track end.
    fn next(&self, st: PathEntry, stop_turn: Option<f64>, with: Option<&Candidates>) -> Vec<(PathEntry, f64, Option<Candidate>)> {
        let net = self.net;
        let turn_s = stop_turn.or_else(|| net.turn_end(net.path_nodes(st).1).then_some(TURN_MIN_S));
        let mut out: Vec<(PathEntry, f64, Option<Candidate>)> = net.moves_from(st).map(|(q, _)| (q, 0.0, None)).collect();
        if let Some(tc) = turn_s {
            out.extend(net.turns_from(st).map(|(q, _)| (q, tc, None)));
        }
        out.extend(net.stub_steps(st, turn_s).map(|(q, _, c)| (q, c, None)));
        if let (Some(off), Some(tc)) = (with, stop_turn) {
            out.extend(self.cands(st, true, off).into_iter().map(|(q, s, cand)| (q, tc + s, Some(cand))));
        }
        out.retain(|x| !self.barred(x.0) && net.entry_d(x.0).is_some());
        out
    }

    /// Whether a train arriving on `st` stops at stop `n` there: a platform serves its track from that side.
    fn stops(&self, st: PathEntry, n: u32) -> bool {
        let net = self.net;
        net.path_nodes(st).1 == n && net.arrive_side(st).zip(net.entry_track(st)).is_some_and(|(side, t)| net.stop_point(n, side, t).is_some())
    }

    /// The cheapest cycle under `ub` s whose laps leave on `starts` (one entry each) and close back onto them, with the
    /// candidates of `with`.
    fn search(&mut self, starts: &[PathEntry], with: Option<&Candidates>, ub: f64) -> Option<Found> {
        let net = self.net;
        let mut labels: Vec<Label> = vec![];
        let mut at: HashMap<State, Vec<usize>> = HashMap::new();
        let mut heap = std::collections::BinaryHeap::new();
        let mut add = |labels: &mut Vec<Label>, heap: &mut BinaryHeap<Heap>, st: State, cost: f64, laid: Vec<Candidate>, prev: Option<usize>| {
            let here = at.entry(st).or_default();
            if here.iter().any(|&i| dominates(labels[i].cost, &labels[i].laid, cost, &laid)) {
                return;
            }
            here.retain(|&i| {
                let worse = dominates(cost, &laid, labels[i].cost, &labels[i].laid);
                labels[i].dead |= worse;
                !worse
            });
            here.push(labels.len());
            heap.push(Heap(cost, st.0.app_order(), st.0, st.1, labels.len()));
            labels.push(Label { cost, st, laid, prev, dead: false });
        };
        let s0 = starts[0];
        add(&mut labels, &mut heap, (s0, self.past_vias(s0, 0) as u16), net.entry_time(s0), vec![], None);
        let mut best: Option<(f64, usize, Vec<Candidate>)> = None;
        self.settled = 0;
        while let Some(Heap(cost, _, st, k, i)) = heap.pop() {
            if labels[i].dead {
                continue;
            }
            if best.as_ref().is_some_and(|b| cost >= b.0) || cost >= ub {
                break;
            }
            self.settled += 1;
            if self.settled > self.cap {
                self.capped = true;
                break;
            }
            let ku = k as usize;
            let at_stop = matches!(self.layers[ku], Layer::Stop(n) if self.stops(st, n));
            // (a run's end: the train stands its turnaround there whether it reverses there or further on)
            let end = at_stop && !self.circle && (ku == self.k0 || ku == self.layers.len() - 1);
            let stand = if end { self.c.turn_s.terminus_s } else { 0.0 };
            let turn_s = at_stop.then(|| if end { 0.0 } else { self.c.turn_s.dwell_s + TURN_MIN_S });
            let lap = self.laps.iter().position(|&x| at_stop && x == ku);
            let mut steps: Vec<(PathEntry, f64, Option<Candidate>, usize)> = self.next(st, turn_s, with).into_iter().map(|(q, x, c)| (q, stand + x + net.entry_time(q), c, if at_stop { ku + 1 } else { ku })).collect();
            // (a candidate crossover on `st`'s piece, crossed before it arrives: still in its layer, its entry run already)
            if let Some(off) = with {
                steps.extend(self.cands(st, false, off).into_iter().map(|(q, s, c)| (q, s, Some(c), ku)));
            }
            for (q, run_s, cand, k2) in steps {
                let c2 = cost + run_s + tie(&labels[i].laid, cand);
                let mut laid = labels[i].laid.clone();
                laid.extend(cand.filter(|c| !laid.contains(c)));
                if let Some(j) = lap.filter(|_| k2 > ku) {
                    // (closing a lap onto the entry it left on, already run; a circle carries straight on)
                    let c2 = c2 - net.entry_time(q);
                    if q != starts[j] || (self.circle && !net.moves_from(st).any(|(m, _)| m == q)) {
                        continue;
                    }
                    match starts.get(j + 1) {
                        Some(&s) => add(&mut labels, &mut heap, (s, self.past_vias(s, k2) as u16), c2 + net.entry_time(s), laid, Some(i)),
                        None if c2 < ub && best.as_ref().is_none_or(|b| c2 < b.0) => best = Some((c2, i, laid)),
                        None => {}
                    }
                    continue;
                }
                add(&mut labels, &mut heap, (q, self.past_vias(q, k2) as u16), c2, laid, Some(i));
            }
        }
        let (cost, mut i, laid) = best?;
        let mut path = vec![labels[i].st];
        while let Some(prev) = labels[i].prev {
            path.push(labels[prev].st);
            i = prev;
        }
        path.reverse();
        Some(Found { cost, path, laid })
    }
}

impl Network {
    /// T-5415: the cheapest full cycle of `c` over existing track and, unless `cands` is None, the unbuilt crossovers
    /// it may lay (`Candidates::disabled` apart); None where no cycle closes. Optimal (section 1.6 of the note) unless
    /// `Cycle::capped`.
    pub fn route_cycle(&self, c: &CycleRuns, cands: Option<&mut Candidates>) -> Option<Cycle> {
        self.route_cycle_in(c, cands, CYCLE_SETTLE_MAX)
    }

    /// `route_cycle` with each search settling at most `cap` states.
    fn route_cycle_in(&self, c: &CycleRuns, cands: Option<&mut Candidates>, cap: usize) -> Option<Cycle> {
        let mut pass = Pass::new(self, c, cap)?;
        let mut combos: Vec<Vec<PathEntry>> = vec![vec![]];
        for r in 0..pass.laps.len() {
            let starts = self.cycle_starts(c.runs[r][0]);
            combos = combos.iter().flat_map(|x| starts.iter().map(move |&s| x.iter().copied().chain([s]).collect())).collect();
        }
        // existing track only: its cheapest cycle bounds the pass with candidates, and orders its starts
        let mut best: Option<Found> = None;
        let mut plain: Vec<(f64, Vec<PathEntry>)> = vec![];
        for s in combos {
            let f = pass.search(&s, None, best.as_ref().map_or(f64::INFINITY, |b| b.cost));
            plain.push((f.as_ref().map_or(f64::INFINITY, |f| f.cost), s));
            best = f.or(best);
        }
        plain.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let Some(off) = cands {
            loop {
                let mut found: Option<Found> = None;
                for (_, s) in &plain {
                    let ub = [&best, &found].iter().filter_map(|f| f.as_ref().map(|f| f.cost)).fold(f64::INFINITY, f64::min);
                    found = pass.search(s, Some(off), ub).or(found);
                }
                let Some(f) = found else { break };
                // (the costlier of two that collide is disabled, and the search runs again)
                if let Some((a, b)) = f.laid.iter().enumerate().find_map(|(i, a)| f.laid[i + 1..].iter().find(|b| a.collides(b)).map(|b| (*a, *b))) {
                    let without = |x: Candidate| {
                        let mut o = Candidates { disabled: off.disabled.iter().copied().chain([x]).collect() };
                        self.route_cycle_in(c, Some(&mut o), cap).map_or(f64::INFINITY, |y| y.cost_s)
                    };
                    off.disabled.push(if without(a) <= without(b) { a } else { b });
                    continue;
                }
                best = Some(f);
                break;
            }
        }
        let f = best?;
        let mut runs = [vec![], vec![]];
        for &(p, k) in &f.path {
            runs[(k as usize > pass.k0) as usize].push(p);
        }
        Some(Cycle { runs, cost_s: f.cost, laid: f.laid, capped: pass.capped })
    }

    /// The entries a cycle may leave its first stop `n` on: every track leaving it by a port or, at an anchor, both ways
    /// along its piece, and every stub turn's first leg turning there.
    fn cycle_starts(&self, n: u32) -> Vec<PathEntry> {
        let mut out: Vec<PathEntry> = match self.cut_at(n) {
            Some((e, k)) => self.piece_tracks(e).flat_map(|t| (0..2).map(move |dir| (t, dir))).map(|(t, dir)| with_part(self.track_entry(t, dir), if dir == 0 { k + 1 } else { k })).filter(|&p| self.track_of(p).is_some()).collect(),
            None => self.node_ports[n as usize].ends().iter().flat_map(|&c| self.port_entries(c)).collect(),
        };
        out.extend(self.stubs_turning_at(n));
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The first legs of the stub turns that turn at node `n`.
    fn stubs_turning_at(&self, n: u32) -> Vec<PathEntry> {
        self.stub_moves().iter().filter(|&&(p, q)| self.path_nodes(p).1 == n && self.turns_back(p, q)).map(|x| x.1).collect()
    }
}

#[cfg(all(test, feature = "track-api"))]
#[path = "cycle_tests.rs"]
mod tests;
