//! The crossovers the game laid and has not built, and which of them a line still needs. One goes in the edit after which
//! `unused_planned` names it (`TrackWorld::drop_unused_crossovers`).

use super::{path_edge, AltWay, CycleInput, EditFrom, EndStand, LineData, LineView, Network, PastStep, PathEntry, View};
use crate::track::compile::TrackId;
use crate::track::runs::{exact_closed, Runs};
use crate::track::stubturn::Passed;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// How near a crossover the track of a line that uses it or waits for it lies, m: well past the farthest a train goes on
/// beyond a stop to turn.
const USED_NEAR_M: f64 = 2000.0;

/// The stops trains make on a line's two runs, by station. A lap's return to where it started is None, so a loop that starts
/// at another stop makes the same ones. A loop run one way makes those of its lap for both runs.
fn stops_made(runs: &Runs) -> Vec<Option<u32>> {
    let [out, back] = runs;
    let back = if exact_closed(out) && back.is_empty() { out } else { back };
    [out, back].into_iter().flat_map(|run| {
        let end = run.len() - usize::from(exact_closed(run));
        run.iter().enumerate().map(move |(i, s)| (i < end).then_some(s.serves))
    }).collect()
}

#[cfg(test)]
thread_local! {
    /// The lines `kept_uncrossed` was asked about.
    pub(in crate::track) static LINES_ASKED: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(vec![]) };
}

impl Network {
    /// The crossovers the game laid, to write to a save.
    pub(in crate::track) fn laid_by_game(&self) -> HashSet<u32> {
        self.placed_turnbacks.iter().filter(|&&(xo, end0)| end0 == 0 || self.is_auto_turnback(xo)).map(|x| x.0).collect()
    }

    /// A save read gives the game's crossovers by piece id alone, their end 0, as a track of an old save has no end id until
    /// the load has converted it. Once it has, each is told by its end id too.
    pub(in crate::track) fn name_loaded_turnbacks(&mut self) {
        let read: Vec<u32> = self.placed_turnbacks.drain().map(|x| x.0).collect();
        let named = read.into_iter().filter(|&xo| self.edge_ok(xo) && self.edge_tracks[xo as usize] == 1);
        self.placed_turnbacks = named.map(|xo| (xo, self.edge_recs[xo as usize].recs()[0].end[0])).filter(|x| x.1 != 0).collect();
    }

    /// T-5049: whether auto-turnback / auto-crossover placement is enabled on stop edits.
    pub(in crate::track) fn turnbacks_enabled(&self) -> bool {
        if self.auto_crossovers {
            return true;
        }
        #[cfg(test)]
        {
            self.auto_turnbacks
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// Whether piece `e` is marked as a crossover.
    pub(in crate::track) fn crossover_piece(&self, e: u32) -> bool {
        self.edge_ok(e) && self.edge_recs[e as usize].is_crossover()
    }

    /// The live rail and tram lines.
    pub(in crate::track) fn rail_lines(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.line_count() as u32).filter(|&l| self.line_ok(l) && !self.is_bus(l) && !self.is_ferry(l))
    }

    /// Whether the game laid crossover `xo`.
    pub(in crate::track) fn is_auto_turnback(&self, xo: u32) -> bool {
        if !self.edge_ok(xo) || self.edge_tracks[xo as usize] != 1 {
            return false;
        }
        let end0 = self.edge_recs[xo as usize].recs()[0].end[0];
        end0 != 0 && self.placed_turnbacks.contains(&(xo, end0))
    }

    /// Whether edge `xo` is a crossover the game laid and has not built, one that can go again.
    pub(in crate::track) fn is_blueprint_turnback(&self, xo: u32) -> bool {
        self.is_auto_turnback(xo) && !self.edge_built[xo as usize]
    }

    /// The crossovers the game laid and has not built.
    pub(in crate::track) fn planned_by_game(&self) -> impl Iterator<Item = u32> + '_ {
        self.placed_turnbacks.iter().map(|x| x.0).filter(|&xo| self.is_blueprint_turnback(xo))
    }

    /// Those of the crossovers `taken` of offers the player took (`LineData::xo_taken`) that are still planned, each with its
    /// end id.
    pub(in crate::track) fn taken_planned(&self, taken: &[u32]) -> Vec<(u32, u32)> {
        if taken.is_empty() {
            return vec![];
        }
        let marks = self.placed_turnbacks.iter().copied();
        let mut out: Vec<_> = marks.filter(|&(xo, end0)| taken.contains(&end0) && self.is_blueprint_turnback(xo)).collect();
        out.sort_unstable();
        out
    }

    /// Those of the game's crossovers `xos` that are of no offer the player took: only these go by themselves.
    pub(in crate::track) fn not_taken(&self, mut xos: Vec<u32>) -> Vec<u32> {
        let taken: HashSet<u32> = self.line_xo_taken.iter().flatten().copied().collect();
        xos.retain(|&xo| !taken.contains(&self.edge_recs[xo as usize].recs()[0].end[0]));
        xos
    }

    /// Ends the yes to the offer taken last for line `id` where the edit `d` of it adds a stop, at a station of its own or not
    /// (`stops_made`): what the line doesn't use then is no longer wanted.
    pub(in crate::track) fn end_offer(&self, id: u32, d: &mut LineData) {
        if d.xo_taken.is_empty() {
            return;
        }
        let (had, has) = (stops_made(self.line_runs(id)), stops_made(d.circuit.runs()));
        let times = |made: &[Option<u32>], stop| made.iter().filter(|&&s| s == stop).count();
        if has.iter().any(|&stop| times(&has, stop) > times(&had, stop)) {
            d.xo_taken.clear();
        }
    }

    /// Those of the crossovers `xos` that go: the game laid them, they are still planned, and no rail line but `except`
    /// runs over one, turns back over it or waits for it.
    pub(in crate::track) fn unused_planned(&self, xos: &[u32], except: Option<u32>) -> Vec<u32> {
        let mut free: Vec<u32> = xos.iter().copied().filter(|&xo| self.is_blueprint_turnback(xo)).collect();
        free.sort_unstable();
        free.dedup();
        if free.is_empty() {
            return free;
        }
        let mut lines = self.lines_near(&free);
        lines.retain(|&l| Some(l) != except);
        for &l in &lines {
            self.crossed(l).for_each(|xo| free.retain(|&x| x != xo));
        }
        for &l in &lines {
            if free.is_empty() {
                break;
            }
            let asked = free.clone();
            self.kept_uncrossed(l, Some(&asked), |xo| free.retain(|&x| x != xo));
        }
        // (last, as it searches a route for each platform)
        for &l in &lines {
            if free.is_empty() {
                break;
            }
            let alone = self.alone_crossovers(l);
            free.retain(|x| !alone.contains(x));
        }
        free
    }

    /// The box `USED_NEAR_M` round crossover `xo`: a line that uses it or waits for it has track there.
    fn near_box(&self, xo: u32) -> [f64; 4] {
        let [a, b] = [self.edge_a[xo as usize] as usize, self.edge_b[xo as usize] as usize];
        let (x, y) = ([self.node_x[a], self.node_x[b]], [self.node_y[a], self.node_y[b]]);
        let m = USED_NEAR_M * if self.frame().scaled() { crate::track::frame::merc_k(y[0]) } else { 1.0 };
        [x[0].min(x[1]) - m, y[0].min(y[1]) - m, x[0].max(x[1]) + m, y[0].max(y[1]) + m]
    }

    /// The rail lines with track near one of the crossovers `xos`: all that can use one or wait for it.
    fn lines_near(&self, xos: &[u32]) -> Vec<u32> {
        let mut pieces = xos.to_vec();
        for &xo in xos {
            match self.grid.in_box(self.near_box(xo)) {
                Some(near) => pieces.extend(near),
                None => return self.rail_lines().collect(),
            }
        }
        pieces.sort_unstable();
        pieces.dedup();
        let mut lines = self.lines_over(&pieces);
        lines.retain(|&l| self.line_ok(l) && !self.is_bus(l) && !self.is_ferry(l));
        lines.sort_unstable();
        lines.dedup();
        lines
    }

    /// Whether a line comes back over crossover `xo` (`lines_on_edge` tells only its way out), looking at the lines on the
    /// track the crossover joins.
    fn on_way_back(&self, xo: u32) -> bool {
        [self.edge_a[xo as usize], self.edge_b[xo as usize]].into_iter()
            .any(|n| self.pieces_at(n).flat_map(|e| self.lines_on_edge(e)).any(|&l| self.keeps_back_over(l, &[xo])))
    }

    /// The pieces that meet at node `n`, and the one a planned junction there is on.
    fn pieces_at(&self, n: u32) -> impl Iterator<Item = u32> + '_ {
        self.node_ports[n as usize].ends().iter().map(|&c| c >> 1).chain(self.blueprint_host(n).map(|(e, ..)| e))
    }

    /// Which of the game's planned crossovers an edit can have left unused, for `unused_planned` to judge: `changed`, the
    /// pieces it changed, `nodes`, those it changed (what still meets at the end of a piece it removed), `lines`, those it
    /// set, and `was`, the pieces those ran over before it. One still on a line's path stays unasked, and so does one that
    /// none of that track is near and leads to: it asks no route of a line, nor looks at them all.
    pub(in crate::track) fn planned_to_ask(&self, mut changed: HashSet<u32>, nodes: &[u32], lines: &[u32], was: &HashSet<u32>) -> Vec<u32> {
        let planned = self.not_taken(self.planned_by_game().filter(|&xo| self.lines_on_edge(xo).is_empty()).collect());
        if planned.is_empty() {
            return planned;
        }
        let mut lines = [lines, &changed.iter().flat_map(|&e| self.lines_on_edge(e)).copied().collect::<Vec<_>>()].concat();
        lines.sort_unstable();
        lines.dedup();
        for l in lines.into_iter().filter(|&l| self.line_ok(l)) {
            changed.extend(self.stored_paths(l).into_iter().flatten().map(|&p| path_edge(p)));
        }
        // (only now: a line on track beside the edit's own hasn't changed)
        changed.extend(nodes.iter().filter(|&&n| self.node_ok(n)).flat_map(|&n| self.pieces_at(n)));
        changed.extend(was);
        changed.retain(|&e| self.edge_ok(e));
        let boxes: Vec<[f64; 4]> = changed.iter().filter_map(|&e| self.edge_box(e)).collect();
        // (told by their middles, as track on either side of 180 degrees lies a world apart)
        let meet = |a: &[f64; 4], b: &[f64; 4]| {
            let apart = crate::track::frame::wrap_dx(0.5 * (a[0] + a[2] - b[0] - b[2])).abs();
            2.0 * apart <= a[2] - a[0] + b[2] - b[0] && a[1] <= b[3] && b[1] <= a[3]
        };
        let near = |&xo: &u32| {
            let q = self.near_box(xo);
            (was.contains(&xo) || boxes.iter().any(|b| meet(&q, b))) && !self.on_way_back(xo)
        };
        let (mut asked, rest): (Vec<u32>, Vec<u32>) = planned.into_iter().filter(near).partition(|xo| was.contains(xo));
        asked.extend(self.reached_from(&changed, rest));
        asked
    }

    /// Those of the crossovers `xos` that track leads to from the pieces `from` within `USED_NEAR_M`, going out from them
    /// all once: lines on track beside, which it doesn't join, are left alone.
    fn reached_from(&self, from: &HashSet<u32>, mut xos: Vec<u32>) -> Vec<u32> {
        let (mut reached, mut seen, mut next) = (vec![], HashSet::new(), BinaryHeap::new());
        if xos.is_empty() {
            return reached;
        }
        let places = |e: u32| {
            let i = e as usize;
            let joints = self.edge_recs[i].blueprint_nodes().iter().map(|j| (j.node, j.chainage()));
            joints.chain([(self.edge_a[i], 0.0), (self.edge_b[i], self.edge_len[i])])
        };
        // (in whole mm, so that the heap can order them, the nearest first)
        let mm = |m: f64| (m * 1000.0) as u64;
        next.extend(from.iter().flat_map(|&e| places(e)).map(|(n, _)| Reverse((0, n))));
        while let Some(Reverse((d, n))) = next.pop() {
            if xos.is_empty() || d > mm(USED_NEAR_M) {
                break;
            }
            if !seen.insert(n) {
                continue;
            }
            let ends = self.node_ports[n as usize].ends();
            reached.extend(xos.extract_if(.., |xo| ends.iter().any(|&c| c >> 1 == *xo)));
            let host = self.blueprint_host(n).map(|(e, _, joint)| (e, joint.chainage()));
            for (e, s) in ends.iter().map(|&c| (c >> 1, if c & 1 == 0 { 0.0 } else { self.edge_len[(c >> 1) as usize] })).chain(host) {
                next.extend(places(e).filter(|x| !seen.contains(&x.0)).map(|(to, there)| Reverse((d + mm((there - s).abs()), to))));
            }
        }
        reached
    }

    /// The crossovers line `l`'s two runs go over.
    fn crossed(&self, l: u32) -> impl Iterator<Item = u32> + '_ {
        let back = self.line_back[l as usize].iter().flat_map(|b| &b.path);
        self.line_path(l).iter().chain(back).map(|&p| path_edge(p)).filter(|&e| self.crossover_piece(e))
    }

    /// The rail lines that use or wait for each crossover, read once, before any drop alters their runs.
    pub(in crate::track) fn crossover_users(&self) -> HashMap<u32, Vec<u32>> {
        let mut users = HashMap::<u32, Vec<u32>>::new();
        for l in self.rail_lines() {
            let mut record = |xo| {
                let lines = users.entry(xo).or_default();
                if lines.last() != Some(&l) {
                    lines.push(l);
                }
            };
            self.crossed(l).for_each(&mut record);
            self.kept_uncrossed(l, None, record);
        }
        users
    }

    /// The crossovers line `l` keeps though its runs may not go over them: those of its ways at Terminal ends and those it
    /// waits for. With `among`, any that is not one of them can be left out.
    fn kept_uncrossed(&self, l: u32, among: Option<&[u32]>, mut record: impl FnMut(u32)) {
        #[cfg(test)]
        LINES_ASKED.with_borrow_mut(|lines| lines.push(l));
        let near = |n: &EndStand| among.is_none_or(|xos| {
            let [arrive, depart] = self.end_runs(l, n.station);
            self.turn_ways_reach([&arrive, &depart], xos)
        });
        if self.line_ends(l).iter().any(|(_, n)| n.terminal && near(n)) {
            self.way_crossovers(l, &mut record);
        }
        self.waits_for(l).into_iter().for_each(record);
    }

    /// With turnbacks off, the crossovers line `l` runs over on each of an end's several platforms alone, which the player
    /// bought so that the others can come off (`offer_way_to_platform`): near the end, farther out or at the line's other end.
    pub(in crate::track) fn alone_crossovers(&self, l: u32) -> Vec<u32> {
        let mut out = vec![];
        if self.turnbacks_enabled() {
            return out;
        }
        for (r, at) in self.line_ends(l).into_iter().filter(|x| x.1.terminal) {
            let Some(end) = self.line_runs(l)[r].last().filter(|s| s.node == at.station && s.keys().count_ones() > 1) else { continue };
            for key in (0..u16::BITS).map(|p| 1u16 << p).filter(|key| end.keys() & key != 0) {
                let Some((_, Some(runs))) = self.on_platform_alone(l, r, key, &self.edit_from(l)) else { continue };
                out.extend(runs.iter().flatten().map(|&p| path_edge(p)).filter(|&e| self.crossover_piece(e)));
            }
        }
        out
    }

    /// Line `l` with only the platform `key` (a bit) at the end of its run `r`, and its route so.
    pub(in crate::track) fn on_platform_alone(&self, l: u32, r: usize, key: u16, from: &EditFrom) -> Option<(LineData, Option<[Vec<PathEntry>; 2]>)> {
        let mut d = self.line_data(l)?;
        let last = d.circuit.runs()[r].len().checked_sub(1)?;
        d.circuit.change_stop(r, last, |s| s.pick(key));
        let runs = CycleInput::route(self, l, &d, from.see(self, &d));
        Some((d, runs))
    }

    /// T-5415 section 4.4: the crossovers line `l` uses: those its runs cross, and those on the ways to the other platforms
    /// it turns back on.
    pub(in crate::track) fn line_crossovers(&self, l: u32) -> Vec<u32> {
        let mut out: Vec<u32> = vec![];
        let back = self.back_path(l).unwrap_or_default();
        for e in self.line_path(l).iter().chain(back.iter()).map(|&p| path_edge(p)) {
            // (the mark alone: beside a track narrowed past one end it looks like a merge, and the line still needs it)
            if self.crossover_piece(e) && !out.contains(&e) {
                out.push(e);
            }
        }
        self.way_crossovers(l, |x| {
            if !out.contains(&x) {
                out.push(x);
            }
        });
        out
    }

    /// The crossovers on the ways to the platforms line `l` turns back on besides its own.
    fn way_crossovers(&self, l: u32, record: impl FnMut(u32)) {
        // (a broken line on constructed track is not running and keeps its built ones)
        let planned = !self.line_constructed(l) && !self.edit_from(l).running;
        self.ways_by_view(l, |_| true, if planned { &[View::Planned] } else { &[View::AsBuilt, View::Planned] }, record);
    }

    /// `way_crossovers` at the ends `at` takes, each way as the first of `views` that has one sees it.
    fn ways_by_view(&self, l: u32, at: impl Fn(u32) -> bool, views: &[View], mut record: impl FnMut(u32)) {
        for (r, end) in self.line_ends(l).into_iter().filter(|x| x.1.terminal && at(x.1.station)) {
            let seen: Vec<_> = views.iter().map(|&v| self.lit_ways(l, r, &end, v)).collect();
            for (k, way) in (0..seen[0].len()).flat_map(|k| [(k, 0), (k, 1)]) {
                let Some(way) = seen.iter().find_map(|lit| lit[k].2[way].as_ref()) else { continue };
                way.entries.iter().map(|&p| path_edge(p)).filter(|&e| self.crossover_piece(e)).for_each(&mut record);
            }
        }
    }

    /// Turning station nodes of live line `l` where `l`'s stored turn passes one of `only`, else an unbuilt station or
    /// single track, or none where no turn does. A crossover laid by the game isn't waited for: it would look needed
    /// because of itself.
    pub(in crate::track) fn waited_ends(&self, l: u32, only: Option<&[Passed]>) -> Option<Vec<u32>> {
        self.waited_by(l, |p| match (only, p) {
            (Some(only), _) => only.contains(&p),
            (None, Passed::Station(_)) => true,
            (None, Passed::Single(x)) => !self.is_auto_turnback(x),
        })
    }

    /// `waited_ends` for what `counts` holds.
    fn waited_by(&self, l: u32, counts: impl Fn(Passed) -> bool) -> Option<Vec<u32>> {
        if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) || self.line_broken[l as usize] {
            return None;
        }
        let stops = self.line_stops(l);
        let paths = self.stored_paths(l);
        let [r0, r1] = self.line_run_stops(l);
        let left = |(r, i): (usize, usize)| paths[r][..=i].iter().rev().map(|&p| self.path_nodes(p).0).find(|n| stops.contains(n));
        let mut ends: Option<Vec<u32>> = None;
        self.for_each_past_step([&r0, &r1], paths, |passed, step| {
            if !passed.is_some_and(&counts) {
                return false;
            }
            let ends = ends.get_or_insert_default();
            let end = match step {
                PastStep::Stub { from, to } => [to, from].into_iter().find_map(|(r, i)| Self::stub_arrival(self, stops, paths[r], i)).or_else(|| left(from)),
                PastStep::Shunt { at } => left(at),
            };
            if let Some(n) = end.filter(|n| !ends.contains(n)) {
                ends.push(n);
            }
            false
        });
        ends
    }

    /// The stop of `stops` that the stub walk running on from `path[k]` arrives at.
    fn stub_arrival(net: &Network, stops: &[u32], path: &[PathEntry], mut k: usize) -> Option<u32> {
        loop {
            let n = net.path_nodes(path[k]).1;
            if stops.contains(&n) {
                return Some(n);
            }
            if k + 1 == path.len() || !net.stub_from(path[k]).any(|x| x == path[k + 1]) {
                return None;
            }
            k += 1;
        }
    }

    /// The blueprint crossovers running line `l` needs once the unbuilt platforms and single track its turns pass are
    /// constructed.
    pub(in crate::track) fn waits_for(&self, l: u32) -> Vec<u32> {
        if !self.edit_from(l).running {
            return vec![];
        }
        let Some(ends) = self.waited_ends(l, None) else { return vec![] };
        let crossovers_in_way = self.waited_by(l, |p| matches!(p, Passed::Single(x) if !self.is_auto_turnback(x))).is_some();
        self.needed_crossovers(l, &ends, View { crossovers_in_way, ..View::Waiting })
    }

    /// The blueprint crossovers line `l` can't do without: none for its route where it has a way round without them, else
    /// those on its quickest way with crossovers as the only unbuilt track, but for any it still gets round without. And those
    /// on the ways to the platforms it turns back on at its stations `ends`. `view` says whether unbuilt stations and single track count as there.
    pub(in crate::track) fn needed_crossovers(&self, l: u32, ends: &[u32], view: View) -> Vec<u32> {
        let own = self.edit_from(l).own;
        let way = |planned_crossovers: bool, as_built: &[u32]| {
            let view = LineView { own: [&own, as_built], ..View { planned_crossovers, ..view }.with_pick(self.line_pick[l as usize]) };
            CycleInput::line(self, l, view).and_then(|inp| self.route_cycle(&inp.runs())).filter(|cy| !cy.past)
        };
        let mut out: Vec<u32> = vec![];
        if way(false, &[]).is_none() {
            let Some(cy) = way(true, &[]) else { return vec![] };
            for xo in cy.runs.iter().flatten().map(|&p| path_edge(p)) {
                if !self.edge_built[xo as usize] && self.is_crossover_single(xo) && !own.contains(&xo) && !out.contains(&xo) {
                    out.push(xo);
                }
            }
            if out.len() > 1 {
                for xo in out.clone() {
                    let rest: Vec<u32> = out.iter().copied().filter(|&x| x != xo).collect();
                    if way(false, &rest).is_some() {
                        out = rest;
                    }
                }
            }
        }
        let push = |xo: u32| {
            if !self.edge_built[xo as usize] && !out.contains(&xo) {
                out.push(xo);
            }
        };
        // (a built crossover past a blueprint station that counts as there is no use once it is built)
        self.ways_by_view(l, |n| ends.contains(&n), &[View { planned_stations: view.planned_stations, ..View::AsBuilt }, View::Planned], push);
        out
    }

    pub(in crate::track) fn stored_paths(&self, l: u32) -> [&[PathEntry]; 2] {
        [self.line_path(l), self.line_back[l as usize].as_ref().map_or(&[], |b| &b.path)]
    }

    /// Where each run of rail line `l` ends on a piece of 2+ tracks, with the run, each station once. Only an open line can
    /// infer its missing arrival from its departure.
    pub(in crate::track) fn line_ends(&self, l: u32) -> Vec<(usize, EndStand)> {
        let path = self.line_path(l);
        if path.is_empty() || self.is_bus(l) || self.is_ferry(l) {
            return vec![];
        }
        let kind = self.line_loop(l);
        if kind == super::LoopKind::Circle {
            return vec![];
        }
        let back = self.line_back[l as usize].as_ref().and_then(|b| b.path.last().copied())
            .or_else(|| (kind == super::LoopKind::None).then(|| self.partner_entry(path[0])).flatten());
        let mut out: Vec<(usize, EndStand)> = vec![];
        for (r, a) in [path.last().copied(), back].into_iter().enumerate().filter_map(|(r, a)| Some((r, a?))) {
            if let Some(at) = self.end_stand(a).filter(|at| !out.iter().any(|(_, o)| o.station == at.station)) {
                out.push((r, at));
            }
        }
        out
    }

    /// The runs of line `l` that arrive at and leave its end at `station`.
    pub(in crate::track) fn end_runs(&self, l: u32, station: u32) -> [Vec<PathEntry>; 2] {
        let runs = [self.line_path(l).to_vec(), self.back_path(l).unwrap_or_default()];
        let r = usize::from(!runs[0].last().is_some_and(|&p| self.path_nodes(p).1 == station));
        [runs[r].clone(), runs[crate::track::runs::run_after(self.line_loop(l) != super::LoopKind::None, r)].clone()]
    }

    /// The tracks besides its own that line `l` turns trains back on where its run `r` ends at `at`, nearest first.
    pub(in crate::track) fn lit_tracks(&self, l: u32, r: usize, at: &EndStand) -> Vec<(usize, TrackId)> {
        self.end_tracks(at, crate::track::runs::end_stop(self.line_runs(l), r, at.station), false)
    }

    /// Each platform of `lit_tracks` with the ways in and out of it that `view` finds.
    pub(in crate::track) fn lit_ways(&self, l: u32, r: usize, at: &EndStand, view: View) -> Vec<(usize, TrackId, [Option<AltWay>; 2])> {
        let lit = self.lit_tracks(l, r, at);
        if lit.is_empty() {
            return vec![];
        }
        let line = self.end_runs(l, at.station);
        let tracks: Vec<_> = lit.iter().map(|x| x.1).collect();
        let ways = self.turn_ways(at.station, &tracks, [&line[0], &line[1]], view);
        lit.into_iter().zip(ways).map(|((slot, t), w)| (slot, t, w)).collect()
    }
}
