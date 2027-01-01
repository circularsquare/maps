//! A network cut to part of its stations (docs/architecture.md "Real networks").
//!
//! After it no dropped station is left, each line runs only between kept stations, and every line left can turn round at
//! both ends. Every edit is free, and none can be undone.

use super::*;
use crate::track::names::{end_names, rename_ends};
use crate::track::net::{path_part, CycleInput, IssueTarget, View};
use crate::track::runs::run_visits;
use crate::track::world::CutLine;

/// What `cut_regions` had to give up besides the dropped stations, by name.
#[derive(Default)]
pub struct Cut {
    /// Line, whether at its first end, and the stops taken off that new end so trains could turn round.
    pub lost: Vec<(String, bool, Vec<String>)>,
    /// Lines with two or more stops left that found no way to turn round.
    pub unturned: Vec<String>,
}

/// A line's stops in order, per neighbouring pair the stations its trains pass between the two, either way, and per stop
/// those they run through past it before they come back.
struct Route {
    stops: Vec<u32>,
    passed: Vec<Vec<u32>>,
    turned: Vec<Vec<u32>>,
}

/// Neighbouring stops one line keeps.
struct Stretch {
    /// The line it is cut from, or the whole of.
    line: u32,
    route: Route,
    /// Which of its two ends the cut made, or took the turn from.
    new_ends: [bool; 2],
}

/// A line as it was, where the cut changes it.
struct Was {
    name: String,
    /// Those of the two ends, where the line is named after them.
    names: Option<[String; 2]>,
    /// Trains an hour per row, where it ran.
    rates: Option<[f64; ROWS]>,
}

impl Route {
    fn of(net: &Network, l: u32) -> Route {
        let stops = net.line_stops(l).to_vec();
        let mut passed = vec![vec![]; stops.len().saturating_sub(1)];
        let mut turned = vec![vec![]; stops.len()];
        let Some(input) = CycleInput::line(net, l, View::Planned) else { return Route { stops, passed, turned } };
        let runs = input.runs();
        let back = net.line_back[l as usize].as_ref().map_or(&[][..], |b| &b.path);
        for (r, path) in [net.line_path(l), back].into_iter().enumerate() {
            if path.is_empty() {
                continue;
            }
            let own = &net.line_runs(l)[r];
            let serves = |j: usize| own.get(j).map_or(runs.runs[r][j], |s| s.serves);
            let visits = run_visits(net, &runs, r, path);
            // (a station can be on the line twice, so each stop is looked for from the one before)
            let find = |from: usize, st: u32| if r == 0 {
                (from..stops.len()).find(|&i| stops[i] == st)
            } else {
                (0..=from).rev().find(|&i| stops[i] == st)
            };
            let Some(mut at) = find(if r == 0 { 0 } else { stops.len() - 1 }, serves(0)) else { continue };
            let stations = |part: &[PathEntry]| -> Vec<u32> {
                part.first().map(|&p| net.path_nodes(p).0).into_iter().chain(part.iter().map(|&p| net.path_nodes(p).1)).filter(|&n| net.is_station(n)).collect()
            };
            turned[at].extend(stations(&path[..visits.at[0] as usize]));
            for j in 1..visits.at.len() {
                let Some(next) = find(at, serves(j)) else { continue };
                let hop = stations(&path[visits.at[j - 1] as usize..visits.at[j] as usize]);
                // Trains can turn past a stop and come back through it, which isn't on the way to the next one.
                let left = hop.iter().rposition(|&n| n == runs.runs[r][j - 1]).map_or(0, |i| i + 1);
                let there = hop[left..].iter().position(|&n| n == runs.runs[r][j]).map_or(hop.len(), |i| left + i);
                turned[at].extend(&hop[..left]);
                for gap in &mut passed[at.min(next)..at.max(next)] {
                    gap.extend(&hop[left..there]);
                }
                turned[next].extend(&hop[there..]);
                at = next;
            }
            turned[at].extend(stations(&path[visits.at.last().map_or(0, |&i| i as usize)..]));
        }
        Route { stops, passed, turned }
    }

    /// Whether trains run on past any of `nodes`, stopping there or not.
    fn runs_past(&self, nodes: &[u32], circle: bool) -> bool {
        let inner = if circle { &self.stops[..] } else { self.stops.get(1..self.stops.len().saturating_sub(1)).unwrap_or(&[]) };
        inner.iter().chain(self.passed.iter().flatten()).any(|n| nodes.contains(n))
    }

    fn part(&self, from: usize, to: usize) -> Route {
        Route { stops: self.stops[from..=to].to_vec(), passed: self.passed[from..to].to_vec(), turned: self.turned[from..=to].to_vec() }
    }

    /// The stretches of two or more stops left without the stations `gone`, to be laid again. The line as it is where trains
    /// ran through none of them.
    fn cut(mut self, l: u32, gone: &HashSet<u32>) -> Result<Stretch, Vec<Stretch>> {
        let n = self.stops.len();
        let closed = crate::track::net::stops_closed(&self.stops);
        let through = |part: &[Vec<u32>]| part.iter().flatten().any(|s| gone.contains(s));
        let mut joined: Vec<bool> = (1..n).map(|i| {
            let ring_turn = closed && (through(&self.turned[i - 1..i]) || i + 1 == n && through(&self.turned[i..]));
            !gone.contains(&self.stops[i - 1]) && !gone.contains(&self.stops[i]) && !through(&self.passed[i - 1..i]) && !ring_turn
        }).collect();
        if joined.iter().all(|&j| j) && !through(&self.turned) {
            return Ok(Stretch { line: l, route: self, new_ends: [false; 2] });
        }
        if closed {
            // A ring starts anew just past a break, so no stretch runs over its first stop.
            let k = joined.iter().position(|&j| !j).unwrap() + 1;
            self.stops.pop();
            self.turned.pop();
            self.stops.rotate_left(k % (n - 1));
            self.turned.rotate_left(k % (n - 1));
            self.passed.rotate_left(k % (n - 1));
            self.passed.pop();
            joined.rotate_left(k % (n - 1));
            joined.pop();
        }
        let n = self.stops.len();
        let mut out = vec![];
        let mut from = 0;
        for i in 0..n {
            if joined.get(i) == Some(&true) {
                continue;
            }
            if i > from {
                // (a turn lost at a stop between the ends can be left out by moving either end in)
                let new_ends = [closed || from > 0 || through(&self.turned[from..i]), closed || i + 1 < n || through(&self.turned[from + 1..=i])];
                out.push(Stretch { line: l, route: self.part(from, i), new_ends });
            }
            from = i + 1;
        }
        Err(out)
    }
}

impl TrackApi {
    /// Leave only the stations not in `dropped`, with the lines that run between them.
    pub fn cut_regions(&mut self, dropped: &[u32]) -> Result<Cut, String> {
        crate::progress::step("cutting the network");
        let money = (self.cash, self.fleet);
        let auto = std::mem::replace(&mut self.w.net.auto_crossovers, true);
        let out = self.cut_to(&self.stop_nodes(dropped).into_iter().collect());
        self.w.net.auto_crossovers = auto;
        (self.cash, self.fleet) = money;
        self.mend = Default::default();
        self.w.forget_history();
        self.forget_edits();
        out
    }

    fn cut_to(&mut self, gone: &HashSet<u32>) -> Result<Cut, String> {
        let mut out = Cut::default();
        let near: Vec<u32> = {
            let part = self.parts_of_track();
            let cut: HashSet<u32> = gone.iter().map(|&n| part[n as usize]).collect();
            (0..part.len() as u32).filter(|&n| self.w.net.is_station(n) && cut.contains(&part[n as usize])).collect()
        };
        let stopped_at = self.stations_stopped_at();
        let ran = self.w.line_rates_all();

        let mut kept = vec![];
        let mut was = BTreeMap::new();
        for l in self.w.net.rail_lines().collect::<Vec<_>>() {
            match Route::of(&self.w.net, l).cut(l, gone) {
                Ok(whole) => kept.push(whole),
                Err(left) => {
                    was.insert(l, self.line_was(l));
                    if left.is_empty() {
                        self.remove_cut_line(l)?;
                    }
                    kept.extend(left);
                }
            }
        }

        // The line each stretch became, with the line it was. A line's first stretch takes its id and is laid last, as the
        // others are read from the line.
        let mut changed: Vec<(u32, u32)> = vec![];
        for k in (0..kept.len()).rev() {
            let line = kept[k].line;
            let Some(old) = was.get(&line) else { continue };
            let id = if k > 0 && kept[k - 1].line == line { self.new_line_id() } else { line };
            match self.end_stretch(id, k, &kept, old.rates.is_some(), gone) {
                Some([first, last]) => {
                    let route = &kept[k].route;
                    let n = route.stops.len();
                    for (start, off) in [(true, &route.stops[..first]), (false, &route.stops[n - last..])] {
                        if !off.is_empty() {
                            out.lost.push((old.name.clone(), start, off.iter().map(|&s| self.w.net.station_name(s).to_owned()).collect()));
                        }
                    }
                    kept[k].route = route.part(first, n - 1 - last);
                    changed.push((id, line));
                }
                None => {
                    out.unturned.push(old.name.clone());
                    kept[k].route = Route { stops: vec![], passed: vec![], turned: vec![] };
                }
            }
        }
        for &l in was.keys() {
            if self.w.net.line_ok(l) && !changed.iter().any(|x| x.0 == l) {
                self.remove_cut_line(l)?;
            }
        }

        let changed = self.join_alike(changed)?;
        for (id, from) in &changed {
            let net = &mut self.w.net;
            if let Some((old, new)) = was[&from[0]].names.as_ref().zip(end_names(net, net.line_stops(*id))) {
                net.line_name[*id as usize] = rename_ends(&net.line_name[*id as usize], old, &new);
            }
        }
        self.remove_unused(gone, &near, &stopped_at)?;
        let cut: Vec<CutLine> = changed.into_iter().map(|(id, from)| CutLine { id, trains: self.cut_trains(id, &from, &was), from }).collect();
        self.w.settle_cut(&ran, &cut).map_err(|e| format!("the cut lines' trains: {e:?}"))?;
        Ok(out)
    }

    fn remove_cut_line(&mut self, l: u32) -> Result<(), String> {
        self.w.apply(Op::Line { id: l, data: None }).map(|_| ()).map_err(|e| format!("line {l} stays: {e:?}"))
    }

    fn line_was(&self, l: u32) -> Was {
        let (net, svc) = (&self.w.net, &self.w.svc.lines[l as usize]);
        let rates = svc.running.then(|| std::array::from_fn(|row| {
            let slot = net.row_slot(l as usize, row);
            svc.trains[slot] as f64 * 3600.0 / svc.round_trip[slot]
        }));
        Was { name: net.line_name[l as usize].clone(), names: end_names(net, net.line_stops(l)), rates }
    }

    /// Lay stretch `k` of `kept` as line `id`, with as few stops off its new ends as let trains turn round there. How many
    /// went off each end, or None where it can't be laid. The line it is cut from is still there, and `runs` or not.
    fn end_stretch(&mut self, id: u32, k: usize, kept: &[Stretch], runs: bool, gone: &HashSet<u32>) -> Option<[usize; 2]> {
        let Stretch { route: Route { stops, .. }, new_ends, line } = &kept[k];
        for off in 0..=if runs { stops.len() - 2 } else { 0 } {
            for last in 0..=off {
                let first = off - last;
                if first > 0 && !new_ends[0] || last > 0 && !new_ends[1] {
                    continue;
                }
                let stops = &stops[first..stops.len() - last];
                let mut ends = vec![];
                for (new, st) in new_ends.iter().zip([stops[0], stops[stops.len() - 1]]) {
                    if *new {
                        ends.extend(self.new_terminal(st, k, kept));
                    }
                }
                let (data, from) = (self.stretch_data(*line, stops, *new_ends, gone),self.w.net.edit_from(*line));
                let sketched = if ends.is_empty() { None } else { self.w.sketch(Op::Batch(ends.clone()), false).ok() };
                let (op, why) = self.cycle_line(id, data, from);
                if let Some(inv) = sketched {
                    self.w.unsketch(inv);
                }
                ends.push(op);
                let op = Op::Batch(ends);
                if (!runs || why.is_none() && self.stays_between(id, &op, *new_ends, gone)) && self.w.apply(op).is_ok() {
                    return Some([first, last]);
                }
            }
        }
        None
    }

    /// Whether line `id` as `op` lays it runs through no station of `gone`, and turns at its new ends before the next station.
    fn stays_between(&mut self, id: u32, op: &Op, new_ends: [bool; 2], gone: &HashSet<u32>) -> bool {
        let Ok(inv) = self.w.sketch(op.clone(), false) else { return false };
        let Route { stops, passed, turned } = Route::of(&self.w.net, id);
        let inside = !passed.iter().chain(&turned).flatten().any(|n| gone.contains(n))
            && new_ends.into_iter().zip([0, turned.len() - 1]).all(|(new, i)| {
                let own = self.stop_nodes(&[stops[i]]);
                !new || turned[i].iter().all(|n| own.contains(n))
            });
        self.w.unsketch(inv);
        inside
    }

    /// A Terminal at `st`, a new end of stretch `k`, where no other kept line runs on past it. Without one, trains turn on
    /// one platform alone.
    fn new_terminal(&self, st: u32, k: usize, kept: &[Stretch]) -> Vec<Op> {
        let net = &self.w.net;
        let nodes = self.stop_nodes(&[st]);
        let circle = |s: &Stretch| s.route.stops.len() > 1 && s.route.stops.first() == s.route.stops.last() && net.line_loop(s.line) == LoopKind::Circle;
        if kept.iter().enumerate().any(|(i, s)| i != k && s.route.runs_past(&nodes, circle(s))) {
            return vec![];
        }
        let mut ops = vec![];
        for node in nodes {
            let Some(mut data) = net.station_data(node) else { continue };
            if self.no_terminal(node, &data) || data.upgrades & crate::track::upgrades::TERMINAL != 0 {
                continue;
            }
            data.upgrades |= crate::track::upgrades::TERMINAL;
            ops.push(Op::Station { node, data: Some(data) });
        }
        ops
    }

    /// Line `line` with only `stops`.
    fn stretch_data(&self, line: u32, stops: &[u32], new_ends: [bool; 2], gone: &HashSet<u32>) -> LineData {
        let net = &self.w.net;
        let old = net.line_data(line).unwrap();
        let mut d = if crate::track::net::stops_closed(&old.stops) {
            // A ring becomes a line there and back, whose two ways the ring's one or two laps don't hold.
            LineData { circuit: Default::default(), stops: stops.to_vec(), one_way: false, loop_kind: LoopKind::None, ..old }
        } else {
            let mut d = super::lines::line_without(net, line, &old, |s| stops.contains(&s.serves) && !gone.contains(&s.node));
            // A stop on another platform each way would be made twice once it is an end, with a turn past it between.
            let twice: Vec<bool> = d.circuit.runs().iter().map(|run| run.len() > 1 && run[0].serves == run[1].serves).collect();
            d.drop_stops(net, |r, i, _| i != 1 || !new_ends[r] || !twice[r]);
            d.sync_stops(net);
            d
        };
        d.only.retain(|x| stops.contains(&x.0));
        (d.path, d.back) = (vec![], None);
        d
    }

    /// Make lines of `changed` left alike one line. Each line left, with the lines it was.
    fn join_alike(&mut self, mut changed: Vec<(u32, u32)>) -> Result<Vec<(u32, Vec<u32>)>, String> {
        changed.sort_unstable();
        let mut out: Vec<(u32, Vec<u32>)> = vec![];
        for (id, line) in changed {
            let net = &self.w.net;
            let alike = |m: u32| net.line_stops(m) == net.line_stops(id) && net.line_type(m) == net.line_type(id) && net.line_cars[m as usize] == net.line_cars[id as usize];
            if let Some((_, from)) = out.iter_mut().find(|x| alike(x.0)) {
                from.push(line);
                self.remove_cut_line(id)?;
            } else {
                out.push((id, vec![line]));
            }
        }
        Ok(out)
    }

    /// The trains that give line `id` the trains an hour of the lines `from` together.
    fn cut_trains(&self, id: u32, from: &[u32], was: &BTreeMap<u32, Was>) -> [u32; ROWS] {
        let (net, svc) = (&self.w.net, &self.w.svc.lines[id as usize]);
        let unit = if svc.paired() { 2 } else { 1 };
        std::array::from_fn(|row| {
            let rate: f64 = from.iter().filter_map(|l| was[l].rates).map(|r| r[row]).sum();
            let trains = rate * svc.round_trip[net.row_slot(id as usize, row)] / 3600.0;
            if rate > 0.0 { unit * ((trains / unit as f64).round() as u32).max(1) } else { 0 }
        })
    }

    fn stations_stopped_at(&self) -> HashSet<u32> {
        let stops: Vec<u32> = self.w.net.rail_lines().flat_map(|l| {
            self.w.net.line_stops(l).iter().copied().chain(self.w.net.line_runs(l).iter().flatten().map(|s| s.node))
        }).collect();
        self.stop_nodes(&stops).into_iter().collect()
    }

    /// Per node, a number shared by every node its track leads to.
    fn parts_of_track(&self) -> Vec<u32> {
        fn top(up: &mut [u32], mut n: u32) -> u32 {
            while up[n as usize] != n {
                up[n as usize] = up[up[n as usize] as usize];
                n = up[n as usize];
            }
            n
        }
        let net = &self.w.net;
        let mut up: Vec<u32> = (0..net.node_count() as u32).collect();
        for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
            let a = top(&mut up, net.edge_a[e as usize]);
            for n in net.stops_cut_on(e).chain([net.edge_b[e as usize]]) {
                let b = top(&mut up, n);
                up[b as usize] = a;
            }
        }
        (0..up.len() as u32).map(|n| top(&mut up, n)).collect()
    }

    /// Take away the stations `gone`, those of `near` that lost their last line, and the track around them no line uses.
    /// `near`: the stations whose track led to a dropped one before the cut.
    fn remove_unused(&mut self, gone: &HashSet<u32>, near: &[u32], stopped_at: &HashSet<u32>) -> Result<(), String> {
        let still = self.stations_stopped_at();
        let part = self.parts_of_track();
        let around: HashSet<u32> = near.iter().map(|&n| part[n as usize]).collect();
        let net = &self.w.net;
        let mut used: HashSet<(u32, u32)> = HashSet::new();
        // (another way to turn that a kept line had past a dropped station goes with it)
        let stays = |way: &[PathEntry]| !way.iter().any(|&p| gone.contains(&net.path_nodes(p).0) || gone.contains(&net.path_nodes(p).1));
        for l in self.w.net.rail_lines() {
            let ways = self.w.svc.lines[l as usize].ends.iter().flat_map(|end| &end.alts)
                .map(|alt| [&alt.way_in.entries[..], &alt.way_out.entries[..]]).filter(|ways| ways.iter().all(|way| stays(way))).flatten();
            used.extend(self.w.net.stored_paths(l).into_iter().chain(ways).flatten().map(|&p| (path_edge(p), path_part(p))));
        }
        let (mut edges, mut parts) = (vec![], vec![]);
        for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && around.contains(&part[net.edge_a[e as usize] as usize])) {
            for k in (0..=net.stops_cut_on(e).count() as u32).filter(|&k| !used.contains(&(e, k))) {
                edges.push(e);
                parts.push(k);
            }
        }
        let mut stations: Vec<u32> = gone.iter().copied().filter(|&n| net.is_station(n)).collect();
        stations.extend(near.iter().filter(|n| !gone.contains(n) && stopped_at.contains(n) && !still.contains(n)));
        if self.delete_parts(&edges, &parts, &stations) != 0 {
            let net = &self.w.net;
            let why: Vec<String> = self.issues.iter().map(|i| match i.named() {
                IssueTarget::Station(n) => format!("{i:?} at {}", net.station_name(n)),
                _ => format!("{i:?}"),
            }).collect();
            return Err(format!("the track outside stays: {}", why.join(", ")));
        }
        self.pay_owed();
        Ok(())
    }
}
