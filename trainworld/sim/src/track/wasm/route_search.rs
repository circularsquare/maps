//! Loop turns, stop slot ordering and reachability.

use super::*;
use crate::track::net::path_part;
use crate::track::runs::{RunStop, Runs};
use crate::track::shunt::Reversal;

/// Whether a line's stops are a loop's (T-798): its last stop is its first.
pub(super) fn closed(stops: &[u32]) -> bool {
    stops.len() >= 3 && stops[0] == stops[stops.len() - 1]
}

/// `d`'s stored return run when it carries a non-empty path.
fn stored_back(d: &LineData) -> Option<&crate::track::net::RoutedBack> {
    d.back.as_ref().filter(|b| !b.path.is_empty())
}

/// Return path for `d`: stored return when present, else reversed `d.path` for an open line and empty for a loop.
pub(super) fn line_back(net: &Network, d: &LineData) -> Vec<PathEntry> {
    net.return_path(&d.stops, &d.path, stored_back(d).map(|b| b.path.as_slice()))
}

/// Effective-seconds cost of `d` under the one cycle coster (R21).
pub(super) fn line_cycle_cost(net: &Network, id: u32, d: &LineData) -> Option<f64> {
    let inp = crate::track::net::CycleInput::filled(net, id, d, crate::track::net::View::AsBuilt)?;
    let back = line_back(net, d);
    net.cycle_cost(&inp.runs(), &[d.path.clone(), back])
}

/// Real round-trip seconds of `d` (cycle cost plus non-end stop dwells), for comparing open lines and loops.
fn line_real_cycle_cost(net: &Network, id: u32, d: &LineData) -> Option<f64> {
    let inp = crate::track::net::CycleInput::filled(net, id, d, crate::track::net::View::AsBuilt)?;
    let cr = inp.runs();
    let back = line_back(net, d);
    let cost = net.cycle_cost(&cr, &[d.path.clone(), back])?;
    let kind = if closed(&d.stops) {
        if d.balloon() { LoopKind::Balloon } else { LoopKind::Circle }
    } else {
        LoopKind::None
    };
    // Each train makes one lap, while the cycle price includes all laps.
    let trips = if kind == LoopKind::None { 1 } else { cr.runs.iter().filter(|r| !r.is_empty()).count() };
    Some(cr.real_cost_s(cost, kind) / trips as f64)
}

/// Partway reversals of `d` per round trip (lap 0 for a closed loop, both runs for an open line).
fn line_partway_reversals(net: &Network, d: &LineData) -> usize {
    if closed(&d.stops) {
        net.partway(&[&d.path], usize::from(d.balloon()))
    } else {
        let back = line_back(net, d);
        net.partway(&[&d.path, &back], 2)
    }
}

/// Open line `line` closed into a circle at its first stop, on existing track, with every stop it has where that gives one:
/// each lap makes the stops its way makes, or else `by_passing_laps`. Failing both, what the line's list of stops gives.
pub(super) fn circle_data(net: &Network, line: u32) -> Option<LineData> {
    let cur = net.line_data(line)?;
    let stops = &cur.stops;
    if cur.bus.is_some() || cur.ferry.is_some() || cur.path.is_empty() || stops.len() < 2 || closed(stops) {
        return None;
    }
    let from = net.edit_from(line);
    let route = |d: &LineData| super::platforms::route_existing(net, line, d, false, from.see(net, d));
    let list = [&stops[..], &stops[..1]].concat();
    if !cur.one_way && cur.circuit.runs().iter().all(|run| run.len() >= 2) {
        let ways = crate::track::runs::close_runs(cur.circuit.runs());
        let circle = |laps: Runs| {
            let mut d = LineData { loop_kind: LoopKind::Circle, circuit: cur.circuit.with_runs(net, laps), ..cur.clone() };
            super::platforms::settle_edit(net, line, &mut d, true);
            d
        };
        let back = line_back(net, &cur);
        let once_round = |ld: &LineData| goes_round(net, &cur.path, &ld.path) && goes_round(net, &back, &line_back(net, ld));
        let d = circle(ways.clone());
        let routed = route(&d);
        if routed.as_ref().is_some_and(once_round) {
            return Some(d);
        }
        // The list asks for these same laps, and its circle needs lap 0 to go round.
        let listed = ways[0].iter().map(|s| s.serves).eq(list.iter().copied()) && ways[1].iter().rev().map(|s| s.serves).eq(list.iter().copied());
        if listed && !ways.iter().flatten().any(RunStop::is_pinned) && routed.is_some_and(|ld| !goes_round(net, &cur.path, &ld.path)) {
            return None;
        }
        if let Some(d) = by_passing_laps(net, once_round, ways, circle, route) {
            return Some(d);
        }
    }
    let d = super::lines::listed_data(net, line, &list)?;
    route(&d).is_some_and(|ld| goes_round(net, &cur.path, &ld.path)).then_some(d)
}

/// The circle (`circle` of its laps, routed by `route`) whose stops with platforms for one direction only are made by the lap
/// that passes them, not by the way in `ways` that made them: on its way to one, an open line can go round the ring again,
/// which no lap does. None without such a stop.
fn by_passing_laps(net: &Network, once_round: impl Fn(&LineData) -> bool, ways: Runs, circle: impl Fn(Runs) -> LineData, route: impl Fn(&LineData) -> Option<LineData>) -> Option<LineData> {
    let first = ways[0][0].serves;
    // (platforms still to be constructed don't tell their directions apart yet)
    let one_way = |s: &RunStop| s.serves != first && crate::track::runs::one_way_by_track(net, s.node) && !net.has_blueprint_platforms(s.node);
    let [(rest0, out), (rest1, back)] = ways.map(|way| way.into_iter().partition::<Vec<_>, _>(one_way));
    if rest0.is_empty() && rest1.is_empty() || out.len() < 3 || back.len() < 3 {
        return None;
    }
    let d = circle([out, back]);
    let once = route(&d).filter(once_round)?;
    let once_back = line_back(net, &once);
    let d = circle(crate::track::runs::put_on_passing_laps(net, &d.circuit, [&once.path, &once_back], &[rest0, rest1])?);
    let ld = route(&d)?;
    (goes_round(net, &once.path, &ld.path) && goes_round(net, &once_back, &line_back(net, &ld))).then_some(d)
}

/// Whether `lap` closes without running back over any stretch `(piece, part)` of the track `open` it was closed from.
fn goes_round(net: &Network, open: &[PathEntry], lap: &[PathEntry]) -> bool {
    if lap.is_empty() || net.cycle_gap(&[lap]).is_some() {
        return false;
    }
    // Count by (piece, part), ignoring track and direction: a mid-piece end stop splits its piece into two
    // distinct stretches, while doubling back over run 0's own track revisits the same stretch.
    !open.iter().any(|&q| {
        let seg = (path_edge(q), path_part(q));
        lap.iter().filter(|&&p| (path_edge(p), path_part(p)) == seg).count()
            > open.iter().filter(|&&p| (path_edge(p), path_part(p)) == seg).count()
    })
}

/// Tier 5 (R36): whether closing `line` into a circle at its first stop (`set_stops` on `stops + [stops[0]]`) routes
/// on existing track as a Circle that `goes_round`.
pub(super) fn close_offer(net: &Network, line: u32) -> bool {
    circle_data(net, line).is_some()
}

/// T-3021: a line's end turned around a loop of track: the line's new stops, handed lap, and the stop before the
/// branch, whose marker offers it.
#[derive(Debug, PartialEq)]
pub(super) struct Turn {
    pub(super) stops: Vec<u32>,
    pub(super) lap: Vec<PathEntry>,
    pub(super) branch: u32,
}

/// A path's node list, `path.len() + 1` nodes.
pub(super) fn nodes_of(net: &Network, path: &[PathEntry]) -> Vec<u32> {
    path.first().map_or(vec![], |&f| std::iter::once(net.path_nodes(f).0).chain(path.iter().map(|&p| net.path_nodes(p).1)).collect())
}

/// Whether a run on `path` goes over station `s` at most once and never reverses there.
pub(super) fn runs_through(net: &Network, path: &[PathEntry], s: u32) -> bool {
    let mut path = path.to_vec();
    // A proposed lane change lists the part it crosses once per track.
    path.dedup_by_key(|p| net.path_nodes(*p));
    nodes_of(net, &path).into_iter().filter(|&n| n == s).count() <= 1
        && !net.path_reversals(&path).into_iter().any(|k| net.path_nodes(path[k]).0 == s)
}

/// The `LineData` a tier-7 turn commits (`turn_end`), shared with `turn_offers` (R36).
pub(super) fn turn_data(net: &Network, line: u32, t: &Turn) -> Option<LineData> {
    let kind = net.lap_kind(&t.stops, &t.lap);
    if kind == LoopKind::None {
        return None;
    }
    let mut d = net.line_data(line)?;
    let closing = !closed(&d.stops);
    // Both of the open line's runs supply platform choices for the first lap.
    let mut old = d.circuit.runs().clone();
    if !closing {
        // Autofill reserves the last visit for the closing arrival, now at the new start.
        crate::track::runs::rotate_lap(&mut old[0], t.stops[0]);
    }
    let mut runs = crate::track::runs::autofill(net, &old, &t.stops, true, crate::track::runs::PathHint::Stops(&t.lap));
    if d.one_way {
        let [lap, _] = runs;
        d.circuit.run_once(net, lap);
    } else {
        // Both laps can reach a stem stop on the same side. Its own arrival owns the time, even when unset.
        let [out, back] = old;
        runs[1] = crate::track::runs::return_lap(net, &runs[0], &[back, out].concat(), &t.lap);
        d.circuit.set_runs(net, runs);
    }
    d.path = t.lap.clone();
    d.loop_kind = kind;
    d.back = None;
    if !d.one_way && d.circuit.runs()[1].is_empty() {
        super::lines::single_lap(net, &mut d);
    }
    if closing {
        super::platforms::settle_edit(net, line, &mut d, true);
        super::lines::close_way(net, line, &mut d);
    }
    Some(d)
}

/// Tier 7 (R36): the turns `line`'s ends can take (either end of an open line, or the first stop's end of a balloon),
/// each accepted only when `route_existing(turn_data)` closes a cycle on existing track that the line now does not beat
/// under `net::quicker` (quicker round trip, fewer partway reversals only breaking a tie). Bus and ferry lines take none.
pub(super) fn turn_offers(net: &Network, line: u32) -> Vec<Turn> {
    let Some(cur) = net.line_data(line) else { return vec![] };
    if !net.line_ok(line) || cur.bus.is_some() || cur.ferry.is_some() || cur.stops.len() < 2 || cur.path.is_empty() {
        return vec![];
    }
    let from = net.edit_from(line);
    let old_past = crate::track::net::CycleInput::of(net, line, &cur, from.see(net, &cur))
        .is_some_and(|inp| net.cycle_past(&inp.runs(), &[cur.path.clone(), line_back(net, &cur)]));
    let Some(old_cost) = line_real_cycle_cost(net, line, &cur) else { return vec![] };
    let old_rev = line_partway_reversals(net, &cur);
    let tram = net.line_tram(line);
    let own = net.line_run_stops(line);
    let e = net.shunt_m(&own);

    let accept = |stops: Vec<u32>, lap: Vec<PathEntry>, branch: u32| -> Option<Turn> {
        if !closed(&stops) || stops.windows(2).any(|w| w[0] == w[1]) {
            return None;
        }
        let listed = |n: u32| [&stops, &own[0], &own[1]].iter().any(|l| l.contains(&n)).then_some(n);
        let made = crate::track::runs::lap_stops(net, &lap, listed).into_iter().map(|(s, _)| s.node).collect();
        let t = Turn { stops: made, lap, branch };
        let d = turn_data(net, line, &t)?;
        let ld = super::platforms::route_existing(net, line, &d, false, from.see(net, &d))?;
        if ld.path.is_empty() || net.cycle_gap(&[&ld.path]).is_some() {
            return None;
        }
        let new_past = crate::track::net::CycleInput::of(net, line, &ld, from.see(net, &ld))
            .is_some_and(|inp| net.cycle_past(&inp.runs(), &[ld.path.clone(), line_back(net, &ld)]));
        if new_past != old_past {
            return (!new_past).then_some(t);
        }
        let rev = line_partway_reversals(net, &ld);
        line_real_cycle_cost(net, line, &ld)
            .is_some_and(|c| !crate::track::net::quicker((old_cost, old_rev), (c, rev)))
            .then_some(t)
    };

    let stops = &cur.stops;
    let path = &cur.path;
    if closed(stops) {
        if !cur.balloon() {
            return vec![];
        }
        let fwd = crate::track::runs::run_nodes(cur.circuit.runs(), stops, 0);
        let n = fwd.len();
        let sn = net.stop_nodes_for(path, &own[0]);
        let Some((at, _)) = net.match_rows(&sn.nodes, &fwd, &net.line_stands(line), &net.stop_turns(e, &sn, path), net.line_rules(line).with_ones(&[]), &sn.arr) else {
            return vec![];
        };
        let Some((round, k)) = net.loop_back(path, false, sn.path_from(at[open_prefix(&fwd)]), old_cost, tram) else {
            return vec![];
        };
        let k = sn.at[k];
        let Some(f) = (1..n).find(|&i| at[i] > k) else { return vec![] };
        let mut new: Vec<u32> = (f..n).filter(|&i| at[i] > k).map(|i| fwd[i]).collect();
        new.push(fwd[f]);
        let j = sn.path_from(at[f]);
        let mut lap = path[j..].to_vec();
        lap.extend(round);
        lap.extend_from_slice(&path[sn.path_from(k)..j]);
        return accept(new, lap, fwd[f]).into_iter().collect();
    }

    let open_end = |end_stops: &[u32], back_nodes: &[u32], end_path: &[PathEntry], way_back: Option<&[PathEntry]>, run: u8| -> Option<Turn> {
        let n = end_stops.len();
        if n < 2 || end_path.is_empty() {
            return None;
        }
        let (round, pk) = net.loop_back(end_path, true, end_path.len() + 1, old_cost, tram)?;
        let last = round.last().copied();
        let mut lap = end_path.to_vec();
        lap.extend(round);
        let sn = net.stop_nodes_for(end_path, &own[run as usize]);
        let k = sn.at[pk];
        let (at, stopped) = net.match_rows(&sn.nodes, end_stops, &net.line_stands(line), &net.stop_turns(e, &sn, end_path), net.line_rules(line).for_run(run), &sn.arr)?;
        let branch = (0..n).rev().find(|&i| at[i] <= k && (i == 0 || stopped[i]))?;
        let mut new = end_stops.to_vec();
        new.extend((0..n - 1).rev().filter(|&i| at[i] <= k).map(|i| back_nodes[i]));
        match way_back.zip(last).and_then(|(b, l)| b.iter().rposition(|&p| net.steps_on(l, p)).map(|i| &b[i..])) {
            Some(t) => lap.extend_from_slice(t),
            None => lap.extend(end_path[..pk].iter().rev().map(|&p| net.reverse_entry(p))),
        }
        accept(new, lap, end_stops[branch])
    };

    let fwd_nodes = crate::track::runs::run_nodes(cur.circuit.runs(), stops, 0);
    let real_back = stored_back(&cur);
    let r1_in_order = if real_back.is_some() { crate::track::runs::run_nodes(cur.circuit.runs(), stops, 1) } else { fwd_nodes.clone() };
    let back_stops: Vec<u32> = real_back.map_or_else(|| fwd_nodes.iter().rev().copied().collect(), |_| cur.return_rows().0);
    let back_path = net.return_path(stops, path, real_back.map(|b| b.path.as_slice()));
    let fwd_rev: Vec<u32> = fwd_nodes.iter().rev().copied().collect();
    let r1_return: &[u32] = if real_back.is_some() && !net.exact_asymmetric(line) && fwd_rev.len() == back_stops.len() { &fwd_rev } else { &back_stops };
    let mut out: Vec<Turn> = open_end(&fwd_nodes, &r1_in_order, path, real_back.map(|b| b.path.as_slice()), 0).into_iter().collect();
    out.extend(open_end(&back_stops, r1_return, &back_path, real_back.is_some().then_some(path.as_slice()), 1));
    if out.len() == 2 && out[0].branch == out[1].branch {
        out.pop();
    }
    out
}

/// Where a loop's stops start coming back (T-3021): the least index i whose later stops all come
/// before it too, so `stops[..=i]` is the open line it was turned from (a circle less its closing
/// stop).
pub(super) fn open_prefix(stops: &[u32]) -> usize {
    (0..stops.len()).find(|&i| stops[i + 1..].iter().all(|s| stops[..=i].contains(s))).unwrap_or(stops.len() - 1)
}

/// Tier 8: a balloon's branch stop read from its stored lap 0 — the last stop at or before the first node the lap
/// visits a second time (after any turnaround tail at its first stop).
pub(super) fn unturn_at(net: &Network, line: u32) -> Option<u32> {
    let stops = net.line_stops(line);
    let path = net.line_path(line);
    if !closed(stops) || net.line_loop(line) != LoopKind::Balloon || path.is_empty() {
        return None;
    }
    let fwd = crate::track::runs::way_rows(net.line_runs(line), stops, 0).nodes;
    let own = net.line_run_stops(line);
    let e = net.shunt_m(&own);
    let sn = net.stop_nodes_for(path, &own[0]);
    let (at, stopped) = net.match_rows(&sn.nodes, &fwd, &net.line_stands(line), &net.stop_turns(e, &sn, path), net.line_rules(line).with_ones(&[]), &sn.arr)?;
    // Skip any turnaround tail behind `fwd[0]` before the outbound stem begins.
    let start = (at[0]..at[1]).rfind(|&k| sn.nodes[k] == fwd[0]).unwrap_or(at[0]);
    let mut seen: HashMap<u32, usize> = HashMap::new();
    let first_k = (start..sn.nodes.len()).find_map(|k| seen.insert(sn.nodes[k], k))?;
    (0..fwd.len()).rev().find(|&i| stopped[i] && at[i] <= first_k).map(|i| fwd[i])
}

/// T-3122: a loop's stops with a stop at every pass of its path over a station it stops at (a
/// turned line's stem out and back, a circle's way back), unless that stop would come straight
/// before or after another at the same station: a turn round a loop with no stop of its own between
/// stops there once. The path is kept. An open line, or stops that do not match the path, come back
/// as they are.
pub(crate) fn every_pass(net: &Network, e: f64, stops: &[u32], path: &[PathEntry]) -> Vec<u32> {
    if !closed(stops) || path.is_empty() {
        return stops.to_vec();
    }
    let sn = net.stop_nodes_for(path, stops);
    let nodes = &sn.nodes;
    let last = nodes.len() - 1;
    let Some(at) = crate::track::net::match_stops(nodes, stops, &net.stop_turns(e, &sn, path)).filter(|at| at[at.len() - 1] == last) else { return stops.to_vec() };
    // the walk round, closing stop left out: per pass of a stop's station, whether it is a stop now
    let mut walk: Vec<(u32, bool)> = vec![];
    let mut j = 0;
    for (k, &n) in nodes[..last].iter().enumerate() {
        if at[j] == k {
            walk.push((n, true));
            j += 1;
        } else if stops.contains(&n) {
            walk.push((n, false));
        }
    }
    loop {
        let m = walk.len();
        let Some(i) = (0..m).find(|&i| !walk[i].1 && (walk[(i + m - 1) % m].0 == walk[i].0 || walk[(i + 1) % m].0 == walk[i].0)) else { break };
        walk.remove(i);
    }
    let mut out: Vec<u32> = walk.iter().map(|w| w.0).collect();
    out.push(out[0]);
    out
}

fn insert_at(old: &[u32], slot: usize, station: u32) -> Vec<u32> {
    let mut stops = old.to_vec();
    stops.insert(slot, station);
    stops
}

/// Candidate insertion slot indices in `old`, in canonical try order: open lines try append first, then
/// interior slots `1..n` ascending, then prepend; closed loops try `1..n` ascending (so ties on a turned line's stem
/// land on the way-out half).
pub(super) fn slot_indices(old: &[u32]) -> Vec<usize> {
    if closed(old) {
        (1..old.len()).collect()
    } else if old.is_empty() {
        vec![0]
    } else {
        std::iter::once(old.len()).chain(1..old.len()).chain(std::iter::once(0)).collect()
    }
}

/// Candidate stop orders placing `station` in each slot of `old`, in try order (`slot_indices`), followed by
/// stem growth on a balloon (T-3122) or the reversed lap on a circle (T-3840).
pub(super) fn slot_orders(old: &[u32], station: u32, balloon: bool) -> Vec<Vec<u32>> {
    // a loop takes new stops between its first stop and its closing one (T-798); a balloon also
    // past the stop it turns back at, which the new stop then is (T-3122: its stem grows)
    let mut out: Vec<Vec<u32>> = slot_indices(old).into_iter().map(|slot| insert_at(old, slot, station)).collect();
    if closed(old) && balloon {
        out.push(std::iter::once(station).chain(old.iter().copied()).chain(std::iter::once(station)).collect());
    }
    // T-3840: a circle goes round the other way too (after the same way, so a tie keeps its direction): a
    // station only the other way's track passes (one leg of a one-way pair) is one lap there, three this way
    if closed(old) && !balloon {
        let rev: Vec<u32> = old.iter().rev().copied().collect();
        out.extend((1..rev.len()).map(|slot| insert_at(&rev, slot, station)));
    }
    out
}

/// The sum of the distances along `d`'s path between every two of its stops, as the line's trains run
/// it: smaller when a stop on a stretch run out and back is served on the pass nearer the rest
/// of the line (T-1674). Infinite if the stops do not match the path.
pub(super) fn stop_spread(net: &Network, d: &LineData, rules: StopRules) -> f64 {
    let path = &d.path;
    if path.is_empty() {
        return 0.0;
    }
    let own = crate::track::net::run_stop_nodes(d);
    let e = net.shunt_m(&own);
    let sn = net.stop_nodes_for(path, &own[0]);
    let rows = crate::track::runs::run_nodes(d.circuit.runs(), &d.stops, 0);
    let Some((at, _)) = net.match_rows(&sn.nodes, &rows, &crate::track::runs::both_stands(d.circuit.runs(), d.one_way), &net.stop_turns(e, &sn, path), rules, &sn.arr) else { return f64::INFINITY };
    let n = at.len() as f64;
    at.iter().enumerate().map(|(i, &k)| sn.off[k] * (2.0 * i as f64 - n + 1.0)).sum()
}

/// The nodes where `d`'s path turns back, in order (T-797): a shunt's its switch (T-5543), where it leaves the
/// line's way.
pub(super) fn turn_nodes(net: &Network, d: &LineData) -> Vec<u32> {
    let (own, path) = (crate::track::net::run_stop_nodes(d), &d.path);
    let e = net.shunt_m(&own);
    net.path_reversals(path)
        .into_iter()
        .map(|k| match net.reversal(e, &own[0], path, k) {
            Reversal::Shunt { span, .. } => net.path_nodes(path[k - span]).0,
            _ => net.path_nodes(path[k]).0,
        })
        .collect()
}

/// Nodes and edge end codes reached from `seeds` (`edge << 1 | end` left by), over valid moves.
pub(super) fn reach_from_ends(net: &Network, seeds: &[(u32, u32)]) -> (Vec<bool>, Vec<bool>) {
    let mut seen_node = vec![false; net.node_count()];
    let mut seen = vec![false; 2 * net.edge_count()];
    let mut queue = vec![];
    let mut from_cut = std::collections::HashSet::new();
    for &(c, from) in seeds {
        if (c as usize) < seen.len() && !seen[c as usize] {
            if net.anchor_of(from).is_some() {
                from_cut.insert((from, c));
            } else {
                seen[c as usize] = true;
            }
            queue.push((c, from));
        }
    }
    while let Some((st, from)) = queue.pop() {
        // `st` is the edge end code it left by: it arrives at the edge's other end
        let e = st >> 1;
        for node in net.nodes_ahead(from, st) {
            seen_node[node as usize] = true;
            let p = net.ports_at(node);
            let arr = p.find(e, 1 - (st & 1));
            for k in arr.into_iter().flat_map(|i| net.port_links(node, i)) {
                let c = p.end[k];
                if net.host_at(node, c >> 1).is_some() {
                    if c != st && from_cut.insert((node, c)) {
                        queue.push((c, node));
                    }
                } else if !seen[c as usize] {
                    seen[c as usize] = true;
                    queue.push((c, node));
                }
            }
        }
    }
    for (_, c) in from_cut {
        seen[c as usize] = true;
    }
    // the anchors on the pieces reached are reached with them
    for e in 0..net.edge_count() as u32 {
        if seen[2 * e as usize] || seen[2 * e as usize + 1] {
            for m in net.stops_cut_on(e) {
                seen_node[m as usize] = true;
            }
        }
    }
    (seen_node, seen)
}
