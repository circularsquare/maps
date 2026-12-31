//! Building line runs and profiles, capacity updates, and moved-run spans.

use super::{Call, LineSvc, Run, Service, ServiceDirty, Span, Visit};
use std::ops::Range;
use std::sync::Arc;
use crate::track::capacity;
use crate::track::derived::DEntry;
use crate::track::geom;
use crate::track::net::{CycleInput, CycleRuns, LoopKind, Network, PathEntry, TurnCosts};
use crate::track::params::*;
use crate::track::profile::{self, Hold, Profile};
use crate::track::runs::{run_visits, service_rows, RunStop, Visits};
use crate::track::shunt::{shunt_leg, shunt_window};

/// T-4281: how far apart two offsets of the same entry past a change may be and still count as moved by the run's
/// length change alone, m
const SPAN_EPS_M: f64 = 1e-6;

/// T-4281: run `x`'s span against what it was (`segs`, `off`, `len`), its entries on track `touched` says the edit
/// touched counted as changed, except where `recut` says an entry before and one now run along the same track the same
/// way on a piece only cut again (T-4037: an anchor placed or removed renumbers the parts past it), alike where it is as
/// long; None when nothing past the start is alike.
fn span_of(x: &Run, segs: &[DEntry], off: &[f64], len: f64, touched: &dyn Fn(DEntry) -> bool, recut: &dyn Fn(DEntry, DEntry) -> bool) -> Option<Span> {
    let (n0, n1) = (segs.len().min(off.len()), x.segs.len().min(x.seg_off.len()));
    // entry `a` before and `b` now: on a piece only cut again, alike where it is as long (its window, the shape as it was)
    let long = |o: &[f64], k: usize, total: f64| o.get(k + 1).copied().unwrap_or(total) - o[k];
    let alike = |a: usize, b: usize| {
        let p = x.segs[b];
        if touched(p) { recut(segs[a], p) && (long(off, a, len) - long(&x.seg_off, b, x.len)).abs() <= SPAN_EPS_M } else { segs[a] == p }
    };
    let mut i = 0;
    while i < n0 && i < n1 && off[i].to_bits() == x.seg_off[i].to_bits() && alike(i, i) {
        i += 1;
    }
    let shift = x.len - len;
    if !shift.is_finite() {
        return None;
    }
    // (the most an entry past the change moved along the run: the length change, give or take `SPAN_EPS_M`)
    let (mut j, mut drift) = (0, shift.abs());
    while j < n0 - i && j < n1 - i {
        let (a, b) = (n0 - 1 - j, n1 - 1 - j);
        let moved = x.seg_off[b] - off[a];
        if !alike(a, b) || (moved - shift).abs() > SPAN_EPS_M {
            break;
        }
        drift = drift.max(moved.abs());
        j += 1;
    }
    let lo = if i < n1 { x.seg_off[i] } else { x.len };
    let hi = if j > 0 { x.seg_off[n1 - j] } else { x.len };
    (i > 0 || j > 0).then_some(Span { lo, hi: hi.max(lo), drift })
}

#[derive(Clone, Copy, PartialEq)]
enum RailDetail { Stops, Timed }

/// One run of the line's stops and path.
struct Served<'a> {
    cycle: CycleRuns<'a>,
    fwd_stops: &'a [u32],
    rows: [&'a [Range<usize>]; 2],
    path: &'a [PathEntry],
    visits: [Visits; 2],
    /// Per run, the reversals standing no turnaround of their own (`Network::own_turns`).
    turns: [Vec<usize>; 2],
    built: bool,
    kind: LoopKind,
    detail: RailDetail,
}

fn build_run(net: &Network, l: u32, on: &Served, back: Option<&(Vec<u32>, Vec<PathEntry>)>, rev: bool, train_len: f64) -> Option<Run> {
    let path = on.path;
    let mut run = Run { motion: on.cycle.motion, ..Default::default() };
    // T-3348: each run's own stop nodes, run 1's in its order
    let psegs: Vec<PathEntry>;
    let stops = if rev {
        let (stops, segs) = back?;
        psegs = segs.clone();
        stops.clone()
    } else {
        psegs = path.to_vec();
        on.fwd_stops.to_vec()
    };
    let back_path: &[PathEntry] = back.map_or(&[], |b| &b.1);
    let came_in = crate::track::runs::came_in(on.kind, usize::from(rev), [path, back_path]).map(|(_, p)| p);
    // T-4032, T-4037: the run is on the derived edges, one per path entry (each names a part of its track), so its
    // nodes are the path's and stops and turns are worked out on the path (`psegs`)
    for &p in &psegs {
        run.segs.push(net.d_entry(p)?);
    }
    run.nodes.push(net.d_nodes(*run.segs.first()?).0);
    run.nodes.extend(run.segs.iter().map(|&p| net.d_nodes(p).1));
    let r = usize::from(rev);
    let c = &on.cycle;
    let visits = &on.visits[r];
    let reversals = net.path_reversals(&psegs);
    let rows = on.rows[r];
    if rows.len() != stops.len() {
        return None;
    }
    // Keep the platform positions separate through geometry and blueprint checks.
    let mut row_of = Vec::new();
    let mut at = Vec::with_capacity(rows.len());
    for (j, row) in rows.iter().enumerate() {
        let mut served = row.clone().filter(|&i| visits.served[i]).map(|i| {
            let seconds = RunStop::arrival(c.exact[r], i).and_then(|s| s.stop_s).unwrap_or(0).max(c.turn_s.dwell_s as u32);
            (visits.at[i] as usize, Call { stop: i as u32, seconds })
        });
        let first = served.next();
        at.push(first.map(|x| x.0));
        run.calls.push(first.map_or(Call { stop: 0, seconds: c.turn_s.dwell_s as u32 }, |x| x.1));
        if !row_of.is_empty() { row_of.push(j); }
        for (k, call) in served {
            run.calls.push(call);
            if row_of.is_empty() { row_of.extend(0..=j); }
            row_of.push(j);
            at.push(Some(k));
        }
    }
    let expanded;
    let stops = if row_of.is_empty() {
        stops.as_slice()
    } else {
        expanded = row_of.iter().map(|&j| stops[j]).collect::<Vec<_>>();
        expanded.as_slice()
    };
    let mut stopped: Vec<_> = at.iter().map(Option::is_some).collect();
    let stop_at = net.place_passed(&run.nodes, stops, &reversals, at);
    net.apply_end_once(stops, net.line_ones(l), &psegs, &stop_at, &mut stopped);
    if on.built {
        for (j, stop) in stopped.iter_mut().enumerate() {
            if !net.station_built(stops[j]) {
                *stop = false;
            }
        }
    }
    run.stop_idx = stop_at.into_iter().map(|k| k as u32).collect();
    let listed = net.line_stops(l);
    run.away = stopped
        .iter()
        .enumerate()
        .filter(|x| !*x.1)
        .map(|(j, _)| {
            let row = if row_of.is_empty() { j } else { row_of[j] };
            let st = if on.built && !rev && !net.station_built(stops[j]) { listed[row] } else { stops[j] };
            (j as u32, st)
        })
        .collect();
    if stops.iter().any(|&s| net.one_side(s).is_some() || net.by_track(s)) || !run.away.is_empty() {
        run.pass = net.run_passes_as(&psegs, &run.stop_idx, on.kind == LoopKind::Circle, on.built);
        for &(j, _) in &run.away {
            run.pass[j as usize] = true;
        }
        if !run.pass.contains(&true) {
            run.pass.clear();
        }
    }
    run.end_back = net.own_platform_again(&psegs, visits, net.line_exact[l as usize], on.kind, on.built).map(|k| (k as u32, 0.0));
    run.turn = stopped.iter().zip(&run.stop_idx).map(|(&stop, &i)| stop && reversals.contains(&(i as usize))).collect();
    if on.detail == RailDetail::Stops {
        if !row_of.is_empty() {
            run.stop_s.resize(stops.len(), 0.0);
            run.jump.resize(stops.len(), 0.0);
            group_visits(&mut run, &row_of, rows.len());
        }
        return Some(run);
    }
    let served_nodes = visits.nodes(net, &psegs);
    let shunt_m = net.shunt_m(&c.runs);
    let shunt_spans = net.shunt_spans(shunt_m, &served_nodes, &psegs);
    run.shunts = shunt_spans.iter().map(|&(k, ..)| k as u32).collect();
    let mut s = 0.0;
    run.node_s.push(0.0);
    let mut raw: Vec<[f64; 2]> = vec![];
    let (top, train_top) = (net.line_run_top(l), net.line_top(l));
    let mut unrestricted = (top < train_top).then(Vec::new);
    let push = |limits: &mut Vec<[f64; 2]>, a: f64, v: f64| {
        if !limits.last().is_some_and(|l| profile::same_limit(l[1], v)) {
            limits.push([if limits.is_empty() { 0.0 } else { a }, v]);
        }
    };
    for (i, &p) in run.segs.iter().enumerate() {
        let e = net.d_piece(p.edge());
        let (leg, len) = shunt_spans.iter()
            .find_map(|&(k, _, rem)| shunt_leg([k], i).map(|into| (Some(into), rem)))
            .unwrap_or_else(|| (None, net.d_len(p)));
        let (w0, w1, whole) = shunt_window(net.d_window(p.edge()), p.dir(), leg, len);
        run.seg_off.push(s);
        // T-817: the lowest of the curve's speed, the track's cap and the trains' top speed; T-3027:
        // and a ramp's; T-4940: and its track's S at a station that spreads it
        let key = net.track(net.d_track(p.edge())).key;
        let mut lims = net.track_limits(e, key, net.track_cap(e, key).min(train_top));
        // (shunts turn within 440 m and stay at full speed, though they share the first pieces of a long stub turn)
        let in_shunt = shunt_spans.iter().any(|&(k, m, _)| i >= k - m && i < k + m);
        if !in_shunt {
            if let Some([a, b]) = net.wrong_slow(psegs[i]) {
                lims = geom::cap_limits(&lims, &[(a, b, WRONG_WAY_V)]);
            }
        }
        let mut add = |a: f64, v: f64| {
            push(&mut raw, a, v.min(top));
            if let Some(full) = &mut unrestricted {
                push(full, a, v);
            }
        };
        let inside = |l: &&geom::Limit| whole || (l.s1 > w0 && l.s0 < w1);
        if p.dir() == 0 {
            for l in lims.iter().filter(inside) {
                add(if whole { s + l.s0 } else { s + (l.s0.max(w0) - w0) }, l.v);
            }
        } else {
            for l in lims.iter().rev().filter(inside) {
                add(if whole { s + len - l.s1 } else { s + (w1 - l.s1.min(w1)) }, l.v);
            }
        }
        s += len;
        run.node_s.push(s);
    }
    run.len = s;
    if let Some((k, s)) = &mut run.end_back { *s = run.node_s[*k as usize]; }
    let node_s: Vec<f64> = run.stop_idx.iter().map(|&i| run.node_s[i as usize]).collect();
    // where it turns back at a stop it stands its turnaround there; anywhere else (a track end, T-797 B3, T-3595) too, as no stop
    let bare: Vec<usize> = reversals
        .iter()
        .copied()
        .filter(|&k| !stopped.iter().zip(&run.stop_idx).any(|(&stop, &i)| stop && i as usize == k))
        .collect();
    // Where trains stand still, in path order: a reversal's train takes at most half the gap to
    // its neighbours on each side.
    let mut marks: Vec<f64> = node_s
        .iter()
        .copied()
        .chain(bare.iter().filter(|&&k| !run.stop_idx.contains(&(k as u32))).map(|&k| run.node_s[k]))
        .chain(run.end_back.map(|(_, s)| s))
        .collect();
    marks.sort_by(f64::total_cmp);
    let room = |at: f64| {
        let i = marks.partition_point(|&m| m < at);
        let before = if i > 0 { at - marks[i - 1] } else { f64::INFINITY };
        let after = marks.get(i + 1).map_or(f64::INFINITY, |&m| m - at);
        before.min(after) / 2.0
    };
    let end_turns = &on.turns[r];
    #[cfg(test)]
    check_visits(net, c, l, r, [path, back_path], &run, rows, visits, end_turns, &bare);
    let must = net.stop_reversals(shunt_m, &served_nodes, &psegs);
    net.match_reversals(&served_nodes, &must, &psegs,
        |keep| keep.iter().all(|&k| visits.entries().any(|i| i as usize == k)).then_some(visits),
        |v, j| v.entries().nth(j).unwrap() as usize)?;
    for &k in &bare {
        let at = run.node_s[k];
        let d = (train_len / 2.0 + BARE_END_CLEAR_M).min(room(at));
        run.ends.push((k as u32, at - d, 2.0 * d, end_turns.contains(&k)));
    }
    let goes_out = match on.kind {
        LoopKind::Circle => None,
        LoopKind::Balloon => psegs.first().copied(),
        LoopKind::None => [path, back_path][1 - r].first().copied(),
    };
    let end_short = if !on.built || on.kind == LoopKind::Circle {
        [0.0, 0.0]
    } else {
        [
            end_short(net, psegs.first().copied(), came_in, false, train_len),
            end_short(net, psegs.last().copied(), goes_out, true, train_len),
        ]
    };
    for (j, &st) in stops.iter().enumerate() {
        let node_at = |i: usize| node_s[i];
        let mut at = node_at(j);
        // At a dead end the platform lies along the track: stop at its middle.
        // Unused blueprints do not move the stops of a constructed service. Planned
        // services still preview the complete planned station geometry.
        let ports = if on.built { net.built_ports(st) } else { net.port_count(st) as usize };
        let turn = run.turn[j];
        run.jump.push(0.0);
        if turn {
            // T-797: the train's middle stands d short of the node on arrival and d past it in
            // the unfolded offsets on leaving, the same place on the ground.
            let d = if ports == 1 { net.platform_len(st) as f64 / 2.0 } else { train_len / 2.0 };
            let d = d.min(room(at));
            run.stop_s.push(at - d);
            run.jump[j] = 2.0 * d;
            continue;
        }
        let back = if ports == 1 {
            net.platform_len(st) as f64 / 2.0
        } else if j == 0 {
            end_short[0]
        } else if j + 1 == stops.len() {
            end_short[1]
        } else {
            0.0
        };
        if back > 0.0 {
            // never past halfway to the next stop (T-760: two stops closer than their platforms)
            at = if j == 0 {
                (at + back).min(if stops.len() > 1 { (at + node_at(1)) / 2.0 } else { at + back })
            } else {
                (at - back).max((at + node_at(j - 1)) / 2.0)
            };
        }
        run.stop_s.push(at);
    }
    if !row_of.is_empty() {
        group_visits(&mut run, &row_of, rows.len());
    }
    run.limits = profile::widen(&raw, run.len, train_len / 2.0);
    let TurnCosts { terminus_s: turn, dwell_s: dwell } = c.turn_s;
    let dw = stand_times(&run, turn);
    let ends = with_ends(&run, &dw, dwell, turn);
    let (stops, jump) = ends.as_ref().map_or((&run.stop_s, &run.jump), |(s, j, ..)| (s, j));
    run.hops = profile::hops(&run.limits, stops, jump, run.motion);
    if let Some(full) = unrestricted {
        let limits = profile::widen(&full, run.len, train_len / 2.0);
        let hops = profile::hops(&limits, stops, jump, run.motion);
        let mut total = 0.0;
        let mut saved = 0.0;
        for ((pair, &skip), peak) in stops.windows(2).zip(jump).zip(hops.peaks()) {
            // At a reversal the train's middle skips across the turn in unfolded path coordinates.
            let metres = (pair[1] - (pair[0] + skip)).max(0.0);
            total += metres;
            saved += metres * profile::limit_saving(top, peak);
        }
        if total > 0.0 { run.saving = saved / total; }
    }
    run.free = run_profile(&run, &dw, dwell, turn, &[]);
    Some(run)
}

/// Keep the first active platform in the station arrays. Later visits still stop the train.
fn group_visits(run: &mut Run, row_of: &[usize], count: usize) {
    for (j, _) in &mut run.away {
        *j = row_of[*j as usize] as u32;
    }
    for (i, &j) in row_of.iter().enumerate() {
        if i > 0 && row_of[i - 1] == j && !run.passes(j) {
            if !run.passes(i) {
                run.revisits.push(Visit { call: run.calls[i], row: j, idx: run.stop_idx[i], s: run.stop_s[i], jump: run.jump[i], turn: run.turn[i] });
            }
        } else {
            run.calls[j] = run.calls[i];
            run.stop_idx[j] = run.stop_idx[i];
            run.stop_s[j] = run.stop_s[i];
            run.jump[j] = run.jump[i];
            run.turn[j] = run.turn[i];
            if !run.pass.is_empty() { run.pass[j] = run.pass[i]; }
        }
    }
    run.calls.truncate(count);
    run.stop_idx.truncate(count);
    run.stop_s.truncate(count);
    run.jump.truncate(count);
    run.turn.truncate(count);
    run.pass.truncate(count);
}

/// `profile::run` over a run's stops and the bare track ends it reverses at, standing `turn` at
/// each partway end (and 0 at a run end's own turn, `ends[e].3`), leaving out the stops it passes (T-3332);
/// `arr`/`dep` keep every stop, a passed one timed as the train goes by.
fn run_profile(run: &Run, dw: &[f64], dwell: f64, turn: f64, holds: &[Hold]) -> Profile {
    run_profile_planned(run, dw, dwell, turn, &hold_plan(run, holds, &mut profile::PlanMemo::default()))
}

/// What `holds` do on a run's hops (`profile::plan_holds`), the same for every timetable of it.
pub(crate) fn hold_plan(run: &Run, holds: &[Hold], memo: &mut profile::PlanMemo) -> profile::HoldPlan {
    match with_ends(run, &[], 0.0, 0.0) {
        None => profile::plan_holds(&run.limits, &run.stop_s, &run.jump, holds, run.motion, memo),
        Some((s, jump, ..)) => profile::plan_holds(&run.limits, &s, &jump, holds, run.motion, memo),
    }
}

/// `run_profile` with the holds planned.
fn run_profile_planned(run: &Run, dw: &[f64], dwell: f64, turn: f64, plan: &profile::HoldPlan) -> Profile {
    let Some((s, jump, stand, keep)) = with_ends(run, dw, dwell, turn) else {
        return profile::run_planned(&run.limits, &run.stop_s, &run.jump, dw, plan, &run.hops, run.motion);
    };
    let mut p = profile::run_planned(&run.limits, &s, &jump, &stand, plan, &run.hops, run.motion);
    let n = run.stop_s.len();
    let (mut arr, mut dep) = (vec![0.0; n], vec![0.0; n]);
    let mut previous = None;
    for (i, k) in keep.iter().enumerate() {
        if let (Some(j), Some(&a), Some(&d)) = (*k, p.arr.get(i), p.dep.get(i)) {
            if previous != Some(j) { arr[j] = a; }
            dep[j] = d;
            previous = Some(j);
        }
    }
    (p.arr, p.dep) = (arr, dep);
    time_passed(&mut p, &run.stop_s, |j| run.passes(j));
    p
}

/// Times the stops a run passes as it goes by them.
fn time_passed(p: &mut Profile, stop_s: &[f64], passes: impl Fn(usize) -> bool) {
    for (j, &s) in stop_s.iter().enumerate().filter(|x| passes(x.0)) {
        let t = profile::time_at(&p.phases, s);
        (p.arr[j], p.dep[j]) = (t, t);
    }
}

/// A run's stops with the bare track ends it reverses at put in and the stops it passes left out:
/// offsets, jumps, standing times and the stop each is (None for an end). None for a run with
/// neither. T-4810: a run's first and last stops stay in, passed or not (a line's end at a one-way station, T-4748):
/// its train stands there at the end of the other run, so its profile always runs from its first stop to its last.
#[allow(clippy::type_complexity)]
fn with_ends(run: &Run, dw: &[f64], dwell: f64, turn: f64) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<Option<usize>>)> {
    if run.ends.is_empty() && run.pass.is_empty() && run.end_back.is_none() && run.revisits.is_empty() {
        return None;
    }
    let last = run.stop_s.len().saturating_sub(1);
    let n = run.stop_s.len() + run.revisits.len() + run.ends.len() + usize::from(run.end_back.is_some());
    let (mut s, mut jump, mut stand, mut keep) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    let mut e = 0;
    let mut eb = run.end_back;
    for visit in run.visits() {
        let j = visit.row;
        while e < run.ends.len() && run.ends[e].0 < visit.idx {
            if let Some((_, es)) = eb.filter(|&(ek, _)| ek < run.ends[e].0) {
                s.push(es);
                jump.push(0.0);
                stand.push(dwell);
                keep.push(None);
                eb = None;
            }
            s.push(run.ends[e].1);
            jump.push(run.ends[e].2);
            stand.push(if run.ends[e].3 { 0.0 } else { turn });
            keep.push(None);
            e += 1;
        }
        if let Some((_, es)) = eb.filter(|&(ek, _)| ek < visit.idx) {
            s.push(es);
            jump.push(0.0);
            stand.push(dwell);
            keep.push(None);
            eb = None;
        }
        if run.passes(j) && j != 0 && j != last {
            continue;
        }
        s.push(visit.s);
        jump.push(visit.jump);
        stand.push(if visit.idx == run.stop_idx[j] { dw.get(j).copied().unwrap_or(0.0) }
            else if visit.turn { turn } else { visit.call.seconds as f64 });
        keep.push(Some(j));
    }
    Some((s, jump, stand, keep))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn check_visits(net: &Network, c: &CycleRuns, l: u32, r: usize, paths: [&[PathEntry]; 2], run: &Run, rows: &[Range<usize>], walk: &crate::track::runs::Visits, end_turns: &[usize], bare: &[usize]) {
    let (price, mut priced, stands) = net.price_visits(c, paths, r);
    if !c.one_way && !crate::track::runs::stops_closed(c.runs[0]) {
        // the price charges a turn made before an end's stop, which the service stands as that end's own
        let visits = [0, 1].map(|r| run_visits(net, c, r, paths[r]));
        priced = net.own_turns(c, paths, visits.each_ref()).0[r].clone();
    }
    let mut stood: Vec<_> = bare
        .iter()
        .copied()
        .filter(|&k| !walk.entries().any(|i| i as usize == k))
        .map(|k| (k, true))
        .chain(run.end_back.map(|(k, _)| (k as usize, false)))
        .collect();
    stood.sort_unstable();
    assert_eq!(stands, stood, "line {l} run {r}, priced vs simulated stands between stops, walk {walk:?}");
    assert!(rows.iter().cloned().flatten().eq(0..c.runs[r].len()),
        "line {l} run {r} must have one row per stop, stops {:?} exact {:?} rows {rows:?} visits {walk:?}", net.line_stops(l), c.exact[r]);
    assert_eq!(priced, end_turns, "line {l} run {r}, priced vs simulated free turns, price {price:?}, walk {walk:?}, indices {:?}, passed {:?}", run.stop_idx, run.away);
}

/// Scheduled standing time per stop: the dwell, or the turnaround where trains reverse (T-797);
/// none at the ends or where trains pass (T-3332).
fn stand_times(run: &Run, turn: f64) -> Vec<f64> {
    let n = run.stop_s.len();
    let last = n.saturating_sub(1);
    let repeated_end = run.revisits.last().is_some_and(|v| v.row == last);
    (0..n).map(|i| if i == 0 || (i == last && !repeated_end) || run.passes(i) { 0.0 } else if run.turn[i] { turn } else { run.calls[i].seconds as f64 }).collect()
}

/// How far short of a run end's middle a running train stands so its front stays on built track.
/// `entry` is this run's own entry at that end (`at_end`: arriving at the last stop; else leaving the first stop),
/// and `other` is the connecting entry of the adjacent run (if any).
fn end_short(net: &Network, entry: Option<PathEntry>, other: Option<PathEntry>, at_end: bool, train_len: f64) -> f64 {
    let Some(e) = entry else { return 0.0 };
    let (arrived, leaving) = if at_end { (Some(e), other) } else { (other, Some(e)) };
    if let (Some(a), Some(b)) = (arrived, leaving) {
        if net.path_nodes(a).1 == net.path_nodes(b).0 && !net.turns_back(a, b) {
            return 0.0;
        }
    }
    let stop = if at_end { net.path_nodes(e).1 } else { net.path_nodes(e).0 };
    let side = usize::from((crate::track::net::path_dir(e) == 0) == at_end);
    let Some(built) = net.built_past(stop, side) else { return 0.0 };
    (train_len / 2.0 - built).max(0.0)
}

pub(crate) fn build_line(net: &Network, l: u32) -> LineSvc {
    if !net.line_ok(l) || net.line_broken[l as usize] {
        return LineSvc::default();
    }
    let mut ls = if let Some(r) = net.line_bus[l as usize].as_ref() {
        build_bus(net, l, r)
    } else if let Some(r) = net.line_ferry[l as usize].as_ref() {
        build_ferry(net, l, r)
    } else {
        rail_line(net, l, RailDetail::Timed)
    };
    for r in 0..ls.live_runs() {
        let run = &ls.runs[r];
        ls.dwell_seconds += if ls.bus.is_some() || ls.ferry {
            let stops = (1..run.stop_s.len().saturating_sub(1)).filter(|&j| !run.passes(j)).count();
            (stops + usize::from(ls.carries_on[r])) as f64 * ls.stand.dwell_s
        } else {
            ls.stop_times(r).map(|v| v.call.seconds as f64).sum::<f64>()
        };
    }
    ls.loop_meet = loop_meet(&ls);
    ls.running = ls.built && !crate::track::inactive::line_inactive(net, l, &ls);
    ls
}

/// Run offsets `[s0, s1]` (m) at the exit of the first derived track entry both laps of a two-way
/// loop traverse in the same direction; `None` when the laps never share same-direction track
/// (circles) or for non-loops.
fn loop_meet(ls: &LineSvc) -> Option<[f64; 2]> {
    if !ls.ok || !ls.paired() || ls.runs[0].segs.is_empty() || ls.runs[1].segs.is_empty() {
        return None;
    }
    let mut r1_at: std::collections::HashMap<DEntry, usize> = std::collections::HashMap::with_capacity(ls.runs[1].segs.len());
    for (i, &seg) in ls.runs[1].segs.iter().enumerate() {
        r1_at.entry(seg).or_insert(i);
    }
    ls.runs[0].segs.iter().enumerate().find_map(|(i0, seg)| {
        let &i1 = r1_at.get(seg)?;
        Some([ls.runs[0].node_s[i0 + 1], ls.runs[1].node_s[i1 + 1]])
    })
}

impl LineSvc {
    /// Only the stored route's stop fields are valid until the train work has run.
    pub(crate) fn stored_rail_stops(net: &Network, l: u32) -> Self {
        rail_line(net, l, RailDetail::Stops)
    }
}

fn rail_line(net: &Network, l: u32, detail: RailDetail) -> LineSvc {
    let built = net.line_constructed(l);
    let d = net.line_data(l).unwrap();
    let path = net.line_path(l);
    let ty = net.line_type(l);
    let mut ls = LineSvc { train: Some(ty), ..Default::default() };
    ls.stops = net.line_stops(l).to_vec();
    if ls.stops.len() < 2 { return ls; }
    let stops = ls.stops.as_slice();
    let Some(input) = CycleInput::of(net, l, &d, crate::track::net::View::of_built(built)) else { return ls };
    let cycle = input.runs();
    let (back_stops, back_rows) = d.back.as_ref().map(|_| d.return_rows()).unwrap_or_default();
    let back = d.back.filter(|_| !cycle.one_way).map(|b| (back_stops, b.path));
    let (fwd_stops, fwd_rows) = service_rows(cycle.exact[0], stops, false);
    ls.kind = crate::track::net::stops_loop_kind(stops, net.line_balloon(l));
    ls.one_way = net.runs_once(l, stops, path);
    ls.asymmetric = !ls.one_way && net.exact_asymmetric(l);
    if detail == RailDetail::Timed {
        // T-3348: the platforms each run stops at
        let run_nodes_used = net.line_runs(l).iter().flatten().filter(|rs| stops.contains(&rs.serves)).map(|rs| rs.node);
        let back_st: &[u32] = if ls.asymmetric { back.as_ref().map_or(&[], |b| &b.0) } else { &[] };
        let spec = ty.spec();
        let fit = net.cars_fit(stops.iter().copied().chain(run_nodes_used).chain(back_st.iter().copied())).min(spec.max_cars as u32);
        let want = net.line_cars[l as usize] as u32;
        ls.cars = if want == 0 { fit } else { want.min(fit) };
        ls.car_crush = crate::track::boarding::CRUSH_PER_CAR * spec.riders_scale;
        ls.train_len = ls.cars as f64 * CAR_LEN;
    }
    ls.stand = cycle.turn_s;
    let paths = [path, back.as_ref().map_or(&[][..], |b| &b.1)];
    let visits = [0, 1].map(|r| run_visits(net, &cycle, r, paths[r]));
    let (turns, turned) = match ls.kind {
        _ if detail == RailDetail::Stops => Default::default(),
        LoopKind::None => net.own_turns(&cycle, paths, visits.each_ref()),
        kind => ([0, 1].map(|r| net.end_turns_on(net.shunt_m(&cycle.runs), cycle.runs[r], paths[r], &visits[r], kind, None)), [false; 2]),
    };
    let on = Served { detail, cycle, fwd_stops: &fwd_stops, rows: [&fwd_rows, &back_rows], path, visits, turns, built, kind: ls.kind };
    let first = build_run(net, l, &on, back.as_ref(), false, ls.train_len);
    // a loop that runs one way has no return run to build, whatever one-way track it goes round (T-3094)
    let second = build_run(net, l, &on, back.as_ref(), true, ls.train_len).or_else(|| if ls.one_way { first.clone() } else { None });
    match (first, second) {
        (Some(a), Some(b)) => {
            ls.runs = [a, b];
            // an end can turn its trains beyond the platform even when they run forward at it
            ls.carries_on = match ls.kind {
                LoopKind::Circle => [true; 2],
                LoopKind::Balloon => [false; 2],
                LoopKind::None => [0, 1].map(|r| !turned[r] && ls.runs_on(net, r)),
            };
            if detail == RailDetail::Timed {
                let line_runs = net.line_runs(l);
                let run_paths: [Vec<PathEntry>; 2] = std::array::from_fn(|r| ls.runs[r].piece_path(net));
                ls.ends = std::array::from_fn(|r| {
                    if ls.carries_on[r] {
                        return crate::track::net::EndTurn::default();
                    }
                    let Some(&station) = ls.runs[r].nodes.last() else {
                        return crate::track::net::EndTurn::default();
                    };
                    let (arr, dep) = (&run_paths[r], &run_paths[ls.after(r)]);
                    let (Some(&a), Some(&d)) = (arr.last(), dep.first()) else {
                        return crate::track::net::EndTurn::default();
                    };
                    let stop = crate::track::runs::end_stop(line_runs, r, station);
                    net.end_turn(station, a, d, stop, built, [arr.as_slice(), dep.as_slice()])
                });
            }
            let has_line_only = !net.line_only(l).is_empty();
            for r in 0..ls.live_runs() {
                let n = ls.run_stop_count(r);
                // 0xFF: no platform record seen for this stop yet, so a stand without one adds no mark and cancels none.
                let mut plat = vec![0xFFu8; n];
                for (k, node_i) in ls.runs[r].stands() {
                    if k >= n || ls.runs[r].away.iter().any(|x| x.0 as usize == k) {
                        continue;
                    }
                    let run = &ls.runs[r];
                    // a train at an end can stand at any platform the end uses
                    let alts = if node_i == 0 {
                        &ls.ends[ls.after(r)].alts[..]
                    } else if node_i + 1 == run.nodes.len() {
                        &ls.ends[r].alts[..]
                    } else {
                        &[]
                    };
                    let others = alts.iter().filter_map(|x| net.platform_on_as(run.nodes[node_i], x.track, built));
                    for pid in ls.stop_platform(net, r, node_i, built).into_iter().chain(others) {
                        if let Some(crate::track::net::PlatformAt::On { face, .. }) = net.platform(pid).and_then(|p| p.at()) {
                            plat[k] &= crate::track::net::face_only(face);
                        }
                    }
                }
                for k in 0..n {
                    let mut u = if has_line_only {
                        let served = ls
                            .stop_index(r, k)
                            .and_then(|i| ls.stops.get(i).copied())
                            .or_else(|| (r == 1 && ls.asymmetric).then(|| back.as_ref().and_then(|b| b.0.get(k).copied())).flatten())
                            .or_else(|| ls.stop_node(r, k));
                        served.map_or(0, |s| {
                            let p = net.stop_only(l, s);
                            if r == 0 { p & 3 } else { (p >> 2) & 3 }
                        })
                    } else {
                        0
                    };
                    if plat[k] != 0xFF {
                        u |= plat[k];
                    }
                    if u != 0 {
                        if ls.only[r].is_empty() {
                            ls.only[r].resize(n, 0);
                        }
                        ls.only[r][k] = u;
                    }
                }
            }
            ls.ok = detail == RailDetail::Timed;
            ls.built = built;
            ls.shift = net.line_shift(l);
        }
        _ => {}
    }
    ls
}

/// A bus line's service (T-1464): its stops from `bus::plan`, each hop timed by the road it crosses
/// (`bus::Pace`, T-2904), standing the line's dwell at the train stations and a short stand at each
/// street stop (T-1798), with no capacity holds.
fn build_bus(net: &Network, l: u32, r: &crate::track::bus::BusRoute) -> LineSvc {
    let mut ls = LineSvc::default();
    let plan = crate::track::bus::plan_route(net, l, r, r.built);
    if plan.stops.len() < 2 {
        return ls;
    }
    ls.stand = TurnCosts::line(net, l);
    let dwell = ls.stand.dwell_s;
    let n = plan.stops.len();
    let fwd_s: Vec<f64> = plan.stops.iter().map(|s| s.s).collect();
    // BRT stations need no extra dwell for any bus. Only a BRT line gets the shorter `BRT_STATION_STOP_S` stop.
    let brt_at = |s: &crate::track::bus::BusStop| s.station.is_some_and(|n| net.is_brt_station(n));
    let fwd_dw: Vec<f64> = plan.stops.iter().map(|s| if s.station.is_some() && !brt_at(s) { dwell } else { 0.0 }).collect();
    let fwd_cut: Vec<f64> = plan.stops.iter().map(|s| if r.brt && brt_at(s) { crate::track::streets::BUS_STOP_S - BRT_STATION_STOP_S } else { 0.0 }).collect();
    let len = plan.len;
    let ways = net.busways();
    let pace = crate::track::bus::Pace::along_with(net, &ways, &r.points, &plan.cum, &r.kinds, len).brt(r.brt);
    let rev_s: Vec<f64> = fwd_s.iter().rev().map(|s| len - s).collect();
    let rev_dw: Vec<f64> = fwd_dw.iter().rev().copied().collect();
    let rev_cut: Vec<f64> = fwd_cut.iter().rev().copied().collect();
    let rev_street: Vec<f64> = plan.street.iter().rev().map(|s| len - s).collect();
    // T-4380: a by-hand line whose start is no stop still runs from it: the trip is worked out from the route's end (a point
    // that is no stop, `lead`), and the stops' own times are kept
    let lead = plan.first_off && plan.stops[0].s > 0.0;
    // the stops each run drives by without stopping, none left empty as on a train's run
    let passed = |bit: u8| -> Vec<bool> { plan.stops.iter().map(|s| s.serves.runs & bit == 0).collect() };
    let (out_pass, mut back_pass) = (passed(1), passed(2));
    back_pass.reverse();
    let make = |s: Vec<f64>, pass: Vec<bool>, dw: &[f64], cut: &[f64], street: &[f64], pace: &crate::track::bus::Pace, pre: bool, post: bool| {
        // the trip is worked out from the stops it makes
        let made = |v: &[f64]| -> Vec<f64> { v.iter().zip(&pass).filter(|x| !x.1).map(|x| *x.0).collect() };
        let (mut ps, mut pd, mut pc) = (made(&s), made(dw), made(cut));
        if pre {
            ps.insert(0, 0.0);
            pd.insert(0, 0.0);
            pc.insert(0, 0.0);
        }
        if post {
            ps.push(len);
            pd.push(0.0);
            pc.push(0.0);
        }
        let mut p = crate::track::bus::profile_cut(&ps, &pd, &pc, street, pace, r.rule() != crate::track::bus::StopRule::Auto);
        if pre {
            p.arr.remove(0);
            p.dep.remove(0);
        }
        if post {
            p.arr.pop();
            p.dep.pop();
        }
        for k in (0..n).filter(|&k| pass[k]) {
            p.arr.insert(k, 0.0);
            p.dep.insert(k, 0.0);
        }
        time_passed(&mut p, &s, |k| pass[k]);
        let top = p.phases.iter().map(|x| x.v).fold(0.0, f64::max);
        Run {
            len,
            turn: vec![false; n],
            jump: vec![0.0; n],
            limits: vec![[0.0, top]],
            free: p.clone(),
            holds: Default::default(),
            stop_holds: std::array::from_fn(|_| vec![0.0; n]),
            prof: std::array::from_fn(|s| if net.slot_worked(s) { p.clone() } else { Profile::default() }),
            stop_s: s,
            pass: if pass.contains(&true) { pass } else { vec![] },
            ..Default::default()
        }
    };
    ls.stops = plan.stops.iter().map(|s| s.id).collect();
    if !net.line_only(l).is_empty() || !r.only.is_empty() {
        let resolved = crate::track::bus::resolve_only(net, &plan, net.line_only(l), &r.only);
        if !resolved.is_empty() {
            let n = plan.stops.len();
            for (r_idx, shift) in [(0, 0), (1, 2)] {
                for k in 0..n {
                    let s_idx = if r_idx == 0 { k } else { n - 1 - k };
                    let packed = resolved.iter().find(|x| x.0 == plan.stops[s_idx].id).map_or(0, |x| x.1);
                    let u = (packed >> shift) & 3;
                    if u != 0 {
                        if ls.only[r_idx].is_empty() {
                            ls.only[r_idx].resize(n, 0);
                        }
                        ls.only[r_idx][k] = u;
                    }
                }
            }
        }
    }
    // T-2899: a route that ends where it starts is a circle
    if crate::track::bus::is_closed(&r.points) {
        ls.kind = LoopKind::Circle;
        ls.carries_on = [true; 2];
        ls.one_way = net.line_one_way[l as usize];
    }
    ls.runs = [make(fwd_s, out_pass, &fwd_dw, &fwd_cut, &plan.street, &pace, lead, false), make(rev_s, back_pass, &rev_dw, &rev_cut, &rev_street, &pace.reversed(), false, lead)];
    ls.cars = 1;
    ls.train_len = r.size.len_m();
    ls.car_crush = r.size.crush();
    ls.brt = r.brt;
    ls.ok = true;
    ls.built = net.line_constructed_with(l, || ways);
    ls.shift = net.line_shift(l);
    ls.bus = Some(plan);
    ls
}

/// A ferry line's service (T-2193): its ports in order, the boat run as a train under the route's speeds, standing
/// the line's dwell at the ports between its ends, with no capacity holds.
fn build_ferry(net: &Network, l: u32, r: &crate::track::ferry::FerryRoute) -> LineSvc {
    use crate::track::ferry;
    let ty = net.line_type(l);
    let mut ls = LineSvc { train: Some(ty), ..Default::default() };
    let ports = net.line_stops(l);
    let plan = ferry::plan(net, ports, r);
    if plan.stops.len() < 2 {
        return ls;
    }
    let (n, len) = (plan.stops.len(), plan.len);
    ls.stand = TurnCosts::line(net, l);
    let dwell = ls.stand.dwell_s;
    let fwd_s: Vec<f64> = plan.stops.iter().map(|s| s.s).collect();
    let rev_s: Vec<f64> = fwd_s.iter().rev().map(|s| len - s).collect();
    let dw: Vec<f64> = (0..n).map(|i| if i == 0 || i + 1 == n { 0.0 } else { dwell }).collect();
    let fwd = ferry::limits(r, &plan.cum);
    let rev = ferry::reversed(&fwd, len);
    let spec = ty.spec();
    let motion = spec.motion();
    let make = |s: Vec<f64>, iv: &[(f64, f64, f64)]| {
        let limits: Vec<[f64; 2]> = iv.iter().map(|x| [x.0, x.2]).collect();
        let p = profile::run(&limits, &s, &[], &dw, &[], motion);
        Run {
            len,
            turn: vec![false; n],
            jump: vec![0.0; n],
            limits,
            motion,
            free: p.clone(),
            holds: Default::default(),
            stop_holds: std::array::from_fn(|_| vec![0.0; n]),
            prof: std::array::from_fn(|s| if net.slot_worked(s) { p.clone() } else { Profile::default() }),
            stop_s: s,
            ..Default::default()
        }
    };
    ls.stops = ports.to_vec();
    if ferry::is_closed(ports) {
        ls.kind = LoopKind::Circle;
        ls.carries_on = [true; 2];
        ls.one_way = net.line_one_way[l as usize];
    }
    ls.runs = [make(fwd_s, &fwd), make(rev_s, &rev)];
    ls.cars = 1;
    ls.car_crush = crate::track::boarding::CRUSH_PER_CAR * spec.riders_scale;
    ls.train_len = r.boat.len_m();
    ls.ok = true;
    ls.built = net.line_constructed(l);
    ls.shift = net.line_shift(l);
    ls.bus = Some(plan);
    ls.ferry = true;
    ls
}

#[cfg(test)]
thread_local! {
    /// T-4431: the slot profiles `Service::update_mirrored` kept from `week`'s build instead of laying them
    pub(crate) static PROFILES_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// T-4431: two builds of a line alike in what a build lays (not the holds or profiles an update gives them).
fn same_build(a: &LineSvc, b: &LineSvc) -> bool {
    let LineSvc {
        ok: _, built: _, running: _, stops: _, kind: _, carries_on: _, ends: _, dwell_seconds: _, one_way: _, asymmetric: _, runs: _,
        stand: _, cars: _, car_crush: _, train_len: _, round_trip: _, loop_meet: _, trains: _, delay: _, shift: _, bus: _, ferry: _,
        brt: _, train: _, timed: _, only: _,
    } = a;
    let run = |x: &Run, y: &Run| {
        let Run {
            segs: _, seg_off: _, nodes: _, node_s: _, len: _, stop_idx: _, calls: _, revisits: _, stop_s: _, turn: _, jump: _,
            pass: _, away: _, ends: _, end_back: _, shunts: _, limits: _, hops: _, saving: _, motion: _, free: _, holds: _,
            stop_holds: _, prof: _, vars: _, pattern: _,
        } = x;
        x.segs == y.segs && x.seg_off == y.seg_off && x.shunts == y.shunts && x.nodes == y.nodes && x.node_s == y.node_s && x.len == y.len
            && same_track(x, y) && x.away == y.away && x.free == y.free && x.saving == y.saving
    };
    a.ok == b.ok && a.built == b.built && a.running == b.running && a.stops == b.stops && a.only == b.only && a.kind == b.kind && a.carries_on == b.carries_on && a.ends == b.ends && a.one_way == b.one_way && a.asymmetric == b.asymmetric && a.dwell_seconds == b.dwell_seconds
        && a.stand == b.stand && a.cars == b.cars && a.car_crush == b.car_crush && a.train_len == b.train_len && a.loop_meet == b.loop_meet && a.shift == b.shift && a.ferry == b.ferry && a.brt == b.brt && a.train == b.train && (0..2).all(|r| run(&a.runs[r], &b.runs[r]))
}

/// T-4431: line `l`'s service `ls` is as a build of it now lays it, each worked slot's profile the one its holds give.
#[cfg(test)]
pub(crate) fn laid_afresh(net: &Network, l: u32, ls: &LineSvc) -> bool {
    same_build(ls, &build_line(net, l)) && (0..2).all(|r| net.slots().all(|lev| ls.runs[r].prof[lev] == profile_for(net, l, ls.stand, &ls.runs[r], lev)))
}

/// T-4431: two rail runs alike in all their profiles read (`profile_for`, beside their holds and the line's dwell and turnaround).
fn same_track(a: &Run, b: &Run) -> bool {
    a.calls == b.calls && a.stop_s == b.stop_s && a.stop_idx == b.stop_idx && a.jump == b.jump && a.turn == b.turn && a.pass == b.pass && a.ends == b.ends && a.limits == b.limits
        && a.motion == b.motion && a.revisits == b.revisits && a.end_back == b.end_back
}

fn profile_for(net: &Network, l: u32, stand: TurnCosts, run: &Run, level: usize) -> Profile {
    if net.line_bus[l as usize].is_some() || net.line_ferry[l as usize].is_some() {
        return run.free.clone();
    }
    profile_with(stand, run, &run.stop_holds[level], &run.holds[level])
}

/// A rail run's profile with these extra dwells per stop and track holds (T-3346 stage 2: a
/// variant's, or the slot's).
fn profile_with(stand: TurnCosts, run: &Run, stop_holds: &[f64], holds: &[Hold]) -> Profile {
    profile_with_plan(stand, run, stop_holds, &hold_plan(run, holds, &mut profile::PlanMemo::default()))
}

/// `profile_with` for holds already planned (`hold_plan`).
pub(crate) fn profile_with_plan(stand: TurnCosts, run: &Run, stop_holds: &[f64], plan: &profile::HoldPlan) -> Profile {
    let TurnCosts { terminus_s: turn, dwell_s: dwell } = stand;
    let mut dw = stand_times(run, turn);
    for (d, h) in dw.iter_mut().zip(stop_holds) {
        *d += h;
    }
    let mut p = run_profile_planned(run, &dw, dwell, turn, plan);
    p.hold += stop_holds.iter().sum::<f64>();
    p
}

impl Service {
    /// Whether line `l` built now comes out as the build it has.
    pub(crate) fn builds_same(&self, net: &Network, l: u32) -> bool {
        self.lines.get(l as usize).is_some_and(|ls| same_build(ls, &build_line(net, l)))
    }

    /// Bring everything up to date. `rebuilt` are lines whose path, stops, platforms or track
    /// geometry may have changed; `rescheduled` changed trains per hour. Stop changes are found
    /// by comparing with the stops the old profiles were built for.
    /// `capacity` says whether anything else the capacity pass reads changed (a crossing, a
    /// junction's ports or flying flag); without it and with no line changes, nothing runs.
    pub fn update(&mut self, net: &Network, rebuilt: &[u32], rescheduled: &[u32], capacity: bool) -> ServiceDirty {
        self.update_scoped(net, rebuilt, rescheduled, capacity, None)
    }

    /// `update`, with the capacity pass rebuilt only around `touched` (the edges, nodes, and moved rails the
    /// edit touched, T-050 / T-6480) instead of from scratch. `None` runs the global pass.
    pub fn update_scoped(&mut self, net: &Network, rebuilt: &[u32], rescheduled: &[u32], capacity: bool, touched: Option<(&[u32], &[u32], &[u32])>) -> ServiceDirty {
        self.update_from(net, rebuilt, rescheduled, capacity, touched, None)
    }

    /// T-4431: `update_scoped` of the weekend service (`TrackWorld::mirror_weekend`) right after `week`'s own over the same
    /// lines on the same track: each rebuilt line is `week`'s build of it (a build reads nothing the two services differ in,
    /// rates and trains), and a slot whose holds come out as `week`'s takes `week`'s profile, on any line laid alike.
    pub(crate) fn update_mirrored(&mut self, net: &Network, rebuilt: &[u32], rescheduled: &[u32], capacity: bool, touched: Option<(&[u32], &[u32], &[u32])>, week: &Service) -> ServiceDirty {
        self.update_from(net, rebuilt, rescheduled, capacity, touched, Some(week))
    }

    fn update_from(&mut self, net: &Network, rebuilt: &[u32], rescheduled: &[u32], capacity: bool, touched: Option<(&[u32], &[u32], &[u32])>, week: Option<&Service>) -> ServiceDirty {
        if !capacity && rebuilt.is_empty() && rescheduled.is_empty() {
            if let Some((_, _, rails)) = touched.filter(|t| !t.2.is_empty()) {
                self.note_moved(net, &[], &[], Some(rails));
            }
            return ServiceDirty::default();
        }
        #[cfg(test)]
        let mut t = crate::track::scans::start();
        let sorted = |v: &[u32]| {
            let mut v = v.to_vec();
            v.sort_unstable();
            v.dedup();
            v
        };
        let (rebuilt, rescheduled) = (&sorted(rebuilt)[..], &sorted(rescheduled)[..]);
        #[cfg(test)]
        crate::track::scans::count("svc.rebuilt", rebuilt.len());
        let mut d = ServiceDirty { rebuilt: rebuilt.to_vec(), ..Default::default() };
        self.lines.resize_default(net.line_count());
        // T-4149: what places each rebuilt line's runs on the track, to tell the lines that run anywhere new
        let old_geo: Vec<(bool, [(Vec<DEntry>, Vec<f64>, f64); 2])> = rebuilt
            .iter()
            .map(|&l| { let ls = &self.lines[l as usize]; (ls.ok, std::array::from_fn(|r| (ls.runs[r].segs.clone(), ls.runs[r].seg_off.clone(), ls.runs[r].len))) })
            .collect();
        let old_times: Vec<(u32, [Vec<Vec<f64>>; 2])> = rebuilt
            .iter()
            .map(|&l| (l, std::array::from_fn(|r| (0..SLOTS).map(|lev| self.lines[l as usize].stop_to_stop_safe(r, lev)).collect())))
            .collect();
        let mut demand: Vec<u32> = rescheduled.to_vec();
        // The incremental capacity pass needs the old and new paths of the rebuilt lines.
        let mut path_edges: Vec<u32> = vec![];
        let mut path_nodes: Vec<u32> = vec![];
        // T-3945: both runs, since the way back can call at platforms the way out does not (a street
        // tram's stop on each side of the road): a platform only one run visits otherwise keeps the
        // old line's stop indices
        let mut add_path = |ls: &LineSvc| {
            if ls.running {
                for run in &ls.runs {
                    path_edges.extend(run.segs.iter().map(|&p| net.d_piece(p.edge())));
                    path_nodes.extend_from_slice(&run.nodes);
                }
            }
        };
        for &l in rebuilt {
            add_path(&self.lines[l as usize]);
        }
        // the rebuilt lines that are `week`'s builds, ascending
        let mut taken: Vec<u32> = vec![];
        for &l in rebuilt {
            if let Some(held) = &mut self.timing_held {
                if !held.iter().any(|h| h.0 == l)
                    && self.lines[l as usize].runs.iter().any(|r| r.vars.iter().any(|v| !v.is_empty()))
                {
                    held.extend(crate::track::timing::take(self.lines.make_mut(l as usize)).map(|h| (l, h)));
                }
            }
            let old = self.lines.get_arc(l as usize).unwrap().clone();
            let built = week.and_then(|w| w.lines.get_arc(l as usize)).cloned();
            #[cfg(test)]
            if let Some(b) = &built {
                assert!(same_build(b, &build_line(net, l)), "line {l}: the weekdays' build is not this one's");
            }
            if built.is_some() {
                taken.push(l);
            }
            self.lines.set_arc(l as usize, built.unwrap_or_else(|| Arc::new(build_line(net, l))));
            let now = &self.lines[l as usize];
            if now.ok != old.ok || now.running != old.running || now.stops != old.stops || now.only != old.only || now.carries_on != old.carries_on {
                demand.push(l);
            }
        }
        #[cfg(test)]
        crate::track::scans::lap(&mut t, "svc.build_lines");
        self.note_moved(net, rebuilt, &old_geo, touched.map(|t| t.2));
        #[cfg(test)]
        crate::track::scans::lap(&mut t, "svc.note_moved");
        // Lines whose holds may have changed: all of them after the global pass; after the
        // incremental one, the owners of resources rebuilt or re-solved, plus every rebuilt or
        // rescheduled line.
        let affected: Vec<bool> = match touched {
            None => {
                self.cap = capacity::build(net, &self.lines);
                #[cfg(test)]
                crate::track::scans::lap(&mut t, "svc.cap_build");
                capacity::solve(&mut self.cap, net);
                #[cfg(test)]
                crate::track::scans::lap(&mut t, "svc.cap_solve");
                vec![true; self.lines.len()]
            }
            Some((edges, nodes, _)) => {
                for &l in rebuilt {
                    add_path(&self.lines[l as usize]);
                }
                path_edges.extend_from_slice(edges);
                path_nodes.extend_from_slice(nodes);
                path_edges.sort_unstable();
                path_edges.dedup();
                path_nodes.sort_unstable();
                path_nodes.dedup();
                let mut a = self.cap.update(net, &self.lines, &path_edges, &path_nodes, rescheduled);
                for &l in rebuilt.iter().chain(rescheduled) {
                    if let Some(x) = a.get_mut(l as usize) {
                        *x = true;
                    }
                }
                #[cfg(test)]
                crate::track::scans::lap(&mut t, "svc.cap_update");
                a
            }
        };
        #[cfg(test)]
        crate::track::scans::count("svc.affected", affected.iter().filter(|&&b| b).count());
        let holds = capacity::holds_for(&self.cap, &self.lines, touched.map(|_| &affected[..]));
        #[cfg(test)]
        crate::track::scans::lap(&mut t, "svc.holds_for");
        for (&l, holds) in &holds {
            let l = l as usize;
            if !self.lines[l].ok {
                continue;
            }
            let forced = rebuilt.binary_search(&(l as u32)).is_ok();
            // (a rebuilt line taken from `week` holds `week`'s holds and the profiles they gave)
            let unlaid = forced && taken.binary_search(&(l as u32)).is_err();
            let resched = rescheduled.binary_search(&(l as u32)).is_ok();
            let holds_changed = unlaid || (0..2).any(|r| {
                let run = &self.lines[l].runs[r];
                net.slots().any(|lev| {
                    let (h, sh) = &holds[r][lev];
                    *h != run.holds[lev] || *sh != run.stop_holds[lev]
                })
            });
            if !holds_changed && !forced && !resched {
                continue;
            }
            let before: [Vec<Vec<f64>>; 2] = if forced {
                old_times.iter().find(|o| o.0 == l as u32).map(|o| o.1.clone()).unwrap_or_default()
            } else {
                std::array::from_fn(|r| (0..SLOTS).map(|lev| self.lines[l].stop_to_stop_safe(r, lev)).collect())
            };
            let ls = self.lines.make_mut(l);
            let mut changed = false;
            let rail = net.line_bus[l].is_none() && net.line_ferry[l].is_none();
            for r in 0..2 {
                // `week`'s run of a line not rebuilt here, where laid alike
                let mut like: Option<Option<&Run>> = None;
                for lev in net.slots() {
                    let (h, sh) = &holds[r][lev];
                    let run = &mut ls.runs[r];
                    if unlaid || *h != run.holds[lev] || *sh != run.stop_holds[lev] {
                        run.holds[lev] = h.clone();
                        run.stop_holds[lev] = sh.clone();
                        let w = *like.get_or_insert_with(|| week.and_then(|w| w.lines.get(l)).map(|w| &w.runs[r]).filter(|w| !forced && rail && same_track(w, run)));
                        run.prof[lev] = match w.filter(|w| w.holds[lev] == *h && w.stop_holds[lev] == *sh) {
                            Some(w) => {
                                #[cfg(test)]
                                PROFILES_TAKEN.with(|c| c.set(c.get() + 1));
                                w.prof[lev].clone()
                            }
                            None => profile_for(net, l as u32, ls.stand, run, lev),
                        };
                        changed = true;
                    } else if forced {
                        #[cfg(test)]
                        PROFILES_TAKEN.with(|c| c.set(c.get() + 1));
                    }
                    changed |= forced;
                }
            }
            if changed || resched {
                // its variants are worked out again once the edit has settled (`timing::retime`)
                ls.timed = None;
                let stand = ls.close_stands();
                for lev in net.slots() {
                    let (a, b) = (&ls.runs[0].prof[lev], &ls.runs[1].prof[lev]);
                    ls.delay[lev] = a.hold + if ls.one_way { 0.0 } else { b.hold };
                    ls.round_trip[lev] = ls.round_trip_at(net, l, lev, a.duration, b.duration, stand);
                    ls.trains[lev] = ls.fleet(ls.round_trip[lev], net.line_tph[l][lev] as f64);
                }
            }
            if changed {
                d.recomputed.push(l as u32);
                let moved = (0..2).any(|r| {
                    net.slots().any(|lev| {
                        let now = ls.stop_to_stop_safe(r, lev);
                        let was = before[r].get(lev).cloned().unwrap_or_default();
                        now.len() != was.len() || now.iter().zip(&was).any(|(a, b)| (a - b).abs() >= DEMAND_TIME_EPS_S)
                    })
                });
                if moved {
                    demand.push(l as u32);
                }
            }
        }
        #[cfg(test)]
        crate::track::scans::lap(&mut t, "svc.profiles");
        // One step: lines sharing a resource with a line that changed.
        for r in self.cap.resources_of_lines(rebuilt.iter().chain(rescheduled).copied(), false) {
            d.shared.extend(self.cap.users_of(r as usize).iter().map(|u| u.line));
        }
        for v in [&mut d.shared, &mut demand] {
            v.sort_unstable();
            v.dedup();
        }
        d.demand = demand;
        self.note_changed(rebuilt);
        self.note_changed(rescheduled);
        #[cfg(test)]
        crate::track::scans::lap(&mut t, "svc.shared_tail");
        self.note_changed(&d.recomputed);
        d
    }

    /// T-4149: of the lines just rebuilt (`was`: each one's ok and runs' entries, offsets and length before), those whose
    /// runs can lie anywhere new: a train line whose entries, offsets or length moved, or with an edge under it in
    /// `edges` (touched: its shape may have), every bus and ferry line (laid along its route), every line after a global
    /// pass (`edges` None). An edit rebuilds every bus line and every line with a way back on most edits; most run where
    /// they ran.
    fn note_moved(&mut self, net: &Network, rebuilt: &[u32], was: &[(bool, [(Vec<DEntry>, Vec<f64>, f64); 2])], edges: Option<&[u32]>) {
        let recut = std::mem::take(&mut self.recut_only);
        let Some(moved) = self.moved.as_mut() else { return };
        let mut touched = edges.map(|e| e.to_vec());
        if let Some(t) = touched.as_mut() {
            t.sort_unstable();
            t.dedup();
        }
        let merge_span = |spans: &mut std::collections::HashMap<(u32, u8), Option<Span>>, key: (u32, u8), s: Option<Span>| {
            let merged = match spans.get(&key) {
                None => s,
                Some(None) => None,
                // (the earlier span in the offsets of now: it moved by at most the later drift)
                Some(Some(a)) => s.map(|b| Span { lo: a.lo.min(b.lo) - b.drift, hi: a.hi.max(b.hi) + b.drift, drift: a.drift + b.drift }),
            };
            spans.insert(key, merged);
        };
        for (&l, (ok, runs)) in rebuilt.iter().zip(was) {
            let ls = &self.lines[l as usize];
            let bits = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            let same = touched.as_ref().is_some_and(|t| {
                ls.ok == *ok && ls.bus.is_none() && net.route_points(l).is_none()
                    && (0..2).all(|r| {
                        let (x, (segs, off, len)) = (&ls.runs[r], &runs[r]);
                        x.segs == *segs && x.len.to_bits() == len.to_bits() && bits(&x.seg_off, off) && !x.segs.iter().any(|&p| t.binary_search(&net.d_piece(p.edge())).is_ok())
                    })
            });
            if !same {
                moved.push(l);
                // T-4281: a train line that stays ok, on edges an edit touched (not a global pass): where each run moved
                let local = ls.ok && *ok && ls.bus.is_none() && net.route_points(l).is_none();
                for (r, (segs, off, len)) in runs.iter().enumerate() {
                    let s = touched.as_ref().filter(|_| local).and_then(|t| span_of(&ls.runs[r], segs, off, *len, &|p| t.binary_search(&net.d_piece(p.edge())).is_ok(), &|a, b| recut.binary_search(&net.d_piece(b.edge())).is_ok() && net.d_same_track(a, b)));
                    merge_span(&mut self.spans, (l, r as u8), s);
                }
            }
        }
        // T-6480: lines not rebuilt whose rails (e.g. a lead ramp on an end-node neighbour) are in `touched` still need
        // their kept samples refreshed without rebuilding their service or capacity.
        if let Some(t) = touched.as_ref().filter(|t| !t.is_empty()) {
            for (idx, ls) in self.lines.iter().enumerate() {
                let l = idx as u32;
                if rebuilt.binary_search(&l).is_ok() || !ls.ok || ls.bus.is_some() || net.route_points(l).is_some() {
                    continue;
                }
                let hits = (0..ls.live_runs()).any(|r| ls.runs[r].segs.iter().any(|&p| t.binary_search(&net.d_piece(p.edge())).is_ok()));
                if !hits {
                    continue;
                }
                moved.push(l);
                for r in 0..2 {
                    let run = &ls.runs[r];
                    let s = span_of(run, &run.segs, &run.seg_off, run.len, &|p| t.binary_search(&net.d_piece(p.edge())).is_ok(), &|a, b| recut.binary_search(&net.d_piece(b.edge())).is_ok() && net.d_same_track(a, b));
                    merge_span(&mut self.spans, (l, r as u8), s);
                }
            }
        }
        if moved.len() > 1 << 16 {
            self.moved = None;
            self.spans.clear();
        }
    }

    /// The round trips `lines` would have at the rates `net` holds now, from the capacity solve
    /// alone, leaving the service as it is (T-1787: an edit's settle probes with these). A hold adds
    /// its delay to the run, so each run's duration moves by the change in its holds' delays; the
    /// profiles, most of a settle's cost, are not worked out.
    pub fn probe_trips(&self, net: &Network, lines: &[u32]) -> Vec<[f64; SLOTS]> {
        let (moved, affected) = self.cap.probe(net, &self.lines, lines);
        let holds = capacity::holds_with(&self.cap, &moved, &self.lines, Some(&affected));
        let total = |h: &[Hold], stops: &[f64]| h.iter().filter(|h| h.delay >= HOLD_MIN_S).map(|h| h.delay).sum::<f64>() + stops.iter().sum::<f64>();
        lines.iter().map(|&l| {
            let ls = &self.lines[l as usize];
            if !ls.ok || !affected[l as usize] {
                return ls.round_trip;
            }
            let stand = ls.close_stands();
            std::array::from_fn(|lev| {
                if !net.slot_worked(lev) {
                    return ls.round_trip[lev];
                }
                let [a, b] = [0, 1].map(|r| {
                    let run = &ls.runs[r];
                    let (h, sh) = &holds[&l][r][lev];
                    run.prof[lev].duration + total(h, sh) - total(&run.holds[lev], &run.stop_holds[lev])
                });
                ls.round_trip_at(net, l as usize, lev, a, b, stand)
            })
        }).collect()
    }

    /// Every line from scratch.
    pub fn update_all(&mut self, net: &Network) -> ServiceDirty {
        let all: Vec<u32> = (0..net.line_count() as u32).collect();
        self.update(net, &all, &all, true)
    }
}

#[cfg(test)]
mod span_tests {
    use super::*;

    /// T-4285: an entry past a station's split that moved by less than `SPAN_EPS_M` while the run's length came out the
    /// same bit for bit is counted in the span's drift, so the clock worker's kept samples are checked within it
    #[test]
    fn drift_covers_every_kept_entry() {
        let e = |edge: u32| DEntry::of(edge, 0);
        let was_segs = [e(1), e(2), e(3)];
        let was_off = [0.0, 10.0, 20.0];
        let moved = 1e-7;
        let x = Run { segs: vec![e(1), e(4), e(5), e(3)], seg_off: vec![0.0, 10.0, 15.0, 20.0 + moved], len: 30.0, ..Default::default() };
        let s = span_of(&x, &was_segs, &was_off, 30.0, &|p| [2, 4, 5].contains(&p.edge()), &|_, _| false).expect("a span");
        assert_eq!((s.lo, s.hi), (10.0, 20.0 + moved));
        assert!(s.drift >= (20.0 + moved) - 20.0, "drift {}", s.drift);
    }
}
