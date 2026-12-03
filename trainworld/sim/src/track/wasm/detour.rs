//! T-5055 (Stage 3 of notes/T-3975-split.md): crossover offer when a line's own edit routes a hop
//! >= 1.5x as long or >= 2 minutes slower for want of a crossover.
//!
//! Runs ONLY on the edited line's own stop/platform/via/route edit (invoked from `run_line_turnbacks`
//! after a rail edit succeeds), never on track-edit reroutes of other lines. Always produces an offer
//! (`saved_s > 0`, never silently auto-built) so the player can build the crossover(s) or keep the longer route.

use super::*;
use crate::track::platgoal::{Aim, PLAT_TIE_S};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Detour length ratio trigger: offer when actual hop length >= 1.5x the direct crossover route.
pub(super) const DETOUR_LEN_RATIO: f64 = 1.5;
/// Detour time trigger (s): offer when actual hop is >= 2 minutes slower than the direct crossover route.
pub(super) const DETOUR_TIME_S: f64 = 120.0;
/// Small tie-breaking penalty (s) per virtual crossover during detour search so existing real crossovers
/// still win and fewest virtual crossovers win, while still discovering 1.5x / 2-minute detours.
const DETOUR_VIRTUAL_PENALTY_S: f64 = 1.0;

#[derive(Default)]
struct DetourBuf {
    dist: Vec<f64>,
    prev: Vec<u64>,
    touched: Vec<u32>,
    heap: BinaryHeap<Step>,
}

thread_local! {
    static DETOUR_POOL: std::cell::RefCell<Vec<DetourBuf>> = const { std::cell::RefCell::new(vec![]) };
}

struct Step(f64, u64, u32);
impl PartialEq for Step {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Step {}
impl PartialOrd for Step {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Step {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

struct DetourSearch<'a> {
    net: &'a Network,
    buf: DetourBuf,
}

impl Drop for DetourSearch<'_> {
    fn drop(&mut self) {
        let mut buf = std::mem::take(&mut self.buf);
        for &i in &buf.touched {
            buf.dist[i as usize] = f64::INFINITY;
            buf.prev[i as usize] = 0;
        }
        buf.touched.clear();
        buf.heap.clear();
        DETOUR_POOL.with(|p| p.borrow_mut().push(buf));
    }
}

impl<'a> DetourSearch<'a> {
    fn new(net: &'a Network) -> Self {
        let n = 2 * net.d_slots();
        let mut buf = DETOUR_POOL.with(|p| p.borrow_mut().pop()).unwrap_or_default();
        if buf.dist.len() < n {
            buf.dist.resize(n, f64::INFINITY);
            buf.prev.resize(n, 0);
        }
        Self { net, buf }
    }

    #[inline]
    fn index(&self, d: u32, p: PathEntry) -> usize {
        self.net.d_slot(d) * 2 + path_dir(p) as usize
    }

    fn at(&self, p: PathEntry) -> Option<usize> {
        self.net.entry_d(p).map(|d| self.index(d, p))
    }

    fn reach(&mut self, p: PathEntry, d: u32, t: f64, from: Option<PathEntry>) {
        let i = self.index(d, p);
        let b = &mut self.buf;
        if t < b.dist[i] {
            if b.dist[i] == f64::INFINITY {
                b.touched.push(i as u32);
            }
            b.dist[i] = t;
            b.prev[i] = from.map_or(0, |q| q.raw());
            b.heap.push(Step(t, p.app_order(), i as u32));
        }
    }

    fn start(&mut self, p: PathEntry, extra: f64) {
        if let Some(d) = self.net.entry_d(p) {
            self.reach(p, d, self.net.entry_d_time(p, d) + extra, None);
        }
    }

    fn pop(&mut self) -> Option<(f64, PathEntry, u32)> {
        while let Some(Step(t, o, i)) = self.buf.heap.pop() {
            if t <= self.buf.dist[i as usize] {
                return Some((t, PathEntry::from_app_order(o), self.net.d_of_slot(i as usize / 2)));
            }
        }
        None
    }

    fn path_to(&self, p: PathEntry) -> Vec<PathEntry> {
        let mut out = vec![p];
        let mut cur = p;
        while let Some(q) = self.at(cur).map(|i| self.buf.prev[i]).filter(|&q| q != 0).map(PathEntry::from_raw) {
            out.push(q);
            cur = q;
        }
        out.reverse();
        out
    }
}

/// Filter `seeds` leaving `from` to the platform `picks` names on each side (mirrors `Network::start_at_picks`).
fn filter_start_picks(net: &Network, from: u32, picks: [Option<u8>; 2], seeds: &mut Vec<(PathEntry, u8)>) {
    if !net.by_track(from) {
        return;
    }
    let aimed = |st: PathEntry| -> Option<(u8, bool)> {
        let side = net.leave_side(st)?;
        let want = picks[side as usize].filter(|p| net.side_places(from, side).contains(p))?;
        let at = net.first_stop_point(from, st).and_then(|sp| net.platform_place(from, sp.platform));
        Some((side, at == Some(want)))
    };
    let marks: Vec<Option<(u8, bool)>> = seeds.iter().map(|x| aimed(x.0)).collect();
    let hit = [0u8, 1].map(|w| marks.iter().any(|m| *m == Some((w, true))));
    let mut k = 0;
    seeds.retain(|_| {
        let keep = marks[k].map_or(true, |(w, on)| on || !hit[w as usize]);
        k += 1;
        keep
    });
}

/// Bounded low-penalty relaxed hop search (same-direction virtual track hops on 2+ track pieces at
/// `DETOUR_VIRTUAL_PENALTY_S`), stopping once settled time exceeds `max_t`.
#[allow(clippy::too_many_arguments)]
fn search_hop_detour<'a>(
    net: &'a Network,
    from: u32,
    arrived: Arrived,
    tram: bool,
    picks: [Option<u8>; 2],
    line: Option<u32>,
    turn: bool,
    max_t: f64,
    mut done: impl FnMut(u32, PathEntry, u8, f64) -> bool,
) -> (DetourSearch<'a>, Option<(PathEntry, u8)>) {
    let barred = |p: PathEntry| net.edge_barred(path_edge(p), tram) || !net.open_to(p, line);
    let mut s = DetourSearch::new(net);
    let (on, rev_cost) = match arrived {
        Arrived::On(p) => (net.entry_d(p).filter(|_| net.arrive_at(p).0 == from).map(|d| (p, d)), REVERSAL_SEARCH_S),
        Arrived::Terminus(p) => (net.entry_d(p).filter(|_| net.arrive_at(p).0 == from).map(|d| (p, d)), 0.0),
        _ => (None, REVERSAL_SEARCH_S),
    };
    if let Some((p, d)) = on {
        let fwd = net.table_from(p, d, false).chain(net.cut_from(p, d, false)).map(|m| (m, 0.0));
        let turns = net.table_from(p, d, true).chain(net.cut_from(p, d, true)).filter(|_| turn).map(|m| (m, rev_cost));
        for ((nst, _, nd), extra) in fwd.chain(turns) {
            if !barred(nst) {
                s.reach(nst, nd, net.entry_d_time(nst, nd) + extra, None);
            }
        }
    } else {
        let arrived = match arrived {
            Arrived::None => None,
            Arrived::Side(x) => Some(x),
            Arrived::On(p) | Arrived::Terminus(p) => net.arrive_side(p),
        };
        let mut seeds: Vec<(PathEntry, u8)> = vec![];
        if let Some((e, k)) = net.cut_at(from) {
            for t in net.piece_tracks(e) {
                for dir in 0..2 {
                    let p = with_part(net.track_entry(t, dir), if dir == 0 { k + 1 } else { k });
                    if net.track_of(p) == Some(t) {
                        seeds.push((p, 1 - dir as u8));
                    }
                }
            }
        } else {
            let p = &net.node_ports[from as usize];
            for (k, &c) in p.ends().iter().enumerate() {
                for q in net.port_entries(c) {
                    seeds.push((q, p.side[k]));
                }
            }
        }
        if arrived.is_none() && net.by_track(from) {
            let has_plat: Vec<bool> = seeds.iter().map(|&(st, _)| net.first_stop_point(from, st).is_some()).collect();
            let any_plat = [0u8, 1].map(|w| seeds.iter().zip(&has_plat).any(|(&(_, side), &ok)| side == w && ok));
            let mut idx = 0;
            seeds.retain(|&(_, side)| {
                let keep = has_plat[idx] || !any_plat[side as usize];
                idx += 1;
                keep
            });
        }
        if picks.iter().any(|p| p.is_some()) {
            filter_start_picks(net, from, picks, &mut seeds);
        }
        for (st, side) in seeds {
            if !barred(st) {
                s.start(st, if arrived == Some(side) { rev_cost } else { 0.0 });
            }
        }
    }
    while let Some((t, st, d)) = s.pop() {
        if t > max_t {
            break;
        }
        let (node, arr) = net.arrive_at(st);
        let arr_side = match arr {
            Some(i) => net.node_ports[node as usize].side[i],
            None => if net.at_cut(st) { path_dir(st) as u8 } else { 0 },
        };
        if done(node, st, arr_side, t) {
            return (s, Some((st, arr_side)));
        }
        // Relax same-direction virtual track hops on 2+ track pieces.
        let e = path_edge(st);
        if net.edge_tracks[e as usize] >= 2 {
            let dir = path_dir(st);
            let part = path_part(st);
            let t1 = net.d_track(d);
            let want_bit = if dir == 0 { WAY_AB } else { WAY_BA };
            for t2 in net.piece_tracks(e) {
                if t2 == t1 || net.track(t2).way & want_bit == 0 {
                    continue;
                }
                let st2 = with_part(net.track_entry(t2, dir), part);
                if barred(st2) {
                    continue;
                }
                let Some(d2) = net.d_of(t2, part) else { continue };
                s.reach(st2, d2, t + DETOUR_VIRTUAL_PENALTY_S, Some(st));
            }
        }
        if arr.is_none() {
            for (nst, _, nd) in net.cut_from(st, d, false) {
                if !barred(nst) {
                    s.reach(nst, nd, t + net.entry_d_time(nst, nd), Some(st));
                }
            }
            continue;
        }
        let back = if net.turn_end(node) { arr } else { None };
        let turns = back.into_iter().flat_map(|i| net.table_from(st, d, true).filter(move |x| x.1 == i));
        for (nst, k, nd) in net.table_from(st, d, false).chain(turns) {
            if !barred(nst) {
                let enter = t + if back == Some(k) { REVERSAL_SEARCH_S } else { 0.0 };
                s.reach(nst, nd, enter + net.entry_d_time(nst, nd), Some(st));
            }
        }
    }
    (s, None)
}

#[allow(clippy::too_many_arguments)]
fn hop_to_detour(
    net: &Network,
    from: u32,
    to: u32,
    arrived: Arrived,
    want: Option<u8>,
    tram: bool,
    ends: HopEnds,
    turn: bool,
    must_stop: bool,
    max_t: f64,
) -> Option<(Vec<PathEntry>, u8)> {
    let mut aim = Aim::new_strict(net, to, want, ends.to, must_stop);
    let (s, _) = search_hop_detour(net, from, arrived, tram, ends.from, ends.line, turn, max_t, |node, st, side, t| {
        if node == to {
            aim.offer(net, t, side, st)
        } else {
            aim.tick(net, t)
        }
    });
    let (end, side) = aim.finish(net)?;
    Some((s.path_to(PathEntry::from_raw(end)), side))
}

#[allow(clippy::too_many_arguments)]
fn find_hop_detour(
    net: &Network,
    from: u32,
    to: u32,
    arrived: Arrived,
    want: Option<u8>,
    tram: bool,
    ends: HopEnds,
    must_stop: bool,
    max_t: f64,
) -> Option<Vec<PathEntry>> {
    if ends.vias[0].is_none() {
        return hop_to_detour(net, from, to, arrived, want, tram, ends, true, must_stop, max_t).map(|(p, _)| p);
    }
    let (mut path, mut at, mut arr, mut picks, mut turn) = (vec![], from, arrived, ends.from, true);
    let live: Vec<_> = ends.vias.iter().flatten().filter(|&&v| net.hop_via_live(v)).collect();
    for (k, &&v) in live.iter().enumerate() {
        let target = net.via_target(v);
        let (s, hit) = search_hop_detour(net, at, arr, tram, picks, ends.line, turn, max_t, |_, st, _, _| net.via_hits(target, st));
        let (st, side) = hit?;
        path.extend(s.path_to(st));
        at = net.arrive_at(st).0;
        if at == to && k + 1 == live.len() {
            if Aim::new_strict(net, to, want, ends.to, must_stop).takes(net, side, st) {
                return Some(path);
            }
            let e = path_edge(st);
            if net.edge_tracks[e as usize] >= 2 {
                let dir = path_dir(st);
                let part = path_part(st);
                let want_bit = if dir == 0 { WAY_AB } else { WAY_BA };
                let t1 = net.track_of(st);
                let recs = &net.edge_recs[e as usize];
                let s1 = recs.slot_of(path_key(st));
                let mut best: Option<(usize, PathEntry)> = None;
                for t2 in net.piece_tracks(e) {
                    if Some(t2) == t1 || net.track(t2).way & want_bit == 0 {
                        continue;
                    }
                    let st2 = with_part(net.track_entry(t2, dir), part);
                    if net.edge_barred(e, tram) || !net.open_to(st2, ends.line) {
                        continue;
                    }
                    if Aim::new_strict(net, to, want, ends.to, must_stop).takes(net, side, st2) {
                        let dist = s1.zip(recs.slot_of(net.track(t2).key)).map_or(1, |(a, b)| a.abs_diff(b) as usize);
                        if best.map_or(true, |(bd, _)| dist < bd) {
                            best = Some((dist, st2));
                        }
                    }
                }
                if let Some((_, st2)) = best {
                    path.push(st2);
                    return Some(path);
                }
            }
        }
        (arr, picks, turn) = (Arrived::On(st), [None; 2], net.turn_end(at));
    }
    let (rest, _) = hop_to_detour(
        net,
        at,
        to,
        arr,
        want,
        tram,
        HopEnds { from: picks, to: ends.to, from_side: None, line: ends.line, vias: Default::default() },
        turn,
        must_stop,
        max_t,
    )?;
    path.extend(rest);
    Some(path)
}

/// One stop-to-stop hop extracted from a live run path.
struct RunHop {
    from: u32,
    to: u32,
    hop_path: Vec<PathEntry>,
    arrived: Arrived,
    want: Option<u8>,
    ends: HopEnds,
    must_stop: bool,
}

fn split_run_hops(net: &Network, stops: &[u32], path: &[PathEntry], rules: StopRules, first_arrived: Arrived) -> Vec<RunHop> {
    if stops.len() < 2 || path.is_empty() {
        return vec![];
    }
    let sn = net.stop_nodes_for(path, stops);
    let turns = net.stop_turns(&sn, path);
    let Some((at, stopped)) = net.match_run(&sn.nodes, stops, &turns, rules, path) else {
        return vec![];
    };
    let active: Vec<(usize, u32)> = stops
        .iter()
        .enumerate()
        .filter(|&(k, _)| stopped[k])
        .map(|(k, &st)| (at[k], st))
        .collect();
    if active.len() < 2 {
        return vec![];
    }
    let active_stops: Vec<u32> = active.iter().map(|&(_, s)| s).collect();
    let hop_vias = net.hop_vias(&active_stops, rules.vias, rules.run);
    let hop_rules = StopRules { vias: &hop_vias, ..rules };
    let closes = active_stops.len() >= 3 && active_stops[0] == active_stops[active_stops.len() - 1];
    let first_entry = path.first().copied();

    let mut out = Vec::with_capacity(active.len() - 1);
    for (k, w) in active.windows(2).enumerate() {
        let (a_idx, from) = w[0];
        let (b_idx, to) = w[1];
        if a_idx >= b_idx || b_idx > path.len() {
            continue;
        }
        let arrived = if a_idx > 0 { Arrived::On(path[a_idx - 1]) } else { first_arrived };
        let ends = HopEnds::of(hop_rules, from, to, k, matches!(arrived, Arrived::None));
        let want = if closes && k + 2 == active.len() {
            first_entry.and_then(|f| net.leave_side(f).map(|s| 1 - s))
        } else {
            net.one_stop_side(hop_rules.ones, to)
        };
        let must_stop = k + 2 == active.len() || ends.to.iter().any(|p| p.is_some()) || want.is_some();
        out.push(RunHop {
            from,
            to,
            hop_path: path[a_idx..b_idx].to_vec(),
            arrived,
            want,
            ends,
            must_stop,
        });
    }
    out
}

fn station_multi_track(net: &Network, n: u32) -> bool {
    if !net.node_ok(n) {
        return false;
    }
    if let Some((e, _)) = net.anchor_of(n) {
        return net.edge_ok(e) && net.edge_tracks[e as usize] >= 2;
    }
    net.node_ports[n as usize].ends().iter().any(|&c| {
        let e = c >> 1;
        net.edge_ok(e) && net.edge_tracks[e as usize] >= 2
    })
}

fn hop_on_multi_track(net: &Network, hop: &RunHop) -> bool {
    station_multi_track(net, hop.from)
        || station_multi_track(net, hop.to)
        || hop.hop_path.iter().any(|&p| {
            let e = path_edge(p);
            net.edge_ok(e) && net.edge_tracks[e as usize] >= 2
        })
}

fn hop_metrics(net: &Network, path: &[PathEntry], turnaround_s: f64) -> (f64, f64) {
    let len: f64 = path.iter().map(|&p| net.entry_len(p)).sum();
    let drive: f64 = path.iter().map(|&p| net.entry_time(p)).sum();
    let revs = net.path_reversals(path).len() as f64;
    (len, drive + revs * turnaround_s)
}

fn relaxed_hop_metrics(net: &Network, path: &[PathEntry], turnaround_s: f64) -> (f64, f64) {
    let mut len = 0.0;
    let mut drive = 0.0;
    for (i, &p) in path.iter().enumerate() {
        if i > 0 {
            let prev = path[i - 1];
            if path_edge(prev) == path_edge(p)
                && path_dir(prev) == path_dir(p)
                && path_part(prev) == path_part(p)
                && path_key(prev) != path_key(p)
            {
                continue;
            }
        }
        len += net.entry_len(p);
        drive += net.entry_time(p);
    }
    let revs = net.path_reversals(path).len() as f64;
    (len, drive + revs * turnaround_s)
}

fn is_detour(actual_len: f64, actual_time: f64, short_len: f64, short_time: f64) -> bool {
    (short_len > 0.0 && actual_len >= DETOUR_LEN_RATIO * short_len) || (actual_time - short_time >= DETOUR_TIME_S)
}

fn back_first_arrived(net: &Network, stops: &[u32], fwd_path: &[PathEntry], back_path: &[PathEntry]) -> Arrived {
    if closed(stops) {
        return Arrived::None;
    }
    let (Some(&fwd_last), Some(&b0)) = (fwd_path.last(), back_path.first()) else {
        return Arrived::None;
    };
    if net.turn_ok(fwd_last, b0) || net.move_ok(fwd_last, b0) {
        Arrived::Terminus(fwd_last)
    } else {
        Arrived::None
    }
}

impl TrackApi {
    /// Snapshot every hop `(from, to, hop_path)` of line `id`'s forward and return runs before a line edit,
    /// so `check_detour_offer` only inspects hops added or changed by this edit (preventing re-nagging on
    /// previously declined detours and keeping per-click work O(1)).
    pub(super) fn snapshot_line_hops(&self, id: u32) -> HashSet<(u32, u32, Vec<PathEntry>)> {
        let mut out = HashSet::new();
        let net = &self.w.net;
        if !net.line_ok(id) || net.is_bus(id) || net.is_ferry(id) {
            return out;
        }
        let Some(d) = net.line_data(id) else { return out };
        let rules = d.rules(id);
        for h in split_run_hops(net, &d.stops, &d.path, rules, Arrived::None) {
            out.insert((h.from, h.to, h.hop_path));
        }
        if !(closed(&d.stops) && d.one_way) {
            if let Some((back_stops, back_path)) = net.back_run_with(&d.stops, &d.path, rules, &d.picks) {
                let arr0 = back_first_arrived(net, &d.stops, &d.path, &back_path);
                for h in split_run_hops(net, &back_stops, &back_path, rules.for_run(1), arr0) {
                    out.insert((h.from, h.to, h.hop_path));
                }
            }
        }
        out
    }

    /// T-5055: after a rail line's own edit succeeds (`r == 0`), inspect changed hops on 2+ track pieces.
    /// When a crossover would shorten a hop by >= 1.5x or save >= 2 minutes, plan & verify the crossover(s)
    /// and store `self.crossover_offer` with `saved_s = Some(...)` (always an offer, never silently built).
    pub(super) fn check_detour_offer(&mut self, id: u32, before_hops: &HashSet<(u32, u32, Vec<PathEntry>)>) {
        if !self.w.net.line_ok(id) || self.w.net.is_bus(id) || self.w.net.is_ferry(id) {
            return;
        }
        let Some(d) = self.w.net.line_data(id) else { return };
        if d.stops.len() < 2 {
            return;
        }
        let closed_one_way = closed(&d.stops) && d.one_way;
        let turnaround_s = d.turnaround_s as f64;

        let (merged, cands, via_xys, old_fwd_metrics, old_back_metrics, fwd_changed_idx, back_changed_idx) = {
            let net = &self.w.net;
            let tram = net.stops_tram(&d.stops);
            let rules = d.rules(id);
            let old_fwd_hops = split_run_hops(net, &d.stops, &d.path, rules, Arrived::None);
            let old_back_hops = if closed_one_way {
                vec![]
            } else if let Some((back_stops, back_path)) = net.back_run_with(&d.stops, &d.path, rules, &d.picks) {
                let arr0 = back_first_arrived(net, &d.stops, &d.path, &back_path);
                split_run_hops(net, &back_stops, &back_path, rules.for_run(1), arr0)
            } else {
                vec![]
            };
            let old_fwd_metrics: Vec<(f64, f64)> = old_fwd_hops.iter().map(|h| hop_metrics(net, &h.hop_path, turnaround_s)).collect();
            let old_back_metrics: Vec<(f64, f64)> = old_back_hops.iter().map(|h| hop_metrics(net, &h.hop_path, turnaround_s)).collect();

            let mut fwd_needs: Vec<PlacerNeed> = vec![];
            let mut rev_needs: Vec<PlacerNeed> = vec![];
            let mut fwd_changed_idx: Vec<usize> = vec![];
            let mut back_changed_idx: Vec<usize> = vec![];

            for (idx, h) in old_fwd_hops.iter().enumerate() {
                if before_hops.contains(&(h.from, h.to, h.hop_path.clone())) || !hop_on_multi_track(net, h) {
                    continue;
                }
                fwd_changed_idx.push(idx);
                let (actual_len, actual_time) = old_fwd_metrics[idx];
                let drive_s: f64 = h.hop_path.iter().map(|&p| net.entry_time(p)).sum();
                let start_rev = match (h.arrived, h.hop_path.first()) {
                    (Arrived::On(p), Some(&first)) if net.turns_back(p, first) => REVERSAL_SEARCH_S,
                    _ => 0.0,
                };
                let max_t = drive_s + start_rev + net.path_reversals(&h.hop_path).len() as f64 * REVERSAL_SEARCH_S + PLAT_TIE_S + 5.0;
                let Some(relaxed) = find_hop_detour(net, h.from, h.to, h.arrived, h.want, tram, h.ends, h.must_stop, max_t) else {
                    continue;
                };
                let vhs = extract_virtual_hops(&relaxed);
                if vhs.is_empty() {
                    continue;
                }
                let (short_len, short_time) = relaxed_hop_metrics(net, &relaxed, turnaround_s);
                if is_detour(actual_len, actual_time, short_len, short_time) {
                    for vh in vhs {
                        fwd_needs.push(PlacerNeed {
                            from_stop: h.from,
                            to_stop: h.to,
                            hop_path: relaxed.clone(),
                            vh,
                            two_way: false,
                        });
                    }
                }
            }

            for (idx, h) in old_back_hops.iter().enumerate() {
                if before_hops.contains(&(h.from, h.to, h.hop_path.clone())) || !hop_on_multi_track(net, h) {
                    continue;
                }
                back_changed_idx.push(idx);
                let (actual_len, actual_time) = old_back_metrics[idx];
                let drive_s: f64 = h.hop_path.iter().map(|&p| net.entry_time(p)).sum();
                let start_rev = match (h.arrived, h.hop_path.first()) {
                    (Arrived::On(p), Some(&first)) if net.turns_back(p, first) => REVERSAL_SEARCH_S,
                    _ => 0.0,
                };
                let max_t = drive_s + start_rev + net.path_reversals(&h.hop_path).len() as f64 * REVERSAL_SEARCH_S + PLAT_TIE_S + 5.0;
                let Some(relaxed) = find_hop_detour(net, h.from, h.to, h.arrived, h.want, tram, h.ends, h.must_stop, max_t) else {
                    continue;
                };
                let vhs = extract_virtual_hops(&relaxed);
                if vhs.is_empty() {
                    continue;
                }
                let (short_len, short_time) = relaxed_hop_metrics(net, &relaxed, turnaround_s);
                if is_detour(actual_len, actual_time, short_len, short_time) {
                    for vh in vhs {
                        rev_needs.push(PlacerNeed {
                            from_stop: h.from,
                            to_stop: h.to,
                            hop_path: relaxed.clone(),
                            vh,
                            two_way: false,
                        });
                    }
                }
            }

            if fwd_needs.is_empty() && rev_needs.is_empty() {
                return;
            }
            let merged = merge_placer_needs(fwd_needs, rev_needs);
            if merged.is_empty() {
                return;
            }
            let mut cands: Vec<Vec<BackCand>> = merged.iter().map(|n| back_walk_candidates(net, n, rules.line)).collect();
            let mut via_xys: Vec<Option<(f64, f64)>> = Vec::with_capacity(d.vias.len());
            for &v in &d.vias {
                clamp_cands_for_via(net, v, &mut cands);
                via_xys.push(net.edge_ok(v.piece).then(|| net.via_xy(&v)));
            }
            (merged, cands, via_xys, old_fwd_metrics, old_back_metrics, fwd_changed_idx, back_changed_idx)
        };

        // Sketch the planned crossovers; if no physical room fits, silently keep the longer route with no offer.
        let Ok(mut sc) = self.sketch_planned_needs(&merged, &cands) else {
            return;
        };

        let edit = PendingLineEdit::Detour { id, data: d.clone(), via_xys };
        let verified = build_pending_line(&self.w.net, &edit).and_then(|(lid, mut ld, extra)| {
            self.w.net.fit_kind(lid, &mut ld);
            let mut ops = vec![Op::Line { id: lid, data: Some(ld) }];
            if let Some(op) = extra {
                ops.push(op);
            }
            let op = if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) };
            self.w.sketch(op, true).ok()
        });
        let Some(line_inv) = verified else {
            self.unsketch_crossovers(sc);
            return;
        };
        let rr_inv = if self.turnbacks_enabled() {
            let rr_ops = self.reroute_share_real_loop(id, &[]);
            if !rr_ops.is_empty() {
                self.w.sketch(Op::Batch(rr_ops), false).ok()
            } else {
                None
            }
        } else {
            None
        };

        // Measure the real sketched route with the planned crossovers laid, confirming the trigger and exact savings.
        let verified_saved: Option<(f64, f64)> = (|| {
            let net = &self.w.net;
            let nd = net.line_data(id)?;
            let nrules = nd.rules(id);
            let new_fwd_hops = split_run_hops(net, &nd.stops, &nd.path, nrules, Arrived::None);
            let new_back_hops = if closed_one_way {
                vec![]
            } else {
                let (back_stops, back_path) = net.back_run_with(&nd.stops, &nd.path, nrules, &nd.picks)?;
                let arr0 = back_first_arrived(net, &nd.stops, &nd.path, &back_path);
                split_run_hops(net, &back_stops, &back_path, nrules.for_run(1), arr0)
            };
            let new_fwd_metrics: Vec<(f64, f64)> = new_fwd_hops.iter().map(|h| hop_metrics(net, &h.hop_path, turnaround_s)).collect();
            let new_back_metrics: Vec<(f64, f64)> = new_back_hops.iter().map(|h| hop_metrics(net, &h.hop_path, turnaround_s)).collect();

            let fwd_hit = fwd_changed_idx.iter().any(|&i| {
                old_fwd_metrics.get(i).zip(new_fwd_metrics.get(i)).is_some_and(|(&(ol, ot), &(nl, nt))| is_detour(ol, ot, nl, nt))
            });
            let back_hit = back_changed_idx.iter().any(|&i| {
                old_back_metrics.get(i).zip(new_back_metrics.get(i)).is_some_and(|(&(ol, ot), &(nl, nt))| is_detour(ol, ot, nl, nt))
            });
            if !fwd_hit && !back_hit {
                return None;
            }
            let old_fwd_t: f64 = old_fwd_metrics.iter().map(|m| m.1).sum();
            let new_fwd_t: f64 = new_fwd_metrics.iter().map(|m| m.1).sum();
            let old_back_t: f64 = old_back_metrics.iter().map(|m| m.1).sum();
            let new_back_t: f64 = new_back_metrics.iter().map(|m| m.1).sum();
            let total_saved = (old_fwd_t + old_back_t) - (new_fwd_t + new_back_t);
            let saved_s = (old_fwd_t - new_fwd_t).max(0.0).max((old_back_t - new_back_t).max(0.0));
            if total_saved <= 1.0 || saved_s <= 0.0 {
                return None;
            }
            let price: f64 = sc.singles.iter().map(|&s| net.edge_cost[s as usize]).sum();
            Some((saved_s, price))
        })();

        if let Some(inv) = rr_inv {
            self.w.unsketch(inv);
        }
        self.w.unsketch(line_inv);
        let previews = std::mem::take(&mut sc.previews);
        let specs = std::mem::take(&mut sc.specs);
        self.unsketch_crossovers(sc);

        if let Some((saved_s, price)) = verified_saved {
            self.crossover_offer = Some(CrossoverOffer {
                line: id,
                price,
                previews,
                specs,
                turnbacks: vec![],
                edit,
                pre_ops: vec![],
                saved_s: Some(saved_s),
            });
        }
    }
}

#[cfg(test)]
#[path = "detour_tests.rs"]
mod detour_tests;
