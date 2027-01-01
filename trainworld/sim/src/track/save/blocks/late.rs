//! Trailing blocks `LTW2` through `LWT1`, each writer paired with its reader, plus `fold_ltw`.

use super::super::super::params::*;
use super::super::{ease_valid, live_rail, plat_slot, push_valid, saved_stops, LIT_LEVEL, ONES_LEVEL, R, W};
use super::{picked, DecodeCtx, EncodeCtx};
use crate::track::bus::BusSize;
use crate::track::lateral::{LineOff, Shape};
use crate::track::net::{stops_closed, EndShift, LoopKind, LostRows, Pin, Push, RunStop, Runs, EXACT_ONLY};
use crate::track::tracks::{BlueprintNode, TrackEase, MAX_BLUEPRINT_NODES};

// --- LTW2 (read-only) ---

pub(crate) fn read_ltw2(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    c.make_ltw_rows();
    for _ in 0..r.u()? {
        let (i, n) = (r.ux()?, r.u()?);
        if c.live_rail(i) && (1..=u8::MAX as u64).contains(&n) && c.ltw_counts[i] == 0 {
            c.ltw_counts[i] = n as u8;
            if c.net.daily_of(i).is_some() {
                c.net.set_daily(i, None);
            }
        } else {
            c.unknown += 1;
        }
    }
    for _ in 0..r.u()? {
        let (i, p, k) = (r.ux()?, r.ux()?, r.u()?);
        let ok = i != p
            && c.live_rail(i)
            && c.live_rail(p)
            && c.ltw_counts[i] == 0
            && c.ltw_counts[p] > 0
            && (1..c.ltw_counts[p] as u64).contains(&k)
            && c.ltw_parent[i].is_none()
            && !c.ltw_parent.iter().any(|s| *s == Some((p as u32, k as u8)));
        if ok {
            c.ltw_parent[i] = Some((p as u32, k as u8));
            let vias = c.net.load_table.vias.remove(&(i as u32));
            if c.net.line_exact[i] || vias.is_some() {
                c.net.line_exact[i] = false;
                c.unknown += 1;
            }
            if c.net.daily_of(i).is_some() {
                c.net.set_daily(i, None);
            }
        } else {
            c.unknown += 1;
        }
    }
    Ok(())
}

// --- LSS1 ---

pub(crate) fn write_lss1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let faced_or_spread = |&n: &u32| c.net.spread_node(n) == n && (c.net.station_faced(n) || !c.net.stored_spread(n).is_empty());
    if !(c.net.spreads_known && c.nodes.iter().any(faced_or_spread)) {
        return;
    }
    let spread = |n: u32| -> Vec<(u64, u8, Push)> {
        let push = |&p: &Push| {
            let slot = || c.net.edge_recs[p.piece as usize].slot_of(p.key);
            push_valid(p.s, p.d.own_line_m(), p.l, p.v).then_some(())?;
            Some((c.edge(p.piece)?, slot()?, p))
        };
        c.net.stored_spread(n).iter().filter_map(push).collect()
    };
    w.tag(tag);
    w.count(picked(c.nodes, |n| (c.net.spread_node(n) == n).then(|| spread(n)).filter(|v| !v.is_empty())), |w, (i, ps)| {
        w.u(i);
        w.count(ps, |w, (e, slot, p)| {
            w.all([e, slot as u64]);
            for x in [p.s[0], p.s[1], p.d.own_line_m(), p.l[0], p.l[1], p.v[0], p.v[1]] {
                w.f64(x);
            }
        });
    });
}

pub(crate) fn read_lss1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    c.net.spreads_known = true;
    for _ in 0..r.ux()? {
        let node = u32::try_from(r.u()?).ok();
        let count = r.ux()?;
        let mut pushes = Vec::with_capacity(count.min(64));
        for _ in 0..count {
            let piece = u32::try_from(r.u()?).ok();
            let slot = usize::try_from(r.u()?).ok();
            let [s0, s1, d, l0, l1, v0, v1] = r.array(R::f64)?;
            if !push_valid([s0, s1], d, [l0, l1], [v0, v1]) {
                return Err("LSS1: bad push".into());
            }
            let key = piece
                .filter(|&e| c.net.edge_ok(e))
                .and_then(|e| slot.and_then(|sl| c.net.edge_recs[e as usize].recs().get(sl).map(|t| (e, t.key))));
            if let Some((e, k)) = key {
                pushes.push(Push { piece: e, key: k, s: [s0, s1], d: LineOff::left(d), l: [l0, l1], v: [v0, v1] });
            }
        }
        if let Some(n) = node.filter(|&n| c.net.node_ok(n) && c.net.station(n).is_some()) {
            c.net.set_station_spread(n, pushes);
        }
    }
    Ok(())
}

// --- LPF2 ---

pub(crate) fn write_lpf2(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let plats = |l: u32| -> Vec<[u64; 3]> {
        if !live_rail(c.net, l) {
            return vec![];
        }
        let ss = saved_stops(c.net, l);
        let back = ss.back.as_ref().filter(|_| c.net.line_exact[l as usize]);
        let on_line = |s: u32| c.net.line_stops(l).contains(&s) || ss.picks.iter().any(|x| x.1 == s) || back.is_some_and(|b| b.contains(&s));
        let plat = |&(s, side, place): &(u32, u8, u8)| {
            let node = c.node(s).filter(|_| on_line(s) && c.net.is_station(s))?;
            Some([node, side as u64, plat_slot(c.net, s, place)? as u64])
        };
        ss.plats.iter().filter_map(plat).collect()
    };
    w.lists(tag, c.lines, plats, |w, plat| w.all(plat));
}

pub(crate) fn read_lpf2(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let ltw1_twin = c.live_rail(i) && c.ltw1_twins.contains(&i);
        let rail = c.whole_rail(i);
        for _ in 0..r.u()? {
            let (node, side, slot) = (r.u()?, r.u()?, r.u()?);
            if ltw1_twin {
                // T-5005: LTW1 saves wrote LPF2 picks for hidden twin rows; drop without counting unread.
                continue;
            }
            // T-4910: a rail line's stop, stand-in (`load_table` picks), or exact return stop (its list there),
            // on side 0 or 1, its place on a track there, the first for that station and side.
            let s = rail
                .then(|| u32::try_from(node).ok().filter(|&n| (n as usize) < c.n_nodes && c.net.is_station(n)))
                .flatten()
                .filter(|&n| {
                    c.net.line_stops(i as u32).contains(&n)
                        || c.net.load_table.lines.get(i).is_some_and(|row| row.picks.iter().any(|x| x.1 == n))
                        || (c.net.line_exact[i] && saved_stops(c.net, i as u32).back.as_ref().is_some_and(|b| b.contains(&n)))
                });
            c.add_plat(i, s, side, slot);
        }
    }
    Ok(())
}

// --- LXS2 (read-only) ---

pub(crate) fn read_lxs2(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let rail = c.whole_rail(i);
        let mut runs: Runs = [vec![], vec![]];
        for run in &mut runs {
            for _ in 0..r.u()? {
                let (node, side, slot) = (r.u()?, r.u()?, r.u()?);
                let n = if rail { c.saved_node(node) } else { None };
                match (n.filter(|_| side <= EXACT_ONLY as u64), c.saved_place(n, slot)) {
                    (Some(n), Some(pl)) => run.push(RunStop::pinned(n, side as u8, pl)),
                    _ => c.unknown += 1,
                }
            }
        }
        if rail && (!runs[0].is_empty() || !runs[1].is_empty()) {
            c.net.line_exact[i] = true;
            c.net.set_line_runs(i as u32, runs);
        }
    }
    Ok(())
}

// --- LTE1 (read-only) / LTE2 ---

pub(crate) fn write_lte2(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let eases = |e: u32| -> Vec<(u8, TrackEase)> {
        let recs = &c.net.edge_recs[e as usize];
        recs.eases().iter().filter(|te| ease_valid(te)).filter_map(|&te| Some((recs.slot_of(te.key)?, te))).collect()
    };
    w.lists(tag, c.edges, eases, |w, (slot, te)| {
        w.u(slot as u64);
        let d = te.d_units();
        for x in [d[0] as i64, d[1] as i64, te.pos[0], te.pos[1]] {
            w.i(x);
        }
        w.all(te.len.map(|x| x as u64));
        w.i(te.win[0] as i64);
        w.i(te.win[1] as i64);
        w.u(te.shape.code() as u64);
    });
}

pub(crate) fn read_lte<const WINDOWED: bool>(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    let bad = || format!("LTE{}: bad ease", 1 + WINDOWED as u8);
    for _ in 0..r.ux()? {
        let piece = u32::try_from(r.u()?).ok();
        let count = r.ux()?;
        // Guard corrupt counts independently of the merge limit. A merged track can still gain end ramps.
        if count > 65_536 {
            return Err(bad());
        }
        let live = piece.filter(|&e| c.net.edge_ok(e));
        let n = live.map_or(1, |e| c.net.edge_recs[e as usize].n() as usize);
        let (shape, _) = crate::track::lateral::old_ramp(n, [LineOff::ZERO; 2], 0.0);
        let mut eases: Vec<TrackEase> = Vec::with_capacity(count.min(16));
        for _ in 0..count {
            let slot = usize::try_from(r.u()?).ok();
            let d = [i32::try_from(r.i()?).map_err(|_| bad())?, i32::try_from(r.i()?).map_err(|_| bad())?];
            let pos = [r.i()?, r.i()?];
            let len = [i64::try_from(r.u()?).map_err(|_| bad())?, i64::try_from(r.u()?).map_err(|_| bad())?];
            let mut te = TrackEase::stored(0, d, pos, len, shape);
            if WINDOWED {
                te.win[0] = i32::try_from(r.i()?).map_err(|_| bad())?;
                te.win[1] = i32::try_from(r.i()?).map_err(|_| bad())?;
                te.shape = Shape::of_code(r.u()?).ok_or_else(bad)?;
            }
            if !ease_valid(&te) {
                return Err(bad());
            }
            if let Some(key) = live.and_then(|e| slot.and_then(|sl| c.net.edge_recs[e as usize].recs().get(sl).map(|t| t.key))) {
                if WINDOWED || !eases.iter().any(|x| x.key == key) {
                    eases.push(te.with_key(key));
                }
            }
        }
        if let (Some(e), false) = (live, eases.is_empty()) {
            c.net.edge_recs[e as usize].set_eases(eases);
        }
    }
    Ok(())
}

// --- LRS1 ---

/// T-5416: per-run stored `RunStop` lists for every rail line: count, then per line its dense index
/// and two runs, each a count followed by `(nid, flags[0..2=side, 2=pinned, 3=has_serves, 4=one, 5=list, 6=seconds], slot_or_255, [serves_nid], [count, (nid, slot)...], [seconds])`,
/// the list the stop's platforms (`RunStop::lit`) in slot order.
pub(crate) fn write_lrs1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let node = |n: u32| c.node_id.get(n as usize).copied().unwrap_or(u32::MAX);
    let runs = |l: u32| Some(c.net.line_runs(l)).filter(|runs| live_rail(c.net, l) && runs.iter().any(|run| !run.is_empty()));
    w.list(tag, picked(c.lines, runs), |w, (i, runs)| {
        w.u(i);
        for run in runs {
            w.count(run.iter().enumerate(), |w, (i, rs)| {
                let seconds = rs.stop_s.filter(|_| i > 0);
                let mut list: Vec<u8> = (0..16).filter(|&p| rs.lights(p)).filter_map(|p| plat_slot(c.net, rs.node, p)).collect();
                list.sort_unstable();
                let has_serves = rs.serves != rs.node;
                let flags = rs.side.min(EXACT_ONLY)
                    | (rs.is_pinned() as u8) << 2
                    | (has_serves as u8) << 3
                    | (rs.one as u8) << 4
                    | (!list.is_empty() as u8) << 5
                    | (seconds.is_some() as u8) << 6;
                let nid = node(rs.node);
                let place = rs.place.filter(|_| nid != u32::MAX && c.net.is_station(rs.node));
                w.all([nid, flags as u32, place.and_then(|p| plat_slot(c.net, rs.node, p)).unwrap_or(255) as u32]);
                w.all(has_serves.then(|| node(rs.serves)));
                if !list.is_empty() {
                    w.count(list, |w, slot| w.all([nid, slot as u32]));
                }
                w.all(seconds);
            });
        }
    });
}

pub(crate) fn read_lrs1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let rail = c.whole_rail(i);
        let times = rail && c.net.stop_times_allowed(i as u32);
        let mut runs: Runs = [vec![], vec![]];
        for run in &mut runs {
            for _ in 0..r.u()? {
                let (node, flags, mut slot) = (r.u()?, r.u()?, r.u()?);
                let serves_raw = if flags & 8 != 0 { Some(r.u()?) } else { None };
                let mut side = (flags & 3) as u8;
                if flags >> 7 != 0 { return Err("LRS1 flags".into()); }
                let bad_flags = side > EXACT_ONLY;
                let pin = if flags & 4 != 0 { Pin::Pinned } else { Pin::Auto };
                let n = if rail && !bad_flags { c.saved_node(node) } else { None };
                let mut lit = 0;
                if flags & 32 != 0 {
                    for _ in 0..r.u()? {
                        let (at, slot) = (r.u()?, r.u()?);
                        match c.saved_place(n, slot).flatten().filter(|_| at == node) {
                            Some(p) => lit |= 1 << p,
                            None => c.unknown += 1,
                        }
                    }
                    if c.level < LIT_LEVEL {
                        // An end open to any platform, which held it to neither its side nor its platform.
                        (side, slot, lit) = (EXACT_ONLY, 255, u16::MAX);
                    }
                }
                let stop_s = if flags & 64 != 0 {
                    let seconds = r.u()?.min(u64::from(crate::track::daily::MAX_STOP_S)) as u32;
                    if seconds == 0 || run.is_empty() || !times {
                        return Err("LRS1 stop time".into());
                    }
                    Some(seconds)
                } else { None };
                let serves = match serves_raw {
                    Some(s) if n.is_some() => c.saved_node(s),
                    _ => n,
                };
                match (n, serves, c.saved_place(n, slot)) {
                    (Some(node), Some(serves), Some(place)) => {
                        let mut stop = RunStop { stop_s, node, side, place, pin, lit: 0, one: flags & 16 != 0, serves };
                        if lit != 0 {
                            stop.light(lit);
                        }
                        run.push(stop);
                    }
                    _ => c.unknown += 1,
                }
            }
        }
        if rail && (!runs[0].is_empty() || !runs[1].is_empty()) {
            if c.level < ONES_LEVEL {
                crate::track::runs::ones_from_old_pins(c.net, &mut runs, c.net.line_exact[i]);
            }
            c.runs.push((i as u32, runs));
        }
    }
    Ok(())
}

// --- LBZ1 ---

pub(crate) fn write_lbz1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.numbers(tag, c.lines, |l| c.net.line_bus[l as usize].as_ref().filter(|r| r.size != BusSize::Standard).map(|r| r.size.code() as u64));
}

pub(crate) fn read_lbz1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, s) = (r.ux()?, BusSize::from_code(r.u()?));
        if let (Some(route), Some(s)) = (c.net.line_bus.get_mut(i).and_then(|b| b.as_mut()), s) {
            route.size = s;
        }
    }
    Ok(())
}

// --- LBL1 / LKU1 ---

fn write_loop_kind(w: &mut W, c: &EncodeCtx, tag: &[u8; 4], want: LoopKind) {
    w.marked(tag, c.lines, |l| live_rail(c.net, l) && stops_closed(c.net.line_stops(l)) && c.net.line_kind[l as usize] == want);
}

fn read_loop_kind(r: &mut R, c: &mut DecodeCtx, kind: LoopKind) -> Result<(), String> {
    r.each_index(|i| {
        if i < c.n_lines {
            c.net.line_kind[i] = kind;
        }
    })
}

pub(crate) fn write_lbl1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    write_loop_kind(w, c, tag, LoopKind::Balloon);
}

/// Every closed rail loop is a circle, before the ones `LBL1` and `LKU1` list.
pub(crate) fn default_circles(c: &mut DecodeCtx) {
    for i in 0..c.n_lines {
        if c.live_rail(i) && stops_closed(c.net.line_stops(i as u32)) {
            c.net.line_kind[i] = LoopKind::Circle;
        }
    }
}

pub(crate) fn read_lbl1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    read_loop_kind(r, c, LoopKind::Balloon)?;
    c.net.balloons_old = false;
    Ok(())
}

pub(crate) fn write_lku1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    write_loop_kind(w, c, tag, LoopKind::None);
}

pub(crate) fn read_lku1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    read_loop_kind(r, c, LoopKind::None)
}

// --- LXD1 ---

pub(crate) fn write_lxd1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.list(tag, picked(c.lines, |l| Some(c.net.line_xo_drops(l)).filter(|v| live_rail(c.net, l) && !v.is_empty())), |w, (i, pts)| {
        w.u(i);
        w.points(pts.iter().copied());
    });
}

pub(crate) fn read_lxd1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, pts) = (r.ux()?, r.points()?);
        if c.whole_rail(i) {
            c.net.line_xo_drops[i] = pts;
        } else {
            c.unknown += 1;
        }
    }
    Ok(())
}

// --- LXT1 ---

/// Per rail line with planned crossovers of taken offers, its index and their end ids.
pub(crate) fn write_lxt1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let taken = |l: u32| Some(c.net.taken_planned(c.net.line_xo_taken(l))).filter(|v| live_rail(c.net, l) && !v.is_empty());
    w.list(tag, picked(c.lines, taken), |w, (i, taken)| {
        w.u(i);
        w.count(taken, |w, (_, end0)| w.u(end0 as u64));
    });
}

pub(crate) fn read_lxt1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let ends = (0..r.u()?).map(|_| r.u32()).collect::<Result<_, _>>()?;
        if c.whole_rail(i) {
            c.net.line_xo_taken[i] = ends;
        } else {
            c.unknown += 1;
        }
    }
    Ok(())
}

// --- LLT1 (read-only) ---

/// `LRS1`'s runs, once each loop's kind is known: a save holds a loop's stop at both ends of a lap.
pub(crate) fn place_runs(c: &mut DecodeCtx) {
    for (l, mut runs) in std::mem::take(&mut c.runs) {
        crate::track::runs::share_ends(&mut runs, c.net.line_kind[l as usize]);
        c.net.set_line_runs(l, runs);
    }
}

pub(crate) fn read_llt1(r: &mut R, _c: &mut DecodeCtx) -> Result<(), String> {
    r.u()?;
    for _ in 0..r.u()? {
        r.u()?;
        for _ in 0..r.u()? {
            r.u()?;
        }
    }
    Ok(())
}

// --- LLG1 ---

pub(crate) fn write_llg1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let firsts = c.net.stations.iter().flatten().map(|s| s.nodes[0]).filter(|&n| c.net.is_legacy_station(n));
    w.list(tag, firsts, |w, n| w.u(c.node_id[n as usize] as u64));
}

pub(crate) fn read_llg1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        if let Some(station) = c.net.station_mut(r.u32()?) {
            station.legacy = true;
        } else {
            c.unknown += 1;
        }
    }
    Ok(())
}

// --- LPN1 ---

pub(crate) fn write_lpn1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    if c.net.dedges.bp_hosts.is_empty() {
        return;
    }
    w.tag(tag);
    w.count(picked(c.edges, |e| Some(&c.net.edge_recs[e as usize]).filter(|t| !t.blueprint_nodes().is_empty())), |w, (i, tracks)| {
        w.u(i);
        w.count(tracks.blueprint_nodes(), |w, b| {
            w.i(b.s);
            w.u(c.node_id[b.node as usize] as u64);
            w.count(&b.ends, |w, &(key, [a, z])| w.all([tracks.slot_of(key).unwrap() as u32, a, z]));
        });
    });
}

pub(crate) fn read_lpn1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    let bad = || "LPN1: bad blueprint node".to_string();
    for _ in 0..r.ux()? {
        let e = r.u32()?;
        let mut data = c.net.edge_data(e).filter(|d| d.built && d.tracks.blueprint_nodes().is_empty()).ok_or_else(bad)?;
        let count = r.ux()?;
        if !(1..=MAX_BLUEPRINT_NODES).contains(&count) { return Err(bad()); }
        let mut nodes = Vec::new();
        for _ in 0..count {
            let (s, node) = (r.i()?, r.u32()?);
            if s <= 0 || !c.net.node_ok(node) || c.net.dedges.bp_hosts.contains_key(&node)
                || nodes.iter().any(|b: &BlueprintNode| b.node == node || b.s == s) {
                return Err(bad());
            }
            let mut ends = vec![];
            for _ in 0..r.ux()? {
                let key = data.tracks.recs().get(r.ux()?).ok_or_else(bad)?.key;
                let ids = [r.u32()?, r.u32()?];
                if ends.iter().any(|&(k, _)| k == key) || ids.contains(&0) || ids[0] == ids[1] {
                    return Err(bad());
                }
                ends.push((key, ids));
            }
            nodes.push(BlueprintNode { s, node, ends });
        }
        data.tracks.set_blueprint_nodes(nodes);
        c.net.set_edge(e, Some(data)).map_err(|_| bad())?;
    }
    Ok(())
}

/// What `LMP1` names is checked here: which nodes are branches' joints is not known until `LPN1` is read.
pub(crate) fn prune_moves(c: &mut DecodeCtx) {
    let mut plan = std::mem::take(&mut c.net.move_plan);
    let named = plan.anchors.len();
    plan.prune(c.net);
    c.unknown += named - plan.anchors.len();
    c.net.move_plan = plan;
}

// --- LEK1 ---

pub(crate) fn write_lek1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let stands = c.lines.iter().enumerate().flat_map(|(i, &l)| {
        let slots = c.net.end_k_of(l as usize).into_iter().enumerate();
        slots.filter_map(move |(slot, k)| k.map(|[k0, k1]| [i as u32, slot as u32, k0, k1]))
    });
    w.tag(tag);
    w.count(stands, |w, stand| w.all(stand));
}

pub(crate) fn read_lek1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, lev, k0, k1) = (r.ux()?, r.ux()?, r.u()?, r.u()?);
        if i < c.n_lines && lev < SLOTS && k0.saturating_add(k1) < u32::MAX as u64 {
            if c.net.line_end_k.len() <= i {
                c.net.line_end_k.resize(i + 1, [None; SLOTS]);
            }
            c.net.line_end_k[i][lev] = Some([k0 as u32, k1 as u32]);
        } else {
            c.unknown += 1;
        }
    }
    Ok(())
}

// --- LES1 ---

pub(crate) fn write_les1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.list(tag, picked(c.edges, |e| Some(c.net.edge_shift[e as usize]).filter(|s| *s != <[EndShift; 2]>::default())), |w, (i, shift)| {
        w.u(i);
        for s in shift {
            w.i(s.to_saved());
        }
    });
}

pub(crate) fn read_les1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    let bad = || "LES1: bad line end".to_string();
    for _ in 0..r.ux()? {
        let e = r.u32()?;
        let mut data = c.net.edge_data(e).ok_or_else(bad)?;
        for end in &mut data.shift {
            *end = EndShift::from_saved(r.i()?).ok_or_else(bad)?;
        }
        c.net.set_edge(e, Some(data)).map_err(|_| bad())?;
    }
    Ok(())
}

// --- LOT1 ---

/// The ordinary tracks of high-speed pieces: a piece, a bit per slot.
pub(crate) fn write_lot1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.numbers(tag, c.edges, |e| Some(c.net.edge_recs[e as usize].ordinary_slots() as u64).filter(|&m| m != 0));
}

pub(crate) fn read_lot1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    let bad = || "LOT1: bad piece".to_string();
    for _ in 0..r.ux()? {
        let (e, slots) = (r.u32()?, r.u32()?);
        let mut data = c.net.edge_data(e).filter(|d| d.kind.is_hsr() && slots >> d.tracks.n() == 0).ok_or_else(bad)?;
        for (s, t) in data.tracks.recs_mut().iter_mut().enumerate() {
            t.ordinary = slots >> s & 1 != 0;
        }
        c.net.set_edge(e, Some(data)).map_err(|_| bad())?;
    }
    Ok(())
}

// --- LWT1 ---

/// Per line full track cut, its index and its `LostRows`: percent, weekdays, weekend trains, weekend headways. Builds of
/// 2026-12-25 wrote a flag for the percent, 0 or 1; no weekend percent is 1, so a 1 is read as none.
pub(crate) fn write_lwt1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.list(tag, picked(c.lines, |l| c.net.line_lost.get(&l).copied()), |w, (i, lost)| {
        w.all([i, lost.share as u64]);
        for row in [lost.week, lost.rest, lost.head] {
            w.all(row);
        }
    });
}

pub(crate) fn read_lwt1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.ux()? {
        let i = r.ux()?;
        let share = r.u16_capped()?;
        let [week, rest, head] = r.array(|r| r.array(R::u32))?;
        if i < c.n_lines {
            c.net.put_lost(i as u32, LostRows { week, rest, head, share: if share == 1 { 0 } else { share } });
        }
    }
    Ok(())
}

/// T-5476: fold LTW1/LTW2 twin saves back into plain whole lines and drop twin slots.
pub(crate) fn fold_ltw(c: &mut DecodeCtx) {
    if c.ltw_counts.is_empty() && c.ltw_parent.is_empty() {
        return;
    }
    let mut rescaled = false;
    for (i, &n) in c.ltw_counts.iter().enumerate() {
        if n < 2 || !c.net.line_ok(i as u32) {
            continue;
        }
        let f = n as u32;
        let count = |x: u32| x.saturating_mul(f);
        let head = |h: u32| ((h as u64) / f as u64) as u32;
        let rate = |r: f32| r * (n as f32);
        c.net.line_trains[i] = c.net.line_trains[i].map(|v| v.map(count));
        if let Some(cnt) = &mut c.net.line_weekend[i].counts {
            *cnt = cnt.map(count);
        }
        c.net.line_weekend[i].headways = c.net.line_weekend[i].headways.map(head);
        c.net.line_tph[i] = c.net.line_tph[i].map(rate);
        if let Some(t) = c.net.line_tph_rest.get_mut(i) {
            *t = t.map(rate);
        }
        c.net.line_auto[i] = c.net.line_auto[i].map(|a| a.map(head));
        let x = &mut c.net.line_x[i];
        x.trains = x.trains.map(count);
        x.weekend_counts = x.weekend_counts.map(count);
        x.weekend_headways = x.weekend_headways.map(head);
        x.tph = x.tph.map(rate);
        x.auto = x.auto.map(head);
        rescaled = true;
    }
    if rescaled {
        c.net.rates_from_save = false;
        c.net.settle_kept.clear();
        c.net.settle_kept_rest.clear();
    }
    let dropped: Vec<u32> = c.ltw_parent.iter().enumerate().filter_map(|(s, p)| p.map(|_| s as u32)).collect();
    if !dropped.is_empty() {
        c.manual.retain(|l| !dropped.contains(l));
        c.net.settle_kept.retain(|k| !dropped.contains(&k.0));
        c.net.settle_kept_rest.retain(|k| !dropped.contains(&k.0));
        for &s in dropped.iter().rev() {
            let si = s as usize;
            if si < c.net.line_moves.len() {
                c.net.set_stored_moves(si, vec![]);
            }
            if let Some(o) = c.net.line_offset.get_mut(si) {
                *o = [None; SLOTS];
            }
            if let Some(o) = c.net.line_offset_rest.get_mut(si) {
                *o = [None; SLOTS];
            }
            let _ = c.net.set_line(s, None);
        }
    }
}
