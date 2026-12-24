//! Trailing blocks `LTW2` through `LLG1`, each writer paired with its reader, plus `fold_ltw`.

use super::super::super::params::*;
use super::super::{ease_valid, plat_place, plat_slot, push_valid, saved_stops, ONES_LEVEL, R, W};
use super::{DecodeCtx, EncodeCtx};
use crate::track::net::EndShift;

// --- LTW2 (read-only) ---

pub(crate) fn read_ltw2(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    if c.ltw_parent.len() < c.n_lines {
        c.ltw_parent.resize(c.n_lines, None);
    }
    if c.ltw_counts.len() < c.n_lines {
        c.ltw_counts.resize(c.n_lines, 0);
    }
    for _ in 0..r.u()? {
        let (i, n) = (r.ux()?, r.u()?);
        let ok = i < c.n_lines
            && c.net.line_ok(i as u32)
            && c.net.line_bus[i].is_none()
            && c.net.line_ferry[i].is_none()
            && (1..=u8::MAX as u64).contains(&n)
            && c.ltw_counts[i] == 0;
        if ok {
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
        let ok = i < c.n_lines
            && p < c.n_lines
            && i != p
            && c.net.line_ok(i as u32)
            && c.net.line_ok(p as u32)
            && c.net.line_bus[i].is_none()
            && c.net.line_ferry[i].is_none()
            && c.net.line_bus[p].is_none()
            && c.net.line_ferry[p].is_none()
            && c.ltw_counts[i] == 0
            && c.ltw_counts[p] > 0
            && (1..c.ltw_counts[p] as u64).contains(&k)
            && c.ltw_parent[i].is_none()
            && !c.ltw_parent.iter().any(|s| *s == Some((p as u32, k as u8)));
        if ok {
            c.ltw_parent[i] = Some((p as u32, k as u8));
            if c.net.line_exact[i] || !c.net.line_vias[i].is_empty() {
                c.net.line_exact[i] = false;
                c.net.line_vias[i].clear();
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
    let has_faced_or_spread = c.net.spreads_known
        && c.nodes
            .iter()
            .any(|&n| c.net.spread_node(n) == n && (c.net.station_faced(n) || !c.net.stored_spread(n).is_empty()));
    if !has_faced_or_spread {
        return;
    }
    let spreads: Vec<(u32, Vec<(u32, u8, crate::track::net::Push)>)> = c
        .nodes
        .iter()
        .filter_map(|&n| {
            if c.net.spread_node(n) != n {
                return None;
            }
            let ps: Vec<(u32, u8, crate::track::net::Push)> = c
                .net
                .stored_spread(n)
                .iter()
                .filter_map(|&p| {
                    if !push_valid(p.s, p.d.own_line_m(), p.l, p.v) {
                        return None;
                    }
                    let ei = c.edge_id.get(p.piece as usize).copied().filter(|&id| id != u32::MAX && c.net.edge_ok(p.piece))?;
                    let slot = c.net.edge_recs[p.piece as usize].slot_of(p.key)?;
                    Some((ei, slot, p))
                })
                .collect();
            (!ps.is_empty()).then(|| (c.node_id[n as usize], ps))
        })
        .collect();
    w.tag(tag);
    w.u(spreads.len() as u64);
    for (nid, ps) in spreads {
        w.u(nid as u64);
        w.u(ps.len() as u64);
        for (ei, slot, p) in ps {
            w.u(ei as u64);
            w.u(slot as u64);
            w.f64(p.s[0]);
            w.f64(p.s[1]);
            w.f64(p.d.own_line_m());
            w.f64(p.l[0]);
            w.f64(p.l[1]);
            w.f64(p.v[0]);
            w.f64(p.v[1]);
        }
    }
}

pub(crate) fn read_lss1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    c.net.spreads_known = true;
    for _ in 0..r.ux()? {
        let node = u32::try_from(r.u()?).ok();
        let count = r.ux()?;
        let mut pushes = Vec::with_capacity(count.min(64));
        for _ in 0..count {
            let piece = u32::try_from(r.u()?).ok();
            let slot = usize::try_from(r.u()?).ok();
            let (s0, s1, d, l0, l1, v0, v1) = (r.f64()?, r.f64()?, r.f64()?, r.f64()?, r.f64()?, r.f64()?, r.f64()?);
            if !push_valid([s0, s1], d, [l0, l1], [v0, v1]) {
                return Err("LSS1: bad push".into());
            }
            let key = piece
                .filter(|&e| c.net.edge_ok(e))
                .and_then(|e| slot.and_then(|sl| c.net.edge_recs[e as usize].recs().get(sl).map(|t| (e, t.key))));
            if let Some((e, k)) = key {
                pushes.push(crate::track::net::Push { piece: e, key: k, s: [s0, s1], d: crate::track::lateral::LineOff::left(d), l: [l0, l1], v: [v0, v1] });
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
    let plats: Vec<(usize, Vec<(u32, u8, u8)>)> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.line_bus[l as usize].is_none() && c.net.line_ferry[l as usize].is_none())
        .filter_map(|(i, &l)| {
            let st = c.net.line_stops(l);
            let ss = saved_stops(c.net, l);
            let v: Vec<(u32, u8, u8)> = ss
                .plats
                .iter()
                .filter_map(|&(s, side, place)| {
                    let on_line = st.contains(&s)
                        || ss.picks.iter().any(|x| x.1 == s)
                        || c.net.line_exact[l as usize].then(|| c.net.line_back[l as usize].as_ref()).flatten().is_some_and(|b| b.stops.contains(&s));
                    let nid = on_line.then(|| c.node_id.get(s as usize).copied().filter(|&v| v != u32::MAX && c.net.is_station(s))).flatten()?;
                    Some((nid, side, plat_slot(c.net, s, place)?))
                })
                .collect();
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if plats.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(plats.len() as u64);
    for (i, v) in plats {
        w.u(i as u64);
        w.u(v.len() as u64);
        for (nid, side, slot) in v {
            w.u(nid as u64);
            w.u(side as u64);
            w.u(slot as u64);
        }
    }
}

pub(crate) fn read_lpf2(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let live_rail = i < c.n_lines && c.net.line_ok(i as u32) && c.net.line_bus[i].is_none() && c.net.line_ferry[i].is_none();
        let ltw1_twin = live_rail && c.ltw1_twins.contains(&i);
        let rail = live_rail && c.ltw_parent.get(i).copied().flatten().is_none();
        for _ in 0..r.u()? {
            let (node, side, slot) = (r.u()?, r.u()?, r.u()?);
            if ltw1_twin {
                // T-5005: LTW1 saves wrote LPF2 picks for hidden twin rows; drop without counting unread.
                continue;
            }
            // T-4910: a rail line's stop, stand-in (`load_table` picks), or exact return stop (`line_back`),
            // on side 0 or 1, its place on a track there, the first for that station and side.
            let s = rail
                .then(|| u32::try_from(node).ok().filter(|&n| (n as usize) < c.n_nodes && c.net.is_station(n)))
                .flatten()
                .filter(|&n| {
                    c.net.line_stops(i as u32).contains(&n)
                        || c.net.load_table.lines.get(i).is_some_and(|row| row.picks.iter().any(|x| x.1 == n))
                        || (c.net.line_exact[i] && c.net.line_back[i].as_ref().is_some_and(|b| b.stops.contains(&n)))
                });
            match s.filter(|_| side < 2).and_then(|s| Some((s, plat_place(c.net, s, slot)?))) {
                Some((s, place)) if !c.net.load_table.lines[i].plats.iter().any(|x| (x.0, x.1) == (s, side as u8)) => {
                    c.net.load_table.lines[i].plats.push((s, side as u8, place));
                }
                _ => c.unknown += 1,
            }
        }
    }
    Ok(())
}

// --- LXS2 (read-only) ---

pub(crate) fn read_lxs2(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let rail = c.whole_rail(i);
        let mut runs: crate::track::net::Runs = [vec![], vec![]];
        for run in &mut runs {
            for _ in 0..r.u()? {
                let (node, side, slot) = (r.u()?, r.u()?, r.u()?);
                let n = if !rail {
                    None
                } else if node == u32::MAX as u64 {
                    Some(c.dead_node())
                } else {
                    u32::try_from(node).ok().filter(|&n| (n as usize) < c.n_nodes)
                };
                let place = if slot == 255 {
                    Some(None)
                } else {
                    n.filter(|&n| c.net.is_station(n)).and_then(|n| plat_place(c.net, n, slot)).map(Some)
                };
                match (n.filter(|_| side <= crate::track::net::EXACT_ONLY as u64), place) {
                    (Some(n), Some(pl)) => run.push(crate::track::net::RunStop::pinned(n, side as u8, pl)),
                    _ => c.unknown += 1,
                }
            }
        }
        if rail && (!runs[0].is_empty() || !runs[1].is_empty()) {
            c.net.line_exact[i] = true;
            c.net.line_runs[i] = runs;
        }
    }
    Ok(())
}

// --- LTE1 (read-only) / LTE2 ---

pub(crate) fn write_lte2(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let eases: Vec<(usize, Vec<(u8, crate::track::tracks::TrackEase)>)> = c
        .edges
        .iter()
        .enumerate()
        .filter_map(|(i, &e)| {
            let recs = &c.net.edge_recs[e as usize];
            let v: Vec<(u8, crate::track::tracks::TrackEase)> = recs
                .eases()
                .iter()
                .filter(|te| ease_valid(te))
                .filter_map(|&te| Some((recs.slot_of(te.key)?, te)))
                .collect();
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if eases.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(eases.len() as u64);
    for (i, v) in eases {
        w.u(i as u64);
        w.u(v.len() as u64);
        for (slot, te) in v {
            w.u(slot as u64);
            let d = te.d_units();
            for x in [d[0] as i64, d[1] as i64, te.pos[0], te.pos[1]] {
                w.i(x);
            }
            w.u(te.len[0] as u64);
            w.u(te.len[1] as u64);
            w.i(te.win[0] as i64);
            w.i(te.win[1] as i64);
            w.u(te.shape.code() as u64);
        }
    }
}

pub(crate) fn read_lte1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    read_lte(r, c, tag, false)
}

pub(crate) fn read_lte2(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    read_lte(r, c, tag, true)
}

fn read_lte(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4], windowed: bool) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    let bad = || format!("{}: bad ease", String::from_utf8_lossy(tag));
    for _ in 0..r.ux()? {
        let piece = u32::try_from(r.u()?).ok();
        let count = r.ux()?;
        // Guard corrupt counts independently of the merge limit. A merged track can still gain end ramps.
        if count > 65_536 {
            return Err(bad());
        }
        let live = piece.filter(|&e| c.net.edge_ok(e));
        let n = live.map_or(1, |e| c.net.edge_recs[e as usize].n() as usize);
        let (shape, _) = crate::track::lateral::old_ramp(n, [crate::track::tracks::LineOff::ZERO; 2], 0.0);
        let mut eases: Vec<crate::track::tracks::TrackEase> = Vec::with_capacity(count.min(16));
        for _ in 0..count {
            let slot = usize::try_from(r.u()?).ok();
            let d = [i32::try_from(r.i()?).map_err(|_| bad())?, i32::try_from(r.i()?).map_err(|_| bad())?];
            let pos = [r.i()?, r.i()?];
            let len = [i64::try_from(r.u()?).map_err(|_| bad())?, i64::try_from(r.u()?).map_err(|_| bad())?];
            let mut te = crate::track::tracks::TrackEase::stored(0, d, pos, len, shape);
            if windowed {
                te.win[0] = i32::try_from(r.i()?).map_err(|_| bad())?;
                te.win[1] = i32::try_from(r.i()?).map_err(|_| bad())?;
                te.shape = crate::track::lateral::Shape::of_code(r.u()?).ok_or_else(bad)?;
            }
            if !ease_valid(&te) {
                return Err(bad());
            }
            if let Some(key) = live.and_then(|e| slot.and_then(|sl| c.net.edge_recs[e as usize].recs().get(sl).map(|t| t.key))) {
                if windowed || !eases.iter().any(|x| x.key == key) {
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
/// and two runs, each a count followed by `(nid, flags[0..2=side, 2=pinned, 3=has_serves, 4=one, 5=list], slot_or_255, [serves_nid], [count, (nid, slot)...])`.
pub(crate) fn write_lrs1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let run_stops: Vec<(usize, [Vec<(u32, u8, u8, Option<u32>)>; 2])> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.line_bus[l as usize].is_none() && c.net.line_ferry[l as usize].is_none())
        .filter_map(|(i, &l)| {
            let runs = c.net.line_runs(l);
            let encode_run = |run: &[crate::track::net::RunStop]| -> Vec<(u32, u8, u8, Option<u32>)> {
                run.iter()
                    .map(|rs| {
                        let nid = c.node_id.get(rs.node as usize).copied().unwrap_or(u32::MAX);
                        let side = rs.side.min(crate::track::net::EXACT_ONLY);
                        let has_serves = rs.serves != rs.node;
                        let flags = side
                            | if rs.is_pinned() { 4 } else { 0 }
                            | if has_serves { 8 } else { 0 }
                            | if rs.one { 16 } else { 0 }
                            | if rs.pin == crate::track::net::Pin::Any { 32 } else { 0 };
                        let slot = if nid != u32::MAX && c.net.is_station(rs.node) {
                            rs.place.and_then(|p| plat_slot(c.net, rs.node, p)).unwrap_or(255)
                        } else {
                            255
                        };
                        let serves_nid = has_serves.then(|| c.node_id.get(rs.serves as usize).copied().unwrap_or(u32::MAX));
                        (nid, flags, slot, serves_nid)
                    })
                    .collect()
            };
            let r0 = encode_run(&runs[0]);
            let r1 = encode_run(&runs[1]);
            (!r0.is_empty() || !r1.is_empty()).then_some((i, [r0, r1]))
        })
        .collect();
    if run_stops.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(run_stops.len() as u64);
    for (i, runs) in run_stops {
        w.u(i as u64);
        for run in runs {
            w.u(run.len() as u64);
            for (nid, flags, slot, serves_nid) in run {
                w.u(nid as u64);
                w.u(flags as u64);
                w.u(slot as u64);
                if let Some(sn) = serves_nid {
                    w.u(sn as u64);
                }
                if flags & 32 != 0 {
                    w.u(0);
                }
            }
        }
    }
}

pub(crate) fn read_lrs1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let rail = c.whole_rail(i);
        let mut runs: crate::track::net::Runs = [vec![], vec![]];
        for run in &mut runs {
            for _ in 0..r.u()? {
                let (node, flags, slot) = (r.u()?, r.u()?, r.u()?);
                let serves_raw = if flags & 8 != 0 { Some(r.u()?) } else { None };
                let side = (flags & 3) as u8;
                let bad_flags = (flags >> 6) != 0 || side > crate::track::net::EXACT_ONLY;
                use crate::track::net::Pin;
                let pin = if flags & 32 != 0 {
                    let count = r.u()?;
                    if count != 0 {
                        c.unknown += 1;
                    }
                    for _ in 0..count {
                        (r.u()?, r.u()?);
                    }
                    Pin::Any
                } else if flags & 4 != 0 { Pin::Pinned } else { Pin::Auto };
                let one = flags & 16 != 0;
                let n = if !rail || bad_flags {
                    None
                } else if node == u32::MAX as u64 {
                    Some(c.dead_node())
                } else {
                    u32::try_from(node).ok().filter(|&n| (n as usize) < c.n_nodes)
                };
                let serves = match (n, serves_raw) {
                    (Some(n), None) => Some(n),
                    (Some(_), Some(s)) if s == u32::MAX as u64 => Some(c.dead_node()),
                    (Some(_), Some(s)) => u32::try_from(s).ok().filter(|&x| (x as usize) < c.n_nodes),
                    (None, _) => None,
                };
                let place = if slot == 255 {
                    Some(None)
                } else {
                    n.filter(|&n| c.net.is_station(n)).and_then(|n| plat_place(c.net, n, slot)).map(Some)
                };
                match (n, serves, place) {
                    (Some(n), Some(sv), Some(pl)) => run.push(crate::track::net::RunStop { node: n, side, place: pl, pin, one, serves: sv }),
                    _ => c.unknown += 1,
                }
            }
        }
        if rail && (!runs[0].is_empty() || !runs[1].is_empty()) {
            if c.level < ONES_LEVEL {
                crate::track::runs::ones_from_old_pins(c.net, &mut runs, c.net.line_exact[i]);
            }
            c.net.line_runs[i] = runs;
        }
    }
    Ok(())
}

// --- LBZ1 ---

pub(crate) fn write_lbz1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let sizes: Vec<(usize, u8)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            c.net.line_bus[l as usize]
                .as_ref()
                .filter(|r| r.size != crate::track::bus::BusSize::Standard)
                .map(|r| (i, r.size.code()))
        })
        .collect();
    if sizes.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(sizes.len() as u64);
    for (i, s) in sizes {
        w.u(i as u64);
        w.u(s as u64);
    }
}

pub(crate) fn read_lbz1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let (i, s) = (r.ux()?, crate::track::bus::BusSize::from_code(r.u()?));
        if let (Some(route), Some(s)) = (c.net.line_bus.get_mut(i).and_then(|b| b.as_mut()), s) {
            route.size = s;
        }
    }
    Ok(())
}

// --- LBL1 / LKU1 ---

fn write_loop_kind(w: &mut W, c: &EncodeCtx, tag: &[u8; 4], want: crate::track::net::LoopKind) {
    let ids: Vec<usize> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| {
            !c.net.is_bus(l)
                && !c.net.is_ferry(l)
                && crate::track::net::stops_closed(c.net.line_stops(l))
                && c.net.line_kind[l as usize] == want
        })
        .map(|(i, _)| i)
        .collect();
    w.indices(tag, &ids);
}

pub(crate) fn write_lbl1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    write_loop_kind(w, c, tag, crate::track::net::LoopKind::Balloon);
}

pub(crate) fn read_lbl1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    for i in 0..c.n_lines {
        let l = i as u32;
        if c.net.line_ok(l) && !c.net.is_bus(l) && !c.net.is_ferry(l) && crate::track::net::stops_closed(c.net.line_stops(l)) {
            c.net.line_kind[i] = crate::track::net::LoopKind::Circle;
        }
    }
    if !r.take_tag(tag) {
        return Ok(());
    }
    r.each_index(|i| {
        if i < c.n_lines {
            c.net.line_kind[i] = crate::track::net::LoopKind::Balloon;
        }
    })?;
    c.net.balloons_old = false;
    Ok(())
}

pub(crate) fn write_lku1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    write_loop_kind(w, c, tag, crate::track::net::LoopKind::None);
}

pub(crate) fn read_lku1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    r.each_index(|i| {
        if i < c.n_lines {
            c.net.line_kind[i] = crate::track::net::LoopKind::None;
        }
    })
}

// --- LXD1 ---

pub(crate) fn write_lxd1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let xo_drops: Vec<(usize, &[[f64; 2]])> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.line_bus[l as usize].is_none() && c.net.line_ferry[l as usize].is_none())
        .filter_map(|(i, &l)| {
            let pts = c.net.line_xo_drops(l);
            (!pts.is_empty()).then_some((i, pts))
        })
        .collect();
    if xo_drops.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(xo_drops.len() as u64);
    for (i, pts) in xo_drops {
        w.u(i as u64);
        w.u(pts.len() as u64);
        let (mut px, mut py) = (0.0, 0.0);
        for &[x, y] in pts {
            w.mm(x - px);
            w.mm(y - py);
            (px, py) = (x, y);
        }
    }
}

pub(crate) fn read_lxd1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let rail = c.whole_rail(i);
        let count = r.ux()?;
        let mut pts = Vec::with_capacity(count.min(64));
        let (mut px, mut py) = (0.0, 0.0);
        for _ in 0..count {
            let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
            (px, py) = (x, y);
            pts.push([x, y]);
        }
        if rail {
            c.net.line_xo_drops[i] = pts;
        } else {
            c.unknown += 1;
        }
    }
    Ok(())
}

// --- LLT1 (read-only) ---

pub(crate) fn read_llt1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    for i in 0..c.n_lines {
        let l = i as u32;
        if c.net.line_ok(l) && !c.net.is_bus(l) && !c.net.is_ferry(l) {
            let kind = c.net.line_kind[i];
            crate::track::runs::share_ends(&mut c.net.line_runs[i], kind);
        }
    }
    if !r.take_tag(tag) {
        return Ok(());
    }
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
    let redraws: Vec<usize> = c
        .net
        .stations
        .iter()
        .flatten()
        .map(|s| s.nodes[0])
        .filter(|&n| c.net.is_legacy_station(n))
        .map(|n| c.node_id[n as usize] as usize)
        .collect();
    w.indices(tag, &redraws);
}

pub(crate) fn read_llg1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        if let Some(station) = c.net.station_mut(r.u32()?) {
            station.legacy = true;
        } else {
            c.unknown += 1;
        }
    }
    Ok(())
}

pub(crate) fn write_lpn1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    if c.net.dedges.bp_hosts.is_empty() { return; }
    let hosts: Vec<_> = c.edges.iter().enumerate().filter_map(|(i, &e)| {
        let tracks = &c.net.edge_recs[e as usize];
        (!tracks.blueprint_nodes().is_empty()).then_some((i, tracks))
    }).collect();
    w.tag(tag);
    w.u(hosts.len() as u64);
    for (i, tracks) in hosts {
        w.u(i as u64);
        w.u(tracks.blueprint_nodes().len() as u64);
        for b in tracks.blueprint_nodes() {
            w.i(b.s);
            w.u(c.node_id[b.node as usize] as u64);
            w.u(b.ends.len() as u64);
            for &(key, [a, z]) in &b.ends {
                w.u(tracks.slot_of(key).unwrap() as u64);
                w.u(a as u64);
                w.u(z as u64);
            }
        }
    }
}

pub(crate) fn read_lpn1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    use crate::track::tracks::BlueprintNode;
    if !r.take_tag(tag) { return Ok(()); }
    let bad = || "LPN1: bad blueprint node".to_string();
    for _ in 0..r.ux()? {
        let e = r.u32()?;
        let mut data = c.net.edge_data(e).filter(|d| d.built && d.tracks.blueprint_nodes().is_empty()).ok_or_else(bad)?;
        let count = r.ux()?;
        if !(1..=crate::track::tracks::MAX_BLUEPRINT_NODES).contains(&count) { return Err(bad()); }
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

// --- LEK1 ---

pub(crate) fn write_lek1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let mut rows: Vec<(u32, usize, u32, u32)> = vec![];
    for (i, &l) in c.lines.iter().enumerate() {
        for (lev, k) in c.net.end_k_of(l as usize).into_iter().enumerate() {
            if let Some([k0, k1]) = k {
                rows.push((i as u32, lev, k0, k1));
            }
        }
    }
    w.tag(tag);
    w.u(rows.len() as u64);
    for (i, lev, k0, k1) in rows {
        w.u(i as u64);
        w.u(lev as u64);
        w.u(k0 as u64);
        w.u(k1 as u64);
    }
}

pub(crate) fn read_lek1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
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
    let rows: Vec<_> = c.edges.iter().enumerate().map(|(i, &e)| (i, c.net.edge_shift[e as usize])).filter(|r| r.1 != <[EndShift; 2]>::default()).collect();
    if rows.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(rows.len() as u64);
    for (i, shift) in rows {
        w.u(i as u64);
        for s in shift {
            w.i(s.to_saved());
        }
    }
}

pub(crate) fn read_les1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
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
        c.net.pace_from_save = false;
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
