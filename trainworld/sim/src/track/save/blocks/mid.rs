//! Trailing blocks `LGN1` through `LRW2`, each writer paired with its reader.

use super::super::super::bus::keep::{KeepLink, KeptStop};
use super::super::super::bus::{self, HandAt, HandStop};
use super::super::super::daily::DailySchedule;
use super::super::super::ferry::Boat;
use super::super::super::moves::{self, Move, MoveKind};
use super::super::super::net::{face_planned, pack_only, Bundle, OuterGroup, PlannedShape, PlatformAt, StationData, ALIGHT_ONLY, BOARD_ONLY, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
use super::super::super::params::*;
use super::super::super::vias::TrackSpot;
use super::super::decode::{lv_in, pis_from, ramps_in};
use super::super::encode::{put_pis, put_ramps};
use super::super::SavedVia;
use super::super::{face_saveable, keyed_piece, live_rail, put_place, put_slot, resolve_place, saved_stops, OutPlace, R, W};
use super::{picked, DecodeCtx, EncodeCtx};

// --- LGN1 ---

pub(crate) fn write_lgn1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let mut nested: Vec<(u32, &OuterGroup)> = vec![];
    for &l in c.lines {
        let i = l as usize;
        let mut inner = c.net.line_group[i];
        for o in &c.net.line_group_outer[i] {
            if !nested.iter().any(|x| x.0 == inner) {
                nested.push((inner, o));
            }
            inner = o.group;
        }
    }
    w.list(tag, nested, |w, (g, o)| {
        w.all([g, o.group]);
        w.s(&o.name);
        w.look(&o.look);
    });
}

pub(crate) fn read_lgn1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    let mut up: Vec<(u32, OuterGroup)> = vec![];
    for _ in 0..r.u()? {
        let (g, o) = (r.u32()?, OuterGroup { group: r.u32()?, name: r.s()?, look: r.look()? });
        if g != 0 && o.group != 0 && !up.iter().any(|x| x.0 == g) {
            up.push((g, o));
        }
    }
    for i in 0..c.n_lines {
        let mut at = c.net.line_group[i];
        let mut chain: Vec<OuterGroup> = vec![];
        // a parent missing or met twice ends the chain
        while let Some((_, o)) = up.iter().find(|x| x.0 == at && at != 0) {
            if o.group == c.net.line_group[i] || chain.iter().any(|x| x.group == o.group) {
                break;
            }
            chain.push(o.clone());
            at = o.group;
        }
        c.net.line_group_outer[i] = chain;
    }
    Ok(())
}

// --- LRA1 ---

pub(crate) fn write_lra1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.numbers(tag, c.edges, |e| Some(c.net.edge_ramp[e as usize] as u64).filter(|&v| v > 0));
}

pub(crate) fn read_lra1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, v) = (r.ux()?, r.u16_capped()?);
        c.edit_edge(i, |d| d.ramp = v)?;
    }
    Ok(())
}

// --- LWP1 ---

pub(crate) fn write_lwp1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    if !(c.net.rates_settled && c.net.rest_solved && !c.net.line_phase_rest.is_empty()) {
        return;
    }
    w.tag(tag);
    let slots: Vec<usize> = c.net.slots().collect();
    w.u(slots.iter().map(|&s| 1u64 << s).sum());
    let differs = picked(c.lines, |l| {
        let rest = [c.net.line_phase_rest_of(l), c.net.line_split_rest_of(l)];
        let week = [c.net.line_phase_of(l), c.net.line_split_of(l)];
        slots.iter().any(|&k| (0..2).any(|j| rest[j][k].to_bits() != week[j][k].to_bits())).then_some(rest)
    });
    w.count(differs, |w, (i, [phase, split])| {
        w.u(i);
        for &k in &slots {
            w.all([phase[k], split[k], 0.0].map(f32::to_bits));
        }
    });
}

pub(crate) fn read_lwp1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    let mask = r.u()?;
    let slots: Vec<usize> = (0..64).filter(|&k| mask >> k & 1 == 1).collect();
    // every line's as on weekdays bar those listed
    c.net.line_phase_rest = (0..c.n_lines as u32).map(|l| c.net.line_phase_of(l)).collect();
    c.net.line_split_rest = (0..c.n_lines as u32).map(|l| c.net.line_split_of(l)).collect();
    for _ in 0..r.u()? {
        let i = r.ux()?;
        // (its weekends' own, in place of the weekdays' that `LPC1` and `LPD1` give)
        c.net.held_rest_old.remove(&(i as u32));
        for &k in &slots {
            let [p, s, held] = r.array(R::bits)?;
            if i < c.n_lines && k < SLOTS && c.net.slot_worked(k) {
                (c.net.line_phase_rest[i][k], c.net.line_split_rest[i][k]) = (p, s);
                if held != 0.0 {
                    c.net.held_rest_old.insert(i as u32);
                }
            }
        }
    }
    Ok(())
}

// --- LFB1 ---

pub(crate) fn write_lfb1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.numbers(tag, c.lines, |l| c.net.line_ferry[l as usize].as_ref().filter(|r| r.boat != Boat::Medium).map(|r| r.boat.code() as u64));
}

pub(crate) fn read_lfb1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, b) = (r.ux()?, Boat::from_code(r.u()?));
        if let (Some(Some(route)), Some(b)) = (c.net.line_ferry.get_mut(i).filter(|_| i < c.n_lines), b) {
            route.boat = b;
        }
    }
    Ok(())
}

// --- LBR1 ---

pub(crate) fn write_lbr1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.marked(tag, c.lines, |l| c.net.is_brt(l));
}

pub(crate) fn read_lbr1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    r.each_index(|i| {
        if let Some(Some(route)) = c.net.line_bus.get_mut(i).filter(|_| i < c.n_lines) {
            route.brt = true;
        }
    })
}

// --- LBT1 ---

pub(crate) fn write_lbt1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.numbers(tag, c.nodes, |n| c.net.station_road(n).filter(|_| c.net.is_station(n)).map(|h| (h as f32).to_bits() as u64));
}

pub(crate) fn read_lbt1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, h) = (r.ux()?, r.bits()? as f64);
        if let Some(n) = c.station_at(i).filter(|_| h.is_finite()) {
            let d = StationData { road: Some(h), ..c.net.station_data(n).unwrap() };
            c.net.set_station(n, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
    }
    Ok(())
}

// --- LBQ1 ---

pub(crate) fn write_lbq1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.marked(tag, c.lines, |l| c.net.brt_bp(l));
}

pub(crate) fn read_lbq1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    r.each_index(|i| {
        if let Some(Some(route)) = c.net.line_bus.get_mut(i).filter(|_| i < c.n_lines) {
            // on a constructed route only; a planned one's BRT is its own
            if route.built {
                route.brt_bp = !route.brt;
            } else {
                route.brt = true;
            }
        }
    })
}

// --- LBO1 (read-only) ---

pub(crate) fn read_lbo1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        for _ in 0..r.u()? {
            let (j, k) = (r.ux()?, r.u()?);
            if let Some(s) = c.rail_stop(i, j).filter(|_| k == BOARD_ONLY as u64 || k == ALIGHT_ONLY as u64) {
                c.add_only(i, s, pack_only(k as u8, k as u8));
            }
        }
    }
    Ok(())
}

// --- LBE1 ---

/// The stops the player placed on bus line `l`, in order; empty for any other line.
fn hand<'a>(c: &EncodeCtx<'a>, l: u32) -> &'a [HandStop] {
    c.net.line_bus[l as usize].as_ref().and_then(|b| b.hand.as_deref()).unwrap_or_default()
}

pub(crate) fn write_lbe1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let exact = |l: u32| -> Vec<[f64; 2]> { hand(c, l).iter().filter(|h| h.at == HandAt::Exact).map(|h| h.p).collect() };
    w.list(tag, picked(c.lines, |l| Some(exact(l)).filter(|v| !v.is_empty())), |w, (i, stops)| {
        w.u(i);
        w.points(stops);
    });
}

pub(crate) fn read_lbe1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, stops) = (r.ux()?, r.points()?);
        if let Some(Some(b)) = c.net.line_bus.get_mut(i) {
            for h in b.hand.iter_mut().flatten().filter(|h| stops.contains(&h.p)) {
                h.at = HandAt::Exact;
            }
        }
    }
    Ok(())
}

// --- LBA1 ---

pub(crate) fn write_lba1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let at = |l: u32| -> Vec<(usize, u32)> {
        let station = |h: &HandStop| match h.at {
            HandAt::Station(n) if c.net.is_station(n) => Some(n),
            _ => None,
        };
        hand(c, l).iter().enumerate().filter_map(|(k, h)| Some((k, station(h)?))).collect()
    };
    w.lists(tag, c.lines, at, |w, (k, n)| w.all([k as u64, c.node_id[n as usize] as u64]));
}

pub(crate) fn read_lba1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        for _ in 0..r.u()? {
            let (k, n) = (r.ux()?, r.u32()?);
            if !c.net.is_station(n) {
                continue;
            }
            if let Some(h) = c.net.line_bus.get_mut(i).and_then(|b| b.as_mut()).and_then(|b| b.hand.as_mut()).and_then(|h| h.get_mut(k)) {
                h.at = HandAt::Station(n);
            }
        }
    }
    Ok(())
}

// --- LBY1 ---

pub(crate) fn write_lby1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let node = |at: HandAt| match at {
        HandAt::Station(n) if c.net.is_station(n) => c.node_id[n as usize] as u64 + 1,
        _ => 0,
    };
    w.list(tag, picked(c.lines, |l| Some(c.net.line_bus[l as usize].as_ref()?.ends.map(node)).filter(|e| *e != [0; 2])), |w, (i, ends)| {
        w.u(i);
        w.all(ends);
    });
}

pub(crate) fn read_lby1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        for k in 0..2 {
            let Some(n) = r.u32()?.checked_sub(1).filter(|&n| c.net.is_station(n)) else { continue };
            if let Some(Some(b)) = c.net.line_bus.get_mut(i) {
                b.ends[k] = HandAt::Station(n);
            }
        }
    }
    Ok(())
}

// --- LBW1 ---

pub(crate) fn write_lbw1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let ways = |l: u32| -> Vec<(usize, f64)> { hand(c, l).iter().enumerate().filter_map(|(k, h)| Some((k, h.way?))).collect() };
    w.lists(tag, c.lines, ways, |w, (k, way)| w.all([k as u64, (way as f32).to_bits() as u64]));
}

pub(crate) fn read_lbw1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        for _ in 0..r.u()? {
            let (k, way) = (r.ux()?, f32::from_bits(r.u32()?) as f64);
            if let Some(h) = c.net.line_bus.get_mut(i).and_then(|b| b.as_mut()).and_then(|b| b.hand.as_mut()).and_then(|h| h.get_mut(k)) {
                h.way = Some(way).filter(|w| w.is_finite());
            }
        }
    }
    Ok(())
}

pub(crate) fn assign_marks(c: &mut DecodeCtx) {
    for route in c.net.line_bus.iter_mut().flatten() {
        route.assign_marks(&mut c.net.stop_names);
    }
}

pub(crate) fn write_lnb1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let names = |l: u32| {
        c.net.line_bus[l as usize].iter().flat_map(|b| b.stop_marks()).enumerate().filter_map(|(slot, mark)| {
            let name = c.net.stop_names.get(mark.checked_sub(1)? as usize)?;
            (!name.is_empty()).then_some((slot, name))
        }).collect::<Vec<_>>()
    };
    w.lists(tag, c.lines, names, |w, (slot, name)| {
        w.u(slot as u64);
        w.s(name);
    });
}

pub(crate) fn read_lnb1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let route = c.net.line_bus.get(r.ux()?).and_then(Option::as_ref);
        for _ in 0..r.u()? {
            let (slot, name) = (r.ux()?, r.s()?);
            if let Some(mark) = route.and_then(|b| b.stop_marks().nth(slot)).filter(|&m| m != 0) {
                c.net.stop_names[mark as usize - 1] = name;
            }
        }
    }
    Ok(())
}

// --- LBK1 ---

pub(crate) fn write_lbk1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let keeps: Vec<u32> = c
        .net
        .keep_ids()
        .filter(|&k| c.net.keep(k).is_some_and(|p| !p.name.trim().is_empty()) || !c.net.keep_links(k).is_empty())
        .collect();
    let mut at = [0.0; 2];
    w.list(tag, &keeps, |w, &k| {
        let p = c.net.keep(k).unwrap();
        w.step(&mut at, [p.x, p.y]);
        w.s(&p.name);
        let live = p.links.iter().filter(|&&l| c.net.link_live(l)).filter_map(|&l| match l {
            KeepLink::Station(n) => Some([0, c.node_id[n as usize] as u64]),
            KeepLink::Keep(o) => keeps.iter().position(|&x| x == o).filter(|_| o != k).map(|i| [1, i as u64]),
        });
        w.count(live, |w, link| w.all(link));
    });
}

pub(crate) fn read_lbk1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    let n = r.ux()?;
    let mut at = [0.0; 2];
    let mut keeps = Vec::with_capacity(n.min(1 << 16));
    for j in 0..n as u64 {
        let [x, y] = r.step(&mut at)?;
        let name = r.s()?;
        let mut links = vec![];
        for _ in 0..r.u()? {
            let (kind, i) = (r.u()?, r.u()?);
            let l = match kind {
                0 if i < c.net.node_count() as u64 && c.net.is_station(i as u32) => KeepLink::Station(i as u32),
                1 if i < n as u64 && i != j => KeepLink::Keep(i as u32),
                _ => continue,
            };
            if !links.contains(&l) {
                links.push(l);
            }
        }
        keeps.push(KeptStop { x, y, name, links });
    }
    for (k, p) in keeps.into_iter().enumerate() {
        // outside the world (a frame conversion can do it): skipped, as other blocks skip a bad entry
        let _ = c.net.set_keep(k as u32, Some(p));
    }
    // a skipped entry's slot is free for a later kept stop, so no link may point at it
    let live: Vec<bool> = c.net.keeps.iter().map(|k| k.is_some()).collect();
    for p in c.net.keeps.iter_mut().flatten() {
        p.links.retain(|l| !matches!(l, KeepLink::Keep(k) if !live.get(*k as usize).copied().unwrap_or(false)));
    }
    Ok(())
}

// --- LAP1 ---

pub(crate) fn write_lap1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.list(tag, c.net.apart_live(), |w, pair| w.all(pair.map(|n| c.node_id[n as usize])));
}

pub(crate) fn read_lap1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (a, b) = (r.u32()?, r.u32()?);
        // a pair naming no station is dropped rather than refusing the whole save
        if c.net.is_station(a) && c.net.is_station(b) {
            c.net.set_pair(true, [a, b], true);
        }
    }
    Ok(())
}

// --- LAF1 ---

pub(crate) fn write_laf1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.marked(tag, c.lines, |l| c.net.line_bus[l as usize].as_ref().is_some_and(|r| r.hand.is_some() && r.first_off));
}

pub(crate) fn read_laf1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    r.each_index(|i| {
        if let Some(Some(route)) = c.net.line_bus.get_mut(i).filter(|_| i < c.n_lines) {
            route.first_off = true;
        }
        if c.net.line_bus.get(i).and_then(|b| b.as_ref()).is_some_and(|r| !bus::first_off_ok(c.net, i as u32, r)) {
            c.net.line_bus[i].as_mut().unwrap().first_off = false;
        }
    })
}

// --- LOF1 ---

pub(crate) fn write_lof1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let held = c.lines.iter().enumerate().flat_map(|(i, &l)| {
        (0..SLOTS).flat_map(move |s| {
            let day = c.net.offset_at(l, s).map(|o| (i, s, o, None));
            let hold = || c.net.line_hold_rest.get(l as usize).map_or(0.0, |h| h[s]);
            [day, c.net.offset_rest_at(l, s).map(|o| (i, s + SLOTS, o, Some(hold())))]
        })
    });
    w.list(tag, held.flatten(), |w, (i, s, o, p)| {
        w.all([i as u64, s as u64, o.to_bits() as u64]);
        w.all(p.map(f32::to_bits));
    });
}

pub(crate) fn read_lof1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, s, o) = (r.ux()?, r.ux()?, r.bits()?);
        // T-4510: a weekend slot has its held phase after the offset
        let rest = s >= SLOTS;
        let (s, p) = if rest { (s - SLOTS, r.bits()?) } else { (s, 0.0) };
        // a slot this build does not work out is left to the spacing, as is a line not there
        if i < c.n_lines && s < SLOTS && c.net.slot_worked(s) && o.is_finite() && p.is_finite() {
            if rest {
                c.net.line_offset_rest.resize(c.net.line_offset_rest.len().max(i + 1), [None; SLOTS]);
                c.net.line_hold_rest.resize(c.net.line_hold_rest.len().max(i + 1), [0.0; SLOTS]);
                c.net.line_offset_rest[i][s] = Some(o);
                c.net.line_hold_rest[i][s] = p;
            } else {
                c.net.line_offset.resize(c.net.line_offset.len().max(i + 1), [None; SLOTS]);
                c.net.line_offset[i][s] = Some(o);
            }
        }
    }
    Ok(())
}

// --- LBN1 ---

pub(crate) fn write_lbn1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    if !c.net.bundles_known {
        return;
    }
    let mut order: Vec<u32> = vec![];
    let mut pieces: std::collections::HashMap<u32, Vec<(usize, u8)>> = Default::default();
    for (i, &e) in c.edges.iter().enumerate() {
        let b = c.net.edge_bundle[e as usize];
        if b.is_some() {
            pieces.entry(b.id).or_insert_with(|| {
                order.push(b.id);
                vec![]
            }).push((i, b.slot));
        }
    }
    w.tag(tag);
    w.count(order, |w, id| w.count(&pieces[&id], |w, &(i, slot)| w.all([i as u64, slot as u64])));
}

pub(crate) fn read_lbn1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    // a damaged block costs only the bundles, found again on load as for a save from before them
    let mut read = || -> Result<Vec<(u32, Bundle)>, String> {
        let mut out = vec![];
        for id in 1..=r.u()?.min(u32::MAX as u64 - 1) as u32 {
            for _ in 0..r.u()? {
                let (i, slot) = (r.ux()?, r.u()?.min(u8::MAX as u64) as u8);
                if i < c.n_edges && c.net.edge_ok(i as u32) {
                    out.push((i as u32, Bundle { id, slot }));
                }
            }
        }
        Ok(out)
    };
    match read() {
        Ok(got) => {
            for (e, b) in got {
                c.net.set_bundle_of(e, b);
            }
            c.net.bundles_known = true;
        }
        Err(_) => r.skip_rest(),
    }
    Ok(())
}

// --- LMV1 ---

pub(crate) fn write_lmv1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let mut moved: Vec<(usize, Move)> = vec![];
    for (i, &l) in c.lines.iter().enumerate() {
        moved.extend(c.net.stored_moves(l as usize).iter().filter(|m| moves::saveable(m)).map(|&m| (i, m)));
    }
    let spaced: Vec<_> = picked(c.lines, |l| c.net.autospace(l as usize).then_some(())).collect();
    if moved.is_empty() && spaced.is_empty() {
        return;
    }
    w.tag(tag);
    w.count(moved, |w, (i, m)| {
        w.all([i as u64, m.run as u64, (m.kind == MoveKind::With) as u64, m.row as u64, m.at.to_bits(), m.secs.to_bits() as u64]);
    });
    w.count(spaced, |w, (i, ())| w.u(i));
}

pub(crate) fn read_lmv1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    let mut by_line: Vec<Vec<Move>> = vec![vec![]; c.n_lines];
    for _ in 0..r.u()? {
        let (i, run, with, row) = (r.ux()?, r.u()?, r.u()?, r.u()?);
        let at = f64::from_bits(r.u()?);
        let secs = u32::try_from(r.u()?).map_err(|_| "LMV1: seconds past f32 bits")?;
        let m = Move::new(run.min(2) as u8, at, f32::from_bits(secs), if with == 1 { MoveKind::With } else { MoveKind::Own }, row.min(DAY_ROWS as u64) as u8);
        if i >= c.n_lines || with > 1 || !moves::saveable(&m) {
            return Err(format!("LMV1: a moved train no build writes ({i} {run} {with} {row} {at} {})", m.secs));
        }
        by_line[i].push(m);
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        if i >= c.n_lines {
            return Err(format!("LMV1: auto-space on line {i} of {}", c.n_lines));
        }
        if c.net.line_autospace.len() <= i {
            c.net.line_autospace.resize(i + 1, false);
        }
        c.net.line_autospace[i] = true;
    }
    for (i, v) in by_line.into_iter().enumerate().filter(|(_, v)| !v.is_empty()) {
        c.net.set_stored_moves(i, v);
    }
    Ok(())
}

// --- LSJ1 ---

pub(crate) fn write_lsj1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.numbers(tag, c.nodes, |n| {
        let first = *c.net.station_nodes(c.net.station_of(n)?).iter().find(|&&m| c.net.is_station(m))?;
        (first != n && c.net.is_station(n)).then(|| c.node_id[first as usize] as u64)
    });
}

pub(crate) fn read_lsj1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, f) = (r.u()? as u32, r.u()? as u32);
        // each stop node loaded as a station of its own, with the fields it shares (every block writes them per
        // node): it joins its first's
        match (c.net.station_of(f).filter(|_| i != f && c.net.is_station(f)), c.net.station_data(i)) {
            (Some(s), Some(d)) => {
                c.net.set_station(i, Some(StationData { id: Some(s), ..d })).map_err(|e| format!("{e:?}"))?;
            }
            _ => c.unknown += 1,
        }
    }
    Ok(())
}

// --- LPX1 ---

pub(crate) fn write_lpx1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let more = |n: u32| -> Vec<OutPlace> {
        match c.net.load_table.stations.get(&n) {
            Some(slots) if !slots.is_empty() => slots.iter().skip(2).copied().map(OutPlace::Slot).collect(),
            _ => c
                .net
                .node_platforms(n)
                .skip(2)
                .filter_map(|x| x.1.at())
                .filter(|a| !matches!(a, PlatformAt::On { piece, .. } if !c.net.edge_ok(*piece)))
                .map(OutPlace::At)
                .collect(),
        }
    };
    w.lists(tag, c.nodes, more, |w, a| match a {
        OutPlace::At(a) => put_place(w, c.net, c.edges, a),
        OutPlace::Slot(s) => put_slot(w, s),
    });
}

pub(crate) fn read_lpx1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let node = u32::try_from(r.u()?).ok();
        let (mut extra, mut slots) = (vec![], vec![]);
        for _ in 0..r.u()? {
            let (bundle, slot, mm) = (r.u()?, r.u()?, r.u()?);
            if bundle == 0 && node.is_some() {
                slots.push(slot.min(u8::MAX as u64) as u8);
            } else if let Some(at) = node.and_then(|n| resolve_place(c.net, n, bundle, slot, mm)) {
                extra.push(at);
            } else {
                c.unknown += 1;
            }
        }
        match node.and_then(|n| c.net.station_data(n).map(|d| (n, d))) {
            Some((node, mut d)) if !extra.is_empty() || !slots.is_empty() => {
                if !slots.is_empty() {
                    c.net.load_table.stations.entry(node).or_default().extend(slots);
                }
                d.at.extend(extra);
                if d.at.len() + c.net.load_table.stations.get(&node).map_or(0, Vec::len) > 1 {
                    d.one = 0;
                }
                c.net.set_station(node, Some(d)).map_err(|e| format!("{e:?}"))?;
            }
            _ => c.unknown += 1,
        }
    }
    Ok(())
}

// --- LPF1 (read-only) ---

pub(crate) fn read_lpf1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        for _ in 0..r.u()? {
            // a rail line's stop, on a side 0 or 1, its place on a track there, the first for that station and side
            let (j, side, slot) = (r.ux()?, r.u()?, r.u()?);
            let s = c.rail_stop(i, j);
            c.add_plat(i, s, side, slot);
        }
    }
    Ok(())
}

// --- LXS1 ---

pub(crate) fn write_lxs1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.marked(tag, c.lines, |l| c.net.line_exact[l as usize]);
}

pub(crate) fn read_lxs1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    r.each_index(|i| {
        // a rail line that is there and no share; any other index is data this build cannot place
        if c.whole_rail(i) {
            c.net.line_exact[i] = true;
        } else {
            c.unknown += 1;
        }
    })
}

// --- LRW1 / LRW2 ---

pub(crate) fn write_lrw<const RUN: u8>(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let run = usize::from(RUN);
    let vias = |l: u32| -> Vec<[u64; 4]> {
        let via = |v: TrackSpot, row: u32| {
            let slot = c.net.edge_recs[v.piece as usize].slot_of(v.key)?;
            Some([c.edge(v.piece)?, slot as u64, v.hop_via().2 as u64, row as u64])
        };
        // (one run's can still wait while the other's are in the line's lists)
        let saved = c.net.load_table.vias.get(&l).into_iter().flatten();
        let mut waiting = saved.filter(|v| v.run == RUN).peekable();
        if waiting.peek().is_some() {
            return waiting.filter_map(|v| via(v.spot, v.row)).collect();
        }
        if c.net.circuit(l).vias(run).next().is_none() {
            return vec![];
        }
        let Some(d) = c.net.line_data(l) else { return vec![] };
        d.circuit.vias(run).filter_map(|(hop, v)| via(v, c.net.via_row(&d, (run, hop, v))?)).collect()
    };
    w.lists(tag, c.lines, vias, |w, via| w.all(via));
}

pub(crate) fn read_lrw<const RUN: u8>(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        // a rail line that is there and no share, a live piece's track and two stops side by side
        let listed = if c.whole_rail(i) { saved_stops(c.net, i as u32).listed(c.net.line_stops(i as u32), usize::from(RUN)) } else { vec![] };
        for _ in 0..r.u()? {
            let (e, slot, dm, row) = (r.ux()?, r.ux()?, r.u()?, r.ux()?);
            let e = u32::try_from(e).ok().filter(|&e| c.net.edge_ok(e));
            let key = e.and_then(|e| c.net.edge_recs[e as usize].recs().get(slot).map(|t| t.key));
            let hop = row.checked_add(2).and_then(|end| listed.get(row..end)).map(|x| (x[0], x[1]));
            match (hop, e.zip(key)) {
                (Some(stops), Some((piece, key))) => {
                    let spot = TrackSpot { piece, key, s: dm as f32 / 10.0 };
                    c.net.load_table.vias.entry(i as u32).or_default().push(SavedVia { run: RUN, row: row as u32, rows: listed.len() as u32, stops, spot });
                }
                _ => c.unknown += 1,
            }
        }
    }
    Ok(())
}

// --- LFC1 ---

pub(crate) fn write_lfc1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let faces = |n: u32| -> Vec<[u16; 2]> {
        let Some(e) = keyed_piece(c.net, n) else { return vec![] };
        let face = |at| match at {
            PlatformAt::On { piece, key, face, .. } if piece == e && face_saveable(face) => {
                Some([c.net.edge_recs[e as usize].slot_of(key)? as u16, face])
            }
            _ => None,
        };
        c.net.node_platforms(n).filter_map(|x| face(x.1.at()?)).collect()
    };
    w.lists(tag, c.nodes, faces, |w, face| w.all(face));
}

/// The bits of a face that said what each of its edges is for, in saves from before only a line's stop did (`T-8689.level`).
const OLD_USES: u16 = 0x3c;

/// What such a face keeps its platform to, 0 for both: bits 2 and 3 are the left edge's use, 4 and 5 the right's. Two edges forbid
/// what both do; a platform from before faces has one edge, its use under either.
fn face_only(face: u16) -> u8 {
    let [left, right] = [2, 4].map(|at| ((face >> at) & 3) as u8);
    match face_planned(face & !OLD_USES) & FACE_SIDES {
        FACE_LEFT => left,
        FACE_RIGHT => right,
        FACE_SIDES => left & right,
        _ => left.max(right),
    }
}

pub(crate) fn read_lfc1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let node = u32::try_from(r.u()?).ok();
        let faces = r.list(|r| Ok((r.u()?, r.u()?)))?;
        let Some((n, mut d)) = node.and_then(|n| c.net.station_data(n).map(|d| (n, d))) else {
            continue;
        };
        // each on the platforms of the anchor's piece on the track at that slot (both, where two share one track)
        let e = keyed_piece(c.net, n);
        for (slot, f) in faces {
            let Some(f) = u16::try_from(f).ok().filter(|f| f & !0x1ff == 0) else {
                c.unknown += 1;
                continue;
            };
            let (mark, f) = (face_only(f), f & !OLD_USES);
            let key = e.and_then(|e| c.net.edge_recs[e as usize].recs().get(usize::try_from(slot).ok()?).map(|t| t.key));
            for p in d.at.all_mut() {
                let PlatformAt::On { piece, key: k, face, .. } = p;
                if Some(*piece) != e || Some(*k) != key { continue; }
                if face_saveable(f) {
                    *face = f;
                }
                let marks = &mut c.net.load_table.marks;
                // (a track saved twice, a passing loop's two platforms: the last face is both platforms')
                if let Some(marks) = marks.get_mut(&n) {
                    marks.retain(|(PlatformAt::On { piece: e, key, .. }, _)| (*e, *key) != (*piece, *k));
                }
                if matches!(mark, BOARD_ONLY | ALIGHT_ONLY) {
                    marks.entry(n).or_default().push((*p, mark));
                }
            }
        }
        c.net.set_station(n, Some(d)).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

// --- LMP1 ---

/// T-4864: pending geometry moves (`MovePlan`), written when non-empty:
/// nodes `(id, dx_mm, dy_mm, lv_fifths)`, edges `(id, kind)` then corners and ramps as the body holds them (`put_pis`, `put_ramps`),
/// anchors `(id, mid_mm)`, and off-roots `(id << 1 | is_edge)`. Checked by `late::prune_moves`.
pub(crate) fn write_lmp1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let plan = &c.net.move_plan;
    let nodes: Vec<_> = plan.nodes.iter().filter_map(|(&n, at)| Some((c.node(n)?, n as usize, at))).collect();
    let edges: Vec<_> = plan.edges.iter().filter_map(|(&e, to)| Some((c.edge(e)?, e as usize, to))).collect();
    let anchors: Vec<_> = plan.anchors.iter().filter_map(|(&m, mid)| Some((c.node(m)?, mid))).collect();
    if nodes.is_empty() && edges.is_empty() && anchors.is_empty() {
        return;
    }
    w.tag(tag);
    w.count(nodes, |w, (id, n, (x, y, lv))| {
        w.u(id);
        w.mm(x - c.net.node_x[n]);
        w.mm(y - c.net.node_y[n]);
        w.i(lv.fifths() as i64);
    });
    w.count(edges, |w, (id, e, to)| {
        w.all([id, c.net.planned_kind(plan, e as u32) as u64]);
        put_pis(w, c.net, c.net.edge_a[e], &to.pis, None);
        put_ramps(w, &to.ramps);
    });
    w.count(anchors, |w, (id, mid)| w.all([id, (mid.max(0.0) / QUANT).round() as u64]));
    let off = plan.off.iter().filter_map(|&root| {
        let id = if root & 1 == 1 { c.edge(root >> 1) } else { c.node(root >> 1) };
        Some(id? << 1 | (root & 1) as u64)
    });
    w.count(off, W::u);
}

pub(crate) fn read_lmp1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let id = u32::try_from(r.u()?).ok();
        let (dx, dy) = (r.mm()?, r.mm()?);
        let lv = lv_in(r, true)?;
        if let Some(n) = id.filter(|&n| c.net.node_ok(n)) {
            let i = n as usize;
            c.net.move_plan.nodes.insert(n, (quant(c.net.node_x[i] + dx), quant(c.net.node_y[i] + dy), lv));
        } else {
            c.unknown += 1;
        }
    }
    for _ in 0..r.u()? {
        let id = u32::try_from(r.u()?).ok().filter(|&e| c.net.edge_ok(e));
        let kind = r.u()?;
        let at = id.map_or([0.0; 2], |e| {
            let a = c.net.edge_a[e as usize] as usize;
            [c.net.node_x[a], c.net.node_y[a]]
        });
        let (pis, levels) = pis_from(r, at, 256, c.corner_levels.is_some().then_some(true))?;
        let ramps = if c.corner_levels.is_some() { vec![] } else { ramps_in(r)? };
        if let Some(e) = id {
            if let Some(old) = &mut c.corner_levels {
                old.planned.insert(e, levels);
            }
            // (another type than these two was picked after the drag, and is the piece's own)
            let off_street = c.net.edge_kind[e as usize] == TrackKind::StreetTram && kind == TrackKind::Tram as u64;
            c.net.move_plan.edges.insert(e, PlannedShape { pis, ramps, off_street });
        } else {
            c.unknown += 1;
        }
    }
    for _ in 0..r.u()? {
        let id = u32::try_from(r.u()?).ok();
        let mid = r.u()? as f64 * QUANT;
        if let Some(m) = id.filter(|&m| c.net.node_ok(m)) {
            c.net.move_plan.anchors.insert(m, mid);
        } else {
            c.unknown += 1;
        }
    }
    for _ in 0..r.u()? {
        if let Ok(root) = u32::try_from(r.u()?) {
            c.net.move_plan.off.insert(root);
        } else {
            c.unknown += 1;
        }
    }
    Ok(())
}

// --- LBO2 ---

pub(crate) fn write_lbo2(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let only = |l: u32| -> Vec<(usize, u8)> {
        let lo = c.net.line_only(l);
        match &c.net.line_bus[l as usize] {
            _ if c.net.line_ferry[l as usize].is_some() => vec![],
            Some(r) if lo.is_empty() && r.only.is_empty() => vec![],
            Some(r) => {
                let plan = bus::plan_route(c.net, l, r, r.built);
                let resolved = bus::resolve_only(c.net, &plan, lo, &r.only);
                resolved.into_iter().filter_map(|(s, k)| Some((plan.stops.iter().position(|p| p.id == s)?, k))).collect()
            }
            None => {
                // (a station only an Exact line's return stops at is not among its stops: its node, counted on from them)
                let st = c.net.line_stops(l);
                let index = |s: u32| st.iter().position(|&x| x == s).or_else(|| Some(st.len() + c.node(s)? as usize));
                lo.iter().filter_map(|&(s, k)| Some((index(s)?, k))).collect()
            }
        }
    };
    w.lists(tag, c.lines, only, |w, (j, k)| w.all([j as u64, k as u64]));
}

pub(crate) fn read_lbo2(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let m = r.u()?;
        let bus_stops: Option<Vec<(Option<u32>, [f64; 2], Option<f64>)>> = c.net.line_bus.get(i).and_then(|b| b.as_ref()).filter(|_| i < c.n_lines).map(|route| {
            bus::plan_route(c.net, i as u32, route, route.built).stops.iter().map(|s| (s.station, [quant(s.x), quant(s.y)], s.serves.way)).collect()
        });
        for _ in 0..m {
            let (j, k) = (r.ux()?, r.u()?);
            if i >= c.n_lines || c.net.line_ferry[i].is_some() || !u8::try_from(k).is_ok_and(crate::track::net::only_valid) {
                continue;
            }
            let stop = match &bus_stops {
                Some(stops) => stops.get(j).copied(),
                None => {
                    let st = c.net.line_stops(i as u32);
                    let node = || u32::try_from(j - st.len()).ok().filter(|&n| c.net.is_station(n));
                    st.get(j).copied().or_else(node).map(|s| (Some(s), [0.0; 2], None))
                }
            };
            match stop {
                Some((Some(s), ..)) => c.add_only(i, s, k as u8),
                Some((None, pt, way)) => {
                    if let Some(b) = c.net.line_bus[i].as_mut().filter(|b| !b.only.iter().any(|x| x.0 == pt && x.2 == way)) {
                        b.only.push((pt, k as u8, way));
                    }
                }
                None => {}
            }
        }
    }
    Ok(())
}

// --- LEX1 ---

pub(crate) fn write_lex1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.list(tag, picked(c.lines, |l| c.net.daily_of(l as usize).filter(|_| live_rail(c.net, l))), |w, (i, d)| {
        w.u(i);
        w.u(d.has_weekend() as u64 | (d.marks[WEEKDAYS].even as u64) << 1 | (d.marks[WEEKEND].even as u64) << 2);
        for run in d.deps.iter().chain(d.weekend.iter().flatten()) {
            w.count(run, |w, &s| w.u(s as u64));
        }
    });
}

pub(crate) fn read_lex1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let flags = r.u()?;
        if flags & !7 != 0 {
            c.unknown += 1;
        }
        let day = |r: &mut R| -> Result<[Vec<u32>; 2], String> { r.array(|r| r.list(|r| Ok((r.u()? % 86400) as u32))) };
        let deps = day(r)?;
        let weekend = if flags & 1 != 0 { Some(day(r)?) } else { None };
        if c.live_rail(i) {
            let mut d = DailySchedule { deps, weekend, ..Default::default() };
            d.marks[WEEKDAYS].even = flags & 2 != 0;
            d.marks[WEEKEND].even = flags & 4 != 0;
            d.normalize(false);
            c.net.set_daily(i, Some(std::rc::Rc::new(d)));
        }
    }
    Ok(())
}
