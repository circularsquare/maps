//! Trailing blocks `LGN1` through `LRW2`, each writer paired with its reader.

use super::super::super::bus::keep::{KeepLink, KeptStop};
use super::super::super::bus::HandAt;
use super::super::super::geom::{Lv, Pi};
use super::super::super::moves::{self, Move, MoveKind};
use super::super::super::net::{EdgeData, GroupLook, OuterGroup, PlatformAt, StationData, ALIGHT_ONLY, BOARD_ONLY};
use super::super::super::params::*;
use super::super::decode::lv_in;
use super::super::{daily_saveable, face_saveable, keyed_piece, plat_place, put_place, put_slot, resolve_place, OutPlace, R, W};
use super::{DecodeCtx, EncodeCtx};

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
    if nested.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(nested.len() as u64);
    for (g, o) in nested {
        w.u(g as u64);
        w.u(o.group as u64);
        w.s(&o.name);
        w.s(&o.look.symbol);
        w.u(o.look.colour.map_or(0, |col| col as u64 + 1));
    }
}

pub(crate) fn read_lgn1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    let mut up: Vec<(u32, OuterGroup)> = vec![];
    for _ in 0..r.u()? {
        let (g, group, name, symbol, col) = (r.u32()?, r.u32()?, r.s()?, r.s()?, r.u()?);
        let look = GroupLook { symbol, colour: col.checked_sub(1).map(|v| (v as u32) & 0xff_ffff) };
        if g != 0 && group != 0 && !up.iter().any(|x| x.0 == g) {
            up.push((g, OuterGroup { group, name, look }));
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
    let ramped: Vec<(usize, u16)> = c
        .edges
        .iter()
        .enumerate()
        .filter(|(_, &e)| c.net.edge_ramp[e as usize] > 0)
        .map(|(i, &e)| (i, c.net.edge_ramp[e as usize]))
        .collect();
    if ramped.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(ramped.len() as u64);
    for (i, v) in ramped {
        w.u(i as u64);
        w.u(v as u64);
    }
}

pub(crate) fn read_lra1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let v = r.u()?.min(u16::MAX as u64) as u16;
        if i < c.n_edges {
            if let Some(d) = c.net.edge_data(i as u32) {
                c.net.set_edge(i as u32, Some(EdgeData { ramp: v, ..d })).map_err(|e| format!("{e:?}"))?;
            }
        }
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
    let rest = |l: u32| [c.net.line_phase_rest_of(l), c.net.line_split_rest_of(l)];
    let week = |l: u32| [c.net.line_phase_of(l), c.net.line_split_of(l)];
    let other: Vec<(usize, u32)> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| {
            let (a, b) = (rest(l), week(l));
            slots.iter().any(|&k| (0..2).any(|j| a[j][k].to_bits() != b[j][k].to_bits()))
        })
        .map(|(i, &l)| (i, l))
        .collect();
    w.u(other.len() as u64);
    for (i, l) in other {
        w.u(i as u64);
        let [phase, split] = rest(l);
        for &k in &slots {
            for x in [phase[k], split[k], 0.0] {
                w.u(x.to_bits() as u64);
            }
        }
    }
}

pub(crate) fn read_lwp1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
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
            let (p, s, held) = (f32::from_bits(r.u32()?), f32::from_bits(r.u32()?), f32::from_bits(r.u32()?));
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
    let boats: Vec<(usize, u8)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            c.net.line_ferry[l as usize]
                .as_ref()
                .filter(|r| r.boat != super::super::super::ferry::Boat::Medium)
                .map(|r| (i, r.boat.code()))
        })
        .collect();
    if boats.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(boats.len() as u64);
    for (i, b) in boats {
        w.u(i as u64);
        w.u(b as u64);
    }
}

pub(crate) fn read_lfb1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let (i, b) = (r.ux()?, super::super::super::ferry::Boat::from_code(r.u()?));
        if let (Some(Some(route)), Some(b)) = (c.net.line_ferry.get_mut(i).filter(|_| i < c.n_lines), b) {
            route.boat = b;
        }
    }
    Ok(())
}

// --- LBR1 ---

pub(crate) fn write_lbr1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let brt: Vec<usize> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.is_brt(l))
        .map(|(i, _)| i)
        .collect();
    w.indices(tag, &brt);
}

pub(crate) fn read_lbr1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    r.each_index(|i| {
        if let Some(Some(route)) = c.net.line_bus.get_mut(i).filter(|_| i < c.n_lines) {
            route.brt = true;
        }
    })
}

// --- LBT1 ---

pub(crate) fn write_lbt1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let roads: Vec<(usize, f64)> = c
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, &n)| c.net.station_road(n).filter(|_| c.net.is_station(n)).map(|h| (i, h)))
        .collect();
    if roads.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(roads.len() as u64);
    for (i, h) in roads {
        w.u(i as u64);
        w.u((h as f32).to_bits() as u64);
    }
}

pub(crate) fn read_lbt1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let h = f32::from_bits(r.u32()?) as f64;
        if i < c.net.node_count() && c.net.is_station(i as u32) && h.is_finite() {
            let d = StationData { road: Some(h), ..c.net.station_data(i as u32).unwrap() };
            c.net.set_station(i as u32, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
    }
    Ok(())
}

// --- LBQ1 ---

pub(crate) fn write_lbq1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let bp: Vec<usize> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.brt_bp(l))
        .map(|(i, _)| i)
        .collect();
    w.indices(tag, &bp);
}

pub(crate) fn read_lbq1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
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

pub(crate) fn read_lbo1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        for _ in 0..r.u()? {
            let (j, k) = (r.ux()?, r.u()?);
            if i >= c.n_lines || c.net.line_bus[i].is_some() || c.net.line_ferry[i].is_some() || (k != BOARD_ONLY as u64 && k != ALIGHT_ONLY as u64) {
                continue;
            }
            if let Some(&s) = c.net.line_stops(i as u32).get(j) {
                if !c.net.line_only[i].iter().any(|x| x.0 == s) {
                    c.net.line_only[i].push((s, crate::track::net::pack_only(k as u8, k as u8)));
                }
            }
        }
    }
    Ok(())
}

// --- LBE1 ---

pub(crate) fn write_lbe1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let pinned: Vec<(usize, Vec<[f64; 2]>)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            let hand = c.net.line_bus[l as usize].as_ref()?.hand.as_ref()?;
            let exact: Vec<[f64; 2]> = hand.iter().filter(|h| h.at == HandAt::Exact).map(|h| h.p).collect();
            (!exact.is_empty()).then_some((i, exact))
        })
        .collect();
    if pinned.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(pinned.len() as u64);
    for (i, stops) in pinned {
        w.u(i as u64);
        w.u(stops.len() as u64);
        let (mut px, mut py) = (0.0, 0.0);
        for p in stops {
            w.mm(p[0] - px);
            w.mm(p[1] - py);
            (px, py) = (p[0], p[1]);
        }
    }
}

pub(crate) fn read_lbe1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let mut stops = vec![];
        let (mut px, mut py) = (0.0, 0.0);
        for _ in 0..r.u()? {
            let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
            (px, py) = (x, y);
            stops.push([x, y]);
        }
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
    let at: Vec<(usize, Vec<(usize, u32)>)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            let hand = c.net.line_bus[l as usize].as_ref()?.hand.as_ref()?;
            let at: Vec<(usize, u32)> = hand
                .iter()
                .enumerate()
                .filter_map(|(k, h)| match h.at {
                    HandAt::Station(n) if c.net.is_station(n) => Some((k, n)),
                    _ => None,
                })
                .collect();
            (!at.is_empty()).then_some((i, at))
        })
        .collect();
    if at.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(at.len() as u64);
    for (i, stops) in at {
        w.u(i as u64);
        w.u(stops.len() as u64);
        for (k, n) in stops {
            w.u(k as u64);
            w.u(c.node_id[n as usize] as u64);
        }
    }
}

pub(crate) fn read_lba1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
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
    let ends: Vec<(usize, [u64; 2])> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| Some((i, c.net.line_bus[l as usize].as_ref()?.ends.map(node))))
        .filter(|(_, ends)| *ends != [0; 2])
        .collect();
    if ends.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(ends.len() as u64);
    for (i, ends) in ends {
        w.u(i as u64);
        for n in ends {
            w.u(n);
        }
    }
}

pub(crate) fn read_lby1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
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

// --- LBK1 ---

pub(crate) fn write_lbk1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let keeps: Vec<u32> = c
        .net
        .keep_ids()
        .filter(|&k| c.net.keep(k).is_some_and(|p| !p.name.trim().is_empty()) || !c.net.keep_links(k).is_empty())
        .collect();
    if keeps.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(keeps.len() as u64);
    let (mut px, mut py) = (0.0, 0.0);
    for &k in &keeps {
        let p = c.net.keep(k).unwrap();
        w.mm(p.x - px);
        w.mm(p.y - py);
        (px, py) = (p.x, p.y);
        w.s(&p.name);
        let live: Vec<(u64, u64)> = p
            .links
            .iter()
            .copied()
            .filter(|&l| c.net.link_live(l))
            .filter_map(|l| match l {
                KeepLink::Station(n) => Some((0, c.node_id[n as usize] as u64)),
                KeepLink::Keep(o) => keeps.iter().position(|&x| x == o).filter(|_| o != k).map(|i| (1, i as u64)),
            })
            .collect();
        w.u(live.len() as u64);
        for (kind, i) in live {
            w.u(kind);
            w.u(i);
        }
    }
}

pub(crate) fn read_lbk1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    let n = r.ux()?;
    let (mut px, mut py) = (0.0, 0.0);
    let mut keeps = Vec::with_capacity(n.min(1 << 16));
    for j in 0..n as u64 {
        let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
        (px, py) = (x, y);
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
    let apart: Vec<[u32; 2]> = c.net.apart_live().collect();
    if apart.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(apart.len() as u64);
    for [a, b] in apart {
        w.u(c.node_id[a as usize] as u64);
        w.u(c.node_id[b as usize] as u64);
    }
}

pub(crate) fn read_lap1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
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
    let off: Vec<usize> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.line_bus[l as usize].as_ref().is_some_and(|r| r.hand.is_some() && r.first_off))
        .map(|(i, _)| i)
        .collect();
    w.indices(tag, &off);
}

pub(crate) fn read_laf1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    r.each_index(|i| {
        if let Some(Some(route)) = c.net.line_bus.get_mut(i).filter(|_| i < c.n_lines) {
            route.first_off = true;
        }
        if c.net.line_bus.get(i).and_then(|b| b.as_ref()).is_some_and(|r| !super::super::super::bus::first_off_ok(c.net, i as u32, r)) {
            c.net.line_bus[i].as_mut().unwrap().first_off = false;
        }
    })
}

// --- LOF1 ---

pub(crate) fn write_lof1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let held: Vec<(usize, usize, f32, Option<f32>)> = c
        .lines
        .iter()
        .enumerate()
        .flat_map(|(i, &l)| {
            (0..SLOTS).flat_map(move |s| {
                let day = c.net.offset_at(l, s).map(|o| (i, s, o, None));
                let rest = c
                    .net
                    .offset_rest_at(l, s)
                    .map(|o| (i, s + SLOTS, o, Some(c.net.line_hold_rest.get(l as usize).map_or(0.0, |h| h[s]))));
                [day, rest]
            })
        })
        .flatten()
        .collect();
    if held.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(held.len() as u64);
    for (i, s, o, p) in held {
        w.u(i as u64);
        w.u(s as u64);
        w.u(o.to_bits() as u64);
        if let Some(p) = p {
            w.u(p.to_bits() as u64);
        }
    }
}

pub(crate) fn read_lof1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let (i, s, o) = (r.ux()?, r.ux()?, f32::from_bits(r.u32()?));
        // T-4510: a weekend slot has its held phase after the offset
        let rest = s >= SLOTS;
        let (s, p) = if rest { (s - SLOTS, f32::from_bits(r.u32()?)) } else { (s, 0.0) };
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
    w.u(order.len() as u64);
    for id in order {
        let p = &pieces[&id];
        w.u(p.len() as u64);
        for &(i, slot) in p {
            w.u(i as u64);
            w.u(slot as u64);
        }
    }
}

pub(crate) fn read_lbn1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    // a damaged block costs only the bundles, found again on load as for a save from before them
    let mut read = || -> Result<Vec<(u32, super::super::super::net::Bundle)>, String> {
        let mut out = vec![];
        for id in 1..=r.u()?.min(u32::MAX as u64 - 1) as u32 {
            for _ in 0..r.u()? {
                let (i, slot) = (r.ux()?, r.u()?.min(u8::MAX as u64) as u8);
                if i < c.n_edges && c.net.edge_ok(i as u32) {
                    out.push((i as u32, super::super::super::net::Bundle { id, slot }));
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
    let spaced: Vec<usize> = c
        .lines
        .iter()
        .enumerate()
        .filter(|&(_, &l)| c.net.autospace(l as usize))
        .map(|(i, _)| i)
        .collect();
    if moved.is_empty() && spaced.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(moved.len() as u64);
    for (i, m) in moved {
        w.u(i as u64);
        w.u(m.run as u64);
        w.u((m.kind == MoveKind::With) as u64);
        w.u(m.row as u64);
        w.u(m.at.to_bits());
        w.u(m.secs.to_bits() as u64);
    }
    w.u(spaced.len() as u64);
    for i in spaced {
        w.u(i as u64);
    }
}

pub(crate) fn read_lmv1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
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
    let joined: Vec<(u32, u32)> = c
        .nodes
        .iter()
        .filter(|&&n| c.net.is_station(n))
        .filter_map(|&n| {
            let first = *c.net.station_nodes(c.net.station_of(n)?).iter().find(|&&m| c.net.is_station(m))?;
            (first != n).then(|| (c.node_id[n as usize], c.node_id[first as usize]))
        })
        .collect();
    if joined.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(joined.len() as u64);
    for (i, f) in joined {
        w.u(i as u64);
        w.u(f as u64);
    }
}

pub(crate) fn read_lsj1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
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
    let more: Vec<(u32, Vec<OutPlace>)> = c
        .nodes
        .iter()
        .filter_map(|&n| {
            let at: Vec<OutPlace> = match c.net.load_table.stations.get(&n) {
                Some(slots) if !slots.is_empty() => slots.iter().skip(2).copied().map(OutPlace::Slot).collect(),
                _ => c
                    .net
                    .node_platforms(n)
                    .skip(2)
                    .filter_map(|x| x.1.at())
                    .filter(|a| !matches!(a, PlatformAt::On { piece, .. } if !c.net.edge_ok(*piece)))
                    .map(OutPlace::At)
                    .collect(),
            };
            (!at.is_empty()).then(|| (c.node_id[n as usize], at))
        })
        .collect();
    if more.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(more.len() as u64);
    for (i, at) in more {
        w.u(i as u64);
        w.u(at.len() as u64);
        for a in at {
            match a {
                OutPlace::At(a) => put_place(w, c.net, c.edges, a),
                OutPlace::Slot(s) => put_slot(w, s),
            }
        }
    }
}

pub(crate) fn read_lpx1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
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

pub(crate) fn read_lpf1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        for _ in 0..r.u()? {
            let (j, side, slot) = (r.ux()?, r.u()?, r.u()?);
            // a rail line's stop, on a side 0 or 1, its place on a track there, the first for that station and side
            let s = (i < c.n_lines && c.net.line_ok(i as u32) && c.net.line_bus[i].is_none() && c.net.line_ferry[i].is_none())
                .then(|| c.net.line_stops(i as u32).get(j).copied())
                .flatten();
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

// --- LXS1 ---

pub(crate) fn write_lxs1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let exact: Vec<usize> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.line_exact[l as usize])
        .map(|(i, _)| i)
        .collect();
    w.indices(tag, &exact);
}

pub(crate) fn read_lxs1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    r.each_index(|i| {
        // a rail line that is there and no share; any other index is data this build cannot place
        if c.whole_rail(i) {
            c.net.line_exact[i] = true;
        } else {
            c.unknown += 1;
        }
    })
}

// --- LRW1 ---

pub(crate) fn write_lrw1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let vias: Vec<(usize, Vec<[u64; 4]>)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            let st = c.net.line_stops(l);
            let v: Vec<[u64; 4]> = c
                .net
                .line_vias(l)
                .iter()
                .filter(|v| v.run == 0)
                .filter_map(|v| {
                    let e = c.edge_id.get(v.piece as usize).copied().filter(|&e| e != u32::MAX && c.net.edge_ok(v.piece))?;
                    let slot = c.net.edge_recs[v.piece as usize].slot_of(v.key)?;
                    let idx = v.hop_idx as usize;
                    let k = if idx + 1 < st.len() && (st[idx], st[idx + 1]) == v.hop {
                        idx
                    } else {
                        st.windows(2).position(|win| (win[0], win[1]) == v.hop)?
                    };
                    Some([e as u64, slot as u64, (v.s.max(0.0) * 10.0).round() as u64, k as u64])
                })
                .collect();
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if vias.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(vias.len() as u64);
    for (i, v) in vias {
        w.u(i as u64);
        w.u(v.len() as u64);
        for x in v {
            x.iter().for_each(|&n| w.u(n));
        }
    }
}

pub(crate) fn read_lrw1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        for _ in 0..r.u()? {
            let (e, slot, dm, k) = (r.ux()?, r.ux()?, r.u()?, r.ux()?);
            // a rail line that is there and no share, a live piece's track and two stops side by side
            let rail = c.whole_rail(i);
            let hop = rail
                .then(|| k.checked_add(2).and_then(|end| c.net.line_stops(i as u32).get(k..end)).map(|win| (win[0], win[1])))
                .flatten();
            let e = u32::try_from(e).ok().filter(|&e| c.net.edge_ok(e));
            let key = e.and_then(|e| c.net.edge_recs[e as usize].recs().get(slot).map(|t| t.key));
            match (hop, e.zip(key)) {
                (Some(hop), Some((piece, key))) => c.net.line_vias[i].push(super::super::super::vias::Via { piece, key, s: dm as f32 / 10.0, hop, hop_idx: k as u32, run: 0 }),
                _ => c.unknown += 1,
            }
        }
    }
    Ok(())
}

// --- LFC1 ---

pub(crate) fn write_lfc1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let faced: Vec<(u32, Vec<(u8, u16)>)> = c
        .nodes
        .iter()
        .filter_map(|&n| {
            let e = keyed_piece(c.net, n)?;
            let v: Vec<(u8, u16)> = c
                .net
                .node_platforms(n)
                .filter_map(|x| match x.1.at() {
                    Some(PlatformAt::On { piece, key, face, .. }) if piece == e && face_saveable(face) => {
                        Some((c.net.edge_recs[e as usize].slot_of(key)?, face))
                    }
                    _ => None,
                })
                .collect();
            (!v.is_empty()).then(|| (c.node_id[n as usize], v))
        })
        .collect();
    if faced.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(faced.len() as u64);
    for (i, v) in faced {
        w.u(i as u64);
        w.u(v.len() as u64);
        for (slot, f) in v {
            w.u(slot as u64);
            w.u(f as u64);
        }
    }
}

pub(crate) fn read_lfc1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let node = u32::try_from(r.u()?).ok();
        let mut faces = vec![];
        for _ in 0..r.u()? {
            faces.push((r.u()?, r.u()?));
        }
        let Some((n, mut d)) = node.and_then(|n| c.net.station_data(n).map(|d| (n, d))) else {
            continue;
        };
        // each on the platforms of the anchor's piece on the track at that slot (both, where two share one track)
        let e = keyed_piece(c.net, n);
        for (slot, f) in faces {
            let Ok(f) = u16::try_from(f) else {
                c.unknown += 1;
                continue;
            };
            if f & !0x1ff != 0 {
                c.unknown += 1;
                continue;
            }
            if !face_saveable(f) {
                continue;
            }
            let key = e.and_then(|e| c.net.edge_recs[e as usize].recs().get(usize::try_from(slot).ok()?).map(|t| t.key));
            for p in d.at.all_mut() {
                let PlatformAt::On { piece, key: k, face, .. } = p;
                if Some(*piece) == e && Some(*k) == key {
                    *face = f;
                }
            }
        }
        c.net.set_station(n, Some(d)).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

// --- LMP1 ---

/// T-4864: pending geometry moves (`MovePlan`), written when non-empty:
/// nodes `(id, dx_mm, dy_mm, lv_fifths)`, edges `(id, kind, pi_count, [dx_mm, dy_mm, r_mm, lv_fifths])`,
/// anchors `(id, mid_mm)`, and off-roots `(id << 1 | is_edge)`.
pub(crate) fn write_lmp1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    if c.net.move_plan.is_empty() {
        return;
    }
    let mp_nodes: Vec<(u32, u32, f64, f64, Lv)> = c
        .net
        .move_plan
        .nodes
        .iter()
        .filter_map(|(&n, &(x, y, lv))| {
            let id = c.node_id.get(n as usize).copied().filter(|&id| id != u32::MAX && c.net.node_ok(n))?;
            Some((id, n, x, y, lv))
        })
        .collect();
    let mp_edges: Vec<(u32, u32, &[Pi], TrackKind)> = c
        .net
        .move_plan
        .edges
        .iter()
        .filter_map(|(&e, (pis, kind))| {
            let id = c.edge_id.get(e as usize).copied().filter(|&id| id != u32::MAX && c.net.edge_ok(e))?;
            Some((id, e, pis.as_slice(), *kind))
        })
        .collect();
    let mp_anchors: Vec<(u32, f64)> = c
        .net
        .move_plan
        .anchors
        .iter()
        .filter_map(|(&m, &mid)| {
            let id = c.node_id.get(m as usize).copied().filter(|&id| id != u32::MAX && c.net.node_ok(m))?;
            Some((id, mid))
        })
        .collect();
    let mp_off: Vec<u32> = c
        .net
        .move_plan
        .off
        .iter()
        .filter_map(|&root| {
            let raw = root >> 1;
            if root & 1 == 1 {
                let id = c.edge_id.get(raw as usize).copied().filter(|&id| id != u32::MAX && c.net.edge_ok(raw))?;
                Some((id << 1) | 1)
            } else {
                let id = c.node_id.get(raw as usize).copied().filter(|&id| id != u32::MAX && c.net.node_ok(raw))?;
                Some(id << 1)
            }
        })
        .collect();
    if mp_nodes.is_empty() && mp_edges.is_empty() && mp_anchors.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(mp_nodes.len() as u64);
    for (id, n, x, y, lv) in mp_nodes {
        w.u(id as u64);
        w.mm(x - c.net.node_x[n as usize]);
        w.mm(y - c.net.node_y[n as usize]);
        w.i(lv.fifths() as i64);
    }
    w.u(mp_edges.len() as u64);
    for (id, e, pis, kind) in mp_edges {
        w.u(id as u64);
        w.u(kind as u64);
        w.u(pis.len() as u64);
        let a = c.net.edge_a[e as usize] as usize;
        let (mut px, mut py) = (c.net.node_x[a], c.net.node_y[a]);
        for p in pis {
            w.mm(p.x - px);
            w.mm(p.y - py);
            (px, py) = (p.x, p.y);
            w.u((p.radius / QUANT).round().max(0.0) as u64);
            w.i(p.level.fifths() as i64);
        }
    }
    w.u(mp_anchors.len() as u64);
    for (id, mid) in mp_anchors {
        w.u(id as u64);
        w.u((mid.max(0.0) / QUANT).round() as u64);
    }
    w.u(mp_off.len() as u64);
    for root in mp_off {
        w.u(root as u64);
    }
}

pub(crate) fn read_lmp1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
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
        let id = u32::try_from(r.u()?).ok();
        let kind = TrackKind::from_u8(u8::try_from(r.u()?).unwrap_or(0)).unwrap_or_default();
        let count = usize::try_from(r.u()?).map_err(|_| "LMP1 edge PIs".to_string())?;
        let (mut px, mut py) = id
            .filter(|&e| c.net.edge_ok(e))
            .map(|e| {
                let a = c.net.edge_a[e as usize] as usize;
                (c.net.node_x[a], c.net.node_y[a])
            })
            .unwrap_or((0.0, 0.0));
        let mut pis = Vec::with_capacity(count.min(256));
        for _ in 0..count {
            let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
            (px, py) = (x, y);
            let radius = r.u()? as f64 * QUANT;
            let level = lv_in(r, true)?;
            pis.push(Pi { x, y, radius, level });
        }
        if let Some(e) = id.filter(|&e| c.net.edge_ok(e)) {
            c.net.move_plan.edges.insert(e, (pis, kind));
        } else {
            c.unknown += 1;
        }
    }
    for _ in 0..r.u()? {
        let id = u32::try_from(r.u()?).ok();
        let mid = r.u()? as f64 * QUANT;
        if let Some(m) = id.filter(|&m| c.net.node_ok(m) && c.net.anchor_of(m).is_some()) {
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
    let mut mp = std::mem::take(&mut c.net.move_plan);
    mp.prune(c.net);
    c.net.move_plan = mp;
    Ok(())
}

// --- LBO2 ---

pub(crate) fn write_lbo2(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let only2: Vec<(usize, Vec<(usize, u8)>)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            let lo = c.net.line_only(l);
            if c.net.line_ferry[l as usize].is_some() {
                return None;
            }
            let v: Vec<(usize, u8)> = if let Some(r) = c.net.line_bus[l as usize].as_ref() {
                if lo.is_empty() && r.only.is_empty() {
                    return None;
                }
                let plan = crate::track::bus::plan_route(c.net, l, r, r.built);
                let resolved = crate::track::bus::resolve_only(c.net, &plan, lo, &r.only);
                resolved
                    .into_iter()
                    .filter_map(|(s, k)| plan.stops.iter().position(|p| p.id == s).map(|j| (j, k)))
                    .collect()
            } else {
                if lo.is_empty() {
                    return None;
                }
                let st = c.net.line_stops(l);
                lo.iter().filter_map(|&(s, k)| st.iter().position(|&x| x == s).map(|j| (j, k))).collect()
            };
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if only2.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(only2.len() as u64);
    for (i, v) in only2 {
        w.u(i as u64);
        w.u(v.len() as u64);
        for (j, k) in v {
            w.u(j as u64);
            w.u(k as u64);
        }
    }
}

pub(crate) fn read_lbo2(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let m = r.u()?;
        let bus_stops: Option<Vec<(Option<u32>, [f64; 2])>> = (i < c.n_lines)
            .then(|| {
                c.net.line_bus[i].as_ref().map(|route| {
                    crate::track::bus::plan_route(c.net, i as u32, route, route.built)
                        .stops
                        .iter()
                        .map(|s| (s.station, [quant(s.x), quant(s.y)]))
                        .collect()
                })
            })
            .flatten();
        for _ in 0..m {
            let (j, k) = (r.ux()?, r.u()?);
            if i >= c.n_lines || c.net.line_ferry[i].is_some() || !u8::try_from(k).is_ok_and(crate::track::net::only_valid) {
                continue;
            }
            if let Some(stops) = bus_stops.as_ref() {
                if let Some(&(station, pt)) = stops.get(j) {
                    if let Some(s) = station {
                        if !c.net.line_only[i].iter().any(|x| x.0 == s) {
                            c.net.line_only[i].push((s, k as u8));
                        }
                    } else if let Some(b) = c.net.line_bus[i].as_mut() {
                        if !b.only.iter().any(|x| x.0 == pt) {
                            b.only.push((pt, k as u8));
                        }
                    }
                }
            } else if let Some(&s) = c.net.line_stops(i as u32).get(j) {
                if !c.net.line_only[i].iter().any(|x| x.0 == s) {
                    c.net.line_only[i].push((s, k as u8));
                }
            }
        }
    }
    Ok(())
}

// --- LEX1 ---

pub(crate) fn write_lex1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let daily: Vec<(usize, &crate::track::daily::DailySchedule)> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| daily_saveable(c.net, l))
        .filter_map(|(i, &l)| c.net.daily_of(l as usize).map(|d| (i, d.as_ref())))
        .collect();
    if daily.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(daily.len() as u64);
    for (i, d) in daily {
        w.u(i as u64);
        w.u(d.has_weekend() as u64 | (d.marks[WEEKDAYS].even as u64) << 1 | (d.marks[WEEKEND].even as u64) << 2);
        for run in 0..2 {
            w.u(d.deps[run].len() as u64);
            for &s in &d.deps[run] {
                w.u(s as u64);
            }
        }
        if let Some(we) = &d.weekend {
            for run in 0..2 {
                w.u(we[run].len() as u64);
                for &s in &we[run] {
                    w.u(s as u64);
                }
            }
        }
    }
}

pub(crate) fn read_lex1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let flags = r.u()?;
        if flags & !7 != 0 {
            c.unknown += 1;
        }
        let mut deps = [vec![], vec![]];
        for run in &mut deps {
            let n = r.ux()?;
            run.reserve(n.min(crate::track::daily::MAX_DAILY_DEPS));
            for _ in 0..n {
                run.push((r.u()? % 86400) as u32);
            }
        }
        let weekend = if (flags & 1) != 0 {
            let mut we = [vec![], vec![]];
            for run in &mut we {
                let n = r.ux()?;
                run.reserve(n.min(crate::track::daily::MAX_DAILY_DEPS));
                for _ in 0..n {
                    run.push((r.u()? % 86400) as u32);
                }
            }
            Some(we)
        } else {
            None
        };
        if i < c.n_lines && daily_saveable(c.net, i as u32) {
            let mut d = crate::track::daily::DailySchedule { deps, weekend, ..Default::default() };
            d.marks[WEEKDAYS].even = flags & 2 != 0;
            d.marks[WEEKEND].even = flags & 4 != 0;
            d.normalize(false);
            c.net.set_daily(i, Some(std::rc::Rc::new(d)));
        }
    }
    Ok(())
}

// --- LRW2 ---

pub(crate) fn write_lrw2(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let back_vias: Vec<(usize, Vec<[u64; 4]>)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            if !c.net.line_vias(l).iter().any(|v| v.run == 1) {
                return None;
            }
            let back_stops: Vec<u32> = c.net.line_back[l as usize]
                .as_ref()
                .map(|b| b.stops.clone())
                .unwrap_or_else(|| c.net.line_stops(l).iter().rev().copied().collect());
            let v: Vec<[u64; 4]> = c
                .net
                .line_vias(l)
                .iter()
                .filter(|v| v.run == 1)
                .filter_map(|v| {
                    let e = c.edge_id.get(v.piece as usize).copied().filter(|&e| e != u32::MAX && c.net.edge_ok(v.piece))?;
                    let slot = c.net.edge_recs[v.piece as usize].slot_of(v.key)?;
                    let idx = v.hop_idx as usize;
                    // `back_stops` and run 1's own stops have matching length and positions even when `line_back` is `None`
                    // and a return stop uses a picked stand-in station (`M` vs `S`), so write `idx` by position
                    // whenever it is in range and keep the pair search only as an out-of-range fallback.
                    let k = if idx + 1 < back_stops.len() {
                        idx
                    } else {
                        back_stops.windows(2).position(|win| (win[0], win[1]) == v.hop)?
                    };
                    Some([e as u64, slot as u64, (v.s.max(0.0) * 10.0).round() as u64, k as u64])
                })
                .collect();
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if back_vias.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(back_vias.len() as u64);
    for (i, v) in back_vias {
        w.u(i as u64);
        w.u(v.len() as u64);
        for x in v {
            x.iter().for_each(|&n| w.u(n));
        }
    }
}

pub(crate) fn read_lrw2(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let rail = c.whole_rail(i);
        let back_stops: Vec<u32> = if rail {
            c.net.line_back[i]
                .as_ref()
                .map(|b| b.stops.clone())
                .unwrap_or_else(|| c.net.line_stops(i as u32).iter().rev().copied().collect())
        } else {
            vec![]
        };
        for _ in 0..r.u()? {
            let (e, slot, dm, k) = (r.ux()?, r.ux()?, r.u()?, r.ux()?);
            let hop = rail
                .then(|| k.checked_add(2).and_then(|end| back_stops.get(k..end)).map(|win| (win[0], win[1])))
                .flatten();
            let e = u32::try_from(e).ok().filter(|&e| c.net.edge_ok(e));
            let key = e.and_then(|e| c.net.edge_recs[e as usize].recs().get(slot).map(|t| t.key));
            match (hop, e.zip(key)) {
                (Some(hop), Some((piece, key))) => c.net.line_vias[i].push(super::super::super::vias::Via { piece, key, s: dm as f32 / 10.0, hop, hop_idx: k as u32, run: 1 }),
                _ => c.unknown += 1,
            }
        }
    }
    Ok(())
}
