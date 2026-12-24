//! Trailing blocks `LUI1` through `LFD1`, each writer paired with its reader.

use super::super::super::bus::{HandAt, HandStop};
use super::super::super::net::{EdgeData, GroupLook, Network, StationData, Weekend, DAY_UNKNOWN};
use super::super::super::params::*;
use super::super::{one_way_default, saved_stops, OLD_BUS_ROWS, R, W};
use super::{DecodeCtx, EncodeCtx};

// --- LUI1 ---

pub(crate) fn write_lui1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.tag(tag);
    w.u(c.net.next_line_number as u64);
    w.u(c.lines.len() as u64);
    for &l in c.lines {
        w.s(&c.net.line_symbol[l as usize]);
    }
}

pub(crate) fn read_lui1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    c.net.next_line_number = (r.u32()?).max(1);
    if r.ux()? != c.n_lines {
        return Err("bad line UI extension".into());
    }
    for i in 0..c.n_lines {
        c.net.line_symbol[i] = r.s()?;
    }
    Ok(())
}

// --- LNK1 ---

pub(crate) fn write_lnk1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let links: Vec<[u32; 2]> = c.net.links_live().collect();
    if links.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(links.len() as u64);
    for [a, b] in links {
        w.u(c.node_id[a as usize] as u64);
        w.u(c.node_id[b as usize] as u64);
    }
}

pub(crate) fn read_lnk1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let (a, b) = (r.u32()?, r.u32()?);
        // a pair naming no station is dropped rather than refusing the whole save
        c.net.link(a, b);
    }
    Ok(())
}

// --- LAU1 ---

pub(crate) fn write_lau1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let autos: Vec<(usize, [u32; 3])> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| c.net.line_auto[l as usize].map(|a| (i, a)))
        .collect();
    if autos.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(autos.len() as u64);
    for (i, a) in autos {
        w.u(i as u64);
        for s in a {
            w.u(s as u64);
        }
    }
}

pub(crate) fn read_lau1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let auto = [r.u32()?, r.u32()?, r.u32()?];
        if i < c.n_lines && c.net.line_trains[i].is_some() {
            c.net.line_auto[i] = Some(auto);
        }
    }
    Ok(())
}

// --- LHS1 ---

pub(crate) fn write_lhs1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let fast: Vec<usize> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.line_fast[l as usize])
        .map(|(i, _)| i)
        .collect();
    w.indices(tag, &fast);
}

pub(crate) fn read_lhs1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    r.each_index(|i| {
        if i < c.n_lines {
            c.net.line_fast[i] = true;
        }
    })
}

// --- LBS1 / LBS2 ---

pub(crate) fn write_lbs2(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let buses: Vec<(usize, &super::super::super::bus::BusRoute)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| c.net.line_bus[l as usize].as_ref().map(|r| (i, r)))
        .collect();
    if buses.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(buses.len() as u64);
    for (i, r) in buses {
        w.u(i as u64);
        w.u(r.built as u64);
        w.u(r.points.len() as u64);
        let (mut px, mut py) = (0.0, 0.0);
        for (p, &k) in r.points.iter().zip(&r.kinds) {
            w.mm(p[0] - px);
            w.mm(p[1] - py);
            w.u(k as u64);
            (px, py) = (p[0], p[1]);
        }
    }
}

pub(crate) fn read_lbs1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    read_bus_block(r, c, tag, false)
}

pub(crate) fn read_lbs2(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    read_bus_block(r, c, tag, true)
}

fn read_bus_block(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4], with_kinds: bool) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let built = r.u()? != 0;
        let (mut px, mut py) = (0.0, 0.0);
        let (mut points, mut kinds) = (vec![], vec![]);
        for _ in 0..r.u()? {
            let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
            (px, py) = (x, y);
            points.push([x, y]);
            kinds.push(if with_kinds { r.u()? as u8 } else { super::super::super::bus::K_CORNER });
        }
        if i < c.n_lines {
            c.net.line_bus[i] = Some(super::super::super::bus::BusRoute::new(points, kinds, built));
        }
    }
    Ok(())
}

// --- LRT1 ---

pub(crate) fn write_lrt1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let rated: Vec<usize> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.line_trains[l as usize].is_some())
        .map(|(i, _)| i)
        .collect();
    if !(c.net.rates_settled && !rated.is_empty()) {
        return;
    }
    w.tag(tag);
    w.u(rated.len() as u64);
    for i in rated {
        w.u(i as u64);
        // T-3542: per row, each from its slot, as before slots: a line of three rows has no others
        for r in c.net.rows_of(c.net.line_tph[c.lines[i] as usize]) {
            w.u(r.to_bits() as u64);
        }
    }
    // T-3542: the rows' slots; the midday and afternoon slots' go in LPD1
    let kept: Vec<_> = c
        .net
        .settle_kept
        .iter()
        .filter(|k| ROW_SLOT.contains(&k.1) && c.line_id.get(k.0 as usize).is_some_and(|&i| i != u32::MAX))
        .collect();
    w.u(kept.len() as u64);
    for &(l, lev, rate, trip, trains) in kept {
        w.u(c.line_id[l as usize] as u64);
        w.u(SLOT_ROW[lev] as u64);
        w.u(rate as u64);
        w.u(trip);
        w.u(trains as u64);
    }
}

pub(crate) fn read_lrt1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let rates = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
        if i < c.n_lines && c.net.line_trains[i].is_some() {
            c.net.line_tph[i] = c.net.rows_in(rates, 0.0);
        }
    }
    for _ in 0..r.u()? {
        let (l, row, rate, trip, trains) = (r.u32()?, r.ux()?, r.u32()?, r.u()?, r.u32()?);
        if (l as usize) < c.n_lines && row < ROWS {
            let slot = c.net.row_slot(l as usize, row);
            c.net.settle_kept.push((l, slot, rate, trip, trains));
        }
    }
    c.net.settle_kept.sort_unstable();
    c.net.rates_settled = true;
    c.net.rates_from_save = true;
    Ok(())
}

// --- LGR1 ---

pub(crate) fn write_lgr1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let grouped: Vec<(usize, u32)> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.line_group[l as usize] != 0)
        .map(|(i, &l)| (i, c.net.line_group[l as usize]))
        .collect();
    if grouped.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(grouped.len() as u64);
    for &(i, g) in &grouped {
        w.u(i as u64);
        w.u(g as u64);
    }
    let mut names: Vec<(u32, &str)> = vec![];
    for &l in c.lines {
        let (g, s) = (c.net.line_group[l as usize], c.net.line_group_name[l as usize].as_str());
        if g != 0 && !s.is_empty() && !names.iter().any(|x| x.0 == g) {
            names.push((g, s));
        }
    }
    w.u(names.len() as u64);
    for (g, s) in names {
        w.u(g as u64);
        w.s(s);
    }
}

pub(crate) fn read_lgr1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let (i, g) = (r.ux()?, r.u32()?);
        if i < c.n_lines {
            c.net.line_group[i] = g;
        }
    }
    for _ in 0..r.u()? {
        let (g, s) = (r.u32()?, r.s()?);
        for i in 0..c.n_lines {
            if g != 0 && c.net.line_group[i] == g {
                c.net.line_group_name[i] = s.clone();
            }
        }
    }
    Ok(())
}

// --- LGL1 ---

pub(crate) fn write_lgl1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let mut looks: Vec<(u32, &GroupLook)> = vec![];
    for &l in c.lines {
        let (g, k) = (c.net.line_group[l as usize], &c.net.line_group_look[l as usize]);
        if g != 0 && *k != GroupLook::default() && !looks.iter().any(|x| x.0 == g) {
            looks.push((g, k));
        }
    }
    if looks.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(looks.len() as u64);
    for (g, k) in looks {
        w.u(g as u64);
        w.s(&k.symbol);
        w.u(k.colour.map_or(0, |c| c as u64 + 1));
    }
}

pub(crate) fn read_lgl1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let (g, symbol, col) = (r.u32()?, r.s()?, r.u()?);
        let look = GroupLook { symbol, colour: col.checked_sub(1).map(|c| (c as u32) & 0xff_ffff) };
        for i in 0..c.n_lines {
            if g != 0 && c.net.line_group[i] == g {
                c.net.line_group_look[i] = look.clone();
            }
        }
    }
    Ok(())
}

// --- LOR1 ---

pub(crate) fn write_lor1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let rank_of = |rank: &[u32], id: u32| rank.get(id as usize).copied().unwrap_or(0);
    let mut lo: Vec<(u32, usize)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| Some((rank_of(&c.net.line_rank, l), i)).filter(|x| x.0 > 0))
        .collect();
    let mut no: Vec<(u32, usize)> = c
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| Some((rank_of(&c.net.node_rank, k), i)).filter(|x| x.0 > 0))
        .collect();
    if lo.is_empty() && no.is_empty() {
        return;
    }
    lo.sort_unstable();
    no.sort_unstable();
    w.tag(tag);
    for v in [lo, no] {
        w.u(v.len() as u64);
        for (_, i) in v {
            w.u(i as u64);
        }
    }
}

pub(crate) fn read_lor1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for kind in 0..2 {
        let len = if kind == 0 { c.n_lines } else { c.net.node_count() };
        let mut rank = vec![0u32; len];
        for k in 0..r.u()? {
            let i = r.ux()?;
            if i < len && rank[i] == 0 {
                rank[i] = k as u32 + 1;
            }
        }
        if kind == 0 {
            c.net.line_rank = rank;
        } else {
            c.net.node_rank = rank;
        }
    }
    Ok(())
}

// --- LPH1 ---

pub(crate) fn write_lph1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let phased: Vec<(usize, [f32; ROWS])> = c
        .lines
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, c.net.rows_of(c.net.line_phase_of(l))))
        .filter(|x| x.1 != [0.0; ROWS])
        .collect();
    if phased.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(phased.len() as u64);
    for (i, p) in phased {
        w.u(i as u64);
        for x in p {
            w.u(x.to_bits() as u64);
        }
    }
}

pub(crate) fn read_lph1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    let mut phase = vec![[0.0f32; SLOTS]; c.n_lines];
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let p = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
        if i < c.n_lines {
            phase[i] = c.net.rows_in(p, 0.0);
        }
    }
    c.net.line_phase = phase;
    c.net.phases_placed = true;
    Ok(())
}

// --- LSP1 ---

pub(crate) fn write_lsp1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let split: Vec<(usize, [f32; ROWS])> = c
        .lines
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, c.net.rows_of(c.net.line_split_of(l))))
        .filter(|x| x.1 != [0.5; ROWS])
        .collect();
    if split.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(split.len() as u64);
    for (i, p) in split {
        w.u(i as u64);
        for x in p {
            w.u(x.to_bits() as u64);
        }
    }
}

pub(crate) fn read_lsp1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    let mut split = vec![[0.5f32; SLOTS]; c.n_lines];
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let p = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
        if i < c.n_lines {
            split[i] = c.net.rows_in(p, 0.5);
        }
    }
    c.net.line_split = split;
    Ok(())
}

// --- LFR1 / LFR2 / LFR3 ---

pub(crate) fn write_lfr3(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let ports: Vec<(usize, [f64; 2])> = c
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, &n)| c.net.station_berth(n).filter(|_| c.net.is_station(n)).map(|b| (i, b)))
        .collect();
    let ferries: Vec<(usize, &super::super::super::ferry::FerryRoute)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| c.net.line_ferry[l as usize].as_ref().map(|r| (i, r)))
        .collect();
    if ports.is_empty() && ferries.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(ports.len() as u64);
    for (i, b) in ports {
        let n = c.nodes[i] as usize;
        w.u(i as u64);
        w.mm(b[0] - c.net.node_x[n]);
        w.mm(b[1] - c.net.node_y[n]);
    }
    w.u(ferries.len() as u64);
    for (i, r) in ferries {
        w.u(i as u64);
        w.u(r.built as u64);
        w.u(r.points.len() as u64);
        let (mut px, mut py) = (0.0, 0.0);
        for ((p, &k), &v) in r.points.iter().zip(&r.kinds).zip(&r.v) {
            w.mm(p[0] - px);
            w.mm(p[1] - py);
            w.u(k as u64);
            w.u(super::super::super::ferry::v_mm(v));
            (px, py) = (p[0], p[1]);
        }
    }
}

pub(crate) fn read_lfr(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    let from = tag[3];
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let (dx, dy) = (r.mm()?, r.mm()?);
        if i < c.net.node_count() && c.net.is_station(i as u32) {
            let b = [quant(c.net.node_x[i] + dx), quant(c.net.node_y[i] + dy)];
            let d = StationData { berth: Some(b), ..c.net.station_data(i as u32).unwrap() };
            c.net.set_station(i as u32, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let built = r.u()? != 0;
        let (mut px, mut py) = (0.0, 0.0);
        let (mut points, mut kinds, mut v) = (vec![], vec![], vec![]);
        for _ in 0..r.u()? {
            let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
            (px, py) = (x, y);
            points.push([x, y]);
            kinds.push(r.u()? as u8);
            let mps = r.u()? as f64 / 1000.0;
            v.push(match from {
                b'1' => super::super::super::ferry::v_from_lfr1(mps),
                b'2' => super::super::super::ferry::v_from_lfr2(mps),
                _ => mps,
            });
        }
        if i < c.n_lines {
            c.net.line_ferry[i] = Some(super::super::super::ferry::FerryRoute::new(points, kinds, v, built));
        }
    }
    Ok(())
}

// --- BLD1 ---

pub(crate) fn write_bld1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let halls: Vec<&super::super::super::building::Building> = c.net.buildings.iter().flatten().collect();
    if halls.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(halls.len() as u64);
    for b in halls {
        w.s(&b.name);
        w.u(b.corners.len() as u64);
        let (mut px, mut py) = (0.0, 0.0);
        for p in &b.corners {
            w.mm(p[0] - px);
            w.mm(p[1] - py);
            (px, py) = (p[0], p[1]);
        }
    }
}

pub(crate) fn read_bld1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let name = r.s()?;
        let (mut px, mut py) = (0.0, 0.0);
        let mut corners = vec![];
        for _ in 0..r.u()? {
            let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
            (px, py) = (x, y);
            corners.push([x, y]);
        }
        c.net.buildings.push(Some(super::super::super::building::Building { name, corners }));
    }
    Ok(())
}

// --- LBD1 ---

/// T-2871: the days of an `LBD1` block, one list per kind; None if a list is not the length this
/// network has, or a day is outside what a build could have written.
fn read_days(r: &mut R, n: [usize; 3]) -> Option<[Vec<u32>; 3]> {
    let mut out: [Vec<u32>; 3] = [vec![], vec![], vec![]];
    for (list, &n) in out.iter_mut().zip(&n) {
        if r.u().ok()? as usize != n {
            return None;
        }
        let mut prev = 0i64;
        for _ in 0..n {
            prev = prev.checked_add(r.i().ok()?)?;
            if !(DAY_UNKNOWN as i64..u32::MAX as i64).contains(&prev) {
                return None;
            }
            list.push(prev as u32);
        }
    }
    Some(out)
}

pub(crate) fn write_lbd1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let stations: Vec<u32> = c
        .nodes
        .iter()
        .filter(|&&n| c.net.is_station(n) && c.net.station_built(n))
        .map(|&n| c.net.station_day(n))
        .collect();
    let built_edges: Vec<u32> = c
        .edges
        .iter()
        .filter(|&&e| c.net.edge_built[e as usize])
        .map(|&e| c.net.edge_day[e as usize])
        .collect();
    let built_lines: Vec<u32> = c
        .lines
        .iter()
        .filter(|&&l| c.net.route_built(l))
        .map(|&l| c.net.line_day[l as usize])
        .collect();
    if !stations.iter().chain(&built_edges).chain(&built_lines).any(|&d| d > DAY_UNKNOWN) {
        return;
    }
    w.tag(tag);
    for list in [&stations, &built_edges, &built_lines] {
        w.u(list.len() as u64);
        let mut prev = 0i64;
        for &d in list {
            w.i(d as i64 - prev);
            prev = d as i64;
        }
    }
}

pub(crate) fn read_lbd1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    // a line is dated when decoded, before the blocks that make it a bus or ferry line: a planned
    // route has no day yet
    for l in 0..c.n_lines as u32 {
        if !c.net.route_built(l) {
            c.net.line_day[l as usize] = 0;
        }
    }
    if !r.take_tag(tag) {
        return Ok(());
    }
    let stations: Vec<usize> = (0..c.n_nodes)
        .filter(|&n| c.net.is_station(n as u32) && c.net.station_built(n as u32))
        .collect();
    let built_edges: Vec<usize> = (0..c.n_edges).filter(|&e| c.net.edge_built[e]).collect();
    let built_lines: Vec<usize> = (0..c.n_lines).filter(|&l| c.net.route_built(l as u32)).collect();
    // a damaged block costs only the days, never the game: it is dropped with the bytes after it
    match read_days(r, [stations.len(), built_edges.len(), built_lines.len()]) {
        Some([st, ed, li]) => {
            for (n, d) in stations.into_iter().zip(st) {
                c.net.station_mut(n as u32).unwrap().day = d;
            }
            for (e, d) in built_edges.into_iter().zip(ed) {
                c.net.edge_day[e] = d;
            }
            for (l, d) in built_lines.into_iter().zip(li) {
                c.net.line_day[l] = d;
            }
        }
        None => r.skip_rest(),
    }
    Ok(())
}

// --- LBP1 ---

pub(crate) fn write_lbp1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let spaced: Vec<(usize, u32)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| c.net.line_bus[l as usize].as_ref().filter(|r| r.spacing > 0).map(|r| (i, r.spacing)))
        .collect();
    if spaced.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(spaced.len() as u64);
    for (i, m) in spaced {
        w.u(i as u64);
        w.u(m as u64);
    }
}

pub(crate) fn read_lbp1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let (i, m) = (r.ux()?, r.u()?);
        if let Some(Some(b)) = c.net.line_bus.get_mut(i) {
            b.spacing = super::super::super::bus::spacing_from(m as f64);
        }
    }
    Ok(())
}

// --- LHO1 (read-only) ---

pub(crate) fn read_lho1(r: &mut R, _c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    r.each_index(|_| {})
}

// --- LMN1 (read-only) ---

pub(crate) fn read_lmn1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    r.each_index(|i| {
        if i < c.n_lines && c.net.line_bus[i].is_none() && c.net.line_ferry[i].is_none() {
            c.manual.push(i as u32);
        }
    })
}

// --- LBH1 ---

pub(crate) fn write_lbh1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let by_hand: Vec<(usize, &[HandStop])> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| c.net.line_bus[l as usize].as_ref().and_then(|r| r.hand.as_deref()).map(|h| (i, h)))
        .collect();
    if by_hand.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(by_hand.len() as u64);
    for (i, stops) in by_hand {
        w.u(i as u64);
        w.u(stops.len() as u64);
        let (mut px, mut py) = (0.0, 0.0);
        for HandStop { p, .. } in stops {
            w.mm(p[0] - px);
            w.mm(p[1] - py);
            (px, py) = (p[0], p[1]);
        }
    }
}

pub(crate) fn read_lbh1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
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
            stops.push(HandStop { p: [x, y], at: HandAt::Near });
        }
        if let Some(Some(b)) = c.net.line_bus.get_mut(i) {
            b.hand = Some(stops);
        }
    }
    Ok(())
}

// --- LOW1 ---

pub(crate) fn write_low1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let flipped: Vec<usize> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.line_one_way[l as usize] != one_way_default(c.net, l as usize))
        .map(|(i, _)| i)
        .collect();
    w.indices(tag, &flipped);
}

pub(crate) fn read_low1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    // T-2981: each line its mode's way round, then the ones the block lists the other way
    for i in 0..c.n_lines {
        c.net.line_one_way[i] = one_way_default(c.net, i);
    }
    if !r.take_tag(tag) {
        return Ok(());
    }
    r.each_index(|i| {
        if i < c.n_lines {
            c.net.line_one_way[i] = !c.net.line_one_way[i];
        }
    })
}

// --- LSL1 ---

pub(crate) fn write_lsl1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let limited: Vec<(usize, u16)> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.line_limit[l as usize] > 0)
        .map(|(i, &l)| (i, c.net.line_limit[l as usize]))
        .collect();
    if limited.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(limited.len() as u64);
    for (i, v) in limited {
        w.u(i as u64);
        w.u(v as u64);
    }
}

pub(crate) fn read_lsl1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let v = r.u()?;
        if i < c.n_lines {
            c.net.line_limit[i] = v.min(u16::MAX as u64) as u16;
        }
    }
    Ok(())
}

// --- LPC1 ---

pub(crate) fn write_lpc1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let paced: Vec<(usize, [f32; ROWS])> = c
        .lines
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, c.net.rows_of(c.net.line_pace_of(l))))
        .filter(|(_, p)| p.iter().any(|&x| x != 0.0))
        .collect();
    if !(c.net.rates_settled && c.lines.iter().any(|&l| c.net.line_trains[l as usize].is_some()) && !paced.is_empty()) {
        return;
    }
    w.tag(tag);
    w.u(paced.len() as u64);
    for (i, p) in paced {
        w.u(i as u64);
        for x in p {
            w.u(x.to_bits() as u64);
        }
    }
}

pub(crate) fn read_lpc1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    let mut pace = vec![[0.0f32; SLOTS]; c.n_lines];
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let p = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
        if i < c.n_lines {
            pace[i] = c.net.rows_in(p, 0.0);
        }
    }
    c.net.line_pace = pace;
    c.net.pace_from_save = c.net.rates_from_save;
    Ok(())
}

// --- LTW1 (read-only) ---

pub(crate) fn read_ltw1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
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
        let i = r.ux()?;
        let kind = r.u()?;
        match kind {
            1 | 2 => {
                if i < c.n_lines {
                    c.ltw_counts[i] = kind as u8;
                }
            }
            3 => {
                let p = r.u32()?;
                if i < c.n_lines && (p as usize) < c.n_lines && i != p as usize {
                    c.ltw_parent[i] = Some((p, 1));
                    c.ltw1_twins.push(i);
                }
            }
            _ => return Err(format!("LTW1: kind {kind}")),
        }
    }
    Ok(())
}

// --- LPS1 ---

pub(crate) fn write_lps1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let limited: Vec<(usize, u16)> = c
        .edges
        .iter()
        .enumerate()
        .filter(|(_, &e)| c.net.edge_limit[e as usize] > 0)
        .map(|(i, &e)| (i, c.net.edge_limit[e as usize]))
        .collect();
    if limited.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(limited.len() as u64);
    for (i, v) in limited {
        w.u(i as u64);
        w.u(v as u64);
    }
}

pub(crate) fn read_lps1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let v = r.u()?;
        if i < c.n_edges {
            if let Some(d) = c.net.edge_data(i as u32) {
                c.net
                    .set_edge(i as u32, Some(EdgeData { limit: v.min(u16::MAX as u64) as u16, ..d }))
                    .map_err(|e| format!("{e:?}"))?;
            }
        }
    }
    Ok(())
}

// --- LWE1 ---

pub(crate) fn write_lwe1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let weekend: Vec<(usize, Weekend)> = c
        .lines
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, c.net.line_weekend[l as usize]))
        .filter(|x| x.1 != Weekend::default())
        .collect();
    if weekend.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(weekend.len() as u64);
    for (i, x) in weekend {
        w.u(i as u64);
        w.u(x.share as u64);
        // 1: counts; 2: counts and the headways stepped to (T-3557)
        let hw = x.counts.is_some() && x.headways != [0; 3];
        w.u(if hw { 2 } else { x.counts.is_some() as u64 });
        if let Some(cnt) = x.counts {
            for v in cnt {
                w.u(v as u64);
            }
        }
        if hw {
            for v in x.headways {
                w.u(v as u64);
            }
        }
    }
    // the settled rates to the bit, so a load runs the same weekend trains
    let solved = c.net.rates_settled && c.net.rest_solved;
    w.u(solved as u64);
    if solved {
        let rated: Vec<usize> = c
            .lines
            .iter()
            .enumerate()
            .filter(|(_, &l)| c.net.line_trains[l as usize].is_some())
            .map(|(i, _)| i)
            .collect();
        w.u(rated.len() as u64);
        for &i in &rated {
            w.u(i as u64);
            for r in c.net.rows_of(c.net.line_tph_rest[c.lines[i] as usize]) {
                w.u(r.to_bits() as u64);
            }
        }
        let kept: Vec<_> = c
            .net
            .settle_kept_rest
            .iter()
            .filter(|x| ROW_SLOT.contains(&x.1) && c.line_id.get(x.0 as usize).is_some_and(|&i| i != u32::MAX))
            .collect();
        w.u(kept.len() as u64);
        for &(l, lev, rate, trip, trains) in kept {
            w.u(c.line_id[l as usize] as u64);
            w.u(SLOT_ROW[lev] as u64);
            w.u(rate as u64);
            w.u(trip);
            w.u(trains as u64);
        }
    }
}

pub(crate) fn read_lwe1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let share = r.u()?.min(u16::MAX as u64) as u16;
        let flag = r.u()?;
        let counts = if flag == 1 || flag == 2 {
            let mut cnt = [0u32; 3];
            for v in cnt.iter_mut() {
                *v = r.u()?.min(u32::MAX as u64) as u32;
            }
            Some(cnt)
        } else {
            None
        };
        let mut headways = [0u32; 3];
        if flag == 2 {
            for v in headways.iter_mut() {
                *v = r.u()?.min(u32::MAX as u64) as u32;
            }
        }
        if i < c.n_lines {
            c.net.line_weekend[i] = Weekend { share, counts, headways };
        }
    }
    if r.u()? == 1 {
        // only lines with trains have rates written; one without runs its weekday rates
        for i in 0..c.n_lines {
            c.net.line_tph_rest[i] = c.net.line_tph[i];
        }
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let rates = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
            if i < c.n_lines {
                c.net.line_tph_rest[i] = c.net.rows_in(rates, 0.0);
            }
        }
        for _ in 0..r.u()? {
            let (l, row, rate, trip, trains) = (r.u32()?, r.ux()?, r.u32()?, r.u()?, r.u32()?);
            if (l as usize) < c.n_lines && row < ROWS {
                let slot = c.net.row_slot(l as usize, row);
                c.net.settle_kept_rest.push((l, slot, rate, trip, trains));
            }
        }
        c.net.settle_kept_rest.sort_unstable();
        c.net.rest_solved = true;
    }
    Ok(())
}

// --- LOS1 ---

pub(crate) fn write_los1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let ones: Vec<(usize, Vec<(usize, u8)>)> = c
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            let st = c.net.line_stops(l);
            let line_ones = &saved_stops(c.net, l).ones;
            let v: Vec<(usize, u8)> = line_ones
                .iter()
                .filter_map(|&(s, side)| st.iter().position(|&x| x == s).map(|j| (j, side)))
                .collect();
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if ones.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(ones.len() as u64);
    for (i, v) in ones {
        w.u(i as u64);
        w.u(v.len() as u64);
        for (j, side) in v {
            w.u(j as u64);
            w.u(side.min(2) as u64);
        }
    }
}

pub(crate) fn read_los1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        for _ in 0..r.u()? {
            let (j, raw_side) = (r.ux()?, r.u()?);
            let side = if raw_side < 2 { raw_side as u8 } else { crate::track::net::ONE_UNSETTLED };
            if i < c.n_lines && c.net.line_bus[i].is_none() && c.net.line_ferry[i].is_none() {
                if let Some(&s) = c.net.line_stops(i as u32).get(j) {
                    let ones = &mut c.net.load_table.lines[i].ones;
                    if !ones.iter().any(|x| x.0 == s) {
                        ones.push((s, side));
                    }
                }
            }
        }
    }
    Ok(())
}

// --- LPD1 ---

/// T-3767: a save from before bus and ferry lines followed the game's rows and hours (`OLD_BUS_ROWS`): each
/// following the game's, in a game of other rows or hours, takes three rows and the default hours as its own.
fn pin_old_buses(net: &mut Network, n_lines: usize) {
    for i in 0..n_lines {
        if (net.line_bus[i].is_none() && net.line_ferry[i].is_none()) || net.line_rows[i] != 0 {
            continue;
        }
        net.line_rows[i] = ROWS_MIN as u8;
        net.line_x[i].hours = CUTS_DEFAULT;
    }
}

pub(crate) fn write_lpd1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let own: Vec<(usize, u8)> = c
        .lines
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, c.net.line_rows[l as usize]))
        .filter(|x| x.1 != 0)
        .collect();
    if !(c.net.rows_default as usize != ROWS_MIN || !own.is_empty() || c.net.period_slot() != PERIOD_SLOT_3) {
        return;
    }
    w.tag(tag);
    w.u(c.net.rows_default as u64);
    w.u(own.len() as u64);
    for (i, r) in own {
        w.u(i as u64);
        w.u(r as u64);
    }
    // the midday and afternoon rows of the lines that set them
    let more: Vec<usize> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.rows(l as usize) > ROWS_MIN)
        .map(|(i, _)| i)
        .collect();
    w.u(more.len() as u64);
    for &i in &more {
        let x = c.net.line_x[c.lines[i] as usize];
        w.u(i as u64);
        for v in x.trains.into_iter().chain(x.auto).chain(x.weekend_counts).chain(x.weekend_headways) {
            w.u(v as u64);
        }
    }
    // the midday and afternoon slots worked out (bit 0 midday, bit 1 afternoon), then per line
    // their phases, splits and pacing, and the settled rates and kept lines as LRT1 and LWE1 give
    // the three rows', each with its slot
    let extra: Vec<usize> = [1, 2].into_iter().filter(|&s| c.net.slot_worked(s)).collect();
    w.u(extra.iter().map(|&s| 1u64 << (s - 1)).sum());
    if !extra.is_empty() {
        w.u(c.lines.len() as u64);
        for &l in c.lines {
            let (p, s, pc) = (c.net.line_phase_of(l), c.net.line_split_of(l), c.net.line_pace_of(l));
            for &k in &extra {
                for v in [p[k], s[k], pc[k]] {
                    w.u(v.to_bits() as u64);
                }
            }
        }
        let rated: Vec<usize> = c
            .lines
            .iter()
            .enumerate()
            .filter(|(_, &l)| c.net.line_trains[l as usize].is_some())
            .map(|(i, _)| i)
            .collect();
        let days: Vec<(&Vec<[f32; SLOTS]>, &Vec<(u32, usize, u32, u64, u32)>)> = [
            (c.net.rates_settled, &c.net.line_tph, &c.net.settle_kept),
            (c.net.rates_settled && c.net.rest_solved, &c.net.line_tph_rest, &c.net.settle_kept_rest),
        ]
        .into_iter()
        .filter(|x| x.0)
        .map(|x| (x.1, x.2))
        .collect();
        w.u(days.len() as u64);
        for (rates, kept) in days {
            w.u(rated.len() as u64);
            for &i in &rated {
                w.u(i as u64);
                for &k in &extra {
                    w.u(rates[c.lines[i] as usize][k].to_bits() as u64);
                }
            }
            let kept: Vec<_> = kept
                .iter()
                .filter(|k| extra.contains(&k.1) && c.line_id.get(k.0 as usize).is_some_and(|&i| i != u32::MAX))
                .collect();
            w.u(kept.len() as u64);
            for &&(l, lev, rate, trip, trains) in &kept {
                w.u(c.line_id[l as usize] as u64);
                w.u(lev as u64);
                w.u(rate as u64);
                w.u(trip);
                w.u(trains as u64);
            }
        }
    }
}

pub(crate) fn read_lpd1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    let rows = |v: u64| (v as usize).clamp(ROWS_MIN, ROWS_MAX) as u8;
    c.net.rows_default = rows(r.u()?);
    for _ in 0..r.u()? {
        let (i, v) = (r.ux()?, r.u()?);
        if i < c.n_lines {
            c.net.line_rows[i] = if v == 0 { 0 } else { rows(v) };
        }
    }
    if c.level <= OLD_BUS_ROWS && c.net.rows_default as usize != ROWS_MIN {
        pin_old_buses(c.net, c.n_lines);
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let mut v = [0u32; 8];
        for x in v.iter_mut() {
            *x = r.u()?.min(u32::MAX as u64) as u32;
        }
        if i < c.n_lines {
            let x = &mut c.net.line_x[i];
            (x.trains, x.auto, x.weekend_counts, x.weekend_headways) = ([v[0], v[1]], [v[2], v[3]], [v[4], v[5]], [v[6], v[7]]);
        }
    }
    let old = c.net.period_slot();
    if c.net.refresh_slots() {
        c.net.seed_slots(old);
    }
    let mask = r.u()?;
    let extra: Vec<usize> = [1, 2].into_iter().filter(|&s| mask >> (s - 1) & 1 == 1).collect();
    if extra.is_empty() {
        return Ok(());
    }
    let bits = |r: &mut R| -> Result<f32, String> { Ok(f32::from_bits(r.u32()?)) };
    let n = r.ux()?;
    for i in 0..n {
        for &k in &extra {
            let (p, s, pc) = (bits(r)?, bits(r)?, bits(r)?);
            // a slot this build does not work out (it reads the lines' rows otherwise) is left as made
            if i < c.n_lines && c.net.slot_worked(k) {
                c.net.line_phase.resize(c.net.line_phase.len().max(i + 1), [0.0; SLOTS]);
                c.net.line_split.resize(c.net.line_split.len().max(i + 1), [0.5; SLOTS]);
                c.net.line_pace.resize(c.net.line_pace.len().max(i + 1), [0.0; SLOTS]);
                (c.net.line_phase[i][k], c.net.line_split[i][k], c.net.line_pace[i][k]) = (p, s, pc);
            }
        }
    }
    for day in 0..r.u()? {
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for &k in &extra {
                let v = bits(r)?;
                if i < c.n_lines && c.net.slot_worked(k) {
                    if day == 0 {
                        c.net.line_tph[i][k] = v;
                    } else {
                        c.net.line_tph_rest[i][k] = v;
                    }
                }
            }
        }
        // the kept lines seeded into these slots give way to the saved ones
        (if day == 0 { &mut c.net.settle_kept } else { &mut c.net.settle_kept_rest }).retain(|x| !extra.contains(&x.1));
        for _ in 0..r.u()? {
            let (l, lev, rate, trip, trains) = (r.u32()?, r.ux()?, r.u32()?, r.u()?, r.u32()?);
            if (l as usize) < c.n_lines && extra.contains(&lev) && c.net.slot_worked(lev) {
                (if day == 0 { &mut c.net.settle_kept } else { &mut c.net.settle_kept_rest }).push((l, lev, rate, trip, trains));
            }
        }
    }
    c.net.settle_kept.sort_unstable();
    c.net.settle_kept_rest.sort_unstable();
    Ok(())
}

// --- LHR1 ---

pub(crate) fn write_lhr1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let own: Vec<(usize, Cuts)> = c
        .lines
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, c.net.line_x[l as usize].hours))
        .filter(|x| x.1 != [0; 5])
        .collect();
    if !(c.net.hours_default != CUTS_DEFAULT || !own.is_empty()) {
        return;
    }
    w.tag(tag);
    for h in c.net.hours_default {
        w.u(h as u64);
    }
    w.u(own.len() as u64);
    for (i, cuts) in own {
        w.u(i as u64);
        for h in cuts {
            w.u(h as u64);
        }
    }
}

pub(crate) fn read_lhr1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    let mut cuts = || -> Result<Cuts, String> {
        let mut out = [0u8; 5];
        for x in out.iter_mut() {
            *x = r.u()?.min(255) as u8;
        }
        Ok(out)
    };
    let game = cuts()?;
    if cuts_ok(game) {
        c.net.hours_default = game;
    }
    let n = r.u()?;
    for _ in 0..n {
        let i = r.ux()?;
        let mut h = [0u8; 5];
        for x in h.iter_mut() {
            *x = r.u()?.min(255) as u8;
        }
        if i < c.n_lines && cuts_ok(h) {
            c.net.line_x[i].hours = h;
        }
    }
    if c.level <= OLD_BUS_ROWS && c.net.hours_default != CUTS_DEFAULT {
        pin_old_buses(c.net, c.n_lines);
    }
    c.net.refresh_mix();
    Ok(())
}

// --- LFZ1 ---

pub(crate) fn write_lfz1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let zoned: Vec<(usize, u32)> = c
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, &n)| c.net.is_station(n))
        .map(|(i, &n)| (i, c.net.station_fare(n)))
        .filter(|x| x.1 != 0)
        .collect();
    if zoned.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(zoned.len() as u64);
    for (i, code) in zoned {
        w.u(i as u64);
        w.u(code as u64);
    }
}

pub(crate) fn read_lfz1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let (i, code) = (r.ux()?, r.u()?);
        if i < c.net.node_count() && c.net.is_station(i as u32) && code <= u32::MAX as u64 {
            c.net.station_mut(i as u32).unwrap().fare = code as u32;
        }
    }
    Ok(())
}

// --- LSN1 ---

pub(crate) fn write_lsn1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let apart: Vec<(usize, &str)> = c
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, &n)| c.net.is_station(n) && !c.net.station_own(n).is_empty())
        .map(|(i, &n)| (i, c.net.station_own(n)))
        .collect();
    if apart.is_empty() {
        return;
    }
    w.tag(tag);
    w.u(apart.len() as u64);
    for (i, s) in apart {
        w.u(i as u64);
        w.s(s);
    }
}

pub(crate) fn read_lsn1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    for _ in 0..r.u()? {
        let (i, s) = (r.ux()?, r.s()?);
        if i < c.net.node_count() && c.net.is_station(i as u32) && !s.is_empty() {
            c.net.station_mut(i as u32).unwrap().own = s;
        }
    }
    Ok(())
}

// --- LFD1 ---

pub(crate) fn write_lfd1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let dist: Vec<usize> = c
        .lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| c.net.line_fare_dist[l as usize])
        .map(|(i, _)| i)
        .collect();
    w.indices(tag, &dist);
}

pub(crate) fn read_lfd1(r: &mut R, c: &mut DecodeCtx, tag: &[u8; 4]) -> Result<(), String> {
    if !r.take_tag(tag) {
        return Ok(());
    }
    r.each_index(|i| {
        if i < c.n_lines {
            c.net.line_fare_dist[i] = true;
        }
    })
}
