//! Trailing blocks `LUI1` through `LFD1`, each writer paired with its reader.

use super::super::super::bus::{self, BusRoute, HandAt, HandStop};
use super::super::super::ferry::{self, FerryRoute};
use super::super::super::frame::{self, fold};
use super::super::super::net::{GroupLook, Network, StationData, Weekend, DAY_UNKNOWN};
use super::super::super::params::*;
use super::super::{one_way_default, saved_stops, NEWER_FORMAT, OLD_BUS_ROWS, R, W};
use super::{picked, DecodeCtx, EncodeCtx};

// --- LUI1 ---

pub(crate) fn write_lui1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.tag(tag);
    w.u(c.net.next_line_number as u64);
    w.count(c.lines, |w, &l| w.s(&c.net.line_symbol[l as usize]));
}

pub(crate) fn read_lui1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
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
    w.list(tag, c.net.links_live(), |w, pair| w.all(pair.map(|n| c.node_id[n as usize])));
}

pub(crate) fn read_lnk1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (a, b) = (r.u32()?, r.u32()?);
        // a pair naming no station is dropped rather than refusing the whole save
        c.net.link(a, b);
    }
    Ok(())
}

// --- LAU1 ---

pub(crate) fn write_lau1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.list(tag, picked(c.lines, |l| c.net.line_auto[l as usize]), |w, (i, auto)| {
        w.u(i);
        w.all(auto);
    });
}

pub(crate) fn read_lau1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, auto) = (r.ux()?, r.array(R::u32)?);
        if i < c.n_lines && c.net.line_trains[i].is_some() {
            c.net.line_auto[i] = Some(auto);
        }
    }
    Ok(())
}

// --- LHS1 ---

pub(crate) fn write_lhs1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.marked(tag, c.lines, |l| c.net.line_pick[l as usize] == TrainType::HighSpeed);
}

pub(crate) fn read_lhs1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    r.each_index(|i| {
        if i < c.n_lines {
            c.net.line_pick[i] = TrainType::HighSpeed;
        }
    })
}

// --- LTY1 ---

pub(crate) fn write_lty1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.numbers(tag, c.lines, |l| match c.net.line_pick[l as usize] {
        TrainType::Metro => Some(1),
        TrainType::Intercity => Some(2),
        _ => None,
    });
}

pub(crate) fn read_lty1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let pick = match r.u()? {
            1 => TrainType::Metro,
            2 => TrainType::Intercity,
            _ => return Err(NEWER_FORMAT.into()),
        };
        if i < c.n_lines {
            c.net.line_pick[i] = pick;
        }
    }
    Ok(())
}

// --- LBS1 / LBS2 ---

pub(crate) fn write_lbs2(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.list(tag, picked(c.lines, |l| c.net.line_bus[l as usize].as_ref()), |w, (i, r)| {
        w.u(i);
        w.u(r.built as u64);
        let mut at = [0.0; 2];
        w.count(r.points.iter().zip(&r.kinds), |w, (&p, &k)| {
            w.step(&mut at, p);
            w.u(k as u64);
        });
    });
}

pub(crate) fn read_lbs<const KINDS: bool>(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, built) = (r.ux()?, r.u()? != 0);
        let mut at = [0.0; 2];
        let (mut points, mut kinds) = (vec![], vec![]);
        for _ in 0..r.u()? {
            points.push(r.step(&mut at)?);
            kinds.push(if KINDS { r.u()? as u8 } else { bus::K_CORNER });
        }
        if i < c.n_lines {
            c.net.line_bus[i] = Some(BusRoute::new(points, kinds, built));
        }
    }
    Ok(())
}

// --- LRT1 ---

/// A kind of day's settled rates: per line with trains its rate in each of `slots` to the bit, then the lines the settle
/// left circling in those slots, a slot written as `number` gives it.
fn put_rates(w: &mut W, c: &EncodeCtx, rest: bool, slots: &[usize], number: impl Fn(usize) -> usize) {
    let (rates, kept) = if rest { (&c.net.line_tph_rest, &c.net.settle_kept_rest) } else { (&c.net.line_tph, &c.net.settle_kept) };
    w.count(picked(c.lines, |l| c.net.line_trains[l as usize].map(|_| rates[l as usize])), |w, (i, rate)| {
        w.u(i);
        w.all(slots.iter().map(|&s| rate[s].to_bits()));
    });
    let kept = kept.iter().filter_map(|k| Some((c.line_id.get(k.0 as usize).copied().filter(|&i| i != u32::MAX && slots.contains(&k.1))?, k)));
    w.count(kept, |w, (i, &(_, slot, rate, trip, trains))| w.all([i as u64, number(slot) as u64, rate as u64, trip, trains as u64]));
}

/// `put_rates`'s kept lines; `slot` gives the slot a written number stands for, None where there is none.
fn read_kept(r: &mut R, c: &mut DecodeCtx, rest: bool, slot: impl Fn(&Network, usize) -> Option<usize>) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (l, number, rate, trip, trains) = (r.u32()?, r.ux()?, r.u32()?, r.u()?, r.u32()?);
        if let Some(s) = slot(c.net, number).filter(|_| (l as usize) < c.n_lines) {
            let kept = if rest { &mut c.net.settle_kept_rest } else { &mut c.net.settle_kept };
            kept.push((l, s, rate, trip, trains));
        }
    }
    Ok(())
}

pub(crate) fn write_lrt1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    if c.net.rates_settled && c.lines.iter().any(|&l| c.net.line_trains[l as usize].is_some()) {
        w.tag(tag);
        // T-3542: per row, each from its slot, as before slots: a line of three rows has no others, and the midday and
        // afternoon slots' go in LPD1
        put_rates(w, c, false, &ROW_SLOT, |s| SLOT_ROW[s]);
    }
}

pub(crate) fn read_lrt1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, rates) = (r.ux()?, r.array(R::bits)?);
        if i < c.n_lines && c.net.line_trains[i].is_some() {
            c.net.line_tph[i] = c.net.rows_in(rates, 0.0);
        }
    }
    read_kept(r, c, false, |_, row| ROW_SLOT.get(row).copied())?;
    c.net.settle_kept.sort_unstable();
    c.net.rates_settled = true;
    c.net.rates_from_save = true;
    Ok(())
}

// --- LGR1 ---

/// What `of` gives for each line group, from the first of its lines with any.
fn of_groups<T>(c: &EncodeCtx, of: impl Fn(usize) -> Option<T>) -> Vec<(u32, T)> {
    let mut out: Vec<(u32, T)> = vec![];
    for &l in c.lines {
        let g = c.net.line_group[l as usize];
        if g != 0 && !out.iter().any(|x| x.0 == g) {
            out.extend(of(l as usize).map(|v| (g, v)));
        }
    }
    out
}

pub(crate) fn write_lgr1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    if w.numbers(tag, c.lines, |l| Some(c.net.line_group[l as usize] as u64).filter(|&g| g != 0)) {
        let names = of_groups(c, |l| Some(&c.net.line_group_name[l]).filter(|s| !s.is_empty()));
        w.count(names, |w, (g, s)| {
            w.u(g as u64);
            w.s(s);
        });
    }
}

pub(crate) fn read_lgr1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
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
    let looks = of_groups(c, |l| Some(&c.net.line_group_look[l]).filter(|&k| *k != GroupLook::default()));
    w.list(tag, looks, |w, (g, look)| {
        w.u(g as u64);
        w.look(look);
    });
}

pub(crate) fn read_lgl1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (g, look) = (r.u32()?, r.look()?);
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
    let ranked = [(c.lines, &c.net.line_rank), (c.nodes, &c.net.node_rank)].map(|(ids, rank)| {
        let mut v: Vec<(u32, u64)> = picked(ids, |id| rank.get(id as usize).copied().filter(|&r| r > 0)).map(|(i, r)| (r, i)).collect();
        v.sort_unstable();
        v
    });
    if ranked.iter().any(|v| !v.is_empty()) {
        w.tag(tag);
        for v in ranked {
            w.count(v, |w, (_, i)| w.u(i));
        }
    }
}

pub(crate) fn read_lor1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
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

// --- LPH1 / LSP1 ---

/// The lines with a row's `of` other than `none`: per line its three rows' to the bit.
fn write_rows(w: &mut W, c: &EncodeCtx, tag: &[u8; 4], of: impl Fn(u32) -> [f32; SLOTS], none: f32) {
    w.list(tag, picked(c.lines, |l| Some(c.net.rows_of(of(l))).filter(|x| *x != [none; ROWS])), |w, (i, rows)| {
        w.u(i);
        w.all(rows.map(f32::to_bits));
    });
}

fn read_rows(r: &mut R, c: &DecodeCtx, none: f32) -> Result<Vec<[f32; SLOTS]>, String> {
    let mut out = vec![[none; SLOTS]; c.n_lines];
    for _ in 0..r.u()? {
        let (i, rows) = (r.ux()?, r.array(R::bits)?);
        if i < c.n_lines {
            out[i] = c.net.rows_in(rows, none);
        }
    }
    Ok(out)
}

pub(crate) fn write_lph1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    write_rows(w, c, tag, |l| c.net.line_phase_of(l), 0.0);
}

pub(crate) fn read_lph1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    c.net.line_phase = read_rows(r, c, 0.0)?;
    c.net.phases_placed = true;
    Ok(())
}

pub(crate) fn write_lsp1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    write_rows(w, c, tag, |l| c.net.line_split_of(l), 0.5);
}

pub(crate) fn read_lsp1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    c.net.line_split = read_rows(r, c, 0.5)?;
    Ok(())
}

// --- LFS1 ---

pub(crate) fn write_lfs1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let over = |l: u32| c.net.line_ferry[l as usize].as_ref().filter(|r| r.points.windows(2).any(|p| round_the_world(fold(p[0][0]), fold(p[1][0]))));
    w.list(tag, picked(c.lines, over), |w, (i, _)| w.u(i));
}

pub(crate) fn read_lfs1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    c.ferries_over_180 = r.list(|r| r.ux())?;
    Ok(())
}

/// Whether the plain way from one folded x to another is over half the world long.
fn round_the_world(a: f64, b: f64) -> bool {
    (b - a).abs() > frame::WORLD_W / 2.0
}

// --- LFR1 / LFR2 / LFR3 ---

pub(crate) fn write_lfr3(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let ports: Vec<_> = picked(c.nodes, |n| c.net.station_berth(n).filter(|_| c.net.is_station(n)).map(|b| (n as usize, b))).collect();
    let ferries: Vec<_> = picked(c.lines, |l| c.net.line_ferry[l as usize].as_ref()).collect();
    if ports.is_empty() && ferries.is_empty() {
        return;
    }
    w.tag(tag);
    w.count(ports, |w, (i, (n, b))| {
        w.u(i);
        w.mm(b[0] - c.net.node_x[n]);
        w.mm(b[1] - c.net.node_y[n]);
    });
    w.count(ferries, |w, (i, r)| {
        w.u(i);
        w.u(r.built as u64);
        let mut at = [0.0; 2];
        w.count(r.points.iter().zip(&r.kinds).zip(&r.v), |w, ((&p, &k), &v)| {
            w.step(&mut at, p);
            w.u(k as u64);
            w.u(ferry::v_mm(v));
        });
    });
}

pub(crate) fn read_lfr<const VERSION: u8>(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, dx, dy) = (r.ux()?, r.mm()?, r.mm()?);
        if let Some(n) = c.station_at(i) {
            let b = [quant(c.net.node_x[i] + dx), quant(c.net.node_y[i] + dy)];
            let d = StationData { berth: Some(b), ..c.net.station_data(n).unwrap() };
            c.net.set_station(n, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
    }
    for _ in 0..r.u()? {
        let (i, built) = (r.ux()?, r.u()? != 0);
        let mut at = [0.0; 2];
        let (mut points, mut kinds, mut v): (Vec<[f64; 2]>, Vec<u8>, Vec<f64>) = (vec![], vec![], vec![]);
        for _ in 0..r.u()? {
            points.push(r.step(&mut at)?);
            kinds.push(r.u()? as u8);
            let mps = r.u()? as f64 / 1000.0;
            v.push(match VERSION {
                1 => ferry::v_from_lfr1(mps),
                2 => ferry::v_from_lfr2(mps),
                _ => mps,
            });
        }
        if !c.ferries_over_180.contains(&i) {
            // a point in the middle of each leg that went round the world keeps it on that way
            for k in (1..points.len()).rev() {
                let (a, b) = (points[k - 1], points[k]);
                if round_the_world(a[0], b[0]) {
                    points.insert(k, [quant(0.5 * (a[0] + b[0])), quant(0.5 * (a[1] + b[1]))]);
                    kinds.insert(k, ferry::K_ROUTE);
                    v.insert(k, v[k - 1].min(v[k]));
                }
            }
        }
        if i < c.n_lines {
            c.net.line_ferry[i] = Some(FerryRoute::new(points, kinds, v, built));
        }
    }
    Ok(())
}

// --- BLD1 ---

pub(crate) fn write_bld1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.list(tag, c.net.buildings.iter().flatten(), |w, b| {
        w.s(&b.name);
        w.points(b.corners.iter().copied());
    });
}

pub(crate) fn read_bld1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (name, corners) = (r.s()?, r.points()?);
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
    let days: [Vec<u32>; 3] = [
        c.nodes.iter().filter(|&&n| c.net.is_station(n) && c.net.station_built(n)).map(|&n| c.net.station_day(n)).collect(),
        c.edges.iter().filter(|&&e| c.net.edge_built[e as usize]).map(|&e| c.net.edge_day[e as usize]).collect(),
        c.lines.iter().filter(|&&l| c.net.route_built(l)).map(|&l| c.net.line_day[l as usize]).collect(),
    ];
    if days.iter().flatten().any(|&d| d > DAY_UNKNOWN) {
        w.tag(tag);
        for list in days {
            w.deltas(list);
        }
    }
}

/// A line is dated when decoded, before the blocks that make it a bus or ferry line: a planned route has no day yet.
pub(crate) fn undate_planned(c: &mut DecodeCtx) {
    for l in 0..c.n_lines as u32 {
        if !c.net.route_built(l) {
            c.net.line_day[l as usize] = 0;
        }
    }
}

pub(crate) fn read_lbd1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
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
    w.numbers(tag, c.lines, |l| c.net.line_bus[l as usize].as_ref().map(|r| r.spacing as u64).filter(|&m| m > 0));
}

pub(crate) fn read_lbp1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, m) = (r.ux()?, r.u()?);
        if let Some(Some(b)) = c.net.line_bus.get_mut(i) {
            b.spacing = bus::spacing_from(m as f64);
        }
    }
    Ok(())
}

// --- LHO1 (read-only) ---

pub(crate) fn read_lho1(r: &mut R, _c: &mut DecodeCtx) -> Result<(), String> {
    r.each_index(|_| {})
}

// --- LMN1 (read-only) ---

pub(crate) fn read_lmn1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    r.each_index(|i| {
        if c.live_rail(i) {
            c.manual.push(i as u32);
        }
    })
}

// --- LBH1 ---

pub(crate) fn write_lbh1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.list(tag, picked(c.lines, |l| c.net.line_bus[l as usize].as_ref()?.hand.as_ref()), |w, (i, stops)| {
        w.u(i);
        w.points(stops.iter().map(|h| h.p));
    });
}

pub(crate) fn read_lbh1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, stops) = (r.ux()?, r.points()?);
        if let Some(Some(b)) = c.net.line_bus.get_mut(i) {
            b.hand = Some(stops.into_iter().map(|p| HandStop { p, at: HandAt::Near }).collect());
        }
    }
    Ok(())
}

// --- LOW1 ---

pub(crate) fn write_low1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.marked(tag, c.lines, |l| c.net.line_one_way[l as usize] != one_way_default(c.net, l as usize));
}

/// T-2981: each line its mode's way round, before the ones `LOW1` lists the other way.
pub(crate) fn default_ways(c: &mut DecodeCtx) {
    for i in 0..c.n_lines {
        c.net.line_one_way[i] = one_way_default(c.net, i);
    }
}

pub(crate) fn read_low1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    r.each_index(|i| {
        if i < c.n_lines {
            c.net.line_one_way[i] = !c.net.line_one_way[i];
        }
    })
}

// --- LSL1 ---

pub(crate) fn write_lsl1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.numbers(tag, c.lines, |l| Some(c.net.line_limit[l as usize] as u64).filter(|&v| v > 0));
}

pub(crate) fn read_lsl1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, v) = (r.ux()?, r.u16_capped()?);
        if i < c.n_lines {
            c.net.line_limit[i] = v;
        }
    }
    Ok(())
}

// --- LPC1 (read-only) ---

pub(crate) fn read_lpc1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, held) = (r.u32()?, r.array(R::u32)?);
        if (i as usize) < c.n_lines && held != [0; ROWS] {
            c.net.held_rest_old.insert(i);
        }
    }
    Ok(())
}

// --- LTW1 (read-only) ---

pub(crate) fn read_ltw1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    c.make_ltw_rows();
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
    w.numbers(tag, c.edges, |e| Some(c.net.edge_limit[e as usize] as u64).filter(|&v| v > 0));
}

pub(crate) fn read_lps1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, v) = (r.ux()?, r.u16_capped()?);
        c.edit_edge(i, |d| d.limit = v)?;
    }
    Ok(())
}

// --- LWE1 ---

pub(crate) fn write_lwe1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let written = w.list(tag, picked(c.lines, |l| Some(c.net.line_weekend[l as usize]).filter(|x| *x != Weekend::default())), |w, (i, x)| {
        w.u(i);
        w.u(x.share as u64);
        // 1: counts; 2: counts and the headways stepped to (T-3557)
        let hw = x.counts.is_some() && x.headways != [0; 3];
        w.u(if hw { 2 } else { x.counts.is_some() as u64 });
        w.all(x.counts.into_iter().flatten());
        if hw {
            w.all(x.headways);
        }
    });
    if written {
        // the settled rates to the bit, so a load runs the same weekend trains
        let solved = c.net.rates_settled && c.net.rest_solved;
        w.u(solved as u64);
        if solved {
            put_rates(w, c, true, &ROW_SLOT, |s| SLOT_ROW[s]);
        }
    }
}

pub(crate) fn read_lwe1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, share, flag) = (r.ux()?, r.u16_capped()?, r.u()?);
        let counts = if flag == 1 || flag == 2 { Some(r.array(R::u32_capped)?) } else { None };
        let headways = if flag == 2 { r.array(R::u32_capped)? } else { [0; 3] };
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
            let (i, rates) = (r.ux()?, r.array(R::bits)?);
            if i < c.n_lines {
                c.net.line_tph_rest[i] = c.net.rows_in(rates, 0.0);
            }
        }
        read_kept(r, c, true, |_, row| ROW_SLOT.get(row).copied())?;
        c.net.settle_kept_rest.sort_unstable();
        c.net.rest_solved = true;
    }
    Ok(())
}

// --- LOS1 ---

pub(crate) fn write_los1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let ones = |l: u32| -> Vec<(usize, u8)> {
        let st = c.net.line_stops(l);
        saved_stops(c.net, l).ones.iter().filter_map(|&(s, side)| Some((st.iter().position(|&x| x == s)?, side))).collect()
    };
    w.lists(tag, c.lines, ones, |w, (j, side)| w.all([j as u64, side.min(2) as u64]));
}

pub(crate) fn read_los1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let i = r.ux()?;
        for _ in 0..r.u()? {
            let (j, raw_side) = (r.ux()?, r.u()?);
            let side = if raw_side < 2 { raw_side as u8 } else { crate::track::net::ONE_UNSETTLED };
            if let Some(s) = c.rail_stop(i, j) {
                let ones = &mut c.net.load_table.lines[i].ones;
                if !ones.iter().any(|x| x.0 == s) {
                    ones.push((s, side));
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
    let own: Vec<_> = picked(c.lines, |l| Some(c.net.line_rows[l as usize]).filter(|&r| r != 0)).collect();
    if !(c.net.rows_default as usize != ROWS_MIN || !own.is_empty() || c.net.period_slot() != PERIOD_SLOT_3) {
        return;
    }
    w.tag(tag);
    w.u(c.net.rows_default as u64);
    w.count(own, |w, (i, rows)| w.all([i, rows as u64]));
    // the midday and afternoon rows of the lines that set them
    w.count(picked(c.lines, |l| (c.net.rows(l as usize) > ROWS_MIN).then(|| c.net.line_x[l as usize])), |w, (i, x)| {
        w.u(i);
        w.all(x.trains.into_iter().chain(x.auto).chain(x.weekend_counts).chain(x.weekend_headways));
    });
    // the midday and afternoon slots worked out (bit 0 midday, bit 1 afternoon), then per line
    // their phases, splits and a 0, and the settled rates and kept lines as LRT1 and LWE1 give
    // the three rows', each with its slot
    let extra: Vec<usize> = [1, 2].into_iter().filter(|&s| c.net.slot_worked(s)).collect();
    w.u(extra.iter().map(|&s| 1u64 << (s - 1)).sum());
    if extra.is_empty() {
        return;
    }
    w.count(c.lines, |w, &l| {
        let (p, s) = (c.net.line_phase_of(l), c.net.line_split_of(l));
        for &k in &extra {
            w.all([p[k], s[k], 0.0].map(f32::to_bits));
        }
    });
    let days = [(false, c.net.rates_settled), (true, c.net.rates_settled && c.net.rest_solved)];
    w.count(days.into_iter().filter(|d| d.1), |w, (rest, _)| put_rates(w, c, rest, &extra, |s| s));
}

pub(crate) fn read_lpd1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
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
        let (i, v) = (r.ux()?, r.array::<_, 8>(R::u32_capped)?);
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
    let n = r.ux()?;
    for i in 0..n {
        for &k in &extra {
            let [p, s, held] = r.array(R::bits)?;
            // a slot this build does not work out (it reads the lines' rows otherwise) is left as made
            if i < c.n_lines && c.net.slot_worked(k) {
                c.net.line_phase.resize(c.net.line_phase.len().max(i + 1), [0.0; SLOTS]);
                c.net.line_split.resize(c.net.line_split.len().max(i + 1), [0.5; SLOTS]);
                (c.net.line_phase[i][k], c.net.line_split[i][k]) = (p, s);
                if held != 0.0 {
                    c.net.held_rest_old.insert(i as u32);
                }
            }
        }
    }
    for day in 0..r.u()? {
        let rest = day != 0;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for &k in &extra {
                let v = r.bits()?;
                if i < c.n_lines && c.net.slot_worked(k) {
                    (if rest { &mut c.net.line_tph_rest } else { &mut c.net.line_tph })[i][k] = v;
                }
            }
        }
        // the kept lines seeded into these slots give way to the saved ones
        (if rest { &mut c.net.settle_kept_rest } else { &mut c.net.settle_kept }).retain(|x| !extra.contains(&x.1));
        read_kept(r, c, rest, |net, s| Some(s).filter(|s| extra.contains(s) && net.slot_worked(*s)))?;
    }
    c.net.settle_kept.sort_unstable();
    c.net.settle_kept_rest.sort_unstable();
    Ok(())
}

// --- LHR1 ---

pub(crate) fn write_lhr1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    let own: Vec<_> = picked(c.lines, |l| Some(c.net.line_x[l as usize].hours).filter(|h| *h != [0; 5])).collect();
    if c.net.hours_default != CUTS_DEFAULT || !own.is_empty() {
        w.tag(tag);
        w.all(c.net.hours_default);
        w.count(own, |w, (i, cuts)| {
            w.u(i);
            w.all(cuts);
        });
    }
}

pub(crate) fn read_lhr1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    let cuts = |r: &mut R| -> Result<Cuts, String> { r.array(|r| Ok(r.u()?.min(255) as u8)) };
    let game = cuts(r)?;
    if cuts_ok(game) {
        c.net.hours_default = game;
    }
    for _ in 0..r.u()? {
        let (i, h) = (r.ux()?, cuts(r)?);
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
    w.numbers(tag, c.nodes, |n| Some(c.net.station_fare(n) as u64).filter(|&code| code != 0 && c.net.is_station(n)));
}

pub(crate) fn read_lfz1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, code) = (r.ux()?, r.u()?);
        if let (Some(n), Ok(code)) = (c.station_at(i), u32::try_from(code)) {
            c.net.station_mut(n).unwrap().fare = code;
        }
    }
    Ok(())
}

// --- LSN1 ---

pub(crate) fn write_lsn1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.list(tag, picked(c.nodes, |n| Some(c.net.station_own(n)).filter(|s| c.net.is_station(n) && !s.is_empty())), |w, (i, s)| {
        w.u(i);
        w.s(s);
    });
}

pub(crate) fn read_lsn1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    for _ in 0..r.u()? {
        let (i, s) = (r.ux()?, r.s()?);
        if let Some(n) = c.station_at(i).filter(|_| !s.is_empty()) {
            c.net.station_mut(n).unwrap().own = s;
        }
    }
    Ok(())
}

// --- LFD1 ---

pub(crate) fn write_lfd1(w: &mut W, c: &EncodeCtx, tag: &[u8; 4]) {
    w.marked(tag, c.lines, |l| c.net.line_fare_dist[l as usize]);
}

pub(crate) fn read_lfd1(r: &mut R, c: &mut DecodeCtx) -> Result<(), String> {
    r.each_index(|i| {
        if i < c.n_lines {
            c.net.line_fare_dist[i] = true;
        }
    })
}
