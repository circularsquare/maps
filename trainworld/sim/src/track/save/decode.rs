//! Decoding TWT7 (and TWT4-6) network bytes into a `Network`.

use super::super::bus::keep::{KeepLink, KeptStop};
use super::super::frame::FrameKind;
use super::super::geom::{Lv, Pi};
use super::super::moves::{self, Move, MoveKind};
use super::super::net::{
    app_entry, EdgeData, EndsState, GroupLook, Join, LineData, Network, NodeData, OuterGroup, PathEntry, PlatformAt,
    PlatformsAt, StationData, Tracks, Weekend, ALIGHT_ONLY, BOARD_ONLY, DAY_UNKNOWN, MAX_PARTS,
};
use super::super::params::*;
use super::{
    daily_saveable, ease_valid, face_saveable, file_tracks, is_newer_magic, is_old_model, join_in, keyed_piece,
    one_way_default, plat_place, push_valid, resolve_place, tracks_in, where_on, R, BODY_LEVEL, CONNS_BODY_LEVEL, CONNS_ID_BIT,
    FIFTHS_BODY, LAID_BODY_LEVEL, LEVEL, MAGIC_TWT7, NEWER_FORMAT, OFFSET_BODY_LEVEL, OLD_BUS_ROWS, OLD_CROSSOVER_KMH, OPEN_BIT, OPEN_BODY_LEVEL, PART_STEP,
    PURPOSE_BODY_LEVEL, SET_BIT, SET_BODY_LEVEL, WAYS_BODY_LEVEL,
};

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

/// Decode into a fresh network (dense ids). Derive with `TrackWorld::new`.
pub fn decode(bytes: &[u8]) -> Result<Network, String> {
    decode_read(bytes).map(|(net, _)| net)
}

/// `decode` of a save written at save level `level` (the game header's).
pub fn decode_at(bytes: &[u8], level: u32) -> Result<Network, String> {
    decode_read_at(bytes, level).map(|(net, _)| net)
}

/// `decode`, and how much of the save this build did not read (T-1826): the bytes after the last
/// block it knows, plus one per node or edge with flag bits it does not know. Not 0 means a newer
/// build wrote it, and writing the network back would lose that part.
pub fn decode_read(bytes: &[u8]) -> Result<(Network, usize), String> {
    decode_read_at(bytes, LEVEL)
}

pub(super) fn decode_read_at(bytes: &[u8], level: u32) -> Result<(Network, usize), String> {
    let mut unknown = 0usize;
    if is_newer_magic(bytes) {
        return Err(NEWER_FORMAT.into());
    }
    let twt7 = bytes.len() >= 4 && &bytes[..4] == MAGIC_TWT7;
    if bytes.len() < 20 || !(twt7 || is_old_model(bytes)) {
        return Err("not a trainworld track save".into());
    }
    let mut r = R(bytes, 20);
    // TWT7's body level (0 for the old model)
    let mut body = 0;
    let (mut net, n_nodes, n_edges, old_links) = if twt7 { read_body(bytes, &mut r, &mut unknown, &mut body)? } else { let (n, a, b) = read_old_body(bytes, &mut r, &mut unknown)?; (n, a, b, vec![]) };
    let spans = body >= 2;
    let picks = body >= 3;
    // T-3949: until `LBN1` says otherwise, a save from before bundles
    net.bundles_known = false;
    // T-5170: until `LSS1` says otherwise, a save from before stored station spreads
    net.spreads_known = false;
    net.ends_state = if level < super::ENDS_LEVEL {
        EndsState::None
    } else if level < super::PUSHFREE_LEVEL {
        EndsState::WithPushes
    } else {
        EndsState::PushFree
    };
    net.axes_old = level < super::AXIS_LEVEL;
    net.faces_old = level < super::FACE_LEVEL;
    net.balloons_old = level < super::BALLOON_LEVEL;
    net.conns_old = level < super::FAN_TRACK_LEVEL;
    let n_lines = r.ux()?;
    let (mut dead_node, mut dead_edge) = (None, None);
    for _ in 0..n_lines {
        let id = net.alloc_line();
        let name = r.s()?;
        let colour = r.u32()?;
        let tph = [r.tenth()?, r.tenth()?, r.tenth()?];
        let trains = if r.u()? != 0 { Some([r.u32()?, r.u32()?, r.u32()?]) } else { None };
        let (dwell_s, turnaround_s) = (r.tenth()?, r.tenth()?);
        let cars = r.u()? as u8;
        // T-2820: a broken line keeps what was deleted under it, written as an id past the dense
        // ones. Those point at one dead slot, in range and never reused, as in the game that saved it
        let mut stops = vec![];
        let mut prev = 0i64;
        for _ in 0..r.u()? {
            prev += r.i()?;
            let s = prev as u32;
            stops.push(if (s as usize) < n_nodes { s } else { *dead_node.get_or_insert_with(|| net.alloc_node()) });
        }
        // T-3959, T-3960 (body level 3): per stop its stored picks: 0 none stored (read as none), else 1 + their
        // count (one each way at most) and those stations; more is a later build's.
        let mut saved_picks: Vec<(u32, u32)> = vec![];
        if picks {
            for k in 0..stops.len() {
                match r.u()? {
                    0 => {}
                    c @ 1..=3 => {
                        for _ in 1..c {
                            let m = r.u()? as u32;
                            saved_picks.push((stops[k], if (m as usize) < n_nodes { m } else { *dead_node.get_or_insert_with(|| net.alloc_node()) }));
                        }
                    }
                    _ => unknown += 1,
                }
            }
        }
        net.load_table.lines.resize_with((id as usize + 1).max(net.load_table.lines.len()), Default::default);
        net.load_table.lines[id as usize].picks = saved_picks;
        let path = path_in(&mut r, &mut net, n_edges, &mut dead_edge, spans, &mut unknown)?;
        // T-3954: the return run the line keeps (body level 2)
        let back = if spans && r.u()? == 1 {
            let mut stops = vec![];
            let mut prev = 0i64;
            for _ in 0..r.u()? {
                prev += r.i()?;
                let s = prev as u32;
                stops.push(if (s as usize) < n_nodes { s } else { *dead_node.get_or_insert_with(|| net.alloc_node()) });
            }
            let path = path_in(&mut r, &mut net, n_edges, &mut dead_edge, true, &mut unknown)?;
            Some(super::super::net::RoutedBack { stops, path })
        } else {
            None
        };
        net.set_line(id, Some(LineData { rows: 0, x: Default::default(), symbol: String::new(), trains, auto: None, name, colour, stops, path, tph, dwell_s, turnaround_s, cars, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, hand: false, one_way: false, loop_kind: crate::track::net::LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, runs: [vec![], vec![]], vias: vec![], legacy_ends: vec![], xo_drops: vec![], back })).map_err(|e| format!("{e:?}"))?;
        // Leave `line_runs` empty until `LXS2`/`LRS1` decodes it or `migrate_runs()` derives it on load.
        net.line_runs[id as usize] = [vec![], vec![]];
    }
    net.next_line_number = n_lines as u32 + 1;
    if r.0.get(r.1..r.1 + 4) == Some(b"LUI1") {
        r.1 += 4;
        net.next_line_number = (r.u32()?).max(1);
        if r.ux()? != n_lines { return Err("bad line UI extension".into()); }
        for i in 0..n_lines { net.line_symbol[i] = r.s()?; }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LNK1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (a, b) = (r.u32()?, r.u32()?);
            // a pair naming no station is dropped rather than refusing the whole save
            net.link(a, b);
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LAU1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let auto = [r.u32()?, r.u32()?, r.u32()?];
            if i < n_lines && net.line_trains[i].is_some() { net.line_auto[i] = Some(auto); }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LHS1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if i < n_lines { net.line_fast[i] = true; }
        }
    }
    // LBS1 (T-1464) has no kinds: every point a plain corner, so every stretch straight
    let bus_block = match r.0.get(r.1..r.1 + 4) {
        Some(b"LBS1") => Some(false),
        Some(b"LBS2") => Some(true),
        _ => None,
    };
    if let Some(with_kinds) = bus_block {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let built = r.u()? != 0;
            let (mut px, mut py) = (0.0, 0.0);
            let (mut points, mut kinds) = (vec![], vec![]);
            for _ in 0..r.u()? {
                let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
                (px, py) = (x, y);
                points.push([x, y]);
                kinds.push(if with_kinds { r.u()? as u8 } else { super::super::bus::K_CORNER });
            }
            if i < n_lines { net.line_bus[i] = Some(super::super::bus::BusRoute::new(points, kinds, built)); }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LRT1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let rates = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
            if i < n_lines && net.line_trains[i].is_some() { net.line_tph[i] = net.rows_in(rates, 0.0); }
        }
        for _ in 0..r.u()? {
            let (l, row, rate, trip, trains) = (r.u32()?, r.ux()?, r.u32()?, r.u()?, r.u32()?);
            if (l as usize) < n_lines && row < ROWS { net.settle_kept.push((l, net.row_slot(l as usize, row), rate, trip, trains)); }
        }
        net.rates_settled = true;
        net.rates_from_save = true;
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LGR1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, g) = (r.ux()?, r.u32()?);
            if i < n_lines { net.line_group[i] = g; }
        }
        for _ in 0..r.u()? {
            let (g, s) = (r.u32()?, r.s()?);
            for i in 0..n_lines {
                if g != 0 && net.line_group[i] == g { net.line_group_name[i] = s.clone(); }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LGL1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (g, symbol, c) = (r.u32()?, r.s()?, r.u()?);
            let look = GroupLook { symbol, colour: c.checked_sub(1).map(|c| (c as u32) & 0xff_ffff) };
            for i in 0..n_lines {
                if g != 0 && net.line_group[i] == g { net.line_group_look[i] = look.clone(); }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LOR1") {
        r.1 += 4;
        for kind in 0..2 {
            let len = if kind == 0 { n_lines } else { net.node_count() };
            let mut rank = vec![0u32; len];
            for k in 0..r.u()? {
                let i = r.ux()?;
                if i < len && rank[i] == 0 { rank[i] = k as u32 + 1; }
            }
            if kind == 0 { net.line_rank = rank } else { net.node_rank = rank }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPH1") {
        r.1 += 4;
        let mut phase = vec![[0.0f32; SLOTS]; n_lines];
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let p = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
            if i < n_lines { phase[i] = net.rows_in(p, 0.0); }
        }
        net.line_phase = phase;
        net.phases_placed = true;
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LSP1") {
        r.1 += 4;
        let mut split = vec![[0.5f32; SLOTS]; n_lines];
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let p = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
            if i < n_lines { split[i] = net.rows_in(p, 0.5); }
        }
        net.line_split = split;
    }
    let fr = r.0.get(r.1..r.1 + 4);
    if fr == Some(b"LFR1") || fr == Some(b"LFR2") || fr == Some(b"LFR3") {
        let from = fr.map(|f| f[3]);
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let (dx, dy) = (r.mm()?, r.mm()?);
            if i < net.node_count() && net.is_station(i as u32) {
                let b = [quant(net.node_x[i] + dx), quant(net.node_y[i] + dy)];
                let d = StationData { berth: Some(b), ..net.station_data(i as u32).unwrap() };
                net.set_station(i as u32, Some(d)).map_err(|e| format!("{e:?}"))?;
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
                v.push(match from { Some(b'1') => super::super::ferry::v_from_lfr1(mps), Some(b'2') => super::super::ferry::v_from_lfr2(mps), _ => mps });
            }
            if i < n_lines { net.line_ferry[i] = Some(super::super::ferry::FerryRoute::new(points, kinds, v, built)); }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"BLD1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let name = r.s()?;
            let (mut px, mut py) = (0.0, 0.0);
            let mut corners = vec![];
            for _ in 0..r.u()? {
                let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
                (px, py) = (x, y);
                corners.push([x, y]);
            }
            net.buildings.push(Some(super::super::building::Building { name, corners }));
        }
    }
    // a line is dated when decoded, before the blocks that make it a bus or ferry line: a planned
    // route has no day yet
    for l in 0..n_lines as u32 {
        if !net.route_built(l) { net.line_day[l as usize] = 0; }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBD1") {
        r.1 += 4;
        let stations: Vec<usize> = (0..n_nodes).filter(|&n| net.is_station(n as u32) && net.station_built(n as u32)).collect();
        let built_edges: Vec<usize> = (0..n_edges).filter(|&e| net.edge_built[e]).collect();
        let built_lines: Vec<usize> = (0..n_lines).filter(|&l| net.route_built(l as u32)).collect();
        // a damaged block costs only the days, never the game: it is dropped with the bytes after it
        match read_days(&mut r, [stations.len(), built_edges.len(), built_lines.len()]) {
            Some([st, ed, li]) => {
                for (n, d) in stations.into_iter().zip(st) { net.station_mut(n as u32).unwrap().day = d; }
                for (e, d) in built_edges.into_iter().zip(ed) { net.edge_day[e] = d; }
                for (l, d) in built_lines.into_iter().zip(li) { net.line_day[l] = d; }
            }
            None => r.1 = bytes.len(),
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBP1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, m) = (r.ux()?, r.u()?);
            if let Some(Some(b)) = net.line_bus.get_mut(i) { b.spacing = super::super::bus::spacing_from(m as f64); }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LHO1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if i < n_lines && net.line_bus[i].is_none() && net.line_ferry[i].is_none() { net.line_hand[i] = true; }
        }
    }
    let mut manual = vec![];
    if r.0.get(r.1..r.1 + 4) == Some(b"LMN1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if i < n_lines && net.line_bus[i].is_none() && net.line_ferry[i].is_none() { manual.push(i as u32); }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBH1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let mut stops = vec![];
            let (mut px, mut py) = (0.0, 0.0);
            for _ in 0..r.u()? {
                let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
                (px, py) = (x, y);
                stops.push([x, y]);
            }
            if let Some(Some(b)) = net.line_bus.get_mut(i) { b.hand = Some(stops); }
        }
    }
    // T-2981: each line its mode's way round, then the ones the block lists the other way
    for i in 0..n_lines {
        net.line_one_way[i] = one_way_default(&net, i);
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LOW1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if i < n_lines { net.line_one_way[i] = !net.line_one_way[i]; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LSL1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let v = r.u()?;
            if i < n_lines { net.line_limit[i] = v.min(u16::MAX as u64) as u16; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPC1") {
        r.1 += 4;
        let mut pace = vec![[0.0f32; SLOTS]; n_lines];
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let p = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
            if i < n_lines { pace[i] = net.rows_in(p, 0.0); }
        }
        net.line_pace = pace;
        net.pace_from_save = net.rates_from_save;
    }
    let mut ltw_counts: Vec<u8> = vec![];
    let mut ltw_parent: Vec<Option<(u32, u8)>> = vec![];
    let mut ltw1_twins: Vec<usize> = vec![];
    if r.0.get(r.1..r.1 + 4) == Some(b"LTW1") {
        r.1 += 4;
        if ltw_parent.len() < n_lines {
            ltw_parent.resize(n_lines, None);
        }
        if ltw_counts.len() < n_lines {
            ltw_counts.resize(n_lines, 0);
        }
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let kind = r.u()?;
            match kind {
                1 | 2 => {
                    if i < n_lines {
                        ltw_counts[i] = kind as u8;
                    }
                }
                3 => {
                    let p = r.u32()?;
                    if i < n_lines && (p as usize) < n_lines && i != p as usize {
                        ltw_parent[i] = Some((p, 1));
                        ltw1_twins.push(i);
                    }
                }
                _ => return Err(format!("LTW1: kind {kind}")),
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPS1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let v = r.u()?;
            if i < n_edges {
                if let Some(d) = net.edge_data(i as u32) {
                    net.set_edge(i as u32, Some(EdgeData { limit: v.min(u16::MAX as u64) as u16, ..d })).map_err(|e| format!("{e:?}"))?;
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LWE1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let share = r.u()?.min(u16::MAX as u64) as u16;
            let flag = r.u()?;
            let counts = if flag == 1 || flag == 2 {
                let mut c = [0u32; 3];
                for v in c.iter_mut() { *v = r.u()?.min(u32::MAX as u64) as u32; }
                Some(c)
            } else {
                None
            };
            let mut headways = [0u32; 3];
            if flag == 2 { for v in headways.iter_mut() { *v = r.u()?.min(u32::MAX as u64) as u32; } }
            if i < n_lines { net.line_weekend[i] = Weekend { share, counts, headways }; }
        }
        if r.u()? == 1 {
            // only lines with trains have rates written; one without runs its weekday rates
            for i in 0..n_lines { net.line_tph_rest[i] = net.line_tph[i]; }
            for _ in 0..r.u()? {
                let i = r.ux()?;
                let rates = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
                if i < n_lines { net.line_tph_rest[i] = net.rows_in(rates, 0.0); }
            }
            for _ in 0..r.u()? {
                let (l, row, rate, trip, trains) = (r.u32()?, r.ux()?, r.u32()?, r.u()?, r.u32()?);
                if (l as usize) < n_lines && row < ROWS { net.settle_kept_rest.push((l, net.row_slot(l as usize, row), rate, trip, trains)); }
            }
            net.rest_solved = true;
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LOS1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for _ in 0..r.u()? {
                let (j, raw_side) = (r.ux()?, r.u()?);
                let side = if raw_side < 2 { raw_side as u8 } else { crate::track::net::ONE_UNSETTLED };
                if i < n_lines && net.line_bus[i].is_none() && net.line_ferry[i].is_none() {
                    if let Some(&s) = net.line_stops(i as u32).get(j) {
                        let ones = &mut net.load_table.lines[i].ones;
                        if !ones.iter().any(|x| x.0 == s) {
                            ones.push((s, side));
                        }
                    }
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPD1") {
        r.1 += 4;
        read_lpd1(&mut r, &mut net, n_lines, level)?;
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LHR1") {
        r.1 += 4;
        let mut cuts = || -> Result<Cuts, String> { let mut c = [0u8; 5]; for x in c.iter_mut() { *x = r.u()?.min(255) as u8; } Ok(c) };
        let game = cuts()?;
        if cuts_ok(game) { net.hours_default = game; }
        let n = r.u()?;
        for _ in 0..n {
            let i = r.ux()?;
            let mut c = [0u8; 5];
            for x in c.iter_mut() { *x = r.u()?.min(255) as u8; }
            if i < n_lines && cuts_ok(c) { net.line_x[i].hours = c; }
        }
        if level <= OLD_BUS_ROWS && net.hours_default != CUTS_DEFAULT { pin_old_buses(&mut net, n_lines); }
        net.refresh_mix();
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LFZ1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, c) = (r.ux()?, r.u()?);
            if i < net.node_count() && net.is_station(i as u32) && c <= u32::MAX as u64 {
                net.station_mut(i as u32).unwrap().fare = c as u32;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LSN1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, s) = (r.ux()?, r.s()?);
            if i < net.node_count() && net.is_station(i as u32) && !s.is_empty() {
                net.station_mut(i as u32).unwrap().own = s;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LFD1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if i < n_lines { net.line_fare_dist[i] = true; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LGN1") {
        r.1 += 4;
        let mut up: Vec<(u32, OuterGroup)> = vec![];
        for _ in 0..r.u()? {
            let (g, group, name, symbol, c) = (r.u32()?, r.u32()?, r.s()?, r.s()?, r.u()?);
            let look = GroupLook { symbol, colour: c.checked_sub(1).map(|c| (c as u32) & 0xff_ffff) };
            if g != 0 && group != 0 && !up.iter().any(|x| x.0 == g) { up.push((g, OuterGroup { group, name, look })); }
        }
        for i in 0..n_lines {
            let mut at = net.line_group[i];
            let mut chain: Vec<OuterGroup> = vec![];
            // a parent missing or met twice ends the chain
            while let Some((_, o)) = up.iter().find(|x| x.0 == at && at != 0) {
                if o.group == net.line_group[i] || chain.iter().any(|c| c.group == o.group) { break; }
                chain.push(o.clone());
                at = o.group;
            }
            net.line_group_outer[i] = chain;
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LRA1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let v = r.u()?.min(u16::MAX as u64) as u16;
            if i < n_edges {
                if let Some(d) = net.edge_data(i as u32) {
                    net.set_edge(i as u32, Some(EdgeData { ramp: v, ..d })).map_err(|e| format!("{e:?}"))?;
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LWP1") {
        r.1 += 4;
        let mask = r.u()?;
        let slots: Vec<usize> = (0..64).filter(|&k| mask >> k & 1 == 1).collect();
        // every line's as on weekdays bar those listed
        net.line_phase_rest = (0..n_lines as u32).map(|l| net.line_phase_of(l)).collect();
        net.line_split_rest = (0..n_lines as u32).map(|l| net.line_split_of(l)).collect();
        net.line_pace_rest = (0..n_lines as u32).map(|l| net.line_pace_of(l)).collect();
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for &k in &slots {
                let (p, s, c) = (f32::from_bits(r.u32()?), f32::from_bits(r.u32()?), f32::from_bits(r.u32()?));
                if i < n_lines && k < SLOTS && net.slot_worked(k) {
                    (net.line_phase_rest[i][k], net.line_split_rest[i][k], net.line_pace_rest[i][k]) = (p, s, c);
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LFB1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, b) = (r.ux()?, super::super::ferry::Boat::from_code(r.u()?));
            if let (Some(Some(route)), Some(b)) = (net.line_ferry.get_mut(i).filter(|_| i < n_lines), b) {
                route.boat = b;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBR1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if let Some(Some(route)) = net.line_bus.get_mut(i).filter(|_| i < n_lines) { route.brt = true; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBT1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let h = f32::from_bits(r.u32()?) as f64;
            if i < net.node_count() && net.is_station(i as u32) && h.is_finite() {
                let d = StationData { road: Some(h), ..net.station_data(i as u32).unwrap() };
                net.set_station(i as u32, Some(d)).map_err(|e| format!("{e:?}"))?;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBQ1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if let Some(Some(route)) = net.line_bus.get_mut(i).filter(|_| i < n_lines) {
                // on a constructed route only; a planned one's BRT is its own
                if route.built { route.brt_bp = !route.brt } else { route.brt = true }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBO1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for _ in 0..r.u()? {
                let (j, k) = (r.ux()?, r.u()?);
                if i >= n_lines || net.line_bus[i].is_some() || net.line_ferry[i].is_some() || (k != BOARD_ONLY as u64 && k != ALIGHT_ONLY as u64) {
                    continue;
                }
                if let Some(&s) = net.line_stops(i as u32).get(j) {
                    if !net.line_only[i].iter().any(|x| x.0 == s) {
                        net.line_only[i].push((s, crate::track::net::pack_only(k as u8, k as u8)));
                    }
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBE1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let mut stops = vec![];
            let (mut px, mut py) = (0.0, 0.0);
            for _ in 0..r.u()? {
                let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
                (px, py) = (x, y);
                stops.push([x, y]);
            }
            if let Some(Some(b)) = net.line_bus.get_mut(i) { b.exact = stops; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBK1") {
        r.1 += 4;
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
                    0 if i < net.node_count() as u64 && net.is_station(i as u32) => KeepLink::Station(i as u32),
                    1 if i < n as u64 && i != j => KeepLink::Keep(i as u32),
                    _ => continue,
                };
                if !links.contains(&l) { links.push(l); }
            }
            keeps.push(KeptStop { x, y, name, links });
        }
        for (k, p) in keeps.into_iter().enumerate() {
            // outside the world (a frame conversion can do it): skipped, as other blocks skip a bad entry
            let _ = net.set_keep(k as u32, Some(p));
        }
        // a skipped entry's slot is free for a later kept stop, so no link may point at it
        let live: Vec<bool> = net.keeps.iter().map(|k| k.is_some()).collect();
        for p in net.keeps.iter_mut().flatten() {
            p.links.retain(|l| !matches!(l, KeepLink::Keep(k) if !live.get(*k as usize).copied().unwrap_or(false)));
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LAP1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (a, b) = (r.u32()?, r.u32()?);
            // a pair naming no station is dropped rather than refusing the whole save
            if net.is_station(a) && net.is_station(b) {
                net.set_pair(true, [a, b], true);
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LAF1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if let Some(Some(route)) = net.line_bus.get_mut(i).filter(|_| i < n_lines) {
                route.first_off = true;
            }
            if net.line_bus.get(i).and_then(|b| b.as_ref()).is_some_and(|r| !super::super::bus::first_off_ok(&net, i as u32, r)) {
                net.line_bus[i].as_mut().unwrap().first_off = false;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LOF1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, s, o) = (r.ux()?, r.ux()?, f32::from_bits(r.u32()?));
            // T-4510: a weekend slot has its held phase after the offset
            let rest = s >= SLOTS;
            let (s, p) = if rest { (s - SLOTS, f32::from_bits(r.u32()?)) } else { (s, 0.0) };
            // a slot this build does not work out is left to the spacing, as is a line not there
            if i < n_lines && s < SLOTS && net.slot_worked(s) && o.is_finite() && p.is_finite() {
                if rest {
                    net.line_offset_rest.resize(net.line_offset_rest.len().max(i + 1), [None; SLOTS]);
                    net.line_hold_rest.resize(net.line_hold_rest.len().max(i + 1), [0.0; SLOTS]);
                    net.line_offset_rest[i][s] = Some(o);
                    net.line_hold_rest[i][s] = p;
                } else {
                    net.line_offset.resize(net.line_offset.len().max(i + 1), [None; SLOTS]);
                    net.line_offset[i][s] = Some(o);
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBN1") {
        r.1 += 4;
        // a damaged block costs only the bundles, found again on load as for a save from before them
        let mut read = || -> Result<Vec<(u32, super::super::net::Bundle)>, String> {
            let mut out = vec![];
            for id in 1..=r.u()?.min(u32::MAX as u64 - 1) as u32 {
                for _ in 0..r.u()? {
                    let (i, slot) = (r.ux()?, r.u()?.min(u8::MAX as u64) as u8);
                    if i < n_edges && net.edge_ok(i as u32) {
                        out.push((i as u32, super::super::net::Bundle { id, slot }));
                    }
                }
            }
            Ok(out)
        };
        match read() {
            Ok(got) => {
                for (e, b) in got {
                    net.set_bundle_of(e, b);
                }
                net.bundles_known = true;
            }
            Err(_) => r.1 = bytes.len(),
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LMV1") {
        r.1 += 4;
        read_lmv1(&mut r, &mut net, n_lines)?;
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LSJ1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, f) = (r.u()? as u32, r.u()? as u32);
            // each stop node loaded as a station of its own, with the fields it shares (every block writes them per
            // node): it joins its first's
            match (net.station_of(f).filter(|_| i != f && net.is_station(f)), net.station_data(i)) {
                (Some(s), Some(d)) => {
                    net.set_station(i, Some(StationData { id: Some(s), ..d })).map_err(|e| format!("{e:?}"))?;
                }
                _ => unknown += 1,
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPX1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let node = u32::try_from(r.u()?).ok();
            let (mut extra, mut slots) = (vec![], vec![]);
            for _ in 0..r.u()? {
                let (bundle, slot, mm) = (r.u()?, r.u()?, r.u()?);
                if bundle == 0 && node.is_some() {
                    slots.push(slot.min(u8::MAX as u64) as u8);
                } else if let Some(at) = node.and_then(|n| resolve_place(&net, n, bundle, slot, mm)) {
                    extra.push(at);
                } else {
                    unknown += 1;
                }
            }
            match node.and_then(|n| net.station_data(n).map(|d| (n, d))) {
                Some((node, mut d)) if !extra.is_empty() || !slots.is_empty() => {
                    if !slots.is_empty() {
                        net.load_table.stations.entry(node).or_default().extend(slots);
                    }
                    d.at.extend(extra);
                    if d.at.len() + net.load_table.stations.get(&node).map_or(0, Vec::len) > 1 {
                        d.one = 0;
                    }
                    net.set_station(node, Some(d)).map_err(|e| format!("{e:?}"))?;
                }
                _ => unknown += 1,
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPF1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for _ in 0..r.u()? {
                let (j, side, slot) = (r.ux()?, r.u()?, r.u()?);
                // a rail line's stop, on a side 0 or 1, its place on a track there, the first for that station and side
                let s = (i < n_lines && net.line_ok(i as u32) && net.line_bus[i].is_none() && net.line_ferry[i].is_none()).then(|| net.line_stops(i as u32).get(j).copied()).flatten();
                match s.filter(|_| side < 2).and_then(|s| Some((s, plat_place(&net, s, slot)?))) {
                    Some((s, place)) if !net.load_table.lines[i].plats.iter().any(|x| (x.0, x.1) == (s, side as u8)) => net.load_table.lines[i].plats.push((s, side as u8, place)),
                    _ => unknown += 1,
                }
            }
        }
    }
    let whole_rail = |net: &Network, i: usize, parents: &[Option<(u32, u8)>]| {
        i < n_lines && net.line_ok(i as u32) && !net.is_bus(i as u32) && !net.is_ferry(i as u32)
            && parents.get(i).copied().flatten().is_none()
    };
    if r.0.get(r.1..r.1 + 4) == Some(b"LXS1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            // a rail line that is there and no share; any other index is data this build cannot place
            if whole_rail(&net, i, &ltw_parent) {
                net.line_exact[i] = true;
            } else {
                unknown += 1;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LRW1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for _ in 0..r.u()? {
                let (e, slot, dm, k) = (r.ux()?, r.ux()?, r.u()?, r.ux()?);
                // a rail line that is there and no share, a live piece's track and two stops side by side
                let rail = whole_rail(&net, i, &ltw_parent);
                let hop = rail.then(|| k.checked_add(2).and_then(|end| net.line_stops(i as u32).get(k..end)).map(|w| (w[0], w[1]))).flatten();
                let e = u32::try_from(e).ok().filter(|&e| net.edge_ok(e));
                let key = e.and_then(|e| net.edge_recs[e as usize].recs().get(slot).map(|t| t.key));
                match (hop, e.zip(key)) {
                    (Some(hop), Some((piece, key))) => net.line_vias[i].push(super::super::vias::Via { piece, key, s: dm as f32 / 10.0, hop, hop_idx: k as u32, run: 0 }),
                    _ => unknown += 1,
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LFC1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let node = u32::try_from(r.u()?).ok();
            let mut faces = vec![];
            for _ in 0..r.u()? {
                faces.push((r.u()?, r.u()?));
            }
            let Some((n, mut d)) = node.and_then(|n| net.station_data(n).map(|d| (n, d))) else {
                continue;
            };
            // each on the platforms of the anchor's piece on the track at that slot (both, where two share one track)
            let e = keyed_piece(&net, n);
            for (slot, f) in faces {
                let Ok(f) = u16::try_from(f) else {
                    unknown += 1;
                    continue;
                };
                if f & !0x1ff != 0 {
                    unknown += 1;
                    continue;
                }
                if !face_saveable(f) {
                    continue;
                }
                let key = e.and_then(|e| net.edge_recs[e as usize].recs().get(usize::try_from(slot).ok()?).map(|t| t.key));
                for p in d.at.all_mut() {
                    let PlatformAt::On { piece, key: k, face, .. } = p;
                    if Some(*piece) == e && Some(*k) == key {
                        *face = f;
                    }
                }
            }
            net.set_station(n, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LMP1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let id = u32::try_from(r.u()?).ok();
            let (dx, dy) = (r.mm()?, r.mm()?);
            let lv = lv_in(&mut r, true)?;
            if let Some(n) = id.filter(|&n| net.node_ok(n)) {
                let i = n as usize;
                net.move_plan.nodes.insert(n, (quant(net.node_x[i] + dx), quant(net.node_y[i] + dy), lv));
            } else {
                unknown += 1;
            }
        }
        for _ in 0..r.u()? {
            let id = u32::try_from(r.u()?).ok();
            let kind = TrackKind::from_u8(u8::try_from(r.u()?).unwrap_or(0)).unwrap_or_default();
            let count = usize::try_from(r.u()?).map_err(|_| "LMP1 edge PIs".to_string())?;
            let (mut px, mut py) = id
                .filter(|&e| net.edge_ok(e))
                .map(|e| {
                    let a = net.edge_a[e as usize] as usize;
                    (net.node_x[a], net.node_y[a])
                })
                .unwrap_or((0.0, 0.0));
            let mut pis = Vec::with_capacity(count.min(256));
            for _ in 0..count {
                let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
                (px, py) = (x, y);
                let radius = r.u()? as f64 * QUANT;
                let level = lv_in(&mut r, true)?;
                pis.push(Pi { x, y, radius, level });
            }
            if let Some(e) = id.filter(|&e| net.edge_ok(e)) {
                net.move_plan.edges.insert(e, (pis, kind));
            } else {
                unknown += 1;
            }
        }
        for _ in 0..r.u()? {
            let id = u32::try_from(r.u()?).ok();
            let mid = r.u()? as f64 * QUANT;
            if let Some(m) = id.filter(|&m| net.node_ok(m) && net.anchor_of(m).is_some()) {
                net.move_plan.anchors.insert(m, mid);
            } else {
                unknown += 1;
            }
        }
        for _ in 0..r.u()? {
            if let Ok(root) = u32::try_from(r.u()?) {
                net.move_plan.off.insert(root);
            } else {
                unknown += 1;
            }
        }
        let mut mp = std::mem::take(&mut net.move_plan);
        mp.prune(&net);
        net.move_plan = mp;
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBO2") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let m = r.u()?;
            let bus_stops: Option<Vec<(Option<u32>, [f64; 2])>> = (i < n_lines)
                .then(|| net.line_bus[i].as_ref().map(|route| crate::track::bus::plan_route(&net, i as u32, route, route.built).stops.iter().map(|s| (s.station, [quant(s.x), quant(s.y)])).collect()))
                .flatten();
            for _ in 0..m {
                let (j, k) = (r.ux()?, r.u()?);
                if i >= n_lines || net.line_ferry[i].is_some() || !u8::try_from(k).is_ok_and(crate::track::net::only_valid) {
                    continue;
                }
                if let Some(stops) = bus_stops.as_ref() {
                    if let Some(&(station, pt)) = stops.get(j) {
                        if let Some(s) = station {
                            if !net.line_only[i].iter().any(|x| x.0 == s) {
                                net.line_only[i].push((s, k as u8));
                            }
                        } else if let Some(b) = net.line_bus[i].as_mut() {
                            if !b.only.iter().any(|x| x.0 == pt) {
                                b.only.push((pt, k as u8));
                            }
                        }
                    }
                } else if let Some(&s) = net.line_stops(i as u32).get(j) {
                    if !net.line_only[i].iter().any(|x| x.0 == s) {
                        net.line_only[i].push((s, k as u8));
                    }
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LEX1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let flags = r.u()?;
            if flags & !1 != 0 {
                unknown += 1;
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
            if i < n_lines && daily_saveable(&net, i as u32) {
                let mut d = crate::track::daily::DailySchedule { deps, weekend };
                d.normalize(false);
                net.set_daily(i, Some(std::rc::Rc::new(d)));
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LRW2") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let rail = whole_rail(&net, i, &ltw_parent);
            let back_stops: Vec<u32> = if rail {
                net.line_back[i]
                    .as_ref()
                    .map(|b| b.stops.clone())
                    .unwrap_or_else(|| net.line_stops(i as u32).iter().rev().copied().collect())
            } else {
                vec![]
            };
            for _ in 0..r.u()? {
                let (e, slot, dm, k) = (r.ux()?, r.ux()?, r.u()?, r.ux()?);
                let hop = rail.then(|| k.checked_add(2).and_then(|end| back_stops.get(k..end)).map(|w| (w[0], w[1]))).flatten();
                let e = u32::try_from(e).ok().filter(|&e| net.edge_ok(e));
                let key = e.and_then(|e| net.edge_recs[e as usize].recs().get(slot).map(|t| t.key));
                match (hop, e.zip(key)) {
                    (Some(hop), Some((piece, key))) => net.line_vias[i].push(super::super::vias::Via { piece, key, s: dm as f32 / 10.0, hop, hop_idx: k as u32, run: 1 }),
                    _ => unknown += 1,
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LTW2") {
        r.1 += 4;
        if ltw_parent.len() < n_lines {
            ltw_parent.resize(n_lines, None);
        }
        if ltw_counts.len() < n_lines {
            ltw_counts.resize(n_lines, 0);
        }
        for _ in 0..r.u()? {
            let (i, n) = (r.ux()?, r.u()?);
            let ok = i < n_lines
                && net.line_ok(i as u32)
                && net.line_bus[i].is_none()
                && net.line_ferry[i].is_none()
                && (1..=u8::MAX as u64).contains(&n)
                && ltw_counts[i] == 0;
            if ok {
                let n = n as u8;
                ltw_counts[i] = n;
                if net.daily_of(i).is_some() {
                    net.set_daily(i, None);
                }
            } else {
                unknown += 1;
            }
        }
        for _ in 0..r.u()? {
            let (i, p, k) = (r.ux()?, r.ux()?, r.u()?);
            let ok = i < n_lines
                && p < n_lines
                && i != p
                && net.line_ok(i as u32)
                && net.line_ok(p as u32)
                && net.line_bus[i].is_none()
                && net.line_ferry[i].is_none()
                && net.line_bus[p].is_none()
                && net.line_ferry[p].is_none()
                && ltw_counts[i] == 0
                && ltw_counts[p] > 0
                && (1..ltw_counts[p] as u64).contains(&k)
                && ltw_parent[i].is_none()
                && !ltw_parent.iter().any(|s| *s == Some((p as u32, k as u8)));
            if ok {
                ltw_parent[i] = Some((p as u32, k as u8));
                if net.line_exact[i] || !net.line_vias[i].is_empty() {
                    net.line_exact[i] = false;
                    net.line_vias[i].clear();
                    unknown += 1;
                }
                if net.daily_of(i).is_some() {
                    net.set_daily(i, None);
                }
            } else {
                unknown += 1;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LSS1") {
        r.1 += 4;
        net.spreads_known = true;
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
                    .filter(|&e| net.edge_ok(e))
                    .and_then(|e| slot.and_then(|sl| net.edge_recs[e as usize].recs().get(sl).map(|t| (e, t.key))));
                if let Some((e, k)) = key {
                    pushes.push(crate::track::net::Push { piece: e, key: k, s: [s0, s1], d, l: [l0, l1], v: [v0, v1] });
                }
            }
            if let Some(n) = node.filter(|&n| net.node_ok(n) && net.station(n).is_some()) {
                net.set_station_spread(n, pushes);
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPF2") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let live_rail = i < n_lines
                && net.line_ok(i as u32)
                && net.line_bus[i].is_none()
                && net.line_ferry[i].is_none();
            let ltw1_twin = live_rail && ltw1_twins.contains(&i);
            let rail = live_rail && ltw_parent.get(i).copied().flatten().is_none();
            for _ in 0..r.u()? {
                let (node, side, slot) = (r.u()?, r.u()?, r.u()?);
                if ltw1_twin {
                    // T-5005: LTW1 saves wrote LPF2 picks for hidden twin rows; drop without counting unread.
                    continue;
                }
                // T-4910: a rail line's stop, stand-in (`load_table` picks), or exact return stop (`line_back`),
                // on side 0 or 1, its place on a track there, the first for that station and side.
                let s = rail
                    .then(|| u32::try_from(node).ok().filter(|&n| (n as usize) < n_nodes && net.is_station(n)))
                    .flatten()
                    .filter(|&n| {
                        net.line_stops(i as u32).contains(&n)
                            || net.load_table.lines.get(i).is_some_and(|row| row.picks.iter().any(|x| x.1 == n))
                            || (net.line_exact[i] && net.line_back[i].as_ref().is_some_and(|b| b.stops.contains(&n)))
                    });
                match s.filter(|_| side < 2).and_then(|s| Some((s, plat_place(&net, s, slot)?))) {
                    Some((s, place)) if !net.load_table.lines[i].plats.iter().any(|x| (x.0, x.1) == (s, side as u8)) => net.load_table.lines[i].plats.push((s, side as u8, place)),
                    _ => unknown += 1,
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LXS2") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let rail = whole_rail(&net, i, &ltw_parent);
            let mut runs: crate::track::net::Runs = [vec![], vec![]];
            for run in &mut runs {
                for _ in 0..r.u()? {
                    let (node, side, slot) = (r.u()?, r.u()?, r.u()?);
                    let n = if !rail {
                        None
                    } else if node == u32::MAX as u64 {
                        Some(*dead_node.get_or_insert_with(|| net.alloc_node()))
                    } else {
                        u32::try_from(node).ok().filter(|&n| (n as usize) < n_nodes)
                    };
                    let place = if slot == 255 {
                        Some(None)
                    } else {
                        n.filter(|&n| net.is_station(n)).and_then(|n| plat_place(&net, n, slot)).map(Some)
                    };
                    match (n.filter(|_| side <= crate::track::net::EXACT_ONLY as u64), place) {
                        (Some(n), Some(pl)) => run.push(crate::track::net::RunStop::pinned(n, side as u8, pl)),
                        _ => unknown += 1,
                    }
                }
            }
            if rail && (!runs[0].is_empty() || !runs[1].is_empty()) {
                net.line_exact[i] = true;
                net.line_runs[i] = runs;
            }
        }
    }
    // T-5403 `LTE1` (read only: one record per track, over the whole piece in its piece's shape), then T-5418b `LTE2`
    for (tag, windowed) in [(b"LTE1", false), (b"LTE2", true)] {
        if r.0.get(r.1..r.1 + 4) != Some(&tag[..]) {
            continue;
        }
        r.1 += 4;
        let bad = || format!("{}: bad ease", String::from_utf8_lossy(tag));
        for _ in 0..r.ux()? {
            let piece = u32::try_from(r.u()?).ok();
            let count = r.ux()?;
            if count > crate::track::tracks::MAX_TRACKS * crate::track::lateral::MAX_RECS {
                return Err(bad());
            }
            let live = piece.filter(|&e| net.edge_ok(e));
            let shape = crate::track::lateral::Shape::of(live.map_or(1, |e| net.edge_recs[e as usize].n() as usize));
            let mut eases: Vec<crate::track::tracks::TrackEase> = Vec::with_capacity(count.min(16));
            for _ in 0..count {
                let slot = usize::try_from(r.u()?).ok();
                let mut v = [0i32; 6];
                for (k, x) in v.iter_mut().enumerate() {
                    *x = i32::try_from(if k < 4 { r.i()? } else { r.u()? as i64 }).map_err(|_| bad())?;
                }
                let mut te = crate::track::tracks::TrackEase::from_m(0, [0.0; 2], [0.0; 2], [0.0; 2], shape);
                (te.d, te.pos, te.len) = ([v[0], v[1]], [v[2], v[3]], [v[4], v[5]]);
                if windowed {
                    te.win[0] = i32::try_from(r.i()?).map_err(|_| bad())?;
                    te.win[1] = i32::try_from(r.i()?).map_err(|_| bad())?;
                    te.shape = crate::track::lateral::Shape::of_code(r.u()?).ok_or_else(bad)?;
                }
                if !ease_valid(&te) {
                    return Err(bad());
                }
                if let Some(key) = live.and_then(|e| slot.and_then(|sl| net.edge_recs[e as usize].recs().get(sl).map(|t| t.key))) {
                    if windowed || !eases.iter().any(|x| x.key == key) {
                        eases.push(crate::track::tracks::TrackEase { key, ..te });
                    }
                }
            }
            if !crate::track::lateral::fits(&eases) {
                return Err(bad());
            }
            if let (Some(e), false) = (live, eases.is_empty()) {
                net.edge_recs[e as usize].set_eases(eases);
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LRS1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let rail = whole_rail(&net, i, &ltw_parent);
            let mut runs: crate::track::net::Runs = [vec![], vec![]];
            for run in &mut runs {
                for _ in 0..r.u()? {
                    let (node, flags, slot) = (r.u()?, r.u()?, r.u()?);
                    let serves_raw = if flags & 8 != 0 { Some(r.u()?) } else { None };
                    let side = (flags & 3) as u8;
                    let bad_flags = (flags >> 5) != 0 || side > crate::track::net::EXACT_ONLY;
                    let pin = if flags & 4 != 0 { crate::track::net::Pin::Pinned } else { crate::track::net::Pin::Auto };
                    let one = flags & 16 != 0;
                    let n = if !rail || bad_flags {
                        None
                    } else if node == u32::MAX as u64 {
                        Some(*dead_node.get_or_insert_with(|| net.alloc_node()))
                    } else {
                        u32::try_from(node).ok().filter(|&n| (n as usize) < n_nodes)
                    };
                    let serves = match (n, serves_raw) {
                        (Some(n), None) => Some(n),
                        (Some(_), Some(s)) if s == u32::MAX as u64 => Some(*dead_node.get_or_insert_with(|| net.alloc_node())),
                        (Some(_), Some(s)) => u32::try_from(s).ok().filter(|&x| (x as usize) < n_nodes),
                        (None, _) => None,
                    };
                    let place = if slot == 255 {
                        Some(None)
                    } else {
                        n.filter(|&n| net.is_station(n)).and_then(|n| plat_place(&net, n, slot)).map(Some)
                    };
                    match (n, serves, place) {
                        (Some(n), Some(sv), Some(pl)) => run.push(crate::track::net::RunStop { node: n, side, place: pl, pin, one, serves: sv }),
                        _ => unknown += 1,
                    }
                }
            }
            if rail && (!runs[0].is_empty() || !runs[1].is_empty()) {
                if level < super::ONES_LEVEL {
                    crate::track::runs::ones_from_old_pins(&net, &mut runs, net.line_exact[i]);
                }
                net.line_runs[i] = runs;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBZ1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, s) = (r.ux()?, crate::track::bus::BusSize::from_code(r.u()?));
            if let (Some(route), Some(s)) = (net.line_bus.get_mut(i).and_then(|b| b.as_mut()), s) {
                route.size = s;
            }
        }
    }
    for i in 0..n_lines {
        let l = i as u32;
        if net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l) && crate::track::net::stops_closed(net.line_stops(l)) {
            net.line_kind[i] = crate::track::net::LoopKind::Circle;
        }
    }
    for (tag, kind) in [(b"LBL1", crate::track::net::LoopKind::Balloon), (b"LKU1", crate::track::net::LoopKind::None)] {
        if r.0.get(r.1..r.1 + 4) == Some(&tag[..]) {
            r.1 += 4;
            for _ in 0..r.u()? {
                let i = r.ux()?;
                if i < n_lines { net.line_kind[i] = kind; }
            }
            if kind == crate::track::net::LoopKind::Balloon { net.balloons_old = false; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LXD1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let rail = whole_rail(&net, i, &ltw_parent);
            let count = r.ux()?;
            let mut pts = Vec::with_capacity(count.min(64));
            let (mut px, mut py) = (0.0, 0.0);
            for _ in 0..count {
                let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
                (px, py) = (x, y);
                pts.push([x, y]);
            }
            if rail {
                net.line_xo_drops[i] = pts;
            } else {
                unknown += 1;
            }
        }
    }
    for i in 0..n_lines {
        let l = i as u32;
        if net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l) {
            let kind = net.line_kind[i];
            crate::track::runs::share_ends(&mut net.line_runs[i], kind);
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LLT1") {
        r.1 += 4;
        net.saved_placer = Some(r.u()?);
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let mut ends = Vec::new();
            for _ in 0..r.u()? {
                let s = r.u()?;
                if s < net.node_count() as u64 && net.node_ok(s as u32) {
                    ends.push(s as u32);
                } else {
                    unknown += 1;
                }
            }
            if whole_rail(&net, i, &ltw_parent) {
                net.line_legacy_ends[i] = crate::track::runs::legacy_kept(&net.line_runs[i], ends);
            } else {
                unknown += 1;
            }
        }
    }
    if !ltw_counts.is_empty() || !ltw_parent.is_empty() {
        // T-5476: fold LTW1/LTW2 twin saves back into plain whole lines and drop twin slots.
        let mut rescaled = false;
        for (i, &n) in ltw_counts.iter().enumerate() {
            if n < 2 || !net.line_ok(i as u32) {
                continue;
            }
            let f = n as u32;
            let count = |x: u32| x.saturating_mul(f);
            let head = |h: u32| ((h as u64) / f as u64) as u32;
            let rate = |r: f32| r * (n as f32);
            net.line_trains[i] = net.line_trains[i].map(|v| v.map(count));
            if let Some(c) = &mut net.line_weekend[i].counts {
                *c = c.map(count);
            }
            net.line_weekend[i].headways = net.line_weekend[i].headways.map(head);
            net.line_tph[i] = net.line_tph[i].map(rate);
            if let Some(t) = net.line_tph_rest.get_mut(i) {
                *t = t.map(rate);
            }
            net.line_auto[i] = net.line_auto[i].map(|a| a.map(head));
            let x = &mut net.line_x[i];
            x.trains = x.trains.map(count);
            x.weekend_counts = x.weekend_counts.map(count);
            x.weekend_headways = x.weekend_headways.map(head);
            x.tph = x.tph.map(rate);
            x.auto = x.auto.map(head);
            rescaled = true;
        }
        if rescaled {
            net.rates_from_save = false;
            net.pace_from_save = false;
            net.settle_kept.clear();
            net.settle_kept_rest.clear();
        }
        let dropped: Vec<u32> = ltw_parent.iter().enumerate().filter_map(|(s, p)| p.map(|_| s as u32)).collect();
        if !dropped.is_empty() {
            manual.retain(|l| !dropped.contains(l));
            net.settle_kept.retain(|k| !dropped.contains(&k.0));
            net.settle_kept_rest.retain(|k| !dropped.contains(&k.0));
            for &s in dropped.iter().rev() {
                let si = s as usize;
                if si < net.line_moves.len() {
                    net.set_stored_moves(si, vec![]);
                }
                if let Some(o) = net.line_offset.get_mut(si) {
                    *o = [None; SLOTS];
                }
                if let Some(o) = net.line_offset_rest.get_mut(si) {
                    *o = [None; SLOTS];
                }
                let _ = net.set_line(s, None);
            }
        }
    }
    for l in manual {
        fold_manual(&mut net, l);
    }
    bump_tram_dwell(&mut net);
    net.take_touch();
    if !old_links.is_empty() {
        // body level 7's links (T-4826): which side of a node each end lies on comes from the derive, which a decode
        // leaves to `TrackWorld` (only a save with such links pays for it here)
        net.touch_all();
        let t = net.take_touch();
        net.derive(&t);
        fold_links(&mut net, &old_links);
        net.take_touch();
    }
    // T-6108: body levels 11-13 derived unset 3+ tracks from connections; store those ways once on load (below 11 they
    // already ran as laid, which is now the rule)
    if (body as u64) >= SET_BODY_LEVEL && (body as u64) < LAID_BODY_LEVEL {
        net.store_old_votes();
        net.take_touch();
    }
    Ok((net, bytes.len() - r.1 + unknown))
}

/// A piece's PIs and drawn-through points (`pis_out`); `thru` from its flags.
fn pis_in(r: &mut R, net: &Network, a: usize, thru: bool, cap: usize, fifths: bool) -> Result<(Vec<Pi>, Vec<Pi>), String> {
    let n = r.ux()?;
    let (mut px, mut py) = (net.node_x[a], net.node_y[a]);
    let mut pis = Vec::with_capacity(n.min(cap));
    for _ in 0..n {
        let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
        (px, py) = (x, y);
        let radius = r.u()? as f64 * QUANT;
        let level = lv_in(r, fifths)?;
        pis.push(Pi { x, y, radius, level });
    }
    let mut points = vec![];
    if thru {
        let (mut px, mut py) = (net.node_x[a], net.node_y[a]);
        for _ in 0..r.u()? {
            let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
            (px, py) = (x, y);
            points.push(Pi { x, y, radius: 0.0, level: lv_in(r, fifths)? });
        }
    }
    Ok((pis, points))
}

/// A node's or vertex's level: in fifths (`fifths`, TWT7 body level 10 up), else whole.
fn lv_in(r: &mut R, fifths: bool) -> Result<Lv, String> {
    let v = r.i()?;
    let l = if fifths { i16::try_from(v).ok().map(Lv::of_fifths) } else { i8::try_from(v).ok().map(Lv::of) };
    l.ok_or_else(|| format!("level {v}"))
}

/// TWT4 to TWT6's nodes and edges (`old_body`): the network as the converter reads it (07-saves "How old saves
/// load"). Each edge loads as one piece with its tracks, ways and joins as they were, so it runs as before.
fn read_old_body(bytes: &[u8], r: &mut R, unknown: &mut usize) -> Result<(Network, usize, usize), String> {
    let f = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
    let kind = match &bytes[..4] {
        b"TWT5" => FrameKind::Lcc,
        b"TWT6" => FrameKind::Merc,
        _ => FrameKind::Equirect,
    };
    let mut net = Network::new_in(kind, f(4), f(12), false);
    net.right_hand = r.u()? == 1;
    let n_nodes = r.ux()?;
    let (mut px, mut py) = (0.0, 0.0);
    for _ in 0..n_nodes {
        let id = net.alloc_node();
        let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
        (px, py) = (x, y);
        let level = lv_in(r, false)?;
        let flags = r.u()?;
        *unknown += (flags >> 12 != 0) as usize;
        net.set_node(id, Some(NodeData { x, y, level, flying: flags & 1 == 1 })).map_err(|e| format!("{e:?}"))?;
        if flags & 2 != 0 {
            let platform = r.u()? as u16;
            let name = r.s()?;
            net.set_station(id, Some(StationData { platform, name, named: flags >> 8 & 1 != 0, built: flags & 4 != 0, off: flags & 8 != 0, upgrades: (flags >> 4) as u8, berth: None, day: 0, one: (flags >> 9 & 3) as u8, fare: 0, own: String::new(), road: None, at: Default::default(), id: None })).map_err(|e| format!("{e:?}"))?;
        }
    }
    let n_edges = r.ux()?;
    let mut prev_a = 0i64;
    for _ in 0..n_edges {
        let id = net.alloc_edge();
        let a = prev_a + r.i()?;
        let b = a + r.i()?;
        prev_a = a;
        let tb = r.u()?;
        *unknown += (tb >> 17 != 0) as usize;
        let oneway = (tb >> 11 & 3) as u8;
        let (tracks, built, off, crossover, sep) = ((tb & 3) as u8, tb & 4 != 0, tb & 16 != 0, tb & 32 != 0, tb & 128 != 0);
        let kind = match (tb >> 8 & 7) as u8 {
            0 => TrackKind::from_hsr(tb & 64 != 0),
            k => TrackKind::from_u8(k).unwrap_or_else(|| {
                *unknown += 1;
                TrackKind::Regular
            }),
        };
        // T-2820: ends and sizes that cannot be are a damaged save, not a panic
        if a < 0 || b < 0 || a as usize >= n_nodes || b as usize >= n_nodes {
            return Err("bad edge".into());
        }
        let (pis, thru) = pis_in(r, &net, a as usize, tb & 8 != 0, bytes.len(), false)?;
        // the old model wrote 0 to 2 (left and right of a double); nothing was ever loose
        let mut join = |c: u64| if c == 3 { join_in(4, unknown) } else { join_in(c, unknown) };
        let tracks = if tracks == 1 { Tracks::single(oneway, [join(tb >> 13 & 3), join(tb >> 15 & 3)]) } else { Tracks::new(tracks) };
        net.set_edge(id, Some(EdgeData { a: a as u32, b: b as u32, tracks, pis, built, off, thru, kind, sep, day: 0, limit: if crossover { OLD_CROSSOVER_KMH } else { 0 }, ramp: 0, bundle: Default::default() })).map_err(|e| format!("{e:?}"))?;
        if crossover {
            net.loaded_crossovers.push(id);
        }
    }
    Ok((net, n_nodes, n_edges))
}

/// TWT7's body up to its lines (`body`). A field this build has no record for yet (a node's joins, a line set, a
/// track's purpose or offset profile, ways or partners other than its piece's own, more than two tracks) is counted
/// as unread, so the game refuses the save as newer rather than lose it.
/// `path_out`'s path. A slot the piece has no track in counts as unread. Without slots (body level 1, TWT4-6) an
/// entry runs on the first track of its piece that runs its way (`Network::entry_for`).
fn path_in(r: &mut R, net: &mut Network, n_edges: usize, dead_edge: &mut Option<u32>, spans: bool, unknown: &mut usize) -> Result<Vec<PathEntry>, String> {
    let mut path = vec![];
    let mut prev = 0i64;
    for _ in 0..r.u()? {
        let v = r.i()?;
        prev += v >> 1;
        let e = prev as u32;
        let live = (e as usize) < n_edges;
        let e = if live { e } else { *dead_edge.get_or_insert_with(|| net.alloc_edge()) };
        let dir = (v & 1) as u32;
        let p = if spans {
            let x = r.u()?;
            let (slot, part) = ((x % PART_STEP).checked_sub(1), x / PART_STEP);
            let n = if live { net.edge_recs[e as usize].n() as u64 } else { 0 };
            if slot.map_or(live, |s| s >= n) || part >= MAX_PARTS as u64 {
                *unknown += 1;
            }
            let part = if part < MAX_PARTS as u64 { part as u32 } else { 0 };
            net.span_entry(super::super::compile::TrackSpan { piece: e, slot: slot.filter(|&s| s < n).map(|s| s as u8), part, dir: dir as u8 })
        } else {
            net.entry_for(e, dir)
        };
        path.push(p);
    }
    Ok(path)
}

type OldLinks = Vec<(u32, usize, usize, u16)>;

fn read_body(bytes: &[u8], r: &mut R, unknown: &mut usize, body: &mut u32) -> Result<(Network, usize, usize, OldLinks), String> {
    let f = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
    let level = r.u()?;
    if level > BODY_LEVEL as u64 {
        return Err(NEWER_FORMAT.into());
    }
    *body = level as u32;
    let fifths = level >= FIFTHS_BODY as u64;
    let kind = FrameKind::from_u8(r.u()? as u8).ok_or("bad frame")?;
    let mut net = Network::new_in(kind, f(4), f(12), false);
    net.right_hand = r.u()? == 1;
    let n_nodes = r.ux()?;
    let (mut px, mut py) = (0.0, 0.0);
    for _ in 0..n_nodes {
        let id = net.alloc_node();
        let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
        (px, py) = (x, y);
        let level = lv_in(r, fifths)?;
        let flags = r.u()?;
        *unknown += (flags >> 1 != 0) as usize;
        net.set_node(id, Some(NodeData { x, y, level, flying: flags & 1 == 1 })).map_err(|e| format!("{e:?}"))?;
    }
    // stations; before body level 3 each with its platform length and one-track way, from 3 their platforms after them
    let records = level >= 3;
    // T-4035: platforms placed by track: (station's place, which platform, bundle + 1, slot, mid mm)
    let mut places: Vec<(usize, usize, u64, u64, u64)> = vec![];
    let mut stations: Vec<(usize, StationData)> = vec![];
    let mut node = 0usize;
    for _ in 0..r.u()? {
        node += r.ux()?;
        if node >= n_nodes {
            return Err("bad station".into());
        }
        let flags = r.u()?;
        *unknown += (flags >> if records { 3 } else { 5 } != 0) as usize;
        let upgrades = r.u()? as u8;
        let platform = if records { 0 } else { r.u()? as u16 };
        let name = r.s()?;
        let one = if records { 0 } else { (flags >> 3 & 3) as u8 };
        stations.push((node, StationData { platform, name, named: flags & 4 != 0, built: flags & 1 != 0, off: flags & 2 != 0, upgrades, berth: None, day: 0, one, fare: 0, own: String::new(), road: None, at: Default::default(), id: None }));
    }
    if records {
        // per station its platform beside the track along its node's axis and against it, their lengths
        let mut sides: Vec<[Option<u16>; 2]> = vec![[None; 2]; stations.len()];
        let mut k = 0usize;
        for _ in 0..r.u()? {
            k += r.ux()?;
            let flags = r.u()?;
            if flags >> 2 != 0 {
                *unknown += 1;
            }
            if flags & 2 != 0 {
                // T-4035: its track, resolved once the bundles are read
                let (bundle, slot, mm) = (r.u()?, r.u()?, r.u()?);
                places.push((k, (flags & 1) as usize, bundle, slot, mm));
            }
            if flags & 4 != 0 {
                r.u()?;
            }
            if flags & 8 != 0 {
                r.u()?;
            }
            let len = r.u()? as u16;
            let side = sides.get_mut(k).ok_or("bad platform")?.get_mut((flags & 1) as usize).unwrap();
            // a second platform beside one track is a layout this build cannot hold
            *unknown += side.is_some() as usize;
            *side = Some(len);
        }
        for ((_, d), s) in stations.iter_mut().zip(&sides) {
            (d.platform, d.one) = match *s {
                [Some(a), Some(b)] => {
                    *unknown += (a != b) as usize;
                    (a, 0)
                }
                [Some(a), None] => (a, 1),
                [None, Some(b)] => (b, 2),
                [None, None] => {
                    *unknown += 1;
                    (0, 0)
                }
            };
        }
    }
    let station_nodes: Vec<usize> = stations.iter().map(|s| s.0).collect();
    for (node, d) in stations {
        net.set_station(node as u32, Some(d)).map_err(|e| format!("{e:?}"))?;
    }
    // T-3973 (from `PURPOSE_BODY_LEVEL`): the line sets, each a purpose a track may hold; before it none are written.
    // T-5501: purposes are retired, so the sets are read past and dropped
    let mut n_purposes = 0;
    for _ in 0..r.u()? {
        for _ in 0..r.u()? {
            r.u32()?;
        }
        if level >= PURPOSE_BODY_LEVEL {
            n_purposes += 1;
        } else {
            *unknown += 1;
        }
    }
    let n_edges = r.ux()?;
    let mut edge_ids: Vec<u32> = Vec::with_capacity(n_edges);
    // body level 7's links: (piece, slot, its end, the link's number)
    let mut old_links: OldLinks = vec![];
    let mut prev_a = 0i64;
    for _ in 0..n_edges {
        let id = net.alloc_edge();
        edge_ids.push(id);
        let a = prev_a + r.i()?;
        let b = a + r.i()?;
        prev_a = a;
        let fl = r.u()?;
        *unknown += (fl >> 12 != 0) as usize;
        let kind = TrackKind::from_u8((fl >> 5 & 7) as u8).unwrap_or_else(|| {
            *unknown += 1;
            TrackKind::Regular
        });
        let (mut read, mut joins, mut planned, mut held, mut ids, mut sets, mut opens, mut offs) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        // body level 4 (T-4031): with the bundle's flag bit 8, each track's joins follow its varint; before, single
        // track's two were in the flags' bits 8-11. Body level 5 (T-4085): their bit 4, the track still in the blueprint;
        // body level 6 (T-4520): their bit 5, a constructed track held running both ways; body level 7 (T-4067): bits 6
        // and 7, an end linked by hand, its link after (body level 7 only; from level 8 a link is its pairs, and bits 8
        // and 9 say an end has an id, written after the joins, T-4826)
        let joined = level >= 4 && fl >> 8 & 1 != 0;
        let built = fl & 1 != 0;
        for _ in 0..r.u()? {
            let v = r.u()?;
            let purpose = level >= PURPOSE_BODY_LEVEL && v >> 2 & 3 == 1;
            if purpose && r.ux()? >= n_purposes {
                *unknown += 1;
            }
            let j = if joined { r.u()? } else { 0 };
            let mut ends = [join_in(j & 3, unknown), join_in(j >> 2 & 3, unknown)];
            let mut end_ids = [0u32; 2];
            for (end, at) in ends.iter_mut().enumerate() {
                if level >= 7 && j >> (6 + end) & 1 != 0 {
                    let k = if level < CONNS_BODY_LEVEL as u64 { Some(r.u()?) } else { None };
                    if *at != Join::Auto || k.is_some_and(|k| k > u16::MAX as u64) {
                        *unknown += 1;
                    } else {
                        *at = Join::Link;
                        if let Some(k) = k {
                            old_links.push((id, joins.len(), end, k as u16));
                        }
                    }
                }
            }
            for (end, i) in end_ids.iter_mut().enumerate() {
                if level >= CONNS_BODY_LEVEL as u64 && j >> (CONNS_ID_BIT as usize + end) & 1 != 0 {
                    *i = u32::try_from(r.u()?).unwrap_or_else(|_| {
                        *unknown += 1;
                        0
                    });
                }
            }
            ids.push(end_ids);
            joins.push(ends);
            // a planned track on a blueprint bundle is no state the model holds: blueprint as the bundle is, counted unread
            let p = level >= 5 && j >> 4 & 1 != 0;
            planned.push(p && built);
            held.push(level >= 6 && j >> 5 & 1 != 0);
            sets.push(level >= SET_BODY_LEVEL && j >> SET_BIT & 1 != 0);
            opens.push(if level >= OPEN_BODY_LEVEL { ((j >> OPEN_BIT) & 3) as u8 } else { 0 });
            if j >> match level { 0..=4 => 4, 5 => 5, 6 => 6, l if l < CONNS_BODY_LEVEL as u64 => CONNS_ID_BIT, l if l < SET_BODY_LEVEL => CONNS_ID_BIT + 2, l if l < OPEN_BODY_LEVEL => SET_BIT + 1, _ => OPEN_BIT + 2 } != 0 || p && !built {
                *unknown += 1;
            }
            if v >> 2 & 3 != 0 && !purpose {
                *unknown += 1;
            }
            // the offset profile (body level 12, T-4727): a base offset alone; spread zones are counted unread
            let mut base = None;
            if v >> 4 & 1 != 0 {
                let c = r.i()?;
                let zones = r.u()?;
                for _ in 0..zones {
                    (r.u()?, r.u()?, r.i()?, r.u()?);
                }
                // (i16::MIN has no opposite for the other way along; 0 is kept on 2+ tracks below)
                match i16::try_from(c) {
                    Ok(c) if level >= OFFSET_BODY_LEVEL && zones == 0 && c != i16::MIN => base = Some(c),
                    _ => *unknown += 1,
                }
            }
            offs.push(base);
            read.push(((v & 3) as u8, (v >> 5).checked_sub(1).map(|p| p.min(u8::MAX as u64) as u8)));
        }
        if !(1..=super::super::tracks::MAX_TRACKS).contains(&read.len()) {
            *unknown += 1;
            read = file_tracks(&Tracks::new(2), net.right_hand);
        }
        let n = read.len() as u8;
        let oneway = if n == 1 { read[0].0 } else { 0 };
        let mut tracks = if n == 1 { Tracks::single(oneway, [Join::Auto; 2]) } else { Tracks::from_recs(tracks_in(&read, net.right_hand, unknown)) };
        // (a bundle's ways and partners are checked as they are read, `tracks_in`)
        if n == 1 && read != file_tracks(&tracks, net.right_hand) {
            *unknown += 1;
        }
        if level < 4 && n == 1 {
            joins = vec![[join_in(fl >> 8 & 3, unknown), join_in(fl >> 10 & 3, unknown)]];
        } else if level >= 4 && fl >> 10 & 3 != 0 {
            *unknown += 1;
        }
        for (s, ((((((t, j), &p), &h), i), &st), &op)) in tracks.recs_mut().iter_mut().zip(&joins).zip(&planned).zip(&held).zip(&ids).zip(&sets).zip(&opens).enumerate() {
            t.set = st && n >= 2 || level < WAYS_BODY_LEVEL && n == 2 && t.way != 0 && t.way != super::super::compile::default_way(2, s, net.right_hand);
            t.join = *j;
            t.end = *i;
            t.planned = p;
            t.held = h;
            if op != 0 && (n < 2 || t.set) {
                *unknown += 1;
            } else {
                t.opened = op;
            }
        }
        // a held track with no planned track beside it (or itself planned) is no state the model holds
        for s in 0..tracks.n() as usize {
            if tracks.recs()[s].held && !tracks.holds(s) {
                *unknown += 1;
                tracks.recs_mut()[s].held = false;
            }
        }
        // T-4727, T-4865, T-5091: each track's base offset (`TrackRec::off`), if stored
        for (t, &o) in tracks.recs_mut().iter_mut().zip(&offs) {
            t.off = o.filter(|&c| c != 0 || n >= 2);
        }
        if !tracks.valid() {
            // a join this build cannot hold (left or right on a bundle): kept as the old rule's
            *unknown += 1;
            tracks = if n == 1 { Tracks::single(oneway, [Join::Auto; 2]) } else { Tracks::new(n) };
        }
        if a < 0 || b < 0 || a as usize >= n_nodes || b as usize >= n_nodes {
            return Err("bad edge".into());
        }
        let (pis, thru) = pis_in(r, &net, a as usize, fl & 4 != 0, bytes.len(), fifths)?;
        net.set_edge(id, Some(EdgeData { a: a as u32, b: b as u32, tracks, pis, built: fl & 1 != 0, off: fl & 2 != 0, thru, kind, sep: fl & 16 != 0, day: 0, limit: if fl & 8 != 0 { OLD_CROSSOVER_KMH } else { 0 }, ramp: 0, bundle: Default::default() })).map_err(|e| format!("{e:?}"))?;
        if fl & 8 != 0 {
            net.loaded_crossovers.push(id);
        }
        if level >= 4 && !built && (fl >> 9 & 1) != 0 {
            net.auto_turnbacks.push(id);
        }
    }
    if level >= CONNS_BODY_LEVEL as u64 {
        // each node's pairs of track end ids
        for _ in 0..r.u()? {
            let node = r.ux()?;
            let mut pairs = vec![];
            for _ in 0..r.u()? {
                pairs.push((u32::try_from(r.u()?).unwrap_or(0), u32::try_from(r.u()?).unwrap_or(0)));
            }
            if node >= n_nodes || !net.node_ok(node as u32) {
                *unknown += 1;
            } else {
                net.set_conns(node as u32, pairs);
            }
        }
    }
    let mut by_node: Vec<(u32, Vec<PlatformAt>)> = vec![];
    for (k, which, bundle, slot, mm) in places {
        let node = station_nodes[k] as u32;
        let one = net.station_one(node);
        let fits = one == 0 || one as usize == which + 1;
        if bundle == 0 {
            if fits {
                net.load_table.stations.entry(node).or_default().push(slot.min(u8::MAX as u64) as u8);
            } else {
                *unknown += 1;
            }
            continue;
        }
        let at = edge_ids.get(bundle as usize - 1).and_then(|&e| net.edge_recs[e as usize].recs().get(slot as usize).map(|t| PlatformAt::On { piece: e, key: t.key, along: where_on(&net, node, e, mm), face: 0 }));
        match at {
            Some(at) if fits => match by_node.last_mut().filter(|x| x.0 == node) {
                Some(x) => x.1.push(at),
                None => by_node.push((node, vec![at])),
            },
            _ => *unknown += 1,
        }
    }
    for (node, list) in by_node {
        if let Some(mut d) = net.station_data(node) {
            d.at = PlatformsAt(list);
            net.set_station(node, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
    }
    Ok((net, n_nodes, n_edges, old_links))
}

/// T-4826: body level 7's links (piece, slot, end, link number) as ids and pairs: each node holding one is converted
/// (`Network::convert_node`, so every end there has an id and `Auto`'s connections are pairs), then the linked ends
/// holding one number across the node are paired, which is what the link meant.
pub(crate) fn fold_links(net: &mut Network, links: &[(u32, usize, usize, u16)]) {
    let mut nodes: Vec<u32> = links.iter().filter(|l| net.edge_ok(l.0)).map(|l| net.end_node(l.0, l.2 as u32)).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let mut next = net.next_end;
    for n in nodes {
        let mut pairs = net.conns_at(n).to_vec();
        if let Some(cv) = net.convert_node(n, &mut next) {
            for (e, t) in cv.edges {
                net.edge_recs[e as usize] = t;
            }
            pairs = cv.conns;
        }
        let side = |e: u32, w: usize| {
            let p = &net.node_ports[n as usize];
            p.find(e, w as u32).map(|j| p.side[j])
        };
        let here: Vec<&(u32, usize, usize, u16)> = links.iter().filter(|l| net.edge_ok(l.0) && net.end_node(l.0, l.2 as u32) == n).collect();
        let id = |l: &(u32, usize, usize, u16)| net.edge_recs[l.0 as usize].recs().get(l.1).map_or(0, |t| t.end[l.2]);
        for (i, x) in here.iter().enumerate() {
            for y in &here[i + 1..] {
                if x.3 == y.3 && side(x.0, x.2) != side(y.0, y.2) && id(x) != 0 && id(y) != 0 {
                    pairs.push((id(x), id(y)));
                }
            }
        }
        net.next_end = net.next_end.max(next);
        net.set_conns(n, pairs);
    }
}

/// T-4550: an `LMV1` block (`encode`): the moved trains and the lines with auto-space on, refused as damaged where a move is
/// none a build writes or a line is past the save's.
fn read_lmv1(r: &mut R, net: &mut Network, n_lines: usize) -> Result<(), String> {
    let mut by_line: Vec<Vec<Move>> = vec![vec![]; n_lines];
    for _ in 0..r.u()? {
        let (i, run, with, row) = (r.ux()?, r.u()?, r.u()?, r.u()?);
        let at = f64::from_bits(r.u()?);
        let secs = u32::try_from(r.u()?).map_err(|_| "LMV1: seconds past f32 bits")?;
        let m = Move::new(run.min(2) as u8, at, f32::from_bits(secs), if with == 1 { MoveKind::With } else { MoveKind::Own }, row.min(DAY_ROWS as u64) as u8);
        if i >= n_lines || with > 1 || !moves::saveable(&m) {
            return Err(format!("LMV1: a moved train no build writes ({i} {run} {with} {row} {at} {})", m.secs));
        }
        by_line[i].push(m);
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        if i >= n_lines {
            return Err(format!("LMV1: auto-space on line {i} of {n_lines}"));
        }
        if net.line_autospace.len() <= i {
            net.line_autospace.resize(i + 1, false);
        }
        net.line_autospace[i] = true;
    }
    for (i, v) in by_line.into_iter().enumerate().filter(|(_, v)| !v.is_empty()) {
        net.set_stored_moves(i, v);
    }
    Ok(())
}

/// T-3921: a tram line standing the old tram default (15 s dwell, 120 s turnaround) stands the
/// new one; players cannot set dwell, so only lines made before stand 15 s. Any other value stays.
fn bump_tram_dwell(net: &mut Network) {
    let now = TrackKind::Tram.spec();
    for l in 0..net.line_count() {
        let i = l as u32;
        if net.line_ok(i) && net.line_bus[l].is_none() && net.line_ferry[l].is_none() && (net.line_dwell[l], net.line_turn[l]) == (15.0, now.turnaround_s) && net.line_tram(i) {
            net.line_dwell[l] = now.dwell_s;
        }
    }
}

/// T-3542: an `LPD1` block (`encode`): the rows, the midday and afternoon rows, then the slots they
/// split off seeded from the high row's (`Network::seed_slots`) and set to what was saved.
fn read_lpd1(r: &mut R, net: &mut Network, n_lines: usize, level: u32) -> Result<(), String> {
    let rows = |v: u64| (v as usize).clamp(ROWS_MIN, ROWS_MAX) as u8;
    net.rows_default = rows(r.u()?);
    for _ in 0..r.u()? {
        let (i, v) = (r.ux()?, r.u()?);
        if i < n_lines { net.line_rows[i] = if v == 0 { 0 } else { rows(v) }; }
    }
    if level <= OLD_BUS_ROWS && net.rows_default as usize != ROWS_MIN { pin_old_buses(net, n_lines); }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let mut v = [0u32; 8];
        for x in v.iter_mut() { *x = r.u()?.min(u32::MAX as u64) as u32; }
        if i < n_lines {
            let x = &mut net.line_x[i];
            (x.trains, x.auto, x.weekend_counts, x.weekend_headways) = ([v[0], v[1]], [v[2], v[3]], [v[4], v[5]], [v[6], v[7]]);
        }
    }
    let old = net.period_slot();
    if net.refresh_slots() { net.seed_slots(old); }
    let mask = r.u()?;
    let extra: Vec<usize> = [1, 2].into_iter().filter(|&s| mask >> (s - 1) & 1 == 1).collect();
    if extra.is_empty() { return Ok(()); }
    let bits = |r: &mut R| -> Result<f32, String> { Ok(f32::from_bits(r.u32()?)) };
    let n = r.ux()?;
    for i in 0..n {
        for &k in &extra {
            let (p, s, c) = (bits(r)?, bits(r)?, bits(r)?);
            // a slot this build does not work out (it reads the lines' rows otherwise) is left as made
            if i < n_lines && net.slot_worked(k) {
                net.line_phase.resize(net.line_phase.len().max(i + 1), [0.0; SLOTS]);
                net.line_split.resize(net.line_split.len().max(i + 1), [0.5; SLOTS]);
                net.line_pace.resize(net.line_pace.len().max(i + 1), [0.0; SLOTS]);
                (net.line_phase[i][k], net.line_split[i][k], net.line_pace[i][k]) = (p, s, c);
            }
        }
    }
    for day in 0..r.u()? {
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for &k in &extra {
                let v = bits(r)?;
                if i < n_lines && net.slot_worked(k) {
                    if day == 0 { net.line_tph[i][k] = v } else { net.line_tph_rest[i][k] = v }
                }
            }
        }
        // the kept lines seeded into these slots give way to the saved ones
        (if day == 0 { &mut net.settle_kept } else { &mut net.settle_kept_rest }).retain(|x| !extra.contains(&x.1));
        for _ in 0..r.u()? {
            let (l, lev, rate, trip, trains) = (r.u32()?, r.ux()?, r.u32()?, r.u()?, r.u32()?);
            if (l as usize) < n_lines && extra.contains(&lev) && net.slot_worked(lev) {
                (if day == 0 { &mut net.settle_kept } else { &mut net.settle_kept_rest }).push((l, lev, rate, trip, trains));
            }
        }
    }
    Ok(())
}

/// T-3767: a save from before bus and ferry lines followed the game's rows and hours (`OLD_BUS_ROWS`): each
/// following the game's, in a game of other rows or hours, takes three rows and the default hours as its own.
fn pin_old_buses(net: &mut Network, n_lines: usize) {
    for i in 0..n_lines {
        if (net.line_bus[i].is_none() && net.line_ferry[i].is_none()) || net.line_rows[i] != 0 { continue; }
        net.line_rows[i] = ROWS_MIN as u8;
        net.line_x[i].hours = CUTS_DEFAULT;
    }
}

/// A line saved in manual mode (T-3023) whose stops and path read the same both ways, `[A, B, C, B, A]`,
/// becomes the open line `[A, B, C]` run both ways; any other list stays as it is (T-3109).
pub(super) fn fold_manual(net: &mut Network, l: u32) {
    let Some(mut d) = net.line_data(l) else { return };
    let (n, m) = (d.stops.len(), d.path.len());
    if n < 3 || n % 2 == 0 || (0..n).any(|i| d.stops[i] != d.stops[n - 1 - i]) || (0..m).any(|i| app_entry(d.path[i]) != app_entry(d.path[m - 1 - i]) ^ 1) {
        return;
    }
    d.stops.truncate(n / 2 + 1);
    d.path.truncate(m / 2);
    d.hand = false;
    d.one_way = false;
    d.back = None;
    let _ = net.set_line(l, Some(d));
}
