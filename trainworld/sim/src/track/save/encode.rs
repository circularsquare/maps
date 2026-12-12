//! Encoding a network into TWT7 (and TWT4-6 for old-format tests).

use super::super::bus::keep::KeepLink;
use super::super::frame::FrameKind;
use super::super::geom::Lv;
use super::super::moves::{self, Move, MoveKind};
use super::super::net::{path_dir, path_edge, EdgeData, GroupLook, Join, Network, OuterGroup, PathEntry, PlatformAt, PlatformPlace, SavedStops, TrackRec, DAY_UNKNOWN};
use super::super::params::*;
use super::{
    daily_saveable, ease_valid, edge_kind_bits, face_saveable, file_tracks, keyed_piece, one_way_default, plat_slot,
    push_valid, put_place, put_slot, W, BODY_LEVEL, CONNS_BODY_LEVEL, CONNS_ID_BIT, FIFTHS_BODY, MAGIC, MAGIC_TWT5, MAGIC_TWT6,
    MAGIC_TWT7, OFFSET_BODY_LEVEL, OPEN_BIT, OPEN_BODY_LEVEL, PART_STEP, SET_BIT, SET_BODY_LEVEL, WAYS_BODY_LEVEL,
};

enum OutPlace {
    At(PlatformAt),
    Slot(u8),
}

/// Line `l`'s stop blocks from an older save not yet loaded (`load_table`, for `convert_frame`); empty once loaded.
fn saved_stops(net: &Network, l: u32) -> &SavedStops {
    static NONE: SavedStops = SavedStops { ones: Vec::new(), picks: Vec::new(), plats: Vec::new() };
    net.load_table.lines.get(l as usize).unwrap_or(&NONE)
}

/// A line's path: its count, then per entry the piece as a delta from the last and its direction, and with `spans`
/// (TWT7 body level 2, T-3954) the slot + 1 of the track it runs on (`compile::TrackSpan`, 0 on a piece no longer
/// there), plus 17 times its part (T-4037, `net::path_part`: 0 on a piece no anchor cuts, so every older save's
/// bytes; an older reader takes a part as a slot past the piece and counts it unread).
fn path_out(w: &mut W, net: &Network, path: &[PathEntry], edge_id: &[u32], spans: bool) {
    w.u(path.len() as u64);
    let mut prev = 0i64;
    for &p in path {
        let s = spans.then(|| net.span_of(p));
        // T-2820: a broken line's deleted edge is written as none (`edge_id`'s u32::MAX); so is an entry whose track its
        // piece no longer has (a track deleted under a broken line), since a live piece with no slot reads as a newer
        // build's
        let gone = s.is_some_and(|s| s.slot.is_none());
        let v = if gone { u32::MAX } else { edge_id.get(path_edge(p) as usize).copied().unwrap_or(u32::MAX) } as i64;
        w.i(((v - prev) << 1) | path_dir(p) as i64);
        prev = v;
        if let Some(s) = s {
            w.u(s.slot.map_or(0, |s| s as u64 + 1) + PART_STEP * s.part as u64);
        }
    }
}

/// Encode the network's inputs, as TWT7.
pub fn encode(net: &Network) -> Vec<u8> {
    encode_as(net, false, BODY_LEVEL, &net.auto_turnbacks)
}

/// T-5049: encode the network's inputs as TWT7, marking blueprint auto-placed turnback crossovers in `auto_xos`
/// via TWT7 bundle flag bit 9 so they survive save/reload.
pub fn encode_with_auto(net: &Network, auto_xos: &[u32]) -> Vec<u8> {
    encode_as(net, false, BODY_LEVEL, auto_xos)
}

/// T-3953: the network as builds before the track rework wrote it (TWT4, TWT5 or TWT6 by its frame), for the tests of
/// how old saves convert.
#[cfg(test)]
pub(crate) fn encode_old(net: &Network) -> Vec<u8> {
    encode_as(net, true, 0, &[])
}

/// T-4826: the network as body level 7 wrote it, links numbered by their node, for the tests of how a save with links loads.
#[cfg(test)]
pub(crate) fn encode_level7(net: &Network) -> Vec<u8> {
    encode_as(net, false, 7, &[])
}

/// T-4775: the network as body level 9 wrote it (no track's way set by the player), for the tests of how such a save loads.
#[cfg(test)]
pub(crate) fn encode_level9(net: &Network) -> Vec<u8> {
    encode_as(net, false, 9, &[])
}

/// T-6082: the network as body level 12 wrote it (doubles carry no set flag), for the tests of how such a save loads.
#[cfg(test)]
pub(crate) fn encode_level12(net: &Network) -> Vec<u8> {
    encode_as(net, false, 12, &[])
}

/// T-6108: the network as body level 13 wrote it (unset 3+ tracks took their ways from connections), for load-step tests.
#[cfg(test)]
pub(crate) fn encode_level13(net: &Network) -> Vec<u8> {
    encode_as(net, false, 13, &[])
}

#[cfg(test)]
pub(crate) fn encode_at(net: &Network, level: u32) -> Vec<u8> {
    encode_as(net, false, level, &[])
}

fn encode_as(net: &Network, old: bool, level: u32, auto_xos: &[u32]) -> Vec<u8> {
    encode_placer(net, old, level, auto_xos, Some(super::PLACER_VERSION))
}

// Reprojection before load must not mark a repair or retry as already attempted.
pub(super) fn converted(net: &Network) -> Vec<u8> {
    encode_placer(net, false, BODY_LEVEL, &net.auto_turnbacks, net.saved_placer)
}

fn encode_placer(net: &Network, old: bool, level: u32, auto_xos: &[u32], placer: Option<u64>) -> Vec<u8> {
    let nodes: Vec<u32> = (0..net.node_count() as u32).filter(|&n| net.node_ok(n)).collect();
    let edges: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).collect();
    let lines: Vec<u32> = (0..net.line_count() as u32).filter(|&l| net.line_ok(l)).collect();
    let mut node_id = vec![u32::MAX; net.node_count()];
    for (i, &n) in nodes.iter().enumerate() {
        node_id[n as usize] = i as u32;
    }
    let mut edge_id = vec![u32::MAX; net.edge_count()];
    for (i, &e) in edges.iter().enumerate() {
        edge_id[e as usize] = i as u32;
    }
    let mut w = W(vec![]);
    if old {
        old_body(&mut w, net, &nodes, &edges, &node_id);
    } else {
        body_at(&mut w, net, &nodes, &edges, &node_id, level, auto_xos);
    }
    w.u(lines.len() as u64);
    for &l in &lines {
        let d = net.line_data(l).unwrap();
        w.s(&d.name);
        w.u(d.colour as u64);
        for t in if d.trains.is_some() { [0.0; 3] } else { d.tph } {
            w.tenth(t);
        }
        w.u(d.trains.is_some() as u64);
        if let Some(trains) = d.trains { for count in trains { w.u(count as u64); } }
        w.tenth(d.dwell_s);
        w.tenth(d.turnaround_s);
        w.u(d.cars as u64);
        w.u(d.stops.len() as u64);
        let mut prev = 0i64;
        for &s in &d.stops {
            let v = node_id.get(s as usize).copied().unwrap_or(u32::MAX) as i64;
            w.i(v - prev);
            prev = v;
        }
        // T-3959, T-3960 (body level 3): 1 + stored pick count (never 0: pre-T-5677 builds read 0 as "none stored");
        // loaded/new saves write 1 (stand-ins live in `LRS1`), older saves not yet loaded write back `load_table`.
        if !old {
            let picks = &saved_stops(net, l).picks;
            for &s in &d.stops {
                let ms: Vec<u32> = picks.iter().filter(|x| x.0 == s).filter_map(|x| node_id.get(x.1 as usize).copied().filter(|&v| v != u32::MAX)).collect();
                w.u(1 + ms.len() as u64);
                for v in ms {
                    w.u(v as u64);
                }
            }
        }
        path_out(&mut w, net, &d.path, &edge_id, !old);
        // T-3954 (body level 2): the return run the line keeps, routed (`Network::line_back`): 0 none, else 1, its
        // stops as the line's, its path as spans
        if !old {
            match &net.line_back[l as usize] {
                None => w.u(0),
                Some(b) => {
                    w.u(1);
                    w.u(b.stops.len() as u64);
                    let mut prev = 0i64;
                    for &s in &b.stops {
                        let v = node_id.get(s as usize).copied().unwrap_or(u32::MAX) as i64;
                        w.i(v - prev);
                        prev = v;
                    }
                    path_out(&mut w, net, &b.path, &edge_id, true);
                }
            }
        }
    }
    // Optional trailing inputs: older TWT4 readers safely ignore this extension.
    w.0.extend_from_slice(b"LUI1");
    w.u(net.next_line_number as u64);
    w.u(lines.len() as u64);
    for &l in &lines { w.s(&net.line_symbol[l as usize]); }
    // T-197: the player's station links, after LUI1 and only when there are any, so a network
    // without links encodes exactly as before and older readers stop at LUI1.
    let links: Vec<[u32; 2]> = net.links_live().collect();
    if !links.is_empty() {
        w.0.extend_from_slice(b"LNK1");
        w.u(links.len() as u64);
        for [a, b] in links {
            w.u(node_id[a as usize] as u64);
            w.u(node_id[b as usize] as u64);
        }
    }
    // T-625: the lines whose train counts follow a headway, after LNK1 and only when there are any
    let autos: Vec<(usize, [u32; 3])> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_auto[l as usize].map(|a| (i, a))).collect();
    if !autos.is_empty() {
        w.0.extend_from_slice(b"LAU1");
        w.u(autos.len() as u64);
        for (i, a) in autos {
            w.u(i as u64);
            for s in a { w.u(s as u64); }
        }
    }
    // T-817: the lines running high-speed trains, after LAU1 and only when there are any
    let fast: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_fast[l as usize]).map(|(i, _)| i).collect();
    if !fast.is_empty() {
        w.0.extend_from_slice(b"LHS1");
        w.u(fast.len() as u64);
        for i in fast { w.u(i as u64); }
    }
    // T-1464, T-1465: the bus lines' routes, after LHS1 and only when there are any: count, then per
    // line its index, constructed (1/0), point count and per point its mm deltas from the previous
    // and its `bus::K_*` bits
    let buses: Vec<(usize, &super::super::bus::BusRoute)> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_bus[l as usize].as_ref().map(|r| (i, r))).collect();
    if !buses.is_empty() {
        w.0.extend_from_slice(b"LBS2");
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
    // T-1787: the settled rates of the lines with trains, to the bit (count, then index and three
    // f32 bits), then the circling lines the settle kept (count, then index, level, rate bits, round
    // trip bits, trains), after LBS2 and only once a settle has run
    let mut index = vec![u32::MAX; net.line_count()];
    for (i, &l) in lines.iter().enumerate() { index[l as usize] = i as u32; }
    let rated: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_trains[l as usize].is_some()).map(|(i, _)| i).collect();
    if net.rates_settled && !rated.is_empty() {
        w.0.extend_from_slice(b"LRT1");
        w.u(rated.len() as u64);
        for i in rated {
            w.u(i as u64);
            // T-3542: per row, each from its slot, as before slots: a line of three rows has no others
            for r in net.rows_of(net.line_tph[lines[i] as usize]) { w.u(r.to_bits() as u64); }
        }
        // T-3542: the rows' slots; the midday and afternoon slots' go in LPD1
        let kept: Vec<_> = net.settle_kept.iter().filter(|k| ROW_SLOT.contains(&k.1) && index.get(k.0 as usize).is_some_and(|&i| i != u32::MAX)).collect();
        w.u(kept.len() as u64);
        for &(l, lev, rate, trip, trains) in kept {
            w.u(index[l as usize] as u64);
            w.u(SLOT_ROW[lev] as u64);
            w.u(rate as u64);
            w.u(trip);
            w.u(trains as u64);
        }
    }
    // T-1791: the line groups, after LRT1 and only when there are any: count, then per
    // line its index and group; then count, then per named group its number and name
    let grouped: Vec<(usize, u32)> = lines.iter().enumerate().filter(|(_, &l)| net.line_group[l as usize] != 0).map(|(i, &l)| (i, net.line_group[l as usize])).collect();
    if !grouped.is_empty() {
        w.0.extend_from_slice(b"LGR1");
        w.u(grouped.len() as u64);
        for &(i, g) in &grouped {
            w.u(i as u64);
            w.u(g as u64);
        }
        let mut names: Vec<(u32, &str)> = vec![];
        for &l in &lines {
            let (g, s) = (net.line_group[l as usize], net.line_group_name[l as usize].as_str());
            if g != 0 && !s.is_empty() && !names.iter().any(|x| x.0 == g) { names.push((g, s)); }
        }
        w.u(names.len() as u64);
        for (g, s) in names {
            w.u(g as u64);
            w.s(s);
        }
    }
    // T-1813: the groups' bullets set by hand, after LGR1: count, then per group its number, text
    // and colour (0 for none, else the colour + 1)
    let mut looks: Vec<(u32, &GroupLook)> = vec![];
    for &l in &lines {
        let (g, k) = (net.line_group[l as usize], &net.line_group_look[l as usize]);
        if g != 0 && *k != GroupLook::default() && !looks.iter().any(|x| x.0 == g) { looks.push((g, k)); }
    }
    if !looks.is_empty() {
        w.0.extend_from_slice(b"LGL1");
        w.u(looks.len() as u64);
        for (g, k) in looks {
            w.u(g as u64);
            w.s(&k.symbol);
            w.u(k.colour.map_or(0, |c| c as u64 + 1));
        }
    }
    // T-1813: the Lines and Stations tabs' hand order: count, then the lines' indices first
    // first; then the same for nodes
    let rank_of = |rank: &[u32], id: u32| rank.get(id as usize).copied().unwrap_or(0);
    let mut lo: Vec<(u32, usize)> = lines.iter().enumerate().filter_map(|(i, &l)| Some((rank_of(&net.line_rank, l), i)).filter(|x| x.0 > 0)).collect();
    let mut no: Vec<(u32, usize)> = nodes.iter().enumerate().filter_map(|(i, &k)| Some((rank_of(&net.node_rank, k), i)).filter(|x| x.0 > 0)).collect();
    if !lo.is_empty() || !no.is_empty() {
        lo.sort_unstable();
        no.sort_unstable();
        w.0.extend_from_slice(b"LOR1");
        for v in [lo, no] {
            w.u(v.len() as u64);
            for (_, i) in v {
                w.u(i as u64);
            }
        }
    }
    // T-1925: the lines' departure phases, after LOR1 and only when some line has one: count, then
    // per line its index and three f32 bits
    let phased: Vec<(usize, [f32; ROWS])> = lines.iter().enumerate().map(|(i, &l)| (i, net.rows_of(net.line_phase_of(l)))).filter(|x| x.1 != [0.0; ROWS]).collect();
    if !phased.is_empty() {
        w.0.extend_from_slice(b"LPH1");
        w.u(phased.len() as u64);
        for (i, p) in phased {
            w.u(i as u64);
            for x in p { w.u(x.to_bits() as u64); }
        }
    }
    // T-2972: where the lines' spare time stands, after LPH1 and only when some line's is not half at
    // each end: count, then per line its index and three f32 bits
    let split: Vec<(usize, [f32; ROWS])> = lines.iter().enumerate().map(|(i, &l)| (i, net.rows_of(net.line_split_of(l)))).filter(|x| x.1 != [0.5; ROWS]).collect();
    if !split.is_empty() {
        w.0.extend_from_slice(b"LSP1");
        w.u(split.len() as u64);
        for (i, p) in split {
            w.u(i as u64);
            for x in p { w.u(x.to_bits() as u64); }
        }
    }
    // T-2193: the ports and the ferry lines, after LPH1 and only when there are any: count, then per
    // port its node index and its berth's mm deltas from the node; count, then per ferry line its
    // index, constructed (1/0), point count and per point its mm deltas from the previous, its
    // `ferry::K_*` kind and its speed in mm/s
    let ports: Vec<(usize, [f64; 2])> = nodes.iter().enumerate().filter_map(|(i, &n)| net.station_berth(n).filter(|_| net.is_station(n)).map(|b| (i, b))).collect();
    let ferries: Vec<(usize, &super::super::ferry::FerryRoute)> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_ferry[l as usize].as_ref().map(|r| (i, r))).collect();
    if !ports.is_empty() || !ferries.is_empty() {
        w.0.extend_from_slice(b"LFR3");
        w.u(ports.len() as u64);
        for (i, b) in ports {
            let n = nodes[i] as usize;
            w.u(i as u64);
            w.mm(b[0] - net.node_x[n]);
            w.mm(b[1] - net.node_y[n]);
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
                w.u(super::super::ferry::v_mm(v));
                (px, py) = (p[0], p[1]);
            }
        }
    }
    // T-2217: the station buildings, after LFR3 and only when there are any: count, then per building
    // its name, corner count and corners as mm deltas from the previous (the first from 0, 0)
    let halls: Vec<&super::super::building::Building> = net.buildings.iter().flatten().collect();
    if !halls.is_empty() {
        w.0.extend_from_slice(b"BLD1");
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
    // T-2871: the build days, last, in the dense order of the constructed stations, edges and lines
    // (each list its count, then its days as deltas from the previous). A network with no known day
    // (an older save played on with no edit) writes nothing, so it saves back to the same bytes
    let stations: Vec<u32> = nodes.iter().filter(|&&n| net.is_station(n) && net.station_built(n)).map(|&n| net.station_day(n)).collect();
    let built_edges: Vec<u32> = edges.iter().filter(|&&e| net.edge_built[e as usize]).map(|&e| net.edge_day[e as usize]).collect();
    let built_lines: Vec<u32> = lines.iter().filter(|&&l| net.route_built(l)).map(|&l| net.line_day[l as usize]).collect();
    if stations.iter().chain(&built_edges).chain(&built_lines).any(|&d| d > DAY_UNKNOWN) {
        w.0.extend_from_slice(b"LBD1");
        for list in [&stations, &built_edges, &built_lines] {
            w.u(list.len() as u64);
            let mut prev = 0i64;
            for &d in list {
                w.i(d as i64 - prev);
                prev = d as i64;
            }
        }
    }
    let spaced: Vec<(usize, u32)> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_bus[l as usize].as_ref().filter(|r| r.spacing > 0).map(|r| (i, r.spacing))).collect();
    if !spaced.is_empty() {
        w.0.extend_from_slice(b"LBP1");
        w.u(spaced.len() as u64);
        for (i, m) in spaced {
            w.u(i as u64);
            w.u(m as u64);
        }
    }
    let hand: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_hand[l as usize]).map(|(i, _)| i).collect();
    if !hand.is_empty() {
        w.0.extend_from_slice(b"LHO1");
        w.u(hand.len() as u64);
        for i in hand { w.u(i as u64); }
    }
    let by_hand: Vec<(usize, &[[f64; 2]])> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_bus[l as usize].as_ref().and_then(|r| r.hand.as_deref()).map(|h| (i, h))).collect();
    if !by_hand.is_empty() {
        w.0.extend_from_slice(b"LBH1");
        w.u(by_hand.len() as u64);
        for (i, stops) in by_hand {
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
    let flipped: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_one_way[l as usize] != one_way_default(net, l as usize)).map(|(i, _)| i).collect();
    if !flipped.is_empty() {
        w.0.extend_from_slice(b"LOW1");
        w.u(flipped.len() as u64);
        for i in flipped { w.u(i as u64); }
    }
    let limited: Vec<(usize, u16)> = lines.iter().enumerate().filter(|(_, &l)| net.line_limit[l as usize] > 0).map(|(i, &l)| (i, net.line_limit[l as usize])).collect();
    if !limited.is_empty() {
        w.0.extend_from_slice(b"LSL1");
        w.u(limited.len() as u64);
        for (i, v) in limited {
            w.u(i as u64);
            w.u(v as u64);
        }
    }
    // T-3233: the pacing the settled rates were settled with, so a load starts settled
    let paced: Vec<(usize, [f32; ROWS])> = lines.iter().enumerate().map(|(i, &l)| (i, net.rows_of(net.line_pace_of(l)))).filter(|(_, p)| p.iter().any(|&x| x != 0.0)).collect();
    if net.rates_settled && lines.iter().any(|&l| net.line_trains[l as usize].is_some()) && !paced.is_empty() {
        w.0.extend_from_slice(b"LPC1");
        w.u(paced.len() as u64);
        for (i, p) in paced {
            w.u(i as u64);
            for x in p { w.u(x.to_bits() as u64); }
        }
    }
    let limited: Vec<(usize, u16)> = edges.iter().enumerate().filter(|(_, &e)| net.edge_limit[e as usize] > 0).map(|(i, &e)| (i, net.edge_limit[e as usize])).collect();
    if !limited.is_empty() {
        w.0.extend_from_slice(b"LPS1");
        w.u(limited.len() as u64);
        for (i, v) in limited {
            w.u(i as u64);
            w.u(v as u64);
        }
    }
    // T-3521: after LTW1, as the blocks are read in order; only lines whose weekends are other than
    // the default, so every other save is byte for byte as it was
    let weekend: Vec<(usize, super::super::net::Weekend)> = lines.iter().enumerate().map(|(i, &l)| (i, net.line_weekend[l as usize])).filter(|x| x.1 != super::super::net::Weekend::default()).collect();
    if !weekend.is_empty() {
        w.0.extend_from_slice(b"LWE1");
        w.u(weekend.len() as u64);
        for (i, x) in weekend {
            w.u(i as u64);
            w.u(x.share as u64);
            // 1: counts; 2: counts and the headways stepped to (T-3557)
            let hw = x.counts.is_some() && x.headways != [0; 3];
            w.u(if hw { 2 } else { x.counts.is_some() as u64 });
            if let Some(c) = x.counts { for v in c { w.u(v as u64); } }
            if hw { for v in x.headways { w.u(v as u64); } }
        }
        // the settled rates to the bit, so a load runs the same weekend trains
        let solved = net.rates_settled && net.rest_solved;
        w.u(solved as u64);
        if solved {
            let rated: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_trains[l as usize].is_some()).map(|(i, _)| i).collect();
            w.u(rated.len() as u64);
            for &i in &rated {
                w.u(i as u64);
                for r in net.rows_of(net.line_tph_rest[lines[i] as usize]) { w.u(r.to_bits() as u64); }
            }
            let kept: Vec<_> = net.settle_kept_rest.iter().filter(|x| ROW_SLOT.contains(&x.1) && index.get(x.0 as usize).is_some_and(|&i| i != u32::MAX)).collect();
            w.u(kept.len() as u64);
            for &(l, lev, rate, trip, trains) in kept {
                w.u(index[l as usize] as u64);
                w.u(SLOT_ROW[lev] as u64); w.u(rate as u64); w.u(trip); w.u(trains as u64);
            }
        }
    }
    // T-3711: after LWE1; written only for an older save not yet loaded (`load_table`); one-way stops live in `LRS1`.
    let ones: Vec<(usize, Vec<(usize, u8)>)> = lines.iter().enumerate().filter_map(|(i, &l)| {
        let st = net.line_stops(l);
        let line_ones = &saved_stops(net, l).ones;
        let v: Vec<(usize, u8)> = line_ones.iter().filter_map(|&(s, w)| st.iter().position(|&x| x == s).map(|j| (j, w))).collect();
        (!v.is_empty()).then_some((i, v))
    }).collect();
    if !ones.is_empty() {
        w.0.extend_from_slice(b"LOS1");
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
    // T-3542: after LOS1, only in a game where some line or the game's choice is other than three
    // rows, so every other save is byte for byte as it was
    let own: Vec<(usize, u8)> = lines.iter().enumerate().map(|(i, &l)| (i, net.line_rows[l as usize])).filter(|x| x.1 != 0).collect();
    if net.rows_default as usize != ROWS_MIN || !own.is_empty() || net.period_slot() != PERIOD_SLOT_3 {
        w.0.extend_from_slice(b"LPD1");
        w.u(net.rows_default as u64);
        w.u(own.len() as u64);
        for (i, r) in own {
            w.u(i as u64);
            w.u(r as u64);
        }
        // the midday and afternoon rows of the lines that set them
        let more: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.rows(l as usize) > ROWS_MIN).map(|(i, _)| i).collect();
        w.u(more.len() as u64);
        for &i in &more {
            let x = net.line_x[lines[i] as usize];
            w.u(i as u64);
            for v in x.trains.into_iter().chain(x.auto).chain(x.weekend_counts).chain(x.weekend_headways) { w.u(v as u64); }
        }
        // the midday and afternoon slots worked out (bit 0 midday, bit 1 afternoon), then per line
        // their phases, splits and pacing, and the settled rates and kept lines as LRT1 and LWE1 give
        // the three rows', each with its slot
        let extra: Vec<usize> = [1, 2].into_iter().filter(|&s| net.slot_worked(s)).collect();
        w.u(extra.iter().map(|&s| 1u64 << (s - 1)).sum());
        if !extra.is_empty() {
            w.u(lines.len() as u64);
            for &l in &lines {
                let (p, s, c) = (net.line_phase_of(l), net.line_split_of(l), net.line_pace_of(l));
                for &k in &extra { for v in [p[k], s[k], c[k]] { w.u(v.to_bits() as u64); } }
            }
            let rated: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_trains[l as usize].is_some()).map(|(i, _)| i).collect();
            let days: Vec<(&Vec<[f32; SLOTS]>, &Vec<(u32, usize, u32, u64, u32)>)> = [(net.rates_settled, &net.line_tph, &net.settle_kept), (net.rates_settled && net.rest_solved, &net.line_tph_rest, &net.settle_kept_rest)]
                .into_iter().filter(|x| x.0).map(|x| (x.1, x.2)).collect();
            w.u(days.len() as u64);
            for (rates, kept) in days {
                w.u(rated.len() as u64);
                for &i in &rated {
                    w.u(i as u64);
                    for &k in &extra { w.u(rates[lines[i] as usize][k].to_bits() as u64); }
                }
                let kept: Vec<_> = kept.iter().filter(|k| extra.contains(&k.1) && index.get(k.0 as usize).is_some_and(|&i| i != u32::MAX)).collect();
                w.u(kept.len() as u64);
                for &&(l, lev, rate, trip, trains) in &kept {
                    w.u(index[l as usize] as u64);
                    w.u(lev as u64);
                    w.u(rate as u64);
                    w.u(trip);
                    w.u(trains as u64);
                }
            }
        }
    }
    // T-3542: after LPD1, only where some hours are other than the default
    let own: Vec<(usize, Cuts)> = lines.iter().enumerate().map(|(i, &l)| (i, net.line_x[l as usize].hours)).filter(|x| x.1 != [0; 5]).collect();
    if net.hours_default != CUTS_DEFAULT || !own.is_empty() {
        w.0.extend_from_slice(b"LHR1");
        for c in net.hours_default { w.u(c as u64); }
        w.u(own.len() as u64);
        for (i, c) in own {
            w.u(i as u64);
            for h in c { w.u(h as u64); }
        }
    }
    // T-3740: after LHR1, only where some station has a fare zone: count, then node index and code
    let zoned: Vec<(usize, u32)> = nodes.iter().enumerate().filter(|(_, &n)| net.is_station(n)).map(|(i, &n)| (i, net.station_fare(n))).filter(|x| x.1 != 0).collect();
    if !zoned.is_empty() {
        w.0.extend_from_slice(b"LFZ1");
        w.u(zoned.len() as u64);
        for (i, c) in zoned {
            w.u(i as u64);
            w.u(c as u64);
        }
    }
    // T-3759: after LFZ1, only where some station is not bound to its complex's name: count, then
    // node index and the name it shows
    let apart: Vec<(usize, &str)> = nodes.iter().enumerate().filter(|(_, &n)| net.is_station(n) && !net.station_own(n).is_empty()).map(|(i, &n)| (i, net.station_own(n))).collect();
    if !apart.is_empty() {
        w.0.extend_from_slice(b"LSN1");
        w.u(apart.len() as u64);
        for (i, s) in apart {
            w.u(i as u64);
            w.s(s);
        }
    }
    // T-3758: after LSN1, only where some line pays the distance fare: count, then line indexes
    let dist: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_fare_dist[l as usize]).map(|(i, _)| i).collect();
    if !dist.is_empty() {
        w.0.extend_from_slice(b"LFD1");
        w.u(dist.len() as u64);
        for i in dist { w.u(i as u64); }
    }
    // T-3423: after LFD1, only where a group sits in another: count, then per such group its number,
    // the number of the group around it and that group's name, bullet text and colour (as LGL1's)
    let mut nested: Vec<(u32, &OuterGroup)> = vec![];
    for &l in &lines {
        let i = l as usize;
        let mut inner = net.line_group[i];
        for o in &net.line_group_outer[i] {
            if !nested.iter().any(|x| x.0 == inner) { nested.push((inner, o)); }
            inner = o.group;
        }
    }
    if !nested.is_empty() {
        w.0.extend_from_slice(b"LGN1");
        w.u(nested.len() as u64);
        for (g, o) in nested {
            w.u(g as u64);
            w.u(o.group as u64);
            w.s(&o.name);
            w.s(&o.look.symbol);
            w.u(o.look.colour.map_or(0, |c| c as u64 + 1));
        }
    }
    let ramped: Vec<(usize, u16)> = edges.iter().enumerate().filter(|(_, &e)| net.edge_ramp[e as usize] > 0).map(|(i, &e)| (i, net.edge_ramp[e as usize])).collect();
    if !ramped.is_empty() {
        w.0.extend_from_slice(b"LRA1");
        w.u(ramped.len() as u64);
        for (i, v) in ramped {
            w.u(i as u64);
            w.u(v as u64);
        }
    }
    // T-3735: after LRA1, only with LWE1's weekend rates
    if net.rates_settled && net.rest_solved && !net.line_phase_rest.is_empty() {
        w.0.extend_from_slice(b"LWP1");
        let slots: Vec<usize> = net.slots().collect();
        w.u(slots.iter().map(|&s| 1u64 << s).sum());
        let rest = |l: u32| [net.line_phase_rest_of(l), net.line_split_rest_of(l), net.line_pace_rest_of(l)];
        let week = |l: u32| [net.line_phase_of(l), net.line_split_of(l), net.line_pace_of(l)];
        let other: Vec<(usize, u32)> = lines.iter().enumerate().filter(|(_, &l)| {
            let (a, b) = (rest(l), week(l));
            slots.iter().any(|&k| (0..3).any(|j| a[j][k].to_bits() != b[j][k].to_bits()))
        }).map(|(i, &l)| (i, l)).collect();
        w.u(other.len() as u64);
        for (i, l) in other {
            w.u(i as u64);
            let a = rest(l);
            for &k in &slots { for x in &a { w.u(x[k].to_bits() as u64); } }
        }
    }
    // T-3892: after LWP1, only where some ferry line's boat is other than Medium: count, then line
    // index and `ferry::Boat::code`
    let boats: Vec<(usize, u8)> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_ferry[l as usize].as_ref().filter(|r| r.boat != super::super::ferry::Boat::Medium).map(|r| (i, r.boat.code()))).collect();
    if !boats.is_empty() {
        w.0.extend_from_slice(b"LFB1");
        w.u(boats.len() as u64);
        for (i, b) in boats {
            w.u(i as u64);
            w.u(b as u64);
        }
    }
    // T-3907: after LFB1, only where some bus line is on BRT: count, then line indexes
    let brt: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.is_brt(l)).map(|(i, _)| i).collect();
    if !brt.is_empty() {
        w.0.extend_from_slice(b"LBR1");
        w.u(brt.len() as u64);
        for i in brt { w.u(i as u64); }
    }
    // T-3378: after LBR1, only where there are BRT stations: count, then per station its node index and its
    // road heading as f32 bits
    let roads: Vec<(usize, f64)> = nodes.iter().enumerate().filter_map(|(i, &n)| net.station_road(n).filter(|_| net.is_station(n)).map(|h| (i, h))).collect();
    if !roads.is_empty() {
        w.0.extend_from_slice(b"LBT1");
        w.u(roads.len() as u64);
        for (i, h) in roads {
            w.u(i as u64);
            w.u((h as f32).to_bits() as u64);
        }
    }
    // T-3944: after LBT1, only where some constructed bus line's BRT lanes are in the blueprint: count, then line indexes
    let bp: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.brt_bp(l)).map(|(i, _)| i).collect();
    if !bp.is_empty() {
        w.0.extend_from_slice(b"LBQ1");
        w.u(bp.len() as u64);
        for i in bp { w.u(i as u64); }
    }
    // T-4013's LBO1 is superseded by LBO2 (T-4333) after LMP1 (per-direction, rail and bus).
    // T-4069: after LBO1, before LBN1, only where a by-hand bus line has stops placed exactly: the by-hand stops placed exactly (Ctrl+click), which no station takes
    let pinned: Vec<(usize, &[[f64; 2]])> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_bus[l as usize].as_ref().filter(|r| r.hand.is_some() && !r.exact.is_empty()).map(|r| (i, r.exact.as_slice()))).collect();
    if !pinned.is_empty() {
        w.0.extend_from_slice(b"LBE1");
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
    // T-4080: after LBE1, only where there are kept bus stops; one with no name and no connection that holds (its
    // station removed) is not kept past the session
    let keeps: Vec<u32> = net.keep_ids().filter(|&k| net.keep(k).is_some_and(|p| !p.name.trim().is_empty()) || !net.keep_links(k).is_empty()).collect();
    if !keeps.is_empty() {
        w.0.extend_from_slice(b"LBK1");
        w.u(keeps.len() as u64);
        let (mut px, mut py) = (0.0, 0.0);
        for &k in &keeps {
            let p = net.keep(k).unwrap();
            w.mm(p.x - px);
            w.mm(p.y - py);
            (px, py) = (p.x, p.y);
            w.s(&p.name);
            let live: Vec<(u64, u64)> = p.links.iter().copied().filter(|&l| net.link_live(l)).filter_map(|l| match l {
                KeepLink::Station(n) => Some((0, node_id[n as usize] as u64)),
                KeepLink::Keep(o) => keeps.iter().position(|&x| x == o).filter(|_| o != k).map(|i| (1, i as u64)),
            }).collect();
            w.u(live.len() as u64);
            for (kind, i) in live {
                w.u(kind);
                w.u(i);
            }
        }
    }
    // T-4048: after LBK1, only where the player separated stations: the pairs, as LNK1's
    let apart: Vec<[u32; 2]> = net.apart_live().collect();
    if !apart.is_empty() {
        w.0.extend_from_slice(b"LAP1");
        w.u(apart.len() as u64);
        for [a, b] in apart {
            w.u(node_id[a as usize] as u64);
            w.u(node_id[b as usize] as u64);
        }
    }
    // T-4380: after LAP1, only where a by-hand bus line's start is no stop: count, then line indexes
    let off: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_bus[l as usize].as_ref().is_some_and(|r| r.hand.is_some() && r.first_off)).map(|(i, _)| i).collect();
    if !off.is_empty() {
        w.0.extend_from_slice(b"LAF1");
        w.u(off.len() as u64);
        for i in off { w.u(i as u64); }
    }
    // T-3742: after LAF1, only where some line's departures are held at an offset. T-4510: and a weekend slot's, as the
    // slot plus `SLOTS`, with its held phase's bits after the offset's
    let held: Vec<(usize, usize, f32, Option<f32>)> = lines.iter().enumerate().flat_map(|(i, &l)| (0..SLOTS).flat_map(move |s| {
        let day = net.offset_at(l, s).map(|o| (i, s, o, None));
        let rest = net.offset_rest_at(l, s).map(|o| (i, s + SLOTS, o, Some(net.line_hold_rest.get(l as usize).map_or(0.0, |h| h[s]))));
        [day, rest]
    })).flatten().collect();
    if !held.is_empty() {
        w.0.extend_from_slice(b"LOF1");
        w.u(held.len() as u64);
        for (i, s, o, p) in held {
            w.u(i as u64);
            w.u(s as u64);
            w.u(o.to_bits() as u64);
            if let Some(p) = p { w.u(p.to_bits() as u64); }
        }
    }
    // T-3949: after LOF1, whenever the bundles are known, even with none: count, then per bundle its pieces' count
    // and per piece its edge index and slot
    if net.bundles_known {
        let mut order: Vec<u32> = vec![];
        let mut pieces: std::collections::HashMap<u32, Vec<(usize, u8)>> = Default::default();
        for (i, &e) in edges.iter().enumerate() {
            let b = net.edge_bundle[e as usize];
            if b.is_some() {
                pieces.entry(b.id).or_insert_with(|| { order.push(b.id); vec![] }).push((i, b.slot));
            }
        }
        w.0.extend_from_slice(b"LBN1");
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
    // T-4550: after LOF1 and LBN1, only where the player moved a train or turned auto-space on
    let mut moved: Vec<(usize, Move)> = vec![];
    for (i, &l) in lines.iter().enumerate() {
        moved.extend(net.stored_moves(l as usize).iter().filter(|m| moves::saveable(m)).map(|&m| (i, m)));
    }
    let spaced: Vec<usize> = lines.iter().enumerate().filter(|&(_, &l)| net.autospace(l as usize)).map(|(i, _)| i).collect();
    if !moved.is_empty() || !spaced.is_empty() {
        w.0.extend_from_slice(b"LMV1");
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
    // T-4043: last, after LMV1, only where a station has more than one stop node: count, then per stop node after its
    // station's first its node index and the first's
    let joined: Vec<(u32, u32)> = nodes
        .iter()
        .filter(|&&n| net.is_station(n))
        .filter_map(|&n| {
            let first = *net.station_nodes(net.station_of(n)?).iter().find(|&&m| net.is_station(m))?;
            (first != n).then(|| (node_id[n as usize], node_id[first as usize]))
        })
        .collect();
    if !joined.is_empty() {
        w.0.extend_from_slice(b"LSJ1");
        w.u(joined.len() as u64);
        for (i, f) in joined {
            w.u(i as u64);
            w.u(f as u64);
        }
    }
    // T-4517: last, after LSJ1, only where a stop node has platforms past the two its axis names: count, then per such
    // stop node (in node order) its node index, its count and each one's place as the platforms' (`put_place`); their
    // length is the node's. One on a piece no longer there is left out.
    let more: Vec<(u32, Vec<OutPlace>)> = nodes
        .iter()
        .filter_map(|&n| {
            let at: Vec<OutPlace> = match net.load_table.stations.get(&n) {
                Some(slots) if !slots.is_empty() => slots.iter().skip(2).copied().map(OutPlace::Slot).collect(),
                _ => net.node_platforms(n).skip(2).filter_map(|x| x.1.at()).filter(|a| !matches!(a, PlatformAt::On { piece, .. } if !net.edge_ok(*piece))).map(OutPlace::At).collect(),
            };
            (!at.is_empty()).then(|| (node_id[n as usize], at))
        })
        .collect();
    if !more.is_empty() {
        w.0.extend_from_slice(b"LPX1");
        w.u(more.len() as u64);
        for (i, at) in more {
            w.u(i as u64);
            w.u(at.len() as u64);
            for a in at {
                match a {
                    OutPlace::At(a) => put_place(&mut w, net, &edges, a),
                    OutPlace::Slot(s) => put_slot(&mut w, s),
                }
            }
        }
    }
    // T-4771's LPF1 is superseded by LPF2 (T-4910) after LSS1 (keyed by dense node id so stand-ins survive).
    // T-3980: last, after LPF1, only where a rail line is on exact stops: count, then the indices
    let exact: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_exact[l as usize]).map(|(i, _)| i).collect();
    if !exact.is_empty() {
        w.0.extend_from_slice(b"LXS1");
        w.u(exact.len() as u64);
        for i in exact { w.u(i as u64); }
    }
    // T-4929, T-5175: after LXS1, forward-run (`run == 0`) rail waypoints: count, then per line its index, count, and
    // per waypoint `[piece, slot, dm, hop_idx]`; return-run (`run == 1`) waypoints follow in `LRW2`.
    let vias: Vec<(usize, Vec<[u64; 4]>)> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            let st = net.line_stops(l);
            let v: Vec<[u64; 4]> = net
                .line_vias(l)
                .iter()
                .filter(|v| v.run == 0)
                .filter_map(|v| {
                    let e = edge_id.get(v.piece as usize).copied().filter(|&e| e != u32::MAX && net.edge_ok(v.piece))?;
                    let slot = net.edge_recs[v.piece as usize].slot_of(v.key)?;
                    let idx = v.hop_idx as usize;
                    let k = if idx + 1 < st.len() && (st[idx], st[idx + 1]) == v.hop {
                        idx
                    } else {
                        st.windows(2).position(|w| (w[0], w[1]) == v.hop)?
                    };
                    Some([e as u64, slot as u64, (v.s.max(0.0) * 10.0).round() as u64, k as u64])
                })
                .collect();
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if !vias.is_empty() {
        w.0.extend_from_slice(b"LRW1");
        w.u(vias.len() as u64);
        for (i, v) in vias {
            w.u(i as u64);
            w.u(v.len() as u64);
            for x in v {
                x.iter().for_each(|&n| w.u(n));
            }
        }
    }
    // T-3976: last, after LXS1, only where a platform has faces: count, then per such stop node (in node order) its node
    // index, its count and per platform with faces its track's slot on the anchor's piece and its faces (`FACE_LEFT`...)
    let faced: Vec<(u32, Vec<(u8, u16)>)> = nodes
        .iter()
        .filter_map(|&n| {
            let e = keyed_piece(net, n)?;
            let v: Vec<(u8, u16)> = net
                .node_platforms(n)
                .filter_map(|x| match x.1.at() {
                    Some(PlatformAt::On { piece, key, face, .. }) if piece == e && face_saveable(face) => Some((net.edge_recs[e as usize].slot_of(key)?, face)),
                    _ => None,
                })
                .collect();
            (!v.is_empty()).then(|| (node_id[n as usize], v))
        })
        .collect();
    if !faced.is_empty() {
        w.0.extend_from_slice(b"LFC1");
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
    // T-4864: pending geometry moves (`MovePlan`), after `LFC1`, only when non-empty.
    if !net.move_plan.is_empty() {
        let mp_nodes: Vec<(u32, u32, f64, f64, Lv)> = net
            .move_plan
            .nodes
            .iter()
            .filter_map(|(&n, &(x, y, lv))| {
                let id = node_id.get(n as usize).copied().filter(|&id| id != u32::MAX && net.node_ok(n))?;
                Some((id, n, x, y, lv))
            })
            .collect();
        let mp_edges: Vec<(u32, u32, &[crate::track::geom::Pi], TrackKind)> = net
            .move_plan
            .edges
            .iter()
            .filter_map(|(&e, (pis, kind))| {
                let id = edge_id.get(e as usize).copied().filter(|&id| id != u32::MAX && net.edge_ok(e))?;
                Some((id, e, pis.as_slice(), *kind))
            })
            .collect();
        let mp_anchors: Vec<(u32, f64)> = net
            .move_plan
            .anchors
            .iter()
            .filter_map(|(&m, &mid)| {
                let id = node_id.get(m as usize).copied().filter(|&id| id != u32::MAX && net.node_ok(m))?;
                Some((id, mid))
            })
            .collect();
        let mp_off: Vec<u32> = net
            .move_plan
            .off
            .iter()
            .filter_map(|&root| {
                let raw = root >> 1;
                if root & 1 == 1 {
                    let id = edge_id.get(raw as usize).copied().filter(|&id| id != u32::MAX && net.edge_ok(raw))?;
                    Some((id << 1) | 1)
                } else {
                    let id = node_id.get(raw as usize).copied().filter(|&id| id != u32::MAX && net.node_ok(raw))?;
                    Some(id << 1)
                }
            })
            .collect();
        if !mp_nodes.is_empty() || !mp_edges.is_empty() || !mp_anchors.is_empty() {
            w.0.extend_from_slice(b"LMP1");
            w.u(mp_nodes.len() as u64);
            for (id, n, x, y, lv) in mp_nodes {
                w.u(id as u64);
                w.mm(x - net.node_x[n as usize]);
                w.mm(y - net.node_y[n as usize]);
                w.i(lv.fifths() as i64);
            }
            w.u(mp_edges.len() as u64);
            for (id, e, pis, kind) in mp_edges {
                w.u(id as u64);
                w.u(kind as u64);
                w.u(pis.len() as u64);
                let a = net.edge_a[e as usize] as usize;
                let (mut px, mut py) = (net.node_x[a], net.node_y[a]);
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
    }
    // T-4333: after LMP1, only where some rail or bus line has per-direction boarding-only or disembarking-only stops:
    // count, then per line its index, its count and per stop its place in the line's stops (or bus plan) and packed kind
    let only2: Vec<(usize, Vec<(usize, u8)>)> = lines.iter().enumerate().filter_map(|(i, &l)| {
        let lo = net.line_only(l);
        if net.line_ferry[l as usize].is_some() {
            return None;
        }
        let v: Vec<(usize, u8)> = if let Some(r) = net.line_bus[l as usize].as_ref() {
            if lo.is_empty() && r.only.is_empty() {
                return None;
            }
            let plan = crate::track::bus::plan_route(net, l, r, r.built);
            let resolved = crate::track::bus::resolve_only(net, &plan, lo, &r.only);
            resolved.into_iter().filter_map(|(s, k)| plan.stops.iter().position(|p| p.id == s).map(|j| (j, k))).collect()
        } else {
            if lo.is_empty() {
                return None;
            }
            let st = net.line_stops(l);
            lo.iter().filter_map(|&(s, k)| st.iter().position(|&x| x == s).map(|j| (j, k))).collect()
        };
        (!v.is_empty()).then_some((i, v))
    }).collect();
    if !only2.is_empty() {
        w.0.extend_from_slice(b"LBO2");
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
    // T-5116: after LBO2, only where at least one rail line has an exact daily schedule:
    // count, then per line: index, flags (bit 0 = has weekend), run 0 count + secs, run 1 count + secs,
    // and if has weekend: weekend run 0 count + secs, weekend run 1 count + secs.
    let daily: Vec<(usize, &crate::track::daily::DailySchedule)> = lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| daily_saveable(net, l))
        .filter_map(|(i, &l)| net.daily_of(l as usize).map(|d| (i, d.as_ref())))
        .collect();
    if !daily.is_empty() {
        w.0.extend_from_slice(b"LEX1");
        w.u(daily.len() as u64);
        for (i, d) in daily {
            w.u(i as u64);
            w.u(d.has_weekend() as u64);
            for r in 0..2 {
                w.u(d.deps[r].len() as u64);
                for &s in &d.deps[r] {
                    w.u(s as u64);
                }
            }
            if let Some(we) = &d.weekend {
                for r in 0..2 {
                    w.u(we[r].len() as u64);
                    for &s in &we[r] {
                        w.u(s as u64);
                    }
                }
            }
        }
    }
    // T-5175: after LEX1, return-run (`run == 1`) rail waypoints: count, then per line its index, count, and per
    // waypoint `[piece, slot, dm, hop_idx]` (in the return run's stop list).
    let back_vias: Vec<(usize, Vec<[u64; 4]>)> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            if !net.line_vias(l).iter().any(|v| v.run == 1) {
                return None;
            }
            let back_stops: Vec<u32> = net.line_back[l as usize]
                .as_ref()
                .map(|b| b.stops.clone())
                .unwrap_or_else(|| net.line_stops(l).iter().rev().copied().collect());
            let v: Vec<[u64; 4]> = net
                .line_vias(l)
                .iter()
                .filter(|v| v.run == 1)
                .filter_map(|v| {
                    let e = edge_id.get(v.piece as usize).copied().filter(|&e| e != u32::MAX && net.edge_ok(v.piece))?;
                    let slot = net.edge_recs[v.piece as usize].slot_of(v.key)?;
                    let idx = v.hop_idx as usize;
                    // `back_stops` and run 1's own stops have matching length and positions even when `line_back` is `None`
                    // and a return stop uses a picked stand-in station (`M` vs `S`), so write `idx` by position
                    // whenever it is in range and keep the pair search only as an out-of-range fallback.
                    let k = if idx + 1 < back_stops.len() {
                        idx
                    } else {
                        back_stops.windows(2).position(|w| (w[0], w[1]) == v.hop)?
                    };
                    Some([e as u64, slot as u64, (v.s.max(0.0) * 10.0).round() as u64, k as u64])
                })
                .collect();
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if !back_vias.is_empty() {
        w.0.extend_from_slice(b"LRW2");
        w.u(back_vias.len() as u64);
        for (i, v) in back_vias {
            w.u(i as u64);
            w.u(v.len() as u64);
            for x in v {
                x.iter().for_each(|&n| w.u(n));
            }
        }
    }
    // T-5170: after LTW2, stored station spread pushes (`Station::spread`), written whenever spreads are known and
    // at least one live station is faced or has pushes (count 0 marks spreads known with no active pushes).
    let has_faced_or_spread = net.spreads_known
        && nodes
            .iter()
            .any(|&n| net.spread_node(n) == n && (net.station_faced(n) || !net.stored_spread(n).is_empty()));
    if has_faced_or_spread {
        let spreads: Vec<(u32, Vec<(u32, u8, crate::track::net::Push)>)> = nodes
            .iter()
            .filter_map(|&n| {
                if net.spread_node(n) != n {
                    return None;
                }
                let ps: Vec<(u32, u8, crate::track::net::Push)> = net
                    .stored_spread(n)
                    .iter()
                    .filter_map(|&p| {
                        if !push_valid(p.s, p.d, p.l, p.v) {
                            return None;
                        }
                        let ei = edge_id.get(p.piece as usize).copied().filter(|&id| id != u32::MAX && net.edge_ok(p.piece))?;
                        let slot = net.edge_recs[p.piece as usize].slot_of(p.key)?;
                        Some((ei, slot, p))
                    })
                    .collect();
                (!ps.is_empty()).then(|| (node_id[n as usize], ps))
            })
            .collect();
        w.0.extend_from_slice(b"LSS1");
        w.u(spreads.len() as u64);
        for (nid, ps) in spreads {
            w.u(nid as u64);
            w.u(ps.len() as u64);
            for (ei, slot, p) in ps {
                w.u(ei as u64);
                w.u(slot as u64);
                w.f64(p.s[0]);
                w.f64(p.s[1]);
                w.f64(p.d);
                w.f64(p.l[0]);
                w.f64(p.l[1]);
                w.f64(p.v[0]);
                w.f64(p.v[1]);
            }
        }
    }
    // T-4910: after LSS1, written only for an older save not yet loaded (`load_table`; picks live in `LRS1`): count,
    // per line its index, count, and per pick its station's dense node id, side and slot (dropping gone nodes/tracks).
    let plats: Vec<(usize, Vec<(u32, u8, u8)>)> = lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| net.line_bus[l as usize].is_none() && net.line_ferry[l as usize].is_none())
        .filter_map(|(i, &l)| {
            let st = net.line_stops(l);
            let ss = saved_stops(net, l);
            let v: Vec<(u32, u8, u8)> = ss
                .plats
                .iter()
                .filter_map(|&(s, side, place)| {
                    let on_line = st.contains(&s) || ss.picks.iter().any(|x| x.1 == s) || net.line_exact[l as usize].then(|| net.line_back[l as usize].as_ref()).flatten().is_some_and(|b| b.stops.contains(&s));
                    let nid = on_line.then(|| node_id.get(s as usize).copied().filter(|&v| v != u32::MAX && net.is_station(s))).flatten()?;
                    Some((nid, side, plat_slot(net, s, place)?))
                })
                .collect();
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if !plats.is_empty() {
        w.0.extend_from_slice(b"LPF2");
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
    // T-5418b: after LPF2 (and `LXS2`/`LTE1`'s places, which are read-only now), every stored lateral record (`TrackEase`): count,
    // then per piece its dense edge index, record count, and per record its track slot, `[da, db]` and `[pos_a, pos_b]`
    // (signed 0.1 mm), `[len_a, len_b]` (unsigned 0.1 mm), its window `[w0, w1]` (signed, open bounds as they are) and shape.
    let eases: Vec<(usize, Vec<(u8, crate::track::tracks::TrackEase)>)> = edges
        .iter()
        .enumerate()
        .filter_map(|(i, &e)| {
            let recs = &net.edge_recs[e as usize];
            let v: Vec<(u8, crate::track::tracks::TrackEase)> = recs.eases().iter().filter(|te| ease_valid(te)).filter_map(|&te| Some((recs.slot_of(te.key)?, te))).collect();
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if !eases.is_empty() {
        w.0.extend_from_slice(b"LTE2");
        w.u(eases.len() as u64);
        for (i, v) in eases {
            w.u(i as u64);
            w.u(v.len() as u64);
            for (slot, te) in v {
                w.u(slot as u64);
                for x in [te.d[0], te.d[1], te.pos[0], te.pos[1]] {
                    w.i(x as i64);
                }
                w.u(te.len[0] as u64);
                w.u(te.len[1] as u64);
                w.i(te.win[0] as i64);
                w.i(te.win[1] as i64);
                w.u(te.shape.code() as u64);
            }
        }
    }
    // T-5416: after LTE2, per-run stored RunStop lists for every rail line: count, then per line its dense index
    // and two runs, each a count followed by (nid, flags[0..2=side, 2=pinned, 3=has_serves, 4=one], slot_or_255, [serves_nid]).
    let run_stops: Vec<(usize, [Vec<(u32, u8, u8, Option<u32>)>; 2])> = lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| net.line_bus[l as usize].is_none() && net.line_ferry[l as usize].is_none())
        .filter_map(|(i, &l)| {
            let runs = net.line_runs(l);
            let encode_run = |run: &[crate::track::net::RunStop]| -> Vec<(u32, u8, u8, Option<u32>)> {
                run.iter()
                    .map(|rs| {
                        let nid = node_id.get(rs.node as usize).copied().unwrap_or(u32::MAX);
                        let side = rs.side.min(crate::track::net::EXACT_ONLY);
                        let has_serves = rs.serves != rs.node;
                        let flags = side
                            | if rs.is_pinned() { 4 } else { 0 }
                            | if has_serves { 8 } else { 0 }
                            | if rs.one { 16 } else { 0 };
                        let slot = if nid != u32::MAX && net.is_station(rs.node) {
                            rs.place.and_then(|p| plat_slot(net, rs.node, p)).unwrap_or(255)
                        } else {
                            255
                        };
                        let serves_nid = has_serves.then(|| node_id.get(rs.serves as usize).copied().unwrap_or(u32::MAX));
                        (nid, flags, slot, serves_nid)
                    })
                    .collect()
            };
            let r0 = encode_run(&runs[0]);
            let r1 = encode_run(&runs[1]);
            (!r0.is_empty() || !r1.is_empty()).then_some((i, [r0, r1]))
        })
        .collect();
    if !run_stops.is_empty() {
        w.0.extend_from_slice(b"LRS1");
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
                }
            }
        }
    }
    // T-5565: after LRS1, only where some bus line's buses are other than Standard: count, then line index and
    // `bus::BusSize::code`
    let sizes: Vec<(usize, u8)> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_bus[l as usize].as_ref().filter(|r| r.size != crate::track::bus::BusSize::Standard).map(|r| (i, r.size.code()))).collect();
    if !sizes.is_empty() {
        w.0.extend_from_slice(b"LBZ1");
        w.u(sizes.len() as u64);
        for (i, s) in sizes {
            w.u(i as u64);
            w.u(s as u64);
        }
    }
    // T-5729 / T-5667: after LBZ1, line indices of balloons (`LBL1`) and unset closed rail loops (`LKU1`).
    for (tag, want) in [(b"LBL1", crate::track::net::LoopKind::Balloon), (b"LKU1", crate::track::net::LoopKind::None)] {
        let ids: Vec<usize> = lines.iter().enumerate()
            .filter(|(_, &l)| !net.is_bus(l) && !net.is_ferry(l) && crate::track::net::stops_closed(net.line_stops(l)) && net.line_kind[l as usize] == want)
            .map(|(i, _)| i).collect();
        if !ids.is_empty() {
            w.0.extend_from_slice(tag);
            w.u(ids.len() as u64);
            for i in ids { w.u(i as u64); }
        }
    }
    // T-5834: after LKU1, per-line plane midpoints of player-removed auto crossovers (`LineData::xo_drops`):
    // count, then per line its index, count, and points on the 1 mm grid as deltas from (0, 0).
    let xo_drops: Vec<(usize, &[[f64; 2]])> = lines
        .iter()
        .enumerate()
        .filter(|(_, &l)| net.line_bus[l as usize].is_none() && net.line_ferry[l as usize].is_none())
        .filter_map(|(i, &l)| {
            let pts = net.line_xo_drops(l);
            (!pts.is_empty()).then_some((i, pts))
        })
        .collect();
    if !xo_drops.is_empty() {
        w.0.extend_from_slice(b"LXD1");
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
    if let Some(version) = placer {
        w.0.extend_from_slice(b"LLT1");
        w.u(version);
        let legacy = lines.iter().enumerate().filter_map(|(i, &l)| {
            let ends = net.line_legacy_ends(l);
            (!ends.is_empty()).then_some((i, ends))
        });
        w.u(legacy.clone().count() as u64);
        for (i, ends) in legacy {
            w.u(i as u64);
            w.u(ends.len() as u64);
            for &s in ends {
                w.u(node_id.get(s as usize).copied().unwrap_or(u32::MAX) as u64);
            }
        }
    }
    w.0
}

/// TWT4 to TWT6's nodes and edges (stations on their nodes, a piece's tracks as a count and a way).
fn old_body(w: &mut W, net: &Network, nodes: &[u32], edges: &[u32], node_id: &[u32]) {
    w.0.extend_from_slice(match net.frame_kind {
        FrameKind::Lcc => MAGIC_TWT5,
        FrameKind::Merc => MAGIC_TWT6,
        FrameKind::Equirect => MAGIC,
    });
    w.0.extend_from_slice(&net.origin_lon.to_le_bytes());
    w.0.extend_from_slice(&net.origin_lat.to_le_bytes());
    w.u(net.right_hand as u64);
    w.u(nodes.len() as u64);
    let (mut px, mut py) = (0.0, 0.0);
    for &n in nodes {
        let i = n as usize;
        w.mm(net.node_x[i] - px);
        w.mm(net.node_y[i] - py);
        (px, py) = (net.node_x[i], net.node_y[i]);
        w.i(net.node_level[i].whole() as i64);
        let plat = net.platform_len(i as u32);
        let ups = if plat > 0 { net.station_upgrades(i as u32) as u64 } else { 0 };
        let one = if plat > 0 { net.station_one(i as u32) as u64 } else { 0 };
        w.u(net.node_flying[i] as u64 | ((plat > 0) as u64) << 1 | ((plat > 0 && net.station_built(i as u32)) as u64) << 2 | ((plat > 0 && net.station_off(i as u32) && !net.station_built(i as u32)) as u64) << 3 | ups << 4 | ((plat > 0 && net.station_named(i as u32)) as u64) << 8 | one << 9);
        if plat > 0 {
            w.u(plat as u64);
            w.s(&net.station_name(i as u32));
        }
    }
    w.u(edges.len() as u64);
    let mut prev_a = 0i64;
    for &e in edges {
        let d = net.edge_data(e).unwrap();
        let a = node_id[d.a as usize] as i64;
        w.i(a - prev_a);
        w.i(node_id[d.b as usize] as i64 - a);
        prev_a = a;
        w.u(d.tracks.n() as u64 | (d.built as u64) << 2 | (!d.thru.is_empty() as u64) << 3 | ((d.off && !d.built) as u64) << 4 | (d.kind.is_hsr() as u64) << 6 | (d.sep as u64) << 7 | edge_kind_bits(d.kind) | (net.loaded_crossovers.contains(&e) as u64) << 5 | (if d.tracks.n() == 1 { d.tracks.single_way() as u64 | (d.tracks.single_join(0).code() as u64) << 2 | (d.tracks.single_join(1).code() as u64) << 4 } else { 0 }) << 11);
        pis_out(w, net, &d, false);
    }
}

/// A piece's PIs and drawn-through points, in every body: their levels in fifths from TWT7 body level 10 (`fifths`), whole before.
fn pis_out(w: &mut W, net: &Network, d: &EdgeData, fifths: bool) {
    let lv = |l: Lv| if fifths { l.fifths() as i64 } else { l.whole() as i64 };
    w.u(d.pis.len() as u64);
    let (mut px, mut py) = (net.node_x[d.a as usize], net.node_y[d.a as usize]);
    for p in &d.pis {
        w.mm(p.x - px);
        w.mm(p.y - py);
        (px, py) = (p.x, p.y);
        w.u((p.radius / QUANT).round() as u64);
        w.i(lv(p.level));
    }
    if !d.thru.is_empty() {
        w.u(d.thru.len() as u64);
        let (mut px, mut py) = (net.node_x[d.a as usize], net.node_y[d.a as usize]);
        for p in &d.thru {
            w.mm(p.x - px);
            w.mm(p.y - py);
            (px, py) = (p.x, p.y);
            w.i(lv(p.level));
        }
    }
}

/// TWT7's body up to its lines (T-3953, notes/T-3444-design/07-saves.md): the frame, then nodes without stations,
/// stations naming their node, the line sets, and one bundle per piece with its tracks. The fields the rework's later
/// stages use are written as absent: a node's joins, line sets, a track's purpose and offset profile.
#[cfg(test)]
pub(super) fn body(w: &mut W, net: &Network, nodes: &[u32], edges: &[u32], node_id: &[u32]) {
    body_at(w, net, nodes, edges, node_id, BODY_LEVEL, &net.auto_turnbacks);
}

/// `body` as body level `level` writes it, which only a test asks for below `BODY_LEVEL` (`encode_level7`): then each
/// linked end's number follows its joins (the node's, one per node) and there are no ids or pairs.
fn body_at(w: &mut W, net: &Network, nodes: &[u32], edges: &[u32], node_id: &[u32], level: u32, auto_xos: &[u32]) {
    let ids = level >= CONNS_BODY_LEVEL;
    let fifths = level >= FIFTHS_BODY;
    w.0.extend_from_slice(MAGIC_TWT7);
    w.0.extend_from_slice(&net.origin_lon.to_le_bytes());
    w.0.extend_from_slice(&net.origin_lat.to_le_bytes());
    w.u(level as u64);
    w.u(net.frame_kind as u64);
    w.u(net.right_hand as u64);
    // nodes: position, level, flags (bit 0 flying; bit 1, joins of its own, not yet written)
    w.u(nodes.len() as u64);
    let (mut px, mut py) = (0.0, 0.0);
    for &n in nodes {
        let i = n as usize;
        w.mm(net.node_x[i] - px);
        w.mm(net.node_y[i] - py);
        (px, py) = (net.node_x[i], net.node_y[i]);
        w.i(if fifths { net.node_level[i].fifths() as i64 } else { net.node_level[i].whole() as i64 });
        w.u(net.node_flying[i] as u64);
    }
    // stations, in node order: the node as a delta from the last, flags (bit 0 constructed, 1 switched off, 2 a
    // name the player typed), upgrades, name
    let stations: Vec<u32> = nodes.iter().enumerate().filter(|(_, &n)| net.platform_len(n) > 0).map(|(i, _)| i as u32).collect();
    w.u(stations.len() as u64);
    let mut prev = 0u32;
    for &i in &stations {
        let n = nodes[i as usize];
        w.u((i - prev) as u64);
        prev = i;
        w.u(net.station_built(n) as u64 | ((net.station_off(n) && !net.station_built(n)) as u64) << 1 | (net.station_named(n) as u64) << 2);
        w.u(net.station_upgrades(n) as u64);
        w.s(net.station_name(n));
    }
    // T-3959 (body level 3): the stations' platforms, in station order: the station (its place among those above) as
    // a delta from the last platform's, flags (bit 0 beside the track against the node's axis, else along it; bits 1-3
    // 1 its track (T-4035, `PlatformAt`), 2-3 reserved for later stages, each a field after the flags: 1 its place as
    // the bundle + 1 (0 across its station's node), the track's slot (across the node, looking along its axis) and
    // its middle's chainage on the bundle in mm (0 across the node), 2 a width in cm, 3 its faces), its length in m.
    // Without bit 1 a platform lies across its station's node beside the track along or against its axis.
    let platforms: Vec<(u32, bool, u16, Option<OutPlace>)> = stations
        .iter()
        .enumerate()
        .flat_map(|(k, &i)| {
            let n = nodes[i as usize];
            if let Some(slots) = net.load_table.stations.get(&n).filter(|s| !s.is_empty()) {
                let one = if slots.len() == 1 { net.station_one(n) } else { 0 };
                let len = net.platform_len(n);
                return slots.iter().take(2).enumerate().map(|(j, &s)| {
                    let against = if one != 0 { one == 2 } else { j == 1 };
                    (k as u32, against, len, Some(OutPlace::Slot(s)))
                }).collect::<Vec<_>>();
            }
            let ps: Vec<_> = net.node_platforms(n).take(2).map(|x| *x.1).collect();
            let one = if ps.len() == 1 { net.station_one(n) } else { 0 };
            ps.into_iter().enumerate().map(|(j, p)| {
                let against = match p.place {
                    PlatformPlace::Axis(a) => a,
                    PlatformPlace::Track(_) => if one != 0 { one == 2 } else { j == 1 },
                };
                // T-4520: a platform on a piece no longer there waits by its node's axis, as a removal leaves an anchor's (its
                // bundle written as 0 would read back as a slot across the node)
                let at = p.at().filter(|a| !matches!(a, PlatformAt::On { piece, .. } if !net.edge_ok(*piece))).map(OutPlace::At);
                (k as u32, against, p.len, at)
            }).collect()
        })
        .collect();
    w.u(platforms.len() as u64);
    let mut prev = 0u32;
    for (k, against, len, at) in platforms {
        w.u((k - prev) as u64);
        prev = k;
        w.u(against as u64 | (at.is_some() as u64) << 1);
        match at {
            Some(OutPlace::At(a)) => put_place(w, net, edges, a),
            Some(OutPlace::Slot(s)) => put_slot(w, s),
            None => {}
        }
        w.u(len as u64);
    }
    // line sets (track purposes, retired): none
    w.u(0);
    // bundles, one per piece: its nodes as deltas, flags (bit 0 constructed, 1 switched off, 2 drawn-through
    // points, 3 a crossover's diagonal (read, never written, T-3974), 4 grade-separated, 5-7 `TrackKind`, 8 its tracks' joins follow,
    // 9 auto-placed blueprint turnback crossover (T-5049); below body
    // level 4, 8-11 single track's joins), then its tracks from the left, each its way in bits 0-1, purpose 2-3 (always 0,
    // any line), an offset profile in bit 4 (body level 12: single track's base offset, its cm and no spread zones after
    // the joins), and its partner's slot + 1 above (0 none), then with bit 8 its joins and (body level 5) in bit 4 whether
    // it is still in the blueprint on a constructed bundle; then PIs and drawn-through points as TWT6's
    w.u(edges.len() as u64);
    let mut prev_a = 0i64;
    for &e in edges {
        let d = net.edge_data(e).unwrap();
        let a = node_id[d.a as usize] as i64;
        w.i(a - prev_a);
        w.i(node_id[d.b as usize] as i64 - a);
        prev_a = a;
        let recs = d.tracks.recs();
        // (single track's way is its record's own, T-3094; 2+ tracks carry SET_BIT from WAYS_BODY_LEVEL / SET_BODY_LEVEL)
        let player = |t: &TrackRec| t.set && (recs.len() >= 3 && level as u64 >= SET_BODY_LEVEL || recs.len() == 2 && level as u64 >= WAYS_BODY_LEVEL);
        let opened = |t: &TrackRec| if recs.len() >= 2 && !t.set && level as u64 >= OPEN_BODY_LEVEL { t.opened & 3 } else { 0 };
        // (T-4727, T-4865, T-5091: a track's base offset, its varint's bit 4; 0 is stored on 2+ tracks where a shifted track sits on the centre line)
        let offset = |t: &TrackRec| t.off.filter(|&c| (c != 0 || recs.len() >= 2) && level as u64 >= OFFSET_BODY_LEVEL);
        let joined = recs.iter().any(|t| t.join != [Join::Auto; 2] || t.planned || ids && t.end != [0; 2] || player(t) || opened(t) != 0);
        let held = |s: usize| d.tracks.holds(s);
        let auto_xo = level >= 4 && !d.built && auto_xos.contains(&e);
        w.u(d.built as u64 | ((d.off && !d.built) as u64) << 1 | (!d.thru.is_empty() as u64) << 2 | (d.sep as u64) << 4 | (d.kind as u64) << 5 | (joined as u64) << 8 | (auto_xo as u64) << 9);
        let ways = file_tracks(&d.tracks, net.right_hand);
        w.u(recs.len() as u64);
        for (s, (t, (way, partner))) in recs.iter().zip(ways).enumerate() {
            w.u(way as u64 | (offset(t).is_some() as u64) << 4 | partner.map_or(0, |p| p as u64 + 1) << 5);
            if joined {
                let linked = |end: usize| t.join[end].is_link() as u64;
                let id = |end: usize| (ids && t.end[end] != 0) as u64;
                w.u(t.join[0].code() as u64 | (t.join[1].code() as u64) << 2 | (t.planned as u64) << 4 | (held(s) as u64) << 5 | linked(0) << 6 | linked(1) << 7 | id(0) << CONNS_ID_BIT | id(1) << (CONNS_ID_BIT + 1) | (player(t) as u64) << SET_BIT | (opened(t) as u64) << OPEN_BIT);
                for &i in t.end.iter().filter(|&&i| ids && i != 0) {
                    w.u(i as u64);
                }
                if !ids {
                    for end in (0..2).filter(|&end| t.join[end].is_link()) {
                        w.u(node_id[net.end_node(e, end as u32) as usize] as u64 + 1);
                    }
                }
            }
            if let Some(c) = offset(t) {
                w.i(c as i64);
                w.u(0);
            }
        }
        pis_out(w, net, &d, fifths);
    }
    // each node's pairs of track end ids (body level 8), those whose ends are still there
    let at = net.end_nodes();
    let sets: Vec<(u32, Vec<(u32, u32)>)> = nodes.iter().map(|&n| (node_id[n as usize], net.live_conns(n, &at))).filter(|s| ids && !s.1.is_empty()).collect();
    if !ids {
        return;
    }
    w.u(sets.len() as u64);
    for (n, pairs) in sets {
        w.u(n as u64);
        w.u(pairs.len() as u64);
        for (a, b) in pairs {
            w.u(a as u64);
            w.u(b as u64);
        }
    }
}
