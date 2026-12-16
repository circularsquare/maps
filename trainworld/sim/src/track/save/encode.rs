//! Encoding a network into TWT7 (and TWT4-6 for old-format tests).

#[cfg(test)]
use super::super::frame::FrameKind;
use super::super::geom::Lv;
use super::super::net::{path_dir, path_edge, EdgeData, Join, Network, PathEntry, PlatformAt, PlatformPlace, TrackRec};
use super::super::params::*;
use super::blocks::EncodeCtx;
#[cfg(test)]
use super::{edge_kind_bits, MAGIC, MAGIC_TWT5, MAGIC_TWT6};
use super::{
    file_tracks, put_place, put_slot, saved_stops, OutPlace, BLOCKS, W, BODY_LEVEL, CONNS_BODY_LEVEL, CONNS_ID_BIT,
    FIFTHS_BODY, MAGIC_TWT7, OFFSET_BODY_LEVEL, OPEN_BIT, OPEN_BODY_LEVEL, PART_STEP, SET_BIT, SET_BODY_LEVEL, WAYS_BODY_LEVEL, XO_BODY_LEVEL,
};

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
/// Only marks crossovers in the decoder's `net.auto_turnbacks` handoff. Use `TrackApi::save` for a live game.
pub fn encode(net: &Network) -> Vec<u8> {
    encode_as(net, BODY_LEVEL, &net.auto_turnbacks)
}

/// T-5049: encode the network's inputs as TWT7, marking auto-placed turnback crossovers in `auto_xos`
/// via TWT7 bundle flag bit 9 so they survive save/reload.
pub fn encode_with_auto(net: &Network, auto_xos: &[u32]) -> Vec<u8> {
    encode_as(net, BODY_LEVEL, auto_xos)
}

/// T-3953: the network as builds before the track rework wrote it (TWT4, TWT5 or TWT6 by its frame), for the tests of
/// how old saves convert.
#[cfg(test)]
pub(crate) fn encode_old(net: &Network) -> Vec<u8> {
    let (nodes, edges, lines, node_id, edge_id, line_id) = dense_ids(net);
    let ctx = EncodeCtx { net, nodes: &nodes, edges: &edges, lines: &lines, node_id: &node_id, edge_id: &edge_id, line_id: &line_id };
    let mut w = W(vec![]);
    old_body(&mut w, net, &nodes, &edges, &node_id);
    write_lines(&mut w, &ctx, false);
    write_blocks(&mut w, &ctx);
    w.0
}

/// T-4826: the network as body level 7 wrote it, links numbered by their node, for the tests of how a save with links loads.
#[cfg(test)]
pub(crate) fn encode_level7(net: &Network) -> Vec<u8> {
    encode_as(net, 7, &[])
}

/// T-4775: the network as body level 9 wrote it (no track's way set by the player), for the tests of how such a save loads.
#[cfg(test)]
pub(crate) fn encode_level9(net: &Network) -> Vec<u8> {
    encode_as(net, 9, &[])
}

/// T-6082: the network as body level 12 wrote it (doubles carry no set flag), for the tests of how such a save loads.
#[cfg(test)]
pub(crate) fn encode_level12(net: &Network) -> Vec<u8> {
    encode_as(net, 12, &[])
}

/// T-6108: the network as body level 13 wrote it (unset 3+ tracks took their ways from connections), for load-step tests.
#[cfg(test)]
pub(crate) fn encode_level13(net: &Network) -> Vec<u8> {
    encode_as(net, 13, &[])
}

#[cfg(test)]
pub(crate) fn encode_at(net: &Network, level: u32) -> Vec<u8> {
    encode_as(net, level, &[])
}

fn dense_ids(net: &Network) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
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
    let mut line_id = vec![u32::MAX; net.line_count()];
    for (i, &l) in lines.iter().enumerate() {
        line_id[l as usize] = i as u32;
    }
    (nodes, edges, lines, node_id, edge_id, line_id)
}

fn write_lines(w: &mut W, c: &EncodeCtx, spans: bool) {
    w.u(c.lines.len() as u64);
    for &l in c.lines {
        let d = c.net.line_data(l).unwrap();
        w.s(&d.name);
        w.u(d.colour as u64);
        for t in if d.trains.is_some() { [0.0; 3] } else { d.tph } {
            w.tenth(t);
        }
        w.u(d.trains.is_some() as u64);
        if let Some(trains) = d.trains {
            for count in trains {
                w.u(count as u64);
            }
        }
        w.tenth(d.dwell_s);
        w.tenth(d.turnaround_s);
        w.u(d.cars as u64);
        w.u(d.stops.len() as u64);
        let mut prev = 0i64;
        for &s in &d.stops {
            let v = c.node_id.get(s as usize).copied().unwrap_or(u32::MAX) as i64;
            w.i(v - prev);
            prev = v;
        }
        // T-3959, T-3960 (body level 3): 1 + stored pick count (never 0: pre-T-5677 builds read 0 as "none stored");
        // loaded/new saves write 1 (stand-ins live in `LRS1`), older saves not yet loaded write back `load_table`.
        if spans {
            let picks = &saved_stops(c.net, l).picks;
            for &s in &d.stops {
                let ms: Vec<u32> = picks
                    .iter()
                    .filter(|x| x.0 == s)
                    .filter_map(|x| c.node_id.get(x.1 as usize).copied().filter(|&v| v != u32::MAX))
                    .collect();
                w.u(1 + ms.len() as u64);
                for v in ms {
                    w.u(v as u64);
                }
            }
        }
        path_out(w, c.net, &d.path, c.edge_id, spans);
        // T-3954 (body level 2): the return run the line keeps, routed (`Network::line_back`): 0 none, else 1, its
        // stops as the line's, its path as spans
        if spans {
            match &c.net.line_back[l as usize] {
                None => w.u(0),
                Some(b) => {
                    w.u(1);
                    w.u(b.stops.len() as u64);
                    let mut prev = 0i64;
                    for &s in &b.stops {
                        let v = c.node_id.get(s as usize).copied().unwrap_or(u32::MAX) as i64;
                        w.i(v - prev);
                        prev = v;
                    }
                    path_out(w, c.net, &b.path, c.edge_id, true);
                }
            }
        }
    }
}

fn write_blocks(w: &mut W, c: &EncodeCtx) {
    for b in &BLOCKS {
        if let Some(write) = b.write {
            write(w, c, b.tag);
        }
    }
}

fn encode_as(net: &Network, level: u32, auto_xos: &[u32]) -> Vec<u8> {
    let (nodes, edges, lines, node_id, edge_id, line_id) = dense_ids(net);
    let ctx = EncodeCtx { net, nodes: &nodes, edges: &edges, lines: &lines, node_id: &node_id, edge_id: &edge_id, line_id: &line_id };
    let mut w = W(vec![]);
    body_at(&mut w, net, &nodes, &edges, &node_id, level, auto_xos);
    write_lines(&mut w, &ctx, true);
    write_blocks(&mut w, &ctx);
    w.0
}

/// TWT4 to TWT6's nodes and edges (stations on their nodes, a piece's tracks as a count and a way).
#[cfg(test)]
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
    let auto_xos: std::collections::HashSet<_> = auto_xos.iter().copied().collect();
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
    // 9 auto-placed turnback crossover (T-5049), 10 laid as a crossover (body level 16); below body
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
        let auto_xo = level >= 4 && auto_xos.contains(&e);
        let crossover = level as u64 >= XO_BODY_LEVEL && d.tracks.is_crossover();
        w.u(d.built as u64 | ((d.off && !d.built) as u64) << 1 | (!d.thru.is_empty() as u64) << 2 | (d.sep as u64) << 4 | (d.kind as u64) << 5 | (joined as u64) << 8 | (auto_xo as u64) << 9 | (crossover as u64) << 10);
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
