//! Re-expressing a save's network in another coordinate frame (`convert_frame`).

use super::super::bus::keep::KeptStop;
use super::super::frame::FrameKind;
use super::super::geom::Pi;
use super::super::net::{EdgeData, Network, NodeData, PlatformAt, StationData};
use super::super::params::quant;
use super::{decode, encode};

/// Re-express a save's network in another frame (T-125). Every node, PI and drawn-through point
/// keeps its place on the ground (it goes through longitude and latitude and is put back on the
/// 1 mm grid); ids, levels, radii, stations, lines and flags are copied as they are. The geometry
/// is re-derived on load, so lengths and costs follow the new frame (a legacy network gets about
/// 1.2% longer around Philadelphia); money, schedules and fares are not touched. Not applied to
/// any save unasked: a legacy save stays in its frame unless a player converts it.
pub fn convert_frame(bytes: &[u8], to: FrameKind) -> Result<Vec<u8>, String> {
    let mut net = decode(bytes)?;
    // T-3974: a save from before bundles has them found by the load's rule, which leaves out its old crossover diagonals
    // (`loaded_crossovers`); the bytes written below keep neither, so the bundles are found here and written (`LBN1`)
    if !net.bundles_known {
        net.touch_all();
        let t = net.take_touch();
        net.derive(&t);
        super::super::legacy::find_bundles(&mut net);
    }
    if net.frame_kind == to {
        return Ok(encode(&net));
    }
    // The target frame at the save's home origin (a Mercator frame keeps it but does not use it).
    let (from, into) = (net.frame(), super::super::frame::Frame::new(to, net.origin_lon, net.origin_lat));
    let at = |x: f64, y: f64| {
        let (lon, lat) = from.to_lonlat(x, y);
        let (x, y) = into.from_lonlat(lon, lat);
        (quant(x), quant(y))
    };
    let mut out = Network::new_in(to, net.origin_lon, net.origin_lat, net.right_hand);
    out.bundles_known = net.bundles_known;
    out.spreads_known = net.spreads_known;
    for n in 0..net.node_count() as u32 {
        let id = out.alloc_node();
        if !net.node_ok(n) {
            continue;
        }
        let i = n as usize;
        let (x, y) = at(net.node_x[i], net.node_y[i]);
        out.set_node(id, Some(NodeData { x, y, level: net.node_level[i], flying: net.node_flying[i] })).map_err(|e| format!("{e:?}"))?;
        if net.platform_len(i as u32) > 0 {
            // T-4043: a stop node after its station's first joins the first's station (ids are the same, allocated in order)
            let joins = net.station_of(n).and_then(|s| net.station_nodes(s).first().copied()).filter(|&f| f != n).and_then(|f| out.station_of(f));
            let d = net.station_data(n).map(|d| StationData { berth: d.berth.map(|b| { let (x, y) = at(b[0], b[1]); [x, y] }), id: joins, ..d });
            out.set_station(id, d).map_err(|e| format!("{e:?}"))?;
        }
    }
    let moved = |p: &Pi| {
        let (x, y) = at(p.x, p.y);
        Pi { x, y, ..*p }
    };
    for e in 0..net.edge_count() as u32 {
        let id = out.alloc_edge();
        if let Some(d) = net.edge_data(e) {
            let d = EdgeData { pis: d.pis.iter().map(&moved).collect(), thru: d.thru.iter().map(&moved).collect(), ..d };
            out.set_edge(id, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
    }
    // T-4826: the nodes' pairs of track end ids (the ends came with the pieces, and the nodes keep their ids)
    for n in 0..net.node_count() as u32 {
        if net.node_ok(n) && !net.conns_at(n).is_empty() {
            out.set_conns(n, net.conns_at(n).to_vec());
        }
    }
    // T-4520: an anchor's platforms keep their place along their piece, whose length the new frame changes (its ids are
    // the same, allocated in order); measured on the shapes, since neither network is derived
    for n in 0..net.node_count() as u32 {
        let Some(mut d) = out.station_data(n) else { continue };
        let mut moved = false;
        for a in d.at.all_mut() {
            if let PlatformAt::On { piece, mid, .. } = a {
                if !net.edge_ok(*piece) || !out.edge_ok(*piece) {
                    continue;
                }
                let len = |m: &Network| m.fit_edge(*piece, &m.edge_vertices(*piece)).len;
                let (was, now) = (len(&net), len(&out));
                if was > 0.0 {
                    *mid = (*mid * now / was).clamp(0.0, now);
                    moved = true;
                }
            }
        }
        if moved {
            out.set_station(n, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
    }
    // T-5170: stored station spread pushes scale along each piece by its new length ratio in the target frame.
    if net.spreads_known {
        for n in 0..net.node_count() as u32 {
            if !net.node_ok(n) || net.spread_node(n) != n {
                continue;
            }
            let src = net.stored_spread(n);
            if src.is_empty() {
                continue;
            }
            let pushes: Vec<crate::track::net::Push> = src
                .iter()
                .filter_map(|&p| {
                    if !net.edge_ok(p.piece) || !out.edge_ok(p.piece) {
                        return None;
                    }
                    let was = net.fit_edge(p.piece, &net.edge_vertices(p.piece)).len;
                    let now = out.fit_edge(p.piece, &out.edge_vertices(p.piece)).len;
                    let r = if was > 0.0 { now / was } else { 1.0 };
                    Some(crate::track::net::Push { s: [p.s[0] * r, p.s[1] * r], l: [p.l[0] * r, p.l[1] * r], ..p })
                })
                .collect();
            out.set_station_spread(n, pushes);
        }
    }
    for l in 0..net.line_count() as u32 {
        let id = out.alloc_line();
        if let Some(mut d) = net.line_data(l) {
            if let Some(r) = d.bus.as_mut() {
                r.points = r.points.iter().map(|p| { let (x, y) = at(p[0], p[1]); [x, y] }).collect();
            }
            if let Some(r) = d.ferry.as_mut() {
                r.points = r.points.iter().map(|p| { let (x, y) = at(p[0], p[1]); [x, y] }).collect();
            }
            out.set_line(id, Some(d)).map_err(|e| format!("{e:?}"))?;
            out.line_symbol[id as usize] = net.line_symbol[l as usize].clone();
        }
    }
    // T-3954: kept returns name the same ids
    out.line_back = net.line_back.clone();
    out.line_share = net.line_share.clone();
    out.line_share_count = net.line_share_count.clone();
    out.only_sets = net.only_sets.clone();
    out.next_line_number = net.next_line_number;
    out.links = net.links.clone();
    out.keeps = net.keeps.iter().map(|k| k.as_ref().map(|k| { let (x, y) = at(k.x, k.y); KeptStop { x, y, ..k.clone() } })).collect();
    out.apart = net.apart.clone();
    out.buildings = net.buildings.iter().map(|b| b.as_ref().map(|b| super::super::building::Building { name: b.name.clone(), corners: b.corners.iter().map(|p| { let (x, y) = at(p[0], p[1]); [x, y] }).collect() })).collect();
    out.auto_turnbacks = net.auto_turnbacks.clone();
    Ok(encode(&out))
}
