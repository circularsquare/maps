//! Re-expressing a save's network in another coordinate frame (`convert_frame`).

use super::super::frame::FrameKind;
use super::super::heights;
use super::super::lateral::q64;
use super::super::net::{Network, PlatformAt, PlatformPlace, Where};
use super::super::params::quant;
use super::{decode, encode};

/// Re-express a save's network in another frame (T-125). Converts in place so every non-geometric
/// block (schedules, phases, splits, paces, offsets, moves, ranks, rows/hours, daily schedules,
/// shares, exact stops, an older save's stop blocks (the load table), move_plan off-set) is preserved automatically. Every plane
/// coordinate goes through longitude and latitude onto the 1 mm grid, and piece-chainage quantities
/// (anchor mids, planned branches' joints, stored spread pushes, stored track eases, ramps, rail waypoints, move_plan anchors) rescale
/// by each piece's new-to-old length ratio.
pub fn convert_frame(bytes: &[u8], to: FrameKind) -> Result<Vec<u8>, String> {
    let mut net = decode(bytes)?;
    // T-3974: a save from before bundles has them found by the load's rule, which leaves out its old crossover diagonals
    // (`loaded_crossovers`); the bytes written below keep neither, so the bundles are found here and written (`LBN1`)
    if !net.bundles_known || net.unmarked_crossovers {
        net.touch_all();
        let t = net.take_touch();
        net.derive(&t);
        if !net.bundles_known {
            super::super::legacy::find_bundles(&mut net);
        }
        if std::mem::take(&mut net.unmarked_crossovers) {
            net.mark_laid_crossovers();
        }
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
    let at_pt = |p: [f64; 2]| {
        let (x, y) = at(p[0], p[1]);
        [x, y]
    };
    let was_len: Vec<f64> = (0..net.edge_count() as u32)
        .map(|e| if net.edge_ok(e) { net.fit_shape(&net.edge_vertices(e)).len } else { 0.0 })
        .collect();
    let planned_len = |net: &Network| -> Vec<f64> { net.move_plan.edges.keys().map(|&e| net.fit_shape(&net.planned_line(&net.move_plan, e).v).len).collect() };
    let was_planned = planned_len(&net);

    for n in 0..net.node_count() {
        if net.node_ok(n as u32) {
            (net.node_x[n], net.node_y[n]) = at(net.node_x[n], net.node_y[n]);
        }
    }
    for st in net.stations.iter_mut().flatten() {
        if let Some(b) = st.berth.as_mut() {
            *b = at_pt(*b);
        }
    }
    for e in 0..net.edge_count() {
        if !net.edge_ok(e as u32) {
            continue;
        }
        let s = net.edge_pis[e];
        for p in &mut net.pis.data[s.off as usize..(s.off + s.len) as usize] {
            (p.x, p.y) = at(p.x, p.y);
        }
    }
    for bus in net.line_bus.iter_mut().flatten() {
        for p in &mut bus.points {
            *p = at_pt(*p);
        }
        for h in bus.placed_mut() {
            h.p = at_pt(h.p);
        }
        for (p, _) in &mut bus.only {
            *p = at_pt(*p);
        }
    }
    for ferry in net.line_ferry.iter_mut().flatten() {
        for p in &mut ferry.points {
            *p = at_pt(*p);
        }
    }
    for drops in &mut net.line_xo_drops {
        for p in drops {
            *p = at_pt(*p);
        }
    }
    for k in net.keeps.iter_mut().flatten() {
        (k.x, k.y) = at(k.x, k.y);
    }
    for b in net.buildings.iter_mut().flatten() {
        for c in &mut b.corners {
            *c = at_pt(*c);
        }
    }
    for (x, y, _) in net.move_plan.nodes.values_mut() {
        (*x, *y) = at(*x, *y);
    }
    for to in net.move_plan.edges.values_mut() {
        for p in &mut to.pis {
            (p.x, p.y) = at(p.x, p.y);
        }
    }

    net.set_frame(to);
    // Per edge: `Some((was_len, now_len))` for live edges, `None` for dead edges.
    let edge_lens: Vec<Option<(f64, f64)>> = (0..net.edge_count() as u32)
        .map(|e| net.edge_ok(e).then(|| (was_len[e as usize], net.fit_shape(&net.edge_vertices(e)).len)))
        .collect();
    let ratio = |piece: u32| -> Option<(f64, f64)> {
        let (was, now) = edge_lens.get(piece as usize).copied().flatten()?;
        (was > 0.0).then(|| (now / was, now))
    };

    for p in net.platforms.iter_mut().flatten() {
        if let PlatformPlace::Track(PlatformAt::On { piece, along: Where::Mid(mid), .. }) = &mut p.place {
            if let Some((r, now)) = ratio(*piece) {
                *mid = (*mid * r).clamp(0.0, now);
            }
        }
    }
    if net.spreads_known {
        for st in net.stations.iter_mut().flatten() {
            st.spread.retain_mut(|p| {
                let Some((was, now)) = edge_lens.get(p.piece as usize).copied().flatten() else {
                    return false;
                };
                let r = if was > 0.0 { now / was } else { 1.0 };
                p.s = [p.s[0] * r, p.s[1] * r];
                p.l = [p.l[0] * r, p.l[1] * r];
                true
            });
        }
    }
    for e in 0..net.edge_count() {
        if !net.edge_ok(e as u32) || (net.edge_recs[e].eases().is_empty() && net.edge_recs[e].blueprint_nodes().is_empty()) {
            continue;
        }
        if let Some((r, now)) = ratio(e as u32) {
            let mut joints = net.edge_recs[e].blueprint_nodes().to_vec();
            for b in &mut joints {
                b.s = q64((b.chainage() * r).clamp(0.0, now));
            }
            net.edge_recs[e].set_blueprint_nodes(joints);
            let scaled = net.edge_recs[e].eases().iter().filter_map(|te| te.scaled_chainage(r, now)).collect();
            net.edge_recs[e].set_eases(scaled);
        }
    }
    for c in &mut net.line_circuit {
        c.update_vias(|vias| {
            for v in vias {
                if let Some((r, now)) = ratio(v.piece) {
                    v.s = ((v.s as f64 * r).clamp(0.0, now)) as f32;
                }
            }
        });
    }
    let anchor_scales: Vec<(u32, f64, f64)> = net
        .move_plan
        .anchors
        .keys()
        .filter_map(|&m| {
            let (e, _) = net.place_on_piece(m)?;
            let (r, now) = ratio(e)?;
            Some((m, r, now))
        })
        .collect();
    for (m, r, now) in anchor_scales {
        if let Some(mid) = net.move_plan.anchors.get_mut(&m) {
            *mid = (*mid * r).clamp(0.0, now);
        }
    }
    for (e, &lens) in edge_lens.iter().enumerate() {
        if let Some((was, now)) = lens {
            let s = net.edge_laid_ramps[e];
            heights::rescale(&mut net.laid_ramps.data[s.off as usize..(s.off + s.len) as usize], was, now);
        }
    }
    let now_planned = planned_len(&net);
    for (to, (was, now)) in net.move_plan.edges.values_mut().zip(was_planned.into_iter().zip(now_planned)) {
        heights::rescale(&mut to.ramps, was, now);
    }

    Ok(encode(&net))
}
