//! Decoding TWT7 (and TWT4-6) network bytes into a `Network`.

use super::super::frame::FrameKind;
use super::super::geom::{Corner, Lv, Pi, Ramps};
use super::super::heights::LaidRamp;
use super::super::net::{
    app_entry, EdgeData, EndsState, Join, LineData, Network, NodeData, PathEntry, PlatformAt, PlatformsAt, StationData,
    Tracks, MAX_PARTS,
};
use super::super::params::*;
use super::blocks::{self, CornerLevels, DecodeCtx};
use super::{
    file_tracks, is_newer_magic, is_old_model, join_in, tracks_in, where_on, BLOCKS, R, BODY_LEVEL, BRANCH_BIT,
    BRANCH_BODY_LEVEL, CONNS_BODY_LEVEL, CONNS_ID_BIT, FIFTHS_BODY, LAID_BODY_LEVEL, LEVEL, MAGIC_TWT7, NEWER_FORMAT,
    OFFSET_BODY_LEVEL, OLD_CROSSOVER_KMH, OPEN_BIT, OPEN_BODY_LEVEL, PART_STEP, PURPOSE_BODY_LEVEL, KIND_BODY_LEVEL, LINE_MODES_LEVEL, RAMPS_BODY_LEVEL, SET_BIT,
    SET_BODY_LEVEL, WAYS_BODY_LEVEL, XO_BODY_LEVEL,
};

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
    let mut corner_levels = vec![];
    let (mut net, n_nodes, n_edges, old_links) = if twt7 {
        read_body(bytes, &mut r, &mut unknown, &mut body, &mut corner_levels)?
    } else {
        let (n, a, b) = read_old_body(bytes, &mut r, &mut unknown, &mut corner_levels)?;
        (n, a, b, vec![])
    };
    let spans = body >= 2;
    let picks = body >= 3;
    net.unmarked_crossovers = (body as u64) < XO_BODY_LEVEL;
    net.unmarked_branches = (body as u64) < BRANCH_BODY_LEVEL;
    // T-3949: until `LBN1` says otherwise, a save from before bundles
    net.bundles_known = false;
    // T-5170: until `LSS1` says otherwise, a save from before stored station spreads
    net.spreads_known = false;
    net.ends_state = if level < super::ENDS_LEVEL {
        EndsState::None
    } else {
        EndsState::PushFree
    };
    net.axes_old = level < super::AXIS_LEVEL;
    net.faces_old = level < super::FACE_LEVEL;
    net.balloons_old = level < super::BALLOON_LEVEL;
    net.single_balloons_old = level > super::LEGACY_04_LEVEL && level < super::TWO_WAY_END_LEVEL;
    net.legacy_old = level < super::LEGACY_LEVEL;
    net.legacy_04 = level > super::OLD_STATION_WAYS && level <= super::LEGACY_04_LEVEL;
    net.station_ways_old = level <= super::OLD_STATION_WAYS;
    net.conns_old = level < super::STORED_JOINS_LEVEL;
    net.ends_old = level < super::LIT_LEVEL;
    net.one_way_marks_old = level < super::ONE_WAY_MARKS_LEVEL;
    net.links_old = level < super::LINKED_ENDS_LEVEL;
    net.end_k_old = level < super::END_GAPS_LEVEL;
    let n_lines = r.ux()?;
    let mut dead_node = None;
    for _ in 0..n_lines {
        let id = net.alloc_line();
        let name = r.s()?;
        let colour = r.u32()?;
        let tph = [r.tenth()?, r.tenth()?, r.tenth()?];
        let trains = if r.u()? != 0 { Some([r.u32()?, r.u32()?, r.u32()?]) } else { None };
        // the dwell and turnaround a line stored before its type gave them (`Network::stands`)
        let _ = (r.tenth()?, r.tenth()?);
        let cars = r.u()? as u8;
        // T-2820: a broken line keeps what was deleted under it, written as an id past the dense
        // ones. Those point at one dead slot, in range and never reused, as in the game that saved it
        let stops: Vec<u32> = r.deltas()?.into_iter().map(|s| if (s as usize) < n_nodes { s } else { *dead_node.get_or_insert_with(|| net.alloc_node()) }).collect();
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
        let (mut path, path_gone) = path_in(&mut r, &net, n_edges, spans, &mut unknown)?;
        // T-3954: the return run the line keeps (body level 2)
        let (mut back, back_gone) = if spans && r.u()? == 1 {
            let stops: Vec<u32> = r.deltas()?.into_iter().map(|s| if (s as usize) < n_nodes { s } else { *dead_node.get_or_insert_with(|| net.alloc_node()) }).collect();
            let (bpath, gone) = path_in(&mut r, &net, n_edges, true, &mut unknown)?;
            net.load_table.lines[id as usize].back = Some(stops);
            (Some(super::super::net::RoutedBack { path: bpath }), gone)
        } else {
            (None, false)
        };
        if path_gone || back_gone {
            path.clear();
            back = None;
            net.load_table.lines[id as usize].back = None;
        }
        net.set_line(
            id,
            Some(LineData {
                rows: 0,
                x: Default::default(),
                symbol: String::new(),
                trains,
                auto: None,
                name,
                colour,
                stops,
                path,
                tph,
                cars,
                pick: Default::default(),
                bus: None,
                ferry: None,
                group: 0,
                group_name: String::new(),
                group_look: Default::default(),
                outer: vec![],
                day: 0,
                one_way: false,
                loop_kind: crate::track::net::LoopKind::None,
                limit: 0,
                weekend: Default::default(),
                only: vec![],
                fare_dist: false,
                exact: false,
                circuit: Default::default(),
                xo_drops: vec![], xo_taken: vec![],
                back,
            }),
        )
        .map_err(|e| format!("{e:?}"))?;
        // Leave `line_runs` empty until `LXS2`/`LRS1` decodes it or `migrate_runs()` derives it on load.
        net.line_circuit[id as usize] = Default::default();
        // (the store gives it a type by what is read so far; `LHS1` and `LTY1` say it)
        net.line_pick[id as usize] = TrainType::Train;
    }
    net.next_line_number = n_lines as u32 + 1;
    let mut ctx = DecodeCtx {
        net: &mut net,
        n_nodes,
        n_edges,
        n_lines,
        level,
        unknown,
        runs: vec![],
        dead_node,
        manual: vec![],
        ltw_counts: vec![],
        ltw_parent: vec![],
        ltw1_twins: vec![],
        corner_levels: (body < RAMPS_BODY_LEVEL).then(|| CornerLevels { pieces: corner_levels, planned: Default::default() }),
    };
    for b in &BLOCKS {
        if let Some(before) = b.before {
            before(&mut ctx);
        }
        if r.take_tag(b.tag) {
            (b.read)(&mut r, &mut ctx)?;
        }
    }
    if let Some(levels) = ctx.corner_levels.take() {
        decide_ramps(ctx.net, &levels);
    }
    blocks::fold_ltw(&mut ctx);
    blocks::prune_moves(&mut ctx);
    let unknown = ctx.unknown;
    let manual = ctx.manual;
    if level < LINE_MODES_LEVEL {
        give_types(&mut net);
    }
    for l in manual {
        fold_manual(&mut net, l);
    }
    net.take_touch();
    if !old_links.is_empty() {
        // body level 7's links (T-4826): which side of a node each end lies on comes from the derive, which a decode
        // leaves to `TrackWorld` (only a save with such links pays for it here)
        let unmarked = std::mem::take(&mut net.unmarked_branches);
        net.touch_all();
        let t = net.take_touch();
        net.derive(&t);
        fold_links(&mut net, &old_links);
        net.unmarked_branches = unmarked;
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

/// The types of the lines of a save from before they were stored: a tram line was one with a tram stop. One whose listed
/// stop is a joined station's platform on other track is known by the tram track it runs on.
fn give_types(net: &mut Network) {
    for l in 0..net.line_count() as u32 {
        let i = l as usize;
        if !net.line_ok(l) || net.line_bus[i].is_some() || net.line_ferry[i].is_some() {
            continue;
        }
        let back = net.line_back[i].as_ref().map_or(&[][..], |b| &b.path);
        net.line_pick[i] = if net.path_tram(net.line_path(l)) || net.path_tram(back) {
            TrainType::Tram
        } else {
            TrainType::of_line(net.stops_family(net.line_stops(l)), net.line_pick[i])
        };
    }
}

/// The ramps of a save from before they were stored (body level 18), placed where the game placed them from the corners'
/// levels: from then on nothing but an edit of a piece moves them.
fn decide_ramps(net: &mut Network, was: &CornerLevels) {
    let differ = |ends: [Lv; 2], mid: &[Lv]| mid.iter().chain([&ends[1]]).any(|&l| l != ends[0]);
    let drawn = |v: &[Corner], [a, b]: [Lv; 2], mid: &[Lv]| -> Vec<Pi> {
        let levels = std::iter::once(a).chain(mid.iter().copied()).chain([b]);
        v.iter().zip(levels).map(|(c, l)| c.at(l)).collect()
    };
    for (i, mid) in was.pieces.iter().enumerate() {
        if !net.edge_ok(i as u32) {
            continue;
        }
        let ends = [net.edge_a[i], net.edge_b[i]].map(|n| net.node_level[n as usize]);
        if differ(ends, mid) {
            let ramps = net.decide(&drawn(&net.edge_vertices(i as u32), ends, mid), net.edge_ramps(i as u32));
            net.edge_laid_ramps[i] = net.laid_ramps.replace(net.edge_laid_ramps[i], &ramps);
        }
    }
    // a branch's joint takes its level from the piece it is on, so that one goes first
    let mut plan = std::mem::take(&mut net.move_plan);
    let on_joint = |e: u32| [net.edge_a[e as usize], net.edge_b[e as usize]].iter().any(|&n| net.blueprint_host(n).is_some());
    let (last, first): (Vec<u32>, Vec<u32>) = was.planned.keys().partition(|&&e| on_joint(e));
    for e in first.into_iter().chain(last) {
        if !plan.edges.contains_key(&e) { continue; }
        let mid = &was.planned[&e];
        let kind = net.planned_kind(&plan, e);
        let ends = [net.edge_a[e as usize], net.edge_b[e as usize]].map(|n| net.planned_at(&plan, n).map_or(net.node_level[n as usize], |p| p.2));
        if differ(ends, mid) {
            let v = net.planned_line(&plan, e).v;
            let ramps = net.decide(&drawn(&v, ends, mid), Ramps::of(net.edge_ramp[e as usize], kind));
            plan.edges.get_mut(&e).unwrap().ramps = ramps;
        }
    }
    net.move_plan = plan;
}

/// A piece's corners and their levels (`put_pis`); `thru` skips an old save's drawn-through points.
pub(super) fn pis_in(r: &mut R, net: &Network, a: usize, thru: bool, cap: usize, fifths: bool) -> Result<(Vec<Corner>, Vec<Lv>), String> {
    let pis = pis_from(r, [net.node_x[a], net.node_y[a]], cap, Some(fifths))?;
    if thru {
        for _ in 0..r.u()? {
            r.mm()?;
            r.mm()?;
            lv_in(r, fifths)?;
        }
    }
    Ok(pis)
}

/// The corners of a piece from `at`, and their levels where the save has them, in fifths or whole (`put_pis`).
pub(super) fn pis_from(r: &mut R, mut at: [f64; 2], cap: usize, fifths: Option<bool>) -> Result<(Vec<Corner>, Vec<Lv>), String> {
    let n = r.ux()?;
    let (mut pis, mut levels) = (Vec::with_capacity(n.min(cap)), vec![]);
    for _ in 0..n {
        let [x, y] = r.step(&mut at)?;
        pis.push(Corner { x, y, radius: r.u()? as f64 * QUANT });
        if let Some(fifths) = fifths {
            levels.push(lv_in(r, fifths)?);
        }
    }
    Ok((pis, levels))
}

/// A piece's ramps (`put_ramps`).
pub(super) fn ramps_in(r: &mut R) -> Result<Vec<LaidRamp>, String> {
    r.list(|r| {
        let bad = || "bad ramp".to_string();
        let at = |v: u64| i64::try_from(v).map_err(|_| bad());
        let (s0, len) = (at(r.u()?)?, at(r.u()?)?);
        Ok(LaidRamp { s0, s1: s0.checked_add(len).ok_or_else(bad)?, to: lv_in(r, true)? })
    })
}

/// A node's or vertex's level: in fifths (`fifths`, TWT7 body level 10 up), else whole.
pub(super) fn lv_in(r: &mut R, fifths: bool) -> Result<Lv, String> {
    let v = r.i()?;
    let l = if fifths { i16::try_from(v).ok().map(Lv::of_fifths) } else { i8::try_from(v).ok().map(Lv::of) };
    l.ok_or_else(|| format!("level {v}"))
}

/// TWT4 to TWT6's nodes and edges (`old_body`): the network as the converter reads it (07-saves "How old saves
/// load"). Each edge loads as one piece with its tracks, ways and joins as they were, so it runs as before.
fn read_old_body(bytes: &[u8], r: &mut R, unknown: &mut usize, corner_levels: &mut Vec<Vec<Lv>>) -> Result<(Network, usize, usize), String> {
    let f = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
    let kind = match &bytes[..4] {
        b"TWT5" => FrameKind::Lcc,
        b"TWT6" => FrameKind::Merc,
        _ => FrameKind::Equirect,
    };
    let mut net = Network::new_in(kind, f(4), f(12), false);
    net.right_hand = r.u()? == 1;
    let n_nodes = r.ux()?;
    let mut at = [0.0; 2];
    for _ in 0..n_nodes {
        let id = net.alloc_node();
        let [x, y] = r.step(&mut at)?;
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
        let (pis, levels) = pis_in(r, &net, a as usize, tb & 8 != 0, bytes.len(), false)?;
        corner_levels.push(levels);
        // the old model wrote 0 to 2 (left and right of a double); nothing was ever loose
        let mut join = |end: u32, c: u64| {
            if matches!(c, 1 | 2) {
                net.old_side_joins.push((id << 1 | end, c == 1));
            }
            if c == 3 { join_in(4, unknown) } else { join_in(c, unknown) }
        };
        let tracks = if tracks == 1 { Tracks::single(oneway, [join(0, tb >> 13 & 3), join(1, tb >> 15 & 3)]) } else { Tracks::new(tracks) };
        net.set_edge(id, Some(EdgeData { a: a as u32, b: b as u32, tracks, pis, ramps: vec![], built, off, kind, sep, day: 0, limit: if crossover { OLD_CROSSOVER_KMH } else { 0 }, ramp: 0, bundle: Default::default(), shift: Default::default() })).map_err(|e| format!("{e:?}"))?;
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
fn path_in(r: &mut R, net: &Network, n_edges: usize, spans: bool, unknown: &mut usize) -> Result<(Vec<PathEntry>, bool), String> {
    let mut path = vec![];
    let mut gone = false;
    let mut prev = 0i64;
    for _ in 0..r.u()? {
        let v = r.i()?;
        prev += v >> 1;
        let e = prev as u32;
        let live = (e as usize) < n_edges;
        let dir = (v & 1) as u32;
        if spans {
            let x = r.u()?;
            let (slot, part) = ((x % PART_STEP).checked_sub(1), x / PART_STEP);
            let n = if live { net.edge_recs[e as usize].n() as u64 } else { 0 };
            if slot.map_or(live, |s| s >= n) || part >= MAX_PARTS as u64 {
                *unknown += 1;
            }
            if live {
                let part = if part < MAX_PARTS as u64 { part as u32 } else { 0 };
                path.push(net.span_entry(super::super::compile::TrackSpan { piece: e, slot: slot.filter(|&s| s < n).map(|s| s as u8), part, dir: dir as u8 }));
            } else {
                gone = true;
            }
        } else if live {
            path.push(net.entry_for(e, dir));
        } else {
            gone = true;
        }
    }
    Ok((path, gone))
}

type OldLinks = Vec<(u32, usize, usize, u16)>;

fn read_body(bytes: &[u8], r: &mut R, unknown: &mut usize, body: &mut u32, corner_levels: &mut Vec<Vec<Lv>>) -> Result<(Network, usize, usize, OldLinks), String> {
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
    let mut at = [0.0; 2];
    for _ in 0..n_nodes {
        let id = net.alloc_node();
        let [x, y] = r.step(&mut at)?;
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
    let mut edge_ids: Vec<u32> = Vec::new();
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
        let kind_hi = if level >= KIND_BODY_LEVEL as u64 { fl >> 11 & 1 } else { 0 };
        let kind = TrackKind::from_u8(((fl >> 5 & 7) | kind_hi << 3) as u8).unwrap_or_else(|| {
            *unknown += 1;
            TrackKind::Regular
        });
        let (mut read, mut joins, mut planned, mut held, mut ids, mut sets, mut opens, mut branches, mut offs) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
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
            let raw = [j & 3, j >> 2 & 3];
            let mut ends = [join_in(raw[0], unknown), join_in(raw[1], unknown)];
            let mut end_ids = [0u32; 2];
            for (end, at) in ends.iter_mut().enumerate() {
                if level >= 7 && j >> (6 + end) & 1 != 0 {
                    let k = if level < CONNS_BODY_LEVEL as u64 { Some(r.u()?) } else { None };
                    if raw[end] != 0 || k.is_some_and(|k| k > u16::MAX as u64) {
                        *unknown += 1;
                    } else {
                        *at = Join::Link;
                        if let Some(k) = k {
                            old_links.push((id, joins.len(), end, k as u16));
                        }
                    }
                } else if joins.is_empty() && matches!(raw[end], 1 | 2) {
                    net.old_side_joins.push((id << 1 | end as u32, raw[end] == 1));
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
            branches.push(if level >= BRANCH_BODY_LEVEL { [(j >> BRANCH_BIT) & 1 != 0, (j >> (BRANCH_BIT + 1)) & 1 != 0] } else { [false; 2] });
            if j >> match level { 0..=4 => 4, 5 => 5, 6 => 6, l if l < CONNS_BODY_LEVEL as u64 => CONNS_ID_BIT, l if l < SET_BODY_LEVEL => CONNS_ID_BIT + 2, l if l < OPEN_BODY_LEVEL => SET_BIT + 1, l if l < BRANCH_BODY_LEVEL => OPEN_BIT + 2, _ => BRANCH_BIT + 2 } != 0 || p && !built {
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
        let crossover = level >= XO_BODY_LEVEL && n == 1 && fl >> 10 & 1 != 0;
        if level < 4 && n == 1 {
            let raw = [fl >> 8 & 3, fl >> 10 & 3];
            for (end, &c) in raw.iter().enumerate() {
                if matches!(c, 1 | 2) {
                    net.old_side_joins.push((id << 1 | end as u32, c == 1));
                }
            }
            joins = vec![[join_in(raw[0], unknown), join_in(raw[1], unknown)]];
        } else if level >= 4 && fl >> 10 & 3 != (crossover as u64 | kind_hi << 1) {
            *unknown += 1;
        }
        for (s, (((((t, j), &p), &h), i), &st)) in tracks.recs_mut().iter_mut().zip(&joins).zip(&planned).zip(&held).zip(&ids).zip(&sets).enumerate() {
            t.set = st && n >= 2 || level < WAYS_BODY_LEVEL && n == 2 && t.way != 0 && t.way != super::super::compile::default_way(2, s, net.right_hand);
            t.join = *j;
            t.end = *i;
            t.planned = p;
            t.held = h;
        }
        // a held track with no planned track beside it (or itself planned) is no state the model holds
        for s in 0..tracks.n() as usize {
            if tracks.recs()[s].held && !tracks.holds(s) {
                *unknown += 1;
                tracks.recs_mut()[s].held = false;
            }
        }
        // Level 15-16 saves may carry dropped D5 opening bits: promote valid ones to player-set ways.
        let mut opened_any = false;
        for (s, &op) in opens.iter().take(tracks.n() as usize).enumerate() {
            if op == 0 {
                continue;
            }
            if n < 2 || tracks.recs()[s].set {
                *unknown += 1;
            } else if !tracks.holds(s) {
                let way = tracks.ways(net.right_hand)[s] | op;
                tracks.set_slot_way(s, way, net.right_hand);
                opened_any = true;
            }
        }
        if opened_any {
            tracks.repair(net.right_hand);
        }
        // T-4727, T-4865, T-5091: each track's base offset (`TrackRec::off`), if stored
        for (t, &o) in tracks.recs_mut().iter_mut().zip(&offs) {
            t.off = o.filter(|&c| c != 0 || n >= 2).map(crate::track::tracks::LineOff::from_cm);
        }
        if !tracks.valid() {
            // a join this build cannot hold (left or right on a bundle): kept as the old rule's
            *unknown += 1;
            tracks = if n == 1 { Tracks::single(oneway, [Join::Auto; 2]) } else { Tracks::new(n) };
        }
        if crossover {
            tracks.mark_crossover();
        }
        if let Some(&b) = branches.first() {
            for end in 0..2 {
                if b[end] {
                    tracks.mark_branch(end, true);
                }
            }
        }
        if branches.iter().skip(1).any(|b| b[0] || b[1]) {
            *unknown += 1;
        }
        if a < 0 || b < 0 || a as usize >= n_nodes || b as usize >= n_nodes {
            return Err("bad edge".into());
        }
        let (pis, ramps) = if level >= RAMPS_BODY_LEVEL as u64 {
            let at = [net.node_x[a as usize], net.node_y[a as usize]];
            (pis_from(r, at, bytes.len(), None)?.0, ramps_in(r)?)
        } else {
            let (pis, levels) = pis_in(r, &net, a as usize, fl & 4 != 0, bytes.len(), fifths)?;
            corner_levels.push(levels);
            (pis, vec![])
        };
        net.set_edge(id, Some(EdgeData { a: a as u32, b: b as u32, tracks, pis, ramps, built: fl & 1 != 0, off: fl & 2 != 0, kind, sep: fl & 16 != 0, day: 0, limit: if fl & 8 != 0 { OLD_CROSSOVER_KMH } else { 0 }, ramp: 0, bundle: Default::default(), shift: Default::default() })).map_err(|e| format!("{e:?}"))?;
        if fl & 8 != 0 {
            net.loaded_crossovers.push(id);
        }
        if level >= 4 && (fl >> 9 & 1) != 0 {
            net.placed_turnbacks.insert((id, 0));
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
    d.one_way = false;
    d.back = None;
    let _ = net.set_line(l, Some(d));
}
