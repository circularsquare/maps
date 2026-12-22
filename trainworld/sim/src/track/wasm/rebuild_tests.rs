//! T-3059: rebuilding constructed track in place at another level or track type.

use super::*;
use crate::track::lv::Lv;
use crate::track::wasm::test_util::{api_bare as api, live, tool_station};

#[test]
fn t4483_retyping_rail_leaves_monorail_alone() {
    let mut a = api();
    a.set_cash(1e6);
    for (kind, y) in [(TrackKind::Regular, 0.0), (TrackKind::Monorail, 500.0)] {
        a.set_route_kind(kind as u8);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 1000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let edges = live(&a);
    assert_eq!(edges.len(), 2);
    let mono = *edges.iter().find(|&&e| a.w.net.edge_kind[e as usize] == TrackKind::Monorail).unwrap();
    for (target, kind) in [(2, TrackKind::HighSpeed), (1, TrackKind::Regular)] {
        let q = a.rebuild_quote(&edges, &[], 99.0, target, 0);
        assert_eq!((q[1], q[3], q[4], q[5]), (1.0, 1.0, 1.0, mono as f64), "{q:?}");
        assert_eq!(a.issue_kinds(), "KeepsKind:Monorail");
        assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, target, 0), 0, "{}", a.issues());
        assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == if e == mono { TrackKind::Monorail } else { kind }));
    }
}

/// A built 8 km run with a station 1 km from each end and a line over it, 3 pieces of track.
fn run() -> (TrackApi, [u32; 2], u32) {
    let mut a = api();
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let st: [u32; 2] = stations_at(&mut a, &[1000.0, 7000.0]).try_into().unwrap();
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[line as usize].running);
    (a, st, line)
}

/// Stations S0, S1, ... placed on the track (`add_station` kind 3) at each `x` along y = 0, their nodes.
fn stations_at(a: &mut TrackApi, xs: &[f64]) -> Vec<u32> {
    let mut st = vec![];
    for (i, &x) in xs.iter().enumerate() {
        let n = &a.w.net;
        let e = live(a).into_iter().find(|&e| n.node_x[n.edge_a[e as usize] as usize] < x && n.node_x[n.edge_b[e as usize] as usize] > x).unwrap();
        assert_eq!(a.add_station(3, e, x, 0.0, 200, format!("S{i}")), 0, "{}", a.issues());
        st.push((0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && (a.w.net.node_x[n as usize] - x).abs() < 0.5).unwrap());
    }
    st
}

fn levels(a: &TrackApi, e: u32) -> Vec<i8> {
    let d = a.w.net.edge_data(e).unwrap();
    d.pis.iter().map(|p| p.level.whole()).collect()
}

/// The whole run and both stations as a viaduct: the same ids and names, the line still running, the
/// full new price taken, no undo, and the quote said the same beforehand.
#[test]
fn the_whole_run_rebuilds_as_a_viaduct_for_its_full_price() {
    let (mut a, st, line) = run();
    let edges = live(&a);
    let names: Vec<String> = st.iter().map(|&n| a.w.net.station_data(n).unwrap().name).collect();
    let ground = a.rebuild_ground(&edges, &st, 1.0, 0, 0);
    let blocks = a.terrain_blocks_under();
    assert!(!blocks.is_empty());
    assert_eq!(ground[0], blocks.len() as f64);
    assert_eq!(&ground[1..=blocks.len()], blocks.iter().copied().map(f64::from).collect::<Vec<_>>());
    let water = blocks.len() + 1;
    let mut at = water + 1 + 2 * ground[water] as usize;
    for &e in &edges {
        let line = a.edge_render(e);
        assert_eq!(ground[at] as usize, line.len() / 3);
        at += 1;
        for p in line.chunks_exact(3) {
            assert_eq!(&ground[at..at + 2], &p[..2]);
            at += 2;
        }
    }
    assert_eq!(at, ground.len());
    let q = a.rebuild_quote(&edges, &st, 1.0, 0, 0);
    assert!(q[0] > 0.0 && q[1] as usize == edges.len() && q[2] == 2.0 && q[3] == 0.0, "{q:?} {}", a.issues());
    assert_eq!(q.len(), 5 + edges.len(), "the changed edges follow the (no) refused ones");
    // T-3060: the preview's looks name every changed edge at the new level, before anything is applied
    let looks = a.rebuild_quote_looks();
    assert_eq!(looks.len(), 5 * edges.len(), "{looks:?}");
    assert!(looks.chunks(5).all(|c| c[3] == 1.0 && c[4] == 1.0 && edges.contains(&(c[0] as u32))), "{looks:?}");
    let (cash, built) = (a.cash(), a.built_cost());
    assert_eq!(a.rebuild_pieces(&edges, &st, 1.0, 0, 0), 0, "{}", a.issues());
    assert_eq!(a.last_skipped(), 0);
    assert!((cash - a.cash() - q[0]).abs() < 1e-9, "charged {} quoted {}", cash - a.cash(), q[0]);
    assert!((a.last_charge() - q[0]).abs() < 1e-9);
    let full: f64 = edges.iter().map(|&e| a.w.net.edge_cost[e as usize]).sum::<f64>() + st.iter().map(|&n| a.w.net.station_build_price(n)).sum::<f64>();
    assert!((q[0] - full).abs() < 1e-9, "the full price of all of it");
    assert!(a.built_cost() != built, "the built value moved with the price");
    assert_eq!(live(&a), edges, "no edge made or lost");
    for &e in &edges {
        assert!(a.w.net.edge_built[e as usize]);
        assert!(levels(&a, e).iter().all(|&l| l == 1), "{e}: {:?}", levels(&a, e));
    }
    for (i, &n) in st.iter().enumerate() {
        assert_eq!(a.w.net.station_data(n).unwrap().name, names[i]);
        assert!(a.w.net.station_built(n) && a.w.net.node_level[n as usize] == 1);
    }
    assert_eq!(a.line_stops(line), st);
    assert!(a.w.svc.lines[line as usize].running && !a.w.net.line_broken[line as usize]);
    assert!(!a.can_undo(), "final");
    // rebuilt again as it is: nothing to do, nothing charged
    assert_eq!(a.rebuild_pieces(&edges, &st, 1.0, 0, 0), 1);
    assert_eq!(a.last_skipped(), 0);
}

/// Cheaper track is charged in full too, and a viaduct that was already there costs nothing to leave.
#[test]
fn a_cheaper_rebuild_still_pays_the_full_new_price() {
    let (mut a, st, _) = run();
    let edges = live(&a);
    assert_eq!(a.rebuild_pieces(&edges, &st, 1.0, 0, 0), 0, "{}", a.issues());
    let cash = a.cash();
    let q = a.rebuild_quote(&edges, &st, 0.0, 0, 0);
    assert!(q[0] > 0.0, "{q:?}");
    assert_eq!(a.rebuild_pieces(&edges, &st, 0.0, 0, 0), 0, "{}", a.issues());
    assert!((cash - a.cash() - q[0]).abs() < 1e-9);
}

#[test]
fn the_whole_run_rebuilds_as_high_speed() {
    let (mut a, st, line) = run();
    let edges = live(&a);
    let cash = a.cash();
    let q = a.rebuild_quote(&edges, &st, 99.0, 2, 0);
    assert!(q[0] > 0.0 && q[1] as usize == edges.len() && q[2] == 2.0, "{q:?}");
    assert_eq!(a.rebuild_pieces(&edges, &st, 99.0, 2, 0), 0, "{}", a.issues());
    assert!((cash - a.cash() - q[0]).abs() < 1e-9);
    for &e in &edges {
        assert!(a.w.net.edge_kind[e as usize].is_hsr() && a.w.net.edge_built[e as usize]);
        assert!(levels(&a, e).iter().all(|&l| l == 0), "level kept");
    }
    assert_eq!(a.line_stops(line), st);
    assert!(a.w.svc.lines[line as usize].running);
    // and back
    assert_eq!(a.rebuild_pieces(&edges, &st, 99.0, 1, 0), 0, "{}", a.issues());
    assert!(edges.iter().all(|&e| !a.w.net.edge_kind[e as usize].is_hsr()));
}

/// Level and type in one rebuild.
#[test]
fn level_and_type_change_together() {
    let (mut a, st, _) = run();
    let edges = live(&a);
    assert_eq!(a.rebuild_pieces(&edges, &st, -1.0, 2, 0), 0, "{}", a.issues());
    for &e in &edges {
        assert!(a.w.net.edge_kind[e as usize].is_hsr());
        assert!(levels(&a, e).iter().all(|&l| l == -1));
    }
}

/// T-3241: a pick of track that leaves its stations out still takes them to the new level, and charges them.
#[test]
fn stations_on_the_picked_track_move_with_it_unpicked() {
    let (mut a, st, line) = run();
    let edges = live(&a);
    let cash = a.cash();
    let q = a.rebuild_quote(&edges, &[], 1.0, 0, 0);
    assert_eq!((q[3], q[2]), (0.0, 2.0), "nothing refused, both stations charged: {q:?} {}", a.issue_kinds());
    assert_eq!(a.cash(), cash, "a quote spends nothing");
    assert_eq!(a.rebuild_pieces(&edges, &[], 1.0, 0, 0), 0, "{}", a.issue_kinds());
    assert!((cash - a.cash() - q[0]).abs() < 1e-9);
    assert!(edges.iter().all(|&e| levels(&a, e).iter().all(|&l| l == 1)));
    assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == 1), "stations moved");
    assert_eq!(a.w.net.station_data(st[0]).unwrap().name, "S0");
    assert!(a.w.svc.lines[line as usize].running);
}

/// Heights along `e` from node `from` every 10 m, in levels: (metres from `from`, level).
fn profile_from(a: &TrackApi, e: u32, from: u32) -> Vec<(f64, f64)> {
    let (vert, len) = (a.w.net.edge_vert(e), a.w.net.edge_len[e as usize]);
    let flip = a.w.net.edge_a[e as usize] != from;
    let mut out = vec![];
    let mut s = 0.0;
    while s <= len + 1e-6 {
        let at = if flip { len - s } else { s };
        out.push((s, crate::track::geom::height_at(vert, at.clamp(0.0, len)) / LEVEL_H));
        s += 10.0;
    }
    out
}

/// The quote's stretches beyond the pick: (edge, the node it starts at, metres).
fn beyond_of(q: &[f64]) -> Vec<(u32, u32, f64)> {
    q[5 + q[3] as usize + q[1] as usize..].chunks(3).map(|c| (c[0] as u32, c[1] as u32, c[2])).collect()
}

fn ends_of(a: &TrackApi, e: u32) -> [u32; 2] {
    [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]]
}

/// The live piece within a metre of (`x`, `y`).
fn piece_at(a: &TrackApi, x: f64, y: f64) -> u32 {
    live(a).into_iter().find(|&e| a.w.net.project(e, x, y).1 < 1.0).unwrap()
}

/// T-4518: the piece at (`x`, 0) and its part there, as a click between stations picks it.
fn between(a: &TrackApi, x: f64) -> (u32, u32) {
    let e = piece_at(a, x, 0.0);
    (e, a.part_at(e, x, 0.0))
}

/// No track rule broken anywhere.
fn all_valid(a: &TrackApi) {
    let nodes: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).collect();
    assert_eq!(a.w.net.validate(&live(a), &nodes, &[]), vec![]);
}

/// T-3241, T-4518: the part of a piece between stations rebuilt to another level takes the stations with it, platforms
/// flat, and the track beyond ramps from cuts just past the outer platforms:
/// - the players' case (a 4.3 km stretch between Roissy-en-Brie and Ozoir-la-Ferriere to -2), and to +1: nothing is
///   refused, the line runs, and the price is the part, the two stations and the ramps beyond as built new; as a
///   blueprint, the level button does the same, free and in one undo;
/// - the piece beyond a station too short for its ramp and ending at a junction: the station stays, so the picked part
///   cannot change, and the refusal says there is no room to change level;
/// - a short piece beyond the station running on through a plain joint: it and the joint go to the level whole, and
///   the ramp is on the piece after, from the joint;
/// - track beyond that curves: the ramp goes on the first straight it fits on (before the curve for one level, after it
///   for two), the shape and speed limit of that piece kept, on ordinary and on high-speed track;
/// - a station at the end of the track just moves; a short piece from a station to a loose end moves whole.
#[test]
fn ramps_beyond_a_rebuilt_part() {
    for level in [-2i8, 1] {
        let mut a = api();
        a.set_cash(1e6);
        let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let e0 = piece_at(&a, 4000.0, 0.0);
        assert_eq!(a.set_tracks_way(&[e0, e0], &[0, 1], &[3, 3]), 0, "{}", a.issues());
        let st: [u32; 2] = stations_at(&mut a, &[1000.0, 7000.0]).try_into().unwrap();
        let line = a.new_line_id();
        assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let (e, k) = between(&a, 4000.0);
        assert!(k <= 1, "part index {k}");
        let q = a.rebuild_parts_quote(&[e], &[k], &[], level as f64, 0, 0);
        assert_eq!((q[1], q[2], q[3]), (1.0, 2.0, 0.0), "{level}: the part and two stations, nothing refused: {q:?} {}", a.issue_kinds());
        let bey = beyond_of(&q);
        // from the cut 2 m past the platform, the ramp 2 m on
        let ramp = 2.0 + 200.0 * (level as f64).abs();
        assert_eq!(bey.len(), 2, "{bey:?}");
        for &(_, _, m) in &bey {
            assert!((m - ramp).abs() < 0.5, "{level}: the ramp ends {m} m past the cut, wanted about {ramp}");
        }
        let cash = a.cash();
        assert_eq!(a.rebuild_parts(&[e], &[k], &[], level as f64, 0, 0), 0, "{}", a.issue_kinds());
        assert_eq!(a.last_skipped(), 0);
        assert!((cash - a.cash() - q[0]).abs() < 1e-9, "charged {} quoted {}", cash - a.cash(), q[0]);
        assert!(!a.can_undo(), "built: final, cut and all");
        let mid = piece_at(&a, 4000.0, 0.0);
        assert!((a.w.net.edge_len[mid as usize] - (6000.0 + 2.0 * 102.0)).abs() < 2.5, "cut 2 m past both platforms: {}", a.w.net.edge_len[mid as usize]);
        let outer: Vec<u32> = [500.0, 7500.0].iter().map(|&x| piece_at(&a, x, 0.0)).collect();
        let bey: Vec<(u32, u32, f64)> = outer.iter().map(|&o| (o, ends_of(&a, o).into_iter().find(|n| ends_of(&a, mid).contains(n)).unwrap(), ramp)).collect();
        let net = &a.w.net;
        // the stretches beyond: the platform's end and the ramp, at the new level's rate (a ramp is charged
        // at its dearer end), not the rest of those pieces at ground
        let part = q[0] - net.edge_cost[mid as usize] - st.iter().map(|&n| net.station_build_price(n)).sum::<f64>();
        let want = 2.0 * ramp / 1000.0 * BASE_COST_PER_KM * level_mult(level as i8);
        assert!((part - want).abs() < 0.1, "{level}: the stretches beyond cost {part}, wanted {want}");
        assert!(st.iter().all(|&n| net.node_level[n as usize] == level), "{level}: both stations moved");
        flat_at(&a, mid, level);
        for &(e, from, _) in &bey {
            let far = ends_of(&a, e).into_iter().find(|&n| n != from).unwrap();
            assert_eq!(net.node_level[far as usize], 0, "the far end stays");
            for (s, h) in profile_from(&a, e, from) {
                if s <= 2.0 {
                    assert!((h - level as f64).abs() < 1e-9, "{level}: flat past the platform, {s} m: {h}");
                }
                if s >= ramp + 0.5 {
                    assert!(h.abs() < 1e-9, "{level}: back at ground by {s} m: {h}");
                }
            }
        }
        all_valid(&a);
        assert_eq!(a.line_stops(line), st);
        assert!(a.w.svc.lines[line as usize].running && !a.w.net.line_broken[line as usize]);
    }

    // the level button on the same pick as a blueprint
    let mut a = api();
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let st = stations_at(&mut a, &[1000.0, 7000.0]);
    let (e, k) = between(&a, 4000.0);
    let cash = a.cash();
    assert_eq!(a.set_parts_level(&[e], &[k], -2.0), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    assert_eq!(a.cash(), cash);
    assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == -2));
    flat_at(&a, piece_at(&a, 4000.0, 0.0), -2);
    all_valid(&a);
    assert_eq!(a.undo(), 0);
    assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == 0));
    assert_eq!(live(&a), vec![e], "one undo, the cuts too");
    assert!(live(&a).iter().all(|&e| a.w.net.edge_data(e).unwrap().pis.is_empty()), "the ramps' corners gone with the undo");

    // no room beyond a station before a junction
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e0 = piece_at(&a, 4000.0, 0.0);
    assert_eq!(a.set_tracks_way(&[e0, e0], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    let st: [u32; 2] = stations_at(&mut a, &[1000.0, 7000.0]).try_into().unwrap();
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let tail = piece_at(&a, 7500.0, 0.0);
    let ends = [2.0, tail as f64, 7300.0, 0.0, 0.0, 0.0, 0.0, 9500.0, 1500.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let (e, k) = between(&a, 4000.0);
    let q = a.rebuild_parts_quote(&[e], &[k], &[], -2.0, 0, 0);
    assert_eq!((q[1], q[3]), (0.0, 1.0), "{q:?}");
    assert!(a.issue_kinds().contains("RampTooShort"), "{}", a.issue_kinds());
    assert_eq!(a.rebuild_parts(&[e], &[k], &[], -2.0, 0, 0), 1);
    assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == 0));

    // a short piece beyond carries the ramp on through a joint
    let mut a = api();
    a.set_cash(1e6);
    let free = |x: f64| [0.0, 0.0, x, 0.0, 0.0];
    let node_at = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 0.5).unwrap();
    let route = |a: &mut TrackApi, from: [f64; 5], x: f64| {
        let ends: Vec<f64> = from.iter().copied().chain(free(x)).collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issue_kinds());
    };
    route(&mut a, free(0.0), 3000.0);
    let n3000 = node_at(&a, 3000.0);
    route(&mut a, [1.0, n3000 as f64, 0.0, 0.0, 0.0], 3150.0);
    let joint = node_at(&a, 3150.0);
    route(&mut a, [1.0, joint as f64, 0.0, 0.0, 0.0], 6000.0);
    let s0 = tool_station(&mut a, n3000, 200, "S0");
    let e0 = live(&a).into_iter().find(|&e| ends_of(&a, e).contains(&n3000) && !ends_of(&a, e).contains(&joint)).unwrap();
    assert_eq!(a.add_station(3, e0, 500.0, 0.0, 200, "S1".into()), 0, "{}", a.issue_kinds());
    let s1 = node_at(&a, 500.0);
    assert_eq!(a.set_tracks_way(&[e0, e0], &[0, 1], &[3, 3]), 0, "{}", a.issue_kinds());
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[s1, s0], 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.net.node_ports[joint as usize].n, 2, "a plain joint");
    // T-4518: S1 on e0, the part between it and S0 at e0's end picked
    let k = a.part_at(e0, 1500.0, 0.0);
    let short = *live(&a).iter().find(|&&e| ends_of(&a, e).contains(&n3000) && ends_of(&a, e).contains(&joint)).unwrap();
    let long = *live(&a).iter().find(|&&e| ends_of(&a, e).contains(&joint) && e != short).unwrap();
    let q = a.rebuild_parts_quote(&[e0], &[k], &[], -2.0, 0, 0);
    assert_eq!(q[3], 0.0, "{q:?} {}", a.issue_kinds());
    let bey = beyond_of(&q);
    assert!(bey.iter().any(|&(e, f, m)| e == short && f == n3000 && (m - 150.0).abs() < 0.5), "{bey:?}");
    assert!(bey.iter().any(|&(e, f, m)| e == long && f == joint && (m - 402.0).abs() < 0.5), "{bey:?}");
    assert_eq!(a.rebuild_parts(&[e0], &[k], &[], -2.0, 0, 0), 0, "{}", a.issue_kinds());
    assert_eq!((a.w.net.node_level[n3000 as usize], a.w.net.node_level[joint as usize], a.w.net.node_level[s1 as usize]), (Lv::of(-2), Lv::of(-2), Lv::of(-2)));
    flat_at(&a, short, -2);
    all_valid(&a);
    assert!(a.w.svc.lines[line as usize].running);

    // a ramp beyond finds a straight and keeps the shape
    for hsr in [false, true] {
        for level in [-1i8, -2] {
            let mut a = api();
            a.set_cash(1e6);
            a.set_route_hsr(hsr);
            // west to east, then a 300 m curve at x = 1500 up to the north-east
            let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 1777.0, 0.0];
            assert_eq!(a.add_route(&ends, &[1500.0, 0.0, 300.0, 0.0], 2, false), 0, "{}", a.issues());
            let e_whole = live(&a)[0];
            assert_eq!(a.set_tracks_way(&[e_whole, e_whole], &[0, 1], &[3, 3]), 0, "{}", a.issues());
            let st = stations_at(&mut a, &[400.0, 1000.0]);
            let line = a.new_line_id();
            assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issue_kinds());
            assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
            // T-4518: one piece, the stations on it; the part between them picked
            let whole = live(&a);
            assert_eq!(whole.len(), 1);
            let (p, k) = (whole[0], a.part_at(whole[0], 700.0, 0.0));
            let info = |a: &TrackApi, e: u32| a.edges_info().chunks(10).find(|c| c[0] as u32 == e).unwrap().to_vec();
            let (before, shape) = (info(&a, p), a.w.net.edge_pieces(p).to_vec());
            let q = a.rebuild_parts_quote(&[p], &[k], &[], level as f64, 0, 0);
            assert_eq!(q[3], 0.0, "{hsr} {level}: {q:?} {}", a.issue_kinds());
            // the ramp past the east station (the west one, 298 m to a loose end, takes no more room)
            let on_curve = beyond_of(&q).iter().map(|x| x.2).fold(0.0, f64::max);
            let top = if hsr { V_HSR } else { V_TOP };
            let slow = |p: &[crate::track::geom::Piece]| p.iter().filter(|p| p.v_curve() < top - 0.01).count();
            if level == -1 {
                assert!((on_curve - 202.0).abs() < 0.5, "{hsr} {level}: on the straight before the curve, {on_curve}");
            } else {
                assert!(on_curve > 548.0 && on_curve < 998.0, "{hsr} {level}: on the straight after the curve, {on_curve}");
            }
            assert_eq!(a.rebuild_parts(&[p], &[k], &[], level as f64, 0, 0), 0, "{}", a.issue_kinds());
            let far = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 3000.0).hypot(a.w.net.node_y[n as usize] - 1777.0) < 1.0).unwrap();
            let curve = live(&a).into_iter().find(|&e| ends_of(&a, e).contains(&far)).unwrap();
            let joint = ends_of(&a, curve).into_iter().find(|&n| n != far).unwrap();
            assert_eq!(a.w.net.edge_kind[curve as usize].is_hsr(), hsr);
            let after = info(&a, curve);
            let total: f64 = live(&a).iter().map(|&e| a.w.net.edge_len[e as usize]).sum();
            assert!((total - before[5]).abs() < 0.15, "{hsr} {level}: length {} to {total}", before[5]);
            let c = before[5] - after[5];
            assert!((c - 1102.0).abs() < 2.5, "{hsr} {level}: cut 2 m past the east platform, {c}");
            assert!((after[7] - before[7]).abs() <= before[7].abs().max(1.0) * 1e-6, "{hsr} {level}: the speed limit stays ({} vs {})", after[7], before[7]);
            assert_eq!(slow(a.w.net.edge_pieces(curve)), slow(&shape), "{hsr} {level}: no new curve under the track's top speed");
            let mut s = 0.0;
            while s < after[5] {
                let (p, n) = (crate::track::geom::pos_at(&shape, c + s), crate::track::geom::pos_at(a.w.net.edge_pieces(curve), s));
                assert!((p.0 - n.0).hypot(p.1 - n.1) < 0.25, "{hsr} {level}: the shape moved at {s}");
                s += 10.0;
            }
            assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == level));
            for (s, h) in profile_from(&a, curve, joint) {
                if s <= 2.0 {
                    assert!((h - level as f64).abs() < 1e-9, "{hsr} {level}: flat past the platform, {s} m: {h}");
                }
                if s >= on_curve + 0.5 {
                    assert!(h.abs() < 1e-9, "{hsr} {level}: back at ground by {s} m: {h}");
                }
            }
            all_valid(&a);
            assert!(a.w.svc.lines[line as usize].running);
        }
    }

    // a terminus moves and a short stub beyond moves whole
    let mut a = api();
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let node_at = |a: &TrackApi, x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 0.5).unwrap();
    let t = node_at(&a, 0.0);
    let st_t = tool_station(&mut a, t, 200, "T");
    let e = live(&a)[0];
    assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3850.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
    let s = node_at(&a, 3850.0);
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[st_t, s], 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    // T-4518: S on the track, the part from T to it picked; past S, 48 m to the loose end
    let (mid, k) = between(&a, 2000.0);
    let end = node_at(&a, 4000.0);
    let q = a.rebuild_parts_quote(&[mid], &[k], &[], -1.0, 0, 0);
    assert_eq!((q[2], q[3]), (2.0, 0.0), "{q:?} {}", a.issue_kinds());
    assert_eq!(beyond_of(&q).len(), 1, "only the stub; nothing beyond the terminus");
    assert_eq!(a.rebuild_parts(&[mid], &[k], &[], -1.0, 0, 0), 0, "{}", a.issue_kinds());
    assert_eq!((a.w.net.node_level[t as usize], a.w.net.node_level[s as usize], a.w.net.node_level[end as usize]), (Lv::of(-1), Lv::of(-1), Lv::of(-1)));
    flat_at(&a, piece_at(&a, 3980.0, 0.0), -1);
    all_valid(&a);
    assert!(a.w.svc.lines[line as usize].running);
}

/// Water where x (from the frame's origin at the api's place) lies in any of the bands.
fn water(a: &mut TrackApi, bands: &[(f64, f64)]) {
    let bx = a.from_lonlat(-73.985, 40.758)[0];
    let bands = bands.to_vec();
    a.w.net.set_water_mask(Box::new(move |x: f64, _y: f64| bands.iter().any(|b| x > bx + b.0 && x < bx + b.1)));
    a.w.reload();
}

/// An 8 km run drawn at ground over three stretches of water (so bridges at +1), stations 1 km from
/// each end, a line, constructed.
fn wet_run(cross: bool) -> (TrackApi, Vec<u32>, u32) {
    let mut a = api();
    a.set_cash(1e6);
    water(&mut a, &[(1400.0, 1600.0), (3700.0, 4300.0), (5400.0, 5600.0), (6400.0, 6550.0)]);
    let o = a.from_lonlat(-73.985, 40.758);
    let (bx, by) = (o[0], o[1]);
    if cross {
        // constructed tunnel crossing the run's 2-3 km piece
        let ends = [0.0, 0.0, bx + 2500.0, by - 1500.0, -1.0, 0.0, 0.0, bx + 2500.0, by + 1500.0, -1.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issue_kinds());
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    }
    // drawn a km at a time, as a player does, so the run has joints, one of them on a bridge
    let mut from = [0.0, 0.0, bx, by, 0.0];
    for k in 1..=8 {
        let x = bx + 1000.0 * k as f64;
        let ends: Vec<f64> = from.iter().copied().chain([0.0, 0.0, x, by, 0.0]).collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "piece {k}: {}", a.issue_kinds());
        let n = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - x).abs() < 1.0 && (a.w.net.node_y[n as usize] - by).abs() < 1.0).unwrap();
        from = [1.0, n as f64, 0.0, 0.0, 0.0];
    }
    let mut st = vec![];
    for (i, x) in [500.0, 7500.0].into_iter().enumerate() {
        let x = bx + x;
        let edge = (0..a.w.net.edge_count() as u32)
            .find(|&e| {
                let n = &a.w.net;
                n.edge_ok(e) && n.node_x[n.edge_a[e as usize] as usize] < x && n.node_x[n.edge_b[e as usize] as usize] > x
            })
            .unwrap();
        assert_eq!(a.add_station(3, edge, x, by, 200, format!("S{i}")), 0, "{}", a.issue_kinds());
        st.push((0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && (a.w.net.node_x[n as usize] - x).abs() < 1.0).unwrap());
    }
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let all: Vec<i8> = live(&a).iter().flat_map(|&e| levels(&a, e)).collect();
    assert!(all.contains(&0) && all.contains(&1), "drawn at 0 with bridges at +1: {all:?}");
    (a, st, line)
}

/// The run's pieces (the crossing tunnel left out).
fn run_edges(a: &TrackApi) -> Vec<u32> {
    live(a).into_iter().filter(|&e| a.w.net.node_y[a.w.net.edge_a[e as usize] as usize] == a.w.net.node_y[a.w.net.edge_b[e as usize] as usize]).collect()
}

/// After a rebuild to -1 that refused `refused`: every other piece is at -1, and flat at -1 where
/// neither of its nodes belongs to a refused piece or is in `kept` (nodes left out of the pick);
/// nothing anywhere breaks the track rules.
fn all_down_but(a: &TrackApi, edges: &[u32], refused: &[u32], kept: &[u32], before: &[Vec<i8>]) {
    let near_refused = |n: u32| kept.contains(&n) || refused.iter().any(|&r| a.w.net.edge_a[r as usize] == n || a.w.net.edge_b[r as usize] == n);
    for (i, &e) in edges.iter().enumerate() {
        if refused.contains(&e) {
            assert_eq!(levels(a, e), before[i], "{e} left as it was");
            continue;
        }
        assert!(levels(a, e).iter().all(|&l| l == -1), "{e}: {:?}", levels(a, e));
        let (na, nb) = (a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]);
        if !near_refused(na) && !near_refused(nb) {
            assert_eq!((a.w.net.node_level[na as usize], a.w.net.node_level[nb as usize]), (Lv::of(-1), Lv::of(-1)), "{e}: no ramp inside the pick");
            flat_at(a, e, -1);
        }
    }
    let nodes: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).collect();
    assert_eq!(a.w.net.validate(&live(a), &nodes, &[]), vec![], "nothing at ground over water");
}

/// Every height along `e` is level `l`'s.
fn flat_at(a: &TrackApi, e: u32, l: i8) {
    let (vert, len) = (a.w.net.edge_vert(e), a.w.net.edge_len[e as usize]);
    let mut s = 0.0;
    while s <= len {
        let h = crate::track::geom::height_at(vert, s);
        assert!((h - l as f64 * LEVEL_H).abs() < 1e-6, "{e} at {s}: {h}");
        s += 10.0;
    }
}

/// T-3087: a run at ground and on bridges (pieces at 0 and +1) rebuilt to -1 with its stations: every
/// piece and node goes to -1 (a tunnel under the water), nothing refused.
#[test]
fn a_run_at_ground_and_on_bridges_goes_down_whole() {
    let (mut a, st, line) = wet_run(false);
    let edges = run_edges(&a);
    let q = a.rebuild_quote(&edges, &st, -1.0, 0, 0);
    assert_eq!(q[3], 0.0, "nothing refused: {q:?} {}", a.issue_kinds());
    assert_eq!(a.rebuild_pieces(&edges, &st, -1.0, 0, 0), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    let before: Vec<Vec<i8>> = edges.iter().map(|&e| levels(&a, e)).collect();
    all_down_but(&a, &edges, &[], &[], &before);
    for &e in &edges {
        for n in [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]] {
            assert_eq!(a.w.net.node_level[n as usize], -1, "node {n}");
        }
    }
    assert!(a.w.svc.lines[line as usize].running);
}

/// T-3087, Anita's case: one piece of the run that cannot go down (here it would cross a tunnel flat;
/// for her, a ramp with no room) is refused alone. Every other piece and the nodes between them go to
/// -1 whole, ramping only to the refused piece, and nothing is left at ground over water.
#[test]
fn one_refused_piece_does_not_leave_the_rest_ramping_at_every_node() {
    let (mut a, st, line) = wet_run(true);
    let edges = run_edges(&a);
    let _ = crate::track::scans::take_steps();
    let q = a.rebuild_quote(&edges, &st, -1.0, 0, 0);
    let dry_calls = crate::track::scans::take_steps().into_iter().find(|s| s.name == "tw.dry").map_or(0, |s| s.calls);
    let refused: Vec<u32> = q[5..5 + q[3] as usize].iter().map(|&e| e as u32).collect();
    let x = |n: u32| a.w.net.node_x[n as usize] - a.from_lonlat(-73.985, 40.758)[0];
    let crossing = |e: u32| x(a.w.net.edge_a[e as usize]) < 2500.0 && x(a.w.net.edge_b[e as usize]) > 2500.0;
    assert!(refused.len() == 1 && crossing(refused[0]), "only the piece over the tunnel: {refused:?} {}", a.issue_kinds());
    let has_corners = a.w.net.edge_data(refused[0]).is_some_and(|d| !d.pis.is_empty());
    assert_eq!(dry_calls, 2 + u64::from(has_corners) + 1, "rounds + solo pass 1 (corners={has_corners}) + price, no pass-2 retry");
    let before: Vec<Vec<i8>> = edges.iter().map(|&e| levels(&a, e)).collect();
    assert_eq!(a.rebuild_pieces(&edges, &st, -1.0, 0, 0), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped() as usize, refused.len());
    all_down_but(&a, &edges, &refused, &[], &before);
    assert!(a.w.svc.lines[line as usize].running);
}

/// The same run with one station left out of the pick: it goes down with its track all the same (T-3241).
#[test]
fn a_station_left_out_goes_down_with_its_track() {
    for left_out in [0, 1] {
        let (mut a, st, line) = wet_run(false);
        let edges = run_edges(&a);
        let picked = [st[1 - left_out]];
        let q = a.rebuild_quote(&edges, &picked, -1.0, 0, 0);
        assert_eq!((q[2], q[3]), (2.0, 0.0), "both stations charged, nothing refused: {q:?} {}", a.issue_kinds());
        let before: Vec<Vec<i8>> = edges.iter().map(|&e| levels(&a, e)).collect();
        assert_eq!(a.rebuild_pieces(&edges, &picked, -1.0, 0, 0), 0, "{}", a.issue_kinds());
        assert_eq!(a.last_skipped(), 0);
        all_down_but(&a, &edges, &[], &[], &before);
        assert_eq!(a.w.net.node_level[st[left_out] as usize], -1);
        assert!(a.w.svc.lines[line as usize].running);
    }
}

/// A short purse: nothing changes.
#[test]
fn a_short_purse_refuses_the_rebuild() {
    let (mut a, st, _) = run();
    let edges = live(&a);
    a.set_cash(0.001);
    assert_eq!(a.rebuild_pieces(&edges, &st, 1.0, 0, 0), 1);
    assert!(a.money_short.is_some());
    assert!(edges.iter().all(|&e| levels(&a, e).iter().all(|&l| l == 0)));
}

/// Blueprint pieces in the pick are not rebuilt (Construct builds them).
#[test]
fn blueprint_pieces_are_not_rebuilt() {
    let mut a = api();
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let edges = live(&a);
    assert_eq!(a.rebuild_pieces(&edges, &[], 1.0, 0, 0), 1);
    assert_eq!(a.rebuild_quote(&edges, &[], 1.0, 0, 0)[..5], [0.0, 0.0, 0.0, 0.0, 0.0]);
}

/// T-3889: `run` drawn in three strokes, so plain joints at 2 and 6 km: pieces 0-1, 1-2 (S0 at 1 km),
/// 2-6, 6-7, 7-8 (S1 at 7 km).
fn run_with_joints() -> (TrackApi, [u32; 2], u32) {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    for x in [6000.0, 8000.0] {
        let end = a.route_end();
        assert_eq!(a.add_route(&[1.0, end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, x, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    }
    let st: [u32; 2] = stations_at(&mut a, &[1000.0, 7000.0]).try_into().unwrap();
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, st, line)
}

/// Rail and tram rebuilds (T-3088, T-3889, T-3108):
/// - the run and its stations rebuilt as tram track: the stations become tram stops cut to the longest tram platform,
///   keeping their names; the line becomes a tram line, takes the tram dwell and turnaround it had rail's of, needs
///   trams and runs. Then back to rail;
/// - part of a run becomes tram track, joining the rail beside it at a plain joint: the station all on tram track is a
///   tram stop, cut to 80 m, and the line, with a tram stop now, a tram line running onto the rail. The middle piece
///   alone would put the train line (no tram stop) on tram track, and so would the part up to a station (T-4518: the
///   station keeps its rail): both refused, saying so;
/// - tram track with a curve too tight for trains, rebuilt as rail: the curve is refused and stays tram track; the
///   straight beside it becomes rail, joined to it;
/// - blueprint track changes between regular, high speed and tram by the rebuild rules, free and undoable: whole
///   stretches, stations cut to a tram stop and back, the line following.
#[test]
fn rebuilds_between_rail_and_tram() {
    let (mut a, st, line) = run();
    let edges = live(&a);
    assert!(!a.line_tram(line) && cars_needed(&a.w)[0] > 0);
    let q = a.rebuild_quote(&edges, &st, 99.0, 3, 0);
    assert!(q[0] > 0.0 && q[1] as usize == edges.len() && q[2] == 2.0 && q[3] == 0.0, "{q:?} {}", a.issue_kinds());
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&edges, &st, 99.0, 3, 0), 0, "{}", a.issue_kinds());
    assert!(cash - a.cash() > q[0] + 1.0, "the quote, and the trams the line needs: {} {}", cash - a.cash(), q[0]);
    assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == TrackKind::Tram && a.w.net.edge_built[e as usize]));
    assert_eq!(live(&a), edges);
    for (i, &n) in st.iter().enumerate() {
        let s = a.w.net.station_data(n).unwrap();
        assert_eq!((s.platform, s.name.as_str(), s.built), (80, ["S0", "S1"][i], true));
    }
    assert!(a.line_tram(line));
    assert_eq!(a.line_stops(line), st);
    let l = line as usize;
    assert_eq!((a.w.net.line_dwell[l], a.w.net.line_turn[l]), (DEFAULT_DWELL_S, 120.0));
    assert!(a.w.svc.lines[l].running && !a.w.net.line_broken[l]);
    assert!(cars_needed(&a.w)[4] > 0 && cars_needed(&a.w)[0] == 0 && a.fleets()[4] >= cars_needed(&a.w)[4]);
    // and back to rail: a tram stop's 80 m is long enough for a train
    assert_eq!(a.rebuild_pieces(&edges, &st, 99.0, 1, 0), 0, "{}", a.issue_kinds());
    assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == TrackKind::Regular));
    assert!(!a.line_tram(line) && a.w.svc.lines[l].running);
    assert_eq!((a.w.net.line_dwell[l], a.w.net.line_turn[l]), (30.0, 180.0));
    assert!(st.iter().all(|&n| a.w.net.platform_len(n) == 80));

    // part of a run
    let (mut a, st, line) = run_with_joints();
    let edges = live(&a);
    let middle = piece_at(&a, 4000.0, 0.0);
    let q = a.rebuild_quote(&[middle], &[], 99.0, 3, 0);
    assert_eq!((q[1], q[3]), (0.0, 1.0), "{q:?}");
    assert!(a.issue_kinds().contains("TramTrack"), "{}", a.issue_kinds());
    assert_eq!(a.rebuild_pieces(&[middle], &[], 99.0, 3, 0), 1);
    let at_station = piece_at(&a, 6500.0, 0.0);
    let q = a.rebuild_parts_quote(&[at_station], &[a.part_at(at_station, 6500.0, 0.0)], &[], 99.0, 3, 0);
    assert_eq!((q[1], q[3]), (0.0, 1.0), "{q:?}");
    assert!(a.issue_kinds().contains("TramTrack"), "{}", a.issue_kinds());
    assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == TrackKind::Regular));

    let part = vec![a.w.net.anchor_of(st[0]).unwrap().0];
    let q = a.rebuild_quote(&part, &st[..1], 99.0, 3, 0);
    assert_eq!((q[1], q[3]), (1.0, 0.0), "{q:?} {}", a.issue_kinds());
    assert_eq!(a.rebuild_pieces(&part, &st[..1], 99.0, 3, 0), 0, "{}", a.issue_kinds());
    assert!(edges.iter().all(|&e| (a.w.net.edge_kind[e as usize] == TrackKind::Tram) == part.contains(&e)));
    assert!(a.w.net.tram_stop(st[0]) && !a.w.net.tram_stop(st[1]));
    assert_eq!((a.w.net.platform_len(st[0]), a.w.net.platform_len(st[1])), (80, 200));
    assert!(a.line_tram(line));
    let l = line as usize;
    assert_eq!((a.w.net.line_dwell[l], a.w.net.line_turn[l]), (DEFAULT_DWELL_S, 120.0));
    assert!(a.w.svc.lines[l].running && !a.w.net.line_broken[l]);
    assert!(cars_needed(&a.w)[4] > 0 && cars_needed(&a.w)[0] == 0);

    // a tram curve too tight for trains stays tram
    let mut a = api();
    a.set_cash(1e6);
    a.set_route_kind(3);
    assert_eq!(a.add_route(&[0.0, 0.0, -1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let end = a.route_end();
    assert_eq!(a.add_route(&[1.0, end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 300.0, 300.0, 0.0], &[300.0, 0.0, 20.0, 0.0], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let edges = live(&a);
    assert_eq!(edges.len(), 2);
    let curve = *edges.iter().find(|&&e| !a.w.net.edge_data(e).unwrap().pis.is_empty()).unwrap();
    let q = a.rebuild_quote(&edges, &[], 99.0, 1, 0);
    assert_eq!((q[1], q[3], q[4], q[5]), (1.0, 1.0, 1.0, curve as f64), "{q:?} {}", a.issue_kinds());
    assert!(a.issue_kinds().contains("RadiusTooSmall"), "{}", a.issue_kinds());
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 1, 0), 0, "{}", a.issue_kinds());
    assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == if e == curve { TrackKind::Tram } else { TrackKind::Regular }));

    // blueprint switches between regular, high speed and tram
    let mut a = api();
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let st = stations_at(&mut a, &[1000.0, 7000.0]);
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issues());
    let edges = live(&a);
    let kinds = |a: &TrackApi, k: TrackKind| edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == k);
    let cash = a.cash();

    // T-4518: the part up to a station goes tram alone, the station keeping its rail (and its platform), in one
    // undoable edit
    let e0 = piece_at(&a, 500.0, 0.0);
    let k0 = a.part_at(e0, 500.0, 0.0);
    assert_eq!(a.set_parts_kind(&[e0], &[k0], 3), 0, "{}", a.issue_kinds());
    let west = live(&a).into_iter().find(|&e| a.w.net.edge_kind[e as usize] == TrackKind::Tram).unwrap();
    let run = crate::track::loops::loop_run_out(TrackKind::Regular);
    assert!((a.w.net.edge_len[west as usize] - (900.0 - run)).abs() < 2.5, "to {run} m short of the platform: {}", a.w.net.edge_len[west as usize]);
    assert_eq!(live(&a).len(), edges.len() + 1);
    assert!(!a.w.net.tram_stop(st[0]) && a.w.net.platform_len(st[0]) == 200 && !a.line_tram(line));
    assert_eq!(a.undo(), 0);
    assert_eq!(live(&a), edges);
    assert!(kinds(&a, TrackKind::Regular));

    // rail to tram: stations cut to 80 m, the line a tram line with the tram dwell, nothing paid
    assert_eq!(a.set_edges_kind(&edges, 3), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    assert!(kinds(&a, TrackKind::Tram));
    assert!(st.iter().all(|&n| a.w.net.platform_len(n) == 80 && !a.w.net.station_built(n)));
    assert!(a.line_tram(line));
    assert_eq!((a.w.net.line_dwell[line as usize], a.w.net.line_turn[line as usize]), (DEFAULT_DWELL_S, 120.0));
    assert_eq!(a.cash(), cash);
    // already tram: nothing to do
    assert_eq!(a.set_edges_kind(&edges, 3), 1);

    // tram to high speed and back to tram
    assert_eq!(a.set_edges_kind(&edges, 2), 0, "{}", a.issue_kinds());
    assert!(kinds(&a, TrackKind::HighSpeed) && !a.line_tram(line));
    assert_eq!(a.set_edges_kind(&edges, 3), 0, "{}", a.issue_kinds());
    assert!(kinds(&a, TrackKind::Tram) && a.line_tram(line));

    // the whole run goes to regular in one go, and one undo reverts it
    assert_eq!(a.set_edges_kind(&edges, 1), 0, "{}", a.issue_kinds());
    assert!(kinds(&a, TrackKind::Regular) && !a.line_tram(line));
    a.undo();
    assert!(kinds(&a, TrackKind::Tram) && a.line_tram(line));
}

/// T-4518 (her 11-27: a click still picks between two stations): on blueprint double track with three stations on one
/// piece, the part between the first two made single in one edit, cut `loops::run_out` short of both platforms so both
/// stations keep their double track; the two parts either side of the middle station raised together, all three
/// stations with them and the track beyond ramping from cuts 2 m past the outer platforms. One undo each puts the piece
/// back whole.
#[test]
fn t4518_parts_between_stations_go_single_and_up_in_one_undo() {
    let mut a = api();
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e0 = piece_at(&a, 4000.0, 0.0);
    assert_eq!(a.set_tracks_way(&[e0, e0], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    let mut st = vec![];
    for x in [1000.0, 4000.0, 7000.0] {
        let e = piece_at(&a, x, 0.0);
        assert_eq!(a.add_station(3, e, x, 0.0, 200, "S".into()), 0, "{}", a.issues());
        st.push((0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && a.w.net.node_x[n as usize] == x).unwrap());
    }
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Test".into()), 0, "{}", a.issues());
    let whole = live(&a);
    let e = piece_at(&a, 2500.0, 0.0);
    let (_, k) = between(&a, 2500.0);
    assert!(k <= 1, "part index {k}");
    let marks = a.part_marks(e);
    assert!(marks.len() >= 2, "{marks:?}");
    assert_eq!(a.set_parts_tracks(&[e], &[k], 1), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    let single = piece_at(&a, 2500.0, 0.0);
    assert_eq!(a.w.net.edge_tracks[single as usize], 1);
    // T-4608: the pick after the edit is the part's own piece, and the cuts name every stretch with its chainage
    assert_eq!(a.last_cut_pick(), vec![single]);
    let cuts = a.last_cuts();
    assert_eq!(cuts.len(), 6 * 3, "{cuts:?}");
    let own = cuts.chunks(6).find(|c| c[0] as u32 == single).unwrap();
    assert_eq!(own[1] as u32, e);
    assert!((own[3] - own[2] - a.w.net.edge_len[single as usize]).abs() < 0.5, "{own:?}");
    assert_eq!(ends_of(&a, single), [own[4] as u32, own[5] as u32]);
    assert_eq!(a.part_marks(single), vec![a.w.net.edge_len[single as usize]]);
    let run = crate::track::loops::loop_run_out(TrackKind::Regular);
    assert!((a.w.net.edge_len[single as usize] - (3000.0 - 2.0 * (100.0 + run))).abs() < 2.5, "{}", a.w.net.edge_len[single as usize]);
    assert_eq!(live(&a).len(), whole.len() + 2);
    assert!(st.iter().all(|&n| a.w.net.node_tracks(n) == 2), "every station keeps its double track");
    assert!(!a.w.net.line_broken[line as usize]);
    assert_eq!(a.undo(), 0);
    assert_eq!(live(&a), whole);
    assert_eq!(a.w.net.edge_tracks[e as usize], 2);

    let parts = [a.part_at(e, 2500.0, 0.0), a.part_at(e, 5500.0, 0.0)];
    assert_eq!(a.set_parts_level(&[e, e], &parts, 1.0), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    let up = piece_at(&a, 4000.0, 0.0);
    assert!((a.w.net.edge_len[up as usize] - (6000.0 + 2.0 * 102.0)).abs() < 2.5, "{}", a.w.net.edge_len[up as usize]);
    assert_eq!(a.last_cut_pick(), vec![up]);
    flat_at(&a, up, 1);
    assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == 1), "all three stations up with it");
    for x in [100.0, 7900.0] {
        let o = piece_at(&a, x, 0.0);
        let far = ends_of(&a, o).into_iter().find(|n| !ends_of(&a, up).contains(n)).unwrap();
        assert_eq!(a.w.net.node_level[far as usize], 0, "the ends stay at ground and the track ramps to them");
    }
    all_valid(&a);
    assert_eq!(a.undo(), 0);
    assert_eq!(live(&a), whole);
    assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == 0));
}

/// T-5009: a piece of 3+ tracks reduced to Double or Single in one edit keeps its stations (anchor and node-by-slot)
/// and lines as Remove track keeps them, costs nothing on constructed track, and one undo restores every byte.
#[test]
fn t5009_wider_track_to_double_and_single() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::invariants;
    use crate::track::net::{Join, PlatformAt, PlatformsAt, StationData, Tracks};
    use crate::track::tracks::TrackRec;
    let _ = invariants::take_noted();

    // 1. Blueprint 4-track piece with two anchor stations and a rail line -> Double, undo, then Single, undo
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, -500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[0.0, 0.0, 6000.0, 0.0, 0.0, 0.0, 0.0, 6500.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    let n0 = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.node_x[n as usize].abs() < 1.0).unwrap();
    let n1 = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 6000.0).abs() < 1.0).unwrap();
    let ends = [1.0, n0 as f64, 0.0, 0.0, 0.0, 1.0, n1 as f64, 6000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
    let e = piece_at(&a, 3000.0, 0.0);
    for n in [n0, n1] {
        let mut conns = a.w.net.conns_at(n).to_vec();
        let sid = a.w.net.node_ends(n).into_iter().find(|x| x.edge != e).unwrap().at.id;
        for x in a.w.net.node_ends(n) {
            if x.edge == e {
                conns.push((sid.min(x.at.id), sid.max(x.at.id)));
            }
        }
        conns.sort_unstable();
        conns.dedup();
        assert_eq!(a.run(Op::Conns { node: n, conns }), 0, "{}", a.issues());
    }
    assert_eq!(a.w.net.edge_tracks[e as usize], 4);
    let mut st = vec![];
    for x in [1000.0, 5000.0] {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, "S".into(), 0, 4, x, 0.0), 0, "{}", a.issues());
        st.push((0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0 && a.w.net.node_x[n as usize] == x).unwrap());
    }
    let l = a.new_line_id();
    // D1/R30 (T-6017): without B5's hold, `lay_input` keeps ~160 s faster crossovers beside st[0]/st[1], splitting `e`;
    // section 1 tests narrowing one 4-track piece carrying two stations and a line, so keep auto crossovers off here.
    crate::track::wasm::test_util::auto_off(&mut a);
    assert_eq!(a.set_line_with_trains(l, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok());
    let e = piece_at(&a, 3000.0, 0.0);
    let before = a.save();

    assert_eq!(a.set_parts_tracks(&[e], &[], 2), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    assert_eq!(a.w.net.edge_tracks[e as usize], 2);
    assert_eq!(a.w.net.slot_ways(e), vec![2, 1], "standard running-side double");
    assert!(st.iter().all(|&n| a.w.net.node_platforms(n).count() == 2));
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok());
    all_valid(&a);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), before, "one undo restores blueprint 4-track");

    // 4-track part between two stations -> Double (stations keep 4 tracks + spread, middle becomes 2 tracks)
    let (_, k) = between(&a, 3000.0);
    assert_eq!(a.set_parts_tracks(&[e], &[k], 2), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    let mid2 = piece_at(&a, 3000.0, 0.0);
    assert_eq!(a.w.net.edge_tracks[mid2 as usize], 2);
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok());
    all_valid(&a);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), before);

    // 4-track -> Single (stations keep their passing track, stretch between them goes single)
    assert_eq!(a.set_parts_tracks(&[e], &[], 1), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    let mid = piece_at(&a, 3000.0, 0.0);
    assert_eq!(a.w.net.edge_tracks[mid as usize], 1);
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok());
    all_valid(&a);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), before);

    // 2. Constructed 4-track pieces with a node station by slot (4 platforms) and a line -> Double via rebuild (free)
    let mut b = api();
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0], &[], 4, false), 0, "{}", b.issues());
    let m = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.node_ok(n) && (b.w.net.node_x[n as usize] - 2000.0).abs() < 1.0).unwrap();
    assert_eq!(b.add_route(&[1.0, m as f64, 2000.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 4, false), 0, "{}", b.issues());
    let (e1, e2) = (piece_at(&b, 1000.0, 0.0), piece_at(&b, 3000.0, 0.0));
    for e in [e1, e2] {
        let mut d = b.w.net.edge_data(e).unwrap();
        d.tracks = Tracks::from_recs((0..4).map(|s| TrackRec { key: s as u8, way: [WAY_BA, WAY_BA, WAY_AB, WAY_AB][s], partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, off: None }).collect());
        // T-6583: The rebuild fixture replaces the four track records.
        assert_eq!(b.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", b.issues());
    }
    let at = PlatformsAt([0, 3, 1, 2].into_iter().map(|key| PlatformAt::On { piece: e1, key, along: crate::track::net::Where::End(1), face: 0 }).collect());
    let sd = StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
    assert_eq!(b.run(Op::Station { node: m, data: Some(sd) }), 0, "{}", b.issues());
    assert_eq!(b.add_station_as(3, e1, 500.0, 0.0, 200, "W".into(), 0, 4, 500.0, 0.0), 0, "{}", b.issues());
    assert_eq!(b.add_station_as(3, e2, 3500.0, 0.0, 200, "E".into(), 0, 4, 3500.0, 0.0), 0, "{}", b.issues());
    let w = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.platform_len(n) > 0 && (b.w.net.node_x[n as usize] - 500.0).abs() < 1.0).unwrap();
    let east = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.platform_len(n) > 0 && (b.w.net.node_x[n as usize] - 3500.0).abs() < 1.0).unwrap();
    let l2 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l2, &[w, m, east], 2, 1, 0, 30.0, 180.0, 0, 0, "L2".into()), 0, "{}", b.issues());
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let fours: Vec<u32> = live(&b).into_iter().filter(|&e| b.w.net.edge_tracks[e as usize] == 4).collect();
    assert!(fours.len() >= 2, "at least the two 4-track stretches: {fours:?}");
    let q = b.rebuild_parts_quote(&fours, &[], &[], 99.0, 0, 2);
    assert_eq!(q[0], 0.0, "reducing to double is free: {q:?}");
    assert_eq!(q[1] as usize, fours.len(), "all 4-track pieces change: {q:?}");
    assert_eq!(b.rebuild_parts(&fours, &[], &[], 99.0, 0, 2), 0, "{}", b.issue_kinds());
    assert!(fours.iter().all(|&e| b.w.net.edge_tracks[e as usize] == 2));
    assert_eq!(b.w.net.node_platforms(m).count(), 2);
    assert!(!b.w.net.line_broken[l2 as usize] && b.w.net.check_line(l2).is_ok());
    all_valid(&b);

    // 3. 3-track piece ([BOTH, BA, AB]) -> Double keeps standard [BA, AB]
    let mut c = api();
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0], &[], 3, false), 0, "{}", c.issues());
    let e3 = piece_at(&c, 1000.0, 0.0);
    assert_eq!(c.w.net.edge_tracks[e3 as usize], 3);
    assert_eq!(c.set_parts_tracks(&[e3], &[], 2), 0, "{}", c.issue_kinds());
    assert_eq!(c.w.net.edge_tracks[e3 as usize], 2);
    assert!(!c.w.net.drawn_by_track(e3), "3-track keeps standard running-side double");
    let i0: Vec<_> = invariants::take_noted().0.into_iter().filter(|b| b.inv == "I0").collect();
    assert!(i0.is_empty(), "T-5540: zero I0 dead derived id reads: {i0:?}");
}

/// T-5220: blueprint and rebuild track-count edits generalize across 1..=16 tracks (2 -> 4, 6 -> 4, 1 -> 4),
/// keeping lines, stations and explicit junction connections.
#[test]
fn t5220_track_count_edits_beyond_two() {
    // 1. Blueprint 2 -> 4 -> 6 -> 4 -> 1 and 1 -> 4 with undo
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e = piece_at(&a, 1000.0, 0.0);
    assert_eq!(a.set_parts_tracks(&[e], &[], 4), 0, "2 -> 4: {}", a.issue_kinds());
    assert_eq!(a.w.net.edge_tracks[e as usize], 4);
    assert_eq!(a.set_parts_tracks(&[e], &[], 6), 0, "4 -> 6: {}", a.issue_kinds());
    assert_eq!(a.w.net.edge_tracks[e as usize], 6);
    assert_eq!(a.set_parts_tracks(&[e], &[], 4), 0, "6 -> 4: {}", a.issue_kinds());
    assert_eq!(a.w.net.edge_tracks[e as usize], 4);
    assert_eq!(a.set_parts_tracks(&[e], &[], 1), 0, "4 -> 1: {}", a.issue_kinds());
    assert_eq!(a.w.net.edge_tracks[e as usize], 1);
    assert_eq!(a.set_parts_tracks(&[e], &[], 4), 0, "1 -> 4: {}", a.issue_kinds());
    assert_eq!(a.w.net.edge_tracks[e as usize], 4);
    assert_eq!(a.set_parts_tracks(&[e], &[], 17), 1, "above MAX_TRACKS refused");
    assert_eq!(a.set_parts_tracks(&[e], &[], 0), 1, "zero tracks refused");
    all_valid(&a);

    // 2. Constructed 2-track with a line rebuilt to 4 tracks (priced), then 6 -> 4 (free)
    let mut b = api();
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", b.issues());
    let e = piece_at(&b, 1000.0, 0.0);
    assert_eq!(b.add_station_as(3, e, 500.0, 0.0, 200, "W".into(), 0, 2, 500.0, 0.0), 0, "{}", b.issues());
    assert_eq!(b.add_station_as(3, e, 1500.0, 0.0, 200, "E".into(), 0, 2, 1500.0, 0.0), 0, "{}", b.issues());
    let w = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.platform_len(n) > 0 && (b.w.net.node_x[n as usize] - 500.0).abs() < 1.0).unwrap();
    let east = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.platform_len(n) > 0 && (b.w.net.node_x[n as usize] - 1500.0).abs() < 1.0).unwrap();
    let l = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l, &[w, east], 2, 1, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", b.issues());
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let e = piece_at(&b, 1000.0, 0.0);
    let q4 = b.rebuild_parts_quote(&[e], &[], &[], 99.0, 0, 4);
    assert!(q4[0] > 0.0, "widening 2 -> 4 is priced: {q4:?}");
    assert_eq!(q4[1] as usize, 1);
    assert_eq!(b.rebuild_parts(&[e], &[], &[], 99.0, 0, 4), 0, "{}", b.issue_kinds());
    assert_eq!(b.w.net.edge_tracks[e as usize], 4);
    // T-5229: the double keeps its ways and place in the middle, one new track each side: the plain W W E E bundle
    let recs = b.w.net.edge_recs[e as usize].recs();
    assert!(recs.iter().all(|r| r.off.is_none() && r.way == 0), "{recs:?}");
    assert_eq!([recs[1].key, recs[2].key], [0, 1], "{recs:?}");
    assert!(!b.w.net.line_broken[l as usize] && b.w.net.check_line(l).is_ok(), "line {l} broken={} check={:?}", b.w.net.line_broken[l as usize], b.w.net.check_line(l));
    let q6 = b.rebuild_parts_quote(&[e], &[], &[], 99.0, 0, 6);
    assert!(q6[0] > 0.0);
    assert_eq!(b.rebuild_parts(&[e], &[], &[], 99.0, 0, 6), 0, "{}", b.issue_kinds());
    assert_eq!(b.w.net.edge_tracks[e as usize], 6);
    let q_back = b.rebuild_parts_quote(&[e], &[], &[], 99.0, 0, 4);
    assert_eq!(q_back[0], 0.0, "reducing 6 -> 4 is free: {q_back:?}");
    assert_eq!(b.rebuild_parts(&[e], &[], &[], 99.0, 0, 4), 0, "{}", b.issue_kinds());
    assert_eq!(b.w.net.edge_tracks[e as usize], 4);
    assert!(!b.w.net.line_broken[l as usize] && b.w.net.check_line(l).is_ok());
    all_valid(&b);

    // 3. Singling a piece beside a kept 4-track piece at a plain joint writes explicit Op::Conns pairs
    let mut c = api();
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1500.0, 0.0, 0.0], &[], 4, false), 0, "{}", c.issues());
    let j = (0..c.w.net.node_count() as u32).find(|&n| c.w.net.node_ok(n) && (c.w.net.node_x[n as usize] - 1500.0).abs() < 1.0).unwrap();
    assert_eq!(c.add_route(&[1.0, j as f64, 1500.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 4, false), 0, "{}", c.issues());
    let (e1, e2) = (piece_at(&c, 750.0, 0.0), piece_at(&c, 2250.0, 0.0));
    assert_eq!(c.add_station_as(3, e1, 750.0, 0.0, 200, "S".into(), 0, 4, 750.0, 0.0), 0, "{}", c.issues());
    // e1 stays 4-track at the station (too short? or pick both e1 & e2 where e1 stays via passing_cuts)
    assert_eq!(c.set_parts_tracks(&[e1, e2], &[], 1), 0, "{}", c.issue_kinds());
    all_valid(&c);
}

/// T-5603 / T-5773, on the `double_line` scene: a built piece B, high speed beside regular track, under Mid's 240 m
/// platform across a joint, rebuilt as regular. B stays a separate piece (nothing joins for a station), and the quote
/// and charge are B's own price (and Mid's, where it stands on B): with Mid on its neighbour (B from 1600 to 1700 m)
/// and on B (from 1400 to 1600 m).
#[test]
fn t5603_a_rebuild_under_a_platform_pays_for_the_piece_rebuilt() {
    use crate::track::wasm::test_util::scenes::{double_line, piece_near};
    for (cuts, on_b) in [([1600.0, 1700.0], false), ([1400.0, 1600.0], true)] {
        let s = double_line();
        let mut a = s.a;
        a.set_cash(1e6);
        for x in cuts {
            assert_eq!(a.add_point(piece_near(&a, x, 0.0), x, 0.0), 0, "{}", a.issues());
        }
        let b = piece_near(&a, (cuts[0] + cuts[1]) / 2.0, 0.0);
        assert_eq!(a.rebuild_pieces(&[b], &[], 99.0, 2, 0), 0, "{}", a.issue_kinds());
        // (unchecked, as an old save can hold it: today a platform is refused across a joint between track types)
        let mut st = a.w.net.station_data(s.mid).expect("Mid");
        st.platform = 240;
        a.w.apply_and_derive(Op::Station { node: s.mid, data: Some(st) }).unwrap_or_else(|i| panic!("{i:?}"));
        assert_eq!(a.w.net.anchor_of(s.mid).map(|x| x.0 == b), Some(on_b), "Mid on B: {on_b}");
        let pieces = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect::<Vec<u32>>();
        let others: f64 = pieces(&a).into_iter().filter(|&e| e != b).map(|e| a.w.net.edge_cost[e as usize]).sum();
        let before = pieces(&a).len();
        let q = a.rebuild_quote(&[b], &[], 99.0, 1, 0);
        assert_eq!((q[1], q[3]), (1.0, 0.0), "B alone changed, nothing refused: {q:?} {}", a.issue_kinds());
        assert_eq!(q[2], on_b as u8 as f64, "Mid charged only where it stands on B: {q:?}");
        let looks = a.rebuild_quote_looks();
        assert_eq!((looks.len(), looks[0], looks[1]), (5, b as f64, TrackKind::Regular as u8 as f64), "B looks regular in the preview: {looks:?}");
        let cash = a.cash();
        assert_eq!(a.rebuild_pieces(&[b], &[], 99.0, 1, 0), 0, "{}", a.issue_kinds());
        assert_eq!(pieces(&a).len(), before, "Mid on B {on_b}: the rebuild keeps B separate under the platform");
        let net = &a.w.net;
        let track = pieces(&a).into_iter().map(|e| net.edge_cost[e as usize]).sum::<f64>() - others;
        let own = track + if on_b { net.station_build_price(s.mid) } else { 0.0 };
        assert!((q[0] - own).abs() < 1e-6, "Mid on B {on_b}: quoted {} for B's own {own}", q[0]);
        // (the trains the line needs on the slower track are bought besides)
        let paid = cash - a.cash() - a.last_train_charge();
        assert!((paid - q[0]).abs() < 1e-9, "Mid on B {on_b}: charged {paid} quoted {}", q[0]);
    }
}

/// T-5603 (round 4): a rebuild that changes a piece's track count prices its station's spread as it stands after the
/// edit: 4 tracks to 2 and up a level under an island station, quote = charge = the track and station built new.
#[test]
fn t5603_a_rebuild_to_fewer_tracks_prices_the_station_spread_after_it() {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6000.0, 0.0, 0.0], &[], 4, false), 0, "{}", a.issues());
    let e = piece_at(&a, 3000.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 3000.0, 0.0, 200, "S".into(), super::stations::TEMPLATE_ISLAND, 4, 3000.0, 0.0), 0, "{}", a.issues());
    let n = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.platform_len(n) > 0).unwrap();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.w.net.stored_spread(n).is_empty(), "the islands spread the tracks");
    let edges = live(&a);
    let q = a.rebuild_quote(&edges, &[n], 1.0, 0, 2);
    assert!(q[0] > 0.0 && q[1] as usize == edges.len() && q[2] == 1.0, "{q:?} {}", a.issue_kinds());
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&edges, &[n], 1.0, 0, 2), 0, "{}", a.issue_kinds());
    assert!(edges.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 2), "{:?}", edges.iter().map(|&e| a.w.net.edge_tracks[e as usize]).collect::<Vec<_>>());
    let spread = a.w.net.spread_price(n);
    assert!(spread > 0.0, "the station still has a spread to price");
    let full: f64 = edges.iter().map(|&e| a.w.net.edge_cost[e as usize]).sum::<f64>() + a.w.net.station_build_price(n);
    assert!((a.last_charge() - q[0]).abs() < 1e-9 && (cash - a.cash() - q[0]).abs() < 1e-9, "quoted {} charged {}", q[0], a.last_charge());
    assert!((q[0] - full).abs() < 1e-9, "quoted {} full {full} (spread {spread})", q[0]);
}
