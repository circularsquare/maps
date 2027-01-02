//! T-3059: rebuilding constructed track in place at another level or track type.

use super::*;
use crate::track::lv::Lv;
use crate::track::wasm::test_util::{api_bare as api, live, node_near, old_node_station, tool_station};

#[test]
fn track_changes_type_with_all_it_joins() {
    let mut a = api();
    a.set_cash(1e6);
    for (kind, y) in [(TrackKind::Regular, 0.0), (TrackKind::Monorail, 500.0)] {
        a.set_route_kind(kind as u8);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 1000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let edges = live(&a);
    assert_eq!(edges.len(), 2);
    for (target, kind) in [(2, TrackKind::HighSpeed), (1, TrackKind::Regular)] {
        let q = a.rebuild_quote(&edges, &[], 99.0, target, &[]);
        assert_eq!((q[1], q[3]), (2.0, 0.0), "{q:?}");
        assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, target, &[]), 0, "{}", a.issues());
        assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == kind));
    }

    let mono = TrackKind::Monorail as i32 + 1;
    for extended in [false, true] {
        let mut a = api();
        a.set_cash(1e6);
        a.set_auto_crossovers(true);
        assert_eq!(a.add_route(&[0., 0., 0., 0., 0., 0., 0., 8000., 0., 0.], &[], 2, false), 0, "{}", a.issues());
        if extended {
            let end = a.route_end();
            assert_eq!(a.add_route(&[1., end as f64, 0., 0., 0., 0., 0., 10000., 0., 0.], &[], 2, false), 0, "{}", a.issues());
        }
        let st = stations_at(&mut a, &[1000., 4000., 7000.]);
        let line = a.new_line_id();
        assert_eq!(a.set_line_with_trains(line, &st, 4, 2, 0, 0, 0, "Metro".into()), 0, "{}", a.issues());
        assert_eq!(a.set_line_type(line, TrainType::Metro as u8), 0, "{}", a.issues());
        let mains = |a: &TrackApi| live(a).into_iter().filter(|&e| !a.w.net.is_crossover_single(e)).collect::<Vec<_>>();
        let check = |a: &TrackApi, kind, train, platform| {
            assert!(live(a).iter().all(|&e| a.w.net.edge_kind[e as usize] == kind));
            assert_eq!(a.w.net.line_type(line), train);
            assert_eq!(a.line_stops(line), st);
            assert!(st.iter().all(|&n| a.w.net.platform_len(n) == platform));
        };
        let cash = a.cash();
        assert_eq!(a.set_edges_kind(&mains(&a), mono, &[]), 0, "{}", a.issues());
        check(&a, TrackKind::Monorail, TrainType::Monorail, 120);
        assert_eq!(a.cash(), cash);
        assert_eq!(a.undo(), 0, "{}", a.issues());
        check(&a, TrackKind::Regular, TrainType::Metro, 200);
        if !extended {
            let hosts = mains(&a);
            assert_eq!(a.construct(&hosts, &st), 0, "{}", a.issues());
            let built = mains(&a);
            assert!(live(&a).iter().any(|&e| a.w.net.is_crossover_single(e) && !a.w.net.edge_built[e as usize]));
            let q = a.rebuild_quote(&built, &st, 99., mono, &[]);
            assert_eq!(&q[..4], &[0., 0., 0., built.len() as f64]);
            assert_eq!(a.issue_kinds(), "JoinsOwnOnly:Monorail");
            assert_eq!(a.rebuild_pieces(&built, &st, 99., mono, &[]), 1);
            check(&a, TrackKind::Regular, TrainType::Metro, 200);
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let edges = mains(&a);
        assert!(edges.len() < live(&a).len());
        let part: Vec<_> = edges.iter().copied().filter(|&e| {
            let n = &a.w.net;
            [n.edge_a[e as usize], n.edge_b[e as usize]].iter().all(|&j| n.node_x[j as usize] <= 8000.)
        }).collect();
        let cash = a.cash();
        if extended {
            assert!(part.len() < edges.len());
            let q = a.rebuild_quote(&part, &st, 99., mono, &[]);
            assert_eq!(&q[..4], &[0., 0., 0., part.len() as f64]);
            assert_eq!(a.issue_kinds(), "JoinsOwnOnly:Monorail");
            assert_eq!(a.rebuild_pieces(&part, &st, 99., mono, &[]), 1);
            assert_eq!(a.last_skipped() as usize, part.len());
            check(&a, TrackKind::Regular, TrainType::Metro, 200);
            assert_eq!(a.cash(), cash);
        }
        let q = a.rebuild_quote(&edges, &st, 99., mono, &[]);
        assert_eq!(&q[1..4], &[live(&a).len() as f64, 3., 0.], "{}", a.issue_kinds());
        assert_eq!(a.rebuild_pieces(&edges, &st, 99., mono, &[]), 0, "{}", a.issues());
        check(&a, TrackKind::Monorail, TrainType::Monorail, 120);
        assert!(a.w.svc.lines[line as usize].running && a.fleets()[8] > 0);
        assert!((cash - a.cash() - q[0]).abs() < 1e-6, "{q:?}, paid {}", cash - a.cash());
        if extended {
            assert_eq!(a.rebuild_pieces(&part, &st, 99., 1, &[]), 1);
            assert_eq!(a.issue_kinds(), "JoinsOwnOnly:Monorail");
        }
    }

    // two tracks of a monorail quad to another such type: both pieces or none
    let mut a = api();
    a.set_cash(1e6);
    a.set_route_kind(TrackKind::Monorail as u8);
    assert_eq!(a.add_route(&[0., 0., 0., 0., 0., 0., 0., 4000., 0., 0.], &[], 4, false), 0, "{}", a.issues());
    let end = a.route_end();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[1., end as f64, 0., 0., 0., 0., 0., 8000., 0., 0.], &[], 4, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (edges, rubber) = (live(&a), TrackKind::RubberTyred as i32 + 1);
    assert_eq!(edges.len(), 2);
    assert_eq!(a.rebuild_pieces(&edges[..1], &[], 99., rubber, &[0b1100]), 1);
    assert_eq!(a.issue_kinds(), "JoinsOwnOnly:RubberTyred");
    assert_eq!(a.rebuild_pieces(&edges, &[], 99., rubber, &[0b1100; 2]), 0, "{}", a.issues());
    let kinds = |kind: TrackKind| live(&a).into_iter().filter(|&e| (a.w.net.edge_kind[e as usize], a.w.net.edge_tracks[e as usize]) == (kind, 2)).count();
    assert_eq!([TrackKind::Monorail, TrackKind::RubberTyred].map(kinds), [2, 2]);

    for (kind, level, why) in [(TrackKind::Cable, 1., "KeepsKind:Cable"), (TrackKind::Busway, 0., "KeepsKind:Busway")] {
        let mut a = api();
        a.set_route_kind(kind as u8);
        assert_eq!(a.add_route(&[0., 0., 0., 0., level, 0., 0., 1000., 0., level], &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.set_edges_kind(&live(&a), mono, &[]), 1);
        assert_eq!(a.last_skipped(), 1);
        assert_eq!(a.issue_kinds(), why);
    }
    {
        let mut a = api();
        assert_eq!(a.add_route(&[0., 0., 0., 0., -1., 0., 0., 1000., 0., -1.], &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.set_edges_kind(&live(&a), mono, &[]), 0, "{}", a.issues());
        assert_eq!(a.last_skipped(), 0);
        assert_eq!(a.w.net.edge_kind[live(&a)[0] as usize], TrackKind::Monorail);
    }
    let mut a = api();
    assert_eq!(a.add_route(&[0., 0., -1000., 0., 0., 0., 0., 0., 0., 0.], &[], 2, false), 0, "{}", a.issues());
    let end = a.route_end();
    assert_eq!(a.add_route(&[1., end as f64, 0., 0., 0., 0., 0., 300., 300., 0.], &[300., 0., 60., 0.], 2, false), 0, "{}", a.issues());
    assert_eq!(a.set_edges_kind(&live(&a), TrackKind::Maglev as i32 + 1, &[]), 1);
    assert_eq!(a.issue_kinds(), "Geom:RadiusTooSmall");
    assert_eq!(a.last_skipped(), 2);
}

/// A built 8 km run with a station 1 km from each end and a line over it, 3 pieces of track.
fn run() -> (TrackApi, [u32; 2], u32) {
    let mut a = api();
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let st: [u32; 2] = stations_at(&mut a, &[1000.0, 7000.0]).try_into().unwrap();
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 0, 0, "Test".into()), 0, "{}", a.issues());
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

/// The level piece `e` starts at and those its ramps reach.
fn levels(a: &TrackApi, e: u32) -> Vec<i8> {
    let l = a.w.net.edge_line(e);
    std::iter::once(l.from).chain(l.ramps.iter().map(|r| r.to)).map(|l| l.whole()).collect()
}

/// Lay piece `e` again with the corners `pis` of a drawing.
fn lay_drawn(a: &mut TrackApi, e: u32, pis: &[Pi]) {
    let mut d = a.w.net.edge_data(e).unwrap();
    d.ramps = a.w.net.drawn_ramps([d.a, d.b], pis, crate::track::geom::Ramps::of(d.ramp, d.kind));
    d.pis = crate::track::geom::corners(pis);
    let op = crate::track::wasm::test_util::lay_piece(&a.w.net, e, d);
    a.w.apply_and_derive(op).unwrap_or_else(|i| panic!("{i:?}"));
}

/// The whole run and both stations as a viaduct: the same ids and names, the line still running, the
/// full new price taken, no undo, and the quote said the same beforehand.
#[test]
fn the_whole_run_rebuilds_as_a_viaduct_for_its_full_price() {
    let (mut a, st, line) = run();
    let edges = live(&a);
    let names: Vec<String> = st.iter().map(|&n| a.w.net.station_data(n).unwrap().name).collect();
    let ground = a.rebuild_ground(&edges, &st, 1.0, 0, &[]);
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
    let q = a.rebuild_quote(&edges, &st, 1.0, 0, &[]);
    assert!(q[0] > 0.0 && q[1] as usize == edges.len() && q[2] == 2.0 && q[3] == 0.0, "{q:?} {}", a.issues());
    assert_eq!(q.len(), 4 + edges.len(), "the changed edges follow the (no) refused ones");
    assert_eq!(a.issue_kinds(), "");
    // T-3060: the preview's looks name every changed edge at the new level, before anything is applied
    let looks = a.rebuild_quote_looks();
    assert_eq!(looks.len(), 5 * edges.len(), "{looks:?}");
    assert!(looks.chunks(5).all(|c| c[3] == 1.0 && c[4] == 1.0 && edges.contains(&(c[0] as u32))), "{looks:?}");
    let (cash, built) = (a.cash(), a.built_cost());
    assert_eq!(a.rebuild_pieces(&edges, &st, 1.0, 0, &[]), 0, "{}", a.issues());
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
    assert_eq!(a.rebuild_pieces(&edges, &st, 1.0, 0, &[]), 1);
    assert_eq!(a.last_skipped(), 0);
}

/// Cheaper track is charged in full too, and a viaduct that was already there costs nothing to leave.
#[test]
fn a_cheaper_rebuild_still_pays_the_full_new_price() {
    let (mut a, st, _) = run();
    let edges = live(&a);
    assert_eq!(a.rebuild_pieces(&edges, &st, 1.0, 0, &[]), 0, "{}", a.issues());
    let cash = a.cash();
    let q = a.rebuild_quote(&edges, &st, 0.0, 0, &[]);
    assert!(q[0] > 0.0, "{q:?}");
    assert_eq!(a.rebuild_pieces(&edges, &st, 0.0, 0, &[]), 0, "{}", a.issues());
    assert!((cash - a.cash() - q[0]).abs() < 1e-9);
}

#[test]
fn the_whole_run_rebuilds_as_high_speed() {
    let (mut a, st, line) = run();
    let edges = live(&a);
    let cash = a.cash();
    let q = a.rebuild_quote(&edges, &st, 99.0, 2, &[]);
    assert!(q[0] > 0.0 && q[1] as usize == edges.len() && q[2] == 2.0, "{q:?}");
    assert_eq!(a.rebuild_pieces(&edges, &st, 99.0, 2, &[]), 0, "{}", a.issues());
    assert!((cash - a.cash() - q[0]).abs() < 1e-9);
    for &e in &edges {
        assert!(a.w.net.edge_kind[e as usize].is_hsr() && a.w.net.edge_built[e as usize]);
        assert!(levels(&a, e).iter().all(|&l| l == 0), "level kept");
    }
    assert_eq!(a.line_stops(line), st);
    assert!(a.w.svc.lines[line as usize].running);
    // and back
    assert_eq!(a.rebuild_pieces(&edges, &st, 99.0, 1, &[]), 0, "{}", a.issues());
    assert!(edges.iter().all(|&e| !a.w.net.edge_kind[e as usize].is_hsr()));
}

/// Level and type in one rebuild.
#[test]
fn level_and_type_change_together() {
    let (mut a, st, _) = run();
    let edges = live(&a);
    assert_eq!(a.rebuild_pieces(&edges, &st, -1.0, 2, &[]), 0, "{}", a.issues());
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
    let q = a.rebuild_quote(&edges, &[], 1.0, 0, &[]);
    assert_eq!((q[3], q[2]), (0.0, 2.0), "nothing refused, both stations charged: {q:?} {}", a.issue_kinds());
    assert_eq!(a.cash(), cash, "a quote spends nothing");
    assert_eq!(a.rebuild_pieces(&edges, &[], 1.0, 0, &[]), 0, "{}", a.issue_kinds());
    assert!((cash - a.cash() - q[0]).abs() < 1e-9);
    assert!(edges.iter().all(|&e| levels(&a, e).iter().all(|&l| l == 1)));
    assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == 1), "stations moved");
    assert_eq!(a.w.net.station_data(st[0]).unwrap().name, "S0");
    assert!(a.w.svc.lines[line as usize].running);

    let mut a = api();
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5000.0, 0.0, 1.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let st = stations_at(&mut a, &[500.0, 4500.0]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let edges = live(&a);
    assert_eq!(edges.len(), 1);
    assert_eq!(a.w.net.node_level[st[0] as usize], 0);
    assert_eq!(a.w.net.node_level[st[1] as usize], 1);
    let charged = a.rebuild_plan(&edges, &st, 1.0, 0, &[]).charged;
    assert_eq!(charged, [st[0]]);
    let q = a.rebuild_quote(&edges, &[], 1.0, 0, &[]);
    assert_eq!((q[1], q[2], q[3]), (1.0, 1.0, 0.0), "{q:?}");
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&edges, &[], 1.0, 0, &[]), 0, "{}", a.issues());
    assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == 1));
    assert!((cash - a.cash() - q[0]).abs() < 1e-9);
    assert!((q[0] - a.w.net.built_edge_cost(edges[0]) - a.w.net.station_build_price(st[0])).abs() < 1e-9);

    // The walk across the unpicked middle piece reaches a built station on the other picked piece.
    let mut a = api();
    a.set_cash(1e6);
    let nodes = drawn(&mut a, &[0.0, 2000.0, 4000.0, 6000.0]);
    let st = stations_at(&mut a, &[1850.0, 4150.0]);
    let pick = [piece_at(&a, 1000.0, 0.0), piece_at(&a, 5000.0, 0.0)];
    assert_eq!(a.construct(&[], &st[1..]), 0, "{}", a.issues());
    assert!(a.w.net.station_built(st[1]) && !a.w.net.edge_built[pick[1] as usize]);
    assert_eq!(a.set_edges_level(&pick, 1.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_level[st[1] as usize], 0);
    assert_eq!(a.w.net.node_level[nodes[2] as usize], 0);
    assert_eq!(a.w.net.node_level[st[0] as usize], 1);
    assert_eq!(a.w.net.node_level[nodes[1] as usize], 1);
    all_valid(&a);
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
    q[4 + q[3] as usize + q[1] as usize..].chunks(3).map(|c| (c[0] as u32, c[1] as u32, c[2])).collect()
}

fn ends_of(a: &TrackApi, e: u32) -> [u32; 2] {
    [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]]
}

/// The live piece within a metre of (`x`, `y`).
fn piece_at(a: &TrackApi, x: f64, y: f64) -> u32 {
    live(a).into_iter().find(|&e| a.w.net.project(e, x, y).1 < 1.0).unwrap()
}

/// Double track along y = 0 drawn stroke by stroke through `xs`, so a joint at each, trains both ways on every track.
/// Its nodes.
fn drawn(a: &mut TrackApi, xs: &[f64]) -> Vec<u32> {
    let mut from = [0.0, 0.0, xs[0], 0.0, 0.0];
    for &x in &xs[1..] {
        let ends: Vec<f64> = from.into_iter().chain([0.0, 0.0, x, 0.0, 0.0]).collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        from = [1.0, a.route_end() as f64, 0.0, 0.0, 0.0];
    }
    both_ways(a);
    xs.iter().map(|&x| node_near(a, x, 0.0)).collect()
}

fn both_ways(a: &mut TrackApi) {
    for e in live(a) {
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    }
}

/// A 200 m station that is joint `n` itself.
fn joint_station(a: &mut TrackApi, n: u32, name: &str) -> u32 {
    old_node_station(a, n, 200, name);
    n
}

/// No track rule broken anywhere.
fn all_valid(a: &TrackApi) {
    let nodes: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).collect();
    assert_eq!(a.w.net.validate(&live(a), &nodes, &[]), vec![]);
}

/// T-3241: a piece between two stations rebuilt to another level takes the stations with it, platforms flat, and the
/// track beyond ramps from just past the outer platforms:
/// - the players' case (a 4.3 km stretch between Roissy-en-Brie and Ozoir-la-Ferriere to -2), and to +1: nothing is
///   refused, the line runs, and the price is the piece, the two stations and the ramps beyond as built new; as a
///   blueprint, the level button does the same, free and in one undo;
/// - the piece beyond a station too short for its ramp and ending at a junction: the station stays, and the picked
///   piece ramps inside itself past the platform that stays;
/// - a short piece beyond the station running on through a plain joint: it and the joint go to the level whole, and
///   the ramp is on the piece after, from the joint;
/// - track beyond that curves: the ramp goes on the first straight it fits on (before the curve for one level, after it
///   for two), the shape and speed limit of that piece kept, on ordinary and on high-speed track;
/// - a station at the end of the track just moves; a short piece from a station to a loose end moves whole.
/// A station placed with the tool belongs to one of the pieces at the joint. Older saves also have joint stations.
#[test]
fn ramps_beyond_a_rebuilt_piece() {
    let rebuilt = |length: f64, steps: &[f64]| {
        let mut a = api();
        a.set_cash(1e6);
        drawn(&mut a, &[0.0, 2000.0, 2000.0 + length]);
        let other = piece_at(&a, 2200.0, 0.0);
        if length == 2000.0 {
            lay_drawn(&mut a, other, &[
                Pi::new(3000.0, 0.0, 0.0, Lv::of(0)),
                Pi::new(3200.01, 0.0, 0.0, Lv::of(1)),
                Pi::new(3400.0, 0.0, 0.0, Lv::of(1)),
                Pi::new(3600.01, 0.0, 0.0, Lv::of(0)),
            ]);
        }
        stations_at(&mut a, &[1950.0]);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let home = piece_at(&a, 1000.0, 0.0);
        let original = a.w.net.edge_data(other).unwrap();
        let profile = a.w.net.edge_vert(other).to_vec();
        for &l in steps {
            assert_eq!(a.rebuild_pieces(&[home], &[], l, 0, &[]), 0, "{}", a.issues());
            if l == 0.0 {
                let d = a.w.net.edge_data(other).unwrap();
                assert_eq!((d.pis, d.ramps), (original.pis.clone(), original.ramps.clone()));
                assert_eq!(a.w.net.edge_vert(other), profile);
            }
        }
        let q = a.rebuild_quote(&[home], &[], 2.0, 0, &[]);
        assert_eq!((q[1], q[2], q[3]), (1.0, 1.0, 0.0), "{q:?}");
        let cash = a.cash();
        assert_eq!(a.rebuild_pieces(&[home], &[], 2.0, 0, &[]), 0, "{}", a.issues());
        assert!((cash - a.cash() - q[0]).abs() < 1e-9);
        all_valid(&a);
        let d = a.w.net.edge_data(other).unwrap();
        assert_eq!((&d.pis, &d.ramps[1..]), (&original.pis, &original.ramps[..]));
        (q, d.ramps, a.w.net.edge_vert(other).to_vec())
    };
    for length in [2000.0, 550.0] {
        let direct = rebuilt(length, &[]);
        assert_eq!(rebuilt(length, &[1.0]), direct);
        assert_eq!(rebuilt(length, &[1.0, 0.0]), direct);
    }

    for pick_home in [true, false] {
        let mut a = api();
        a.set_cash(1e6);
        let joint = drawn(&mut a, &[0.0, 2000.0, 4000.0])[1];
        let st = tool_station(&mut a, joint, 200, "S");
        let (home, _) = a.w.net.anchor_of(st).unwrap();
        let other = live(&a).into_iter().find(|&e| e != home).unwrap();
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let pick = [if pick_home { home } else { other }];
        let q = a.rebuild_quote(&pick, &[], 1.0, 0, &[]);
        assert_eq!((q[1], q[2], q[3]), (1.0, pick_home as u8 as f64, 0.0), "{q:?} {}", a.issue_kinds());
        let beyond = beyond_of(&q);
        if pick_home {
            assert_eq!(beyond.len(), 1);
            let (edge, from, length) = beyond[0];
            assert_eq!((edge, from), (other, joint));
            assert!((length - 302.0).abs() < 0.5, "{length}");
        } else {
            assert!(beyond.is_empty());
        }
        let cash = a.cash();
        assert_eq!(a.rebuild_pieces(&pick, &[], 1.0, 0, &[]), 0, "{}", a.issues());
        assert!((cash - a.cash() - q[0]).abs() < 1e-9);
        assert_eq!(a.w.net.node_level[st as usize], pick_home as i8);
        assert_eq!(a.w.net.node_level[joint as usize], pick_home as i8);
        let profile = profile_from(&a, other, joint);
        assert!(profile[..=10].iter().all(|&(_, h)| h == pick_home as u8 as f64));
        assert_eq!(profile.last().unwrap().1, (!pick_home) as u8 as f64);
        all_valid(&a);
    }

    // at 51 N, where a ground metre is 1.6 plane metres: the piece beyond comes along only where the station's
    // platform (80 m) ends within a ramp (200 m) of the joint
    for (back, joins) in [(230.0, true), (310.0, false)] {
        let mut a = api();
        a.w = TrackWorld::new(Network::new(-0.1, 51.0, true));
        a.set_cash(1e6);
        let o = a.from_lonlat(-0.1, 51.0);
        let (x0, y, k) = (o[0], o[1], a.w.net.k_at(o[1]));
        assert_eq!(a.add_route(&[0.0, 0.0, x0, y, 0.0, 0.0, 0.0, x0 + 2000.0 * k, y, 0.0], &[], 2, false), 0, "{}", a.issues());
        let joint = a.route_end();
        assert_eq!(a.add_route(&[1.0, joint as f64, 0.0, 0.0, 0.0, 0.0, 0.0, x0 + 4000.0 * k, y, 0.0], &[], 2, false), 0, "{}", a.issues());
        both_ways(&mut a);
        let (home, other) = (piece_at(&a, x0 + 1000.0 * k, y), piece_at(&a, x0 + 3000.0 * k, y));
        assert_eq!(a.add_station(3, home, x0 + (2000.0 - back) * k, y, 80, "S".into()), 0, "{}", a.issues());
        let st = a.w.net.cuts_of(home)[0].2;
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let q = a.rebuild_quote(&[home], &[], 1.0, 0, &[]);
        assert_eq!((q[1], q[2], q[3]), (1.0, 1.0, 0.0), "{back}: {q:?} {}", a.issue_kinds());
        assert_eq!(beyond_of(&q).iter().map(|b| b.0).collect::<Vec<_>>(), if joins { vec![other] } else { vec![] }, "{back}");
        let cash = a.cash();
        assert_eq!(a.rebuild_pieces(&[home], &[], 1.0, 0, &[]), 0, "{}", a.issues());
        assert!((cash - a.cash() - q[0]).abs() < 1e-9);
        assert_eq!((a.w.net.node_level[st as usize], a.w.net.node_level[joint as usize]), (Lv::of(1), Lv::of(joins as i8)), "{back}");
        if !joins {
            assert!((q[0] - a.w.net.built_edge_cost(home) - a.w.net.station_build_price(st)).abs() < 1e-9, "only the piece and its station are paid for");
            flat_at(&a, other, 0);
        }
        all_valid(&a);
    }

    let mut a = api();
    a.set_cash(1e6);
    let joint = drawn(&mut a, &[0.0, 2000.0, 4000.0])[1];
    let st = tool_station(&mut a, joint, 200, "S");
    let (home, _) = a.w.net.anchor_of(st).unwrap();
    assert_eq!(a.construct(&[], &[st]), 0, "{}", a.issues());
    assert!(!a.w.net.edge_built[home as usize]);
    assert!(a.w.net.station_built(st));
    for pick in [vec![home], live(&a)] {
        a.set_edges_level(&pick, 1.0);
        assert_eq!(a.w.net.node_level[st as usize], 0);
        assert_eq!(a.w.net.node_level[joint as usize], 0);
    }
    all_valid(&a);

    // Even a loose end cannot take the next station along when the ramp would reach its platform.
    let mut a = api();
    a.set_cash(1e6);
    let joint = drawn(&mut a, &[0.0, 2000.0, 4000.0])[1];
    joint_station(&mut a, joint, "West");
    let east = stations_at(&mut a, &[2500.0])[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let pick = [piece_at(&a, 1000.0, 0.0)];
    let q = a.rebuild_quote(&pick, &[], -3.0, 0, &[]);
    assert_eq!((q[1], q[2], q[3]), (1.0, 0.0, 0.0), "{q:?}");
    assert!(beyond_of(&q).is_empty());
    assert_eq!(a.rebuild_pieces(&pick, &[], -3.0, 0, &[]), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_level[east as usize], 0);
    flat_at(&a, piece_at(&a, 3000.0, 0.0), 0);

    for level in [-2i8, 1] {
        let mut a = api();
        a.set_cash(1e6);
        let nodes = drawn(&mut a, &[0.0, 1000.0, 7000.0, 8000.0]);
        let st = [joint_station(&mut a, nodes[1], "S0"), joint_station(&mut a, nodes[2], "S1")];
        let line = a.new_line_id();
        assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 0, 0, "Test".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let mid = piece_at(&a, 4000.0, 0.0);
        let q = a.rebuild_quote(&[mid], &[], level as f64, 0, &[]);
        assert_eq!((q[1], q[2], q[3]), (1.0, 2.0, 0.0), "{level}: the piece and two stations, nothing refused: {q:?} {}", a.issue_kinds());
        let bey = beyond_of(&q);
        // half the platform, then the ramp from 2 m past it
        let ramp = 102.0 + 200.0 * (level as f64).abs();
        assert_eq!(bey.len(), 2, "{bey:?}");
        for &(_, _, m) in &bey {
            assert!((m - ramp).abs() < 0.5, "{level}: the ramp ends {m} m past the station, wanted about {ramp}");
        }
        let cash = a.cash();
        assert_eq!(a.rebuild_pieces(&[mid], &[], level as f64, 0, &[]), 0, "{}", a.issue_kinds());
        assert_eq!(a.last_skipped(), 0);
        assert!((cash - a.cash() - q[0]).abs() < 1e-9, "charged {} quoted {}", cash - a.cash(), q[0]);
        assert!(!a.can_undo(), "built: final");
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
                if s <= 102.0 {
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
    let nodes = drawn(&mut a, &[0.0, 1000.0, 7000.0, 8000.0]);
    let st = [joint_station(&mut a, nodes[1], "S0"), joint_station(&mut a, nodes[2], "S1")];
    let pieces = live(&a);
    let cash = a.cash();
    assert_eq!(a.set_edges_level(&[piece_at(&a, 4000.0, 0.0)], -2.0), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    assert_eq!(a.cash(), cash);
    assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == -2));
    flat_at(&a, piece_at(&a, 4000.0, 0.0), -2);
    all_valid(&a);
    assert_eq!(a.undo(), 0);
    assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == 0));
    assert_eq!(live(&a), pieces, "one undo");
    assert!(live(&a).iter().all(|&e| a.w.net.laid_ramps(e).is_empty()), "the ramps gone with the undo");

    // a station standing along a blueprint piece: constructed, its piece keeps its level and the rest of the pick ramps
    // to it; still a blueprint, it goes along; a rebuild moves it and charges it
    for built in [0, 1, 2] {
        let mut a = api();
        a.set_cash(1e6);
        let nodes = drawn(&mut a, &[0.0, 6000.0, 8000.0]);
        let st = stations_at(&mut a, &[3000.0])[0];
        let [long, next] = [1000.0, 7000.0].map(|x| piece_at(&a, x, 0.0));
        match built {
            1 => assert_eq!(a.construct(&[], &[st]), 0, "{}", a.issues()),
            2 => assert_eq!(a.construct_all(), 0, "{}", a.issues()),
            _ => {}
        }
        let cash = a.cash();
        match built {
            1 => {
                let old = a.w.net.edge_data(long).unwrap();
                assert_eq!(a.set_edges_level(&[long], -2.0), 1);
                assert_eq!(a.issue_kinds(), "BuiltStationLevel");
                assert_eq!((a.w.net.edge_data(long).unwrap().ramps, a.w.net.node_level[st as usize], a.cash()), (old.ramps, Lv::of(0), cash));
                assert_eq!(a.set_edges_level(&[long, next], -2.0), 0, "{}", a.issue_kinds());
                assert_eq!((a.last_skipped(), a.cash()), (1, cash));
                let [joint, far] = [nodes[1], nodes[2]].map(|n| a.w.net.node_level[n as usize]);
                assert_eq!((a.w.net.node_level[st as usize], joint, far), (Lv::of(0), Lv::of(0), Lv::of(-2)));
                assert!(!a.w.net.laid_ramps(next).is_empty() && a.w.net.laid_ramps(long).is_empty());
                assert_eq!(a.set_edges_level(&[long], 0.0), 1);
                assert_eq!(a.issue_kinds(), "");
            }
            0 => {
                assert_eq!(a.set_edges_level(&[long, next], -2.0), 0, "{}", a.issue_kinds());
                assert_eq!((a.last_skipped(), a.cash()), (0, cash));
                assert_eq!(a.w.net.node_level[st as usize], Lv::of(-2));
                flat_at(&a, long, -2);
            }
            _ => {
                let charged = a.rebuild_plan(&[long], &[], -2.0, 0, &[]).charged;
                assert_eq!(charged, [st]);
                assert_eq!(a.rebuild_pieces(&[long], &[], -2.0, 0, &[]), 0, "{}", a.issues());
                assert_eq!(a.w.net.node_level[st as usize], Lv::of(-2));
                assert!(a.cash() < cash);
            }
        }
        all_valid(&a);
    }

    // near an end of its piece too: room for a `ramp_floor` ramp short of a standard one (150 m), and next to none
    for x in [250.0, 110.0] {
        let mut a = api();
        a.set_cash(1e6);
        drawn(&mut a, &[0.0, 6000.0]);
        let st = stations_at(&mut a, &[x])[0];
        let long = piece_at(&a, 1000.0, 0.0);
        assert_eq!(a.construct(&[], &[st]), 0, "{}", a.issues());
        assert_eq!(a.set_edges_level(&[long], -1.0), 1, "{x}");
        assert_eq!((a.issue_kinds().as_str(), a.w.net.node_level[st as usize]), ("BuiltStationLevel", Lv::of(0)), "{x}");
    }

    // a built station at the end node, or one of the next piece reaching over it, has the track ramp beside it
    for at_node in [true, false] {
        let mut a = api();
        a.set_cash(1e6);
        let joint = drawn(&mut a, &[0.0, 6000.0, 8000.0])[1];
        let st = if at_node { joint_station(&mut a, joint, "S") } else { stations_at(&mut a, &[6050.0])[0] };
        let [long, next] = [1000.0, 7000.0].map(|x| piece_at(&a, x, 0.0));
        assert_eq!(a.construct(&[], &[st]), 0, "{}", a.issues());
        assert_eq!(a.set_edges_level(&[long, next], -1.0), 0, "{}", a.issue_kinds());
        assert_eq!((a.last_skipped(), a.w.net.node_level[st as usize]), (u32::from(!at_node), Lv::of(0)), "{at_node}");
        assert!(!a.w.net.laid_ramps(long).is_empty(), "{at_node}");
        assert_eq!(!a.w.net.laid_ramps(next).is_empty(), at_node);
        all_valid(&a);
    }

    // no room beyond a station before a junction: S1 stays, and `mid` ramps inside itself past S1's platform
    let mut a = api();
    a.set_cash(1e6);
    let nodes = drawn(&mut a, &[0.0, 1000.0, 7000.0, 8000.0]);
    let st = [joint_station(&mut a, nodes[1], "S0"), joint_station(&mut a, nodes[2], "S1")];
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 0, 0, "Test".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let tail = piece_at(&a, 7500.0, 0.0);
    let ends = [2.0, tail as f64, 7300.0, 0.0, 0.0, 0.0, 0.0, 9500.0, 1500.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let mid = piece_at(&a, 4000.0, 0.0);
    let q = a.rebuild_quote(&[mid], &[], -2.0, 0, &[]);
    assert_eq!((q[1], q[3]), (1.0, 0.0), "{q:?} {}", a.issue_kinds());
    assert_eq!(a.issue_kinds(), "");
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&[mid], &[], -2.0, 0, &[]), 0, "{}", a.issue_kinds());
    assert!((cash - a.cash() - q[0]).abs() < 1e-9, "charged {} quoted {}", cash - a.cash(), q[0]);
    assert_eq!((a.w.net.node_level[st[0] as usize], a.w.net.node_level[st[1] as usize]), (Lv::of(-2), Lv::of(0)));
    for (s, h) in profile_from(&a, mid, st[1]) {
        if s <= 102.0 {
            assert!(h.abs() < 1e-9, "S1's platform stays flat at 0, {s} m: {h}");
        }
        if s >= 503.0 {
            assert!((h + 2.0).abs() < 1e-9, "mid at -2 past the ramp, {s} m: {h}");
        }
    }
    all_valid(&a);
    assert!(a.w.svc.lines[line as usize].running);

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
    let s0 = joint_station(&mut a, n3000, "S0");
    let e0 = live(&a).into_iter().find(|&e| ends_of(&a, e).contains(&n3000) && !ends_of(&a, e).contains(&joint)).unwrap();
    assert_eq!(a.add_station(3, e0, 500.0, 0.0, 200, "S1".into()), 0, "{}", a.issue_kinds());
    let s1 = node_at(&a, 500.0);
    assert_eq!(a.set_tracks_way(&[e0, e0], &[0, 1], &[3, 3]), 0, "{}", a.issue_kinds());
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[s1, s0], 2, 1, 0, 0, 0, "Test".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.net.node_ports[joint as usize].n, 2, "a plain joint");
    let short = *live(&a).iter().find(|&&e| ends_of(&a, e).contains(&n3000) && ends_of(&a, e).contains(&joint)).unwrap();
    let long = *live(&a).iter().find(|&&e| ends_of(&a, e).contains(&joint) && e != short).unwrap();
    let q = a.rebuild_quote(&[e0], &[], -2.0, 0, &[]);
    assert_eq!(q[3], 0.0, "{q:?} {}", a.issue_kinds());
    let bey = beyond_of(&q);
    assert!(bey.iter().any(|&(e, f, m)| e == short && f == n3000 && (m - 150.0).abs() < 0.5), "{bey:?}");
    assert!(bey.iter().any(|&(e, f, m)| e == long && f == joint && (m - 402.0).abs() < 0.5), "{bey:?}");
    assert_eq!(a.rebuild_pieces(&[e0], &[], -2.0, 0, &[]), 0, "{}", a.issue_kinds());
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
            let nodes = drawn(&mut a, &[0.0, 400.0, 1000.0]);
            let ends = [1.0, nodes[2] as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 1777.0, 0.0];
            assert_eq!(a.add_route(&ends, &[1500.0, 0.0, 300.0, 0.0], 2, false), 0, "{}", a.issues());
            both_ways(&mut a);
            let st = [joint_station(&mut a, nodes[1], "S0"), joint_station(&mut a, nodes[2], "S1")];
            let line = a.new_line_id();
            assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 0, 0, "Test".into()), 0, "{}", a.issue_kinds());
            assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
            let p = piece_at(&a, 700.0, 0.0);
            let far = node_near(&a, 3000.0, 1777.0);
            let curve = live(&a).into_iter().find(|&e| ends_of(&a, e).contains(&far)).unwrap();
            let info = |a: &TrackApi, e: u32| a.edges_info().chunks(EDGE_INFO_STRIDE).find(|c| c[0] as u32 == e).unwrap().to_vec();
            let length = |a: &TrackApi| live(a).iter().map(|&e| a.w.net.edge_len[e as usize]).sum::<f64>();
            let (before, was, shape) = (info(&a, curve), length(&a), a.w.net.edge_pieces(curve).to_vec());
            let q = a.rebuild_quote(&[p], &[], level as f64, 0, &[]);
            assert_eq!(q[3], 0.0, "{hsr} {level}: {q:?} {}", a.issue_kinds());
            // the ramp past the east station (the west one, 400 m to a loose end, takes no more room)
            let on_curve = beyond_of(&q).iter().map(|x| x.2).fold(0.0, f64::max);
            let top = if hsr { V_HSR } else { V_TOP };
            let slow = |p: &[crate::track::geom::Piece]| p.iter().filter(|p| p.v_curve() < top - 0.01).count();
            if level == -1 {
                assert!((on_curve - 302.0).abs() < 0.5, "{hsr} {level}: on the straight before the curve, {on_curve}");
            } else {
                assert!(on_curve > 648.0 && on_curve < 1098.0, "{hsr} {level}: on the straight after the curve, {on_curve}");
            }
            assert_eq!(a.rebuild_pieces(&[p], &[], level as f64, 0, &[]), 0, "{}", a.issue_kinds());
            let joint = ends_of(&a, curve).into_iter().find(|&n| n != far).unwrap();
            assert_eq!(a.w.net.edge_kind[curve as usize].is_hsr(), hsr);
            let after = info(&a, curve);
            let total = length(&a);
            assert!((total - was).abs() < 0.15, "{hsr} {level}: length {was} to {total}");
            assert!((after[7] - before[7]).abs() <= before[7].abs().max(1.0) * 1e-6, "{hsr} {level}: the speed limit stays ({} vs {})", after[7], before[7]);
            assert_eq!(slow(a.w.net.edge_pieces(curve)), slow(&shape), "{hsr} {level}: no new curve under the track's top speed");
            let mut s = 0.0;
            while s < after[5] {
                let (p, n) = (crate::track::geom::pos_at(&shape, s), crate::track::geom::pos_at(a.w.net.edge_pieces(curve), s));
                assert!((p.0 - n.0).hypot(p.1 - n.1) < 0.25, "{hsr} {level}: the shape moved at {s}");
                s += 10.0;
            }
            assert!(st.iter().all(|&n| a.w.net.node_level[n as usize] == level));
            for (s, h) in profile_from(&a, curve, joint) {
                if s <= 102.0 {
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
    let nodes = drawn(&mut a, &[0.0, 3850.0, 4000.0]);
    let (t, s, end) = (nodes[0], nodes[1], nodes[2]);
    let st_t = tool_station(&mut a, t, 200, "T");
    joint_station(&mut a, s, "S");
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[st_t, s], 2, 1, 0, 0, 0, "Test".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    // past S, 50 m to the loose end
    let mid = piece_at(&a, 2000.0, 0.0);
    let q = a.rebuild_quote(&[mid], &[], -1.0, 0, &[]);
    assert_eq!((q[2], q[3]), (2.0, 0.0), "{q:?} {}", a.issue_kinds());
    assert_eq!(beyond_of(&q).len(), 1, "only the stub; nothing beyond the terminus");
    assert_eq!(a.rebuild_pieces(&[mid], &[], -1.0, 0, &[]), 0, "{}", a.issue_kinds());
    assert_eq!((a.w.net.node_level[t as usize], a.w.net.node_level[s as usize], a.w.net.node_level[end as usize]), (Lv::of(-1), Lv::of(-1), Lv::of(-1)));
    flat_at(&a, piece_at(&a, 3980.0, 0.0), -1);
    // straight piece between two joints, at a junction, and one too short (T-7806)
    let (mut a, _, line) = run_with_joints();
    let middle = piece_at(&a, 4000.0, 0.0);
    let left = piece_at(&a, 1000.0, 0.0);
    let right = piece_at(&a, 7000.0, 0.0);
    let q = a.rebuild_quote(&[middle], &[], 1.0, 0, &[]);
    assert_eq!((q[1], q[2], q[3]), (1.0, 0.0, 0.0), "{q:?} {}", a.issue_kinds());
    assert_eq!(a.issue_kinds(), "");
    assert!(beyond_of(&q).is_empty(), "ramps inside itself: {:?}", beyond_of(&q));
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&[middle], &[], 1.0, 0, &[]), 0, "{}", a.issue_kinds());
    assert!((cash - a.cash() - q[0]).abs() < 1e-9, "charged {} quoted {}", cash - a.cash(), q[0]);
    flat_at(&a, left, 0);
    flat_at(&a, right, 0);
    for (s, h) in profile_from(&a, middle, ends_of(&a, middle)[0]) {
        if s >= 203.0 && s <= 3797.0 {
            assert!((h - 1.0).abs() < 1e-9, "middle at +1 between ramps, {s} m: {h}");
        }
    }
    all_valid(&a);
    assert!(a.w.svc.lines[line as usize].running);
    assert_eq!(a.rebuild_pieces(&[middle], &[], 1.0, 0, &[]), 1, "already there: nothing to do");

    // straight piece ending at a junction (300 m fits with shortest 120 m ramps) and a 200 m piece too short
    let mut a = api();
    a.set_cash(1e6);
    let nodes = drawn(&mut a, &[0.0, 300.0, 500.0, 1000.0]);
    let ends = [1.0, nodes[1] as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 600.0, 400.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let at_junc = piece_at(&a, 150.0, 0.0);
    let short = piece_at(&a, 400.0, 0.0);
    let q = a.rebuild_quote(&[short], &[], 1.0, 0, &[]);
    assert_eq!((q[1], q[3]), (0.0, 1.0), "200 m between staying ends too short: {q:?}");
    assert_eq!(a.issue_kinds(), "Geom:RampTooShort:120");
    assert_eq!(a.rebuild_pieces(&[short], &[], 1.0, 0, &[]), 1);
    assert!(nodes.iter().all(|&n| a.w.net.node_level[n as usize] == 0), "a wholly refused level change moves no node");
    let q = a.rebuild_quote(&[at_junc], &[], 1.0, 0, &[]);
    assert_eq!((q[1], q[3]), (1.0, 0.0), "300 m ending at a junction fits: {q:?} {}", a.issue_kinds());
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&[at_junc], &[], 1.0, 0, &[]), 0, "{}", a.issue_kinds());
    assert!((cash - a.cash() - q[0]).abs() < 1e-9, "charged {} quoted {}", cash - a.cash(), q[0]);
    assert_eq!(a.w.net.node_level[nodes[1] as usize], 0, "junction stays");
    flat_at(&a, short, 0);
    all_valid(&a);

    // steep fallback on an unpicked piece beyond S1 must not reshape an existing bridge or ramp on it (R3):
    // (1) 3,000 m piece with station at 500 m and bridge at 1000..1600 m (rebuilt to -2);
    // (2) 450 m piece with a 200 m ramp at its far end (248..448 m) and no platform in the way (rebuilt to -1,
    //     where 120 m would fit in 102..222 m but 200 m does not).
    for with_station in [true, false] {
        let mut a = api();
        a.set_cash(1e6);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let s1 = a.route_end();
        let (junc_x, junc_l, target_l) = if with_station { (4000.0, 0.0, -2.0) } else { (1450.0, 1.0, -1.0) };
        assert_eq!(a.add_route(&[1.0, s1 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, junc_x, 0.0, junc_l], &[], 2, false), 0, "{}", a.issues());
        let junc = a.route_end();
        assert_eq!(a.add_route(&[1.0, junc as f64, 0.0, 0.0, 0.0, 0.0, 0.0, junc_x + 1000.0, 0.0, junc_l], &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&[1.0, junc as f64, 0.0, 0.0, 0.0, 0.0, 0.0, junc_x + 1000.0, 1000.0, junc_l], &[], 2, false), 0, "{}", a.issues());
        joint_station(&mut a, s1, "S1");
        let unpicked = piece_at(&a, (1000.0 + junc_x) / 2.0, 0.0);
        assert_eq!(ends_of(&a, unpicked), [s1, junc], "{with_station}: one unpicked piece to the junction");
        let drawing = if with_station {
            vec![
                Pi::new(2000.0, 0.0, 0.0, Lv::of(0)),
                Pi::new(2200.01, 0.0, 0.0, Lv::of(1)),
                Pi::new(2400.0, 0.0, 0.0, Lv::of(1)),
                Pi::new(2600.01, 0.0, 0.0, Lv::of(0)),
            ]
        } else {
            vec![Pi::new(1248.0, 0.0, 0.0, Lv::of(0)), Pi::new(1448.01, 0.0, 0.0, Lv::of(1))]
        };
        lay_drawn(&mut a, unpicked, &drawing);
        if with_station {
            assert_eq!(a.add_station(3, unpicked, 1500.0, 0.0, 200, "S2".into()), 0, "{}", a.issues());
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let picked = piece_at(&a, 500.0, 0.0);
        let before_vert = a.w.net.edge_vert(unpicked).to_vec();
        let before_ramp = a.w.net.edge_ramp[unpicked as usize];
        let q = a.rebuild_quote(&[picked], &[], target_l, 0, &[]);
        assert_eq!((q[1], q[3]), (1.0, 0.0), "{with_station}: {q:?} {}", a.issue_kinds());
        assert!(beyond_of(&q).is_empty(), "{with_station}: S1 stays and unpicked bridge/ramp is untouched: {:?}", beyond_of(&q));
        assert_eq!(a.rebuild_pieces(&[picked], &[], target_l, 0, &[]), 0, "{}", a.issue_kinds());
        assert_eq!(a.w.net.node_level[s1 as usize], 0, "{with_station}: S1 stays");
        assert_eq!(a.w.net.edge_vert(unpicked), before_vert.as_slice(), "{with_station}: existing ramps on unpicked piece stay put");
        assert_eq!(a.w.net.edge_ramp[unpicked as usize], before_ramp);
        all_valid(&a);
    }

    // +1 then +2 matches +2 directly, +2 then +1 matches +1 directly (600 m and 4 km straight pieces), and repeating does nothing
    for xs in [vec![0.0, 500.0, 1100.0, 1600.0], vec![0.0, 2000.0, 6000.0, 8000.0]] {
        let mid_x = (xs[1] + xs[2]) / 2.0;
        for (first, second) in [(1.0, 2.0), (2.0, 1.0)] {
            let (mut step, mut direct) = (api(), api());
            for a in [&mut step, &mut direct] {
                a.set_cash(1e6);
                drawn(a, &xs);
                assert_eq!(a.construct_all(), 0, "{}", a.issues());
            }
            let m_step = piece_at(&step, mid_x, 0.0);
            let m_dir = piece_at(&direct, mid_x, 0.0);
            assert_eq!(step.rebuild_pieces(&[m_step], &[], first, 0, &[]), 0, "{}", step.issue_kinds());
            let q_step = step.rebuild_quote(&[m_step], &[], second, 0, &[]);
            let q_dir = direct.rebuild_quote(&[m_dir], &[], second, 0, &[]);
            assert_eq!((q_step[1], q_step[3]), (1.0, 0.0), "{first}->{second} fits: {q_step:?} {}", step.issue_kinds());
            assert!((q_step[0] - q_dir[0]).abs() < 1e-9, "{first}->{second} quote matches direct: {} vs {}", q_step[0], q_dir[0]);
            assert_eq!(step.rebuild_pieces(&[m_step], &[], second, 0, &[]), 0, "{}", step.issue_kinds());
            assert_eq!(direct.rebuild_pieces(&[m_dir], &[], second, 0, &[]), 0, "{}", direct.issue_kinds());
            assert_eq!(step.w.net.edge_data(m_step).unwrap().pis, direct.w.net.edge_data(m_dir).unwrap().pis);
            assert_eq!(step.w.net.edge_ramp[m_step as usize], direct.w.net.edge_ramp[m_dir as usize]);
            assert_eq!(step.w.net.edge_vert(m_step), direct.w.net.edge_vert(m_dir));
            assert!((step.w.net.edge_cost[m_step as usize] - direct.w.net.edge_cost[m_dir as usize]).abs() < 1e-9);
            let cash = step.cash();
            assert_eq!(step.rebuild_pieces(&[m_step], &[], second, 0, &[]), 1, "repeating {second} does nothing");
            assert_eq!(step.cash(), cash, "repeating {second} costs nothing");
            all_valid(&step);
        }
    }

    // a three-corner piece (automatic radii) rebuilt to +1 again does nothing and costs nothing
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&[0.0, 0.0, -1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let n0 = a.route_end();
    let corners = [2000.0, 0.0, 0.0, 0.0, 4000.0, 1000.0, 0.0, 0.0, 6000.0, 0.0, 0.0, 0.0];
    assert_eq!(a.add_route(&[1.0, n0 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 1000.0, 0.0], &corners, 2, false), 0, "{}", a.issues());
    let n1 = a.route_end();
    assert_eq!(a.add_route(&[1.0, n1 as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 9000.0, 1000.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let zig = piece_at(&a, 1000.0, 0.0);
    assert_eq!(a.rebuild_pieces(&[zig], &[], 1.0, 0, &[]), 0, "{}", a.issue_kinds());
    let cash = a.cash();
    assert_eq!(a.rebuild_quote(&[zig], &[], 1.0, 0, &[]), [0.0; 4]);
    assert_eq!(a.rebuild_pieces(&[zig], &[], 1.0, 0, &[]), 1, "repeating +1 on three-corner piece does nothing");
    assert_eq!(a.cash(), cash);
    all_valid(&a);
}

/// Water where x (from the frame's origin at the api's place) lies in any of the bands.
fn water(a: &mut TrackApi, bands: &[(f64, f64)]) {
    let bx = a.from_lonlat(-73.985, 40.758)[0];
    let bands = bands.to_vec();
    a.w.net.set_water_mask(Box::new(move |x: f64, _y: f64| bands.iter().any(|b| x > bx + b.0 && x < bx + b.1)));
    a.w.reload();
}

/// An 8 km run drawn at ground over three stretches of water (so bridges at +1), stations 1 km from
/// each end, a line, constructed. `cross`: optional end levels of a constructed tunnel crossing at 2.5 km.
fn wet_run(cross: Option<(f64, f64)>) -> (TrackApi, Vec<u32>, u32) {
    let mut a = api();
    a.set_cash(1e6);
    water(&mut a, &[(1400.0, 1600.0), (3700.0, 4300.0), (5400.0, 5600.0), (6400.0, 6550.0)]);
    let o = a.from_lonlat(-73.985, 40.758);
    let (bx, by) = (o[0], o[1]);
    if let Some((l0, l1)) = cross {
        // constructed tunnel crossing the run's 2-3 km piece; short when ramped so its ramp crosses y = by
        let half = if l0 == l1 { 1500.0 } else { 125.0 };
        let ends = [0.0, 0.0, bx + 2500.0, by - half, l0, 0.0, 0.0, bx + 2500.0, by + half, l1];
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
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 0, 0, "Test".into()), 0, "{}", a.issue_kinds());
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
        let (na, nb) = (a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]);
        if !near_refused(na) && !near_refused(nb) {
            assert!(levels(a, e).iter().all(|&l| l == -1), "{e}: {:?}", levels(a, e));
            assert_eq!((a.w.net.node_level[na as usize], a.w.net.node_level[nb as usize]), (Lv::of(-1), Lv::of(-1)), "{e}: no ramp inside the pick");
            flat_at(a, e, -1);
        } else {
            let (stay, far) = if near_refused(na) { (na, nb) } else { (nb, na) };
            assert_eq!(a.w.net.node_level[far as usize], -1, "{e}: far end goes to -1");
            for (s, h) in profile_from(a, e, stay) {
                if s >= 203.0 {
                    assert!((h + 1.0).abs() < 1e-9, "{e}: ramps only at the refused side, {s} m: {h}");
                }
            }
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

/// T-3087 / T-8166: a run at ground and on bridges (pieces at 0 and +1) rebuilt to -1 with its stations:
/// every piece and node goes to -1 (a tunnel under the water), nothing refused, including across a flat
/// tunnel at -1 (paying the flat crossing's cost in both quote and charge).
#[test]
fn a_run_at_ground_and_on_bridges_goes_down_whole() {
    let (mut a, st, line) = wet_run(None);
    let edges = run_edges(&a);
    let q0 = a.rebuild_quote(&edges, &st, -1.0, 0, &[]);
    assert_eq!(q0[3], 0.0, "nothing refused: {q0:?} {}", a.issue_kinds());
    assert_eq!(a.rebuild_pieces(&edges, &st, -1.0, 0, &[]), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    let before: Vec<Vec<i8>> = edges.iter().map(|&e| levels(&a, e)).collect();
    all_down_but(&a, &edges, &[], &[], &before);
    for &e in &edges {
        for n in [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]] {
            assert_eq!(a.w.net.node_level[n as usize], -1, "node {n}");
        }
    }
    assert!(a.w.svc.lines[line as usize].running);

    let (mut a, st, line) = wet_run(Some((-1.0, -1.0)));
    let edges = run_edges(&a);
    let cash0 = a.cash();
    let q = a.rebuild_quote(&edges, &st, -1.0, 0, &[]);
    assert_eq!(q[3], 0.0, "nothing refused with flat tunnel: {q:?} {}", a.issue_kinds());
    let cross_cost = crate::track::cost::crossing_cost(Lv::of(-1), false);
    assert!(((q[0] - q0[0]) - cross_cost).abs() < 1e-6, "quote dearer by crossing_cost: q={} q0={} cross={cross_cost}", q[0], q0[0]);
    assert_eq!(a.rebuild_pieces(&edges, &st, -1.0, 0, &[]), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    assert!(((cash0 - a.cash()) - q[0]).abs() < 1e-6, "cash taken equals quote: took={} quote={}", cash0 - a.cash(), q[0]);
    let flats = a.w.net.crossings.iter().filter(|c| matches!(c.kind, crate::track::net::CrossKind::Flat(lv) if lv == Lv::of(-1))).count();
    assert_eq!((flats, a.w.net.crossings.len()), (1, 1), "one flat crossing at -1");
    let before: Vec<Vec<i8>> = edges.iter().map(|&e| levels(&a, e)).collect();
    all_down_but(&a, &edges, &[], &[], &before);
    assert!(a.w.svc.lines[line as usize].running);
}

/// T-3087, Anita's case: one piece of the run that cannot go down (here it would meet a tunnel's ramp;
/// for her, a ramp with no room) is refused alone. Every other piece and the nodes between them go to
/// -1 whole, ramping only to the refused piece, and nothing is left at ground over water.
#[test]
fn one_refused_piece_does_not_leave_the_rest_ramping_at_every_node() {
    let (mut a, st, line) = wet_run(Some((-1.0, -2.0)));
    let edges = run_edges(&a);
    let _ = crate::track::scans::take_steps();
    let q = a.rebuild_quote(&edges, &st, -1.0, 0, &[]);
    let dry_calls = crate::track::scans::take_steps().into_iter().find(|s| s.name == "tw.dry").map_or(0, |s| s.calls);
    let refused: Vec<u32> = q[4..4 + q[3] as usize].iter().map(|&e| e as u32).collect();
    let x = |n: u32| a.w.net.node_x[n as usize] - a.from_lonlat(-73.985, 40.758)[0];
    let crossing = |e: u32| x(a.w.net.edge_a[e as usize]) < 2500.0 && x(a.w.net.edge_b[e as usize]) > 2500.0;
    assert!(refused.len() == 1 && crossing(refused[0]), "only the piece over the tunnel: {refused:?} {}", a.issue_kinds());
    assert_eq!(a.issue_kinds(), "Crossing");
    assert_eq!(dry_calls, 3, "rounds + solo pass 1, no pass-2 retry");
    let before: Vec<Vec<i8>> = edges.iter().map(|&e| levels(&a, e)).collect();
    assert_eq!(a.rebuild_pieces(&edges, &st, -1.0, 0, &[]), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped() as usize, refused.len());
    all_down_but(&a, &edges, &refused, &[], &before);
    assert!(a.w.svc.lines[line as usize].running);
}

/// The same run with one station left out of the pick: it goes down with its track all the same (T-3241).
#[test]
fn a_station_left_out_goes_down_with_its_track() {
    for left_out in [0, 1] {
        let (mut a, st, line) = wet_run(None);
        let edges = run_edges(&a);
        let picked = [st[1 - left_out]];
        let q = a.rebuild_quote(&edges, &picked, -1.0, 0, &[]);
        assert_eq!((q[2], q[3]), (2.0, 0.0), "both stations charged, nothing refused: {q:?} {}", a.issue_kinds());
        let before: Vec<Vec<i8>> = edges.iter().map(|&e| levels(&a, e)).collect();
        assert_eq!(a.rebuild_pieces(&edges, &picked, -1.0, 0, &[]), 0, "{}", a.issue_kinds());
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
    assert_eq!(a.rebuild_pieces(&edges, &st, 1.0, 0, &[]), 1);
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
    assert_eq!(a.rebuild_pieces(&edges, &[], 1.0, 0, &[]), 1);
    assert_eq!(a.rebuild_quote(&edges, &[], 1.0, 0, &[]), [0.0; 4]);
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
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 0, 0, "Test".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, st, line)
}

/// Rail and tram rebuilds (T-3088, T-3889, T-3108):
/// - the run and its stations rebuilt as tram track: the stations become tram stops cut to the longest tram platform,
///   keeping their names; the line becomes a tram line, takes the tram dwell and turnaround it had rail's of, needs
///   trams and runs. Then back to rail;
/// - part of a run becomes tram track, joining the rail beside it at a plain joint: the station all on tram track is a
///   tram stop, cut to 80 m, and the line, with a tram stop now, a tram line running onto the rail. The middle piece
///   alone would put the train line (no tram stop) on tram track: refused, saying so;
/// - tram track with a curve too tight for trains, rebuilt as rail: the curve is refused and stays tram track; the
///   straight beside it becomes rail, joined to it;
/// - blueprint track changes between regular, high speed and tram by the rebuild rules, free and undoable: whole
///   stretches, stations cut to a tram stop and back, the line following;
/// - undoing a change to tram puts a planned high-speed line back before its track, while its stops are still tram
///   stops. A line with one stop there and no route changes with it too;
/// - a line at the second track's platforms of two joined stations, the first's listed, is a tram line while that track is
///   tram track and a train line again after, also without a route, and on monorail track.
#[test]
fn rebuilds_between_rail_and_tram() {
    let (mut a, st, line) = run();
    let edges = live(&a);
    assert!(!a.line_tram(line) && cars_needed(&a.w)[0] > 0);
    let q = a.rebuild_quote(&edges, &st, 99.0, 4, &[]);
    assert!(q[0] > 0.0 && q[1] as usize == edges.len() && q[2] == 2.0 && q[3] == 0.0, "{q:?} {}", a.issue_kinds());
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&edges, &st, 99.0, 4, &[]), 0, "{}", a.issue_kinds());
    assert!((cash - a.cash() - q[0]).abs() < 1e-6, "the quote includes the trams the line needs: {} {}", cash - a.cash(), q[0]);
    assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == TrackKind::Tram && a.w.net.edge_built[e as usize]));
    assert_eq!(live(&a), edges);
    for (i, &n) in st.iter().enumerate() {
        let s = a.w.net.station_data(n).unwrap();
        assert_eq!((s.platform, s.name.as_str(), s.built), (80, ["S0", "S1"][i], true));
    }
    assert!(a.line_tram(line));
    assert_eq!(a.line_stops(line), st);
    let l = line as usize;
    assert_eq!(a.w.net.line_stand_s(line), (DEFAULT_DWELL_S, 120.0));
    assert!(a.w.svc.lines[l].running && !a.w.net.line_broken[l]);
    assert!(cars_needed(&a.w)[4] > 0 && cars_needed(&a.w)[0] == 0 && a.fleets()[4] >= cars_needed(&a.w)[4]);
    // and back to rail: a tram stop's 80 m is long enough for a train
    assert_eq!(a.rebuild_pieces(&edges, &st, 99.0, 1, &[]), 0, "{}", a.issue_kinds());
    assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == TrackKind::Regular));
    assert!(!a.line_tram(line) && a.w.svc.lines[l].running);
    assert_eq!(a.w.net.line_stand_s(line), (30.0, 180.0));
    assert!(st.iter().all(|&n| a.w.net.platform_len(n) == 80));

    // part of a run
    let (mut a, st, line) = run_with_joints();
    let edges = live(&a);
    let middle = piece_at(&a, 4000.0, 0.0);
    let q = a.rebuild_quote(&[middle], &[], 99.0, 4, &[]);
    assert_eq!((q[1], q[3]), (0.0, 1.0), "{q:?}");
    assert!(a.issue_kinds().contains("TramTrack"), "{}", a.issue_kinds());
    assert_eq!(a.rebuild_pieces(&[middle], &[], 99.0, 4, &[]), 1);
    assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == TrackKind::Regular));

    let part = vec![a.w.net.anchor_of(st[0]).unwrap().0];
    let q = a.rebuild_quote(&part, &st[..1], 99.0, 4, &[]);
    assert_eq!((q[1], q[3]), (1.0, 0.0), "{q:?} {}", a.issue_kinds());
    assert_eq!(a.issue_kinds(), "");
    assert_eq!(a.rebuild_pieces(&part, &st[..1], 99.0, 4, &[]), 0, "{}", a.issue_kinds());
    assert!(edges.iter().all(|&e| (a.w.net.edge_kind[e as usize] == TrackKind::Tram) == part.contains(&e)));
    assert!(a.w.net.tram_stop(st[0]) && !a.w.net.tram_stop(st[1]));
    assert_eq!((a.w.net.platform_len(st[0]), a.w.net.platform_len(st[1])), (80, 200));
    assert!(a.line_tram(line));
    let l = line as usize;
    assert_eq!(a.w.net.line_stand_s(line), (DEFAULT_DWELL_S, 120.0));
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
    let q = a.rebuild_quote(&edges, &[], 99.0, 1, &[]);
    assert_eq!((q[1], q[3], q[4]), (1.0, 1.0, curve as f64), "{q:?} {}", a.issue_kinds());
    assert!(a.issue_kinds().contains("RadiusTooSmall"), "{}", a.issue_kinds());
    assert_eq!(a.issue_kinds(), "Geom:RadiusTooSmall");
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 1, &[]), 0, "{}", a.issue_kinds());
    assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == if e == curve { TrackKind::Tram } else { TrackKind::Regular }));

    // blueprint switches between regular, high speed and tram
    let mut a = api();
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let st = stations_at(&mut a, &[1000.0, 7000.0]);
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 0, 0, "Test".into()), 0, "{}", a.issues());
    let edges = live(&a);
    let kinds = |a: &TrackApi, k: TrackKind| edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == k);
    let cash = a.cash();

    // rail to tram: stations cut to 80 m, the line a tram line with the tram dwell, nothing paid
    assert_eq!(a.set_edges_kind(&edges, 4, &[]), 0, "{}", a.issue_kinds());
    assert_eq!(a.last_skipped(), 0);
    assert!(kinds(&a, TrackKind::Tram));
    assert!(st.iter().all(|&n| a.w.net.platform_len(n) == 80 && !a.w.net.station_built(n)));
    assert!(a.line_tram(line));
    assert_eq!(a.w.net.line_stand_s(line), (DEFAULT_DWELL_S, 120.0));
    assert_eq!(a.cash(), cash);
    // already tram: nothing to do
    assert_eq!(a.set_edges_kind(&edges, 4, &[]), 1);

    // tram to high speed and back to tram
    assert_eq!(a.set_edges_kind(&edges, 2, &[]), 0, "{}", a.issue_kinds());
    assert!(kinds(&a, TrackKind::HighSpeed) && !a.line_tram(line));
    assert_eq!(a.set_edges_kind(&edges, 4, &[]), 0, "{}", a.issue_kinds());
    assert!(kinds(&a, TrackKind::Tram) && a.line_tram(line));

    // the whole run goes to regular in one go, and one undo reverts it
    assert_eq!(a.set_edges_kind(&edges, 1, &[]), 0, "{}", a.issue_kinds());
    assert!(kinds(&a, TrackKind::Regular) && !a.line_tram(line));
    a.undo();
    assert!(kinds(&a, TrackKind::Tram) && a.line_tram(line));

    // a high-speed line and a Metro line with one stop
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let st = stations_at(&mut a, &[1000.0, 7000.0]);
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 0, 0, "Test".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_type(line, TrainType::HighSpeed as u8), 0, "{}", a.issues());
    let one = a.new_line_id();
    assert_eq!(a.set_line_with_trains(one, &st[..1], 2, 1, 0, 0, 0, "One".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_type(one, TrainType::Metro as u8), 0, "{}", a.issues());
    assert_eq!(a.set_line_cars(line, 8), 0, "{}", a.issues());
    let edges = live(&a);
    let now = |a: &TrackApi| (edges.iter().map(|&e| a.w.net.edge_kind[e as usize]).collect::<Vec<_>>(), [line, one].map(|l| a.w.net.line_data(l)));
    let before = now(&a);
    assert_eq!(a.set_edges_kind(&edges, 4, &[]), 0, "{}", a.issue_kinds());
    for l in [line, one] {
        assert_eq!((a.w.net.line_pick[l as usize], a.w.net.line_type(l)), (TrainType::Tram, TrainType::Tram));
    }
    assert_eq!(a.w.net.line_cars[line as usize], 2, "a tram of 8 cars is too long");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(now(&a), before);

    // two joined stations on two double tracks: a line that stands on the second track's platforms, the first's listed
    let mut a = api();
    a.set_cash(1e6);
    let y = -14.0 * a.w.net.k_at(0.0);
    let ends = |y: f64| [0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 6000.0, y, 0.0];
    assert_eq!(a.add_route(&ends(0.0), &[], 2, false), 0, "{}", a.issues());
    let first = live(&a)[0];
    a.set_route_beside(first, first);
    assert_eq!(a.add_route(&ends(y), &[], 2, false), 0, "{}", a.issues());
    a.set_route_beside(u32::MAX, u32::MAX);
    let [listed, stood] = [0.0, y].map(|y| [800.0, 5200.0].map(|x| {
        let e = crate::track::wasm::test_util::scenes::piece_near(&a, x, y);
        assert_eq!(a.add_station_as(3, e, x, y, 200, format!("{x} {y}"), 0, 2, x, y), 0, "{}", a.issues());
        a.last_stations()[0]
    }));
    for i in 0..2 {
        assert_eq!(a.w.net.station_of(listed[i]), a.w.net.station_of(stood[i]), "one joined station");
    }
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &stood, 2, 1, 0, 0, 0, "Joined".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mut d = a.w.net.line_data(line).unwrap();
    d.circuit.update_runs(&a.w.net, |runs| for s in runs.iter_mut().flatten() {
        s.serves = listed[(s.node == stood[1]) as usize];
    });
    d.sync_stops(&a.w.net);
    a.w.apply_and_derive(Op::Line { id: line, data: Some(d) }).unwrap_or_else(|i| panic!("{i:?}"));
    let edges: Vec<u32> = live(&a).into_iter().filter(|&e| e != first).collect();
    let now = |a: &TrackApi| {
        let on = a.w.net.line_runs(line).iter().flatten().all(|s| stood.contains(&s.node));
        (a.line_stops(line), on, a.w.net.line_type(line), a.w.net.line_broken[line as usize])
    };
    assert_eq!(now(&a), (listed.to_vec(), true, TrainType::Train, false));
    for (to, kind, runs) in [(4, TrackKind::Tram, TrainType::Tram), (1, TrackKind::Regular, TrainType::Train)] {
        assert_eq!(a.rebuild_pieces(&edges, &stood, 99.0, to, &[]), 0, "{}", a.issue_kinds());
        assert!(edges.iter().all(|&e| a.w.net.edge_kind[e as usize] == kind));
        assert_eq!(now(&a), (listed.to_vec(), true, runs, false));
    }

    // the same line without a route: a train line once its tram platforms are on any other track
    for to in [TrackKind::Regular, TrackKind::Monorail] {
        assert_eq!(a.rebuild_pieces(&edges, &stood, 99.0, TrackKind::Tram as i32 + 1, &[]), 0, "{}", a.issue_kinds());
        let d = a.w.net.line_data(line).unwrap();
        let d = crate::track::net::LineData { path: vec![], back: None, pick: TrainType::Tram, ..d };
        a.w.apply_and_derive(Op::Line { id: line, data: Some(d) }).unwrap_or_else(|i| panic!("{i:?}"));
        assert_eq!(now(&a), (listed.to_vec(), true, TrainType::Tram, true));
        assert!(a.w.net.line_path(line).is_empty() && !a.w.net.line_runs(line)[0].is_empty());
        assert_eq!(a.rebuild_pieces(&edges, &stood, 99.0, to as i32 + 1, &[]), 0, "{to:?}: {}", a.issue_kinds());
        assert_eq!((now(&a).0, now(&a).1, now(&a).2), (listed.to_vec(), true, TrainType::Train), "{to:?}");
    }
}

/// T-5603 / T-5773, on the `double_line` scene: a built piece B, high speed beside regular track, under Mid's 240 m
/// platform across a joint, rebuilt as regular. B stays a separate piece (nothing joins for a station), and the quote
/// and charge are B's own price (and Mid's, where it stands on B) and that of the trains the line needs on the slower
/// track: with Mid on its neighbour (B from 1600 to 1700 m) and on B (from 1400 to 1600 m).
#[test]
fn t5603_a_rebuild_under_a_platform_pays_for_the_piece_rebuilt() {
    use crate::track::wasm::test_util::scenes::{double_line, piece_near};
    let mut bought = false;
    for (cuts, on_b) in [([1600.0, 1700.0], false), ([1400.0, 1600.0], true)] {
        let s = double_line();
        let mut a = s.a;
        a.set_cash(1e6);
        for x in cuts {
            assert_eq!(a.add_point(piece_near(&a, x, 0.0), x, 0.0), 0, "{}", a.issues());
        }
        let b = piece_near(&a, (cuts[0] + cuts[1]) / 2.0, 0.0);
        assert_eq!(a.rebuild_pieces(&[b], &[], 99.0, 2, &[]), 0, "{}", a.issue_kinds());
        // (unchecked, as an old save can hold it: today a platform is refused across a joint between track types)
        let mut st = a.w.net.station_data(s.mid).expect("Mid");
        st.platform = 240;
        a.w.apply_and_derive(Op::Station { node: s.mid, data: Some(st) }).unwrap_or_else(|i| panic!("{i:?}"));
        a.reset_kept();
        assert_eq!(a.w.net.anchor_of(s.mid).map(|x| x.0 == b), Some(on_b), "Mid on B: {on_b}");
        let pieces = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect::<Vec<u32>>();
        let others: f64 = pieces(&a).into_iter().filter(|&e| e != b).map(|e| a.w.net.edge_cost[e as usize]).sum();
        let before = pieces(&a).len();
        let q = a.rebuild_quote(&[b], &[], 99.0, 1, &[]);
        assert_eq!((q[1], q[3]), (1.0, 0.0), "B alone changed, nothing refused: {q:?} {}", a.issue_kinds());
        assert_eq!(q[2], on_b as u8 as f64, "Mid charged only where it stands on B: {q:?}");
        let looks = a.rebuild_quote_looks();
        assert_eq!((looks.len(), looks[0], looks[1]), (5, b as f64, TrackKind::Regular as u8 as f64), "B looks regular in the preview: {looks:?}");
        let cash = a.cash();
        assert_eq!(a.rebuild_pieces(&[b], &[], 99.0, 1, &[]), 0, "{}", a.issue_kinds());
        assert_eq!(pieces(&a).len(), before, "Mid on B {on_b}: the rebuild keeps B separate under the platform");
        let net = &a.w.net;
        let track = pieces(&a).into_iter().map(|e| net.edge_cost[e as usize]).sum::<f64>() - others;
        let own = track + if on_b { net.station_build_price(s.mid) } else { 0.0 };
        let trains = a.last_train_charge();
        assert!((q[0] - own - trains).abs() < 1e-6, "Mid on B {on_b}: quoted {} for B's own {own} and trains {trains}", q[0]);
        let paid = cash - a.cash();
        assert!((paid - q[0]).abs() < 1e-9, "Mid on B {on_b}: charged {paid} quoted {}", q[0]);
        bought |= trains > 0.0;
    }
    assert!(bought, "premise: the line needs more trains on the slower track");
}
