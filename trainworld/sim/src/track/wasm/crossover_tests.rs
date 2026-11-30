//! T-3974: crossovers drawn as single track.

use super::*;

fn api() -> TrackApi {
    TrackApi::new(-73.985, 40.758, true)
}

/// T-3974 step 0: an old crossover (T-338's tool, between a quad's two pairs, at x 2000 of a quad 0..4000, stations on the
/// local pair at 500 and the express pair at 3500, everything constructed) saved 11-30 before crossovers became single
/// track. The line from the local pair to the express pair runs over one diagonal; old crossovers load as plain
/// pieces with a 50 km/h limit (stage 2) and its trip figures stay these.
#[test]
fn old_crossover_keeps_its_figures() {
    let mut a = api();
    assert!(a.load(include_bytes!("old_crossover.save")));
    let id = (0..a.w.net.line_count() as u32).find(|&l| a.w.net.line_ok(l)).unwrap();
    let path = a.line_path(id);
    assert_eq!(path.len(), 3, "{path:?}");
    let diag = path[1] >> 1;
    // stage 2: the diagonal is a plain piece held to 50 km/h, and nothing of the old flag is kept
    assert_eq!(a.w.net.edge_limit[diag as usize], 50);
    assert!(a.w.net.loaded_crossovers.is_empty());
    assert!((a.w.net.edge_time[diag as usize] - 8.665577164823741).abs() < 1e-9, "{}", a.w.net.edge_time[diag as usize]);
    let ls = &a.w.svc.lines[id as usize];
    assert!((ls.round_trip[0] - 670.9852681254096).abs() < 1e-6, "{:?}", ls.round_trip);
    assert_eq!(format!("{:?}", ls.trains), "[6, 0, 0, 4, 2]");
    // saved and loaded again it is the same (the limit is saved as any piece's)
    let mut b = api();
    assert!(b.load(&a.save()));
    let (lb, db) = (id, b.line_path(id)[1] >> 1);
    assert_eq!(b.w.net.edge_limit[db as usize], 50);
    assert!((b.w.net.edge_time[db as usize] - 8.665577164823741).abs() < 1e-9);
    assert!((b.w.svc.lines[lb as usize].round_trip[0] - 670.9852681254096).abs() < 1e-6);
}

fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}
fn on(e: u32, x: f64, y: f64) -> [f64; 5] {
    [2.0, e as f64, x, y, 0.0]
}
fn node_near(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize]);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}

/// A straight double (0, 0) to (4000, 0), both tracks running both ways, and single track drawn on it from the track
/// under `from` to the track under `to` (slot 0 is the north one, at y 2), the pointer's join points there. Returns
/// the API and the single.
fn crossover(from: (f64, f64), to: (f64, f64)) -> (TrackApi, u32) {
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    a.set_route_join(&[from.0, from.1, to.0, to.1]);
    assert_eq!(a.add_route(&[on(e, from.0, from.1), on(e, to.0, to.1)].concat(), &[], 1, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let single = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).unwrap();
    (a, single)
}

/// Node `n`'s moves, each end as (piece, slot), sorted.
fn moves(a: &TrackApi, n: u32) -> Vec<((u32, usize), (u32, usize))> {
    let net = &a.w.net;
    let (nt, p) = (net.node_compiled(n), &net.node_ports[n as usize]);
    let at = |x: u8| {
        let y = &nt.ends[x as usize];
        let e = p.end[y.port as usize] >> 1;
        let key = net.track(y.track).key;
        (e, net.edge_recs[e as usize].recs().iter().position(|r| r.key == key).unwrap())
    };
    let mut v: Vec<_> = nt.moves.iter().map(|&(x, y)| (at(x), at(y))).collect();
    v.sort();
    v
}

/// The single's two nodes, the west one first.
fn nodes_of(a: &TrackApi, single: u32) -> (u32, u32) {
    let net = &a.w.net;
    let (p, q) = (net.edge_a[single as usize], net.edge_b[single as usize]);
    if net.node_x[p as usize] < net.node_x[q as usize] { (p, q) } else { (q, p) }
}

/// Both ways between each pair, sorted.
fn both(pairs: &[((u32, usize), (u32, usize))]) -> Vec<((u32, usize), (u32, usize))> {
    let mut v: Vec<_> = pairs.iter().flat_map(|&(x, y)| [(x, y), (y, x)]).collect();
    v.sort();
    v
}

/// The two-track piece ending at node `n` on its west side (`west`) or east side.
fn half_at(a: &TrackApi, n: u32, west: bool) -> u32 {
    let net = &a.w.net;
    let x = net.node_x[n as usize];
    let mid = |e: u32| (net.node_x[net.edge_a[e as usize] as usize] + net.node_x[net.edge_b[e as usize] as usize]) / 2.0;
    net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).find(|&e| net.edge_tracks[e as usize] == 2 && (mid(e) < x) == west).unwrap()
}

/// T-3974: single track drawn from one track of a double to the other, both ends inside the piece, is a crossover in
/// either drawing direction: at the west node the north track runs on into it and onto itself, at the east node it
/// runs onto the south track, every other track carries on onto its own, and its ends lie on those tracks (no
/// crossing at either node).
#[test]
fn drawn_crossover_joins_the_tracks_it_was_drawn_from() {
    for (from, to) in [((1500.0, 2.0), (1700.0, -2.0)), ((1700.0, -2.0), (1500.0, 2.0))] {
        let (a, single) = crossover(from, to);
        let (n1, n2) = nodes_of(&a, single);
        let (w, mid, e) = (half_at(&a, n1, true), half_at(&a, n1, false), half_at(&a, n2, false));
        assert_eq!(half_at(&a, n2, true), mid);
        let net = &a.w.net;
        assert_eq!([net.edge_a[single as usize], net.edge_b[single as usize]], if from.0 < to.0 { [n1, n2] } else { [n2, n1] });
        assert_eq!(moves(&a, n1), both(&[((w, 0), (mid, 0)), ((w, 0), (single, 0)), ((w, 1), (mid, 1))]), "{from:?}: west node");
        assert_eq!(moves(&a, n2), both(&[((mid, 0), (e, 0)), ((mid, 1), (e, 1)), ((single, 0), (e, 1))]), "{from:?}: east node");
        for (n, other, slot) in [(n1, w, 0), (n2, e, 1)] {
            let (nt, p) = (net.node_compiled(n), &net.node_ports[n as usize]);
            let pos = |piece: u32, s: usize| {
                let key = net.edge_recs[piece as usize].recs()[s].key;
                nt.ends.iter().find(|x| p.end[x.port as usize] >> 1 == piece && net.track(x.track).key == key).unwrap().pos
            };
            assert!((pos(single, 0) - pos(other, slot)).abs() < 1e-4, "{from:?}: the single's end on its track");
            assert!((pos(mid, slot) - pos(other, slot)).abs() < 1e-4, "{from:?}: the middle half in line");
            assert!(!crate::track::capacity::junction_crosses(net, n), "{from:?}: no crossing at {n}");
        }
    }
}

/// T-3974: a crossover runs between its two clicks, each end where it was clicked, in either drawing direction. Its speed is
/// its S's, the track's own where the S allows it (200 m on 4 m across: 160 km/h), lower where it is shorter (60 m). A load times
/// it the same.
#[test]
fn drawn_crossover_runs_between_its_clicks() {
    for (from, to) in [((1500.0, 2.0), (1700.0, -2.0)), ((1700.0, -2.0), (1500.0, 2.0)), ((1500.0, 2.0), (1560.0, -2.0)), ((1560.0, -2.0), (1500.0, 2.0))] {
        let (a, single) = crossover(from, to);
        let net = &a.w.net;
        let (n1, n2) = nodes_of(&a, single);
        let (lo, hi) = (from.0.min(to.0), from.0.max(to.0));
        assert!((net.node_x[n1 as usize] - lo).abs() < 0.1 && (net.node_x[n2 as usize] - hi).abs() < 0.1, "{from:?} to {to:?}: nodes at {} and {}", net.node_x[n1 as usize], net.node_x[n2 as usize]);
        let want = geom::curve_speed(geom::s_radius(hi - lo, 4.0)).min(160.0 / 3.6) * 3.6;
        let kmh = net.v_cap(single) * 3.6;
        assert!((kmh - want).abs() < 0.5, "{from:?} to {to:?}: {kmh} km/h, wanted {want}");
        assert_eq!(hi - lo > 100.0, kmh > 159.0, "{kmh} km/h over {} m", hi - lo);
        let time = net.edge_time[single as usize];
        let mut b = api();
        assert!(b.load(&crate::track::save::encode(&a.w.net)));
        let net = &b.w.net;
        let s = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).unwrap();
        assert!((net.edge_time[s as usize] - time).abs() < 1e-9, "{} after a load, {time} drawn", net.edge_time[s as usize]);
    }
}

/// T-3974: the ghost draws the S the clicks will lay: four vertices from the first click's track to the other's, the two
/// curves read at the S's speed (the track's where it allows, lower on a short one).
#[test]
fn the_ghost_draws_the_s_and_its_speed() {
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    for (len, kmh) in [(200.0, 160.0), (60.0, geom::curve_speed(geom::s_radius(60.0, 4.0)) * 3.6)] {
        a.set_route_join(&[1500.0, 2.0, 1500.0 + len, -2.0]);
        let out = a.preview_route(&[on(e, 1500.0, 2.0), on(e, 1500.0 + len, -2.0)].concat(), &[], 1, false);
        assert_eq!((out[0], out[3]), (1.0, 4.0), "{}", a.issues());
        let row = |i: usize| &out[5 + 4 * i..9 + 4 * i];
        assert!((out[2] - len).abs() < 1.0, "{} m, wanted {len}", out[2]);
        assert!((row(0)[0] - 1500.0).abs() < 0.1 && (row(0)[1] - 2.0).abs() < 0.1, "{:?}", row(0));
        assert!((row(3)[0] - (1500.0 + len)).abs() < 0.5 && (row(3)[1] + 2.0).abs() < 0.1, "{:?}", row(3));
        for i in [1, 2] {
            assert!((row(i)[3] - kmh).abs() < 1.5, "{} km/h at the curve {i}, wanted {kmh}", row(i)[3]);
        }
        assert_eq!(a.preview_render_speeds().iter().map(|v| v.round() as i32).max(), Some(kmh.round() as i32));
    }
}

/// T-3974: a crossover shorter than the 40 km/h S (about 42 m) is refused as no room for it, one with an end within 5 m of the
/// piece's end as a split point;
/// one just longer than the 40 km/h S is drawn, at about that speed.
#[test]
fn drawn_crossover_is_refused_where_it_cannot_be_laid() {
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    for (x0, x1, why) in [(1500.0, 1520.0, "NoRoomForCrossover"), (1500.0, 1540.0, "NoRoomForCrossover"), (3950.0, 3996.0, "SplitPoint"), (1.0, 60.0, "SplitPoint")] {
        a.set_route_join(&[x0, 2.0, x1, -2.0]);
        assert_ne!(a.add_route(&[on(e, x0, 2.0), on(e, x1, -2.0)].concat(), &[], 1, false), 0, "{x0} to {x1}");
        assert!(a.issues().contains(why), "{x0} to {x1}: {}", a.issues());
    }
    let (b, single) = crossover((3950.0, 2.0), (3994.0, -2.0));
    let kmh = b.w.net.v_cap(single) * 3.6;
    assert!(kmh > 40.0 && kmh < 45.0, "{kmh} km/h");
}

/// T-3974: with the middle half running west on both tracks, a line between stations either side of it runs
/// eastbound over the crossover (the north track onto the south one), westbound along the middle half.
#[test]
fn drawn_crossover_carries_a_line_across() {
    let (mut a, single) = crossover((1500.0, 2.0), (1700.0, -2.0));
    let (n1, n2) = nodes_of(&a, single);
    let mid = half_at(&a, n1, false);
    let mut d = a.w.net.edge_data(mid).unwrap();
    for r in d.tracks.recs_mut() {
        r.way = 2;
    }
    assert_eq!(a.run(Op::Edge { id: mid, data: Some(d) }), 0, "{}", a.issues());
    let mut stops = vec![];
    for (x, west) in [(300.0, true), (3700.0, false)] {
        let e = half_at(&a, if west { n1 } else { n2 }, west);
        assert_eq!(a.add_station(2, e, x, 0.0, 120, "S".into()), 0, "{}", a.issues());
        stops.push(node_near(&a, x));
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    let path = a.line_path(l);
    assert_eq!(path.iter().filter(|&&p| p >> 1 == single).count(), 1, "{path:?}");
}

/// T-3974: removing the crossover leaves both nodes plain joints, the halves' links gone (each track carries on onto
/// its own there as before); undo brings them back.
#[test]
fn removing_a_drawn_crossover_clears_its_links() {
    let (mut a, single) = crossover((1500.0, 2.0), (1700.0, -2.0));
    let (n1, n2) = nodes_of(&a, single);
    let (w, mid, e) = (half_at(&a, n1, true), half_at(&a, n1, false), half_at(&a, n2, false));
    let links = |a: &TrackApi| [w, mid, e].iter().flat_map(|&q| a.w.net.edge_recs[q as usize].recs().to_vec()).filter(|r| r.join.iter().any(|j| j.is_link())).count();
    assert_eq!(links(&a), 6);
    assert_eq!(a.delete_edge(single), 0, "{}", a.issues());
    assert_eq!(links(&a), 0);
    assert_eq!(moves(&a, n1), both(&[((w, 0), (mid, 0)), ((w, 1), (mid, 1))]));
    assert_eq!(moves(&a, n2), both(&[((mid, 0), (e, 0)), ((mid, 1), (e, 1))]));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(links(&a), 6);
    assert_eq!(moves(&a, n1), both(&[((w, 0), (mid, 0)), ((w, 0), (single, 0)), ((w, 1), (mid, 1))]));
}

/// All live single-track pieces in `a`.
fn singles(a: &TrackApi) -> Vec<u32> {
    let net = &a.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect()
}

/// T-4798 stage 1: stop edits on double track lay a blueprint turnback crossover on the arrival side of each terminus
/// at the highest speed that fits (160 km/h on regular track, ~169 m), a second line reuses them without duplicating,
/// and `construct_line` builds them with the line.
#[test]
fn t4798_double_terminus_lays_arrival_side_crossover_and_reuses_it() {
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L1".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l1));
    let xs = singles(&a);
    assert_eq!(xs.len(), 2, "one turnback crossover per terminus: {xs:?}");
    for &s in &xs {
        assert!(!a.w.net.edge_built[s as usize], "turnback crossover starts in the blueprint");
        let (n1, n2) = nodes_of(&a, s);
        let (x1, x2) = (a.w.net.node_x[n1 as usize], a.w.net.node_x[n2 as usize]);
        // Both lie on the arrival side (between 800 and 3200), at full 160 km/h S length (~169 m)
        assert!(x1 > 800.0 && x2 < 3200.0, "arrival side: {x1}..{x2}");
        assert!(a.w.net.v_cap(s) * 3.6 > 159.0, "full track speed: {} km/h", a.w.net.v_cap(s) * 3.6);
    }
    // Second line between the same termini reuses both crossovers
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L2".into()), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "existing crossovers reused");
    // Construct line builds the turnback crossovers with it
    assert_eq!(a.construct_line(l1), 0, "{}", a.issues());
    assert!(xs.iter().all(|&s| a.w.net.edge_built[s as usize]), "crossovers constructed with the line");
}

/// T-4798 stage 1: when the arrival side has no room (another station too close), the turnback crossover is placed on
/// the far side of the terminus instead.
#[test]
fn t4798_far_side_used_when_arrival_side_blocked() {
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    // Platforms at 1800 and 1960 (reach 60 m + 20 m clear each -> 160 m between centres, 0 m free between them)
    assert_eq!(a.add_station(3, e, 1800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 1960.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 1800.0), node_near(&a, 1960.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    let xs = singles(&a);
    assert_eq!(xs.len(), 2, "far-side crossovers laid: {xs:?}");
    let mids: Vec<f64> = xs.iter().map(|&s| {
        let (n1, n2) = nodes_of(&a, s);
        (a.w.net.node_x[n1 as usize] + a.w.net.node_x[n2 as usize]) / 2.0
    }).collect();
    assert!(mids.iter().any(|&x| x < 1800.0) && mids.iter().any(|&x| x > 1960.0), "both on far sides: {mids:?}");
}

/// T-4798 stage 1: where neither side has room for even a 40 km/h S, no crossover is laid and the line turns back
/// cleanly via the internal turn.
#[test]
fn t4798_tight_spot_falls_back_cleanly() {
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(400.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 120.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 280.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 120.0), node_near(&a, 280.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    assert!(singles(&a).is_empty(), "no room for any crossover");
}

/// T-4798 stage 1: at a buffer-stop terminus, the stop edit lays a blueprint crossover on the arrival side, sets the
/// stretch between the crossover and the buffer stop to run both ways, pins the node station to slots, and one Undo
/// removes both the line and the crossovers and restores the unsplit piece.
#[test]
fn t4798_buffer_stop_terminus_sets_stretch_two_way_and_undoes() {
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let end_e = node_near(&a, 4000.0);
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(1, end_e, 4000.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let w = node_near(&a, 800.0);
    let edges_before: usize = (0..a.w.net.edge_count() as u32).filter(|&q| a.w.net.edge_ok(q)).count();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, end_e], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    assert_eq!(singles(&a).len(), 2, "crossovers at both termini");
    // The stretch ending at the buffer stop `end_e` has its arriving track set two-way (way == 3) and `end_e` pinned
    let buf_edge = a.w.net.node_ports[end_e as usize].ends()[0] >> 1;
    assert!(a.w.net.slot_ways(buf_edge).contains(&3), "buffer-stop stretch two-way: {:?}", a.w.net.slot_ways(buf_edge));
    assert!(a.w.net.by_track(end_e), "buffer-stop node station pinned to slots");
    // One undo reverts both the line and both crossovers
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.w.net.line_ok(l), "line undone");
    assert!(singles(&a).is_empty(), "crossovers undone");
    let edges_after: usize = (0..a.w.net.edge_count() as u32).filter(|&q| a.w.net.edge_ok(q)).count();
    assert_eq!(edges_after, edges_before, "piece restored unsplit");
}

/// T-4798 stage 1: on a 4-track piece, turnback crossovers are two-way and never flip the 4-track bundle's ways
/// (`line_pairs_ok` stays true); generalized `plan_crossover` also lays a crossover between non-adjacent slots (0 to 3).
#[test]
fn t4798_quad_terminus_crosses_tracks_and_keeps_bundle_ways() {
    use super::draw::TEMPLATE_SIDE;
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let mut stops = vec![];
    for (x, name) in [(500.0, "W"), (2000.0, "M"), (3500.0, "E")] {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, name.into(), TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", a.issues());
        stops.push(node_near(&a, x));
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 30.0, 180.0, 0, 0, "Q".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    assert_eq!(singles(&a).len(), 2, "turnback crossovers at both ends of quad");
    assert!(a.line_pairs_ok(l), "bundle ways untouched: {:?}", a.w.net.twin_plan(l).err());
    // Non-adjacent slots (0 to 3, 12 m apart) on a 4-track piece via generalized `plan_crossover`
    let mid = (0..a.w.net.edge_count() as u32)
        .filter(|&q| a.w.net.edge_ok(q) && a.w.net.edge_recs[q as usize].n() == 4)
        .max_by(|&p, &q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize]))
        .unwrap();
    let len = a.w.net.edge_len[mid as usize];
    let spot = a.spot_on_piece(mid, (0.0, len), [0, 3], false, None).expect("free spot for 0->3 crossover");
    let plan = a.plan_crossover(mid, spot, [0, 3], 3, false).expect("0->3 crossover planned");
    assert_eq!(a.run(Op::Batch(plan.ops)), 0, "{}", a.issues());
    assert!(a.w.net.edge_ok(plan.single));
    assert!(a.w.net.v_cap(plan.single) * 3.6 >= 40.0);
}

/// T-4798 stage 1 (T-4831 g4): crossovers stay clear of an island station's spread S + 20 m, both for drawn crossovers
/// (refused as `NoRoomForCrossover`) and for auto-placed turnback crossovers.
#[test]
fn t4798_spread_clear_on_drawn_and_turnback_crossovers() {
    use super::draw::TEMPLATE_ISLAND;
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station_as(3, e, 800.0, 0.0, 120, "W".into(), TEMPLATE_ISLAND, 2, 800.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e, 3200.0, 0.0, 120, "E".into(), TEMPLATE_ISLAND, 2, 3200.0, 0.0), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
    let w_pushes = a.w.net.station_spread(w).unwrap();
    let e_pushes = a.w.net.station_spread(es).unwrap();
    assert!(!w_pushes.is_empty() && !e_pushes.is_empty(), "islands spread the double");
    let spread_end = w_pushes[0].s[1] + w_pushes[0].l[1];
    // Drawn crossover overlapping the spread's S + 20 m is refused
    a.set_route_join(&[spread_end - 10.0, 2.0, spread_end + 170.0, -2.0]);
    assert_ne!(a.add_route(&[on(e, spread_end - 10.0, 2.0), on(e, spread_end + 170.0, -2.0)].concat(), &[], 1, false), 0);
    assert!(a.issues().contains("NoRoomForCrossover"), "{}", a.issues());
    // Turnback crossover at the island station is placed past the spread's S + 20 m (if within 200 m of platform end)
    // or falls back cleanly without breaking the spread
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    assert!(a.w.net.station_spread(w).is_ok() && a.w.net.station_spread(es).is_ok(), "spreads intact");
    for s in singles(&a) {
        let (n1, n2) = nodes_of(&a, s);
        let (x1, x2) = (a.w.net.node_x[n1 as usize], a.w.net.node_x[n2 as usize]);
        for p in w_pushes.iter().chain(e_pushes.iter()) {
            assert!(
                x1 >= p.s[1] + p.l[1] + 19.0 || x2 <= p.s[0] - p.l[0] - 19.0,
                "clear of spread: {x1}..{x2} vs {}..{}",
                p.s[0] - p.l[0],
                p.s[1] + p.l[1]
            );
        }
    }
}

/// T-4798 stage 1: a stop edit on constructed double track never charges construction or refuses for money
/// (even at zero or negative cash), while still laying blueprint turnback crossovers.
#[test]
fn t4798_constructed_stop_edit_is_free_even_at_zero_cash() {
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 2000.0, 0.0, 120, "M".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (w, m, es) = (node_near(&a, 800.0), node_near(&a, 2000.0), node_near(&a, 3200.0));
    a.set_cash(-100.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, m], 0, 0, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!((a.cash() - (-100.0)).abs() < 1e-9, "no construction charge: {}", a.cash());
    assert_eq!(singles(&a).len(), 2, "blueprint crossovers laid on constructed track");
    assert!(singles(&a).iter().all(|&s| !a.w.net.edge_built[s as usize]));
    // Extending the line on constructed track at negative cash is also free and cleans up M's old crossover
    assert_eq!(a.add_stop(l, es), 0, "{}", a.issues());
    assert!((a.cash() - (-100.0)).abs() < 1e-9, "still no construction charge: {}", a.cash());
    assert_eq!(singles(&a).len(), 2, "old M crossover removed, new E crossover laid");
}

/// T-4798 stage 1: when a line's terminus moves (extending stop by stop, shortening, or deleting the line), old
/// unused blueprint turnback crossovers are removed and their split halves rejoined into one piece; Undo restores them.
#[test]
fn t4798_old_turnbacks_removed_and_rejoined_when_terminus_moves() {
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(5000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 2500.0, 0.0, 120, "M".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 4200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, m, es) = (node_near(&a, 800.0), node_near(&a, 2500.0), node_near(&a, 4200.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, m], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "W and M crossovers");
    // Extend to E: M is no longer a terminus, so its blueprint crossover is removed and E gets one
    assert_eq!(a.add_stop(l, es), 0, "{}", a.issues());
    let xs = singles(&a);
    assert_eq!(xs.len(), 2, "only W and E crossovers remain: {xs:?}");
    let mids: Vec<f64> = xs.iter().map(|&s| {
        let (n1, n2) = nodes_of(&a, s);
        (a.w.net.node_x[n1 as usize] + a.w.net.node_x[n2 as usize]) / 2.0
    }).collect();
    assert!(mids.iter().all(|&x| (x - 2500.0).abs() > 400.0), "no crossover left near M: {mids:?}");
    // One undo restores M's crossover and removes E's
    assert_eq!(a.undo(), 0, "{}", a.issues());
    let mids_undo: Vec<f64> = singles(&a).iter().map(|&s| {
        let (n1, n2) = nodes_of(&a, s);
        (a.w.net.node_x[n1 as usize] + a.w.net.node_x[n2 as usize]) / 2.0
    }).collect();
    assert!(mids_undo.iter().any(|&x| (x - 2500.0).abs() < 300.0), "undo restored M crossover: {mids_undo:?}");
    // Re-extend to E, then drop E -> back to [W, M]
    assert_eq!(a.add_stop(l, es), 0, "{}", a.issues());
    assert_eq!(a.drop_stop(l, 2), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "E crossover removed, M crossover laid");
    // Delete the line: both blueprint crossovers removed and track rejoined into a single double piece
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    assert!(singles(&a).is_empty(), "all blueprint turnbacks cleaned up on remove_line");
    let doubles: usize = (0..a.w.net.edge_count() as u32).filter(|&q| a.w.net.edge_ok(q) && a.w.net.edge_tracks[q as usize] == 2).count();
    assert_eq!(doubles, 1, "split halves rejoined into one piece");
}

/// T-4798 stage 1: a crossover still used by another line's terminus, or already constructed, is never auto-removed.
#[test]
fn t4798_shared_and_constructed_crossovers_kept_when_terminus_moves() {
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(5000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 2500.0, 0.0, 120, "M".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 4200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, m, es) = (node_near(&a, 800.0), node_near(&a, 2500.0), node_near(&a, 4200.0));
    let (l1, l2) = (a.new_line_id(), a.new_line_id());
    assert_eq!(a.set_line_with_trains(l1, &[w, m], 4, 2, 0, 30.0, 180.0, 0, 0, "L1".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_with_trains(l2, &[w, m], 4, 2, 0, 30.0, 180.0, 0, 0, "L2".into()), 0, "{}", a.issues());
    // Extend l1 to E: M's crossover must stay because l2 still terminates at M
    assert_eq!(a.add_stop(l1, es), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 3, "W, M (for L2) and E (for L1) crossovers all present");
    // Construct l1 (constructing E's crossover), then drop E from l1: constructed E crossover stays
    assert_eq!(a.construct_line(l1), 0, "{}", a.issues());
    assert_eq!(a.drop_stop(l1, 2), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 3, "constructed E crossover is never auto-removed");
}

/// T-4798 stage 1: dropping a buffer-stop terminus or deleting its line removes the blueprint turnback crossover,
/// restores the buffer-stop stretch back to one-way (and unpins the station), and rejoins the split halves into one
/// piece — on constructed track too; one Undo brings everything back.
#[test]
fn t4798_buffer_stop_cleanup_restores_ways_and_rejoins_piece() {
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let end_e = node_near(&a, 4000.0);
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 2200.0, 0.0, 120, "M".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(1, end_e, 4000.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (w, m) = (node_near(&a, 800.0), node_near(&a, 2200.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, m, end_e], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "W and buffer-stop E crossovers");
    let buf_edge = a.w.net.node_ports[end_e as usize].ends()[0] >> 1;
    assert!(a.w.net.slot_ways(buf_edge).contains(&3), "buffer stretch set two-way");
    assert!(a.w.net.by_track(end_e), "buffer station pinned");
    // Drop the buffer-stop terminus: its blueprint crossover goes, the stretch is restored one-way and rejoined
    assert_eq!(a.drop_stop(l, 2), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "W and M crossovers remain");
    let buf_edge_after = a.w.net.node_ports[end_e as usize].ends()[0] >> 1;
    assert!(!a.w.net.slot_ways(buf_edge_after).contains(&3), "buffer stretch restored one-way: {:?}", a.w.net.slot_ways(buf_edge_after));
    assert!(!a.w.net.by_track(end_e), "buffer station unpinned");
    // One Undo restores the buffer-stop crossover, two-way stretch, and pin
    assert_eq!(a.undo(), 0, "{}", a.issues());
    let buf_edge_undo = a.w.net.node_ports[end_e as usize].ends()[0] >> 1;
    assert!(a.w.net.slot_ways(buf_edge_undo).contains(&3), "undo restored two-way buffer stretch");
    assert!(a.w.net.by_track(end_e), "undo restored buffer station pin");
    // Deleting the line removes both crossovers, restores one-way, and rejoins the entire constructed track into 1 piece
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    assert!(singles(&a).is_empty(), "all blueprint turnbacks removed");
    let doubles: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&q| a.w.net.edge_ok(q) && a.w.net.edge_tracks[q as usize] == 2).collect();
    assert_eq!(doubles.len(), 1, "constructed track rejoined into one unsplit piece: {doubles:?}");
    assert!(!a.w.net.slot_ways(doubles[0]).contains(&3), "rejoined piece is one-way: {:?}", a.w.net.slot_ways(doubles[0]));
    assert!(!a.w.net.by_track(end_e), "buffer station unpinned");
}

/// T-4798 stage 1: a blueprint crossover drawn by the player and set two-way is never auto-deleted when a line's
/// terminus moves away or the line is removed.
#[test]
fn t4798_player_drawn_two_way_crossover_never_auto_deleted() {
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(5000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 2500.0, 0.0, 120, "M".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 4200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, m, es) = (node_near(&a, 800.0), node_near(&a, 2500.0), node_near(&a, 4200.0));
    // Player draws their own blueprint crossover near M and sets it two-way
    a.set_route_join(&[2240.0, 2.0, 2410.0, -2.0]);
    assert_eq!(a.add_route(&[on(e, 2240.0, 2.0), on(e, 2410.0, -2.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let player_xo = singles(&a)[0];
    assert_eq!(a.set_tracks_way(&[player_xo], &[0], &[3]), 0, "{}", a.issues());
    // Line [W, M] reuses the player's crossover at M and auto-lays one at W
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, m], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "W auto-laid + M player-drawn");
    // Extend to E: E gets an auto-laid crossover, and player_xo at M stays
    assert_eq!(a.add_stop(l, es), 0, "{}", a.issues());
    assert!(a.w.net.edge_ok(player_xo), "player's two-way blueprint crossover kept when terminus moves");
    assert_eq!(singles(&a).len(), 3, "W, player M, and E crossovers");
    // Delete line: W and E auto-laid crossovers are removed, player_xo stays
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    assert_eq!(singles(&a), vec![player_xo], "only player's own crossover remains");
}

/// T-4798 stage 1: switching a quad line onto both pairs (`set_line_pairs`) lays blueprint turnback crossovers for
/// its hidden twin, and switching back to one pair removes the twin's unused blueprint crossovers.
#[test]
fn t4798_set_line_pairs_lays_and_cleans_twin_turnbacks() {
    use super::draw::TEMPLATE_SIDE;
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let mut stops = vec![];
    for (x, name) in [(500.0, "W"), (2000.0, "M"), (3500.0, "E")] {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, name.into(), TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", a.issues());
        stops.push(node_near(&a, x));
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 30.0, 180.0, 0, 0, "Q".into()), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "parent pair turnbacks");
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 1, "twin active");
    assert_eq!(singles(&a).len(), 4, "twin pair turnbacks laid too");
    assert_eq!(a.set_line_pairs(l, false), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 0, "twin off");
    assert_eq!(singles(&a).len(), 2, "twin pair turnbacks cleaned up");
}

/// T-4798 stage 1: `swap_stop` (stand-in tap) and `set_stop_pick` lay and clean up turnback crossovers when they
/// change a terminus's node or track.
#[test]
fn t4798_swap_stop_and_set_stop_pick_lay_and_clean_turnbacks() {
    use super::draw::TEMPLATE_SIDE;
    let mut a = api();
    a.auto_turnbacks = true;
    a.set_cash(1e9);
    a.old_quads = true;
    a.set_route_tangent(true);
    // Two parallel double tracks (y=0 and y=QUAD_SPACING*k) meeting at hubs at x=-400 and x=4400
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
    let k = a.w.net.k_at(0.0);
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    let at = |y: f64| *live.iter().min_by(|&&p, &&q| a.w.net.project(p, 2000.0, y).1.total_cmp(&a.w.net.project(q, 2000.0, y).1)).unwrap();
    let (local, express) = (at(0.0), at(QUAD_SPACING * k));
    let mut term = [0u32; 2];
    for (i, (x, far)) in [(-400.0, -1200.0), (4400.0, 5200.0)].into_iter().enumerate() {
        let (nl, ne) = if i == 0 {
            (a.w.net.edge_a[local as usize], a.w.net.edge_a[express as usize])
        } else {
            (a.w.net.edge_b[local as usize], a.w.net.edge_b[express as usize])
        };
        let join = |a: &mut TrackApi, node: u32, to: [f64; 5]| {
            assert_eq!(a.add_route(&[[1.0, node as f64, 0.0, 0.0, 0.0], to].concat(), &[], 2, false), 0, "{}", a.issues());
            a.route_end()
        };
        let hub = join(&mut a, nl, free(x, 0.0));
        let _ = join(&mut a, ne, [1.0, hub as f64, 0.0, 0.0, 0.0]);
        term[i] = join(&mut a, hub, free(far, 0.0));
    }
    assert_eq!(a.add_station(1, term[0], 0.0, 0.0, 120, "T0".into()), 0, "{}", a.issues());
    // Two-node station at x=2000 spanning both pairs (one 2-platform anchor on `local`, one on `express`, same station)
    assert_eq!(a.add_station_as(3, local, 2000.0, 0.0, 120, "Mid".into(), TEMPLATE_SIDE, 4, 2000.0, 4.0 * k), 0, "{}", a.issues());
    let (mut on_local, mut on_express) = (0, 0);
    for m in 0..a.w.net.node_count() as u32 {
        if a.w.net.anchor_of(m).is_some() && a.w.net.station_name(m) == "Mid" {
            if a.w.net.anchor_of(m).unwrap().0 == local { on_local = m } else { on_express = m }
        }
    }
    assert!(on_local != 0 && on_express != 0);
    // Line [T0, on_local]: terminates at `on_local` on the local pair -> crossover near `on_local`
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[term[0], on_local], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let xos_before = singles(&a);
    assert!(xos_before.len() >= 1, "turnback laid at terminus: {xos_before:?}");
    let near_mid = |a: &TrackApi, piece_y: f64| -> usize {
        singles(a).into_iter().filter(|&s| {
            let (n1, n2) = nodes_of(a, s);
            let mx = (a.w.net.node_x[n1 as usize] + a.w.net.node_x[n2 as usize]) / 2.0;
            let my = (a.w.net.node_y[n1 as usize] + a.w.net.node_y[n2 as usize]) / 2.0;
            (mx - 2000.0).abs() < 400.0 && (my - piece_y).abs() < 4.0 * k
        }).count()
    };
    assert_eq!(near_mid(&a, 0.0), 1, "crossover on local pair near Mid");
    assert_eq!(near_mid(&a, QUAD_SPACING * k), 0, "no crossover on express pair yet");
    // Swap stop to `on_express` (stand-in tap): old local crossover cleaned up, express crossover laid
    assert_eq!(a.add_stop(l, on_express), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(l), &[term[0], on_express], "swapped terminus to express node");
    assert_eq!(near_mid(&a, 0.0), 0, "old local crossover cleaned up on swap_stop");
    assert_eq!(near_mid(&a, QUAD_SPACING * k), 1, "new express crossover laid on swap_stop");
    // Now set a pick on `on_express` for the return run to `on_local`:
    // `set_stop_pick` runs through `run_line_turnbacks` without breaking the line or leaving stale turnbacks.
    assert_eq!(a.set_stop_pick(l, on_express, std::f64::consts::PI, on_local), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
}
