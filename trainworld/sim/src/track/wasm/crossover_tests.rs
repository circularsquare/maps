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
