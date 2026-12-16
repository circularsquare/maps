//! T-3974: crossovers drawn as single track.

use crate::track::wasm::test_util::lay_piece;
use super::platpic::PICTURE_ROW;
use super::*;
use crate::track::wasm::test_util::{api_bare as api, free};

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
        let e = p.end[y.port.real(p).unwrap()] >> 1;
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
                nt.ends.iter().find(|x| p.end[x.port.real(p).unwrap()] >> 1 == piece && net.track(x.track).key == key).unwrap().pos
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

/// T-3974 / T-5121: a manually drawn crossover is bounded by the track kind's minimum curve radius (`MIN_RADIUS` = 25 m
/// on regular rail, ~19.6 m for 4 m spacing), not the 40 km/h auto-crossover floor: shorter than that is refused as no
/// room for it, one with an end within 5 m of the piece's end as a split point, and a tight 20 m one is drawn.
#[test]
fn drawn_crossover_is_refused_where_it_cannot_be_laid() {
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    for (x0, x1, why) in [(1500.0, 1515.0, "NoRoomForCrossover"), (3950.0, 3996.0, "SplitPoint"), (1.0, 60.0, "SplitPoint")] {
        a.set_route_join(&[x0, 2.0, x1, -2.0]);
        assert_ne!(a.add_route(&[on(e, x0, 2.0), on(e, x1, -2.0)].concat(), &[], 1, false), 0, "{x0} to {x1}");
        assert!(a.issues().contains(why), "{x0} to {x1}: {}", a.issues());
    }
    let (b, single) = crossover((3950.0, 2.0), (3994.0, -2.0));
    let kmh = b.w.net.v_cap(single) * 3.6;
    assert!(kmh > 40.0 && kmh < 45.0, "{kmh} km/h");
    let (c, tight) = crossover((1500.0, 2.0), (1520.0, -2.0));
    let tight_kmh = c.w.net.v_cap(tight) * 3.6;
    assert!(tight_kmh > 18.5 && tight_kmh < 22.0, "tight 20 m manual crossover: {tight_kmh} km/h");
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
    assert_eq!(a.run(lay_piece(&a.w.net, mid, d)), 0, "{}", a.issues());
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

/// Helper: y-offset (in plane units) of `slot` on a horizontal eastbound `n`-track piece at y = 0.
fn slot_y(a: &TrackApi, n: usize, slot: usize) -> f64 {
    ((n as f64 - 1.0) / 2.0 - slot as f64) * TRACK_PITCH_M * a.w.net.k_at(0.0)
}

/// T-4860: a partway reversal at a switchback station on double track automatically gets a blueprint turnback
/// crossover where room fits (within 200 m of the platform), and removing the line cleans it up.
#[test]
fn t4860_partway_switchback_gets_turnback_crossover() {
    let mut a = api();
    a.set_cash(1e9);
    // Double-track Y switchback: A (0,0) -- J (1500,0) -- S (2500,0), branch J -- B (0,1200)
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(2500.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let main_e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let na = node_near(&a, 0.0);
    let ns = node_near(&a, 2500.0);
    assert_eq!(a.add_route(&[[2.0, main_e as f64, 1500.0, 0.0, 0.0], free(0.0, 1200.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let nb = a.route_end();
    assert_eq!(a.add_station(1, na, 0.0, 0.0, 120, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(1, nb, 0.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(1, ns, 0.0, 0.0, 120, "S".into()), 0, "{}", a.issues());

    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[na, ns, nb], 4, 2, 0, 30.0, 180.0, 0, 0, "SB".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    assert_eq!(a.w.net.path_reversals(a.w.net.line_path(l)).len(), 1, "reverses partway at S");
    // Expect 3 turnback crossovers: termini A and B plus partway switchback station S.
    let xos = a.line_crossovers(l);
    assert_eq!(xos.len(), 3, "turnback crossovers at A, B and switchback S: {xos:?}");
    let sx = a.w.net.node_x[ns as usize];
    assert!(
        xos.iter().any(|&xo| {
            let mx = 0.5 * (a.w.net.node_x[a.w.net.edge_a[xo as usize] as usize] + a.w.net.node_x[a.w.net.edge_b[xo as usize] as usize]);
            (mx - sx).abs() < 400.0
        }),
        "a turnback crossover lies beside switchback station S"
    );

    // Removing the line cleans up all 3 auto-placed blueprint turnback crossovers.
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    assert!(singles(&a).is_empty(), "unused turnback crossovers removed: {:?}", singles(&a));
}

/// T-5121 stage 1: an off-centre manual crossover on a 4-track bundle (slots 0 and 1, at +6 m and +2 m) sets the
/// single's base offset `TrackRec::off` to the midpoint (+4 m, or -4 m when drawn b->a) so its two ends sit on
/// opposite sides of `own` and render as a monotonic full-length smooth S with zero centre-line bulge.
#[test]
fn t5121_off_centre_manual_crossover_sets_midpoint_offset() {
    for (from, to, want_cm) in [((1500.0, 6.0), (1670.0, 2.0), Some(400)), ((1670.0, 2.0), (1500.0, 6.0), Some(-400))] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        a.set_route_join(&[from.0, from.1, to.0, to.1]);
        assert_eq!(a.add_route(&[on(e, from.0, from.1), on(e, to.0, to.1)].concat(), &[], 1, false), 0, "{}", a.issues());
        let single = singles(&a)[0];
        let rec = a.w.net.edge_recs[single as usize].recs()[0];
        assert_eq!(rec.off, want_cm, "{from:?} -> {to:?}: midpoint offset");
        let drawn = super::offset_tests::stored_ends(&a.w.net);
        let tid = a.w.net.piece_tracks(single).next().unwrap();
        let own = a.w.net.track(tid).off;
        let [ea, eb] = drawn[tid.0 as usize];
        assert!((ea - own) * (eb - own) < -1.0, "{from:?} -> {to:?}: ends ({ea}, {eb}) sit on opposite sides of own ({own})");
    }
}

/// T-5121 stage 1: manual crossovers follow the track kind's curvature limit (`HSR_MIN_RADIUS` = 50 m -> ~28 m on HSR,
/// `MIN_RADIUS` = 25 m -> ~19.6 m on regular), while auto crossovers (`spot_on_piece`) are sized for `AUTO_XO_V`
/// (T-5462, floor 40 km/h).
#[test]
fn t5121_manual_crossover_curvature_limit_vs_auto_speed() {
    // High-speed rail: min radius 50 m => min S length sqrt(4*4*50 - 16) = 28.0 m
    let mut a = api();
    a.set_cash(1e9);
    a.set_route_hsr(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.w.net.edge_kind[e as usize], TrackKind::HighSpeed);
    a.set_route_join(&[1500.0, 2.0, 1524.0, -2.0]);
    assert_ne!(a.add_route(&[on(e, 1500.0, 2.0), on(e, 1524.0, -2.0)].concat(), &[], 1, false), 0, "24 m refused on HSR");
    assert!(a.issues().contains("NoRoomForCrossover"), "{}", a.issues());
    a.set_route_join(&[1500.0, 2.0, 1530.0, -2.0]);
    assert_eq!(a.add_route(&[on(e, 1500.0, 2.0), on(e, 1530.0, -2.0)].concat(), &[], 1, false), 0, "{}", a.issues());

    // Auto crossover (`spot_on_piece`) still refuses a window shorter than 40 km/h (~42.2 m) on regular track
    let mut b = api();
    b.set_cash(1e9);
    assert_eq!(b.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert!(b.spot_on_piece(eb, (1500.0, 1535.0), [0, 1], false, None).is_none(), "auto keeps 40 km/h floor");
    let spot = b.spot_on_piece(eb, (1500.0, 2000.0), [0, 1], false, None).expect("auto places an AUTO_XO_V spot");
    let want = geom::s_len(4.0, crate::track::params::AUTO_XO_V);
    assert!((spot[1] - spot[0] - want).abs() < 1.0, "auto sized for AUTO_XO_V ({want} m): {spot:?}");
}

/// A double (0, 0) to (4000, 0) (high-speed where `hsr`), stations W at 800 and E at 3200 and line W-E on it, auto
/// crossovers on. Returns the API, W, E and the line.
fn w_e_line(hsr: bool) -> (TrackApi, u32, u32, u32) {
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    a.set_route_hsr(hsr);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    (a, w, es, l)
}

/// Single `s`'s two nodes, sorted.
fn ends_of(a: &TrackApi, s: u32) -> (u32, u32) {
    let (p, q) = (a.w.net.edge_a[s as usize], a.w.net.edge_b[s as usize]);
    (p.min(q), p.max(q))
}

/// Single `s`'s length between its nodes, m.
fn span_of(a: &TrackApi, s: u32) -> f64 {
    let (p, q) = ends_of(a, s);
    let n = &a.w.net;
    (n.node_x[p as usize] - n.node_x[q as usize]).hypot(n.node_y[p as usize] - n.node_y[q as usize])
}

/// T-5462: auto-laid crossovers are sized for `AUTO_XO_V` (55 km/h, ~58 m on 4 m pitch) on 160 km/h regular and
/// 320 km/h high-speed double track alike, not the 170-350 m their track's speed would take; a crossover drawn by hand
/// on the same track still lays the longer span it is drawn over.
#[test]
fn t5462_auto_crossover_length_capped_at_55_kmh() {
    for (hsr, kmh) in [(false, 160.0), (true, 320.0)] {
        let (mut a, ..) = w_e_line(hsr);
        let main = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
        assert!((a.w.net.v_cap(main) * 3.6 - kmh).abs() < 1.0, "hsr={hsr}: {} km/h track", a.w.net.v_cap(main) * 3.6);
        let xs = singles(&a);
        assert_eq!(xs.len(), 2, "hsr={hsr}: one turnback crossover per end");
        for &s in &xs {
            let len = span_of(&a, s);
            assert!(len > 50.0 && len < 70.0, "hsr={hsr}: auto crossover {s} is {len} m");
            assert!((a.w.net.v_cap(s) * 3.6 - 55.0).abs() < 1.5, "hsr={hsr}: auto crossover {s} at {} km/h", a.w.net.v_cap(s) * 3.6);
        }
        let host = (0..a.w.net.edge_count() as u32)
            .find(|&e| {
                let n = &a.w.net;
                let (p, q) = (n.node_x[n.edge_a[e as usize] as usize], n.node_x[n.edge_b[e as usize] as usize]);
                n.edge_ok(e) && n.edge_tracks[e as usize] == 2 && p.min(q) < 1500.0 && p.max(q) > 1700.0
            })
            .unwrap();
        a.set_route_join(&[1500.0, 2.0, 1700.0, -2.0]);
        assert_eq!(a.add_route(&[on(host, 1500.0, 2.0), on(host, 1700.0, -2.0)].concat(), &[], 1, false), 0, "hsr={hsr}: {}", a.issues());
        let drawn = singles(&a).into_iter().find(|s| !xs.contains(s)).unwrap();
        assert!((span_of(&a, drawn) - 200.0).abs() < 0.5, "hsr={hsr}: drawn crossover keeps its 200 m");
    }
}

/// T-5462: Terminal at a double-track terminus lays the arrival-side scissors as an overlapping X: both legs on the
/// same two nodes of one host span. The line stops at both platforms there (`terminal_alt_ends`), the terminus turns
/// over two places (not single track), turning Terminal off removes the unused blueprint leg, removing the line removes
/// both and rejoins the host, and undo restores each.
#[test]
fn t5462_terminal_overlapping_x_scissors() {
    use crate::track::capacity::{turn_places, ResKind};
    let x_at = |a: &TrackApi, es: u32| -> Option<(u32, u32)> {
        let xs: Vec<u32> = singles(a).into_iter().filter(|&s| (a.w.net.node_x[ends_of(a, s).0 as usize] - a.w.net.node_x[es as usize]).abs() < 400.0).collect();
        (xs.len() == 2 && ends_of(a, xs[0]) == ends_of(a, xs[1])).then(|| ends_of(a, xs[0]))
    };
    let doubles = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).count();
    let (mut a, _, es, l) = w_e_line(false);
    // each crossover splits its host in three
    let plain = doubles(&a) - 2 * singles(&a).len();
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 3, "1 at W + both scissors legs at E");
    let (n1, n2) = x_at(&a, es).expect("both legs at E share their two nodes");
    let host = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
        .find(|&e| ends_of(&a, e) == (n1, n2));
    assert!(host.is_some(), "one host span between the X's nodes");
    assert!(singles(&a).iter().all(|&s| span_of(&a, s) < 70.0));
    let alts = a.terminal_alt_ends(l);
    assert!(alts.iter().any(|x| x.station == es), "the line stops at both platforms of E");
    assert_eq!(picture_line_platforms(&a, es, l), 2);
    for (x, xs) in [(n1, a.w.net.node_ports[n1 as usize].n), (n2, a.w.net.node_ports[n2 as usize].n)] {
        assert_eq!(xs, 4, "X node {x}: the host's two halves and both legs");
    }

    // Terminal off: the leg the line does not run over is removed, the other stays; undo lays the X again
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, false), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "unused blueprint leg removed");
    assert!(a.terminal_alt_ends(l).is_empty());
    assert!(!a.line_broken(l));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(x_at(&a, es), Some((n1, n2)), "undo restores the X");
    assert_eq!(picture_line_platforms(&a, es, l), 2);

    // Removing the line removes both legs (and W's) and rejoins the host; undo restores them
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    assert!(singles(&a).is_empty(), "{:?}", singles(&a));
    assert_eq!(doubles(&a), plain, "host pieces rejoined");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 3);
    assert_eq!(x_at(&a, es), Some((n1, n2)), "undo restores the X");
    assert!(!a.line_broken(l));
    assert_eq!(picture_line_platforms(&a, es, l), 2);

    // built (a blueprint station's platforms are not yet track), E turns over both platforms through the X
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(x_at(&a, es), Some((n1, n2)));
    assert_eq!(turn_places(&a.w.net, es, false), 2);
    let cap = &a.w.svc.cap;
    assert!(cap.res.iter().any(|r| r.node == es && r.kind == ResKind::Terminus), "E turns as a terminus");
    assert!(cap.res.iter().all(|r| r.kind != ResKind::SingleTrack), "the X is terminal throat, not single track");
}

/// T-6200 (E30): a line ending at a Terminal on a picked platform runs, draws, shows badges and counts turning
/// capacity on that platform alone; the Terminal still lays its X scissors.
#[test]
fn t6200_a_set_end_keeps_its_platform_at_a_terminal() {
    use crate::track::capacity::ResKind;
    use crate::track::runs::{end_platform_set, platform_set, RunStop, Runs};
    use crate::track::wasm::runrows::SPREADS_0;
    let x_at = |a: &TrackApi, es: u32| -> Option<(u32, u32)> {
        let xs: Vec<u32> = singles(a).into_iter().filter(|&s| (a.w.net.node_x[ends_of(a, s).0 as usize] - a.w.net.node_x[es as usize]).abs() < 400.0).collect();
        (xs.len() == 2 && ends_of(a, xs[0]) == ends_of(a, xs[1])).then(|| ends_of(a, xs[0]))
    };
    let term_occ = |a: &TrackApi, es: u32| {
        let cap = &a.w.svc.cap;
        cap.res.iter().enumerate().filter(|(_, r)| r.node == es && r.kind == ResKind::Terminus)
            .map(|(r, _)| cap.users_of(r)[0].occ).reduce(f64::max).expect("E Terminus")
    };
    let (mut a, _, es, l) = w_e_line(false);
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.w.settle_owed();
    let x_nodes = x_at(&a, es).expect("X scissors laid at E");
    let turn_s = a.w.net.line_turn[l as usize] as f64;
    let occ_2 = crate::track::upgrades::pooled_turn_s(turn_s, crate::track::params::TERMINUS_MARGIN_S, 2.0);
    let occ_1 = crate::track::upgrades::pooled_turn_s(turn_s, crate::track::params::TERMINUS_MARGIN_S, 1.0);

    // Unset: spreads across both platforms of E
    assert!(a.terminal_alt_ends(l).iter().any(|x| x.station == es));
    assert_eq!(picture_line_platforms(&a, es, l), 2);
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 2);
    assert_ne!((a.line_run_rows(l)[0] as u32) & (SPREADS_0 as u32), 0);
    assert!((term_occ(&a, es) - occ_2).abs() < 1e-9);

    // Exact (picked platform): keeps to its own platform, X still laid
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    a.w.settle_owed();
    assert!(!a.terminal_alt_ends(l).iter().any(|x| x.station == es));
    assert_eq!(picture_line_platforms(&a, es, l), 1);
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 1);
    assert_eq!((a.line_run_rows(l)[0] as u32) & (SPREADS_0 as u32), 0);
    assert!((term_occ(&a, es) - occ_1).abs() < 1e-9);
    assert_eq!(x_at(&a, es), Some(x_nodes), "X scissors stay laid");

    // Back to auto: restores spreading across both platforms
    assert_eq!(a.set_line_exact(l, false), 0, "{}", a.issues());
    a.w.settle_owed();
    assert!(a.terminal_alt_ends(l).iter().any(|x| x.station == es));
    assert_eq!(picture_line_platforms(&a, es, l), 2);
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 2);
    assert_ne!((a.line_run_rows(l)[0] as u32) & (SPREADS_0 as u32), 0);
    assert!((term_occ(&a, es) - occ_2).abs() < 1e-9);

    // One-way / balloon with empty runs[1]: run 1 reads run 0; skipped stop maps j via serves scan
    let one_way: Runs = [vec![RunStop::pinned(1, 0, None), RunStop::pinned(3, 0, None)], vec![]];
    assert!(end_platform_set(&one_way, 1, 3));
    assert!(!end_platform_set(&one_way, 1, 1));
    assert!(platform_set(&one_way, &[1, 2, 3], 0, 2, 3));
    assert!(platform_set(&one_way, &[1, 2, 3], 1, 2, 3));
    assert!(!platform_set(&one_way, &[1, 2, 3], 0, 1, 2));
}

/// T-5121 stage 1: drawing single track off double track (mid-piece split or bare end) links only to the single picked
/// track and emits no automatic single-lead crossover, even when a terminus station makes the single two-way.
#[test]
fn t5121_single_off_double_has_no_auto_crossover() {
    for mid_piece in [false, true] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        let (start, jx) = if mid_piece {
            a.set_route_join(&[2000.0, 2.0, f64::NAN, f64::NAN]);
            (on(e, 2000.0, 0.0), 2000.0)
        } else {
            let n = node_near(&a, 4000.0);
            a.set_route_join(&[4000.0, 2.0, f64::NAN, f64::NAN]);
            ([1.0, n as f64, 4000.0, 0.0, 0.0], 4000.0)
        };
        assert_eq!(a.add_route(&[start, free(jx + 1500.0, 600.0)].concat(), &[], 1, false), 0, "{}", a.issues());
        let far = a.route_end();
        let (fx, fy) = (a.w.net.node_x[far as usize], a.w.net.node_y[far as usize]);
        assert_eq!(a.add_station(1, far, fx, fy, 200, "Term".into()), 0, "{}", a.issues());
        let j = node_near(&a, jx);
        let s = singles(&a)[0];
        let sw = usize::from(a.w.net.edge_a[s as usize] != j);
        let sid = a.w.net.edge_recs[s as usize].recs()[0].end[sw];
        let mates: Vec<u32> = a.w.net.conns_at(j).iter().filter_map(|&(p, q)| (p == sid).then_some(q).or((q == sid).then_some(p))).collect();
        assert_eq!(mates.len(), 1, "mid_piece={mid_piece}: paired with picked track only: {mates:?}");
        let leads = a.w.net.leads_at(&(0..a.w.net.edge_count() as u32).collect::<Vec<_>>());
        assert!(leads.is_empty(), "mid_piece={mid_piece}: no single-lead auto-crossover: {leads:?}");
        assert!(!crate::track::capacity::junction_crosses(&a.w.net, j), "mid_piece={mid_piece}: no crossing at junction");
    }
}

/// T-5148: on quad track with a track set two-way by hand, cleaning up turnback crossovers on another pair
/// unfreezes the stub's other slots and rejoins the split host piece, both live and after save/reload.
#[test]
fn t5148_cleanup_quad_with_hand_two_way_rejoins() {
    use super::draw::TEMPLATE_SINGLE;
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    // Set slot 0 two-way by hand, with platforms on pair [2, 3] (south side, y=-6); a line turning back on [2, 3]
    // lays 2 crossovers and cleaning them up rejoins the split 4-track piece while keeping hand-set slot 0 two-way.
    assert_eq!(a.set_tracks_way(&[e], &[0], &[3]), 0, "{}", a.issues());
    let k2 = a.w.net.edge_recs[e as usize].recs()[2].key;
    assert_eq!(a.add_station_as(3, e, 500.0, 0.0, 200, "W".into(), TEMPLATE_SINGLE, 4, 500.0, -6.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e, 3500.0, 0.0, 200, "E".into(), TEMPLATE_SINGLE, 4, 3500.0, -6.0), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 500.0), node_near(&a, 3500.0));
    for st in [w, es] {
        assert_eq!(a.add_station_platform(st, k2, 1.0, 3, 3), 0, "{}", a.issues());
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "Q".into()), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "turnback crossovers laid on quad track");

    let check_rejoined = |api: &TrackApi, label: &str| {
        assert_eq!(singles(api).len(), 0, "{label}: crossovers should be cleaned up");
        let quads: Vec<u32> = (0..api.w.net.edge_count() as u32)
            .filter(|&e| api.w.net.edge_ok(e) && api.w.net.edge_tracks[e as usize] == 4)
            .collect();
        assert_eq!(quads.len(), 1, "{label}: split 4-track pieces must rejoin into 1, got {quads:?}");
        let rh = api.w.net.right_hand;
        let recs = api.w.net.edge_recs[quads[0] as usize].recs();
        let ways = api.w.net.edge_recs[quads[0] as usize].ways(rh);
        assert_eq!(ways[0], 3, "{label}: hand-set slot 0 must stay two-way");
        assert!(recs[0].set, "{label}: hand-set slot 0 must stay marked player-set");
        for s in 1..4 {
            assert!(!recs[s].set, "{label}: unset slot {s} must stay unfrozen after cleanup");
            assert_eq!(ways[s], crate::track::compile::default_way(4, s, rh), "{label}: slot {s} must keep default way");
        }
    };

    // Live cleanup: removing the line rejoins the split host piece while keeping slot 0 two-way.
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    check_rejoined(&a, "live");

    // Re-add the line, save and reload, then remove the line: cleanup after reload must also rejoin cleanly.
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "Q2".into()), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "turnback crossovers re-laid before save");
    let bytes = a.save();
    let mut b = api();
    b.set_auto_crossovers(true);
    b.set_load_level(crate::track::save::LEVEL);
    assert!(b.load(&bytes));
    assert_eq!(b.remove_line(l2), 0, "{}", b.issues());
    check_rejoined(&b, "after reload");
}

/// T-5176: a 1-platform terminus on double track (south track at `stops[0]`, south track at `stops.last()` in both
/// stop orders, and both ends 1-platform on opposite tracks) orients its auto-crossover into the served platform track,
/// sets only the served platform slot two-way, routes trains continuously over the real crossover edge, and emits
/// `line_run_rows` strictly on the served platform track and crossover edge (never `MIRROR` or `pair >= 0` on the stub).
#[test]
fn t5176_one_platform_terminus_orients_crossover_onto_served_platform() {
    use super::draw::TEMPLATE_SINGLE;
    use super::runrows::{MIRROR, ROW};
    use crate::track::net::{path_edge, path_key};

    // (label, w_plat_slot, e_plat_slot, reverse_order): None = 2-platform station, Some(0) = North, Some(1) = South
    let cases: [(&str, Option<usize>, Option<usize>, bool); 4] = [
        ("south-1plat at stops[0] (W->E)", Some(1), None, false),
        ("south-1plat at stops.last() (W->E)", None, Some(1), false),
        ("south-1plat at stops.last() (E->W)", Some(1), None, true),
        ("south-1plat at stops[0] + north-1plat at stops.last() (W->E)", Some(1), Some(0), false),
    ];

    for (label, w_slot, e_slot, rev) in cases {
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{label}: {}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        let k = a.w.net.k_at(0.0);
        let place_station = |a: &mut TrackApi, x: f64, name: &str, plat_slot: Option<usize>| {
            if let Some(slot) = plat_slot {
                let y = slot_y(a, 2, slot) + if slot == 0 { 2.0 * k } else { -2.0 * k };
                assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), TEMPLATE_SINGLE, 1, x, y), 0, "{label} {name}: {}", a.issues());
            } else {
                assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{label} {name}: {}", a.issues());
            }
        };
        place_station(&mut a, 800.0, "W", w_slot);
        place_station(&mut a, 3200.0, "E", e_slot);
        assert_eq!(a.construct_all(), 0, "{label}: {}", a.issues());
        let (w, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
        let stops = if rev { [es, w] } else { [w, es] };

        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{label}: {}", a.issues());
        assert!(!a.line_broken(l), "{label}: line broken");

        let xs = singles(&a);
        assert_eq!(xs.len(), 2, "{label}: expected 2 turnback crossovers, got {xs:?}");
        let tb_xos = a.line_crossovers(l);
        assert_eq!(tb_xos.len(), 2, "{label}: line_turnback_crossovers must find both crossovers, got {tb_xos:?}");

        let fwd = a.w.net.line_path(l).to_vec();
        let (_, back) = a.w.net.back_run(l).expect("return run");
        assert!(a.w.net.steps_on(*fwd.last().unwrap(), back[0]), "{label}: physical turn at stops.last()");
        assert!(a.w.net.steps_on(*back.last().unwrap(), fwd[0]), "{label}: physical turn at stops[0]");

        // Both crossover edges must be physically traversed by the line's runs.
        let used_edges: Vec<u32> = fwd.iter().chain(&back).map(|&p| path_edge(p)).collect();
        for &xo in &xs {
            assert!(used_edges.contains(&xo), "{label}: crossover {xo} must be traversed by fwd or back");
        }

        // Finalize builds both blueprint crossovers on built host track so the line runs over them.
        let res = a.finalize_line_crossovers(l);
        assert_eq!(res[0], 2.0, "{label}: finalize should build both crossovers: {res:?}");

        // Verify each 1-platform terminus stub: only its served platform slot is two-way (`way == 3`),
        // `drawn_by_track` is true, and every PathEntry & line_run_rows entry on the stub uses only that served track.
        let rr = a.line_run_rows(l);
        assert!(!rr.is_empty(), "{label}: line_run_rows empty");
        assert_eq!(rr[0] as u32 & MIRROR as u32, 0, "{label}: must not collapse to MIRROR");
        let n0 = rr[1] as usize;
        let own_rows: Vec<&[f64]> = rr[2..2 + n0 * ROW].chunks(ROW).collect();
        let at1 = 2 + n0 * ROW;
        let n1 = rr[at1] as usize;
        let back_rows: Vec<&[f64]> = rr[at1 + 1..at1 + 1 + n1 * ROW].chunks(ROW).collect();
        assert!(n1 > 0, "{label}: back rows must be sent");
        for &xo in &xs {
            assert!(
                own_rows.iter().chain(&back_rows).any(|r| r[0] as u32 == xo),
                "{label}: line_run_rows must include real crossover {xo}"
            );
        }

        for (st_name, st_node, plat_slot) in [("W", w, w_slot), ("E", es, e_slot)] {
            let Some(served_slot) = plat_slot else { continue };
            let (stub, _) = a.w.net.anchor_of(st_node).expect("anchor stub");
            let ways = a.w.net.slot_ways(stub);
            assert_ne!(ways[served_slot], 3, "{label} {st_name}: Option B keeps served slot {served_slot} one-way, got {ways:?}");
            assert_ne!(ways[1 - served_slot], 3, "{label} {st_name}: unserved slot stays one-way, got {ways:?}");

            let served_key = a.w.net.edge_recs[stub as usize].recs()[served_slot].key;
            let stub_entries: Vec<_> = fwd.iter().chain(&back).copied().filter(|&p| path_edge(p) == stub).collect();
            assert!(!stub_entries.is_empty(), "{label} {st_name}: runs must traverse stub");
            assert!(
                stub_entries.iter().all(|&p| path_key(p) == served_key),
                "{label} {st_name}: every PathEntry on stub must use served key {served_key}, got {stub_entries:?}"
            );

            let served_track_idx = a
                .w
                .net
                .piece_tracks(stub)
                .position(|t| a.w.net.track(t).key == served_key)
                .expect("served track idx");
            let stub_rows: Vec<_> = own_rows.iter().chain(&back_rows).filter(|r| r[0] as u32 == stub).collect();
            assert!(!stub_rows.is_empty(), "{label} {st_name}: line_run_rows must include stub");
            for r in stub_rows {
                assert_eq!(r[1] as usize, served_track_idx, "{label} {st_name}: row must name served track {served_track_idx}, got {r:?}");
            }
        }

        // Deleting both built crossovers succeeds and breaks the line (T-5830), and undo restores them.
        assert_eq!(a.delete_pieces(&xs, &[]), 0, "{label}: deleting turnback crossovers succeeds: {}", a.issues());
        assert!(a.line_broken(l), "{label}: line breaks without its turnback crossovers");
        assert_eq!(a.undo(), 0, "{label}: undo restores crossovers");
        assert!(!a.line_broken(l), "{label}: undo restores running line");
    }
}

/// T-5169: auto-turnback lookup and placement walk per track via saved links — on a 4-track line running on pair
/// `[2, 3]`, a branch on slot 2 at joint M stops W's arrival-side search at M (falling back to W's far side), while a
/// branch on slot 0 at M lets `[2, 3]` walk straight through M onto the piece beyond for its arrival-side crossover,
/// and `line_turnback_crossovers` finds it across M.
#[test]
fn t5169_turnback_walks_past_branch_on_other_tracks() {
    let run_scene = |branch_y_m: f64| -> (TrackApi, u32, Vec<u32>) {
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        // 4-track A (550..1000, 310 m far tail) -> M (1000) -> short M2 (1000..1060) -> B (1060..3000), single branch off M
        assert_eq!(a.add_route(&[free(550.0, 0.0), free(1000.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
        let p_a = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        let m = a.w.net.edge_b[p_a as usize];
        assert_eq!(a.add_route(&[[1.0, m as f64, 1000.0, 0.0, 0.0], free(1060.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
        let p_m = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != p_a).unwrap();
        let m2 = a.w.net.edge_b[p_m as usize];
        assert_eq!(a.add_route(&[[1.0, m2 as f64, 1060.0, 0.0, 0.0], free(3000.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
        let p_b = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != p_a && e != p_m).unwrap();
        // Set A B A B so [2, 3] are paired, then make slot 2 the sole westbound track so the line runs on [2, 3].
        assert_eq!(a.set_tracks_way(&[p_a, p_a, p_m, p_m, p_b, p_b], &[1, 2, 1, 2, 1, 2], &[1, 2, 1, 2, 1, 2]), 0, "{}", a.issues());
        assert_eq!(a.set_tracks_way(&[p_a, p_m, p_b], &[0, 0, 0], &[1, 1, 1]), 0, "{}", a.issues());
        let k = a.w.net.k_at(0.0);
        a.set_route_join(&[1000.0, branch_y_m * k, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&[[1.0, m as f64, 1000.0, 0.0, 0.0], free(1080.0, 160.0)].concat(), &[], 1, false), 0, "{}", a.issues());
        let branch = singles(&a)[0];
        assert_eq!(a.add_station(3, p_a, 920.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(3, p_b, 2500.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
        let (w, es) = (node_near(&a, 920.0), node_near(&a, 2500.0));
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, es], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert!(!a.line_broken(l));
        let xos: Vec<u32> = singles(&a).into_iter().filter(|&s| s != branch && a.w.net.is_crossover_single(s)).collect();
        (a, l, xos)
    };

    // 1. Branch on slot 2 (-2 m): pair [2, 3] stops at M (20 m gap < tight S) and falls back to W's far side (x < 920).
    let (a, l1, xos1) = run_scene(-2.0);
    assert_eq!(xos1.len(), 2, "two turnbacks laid: {xos1:?}");
    let w_xo1 = xos1.iter().copied().find(|&s| a.w.net.node_x[nodes_of(&a, s).0 as usize] < 1800.0).expect("W turnback");
    assert!(a.w.net.node_x[nodes_of(&a, w_xo1).0 as usize] < 920.0, "branch on slot 2 forces W turnback to far side");
    assert_eq!(a.line_crossovers(l1).len(), 2, "line_turnback_crossovers finds both crossovers");

    // 2. Branch on slot 0 (+6 m): pair [2, 3] walks right through M and M2 onto B (x > 1060).
    let (b, l2, xos2) = run_scene(6.5);
    assert_eq!(xos2.len(), 2, "two turnbacks laid: {xos2:?}");
    let w_xo2 = xos2.iter().copied().find(|&s| b.w.net.node_x[nodes_of(&b, s).0 as usize] < 1800.0).expect("W turnback");
    assert!(
        b.w.net.node_x[nodes_of(&b, w_xo2).0 as usize] > 1060.0,
        "branch on slot 0 lets [2, 3] place W's arrival-side turnback on B past M (got x={})",
        b.w.net.node_x[nodes_of(&b, w_xo2).0 as usize]
    );
    assert_eq!(b.line_crossovers(l2).len(), 2, "line_turnback_crossovers finds W's crossover across M");
}

/// T-5156 (Bug 1): on a tight curved 2-track piece, a direct single-track draw whose ends resolve to the same slot
/// (or lack join points so both fall on the centre line) is refused with `CrossingOverlap` rather than laying a
/// duplicate overlapping rail, while a genuine `slot 0 -> slot 1` crossover on the curve still succeeds.
#[test]
fn t5156_refuses_same_slot_curved_crossover_and_accepts_adjacent() {
    let mut a = api();
    a.set_cash(1e9);
    a.set_route_tangent(true);
    // Straight lead-in + tight left curve (similar to Scenario 4 in T-5153-sweep1)
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(500.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let p1 = a.route_end();
    assert_eq!(a.add_route(&[[1.0, p1 as f64, 500.0, 0.0, 0.0], free(720.0, 220.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let curved = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == p1)
        .unwrap();
    let len = a.w.net.edge_len[curved as usize];
    let recs = a.w.net.edge_recs[curved as usize].recs();
    let (k0, k1) = (recs[0].key, recs[1].key);
    let (s0, s1) = (len * 0.35, len * 0.70);
    let (c0x, c0y, _) = geom::pos_at(a.w.net.edge_pieces(curved), s0);
    let (c1x, c1y, _) = geom::pos_at(a.w.net.edge_pieces(curved), s1);
    let (r0x, r0y, _) = a.w.net.track_pos_at(curved, k0, s0);
    let (r1a_x, r1a_y, _) = a.w.net.track_pos_at(curved, k1, s0);
    let (r0b_x, r0b_y, _) = a.w.net.track_pos_at(curved, k0, s1);
    let (r1x, r1y, _) = a.w.net.track_pos_at(curved, k1, s1);
    let ends = [on(curved, c0x, c0y), on(curved, c1x, c1y)].concat();

    // 1. Both ends on slot 1 (or both on slot 0) -> refused with CrossingOverlap, zero single tracks laid
    for (label, join) in [
        ("both slot 1", [r1a_x, r1a_y, r1x, r1y]),
        ("both slot 0", [r0x, r0y, r0b_x, r0b_y]),
        ("zoomed-out NaN join", [f64::NAN; 4]),
    ] {
        a.set_route_join(&join);
        let pv = a.preview_route(&ends, &[], 1, false);
        assert_eq!(pv[0], 0.0, "{label}: preview must refuse");
        assert!(a.issue_kinds().contains("CrossingOverlap"), "{label}: got {}", a.issue_kinds());
        a.set_route_join(&join);
        assert_ne!(a.add_route(&ends, &[], 1, false), 0, "{label}: add_route must refuse");
        assert!(a.issue_kinds().contains("CrossingOverlap"), "{label}: got {}", a.issue_kinds());
        assert!(singles(&a).is_empty(), "{label}: no duplicate single track laid");
    }

    // 2. Genuine slot 0 -> slot 1 crossover on the tight curve (even with join_at slightly shifted along the arc) succeeds
    let (r0_shift_x, r0_shift_y, _) = a.w.net.track_pos_at(curved, k0, s0 + 12.0);
    let (r1_shift_x, r1_shift_y, _) = a.w.net.track_pos_at(curved, k1, s1 - 12.0);
    a.set_route_join(&[r0_shift_x, r0_shift_y, r1_shift_x, r1_shift_y]);
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "valid curved crossover: {}", a.issues());
    let xs = singles(&a);
    assert_eq!(xs.len(), 1, "one crossover single laid");
    assert!(a.w.net.is_crossover_single(xs[0]), "laid piece is a real crossover single");
}

/// T-5156 (Bug 2): manual crossovers starting or overlapping inside a built or blueprint 4-track station are refused
/// with `CrossoverOnPlatform` across every input path (same-edge adjacent/same-slot, station anchor node, or a free
/// click inside the station's platform box), while normal branches away from the station and crossovers clear of the
/// platform still work.
#[test]
fn t5156_refuses_crossover_inside_built_or_blueprint_4_track_station() {
    use super::draw::TEMPLATE_SIDE;

    for construct_first in [false, true] {
        let label = if construct_first { "built" } else { "blueprint" };
        let mut a = api();
        a.set_cash(1e10);
        // Underground (level -1) 4-track trunk 0..3000 with a 4-track side-platform station at x=1500
        let free_u = |x: f64, y: f64| [0.0, 0.0, x, y, -1.0];
        let on_u = |e: u32, x: f64, y: f64| [2.0, e as f64, x, y, -1.0];
        assert_eq!(a.add_route(&[free_u(0.0, 0.0), free_u(3000.0, 0.0)].concat(), &[], 4, false), 0, "{label}: {}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.add_station_as(3, e, 1500.0, 0.0, 200, "65th St".into(), TEMPLATE_SIDE, 4, 1500.0, 0.0), 0, "{label}: {}", a.issues());
        let st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0).unwrap();
        if construct_first {
            assert_eq!(a.construct(&[e], &[st]), 0, "{label}: {}", a.issues());
        }
        let recs = a.w.net.edge_recs[e as usize].recs();
        let (k0, k1, k3) = (recs[0].key, recs[1].key, recs[3].key);

        // A. Edge -> Edge (adjacent slots) starting inside station -> CrossoverOnPlatform
        let (p0x, p0y, _) = a.w.net.track_pos_at(e, k0, 1490.0);
        let (p1x, p1y, _) = a.w.net.track_pos_at(e, k1, 1740.0);
        a.set_route_join(&[p0x, p0y, p1x, p1y]);
        assert_ne!(a.add_route(&[on_u(e, 1490.0, 0.0), on_u(e, 1740.0, 0.0)].concat(), &[], 1, false), 0, "{label} A");
        assert!(a.issue_kinds().contains("CrossoverOnPlatform"), "{label} A: {}", a.issue_kinds());

        // B. Edge -> Edge (same slot) starting inside station -> CrossoverOnPlatform (never a 5th overlapping track)
        let (p0b_x, p0b_y, _) = a.w.net.track_pos_at(e, k0, 1740.0);
        a.set_route_join(&[p0x, p0y, p0b_x, p0b_y]);
        assert_ne!(a.add_route(&[on_u(e, 1490.0, 0.0), on_u(e, 1740.0, 0.0)].concat(), &[], 1, false), 0, "{label} B");
        assert!(a.issue_kinds().contains("CrossoverOnPlatform"), "{label} B: {}", a.issue_kinds());

        // C. Station anchor node -> Edge on same piece -> CrossoverOnPlatform
        a.set_route_join(&[f64::NAN, f64::NAN, p1x, p1y]);
        assert_ne!(a.add_route(&[[1.0, st as f64, 1500.0, 0.0, -1.0], on_u(e, 1740.0, 0.0)].concat(), &[], 1, false), 0, "{label} C");
        assert!(a.issue_kinds().contains("CrossoverOnPlatform"), "{label} C: {}", a.issue_kinds());

        // D. Free click inside the station box on the outer spread track (level -1) -> Edge (both orders) -> CrossoverOnPlatform
        let (o3x, o3y, _) = a.w.net.track_pos_at(e, k3, 1490.0);
        let (o3b_x, o3b_y, _) = a.w.net.track_pos_at(e, k3, 1740.0);
        for (dir_lbl, seg, join) in [
            ("free->edge", [free_u(o3x, o3y), on_u(e, 1740.0, 0.0)].concat(), [f64::NAN, f64::NAN, o3b_x, o3b_y]),
            ("edge->free", [on_u(e, 1740.0, 0.0), free_u(o3x, o3y)].concat(), [o3b_x, o3b_y, f64::NAN, f64::NAN]),
        ] {
            a.set_route_join(&join);
            assert_ne!(a.add_route(&seg, &[], 1, false), 0, "{label} D {dir_lbl}");
            assert!(a.issue_kinds().contains("CrossoverOnPlatform"), "{label} D {dir_lbl}: {}", a.issue_kinds());
        }
        assert!(singles(&a).is_empty(), "{label}: no 5th overlapping track laid");

        // E. Legitimate single-track branch starting at the station and heading out to open ground still succeeds
        assert_eq!(a.add_route(&[[1.0, st as f64, 1500.0, 0.0, -1.0], free_u(2200.0, 600.0)].concat(), &[], 1, false), 0, "{label} E: {}", a.issues());
        assert_eq!(a.undo(), 0);

        // F. Legitimate manual crossover well clear of the station platform (1700 -> 1850) still succeeds
        let (q0x, q0y, _) = a.w.net.track_pos_at(e, k0, 1700.0);
        let (q1x, q1y, _) = a.w.net.track_pos_at(e, k1, 1850.0);
        a.set_route_join(&[q0x, q0y, q1x, q1y]);
        assert_eq!(a.add_route(&[on_u(e, 1700.0, 0.0), on_u(e, 1850.0, 0.0)].concat(), &[], 1, false), 0, "{label} F: {}", a.issues());
        assert_eq!(singles(&a).len(), 1, "{label} F: crossover laid cleanly");
    }

    // G. End-node station: crossover starting within 5 m of the station node reports CrossoverOnPlatform, not SplitPoint
    let mut b = api();
    b.set_cash(1e10);
    assert_eq!(b.add_route(&[free(0.0, 0.0), free(2000.0, 0.0)].concat(), &[], 2, false), 0, "{}", b.issues());
    let e = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    let end_a = b.w.net.edge_a[e as usize];
    assert_eq!(b.add_station(1, end_a, 0.0, 0.0, 120, "Term".into()), 0, "{}", b.issues());
    assert_eq!(b.construct(&[e], &[end_a]), 0, "{}", b.issues());
    b.set_route_join(&[3.0, 2.0, 180.0, -2.0]);
    assert_ne!(b.add_route(&[on(e, 3.0, 2.0), on(e, 180.0, -2.0)].concat(), &[], 1, false), 0);
    assert!(b.issue_kinds().contains("CrossoverOnPlatform"), "end-node station: {}", b.issue_kinds());
}

/// T-4863: a 1-track tail stub drawn past a 2-track terminus lets the line turn on that tail track without laying an
/// arrival-side crossover, even when the arrival side has plenty of room, at either or both ends of the line.
#[test]
fn t4863_single_track_tail_stub_turns_without_arrival_crossover() {
    for both_ends in [false, true] {
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(2000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let main = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        let (w, es) = (a.w.net.edge_a[main as usize], a.w.net.edge_b[main as usize]);
        assert_eq!(a.add_station(1, w, 0.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(1, es, 2000.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
        // 1-track tail stub past E (2000..2400)
        assert_eq!(a.add_route(&[[1.0, es as f64, 2000.0, 0.0, 0.0], free(2400.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
        let tail_e = singles(&a)[0];
        let tail_w = if both_ends {
            assert_eq!(a.add_route(&[[1.0, w as f64, 0.0, 0.0, 0.0], free(-400.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
            Some(singles(&a).into_iter().find(|&s| s != tail_e).unwrap())
        } else {
            None
        };
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "both_ends={both_ends}");
        let xos: Vec<u32> = singles(&a).into_iter().filter(|&s| a.w.net.is_crossover_single(s)).collect();
        let want_xos = if both_ends { 0 } else { 1 };
        assert_eq!(xos.len(), want_xos, "both_ends={both_ends}: unexpected crossovers {xos:?}");
        if !both_ends {
            let (n1, n2) = nodes_of(&a, xos[0]);
            let mid_x = (a.w.net.node_x[n1 as usize] + a.w.net.node_x[n2 as usize]) * 0.5;
            assert!(mid_x < 1000.0, "only W gets an arrival-side crossover, got x={mid_x}");
        }
        let path = a.w.net.line_path(l).to_vec();
        let back = a.w.net.back_path(l).expect("return path");
        assert!(back.iter().any(|&p| crate::track::net::path_edge(p) == tail_e), "return runs over E's 1-track tail stub");
        if let Some(tw) = tail_w {
            assert!(path.iter().any(|&p| crate::track::net::path_edge(p) == tw), "forward runs over W's 1-track tail stub");
            assert!(!back.iter().any(|&p| crate::track::net::path_edge(p) == tw), "return does not re-enter W's tail stub");
        }
        let (p0, plast) = (*path.first().unwrap(), *path.last().unwrap());
        let (b0, blast) = (*back.first().unwrap(), *back.last().unwrap());
        assert!(a.w.net.steps_on(plast, b0), "continuous E turnback");
        assert!(a.w.net.steps_on(blast, p0), "continuous W turnback");
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    }
}

/// T-4863: a crossover manually drawn on a non-station double-track tail stub past a terminus (trailing or facing) is
/// honored even when the arrival side also has room, without laying a redundant arrival-side crossover. (The tail ends
/// 340 m past E's platform: its wrong-way run is inside the terminal throat and runs at full speed, T-6124.)
#[test]
fn t4863_drawn_far_side_crossover_on_double_tail_honored_even_with_arrival_room() {
    for (y0, y1) in [(-2.0, 2.0), (2.0, -2.0)] {
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(3400.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(3, e, 3000.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
        let (w, es) = (node_near(&a, 800.0), node_near(&a, 3000.0));
        // Manually draw a crossover on E's far-side double-track tail stub (3200..3350).
        a.set_route_join(&[3200.0, y0, 3350.0, y1]);
        assert_eq!(a.add_route(&[on(e, 3200.0, y0), on(e, 3350.0, y1)].concat(), &[], 1, false), 0, "{}", a.issues());
        let far_xo = singles(&a)[0];
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "({y0},{y1})");
        let xos = singles(&a);
        assert_eq!(xos.len(), 2, "({y0},{y1}): W's arrival crossover + E's drawn far-side crossover only: {xos:?}");
        assert!(xos.contains(&far_xo), "drawn far-side crossover kept");
        let other_xo = xos.into_iter().find(|&s| s != far_xo).unwrap();
        let (n1, n2) = nodes_of(&a, other_xo);
        let mid_x = (a.w.net.node_x[n1 as usize] + a.w.net.node_x[n2 as usize]) * 0.5;
        assert!(mid_x < 1500.0, "({y0},{y1}): no redundant arrival-side crossover laid near E (got x={mid_x})");
        let path = a.w.net.line_path(l).to_vec();
        let back = a.w.net.back_path(l).expect("return path");
        assert!(back.iter().any(|&p| crate::track::net::path_edge(p) == far_xo), "({y0},{y1}): return uses drawn far-side crossover");
        let (p0, plast) = (*path.first().unwrap(), *path.last().unwrap());
        let (b0, blast) = (*back.first().unwrap(), *back.last().unwrap());
        assert!(a.w.net.steps_on(plast, b0), "({y0},{y1}): continuous E turnback");
        assert!(a.w.net.steps_on(blast, p0), "({y0},{y1}): continuous W turnback");
    }
}

/// T-4863: when the arrival side lacks room, far-side fallback lays crossovers past both termini and routes both
/// `path` (at `stops[0]`) and `back` (at `stops.last()`) continuously over those far-side tail tracks. (T-5415b: a
/// far-flavour stub turn on each tail, 290 m and 330 m past the platforms.)
#[test]
fn t4863_far_side_fallback_routes_both_ends_continuously() {
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(1450.0, 0.0), free(2350.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 1800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 1930.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 1800.0), node_near(&a, 1930.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    let xs = singles(&a);
    assert_eq!(xs.len(), 2, "far-side crossovers laid: {xs:?}");
    let path = a.w.net.line_path(l).to_vec();
    let back = a.w.net.back_path(l).expect("return path");
    let (p0, plast) = (*path.first().unwrap(), *path.last().unwrap());
    let (b0, blast) = (*back.first().unwrap(), *back.last().unwrap());
    assert!(a.w.net.steps_on(plast, b0), "continuous E far-side turnback");
    assert!(a.w.net.steps_on(blast, p0), "continuous W far-side turnback");
    assert!(xs.iter().any(|&xo| path.iter().any(|&p| crate::track::net::path_edge(p) == xo)), "path uses W's far-side crossover");
    assert!(xs.iter().any(|&xo| back.iter().any(|&p| crate::track::net::path_edge(p) == xo)), "back uses E's far-side crossover");
}

/// T-5181: on a 4-track tunnel with an Island Terminal (82nd St, ~230 m east tail), building Local stop-by-stop
/// (`52nd -> +65th -> +82nd`) keeps its return run on its paired track `[2, 3]` (3 crossovers, never jumping onto
/// `[3, 0]` across all 4 tracks), and ending Express at 82nd St with a plain click succeeds on `[0, 1]` both with
/// ample room (`x65 = 1500`) and when Local's Terminal scissors fill the arrival throat (`x65 = 1750`, using parallel
/// disjoint-pair crossovers on Local's host pieces), plus clean save/reload/removal and a 3rd line reusing `[2, 3]`.
#[test]
fn t5181_four_track_terminal_local_and_express_plain_click() {
    use super::draw::{TEMPLATE_ISLAND, TEMPLATE_SIDE};

    for (label, x65) in [("roomy", 1500.0), ("tight-parallel-host", 1750.0)] {
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_cash(1e10);
        let p0 = [0.0, 0.0, 0.0, 0.0, -1.0];
        let p1 = [0.0, 0.0, 2950.0, 0.0, -1.0];
        assert_eq!(a.add_route(&[p0, p1].concat(), &[], 4, false), 0, "{label}: {}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.set_tracks_way(&[e, e], &[1, 2], &[1, 2]), 0, "{label}: {}", a.issues());
        assert_eq!(a.add_station_as(3, e, 350.0, 0.0, 200, "52nd St".into(), TEMPLATE_ISLAND, 4, 350.0, 0.0), 0, "{label} 52: {}", a.issues());
        assert_eq!(a.add_station_as(3, e, x65, 0.0, 200, "65th St".into(), TEMPLATE_SIDE, 4, x65, 0.0), 0, "{label} 65: {}", a.issues());
        assert_eq!(a.add_station_as(3, e, 2620.0, 0.0, 200, "82nd St".into(), TEMPLATE_ISLAND, 4, 2620.0, 0.0), 0, "{label} 82: {}", a.issues());
        let (s52, s65, s82) = (node_near(&a, 350.0), node_near(&a, x65), node_near(&a, 2620.0));
        assert_eq!(a.set_station_upgrade(&[s82], crate::track::upgrades::TERMINAL, true), 0, "{label} term: {}", a.issues());
        assert_eq!(a.construct_all(), 0, "{label} construct: {}", a.issues());

        // 1. Build Local stop-by-stop as in real play: 52nd -> +65th -> +82nd, then finalize.
        let local = a.new_line_id();
        assert_eq!(a.set_line_with_trains(local, &[s52], 6, 4, 2, 30.0, 180.0, 0, 0, "Local".into()), 0, "{label} l1: {}", a.issues());
        assert_eq!(a.add_stop(local, s65), 0, "{label} l2: {}", a.issues());
        assert_eq!(a.add_stop(local, s82), 0, "{label} l3: {}", a.issues());
        let fin_l = a.finalize_line_crossovers(local);
        assert_eq!(fin_l[0], 3.0, "{label}: Local should build exactly 3 crossovers (1 at 52nd + 2 scissors at 82nd), got {fin_l:?}");
        assert_eq!(singles(&a).len(), 3, "{label}: interim 65th crossover must be cleaned up");
        let (st82_e, _) = a.w.net.anchor_of(s82).unwrap();
        assert_eq!(a.w.net.slot_ways(st82_e), vec![2, 1, 2, 1], "{label}: Option B keeps all tracks one-way at 82nd St");

        // 2. Plain-click Express: 52nd -> +82nd reuses Local's [2, 3] crossovers at 52nd and 82nd (T-5294 dropped).
        let exp = a.new_line_id();
        assert_eq!(a.set_line_with_trains(exp, &[], 6, 4, 2, 30.0, 180.0, 0, 0, "Express".into()), 0, "{label} e0: {}", a.issues());
        assert_eq!(a.add_stop(exp, s52), 0, "{label} e1: {}", a.issues());
        assert_eq!(a.add_stop(exp, s82), 0, "{label} e2: {} ({})", a.issues(), a.issue_kinds());
        assert!(!a.line_broken(exp), "{label}: Express must not be broken");
        assert_eq!(singles(&a).len(), 3, "{label}: Express reuses Local's crossovers at 82nd and 52nd (T-5294 dropped)");
        let exp_fwd = a.w.net.line_path(exp).to_vec();
        let (_, exp_back) = a.w.net.back_run(exp).expect("Express return run");
        assert!(a.w.net.steps_on(*exp_fwd.last().unwrap(), exp_back[0]), "{label}: Express physical turn at 82nd");
        assert!(a.w.net.steps_on(*exp_back.last().unwrap(), exp_fwd[0]), "{label}: Express physical turn at 52nd");
        let _ = a.finalize_line_crossovers(exp);

        // 3. Plain-click a 3rd line (52nd -> +82nd): routes cleanly and reuses existing crossovers (T-5294 dropped).
        let third = a.new_line_id();
        assert_eq!(a.set_line_with_trains(third, &[], 6, 4, 2, 30.0, 180.0, 0, 0, "Third".into()), 0, "{label} t0: {}", a.issues());
        assert_eq!(a.add_stop(third, s52), 0, "{label} t1: {}", a.issues());
        assert_eq!(a.add_stop(third, s82), 0, "{label} t2: {} ({})", a.issues(), a.issue_kinds());
        assert!(!a.line_broken(third), "{label}: Third must not be broken");
        let (st82_e2, _) = a.w.net.anchor_of(s82).unwrap();
        assert_eq!(a.w.net.slot_ways(st82_e2), vec![2, 1, 2, 1], "{label}: Option B keeps tracks one-way at 82nd Terminal");
        let t_fwd = a.w.net.line_path(third).to_vec();
        let (_, t_back) = a.w.net.back_run(third).expect("Third return run");
        assert!(a.w.net.steps_on(*t_fwd.last().unwrap(), t_back[0]), "{label}: Third physical turn at 82nd");
        assert!(a.w.net.steps_on(*t_back.last().unwrap(), t_fwd[0]), "{label}: Third physical turn at 52nd");
        assert_eq!(a.line_crossovers(third).len(), 3, "{label}: Third should find all 3 of its turnback crossovers");
        let xo_before_save = singles(&a).len();

        // 4. Save & reload, then remove Third: Local's and Express's built [2, 3] scissors stay intact.
        let bytes = a.save();
        let mut b = api();
        b.set_auto_crossovers(true);
        b.set_load_level(crate::track::save::LEVEL);
        assert!(b.load(&bytes), "{label}: reload failed");
        assert_eq!(b.remove_line(third), 0, "{label} rm third: {}", b.issues());
        assert_eq!(singles(&b).len(), 3, "{label}: Local/Express 3 built crossovers stay intact after removing Third");
        let (st82_b, _) = b.w.net.anchor_of(s82).unwrap();
        assert_eq!(b.w.net.slot_ways(st82_b), vec![2, 1, 2, 1], "{label}: stub ways remain one-way");
        assert!(!b.line_broken(local) && !b.line_broken(exp), "{label}: Local and Express must stay intact");

        // 5. Finalize Third on `a` (if it laid any new blueprint crossovers, they build cleanly).
        let _ = a.finalize_line_crossovers(third);
        assert_eq!(singles(&a).len(), xo_before_save);
    }
}

// -----------------------------------------------------------------------------
// T-5121 Stage 3: Non-adjacent, multi-piece, and scissors manual crossovers
// -----------------------------------------------------------------------------

fn node_end(n: u32, x: f64, y: f64) -> [f64; 5] {
    [1.0, n as f64, x, y, 0.0]
}

fn overlap_count(a: &TrackApi) -> usize {
    a.w.net.crossings.iter().filter(|c| matches!(c.kind, crate::track::net::CrossKind::Overlap | crate::track::net::CrossKind::Bad)).count()
}

/// T-5121 Stage 3: non-adjacent manual crossovers on a 4-track bundle (`0->2`, `2->0`, `0->3`, `3->0`, `1->3`),
/// setting midpoint `TrackRec::off`, aligning ghost `crossover_s` vertices & speeds, limiting by curvature (reusing
/// `NoRoomForCrossover` with no 40 km/h floor), carrying a line across, and surviving save/load & undo.
#[test]
fn t5121_non_adjacent_manual_crossovers_and_curvature_limit() {
    for (s_from, y_from, s_to, y_to, want_cm, d_m) in [
        (0usize, 6.0, 2usize, -2.0, Some(200), 8.0),
        (2, -2.0, 0, 6.0, Some(-200), 8.0),
        (0, 6.0, 3, -6.0, None, 12.0),
        (3, -6.0, 0, 6.0, None, 12.0),
        (1, 2.0, 3, -6.0, Some(-200), 8.0),
    ] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&q| a.w.net.edge_ok(q)).unwrap();
        let before = a.save();
        let (x0, x1): (f64, f64) = if s_from < s_to { (1500.0, 1620.0) } else { (1620.0, 1500.0) };
        let len = (x1 - x0).abs();
        let want_kmh = geom::curve_speed(geom::s_radius(len, d_m)).min(160.0 / 3.6) * 3.6;

        // Ghost preview aligns start/end rails and curve speed.
        a.set_route_join(&[x0, y_from, x1, y_to]);
        let pv = a.preview_route(&[on(e, x0, y_from), on(e, x1, y_to)].concat(), &[], 1, false);
        assert_eq!((pv[0], pv[3]), (1.0, 4.0), "{s_from}->{s_to}: {}", a.issues());
        let r0 = &pv[5..9];
        let r1 = &pv[9..13];
        let r3 = &pv[17..21];
        assert!((r0[0] - x0).abs() < 0.2 && (r0[1] - y_from).abs() < 0.2, "{s_from}->{s_to}: start {r0:?}");
        assert!((r3[0] - x1).abs() < 0.2 && (r3[1] - y_to).abs() < 0.2, "{s_from}->{s_to}: end {r3:?}");
        assert!((r1[3] - want_kmh).abs() < 1.5, "{s_from}->{s_to}: curve km/h {} vs {want_kmh}", r1[3]);

        // Build and verify crossover single invariants.
        a.set_route_join(&[x0, y_from, x1, y_to]);
        assert_eq!(a.add_route(&[on(e, x0, y_from), on(e, x1, y_to)].concat(), &[], 1, false), 0, "{s_from}->{s_to}: {}", a.issues());
        let xo = singles(&a)[0];
        assert!(a.w.net.is_crossover_single(xo), "{s_from}->{s_to}: is_crossover_single");
        assert_eq!(a.w.net.edge_recs[xo as usize].recs()[0].off, want_cm, "{s_from}->{s_to}: midpoint off");
        assert_eq!(overlap_count(&a), 0, "{s_from}->{s_to}: zero overlaps");
        let drawn = super::offset_tests::stored_ends(&a.w.net);
        let tid = a.w.net.piece_tracks(xo).next().unwrap();
        let own = a.w.net.track(tid).off;
        let [ea, eb] = drawn[tid.0 as usize];
        assert!((ea - own) * (eb - own) < -1.0, "{s_from}->{s_to}: full-S ends ({ea}, {eb}) straddle own ({own})");
        assert!((a.w.net.v_cap(xo) * 3.6 - want_kmh).abs() < 1.0, "{s_from}->{s_to}: v_cap {} vs {want_kmh}", a.w.net.v_cap(xo) * 3.6);

        // Save/load preserves speed and crossover identity; undo restores original network.
        let t_built = a.w.net.edge_time[xo as usize];
        let mut b = api();
        assert!(b.load(&a.save()));
        let xo_b = singles(&b)[0];
        assert!(b.w.net.is_crossover_single(xo_b));
        assert!((b.w.net.edge_time[xo_b as usize] - t_built).abs() < 1e-9);
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "{s_from}->{s_to}: undo");
    }

    // Curvature-based length limit (r_min = 25 m on regular rail):
    // d = 8 m (0->2): least = sqrt(4*8*25 - 64) = 27.13 m -> 25 m refused, 28 m allowed (below 40 km/h ~60 m).
    // d = 12 m (0->3): least = sqrt(4*12*25 - 144) = 32.50 m -> 30 m refused, 34 m allowed.
    for (y1, bad_len, ok_len) in [(-2.0, 25.0, 28.0), (-6.0, 30.0, 34.0)] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&q| a.w.net.edge_ok(q)).unwrap();
        a.set_route_join(&[1500.0, 6.0, 1500.0 + bad_len, y1]);
        assert_ne!(a.add_route(&[on(e, 1500.0, 6.0), on(e, 1500.0 + bad_len, y1)].concat(), &[], 1, false), 0, "len={bad_len} refused");
        assert!(a.issue_kinds().contains("NoRoomForCrossover"), "len={bad_len}: {}", a.issue_kinds());
        a.set_route_join(&[1500.0, 6.0, 1500.0 + ok_len, y1]);
        assert_eq!(a.add_route(&[on(e, 1500.0, 6.0), on(e, 1500.0 + ok_len, y1)].concat(), &[], 1, false), 0, "len={ok_len}: {}", a.issues());
        assert!(a.w.net.is_crossover_single(singles(&a)[0]));
    }
}

/// T-5121 Stage 3: multi-piece manual crossovers spanning plain joints (mixed built/blueprint, opposite-oriented
/// halves, curved segments, and `Node -> Edge` / `Edge -> Node`), plus refusal when spanning an intermediate station.
#[test]
fn t5121_multi_piece_manual_crossovers_and_node_ends() {
    // 1. Mixed built + blueprint 4-track pieces across plain joint J at x=1500, non-adjacent 0->2 (1400..1600).
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(1500.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
    let e0 = (0..a.w.net.edge_count() as u32).find(|&q| a.w.net.edge_ok(q)).unwrap();
    let j = node_near(&a, 1500.0);
    assert_eq!(a.construct(&[e0], &[]), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[node_end(j, 1500.0, 0.0), free(3000.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
    let e1 = (0..a.w.net.edge_count() as u32).find(|&q| a.w.net.edge_ok(q) && q != e0).unwrap();
    let before = a.save();

    a.set_route_join(&[1400.0, 6.0, 1600.0, -2.0]);
    let pv = a.preview_route(&[on(e0, 1400.0, 6.0), on(e1, 1600.0, -2.0)].concat(), &[], 1, false);
    assert_eq!((pv[0], pv[3]), (1.0, 4.0), "multi-piece ghost: {}", a.issues());
    assert!((pv[2] - 200.0).abs() < 1.0, "multi-piece ghost len {}", pv[2]);
    assert!((pv[5] - 1400.0).abs() < 0.2 && (pv[6] - 6.0).abs() < 0.2, "ghost start");
    assert!((pv[17] - 1600.0).abs() < 0.2 && (pv[18] + 2.0).abs() < 0.2, "ghost end");

    a.set_route_join(&[1400.0, 6.0, 1600.0, -2.0]);
    assert_eq!(a.add_route(&[on(e0, 1400.0, 6.0), on(e1, 1600.0, -2.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let xo = singles(&a)[0];
    assert!(a.w.net.is_crossover_single(xo), "multi-piece is_crossover_single");
    assert_eq!(a.w.net.crossover(xo).map(|r| r.chain.len()), Some(2), "2-piece host chain");
    assert_eq!(a.w.net.edge_recs[xo as usize].recs()[0].off, Some(200), "midpoint +2 m");
    assert_eq!(overlap_count(&a), 0, "zero overlaps");
    assert!((a.w.net.edge_len[xo as usize] - 200.0).abs() < 0.5);
    let mut b = api();
    assert!(b.load(&a.save()));
    assert!(b.w.net.is_crossover_single(singles(&b)[0]));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), before, "undo restores mixed built/blueprint halves");

    // 2. Node -> Edge and Edge -> Node starting/ending directly on plain joint J.
    a.set_route_join(&[1500.0, 6.0, 1680.0, -2.0]);
    assert_eq!(a.add_route(&[node_end(j, 1500.0, 0.0), on(e1, 1680.0, -2.0)].concat(), &[], 1, false), 0, "Node->Edge: {}", a.issues());
    assert!(a.w.net.is_crossover_single(singles(&a)[0]));
    assert_eq!(overlap_count(&a), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), before);

    a.set_route_join(&[1320.0, 6.0, 1500.0, -2.0]);
    assert_eq!(a.add_route(&[on(e0, 1320.0, 6.0), node_end(j, 1500.0, 0.0)].concat(), &[], 1, false), 0, "Edge->Node: {}", a.issues());
    assert!(a.w.net.is_crossover_single(singles(&a)[0]));
    assert_eq!(overlap_count(&a), 0);
    assert_eq!(a.undo(), 0);

    // 3. Opposite-oriented pieces meeting at plain joint J (e0 eastbound 0->1500, e1 drawn westbound 3000->1500).
    let mut c = api();
    c.set_cash(1e9);
    assert_eq!(c.add_route(&[free(0.0, 0.0), free(1500.0, 0.0)].concat(), &[], 2, false), 0, "{}", c.issues());
    let ce0 = (0..c.w.net.edge_count() as u32).find(|&q| c.w.net.edge_ok(q)).unwrap();
    let cj = node_near(&c, 1500.0);
    assert_eq!(c.add_route(&[free(3000.0, 0.0), node_end(cj, 1500.0, 0.0)].concat(), &[], 2, false), 0, "{}", c.issues());
    let ce1 = (0..c.w.net.edge_count() as u32).find(|&q| c.w.net.edge_ok(q) && q != ce0).unwrap();
    assert_eq!(c.w.net.edge_b[ce0 as usize], cj);
    assert_eq!(c.w.net.edge_b[ce1 as usize], cj, "e1 runs opposite to e0");
    c.set_route_join(&[1420.0, 2.0, 1580.0, -2.0]);
    assert_eq!(c.add_route(&[on(ce0, 1420.0, 2.0), on(ce1, 1580.0, -2.0)].concat(), &[], 1, false), 0, "opposite-oriented: {}", c.issues());
    let cxo = singles(&c)[0];
    assert!(c.w.net.is_crossover_single(cxo));
    assert_eq!(overlap_count(&c), 0);
    assert_eq!(c.w.net.edge_recs[cxo as usize].recs()[0].off, None, "symmetric +2 -> -2 midpoint is 0");

    // 4. Spanning an intermediate node station is refused with CrossoverOnPlatform.
    let mut d = api();
    d.set_cash(1e9);
    assert_eq!(d.add_route(&[free(0.0, 0.0), free(1500.0, 0.0)].concat(), &[], 2, false), 0, "{}", d.issues());
    let de0 = (0..d.w.net.edge_count() as u32).find(|&q| d.w.net.edge_ok(q)).unwrap();
    let st = node_near(&d, 1500.0);
    assert_eq!(d.add_route(&[node_end(st, 1500.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", d.issues());
    let de1 = (0..d.w.net.edge_count() as u32).find(|&q| d.w.net.edge_ok(q) && q != de0).unwrap();
    assert_eq!(d.add_station(1, st, 1500.0, 0.0, 120, "Mid".into()), 0, "{}", d.issues());
    d.set_route_join(&[1350.0, 2.0, 1650.0, -2.0]);
    assert_ne!(d.add_route(&[on(de0, 1350.0, 2.0), on(de1, 1650.0, -2.0)].concat(), &[], 1, false), 0, "across station refused");
    assert!(d.issue_kinds().contains("CrossoverOnPlatform"), "got {}", d.issue_kinds());
}

/// T-5121 Stage 3: manual scissors (double) crossovers — both shared-node X (`Node -> Node` on 2-track and 4-track
/// bundles, with duplicate & same-slot refusal and independent deletion) and overlapping/staggered scissors splitting
/// an existing crossover's host piece.
#[test]
fn t5121_scissors_manual_crossovers_shared_and_overlapping() {
    // 1. Shared-node X scissors on a 2-track double (1500..1700) and a 4-track non-adjacent X (0->2 + 2->0).
    for (tracks, y_a, y_b, want_cm1, want_cm2) in [(2u8, 2.0, -2.0, None, None), (4u8, 6.0, -2.0, Some(200), Some(200))] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], tracks, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&q| a.w.net.edge_ok(q)).unwrap();
        // First diagonal: y_a (1500) -> y_b (1700)
        a.set_route_join(&[1500.0, y_a, 1700.0, y_b]);
        assert_eq!(a.add_route(&[on(e, 1500.0, y_a), on(e, 1700.0, y_b)].concat(), &[], 1, false), 0, "{}", a.issues());
        let s1 = singles(&a)[0];
        let (n1, n2) = nodes_of(&a, s1);
        let nodes_before = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).count();

        // Ghost preview of second diagonal on shared nodes [n1, n2]: y_b (1500) -> y_a (1700)
        a.set_route_join(&[1500.0, y_b, 1700.0, y_a]);
        let pv = a.preview_route(&[node_end(n1, 1500.0, 0.0), node_end(n2, 1700.0, 0.0)].concat(), &[], 1, false);
        assert_eq!((pv[0], pv[3]), (1.0, 4.0), "tracks={tracks} scissors ghost: {}", a.issues());
        assert!((pv[6] - y_b).abs() < 0.2 && (pv[18] - y_a).abs() < 0.2, "scissors ghost start/end rails");

        // Build second diagonal on shared nodes [n1, n2]
        a.set_route_join(&[1500.0, y_b, 1700.0, y_a]);
        assert_eq!(a.add_route(&[node_end(n1, 1500.0, 0.0), node_end(n2, 1700.0, 0.0)].concat(), &[], 1, false), 0, "tracks={tracks} scissors: {}", a.issues());
        let xs = singles(&a);
        assert_eq!(xs.len(), 2, "tracks={tracks}: two crossover singles");
        let s2 = xs.into_iter().find(|&s| s != s1).unwrap();
        let nodes_after = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).count();
        assert_eq!(nodes_after, nodes_before, "tracks={tracks}: shared nodes reused, no extra splits");
        assert!(a.w.net.is_crossover_single(s1) && a.w.net.is_crossover_single(s2), "tracks={tracks}: both crossover singles");
        assert_eq!(a.w.net.edge_recs[s1 as usize].recs()[0].off, want_cm1);
        assert_eq!(a.w.net.edge_recs[s2 as usize].recs()[0].off, want_cm2);
        assert_eq!(overlap_count(&a), 0, "tracks={tracks}: zero overlaps");

        // Duplicate diagonal (either direction) and same-slot overlay on [n1, n2] are both refused.
        for (lbl, j) in [
            ("dup fwd", [1500.0, y_a, 1700.0, y_b]),
            ("dup rev", [1700.0, y_b, 1500.0, y_a]),
            ("same slot", [1500.0, y_a, 1700.0, y_a]),
        ] {
            let ends = if lbl == "dup rev" {
                [node_end(n2, 1700.0, 0.0), node_end(n1, 1500.0, 0.0)].concat()
            } else {
                [node_end(n1, 1500.0, 0.0), node_end(n2, 1700.0, 0.0)].concat()
            };
            a.set_route_join(&j);
            assert_ne!(a.add_route(&ends, &[], 1, false), 0, "tracks={tracks} {lbl} refused");
            assert!(a.issue_kinds().contains("CrossingOverlap"), "tracks={tracks} {lbl}: {}", a.issue_kinds());
        }

        // Save/load preserves both diagonals; deleting s1 leaves s2 valid; deleting s2 clears all links.
        let mut b = api();
        assert!(b.load(&a.save()));
        assert_eq!(singles(&b).len(), 2);
        assert!(singles(&b).into_iter().all(|s| b.w.net.is_crossover_single(s)));
        assert_eq!(a.delete_edge(s1), 0, "{}", a.issues());
        assert!(a.w.net.is_crossover_single(s2), "s2 stays valid after deleting s1");
        assert_eq!(a.delete_edge(s2), 0, "{}", a.issues());
        assert!(singles(&a).is_empty());
    }

    // 2. Overlapping/staggered scissors: s1 on 1400..1600 (0->1), s2 on 1500..1700 (1->0) splits s1's host piece.
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&q| a.w.net.edge_ok(q)).unwrap();
    a.set_route_join(&[1400.0, 2.0, 1600.0, -2.0]);
    assert_eq!(a.add_route(&[on(e, 1400.0, 2.0), on(e, 1600.0, -2.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let s1 = singles(&a)[0];
    let (n1, n3) = nodes_of(&a, s1);
    let mid = half_at(&a, n1, false);
    let east = half_at(&a, n3, false);
    let before_s2 = a.save();

    a.set_route_join(&[1500.0, -2.0, 1700.0, 2.0]);
    assert_eq!(a.add_route(&[on(mid, 1500.0, -2.0), on(east, 1700.0, 2.0)].concat(), &[], 1, false), 0, "overlapping scissors: {}", a.issues());
    let xs = singles(&a);
    assert_eq!(xs.len(), 2);
    let s2 = xs.into_iter().find(|&s| s != s1).unwrap();
    assert!(a.w.net.is_crossover_single(s1) && a.w.net.is_crossover_single(s2), "both overlapping crossovers valid");
    assert_eq!(a.w.net.crossover(s1).map(|r| r.chain.len()), Some(2), "s1 host split into 2 pieces");
    assert_eq!(a.w.net.crossover(s2).map(|r| r.chain.len()), Some(2), "s2 spans 2 host pieces");
    assert_eq!(overlap_count(&a), 0, "zero overlaps");
    let mut b = api();
    assert!(b.load(&a.save()));
    assert!(singles(&b).into_iter().all(|s| b.w.net.is_crossover_single(s)));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), before_s2, "undo restores s1 single-piece host");
}

/// T-5121 Stage 3: `plan_crossover` sets the midpoint `TrackRec::off` on off-centre 3+ bundle crossovers, matching
/// manual crossovers via the shared `crossover_single_data` helper.
#[test]
fn t5121_auto_plan_crossover_sets_midpoint_offset() {
    for (clicks, want_cm) in [([1500.0, 1700.0], Some(400)), ([1700.0, 1500.0], Some(-400))] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&q| a.w.net.edge_ok(q)).unwrap();
        let plan = a.plan_crossover(e, clicks, [0, 1], 3, false).expect("plan_crossover 0->1");
        assert_eq!(a.run(Op::Batch(plan.ops)), 0, "{}", a.issues());
        assert_eq!(a.w.net.edge_recs[plan.single as usize].recs()[0].off, want_cm, "{clicks:?}: midpoint off");
        assert!(a.w.net.is_crossover_single(plan.single));
    }
}

/// T-5208: aggressive auto-turnback fitting shrinks down to `min_radius` (~19.6 m on Regular 4 m pitch) and ignores
/// `BRANCH_CLEAR` at piece ends / flat crossings when normal 40 km/h placement does not fit.
#[test]
fn t5208_aggressive_turnback_fits_tight_and_near_crossing() {
    // 1. Tight 400 m piece with W at 120 (60..180) and E at 280 (220..340): previously refused under 40 km/h + BRANCH_CLEAR.
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(400.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 120.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 280.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 120.0), node_near(&a, 280.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    assert!(!singles(&a).is_empty(), "tight termini get aggressive auto-crossover");

    // 2. Flat crossing right outside the arrival side of a buffer-stop terminus (only 45 m to crossing, 55 m total):
    // normal auto-crossover banned ±20 m around the crossing, leaving 25 m < 42.2 m; aggressive fits overlapping it.
    // (A at 300 and B at 2000 are far enough apart that B lays its own turnback rather than sharing A's under R73.)
    let mut b = api();
    b.set_cash(1e9);
    assert_eq!(b.add_route(&[free(0.0, 0.0), free(2000.0, 0.0)].concat(), &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(b.add_station(3, eb, 300.0, 0.0, 120, "A".into()), 0, "{}", b.issues());
    let end_e = node_near(&b, 2000.0);
    assert_eq!(b.add_station(1, end_e, 2000.0, 0.0, 120, "B".into()), 0, "{}", b.issues());
    // Cross the corridor with a flat crossing at x = 1860 (20 m west of B's platform end at 1880) and x = 1810
    assert_eq!(b.add_route(&[free(1860.0, -200.0), free(1860.0, 200.0)].concat(), &[], 1, false), 0, "{}", b.issues());
    assert_eq!(b.add_route(&[free(1810.0, -200.0), free(1810.0, 200.0)].concat(), &[], 1, false), 0, "{}", b.issues());
    let na = node_near(&b, 300.0);
    let lb = b.new_line_id();
    assert_eq!(b.set_line_with_trains(lb, &[na, end_e], 4, 2, 0, 30.0, 180.0, 0, 0, "L2".into()), 0, "{}", b.issues());
    assert!(!b.line_broken(lb));
    let xos: Vec<u32> = singles(&b).into_iter().filter(|&s| b.w.net.is_crossover_single(s)).collect();
    assert_eq!(xos.len(), 2, "aggressive crossover fits through flat crossings: {xos:?}");
}

/// T-5208: a mid-corridor terminus sandwiched with zero room for a crossover never refuses with `NoRoomForCrossovers`
/// when the line can already turn around farther down the track past intermediate stations; and when tight room DOES
/// exist at the mid-corridor terminus, it still builds a short-turn crossover aggressively.
#[test]
fn t5208_mid_corridor_terminus_distant_turnback_and_aggressive_short_turn() {
    // 1. Zero room around C (B at 1000, C at 1130, D at 1260 -> 10 m between platforms, < 19.6 m),
    // while Line 1 already turns around at E (2500) past intermediate station D.
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 400.0, 0.0, 120, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 1000.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 1130.0, 0.0, 120, "C".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 1260.0, 0.0, 120, "D".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 2500.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (na, nc, ne) = (node_near(&a, 400.0), node_near(&a, 1130.0), node_near(&a, 2500.0));
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[na, ne], 4, 2, 0, 30.0, 180.0, 0, 0, "L1".into()), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "L1 lays crossovers at A and E");

    // Line 2 terminates at C (sandwiched tightly between B and D): must succeed without cramming a crossover into the
    // 10 m gap at C. Under R27 (T-5348), L2 no longer turns at non-stop station E, and L1's arrival crossover at E is
    // < shunt_m from E, so L2 lays a crossover in the open stretch past D (never in 1000..1260).
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[na, nc], 4, 2, 0, 30.0, 180.0, 0, 0, "L2".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l2));
    assert_eq!(singles(&a).len(), 3, "A reuses its crossover; C lays one in open room past D");
    assert!(
        singles(&a).iter().all(|&s| {
            let x = 0.5 * (a.w.net.node_x[a.w.net.edge_a[s as usize] as usize] + a.w.net.node_x[a.w.net.edge_b[s as usize] as usize]);
            !(1000.0..=1260.0).contains(&x)
        }),
        "no crossover crammed into 10 m gap at C"
    );

    // 2. When C DOES have tight room (30 m between B and C: B at 1000, C at 1150, D at 1280) AND E has a distant
    // turnback, Line 2 still aggressively builds a short-turn crossover on C's arrival side!
    let mut b = api();
    b.set_cash(1e9);
    assert_eq!(b.add_route(&[free(0.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(b.add_station(3, eb, 400.0, 0.0, 120, "A".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, eb, 1000.0, 0.0, 120, "B".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, eb, 1150.0, 0.0, 120, "C".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, eb, 1280.0, 0.0, 120, "D".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, eb, 2500.0, 0.0, 120, "E".into()), 0, "{}", b.issues());
    let (na, nc, ne) = (node_near(&b, 400.0), node_near(&b, 1150.0), node_near(&b, 2500.0));
    let l1 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l1, &[na, ne], 4, 2, 0, 30.0, 180.0, 0, 0, "L1".into()), 0, "{}", b.issues());
    assert_eq!(singles(&b).len(), 2);
    let l2 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l2, &[na, nc], 4, 2, 0, 30.0, 180.0, 0, 0, "L2".into()), 0, "{}", b.issues());
    assert!(!b.line_broken(l2));
    assert_eq!(singles(&b).len(), 3, "aggressive short-turn crossover built in 30 m gap before C (T-5294 dropped)");
}

/// T-5233: a 2-stop line whose termini get auto-built crossovers must reverse over those crossovers rather than
/// detouring around a faster-than-600s far end loop (both with and without an intermediate station before the loop).
#[test]
fn t5233_terminus_crossover_beats_far_end_loop() {
    for with_mid_station in [true, false] {
        let mut a = api();
        a.set_cash(1e9);
        // Double-track stem from 0 to 3000, with a ~2 km loop off the east end (node at 3000)
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        let j = a.w.net.edge_b[e as usize];
        // Attach a 2-track loop off J: J -> (3600, 500) -> (4200, 0) -> (3600, -500) -> J
        let loop_pts = [
            node_end(j, 3000.0, 0.0),
            free(3600.0, 500.0),
            free(4200.0, 0.0),
            free(3600.0, -500.0),
            node_end(j, 3000.0, 0.0),
        ]
        .concat();
        assert_eq!(a.add_route(&loop_pts, &[], 2, false), 0, "loop: {}", a.issues());
        assert_eq!(a.add_station(3, e, 400.0, 0.0, 120, "A".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(3, e, 1400.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
        if with_mid_station {
            assert_eq!(a.add_station(3, e, 2400.0, 0.0, 120, "Madara".into()), 0, "{}", a.issues());
        }
        let (na, nb) = (node_near(&a, 400.0), node_near(&a, 1400.0));
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[na, nb], 4, 2, 0, 30.0, 180.0, 0, 0, "L4".into()), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "with_mid={with_mid_station}: line must not be broken");
        assert_eq!(singles(&a).len(), 2, "with_mid={with_mid_station}: crossovers built at both termini");
        let fwd = a.w.net.line_path(l).to_vec();
        let (_, back) = a.w.net.back_run(l).expect("return run");
        assert!(
            a.w.net.steps_on(*fwd.last().unwrap(), back[0]),
            "with_mid={with_mid_station}: return must reverse at B over crossover, not continue around far end loop"
        );
        assert!(
            a.w.net.steps_on(*back.last().unwrap(), fwd[0]),
            "with_mid={with_mid_station}: forward must reverse at A over crossover"
        );
        let back_len: f64 = back.iter().map(|&p| a.w.net.entry_len(p)).sum();
        assert!(
            back_len < 1500.0,
            "with_mid={with_mid_station}: return path should be ~1 km via crossover, not around far loop (got {back_len:.0} m)"
        );
    }
}

/// T-5260: manual crossovers right next to an island station fit across spread tapers, loose end nodes, narrowing
/// nodes, and branch nodes without false `CrossingOverlap` refusals (while same-slot draws are still refused).
#[test]
fn t5260_manual_crossover_next_to_island_station_across_end_nodes_and_tapers() {
    use super::draw::TEMPLATE_ISLAND;

    // 1. Island station near a loose end node: Edge -> Node and Node -> Edge across the spread taper.
    for reverse in [false, true] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(600.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&q| a.w.net.edge_ok(q)).unwrap();
        let nb = a.w.net.edge_b[e as usize];
        // Platform 340..460, spread taper extends toward loose end nb at 600.
        assert_eq!(a.add_station_as(3, e, 400.0, 0.0, 120, "Term".into(), TEMPLATE_ISLAND, 2, 400.0, 0.0), 0, "{}", a.issues());
        let st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0).unwrap();
        assert!(!a.w.net.station_spread(st).unwrap().is_empty(), "island station has spread taper");

        // Same-slot draw to loose end is still refused with CrossingOverlap.
        if !reverse {
            a.set_route_pick(&[e as f64, 0.0, 470.0, -1.0, e as f64, 0.0, 600.0, -1.0]);
            assert_ne!(a.add_route(&[on(e, 470.0, 0.0), node_end(nb, 600.0, 0.0)].concat(), &[], 1, false), 0);
            assert!(a.issue_kinds().contains("CrossingOverlap"), "same-slot to loose end: {}", a.issue_kinds());
        }

        let (ends, pick) = if !reverse {
            ([on(e, 470.0, 0.0), node_end(nb, 600.0, 0.0)].concat(), [e as f64, 0.0, 470.0, -1.0, e as f64, 1.0, 600.0, -1.0])
        } else {
            ([node_end(nb, 600.0, 0.0), on(e, 470.0, 0.0)].concat(), [e as f64, 1.0, 600.0, -1.0, e as f64, 0.0, 470.0, -1.0])
        };
        a.set_route_pick(&pick);
        let pv = a.preview_route(&ends, &[], 1, false);
        assert_eq!(pv[0], 1.0, "reverse={reverse} preview ok: {}", a.issues());
        a.set_route_pick(&pick);
        assert_eq!(a.add_route(&ends, &[], 1, false), 0, "reverse={reverse} add_route: {}", a.issues());
        let xs = singles(&a);
        assert_eq!(xs.len(), 1, "reverse={reverse}: one crossover single");
        assert!(a.w.net.is_crossover_single(xs[0]), "reverse={reverse}: recognized crossover");
        assert_eq!(overlap_count(&a), 0, "reverse={reverse}: zero overlaps");
        assert!(!a.w.net.station_spread(st).unwrap().is_empty(), "reverse={reverse}: spread preserved");
    }

    // 2. Island station right next to a narrowing node (2-track -> 1-track tail): crossover to narrowing node fits.
    let mut b = api();
    b.set_cash(1e9);
    assert_eq!(b.add_route(&[free(0.0, 0.0), free(600.0, 0.0)].concat(), &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&q| b.w.net.edge_ok(q)).unwrap();
    let nb = b.w.net.edge_b[eb as usize];
    assert_eq!(b.add_station_as(3, eb, 400.0, 0.0, 120, "Narrow".into(), TEMPLATE_ISLAND, 2, 400.0, 0.0), 0, "{}", b.issues());
    b.set_route_pick(&[eb as f64, 0.0, 600.0, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    assert_eq!(b.add_route(&[node_end(nb, 600.0, 0.0), free(900.0, 0.0)].concat(), &[], 1, false), 0, "tail: {}", b.issues());
    b.set_route_pick(&[eb as f64, 0.0, 470.0, -1.0, eb as f64, 1.0, 600.0, -1.0]);
    assert_eq!(b.add_route(&[on(eb, 470.0, 0.0), node_end(nb, 600.0, 0.0)].concat(), &[], 1, false), 0, "narrowing node: {}", b.issues());
    let x_singles: Vec<u32> = singles(&b).into_iter().filter(|&s| b.w.net.is_crossover_single(s)).collect();
    assert_eq!(x_singles.len(), 1, "crossover fitted before narrowing node");
    assert_eq!(overlap_count(&b), 0);

    // 3. Island station right next to a branch node (2-track continues onto 2-track + 1-track branch splits off):
    // crossover spanning across the branch node fits cleanly.
    let mut c = api();
    c.set_cash(1e9);
    assert_eq!(c.add_route(&[free(0.0, 0.0), free(1000.0, 0.0)].concat(), &[], 2, false), 0, "{}", c.issues());
    let ec = (0..c.w.net.edge_count() as u32).find(|&q| c.w.net.edge_ok(q)).unwrap();
    assert_eq!(c.add_station_as(3, ec, 250.0, 0.0, 120, "Br".into(), TEMPLATE_ISLAND, 2, 250.0, 0.0), 0, "{}", c.issues());
    // Branch a 1-track siding off slot 0 at s = 510 (past the spread taper).
    c.set_route_pick(&[ec as f64, 0.0, 510.0, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    assert_eq!(c.add_route(&[on(ec, 510.0, 0.0), free(800.0, 250.0)].concat(), &[], 1, false), 0, "branch: {}", c.issues());
    let br_node = node_near(&c, 510.0);
    let e_left = c.w.net.node_ports[br_node as usize]
        .ends()
        .iter()
        .map(|&p| p >> 1)
        .find(|&q| c.w.net.edge_recs[q as usize].n() == 2 && c.w.net.node_x[c.w.net.edge_a[q as usize] as usize] < 100.0)
        .unwrap();
    let e_right = c.w.net.node_ports[br_node as usize]
        .ends()
        .iter()
        .map(|&p| p >> 1)
        .find(|&q| c.w.net.edge_recs[q as usize].n() == 2 && q != e_left)
        .unwrap();
    // Draw manual crossover from e_left (s = 470, right past platform) across br_node onto e_right (s = 60 -> world x = 570).
    c.set_route_pick(&[e_left as f64, 0.0, 470.0, -1.0, e_right as f64, 1.0, 60.0, -1.0]);
    assert_eq!(c.add_route(&[on(e_left, 470.0, 0.0), on(e_right, 570.0, 0.0)].concat(), &[], 1, false), 0, "across branch node: {}", c.issues());
    let cxo: Vec<u32> = singles(&c).into_iter().filter(|&s| c.w.net.is_crossover_single(s)).collect();
    assert_eq!(cxo.len(), 1, "crossover fitted across branch node");
    assert_eq!(overlap_count(&c), 0);

    // 4. Node -> Node crossover between two loose end nodes on a standalone 2-track segment.
    let mut d = api();
    d.set_cash(1e9);
    assert_eq!(d.add_route(&[free(0.0, 0.0), free(120.0, 0.0)].concat(), &[], 2, false), 0, "{}", d.issues());
    let ed = (0..d.w.net.edge_count() as u32).find(|&q| d.w.net.edge_ok(q)).unwrap();
    let (da, db) = (d.w.net.edge_a[ed as usize], d.w.net.edge_b[ed as usize]);
    d.set_route_pick(&[ed as f64, 0.0, 0.0, -1.0, ed as f64, 1.0, 120.0, -1.0]);
    assert_eq!(d.add_route(&[node_end(da, 0.0, 0.0), node_end(db, 120.0, 0.0)].concat(), &[], 1, false), 0, "node->node loose: {}", d.issues());
    assert_eq!(singles(&d).len(), 1);
    assert!(d.w.net.is_crossover_single(singles(&d)[0]));
    assert_eq!(overlap_count(&d), 0);
}

/// T-5228: a short-turning line on a third-track bay at a through station lays its crossovers cleanly without
/// splitting an existing crossover host, and a line turning in-place on a two-way middle track lays no bogus crossovers.
#[test]
fn t5228_third_track_bay_turnback_at_through_station() {
    // 1. 3-track corridor [WB, Two-way, EB]: N1 through on outer tracks, N short-turning on middle two-way track.
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(2400.0, 0.0)].concat(), &[], 3, false), 0, "{}", a.issues());
    let e0 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let mid_key = a.w.net.edge_recs[e0 as usize].recs()[1].key;
    assert_eq!(a.add_station(3, e0, 400.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e0, 1200.0, 0.0, 120, "Fulton".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e0, 2000.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, f, es) = (node_near(&a, 400.0), node_near(&a, 1200.0), node_near(&a, 2000.0));
    assert_eq!(a.add_station_platform(w, mid_key, 1.0, 3, 3), 0, "mid plat W: {}", a.issues());
    assert_eq!(a.add_station_platform(f, mid_key, 1.0, 3, 3), 0, "mid plat F: {}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let n1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(n1, &[w, f, es], 4, 2, 0, 30.0, 180.0, 0, 0, "N1".into()), 0, "{}", a.issues());
    a.finalize_line_crossovers(n1);
    assert_eq!(singles(&a).len(), 1, "N1 turns on the middle two-way track at W and lays 1 crossover at E");

    let n = a.new_line_id();
    assert_eq!(a.set_line_with_trains(n, &[], 4, 2, 0, 30.0, 180.0, 0, 0, "N".into()), 0, "{}", a.issues());
    // Pin N to the middle two-way track at both W and Fulton so it runs entirely on the two-way bay track.
    assert_eq!(a.set_line_exact(n, true), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(n, w, 0, mid_key as u32), 0, "{}", a.issues());
    assert_eq!(a.platform_stop(n, f, 0, mid_key as u32), 0, "{}", a.issues());
    a.finalize_line_crossovers(n);
    assert!(!a.line_broken(n));
    let fwd = a.w.net.line_path(n).to_vec();
    let (_, back) = a.w.net.back_run(n).expect("N return run");
    assert_eq!(crate::track::net::path_key(*fwd.last().unwrap()), mid_key, "N arrives at Fulton on middle two-way track");
    assert_eq!(crate::track::net::path_key(back[0]), mid_key, "N departs Fulton on middle two-way track");
    assert!(a.w.net.turn_ok(*fwd.last().unwrap(), back[0]), "N turns in-place on middle two-way track at Fulton");
    assert_eq!(singles(&a).len(), 1, "two-way bay turnback must not lay bogus crossovers: {:?}", singles(&a));

    // 2. 2-track corridor + Add a track on Fulton's piece (Fulton Complex: N1 through on tracks 1-2, N/N2 turning on 3rd-track bay).
    let mut b = api();
    b.set_auto_crossovers(true);
    b.set_cash(1e9);
    assert_eq!(b.add_route(&[free(0.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(b.add_station(3, eb, 400.0, 0.0, 120, "W".into()), 0, "{}", b.issues());
    // (Fulton over 900 m past N1's W crossover, so N lays its own turnback there rather than turn on it, T-5424)
    assert_eq!(b.add_station(3, eb, 1700.0, 0.0, 120, "Fulton".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, eb, 2600.0, 0.0, 120, "E".into()), 0, "{}", b.issues());
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let (wb, fb, eeb) = (node_near(&b, 400.0), node_near(&b, 1700.0), node_near(&b, 2600.0));
    let bn1 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(bn1, &[wb, fb, eeb], 4, 2, 0, 30.0, 180.0, 0, 0, "N1".into()), 0, "{}", b.issues());
    b.finalize_line_crossovers(bn1);

    // Add a 3rd track on Fulton's segment (between N1's West and East crossovers) and add a platform on the new track.
    let f_edge = b.w.net.anchor_of(fb).unwrap().0;
    assert_eq!(b.add_track(&[f_edge], 1), 0, "add_track: {}", b.issues());
    assert_eq!(b.construct_all(), 0, "construct 3rd track: {}", b.issues());
    let f_edge_now = b.w.net.anchor_of(fb).unwrap().0;
    let bay_key = b.w.net.edge_recs[f_edge_now as usize].recs()[0].key;
    assert_eq!(b.add_station_platform(fb, bay_key, -1.0, 3, 3), 0, "add bay platform: {}", b.issues());
    assert_eq!(b.construct_all(), 0, "construct bay platform: {}", b.issues());

    let bn = b.new_line_id();
    assert_eq!(b.set_line_with_trains(bn, &[wb, fb], 4, 2, 0, 30.0, 180.0, 0, 0, "N".into()), 0, "{}", b.issues());
    b.finalize_line_crossovers(bn);
    assert_eq!(singles(&b).len(), 3, "N1 (2) + N initial turnback at F (1) (T-5294 dropped)");

    // Move N onto the 3rd-track bay via Exact Stops.
    assert_eq!(b.set_line_exact(bn, true), 0, "exact N: {}", b.issues());
    assert_eq!(b.platform_stop(bn, fb, 0, bay_key as u32), 0, "move N to bay: {} ({})", b.issues(), b.issue_kinds());
    b.finalize_line_crossovers(bn);
    assert!(!b.line_broken(bn), "N must not be broken on bay");
    assert!(!b.line_broken(bn1), "N1 must stay intact on tracks 1-2");
    let bn_fwd = b.w.net.line_path(bn).to_vec();
    let (_, bn_back) = b.w.net.back_run(bn).expect("N return run from bay");
    assert_eq!(crate::track::net::path_key(*bn_fwd.last().unwrap()), bay_key, "N arrives at Fulton on bay track");
    assert_eq!(crate::track::net::path_key(bn_back[0]), bay_key, "N departs Fulton from bay track");
    assert!(b.w.net.steps_on(*bn_fwd.last().unwrap(), bn_back[0]), "N physically reverses on bay track");

    // Every crossover single must still have an intact single host piece between its endpoints (none split!).
    for xo in singles(&b) {
        assert!(b.w.net.edge_built[xo as usize], "crossover {xo} must be built after finalize");
        assert!(b.w.net.crossover(xo).and_then(|r| r.only_host()).is_some(), "crossover {xo} must not have its host split");
    }
    let xo_after_n = singles(&b).len();

    // Second short-turning line N2 pinned to the same bay reuses the bay crossovers cleanly.
    let bn2 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(bn2, &[wb, fb], 4, 2, 0, 30.0, 180.0, 0, 0, "N2".into()), 0, "{}", b.issues());
    assert_eq!(b.set_line_exact(bn2, true), 0, "exact N2: {}", b.issues());
    assert_eq!(b.platform_stop(bn2, fb, 0, bay_key as u32), 0, "move N2 to bay: {}", b.issues());
    b.finalize_line_crossovers(bn2);
    assert!(!b.line_broken(bn2));
    assert_eq!(singles(&b).len(), xo_after_n, "N2 reuses N's bay crossovers without adding extras");
    // T-5800: lines turning on their own 3rd-track bay pay no CROSS_TURN_S (no through line uses the bay track).
    b.w.settle_owed();
    let cap = &b.w.svc.cap;
    let tr = (0..cap.res.len()).filter(|&r| cap.res[r].node == fb && cap.res[r].kind == crate::track::capacity::ResKind::Terminus)
        .max_by(|&a, &b| cap.users_of(a)[0].occ.total_cmp(&cap.users_of(b)[0].occ)).expect("Fulton Terminus");
    let bay_users = cap.users_of(tr);
    let want_bay_occ = crate::track::upgrades::pooled_turn_s(180.0, crate::track::params::TERMINUS_MARGIN_S, crate::track::capacity::turn_places(&b.w.net, fb, true) as f64);
    assert_eq!(bay_users.len(), 2, "bay owners only: {bay_users:?}");
    assert!(bay_users.iter().all(|u| u.owner && (u.occ - want_bay_occ).abs() < 1e-9), "no crossing charge on own bay: {bay_users:?} vs {want_bay_occ}");
    assert!(!cap.cross_turn(tr), "no cross_turn flag on own bay");

    // 3. Way B: 3-track corridor narrowed to 2-track east of Fulton (middle track deleted between Fulton and E),
    // N1 through on outer tracks, N and N2 short-turning from W onto Fulton's middle 3rd-track bay.
    let mut c = api();
    c.set_auto_crossovers(true);
    c.set_cash(1e9);
    assert_eq!(c.add_route(&[free(0.0, 0.0), free(2800.0, 0.0)].concat(), &[], 3, false), 0, "{}", c.issues());
    let ec = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    let mid_key_c = c.w.net.edge_recs[ec as usize].recs()[1].key;
    assert_eq!(c.add_station(3, ec, 400.0, 0.0, 120, "W".into()), 0, "{}", c.issues());
    assert_eq!(c.add_station(3, ec, 1400.0, 0.0, 120, "Fulton".into()), 0, "{}", c.issues());
    assert_eq!(c.add_station(3, ec, 2400.0, 0.0, 120, "E".into()), 0, "{}", c.issues());
    let (wc, fc, eec) = (node_near(&c, 400.0), node_near(&c, 1400.0), node_near(&c, 2400.0));
    assert_eq!(c.add_station_platform(fc, mid_key_c, 1.0, 3, 3), 0, "mid plat Fulton: {}", c.issues());
    assert_eq!(c.construct_all(), 0, "{}", c.issues());
    // Narrow Fulton..E (part 2) to 2 tracks by deleting the middle track (slot 1).
    let ec_now = c.w.net.anchor_of(fc).unwrap().0;
    assert_eq!(c.delete_track_parts(&[ec_now], &[1], &[2]), 0, "narrow Fulton..E: {}", c.issues());
    let cn1 = c.new_line_id();
    assert_eq!(c.set_line_with_trains(cn1, &[wc, fc, eec], 4, 2, 0, 30.0, 180.0, 0, 0, "N1".into()), 0, "{}", c.issues());
    c.finalize_line_crossovers(cn1);
    let cn = c.new_line_id();
    assert_eq!(c.set_line_with_trains(cn, &[wc, fc], 4, 2, 0, 30.0, 180.0, 0, 0, "N".into()), 0, "{}", c.issues());
    c.finalize_line_crossovers(cn);
    // Move N onto Fulton's middle bay track via Exact Stops (N still uses outer tracks at W).
    assert_eq!(c.set_line_exact(cn, true), 0, "exact N (Way B): {}", c.issues());
    assert_eq!(c.platform_stop(cn, fc, 0, mid_key_c as u32), 0, "move N to middle bay: {} ({})", c.issues(), c.issue_kinds());
    c.finalize_line_crossovers(cn);
    assert!(!c.line_broken(cn), "N must not be broken on Way B bay");
    assert!(!c.line_broken(cn1), "N1 must stay intact on Way B outer tracks");
    let cn_fwd = c.w.net.line_path(cn).to_vec();
    let (_, cn_back) = c.w.net.back_run(cn).expect("N return run from Way B bay");
    assert_eq!(crate::track::net::path_key(*cn_fwd.last().unwrap()), mid_key_c, "N arrives at Fulton on middle bay");
    assert_eq!(crate::track::net::path_key(cn_back[0]), mid_key_c, "N departs Fulton on middle bay");
    assert!(c.w.net.turn_ok(*cn_fwd.last().unwrap(), cn_back[0]), "N turns in-place on Way B middle bay");
    for xo in singles(&c) {
        assert!(c.w.net.edge_built[xo as usize], "Way B crossover {xo} must be built after finalize");
        assert!(c.w.net.crossover(xo).and_then(|r| r.only_host()).is_some(), "Way B crossover {xo} must not have its host split");
    }
    let xo_after_cn = singles(&c).len();
    let cn2 = c.new_line_id();
    assert_eq!(c.set_line_with_trains(cn2, &[wc, fc], 4, 2, 0, 30.0, 180.0, 0, 0, "N2".into()), 0, "{}", c.issues());
    assert_eq!(c.set_line_exact(cn2, true), 0, "exact N2 (Way B): {}", c.issues());
    assert_eq!(c.platform_stop(cn2, fc, 0, mid_key_c as u32), 0, "move N2 to middle bay: {}", c.issues());
    c.finalize_line_crossovers(cn2);
    assert!(!c.line_broken(cn2));
    assert_eq!(singles(&c).len(), xo_after_cn, "Way B N2 reuses N's bay crossovers without adding extras");
}

/// T-5294: on a 4-track `W,W,E,E` corridor, a first line with 4-track island termini shifts onto the adjacent inner
/// pair `[1, 2]` instead of laying a cross-corridor 0.36 km `1 <-> 4` diagonal across inner tracks, placing a station
/// on a crossover host piece whose single touches/crosses that platform slot is refused, and a multi-line 2-track
/// terminus opens its paired directional track via a facing crossover so both lines use distinct tracks.
#[test]
fn t5294_no_cross_corridor_auto_xo_and_multi_line_terminus_paired_track() {
    use super::draw::TEMPLATE_ISLAND;
    use crate::track::net::{path_edge, path_key};

    // 1. 4-track W,W,E,E corridor with two 4-track island stations: Local uses adjacent inner pair [1, 2],
    //    never laying a cross-corridor 0 <-> 3 diagonal across inner tracks.
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e10);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(2400.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.w.net.slot_ways(e), vec![2, 2, 1, 1], "bare 4-track defaults to W,W,E,E");
    assert_eq!(a.add_station_as(3, e, 400.0, 0.0, 200, "Horace Harding".into(), TEMPLATE_ISLAND, 4, 400.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "New York Av".into(), TEMPLATE_ISLAND, 4, 2000.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (hh, ny) = (node_near(&a, 400.0), node_near(&a, 2000.0));

    let local = a.new_line_id();
    assert_eq!(a.set_line_with_trains(local, &[hh, ny], 6, 4, 2, 30.0, 180.0, 0, 0, "Local".into()), 0, "{}", a.issues());
    a.finalize_line_crossovers(local);
    assert!(!a.line_broken(local));
    let xos = singles(&a);
    assert_eq!(xos.len(), 2, "two adjacent turnback crossovers on [1, 2]: {xos:?}");
    for &xo in &xos {
        assert!(a.w.net.edge_len[xo as usize] < 250.0, "adjacent crossover should not be a 0.36 km diagonal: {} m", a.w.net.edge_len[xo as usize]);
        let host = a.w.net.crossover(xo).and_then(|r| r.only_host()).expect("crossover has host");
        // Outer tracks 0 and 3 remain one-way and untouched; inner pair [1, 2] carries the line.
        assert_eq!(a.w.net.slot_ways(host), vec![2, 2, 1, 1], "host piece ways stay W,W,E,E");
    }
    let fwd = a.w.net.line_path(local);
    let last_slot = a.w.net.edge_recs[path_edge(*fwd.last().unwrap()) as usize].slot_of(path_key(*fwd.last().unwrap()));
    assert!(matches!(last_slot, Some(1) | Some(2)), "Local should run on adjacent inner pair [1, 2], got {last_slot:?}");

    // Placing a station on top of a crossover host piece whose single touches its platform slot must be refused.
    let host0 = a.w.net.crossover(xos[0]).and_then(|r| r.only_host()).unwrap();
    let mid_s = a.w.net.edge_len[host0 as usize] * 0.5;
    let (mx, my, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(host0), mid_s);
    assert_ne!(a.add_station_as(3, host0, mx, my, 120, "OnXo".into(), TEMPLATE_ISLAND, 4, mx, my), 0, "station on crossover host must be refused");

    // 2. Multi-line 2-track terminus (T-5294 dropped -> Rule 1 Terminal scissors): a plain non-Terminal shared
    //    terminus reuses WN's 1 trailing crossover; upgrading Meadow Circle to Terminal lays the opposing facing leg.
    let mut b = api();
    b.set_auto_crossovers(true);
    b.set_cash(1e10);
    assert_eq!(b.add_route(&[free(0.0, 0.0), free(2400.0, 0.0)].concat(), &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(b.add_station(3, eb, 400.0, 0.0, 120, "West".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, eb, 1200.0, 0.0, 120, "Mid".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, eb, 2000.0, 0.0, 120, "Meadow Circle".into()), 0, "{}", b.issues());
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let (west, mid, mc) = (node_near(&b, 400.0), node_near(&b, 1200.0), node_near(&b, 2000.0));

    let wn = b.new_line_id();
    assert_eq!(b.set_line_with_trains(wn, &[west, mc], 4, 2, 0, 30.0, 180.0, 0, 0, "WN".into()), 0, "{}", b.issues());
    b.finalize_line_crossovers(wn);
    assert_eq!(singles(&b).len(), 2, "single-line termini get 1 trailing crossover each");

    let en = b.new_line_id();
    assert_eq!(b.set_line_with_trains(en, &[mid, mc], 4, 2, 0, 30.0, 180.0, 0, 0, "EN".into()), 0, "{}", b.issues());
    assert!(!b.line_broken(en));
    // (Mid turns on WN's crossover too: an existing one within ~900 m beats laying another, T-5424)
    assert_eq!(singles(&b).len(), 2, "EN reuses WN's trailing crossovers (1 at West + 1 at MC)");

    assert_eq!(b.set_station_upgrade(&[mc], crate::track::upgrades::TERMINAL, true), 0, "{}", b.issues());
    assert_eq!(singles(&b).len(), 3, "Rule 1: Terminal Meadow Circle gets both scissors legs (2 at MC + 1 at West)");

    // Removing EN leaves WN's crossovers and Terminal MC's built scissors.
    assert_eq!(b.remove_line(en), 0, "{}", b.issues());
    assert_eq!(singles(&b).len(), 3, "built Terminal scissors stay");
    assert!(!b.line_broken(wn));
}

/// Unpack `LINE_ALT` rows from `line_polylines_of(&[l])` (alternate platform & opposing crossover leg at Terminal scissors).
fn line_alt_rows(a: &TrackApi, l: u32) -> Vec<Vec<f64>> {
    use super::polylines::{LINE_ALT, LINE_STRIDE, LINE_STROKE};
    let buf = a.line_polylines_of(&[l]);
    if buf.is_empty() {
        return vec![];
    }
    let n = buf[0] as usize;
    buf[1..1 + n * LINE_STRIDE]
        .chunks(LINE_STRIDE)
        .filter(|r| r[8] as u32 & LINE_ALT != 0 && r[8] as u32 & LINE_STROKE == 0)
        .map(|r| r.to_vec())
        .collect()
}

/// Count how many platform rows in `station_picture(station)` list `line`.
fn picture_line_platforms(a: &TrackApi, station: u32, line: u32) -> usize {
    let pic = a.station_picture(station);
    if pic.len() < 2 {
        return 0;
    }
    let groups = pic[1] as usize;
    let mut k = 2usize;
    let mut hits = 0usize;
    for _ in 0..groups {
        let rows = pic[k + 4] as usize;
        k += 5;
        for _ in 0..rows {
            let nl = pic[k + 7] as usize;
            let lines = &pic[k + PICTURE_ROW..k + PICTURE_ROW + nl];
            if lines.iter().any(|&v| v as u32 == line) {
                hits += 1;
            }
            k += PICTURE_ROW + nl;
        }
    }
    hits
}

/// T-5350 invariant test across the whole class of terminus shapes:
/// - Built & blueprint stations, Terminal before vs after line creation
/// - Anchor, buffer-stop node, through-node, and curved-track termini
/// - Tight room degrading cleanly to 1 leg without breaking
/// - 1-platform station never drawing onto its unplatformed track
#[test]
fn t5350_terminal_upgrade_two_way_scissors_and_both_platforms_invariant() {
    use crate::track::net::{path_edge, path_key};

    // 1. Anchor terminus (built & blueprint): Terminal ON after line lays opposing crossover + draws both platforms.
    for built in [false, true] {
        let label = if built { "built-anchor" } else { "bp-anchor" };
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{label}: {}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{label}: {}", a.issues());
        assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{label}: {}", a.issues());
        let (w, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{label}: {}", a.issues());
        if built {
            assert_eq!(a.construct_all(), 0, "{label}: {}", a.issues());
        }
        assert_eq!(singles(&a).len(), 2, "{label}: 1 crossover per end before Terminal");
        assert!(line_alt_rows(&a, l).is_empty(), "{label}: no alt rows before Terminal");
        assert_eq!(picture_line_platforms(&a, es, l), 1, "{label}: 1 platform in picture before Terminal");

        let quoted = a.station_upgrade_cost(es, crate::track::upgrades::TERMINAL);
        let cash0 = a.cash();
        assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{label}: {}", a.issues());
        if built {
            assert!(((cash0 - a.cash()) - quoted).abs() < 1e-3, "{label}: exact quoted price charged");
        }
        let xs = singles(&a);
        assert_eq!(xs.len(), 3, "{label}: 1 at W + 2 opposing scissors crossovers at Terminal E");
        assert!(xs.iter().all(|&s| a.w.net.edge_built[s as usize] == built), "{label}: crossover built state matches station");
        let stub = path_edge(*a.w.net.line_path(l).last().unwrap());
        let used_key = path_key(*a.w.net.line_path(l).last().unwrap());
        let stub_tracks: Vec<_> = a.w.net.piece_tracks(stub).collect();
        let used_track_idx = stub_tracks.iter().position(|&t| a.w.net.track(t).key == used_key).unwrap();
        assert_eq!(a.w.net.slot_ways(stub), vec![2, 1], "{label}: Option B keeps both stub tracks one-way");

        let alt_key = a.w.net.track(stub_tracks[1 - used_track_idx]).key;
        let alt = line_alt_rows(&a, l);
        assert!(
            alt.iter().any(|r| r[3] as u32 == stub && r[4] as u8 == alt_key),
            "{label}: line_polylines LINE_ALT must draw alternate platform on stub {stub} (alt_key={alt_key}): {alt:?}"
        );
        assert!(
            alt.iter().any(|r| xs.contains(&(r[3] as u32))),
            "{label}: line_polylines LINE_ALT must draw opposing crossover leg: {alt:?}"
        );
        assert_eq!(picture_line_platforms(&a, es, l), 2, "{label}: both platforms in station_picture");

        // Turning Terminal off stops both-platform drawing, and on blueprint cleans up the facing crossover.
        assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, false), 0, "{label}: {}", a.issues());
        assert!(line_alt_rows(&a, l).is_empty(), "{label}: alt rows cleared after Terminal off");
        assert_eq!(picture_line_platforms(&a, es, l), 1, "{label}: back to 1 platform in picture after Terminal off");
        assert_eq!(singles(&a).len(), if built { 3 } else { 2 }, "{label}: blueprint facing cleaned, built kept");
    }

    // 2. Buffer-stop node terminus & curved track: Terminal ON builds opposing scissors + draws both platforms.
    {
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        assert_eq!(
            a.add_route(&[free(0.0, 0.0), free(2000.0, 2000.0)].concat(), &[2000.0, 0.0, 400.0, 0.0], 2, false),
            0,
            "{}",
            a.issues()
        );
        let end_b = (0..a.w.net.node_count() as u32)
            .find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 2000.0).abs() < 10.0 && (a.w.net.node_y[n as usize] - 2000.0).abs() < 10.0)
            .unwrap();
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        let (x1, y1, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), 400.0);
        assert_eq!(a.add_station(3, e, x1, y1, 120, "Start".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(1, end_b, 0.0, 0.0, 120, "BufferEnd".into()), 0, "{}", a.issues());
        let st_a = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.is_station(n) && n != end_b).unwrap();
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[st_a, end_b], 4, 2, 0, 30.0, 180.0, 0, 0, "Curved".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(singles(&a).len(), 2);

        assert_eq!(a.set_station_upgrade(&[end_b], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
        assert_eq!(singles(&a).len(), 3, "curved buffer-stop Terminal builds 2nd opposing crossover");
        assert!(!a.line_broken(l));
        assert!(!line_alt_rows(&a, l).is_empty(), "curved buffer-stop draws both platforms");
        assert_eq!(picture_line_platforms(&a, end_b, l), 2, "curved buffer-stop shows both platforms in picture");
    }

    // 3. Tight room where only 1 crossover leg fits: Terminal ON degrades cleanly without breaking.
    {
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        // 500 m total piece: W at 100 m (plat 60..140), E at 400 m (plat 360..440) -> 220 m clear gap between platforms.
        // Fits 1 crossover per end? Wait: make gap ~190 m between station platforms so only 1 crossover fits at E!
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(2000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.add_station(3, e, 400.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(3, e, 1600.0, 0.0, 120, "Mid".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(3, e, 1840.0, 0.0, 120, "TightE".into()), 0, "{}", a.issues());
        let (w, mid, te) = (node_near(&a, 400.0), node_near(&a, 1600.0), node_near(&a, 1840.0));
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, mid, te], 4, 2, 0, 30.0, 180.0, 0, 0, "Tight".into()), 0, "{}", a.issues());
        let before = singles(&a).len();
        assert_eq!(a.set_station_upgrade(&[te], crate::track::upgrades::TERMINAL, true), 0, "tight Terminal must succeed: {}", a.issues());
        assert!(!a.line_broken(l), "tight Terminal must not break the line");
        if singles(&a).len() == before {
            // Only 1 leg fit: must degrade cleanly with no extra rows and 1 platform in picture.
            assert!(line_alt_rows(&a, l).is_empty(), "1-leg degradation emits no alt rows");
            assert_eq!(picture_line_platforms(&a, te, l), 1, "1-leg degradation shows 1 platform");
        }
    }

    // 4. 1-platform station on 2-track piece with Terminal ON: must NOT draw onto the unplatformed track.
    {
        use super::draw::TEMPLATE_SINGLE;
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
        let y0 = slot_y(&a, 2, 0);
        assert_eq!(a.add_station_as(3, e, 3200.0, 0.0, 120, "OnePlat".into(), TEMPLATE_SINGLE, 1, 3200.0, y0), 0, "{}", a.issues());
        let (w, op) = (node_near(&a, 800.0), node_near(&a, 3200.0));
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, op], 4, 2, 0, 30.0, 180.0, 0, 0, "OneP".into()), 0, "{}", a.issues());
        let _ = a.set_station_upgrade(&[op], crate::track::upgrades::TERMINAL, true);
        assert!(line_alt_rows(&a, l).is_empty(), "1-platform station never draws onto unplatformed track");
        assert_eq!(picture_line_platforms(&a, op, l), 1, "1-platform station shows only its 1 platform");
    }
}

/// T-5348: unified turnback invariant across existing-crossover shapes:
/// (1) an existing arrival-side trailing or facing crossover whose stub is still one-way is reused (stub upgraded to
///     `way = 3`) so the line turns back there instead of running past an intermediate station to a distant turnback;
/// (2) when no crossover fits within `TURNBACK_REACH_M` on the arrival side, an existing crossover slightly farther
///     along the same stretch (with no intermediate station between) is reused rather than falling back to a distant
///     turnback past intermediate stations.
#[test]
fn t5348_nearby_crossover_turnback_invariant() {
    use crate::track::net::path_edge;

    // 1. Existing arrival-side crossover (both trailing and facing) with one-way stub + intermediate station beyond.
    for (label, y0, y1) in [("trailing", -2.0, 2.0), ("facing", 2.0, -2.0)] {
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{label}: {}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.add_station(3, e, 500.0, 0.0, 120, "A".into()), 0, "{label}: {}", a.issues());
        assert_eq!(a.add_station(3, e, 2000.0, 0.0, 120, "B".into()), 0, "{label}: {}", a.issues());
        assert_eq!(a.add_station(3, e, 2600.0, 0.0, 120, "C".into()), 0, "{label}: {}", a.issues());
        let (na, nb, nc) = (node_near(&a, 500.0), node_near(&a, 2000.0), node_near(&a, 2600.0));
        // Manually draw a crossover on B's arrival side (1750..1860); its stub to B remains one-way.
        a.set_route_join(&[1750.0, y0, 1860.0, y1]);
        assert_eq!(a.add_route(&[on(e, 1750.0, y0), on(e, 1860.0, y1)].concat(), &[], 1, false), 0, "{label}: {}", a.issues());
        let existing_xo = singles(&a)[0];

        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[na, nb], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{label}: {}", a.issues());
        assert!(!a.line_broken(l), "{label}");
        let xos = singles(&a);
        assert_eq!(xos.len(), 2, "{label}: should reuse existing crossover at B (+ 1 at A), got {xos:?}");
        assert!(xos.contains(&existing_xo), "{label}: existing crossover kept");
        let fwd = a.w.net.line_path(l).to_vec();
        let back = a.w.net.back_path(l).expect("return path");
        let uses_xo = fwd.iter().chain(&back).any(|&p| path_edge(p) == existing_xo);
        assert!(uses_xo, "{label}: line must traverse the existing nearby crossover");
        let passes_c = fwd.iter().chain(&back).any(|&p| {
            let (u, v) = a.w.net.path_nodes(p);
            u == nc || v == nc
        });
        assert!(!passes_c, "{label}: line must not run past intermediate station C when nearby crossover works");
        let (p0, plast) = (*fwd.first().unwrap(), *fwd.last().unwrap());
        let (b0, blast) = (*back.first().unwrap(), *back.last().unwrap());
        assert!(a.w.net.steps_on(plast, b0), "{label}: continuous B turnback");
        assert!(a.w.net.steps_on(blast, p0), "{label}: continuous A turnback");
    }

    // 2. Arrival side blocked within TURNBACK_REACH_M (tight branch turnout near B), while an existing crossover sits
    //    just beyond 200 m (before any station) on B's arrival side: reuse it instead of running past C to bare end.
    let mut b = api();
    b.set_auto_crossovers(true);
    b.set_cash(1e9);
    assert_eq!(b.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", b.issues());
    let e = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(b.add_station(3, e, 400.0, 0.0, 120, "A".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, e, 2000.0, 0.0, 120, "B".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, e, 2130.0, 0.0, 120, "C".into()), 0, "{}", b.issues());
    let (na, nb, nc) = (node_near(&b, 400.0), node_near(&b, 2000.0), node_near(&b, 2130.0));
    // Existing crossover 320 m before B (1520..1620), plus a branch turnout at x=1920 blocking the 200 m window.
    b.set_route_join(&[1520.0, -2.0, 1620.0, 2.0]);
    assert_eq!(b.add_route(&[on(e, 1520.0, -2.0), on(e, 1620.0, 2.0)].concat(), &[], 1, false), 0, "{}", b.issues());
    let far_arr_xo = singles(&b)[0];
    let e_b = b.w.net.anchor_of(nb).unwrap().0;
    assert_eq!(b.add_route(&[on(e_b, 1930.0, 0.0), free(1930.0, -400.0)].concat(), &[], 2, false), 0, "{}", b.issues());

    let l = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l, &[na, nb], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", b.issues());
    assert!(!b.line_broken(l));
    let fwd = b.w.net.line_path(l).to_vec();
    let back = b.w.net.back_path(l).expect("return path");
    assert!(
        fwd.iter().chain(&back).any(|&p| path_edge(p) == far_arr_xo),
        "line should reuse the existing crossover {far_arr_xo} at 320 m across the branch (singles={:?}, fwd_edges={:?}, back_edges={:?})",
        singles(&b),
        fwd.iter().map(|&p| path_edge(p)).collect::<Vec<_>>(),
        back.iter().map(|&p| path_edge(p)).collect::<Vec<_>>(),
    );
    let passes_c = fwd.iter().chain(&back).any(|&p| {
        let (u, v) = b.w.net.path_nodes(p);
        u == nc || v == nc
    });
    assert!(!passes_c, "line must not run past intermediate station C");
}

/// T-5830 (R13, E3, R32, R33, R36): deleting a turnback crossover succeeds like any other track, breaking lines
/// left with no cycle (or rerouting onto another crossover when one remains), and removal previews agree with the edit.
#[test]
fn t5830_deleting_turnback_crossover_breaks_or_reroutes_instead_of_refusing() {
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 2000.0, 0.0, 120, "M".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, m, es) = (node_near(&a, 800.0), node_near(&a, 2000.0), node_near(&a, 3200.0));

    // Line 1 creates auto turnback crossovers at W and E.
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[w, m, es], 4, 2, 0, 30.0, 180.0, 0, 0, "A".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l1));
    let xs = singles(&a);
    assert_eq!(xs.len(), 2, "two turnback crossovers: {xs:?}");

    // Each sole turnback crossover previews as removable and broken (`eff == 1`), deletes cleanly breaking l1, and undoes.
    for &xo in &xs {
        let sp = a.removal_spans(&[xo], &[], &[], true);
        assert!(!sp.is_empty(), "turnback crossover {xo} must allow removal_spans: {}", a.issues());
        assert_eq!(a.issue_kinds(), "");
        assert_eq!(a.removal_lines(&[xo], &[]), vec![l1 as f64, 0.0, 1.0, 0.0], "preview must report l1 broken");
        assert_eq!(a.removal_parts_lines(&[xo], &[], &[]), vec![l1 as f64, 0.0, 1.0, 0.0]);
        assert_eq!(a.removal_report(&[xo], &[], &[], &[], u32::MAX), vec![0.0, l1 as f64, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(a.delete_edge(xo), 0, "deleting turnback crossover {xo} must succeed: {}", a.issues());
        assert!(!a.w.net.edge_ok(xo));
        assert!(a.line_broken(l1), "l1 must break when its sole turnback crossover {xo} is deleted");
        assert_eq!(a.undo(), 0);
        assert!(a.w.net.edge_ok(xo) && !a.line_broken(l1), "undo must restore {xo} and l1");
    }

    // Second line sharing a Terminal's X-scissors: deleting one leg of a pair lets lines using it reroute onto the
    // other leg (`eff == 2`), while deleting both legs breaks both lines (`eff == 1`).
    assert_eq!(a.set_station_upgrade(&[w, es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[w, m, es], 4, 2, 0, 30.0, 180.0, 0, 0, "B".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l2));
    let shared_xos = singles(&a);
    assert_eq!(shared_xos.len(), 4, "two X-scissors pairs (4 crossovers): {shared_xos:?}");
    let w_xos: Vec<u32> = shared_xos
        .iter()
        .copied()
        .filter(|&xo| a.w.net.node_x[a.w.net.edge_a[xo as usize] as usize] < 2000.0)
        .collect();
    assert_eq!(w_xos.len(), 2, "two scissors legs at W: {w_xos:?}");

    // Removing one scissors leg at W never breaks either line, and at least one leg is in use and reroutes onto the
    // other leg (`eff == 2`); removing both legs breaks both lines (`eff == 1`).
    let mut rerouted_leg = None;
    for &xo in &w_xos {
        let sp = a.removal_spans(&[xo], &[], &[], true);
        assert!(!sp.is_empty(), "scissors leg {xo} must allow removal_spans: {}", a.issues());
        let got = a.removal_lines(&[xo], &[]);
        assert!(!got.chunks_exact(4).any(|c| c[2] == 1.0), "single scissors leg must not break any line: {got:?}");
        if got.chunks_exact(4).any(|c| c[2] == 2.0) {
            rerouted_leg = Some(xo);
        }
    }
    let used_leg = rerouted_leg.expect("at least one W scissors leg must be in use and report reroute (eff == 2)");
    assert_eq!(a.delete_edge(used_leg), 0, "deleting one used scissors leg must succeed: {}", a.issues());
    assert!(!a.line_broken(l1) && !a.line_broken(l2), "both lines stay running via the remaining W scissors leg");
    assert_eq!(a.undo(), 0);
    assert!(a.w.net.edge_ok(used_leg));
    let got_pair = a.removal_lines(&w_xos, &[]);
    assert_eq!(got_pair, vec![l1 as f64, 0.0, 1.0, 0.0, l2 as f64, 0.0, 1.0, 0.0], "removing both W legs breaks both lines: {got_pair:?}");
    assert_eq!(a.delete_pieces(&w_xos, &[]), 0, "{}", a.issues());
    assert!(a.line_broken(l1) && a.line_broken(l2), "both lines break with both W legs deleted");
    assert_eq!(a.undo(), 0);
    assert!(!a.line_broken(l1) && !a.line_broken(l2));

    // An unused mid-line crossover between M and E removes with no affected lines.
    let mid = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
        .max_by(|&p, &q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize]))
        .expect("mid 2-track piece");
    a.set_route_join(&[2500.0, -2.0, 2600.0, 2.0]);
    assert_eq!(a.add_route(&[on(mid, 2500.0, -2.0), on(mid, 2600.0, 2.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let unused_xo = singles(&a).into_iter().find(|x| !shared_xos.contains(x)).expect("unused mid crossover");
    let sp_unused = a.removal_spans(&[unused_xo], &[], &[], true);
    assert!(!sp_unused.is_empty(), "unused crossover must allow removal_spans: {}", a.issues());
    assert!(a.removal_lines(&[unused_xo], &[]).is_empty(), "unused crossover must affect no lines");
}

/// T-5455: a 4-track `A,A,B,B` (W,W,E,E) corridor 0..2400 with full-width side-platform stations A (x 400) and B
/// (x 2000), all constructed, auto-crossovers on. Returns the api and the keys of slots 0..3.
fn t5455_aabb() -> (TrackApi, [u8; 4]) {
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e10);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(2400.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.w.net.slot_ways(e), vec![2, 2, 1, 1], "bare 4-track defaults to A,A,B,B (W,W,E,E)");
    let keys = [0, 1, 2, 3].map(|s| a.w.net.edge_recs[e as usize].recs()[s].key);
    for (x, name) in [(400.0, "A"), (2000.0, "B")] {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, name.into(), super::draw::TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, keys)
}

/// T-5455: line `l`'s bundle slots (4-track pieces) and crossover hops `(slot before, slot after)` over both runs.
fn t5455_slots(a: &TrackApi, l: u32) -> (Vec<usize>, Vec<(usize, usize)>) {
    use crate::track::net::{path_edge, path_key};
    let net = &a.w.net;
    let mut runs = vec![net.line_path(l).to_vec()];
    runs.extend(net.back_run(l).map(|(_, b)| b));
    let (mut slots, mut hops) = (vec![], vec![]);
    for run in runs {
        let at: Vec<(u8, Option<usize>)> = run
            .iter()
            .map(|&p| (net.edge_tracks[path_edge(p) as usize], net.edge_recs[path_edge(p) as usize].slot_of(path_key(p)).map(|s| s as usize)))
            .collect();
        slots.extend(at.iter().filter(|x| x.0 == 4).filter_map(|x| x.1));
        for w in at.windows(3) {
            if let ((4, Some(x)), (1, _), (4, Some(y))) = (w[0], w[1], w[2]) {
                hops.push((x.min(y), x.max(y)));
            }
        }
    }
    (slots, hops)
}

/// T-5455 (a): auto-crossovers on high-speed track are high-speed track themselves (not downgraded to regular).
#[test]
fn t5455_hsr_auto_crossover_keeps_high_speed_kind() {
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e10);
    a.set_route_hsr(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.w.net.edge_kind[e as usize], TrackKind::HighSpeed);
    assert_eq!(a.add_station(3, e, 500.0, 0.0, 200, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3500.0, 0.0, 200, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[node_near(&a, 500.0), node_near(&a, 3500.0)], 4, 2, 0, 30.0, 180.0, 0, 0, "HSR".into()), 0, "{}", a.issues());
    a.finalize_line_crossovers(l);
    assert!(!a.line_broken(l));
    let xos = singles(&a);
    assert!(!xos.is_empty(), "the line's turnbacks lay auto-crossovers");
    for xo in xos {
        assert_eq!(a.w.net.edge_kind[xo as usize], TrackKind::HighSpeed, "crossover {xo} matches its high-speed host");
        assert!(a.w.net.edge_built[xo as usize], "crossover {xo} built after finalize");
        assert!(a.w.net.v_cap(xo) <= TrackKind::HighSpeed.spec().v_cap_kmh / 3.6 + 1e-6, "crossover {xo} speed within HSR cap");
    }
}

/// T-5455 (b): on a 4-track `A,A,B,B` corridor a line on the outer tracks (slots 0 and 3) gets `0 <-> 3`
/// auto-turnbacks, both alone and alongside an inner-track (`1 <-> 2`) line that already has its crossovers.
#[test]
fn t5455_outer_track_auto_crossovers_on_aabb() {
    for inner_first in [false, true] {
        let (mut a, keys) = t5455_aabb();
        let (s1, s2) = (node_near(&a, 400.0), node_near(&a, 2000.0));
        let inner = inner_first.then(|| {
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[s1, s2], 6, 4, 2, 30.0, 180.0, 0, 0, "In".into()), 0, "{}", a.issues());
            a.finalize_line_crossovers(l);
            let (slots, hops) = t5455_slots(&a, l);
            assert!(slots.iter().all(|&s| s == 1 || s == 2) && hops.contains(&(1, 2)), "inner line on [1, 2]: {slots:?} {hops:?}");
            (l, singles(&a))
        });
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[], 6, 4, 2, 30.0, 180.0, 0, 0, "Out".into()), 0, "{}", a.issues());
        assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        for (s, side, k) in [(s1, 0u32, keys[3]), (s1, 1, keys[0]), (s2, 0, keys[3])] {
            assert_eq!(a.platform_stop(l, s, side, k as u32), 0, "inner_first {inner_first}: {}", a.issue_kinds());
        }
        a.finalize_line_crossovers(l);
        assert!(!a.line_broken(l), "inner_first {inner_first}: outer line runs");
        let (slots, hops) = t5455_slots(&a, l);
        assert!(slots.iter().all(|&s| s == 0 || s == 3), "inner_first {inner_first}: outer line stays on [0, 3]: {slots:?}");
        assert!(hops.contains(&(0, 3)), "inner_first {inner_first}: outer line turns on a 0 <-> 3 crossover: {hops:?}");
        if let Some((il, inner_xos)) = inner {
            assert!(!a.line_broken(il), "inner line stays intact");
            assert!(inner_xos.iter().all(|xo| a.w.net.edge_ok(*xo)), "inner line's crossovers stay");
        }
    }
}

/// T-6467: `host_run` reports a split host's pieces in order with directions (including an opposite-running piece) and
/// end offsets, `only_host` is `None` for a split host, and `crossed_slots` names the clicked tracks on an unsplit host.
#[test]
fn t6467_host_run_split_and_unsplit() {
    let mut a = api();
    a.set_cash(1e9);
    // e0 runs east (0 -> 1500), e1 runs west (3000 -> 1500) meeting at plain joint J at x=1500.
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(1500.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
    let e0 = (0..a.w.net.edge_count() as u32).find(|&q| a.w.net.edge_ok(q)).unwrap();
    let j = node_near(&a, 1500.0);
    assert_eq!(a.construct(&[e0], &[]), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[free(3000.0, 0.0), node_end(j, 1500.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
    let e1 = (0..a.w.net.edge_count() as u32).find(|&q| a.w.net.edge_ok(q) && q != e0).unwrap();

    // Split-host crossover across J from slot 0 (+6 m) on e0 to -2 m on e1.
    a.set_route_join(&[1400.0, 6.0, 1600.0, -2.0]);
    assert_eq!(a.add_route(&[on(e0, 1400.0, 6.0), on(e1, 1600.0, -2.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let xo_split = singles(&a)[0];
    let net = &a.w.net;
    let run = net.host_run(xo_split).expect("split host_run");
    assert!(!run.tail, "crossover, not tail merge");
    assert_eq!(run.only_host(), None, "split host has no only_host");
    assert_eq!(run.chain.len(), 2, "two host pieces in order: {:?}", run.chain);
    let [(h0, d0), (h1, d1)] = [run.chain[0], run.chain[1]];
    assert!(d0 && !d1, "first host runs with xo, second opposite: {:?}", run.chain);
    assert_eq!(net.end_node(h0, 1), j, "h0 meets J at its b end");
    assert_eq!(net.end_node(h1, 1), j, "h1 meets J at its b end");
    assert!((run.offs[0] - 6.0).abs() < 0.05 && (run.offs[1] + 2.0).abs() < 0.05, "end offsets {:?}", run.offs);

    // Unsplit-host crossover on e0 (west of 1400) from +6 m (slot 0) to -2 m (slot 2).
    let west = (0..a.w.net.edge_count() as u32)
        .find(|&q| a.w.net.edge_ok(q) && a.w.net.edge_tracks[q as usize] == 4 && a.w.net.node_x[a.w.net.edge_a[q as usize] as usize] < 10.0)
        .expect("west 4-track piece");
    a.set_route_join(&[500.0, 6.0, 700.0, -2.0]);
    assert_eq!(a.add_route(&[on(west, 500.0, 6.0), on(west, 700.0, -2.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let xo_one = singles(&a).into_iter().find(|&s| s != xo_split).expect("unsplit crossover");
    let net = &a.w.net;
    let run_one = net.crossover(xo_one).expect("unsplit crossover");
    let host = run_one.only_host().expect("unsplit host");
    assert!(net.is_crossover_host(host));
    let cs: Vec<u32> = net.crossovers_on(host).collect();
    assert_eq!(cs.len(), 1);
    assert_eq!(cs[0] >> 1, xo_one);
    assert_eq!(net.crossed_slots(cs[0], host), Some([0, 2]), "slots +6 m and -2 m on 4-track eastbound host");
}

/// T-6467: deleting the track beyond a planned automatic turnback leaves the crossover orphaned with one loose end;
/// line cleanup still finds its host via `orphan_host`, rejoins the main track into one piece, restores its track ways,
/// and undo restores everything — both directly and after a save/load between the delete and the cleanup.
#[test]
fn t6467_orphan_turnback_cleanup_rejoins_and_restores() {
    for tracks in [2u8, 3u8] {
        for reload in [false, true] {
            let mut a = api();
            a.set_cash(1e9);
            a.set_auto_crossovers(true);
            assert_eq!(a.add_route(&[free(0.0, 0.0), free(2400.0, 0.0)].concat(), &[], tracks, false), 0, "{}", a.issues());
            let e = (0..a.w.net.edge_count() as u32).find(|&q| a.w.net.edge_ok(q)).unwrap();
            let ways_before = a.w.net.slot_ways(e);
            assert_eq!(a.add_station(3, e, 600.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
            assert_eq!(a.add_station(3, e, 740.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
            let (w, es) = (node_near(&a, 600.0), node_near(&a, 740.0));
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
            assert!(!a.line_broken(l), "tracks={tracks} reload={reload}: line runs before delete");
            let xo_e = singles(&a)
                .into_iter()
                .find(|&s| {
                    let net = &a.w.net;
                    0.5 * (net.node_x[net.edge_a[s as usize] as usize] + net.node_x[net.edge_b[s as usize] as usize]) > 740.0
                })
                .expect("planned turnback east of E");
            let before_delete = a.save();

            // Delete the track piece beyond E's planned automatic turnback (eastmost piece reaching x=2400).
            let east = (0..a.w.net.edge_count() as u32)
                .find(|&q| {
                    a.w.net.edge_ok(q)
                        && a.w.net.edge_tracks[q as usize] == tracks
                        && (a.w.net.node_x[a.w.net.edge_a[q as usize] as usize] > 2390.0
                            || a.w.net.node_x[a.w.net.edge_b[q as usize] as usize] > 2390.0)
                })
                .expect("track beyond turnback");
            assert_eq!(a.delete_edge(east), 0, "tracks={tracks} reload={reload}: delete east: {}", a.issues());
            assert!(a.w.net.edge_ok(xo_e), "tracks={tracks} reload={reload}: orphan xo stays until cleanup");
            assert!(a.w.net.crossover(xo_e).is_none(), "tracks={tracks} reload={reload}: loose end has no crossover()");
            let mid_e = a.w.net.orphan_host(xo_e).expect("orphan_host finds its host");
            let main_e_before = a.w.net.anchor_of(es).unwrap().0;
            let want_len = a.w.net.edge_len[main_e_before as usize] + a.w.net.edge_len[mid_e as usize];

            let after_delete = a.save();
            let mut cur = if reload {
                let mut b = api();
                b.set_cash(1e9);
                b.set_auto_crossovers(true);
                assert!(b.load(&after_delete), "tracks={tracks}: reload with orphan");
                b
            } else {
                a
            };

            let es_cur = node_near(&cur, 740.0);
            let xo_cur = (0..cur.w.net.edge_count() as u32)
                .find(|&s| {
                    let net = &cur.w.net;
                    net.edge_ok(s)
                        && net.edge_tracks[s as usize] == 1
                        && 0.5 * (net.node_x[net.edge_a[s as usize] as usize] + net.node_x[net.edge_b[s as usize] as usize]) > 740.0
                })
                .expect("orphan xo in cur");
            let fin = cur.finalize_line_crossovers(l);
            assert!(fin.len() == 6 && fin[5] >= 1.0, "tracks={tracks} reload={reload}: cleanup ran: {fin:?}");
            assert!(!cur.w.net.edge_ok(xo_cur), "tracks={tracks} reload={reload}: orphan xo removed");
            let main_e = cur.w.net.anchor_of(es_cur).unwrap().0;
            assert!(
                (cur.w.net.edge_len[main_e as usize] - want_len).abs() < 0.5,
                "tracks={tracks} reload={reload}: main track rejoined as one piece ({} vs {want_len})",
                cur.w.net.edge_len[main_e as usize]
            );
            let (na, nb) = (cur.w.net.edge_a[main_e as usize], cur.w.net.edge_b[main_e as usize]);
            let east_end = if cur.w.net.node_x[nb as usize] > cur.w.net.node_x[na as usize] { nb } else { na };
            assert_eq!(cur.w.net.node_ports[east_end as usize].n, 1, "tracks={tracks} reload={reload}: no extra joint at east end");
            assert_eq!(cur.w.net.slot_ways(main_e), ways_before, "tracks={tracks} reload={reload}: ways restored");

            assert_eq!(cur.undo(), 0, "tracks={tracks} reload={reload}: undo cleanup: {}", cur.issues());
            assert_eq!(cur.save(), after_delete, "tracks={tracks} reload={reload}: undo cleanup matches after_delete");
            if !reload {
                assert_eq!(cur.undo(), 0, "tracks={tracks}: undo delete: {}", cur.issues());
                assert_eq!(cur.save(), before_delete, "tracks={tracks}: undo delete restores everything");
            }
        }
    }
}

