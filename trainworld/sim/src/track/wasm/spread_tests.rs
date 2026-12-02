//! T-3976: platforms take room (`Network::station_spread`): the station tool's templates give platforms faces, and a face
//! between two tracks pushes the tracks side by side apart.

use super::draw::{TEMPLATE_ISLAND, TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::*;
use crate::track::geom;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a
}
/// A straight piece of `tracks` along y = 0 from x = 0 to 4,000 (sim frame), its id.
fn route(a: &mut TrackApi, tracks: u8) -> u32 {
    let e = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&e, &[], tracks, false), 0, "{}", a.issues());
    (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap()
}
fn place(a: &mut TrackApi, e: u32, x: f64, template: u8, count: u8, left: f64) -> u32 {
    let k = a.w.net.k_at(0.0);
    a.add_station_as(3, e, x, 0.0, 200, "S".into(), template, count, x, left * k)
}
/// The anchor on piece `e`.
fn station_on(a: &TrackApi, e: u32) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32).find(|&m| n.node_ok(m) && n.anchor_of(m).is_some_and(|x| x.0 == e)).expect("a station on the piece")
}
fn station(a: &TrackApi) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32).find(|&m| n.node_ok(m) && n.anchor_of(m).is_some()).expect("a station")
}
/// Each moved track as (its slot on its piece, how far it moves, its S's length), left to right.
fn moves(a: &TrackApi) -> Vec<(usize, f64, f64)> {
    let net = &a.w.net;
    let mut v: Vec<(usize, f64, f64)> = net.station_spread(station(a)).unwrap().iter().map(|p| (net.edge_recs[p.piece as usize].slot_of(p.key).unwrap() as usize, p.d, p.l[0])).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v
}
fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}
/// An S laid for 160 km/h moving a track `d` m.
fn s160(d: f64) -> f64 {
    geom::s_len(d, 160.0 / 3.6)
}

#[test]
fn t3976_island_on_a_double_spreads_both_tracks_3_m() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let m = moves(&a);
    assert_eq!(m.len(), 2, "{m:?}");
    assert!(m[0].0 == 0 && near(m[0].1, 3.0) && m[1].0 == 1 && near(m[1].1, -3.0), "{m:?}");
    assert!(near(m[0].2, s160(3.0)) && (140.0..150.0).contains(&m[0].2), "an S of {} m", m[0].2);
    // Side platforms face out: nothing moves
    let mut b = api();
    let e = route(&mut b, 2);
    assert_eq!(place(&mut b, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    assert!(b.w.net.station_spread(station(&b)).unwrap().is_empty());
}

#[test]
fn t3976_side_on_a_quads_middle_two_pushes_the_outer_two_6_m() {
    let mut a = api();
    let e = route(&mut a, 4);
    assert_eq!(a.w.net.edge_recs[e as usize].n(), 4, "one piece of 4");
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let m = moves(&a);
    assert!(m.len() == 2 && m[0].0 == 0 && near(m[0].1, 6.0) && m[1].0 == 3 && near(m[1].1, -6.0), "{m:?}");
    assert!(near(m[0].2, s160(6.0)));
    // Island on all four: two islands, the outer tracks 6 m out each, the middle two staying
    let mut b = api();
    let e = route(&mut b, 4);
    assert_eq!(place(&mut b, e, 2000.0, TEMPLATE_ISLAND, 4, 0.0), 0, "{}", b.issues());
    let m = moves(&b);
    assert!(m.len() == 2 && m[0].0 == 0 && near(m[0].1, 6.0) && m[1].0 == 3 && near(m[1].1, -6.0), "{m:?}");
}

/// g4a: Island on one pair of an old two-pair quad (the pieces 8 m apart, inner tracks 4 m) moves the same tracks as
/// Island on the same two tracks of a piece of 4: the express pair goes with the local's left track.
#[test]
fn t3976_island_on_a_pair_of_an_old_quad_moves_the_pair_beside() {
    let mut a = api();
    a.old_quads = true;
    a.set_route_tangent(true);
    let e = route(&mut a, 4);
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&p| a.w.net.edge_ok(p)).collect();
    let local = *live.iter().min_by(|&&p, &&q| a.w.net.project(p, 2000.0, 0.0).1.total_cmp(&a.w.net.project(q, 2000.0, 0.0).1)).unwrap();
    let _ = e;
    assert_eq!(place(&mut a, local, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let mut d: Vec<f64> = a.w.net.station_spread(station(&a)).unwrap().iter().map(|p| p.d * if a.w.net.face_on_piece(p.piece, 2000.0, crate::track::net::FACE_LEFT) == crate::track::net::FACE_LEFT { 1.0 } else { -1.0 }).collect();
    d.sort_by(|x, y| y.total_cmp(x));
    let mut b = api();
    let e = route(&mut b, 4);
    assert_eq!(place(&mut b, e, 2000.0, TEMPLATE_ISLAND, 2, -4.0), 0, "{}", b.issues());
    let want: Vec<f64> = moves(&b).iter().map(|m| m.1).collect();
    assert_eq!(want.len(), 4, "{want:?}");
    assert!(d.len() == 4 && d.iter().zip(&want).all(|(x, y)| near(*x, *y)), "{d:?} against {want:?}");
}

/// T-4940: short of room, an S is shorter and laid for the speed its length allows, down to the 40 km/h length; Side
/// platforms move nothing, so they need no room.
#[test]
fn t4940_short_of_room_the_s_is_shorter_and_slower() {
    let mut a = api();
    let e = route(&mut a, 2);
    // the platforms from 150 to 350: 150 m to the piece's end at x = 0, 130 of it for the S
    assert_eq!(place(&mut a, e, 250.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let pushes = a.w.net.station_spread(station(&a)).unwrap();
    assert_eq!(pushes.len(), 2, "{pushes:?}");
    for p in &pushes {
        assert!(near(p.l[0], 130.0) && near(p.l[1], s160(3.0)), "{p:?}");
        assert!(near(p.v[0], geom::s_speed(130.0, 3.0)) && (139.0..143.0).contains(&(p.v[0] * 3.6)) && near(p.v[1], 160.0 / 3.6), "{p:?}");
    }
    // on that track only: the piece's limits there, held to the S's speed from 20 to 150
    let net = &a.w.net;
    let lims = net.track_limits(e, pushes[0].key, net.v_cap(e));
    let at = |s: f64| lims.iter().find(|l| l.s0 <= s && s < l.s1).unwrap().v;
    assert!(near(at(100.0), pushes[0].v[0]) && near(at(10.0), 160.0 / 3.6) && near(at(200.0), 160.0 / 3.6), "{lims:?}");
    // 50 m of room to a junction leaves 30 for the S, under the 37 m a 3 m S needs at 40 km/h
    let junction_at_0 = |a: &mut TrackApi, e: u32| {
        let j = a.w.net.edge_a[e as usize];
        assert_eq!(a.add_route(&[1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&[1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -2000.0, 600.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    };
    let mut b = api();
    let e = route(&mut b, 2);
    junction_at_0(&mut b, e);
    assert_ne!(place(&mut b, e, 150.0, TEMPLATE_ISLAND, 2, 0.0), 0);
    assert!(b.issues().contains("NoRoomToSpread"), "{}", b.issues());
    assert_eq!(place(&mut b, e, 150.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    let mut c = api();
    let e = route(&mut c, 2);
    junction_at_0(&mut c, e);
    assert_eq!(place(&mut c, e, 170.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", c.issues());
}

/// T-4940: a drawn route is a piece per segment; an S runs on past a plain joint into the next piece where its track carries
/// on, at full length, the part on that piece priced with it.
#[test]
fn t4940_an_s_runs_on_past_a_plain_joint() {
    let mut a = api();
    let free = |x: f64| [0.0, 0.0, x, 0.0, 0.0];
    let ends = |p: [f64; 5], q: [f64; 5]| -> Vec<f64> { p.iter().chain(q.iter()).copied().collect() };
    assert_eq!(a.add_route(&ends(free(0.0), free(2000.0)), &[], 2, false), 0, "{}", a.issues());
    let first = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let j = a.w.net.edge_b[first as usize];
    assert_eq!(a.add_route(&ends([1.0, j as f64, 2000.0, 0.0, 0.0], free(4000.0)), &[], 2, false), 0, "{}", a.issues());
    let second = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != first).unwrap();
    assert!(a.w.net.plain_joint_other(j, second).is_some(), "a plain joint at x = 2000");
    // the platforms from 2050 to 2250: the S toward x = 0 runs 96.8 m into the first piece
    assert_eq!(a.add_station_as(3, second, 2150.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 2150.0, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    assert_eq!(a.w.net.anchor_of(m).unwrap().0, second, "the pieces stay apart");
    let pushes = a.w.net.station_spread(m).unwrap();
    assert!(pushes.iter().all(|p| near(p.l[0], s160(3.0)) && near(p.l[1], s160(3.0)) && near(p.v[0], 160.0 / 3.6)), "{pushes:?}");
    let on_first: Vec<&crate::track::net::Push> = pushes.iter().filter(|p| p.piece == first).collect();
    assert_eq!(on_first.len(), 2, "both tracks run on: {pushes:?}");
    assert!(on_first.iter().all(|p| near(p.s[0], 2050.0) && near(p.s[1], 2250.0)), "{on_first:?}");
    let net = &a.w.net;
    let per_m = |e: u32| net.edge_cost[e as usize] / net.edge_len[e as usize] / 2.0;
    let into = s160(3.0) - 50.0;
    let want = 2.0 * (200.0 + s160(3.0) + 50.0) * per_m(second) + 2.0 * into * per_m(first);
    assert!(near(net.spread_price(m), want), "{} against {want}", net.spread_price(m));
}

/// T-4940: an S slows only trains on its track, and a line on a moved track the edit did not touch (the pair beside an old
/// quad's) is timed again when the S comes and when it goes.
#[test]
fn t4940_a_line_on_the_pair_beside_is_timed_again() {
    let mut a = api();
    a.old_quads = true;
    a.set_route_tangent(true);
    let _ = route(&mut a, 4);
    let net = &a.w.net;
    let live: Vec<u32> = (0..net.edge_count() as u32).filter(|&p| net.edge_ok(p)).collect();
    let d = |p: u32| net.project(p, 2000.0, 0.0).1;
    let local = *live.iter().min_by(|&&p, &&q| d(p).total_cmp(&d(q))).unwrap();
    let express = *live.iter().find(|&&p| p != local).unwrap();
    let (w, e) = (net.edge_a[express as usize], net.edge_b[express as usize]);
    for n in [w, e] {
        let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, y, 200, "E".into()), 0, "{}", a.issues());
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, e], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    // (the services an edit owes, worked out)
    let limits = |a: &mut TrackApi| {
        a.settle_owed();
        a.w.svc.lines[l as usize].runs.iter().map(|r| r.limits.clone()).collect::<Vec<_>>()
    };
    let before = limits(&mut a);
    assert!(before.iter().flatten().all(|x| x[1] > 160.0 / 3.6 - 0.01), "{before:?}");
    // an island on the local pair 430 m from its end: the express end station's platform leaves the express S 110 m
    assert_eq!(place(&mut a, local, 430.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let slow = a.w.net.station_spread(station_on(&a, local)).unwrap().iter().filter(|p| p.piece == express).map(|p| p.v[0].min(p.v[1])).fold(f64::INFINITY, f64::min);
    assert!(slow < 160.0 / 3.6 - 1.0, "a short S on the express pair: {slow}");
    let after = limits(&mut a);
    assert!(after.iter().flatten().any(|x| near(x[1], slow)), "the express line held to {slow}: {after:?}");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(limits(&mut a), before, "the undo takes the S away");
}

/// On constructed track the spread waits for Construct with the station, priced as the moved tracks rebuilt over it,
/// what the quote says Construct charges; a save keeps the faces.
#[test]
fn t3976_spread_on_built_track_is_priced_and_saved() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    assert!(!a.w.net.station_built(m));
    let net = &a.w.net;
    let per_m = net.edge_cost[e as usize] / net.edge_len[e as usize] / 2.0;
    let want = 2.0 * (200.0 + 2.0 * s160(3.0)) * per_m;
    assert!(want > 0.0 && near(net.spread_price(m), want), "{} against {want}", net.spread_price(m));
    let quote = a.blueprint_cost();
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((cash - a.cash() - quote).abs() < 1e-6, "charged {} against the quote {quote}", cash - a.cash());
    let mut b = api();
    let e = route(&mut b, 2);
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert_eq!(place(&mut b, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    assert!((quote - b.blueprint_cost() - want).abs() < 1e-6, "Island's quote is Side's and the spread");
    // the save
    let before = moves(&a);
    let back = crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    let n = (0..back.node_count() as u32).find(|&k| back.node_ok(k) && back.anchor_of(k).is_some()).unwrap();
    let mut after: Vec<(usize, f64, f64)> = back.station_spread(n).unwrap().iter().map(|p| (back.edge_recs[p.piece as usize].slot_of(p.key).unwrap() as usize, p.d, p.l[0])).collect();
    after.sort_by(|a, b| b.1.total_cmp(&a.1));
    assert_eq!(before, after);
}

const HOURS: [f64; 5] = [4.0, 6.0, 4.0, 4.0, 6.0];

fn kept_same(a: &mut TrackApi, what: &str) {
    let d = a.kept_check(&HOURS);
    assert!(d.is_empty(), "{what}: {d}");
}
/// What Construct all is quoted and what it charges, US$M.
fn paid(a: &mut TrackApi) -> (f64, f64) {
    let (quote, cash) = (a.blueprint_cost(), a.cash());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (quote, cash - a.cash())
}
/// An old quad (two doubles drawn 8 m apart): the piece nearest (2000, 0) and the other.
fn quad(a: &mut TrackApi) -> (u32, u32) {
    a.old_quads = true;
    a.set_route_tangent(true);
    route(a, 4);
    let mut live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&p| a.w.net.edge_ok(p)).collect();
    assert_eq!(live.len(), 2, "two pieces");
    live.sort_by(|&p, &q| a.w.net.project(p, 2000.0, 0.0).1.total_cmp(&a.w.net.project(q, 2000.0, 0.0).1));
    (live[0], live[1])
}

/// T-3976 (Gemini's review): the spread on blueprint track is quoted by the quote, its rows and its pieces, and
/// Construct charges the quote, as on built track.
#[test]
fn t3976_spread_on_blueprint_track_is_quoted_as_charged() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    let per_m = a.w.net.edge_cost[e as usize] / a.w.net.edge_len[e as usize] / 2.0;
    let want = 2.0 * (200.0 + 2.0 * s160(3.0)) * per_m;
    assert!(want > 0.0 && near(a.w.net.spread_price(m), want), "{} against {want}", a.w.net.spread_price(m));
    let mut side = api();
    let e = route(&mut side, 2);
    assert_eq!(place(&mut side, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", side.issues());
    assert!((a.blueprint_cost() - side.blueprint_cost() - want).abs() < 1e-6, "Island's quote is Side's and the spread");
    let items: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    let rows: f64 = a.blueprint_piece_costs().chunks_exact(5).filter(|r| r[4] > 0.5).map(|r| r[3]).sum();
    assert!((items - a.blueprint_cost()).abs() < 1e-6 && (rows - a.blueprint_cost()).abs() < 1e-6, "{items} {rows} {}", a.blueprint_cost());
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "charged {charge} against the quote {quote}");
    kept_same(&mut a, "built");
}

/// T-3976 (Gemini's review): a spread across pieces some constructed and some not: the quote is the charge before,
/// while the station is built with one, and after, and the kept money follows the piece beside changing.
#[test]
fn t3976_a_spread_across_built_and_blueprint_pieces_is_quoted_as_charged() {
    // the station still to build, on a constructed piece beside a blueprint one
    let mut a = api();
    let (local, _) = quad(&mut a);
    assert_eq!(a.construct(&[local], &[]), 0, "{}", a.issues());
    assert_eq!(place(&mut a, local, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_spread(station(&a)).unwrap().len(), 4);
    kept_same(&mut a, "placed");
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "station to build: charged {charge} against the quote {quote}");
    kept_same(&mut a, "built");
    // the station built with one piece, the other still in the blueprint
    let mut a = api();
    let (local, far) = quad(&mut a);
    assert_eq!(place(&mut a, local, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    assert_eq!(a.construct(&[local], &[m]), 0, "{}", a.issues());
    let (all, built) = a.w.net.spread_split(m);
    assert!(built > 0.0 && all > built + 1e-9, "the far piece's tracks are still to lay: {all} {built}");
    kept_same(&mut a, "station built, far piece in the blueprint");
    let quote = a.blueprint_cost();
    let items: f64 = a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
    assert!((items - quote).abs() < 1e-6, "{items} against {quote}");
    // the piece beside gets built alone: the station's built cost follows it
    let (cash, was) = (a.cash(), a.costs()[1]);
    assert_eq!(a.construct(&[far], &[]), 0, "{}", a.issues());
    let piece = a.w.net.edge_cost[far as usize];
    assert!((cash - a.cash() - piece - (all - built)).abs() < 1e-6, "charged {} for the far piece {piece} and its spread {}", cash - a.cash(), all - built);
    assert!(a.costs()[1] > was, "the built cost takes the far track");
    kept_same(&mut a, "far piece built");
    assert!(a.blueprint_cost().abs() < 1e-6, "{}", a.blueprint_cost());
    // and the same with Construct all
    let mut b = api();
    let (local, _) = quad(&mut b);
    assert_eq!(place(&mut b, local, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", b.issues());
    let m = station(&b);
    assert_eq!(b.construct(&[local], &[m]), 0, "{}", b.issues());
    let (quote, charge) = paid(&mut b);
    assert!((quote - charge).abs() < 1e-6, "station built, far piece to build: charged {charge} against the quote {quote}");
    kept_same(&mut b, "all built");
}

/// T-3976 (Gemini's review): a track added beside a built spread station is in the blueprint and the spread the station
/// already paid is not paid again with it.
#[test]
fn t3976_a_planned_track_beside_a_built_spread_station_does_not_charge_the_spread_twice() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    let spread = a.w.net.spread_price(m);
    assert!(spread > 0.0 && a.blueprint_cost().abs() < 1e-6);
    let (cash, built) = (a.cash(), a.costs()[1]);
    assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issue_kinds());
    assert_eq!(a.cash(), cash, "nothing paid");
    assert!((a.costs()[1] - built).abs() < 1e-6, "the built value is unchanged: {} of {built}", a.costs()[1]);
    kept_same(&mut a, "track added");
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "charged {charge} against the quote {quote}");
    kept_same(&mut a, "track built");
}

/// T-3976 (Gemini's review): two pieces beside each other running either side of due north, so their faces are stored
/// against different axes, spread as the same two beside each other on one side of it.
#[test]
fn t3976_a_spread_across_pieces_straddling_due_north_reads_each_pieces_faces() {
    // y is north: e from (0, 0) to (3, 3000); f 8 m east of it at y = 1500, drawn `dx` m north to south apart (headings either side of due north when dx < 0)
    let pair = |f_top: f64| {
        let mut a = api();
        let ends = |x0: f64, x1: f64| [0.0, 0.0, x0, 0.0, 0.0, 0.0, 0.0, x1, 3000.0, 0.0];
        assert_eq!(a.add_route(&ends(0.0, 3.0), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p)).unwrap();
        assert_eq!(a.add_route(&ends(8.0 + 3.0, f_top), &[], 2, false), 0, "{}", a.issues());
        let f = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p) && p != e).unwrap();
        let k = a.w.net.k_at(1500.0);
        assert_eq!(a.add_station_as(3, e, 1.5, 1500.0, 200, "S".into(), TEMPLATE_ISLAND, 4, 1.5 + 4.0 * k, 1500.0), 0, "{}", a.issues());
        let m = station(&a);
        let th = |p: u32| geom::pos_at(a.w.net.edge_pieces(p), a.w.net.anchor_of(m).map_or(1500.0, |x| x.1).min(a.w.net.edge_len[p as usize])).2;
        let axes = (crate::track::net::one_for_travel(th(e)), crate::track::net::one_for_travel(th(f)));
        let mut d: Vec<(f64, f64)> = a.w.net.station_spread(m).unwrap().iter().map(|p| (p.d, p.l[0])).collect();
        d.sort_by(|x, y| y.0.total_cmp(&x.0));
        (axes, d)
    };
    let (same, beside) = pair(3.0 + 8.0);
    let (straddle, across) = pair(8.0);
    assert_eq!(same.0, same.1, "side by side on one axis");
    assert_ne!(straddle.0, straddle.1, "either side of due north");
    assert_eq!(beside.len(), 2, "{beside:?}");
    assert_eq!(across.len(), beside.len(), "{across:?} against {beside:?}");
    assert!(across.iter().zip(&beside).all(|(x, y)| (x.0 - y.0).abs() < 1e-3 && (x.1 - y.1).abs() < 0.5), "{across:?} against {beside:?}");
}

/// T-3977 (Gemini's review): the picture reads each platform's edges on its own piece, so the same station drawn across two
/// pieces either side of due north shows the edges where the same station on two pieces beside each other does.
#[test]
fn t3977_edges_are_read_on_each_platforms_own_piece() {
    let pair = |f_top: f64| {
        let mut a = api();
        let ends = |x0: f64, x1: f64| [0.0, 0.0, x0, 0.0, 0.0, 0.0, 0.0, x1, 3000.0, 0.0];
        assert_eq!(a.add_route(&ends(0.0, 3.0), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p)).unwrap();
        assert_eq!(a.add_route(&ends(8.0 + 3.0, f_top), &[], 2, false), 0, "{}", a.issues());
        let k = a.w.net.k_at(1500.0);
        assert_eq!(a.add_station_as(3, e, 1.5, 1500.0, 200, "S".into(), TEMPLATE_ISLAND, 4, 1.5 + 4.0 * k, 1500.0), 0, "{}", a.issues());
        let m = station(&a);
        let rows = edges_of(&a, m);
        // changing the first row's platform to disembarking only on its edge above, and reading it back
        let up = a.station_picture(m)[0];
        let first = rows.iter().find(|r| r.1 & 3 != 0).expect("an edge above").0;
        assert_eq!(a.set_platform_edges(m, first, up, 3, rows.iter().find(|r| r.0 == first).unwrap().1 as u8 >> 2), 0, "{}", a.issues());
        edges_of(&a, m)
    };
    let (beside, across) = (pair(3.0 + 8.0), pair(8.0));
    assert!(beside.iter().any(|r| r.1 != 0), "{beside:?}");
    assert_eq!(beside.iter().map(|r| r.1).collect::<Vec<_>>(), across.iter().map(|r| r.1).collect::<Vec<_>>(), "{across:?} against {beside:?}");
}

/// T-3976 (second review): a platform of another station in a spread station's S zone is refused, not left to take the
/// spread's room (which would drop its price and its tracks' move without a word); the kept money agrees after a node-only edit.
#[test]
fn t3976_a_station_in_anothers_s_zone_is_refused() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    let (before, price) = (a.w.net.station_spread(m).unwrap(), a.w.net.spread_price(m));
    assert_eq!(before.len(), 2);
    kept_same(&mut a, "island");
    // 250 m on: inside the S (147 m past a 100 m half platform is 247 m) and its 20 m
    let err = place(&mut a, e, 2250.0, TEMPLATE_SIDE, 2, 0.0);
    assert_ne!(err, 0, "refused");
    assert!(a.issues().contains("NoRoomToSpread"), "{}", a.issues());
    assert_eq!(a.w.net.station_spread(m).unwrap(), before);
    assert!(near(a.w.net.spread_price(m), price));
    kept_same(&mut a, "after the refusal");
    // clear of it, past the S and its 20 m, it goes in and the spread stays
    assert_eq!(place(&mut a, e, 2600.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_spread(m).unwrap(), before);
    kept_same(&mut a, "a station clear of it");
}

// T-3977: what each platform edge is for, and a second edge on one track (the Spanish solution).

/// The station panel's picture rows of station `n` (the first group), up first: platform id and edges.
fn edges_of(a: &TrackApi, n: u32) -> Vec<(u32, u8)> {
    let v = a.station_picture(n);
    let (mut k, mut out) = (7, vec![]);
    for _ in 0..v[6] as usize {
        out.push((v[k + 3] as u32, v[k + 8] as u8));
        k += 10 + v[k + 7] as usize;
    }
    out
}

#[test]
fn t3977_a_second_edge_on_a_track_is_the_spanish_solution_and_spreads_like_any_face() {
    use crate::track::net::{face_use, spread_face_swap as swap_face, ALIGHT_ONLY, BOARD_ONLY, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    // Side: the upper track's edge above it (1), the lower's below it (4 in its place)
    let rows = edges_of(&a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4], "{rows:?}");
    assert!(a.w.net.station_spread(m).unwrap().is_empty());
    // a use on the one edge: boarding only above the upper track
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 2, 0), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert!(a.w.net.station_spread(m).unwrap().is_empty(), "a use takes no room");
    // the Spanish solution on the upper track: boarding above, disembarking below, which stands the gap's strip between the tracks
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 2, 3), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2 + 4 * 3, 4]);
    let mv = moves(&a);
    assert!(mv.len() == 2 && near(mv[0].1, 3.0) && near(mv[1].1, -3.0), "{mv:?}");
    // the save keeps what each edge is for
    let back = crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    let n = (0..back.node_count() as u32).find(|&k| back.node_ok(k) && back.anchor_of(k).is_some()).unwrap();
    let faces: Vec<u16> = back.node_platforms(n).filter_map(|p| match p.1.at() { Some(crate::track::net::PlatformAt::On { face, .. }) => Some(face), _ => None }).collect();
    let spanish = faces.iter().copied().find(|f| f & FACE_SIDES == FACE_LEFT | FACE_RIGHT).expect("a platform with both edges");
    assert_eq!((face_use(spanish, false), face_use(spanish, true)), (BOARD_ONLY, ALIGHT_ONLY));
    // a piece running the other way reads each edge with its use
    let turned = swap_face(spanish);
    assert_eq!((face_use(turned, false), face_use(turned, true)), (ALIGHT_ONLY, BOARD_ONLY));
    // nothing to take back to: no edge at all, and a platform that has no face, are refused
    assert_ne!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 0), 0);
    assert_ne!(a.set_platform_edges(m, 999, 0.0, 1, 0), 0);
    // back to the one edge: the strip goes and so does the spread
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert!(a.w.net.station_spread(m).unwrap().is_empty());
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "no change is no edit");
}

/// The picture's up is the fixed axis's left where it runs the picture's way, and the other way where it does not (a track
/// running north-west), so what is drawn above a track is above it.
#[test]
fn t3977_a_use_goes_to_the_edge_drawn_where_it_is_set() {
    use crate::track::net::{face_use, PlatformAt, ALIGHT_ONLY};
    let mut a = api();
    // a double running 112 degrees (a picture whose right is not the fixed axis's)
    let h = 112.0f64.to_radians();
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0 * h.cos(), 4000.0 * h.sin(), 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let k = a.w.net.k_at(0.0);
    let (x, y) = (2000.0 * h.cos(), 2000.0 * h.sin());
    assert_eq!(a.add_station_as(3, e, x, y, 200, "S".into(), TEMPLATE_SIDE, 2, x, y + 0.0 * k), 0, "{}", a.issues());
    let m = station(&a);
    let before = edges_of(&a, m);
    assert!(before.iter().all(|r| r.1 == 1 || r.1 == 4), "{before:?}");
    // disembarking only at the edge the picture draws above the first row
    assert_eq!(a.set_platform_edges(m, before[0].0, a.station_picture(m)[0], 3, 0), 0, "{}", a.issues());
    let after = edges_of(&a, m);
    assert_eq!(after[0].1, 3, "{after:?}");
    let used = a.w.net.node_platforms(m).filter_map(|p| match p.1.at() { Some(PlatformAt::On { face, .. }) => Some((p.0 .0, face)), _ => None }).find(|p| p.0 == before[0].0).unwrap().1;
    assert_eq!(face_use(used, true), ALIGHT_ONLY, "{used}");
}

/// T-4829 (was T-3977's paid at once): on a built station an edge added to a track waits for Construct, which pays the spread
/// it makes, as the quote says; a use costs nothing and undo and redo take it back and make it again.
#[test]
fn t3977_an_edge_added_at_a_built_station_pays_the_spread_at_construct() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    assert!(a.w.net.station_built(m));
    let per_m = a.w.net.edge_cost[e as usize] / a.w.net.edge_len[e as usize] / 2.0;
    let want = 2.0 * (200.0 + 2.0 * s160(3.0)) * per_m;
    let rows = edges_of(&a, m);
    let cash = a.cash();
    // a use costs nothing
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 3, 0), 0, "{}", a.issues());
    assert!(near(a.cash(), cash));
    assert_eq!(edges_of(&a, m)[0].1, 3);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 1, "undone");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 3, "made again");
    assert!(near(a.cash(), cash));
    // the second edge is held: drawn (below, 2 + 32 held) and quoted, nothing moved or paid yet
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 3, 2), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 3 + 4 * 2 + 32);
    assert!(near(a.cash(), cash) && a.w.net.station_spread(m).unwrap().is_empty());
    kept_same(&mut a, "an edge held at a built station");
    let (quote, charged) = paid(&mut a);
    assert!((quote - want).abs() < 1e-6 && (charged - want).abs() < 1e-6, "quoted {quote}, charged {charged} for a spread of {want}");
    assert_eq!(moves(&a).len(), 2);
    assert_eq!(edges_of(&a, m)[0].1, 3 + 4 * 2, "laid");
    kept_same(&mut a, "an edge added at a built station");
}

/// T-4991, T-5090: the station tool's pick gives post-spread offsets (last of a row, for the ghost box: a double's 2 m
/// about the centre line becomes 5 m), while the platform ends (for the track arrows) stay at each track's current
/// pre-spread drawn position.
#[test]
fn t4991_the_pick_of_an_island_on_a_double_shows_its_spread() {
    let mut a = api();
    let e = route(&mut a, 2);
    let k = a.w.net.k_at(0.0);
    let pick = a.station_pick(e, 2000.0, 0.0, 200, TEMPLATE_ISLAND, 2, 2000.0, 0.0);
    let off = |v: &[f64]| (0..v[1] as usize).map(|i| v[2 + i * 7 + 6]).collect::<Vec<_>>();
    assert!(off(&pick).iter().zip([5.0, -5.0]).all(|(x, y)| near(*x, y)), "{pick:?}");
    // T-5090: platform ends lie on the current (pre-spread) tracks (2 m about the centre line, not 5 m)
    assert!(near(pick[2 + 1].abs(), 2.0 * k) && near(pick[2 + 7 + 1].abs(), 2.0 * k), "{pick:?}");
    // Side platforms face out: nothing moves
    let side = a.station_pick(e, 2000.0, 0.0, 200, TEMPLATE_SIDE, 2, 2000.0, 0.0);
    assert!(off(&side).iter().zip([2.0, -2.0]).all(|(x, y)| near(*x, y)), "{side:?}");
    // placed, the tracks lie where the pick's box offsets showed
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let m = moves(&a);
    assert!(m.len() == 2 && near(m[0].1, 3.0) && near(m[1].1, -3.0), "{m:?}");
}

/// T-5090: when merging onto a 4-track bundle that already has a spread station on its left pair, `station_pick`'s
/// arrow ends follow every track's current drawn position (already-spread existing tracks + unspread new tracks),
/// while the 7th offset keeps the post-spread box positions.
#[test]
fn t5090_merge_pick_ends_follow_current_drawn_positions() {
    let mut a = api();
    let e = route(&mut a, 4);
    let k = a.w.net.k_at(0.0);
    // Place an Island on the left pair (tracks 0 and 1, initially at +6 and +2 m)
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 4.0 * k), 0, "{}", a.issues());
    let cur_offs: Vec<f64> = a.w.net.edge_recs[e as usize]
        .recs()
        .iter()
        .enumerate()
        .map(|(i, r)| ((3 - i) as f64 - 1.5) * 4.0 + a.pushed_at(e, r.key, 2000.0))
        .collect();
    // Hover the midpoint of the right pair (tracks 2 and 3) at their current drawn positions with Island to merge
    let hover_y = (cur_offs[2] + cur_offs[3]) / 2.0 * k;
    let pick = a.station_pick(e, 2000.0, 0.0, 200, TEMPLATE_ISLAND, 2, 2000.0, hover_y);
    let states: Vec<f64> = pick[2..].chunks(7).map(|r| r[5]).collect();
    assert_eq!(states, vec![2.0, 2.0, 1.0, 1.0], "existing left pair (2), new right pair (1)");
    // Arrow ends match current drawn positions (pre-new-spread)
    let end_ys: Vec<f64> = pick[2..].chunks(7).map(|r| r[1] / k).collect();
    for (got, want) in end_ys.iter().zip(&cur_offs) {
        assert!(near(*got, *want), "end y {got} != current {want} (cur={cur_offs:?}, pick={pick:?})");
    }
    // Box offsets (7th element) reflect post-spread positions (different from current on the newly spread right pair)
    let box_offs: Vec<f64> = pick[2..].chunks(7).map(|r| r[6]).collect();
    assert!(box_offs.iter().zip(&cur_offs).any(|(b, c)| (b - c).abs() > 1.0), "box offsets should reflect new spread: box={box_offs:?}, cur={cur_offs:?}");
}

/// T-5126: hovering tracks next to an already-spread station without joining it (`joined == -1`, e.g. outside the 12%
/// merge window or beside a constructed station) still preserves the existing spread in `station_pick`'s box offsets.
#[test]
fn t5126_unjoined_pick_preserves_existing_spread() {
    let mut a = api();
    let e = route(&mut a, 4);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // Constructed Island on the left pair (tracks 0 and 1) spreads tracks 2 and 3 rightwards
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 4.0 * k), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // Hover tracks 2 and 3 just outside the 12% merge window (30 m > 24 m) with Side platforms, still inside the existing spread span
    let x = 2000.0 + 30.0 * k;
    let cur_offs: Vec<f64> = a.w.net.edge_recs[e as usize]
        .recs()
        .iter()
        .enumerate()
        .map(|(i, r)| ((3 - i) as f64 - 1.5) * 4.0 + a.pushed_at(e, r.key, x))
        .collect();
    let hover_y = (cur_offs[2] + cur_offs[3]) / 2.0 * k;
    let pick = a.station_pick(e, x, 0.0, 200, TEMPLATE_SIDE, 2, x, hover_y);
    assert_eq!(pick[0], -1.0, "outside merge window should not join");
    let box_offs: Vec<f64> = pick[2..].chunks(7).map(|r| r[6]).collect();
    assert!((box_offs[2] - cur_offs[2]).abs() < 0.01 && (box_offs[3] - cur_offs[3]).abs() < 0.01,
        "box offsets on tracks 2-3 should preserve existing spread: box={box_offs:?}, cur={cur_offs:?}");
}

// T-4829: platforms dragged in the station panel's picture (a change of sides, `set_platform_edges`) on a constructed station
// are held until Construct (`face_plan`).

/// A constructed Side station on a straight double, its id and the picture's rows.
fn built_side(a: &mut TrackApi, x: f64) -> (u32, Vec<(u32, u8)>) {
    let e = route(a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(a, e, x, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(a);
    let rows = edges_of(a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4], "{rows:?}");
    (m, rows)
}

/// Her 11-29: drag the top platform between the tracks, then the bottom one, and Construct shifts the tracks: an island.
#[test]
fn t4829_platforms_dragged_between_the_tracks_are_an_island_at_construct() {
    let mut a = api();
    let (m, rows) = built_side(&mut a, 2000.0);
    let e = a.w.net.anchor_of(m).unwrap().0;
    let per_m = a.w.net.edge_cost[e as usize] / a.w.net.edge_len[e as usize] / 2.0;
    let want = 2.0 * (200.0 + 2.0 * s160(3.0)) * per_m;
    let cash = a.cash();
    // the top platform into the gap: drawn below its track, both its places marked held; trains still run the tracks as laid
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4 + 16 + 32, 4]);
    assert!(a.w.net.station_spread(m).unwrap().is_empty() && a.w.net.station_planned(m));
    assert!(near(a.cash(), cash), "nothing paid yet");
    assert!((a.blueprint_cost() - want).abs() < 1e-6, "quoted {} for {want}", a.blueprint_cost());
    kept_same(&mut a, "one platform held");
    // undo and redo
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4]);
    assert!(!a.w.net.station_planned(m) && a.blueprint_cost() < 1e-9);
    assert_eq!(a.redo(), 0, "{}", a.issues());
    // and the bottom one: two edges in one gap share its strip, so the island costs what the one platform did
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4 + 16 + 32, 1 + 16 + 32]);
    assert!((a.blueprint_cost() - want).abs() < 1e-6);
    // the save keeps what is held
    let back = crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    let n = (0..back.node_count() as u32).find(|&k| back.node_ok(k) && back.anchor_of(k).is_some()).unwrap();
    assert!(back.station_planned(n) && back.station_spread(n).unwrap().is_empty() && back.station_spread_as(n, true).unwrap().len() == 2);
    // Construct lays it: the tracks 3 m apart each way, paid as quoted
    let (quote, charged) = paid(&mut a);
    assert!((quote - want).abs() < 1e-6 && (charged - want).abs() < 1e-6, "quoted {quote}, charged {charged} for {want}");
    let mv = moves(&a);
    assert!(mv.len() == 2 && near(mv[0].1, 3.0) && near(mv[1].1, -3.0), "{mv:?}");
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4, 1]);
    assert!(!a.w.net.station_planned(m));
    kept_same(&mut a, "the island built");
    // back out to Side platforms: held too, quoted nothing and refunding nothing, and Construct All still reaches it
    let cash = a.cash();
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(moves(&a).len(), 2, "still an island until Construct");
    assert!(a.blueprint_cost() < 1e-9 && !a.w.net.blueprint_cost_items().is_empty());
    kept_same(&mut a, "a held side");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(near(a.cash(), cash) && a.w.net.station_spread(m).unwrap().is_empty());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4]);
    // set back as laid, a held change is gone: Cancel
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert!(!a.w.net.station_planned(m) && a.w.net.blueprint_cost_items().is_empty());
}

/// Review of T-4829: an island taken back to side platforms refunds nothing against the rest of the blueprint, so Construct All
/// charges its quote when a new station is built with it.
#[test]
fn t4829_a_held_removal_refunds_nothing_against_another_item() {
    let mut a = api();
    let (m, rows) = built_side(&mut a, 1000.0);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(moves(&a).len(), 2, "the island is laid");
    let e = a.w.net.anchor_of(m).unwrap().0;
    assert_eq!(place(&mut a, e, 3000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let other = a.blueprint_cost();
    assert!(other > 1e-3, "a new station costs something");
    let rows = edges_of(&a, m);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 0, 1), 0, "{}", a.issues());
    let (quote, charged) = paid(&mut a);
    assert!((quote - other).abs() < 1e-6 && (charged - other).abs() < 1e-6, "quoted {quote}, charged {charged}, the other station {other}");
    assert!(a.w.net.station_spread(m).unwrap().is_empty());
}

/// Review 2 of T-4829: a joined station counts its spread at its first stop node, so an island taken back at its other stop
/// node alone still refunds nothing against another item.
#[test]
fn t4829_a_held_removal_at_a_joined_stations_other_stop_refunds_nothing() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    for x in [1000.0, 1250.0] {
        assert_eq!(place(&mut a, e, x, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let at = |a: &TrackApi, x: f64| {
        let n = &a.w.net;
        let off = |m: u32| (n.anchor_of(m).unwrap().1 - x).abs();
        (0..n.node_count() as u32).filter(|&m| n.node_ok(m) && n.anchor_of(m).is_some()).min_by(|&p, &q| off(p).total_cmp(&off(q))).unwrap()
    };
    let (p, q) = (at(&a, 1000.0), at(&a, 1250.0));
    assert_eq!(a.join_station(q, p), 0, "{:?}", a.issue_kinds());
    let nodes = a.w.net.station_nodes(a.w.net.station_of(p).unwrap()).to_vec();
    assert_eq!(nodes.len(), 2);
    let (first, other) = (nodes[0], nodes[1]);
    // the other stop node's platforms dragged into an island and constructed: the station's spread, counted at its first
    let rows = edges_of(&a, other);
    assert_eq!(a.set_platform_edges(other, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(other, rows[1].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let spread = a.w.net.spread_split(first).1;
    assert!(spread > 1e-3 && !a.w.net.station_planned(first), "a spread of {spread}");
    // a new station, and the island taken back at the other stop node: Construct sets that one alone
    assert_eq!(place(&mut a, e, 3000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let cost = a.blueprint_cost();
    assert!(cost > 1e-3, "a new station costs something");
    let rows = edges_of(&a, other);
    assert_eq!(a.set_platform_edges(other, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(other, rows[1].0, 0.0, 0, 1), 0, "{}", a.issues());
    kept_same(&mut a, "held at the other stop node");
    let (quote, charged) = paid(&mut a);
    assert!((quote - cost).abs() < 1e-6 && (charged - cost).abs() < 1e-6, "quoted {quote}, charged {charged}, the new station {cost}");
    assert!(a.w.net.spread_split(first).1 < 1e-9, "the island is gone");
}

/// Review 2 of T-4829: Construct All that also builds a track held running both ways (T-4520) nests its edit in a second
/// Batch (`plan_ops`), and a held removal in it still refunds nothing, as `construct_cost`'s flat one does not.
#[test]
fn t4829_a_held_removal_beside_a_held_way_refunds_nothing() {
    let mut a = api();
    let (m, rows) = built_side(&mut a, 1000.0);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(moves(&a).len(), 2, "the island is laid");
    // a constructed two-way single 2 km away given a second track: the old one held both ways until Construct
    let ends = [0.0, 0.0, 0.0, 2000.0, 0.0, 0.0, 0.0, 4000.0, 2000.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let single = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p) && a.w.net.edge_recs[p as usize].n() == 1).expect("the single");
    assert_eq!(a.add_track(&[single], 0), 0, "{:?}", a.issue_kinds());
    assert!(a.w.net.edge_recs[single as usize].any_held());
    let cost = a.blueprint_cost();
    assert!(cost > 1e-3, "the second track costs something");
    let rows = edges_of(&a, m);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 0, 1), 0, "{}", a.issues());
    let (quote, charged) = paid(&mut a);
    assert!((quote - cost).abs() < 1e-6 && (charged - cost).abs() < 1e-6, "quoted {quote}, charged {charged}, the track {cost}");
    assert!(a.w.net.station_spread(m).unwrap().is_empty() && !a.w.net.edge_recs[single as usize].any_held());
}

/// Review 2 of T-4829: an island beside a track still in the blueprint (T-4085) has a spread still to lay on that track;
/// taken back to side platforms, Construct never lays it, so the quote leaves it out as the charge does.
#[test]
fn t4829_a_held_removal_beside_a_planned_track_is_quoted_as_charged() {
    let mut a = api();
    let (m, rows) = built_side(&mut a, 2000.0);
    let e = a.w.net.anchor_of(m).unwrap().0;
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_track(&[e], 1), 0, "{:?}", a.issue_kinds());
    let (all, built) = a.w.net.spread_split(m);
    assert!(built > 0.0 && all > built + 1e-3, "the island moves the planned track too: {all} {built}");
    // (the new track above has a row with no platform)
    let rows: Vec<(u32, u8)> = edges_of(&a, m).into_iter().filter(|r| r.1 != 0).collect();
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![4, 1], "{rows:?}");
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 0, 1), 0, "{}", a.issues());
    kept_same(&mut a, "held beside a planned track");
    let (quote, charged) = paid(&mut a);
    assert!((quote - charged).abs() < 1e-6, "quoted {quote}, charged {charged}");
    kept_same(&mut a, "constructed");
}

/// A side held where the spread it asks for has no room is refused, as placing it would be (50 m to a junction leaves
/// 30 for the S, under the 40 km/h length).
#[test]
fn t4829_a_held_side_needs_room() {
    let mut a = api();
    let e = route(&mut a, 2);
    let j = a.w.net.edge_a[e as usize];
    assert_eq!(a.add_route(&[1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -2000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[1.0, j as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -2000.0, 600.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 150.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    let rows = edges_of(&a, m);
    assert_ne!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0);
    assert!(a.issues().contains("NoRoomToSpread"), "{}", a.issues());
    assert!(!a.w.net.station_planned(m));
}

/// T-4829 with T-4940: an island held at a Side station near a plain joint runs its S on into the piece past the joint;
/// Construct charges what it was quoted, that part included, and taken back to Side platforms it refunds none of it against
/// another item.
#[test]
fn t4829_a_held_island_past_a_plain_joint_is_charged_as_quoted() {
    let mut a = api();
    let free = |x: f64| [0.0, 0.0, x, 0.0, 0.0];
    let ends = |p: [f64; 5], q: [f64; 5]| -> Vec<f64> { p.iter().chain(q.iter()).copied().collect() };
    assert_eq!(a.add_route(&ends(free(0.0), free(2000.0)), &[], 2, false), 0, "{}", a.issues());
    let first = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let j = a.w.net.edge_b[first as usize];
    assert_eq!(a.add_route(&ends([1.0, j as f64, 2000.0, 0.0, 0.0], free(4000.0)), &[], 2, false), 0, "{}", a.issues());
    let second = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != first).unwrap();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // Side platforms from 2050 to 2250, 50 m past the joint
    assert_eq!(a.add_station_as(3, second, 2150.0, 0.0, 200, "S".into(), TEMPLATE_SIDE, 2, 2150.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    assert_eq!(a.w.net.anchor_of(m).unwrap().0, second);
    let rows = edges_of(&a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4], "{rows:?}");
    // dragged into an island: held, its S toward x = 0 to run 96.8 m into the first piece
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 1, 0), 0, "{}", a.issues());
    let want = {
        let net = &a.w.net;
        assert!(net.station_spread(m).unwrap().is_empty() && net.station_planned(m));
        assert_eq!(net.station_spread_as(m, true).unwrap().iter().filter(|p| p.piece == first).count(), 2);
        let per_m = |e: u32| net.edge_cost[e as usize] / net.edge_len[e as usize] / 2.0;
        2.0 * (200.0 + s160(3.0) + 50.0) * per_m(second) + 2.0 * (s160(3.0) - 50.0) * per_m(first)
    };
    kept_same(&mut a, "an island held by a joint");
    let (quote, charged) = paid(&mut a);
    assert!((quote - want).abs() < 1e-6 && (charged - want).abs() < 1e-6, "quoted {quote}, charged {charged} for {want}");
    assert_eq!(a.w.net.station_spread(m).unwrap().iter().filter(|p| p.piece == first).count(), 2, "laid past the joint");
    assert!((a.w.net.spread_split(m).1 - want).abs() < 1e-6);
    // a new station on the first piece clear of the S, and the island taken back: Construct charges the new station alone
    assert_eq!(place(&mut a, first, 1000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let other = a.blueprint_cost();
    assert!(other > 1e-3, "a new station costs something");
    let rows = edges_of(&a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![4, 1], "{rows:?}");
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert!((a.blueprint_cost() - other).abs() < 1e-6, "the held removal is quoted nothing");
    kept_same(&mut a, "an island by a joint held back to Side");
    let (quote, charged) = paid(&mut a);
    assert!((quote - other).abs() < 1e-6 && (charged - other).abs() < 1e-6, "quoted {quote}, charged {charged}, the new station {other}");
    assert!(a.w.net.station_spread(m).unwrap().is_empty());
}

// T-5024: stations from before faces (`face == 0`) get their drawn side in the picture and can be edited like new ones.

/// Strip every platform face on station `m` to 0 (as a save from before T-3976 loads it).
fn strip_faces(a: &mut TrackApi, m: u32) {
    let mut d = a.w.net.station_data(m).unwrap();
    for p in d.at.all_mut() {
        if let crate::track::net::PlatformAt::On { face, .. } = p {
            *face = 0;
        }
    }
    assert_eq!(a.run(crate::track::world::Op::Station { node: m, data: Some(d) }), 0, "{}", a.issues());
    assert!(!a.w.net.station_faced(m));
}

#[test]
fn t5024_older_built_side_station_drags_to_island_and_adds_removes_edge() {
    let mut a = api();
    let (m, _) = built_side(&mut a, 2000.0);
    strip_faces(&mut a, m);
    let e = a.w.net.anchor_of(m).unwrap().0;
    let per_m = a.w.net.edge_cost[e as usize] / a.w.net.edge_len[e as usize] / 2.0;
    let want = 2.0 * (200.0 + 2.0 * s160(3.0)) * per_m;
    // picture gives the older Side station its drawn sides [1, 4]
    let rows = edges_of(&a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4], "{rows:?}");
    // no-op on drawn side is no edit
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert!(!a.w.net.station_faced(m));
    // use-only change on drawn side is free, undoable, and needs no Construct
    let cash = a.cash();
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 2, 0), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert!(!a.w.net.station_planned(m) && near(a.cash(), cash));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.w.net.station_faced(m));
    // drag both platforms into the gap: held with laid = 0, quoted as spread, survives save/load, Construct lays and charges
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4 + 16 + 32, 4]);
    assert!(a.w.net.station_spread(m).unwrap().is_empty() && a.w.net.station_planned(m));
    // dragging back to drawn side before Construct cancels back to face 0
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert!(!a.w.net.station_faced(m) && !a.w.net.station_planned(m));
    // drag both in
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(a.set_platform_edges(m, rows[1].0, 0.0, 1, 0), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4 + 16 + 32, 1 + 16 + 32]);
    assert!((a.blueprint_cost() - want).abs() < 1e-6);
    kept_same(&mut a, "older Side held as island");
    // save round-trip keeps the held plan with laid = 0
    let back = crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    let n = (0..back.node_count() as u32).find(|&k| back.node_ok(k) && back.anchor_of(k).is_some()).unwrap();
    assert!(back.station_planned(n) && back.station_spread(n).unwrap().is_empty() && back.station_spread_as(n, true).unwrap().len() == 2);
    // Construct lays the island and charges as quoted
    let (quote, charged) = paid(&mut a);
    assert!((quote - want).abs() < 1e-6 && (charged - want).abs() < 1e-6, "quoted {quote}, charged {charged} for {want}");
    assert_eq!(moves(&a).len(), 2);
    assert_eq!(edges_of(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![4, 1]);
    // Spanish solution on an older station: add a second edge, construct, remove one edge, add it back
    strip_faces(&mut a, m);
    let rows = edges_of(&a, m);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 1), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 1 + 4 + 32, "second edge held below");
    let (quote, charged) = paid(&mut a);
    assert!((quote - want).abs() < 1e-6 && (charged - want).abs() < 1e-6);
    assert_eq!(edges_of(&a, m)[0].1, 1 + 4);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 4 + 16, "top edge held removed");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 4);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 1, 1), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(edges_of(&a, m)[0].1, 1 + 4);
}

/// T-5024: on an older built station on one pair of an old two-pair quad (the pieces 8 m apart), dragging a platform
/// keeps 0 spread as laid until Construct, so built track never shifts early.
#[test]
fn t5024_older_built_old_quad_keeps_zero_spread_until_construct() {
    let mut a = api();
    a.old_quads = true;
    a.set_route_tangent(true);
    let _ = route(&mut a, 4);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&p| a.w.net.edge_ok(p)).collect();
    let local = *live.iter().min_by(|&&p, &&q| a.w.net.project(p, 2000.0, 0.0).1.total_cmp(&a.w.net.project(q, 2000.0, 0.0).1)).unwrap();
    assert_eq!(place(&mut a, local, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    strip_faces(&mut a, m);
    assert!(a.w.net.station_spread(m).unwrap().is_empty());
    // find station m's own group in the quad picture
    let rows_of = |a: &TrackApi| -> Vec<(u32, u8)> {
        let v = a.station_picture(m);
        let mut k = 2;
        for _ in 0..v[1] as usize {
            let (st, n) = (v[k], v[k + 4] as usize);
            k += 5;
            let mut rs = vec![];
            for _ in 0..n {
                rs.push((v[k + 3] as u32, v[k + 8] as u8));
                k += 10 + v[k + 7] as usize;
            }
            if st == m as f64 {
                return rs;
            }
        }
        vec![]
    };
    let rows = rows_of(&a);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4], "{rows:?}");
    // drag the inner track's platform into the gap: laid stays 0 (no spread yet), planned spreads at Construct
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert!(a.w.net.station_spread(m).unwrap().is_empty(), "built track does not shift before Construct");
    assert!(!a.w.net.station_spread_as(m, true).unwrap().is_empty());
    kept_same(&mut a, "older quad station held");
    let (quote, charged) = paid(&mut a);
    assert!(quote > 0.0 && (quote - charged).abs() < 1e-6, "quoted {quote}, charged {charged}");
}

/// T-5024: an older blueprint Side station spreads immediately when dragged; a pre-T-3971 drawn single-track passing
/// loop (two platforms sharing one track) stays un-edged.
#[test]
fn t5024_older_blueprint_drags_at_once_and_passing_loop_stays_refused() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    strip_faces(&mut a, m);
    let rows = edges_of(&a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4]);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 0, 1), 0, "{}", a.issues());
    assert_eq!(moves(&a).len(), 2, "blueprint spreads at once");
    // drawn single-track passing loop (2 platforms on 1 track): picture has edges 0 and set_platform_edges refuses
    let mut b = api();
    let e = route(&mut b, 1);
    let id = b.w.net.node_count() as u32;
    let nd = crate::track::net::NodeData { x: 2000.0, y: 0.0, level: Default::default(), flying: false };
    let st = crate::track::net::StationData {
        platform: 200, name: "L".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0,
        one: 0, fare: 0, own: String::new(), road: None, at: b.w.net.anchor_at(e, 2000.0, 0).into(), id: None,
    };
    assert_eq!(b.run(crate::track::world::Op::Batch(vec![
        crate::track::world::Op::Node { id, data: Some(nd) },
        crate::track::world::Op::Station { node: id, data: Some(st) },
    ])), 0, "{}", b.issues());
    let rows = edges_of(&b, id);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![0, 0], "{rows:?}");
    assert_ne!(b.set_platform_edges(id, rows[0].0, 0.0, 0, 1), 0);
}

/// T-5024 (review finding 2): a use-only click on an older platform whose drawn side faces another track (an old
/// two-pair quad, built with or without room to spread, and blueprint) stays free, unspread, unheld, undoable and
/// survives save/load.
#[test]
fn t5024_older_use_only_beside_other_track_is_free_and_unspread() {
    let quad_rows = |a: &TrackApi, m: u32| -> Vec<(u32, u8)> {
        let v = a.station_picture(m);
        let mut k = 2;
        for _ in 0..v[1] as usize {
            let (st, n) = (v[k], v[k + 4] as usize);
            k += 5;
            let mut rs = vec![];
            for _ in 0..n {
                rs.push((v[k + 3] as u32, v[k + 8] as u8));
                k += 10 + v[k + 7] as usize;
            }
            if st == m as f64 {
                return rs;
            }
        }
        vec![]
    };
    let setup = |x: f64, built: bool| {
        let mut a = api();
        a.old_quads = true;
        a.set_route_tangent(true);
        let _ = route(&mut a, 4);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&p| a.w.net.edge_ok(p)).collect();
        let local = *live.iter().min_by(|&&p, &&q| a.w.net.project(p, x, 0.0).1.total_cmp(&a.w.net.project(q, x, 0.0).1)).unwrap();
        let id = a.w.net.node_count() as u32;
        let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(local), x);
        let nd = crate::track::net::NodeData { x: px, y: py, level: Default::default(), flying: false };
        let st = crate::track::net::StationData {
            platform: 200, name: "S".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0,
            one: 0, fare: 0, own: String::new(), road: None, at: a.w.net.anchor_at(local, x, 0).into(), id: None,
        };
        assert_eq!(a.run(crate::track::world::Op::Batch(vec![
            crate::track::world::Op::Node { id, data: Some(nd) },
            crate::track::world::Op::Station { node: id, data: Some(st) },
        ])), 0, "{}", a.issues());
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        assert!(!a.w.net.station_faced(id));
        (a, id)
    };
    // 1. Built on an old two-pair quad: use-only on the inner platform (facing the other pair) costs nothing, moves nothing, needs no Construct, survives save/load, and undoes
    let (mut a, m) = setup(2000.0, true);
    let rows = quad_rows(&a, m);
    assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4], "{rows:?}");
    let cash = a.cash();
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 2, 0), 0, "{}", a.issues());
    assert_eq!(quad_rows(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert!(!a.w.net.station_planned(m) && !a.w.net.station_faced(m) && a.w.net.station_spread(m).unwrap().is_empty());
    assert!(near(a.cash(), cash) && a.blueprint_cost() < 1e-9);
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 3, 0), 0, "{}", a.issues());
    assert_eq!(quad_rows(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![3, 4]);
    let back = crate::track::world::TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap()).net;
    let n = (0..back.node_count() as u32).find(|&k| back.node_ok(k) && back.anchor_of(k).is_some()).unwrap();
    assert!(!back.station_planned(n) && !back.station_faced(n) && back.station_spread(n).unwrap().is_empty());
    let uses: Vec<u16> = back.node_platforms(n).filter_map(|p| match p.1.at() { Some(crate::track::net::PlatformAt::On { face, .. }) => Some(face), _ => None }).collect();
    assert!(uses.iter().any(|&f| f != 0 && f & crate::track::net::FACE_SIDES == 0), "saved use with laid=0: {uses:?}");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(quad_rows(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(quad_rows(&a, m).iter().map(|r| r.1).collect::<Vec<_>>(), vec![1, 4]);
    // 2. Built near piece end (no room to spread): use-only still succeeds, never refused with NoRoomToSpread
    let (mut b, mb) = setup(150.0, true);
    let rows = quad_rows(&b, mb);
    assert_eq!(b.set_platform_edges(mb, rows[0].0, 0.0, 2, 0), 0, "{}", b.issues());
    assert_eq!(quad_rows(&b, mb).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert!(!b.w.net.station_planned(mb) && b.blueprint_cost() < 1e-9);
    // 3. Blueprint on an old two-pair quad: use-only spreads nothing and adds no cost
    let (mut c, mc) = setup(2000.0, false);
    let cost_before = c.blueprint_cost();
    let rows = quad_rows(&c, mc);
    assert_eq!(c.set_platform_edges(mc, rows[0].0, 0.0, 2, 0), 0, "{}", c.issues());
    assert_eq!(quad_rows(&c, mc).iter().map(|r| r.1).collect::<Vec<_>>(), vec![2, 4]);
    assert!(c.w.net.station_spread(mc).unwrap().is_empty());
    assert!((c.blueprint_cost() - cost_before).abs() < 1e-9, "blueprint cost moved: {cost_before} -> {}", c.blueprint_cost());
}

/// T-5088: a station ahead on an outer pushed track shortens that track's S; inner tracks pushed the same way shorten
/// theirs to match so they never cross the outer track (and are refused where the shortened S falls below 40 km/h).
#[test]
fn t5088_shortened_outer_s_pulls_inner_s_in_so_tracks_never_cross() {
    let line_at = |a: &mut TrackApi, y_m: f64| -> u32 {
        let k = a.w.net.k_at(0.0);
        let before: std::collections::HashSet<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
        let e = [0.0, 0.0, 0.0, y_m * k, 0.0, 0.0, 0.0, 4000.0, y_m * k, 0.0];
        assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issues());
        (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && !before.contains(&e)).unwrap()
    };
    let mut a = api();
    let _top = line_at(&mut a, 8.0);
    let mid = line_at(&mut a, 0.0);
    let bot = line_at(&mut a, -8.0);
    // Silde on the bottom pair at x = 2280 (platforms 2180..2380); Sõjamäe on the middle pair at x = 2000 (1900..2100)
    // leaves 60 m for the right S on the bottom pair (2180 - 2100 - 20)
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, bot, 2280.0, -8.0 * k, 200, "Silde".into(), TEMPLATE_SIDE, 2, 2280.0, -8.0 * k), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, mid, 2000.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", a.issues());
    let pushes = a.w.net.station_spread(station_on(&a, mid)).unwrap();
    let mid_south = pushes.iter().find(|p| p.piece == mid && p.d < 0.0).expect("middle south track pushed");
    let bot_north = pushes.iter().find(|p| p.piece == bot && p.d < 0.0).expect("bottom north track pushed");
    assert!(near(bot_north.l[1], 60.0), "bottom right S shortened to 60 m: {bot_north:?}");
    assert!(mid_south.l[1] <= bot_north.l[1] + 1e-6, "inner S shortened to match outer S: {mid_south:?} vs {bot_north:?}");
    // even closer (20 m left < 40 km/h S): refused in both placement orders
    let mut b = api();
    let _top = line_at(&mut b, 8.0);
    let mid = line_at(&mut b, 0.0);
    let bot = line_at(&mut b, -8.0);
    assert_eq!(b.add_station_as(3, bot, 2240.0, -8.0 * k, 200, "Silde".into(), TEMPLATE_SIDE, 2, 2240.0, -8.0 * k), 0, "{}", b.issues());
    assert_ne!(b.add_station_as(3, mid, 2000.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0);
    assert!(b.issues().contains("NoRoomToSpread"), "{}", b.issues());
    let mut c = api();
    let _top = line_at(&mut c, 8.0);
    let mid = line_at(&mut c, 0.0);
    let bot = line_at(&mut c, -8.0);
    assert_eq!(c.add_station_as(3, mid, 2000.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", c.issues());
    assert_ne!(c.add_station_as(3, bot, 2240.0, -8.0 * k, 200, "Silde".into(), TEMPLATE_SIDE, 2, 2240.0, -8.0 * k), 0);
    assert!(c.issues().contains("NoRoomToSpread"), "{}", c.issues());
}

/// T-5088: a spread cannot push a track into a neighbour excluded from `lanes_around` (a piece split by a joint inside
/// the platform span, or another track family such as tram beside heavy rail), while a viaduct at another level clears.
#[test]
fn t5088_spread_refused_against_unjoined_or_other_family_neighbour() {
    // 1. Parallel heavy rail double with a plain joint at x = 2000 (not in lanes_around)
    let mut a = api();
    let k = a.w.net.k_at(0.0);
    let e = route(&mut a, 2);
    let y = -8.0 * k;
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 2000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let j = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 2000.0).abs() < 1.0).unwrap();
    assert_eq!(a.add_route(&[1.0, j as f64, 2000.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_ne!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0);
    assert!(a.issues().contains("NoRoomToSpread"), "{}", a.issues());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());

    // 2. Parallel tram double at y = -8 m (different track family)
    let mut b = api();
    let e = route(&mut b, 2);
    b.set_route_kind(3);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", b.issues());
    b.set_route_kind(0);
    assert_ne!(place(&mut b, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0);
    assert!(b.issues().contains("NoRoomToSpread"), "{}", b.issues());

    // 3. Parallel heavy rail double at level +1 (overpass, 8 m higher): clears vertically
    let mut c = api();
    let e = route(&mut c, 2);
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, y, 1.0, 0.0, 0.0, 4000.0, y, 1.0], &[], 2, false), 0, "{}", c.issues());
    assert_eq!(place(&mut c, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", c.issues());
}

/// T-5088: two stations on parallel pieces past `LANE_GAP_M` (9 m inner gap) cannot both push toward each other and
/// squeeze the gap below `TRACK_PITCH_M`.
#[test]
fn t5088_two_spreads_past_lane_gap_cannot_squeeze_gap_below_pitch() {
    let mut a = api();
    let k = a.w.net.k_at(0.0);
    let e1 = route(&mut a, 2);
    let y = -13.0 * k; // inner tracks 9 m apart (> LANE_GAP_M = 8.5 m)
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != e1).unwrap();
    assert_eq!(a.add_station_as(3, e1, 2000.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", a.issues());
    // B opposite A pushes +3 m toward A's -3 m -> 3 m gap < 4 m: refused
    assert_ne!(a.add_station_as(3, e2, 2000.0, y, 200, "B".into(), TEMPLATE_ISLAND, 2, 2000.0, y), 0);
    assert!(a.issues().contains("NoRoomToSpread"), "{}", a.issues());
    // B clear of A's S-curve: succeeds
    assert_eq!(a.add_station_as(3, e2, 2600.0, y, 200, "B".into(), TEMPLATE_ISLAND, 2, 2600.0, y), 0, "{}", a.issues());
}

/// T-5089: a spread near a dead end (loose end) stays pushed out to the loose end without requiring a rejoin S-curve
/// on that side, including on 4-track bundles, short standalone pieces (both ends loose), and loose ends past a plain
/// joint; clearance against neighbouring tracks is still enforced.
#[test]
fn t5089_spread_near_loose_end_stays_open_and_keeps_clearance() {
    use crate::track::net::push_at;
    // 1. 4-track bundle with station 10 m from dead end at x = 0 (platforms 10..210)
    let mut a = api();
    let e = route(&mut a, 4);
    assert_eq!(place(&mut a, e, 110.0, TEMPLATE_ISLAND, 4, 0.0), 0, "{}", a.issues());
    let pushes = a.w.net.station_spread(station(&a)).unwrap();
    assert_eq!(pushes.len(), 2, "{pushes:?}");
    let len = a.w.net.edge_len[e as usize];
    for p in &pushes {
        assert!(near(p.s[0], 0.0) && near(p.s[1], 210.0), "span extended to loose end: {p:?}");
        assert!(near(p.l[0], 0.0) && near(p.l[1], s160(6.0)), "no rejoin S on dead-end side: {p:?}");
        assert!(near(push_at(p, 0.0, len), p.d) && near(push_at(p, 110.0, len), p.d), "{p:?}");
    }
    // no slow zone on the dead-end side (only on the right S)
    let lims = a.w.net.track_limits(e, pushes[0].key, a.w.net.v_cap(e));
    assert!(lims.iter().all(|l| l.s1 <= 210.0 || l.v >= 160.0 / 3.6 - 0.01), "{lims:?}");

    // 2. Short standalone piece (230 m) with loose ends at BOTH ends: l = [0, 0], push_at returns d everywhere
    let mut b = api();
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 230.0, 0.0, 0.0], &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(place(&mut b, eb, 115.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", b.issues());
    let pb = b.w.net.station_spread(station(&b)).unwrap();
    let lb = b.w.net.edge_len[eb as usize];
    assert_eq!(pb.len(), 2, "{pb:?}");
    for p in &pb {
        assert!(near(p.l[0], 0.0) && near(p.l[1], 0.0), "{p:?}");
        for s in [0.0, 50.0, 115.0, 200.0, lb] {
            assert!(near(push_at(p, s, lb), p.d), "s={s} got {} want {}", push_at(p, s, lb), p.d);
        }
    }

    // 3. Loose end past a plain joint: 15 m stub piece + 2000 m piece, station 10 m past joint stays spread across both
    let mut c = api();
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 15.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
    let stub = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    let j = c.w.net.edge_b[stub as usize];
    assert_eq!(c.add_route(&[1.0, j as f64, 15.0, 0.0, 0.0, 0.0, 0.0, 2015.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
    let main = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e) && e != stub).unwrap();
    assert_eq!(c.add_station_as(3, main, 125.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 125.0, 0.0), 0, "{}", c.issues());
    let pc = c.w.net.station_spread(station(&c)).unwrap();
    assert_eq!(pc.iter().filter(|p| p.piece == stub).count(), 2, "spread extends onto stub: {pc:?}");
    for p in pc.iter().filter(|p| p.piece == stub) {
        let ls = c.w.net.edge_len[stub as usize];
        assert!(near(push_at(p, 0.0, ls), p.d) && near(push_at(p, ls, ls), p.d), "{p:?}");
    }

    // 4. Clearance still enforced on the open dead-end stretch (parallel tram double at y = -8 m refuses)
    let mut d = api();
    let k = d.w.net.k_at(0.0);
    let ed = route(&mut d, 2);
    d.set_route_kind(3);
    assert_eq!(d.add_route(&[0.0, 0.0, 0.0, -8.0 * k, 0.0, 0.0, 0.0, 4000.0, -8.0 * k, 0.0], &[], 2, false), 0, "{}", d.issues());
    d.set_route_kind(0);
    assert_ne!(place(&mut d, ed, 110.0, TEMPLATE_ISLAND, 2, 0.0), 0);
    assert!(d.issues().contains("NoRoomToSpread"), "{}", d.issues());
}

/// T-5089: adjacent stations can spread cleanly:
/// (1) two adjacent Island stations on the same double track 50 m apart stay spread across the gap without double-counting at their seam;
/// (2) an Island station beside an offset Side station on a parallel double extends the pushed neighbour's span across the overlapping platform.
#[test]
fn t5089_spread_near_adjacent_stations_preserves_clearance() {
    use crate::track::net::push_at;
    // 1. Two adjacent Island stations on the same double track (platforms 1900..2100 and 2150..2350, 50 m gap)
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2250.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    let len = a.w.net.edge_len[e as usize];
    let all = a.w.net.spread_all();
    let key0 = a.w.net.edge_recs[e as usize].recs()[0].key;
    let sum_at = |s: f64| all.pushes.iter().filter(|(_, p)| p.piece == e && p.key == key0).map(|(_, p)| push_at(p, s, len)).sum::<f64>();
    for s in [1950.0, 2100.0, 2124.9, 2125.0, 2125.1, 2150.0, 2300.0] {
        assert!(near(sum_at(s), 3.0), "seam at s={s}: got {}", sum_at(s));
    }
    kept_same(&mut a, "two adjacent islands");
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "quoted {quote}, charged {charge}");
    kept_same(&mut a, "two adjacent islands built");

    // 2. Offset side-by-side stations on parallel doubles (Single on bottom pair's outer track 1950..2150 facing out,
    // Island on top pair 1900..2100): bottom pair's pushed span extends across the overlapping platform
    let mut b = api();
    let k = b.w.net.k_at(0.0);
    let top = route(&mut b, 2);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, -8.0 * k, 0.0, 0.0, 0.0, 4000.0, -8.0 * k, 0.0], &[], 2, false), 0, "{}", b.issues());
    let bot = (0..b.w.net.edge_count() as u32).find(|&p| b.w.net.edge_ok(p) && p != top).unwrap();
    assert_eq!(b.add_station_as(3, bot, 2050.0, -8.0 * k, 200, "B".into(), TEMPLATE_SINGLE, 1, 2050.0, -12.0 * k), 0, "{}", b.issues());
    assert!(b.w.net.station_spread(station_on(&b, bot)).unwrap().is_empty(), "outer single platform has no spread");
    assert_eq!(b.add_station_as(3, top, 2000.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", b.issues());
    let pushes = b.w.net.station_spread(station_on(&b, top)).unwrap();
    let bot_south = pushes.iter().filter(|p| p.piece == bot).find(|p| near(p.s[1], 2150.0)).expect("bottom south pushed across overlapping platform");
    assert!(near(bot_south.s[0], 1900.0) && near(bot_south.s[1], 2150.0), "{bot_south:?}");
}

/// T-5127: placing an island platform station right at the dead end of a double track (clicking the dead-end node,
/// `kind == 1`, or within 5 m of it on the edge) places an anchor with island faces and parts the tracks all the way
/// to the dead end instead of falling back to an unspread end-node station.
#[test]
fn t5127_dead_end_double_track_island_station_spreads_tracks() {
    use crate::track::net::{push_at, FACE_LEFT, FACE_RIGHT};

    // 1. Clicking dead-end node a (kind = 1) and dead-end node b (kind = 1) on a 4 km double track
    let mut a = api();
    let e = route(&mut a, 2);
    let len = a.w.net.edge_len[e as usize];
    let (na, nb) = (a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]);
    assert_eq!(a.add_station_as(1, na, 0.0, 0.0, 200, "West".into(), TEMPLATE_ISLAND, 2, 0.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.platform_len(na), 0, "dead-end node stays a plain loose end");
    let sw = a.last_stations()[0];
    assert!(a.w.net.anchor_of(sw).is_some(), "placed as an anchor");
    assert_eq!(a.station_faces(sw), vec![0, FACE_RIGHT as u8, 1, FACE_LEFT as u8], "island faces");
    assert_eq!(a.station_slots(sw), vec![0, 1], "spread slots");
    assert!(a.w.net.drawn_by_track(e), "piece drawn track by track");
    let pw = a.w.net.station_spread(sw).unwrap();
    assert_eq!(pw.len(), 2, "{pw:?}");
    for p in &pw {
        assert!(near(p.d.abs(), 3.0), "each track pushed 3 m: {p:?}");
        assert!(near(p.s[0], 0.0) && near(p.l[0], 0.0), "open to dead end a: {p:?}");
        assert!(p.l[1] > 50.0, "rejoin S on inner side: {p:?}");
        assert!(near(push_at(p, 0.0, len), p.d), "spread reaches s=0: {p:?}");
    }

    assert_eq!(a.add_station_as(1, nb, 0.0, 0.0, 200, "East".into(), TEMPLATE_ISLAND, 2, len, 0.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.platform_len(nb), 0, "dead-end node b stays a plain loose end");
    let se = a.last_stations()[0];
    let pe = a.w.net.station_spread(se).unwrap();
    assert_eq!(pe.len(), 2, "{pe:?}");
    for p in &pe {
        assert!(near(p.d.abs(), 3.0), "each track pushed 3 m: {p:?}");
        assert!(near(p.s[1], len) && near(p.l[1], 0.0), "open to dead end b: {p:?}");
        assert!(p.l[0] > 50.0, "rejoin S on inner side: {p:?}");
        assert!(near(push_at(p, len, len), p.d), "spread reaches s=len: {p:?}");
    }
    assert_eq!(a.spreads().len(), 4 * 9, "all 4 pushes exported to map");

    // 2. Clicking on the edge within 5 m of the dead end (hits joint_at -> anchor_clear_of)
    let mut b = api();
    let eb = route(&mut b, 2);
    assert_eq!(b.add_station_as(3, eb, 2.0, 0.0, 200, "NearEnd".into(), TEMPLATE_ISLAND, 2, 2.0, 0.0), 0, "{}", b.issues());
    let sb = b.last_stations()[0];
    assert!(b.w.net.anchor_of(sb).is_some(), "near-end edge click placed as anchor");
    let pb = b.w.net.station_spread(sb).unwrap();
    assert_eq!(pb.len(), 2, "{pb:?}");
    assert!(pb.iter().all(|p| near(p.s[0], 0.0) && near(p.l[0], 0.0) && near(p.d.abs(), 3.0)), "{pb:?}");

    // 3. Dead end with a plain joint inside the platform length (80 m + 1000 m): unjoins and spreads to dead end
    let mut c = api();
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 80.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
    let e0 = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    let (end_a, mid_j) = (c.w.net.edge_a[e0 as usize], c.w.net.edge_b[e0 as usize]);
    assert_eq!(c.add_route(&[1.0, mid_j as f64, 80.0, 0.0, 0.0, 0.0, 0.0, 1080.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
    assert_eq!(c.add_station_as(1, end_a, 0.0, 0.0, 200, "Joined".into(), TEMPLATE_ISLAND, 2, 0.0, 0.0), 0, "{}", c.issues());
    let sc = c.last_stations()[0];
    let pc = c.w.net.station_spread(sc).unwrap();
    assert_eq!(pc.len(), 2, "{pc:?}");
    assert!(pc.iter().all(|p| near(p.s[0], 0.0) && near(p.l[0], 0.0) && near(p.d.abs(), 3.0)), "{pc:?}");

    // 4. Dead-end island refused when a parallel track blocks the spread
    let mut d = api();
    let k = d.w.net.k_at(0.0);
    let ed = route(&mut d, 2);
    let nd = d.w.net.edge_a[ed as usize];
    d.set_route_kind(3);
    assert_eq!(d.add_route(&[0.0, 0.0, 0.0, -8.0 * k, 0.0, 0.0, 0.0, 4000.0, -8.0 * k, 0.0], &[], 2, false), 0, "{}", d.issues());
    d.set_route_kind(0);
    assert_ne!(d.preview_station_as(1, nd, 0.0, 0.0, 200, TEMPLATE_ISLAND, 2, 0.0, 0.0), 0);
    assert!(d.issues().contains("NoRoomToSpread"), "{}", d.issues());
    assert_ne!(d.add_station_as(1, nd, 0.0, 0.0, 200, "Blocked".into(), TEMPLATE_ISLAND, 2, 0.0, 0.0), 0);
    assert!(d.issues().contains("NoRoomToSpread"), "{}", d.issues());
}

/// T-4941 (g4d): Add a track, Remove track, rebuild and one-track switches preserve surviving tracks' platform faces so
/// spread stations keep their spread instead of silently dropping faces to 0.
#[test]
fn t4941_add_and_remove_track_preserve_island_faces_and_spread() {
    use crate::track::net::{PlatformAt, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
    let faces_of = |a: &TrackApi, m: u32| -> Vec<(u8, u16)> {
        let mut v: Vec<(u8, u16)> = a.w.net.node_platforms(m).filter_map(|(_, p)| match p.at() {
            Some(PlatformAt::On { piece, key, mid, face }) => Some((key, a.w.net.face_on_piece(piece, mid, face) & FACE_SIDES)),
            _ => None,
        }).collect();
        v.sort_by_key(|x| x.0);
        v
    };

    // 1. Add a track beside a built 2-track island station: faces and spread survive through Add a track and Construct
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    let was_faces = faces_of(&a, m);
    assert_eq!(was_faces.len(), 2);
    assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issue_kinds());
    assert_eq!(faces_of(&a, m), was_faces, "add_track keeps faces");
    assert_eq!(a.w.net.station_spread(m).unwrap().len(), 3, "all 3 tracks spread after add_track");
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "quoted {quote}, charged {charge}");
    assert_eq!(faces_of(&a, m), was_faces, "construct keeps faces");
    assert_eq!(a.w.net.station_spread(m).unwrap().len(), 3, "all 3 tracks stay spread after construct");

    // 2. Reduce 3-track island station piece 3 -> 2 (triggers anchor_followed -> anchor_laid): surviving 2 keep faces & spread
    let mut b = api();
    let eb = route(&mut b, 2);
    assert_eq!(b.add_track(&[eb], 1), 0, "{}", b.issue_kinds());
    assert_eq!(place(&mut b, eb, 2000.0, TEMPLATE_ISLAND, 3, 0.0), 0, "{}", b.issues());
    let mb = station(&b);
    let keys_b: Vec<u8> = b.w.net.edge_recs[eb as usize].recs().iter().map(|r| r.key).collect();
    {
        let mut d = b.w.net.edge_data(eb).unwrap();
        d.tracks = d.tracks.without(&[2], b.w.net.right_hand);
        assert_eq!(b.run(Op::Edge { id: eb, data: Some(d) }), 0, "{}", b.issues());
    }
    let fb = faces_of(&b, mb);
    let mut want_b = vec![(keys_b[0], FACE_RIGHT), (keys_b[1], FACE_LEFT)];
    want_b.sort_by_key(|x| x.0);
    assert_eq!(fb, want_b, "surviving island pair keeps faces: {fb:?}");
    let pb = b.w.net.station_spread(mb).unwrap();
    assert_eq!(pb.len(), 2, "island spread preserved after 3 -> 2 track reduction: {pb:?}");
    assert!(pb.iter().all(|p| near(p.d.abs(), 3.0)), "{pb:?}");

    // 3. Reduce 2-track island piece 2 -> 1, then Add a track back on the right (1 -> 2, triggers doubled -> anchor_laid)
    {
        let mut d = b.w.net.edge_data(eb).unwrap();
        d.tracks = d.tracks.keep_one(keys_b[0], 1).unwrap();
        assert_eq!(b.run(Op::Edge { id: eb, data: Some(d) }), 0, "{}", b.issues());
    }
    let f1 = faces_of(&b, mb);
    assert!(f1.iter().all(|&(k, f)| k == keys_b[0] && f == FACE_RIGHT), "surviving single track keeps face: {f1:?}");
    assert_eq!(b.add_track(&[eb], -1), 0, "{}", b.issue_kinds());
    let f2 = faces_of(&b, mb);
    assert!(f2.iter().any(|&(k, f)| k == keys_b[0] && f == FACE_RIGHT), "original track keeps face after 1 -> 2 add_track: {f2:?}");
    let p2 = b.w.net.station_spread(mb).unwrap();
    assert_eq!(p2.len(), 2, "spread returns when 2nd track added back: {p2:?}");

    // 4. Switching a 2-track island station to one-track keeps its surviving track's face (and spread)
    let mut c = api();
    let ec = route(&mut c, 2);
    assert_eq!(place(&mut c, ec, 2000.0, TEMPLATE_ISLAND, 2, 0.0), 0, "{}", c.issues());
    let mc = station(&c);
    assert_eq!(c.set_station_tracks(mc, true), 0, "{}", c.issues());
    let fc = faces_of(&c, mc);
    assert_eq!(fc.len(), 1);
    assert_ne!(fc[0].1, 0, "one-track switch preserves surviving face: {fc:?}");
    let pc = c.w.net.station_spread(mc).unwrap();
    assert_eq!(pc.len(), 1, "inward face on one track pushes the other track 6 m: {pc:?}");
    assert!(near(pc[0].d.abs(), 6.0), "{pc:?}");
}

/// T-4941: side-by-side stations on adjacent parallel pieces coordinate their spread together as one cluster instead of
/// each pushing the other's tracks and double-counting shared strips.
#[test]
fn t4941_side_by_side_stations_on_parallel_pieces_share_one_strip() {
    let place_on = |a: &mut TrackApi, e: u32, x: f64, tpl: u8| {
        let y0 = a.w.net.node_y[a.w.net.edge_a[e as usize] as usize];
        let k = a.w.net.k_at(y0);
        // aim at e's current drawn centre (accounting for any spread already pushing e aside)
        let recs = a.w.net.edge_recs[e as usize].recs();
        let shift: f64 = recs.iter().map(|r| a.pushed_at(e, r.key, x)).sum::<f64>() / recs.len() as f64;
        let y = y0 + shift * k;
        a.add_station_as(3, e, x, y0, 200, "S".into(), tpl, 2, x, y)
    };
    let top_bot = |a: &TrackApi, e1: u32, e2: u32| {
        let y1 = a.w.net.node_y[a.w.net.edge_a[e1 as usize] as usize];
        let y2 = a.w.net.node_y[a.w.net.edge_a[e2 as usize] as usize];
        if y1 >= y2 { (e1, e2) } else { (e2, e1) }
    };

    // 1. Old two-pair quad (4 m between inner tracks): Side platforms on each pair share ONE 6 m strip (+3 m / -3 m)
    let mut a = api();
    let (q1, q2) = quad(&mut a);
    let (e1, e2) = top_bot(&a, q1, q2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(place_on(&mut a, e1, 2000.0, TEMPLATE_SIDE), 0, "{}", a.issues());
    let s1 = station_on(&a, e1);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let built_before = a.costs()[1];
    // Place second Side station in blueprint on the pair beside (offset 30 m so it stays a separate station, not joined)
    assert_eq!(place_on(&mut a, e2, 2030.0, TEMPLATE_SIDE), 0, "{}", a.issues());
    let s2 = station_on(&a, e2);
    assert_ne!(a.w.net.station_of(s1), a.w.net.station_of(s2), "two separate side-by-side stations");
    assert!((a.costs()[1] - built_before).abs() < 1e-6, "blueprint partner must not change built cost: {} vs {built_before}", a.costs()[1]);
    let p1 = a.w.net.station_spread(s1).unwrap();
    let p2 = a.w.net.station_spread(s2).unwrap();
    assert_eq!(p1, p2, "both stations share one coordinated spread");
    assert_eq!(p1.len(), 4, "all 4 tracks move: {p1:?}");
    let d1: Vec<f64> = p1.iter().filter(|p| p.piece == e1).map(|p| p.d).collect();
    let d2: Vec<f64> = p1.iter().filter(|p| p.piece == e2).map(|p| p.d).collect();
    assert!(d1.iter().all(|&d| near(d, 3.0)), "e1 moves +3 m left: {d1:?}");
    assert!(d2.iter().all(|&d| near(d, -3.0)), "e2 moves -3 m right: {d2:?}");
    assert_eq!(a.w.net.spread_all().pushes.len(), 4, "cluster emitted once in spread_all");
    kept_same(&mut a, "side-by-side mixed built and blueprint");
    let (quote, charge) = paid(&mut a);
    assert!((quote - charge).abs() < 1e-6, "quoted {quote}, charged {charge}");
    kept_same(&mut a, "side-by-side both built");

    // Deleting the cluster leader updates the surviving partner's spread via spread_update
    assert_eq!(a.remove_station(s1), 0, "{}", a.issues());
    let solo = a.w.net.spread_all();
    assert_eq!(solo.pushes.len(), 2, "surviving station pushes e1 alone: {:?}", solo.pushes);
    assert!(solo.pushes.iter().all(|(_, p)| p.piece == e1 && near(p.d, 6.0)), "{:?}", solo.pushes);

    // 2. Two doubles drawn 8 m apart (12 m centre-to-centre): Side on each shares ONE strip (+1 m / -1 m -> 10 m gap)
    let mut b = api();
    let k = b.w.net.k_at(0.0);
    let b1 = route(&mut b, 2);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, -12.0 * k, 0.0, 0.0, 0.0, 4000.0, -12.0 * k, 0.0], &[], 2, false), 0, "{}", b.issues());
    let b2 = (0..b.w.net.edge_count() as u32).find(|&p| b.w.net.edge_ok(p) && p != b1).unwrap();
    assert_eq!(place_on(&mut b, b1, 2000.0, TEMPLATE_SIDE), 0, "{}", b.issues());
    assert_eq!(place_on(&mut b, b2, 2030.0, TEMPLATE_SIDE), 0, "{}", b.issues());
    assert_ne!(b.w.net.station_of(station_on(&b, b1)), b.w.net.station_of(station_on(&b, b2)));
    let pb = b.w.net.spread_all();
    assert_eq!(pb.pushes.len(), 4, "8 m apart doubles emitted once: {:?}", pb.pushes);
    assert!(pb.pushes.iter().filter(|(_, p)| p.piece == b1).all(|(_, p)| near(p.d, 1.0)), "{:?}", pb.pushes);
    assert!(pb.pushes.iter().filter(|(_, p)| p.piece == b2).all(|(_, p)| near(p.d, -1.0)), "{:?}", pb.pushes);

    // 3. Island on each pair of an old two-pair quad matches Island on a 4-track piece (outer two move +-6 m, inner two 0 m)
    let mut c = api();
    let (cq1, cq2) = quad(&mut c);
    let (c1, c2) = top_bot(&c, cq1, cq2);
    assert_eq!(place_on(&mut c, c1, 2000.0, TEMPLATE_ISLAND), 0, "{}", c.issues());
    assert_eq!(place_on(&mut c, c2, 2030.0, TEMPLATE_ISLAND), 0, "{}", c.issues());
    assert_ne!(c.w.net.station_of(station_on(&c, c1)), c.w.net.station_of(station_on(&c, c2)));
    let pc = c.w.net.spread_all();
    assert_eq!(pc.pushes.len(), 2, "only outer two tracks move: {:?}", pc.pushes);
    assert!(pc.pushes.iter().any(|(_, p)| p.piece == c1 && near(p.d, 6.0)), "{:?}", pc.pushes);
    assert!(pc.pushes.iter().any(|(_, p)| p.piece == c2 && near(p.d, -6.0)), "{:?}", pc.pushes);
}

#[test]
fn t4998_edge_add_price_and_station_faces_uses() {
    use crate::track::net::{ALIGHT_ONLY, BOARD_ONLY, FACE_LEFT, FACE_RIGHT};
    let row_prices = |a: &TrackApi, m: u32| -> Vec<f64> {
        let v = a.station_picture(m);
        let (mut k, mut out) = (7, vec![]);
        for _ in 0..v[6] as usize {
            out.push(v[k + 9]);
            k += 10 + v[k + 7] as usize;
        }
        out
    };
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let m = station(&a);
    // Blueprint station: edge_price is 0
    assert_eq!(row_prices(&a, m), vec![0.0, 0.0]);
    // Construct -> built Side station: adding an inner edge on either track shows the exact spread cost Construct will charge
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let p_side = row_prices(&a, m);
    assert!(p_side[0] > 0.0 && (p_side[0] - p_side[1]).abs() < 1e-6, "built Side edge prices: {p_side:?}");
    let rows = edges_of(&a, m);
    // Add inner edge on track 0 (held until Construct): quote matches hovered price, and track 1's inner edge now costs 0 (shared strip)
    assert_eq!(a.set_platform_edges(m, rows[0].0, 0.0, 2, 3), 0, "{}", a.issues());
    let quote = a.blueprint_cost();
    assert!((quote - p_side[0]).abs() < 1e-6, "hovered {p_side:?} vs quote {quote}");
    assert_eq!(row_prices(&a, m), vec![0.0, 0.0], "track 0 has both edges, track 1 shares strip");
    // Before Construct, station_faces carries only the laid outer edge with its BOARD_ONLY use (not the held inner edge)
    assert_eq!(
        a.station_faces(m),
        vec![0, (FACE_LEFT | (u16::from(BOARD_ONLY) << 2)) as u8, 1, FACE_RIGHT as u8],
        "held inner edge not laid yet"
    );
    // Construct: now both edges of track 0 are laid with BOARD_ONLY left and ALIGHT_ONLY right
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(
        a.station_faces(m),
        vec![
            0,
            (FACE_LEFT | FACE_RIGHT | (u16::from(BOARD_ONLY) << 2) | (u16::from(ALIGHT_ONLY) << 4)) as u8,
            1,
            FACE_RIGHT as u8,
        ],
        "laid Spanish track uses in station_faces"
    );
}

/// T-5169: station spread traces each track individually across joints via saved track-to-track links:
/// 1. When a 4-track piece splits at M with slots 0-1 forking into a 2-track Y-junction while slots 2-3 carry 1-to-1
///    into a 2-track continuation, slot 0's S shortens before M while slot 3 runs full length onto its 2-track piece.
/// 2. A 4-track piece narrowing to a 2-track piece (slots 0-1 linked, slots 2-3 dead-end) carries slot 0's S onto the
///    2-track piece while slot 3 treats the dead-end node as loose and stays pushed open to it.
#[test]
fn t5169_spread_continues_per_track_past_branch_and_narrowing() {
    let free = |x: f64, y: f64| [0.0, 0.0, x, y, 0.0];
    let ends = |p: [f64; 5], q: [f64; 5]| -> Vec<f64> { p.iter().chain(q.iter()).copied().collect() };

    // 1. 4-track A (0..2000) -> M (2000): slots 0-1 fork onto two 2-track pieces (d1, d1_alt) while slots 2-3 carry
    // 1-to-1 onto 2-track d2. Side platforms on middle two tracks (slots 1-2) centred at x = 1800 (span 1700..1900,
    // 100 m to M): pushes slot 0 (+6 m) and slot 3 (-6 m). Full 160 km/h S for 6 m is ~208 m; 40 km/h least is ~52 m.
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let p_a = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let m_node = a.w.net.edge_b[p_a as usize];
    a.set_route_join(&[2000.0, 4.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([1.0, m_node as f64, 2000.0, 0.0, 0.0], free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let p_d1 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != p_a).unwrap();
    a.set_route_join(&[2000.0, -4.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([1.0, m_node as f64, 2000.0, 0.0, 0.0], free(4000.0, -600.0)), &[], 2, false), 0, "{}", a.issues());
    let p_d2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != p_a && e != p_d1).unwrap();
    a.set_route_join(&[2000.0, 4.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([1.0, m_node as f64, 2000.0, 0.0, 0.0], free(4000.0, 600.0)), &[], 2, false), 0, "{}", a.issues());
    let p_d1_alt = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != p_a && e != p_d1 && e != p_d2).unwrap();
    assert_eq!(place(&mut a, p_a, 1800.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", a.issues());
    let pushes = a.w.net.station_spread(station(&a)).unwrap();
    let key0 = a.w.net.edge_recs[p_a as usize].recs()[0].key;
    let key3 = a.w.net.edge_recs[p_a as usize].recs()[3].key;
    let p0 = pushes.iter().find(|p| p.piece == p_a && p.key == key0).expect("slot 0 pushed on A");
    let p3 = pushes.iter().find(|p| p.piece == p_a && p.key == key3).expect("slot 3 pushed on A");
    assert!(near(p0.l[1], 80.0), "slot 0 S shortened to 80 m before Y-fork on slots 0-1: {p0:?}");
    assert!(near(p3.l[1], s160(6.0)), "slot 3 S runs full length past Y-fork on slots 0-1: {p3:?}");
    assert!(pushes.iter().any(|p| p.piece == p_d2 && near(p.d, -6.0)), "slot 3 push carries onto d2: {pushes:?}");
    assert!(!pushes.iter().any(|p| (p.piece == p_d1 || p.piece == p_d1_alt) && p.d > 0.0), "slot 0 push stops before d1/d1_alt: {pushes:?}");

    // 2. 4-track A (0..2000) narrowing to 2-track B (2000..4000, linked to slots 0-1; slots 2-3 dead-end at M).
    // Side platforms on middle two tracks centred at x = 1850 (span 1750..1950, 50 m to M < 52 m + 20 m):
    // slot 0 carries its full S onto 2-track B, while slot 3 sees M as a loose end and stays pushed open to M.
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", b.issues());
    let q_a = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    let m2 = b.w.net.edge_b[q_a as usize];
    b.set_route_join(&[2000.0, 4.0, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends([1.0, m2 as f64, 2000.0, 0.0, 0.0], free(4000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
    let q_b = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e) && e != q_a).unwrap();
    assert_eq!(place(&mut b, q_a, 1850.0, TEMPLATE_SIDE, 2, 0.0), 0, "{}", b.issues());
    let pb = b.w.net.station_spread(station(&b)).unwrap();
    let k0 = b.w.net.edge_recs[q_a as usize].recs()[0].key;
    let k3 = b.w.net.edge_recs[q_a as usize].recs()[3].key;
    let q0 = pb.iter().find(|p| p.piece == q_a && p.key == k0).expect("slot 0 pushed on A");
    let q3 = pb.iter().find(|p| p.piece == q_a && p.key == k3).expect("slot 3 pushed on A");
    assert!(near(q0.l[1], s160(6.0)), "slot 0 runs full S into 2-track B: {q0:?}");
    assert!(pb.iter().any(|p| p.piece == q_b && near(p.d, 6.0)), "slot 0 push emitted on 2-track B: {pb:?}");
    assert!(near(q3.l[1], 0.0) && near(q3.s[1], 2000.0), "dead-ended slot 3 stays open to M: {q3:?}");
}

/// T-5062: on a 5-track piece spread by an existing station on `[0, 1]`, hovering the drawn midpoints of every
/// 2-of-5 window (`[0,1]`, `[1,2]`, `[2,3]`, `[3,4]`) picks that exact window via `lane_window`, both when merging
/// within 12% and when placing a separate station past 12%.
#[test]
fn t5062_all_two_of_five_windows_with_spread() {
    let mut a = api();
    let e = route(&mut a, 5);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // Built Island on left pair [0, 1] spreads all 5 tracks: base [+8, +4, 0, -4, -8] -> [+11, +1, -3, -7, -11].
    assert_eq!(place(&mut a, e, 2000.0, TEMPLATE_ISLAND, 2, 6.0 * k), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = station(&a);
    let drawn_at = |a: &TrackApi, s: f64| -> Vec<f64> {
        a.w.net.edge_recs[e as usize]
            .recs()
            .iter()
            .map(|r| a.w.net.track_off_at(e, r.key, s))
            .collect()
    };

    // 1. Within 12% (x = 2000): states mark existing [0, 1] as 2.0 and newly covered tracks of [w, w+1] as 1.0.
    let cur0 = drawn_at(&a, 2000.0);
    assert!((cur0[0] - cur0[1] - 10.0).abs() < 0.05, "island gap widened to 10 m: {cur0:?}");
    for w in 0..4usize {
        let hover_y = (cur0[w] + cur0[w + 1]) * 0.5 * k;
        let pick = a.station_pick(e, 2000.0, 0.0, 200, TEMPLATE_SIDE, 2, 2000.0, hover_y);
        assert_eq!(pick[0], m as f64, "window [{w},{}] merges with m", w + 1);
        let states: Vec<f64> = pick[2..].chunks(7).map(|r| r[5]).collect();
        let want: Vec<f64> = (0..5)
            .map(|i| if i < 2 { 2.0 } else if i == w || i == w + 1 { 1.0 } else { 0.0 })
            .collect();
        assert_eq!(states, want, "merged window [{w},{}] with spread (cur={cur0:?})", w + 1);
    }

    // 2. Past 12% (x = 2030, still inside the existing spread span): every 2-of-5 window [0,1]..[3,4] is picked cleanly.
    let x_out = 2030.0 * k;
    let cur1 = drawn_at(&a, 2030.0);
    for w in 0..4usize {
        let hover_y = (cur1[w] + cur1[w + 1]) * 0.5 * k;
        let pick = a.station_pick(e, x_out, 0.0, 200, TEMPLATE_SIDE, 2, x_out, hover_y);
        assert_eq!(pick[0], -1.0, "window [{w},{}] past 12% does not merge", w + 1);
        let states: Vec<f64> = pick[2..].chunks(7).map(|r| r[5]).collect();
        let want: Vec<f64> = (0..5).map(|i| if i == w || i == w + 1 { 1.0 } else { 0.0 }).collect();
        assert_eq!(states, want, "separate window [{w},{}] with spread (cur={cur1:?})", w + 1);
    }

    // 3. Single template on a spread 2-track piece reads drawn (pushed) positions too: inner face on track 0
    // (+1.5 m -> FACE_RIGHT) pushes track 1 from -2 m to -8 m; Single hovering -8 m picks track 1 cleanly.
    let mut b = api();
    let e2 = route(&mut b, 2);
    assert_eq!(place(&mut b, e2, 2000.0, TEMPLATE_SINGLE, 1, 1.5 * k), 0, "{}", b.issues());
    let off1 = b.w.net.track_off_at(e2, b.w.net.edge_recs[e2 as usize].recs()[1].key, 2000.0);
    assert!((off1 + 8.0).abs() < 0.05, "inner single platform pushes track 1 to -8 m: {off1}");
    let pick = b.station_pick(e2, 2000.0, 0.0, 200, TEMPLATE_SINGLE, 1, 2000.0, off1 * k);
    assert_eq!(pick[2..].chunks(7).map(|r| r[5]).collect::<Vec<_>>(), vec![2.0, 1.0]);
}
