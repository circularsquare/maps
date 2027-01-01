//! Commutes and outings between zones need a way home, longer trips don't: docs/demand-runtime.md "A way back".

use super::tests::fixture_world;
use super::*;
use crate::demand::purpose::ERRANDS;
use crate::demand::way_back::way_back;
use crate::shared::SPAN_NO_BOARD;

/// Tokyo, Shinjuku, Ueno, Omiya, Takasaki; `END` is the only one in Gunma.
const LL: [f64; 10] = [139.7671, 35.6812, 139.7006, 35.6896, 139.7774, 35.7138, 139.6239, 35.9064, 139.0124, 36.3221];
const END: usize = 4;

/// Tokyo and Gunma, each commute between zones with an outing beside it: their own are too short for the line.
fn world() -> IntercityApi {
    let mut v: serde_json::Value = serde_json::from_str(&fixture_world(&["tyo", "gnm"])).unwrap();
    for pack in v["zones"].as_array_mut().unwrap() {
        let n = pack["commute_trips"].as_array().unwrap().len();
        for (to, from) in [("home", "home"), ("place", "place"), ("zone", "work"), ("trips", "trips")] {
            pack[format!("everyday_{to}")] = pack[format!("commute_{from}")].clone();
        }
        pack["everyday_kind"] = vec![ERRANDS; n].into();
        pack["everyday_walk"] = vec![0.; n].into();
    }
    IntercityApi::new(&v.to_string()).unwrap()
}

/// One line through the five, where nobody boards at `END`, whose riders have no way back; `listed`: whether the
/// populations are told. With `window`, the pairs with an end at `END` alone.
fn solved(api: &IntercityApi, listed: bool, window: bool) -> IntercityApi {
    let mut t = vec![0f32; 6 * 5];
    for lev in 0..3 {
        t[lev * 5..lev * 5 + 4].fill(600.);
        t[(3 + lev) * 5 + 1..(3 + lev) * 5 + 5].fill(600.);
    }
    let mut span = vec![1f32; PERIODS * 10];
    for q in 0..PERIODS {
        (span[10 * q + END], span[10 * q + 5]) = (SPAN_NO_BOARD, SPAN_NO_BOARD);
    }
    let (line_n, stops, tph, cars) = ([5], [0, 1, 2, 3, 4], [12.; 3], [10.]);
    let net = NetIn { span, ..NetIn::default() };
    let groups = way_back(&LL, &line_n, &stops, &t, &tph, &cars, net.clone()).unwrap();
    assert_eq!(groups, [0, 0, 0, 0, 1]);
    let net = NetIn { way_back: if listed { groups } else { vec![] }, ..net };
    let mut a = api.beside();
    if window {
        a.set_window(&[0, 0, 0, 0, 1], &[], 0., 1., 0);
    }
    a.set_network_ll(&LL, &line_n, &stops, &t, &tph, &cars, net).unwrap();
    a.set_fares(1.5, 0.1, &[8.; 10]).unwrap();
    assert!(a.solve(0));
    a
}

/// docs/demand-runtime.md "A way back"
#[test]
fn commutes_and_outings_between_zones_need_a_way_back() {
    let world = world();
    for window in [false, true] {
        let (before, now) = (solved(&world, false, window), solved(&world, true, window));
        let zone = |gid: u32| now.m.comp_of_gid[gid as usize] as usize;
        let ends = now.zones_at(&[0, 0, 0, 0, 1]);
        let at_end = |z: usize| ends.contains(&(z as u32));
        // pairs to `END`, and those from it, which a window prices the other way round
        let (b, n) = (before.per(0).unwrap(), now.per(0).unwrap());
        let (mut to, mut from, mut rode_to) = (0, 0, 0);
        for (i, c) in now.cpairs.iter().enumerate() {
            let (h, w, _) = now.m.commutes[c.c as usize];
            let (h, w) = (at_end(h as usize), at_end(zone(w)));
            if h != w {
                assert_eq!(n.c_frac[i], 0.);
                if w { to += 1 } else { from += 1 }
                rode_to += (w && b.c_frac[i] > 0.) as u32;
            } else {
                assert_eq!(b.c_frac[i].to_bits(), n.c_frac[i].to_bits());
            }
        }
        assert!(to > 0 && from > 0 && rode_to > 0, "window {window}: {to} commutes there, {rode_to} by rail with no list, {from} from there");
        let mut outings = 0;
        for (i, e) in now.epairs.iter().enumerate() {
            let (h, a) = now.epair_zones(e);
            if at_end(h) != at_end(a) {
                assert_eq!(n.e_frac[i], 0.);
                outings += (b.e_frac[i] > 0.) as u32;
            } else {
                assert_eq!(b.e_frac[i].to_bits(), n.e_frac[i].to_bits());
            }
        }
        assert!(outings > 0, "window {window}");
        // every trip counted rides, and the longer trips, each way chosen alone, are as they were
        // (one line, so a boarding each)
        let rode = |p: &Period| p.avg.rn_board.iter().map(|&v| v as f64).sum::<f64>();
        let counted = |p: &Period| p.rail + p.c_rail + p.e_rail;
        assert!((rode(n) - counted(n)).abs() < 1e-4 * counted(n), "window {window}: {} counted, {} rode", counted(n), rode(n));
        // (a window loads a trip home as the way out turned round, so there everyone counted boards)
        assert!(window || rode(b) < counted(b) * 0.999, "window {window}: {} counted, {} rode", counted(b), rode(b));
        assert!(n.rail > 0. && n.rail.to_bits() == b.rail.to_bits());
    }
}

/// docs/demand-runtime.md "A way back"
#[test]
fn the_explorer_between_zones_rides_as_the_commutes_do() {
    let world = world();
    let (before, now) = (solved(&world, false, false), solved(&world, true, false));
    let place = |g: &Group| world.m.zones[world.m.cell_zone[g.lo]].place as u32;
    let (tyo, gnm) = (place(&world.m.groups[0]), place(world.m.groups.last().unwrap()));
    let at = |a: &IntercityApi| a.market_trip_between(0, WEEKDAY as u32, tyo, -1, 0, gnm, -1);
    let (b, n) = (at(&before), at(&now));
    assert!(b[23] > 0. && b[20] > 0. && n[23] == 0. && n[20] == 0., "commutes {} {}, outings {} {}", b[23], n[23], b[20], n[20]);
    assert!(n[3] > 0. && n[3] == b[3], "longer trips {} {}", b[3], n[3]);
}
