//! T-2216: place pairs with no road and no flight between them (islands), solved with rail as their
//! only way (`Params::bound_share` against a drive over a bridge that is not there), against the
//! solve with the rule off (`ISLANDS_OFF`, this thread only). notes/T-2216.md "Stage 1".

use super::tests::{composition, real_world, rows_json, solve_all, world_packs};
use super::*;
use crate::demand::kernel::skims_for;
use serde_json::json;

fn set_off(off: bool) {
    ISLANDS_OFF.with(|c| c.set(off));
}

/// `world_packs`, place 0's first zone with commuters and errands (a fifth walking) to place 3's,
/// across the sea.
fn island_packs() -> Vec<String> {
    let mut packs = world_packs();
    let mut v: serde_json::Value = serde_json::from_str(&packs[0]).unwrap();
    let add = [
        ("commute_home", json!([0])),
        ("commute_place", json!([3])),
        ("commute_work", json!([0])),
        ("commute_trips", json!([4000.])),
        ("everyday_home", json!([0])),
        ("everyday_place", json!([3])),
        ("everyday_zone", json!([0])),
        ("everyday_kind", json!([0])),
        ("everyday_trips", json!([3000.])),
        ("everyday_walk", json!([0.2])),
    ];
    for (k, x) in add {
        v[k] = x;
    }
    packs[0] = v.to_string();
    packs
}

/// `world_lines`' lines in places 0 and 1 and in place 2, and with `sea` a line from place 0's
/// centre to place 3 across the sea (111 km) taking `sea` seconds each way.
fn lines(a: &mut IntercityApi, sea: Option<f32>) {
    let mut ll = vec![0., 50., 0.15, 50., 1.4, 50., 1.5, 50.04];
    let mut n = vec![4u32];
    let mut stops = vec![0u32, 1, 2, 3];
    let mut times = vec![0f32; 24];
    for lev in 0..3 {
        for k in 0..3 {
            times[lev * 4 + k] = if k == 1 { 2400. } else { 300. };
            times[(3 + lev) * 4 + k + 1] = if k == 1 { 2400. } else { 300. };
        }
    }
    let mut tph = vec![6f32, 6., 6.];
    let mut cars = vec![8f32];
    let mut add = |pts: &[f64], s: f32| {
        let k = ll.len() as u32 / 2;
        ll.extend_from_slice(pts);
        n.push(2);
        stops.extend([k, k + 1]);
        times.extend([s, 0., s, 0., s, 0., 0., s, 0., s, 0., s]);
        tph.extend([6f32, 6., 6.]);
        cars.push(8.);
    };
    add(&[11., 50., 10.88, 50.02], 600.);
    if let Some(s) = sea {
        add(&[0., 50., 0., 49.], s);
    }
    a.set_network_ll(&ll, &n, &stops, &times, &tph, &cars, NetIn::default()).unwrap();
    let k = 2 * stops.len();
    a.set_fares(2., 0.1, &vec![20.; k]).unwrap();
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
fn load_bits(l: &Loads) -> [Vec<u32>; 7] {
    [&l.seg, &l.board, &l.alight, &l.rn_board, &l.rn_alight, &l.entry, &l.exit].map(|v| bits(v))
}
/// A solved period's figures that must not move, to the bit (its time and the walking left out).
fn period_bits(a: &IntercityApi, q: usize) -> (Vec<u64>, [Vec<u32>; 7], [Vec<u32>; 7], Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let s = a.per(q).unwrap();
    let head = [s.rail, s.trips, s.c_rail, s.c_trips, s.e_rail, s.e_trips, s.round as f64, s.rail_d.d, s.rail_d.d_km, s.rail_d.km].map(f64::to_bits).to_vec();
    (head, load_bits(&s.avg), load_bits(&s.c_avg), bits(&s.pair_rail), bits(&s.st), bits(&s.c_frac), bits(&s.e_frac))
}
/// Each pair's rail share of its trips this period.
fn share(a: &IntercityApi, pass: &Pass, i: usize) -> f64 {
    pass.pair_rail[i] as f64 / (a.pairs[i].trips * SHARES[0] as f64)
}
fn across(a: &IntercityApi, i: usize) -> bool {
    let (x, y) = (a.m.zones[a.pairs[i].a as usize].place, a.m.zones[a.pairs[i].b as usize].place);
    (x == 3) != (y == 3)
}

#[test]
fn island_pairs_ride_by_the_bound_and_every_other_pair_as_before() {
    let packs = island_packs();
    let world = composition(&packs, Some(&rows_json(&packs)));
    let open = |off: bool, sea: Option<f32>| {
        set_off(off);
        let mut a = IntercityApi::new(&world).unwrap();
        lines(&mut a, sea);
        solve_all(&mut a);
        set_off(false);
        a
    };
    // no line across the sea: the same solve to the bit, every period (but the errands' walkers
    // across the sea, who are gone)
    let (on, off) = (open(false, None), open(true, None));
    for q in 0..PERIODS {
        assert!(period_bits(&on, q) == period_bits(&off, q), "period {q}");
    }
    assert!(on.per(0).unwrap().e_walk < off.per(0).unwrap().e_walk);
    let e = on.m.everyday.iter().find(|e| on.m.gid_place[e.a as usize] == 3).unwrap();
    assert_eq!(e.walk, 0.);
    // the panels' figures with no line: no car and no plane between places 0 and 3, no way for the
    // trips and for every outing across (`everyday_place_legs`' last two numbers: legs, rail on them)
    assert_eq!(on.m.corridor_mode(&Directs::of(&on.m.places), 0, 3), [0., 0.]);
    let legs = |a: &IntercityApi| (0..PERIODS).flat_map(|q| a.everyday_place_legs(q).chunks_exact(8).filter(|c| c[0] == 3.).map(|c| (c[2], c[6], c[7])).collect::<Vec<_>>()).collect::<Vec<_>>();
    let none = legs(&on);
    assert!(!none.is_empty() && none.iter().all(|&(all, apart, rail)| apart > 0. && apart <= all && rail == 0.), "{none:?}");

    // T-5906: the explorer with no line: the commutes and outings across have no way
    let ask = |a: &IntercityApi| a.market_trip_between(0, WEEKDAY as u32, 0, a.m.places[0].off as i32, 0, 3, a.m.places[3].off as i32);
    let dry = ask(&on);
    assert!(dry[2] > 0. && dry[22] > 0. && dry[19] > 0. && (dry[27], dry[28]) == (dry[22], dry[19]), "no way {:?} of {:?}", &dry[27..29], &dry[19..23]);

    // a fast line across: the pairs across ride, all of them at the stations; every pair with a car
    // or a plane, and every commute and outing on one landmass, as without the rule to the bit
    for (sea, all_ride) in [(600., true), (3600., true), (72000., false)] {
        let (on, off) = (open(false, Some(sea)), open(true, Some(sea)));
        set_off(true);
        let per = off.per(0).unwrap();
        let (g, p, ix) = (&per.g, &per.p, &per.xi);
        let b = off.pass_on(g, p, 0, &skims_for(g, p, &off.want), ix);
        set_off(false);
        let a = on.pass_on(g, p, 0, &skims_for(g, p, &on.want), ix);
        assert!(off.pairs.len() < on.pairs.len() && (0..off.pairs.len()).all(|i| !across(&off, i)));
        for (i, pr) in off.pairs.iter().enumerate() {
            let j = on.pair_at(pr.a as usize, pr.b as usize) as usize;
            assert_eq!(a.pair_rail[j].to_bits(), b.pair_rail[i].to_bits(), "pair {} {}", pr.a, pr.b);
        }
        assert_eq!((on.cpairs.len(), on.epairs.len()), (off.cpairs.len(), off.epairs.len()));
        let road = |z: usize| on.m.places[on.m.zones[z].place].road;
        for (i, cp) in on.cpairs.iter().enumerate() {
            let (h, w, _) = on.m.commutes[cp.c as usize];
            let w = on.m.comp_of_gid[w as usize] as usize;
            assert_eq!(cp.trip.apart,road(h as usize) != road(w) || on.m.zone_land(&on.m.zones[h as usize]) != on.m.zone_land(&on.m.zones[w]));
            if !cp.trip.apart {
                assert_eq!(a.c_frac[i].to_bits(), b.c_frac[i].to_bits());
            }
        }
        for (i, ep) in on.epairs.iter().enumerate() {
            if !ep.trip.apart {
                assert_eq!(a.e_frac[i].to_bits(), b.e_frac[i].to_bits());
            }
        }
        // the pairs across: rail by the bound, all of it up to 3 times the drive, none from 4
        let shares: Vec<f64> = (0..on.pairs.len()).filter(|&i| across(&on, i)).map(|i| share(&on, &a, i)).collect();
        let top = shares.iter().cloned().fold(0., f64::max);
        if all_ride {
            assert!((top - 1.).abs() < 1e-6, "sea {sea}: best share {top}");
        } else {
            assert_eq!(top, 0., "sea {sea}: {shares:?}");
        }
        // the commute and errands across: as the longer trips
        let ci = on.cpairs.iter().position(|c| c.trip.apart).unwrap();
        let ei = on.epairs.iter().position(|e| e.trip.apart).unwrap();
        // (what rail takes of the outings across is counted: all of them where all ride)
        let across = legs(&on);
        assert!(across.iter().all(|&(_, apart, rail)| rail <= apart + 1e-9) && across.iter().any(|&(_, apart, rail)| (rail > 0.) == all_ride && apart > 0.), "sea {sea}: {across:?}");
        if all_ride {
            assert!(a.c_frac[ci] == 1. && a.e_frac[ei] > 0.99, "commute {}, errands {}", a.c_frac[ci], a.e_frac[ei]);
        } else {
            assert_eq!((a.c_frac[ci], a.e_frac[ei]), (0., 0.));
        }
        // the trip explorer between the two stations' zones: the pass's share, and a route whether or not anyone rides
        let (z0, z3) = (on.m.places[0].off as i32, on.m.places[3].off as i32);
        let h = ask(&on);
        let i = on.pair_at(on.m.comp_of_gid[z0 as usize] as usize, on.m.comp_of_gid[z3 as usize] as usize) as usize;
        let s_pass = on.per(0).unwrap().pair_rail[i] as f64 / (on.pairs[i].trips * SHARES[0] as f64);
        assert!((h[3] / h[2] - s_pass).abs() < 1e-4, "sea {sea}: explorer {} pass {s_pass}", h[3] / h[2]);
        assert!((h[3] / h[2] - p.bound_share(h[6] as f32, h[17] as f32, 0., 1.) as f64).abs() < 1e-3, "rail {} drive {}", h[6], h[17]);
        assert!(h[14] == 0. && h[12] >= 1., "sea {sea}: code {}, routes {}", h[14], h[12]);
        assert_eq!((h[2], h[19], h[22]), (dry[2], dry[19], dry[22]), "sea {sea}: the trips are the same");
        if !all_ride {
            // T-5906: nobody rides: the one best route at share 0, nobody of the commutes and outings with a way
            let route = market_trip::MT_HEAD + h[11] as usize * market_trip::MT_PAIR_LEN;
            assert_eq!((h[3], h[20], h[23]), (0., 0., 0.), "sea {sea}: riders");
            assert_eq!((h[12], h[13], h[route + 1]), (1., 0., 0.), "sea {sea}: routes, share not listed, the route's share");
            assert!(h[route + 2] >= 1., "sea {sea}: the route has no legs");
            assert_eq!((h[27], h[28]), (h[22], h[19]), "sea {sea}: no way");
        }
        assert_eq!((h[4], h[5]), (0., 0.), "no plane, no car");
    }
    // a speed between: rail fades between 3 and 4 times the drive, as the explorer prices it
    let mut faded = false;
    for sea in [14400f32, 18000., 21600., 25200., 28800.] {
        let on = open(false, Some(sea));
        let (z0, z3) = (on.m.places[0].off as i32, on.m.places[3].off as i32);
        let h = on.market_trip_between(0, WEEKDAY as u32, 0, z0, 0, 3, z3);
        let s = h[3] / h[2];
        let q = h[6] / h[17];
        assert!((s - ((4. - q) as f64).clamp(0., 1.)).abs() < 1e-3, "sea {sea}: ratio {q}, share {s}");
        faded |= s > 0.01 && s < 0.99;
    }
    assert!(faded, "some speed between the two");
    // no network: no route, and with the rule off the old code
    for off in [false, true] {
        set_off(off);
        let mut a = IntercityApi::new(&world).unwrap();
        a.set_network_ll(&[], &[], &[], &[], &[], &[], NetIn::default()).unwrap();
        assert!(a.solve(0));
        let h = a.market_trip_between(0, WEEKDAY as u32, 0, -1, 0, 3, -1);
        assert_eq!(h[14], if off { 5. } else { 2. });
        set_off(false);
    }
}

fn set_lands_off(off: bool) {
    ZONE_LANDS_OFF.with(|c| c.set(off));
}

/// `world_packs`, place 0's second zone (10 km east of its first) on an island of its own: a part
/// not reaching the grid's edge on the main part's world landmass, as Salamis. Its people commute
/// to place 1 and run errands to place 0's first zone (a third walking).
pub(super) fn zone_island_packs() -> Vec<String> {
    let mut packs = world_packs();
    let mut v: serde_json::Value = serde_json::from_str(&packs[0]).unwrap();
    let add = [
        ("zone_parts", json!([[[0, 1.0]], [[1, 1.0]], [[0, 1.0]]])),
        ("site_part", json!([0, 1, 0])),
        ("parts", json!({"people": [350000., 100000.], "jobs": [210000., 30000.], "open": [1, 0], "landmass": [0, 0]})),
        ("commute_home", json!([1])),
        ("commute_place", json!([1])),
        ("commute_work", json!([0])),
        ("commute_trips", json!([2000.])),
        ("everyday_home", json!([1])),
        ("everyday_place", json!([0])),
        ("everyday_zone", json!([0])),
        ("everyday_kind", json!([0])),
        ("everyday_trips", json!([1500.])),
        ("everyday_walk", json!([0.3])),
    ];
    for (k, x) in add {
        v[k] = x;
    }
    packs[0] = v.to_string();
    packs
}

/// T-2216 stage 2: a zone off its pack's main land has no car to any other zone, its pairs ride by
/// the bound (no plane between them); every pair of two zones on one land as before, to the bit.
#[test]
fn zones_off_their_main_land_ride_by_the_bound() {
    let packs = zone_island_packs();
    let world = composition(&packs, Some(&rows_json(&packs)));
    let open = |off: bool, net: bool| {
        set_lands_off(off);
        let mut a = IntercityApi::new(&world).unwrap();
        if net {
            lines(&mut a, None);
        } else {
            a.set_network_ll(&[], &[], &[], &[], &[], &[], NetIn::default()).unwrap();
        }
        solve_all(&mut a);
        set_lands_off(false);
        a
    };
    let (on, off) = (open(false, true), open(true, true));
    let isle = on.m.comp_of_gid[on.m.places[0].off as usize + 1] as usize;
    assert!(on.m.zone_land(&on.m.zones[isle]) != on.m.zone_land(&on.m.zones[isle - 1]));
    assert_eq!(on.m.zone_land(&on.m.zones[isle - 1]), on.m.zone_land(&on.m.zones[isle + 1]));
    let touches = |a: &IntercityApi, i: usize| a.pairs[i].a as usize == isle || a.pairs[i].b as usize == isle;
    // the station 0.7 km from the island's site is the island's: only the island reaches it, and
    // the island no other
    let st_isle = 1;
    for (z, list) in on.access.iter().chain(&on.access_work).enumerate().map(|(k, l)| (k % on.m.zones.len(), l)) {
        assert!(list.iter().all(|e| (e.0 == st_isle) == (z == isle)), "zone {z}: {list:?}");
    }
    // in a single pass, every pair not touching the island whose zones reach the same stations as
    // with the rule off to the bit
    let per = off.per(0).unwrap();
    let (g, p, ix) = (&per.g, &per.p, &per.xi);
    set_lands_off(true);
    let b = off.pass_on(g, p, 0, &skims_for(g, p, &off.want), ix);
    set_lands_off(false);
    let a = on.pass_on(g, p, 0, &skims_for(g, p, &on.want), ix);
    let same_access = |z: usize| on.access[z] == off.access[z] && on.access_work[z] == off.access_work[z];
    let (mut n_isle, mut n_same) = (0, 0);
    for i in 0..on.pairs.len() {
        let (za, zb) = (on.pairs[i].a as usize, on.pairs[i].b as usize);
        let j = off.pair_at(za, zb);
        if touches(&on, i) {
            n_isle += 1;
            let r = on.m.zone_rule(&on.m.zones[za], &on.m.zones[zb]);
            assert!(!r.car && r.bounded(), "pair {i}");
            // a short ride against a drive over a bridge: everyone rides
            assert!((share(&on, &a, i) - 1.).abs() < 1e-6, "pair {i}: on {}", share(&on, &a, i));
            if j != u32::MAX {
                assert!(share(&off, &b, j as usize) < 1., "pair {i}: off {}", share(&off, &b, j as usize));
            }
        } else if same_access(za) && same_access(zb) {
            n_same += 1;
            assert_eq!(a.pair_rail[i].to_bits(), b.pair_rail[j as usize].to_bits(), "pair {i}");
        }
    }
    assert!(n_isle >= 2 && n_same > 0, "the island's pairs with place 1 ({n_isle}), others the same ({n_same})");
    // its commute and errands: apart, no walkers, all ride
    let ci = on.cpairs.iter().position(|c| on.m.commutes[c.c as usize].0 as usize == isle).unwrap();
    let ei = on.epairs.iter().position(|e| on.m.everyday[e.e as usize].h as usize == isle).unwrap();
    let cj = off.cpairs.iter().position(|c| off.m.commutes[c.c as usize].0 as usize == isle).unwrap();
    let ej = off.epairs.iter().position(|e| off.m.everyday[e.e as usize].h as usize == isle).unwrap();
    assert!(on.cpairs[ci].trip.apart && on.epairs[ei].trip.apart && !off.cpairs[cj].trip.apart && !off.epairs[ej].trip.apart);
    assert_eq!(on.m.everyday[on.epairs[ei].e as usize].walk, 0.);
    assert!(off.m.everyday[off.epairs[ej].e as usize].walk > 0.29);
    assert!(a.c_frac[ci] == 1. && a.e_frac[ei] > 0.99, "commute {} errands {}", a.c_frac[ci], a.e_frac[ei]);
    // the panels' figures: the island's share of place 0's trips with place 1 has no car (and no plane
    // here, so no way but rail), and so has its share of the place's own row
    let (d_on, d_off) = (Directs::of(&on.m.places), Directs::of(&off.m.places));
    set_lands_off(true);
    let m_off = off.m.corridor_mode(&d_off, 0, 1);
    let off_empty = off.m.apart().own.is_empty() && off.m.apart().cross.is_empty();
    set_lands_off(false);
    let m_on = on.m.corridor_mode(&d_on, 0, 1);
    assert!(m_off[1] > 0.99 && m_on[1] > 0. && m_on[1] < m_off[1] - 1e-6, "car share with place 1: off {m_off:?} on {m_on:?}");
    assert!(m_on[0] == 0. && m_on[0] + m_on[1] < 1., "no plane: the rest has no way, {m_on:?}");
    assert!(on.m.apart().own.get(&0).is_some_and(|&f| f > 0. && f <= 1.), "own row share {:?}", on.m.apart().own);
    assert!(off_empty);
    // the trip explorer: from the island no car to place 1 or to its own place's first zone; from
    // that first zone the car as before
    let none = open(false, false);
    let (z0, z1) = (none.m.places[0].off as i32, none.m.places[0].off as i32 + 1);
    let h = none.market_trip_between(0, WEEKDAY as u32, 0, z1, 0, 1, -1);
    assert!(h[2] > 0. && h[5] == 0. && h[4] == 0. && h[14] == 2., "island to place 1: trips {} car {} code {}", h[2], h[5], h[14]);
    // T-5906: its commutes there have no way, and so have its errands to the mainland; the mainland's own trips drive
    assert!(h[22] > 0. && h[27] == h[22], "island commutes {} no way {}", h[22], h[27]);
    let e = none.market_trip_between(0, WEEKDAY as u32, 0, z1, 0, 0, z0);
    assert!(e[19] > 0. && e[28] == e[19], "island errands {} no way {}", e[19], e[28]);
    // (its third zone, 30 km off: the longer trips start at 25 km)
    let h = none.market_trip_between(0, WEEKDAY as u32, 0, z1, 0, 0, z0 + 2);
    assert!(h[2] > 0. && h[5] == 0., "island to its own mainland: trips {} car {}", h[2], h[5]);
    let h = none.market_trip_between(0, WEEKDAY as u32, 0, z0, 0, 0, z0 + 2);
    assert!(h[2] > 0. && h[5] > 0., "within the mainland: trips {} car {}", h[2], h[5]);
    let h = none.market_trip_between(0, WEEKDAY as u32, 0, z0, 0, 1, -1);
    assert!(h[5] > 0. && (h[5] - h[2]).abs() < 1e-9 * h[2], "mainland to place 1 drives: trips {} car {}", h[2], h[5]);
    assert_eq!((h[27], h[28]), (0., 0.), "the mainland's commutes and errands have a way");
}

/// T-3987: `zone_legs` count what has no way (no car between two landmasses, and no plane) apart from driving: the
/// island's commute and errands with no network, and with the ferry what rail takes of them is no longer no way.
#[test]
fn zone_legs_hold_the_island_trips_with_no_way() {
    let packs = zone_island_packs();
    let world = composition(&packs, Some(&rows_json(&packs)));
    let open = |net: bool| {
        let mut a = IntercityApi::new(&world).unwrap();
        if net {
            lines(&mut a, None);
        } else {
            a.set_network_ll(&[], &[], &[], &[], &[], &[], NetIn::default()).unwrap();
        }
        solve_all(&mut a);
        a
    };
    let (none, on) = (open(false), open(true));
    let g = none.m.groups.iter().find(|g| none.m.zones[none.m.cell_zone[g.lo]].place == 0).unwrap();
    let xy: Vec<f32> = (0..g.city.len()).flat_map(|i| [g.city.x[i], g.city.y[i]]).collect();
    let all_q = (1u32 << PERIODS) - 1;
    let sum = |v: &[f64], j: usize| v.chunks_exact(8).map(|c| c[j] + c[4 + j]).sum::<f64>();
    let base = none.zone_legs_day(0, &xy, WEEKDAY as u32, all_q, u32::MAX, false);
    let (legs, nw) = (sum(&base, 0), sum(&base, 3));
    assert!(nw > 0. && nw < legs, "no way {nw} of {legs} legs");
    // the island's own site: its commute and errands leave it with no way
    assert!(base.chunks_exact(8).any(|c| c[3] > 0.), "no square has no-way legs at its home end");
    let rail = on.zone_legs_day(0, &xy, WEEKDAY as u32, all_q, u32::MAX, true);
    let left = nw + sum(&rail, 3);
    assert!(sum(&rail, 1) > 0. && sum(&rail, 3) < 0. && left >= -1e-6 && left < nw, "no way {nw}, rail {} takes {}", sum(&rail, 1), sum(&rail, 3));
    assert!(rail.chunks_exact(8).all(|c| c[0] == 0. && c[4] == 0.));
}
