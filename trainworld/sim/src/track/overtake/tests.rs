use crate::track::tracks::Tracks;
use crate::track::lv::Lv;
use super::super::capacity::ResKind;
use super::super::net::EdgeData;
use super::super::params::{HIGH, MEDIUM, PLATFORM_MARGIN_S, SLOTS};
use super::super::service::Service;
use super::super::tests::{headway_line, line, node, station, world};
use super::super::upgrades::{self, PASSING};
use super::super::world::{Op, TrackWorld};
use super::*;

/// The Shinkansen-style line of notes/T-2228.md 2: 180 km of high-speed track, stations A to G every
/// 30 km with 400 m platforms; high-speed locals at every station, high-speed expresses at A, D and
/// G. High demand runs both every 10 minutes, medium locals every 30 and expresses every 10.
/// Both lines are set by headway, so they run these rates exactly.
pub(crate) fn shinkansen() -> (TrackWorld, Vec<u32>, u32, u32) {
    let mut w = world();
    let n: Vec<u32> = (0..7).map(|k| node(&mut w, k as f64 * 30_000.0, 0.0, 0)).collect();
    for k in 0..6 {
        let id = w.net.alloc_edge();
        w.apply(Op::Edge { id, data: Some(EdgeData { a: n[k], b: n[k + 1], tracks: Tracks::new(2), pis: vec![], built: true, off: false, thru: vec![], kind: crate::track::params::TrackKind::HighSpeed, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
    }
    for &x in &n {
        station(&mut w, x, 400);
    }
    crate::track::tests::terminals_at_dead_ends(&mut w);
    let fast =|w: &mut TrackWorld, l: u32| {
        let mut d = w.net.line_data(l).unwrap();
        d.fast = true;
        w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
    };
    let local = headway_line(&mut w, &n, [6.0, 2.0, 0.0]);
    fast(&mut w, local);
    let express = headway_line(&mut w, &[n[0], n[3], n[6]], [6.0, 6.0, 0.0]);
    fast(&mut w, express);
    (w, n, local, express)
}

pub(crate) fn set_passing(w: &mut TrackWorld, nodes: &[u32], on: bool) {
    let ops = nodes.iter().map(|&x| {
        let mut d = w.net.station_data(x).unwrap();
        d.upgrades = if on { d.upgrades | PASSING } else { d.upgrades & !PASSING };
        Op::Station { node: x, data: Some(d) }
    }).collect();
    w.apply(Op::Batch(ops)).unwrap();
}

/// The incremental capacity pass and the lines' figures against everything worked out afresh.
fn same_as_global(w: &TrackWorld, what: &str) {
    let mut g = Service::default();
    g.update_all(&w.net);
    assert_eq!(w.svc.cap.canonical(), g.cap.canonical(), "{what}: resources");
    for (l, (x, y)) in w.svc.lines.iter().zip(&g.lines).enumerate() {
        for r in 0..2 {
            assert_eq!((&x.runs[r].holds, &x.runs[r].stop_holds), (&y.runs[r].holds, &y.runs[r].stop_holds), "{what}: line {l} run {r}");
        }
        assert_eq!((x.round_trip, x.delay), (y.round_trip, y.delay), "{what}: line {l}");
    }
}

/// Minutes over its free time each run of `l` takes at `lev`.
fn over(w: &TrackWorld, l: u32, lev: usize) -> [f64; 2] {
    std::array::from_fn(|r| {
        let run = &w.svc.lines[l as usize].runs[r];
        (run.prof[lev].duration - run.free.duration) / 60.0
    })
}

/// T-2231's done-when (notes/T-2228.md 6): with passing tracks at B to F the express runs within a
/// minute of its free time at 10/10 and 30/10 and the local is 5-12 minutes slower one way; at 10/10
/// every local waits at the same stations, and its waits stand at those stops.
#[test]
fn passing_tracks_let_the_express_by() {
    let (mut w, n, local, express) = shinkansen();
    let free = |l: u32| w.svc.lines[l as usize].runs[0].free.duration / 60.0;
    eprintln!("free: local {:.1} min, express {:.1} min", free(local), free(express));
    // without them, timetabled just ahead of a local (T-2419): every 10 minutes each it still catches
    // the local ahead and loses most of its 10.7 minute gain; with locals every 30 most trips get
    // through first
    for (lev, most) in [(HIGH, 8.0), (MEDIUM, 2.0)] {
        eprintln!("level {lev} without: local +{:.1?} express +{:.1?}", over(&w, local, lev), over(&w, express, lev));
        assert!(over(&w, express, lev).iter().all(|&m| m > most), "level {lev}: without passing tracks the express trails the local");
    }
    set_passing(&mut w, &n[1..6], true);
    same_as_global(&w, "passing B to F");
    for lev in [HIGH, MEDIUM] {
        let (lo, ex) = (over(&w, local, lev), over(&w, express, lev));
        eprintln!("level {lev} with: local +{lo:.1?} express +{ex:.1?}");
        // the overtakes' part of it (kind 11); the rest is the queue on track two lines share, which
        // it pays with or without passing tracks (T-517)
        let cap = &w.svc.cap;
        let behind: Vec<f64> = (0..cap.res.len()).filter(|&r| cap.wire_kind(r) == 11 && cap.users_of(r).iter().any(|u| u.owner && u.line == express)).map(|r| cap.delay[r][lev]).collect();
        let queue: Vec<f64> = (0..cap.res.len()).filter(|&r| cap.wire_kind(r) != 11 && cap.users_of(r).iter().any(|u| u.owner && u.line == express && u.run == 0)).map(|r| cap.delay[r][lev]).collect();
        eprintln!("  express behind slower trains {behind:.0?} s, queues on run 0 {queue:.0?} s");
        assert!(behind.len() == 2 && behind.iter().all(|&d| d < 60.0), "level {lev}: the express loses under a minute to overtakes: {behind:?}");
        assert!(ex.iter().all(|&m| m < 1.0 + queue.iter().sum::<f64>() / 60.0), "level {lev}: the express within a minute of its free time and its queues: {ex:?}");
        assert!(lo.iter().all(|&m| (5.0..=12.0).contains(&m)), "level {lev}: the local 5-12 minutes slower: {lo:?}");
    }
    // the express's run 0 behind the local: its following loss reads the plan
    let cap = &w.svc.cap;
    let r = (0..cap.res.len()).find(|&r| cap.res[r].kind == ResKind::Follow && cap.users_of(r).iter().any(|u| u.owner && u.line == express && u.run == 0)).unwrap();
    let plan = &cap.plans_of(r)[0];
    assert_eq!(plan.slow.0, local);
    let (o, each) = plan.trains_at(600.0, 600.0);
    let waited = |t: &Vec<f64>| t.iter().map(|&x| x > 1.0).collect::<Vec<bool>>();
    eprintln!("10/10: offset {:.0} s, loss {:.0} s, waits {:?}", o.offset, o.loss, o.waits.iter().map(|x| x.round()).collect::<Vec<_>>());
    assert_eq!(each.len(), 6, "an hour of locals");
    assert!(each.iter().all(|t| waited(t) == waited(&each[0])), "every local waits at the same stations: {each:?}");
    assert!(waited(&each[0]).iter().any(|&x| x), "it waits somewhere");
    // the waits stand at the local's stops (kind 13), only at passing stations
    let stops = &w.svc.lines[local as usize].runs[0];
    for (j, &h) in stops.stop_holds[0].iter().enumerate() {
        let st = stops.nodes[stops.stop_idx[j] as usize];
        assert!(h == 0.0 || n[1..6].contains(&st), "a wait at {st}, not a passing station");
    }
    assert!(stops.stop_holds[0].iter().sum::<f64>() > 120.0);
    let waits: Vec<usize> = (0..cap.res.len()).filter(|&r| cap.wire_kind(r) == 13).collect();
    assert!(!waits.is_empty());
    for &r in &waits {
        assert_eq!(cap.rho[r], [0.0; SLOTS], "no utilisation, no dot");
        assert!(!cap.limits(r));
        assert_eq!(cap.wait_for(r), Some(express));
        assert!(n[1..6].contains(&cap.res[r].node));
    }
    // the express's phase is placed at the plan's offset behind the local
    assert!(cap.follow_targets(&w.net, 0, |_| true).iter().any(|x| (x.0 .0, x.1 .0) == (express, local)));
    // T-4281: the pairs of the lines asked for, as all of them sorted out after (offsets and plans to the bit)
    let bits = |v: Vec<((u32, u8), (u32, u8), f64, Option<(std::sync::Arc<super::Outcome>, [f64; 2])>)>| -> Vec<_> {
        v.iter().map(|x| (x.0, x.1, x.2.to_bits(), x.3.as_ref().map(|(o, at)| (o.offset.to_bits(), o.loss.to_bits(), at.map(f64::to_bits))))).collect()
    };
    for keep in [express, local, u32::MAX] {
        let all = cap.follow_targets(&w.net, 0, |_| true).into_iter().filter(|x| x.0 .0 == keep || x.1 .0 == keep).collect();
        assert_eq!(bits(cap.follow_targets(&w.net, 0, |l| l == keep)), bits(all));
    }
    // removing them puts it back as it was
    let with = over(&w, express, 0);
    set_passing(&mut w, &n[1..6], false);
    same_as_global(&w, "passing removed");
    assert!(over(&w, express, 0).iter().all(|&m| m > 8.0) && over(&w, express, 0) != with);
    assert!(!(0..w.svc.cap.res.len()).any(|r| w.svc.cap.wire_kind(r) == 13));
    w.undo().unwrap().unwrap();
    same_as_global(&w, "passing undone");
    assert_eq!(over(&w, express, 0), with);
}

/// T-2245: the same line run as the game runs it, both lines keeping a 10 minute headway with the
/// fewest whole trains (T-2232's panel check): the overtakes are timetabled at the 10 minutes, so
/// every local waits at the same stations as on the frequency line above, the local keeps its
/// headway, and nothing is lost behind faster trains that the plan does not charge.
#[test]
fn passing_tracks_on_headway_lines() {
    let (mut w, n, local, express) = shinkansen();
    for (id, k) in [(local, 11), (express, 8)] {
        w.apply(Op::AutoTrains { id, auto: Some([600, 600, 0]), trains: Some([k, k, 0]) }).unwrap();
    }
    set_passing(&mut w, &n[1..6], true);
    same_as_global(&w, "headway lines, passing B to F");
    let headway = |w: &TrackWorld, l: u32| 3600.0 / w.net.line_tph[l as usize][0] as f64;
    eprintln!("trains {:?} {:?}, headways {:.0} {:.0} s", w.net.line_trains[local as usize], w.net.line_trains[express as usize], headway(&w, local), headway(&w, express));
    assert!(headway(&w, local) <= 600.0 * 1.005 && headway(&w, express) <= 600.0 * 1.005, "both keep their headway");
    let cap = &w.svc.cap;
    let r = (0..cap.res.len()).find(|&r| cap.res[r].kind == ResKind::Follow && cap.users_of(r).iter().any(|u| u.owner && u.line == express && u.run == 0)).unwrap();
    let plan = &cap.plans_of(r)[0];
    let o = plan.outcome(&w.net, 0);
    let (at10, each) = plan.trains_at(600.0, 600.0);
    eprintln!("plan: offset {:.0} s, loss {:.0} s, waits {:.0?}, behind {:.0} s", o.offset, o.loss, o.waits, o.behind);
    assert!(o.waits.iter().zip(&at10.waits).all(|(a, b)| (a - b).abs() < 1e-6), "timetabled at the 10 minutes, not at the trains' rates: {:?}", o.waits);
    assert!(each.iter().all(|t| t.iter().zip(&each[0]).all(|(a, b)| (a - b).abs() < 1e-6)), "every local waits the same: {each:?}");
    assert!(o.behind < 1.0, "the local is not held behind an express it does not wait for: {} s", o.behind);
    let (lo, ex) = (over(&w, local, 0), over(&w, express, 0));
    eprintln!("local +{lo:.1?} express +{ex:.1?} min");
    assert!(lo.iter().all(|&m| (5.0..=12.0).contains(&m)), "the local 5-12 minutes slower: {lo:?}");
    assert!(ex.iter().all(|&m| m < 2.0), "the express within 2 minutes of free: {ex:?}");
    // a new headway re-times the plan as an edit, as a fresh solve would
    let k = w.net.line_trains[local as usize];
    w.apply(Op::AutoTrains { id: local, auto: Some([900, 900, 0]), trains: k }).unwrap();
    same_as_global(&w, "local every 15 minutes");
    assert_ne!(cap_waits(&w, local), o.waits.iter().sum::<f64>());
}

/// The local's waits at level 0 per train, summed over its run 0 (s).
fn cap_waits(w: &TrackWorld, l: u32) -> f64 {
    w.svc.lines[l as usize].runs[0].stop_holds[0].iter().sum()
}


/// T-2231: a station with passing tracks gives each direction two platform tracks: a stop is pooled
/// over them, and a train that does not stop holds none.
#[test]
fn passing_tracks_free_the_platform() {
    let (mut w, n, local, express) = shinkansen();
    set_passing(&mut w, &[n[1]], true);
    let cap = &w.svc.cap;
    let plats: Vec<usize> = (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Platform && cap.res[r].node == n[1]).collect();
    assert_eq!(plats.len(), 2, "one a direction");
    for r in plats {
        let us = cap.users_of(r);
        assert!(us.iter().all(|u| u.line == local), "the express passes on its own track: {us:?}");
        assert_eq!(us[0].occ, (30.0 + PLATFORM_MARGIN_S) / 2.0);
    }
    let _ = express;
}

/// T-2231: the bit is saved and loaded, and the loaded game runs the same.
#[test]
fn passing_tracks_save_and_load() {
    let (mut w, n, local, express) = shinkansen();
    set_passing(&mut w, &n[1..6], true);
    let back = TrackWorld::new(super::super::save::decode(&super::super::save::encode(&w.net)).unwrap());
    for &x in &n[1..6] {
        assert_eq!(back.net.station_data(x).unwrap().upgrades, PASSING);
    }
    for l in [local, express] {
        assert_eq!(back.svc.lines[l as usize].round_trip, w.svc.lines[l as usize].round_trip);
    }
}

/// T-2231: the price is the platform plus 400 m of the station's track at its level: US$22.5M for a
/// 200 m ground station, US$45M for a 400 m one on high-speed track, twice over water.
#[test]
fn passing_tracks_price() {
    use crate::track::params::TrackKind::{HighSpeed, Regular, Tram};
    assert!((upgrades::price(PASSING, Lv::of(0), false, 200, Regular) - 22.5).abs() < 1e-9);
    assert!((upgrades::price(PASSING, Lv::of(0), false, 400, HighSpeed) - 45.0).abs() < 1e-9);
    assert!((upgrades::price(PASSING, Lv::of(0), true, 200, Regular) - 45.0).abs() < 1e-9);
    // T-3574: a tram stop's terminal is 1 km of tram track (the same 0.5x as rail at ground, off street; 0.1x on a street), its passing tracks as rail's at that table
    assert!((upgrades::price(upgrades::TERMINAL, Lv::of(0), false, 200, Tram) - 37.5).abs() < 1e-9);
    assert!((upgrades::price(PASSING, Lv::of(0), false, 200, Tram) - 22.5).abs() < 1e-9);
    assert!((upgrades::price(upgrades::TERMINAL, Lv::of(0), false, 200, crate::track::params::TrackKind::StreetTram) - 7.5).abs() < 1e-9);
    assert!((upgrades::price(upgrades::TERMINAL, Lv::of(2), false, 200, Tram) - 82.5).abs() < 1e-9);
    let (w, n, _, _) = shinkansen();
    assert!((w.net.station_upgrades_price(n[2], PASSING, false) - 45.0).abs() < 1e-9);
    // the other upgrades keep their prices
    assert!((upgrades::price(upgrades::TERMINAL, Lv::of(0), false, 400, HighSpeed) - 37.5).abs() < 1e-9);
}

/// T-2231: the line button's stations: the local's stops strictly inside the shared stretch, from
/// either line's side, less those with passing tracks.
#[test]
fn passing_spots_are_the_slower_lines_stops_inside() {
    let (mut w, n, local, express) = shinkansen();
    assert_eq!(passing_spots(&w.net, &w.svc.lines, express), n[1..6].to_vec());
    assert_eq!(passing_spots(&w.net, &w.svc.lines, local), n[1..6].to_vec());
    set_passing(&mut w, &[n[2], n[4]], true);
    assert_eq!(passing_spots(&w.net, &w.svc.lines, express), vec![n[1], n[3], n[5]]);
    set_passing(&mut w, &[n[1], n[3], n[5]], true);
    assert!(passing_spots(&w.net, &w.svc.lines, express).is_empty());
    // a line on its own track has none
    let q = [node(&mut w, 0.0, 5000.0, 0), node(&mut w, 30_000.0, 5000.0, 0)];
    super::super::tests::edge(&mut w, q[0], q[1], &[], 0).unwrap();
    for &x in &q {
        station(&mut w, x, 200);
    }
    let alone = line(&mut w, &q, [6.0, 0.0, 0.0]);
    assert!(passing_spots(&w.net, &w.svc.lines, alone).is_empty());
}

/// T-3964: a joined station is named once, by its first stop node on the line, so its price (every stop node's) is
/// counted once; none with a one-track stop node is named, as passing tracks are refused there.
#[test]
fn passing_spots_name_a_joined_station_once() {
    let (mut w, n, _, express) = shinkansen();
    let join = |w: &mut TrackWorld, node: u32, to: u32, one: u8| {
        let d = w.net.station_data(node).unwrap();
        w.apply(Op::Station { node, data: Some(crate::track::net::StationData { id: w.net.station_of(to), one, ..d }) }).unwrap();
    };
    join(&mut w, n[2], n[1], 0);
    assert_eq!(passing_spots(&w.net, &w.svc.lines, express), vec![n[1], n[3], n[4], n[5]]);
    join(&mut w, n[4], n[3], 1);
    assert_eq!(passing_spots(&w.net, &w.svc.lines, express), vec![n[1], n[5]]);
}

/// T-3238: a local with two trains behind an express too frequent for it ever to get clear before
/// the next passing station. It once waited out its whole headway at each of five passing stations,
/// so its round trip grew with its headway, no rate fitted its fleet, and the settle halved its
/// rate every round toward zero while each plan's sweep grew with the headway (a Tokyo save that
/// never loaded). Now it waits for one express at most per station and keeps a rate its two
/// trains run, and the settle takes well under a second.
#[test]
fn a_rare_local_behind_a_frequent_express_settles() {
    let (mut w, n, local, express) = shinkansen();
    set_passing(&mut w, &n[1..6], true);
    let t = std::time::Instant::now();
    // off headways onto these counts, as a count set in the game does (`TrackApi::set_train_counts`)
    w.apply(Op::AutoTrains { id: express, auto: None, trains: Some([24, 24, 0]) }).unwrap();
    w.apply(Op::AutoTrains { id: local, auto: None, trains: Some([2, 2, 0]) }).unwrap();
    let took = t.elapsed().as_secs_f64();
    for lev in [HIGH, MEDIUM] {
        let (tph, trip) = (w.net.line_tph[local as usize][lev] as f64, w.svc.lines[local as usize].round_trip[lev]);
        let hf = 3600.0 / w.net.line_tph[express as usize][lev] as f64;
        let holds: f64 = w.svc.lines[local as usize].runs[0].stop_holds[lev].iter().sum();
        eprintln!("level {lev}: local {tph:.3}/h, round trip {:.0} min, holds {holds:.0} s; express every {hf:.0} s; {took:.2} s", trip / 60.0);
        assert!(tph > 0.5, "level {lev}: the local keeps running: {tph}/h");
        assert!((tph * trip / 3600.0 - 2.0).abs() < 0.05, "level {lev}: its two trains run the rate: {tph}/h over {trip} s");
        assert!(holds < 5.0 * (hf + 600.0), "level {lev}: no wait past an express headway and its lead: {holds} s");
    }
    assert!(took < 5.0, "the settle took {took:.1} s");
}
