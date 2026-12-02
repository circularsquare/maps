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

/// T-3972: passing tracks at `nodes` laid as real track, built (`TrackWorld::passing_ops`, as an old save's are), in one
/// edit; `on` false takes them off again (`passing_off`).
pub(crate) fn set_passing(w: &mut TrackWorld, nodes: &[u32], on: bool) {
    let ops = if on { passing_on(w, nodes) } else { nodes.iter().flat_map(|&x| passing_off(w, x)).collect() };
    w.apply(Op::Batch(ops)).unwrap();
}

/// The ops laying passing tracks at `nodes`, each station's on the track the ones before leave.
pub(crate) fn passing_on(w: &mut TrackWorld, nodes: &[u32]) -> Vec<Op> {
    let (mut ops, mut invs) = (vec![], vec![]);
    for &x in nodes {
        let (o, _) = w.passing_ops(x, true).unwrap();
        invs.push(w.apply_and_derive(Op::Batch(o.clone())).unwrap().0);
        ops.extend(o);
    }
    for inv in invs.into_iter().rev() {
        w.apply_and_derive(inv).unwrap();
    }
    ops
}

/// The ops taking station `x`'s passing tracks off (the outermost track each side of the pieces it stands on, laid by
/// `passing_on`) with their platforms, its other platforms and the picks naming them by slot moved back.
pub(crate) fn passing_off(w: &TrackWorld, x: u32) -> Vec<Op> {
    use crate::track::net::PlatformAt;
    let net = &w.net;
    let pieces: Vec<u32> = match net.anchor_of(x) {
        Some((e, _)) => vec![e],
        None => net.node_ports[x as usize].ends().iter().map(|&c| c >> 1).collect(),
    };
    let (mut ops, mut gone) = (vec![], vec![]);
    for e in pieces {
        let mut d = net.edge_data(e).unwrap();
        let mut recs = d.tracks.recs().to_vec();
        let (first, last) = (recs[0].key, recs[recs.len() - 1].key);
        gone.extend([(e, first), (e, last)]);
        recs.retain(|r| r.key != first && r.key != last);
        d.tracks = Tracks::from_recs(recs);
        ops.push(Op::Edge { id: e, data: Some(d) });
    }
    let mut sd = net.station_data(x).unwrap();
    sd.at.extra.clear();
    for p in sd.at.axis.iter_mut().flatten() {
        if let PlatformAt::Slot(s) = p {
            *s -= 1;
        }
    }
    let _ = gone;
    ops.push(Op::Station { node: x, data: Some(sd) });
    if net.anchor_of(x).is_none() {
        crate::track::world::plats_renamed(net, &mut ops, |m, side, s| (side, if m == x { s.saturating_sub(1) } else { s }));
    }
    ops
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
        // (a headway line's stand at its ends for its trains' own timetables, `timing::own_ends`, is worked out after the
        // trains are timed, which `update_all` does not do)
        let mut y = y.clone();
        y.end_wait = x.end_wait;
        let stand = y.close_stand(&w.net, l as u32);
        for lev in w.net.slots() {
            y.round_trip[lev] = y.round_trip_at(lev, y.runs[0].prof[lev].duration, y.runs[1].prof[lev].duration, stand);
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


/// T-3972: a station with passing tracks gives each direction a platform track of its own and one more beside it: a
/// stopping train holds its own platform track for its whole stop, and a train that does not stop holds none.
#[test]
fn passing_tracks_free_the_platform() {
    let (mut w, n, local, express) = shinkansen();
    set_passing(&mut w, &[n[1]], true);
    let cap = &w.svc.cap;
    let plats: Vec<usize> = (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Platform && cap.res[r].node == n[1]).collect();
    assert_eq!(plats.len(), 2, "one a direction");
    for r in plats {
        let us = cap.users_of(r);
        assert!(us.iter().all(|u| u.line == local), "the express passes on another track: {us:?}");
        assert_eq!(us[0].occ, 30.0 + PLATFORM_MARGIN_S);
    }
    let _ = express;
}

/// T-3972: passing tracks are saved as track, with no mark on the station, and the loaded game runs the same.
#[test]
fn passing_tracks_save_and_load() {
    let (mut w, n, local, express) = shinkansen();
    set_passing(&mut w, &n[1..6], true);
    let back = TrackWorld::new(super::super::save::decode(&super::super::save::encode(&w.net)).unwrap());
    for &x in &n[1..6] {
        assert_eq!(back.net.station_data(x).unwrap().upgrades, 0);
        assert_eq!(back.net.node_tracks(x), 4, "two tracks each way");
    }
    for l in [local, express] {
        assert_eq!(back.svc.lines[l as usize].round_trip, w.svc.lines[l as usize].round_trip);
    }
}

/// T-3972: the passing tracks button quotes what laying them adds to the blueprint, which Construct then charges, and
/// offers none at a line's end; the other upgrades keep their prices (T-3574: a tram stop's terminal is 1 km of tram
/// track, the same 0.5x as rail at ground off street, 0.1x on a street).
#[test]
fn passing_tracks_price() {
    use crate::track::params::TrackKind::{HighSpeed, Tram};
    let (w, n, _, _) = shinkansen();
    let mut a = crate::track::wasm::TrackApi::of_world(w);
    assert_eq!(a.station_passing_state(n[2]), 0, "none before");
    let quote = a.station_upgrade_cost(n[2], PASSING);
    assert!(quote > 0.0 && quote.is_finite(), "{quote}");
    assert!(a.station_upgrade_cost(n[0], PASSING).is_nan(), "none at a line's end");
    let bp0 = a.costs()[0] - a.costs()[1];
    assert_eq!(a.set_station_upgrade(&[n[2]], PASSING, true), 0, "{}", a.issue_text());
    let bp1 = a.costs()[0] - a.costs()[1];
    assert!((bp1 - bp0 - quote).abs() < 1e-6, "hover quote {quote} matches blueprint delta {}", bp1 - bp0);
    assert_eq!(a.station_passing_state(n[2]), 1, "planned in the blueprint");
    // (the click pays for the trains the lines need; Construct pays for the track, and any trains)
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert!(cash - a.cash() >= quote - 1e-6, "Construct charges the quote: {} against {quote}", cash - a.cash());
    assert_eq!(a.station_passing_state(n[2]), 2, "built after Construct");
    assert!((upgrades::price(upgrades::TERMINAL, Lv::of(0), false, Tram) - 37.5).abs() < 1e-9);
    assert!((upgrades::price(upgrades::TERMINAL, Lv::of(0), false, crate::track::params::TrackKind::StreetTram) - 7.5).abs() < 1e-9);
    assert!((upgrades::price(upgrades::TERMINAL, Lv::of(2), false, Tram) - 82.5).abs() < 1e-9);
    assert!((upgrades::price(upgrades::TERMINAL, Lv::of(0), false, HighSpeed) - 37.5).abs() < 1e-9);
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

/// T-3972: `Plan::best` averages only over the phases the day's drift actually covers:
/// - when headways nearly repeat (e.g. 600.5 s vs 600 s, drifting ~12% of a beat over 24 h), waits stay near the
///   best phase rather than being inflated to the 24-phase full-beat average;
/// - when headways drift across a whole beat (e.g. 792.1 s vs 846.5 s), the average matches the full-beat mean.
#[test]
fn plan_best_averages_only_the_days_drift() {
    let (mut w, n, _, _) = shinkansen();
    set_passing(&mut w, &n[1..6], true);
    let cap = &w.svc.cap;
    let plan = (0..cap.res.len()).find_map(|r| cap.plans_of(r).first().cloned()).expect("overtake plan");
    // Case 1: nearly repeating (600.5 s vs 600.0 s) — day covers ~3 of 24 phases
    let near = plan.best(3600.0 / 600.0, 3600.0 / 600.5, HEADWAY_MAX_S);
    let exact = plan.best(3600.0 / 600.0, 3600.0 / 600.0, HEADWAY_MAX_S);
    let mean_all_near = {
        let mut tr = Trains::default();
        let (c, ex) = cycle(600.5, 600.0);
        assert!(!ex);
        let mut sum = 0.0;
        let mut wide = 0.0;
        for k in 0..PHASES {
            let (o, _) = plan.sweep_held(&mut tr, 600.5, 600.0, 600.0 * k as f64 / PHASES as f64, c, &mut wide);
            sum += o.waits.iter().sum::<f64>() + o.behind;
        }
        sum / PHASES as f64
    };
    let near_held = near.waits.iter().sum::<f64>() + near.behind;
    let exact_held = exact.waits.iter().sum::<f64>() + exact.behind;
    assert!(near_held < mean_all_near - 20.0, "near-repeat {near_held:.1} s should be well below 24-phase mean {mean_all_near:.1} s (exact {exact_held:.1} s)");
    // Case 2: full-beat drift (792.1 s vs 846.5 s) — day covers ~7 beats
    let drift = plan.best(3600.0 / 846.5, 3600.0 / 792.1, HEADWAY_MAX_S);
    let mean_all_drift = {
        let mut tr = Trains::default();
        let (c, ex) = cycle(792.1, 846.5);
        assert!(!ex);
        let mut sum = 0.0;
        let mut wide = 0.0;
        for k in 0..PHASES {
            let (o, _) = plan.sweep_held(&mut tr, 792.1, 846.5, 846.5 * k as f64 / PHASES as f64, c, &mut wide);
            sum += o.waits.iter().sum::<f64>() + o.behind;
        }
        sum / PHASES as f64
    };
    let drift_held = drift.waits.iter().sum::<f64>() + drift.behind;
    assert!((drift_held - mean_all_drift).abs() < 25.0, "full-beat drift {drift_held:.1} s should match 24-phase mean {mean_all_drift:.1} s");
}

/// T-3972: a single-track station standing on its passing loop at a joint of two pieces is refused passing tracks.
#[test]
fn passing_tracks_refused_on_joint_loop_station() {
    let mut w = world();
    let n = [node(&mut w, 0.0, 0.0, 0), node(&mut w, 4000.0, 0.0, 0), node(&mut w, 8000.0, 0.0, 0)];
    for k in 0..2 {
        let id = w.net.alloc_edge();
        w.apply(Op::Edge { id, data: Some(EdgeData { a: n[k], b: n[k + 1], tracks: Tracks::new(1), pis: vec![], built: true, off: false, thru: vec![], kind: crate::track::params::TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
    }
    for &x in &n {
        station(&mut w, x, 200);
    }
    w.lay_old_loops();
    let mut a = crate::track::wasm::TrackApi::of_world(w);
    assert!(crate::track::loops::on_loop(&a.w.net, n[1], false), "joint station is on its loop");
    assert!(a.station_upgrade_cost(n[1], PASSING).is_nan(), "joint loop station refused passing tracks");
    assert_ne!(a.add_passing_tracks(&[n[1]]), 0, "click refused on joint loop station");
}

/// T-3972: 5-station double line, local and express both every 10 min where express never catches local;
/// adding passing tracks at the middle station should not lengthen the local's round trip.
#[test]
fn passing_tracks_where_express_never_catches_local_change_nothing() {
    for (step_m, terms, fast, hws) in [
        (4500.0, true, false, [6.0, 6.0, 6.0]),
        (9500.0, false, false, [6.0, 6.0, 6.0]),
        (10500.0, true, false, [6.0, 6.0, 6.0]),
        (10500.0, true, false, [6.0, 4.0, 3.0]),
        (9500.0, false, false, [6.0, 4.0, 3.0]),
    ] {
        let mut w = world();
        let kind = if fast { crate::track::params::TrackKind::HighSpeed } else { crate::track::params::TrackKind::Regular };
        let n: Vec<u32> = (0..5).map(|k| node(&mut w, k as f64 * step_m, 0.0, 0)).collect();
        for k in 0..4 {
            let id = w.net.alloc_edge();
            w.apply(Op::Edge { id, data: Some(EdgeData { a: n[k], b: n[k + 1], tracks: Tracks::new(2), pis: vec![], built: true, off: false, thru: vec![], kind, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
        }
        for &x in &n {
            station(&mut w, x, 200);
        }
        if terms {
            crate::track::tests::terminals_at_dead_ends(&mut w);
        }
        let local = headway_line(&mut w, &n, hws);
        let express = headway_line(&mut w, &[n[0], n[4]], hws);
        if fast {
            for l in [local, express] {
                let mut d = w.net.line_data(l).unwrap();
                d.fast = true;
                w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
            }
        }
        let rt0 = w.svc.lines[local as usize].round_trip[HIGH];
        let ew0 = w.svc.lines[local as usize].end_wait[HIGH];
        let ert0 = w.svc.lines[express as usize].round_trip[HIGH];
        set_passing(&mut w, &[n[2]], true);
        let rt1 = w.svc.lines[local as usize].round_trip[HIGH];
        let ew1 = w.svc.lines[local as usize].end_wait[HIGH];
        let vars: Vec<Vec<f64>> = (0..2).map(|r| w.svc.lines[local as usize].runs[r].vars[HIGH].iter().map(|v| v.prof.duration).collect()).collect();
        let durs = [w.svc.lines[local as usize].runs[0].prof[HIGH].duration, w.svc.lines[local as usize].runs[1].prof[HIGH].duration];
        let ph = (w.net.line_phase_of(local)[HIGH], w.net.line_phase_of(express)[HIGH]);
        let sp = (w.net.line_split_of(local)[HIGH], w.net.line_split_of(express)[HIGH]);
        let lat_l = w.svc.lattice(&w.net, local as usize).unwrap();
        let lat_e = w.svc.lattice(&w.net, express as usize).unwrap();
        let x0 = (lat_e.phase[HIGH] - lat_e.lead - (lat_l.phase[HIGH] - lat_l.lead)).rem_euclid(600.0);
        let x1 = (lat_e.phase[HIGH] + lat_e.off[HIGH] - lat_e.lead - (lat_l.phase[HIGH] + lat_l.off[HIGH] - lat_l.lead)).rem_euclid(600.0);
        let cap_waits: Vec<f64> = (0..w.svc.cap.res.len()).filter(|&r| w.svc.cap.wait_for(r).is_some()).map(|r| w.svc.cap.delay[r][HIGH]).collect();
        let plans_slow: Vec<Vec<f64>> = (0..w.svc.cap.res.len()).flat_map(|r| w.svc.cap.plans_of(r)).map(|p| p.outcome(&w.net, HIGH).slow.clone()).collect();
        assert!((rt1 - rt0).abs() < 30.0, "step={step_m} terms={terms} fast={fast} hws={hws:?}: local rt {rt0:.1} -> {rt1:.1} (exp {ert0:.1}), ew {ew0:?} -> {ew1:?}, durs={durs:.1?}, vars={vars:.1?}, x=({x0:.1},{x1:.1}), ph={ph:?}, sp={sp:?}, cap_waits={cap_waits:?}, slow0={:?}", plans_slow.first().map(|v| v.iter().map(|x| x.round() as i32).collect::<Vec<_>>()));
    }
}

/// T-3972: on constructed track, adding passing tracks puts them in the blueprint and immediately stops re-offering
/// them in the line panel, `passing_cost`, and `add_passing_tracks`; after Construct, the local stops on the outer
/// platform track while the express stays on the inner through track.
#[test]
fn passing_tracks_not_reoffered_and_local_moves_to_outer() {
    let (w, n, local, express) = shinkansen();
    let mut a = crate::track::wasm::TrackApi::of_world(w);
    let mid = n[2];
    assert!(a.passing_spots(express).contains(&mid), "offered before");
    assert!(a.passing_cost(&[mid]).is_finite());
    assert_eq!(a.add_passing_tracks(&[mid]), 0, "{}", a.issue_text());
    assert_eq!(a.station_passing_state(mid), 1, "planned in blueprint");
    assert!(!a.passing_spots(express).contains(&mid), "not re-offered in line panel while planned");
    assert!(a.passing_cost(&[mid]).is_nan(), "passing_cost NaN while planned");
    assert_ne!(a.add_passing_tracks(&[mid]), 0, "second click refused while planned");
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert_eq!(a.station_passing_state(mid), 2, "built after Construct");
    assert!(!a.passing_spots(express).contains(&mid), "not re-offered after Construct");
    assert!(a.passing_cost(&[mid]).is_nan(), "passing_cost NaN after Construct");
    // local and express arrive at mid on different tracks (local on outer, express on inner)
    let track_at = |l: u32| a.w.net.line_path(l).iter().find(|&&p| a.w.net.path_nodes(p).1 == mid).and_then(|&p| a.w.net.track_of(p));
    let (tl, te) = (track_at(local), track_at(express));
    assert!(tl.is_some() && te.is_some() && tl != te, "local and express use different tracks at mid: local={tl:?} express={te:?}");
}

/// T-3972 (Finding 2): Construct does not move a lone stopping line (no through line) onto the outer track when
/// building planned tracks, and does not override an explicit platform pick on already-built passing tracks when
/// another station is constructed later.
#[test]
fn construct_preserves_lone_stopping_line_and_existing_picks() {
    let (w, n, local, express) = shinkansen();
    let mut a = crate::track::wasm::TrackApi::of_world(w);
    let mid = n[2];
    // Build passing tracks at mid (express passes through, so local moves to outer)
    assert_eq!(a.add_passing_tracks(&[mid]), 0, "{}", a.issue_text());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    // Player explicitly moves local back to the inner platform at mid (T-4772)
    let outer_place = a.w.net.line_places(local).iter().find(|x| x.0 == mid && x.1 == 0).unwrap().2;
    let inner_place = a.w.net.side_places(mid, 0).into_iter().find(|&p| p != outer_place).unwrap();
    assert_eq!(a.platform_stop(local, mid, 0, inner_place as u32), 0, "{}", a.issue_text());
    // Without a through line (remove express), Construct at n[4] leaves the lone stopping line on its inner platform
    assert_eq!(a.remove_line(express), 0, "{}", a.issue_text());
    let other = n[4];
    assert_eq!(a.add_passing_tracks(&[other]), 0, "{}", a.issue_text());
    let inner_other = a.w.net.line_places(local).iter().find(|x| x.0 == other && x.1 == 0).unwrap().2;
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let place_other = a.w.net.line_places(local).iter().find(|x| x.0 == other && x.1 == 0).unwrap().2;
    assert_eq!(place_other, inner_other, "lone stopping line without through line stays on its inner platform");
    let place_mid = a.w.net.line_places(local).iter().find(|x| x.0 == mid && x.1 == 0).unwrap().2;
    assert_eq!(place_mid, inner_place, "existing explicit platform pick at mid kept across later Construct");
}

/// T-3972 (Finding 4): a joint station between two equal-count pieces whose layouts place passing tracks differently
/// (e.g. A A B vs A A A) is refused by `passing_quote` and `lay_old_passing`.
#[test]
fn joint_station_with_uneven_layouts_refused_passing_tracks() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::net::{PlatformAt, PlatformsAt, StationData};
    use crate::track::tracks::{Join, TrackRec};
    let mut w = world();
    let n: Vec<u32> = (0..3).map(|k| node(&mut w, k as f64 * 2000.0, 0.0, 0)).collect();
    let rec = |key: u8, way: u8| TrackRec { key, way, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: false, off: None };
    let e0 = w.net.alloc_edge();
    w.apply(Op::Edge { id: e0, data: Some(EdgeData { a: n[0], b: n[1], tracks: Tracks::from_recs(vec![rec(0, WAY_AB), rec(1, WAY_AB), rec(2, WAY_BA)]), pis: vec![], built: true, off: false, thru: vec![], kind: Default::default(), sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
    let e1 = w.net.alloc_edge();
    w.apply(Op::Edge { id: e1, data: Some(EdgeData { a: n[1], b: n[2], tracks: Tracks::from_recs(vec![rec(0, WAY_AB), rec(1, WAY_AB), rec(2, WAY_AB)]), pis: vec![], built: true, off: false, thru: vec![], kind: Default::default(), sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
    let at = PlatformsAt { axis: [Some(PlatformAt::Slot(0)), Some(PlatformAt::Slot(2))], extra: vec![PlatformAt::Slot(1)] };
    w.apply(Op::Station { node: n[1], data: Some(StationData { platform: 200, name: "J".into(), named: true, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None }) }).unwrap();
    assert!(w.net.passing_quote(n[1]).is_nan(), "quote refused on uneven joint layouts");
    let mut sd = w.net.station_data(n[1]).unwrap();
    sd.upgrades |= PASSING;
    w.apply(Op::Station { node: n[1], data: Some(sd) }).unwrap();
    assert_eq!(w.lay_old_passing(), 0, "lay_old_passing refuses uneven joint layouts");
    assert_eq!(w.net.station_upgrades(n[1]) & PASSING, 0, "PASSING bit cleared");
}

/// T-4796: a built 4-track A A B B anchor station (either way on the left) takes passing tracks, becoming 6 tracks
/// with a platform on each new track; while planned its state is 1 (not 2 despite the 4-to-6 Auto cuts), and after
/// Construct the stopping local moves onto the new outer passing platform while the through express stays inside.
#[test]
fn t4796_four_track_aabb_anchor_becomes_six_tracks() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::net::{NodeData, PlatformAt, PlatformsAt, StationData};
    use crate::track::tracks::{Join, TrackRec};
    for ways in [[WAY_AB, WAY_AB, WAY_BA, WAY_BA], [WAY_BA, WAY_BA, WAY_AB, WAY_AB]] {
        let mut w = world();
        let n0 = node(&mut w, 0.0, 0.0, 0);
        let n1 = node(&mut w, 6000.0, 0.0, 0);
        let rec = |key: u8, way: u8, partner: Option<u8>| TrackRec { key, way, partner, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: true, off: None };
        let e = w.net.alloc_edge();
        let tracks = Tracks::from_recs(vec![rec(0, ways[0], Some(3)), rec(1, ways[1], Some(2)), rec(2, ways[2], Some(1)), rec(3, ways[3], Some(0))]);
        w.apply(Op::Edge { id: e, data: Some(EdgeData { a: n0, b: n1, tracks, pis: vec![], built: true, off: false, thru: vec![], kind: Default::default(), sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
        let end_at = PlatformsAt { axis: [Some(PlatformAt::Slot(0)), Some(PlatformAt::Slot(3))], extra: vec![PlatformAt::Slot(1), PlatformAt::Slot(2)] };
        for (i, &n) in [n0, n1].iter().enumerate() {
            w.apply(Op::Station { node: n, data: Some(StationData { platform: 200, name: format!("E{i}"), named: true, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: end_at.clone(), id: None }) }).unwrap();
        }
        let mid = w.net.alloc_node();
        let at = PlatformsAt {
            axis: [Some(PlatformAt::On { piece: e, key: 0, mid: 3000.0, face: 0 }), Some(PlatformAt::On { piece: e, key: 3, mid: 3000.0, face: 0 })],
            extra: vec![PlatformAt::On { piece: e, key: 1, mid: 3000.0, face: 0 }, PlatformAt::On { piece: e, key: 2, mid: 3000.0, face: 0 }],
        };
        w.apply(Op::Node { id: mid, data: Some(NodeData { x: 3000.0, y: 0.0, level: Lv::of(0), flying: false }) }).unwrap();
        w.apply(Op::Station { node: mid, data: Some(StationData { platform: 200, name: "M".into(), named: true, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None }) }).unwrap();
        let local = line(&mut w, &[n0, mid, n1], [6.0, 4.0, 0.0]);
        let express = line(&mut w, &[n0, n1], [6.0, 4.0, 0.0]);
        let mut a = crate::track::wasm::TrackApi::of_world(w);
        assert_eq!(a.station_passing_state(mid), 0, "no passing tracks before ({ways:?})");
        assert!(a.passing_cost(&[mid]) > 0.0, "passing tracks offered on 4-track AABB ({ways:?})");
        assert_eq!(a.add_passing_tracks(&[mid]), 0, "{}", a.issue_text());
        let me = a.w.net.anchor_of(mid).unwrap().0;
        assert_eq!(a.w.net.edge_recs[me as usize].n(), 6, "6 tracks after adding passing tracks ({ways:?})");
        assert_eq!(a.w.net.node_platforms(mid).count(), 6, "a platform on each of the 6 tracks ({ways:?})");
        assert_eq!(a.station_passing_state(mid), 1, "planned in blueprint before Construct ({ways:?})");
        assert!(a.passing_cost(&[mid]).is_nan(), "not re-offered while planned ({ways:?})");
        assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
        assert_eq!(a.station_passing_state(mid), 2, "built after Construct ({ways:?})");
        let slot_at = |l: u32| {
            let p = a.w.net.line_path(l).iter().copied().find(|&p| a.w.net.path_nodes(p).1 == mid).unwrap();
            let t = a.w.net.track_of(p).unwrap();
            a.w.net.edge_recs[me as usize].slot_of(a.w.net.track(t).key).unwrap()
        };
        let (sl, se) = (slot_at(local), slot_at(express));
        assert!(sl == 0 || sl == 5, "local moved onto new outermost passing track (slot {sl}, ways {ways:?})");
        assert_ne!(sl, se, "local and express use different tracks at mid ({sl} vs {se}, ways {ways:?})");
    }
}

/// T-4796: a built 4-track A A B B joint node station becomes 6 tracks with 6 platforms, state 0 -> 1 -> 2.
#[test]
fn t4796_four_track_aabb_joint_station_becomes_six_tracks() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::net::{PlatformAt, PlatformsAt, StationData};
    use crate::track::tracks::{Join, TrackRec};
    let mut w = world();
    let n: Vec<u32> = (0..3).map(|k| node(&mut w, k as f64 * 3000.0, 0.0, 0)).collect();
    let rec = |key: u8, way: u8, partner: Option<u8>| TrackRec { key, way, partner, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: true, off: None };
    for (u, v) in [(n[0], n[1]), (n[1], n[2])] {
        let e = w.net.alloc_edge();
        let tracks = Tracks::from_recs(vec![rec(0, WAY_AB, Some(3)), rec(1, WAY_AB, Some(2)), rec(2, WAY_BA, Some(1)), rec(3, WAY_BA, Some(0))]);
        w.apply(Op::Edge { id: e, data: Some(EdgeData { a: u, b: v, tracks, pis: vec![], built: true, off: false, thru: vec![], kind: Default::default(), sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
    }
    let at = PlatformsAt { axis: [Some(PlatformAt::Slot(0)), Some(PlatformAt::Slot(3))], extra: vec![PlatformAt::Slot(1), PlatformAt::Slot(2)] };
    w.apply(Op::Station { node: n[1], data: Some(StationData { platform: 200, name: "J".into(), named: true, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None }) }).unwrap();
    let mut a = crate::track::wasm::TrackApi::of_world(w);
    assert_eq!(a.station_passing_state(n[1]), 0);
    assert!(a.passing_cost(&[n[1]]) > 0.0);
    assert_eq!(a.add_passing_tracks(&[n[1]]), 0, "{}", a.issue_text());
    assert_eq!(a.w.net.node_tracks(n[1]), 6, "6 tracks at joint station");
    assert_eq!(a.w.net.node_platforms(n[1]).count(), 6, "6 platforms at joint station");
    assert_eq!(a.station_passing_state(n[1]), 1, "planned before Construct");
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert_eq!(a.station_passing_state(n[1]), 2, "built after Construct");
}

/// T-4858 (Row 22: "no passing in rush hour"): at tight rush-hour headways (3 min regular rail, 4 min HSR),
/// `hs - spacing` used to drop below `PASS_CLEAR_S`, refusing every passing wait. Now locals clear the passing
/// platform before the next local arrives (`hs - clear`) and expresses pass cleanly in rush hour.
#[test]
fn t4858_rush_hour_overtakes_pass_at_tight_headways() {
    use crate::track::params::TrackKind;
    for (kind, step_m, fast, tph) in [(TrackKind::Regular, 10_000.0, false, 20.0f32), (TrackKind::HighSpeed, 20_000.0, true, 15.0f32)] {
        let mut w = world();
        let n: Vec<u32> = (0..5).map(|k| node(&mut w, k as f64 * step_m, 0.0, 0)).collect();
        for k in 0..4 {
            let id = w.net.alloc_edge();
            w.apply(Op::Edge { id, data: Some(EdgeData { a: n[k], b: n[k + 1], tracks: Tracks::new(2), pis: vec![], built: true, off: false, thru: vec![], kind, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
        }
        for &x in &n {
            station(&mut w, x, 200);
        }
        crate::track::tests::terminals_at_dead_ends(&mut w);
        let local = headway_line(&mut w, &n, [tph, 6.0, 0.0]);
        let express = headway_line(&mut w, &[n[0], n[4]], [tph, 6.0, 0.0]);
        if fast {
            for l in [local, express] {
                let mut d = w.net.line_data(l).unwrap();
                d.fast = true;
                w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
            }
        }
        let ex_before = over(&w, express, HIGH)[0];
        set_passing(&mut w, &n[1..4], true);
        let cap = &w.svc.cap;
        let behind: Vec<f64> = (0..cap.res.len()).filter(|&r| cap.wire_kind(r) == 11 && cap.users_of(r).iter().any(|u| u.owner && u.line == express)).map(|r| cap.delay[r][HIGH]).collect();
        let waits: f64 = w.svc.lines[local as usize].runs[0].stop_holds[HIGH].iter().sum();
        assert!(waits > 30.0, "{kind:?} {tph} tph: local should wait at passing stations in rush hour, got {waits:.1} s");
        assert!(behind.iter().all(|&d| d < 60.0), "{kind:?} {tph} tph: express overtake loss should be small (was +{ex_before:.1} min without): {behind:?}");
    }
}

/// T-4858 (Row 22: "up trains not passed while down trains are" / "a passing track gone unused"):
/// when passing tracks are built first and an express is drawn in either direction (including `b -> a` over the
/// station piece), straightest-first move ordering keeps the through express on the inner track in both directions
/// while the stopping local uses the outer passing platform.
#[test]
fn t4858_reverse_drawn_express_uses_inner_through_track() {
    let mut w = world();
    let n: Vec<u32> = (0..3).map(|k| node(&mut w, k as f64 * 4000.0, 0.0, 0)).collect();
    for k in 0..2 {
        super::super::tests::edge(&mut w, n[k], n[k + 1], &[], 0).unwrap();
    }
    for &x in &n {
        station(&mut w, x, 200);
    }
    crate::track::tests::terminals_at_dead_ends(&mut w);
    set_passing(&mut w, &[n[1]], true);
    let local = line(&mut w, &n, [6.0, 6.0, 0.0]);
    // Express drawn in reverse (`n[2] -> n[0]`, running b -> a over n[1])
    let express = line(&mut w, &[n[2], n[0]], [6.0, 6.0, 0.0]);
    let track_at = |l: u32, r: usize| {
        let segs = &w.svc.lines[l as usize].runs[r].segs;
        let nodes = &w.svc.lines[l as usize].runs[r].nodes;
        let k = nodes.iter().position(|&x| x == n[1]).unwrap();
        w.net.d_track(segs[k - 1].edge())
    };
    // local run 0 is A->C (same way as express run 1); local run 1 is C->A (same way as express run 0)
    assert_ne!(track_at(local, 0), track_at(express, 1), "AB: local and reverse-drawn express must use different tracks at passing station");
    assert_ne!(track_at(local, 1), track_at(express, 0), "BA: local and reverse-drawn express must use different tracks at passing station");
}

/// T-4858 (T-2248 on real tracks / Row 22: "a passing track gone unused"):
/// when both local and express stop at a passing station (like D on Shinkansen), adding passing tracks moves the
/// slower local onto the outer passing platform while keeping the express on the straight inner track.
#[test]
fn t4858_shared_stop_at_passing_station_separates_local_to_outer() {
    let (mut w, n, local, express) = shinkansen();
    set_passing(&mut w, &n[1..6], true);
    let d = n[3];
    for r in 0..2 {
        let track_of = |l: u32| {
            let run = &w.svc.lines[l as usize].runs[r];
            let k = run.nodes.iter().position(|&x| x == d).unwrap();
            w.net.d_track(run.segs[k - 1].edge())
        };
        assert_ne!(track_of(local), track_of(express), "run {r}: at shared passing stop D, local and express use separate tracks");
    }
}

/// T-4858 (Row 22: hand-drawn separate passing siding): a separate passing siding drawn off a double-track
/// mainline before a station and rejoining after it is recognized as a passing detour, building an overtake
/// plan so the local waits on the siding for the express.
#[test]
fn t4858_hand_drawn_separate_siding_overtakes_as_drawn() {
    use crate::track::wasm::TrackApi;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    // 60 km double-track mainline A (0,0) -> G (60 km, 0) so local (6 intermediate stops) is >8 min slower than express
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 60_000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issue_text());
    let edge_at = |api: &TrackApi, x: f64, y: f64| {
        (0..api.w.net.edge_count() as u32)
            .filter(|&e| api.w.net.edge_ok(e))
            .min_by(|&p, &q| api.w.net.project(p, x, y).1.total_cmp(&api.w.net.project(q, x, y).1))
            .unwrap()
    };
    let node_near = |net: &Network, x: f64, y: f64| {
        (0..net.node_count() as u32)
            .filter(|&k| net.node_ok(k))
            .min_by(|&p, &q| (net.node_x[p as usize] - x).hypot(net.node_y[p as usize] - y).total_cmp(&(net.node_x[q as usize] - x).hypot(net.node_y[q as usize] - y)))
            .unwrap()
    };
    // Separate hand-drawn double-track passing siding branching off at 28 km, running south at y=-400 m, rejoining at 32 km
    let main_e = edge_at(&a, 30_000.0, 0.0);
    assert_eq!(
        a.add_route(
            &[2.0, main_e as f64, 28_000.0, 0.0, 0.0, 2.0, main_e as f64, 32_000.0, 0.0, 0.0],
            &[29_200.0, -400.0, 0.0, 0.0, 30_800.0, -400.0, 0.0, 0.0],
            2,
            false
        ),
        0,
        "{}",
        a.issue_text()
    );
    let na = node_near(&a.w.net, 0.0, 0.0);
    let ng = node_near(&a.w.net, 60_000.0, 0.0);
    assert_eq!(a.add_station(1, na, 0.0, 0.0, 200, "A".into()), 0, "{}", a.issue_text());
    assert_eq!(a.add_station(1, ng, 60_000.0, 0.0, 200, "G".into()), 0, "{}", a.issue_text());
    let mut local_stops = vec![na];
    for (i, x) in [10_000.0, 20_000.0, 40_000.0, 50_000.0].into_iter().enumerate() {
        let e = edge_at(&a, x, 0.0);
        assert_eq!(a.add_station(2, e, x, 0.0, 200, format!("S{i}")), 0, "{}", a.issue_text());
        local_stops.push(node_near(&a.w.net, x, 0.0));
    }
    let side_e = edge_at(&a, 30_000.0, -400.0);
    assert_eq!(a.add_station(2, side_e, 30_000.0, -400.0, 200, "Siding".into()), 0, "{}", a.issue_text());
    let b_side = node_near(&a.w.net, 30_000.0, -400.0);
    local_stops.insert(3, b_side);
    local_stops.push(ng);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let mut w = a.w;
    crate::track::tests::terminals_at_dead_ends(&mut w);
    let _local = headway_line(&mut w, &local_stops, [6.0, 6.0, 0.0]);
    let express = headway_line(&mut w, &[na, ng], [10.0, 6.0, 0.0]);
    let cap = &w.svc.cap;
    let has_wait = (0..cap.res.len()).any(|r| cap.wire_kind(r) == 13 && cap.res[r].node == b_side);
    assert!(has_wait, "separate-piece passing siding at b_side must produce a passing wait resource");
    let waits: f64 = w.svc.lines[_local as usize].runs[0].stop_holds[HIGH].iter().sum();
    assert!(waits > 30.0, "local should wait on separate passing siding for express, got {waits:.1} s");
    assert!(!passing_spots(&w.net, &w.svc.lines, express).contains(&b_side), "siding station already passes, not offered in passing_spots");
}

/// T-4858 (Row 24: track purpose): overtakes respect `TrackRec::only` — restricting the inner track to express and
/// outer to local keeps passing working, while restricting the bypass track away from the express prevents passing.
#[test]
fn t4858_track_purpose_respected_by_overtakes() {
    let (mut w, n, local, express) = shinkansen();
    set_passing(&mut w, &[n[2]], true);
    let mut a = crate::track::wasm::TrackApi::of_world(w);
    let pieces: Vec<u32> = a.w.net.node_ports[n[2] as usize].ends().iter().map(|&c| c >> 1).collect();
    // Case 1: outer tracks = Only for Local, inner tracks = Only for Express (Row 24)
    let (mut es, mut slots_l, mut slots_e) = (vec![], vec![], vec![]);
    for &e in &pieces {
        let recs = a.w.net.edge_recs[e as usize].recs();
        assert_eq!(recs.len(), 4);
        es.extend([e, e]);
        slots_l.extend([0u8, 3u8]);
        slots_e.extend([1u8, 2u8]);
    }
    assert_eq!(a.set_tracks_purpose(&es, &slots_l, &[local], false), 0, "{}", a.issue_text());
    assert_eq!(a.set_tracks_purpose(&es, &slots_e, &[express], false), 0, "{}", a.issue_text());
    assert!((0..a.w.svc.cap.res.len()).any(|r| a.w.svc.cap.wire_kind(r) == 13 && a.w.svc.cap.res[r].node == n[2]), "dedicated express/local tracks at passing station still overtake");
    // Case 2: unlock inner tracks first, then restrict outer tracks to a third dummy line (not express) -> no bypass for express
    let other = line(&mut a.w, &[n[0], n[1]], [2.0, 0.0, 0.0]);
    assert_eq!(a.set_tracks_purpose(&es, &slots_e, &[], true), 0, "{}", a.issue_text());
    assert_eq!(a.set_tracks_purpose(&es, &slots_l, &[other], false), 0, "{}", a.issue_text());
    let run = &a.w.svc.lines[local as usize].runs[0];
    let k = run.nodes.iter().position(|&x| x == n[2]).unwrap();
    assert!(!passing_at_for(&a.w.net, n[2], run.segs[k - 1], Some(express)), "express cannot pass via a track barred to it by purpose");
}

/// T-4858: a passing station with a branch spur meeting the adjacent cut joint still counts as passable.
#[test]
fn t4858_passing_station_with_branch_at_joint_still_passes() {
    let (mut w, n, local, _) = shinkansen();
    set_passing(&mut w, &[n[2]], true);
    let mut a = crate::track::wasm::TrackApi::of_world(w);
    a.set_cash(1e9);
    // Find one of the cut nodes adjacent to passing station n[2] and attach a branch via add_route
    let cut = a.w.net.node_ports[n[2] as usize].ends().iter().map(|&c| a.w.net.end_node(c >> 1, (c & 1) ^ 1)).next().unwrap();
    let (cx, cy) = (a.w.net.node_x[cut as usize], a.w.net.node_y[cut as usize]);
    let dir = if cx < a.w.net.node_x[n[2] as usize] { -1.0 } else { 1.0 };
    assert_eq!(a.add_route(&[1.0, cut as f64, cx, cy, 0.0, 0.0, 0.0, cx + dir * 4000.0, cy + 1500.0, 0.0], &[], 2, false), 0, "{}", a.issue_text());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let run = &a.w.svc.lines[local as usize].runs[0];
    let k = run.nodes.iter().position(|&x| x == n[2]).unwrap();
    assert!(passing_at(&a.w.net, n[2], run.segs[k - 1]), "branch at adjacent cut joint must not break passes_beside");
}
