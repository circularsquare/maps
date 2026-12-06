use crate::track::tracks::Tracks;
use super::*;

#[test]
fn spec_delay_table() {
    // SPEC 6.2: a 90 s junction shared by two equal lines (mix 0.5).
    let w = |rho| kingman(rho, 0.5, 90.0);
    assert!((w(0.75) - 27.0).abs() < 1e-9);
    assert!((w(0.9) - 81.0).abs() < 1e-9);
    assert!((w(1.0) - 171.0).abs() < 1e-9);
    assert!((w(1.1) - 425.0).abs() < 1.0);
    // One line alone: nothing until over capacity.
    assert_eq!(kingman(0.95, 0.0, 90.0), 0.0);
    assert!(kingman(1.2, 0.0, 90.0) > 0.0);
    // T-008's 80 km/h section, two lines.
    let s = 90.0 + (80.0 / 3.6) / 0.6;
    assert!((kingman(0.75, 0.5, s) - 38.0).abs() < 1.0);
}

/// T-2231: every line's figures on the real save (trainworld/T-007-real-nyc.save), on synthetic
/// networks and on the following fixtures, written to `T2231_OUT` so two builds can be compared to
/// the bit. On request, on the save's track bytes (gunzipped, after its JSON header):
/// `T2231_TRACK=<file> T2231_OUT=<file> cargo test --manifest-path sim/Cargo.toml real_save_figures -- --ignored`.
#[test]
#[ignore]
fn real_save_figures() {
    use std::fmt::Write;
    use super::super::tests::line;
    let mut worlds = vec![TrackWorld::new(super::super::save::decode(&std::fs::read(std::env::var("T2231_TRACK").unwrap()).unwrap()).unwrap())];
    for seed in 1..=3u64 {
        worlds.push(TrackWorld::new(synth(250.0, 70, 12, seed)));
    }
    let (mut w, n, _) = twenty_km();
    line(&mut w, &n, [10.0, 4.0, 0.0]);
    line(&mut w, &[n[1], n[20]], [6.0, 2.0, 2.0]);
    line(&mut w, &[n[0], n[20]], [2.0, 1.0, 1.0]);
    worlds.push(w);
    let mut s = String::new();
    for w in &worlds {
        writeln!(s, "world").unwrap();
        for (l, ls) in w.svc.lines.iter().enumerate() {
            let bits = |v: &[f64]| v.iter().map(|x| format!("{:x}", x.to_bits())).collect::<Vec<_>>().join(",");
            writeln!(s, "line {l} {} {} rt {} trains {:?} delay {} tph {:?} phase {:?}", ls.ok, ls.running, bits(&ls.round_trip), ls.trains, bits(&ls.delay), w.net.line_tph.get(l), w.net.line_phase_of(l as u32)).unwrap();
            for (r, run) in ls.runs.iter().enumerate() {
                for lev in 0..SLOTS {
                    let h: Vec<f64> = run.holds[lev].iter().flat_map(|h| [h.s, h.delay, h.span]).collect();
                    writeln!(s, "  {r} {lev} dur {} holds {} stops {}", bits(&[run.prof[lev].duration]), bits(&h), bits(&run.stop_holds[lev])).unwrap();
                }
            }
        }
        for x in w.svc.cap.canonical() {
            writeln!(s, "{x:?}").unwrap();
        }
    }
    std::fs::write(std::env::var("T2231_OUT").unwrap(), s).unwrap();
}

use super::super::bench::synth;
use super::super::net::StationData;
use super::super::service::Service;
use super::super::tests::set_counts;
use super::super::upgrades;
use super::super::world::{Op, TrackWorld};

fn turnback_fixture(single: bool, pass: bool) -> (TrackWorld, u32, u32, u32) {
    use super::super::tests::{edge, line, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 3000.0, 0.0, 0);
    let c = node(&mut w, 6000.0, 0.0, 0);
    for (x, y) in [(a, b), (b, c)] {
        let e = edge(&mut w, x, y, &[], 0).unwrap();
        if single {
            let mut d = w.net.edge_data(e).unwrap(); d.tracks = crate::track::tracks::Tracks::new(1);
            w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
        }
    }
    for n in [a, b, c] { station(&mut w, n, 200); }
    let stops = if pass { vec![a, c] } else { vec![a, b, c] };
    let through = line(&mut w, &stops, [12.0, 8.0, 4.0]);
    let short = line(&mut w, &[a, b], [8.0, 0.0, 0.0]);
    // the ends turn on both platforms (T-2986), so only b limits
    super::super::tests::terminals_at_dead_ends(&mut w);
    (w, b, through, short)
}

/// The turn pool at node `n` (T-3107): its one resource and its hold per turning train, always kind 3.
fn turn_pool(w: &TrackWorld, n: u32) -> (usize, f64) {
    let cap = &w.svc.cap;
    let r = cap.res.iter().enumerate().find(|(r, x)| x.node == n && x.kind == ResKind::Terminus && cap.wire_kind(*r) == 3).unwrap().0;
    let occ = cap.users_of(r).iter().filter(|u| u.owner).map(|u| u.occ).fold(f64::NAN, |_, o| o);
    assert!(cap.users_of(r).iter().filter(|u| u.owner).all(|u| u.occ == occ));
    assert_eq!(cap.res.iter().enumerate().filter(|(r, x)| x.node == n && x.kind == ResKind::Terminus && cap.wire_kind(*r) != 3).count(), 0, "no other turning kind");
    (r, occ)
}

/// T-5228: without a terminal a short turn stands on the platform it arrives at, which the through trains
/// arriving the same way stop at too: their stops fill its one place, and only the turning line waits there.
#[test]
fn a_short_turn_at_a_through_station_shares_its_arrival_platform_and_crosses_nothing() {
    let (mut w, b, through, short) = turnback_fixture(false, false);
    let (r, occ) = turn_pool(&w, b);
    let cap = &w.svc.cap;
    assert_eq!(occ, 180.0 + TERMINUS_MARGIN_S, "one platform to turn on without a terminal");
    let owners: Vec<u32> = cap.users_of(r).iter().filter(|u| u.owner).map(|u| u.line).collect();
    assert_eq!(owners, vec![short], "turnaround counted once per train");
    let others: Vec<&User> = cap.users_of(r).iter().filter(|u| !u.owner).collect();
    assert_eq!(others.len(), 1, "only the through direction arriving as the short turn does: {others:?}");
    assert_eq!((others[0].line, others[0].occ), (through, 30.0 + PLATFORM_MARGIN_S));
    let rate = w.net.line_tph[short as usize][HIGH] as f64;
    let thru = w.net.line_tph[through as usize][HIGH] as f64;
    assert!((cap.rho[r][0] - (rate * occ + thru * (30.0 + PLATFORM_MARGIN_S)) / 3600.0).abs() < 1e-12);
    for run in 0..2 {
        assert_eq!(w.svc.lines[through as usize].runs[run].stop_holds[0][1], 0.0, "through direction {run} does not wait at the turn");
    }
    let platforms: Vec<_> = cap.res.iter().enumerate().filter(|(_, r)| r.node == b && r.kind == ResKind::Platform).map(|(i, _)| i).collect();
    assert_eq!(platforms.len(), 2);
    for &p in &platforms {
        assert_eq!(cap.wire_kind(p), 2, "stopping trains alone are a plain platform");
        assert!((cap.rho[p][0] - w.net.line_tph[through as usize][HIGH] as f64 * (30.0 + PLATFORM_MARGIN_S) / 3600.0).abs() < 1e-12);
    }
    assert!((0..cap.res.len()).any(|r| cap.res[r].kind == ResKind::Section && cap.wire_kind(r) == 7), "the stretch both lines run over");
    assert!((0..cap.res.len()).any(|r| cap.res[r].kind == ResKind::Section && cap.wire_kind(r) == 0), "the stretch only one runs over");
    same_as_global(&w, "short turn start");
    set_counts(&mut w, short, [0; 3]);
    same_as_global(&w, "short turn off");
    w.undo().unwrap().unwrap(); same_as_global(&w, "short turn undo");
    w.redo().unwrap().unwrap(); same_as_global(&w, "short turn redo");
}

#[test]
fn single_track_platform_shares_stops_and_a_short_turn_has_its_own_pool() {
    let (mut w, b, through, short) = turnback_fixture(true, false);
    assert_eq!(w.net.node_tracks(b), 1);
    let platforms: Vec<_> = w.svc.cap.res.iter().enumerate().filter(|(_, r)| r.node == b && r.kind == ResKind::Platform).map(|(i, _)| i).collect();
    assert_eq!(platforms.len(), 1);
    let platform = platforms[0];
    let cap = &w.svc.cap;
    assert_eq!(cap.users_of(platform).len(), 2);
    assert!(cap.users_of(platform).iter().all(|u| u.line == through));
    assert!((cap.rho[platform][0] - 2.0 * w.net.line_tph[through as usize][HIGH] as f64 * (30.0 + PLATFORM_MARGIN_S) / 3600.0).abs() < 1e-12);
    let (r, occ) = turn_pool(&w, b);
    assert_eq!(occ, 180.0 + TERMINUS_MARGIN_S);
    assert_eq!(w.svc.cap.users_of(r)[0].line, short);
    same_as_global(&w, "single short turn");
    w.apply(Op::Line { id: short, data: None }).unwrap();
    same_as_global(&w, "single remove short turn");
    let platform = w.svc.cap.res.iter().position(|r| r.node == b && r.kind == ResKind::Platform).unwrap();
    assert!((w.svc.cap.rho[platform][0] - 2.0 * w.net.line_tph[through as usize][HIGH] as f64 * (30.0 + PLATFORM_MARGIN_S) / 3600.0).abs() < 1e-12);
}

/// T-3112 (Anita, 2026-11-10): a two-way single-track stretch holds each train for its run time plus
/// SINGLE_TRACK_MARGIN_S, both directions together, so 2 km takes about 8 trains an hour each way.
#[test]
fn two_km_of_two_way_single_track_takes_about_eight_trains_an_hour_each_way() {
    use super::super::tests::{edge, line, node, station, world};
    assert_eq!(SINGLE_TRACK_MARGIN_S, 120.0);
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 2000.0, 0.0, 0);
    let e = edge(&mut w, a, b, &[], 0).unwrap();
    let mut d = w.net.edge_data(e).unwrap();
    d.tracks = crate::track::tracks::Tracks::new(1);
    w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
    station(&mut w, a, 200);
    station(&mut w, b, 200);
    let only = line(&mut w, &[a, b], [5.0, 0.0, 0.0]);
    // two trains, so the lone-train allowance does not apply
    set_counts(&mut w, only, [2, 0, 0]);
    let cap = &w.svc.cap;
    let r = cap.res.iter().position(|r| r.kind == ResKind::SingleTrack).expect("a single-track stretch");
    let users = cap.users_of(r);
    assert_eq!(users.len(), 2, "one user per direction");
    let occ = users[0].occ;
    assert!((users[1].occ - occ).abs() < 1e-9);
    // 2 km at line speed with stops is roughly 2 minutes, so about 4 minutes held per train
    let each_way = 3600.0 / (2.0 * occ);
    assert!((7.0..=9.0).contains(&each_way), "occ {occ} s gives {each_way} an hour each way");
    assert!((cap.rho[r][0] - 2.0 * w.net.line_tph[only as usize][HIGH] as f64 * occ / 3600.0).abs() < 1e-12);
}

/// T-3201 (Anita, 2026-11-11): one train alone on single track no other line uses has no train to
/// keep the margin from, so it never fills the stretch; with two trains the margin counts again.
#[test]
fn a_lone_train_on_single_track_keeps_no_margin_from_itself() {
    use super::super::tests::{edge, line, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 2000.0, 0.0, 0);
    let e = edge(&mut w, a, b, &[], 0).unwrap();
    let mut d = w.net.edge_data(e).unwrap();
    d.tracks = crate::track::tracks::Tracks::new(1);
    w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
    station(&mut w, a, 200);
    station(&mut w, b, 200);
    let l = line(&mut w, &[a, b], [5.0, 0.0, 0.0]);
    for (n, margin) in [(1u32, false), (2, true)] {
        let tph = slots_to_rows(w.net.line_tph[l as usize]);
        w.apply(Op::TrainCounts { id: l, trains: Some([n, 0, 0]), tph }).unwrap();
        let cap = &w.svc.cap;
        let r = cap.res.iter().position(|r| r.kind == ResKind::SingleTrack).expect("a single-track stretch");
        let occ: f64 = cap.users_of(r).iter().map(|u| u.occ - if margin { 0.0 } else { SINGLE_TRACK_MARGIN_S }).sum();
        let want = w.net.line_tph[l as usize][0] as f64 * occ / 3600.0;
        assert!((cap.rho[r][0] - want).abs() < 1e-9, "{n} trains: rho {} want {want}", cap.rho[r][0]);
        if n == 1 {
            assert!(cap.rho[r][0] < 1.0, "a lone train fills the track: {}", cap.rho[r][0]);
            let lim = cap.line_limits(&w.net)[l as usize][0].0;
            assert!(lim >= w.net.line_tph[l as usize][0] as f64 - 1e-9, "limit {lim} under the lone train's rate");
        }
    }
}

/// T-3526 (Anita, 2026-11-17): a line's two directions on two-way single track are one stream, timetabled
/// to meet, so the line alone waits for nothing there however many trains run; a second line on the
/// stretch still queues with it. The cap's limit counts the margin for a lone train too.
#[test]
fn a_line_alone_on_single_track_does_not_queue_against_itself() {
    use super::super::tests::{edge, line, node, station, world};
    // 30 km of double track, then 2 km of single track to the end: two and three trains fit
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let c = node(&mut w, 30000.0, 0.0, 0);
    let b = node(&mut w, 32000.0, 0.0, 0);
    edge(&mut w, a, c, &[], 0).unwrap();
    let e = edge(&mut w, c, b, &[], 0).unwrap();
    let mut d = w.net.edge_data(e).unwrap();
    d.tracks = crate::track::tracks::Tracks::new(1);
    w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
    for n in [a, c, b] {
        station(&mut w, n, 200);
    }
    let l = line(&mut w, &[a, c, b], [2.0, 0.0, 0.0]);
    let single = |w: &TrackWorld| w.svc.cap.res.iter().position(|r| r.kind == ResKind::SingleTrack).expect("a single-track stretch");
    for n in [1u32, 2, 3] {
        let tph = slots_to_rows(w.net.line_tph[l as usize]);
        w.apply(Op::TrainCounts { id: l, trains: Some([n, 0, 0]), tph }).unwrap();
        let r = single(&w);
        let rho = w.svc.cap.rho[r][0];
        assert!(n == 1 || (0.3..1.0).contains(&rho), "{n} trains fill the stretch to {rho}");
        assert_eq!(w.svc.cap.delay[r][0], 0.0, "{n} trains wait {} s at their own single track (rho {rho})", w.svc.cap.delay[r][0]);
        let both: f64 = w.svc.cap.users_of(r).iter().map(|u| u.occ).sum();
        let cap_lim = w.svc.cap.line_limits_lone(&w.net, false)[l as usize][0].0;
        assert!((cap_lim - 3600.0 / both).abs() < 1e-6, "{n} trains: the cap's limit {cap_lim} an hour, not the margin's {}", 3600.0 / both);
    }
    let o = line(&mut w, &[a, b], [2.0, 0.0, 0.0]);
    let tph = slots_to_rows(w.net.line_tph[o as usize]);
    w.apply(Op::TrainCounts { id: o, trains: Some([1, 0, 0]), tph }).unwrap();
    let r = single(&w);
    assert!(w.svc.cap.delay[r][0] > 0.0, "two lines on one stretch wait for each other (rho {})", w.svc.cap.rho[r][0]);
}

/// T-3526: a shuttle on one stretch of single track goes from one train (no margin, T-3201) to two;
/// the lone rate is past what two trains may run, so the second train's coming must cut the rate to
/// the stretch rather than leave it over full with the line counted as held.
#[test]
fn a_second_train_on_a_lone_shuttle_cuts_it_to_the_stretch() {
    use super::super::tests::{edge, line, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 5000.0, 0.0, 0);
    let e = edge(&mut w, a, b, &[], 0).unwrap();
    let mut d = w.net.edge_data(e).unwrap();
    d.tracks = crate::track::tracks::Tracks::new(1);
    w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
    station(&mut w, a, 200);
    station(&mut w, b, 200);
    let l = line(&mut w, &[a, b], [2.0, 0.0, 0.0]);
    for n in [1u32, 2, 3] {
        let tph = slots_to_rows(w.net.line_tph[l as usize]);
        w.apply(Op::TrainCounts { id: l, trains: Some([n, 0, 0]), tph }).unwrap();
        let r = w.svc.cap.res.iter().position(|r| r.kind == ResKind::SingleTrack).expect("a single-track stretch");
        let rho = w.svc.cap.rho[r][0];
        assert!(rho <= 1.0 + 1e-6, "{n} trains: the stretch at {rho}, {} an hour", w.net.line_tph[l as usize][0]);
        if n > 1 {
            let both: f64 = w.svc.cap.users_of(r).iter().map(|u| u.occ).sum();
            assert!((w.net.line_tph[l as usize][0] as f64 - 3600.0 / both).abs() < 0.01, "{n} trains run {} an hour, the stretch takes {}", w.net.line_tph[l as usize][0], 3600.0 / both);
        }
    }
}

/// A line ending at a dead end and at a through station gets the same limit (T-3107, Anita
/// 2026-11-10): 15 an hour at a 3-minute turnaround without a terminal, 30 with one.
#[test]
fn a_dead_end_and_a_through_station_turn_alike() {
    let (mut w, b, _, _) = turnback_fixture(false, false);
    let a = (0..w.net.node_count() as u32).find(|&n| w.net.node_ports[n as usize].n == 1 && w.net.station_data(n).is_some()).unwrap();
    let limit = |w: &TrackWorld, n: u32| 3600.0 / turn_pool(w, n).1;
    // the fixture gives the dead ends a terminal
    assert_eq!((limit(&w, a), limit(&w, b)), (30.0, 15.0));
    set_terminal(&mut w, a, false);
    same_as_global(&w, "dead end without a terminal");
    assert_eq!(limit(&w, a), 15.0);
    set_terminal(&mut w, b, true);
    same_as_global(&w, "through station with a terminal");
    assert_eq!(limit(&w, b), 30.0);
    w.undo().unwrap().unwrap();
    w.undo().unwrap().unwrap();
    same_as_global(&w, "terminals back");
    assert_eq!((limit(&w, a), limit(&w, b)), (30.0, 15.0));
    // single track: one platform, with a terminal or without
    let (mut w, b, _, _) = turnback_fixture(true, false);
    set_terminal(&mut w, b, true);
    assert_eq!(turn_pool(&w, b).1, 180.0 + TERMINUS_MARGIN_S);
}

/// E7 (Anita 2026-12-05): a line turning on its own turnback crossovers runs 15 an hour at plain ends and 30 at
/// Terminals. The stub between each crossover and its platform is used both ways; at a Terminal its use is pooled
/// over both rails (`terminal_stub_rails`), so it doesn't cap the line at ~19 an hour.
#[test]
fn a_terminal_stub_pools_over_both_rails() {
    use super::super::tests::{edge, headway_line, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 3000.0, 0.0, 0);
    edge(&mut w, a, b, &[], 0).unwrap();
    station(&mut w, a, 200);
    station(&mut w, b, 200);
    let l = headway_line(&mut w, &[a, b], [6.0, 4.0, 2.0]);
    // each stub's trains an hour, west end first: the line's two runs both hold it
    let stubs = |w: &TrackWorld| {
        let cap = &w.svc.cap;
        let mut out: Vec<(f64, f64)> = (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Section && cap.users_of(r).iter().filter(|u| u.line == l).count() == 2)
            .map(|r| (cap.res[r].x, 3600.0 / cap.users_of(r).iter().map(|u| u.occ).sum::<f64>())).collect();
        out.sort_by(|p, q| p.0.total_cmp(&q.0));
        out.into_iter().map(|p| p.1).collect::<Vec<f64>>()
    };
    let turns = |w: &TrackWorld| [a, b].map(|n| 3600.0 / turn_pool(w, n).1);
    let line_limit = |w: &TrackWorld| w.svc.cap.line_limits_lone(&w.net, false)[l as usize][HIGH].0;
    let plain = stubs(&w);
    assert_eq!(plain.len(), 2, "a stub each end, used both ways");
    assert!(plain.iter().all(|&s| s > 15.0 && s < 30.0), "one rail, held both ways: {plain:?}");
    assert_eq!(turns(&w), [15.0, 15.0]);
    assert!((line_limit(&w) - 15.0).abs() < 1e-9, "plain ends: {}", line_limit(&w));
    for n in [a, b] { set_terminal(&mut w, n, true); }
    same_as_global(&w, "terminals");
    let pooled = stubs(&w);
    assert!(pooled.iter().zip(&plain).all(|(p, s)| (p - 2.0 * s).abs() < 1e-9), "both rails: {pooled:?} {plain:?}");
    assert!(pooled.iter().all(|&s| s >= 30.0), "{pooled:?}");
    assert_eq!(turns(&w), [30.0, 30.0]);
    assert!(line_limit(&w) > 25.0, "only the plain track between caps it now: {}", line_limit(&w));
    w.undo().unwrap().unwrap();
    same_as_global(&w, "one terminal undone");
    assert_eq!(stubs(&w)[0], pooled[0]);
    assert_eq!(stubs(&w)[1], plain[1]);
    assert!((line_limit(&w) - 15.0).abs() < 1e-9, "one plain end: {}", line_limit(&w));
}

/// E7, T-5525: a stub's pooled rails are the rails of the entry touching the Terminal it turns at, whatever else its
/// section holds: a run arriving over its Terminal's scissors (a one-track crossover then the stub) pools as the run
/// leaving does. Every window of entries ending (or starting) at a run's Terminal gets the stub's rails.
#[test]
fn a_terminal_stub_pools_whatever_else_its_section_holds() {
    use super::super::tests::{edge, headway_line, node, station, terminals_at_dead_ends, world};
    let corridor = || {
        let mut w = world();
        let ns: Vec<u32> = (0..4).map(|k| node(&mut w, k as f64 * 2000.0, 0.0, 0)).collect();
        for k in 0..3 {
            edge(&mut w, ns[k], ns[k + 1], &[], 0).unwrap();
        }
        for &n in &ns {
            station(&mut w, n, 200);
        }
        terminals_at_dead_ends(&mut w);
        headway_line(&mut w, &ns, [6.0, 4.0, 2.0]);
        w
    };
    let mut through_crossover = 0;
    for w in [corridor(), crate::track::overtake::tests::shinkansen().0] {
        let net = &w.net;
        for ls in w.svc.lines.iter().filter(|ls| ls.running) {
            for run in &ls.runs[..ls.live_runs()] {
                let last = run.segs.len() - 1;
                let rails = |piece: u32, n: u32| turn_places(net, n).min(net.edge_tracks[piece as usize]).max(1) as f64;
                let (arrive, leave) = (net.d_piece(run.segs[last].edge()), net.d_piece(run.segs[0].edge()));
                assert_eq!(rails(arrive, run.nodes[last + 1]), 2.0, "a two-track Terminal stub");
                for k in 1..=last {
                    if net.d_turns_back(run.segs[k - 1], run.segs[k]) {
                        continue;
                    }
                    through_crossover += usize::from(net.edge_tracks[net.d_piece(run.segs[k].edge()) as usize] == 1);
                    assert_eq!(terminal_stub_rails(net, ls, run, k, last), rails(arrive, run.nodes[last + 1]), "arriving from entry {k}");
                }
                for k in 0..last {
                    assert_eq!(terminal_stub_rails(net, ls, run, 0, k), rails(leave, run.nodes[0]), "leaving to entry {k}");
                }
            }
        }
    }
    assert!(through_crossover > 0, "some window starts on a one-track crossover");
}

#[test]
fn blueprint_extension_does_not_change_dead_end_turnaround_capacity() {
    use super::super::tests::{edge, line, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 3000.0, 0.0, 0);
    edge(&mut w, a, b, &[], 0).unwrap();
    station(&mut w, a, 200); station(&mut w, b, 200);
    line(&mut w, &[a, b], [12.0, 8.0, 4.0]);
    super::super::tests::terminals_at_dead_ends(&mut w);
    let c = node(&mut w, 6000.0, 0.0, 0);
    let id = w.net.alloc_edge();
    w.apply(Op::Edge { id, data: Some(super::super::net::EdgeData { a: b, b: c, tracks: Tracks::new(2), pis: vec![], built: false, off: false, thru: vec![], kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
    assert_eq!(w.net.built_ports(b), 1);
    let cap = &w.svc.cap;
    let term = cap.res.iter().position(|r| r.node == b && r.kind == ResKind::Terminus).unwrap();
    assert_eq!(cap.users_of(term).len(), 1);
    assert_eq!(cap.users_of(term)[0].occ, (180.0 + TERMINUS_MARGIN_S) / 2.0);
    assert!(cap.res.iter().all(|r| r.node != b || r.kind != ResKind::Platform));
    same_as_global(&w, "blueprint extension of terminus");
}

#[test]
fn short_turn_counts_settle_against_shared_platform_and_crossover_delays() {
    let (mut w, _, through, short) = turnback_fixture(false, false);
    for (id, counts) in [(through, [4, 4, 2]), (short, [1, 0, 0])] {
        let tph = slots_to_rows(w.net.line_tph[id as usize]);
        w.apply(Op::TrainCounts { id, trains: Some(counts), tph }).unwrap();
    }
    for id in [through, short] {
        let ls = &w.svc.lines[id as usize];
        let counts = w.net.line_trains[id as usize].unwrap();
        assert_eq!(slots_to_rows(ls.trains), counts);
        for (row, lev) in ROW_SLOT.into_iter().enumerate() {
            let implied = w.net.line_tph[id as usize][lev] as f64 * ls.round_trip[lev] / 3600.0;
            assert!((implied - counts[row] as f64).abs() < 0.001, "count residual {implied}, target {}", counts[row]);
        }
    }
    assert!(w.svc.lines[through as usize].delay[0] > 0.0);
    assert!(w.svc.lines[short as usize].delay[0] > 0.0);
}

#[test]
fn opposite_short_turns_share_one_pool_at_a_station() {
    use super::super::tests::line;
    let (mut w, b, through, short) = turnback_fixture(false, false);
    let far = *w.net.line_stops(through).last().unwrap();
    w.apply(Op::Line { id: through, data: None }).unwrap();
    let opposite = line(&mut w, &[far, b], [8.0, 0.0, 0.0]);
    let (r, _) = turn_pool(&w, b);
    let cap = &w.svc.cap;
    assert!(cap.delay[r][0] > 0.0, "16 an hour on one platform are over");
    for id in [short, opposite] { assert!(cap.users_of(r).iter().any(|u| u.line == id && u.owner)); }
    same_as_global(&w, "opposite reversals");
}

#[test]
fn double_track_blueprint_cannot_double_single_track_terminal_capacity() {
    use super::super::tests::{edge, line, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0); let b = node(&mut w, 3000.0, 0.0, 0);
    let e = edge(&mut w, a, b, &[], 0).unwrap();
    let mut d = w.net.edge_data(e).unwrap(); d.tracks = crate::track::tracks::Tracks::new(1);
    w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
    station(&mut w, a, 200); station(&mut w, b, 200); line(&mut w, &[a,b], [8.0,4.0,2.0]);
    let c = node(&mut w, 6000.0, 0.0, 0); let extension = w.net.alloc_edge();
    w.apply(Op::Edge { id: extension, data: Some(super::super::net::EdgeData { a:b,b:c,tracks: Tracks::new(2),pis:vec![],built:false,off:false,thru:vec![],kind: crate::track::params::TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
    assert_eq!(w.net.node_tracks(b), 2, "planning geometry retains proposed double track");
    assert_eq!(active_node_tracks(&w.net,b),1, "active capacity sees only constructed track");
    let r = w.svc.cap.res.iter().position(|r|r.node==b&&r.kind==ResKind::Terminus).unwrap();
    assert_eq!(w.svc.cap.users_of(r)[0].occ,180.0+TERMINUS_MARGIN_S);
    same_as_global(&w,"mixed-track blueprint terminal");
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A random edit of the kinds that move resources: PIs, schedules, splits, deletes, flying
/// junctions, single or double track, platforms, stops, removing a line.
fn random_op(w: &mut TrackWorld, rng: &mut Rng) -> Option<Op> {
    let n = &w.net;
    let edges: Vec<u32> = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).collect();
    let lines: Vec<u32> = (0..n.line_count() as u32).filter(|&l| n.line_ok(l)).collect();
    let nodes: Vec<u32> = (0..n.node_count() as u32).filter(|&x| n.node_ok(x)).collect();
    // Busy edges are where the interesting changes are: prefer edges with lines.
    let used: Vec<u32> = edges.iter().copied().filter(|&e| !n.lines_on_edge(e).is_empty()).collect();
    let pick_edge = |rng: &mut Rng| if !used.is_empty() && rng.below(4) > 0 { used[rng.below(used.len())] } else { edges[rng.below(edges.len())] };
    Some(match rng.below(9) {
        0 => {
            let e = pick_edge(rng);
            let mut d = n.edge_data(e)?;
            if d.pis.is_empty() {
                return None;
            }
            let k = rng.below(d.pis.len());
            d.pis[k].x = quant(d.pis[k].x + rng.unit() * 40.0 - 20.0);
            Op::Edge { id: e, data: Some(d) }
        }
        1 | 2 => {
            let l = *lines.get(rng.below(lines.len()))?;
            let t = n.line_trains[l as usize]?;
            let trains = [(t[0] + rng.below(9) as u32).saturating_sub(4).min(60), (t[1] + rng.below(5) as u32).saturating_sub(2).min(60), t[2]];
            Op::TrainCounts { id: l, trains: Some(trains), tph: crate::track::params::slots_to_rows(n.line_tph[l as usize]) }
        }
        3 => {
            let e = pick_edge(rng);
            let s = n.edge_len[e as usize] * (0.2 + 0.6 * rng.unit());
            let node = w.net.alloc_node();
            let new_edge = w.net.alloc_edge();
            Op::Split { edge: e, s, node, new_edge }
        }
        4 => Op::DeleteEdge { id: pick_edge(rng) },
        5 => {
            let j: Vec<u32> = nodes.iter().copied().filter(|&x| n.node_ports[x as usize].n >= 3).collect();
            let x = *j.get(rng.below(j.len()))?;
            let mut d = n.node_data(x)?;
            d.flying = !d.flying;
            Op::Node { id: x, data: Some(d) }
        }
        6 => {
            let e = pick_edge(rng);
            let mut d = n.edge_data(e)?;
            d.tracks = crate::track::tracks::Tracks::new(3 - d.tracks.n());
            Op::Edge { id: e, data: Some(d) }
        }
        7 => {
            let st: Vec<u32> = nodes.iter().copied().filter(|&x| n.platform_len(x) > 0).collect();
            let x = *st.get(rng.below(st.len()))?;
            let d = n.station_data(x)?;
            Op::Station { node: x, data: Some(StationData { platform: if d.platform > 120 { d.platform - 40 } else { d.platform + 40 }, upgrades: d.upgrades ^ upgrades::TERMINAL, ..d }) }
        }
        _ => {
            let l = *lines.get(rng.below(lines.len()))?;
            let mut d = n.line_data(l)?;
            if rng.below(3) == 0 || d.stops.len() <= 3 {
                Op::Line { id: l, data: None }
            } else {
                // Drop a middle stop; the path stays (it still passes the station).
                d.stops.remove(1 + rng.below(d.stops.len() - 2));
                Op::Line { id: l, data: Some(d) }
            }
        }
    })
}

/// The incremental state against everything recomputed from the network.
fn same_as_global(w: &TrackWorld, what: &str) {
    let mut g = Service::default();
    g.update_all(&w.net);
    for l in 0..g.lines.len() {
        if w.net.line_trains[l].is_some() { g.lines[l].trains = w.net.slot_trains(l); }
    }
    let (a, b) = (w.svc.cap.canonical(), g.cap.canonical());
    assert_eq!(a.len(), b.len(), "{what}: resource count");
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x, y, "{what}: resource");
    }
    for (l, (x, y)) in w.svc.lines.iter().zip(&g.lines).enumerate() {
        assert_eq!((x.ok, x.running), (y.ok, y.running), "{what}: line {l} state");
        if !x.ok {
            continue;
        }
        for r in 0..2 {
            assert_eq!(x.runs[r].holds, y.runs[r].holds, "{what}: line {l} run {r} holds");
            assert_eq!(x.runs[r].stop_holds, y.runs[r].stop_holds, "{what}: line {l} run {r} stop holds");
            assert_eq!(x.runs[r].prof, y.runs[r].prof, "{what}: line {l} run {r} profiles");
        }
        assert_eq!((x.round_trip, x.trains, x.delay), (y.round_trip, y.trains, y.delay), "{what}: line {l} round trip");
    }
}

/// T-050: random edit sequences (with undo and redo) on synthetic networks; after every
/// step the incremental capacity pass must equal the global one.
#[test]
fn incremental_equals_global() {
    let (mut applied, mut counts) = (0, 0);
    for seed in 1..=6u64 {
        let mut w = TrackWorld::new(synth(250.0, 70, 12, seed));
        // whole trains, as a save of rate lines is given them on load (T-1146)
        w.allocate_unallocated();
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        same_as_global(&w, "start");
        for step in 0..80 {
            let what = format!("seed {seed} step {step}");
            match rng.below(10) {
                0 => {
                    let _ = w.undo();
                }
                1 => {
                    let _ = w.redo();
                }
                _ => {
                    let Some(op) = random_op(&mut w, &mut rng) else { continue };
                    let count = matches!(op, Op::TrainCounts { .. });
                    if w.apply(op).is_ok() {
                        applied += 1;
                        counts += count as usize;
                    }
                }
            }
            same_as_global(&w, &what);
        }
    }
    assert!(applied > 200 && counts > 50, "too few edits applied: {applied}, {counts} of them train counts");
}

/// T-797, T-3107, T-4178: a line reversing at T turns as a line's end does, in the station's one turn
/// pool, and holds it no longer a round trip: half a turn each way.
#[test]
fn reversing_partway_turns_like_a_line_end() {
    use super::super::tests::{line, reversal_fixture};
    let (mut w, [_, t, _, m, br]) = reversal_fixture();
    let l = line(&mut w, &[br, t, m], [3.0, 6.0, 8.0]);
    let (r, occ) = turn_pool(&w, t);
    let cap = &w.svc.cap;
    assert_eq!(occ, (180.0 + TERMINUS_MARGIN_S) / 2.0);
    // the same 15 an hour as its ends at M and BR, plain stations at the default 3-minute turnaround
    let most = |n: u32| {
        let r = cap.res.iter().position(|x| x.node == n && x.kind == ResKind::Terminus).unwrap();
        let mut at = f64::INFINITY;
        cap.each_limit(&w.net, &w.net.line_tph, true, |ll, lev, most, rr| if ll == l && rr == r && lev == HIGH { at = most });
        at
    };
    for n in [t, m, br] {
        assert!((most(n) - 15.0).abs() < 1e-9, "{n}: {}", most(n));
    }
    // one stream: the line alone waits for nothing at its turn until it is full
    assert_eq!(cap.delay[r][HIGH], 0.0);
    assert_eq!(cap.res[r].node, t);
    assert_eq!(cap.users_of(r).len(), 2);
    let tph: f64 = cap.users_of(r).iter().map(|u| w.net.line_tph[u.line as usize][HIGH] as f64).sum();
    assert!((cap.rho[r][HIGH] - tph * occ / 3600.0).abs() < 1e-12);
    assert!(!(0..cap.res.len()).any(|r| cap.res[r].node == t && cap.res[r].kind == ResKind::Junction));
    // No section joins across the turn: each direction of T - J is its own.
    let te = crate::track::net::path_edge(w.net.line_path(l)[1]);
    for r in (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Section) {
        if let Tag::Section { first, count } = cap.tag[r] {
            let ks = &cap.keys[first as usize..(first + count) as usize];
            let te: Vec<u32> = w.net.piece_tracks(te).map(|t| t.0).collect();
            assert!(!(te.len() == 2 && te.iter().all(|t| ks.contains(t))), "{ks:?}");
        }
    }
    same_as_global(&w, "reversal");
    crate::track::tests::set_rate(&mut w, l, [0.0; 3]);
    same_as_global(&w, "reversal off");
    w.undo().unwrap().unwrap();
    same_as_global(&w, "reversal undo");
    // A second line reversing there shares the pool.
    line(&mut w, &[br, t, m], [3.0, 0.0, 0.0]);
    same_as_global(&w, "two reversing");
    let (r, _) = turn_pool(&w, t);
    assert_eq!(w.svc.cap.users_of(r).len(), 4);
}

/// T-4178: the turns partway that limit their line (`Capacity::turn_limits`), as the map's icon shows them.
fn partway_limits(w: &TrackWorld) -> Vec<(u32, u32, f64)> {
    let lines = &w.svc.lines;
    w.svc.cap.turn_limits(&w.net, |l, r, n| lines[l as usize].runs[r as usize].nodes.last() != Some(&n))
}

/// T-4178 (Anita: the reversal icon only where it is the limiting factor): a reversal at a plain station
/// between plain ends ties with them and limits nothing of its own; with terminals at the ends it is the
/// line's limit once near full, and a terminal there too takes it off again. A 5-minute turnaround (360 s
/// a turn, 10 an hour) makes the turn tighter than the stem T - J, which every train runs twice each way
/// (288 s a train at 160 km/h, 12.5 an hour).
#[test]
fn a_reversal_limits_its_line_only_when_tighter_than_its_ends() {
    use super::super::tests::{reversal_fixture, set_rate};
    let (mut w, [_, t, _, m, br]) = reversal_fixture();
    let l = super::super::tests::line(&mut w, &[br, t, m], [3.0, 0.0, 0.0]);
    let mut d = w.net.line_data(l).unwrap();
    d.turnaround_s = 300.0;
    w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
    // more than fits: cut to the turn's 10 an hour
    set_rate(&mut w, l, [12.0, 6.0, 3.0]);
    assert!(partway_limits(&w).is_empty(), "a tie with its plain ends");
    for n in [m, br] { set_terminal(&mut w, n, true); }
    let got = partway_limits(&w);
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!((got[0].0, got[0].1), (l, t));
    assert!((got[0].2 - 10.0).abs() < 1e-9, "{got:?}");
    set_rate(&mut w, l, [6.0, 6.0, 3.0]);
    assert!(partway_limits(&w).is_empty(), "6 an hour is far from full");
    set_rate(&mut w, l, [12.0, 6.0, 3.0]);
    set_terminal(&mut w, t, true);
    assert!(partway_limits(&w).is_empty(), "a terminal at T: 20 an hour, as at its ends, and the stem is tighter");
}

/// Give station `n` a terminal (T-1281), or take it away.
fn set_terminal(w: &mut TrackWorld, n: u32, on: bool) {
    let mut d = w.net.station_data(n).unwrap();
    d.upgrades = if on { d.upgrades | upgrades::TERMINAL } else { d.upgrades & !upgrades::TERMINAL };
    w.apply(Op::Station { node: n, data: Some(d) }).unwrap();
}

/// T-1281, T-3107: a terminal at a through station pools its turns over two platforms: 30 an
/// hour at a 3-minute turnaround, and the turn holds no platform and crosses nothing. T-5228 (Fulton,
/// playtest 12-02): the through trains stop on both of those platforms, so their stops fill the places too.
#[test]
fn a_terminal_at_a_through_station_doubles_its_turns() {
    let (mut w, b, through, short) = turnback_fixture(false, false);
    set_terminal(&mut w, b, true);
    same_as_global(&w, "terminal");
    let (r, occ) = turn_pool(&w, b);
    let cap = &w.svc.cap;
    let u = cap.users_of(r);
    let owners: Vec<&User> = u.iter().filter(|u| u.owner).collect();
    assert_eq!(owners.len(), 1);
    assert_eq!((owners[0].line, occ), (short, (180.0 + TERMINUS_MARGIN_S) / 2.0));
    let mut others: Vec<(u32, u8, f64)> = u.iter().filter(|u| !u.owner).map(|u| (u.line, u.run, u.occ)).collect();
    others.sort_by_key(|x| x.1);
    let half = (30.0 + PLATFORM_MARGIN_S) / 2.0;
    assert_eq!(others, vec![(through, 0, half), (through, 1, half)], "both through directions, over both places");
    let (rate, thru) = (w.net.line_tph[short as usize][HIGH] as f64, w.net.line_tph[through as usize][HIGH] as f64);
    assert!((cap.rho[r][HIGH] - rate / 30.0 - 2.0 * thru * half / 3600.0).abs() < 1e-12, "30 an hour fill it, less the through stops");
    let mut most = f64::NAN;
    cap.each_limit(&w.net, &w.net.line_tph, false, |l, lev, m, rr| if rr == r && lev == HIGH && l == short { most = m });
    assert!((most - 30.0 * (1.0 - 2.0 * thru * half / 3600.0)).abs() < 1e-9, "the turning line gets what the through trains leave: {most}");
    for run in 0..2 {
        assert_eq!(w.svc.lines[through as usize].runs[run].stop_holds[0][1], 0.0, "through direction {run} does not wait at the turn");
    }
    let platforms: Vec<usize> = (0..cap.res.len()).filter(|&r| cap.res[r].node == b && cap.res[r].kind == ResKind::Platform).collect();
    assert_eq!(platforms.len(), 2);
    for &p in &platforms {
        assert_eq!(cap.wire_kind(p), 2);
        assert!(cap.users_of(p).iter().all(|u| u.line == through));
    }
    set_terminal(&mut w, b, false);
    same_as_global(&w, "terminal removed");
    assert_eq!(turn_pool(&w, b).1, 180.0 + TERMINUS_MARGIN_S);
    w.undo().unwrap().unwrap();
    same_as_global(&w, "terminal undo");
}

/// T-3125 (Anita, 2026-11-10): a terminal pair turns at most 30 an hour even at a 2-minute turnaround.
#[test]
fn a_terminal_pair_at_a_two_minute_turnaround_turns_30_an_hour() {
    let (mut w, b, _, _) = turnback_fixture(false, false);
    let short = (0..w.net.line_count() as u32).filter(|&l| w.net.line_ok(l)).last().unwrap();
    let mut d = w.net.line_data(short).unwrap();
    d.turnaround_s = 120.0;
    w.apply(Op::Line { id: short, data: Some(d) }).unwrap();
    let cap = &w.svc.cap;
    let dead = (0..cap.res.len()).find(|&r| cap.res[r].node != b && cap.res[r].kind == ResKind::Terminus && cap.users_of(r).iter().any(|u| u.line == short)).unwrap();
    assert_eq!(3600.0 / cap.users_of(dead).iter().find(|u| u.line == short).unwrap().occ, 30.0);
}

/// T-3125 (Anita, 2026-11-10): a tram line's section holds about 40 trains an hour (60 s + v / 0.6
/// at 60 km/h, a street tram), its platform 48, a tram's own crossings 45 s.
#[test]
fn a_tram_section_takes_about_40_trains_an_hour() {
    use super::super::tests::{line, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 3000.0, 0.0, 0);
    let c = node(&mut w, 6000.0, 0.0, 0);
    for (x, y) in [(a, b), (b, c)] {
        let e = w.net.alloc_edge();
        let d = super::super::net::EdgeData { a: x, b: y, tracks: Tracks::new(2), pis: vec![], built: true, off: false, thru: vec![], kind: super::super::params::TrackKind::StreetTram, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() };
        w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
    }
    for n in [a, b, c] { station(&mut w, n, 40); }
    let l = line(&mut w, &[a, b, c], [6.0, 0.0, 0.0]);
    let mut ld = w.net.line_data(l).unwrap();
    ld.dwell_s = 15.0;
    w.apply(Op::Line { id: l, data: Some(ld) }).unwrap();
    let cap = &w.svc.cap;
    let sec = (0..cap.res.len())
        .filter(|&r| cap.res[r].kind == ResKind::Section && cap.res[r].x > 500.0 && cap.res[r].x < 5500.0)
        .max_by(|&a, &b| cap.users_of(a)[0].occ.total_cmp(&cap.users_of(b)[0].occ))
        .unwrap();
    let tph = 3600.0 / cap.users_of(sec)[0].occ;
    assert!((39.0..=42.0).contains(&tph), "{tph}");
    let plat = (0..cap.res.len()).find(|&r| cap.res[r].kind == ResKind::Platform).unwrap();
    assert_eq!(3600.0 / cap.users_of(plat)[0].occ, 48.0);
}

/// T-1281: a short turnaround turns no more than a real terminus does (30 an hour on two
/// platform tracks), at a dead end and at a through station with a terminal alike.
#[test]
fn pooled_turns_have_a_floor() {
    let (w, b, _, _) = turnback_fixture(false, false);
    let mut w = w;
    let short = (0..w.net.line_count() as u32).filter(|&l| w.net.line_ok(l)).last().unwrap();
    let mut d = w.net.line_data(short).unwrap();
    d.turnaround_s = 20.0;
    w.apply(Op::Line { id: short, data: Some(d) }).unwrap();
    let cap = &w.svc.cap;
    let dead = (0..cap.res.len()).find(|&r| cap.res[r].node != b && cap.res[r].kind == ResKind::Terminus && cap.users_of(r).iter().any(|u| u.line == short)).unwrap();
    assert_eq!(cap.users_of(dead).iter().find(|u| u.line == short).unwrap().occ, upgrades::POOLED_TURN_MIN_S / 2.0);
    assert_eq!(turn_pool(&w, b).1, upgrades::POOLED_TURN_MIN_S);
    set_terminal(&mut w, b, true);
    assert_eq!(turn_pool(&w, b).1, upgrades::POOLED_TURN_MIN_S / 2.0);
}

/// T-798: a circle's sections join across its first stop, and the incremental pass agrees
/// with the global one around loops.
#[test]
fn loops_join_sections_and_update_incrementally() {
    use super::super::tests::{balloon_fixture, line, ring_fixture};
    let (mut w, ns) = ring_fixture();
    let mut stops = ns.clone();
    stops.push(ns[0]);
    let c = line(&mut w, &stops, [12.0, 6.0, 3.0]);
    same_as_global(&w, "circle");
    let partial = line(&mut w, &ns[1..4], [6.0, 3.0, 0.0]);
    same_as_global(&w, "circle and a line beside it");
    // the circle alone on S4 - S5 - S0 - S1: one section a direction runs through S0
    let cap = &w.svc.cap;
    let e_in = crate::track::net::path_edge(w.net.line_path(c)[5]);
    let e_out = crate::track::net::path_edge(w.net.line_path(c)[0]);
    let joined = (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Section).any(|r| match cap.tag[r] {
        Tag::Section { first, count } => {
            let ks = &cap.keys[first as usize..(first + count) as usize];
            let piece = |k: &u32| w.net.track(crate::track::compile::TrackId(*k)).piece;
            ks.iter().any(|k| piece(k) == e_in) && ks.iter().any(|k| piece(k) == e_out)
        }
        _ => false,
    });
    assert!(joined);
    w.apply(Op::Line { id: partial, data: None }).unwrap();
    same_as_global(&w, "beside removed");
    w.undo().unwrap().unwrap();
    same_as_global(&w, "beside undone");
    let (mut v, [a, m, _, k]) = balloon_fixture();
    line(&mut v, &[a, m, k, m, a], [12.0, 6.0, 3.0]);
    same_as_global(&v, "balloon");
    line(&mut v, &[m, k], [6.0, 3.0, 0.0]);
    same_as_global(&v, "balloon and a line onto its loop");
}

/// T-1924: the formula of notes/T-1900.md's worked example: 16.5 minutes longer, a local every 6
/// minutes, 1m47s spacing: the express loses 14.4 minutes on average; behind a local once an hour,
/// only some trips catch it up.
#[test]
fn following_loss_formula() {
    use super::super::tests::world;
    let mut w = world();
    let (f, s) = (w.net.alloc_line(), w.net.alloc_line());
    w.net.line_tph[f as usize] = rows_to_slots([6.0, 6.0, 0.0], 0.0);
    w.net.line_tph[s as usize] = rows_to_slots([10.0, 1.0, 10.0], 0.0);
    let us = [
        User { line: f, run: 0, owner: true, occ: 0.0, at: 100.0, stop: -1 },
        User { line: s, run: 0, owner: false, occ: 990.0, at: 107.0, stop: -1 },
    ];
    let (high, who) = follow_loss(&us, &w.net, 0, &[]);
    assert!((high - (990.0 - (360.0 - 107.0) / 2.0)).abs() < 1e-9, "{high}");
    assert_eq!(who, s);
    let (rare, _) = follow_loss(&us, &w.net, MEDIUM, &[]);
    assert!((rare - 990.0 * 990.0 / (2.0 * (3600.0 - 107.0))).abs() < 1e-9, "{rare}");
    assert_eq!(follow_loss(&us, &w.net, LOW, &[]).0, 0.0, "no express trains, no loss");
}

/// T-2419: the timetabled loss. At one headway each, `D + 2s - H`, or nothing where the gap holds the
/// gain; fewer faster trains the same; more of them, each a faster headway more; smooth in the rates.
#[test]
fn timetabled_following_loss() {
    let (d, s) = (900.0, 100.0);
    assert_eq!(follow_best(d, s, 600.0, 600.0), (500.0, 500.0));
    assert_eq!(follow_best(d, s, 1800.0, 1800.0).0, 0.0);
    assert_eq!(follow_best(d, s, 600.0, 1200.0).0, 500.0);
    // two faster trains a slower headway: 500 and 800 s
    assert!((follow_best(d, s, 600.0, 300.0).0 - 650.0).abs() < 1e-9);
    let at = |k: f64| follow_best(d, s, 600.0, 600.0 / k).0;
    for k in [1.0, 2.0, 3.0] {
        assert!((at(k - 1e-7) - at(k)).abs() < 1e-3, "smooth at {k}: {} {}", at(k - 1e-7), at(k));
    }
}

/// A straight 20 km double track with a station every km (stops `n[0..=20]`), and a second
/// double track beside it with stations only at its ends (`q`), as an express pair of quad track
/// is: separate edges.
fn twenty_km() -> (TrackWorld, Vec<u32>, [u32; 2]) {
    use super::super::tests::{edge, node, station, world};
    let mut w = world();
    let n: Vec<u32> = (0..=20).map(|k| node(&mut w, k as f64 * 1000.0, 0.0, 0)).collect();
    for k in 0..20 { edge(&mut w, n[k], n[k + 1], &[], 0).unwrap(); }
    for &x in &n { station(&mut w, x, 200); }
    let q = [node(&mut w, 0.0, 400.0, 0), node(&mut w, 20000.0, 400.0, 0)];
    edge(&mut w, q[0], q[1], &[], 0).unwrap();
    for &x in &q { station(&mut w, x, 200); }
    super::super::tests::terminals_at_dead_ends(&mut w);
    (w, n, q)
}

/// T-1924: an express behind a local on 20 km of shared double track, a local every 6 minutes,
/// takes about the local's time; on its own track (quad track's other pair) it keeps its speed. Its
/// loss is slower running over the stretch, never a stand between stops (T-2018).
#[test]
fn express_behind_local_takes_about_its_time() {
    use super::super::tests::line;
    let (mut w, n, q) = twenty_km();
    let local = line(&mut w, &n, [10.0, 4.0, 0.0]);
    let express = line(&mut w, &[n[1], n[20]], [6.0, 2.0, 2.0]);
    let own = line(&mut w, &q, [6.0, 2.0, 2.0]);
    same_as_global(&w, "express and local");
    let dur = |w: &TrackWorld, l: u32, lev: usize| w.svc.lines[l as usize].runs[0].prof[lev].duration;
    let (lo, ex, free) = (dur(&w, local, 0), dur(&w, express, 0), dur(&w, own, 0));
    eprintln!("high: local {:.0} s, express {:.0} s (free {:.0} s), own track {:.0} s", lo, ex, w.svc.lines[express as usize].runs[0].free.duration, free);
    assert!(ex > lo - 300.0 && ex < lo, "the express follows the local: {ex} against {lo}");
    assert!((free - w.svc.lines[own as usize].runs[0].free.duration).abs() < 30.0, "own track: no loss");
    assert!(!w.svc.cap.res.iter().zip(&w.svc.cap.tag).any(|(_, t)| matches!(t, Tag::Follow { line } if *line == own)));
    assert!(w.svc.cap.res.iter().zip(&w.svc.cap.tag).all(|(_, t)| !matches!(t, Tag::Follow { line } if *line == local)), "the local is never behind the express");
    // T-2018: the loss is slower running over the whole stretch: no stand between its stops, none
    // of it at the first stop
    let run = &w.svc.lines[express as usize].runs[0];
    eprintln!("holds {:?}", run.holds[0].iter().map(|h| (h.s.round(), h.delay.round(), h.span.round())).collect::<Vec<_>>());
    assert_eq!(run.holds[0].iter().filter(|h| h.span > 0.0).count(), 1, "one spread hold");
    assert_eq!(run.stop_holds[0][0], 0.0);
    never_stands_between_stops(run, 0);
    // at medium the locals run every 15 minutes: some trips get through first, so it loses less
    let (lo1, ex1) = (dur(&w, local, MEDIUM), dur(&w, express, MEDIUM));
    assert!(ex1 < ex - 60.0 && ex1 < lo1, "medium: express {ex1}, high {ex}");
    // at low no local runs: no loss
    assert!((dur(&w, express, LOW) - w.svc.lines[express as usize].runs[0].free.duration).abs() < 1.0);
    // the panel's split names the local
    let r = (0..w.svc.cap.res.len()).find(|&r| matches!(w.svc.cap.tag[r], Tag::Follow { line } if line == express)).unwrap();
    assert_eq!(w.svc.cap.follow_leader(&w.net, r, 0), Some(local));
    assert_eq!(w.svc.cap.wire_kind(r), 11);
    // the local's schedule moves the express; removing the local frees it
    crate::track::tests::set_rate(&mut w, local, [4.0, 4.0, 0.0]);
    same_as_global(&w, "fewer locals");
    assert!(dur(&w, express, 0) < ex - 60.0);
    w.apply(Op::Line { id: local, data: None }).unwrap();
    same_as_global(&w, "no local");
    assert!((dur(&w, express, 0) - w.svc.lines[express as usize].runs[0].free.duration).abs() < 1.0);
    w.undo().unwrap().unwrap();
    same_as_global(&w, "local back");
}

/// T-2018: a run's profile at `lev` stands still only at its stops, and keeps moving everywhere
/// between them (sampled every 5 s).
fn never_stands_between_stops(run: &super::super::service::Run, lev: usize) {
    use super::super::profile::state_at;
    let p = &run.prof[lev];
    let mut t = 0.0;
    while t < p.duration {
        let (s, v) = state_at(&p.phases, t);
        let at_stop = run.stop_s.iter().any(|&x| (x - s).abs() < 5.0);
        assert!(v > 0.01 || at_stop, "stands at {s:.0} m, t {t:.0} s, between stops {:?}", run.stop_s);
        t += 5.0;
    }
}

/// T-2419: an express that turns where the local turns is timetabled just ahead of a local: with a
/// local every 15 minutes it gains more than the gap and catches the local ahead, losing its gain
/// less the gap; with one an hour it gets through. It leaves a little before a local. Both are set
/// by headway, so they run these rates (one train each would run a local every 70 minutes and an
/// express every 28).
#[test]
fn express_on_the_locals_path_leaves_just_ahead_of_it() {
    use super::super::tests::headway_line;
    let (mut w, n, _) = twenty_km();
    super::super::tests::terminals_at_dead_ends(&mut w);
    let local = headway_line(&mut w, &n, [4.0, 1.0, 0.0]);
    let express = headway_line(&mut w, &[n[0], n[20]], [2.0, 1.0, 1.0]);
    same_as_global(&w, "same path");
    let dur = |w: &TrackWorld, l: u32, lev: usize| w.svc.lines[l as usize].runs[0].prof[lev].duration;
    let free = |w: &TrackWorld, l: u32| w.svc.lines[l as usize].runs[0].free.duration;
    let gain = free(&w, local) - free(&w, express);
    for lev in [HIGH, MEDIUM] {
        eprintln!("level {lev}: local {:.0} s, express {:.0} s (free {:.0} s, gain {gain:.0} s); trains an hour {:.2} {:.2}", dur(&w, local, lev), dur(&w, express, lev), free(&w, express), w.net.line_tph[local as usize][lev], w.net.line_tph[express as usize][lev]);
    }
    let lost = dur(&w, express, 0) - free(&w, express);
    assert!(lost > gain - 900.0 && lost < gain - 600.0, "a local every 15 minutes: the express loses its gain less the gap: {lost:.0} of {gain:.0} s");
    assert!(dur(&w, express, MEDIUM) - free(&w, express) < 60.0, "a local an hour: the express gets through");
    assert!((dur(&w, express, LOW) - free(&w, express)).abs() < 1.0, "no local at low");
    // T-2018: it runs the whole way at a lowered speed, never standing between its two stops
    for r in 0..2 {
        never_stands_between_stops(&w.svc.lines[express as usize].runs[r], 0);
    }
    // its departures a little before a local's
    let deps = |l: u32| {
        let mut out = vec![];
        let t0 = 86400.0 + 8.0 * 3600.0;
        w.svc.run_deps(&w.net, l as usize, 0, t0, t0 + 3600.0, &mut out);
        out.iter().map(|t| t.dep).collect::<Vec<f64>>()
    };
    let (dl, dx) = (deps(local), deps(express));
    for x in &dx {
        let before = dl.iter().map(|l| l - x).filter(|d| *d > 0.0).fold(f64::INFINITY, f64::min);
        let after = dl.iter().map(|l| x - l).filter(|d| *d > 0.0).fold(f64::INFINITY, f64::min);
        assert!(before.min(after) < 300.0, "an express leaves {before:.0} s before / {after:.0} s after a local: {dl:?} {dx:?}");
    }
}

/// T-2419 (Anita, 2026-11-04: "you should not helpfully be able to put the 7 express and local on the
/// double same track in nyc"): an express and a local on one double track, 16 km with a station every
/// 800 m, the express at every fourth, both with trains for every 3 minutes (high) and every 4
/// (medium), no passing tracks: the express loses most of what it would gain, and the track is as
/// full as two lines sharing it make it (both are held by it at high, about 15 and 13 an hour).
#[test]
fn seven_express_and_local_on_one_double_track() {
    use super::super::tests::{edge, line, node, set_rate, station, terminals_at_dead_ends, world};
    let mut w = world();
    let n: Vec<u32> = (0..=20).map(|k| node(&mut w, k as f64 * 800.0, 0.0, 0)).collect();
    for k in 0..20 { edge(&mut w, n[k], n[k + 1], &[], 0).unwrap(); }
    for &x in &n { station(&mut w, x, 200); }
    // the ends turn on both platforms (T-2986): one platform turns 15 trains an hour, too few for both
    terminals_at_dead_ends(&mut w);
    let local = line(&mut w, &n, [20.0, 15.0, 0.0]);
    let stops: Vec<u32> = n.iter().step_by(4).copied().collect();
    let express = line(&mut w, &stops, [20.0, 15.0, 0.0]);
    // trains for 20 and 15 an hour on the round trips the two lines give each other
    for l in [local, express] { set_rate(&mut w, l, [20.0, 15.0, 0.0]); }
    same_as_global(&w, "the 7");
    let run = |l: u32| &w.svc.lines[l as usize].runs[0];
    let gain = run(local).free.duration - run(express).free.duration;
    let rho = |lev: usize| (0..w.svc.cap.res.len()).filter(|&r| w.svc.cap.res[r].kind == ResKind::Section).map(|r| w.svc.cap.rho[r][lev]).fold(0.0, f64::max);
    for lev in [HIGH, MEDIUM] {
        let lost = run(express).prof[lev].duration - run(express).free.duration;
        let cap = &w.svc.cap;
        let behind = (0..cap.res.len()).filter(|&r| cap.wire_kind(r) == 11 && cap.users_of(r).iter().any(|u| u.owner && u.line == express && u.run == 0)).map(|r| cap.delay[r][lev]).fold(0.0, f64::max);
        eprintln!(
            "level {lev}: local {:.0} s ({:.0} free), express {:.0} s ({:.0} free), gain {gain:.0} s, lost {lost:.0} s of which behind the local {behind:.0} s; trains an hour {:?} {:?}; fullest track {:.0}%",
            run(local).prof[lev].duration, run(local).free.duration, run(express).prof[lev].duration, run(express).free.duration,
            w.net.line_tph[local as usize][lev], w.net.line_tph[express as usize][lev], 100.0 * rho(lev)
        );
        assert!(behind > 0.75 * gain, "level {lev}: the express keeps under a quarter of its gain: behind the local {behind:.0} of {gain:.0} s");
        assert!(rho(lev) > 0.8, "level {lev}: the shared track is busy: {:.2}", rho(lev));
    }
}

/// T-1924: a high-speed train behind ordinary trains on high-speed track loses time too.
#[test]
fn high_speed_behind_ordinary_trains() {
    use super::super::tests::{line, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 60000.0, 0.0, 0);
    let id = w.net.alloc_edge();
    w.apply(Op::Edge { id, data: Some(super::super::net::EdgeData { a, b, tracks: Tracks::new(2), pis: vec![], built: true, off: false, thru: vec![], kind: TrackKind::HighSpeed, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) }).unwrap();
    station(&mut w, a, 200);
    station(&mut w, b, 200);
    let slow = line(&mut w, &[a, b], [8.0, 0.0, 0.0]);
    let fast = line(&mut w, &[a, b], [4.0, 0.0, 0.0]);
    let mut d = w.net.line_data(fast).unwrap();
    d.fast = true;
    w.apply(Op::Line { id: fast, data: Some(d) }).unwrap();
    same_as_global(&w, "high speed");
    let run = &w.svc.lines[fast as usize].runs[0];
    let slow_run = &w.svc.lines[slow as usize].runs[0];
    eprintln!("high speed {:.0} s (free {:.0} s), ordinary {:.0} s", run.prof[0].duration, run.free.duration, slow_run.prof[0].duration);
    assert!(run.free.duration < slow_run.free.duration - 500.0);
    assert!(run.prof[0].duration > run.free.duration + 300.0, "it is held behind the ordinary trains");
    // timetabled just ahead of an ordinary train every 7.5 minutes (T-2419), it catches the one ahead
    // and keeps only the gap of what it would gain
    assert!(run.prof[0].duration < slow_run.prof[0].duration - 60.0, "it keeps some of its gain");
}

/// T-4875: a flat crossing holds one resource per track and direction, as two pieces side by side do: two lines
/// eastbound on separate tracks of one four-track piece each hold the crossing of a double across it alone, and the
/// double's own direction still holds one resource, loaded by both.
#[test]
fn a_flat_crossing_is_held_per_track_on_a_wide_piece() {
    use super::super::compile::{WAY_AB, WAY_BA};
    use super::super::net::{entry, path_dir, path_edge, Join};
    use super::super::tests::{edge, node, station, world};
    use super::super::tracks::TrackRec;
    let mut w = world();
    let (s1, a, b, s2) = (node(&mut w, -1000.0, 0.0, 0), node(&mut w, 0.0, 0.0, 0), node(&mut w, 4000.0, 0.0, 0), node(&mut w, 5000.0, 0.0, 0));
    let (c, d) = (node(&mut w, 2000.0, -2000.0, 0), node(&mut w, 2000.0, 2000.0, 0));
    edge(&mut w, s1, a, &[], 0).unwrap();
    edge(&mut w, b, s2, &[], 0).unwrap();
    let wide = edge(&mut w, a, b, &[], 0).unwrap();
    let cross = edge(&mut w, c, d, &[], 0).unwrap();
    let mut data = w.net.edge_data(wide).unwrap();
    data.tracks = Tracks::from_recs((0..4).map(|s| TrackRec { key: s as u8, way: [WAY_AB, WAY_AB, WAY_BA, WAY_BA][s], partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: true, off: None }).collect());
    w.apply(Op::Edge { id: wide, data: Some(data) }).unwrap();
    for n in [s1, s2, c, d] {
        station(&mut w, n, 200);
    }
    // e0 lays the turnbacks at s1 and s2 and runs on wide's first east/west pair (keys 0/2); e1 copies its cycle
    // onto wide's second east/west pair (keys 1/3).
    let e0 = super::super::tests::line(&mut w, &[s1, s2], [2.0, 2.0, 2.0]);
    let mut ld0 = w.net.line_data(e0).unwrap();
    let mut bk0 = w.net.back_path(e0).unwrap();
    let wide_keys = |p: &mut [super::super::net::PathEntry], east_k: u8, west_k: u8| {
        for e in p.iter_mut().filter(|e| path_edge(**e) == wide) {
            let d = path_dir(*e);
            *e = entry(wide, if d == 0 { east_k } else { west_k }, d);
        }
    };
    wide_keys(&mut ld0.path, 0, 2);
    wide_keys(&mut bk0, 0, 2);
    w.apply(Op::Batch(vec![
        Op::Line { id: e0, data: Some(ld0.clone()) },
        Op::Back { id: e0, back: Some(super::super::net::RoutedBack { stops: vec![s2, s1], path: bk0.clone() }) },
    ])).unwrap();
    let e1 = w.net.alloc_line();
    let mut ld1 = ld0;
    let mut bk1 = bk0;
    wide_keys(&mut ld1.path, 1, 3);
    wide_keys(&mut bk1, 1, 3);
    w.apply(Op::Batch(vec![
        Op::Line { id: e1, data: Some(ld1) },
        Op::Back { id: e1, back: Some(super::super::net::RoutedBack { stops: vec![s2, s1], path: bk1 }) },
    ])).unwrap();
    let north = super::super::tests::line(&mut w, &[c, d], [6.0, 6.0, 6.0]);
    let cap = &w.svc.cap;
    let held = |edge: u32| -> Vec<Vec<u32>> {
        let mut v: Vec<Vec<u32>> = (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Crossing && cap.res[r].edge == edge)
            .map(|r| cap.users_of(r).iter().filter(|u| u.owner).map(|u| u.line).collect()).collect();
        v.sort();
        v
    };
    let mut east_held = held(wide);
    east_held.retain(|u| u.iter().any(|&l| l == e0 || l == e1));
    assert!(east_held.contains(&vec![e0]) && east_held.contains(&vec![e1]), "{east_held:?}");
    assert!(!east_held.iter().any(|u| u.len() > 1), "one track each: {east_held:?}");
    let cross_edge = w.net.crossings.iter().find_map(|x| {
        if x.e1 == wide { Some(x.e2) } else if x.e2 == wide { Some(x.e1) } else { None }
    }).unwrap_or(cross);
    let cross_held = held(cross_edge);
    assert_eq!(cross_held.len(), 2, "the double's two directions: {cross_held:?}");
    assert!(cross_held.iter().all(|u| u == &vec![north]));
    same_as_global(&w, "wide crossing");
}

/// T-5511: on a junction-free two-way single-track line, settling any count in `1..=cap` never leaves `rho > 1`
/// from `f64 -> f32` upward rounding, while at `cap` the stretch still reaches `FULL_RHO` (so `held` fires) and a
/// genuinely over-capacity fixed rate still trips `rho > 1`.
#[test]
fn single_track_counts_never_exceed_unit_rho_after_fill() {
    use super::super::tests::{edge, line, node, station, world};
    for len in [2000.0_f64, 3500.0] {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, len, 0.0, 0);
        let e = edge(&mut w, a, b, &[], 0).unwrap();
        let mut d = w.net.edge_data(e).unwrap();
        d.tracks = Tracks::new(1);
        w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
        station(&mut w, a, 200);
        station(&mut w, b, 200);
        let l = line(&mut w, &[a, b], [2.0, 0.0, 0.0]);
        let r = w.svc.cap.res.iter().position(|r| r.kind == ResKind::SingleTrack).expect("a single-track stretch");
        let lim = w.svc.cap.line_limits_lone(&w.net, false)[l as usize][HIGH].0;
        let rt = w.svc.lines[l as usize].round_trip[HIGH];
        let cap_n = ((rt * lim / 3600.0).floor() as u32 + 2).max(3);
        for n in 1..=cap_n {
            set_counts(&mut w, l, [n, 0, 0]);
            let cap = &w.svc.cap;
            let rho = cap.rho[r][HIGH];
            assert!(rho <= 1.0 + 1e-12, "len {len} n={n}: rho {rho} > 1");
            if rho > 0.0 {
                let trains = cap.trains(&w.net, r, HIGH);
                assert!(trains <= trains / rho + 1e-9, "len {len} n={n}: trains {trains} > ceil {}", trains / rho);
            }
            if n == cap_n {
                assert!(rho >= FULL_RHO, "len {len} n={n}: expected full stretch, got rho {rho}");
            }
        }
        // Genuine over-capacity (unsettled fixed rate above the stretch limit) still trips rho > 1.
        let mut ld = w.net.line_data(l).unwrap();
        ld.trains = None;
        let mut tph = w.net.line_tph[l as usize];
        tph[HIGH] = (lim * 1.25) as f32;
        ld.tph = slots_to_rows(tph);
        w.apply(Op::Line { id: l, data: Some(ld) }).unwrap();
        assert!(w.svc.cap.rho[r][HIGH] > 1.1, "len {len}: genuine overload must exceed 1.0");
    }
}

/// T-5511: a rate cut by `Capacity::fill` and stored as `f32` (as `world/settle.rs` does) never rounds upward past
/// `rho = 1.0 + 1e-9` (which previously tripped `own_over`).
#[test]
fn fill_cut_rate_cast_to_f32_does_not_overshoot_capacity() {
    use super::super::tests::{edge, line, node, station, world};
    for len in [1700.0_f64, 2000.0, 2300.0, 2700.0, 3100.0, 3500.0] {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, len, 0.0, 0);
        let e = edge(&mut w, a, b, &[], 0).unwrap();
        let mut d = w.net.edge_data(e).unwrap();
        d.tracks = Tracks::new(1);
        w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
        station(&mut w, a, 200);
        station(&mut w, b, 200);
        let l = line(&mut w, &[a, b], [2.0, 0.0, 0.0]);
        set_counts(&mut w, l, [2, 0, 0]);
        let r = w.svc.cap.res.iter().position(|r| r.kind == ResKind::SingleTrack).expect("a single-track stretch");
        let got = w.svc.cap.fill(&w.net, &[(l, 40.0)], HIGH);
        w.net.line_tph[l as usize][HIGH] = got[0] as f32;
        solve(&mut w.svc.cap, &w.net);
        assert!(w.svc.cap.rho[r][HIGH] <= 1.0 + 1e-12, "len {len}: rho {} after f32 store", w.svc.cap.rho[r][HIGH]);
        assert!(w.svc.cap.rho[r][HIGH] >= FULL_RHO, "len {len}: rho {} fell below FULL_RHO", w.svc.cap.rho[r][HIGH]);
    }
}
