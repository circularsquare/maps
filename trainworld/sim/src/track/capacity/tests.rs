use crate::track::wasm::test_util::{lay_piece, place_of, set_terminal};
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

/// T-2231: every line's figures on the real save (artifacts/trainworld/saves/T-007-real-nyc.save), on synthetic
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
    use super::super::tests::{edge_with, line, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 3000.0, 0.0, 0);
    let c = node(&mut w, 6000.0, 0.0, 0);
    for (x, y) in [(a, b), (b, c)] {
        edge_with(&mut w, x, y, &[], 0, Tracks::new(if single { 1 } else { 2 }), true).unwrap();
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

/// T-5800: without a terminal a short turn stands on the platform it arrives at, which the through line shares:
/// only the turning line is on the Terminus, paying `CROSS_TURN_S` once per turn; through trains never load or wait on it.
#[test]
fn a_short_turn_at_a_through_station_shares_its_arrival_platform_and_crosses_nothing() {
    let (mut w, b, through, short) = turnback_fixture(false, false);
    let (r, occ) = turn_pool(&w, b);
    let cap = &w.svc.cap;
    assert_eq!(occ, 180.0 + TERMINUS_MARGIN_S + CROSS_TURN_S, "one platform plus crossing charge without a terminal");
    assert_eq!(cap.users_of(r).len(), 1, "owners only: {:?}", cap.users_of(r));
    assert!(cap.users_of(r)[0].owner && cap.users_of(r)[0].line == short, "turnaround counted once per train");
    let rate = w.net.line_tph[short as usize][HIGH] as f64;
    assert!((cap.rho[r][0] - rate * occ / 3600.0).abs() < 1e-12);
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
    assert_eq!(occ, 180.0 + TERMINUS_MARGIN_S + CROSS_TURN_S);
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
    use super::super::tests::{line, node, single, station, world};
    assert_eq!(SINGLE_TRACK_MARGIN_S, 120.0);
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 2000.0, 0.0, 0);
    single(&mut w, a, b, &[], 0).unwrap();
    station(&mut w, a, 200);
    station(&mut w, b, 200);
    let only = line(&mut w, &[a, b], [5.0, 0.0, 0.0]);
    // two trains, so the lone-train allowance does not apply
    set_counts(&mut w, only, [2, 0, 0]);
    let cap = &w.svc.cap;
    let r = cap.res.iter().position(|r| r.kind == ResKind::SingleTrack).expect("a single-track stretch");
    assert_eq!(cap.display_kind(&w.net, r), 1);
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
    use super::super::tests::{line, node, single, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 2000.0, 0.0, 0);
    single(&mut w, a, b, &[], 0).unwrap();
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
    use super::super::tests::{edge, line, node, single, station, world};
    // 30 km of double track, then 2 km of single track to the end: two and three trains fit
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let c = node(&mut w, 30000.0, 0.0, 0);
    let b = node(&mut w, 32000.0, 0.0, 0);
    edge(&mut w, a, c, &[], 0).unwrap();
    single(&mut w, c, b, &[], 0).unwrap();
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

/// T-7557: a run that comes back over a stretch later holds it for each pass, not for the time between. The first line
/// goes A - single - Q - B, turns back and ends at P, over the single track again 60 km later; the second goes on from M
/// to B twice, so it loads that track twice, and the track before M once.
#[test]
fn a_run_holds_a_stretch_for_each_pass() {
    use super::super::tests::{edge, line, node, single, station, world};
    let mut w = world();
    let [a, p, q, m, b] = [0.0, 10_000.0, 12_000.0, 27_000.0, 42_000.0].map(|x| node(&mut w, x, 0.0, 0));
    edge(&mut w, a, p, &[], 0).unwrap();
    single(&mut w, p, q, &[], 0).unwrap();
    edge(&mut w, q, m, &[], 0).unwrap();
    edge(&mut w, m, b, &[], 0).unwrap();
    for n in [a, p, q, m, b] {
        station(&mut w, n, 200);
    }
    let l = line(&mut w, &[a, q, b, q, p], [1.0, 0.0, 0.0]);
    assert!(w.net.check_line(l).is_ok() && w.svc.lines[l as usize].running);
    let cap = &w.svc.cap;
    let r = cap.res.iter().position(|r| r.kind == ResKind::SingleTrack).expect("a single-track stretch");
    let us: Vec<_> = cap.users_of(r).iter().map(|u| (u.run, u.occ)).collect();
    assert_eq!(us.iter().map(|u| u.0).collect::<Vec<_>>(), [0, 0, 1, 1], "two passes a run");
    assert!(us.iter().all(|u| (SINGLE_TRACK_MARGIN_S + 30.0..400.0).contains(&u.1)), "each held for its own 2 km: {us:?}");
    let tph = w.net.line_tph[l as usize][HIGH] as f64;
    assert!(tph > 0.0 && (cap.trains(&w.net, r, HIGH) - 4.0 * tph).abs() < 1e-9, "the trains shown count each pass, as the load does");
    let twice = line(&mut w, &[a, b, m, b], [1.0, 0.0, 0.0]);
    assert!(w.net.check_line(twice).is_ok() && w.svc.lines[twice as usize].running);
    same_as_global(&w, "two lines over it");
    let cap = &w.svc.cap;
    let mut most = 0;
    for r in (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Section) {
        let Tag::Section { first, count } = cap.tag[r] else { continue };
        for run in 0..2u8 {
            let users = cap.users_of(r).iter().filter(|u| (u.line, u.run) == (twice, run)).count();
            most = most.max(users);
            for &k in &cap.keys[first as usize..(first + count) as usize] {
                let took = |way: u32| w.svc.lines[twice as usize].runs[run as usize].segs.iter().filter(|&&p| key_of(p) == k && p.dir() == way && !turn_holds(&w.net, p)).count();
                assert_eq!(users, took(0).max(took(1)), "run {run}: every track of a section is passed as often as it is counted");
            }
        }
    }
    assert_eq!(most, 2, "M - B is passed twice one way");
}

/// T-7557: a track section carries on past a passing station, and a train passes it once however many such stations it has.
#[test]
fn a_section_past_passing_stations_is_one_pass() {
    use super::super::overtake::tests::{set_passing, shinkansen};
    let (mut w, n, local, _) = shinkansen();
    set_passing(&mut w, &n[1..6], true);
    let cap = &w.svc.cap;
    let segs = &w.svc.lines[local as usize].runs[0].segs;
    let mut past = 0;
    for r in (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Section) {
        let us: Vec<_> = cap.users_of(r).iter().map(|u| (u.line, u.run)).collect();
        assert!((1..us.len()).all(|i| !us[..i].contains(&us[i])), "{us:?}");
        if let Tag::Section { first, count } = cap.tag[r] {
            let ks = &cap.keys[first as usize..(first + count) as usize];
            let on: Vec<usize> = (0..segs.len()).filter(|&i| ks.contains(&key_of(segs[i]))).collect();
            past += on.windows(2).filter(|x| x[1] > x[0] + 1).count();
        }
    }
    assert!(past > 0, "the local leaves a section for its platform track and comes back to it");
}

/// T-3526: a shuttle on one stretch of single track goes from one train (no margin, T-3201) to two;
/// the lone rate is past what two trains may run, so the second train's coming must cut the rate to
/// the stretch rather than leave it over full with the line counted as held.
#[test]
fn a_second_train_on_a_lone_shuttle_cuts_it_to_the_stretch() {
    use super::super::tests::{line, node, single, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 5000.0, 0.0, 0);
    single(&mut w, a, b, &[], 0).unwrap();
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

/// T-7499: a lone train's missing margin goes by the trains of the day asked for: a shuttle's weekend limit is its weekend
/// trains'.
#[test]
fn a_shuttles_weekend_limit_goes_by_its_weekend_trains() {
    use super::super::net::Weekend;
    use super::super::tests::{line, node, single, station, world};
    for (week, rest) in [(2u32, 1u32), (1, 2)] {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, 5000.0, 0.0, 0);
        single(&mut w, a, b, &[], 0).unwrap();
        station(&mut w, a, 200);
        station(&mut w, b, 200);
        let l = line(&mut w, &[a, b], [2.0, 0.0, 0.0]);
        let tph = slots_to_rows(w.net.line_tph[l as usize]);
        w.apply(Op::TrainCounts { id: l, trains: Some([week, 0, 0]), tph }).unwrap();
        w.apply(Op::Weekend { id: l, weekend: Weekend { counts: Some([rest, 0, 0]), ..Weekend::default() } }).unwrap();
        let r = w.svc.cap.res.iter().position(|r| r.kind == ResKind::SingleTrack).expect("a single-track stretch");
        let limit = |margin: f64| 3600.0 / w.svc.cap.users_of(r).iter().map(|u| u.occ - margin).sum::<f64>();
        let (lone, two) = (limit(SINGLE_TRACK_MARGIN_S), limit(0.0));
        let got = w.weekend_limits(true)[l as usize][0].0;
        assert!((got - if rest == 1 { lone } else { two }).abs() < 1e-6, "{rest} on weekends: {got} an hour, lone {lone}, two {two}");
    }
}

/// A line ending at a dead end and at a through station pools turns alike (T-3107), with `CROSS_TURN_S` added at a
/// through station where another line uses the turn's platform track (T-5800).
#[test]
fn a_dead_end_and_a_through_station_turn_alike() {
    let (mut w, b, _, _) = turnback_fixture(false, false);
    let a = (0..w.net.node_count() as u32).find(|&n| w.net.node_ports[n as usize].n == 1 && w.net.station_data(n).is_some()).unwrap();
    let limit = |w: &TrackWorld, n: u32| 3600.0 / turn_pool(w, n).1;
    let plain_b = 3600.0 / (180.0 + TERMINUS_MARGIN_S + CROSS_TURN_S);
    let term_b = 3600.0 / ((180.0 + TERMINUS_MARGIN_S) / 2.0 + CROSS_TURN_S);
    // the fixture gives the dead ends a terminal
    assert_eq!((limit(&w, a), limit(&w, b)), (30.0, plain_b));
    set_terminal(&mut w, a, false);
    same_as_global(&w, "dead end without a terminal");
    assert_eq!(limit(&w, a), 15.0);
    set_terminal(&mut w, b, true);
    same_as_global(&w, "through station with a terminal");
    assert_eq!(limit(&w, b), term_b);
    for _ in 0..2 { w.undo().unwrap().unwrap(); }
    same_as_global(&w, "terminals back");
    assert_eq!((limit(&w, a), limit(&w, b)), (30.0, plain_b));
    // single track: one platform, with a terminal or without
    let (mut w, b, _, _) = turnback_fixture(true, false);
    set_terminal(&mut w, b, true);
    assert_eq!(turn_pool(&w, b).1, 180.0 + TERMINUS_MARGIN_S + CROSS_TURN_S);
}

/// E7, T-5800: a line turning on its own turnback crossovers runs 15 an hour at plain ends and 30 at Terminals:
/// short stub wrong-way legs leave track sections, so the Terminus alone sets the turn's limit.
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
    let both_runs_in_section = |w: &TrackWorld| {
        let cap = &w.svc.cap;
        (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Section && cap.users_of(r).iter().filter(|u| u.line == l).count() == 2).count()
    };
    let turns = |w: &TrackWorld| [a, b].map(|n| 3600.0 / turn_pool(w, n).1);
    let line_limit = |w: &TrackWorld| w.svc.cap.line_limits_lone(&w.net, false)[l as usize][HIGH].0;
    assert_eq!(both_runs_in_section(&w), 0, "short stub wrong-way legs are not in track sections");
    assert_eq!(turns(&w), [15.0, 15.0]);
    assert!((line_limit(&w) - 15.0).abs() < 1e-9, "plain ends: {}", line_limit(&w));
    for n in [a, b] { set_terminal(&mut w, n, true); }
    same_as_global(&w, "terminals");
    assert_eq!(both_runs_in_section(&w), 0);
    assert_eq!(turns(&w), [30.0, 30.0]);
    assert!(line_limit(&w) > 25.0, "only the plain track between caps it now: {}", line_limit(&w));
    w.undo().unwrap().unwrap();
    same_as_global(&w, "one terminal undone");
    assert!((line_limit(&w) - 15.0).abs() < 1e-9, "one plain end: {}", line_limit(&w));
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
    w.apply(lay_piece(&w.net, id, super::super::net::EdgeData { a: b, b: c, tracks: Tracks::new(2), pis: vec![], ramps: vec![], built: false, off: false, kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() })).unwrap();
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
    let cap = &w.svc.cap;
    let r = cap.res.iter().enumerate().find(|(r, x)| x.node == b && x.kind == ResKind::Terminus && cap.wire_kind(*r) == 3).unwrap().0;
    assert_eq!(cap.res.iter().enumerate().filter(|(r, x)| x.node == b && x.kind == ResKind::Terminus && cap.wire_kind(*r) != 3).count(), 0, "no other turning kind");
    assert!(cap.delay[r][0] > 0.0, "16 an hour on one platform are over");
    for id in [short, opposite] { assert!(cap.users_of(r).iter().any(|u| u.line == id && u.owner)); }
    same_as_global(&w, "opposite reversals");
}

#[test]
fn double_track_blueprint_cannot_double_single_track_terminal_capacity() {
    use super::super::tests::{line, node, single, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0); let b = node(&mut w, 3000.0, 0.0, 0);
    single(&mut w, a, b, &[], 0).unwrap();
    station(&mut w, a, 200); station(&mut w, b, 200); line(&mut w, &[a,b], [8.0,4.0,2.0]);
    let c = node(&mut w, 6000.0, 0.0, 0); let extension = w.net.alloc_edge();
    w.apply(lay_piece(&w.net, extension, super::super::net::EdgeData { a:b,b:c,tracks: Tracks::new(2),pis: vec![], ramps: vec![], built:false,off:false,kind: crate::track::params::TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() })).unwrap();
    assert_eq!(w.net.node_tracks(b), 1, "the station stays on its single home piece beside the proposed double track");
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
            lay_piece(&w.net, e, d)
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
            w.net.split_op(e, s).2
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
            // (as Add track and Remove track do it, each kept track where it lies)
            let rh = n.right_hand;
            d.tracks = if d.tracks.n() == 1 { d.tracks.widened(0, 1, n, e) } else { d.tracks.without(&[d.tracks.recs()[1].key], rh, n.side_near(e)) };
            // T-6583: Narrowing materializes a retained offset.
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
        if w.net.line_trains[l].is_some() { g.lines.make_mut(l).trains = w.net.slot_trains(l); }
    }
    let (a, b) = (w.svc.cap.canonical(), g.cap.canonical());
    assert_eq!(a.len(), b.len(), "{what}: resource count");
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x, y, "{what}: resource");
    }
    for (l, (x, y)) in w.svc.lines.iter().zip(g.lines.iter()).enumerate() {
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
    holds_ignore_resource_order();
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
        cap.each_limit(&w.net, w.net.schedule(), true, |ll, lev, most, rr| if ll == l && rr == r && lev == HIGH { at = most });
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
    let d = w.net.odd_stand(l, |s| s.1 = 300.0);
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
    let got = partway_limits(&w);
    assert_eq!(got.len(), 1, "E30: partway reversal at a Terminal stays on 1 platform (10/h): {got:?}");
    assert_eq!((got[0].0, got[0].1), (l, t));
    assert!((got[0].2 - 10.0).abs() < 1e-9, "E30: partway reversal at a Terminal stays at 10/h: {got:?}");
}

/// T-1281, T-3107, T-5800: a terminal at a through station pools its turns over two platforms and pays `CROSS_TURN_S`
/// once per turn where another line runs through those platforms; through trains do not load the turn.
#[test]
fn a_terminal_at_a_through_station_doubles_its_turns() {
    let (mut w, b, through, short) = turnback_fixture(false, false);
    set_terminal(&mut w, b, true);
    same_as_global(&w, "terminal");
    let (r, occ) = turn_pool(&w, b);
    let cap = &w.svc.cap;
    let u = cap.users_of(r);
    let want = (180.0 + TERMINUS_MARGIN_S) / 2.0 + CROSS_TURN_S;
    assert_eq!(u.len(), 1, "owners only: {u:?}");
    assert!(u[0].owner && u[0].line == short && occ == want);
    let rate = w.net.line_tph[short as usize][HIGH] as f64;
    assert!((cap.rho[r][HIGH] - rate * want / 3600.0).abs() < 1e-12);
    let mut most = f64::NAN;
    cap.each_limit(&w.net, w.net.schedule(), false, |l, lev, m, rr| if rr == r && lev == HIGH && l == short { most = m });
    assert!((most - 3600.0 / want).abs() < 1e-9, "Terminal beside through line: {most}");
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
    assert_eq!(turn_pool(&w, b).1, 180.0 + TERMINUS_MARGIN_S + CROSS_TURN_S);
    w.undo().unwrap().unwrap();
    same_as_global(&w, "terminal undo");
}

/// T-3125 (Anita, 2026-11-10): a terminal pair turns at most 30 an hour even at a 2-minute turnaround.
#[test]
fn a_terminal_pair_at_a_two_minute_turnaround_turns_30_an_hour() {
    let (mut w, b, _, _) = turnback_fixture(false, false);
    let short = (0..w.net.line_count() as u32).filter(|&l| w.net.line_ok(l)).last().unwrap();
    let d = w.net.odd_stand(short, |s| s.1 = 120.0);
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
        let d = super::super::net::EdgeData { a: x, b: y, tracks: Tracks::new(2), pis: vec![], ramps: vec![], built: true, off: false, kind: super::super::params::TrackKind::StreetTram, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() };
        w.apply(lay_piece(&w.net, e, d)).unwrap();
    }
    for n in [a, b, c] { station(&mut w, n, 40); }
    let l = line(&mut w, &[a, b, c], [6.0, 0.0, 0.0]);
    let ld = w.net.odd_stand(l, |s| s.0 = 15.0);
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
    let d = w.net.odd_stand(short, |s| s.1 = 20.0);
    w.apply(Op::Line { id: short, data: Some(d) }).unwrap();
    let cap = &w.svc.cap;
    let dead = (0..cap.res.len()).find(|&r| cap.res[r].node != b && cap.res[r].kind == ResKind::Terminus && cap.users_of(r).iter().any(|u| u.line == short)).unwrap();
    assert_eq!(cap.users_of(dead).iter().find(|u| u.line == short).unwrap().occ, upgrades::POOLED_TURN_MIN_S / 2.0);
    assert_eq!(turn_pool(&w, b).1, upgrades::POOLED_TURN_MIN_S + CROSS_TURN_S);
    set_terminal(&mut w, b, true);
    assert_eq!(turn_pool(&w, b).1, upgrades::POOLED_TURN_MIN_S / 2.0 + CROSS_TURN_S);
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
        User { line: f, run: 0, owner: true, occ: 0.0, at: 100.0, stop: -1, end: 0.0 },
        User { line: s, run: 0, owner: false, occ: 990.0, at: 107.0, stop: -1, end: 0.0 },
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
    // The express follows the local right up to the last platform: without this crossover it can't turn off before it.
    let before_platform = {
        let net = &w.net;
        let x = |k: u32| net.node_x[k as usize];
        (0..net.edge_count() as u32)
            .find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && net.node_y[net.edge_a[e as usize] as usize].abs() < 1.0 && x(net.edge_a[e as usize]) > 19_000.0 && x(net.edge_a[e as usize]) < x(net.edge_b[e as usize]))
            .unwrap()
    };
    w.apply(Op::Edge { id: before_platform, data: None }).unwrap();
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
    let spreads: Vec<_> = run.holds[0].iter().filter(|h| h.span > 0.0).collect();
    assert_eq!(spreads.len(), 2, "following loss + outbound section delay: {spreads:?}");
    assert!((spreads[0].s - 163.0).abs() < 1.0 && (spreads[0].span - 18837.0).abs() < 1.0 && spreads[0].delay > 1000.0, "following loss hold: {:?}", spreads[0]);
    assert!(spreads[1].s > spreads[0].s && (spreads[1].s + spreads[1].span - 19000.0).abs() < 1.0 && spreads[1].delay < 20.0, "outbound section spread hold: {:?}", spreads[1]);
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

/// T-8651: an express that leaves the local's track where the local doesn't stop, and comes back to it, is followed anew
/// from there: each wait counts once, and a stop on track both use is no passing station. A stop right where the two come
/// to the same track again is one, and the stretch goes on there.
#[test]
fn t8651_one_stretch_per_pair_over_shared_track() {
    use super::super::overtake::tests::{set_passing, shinkansen};
    use crate::track::tests::{headway_line, terminals_at_dead_ends};
    use crate::track::wasm::test_util::{api_rich, ends, free, node_near, scenes::{piece_near, station_named}, tool_station};
    use crate::track::wasm::TrackApi;
    let mut a = api_rich();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(60_000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    // the express's own track, no station on it, then the local's passing siding
    for (x0, x1, y) in [(17_000.0, 17_600.0, -60.0), (28_000.0, 32_000.0, -400.0)] {
        let on_main = |x: f64| [2.0, piece_near(&a, x, 0.0) as f64, x, 0.0, 0.0];
        let (route, d) = (ends(on_main(x0), on_main(x1)), 0.3 * (x1 - x0));
        assert_eq!(a.add_route(&route, &[x0 + d, y, 0.0, 0.0, x1 - d, y, 0.0, 0.0], 2, false), 0, "{}", a.issue_text());
    }
    // (two stations each side of the express's own track, in the reach of a passing siding)
    let places = [(0.0, 0.0), (10_000.0, 0.0), (14_000.0, 0.0), (15_000.0, 0.0), (20_000.0, 0.0), (21_000.0, 0.0), (30_000.0, -400.0), (40_000.0, 0.0), (50_000.0, 0.0), (60_000.0, 0.0)];
    for (x, y) in places {
        if x == 0.0 || x == 60_000.0 {
            let n = node_near(&a, x, y);
            tool_station(&mut a, n, 200, &format!("S{x}"));
        } else {
            let e = piece_near(&a, x, y);
            assert_eq!(a.add_station(2, e, x, y, 200, format!("S{x}")), 0, "{}", a.issue_text());
        }
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let stops = places.map(|(x, _)| station_named(&a, &format!("S{x}")));
    let mut w = a.into_world();
    terminals_at_dead_ends(&mut w);
    let local = headway_line(&mut w, &stops, [6.0, 6.0, 0.0]);
    let express = headway_line(&mut w, &[stops[0], stops[9]], [10.0, 6.0, 0.0]);
    // both take the straight main line by themselves
    let mut a = TrackApi::of_world(w);
    a.set_cash(1e9);
    let own = piece_near(&a, 17_300.0, -60.0);
    for slot in 0..2 {
        assert_eq!(a.add_line_via(express, own, slot, 0.5), 0, "{}", a.issue_text());
    }
    a.settle_owed();
    let (cap, siding) = (&a.w.svc.cap, stops[6]);
    for r in 0..2 {
        assert!(a.w.svc.lines[express as usize].runs[r].segs.iter().any(|p| a.w.net.d_piece(p.edge()) == own), "run {r}: the express takes its own track");
        let waits: Vec<u32> = (0..cap.res.len())
            .filter(|&k| cap.wire_kind(k) == 13)
            .filter(|&k| matches!(cap.users_of(k), [s, f] if (s.line, s.run as usize, f.line) == (local, r, express)))
            .map(|k| cap.res[k].node)
            .collect();
        assert_eq!(waits, [siding], "run {r}: one wait, at the siding; stations {stops:?}");
    }
    // a stop right where the two use the same track again: the local's run is rewritten, past its stop it takes the
    // express's track at once
    let (mut w, n, local, express) = shinkansen();
    set_passing(&mut w, &[n[2]], true);
    let mut lines = w.svc.lines.clone();
    let fast = lines[express as usize].runs[0].clone();
    let slow = &mut lines.make_mut(local as usize).runs[0];
    let at = |nodes: &[u32]| nodes.iter().position(|&x| x == n[2]).unwrap();
    let (f, s) = (at(&fast.nodes), at(&slow.nodes));
    assert_ne!(slow.segs[s - 1], fast.segs[f - 1], "they come to the stop on separate tracks");
    let mut k = 0;
    while slow.segs[s + k] != fast.segs[f + k] {
        slow.segs[s + k] = fast.segs[f + k];
        k += 1;
    }
    let found = &stretches(&w.net, &lines, express)[0];
    let over: Vec<&Stretch> = found.iter().filter(|x| (x.line, x.run) == (local, 0) && x.i0 < f && f <= x.i1).collect();
    assert_eq!(over.len(), 1, "one stretch goes on over the stop: {:?}, the stop at {f}", found.iter().map(|x| (x.i0, x.i1)).collect::<Vec<_>>());
    let points = &over[0].plan.as_ref().expect("a passing station inside").points;
    assert_eq!(points.iter().filter(|p| p.passing).map(|p| p.node).collect::<Vec<_>>(), [n[2]]);
}

/// T-1924: a high-speed train behind ordinary trains on high-speed track loses time too.
#[test]
fn high_speed_behind_ordinary_trains() {
    use super::super::tests::{line, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 60000.0, 0.0, 0);
    let id = w.net.alloc_edge();
    w.apply(lay_piece(&w.net, id, super::super::net::EdgeData { a, b, tracks: Tracks::new(2), pis: vec![], ramps: vec![], built: true, off: false, kind: TrackKind::HighSpeed, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() })).unwrap();
    station(&mut w, a, 200);
    station(&mut w, b, 200);
    let slow = line(&mut w, &[a, b], [8.0, 0.0, 0.0]);
    let fast = line(&mut w, &[a, b], [4.0, 0.0, 0.0]);
    let mut d = w.net.line_data(fast).unwrap();
    d.pick = crate::track::params::TrainType::HighSpeed;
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
    use super::super::net::{path_edge, path_key, PathEntry};
    use super::super::tests::{line, station};
    use super::super::wasm::test_util::{api_rich, at_node, ends, free, node_near, scenes::piece_between};
    let mut api = api_rich();
    // Bridge the two doubles so each end of the quad fans onto a placed approach.
    let [[s1, a], [b, s2]] = [[-1000.0, 0.0], [4000.0, 5000.0]].map(|[from, to]| {
        assert_eq!(api.add_route(&ends(free(from, 0.0), free(to, 0.0)), &[], 2, false), 0, "{}", api.issue_text());
        [from, to].map(|x| node_near(&api, x, 0.0))
    });
    assert_eq!(api.add_route(&ends(at_node(&api, a), at_node(&api, b)), &[], 4, false), 0, "{}", api.issue_text());
    let wide = piece_between(&api, a, b);
    for p in [piece_between(&api, s1, a), piece_between(&api, b, s2)] {
        assert_eq!(api.set_tracks_way(&[p; 2], &[0, 1], &[WAY_AB, WAY_BA]), 0, "{}", api.issue_text());
    }
    assert_eq!(api.set_tracks_way(&[wide; 4], &[0, 1, 2, 3], &[WAY_AB, WAY_AB, WAY_BA, WAY_BA]), 0, "{}", api.issue_text());
    assert_eq!(api.add_route(&ends(free(2000.0, -2000.0), free(2000.0, 2000.0)), &[], 2, false), 0, "{}", api.issue_text());
    let [c, d] = [-2000.0, 2000.0].map(|y| node_near(&api, 2000.0, y));
    let cross = piece_between(&api, c, d);
    assert_eq!(api.construct_all(), 0, "{}", api.issue_text());
    for n in [s1, s2, c, d] {
        station(api.world_mut(), n, 200);
    }
    let [e0, e1] = [[0, 2], [1, 3]].map(|[east, west]| {
        let l = line(api.world_mut(), &[s1, s2], [2.0; 3]);
        for (run, slot) in [(0, east), (1, west)] {
            assert_eq!(api.put_via(l, wide, slot.into(), 0.5, None, Some(place_of(&api, l, run, 0)), false), 0, "{}", api.issue_text());
        }
        api.settle_owed();
        let key = |path: &[PathEntry]| path.iter().copied().find(|&p| path_edge(p) == wide).map(path_key);
        let net = &api.w.net;
        assert_eq!([key(net.line_path(l)), key(&net.back_path(l).unwrap())], [Some(east), Some(west)]);
        l
    });
    let mut w = api.into_world();
    let north = line(&mut w, &[c, d], [6.0; 3]);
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
    use super::super::tests::{line, node, single, station, world};
    for len in [2000.0_f64, 3500.0] {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, len, 0.0, 0);
        single(&mut w, a, b, &[], 0).unwrap();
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
/// `rho = 1.0 + 1e-9` (which previously tripped `own_over`). T-7877: the room goes to `base`, then `next`, then all who want more.
#[test]
fn fill_cut_rate_cast_to_f32_does_not_overshoot_capacity() {
    use super::super::tests::{line, node, single, station, world};
    for len in [1700.0_f64, 2000.0, 2300.0, 2700.0, 3100.0, 3500.0] {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, len, 0.0, 0);
        single(&mut w, a, b, &[], 0).unwrap();
        station(&mut w, a, 200);
        station(&mut w, b, 200);
        let l = line(&mut w, &[a, b], [2.0, 0.0, 0.0]);
        set_counts(&mut w, l, [2, 0, 0]);
        let r = w.svc.cap.res.iter().position(|r| r.kind == ResKind::SingleTrack).expect("a single-track stretch");
        let got = w.svc.cap.fill(&w.net, &[(l, 40.0)], &[], &[], &[], HIGH);
        w.net.line_tph[l as usize][HIGH] = got[0] as f32;
        solve(&mut w.svc.cap, &w.net);
        assert!(w.svc.cap.rho[r][HIGH] <= 1.0 + 1e-12, "len {len}: rho {} after f32 store", w.svc.cap.rho[r][HIGH]);
        assert!(w.svc.cap.rho[r][HIGH] >= FULL_RHO, "len {len}: rho {} fell below FULL_RHO", w.svc.cap.rho[r][HIGH]);
        let ids = [l; 3].map(|_| {
            let l = line(&mut w, &[a, b], [2.0, 0.0, 0.0]);
            set_counts(&mut w, l, [2, 0, 0]);
            l
        });
        w.net.line_tph[l as usize][HIGH] = 0.0;
        let room: f64 = w.svc.cap.fill(&w.net, &ids.map(|l| (l, 40.0)), &[], &[], &[], HIGH).iter().sum();
        // (what the three want, have a place for, ran before the edit moved them, and get, as shares of the room)
        for (want, base, next, gets) in [
            ([4.0, 4.0, 4.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]), // one line moved: it keeps what it ran
            ([4.0, 4.0, 4.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.25], [0.5, 1.0 / 3.0, 1.0 / 6.0]), // two that don't both fit
            ([0.5, 0.45, 4.0], [0.5, 0.0, 0.0], [0.0, 0.25, 0.0], [0.5, 0.25 + 0.2 * 0.25 / 4.2, 4.0 * 0.25 / 4.2]), // what is left goes by what each asks
        ] {
            let got = w.svc.cap.fill(&w.net, &[0, 1, 2].map(|i| (ids[i], want[i] * room)), &[], &base.map(|b| b * room), &next.map(|n| n * room), HIGH);
            for (got, share) in got.iter().zip(gets) {
                assert!((got - share * room).abs() < 1e-4 * room, "len {len}: {got} of {room}, not {share}");
            }
        }
        // two that ask the same get the same, though one's whole trains run 0.4% less
        for base in [&[][..], &[0.0; 2][..]] {
            let got = w.svc.cap.fill(&w.net, &[(ids[0], 4.0 * room), (ids[1], 3.984 * room)], &[4.0 * room; 2], base, &[], HIGH);
            assert!(got[0] == got[1] && (got[0] - 0.5 * room).abs() < 1e-4 * room, "len {len}: {got:?} of {room}");
        }
    }
}

/// T-5801: a train passing an occupied platform (or a circle line's first/last stop hold) waits wholly
/// before the platform's near end (`front <= span.0 - HOLD_MARGIN_M`), never half inside the station.
#[test]
fn passing_train_holds_before_platform() {
    use super::super::tests::{edge, line, node, station, world};
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let b = node(&mut w, 1500.0, 0.0, 0);
    let c = node(&mut w, 3000.0, 0.0, 0);
    edge(&mut w, a, b, &[], 0).unwrap();
    edge(&mut w, b, c, &[], 0).unwrap();
    station(&mut w, a, 200);
    station(&mut w, b, 200);
    station(&mut w, c, 200);
    let _local = line(&mut w, &[a, b, c], [12.0, 0.0, 0.0]);
    let express = line(&mut w, &[a, c], [12.0, 0.0, 0.0]);
    let ls = &w.svc.lines[express as usize];
    let run = &ls.runs[0];
    let kb = run.nodes.iter().position(|&n| n == b).expect("express passes B");
    // Dead-end spans at start and end of run
    let (a0, a1) = ls.platform_span(&w.net, 0, 0, ls.running).expect("dead-end start span at A");
    assert!(a0.abs() < 1e-6 && (a1 - 200.0).abs() < 1e-6, "A span ({a0}, {a1})");
    let k_last = run.nodes.len() - 1;
    let (c0, c1) = ls.platform_span(&w.net, 0, k_last, ls.running).expect("dead-end end span at C");
    assert!((c0 - (run.len - 200.0)).abs() < 1e-6 && (c1 - run.len).abs() < 1e-6, "C span ({c0}, {c1})");
    // Through-station span at B
    let (from, to) = ls.platform_span(&w.net, 0, kb, ls.running).expect("platform span at B");
    assert!((from - (run.node_s[kb] - 100.0)).abs() < 1e-6, "near end {from} vs {}", run.node_s[kb] - 100.0);
    assert!((to - (run.node_s[kb] + 100.0)).abs() < 1e-6, "far end {to} vs {}", run.node_s[kb] + 100.0);
    let cap = &w.svc.cap;
    let u = (0..cap.res.len())
        .filter(|&r| cap.res[r].kind == ResKind::Platform && cap.res[r].node == b)
        .flat_map(|r| cap.users_of(r).iter())
        .find(|u| u.line == express && u.run == 0)
        .expect("express platform user at B");
    assert_eq!(u.stop, -1);
    let front = u.at + ls.train_len / 2.0;
    assert!(front <= from - HOLD_MARGIN_M + 1e-6, "passing train front {front} inside platform [{from}, {to}]");
    // Circle line: first/last stop platform hold also waits before the platform's near end
    let p0 = node(&mut w, 0.0, 2000.0, 0);
    let p1 = node(&mut w, 1000.0, 3000.0, 0);
    let p2 = node(&mut w, 0.0, 4000.0, 0);
    let p3 = node(&mut w, -1000.0, 3000.0, 0);
    edge(&mut w, p0, p1, &[(1000.0, 2000.0)], 0).unwrap();
    edge(&mut w, p1, p2, &[(1000.0, 4000.0)], 0).unwrap();
    edge(&mut w, p2, p3, &[(-1000.0, 4000.0)], 0).unwrap();
    edge(&mut w, p3, p0, &[(-1000.0, 2000.0)], 0).unwrap();
    for p in [p0, p1, p2, p3] { station(&mut w, p, 200); }
    let circ = line(&mut w, &[p0, p1, p2, p3, p0], [12.0, 0.0, 0.0]);
    let cls = &w.svc.lines[circ as usize];
    let crun = &cls.runs[0];
    let ck = crun.nodes.len() - 1;
    let (cf, ct) = cls.platform_span(&w.net, 0, ck, cls.running).expect("circle end span at p0");
    let cu = (0..w.svc.cap.res.len())
        .filter(|&r| w.svc.cap.res[r].kind == ResKind::Platform && w.svc.cap.res[r].node == p0)
        .flat_map(|r| w.svc.cap.users_of(r).iter())
        .find(|u| u.line == circ && u.run == 0 && u.stop == -1)
        .expect("circle first/last stop platform user");
    let cfront = cu.at + cls.train_len / 2.0;
    assert!(cfront <= cf - HOLD_MARGIN_M + 1e-6, "circle hold front {cfront} inside platform [{cf}, {ct}]");
}

/// T-6542 (E7, E30): each picked platform of a terminal turns its own trains while the whole station still caps all
/// turns together; turning delay is deduplicated per (line, run, node); incremental update matches a full build.
#[test]
fn t6542_terminal_platforms_turn_separately() {
    use crate::track::wasm::test_util::{api_bare as api, free, set_end};
    use crate::track::wasm::TrackApi;
    let node_near = |a: &TrackApi, x: f64| {
        let n = &a.w.net;
        (0..n.node_count() as u32).filter(|&k| n.node_ok(k))
            .min_by(|&p, &q| (n.node_x[p as usize] - x).abs().total_cmp(&(n.node_x[q as usize] - x).abs())).unwrap()
    };
    let terms_at = |a: &TrackApi, es: u32| -> Vec<(Vec<(u32, f64)>, usize)> {
        let cap = &a.w.svc.cap;
        let mut out: Vec<_> = (0..cap.res.len()).filter(|&r| cap.res[r].node == es && cap.res[r].kind == ResKind::Terminus).map(|r| {
            let mut us: Vec<(u32, f64)> = cap.users_of(r).iter().map(|u| (u.line, u.occ)).collect();
            us.sort_by_key(|x| x.0);
            (us, r)
        }).collect();
        out.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then(a.0[0].0.cmp(&b.0[0].0)));
        out
    };
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issue_text());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issue_text());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issue_text());
    let (ws, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[ws, es], 1, 2, 0, 0, 0, "L1".into()), 0, "{}", a.issue_text());
    assert_eq!(a.set_station_upgrade(&[es], upgrades::TERMINAL, true), 0, "{}", a.issue_text());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[ws, es], 1, 2, 0, 0, 0, "L2".into()), 0, "{}", a.issue_text());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(a.set_line_exact(l1, true), 0, "{}", a.issue_text());
    set_end(&mut a, l1);
    let p_edge = a.w.net.home_of(es).unwrap().0;
    let keys: Vec<u8> = a.w.net.edge_recs[p_edge as usize].recs().iter().map(|r| r.key).collect();
    assert_eq!(keys.len(), 2);
    let end1 = *a.w.net.line_runs(l1)[0].last().unwrap();
    let (side0, k0) = (end1.side as u32, end1.place.expect("L1 pinned at E"));
    let k1 = keys.iter().copied().find(|&k| k != k0).unwrap();
    assert_eq!(a.platform_stop(l2, es, side0, k0 as u32), 0, "leave L2 at k1 ({side0}, {k1}): {}", a.issue_text());
    assert_eq!(a.set_line_exact(l2, true), 0, "{}", a.issue_text());
    assert!(!a.line_broken(l2) && a.w.svc.lines[l2 as usize].running, "L2 must run on k1");
    assert!(a.w.net.blueprint_edges().is_empty(), "no blueprint track left");
    a.w.settle_owed();

    let occ_1 = upgrades::pooled_turn_s(180.0, TERMINUS_MARGIN_S, 1.0);
    let occ_2 = upgrades::pooled_turn_s(180.0, TERMINUS_MARGIN_S, 2.0);
    let eq_occ = |got: &[(u32, f64)], want: &[(u32, f64)]| {
        got.len() == want.len() && got.iter().zip(want).all(|(g, w)| g.0 == w.0 && (g.1 - w.1).abs() < 1e-9)
    };

    // 1. Two exact lines on East's two platforms: each has its own 1-place room, and both load the 2-place station room.
    let ts = terms_at(&a, es);
    assert_eq!(ts.len(), 3, "two platform rooms + station room: {ts:?}");
    assert!(eq_occ(&ts[0].0, &[(l1, occ_1)]), "L1 platform: {:?}", ts[0]);
    assert!(eq_occ(&ts[1].0, &[(l2, occ_1)]), "L2 platform: {:?}", ts[1]);
    assert!(eq_occ(&ts[2].0, &[(l1, occ_2), (l2, occ_2)]), "whole station: {:?}", ts[2]);

    // 2. Both lines on the same platform: one 1-place room shared by both, plus the 2-place station room.
    assert_eq!(a.platform_stop(l2, es, side0, k0 as u32), 0, "move L2 to k0: {}", a.issue_text());
    assert_eq!(a.platform_stop(l2, es, side0, k1 as u32), 0, "remove L2 at k1: {}", a.issue_text());
    a.w.settle_owed();
    let ts = terms_at(&a, es);
    assert_eq!(ts.len(), 2, "one shared platform room + station room: {ts:?}");
    let (whole, plat) = if ts[0].0[0].1 < ts[1].0[0].1 { (&ts[0], &ts[1]) } else { (&ts[1], &ts[0]) };
    assert!(eq_occ(&plat.0, &[(l1, occ_1), (l2, occ_1)]), "shared platform: {plat:?}");
    assert!(eq_occ(&whole.0, &[(l1, occ_2), (l2, occ_2)]), "whole station: {whole:?}");

    // Deduplicated turning delay: add a 3rd line on the other platform so both {p} and {all} have positive delay.
    let l3 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l3, &[ws, es], 1, 2, 0, 0, 0, "L3".into()), 0, "{}", a.issue_text());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(a.platform_stop(l3, es, side0, k0 as u32), 0, "leave L3 at k1: {}", a.issue_text());
    assert_eq!(a.set_line_exact(l3, true), 0, "{}", a.issue_text());
    a.w.settle_owed();
    let ts3 = terms_at(&a, es);
    let r_whole = ts3.iter().find(|t| t.0.len() == 3).unwrap().1;
    let r_p0 = ts3.iter().find(|t| t.0.len() == 2).unwrap().1;
    let (d_whole, d_p0) = (a.w.svc.cap.delay[r_whole][0], a.w.svc.cap.delay[r_p0][0]);
    assert!(d_whole > 0.0 && d_p0 > 0.0, "both station ({d_whole}) and platform ({d_p0}) have delay");
    let want_d = d_whole.max(d_p0);
    let l1_term_at = a.w.svc.cap.users_of(r_p0).iter().find(|u| u.line == l1).unwrap().at;
    let h = holds(&a.w.svc.cap, &a.w.svc.lines);
    let at_e: Vec<&Hold> = h[&l1][0][0].0.iter().filter(|x| (x.s - l1_term_at).abs() < 1e-6).collect();
    assert_eq!(at_e.len(), 1, "one deduplicated Hold at East: {at_e:?}");
    assert!((at_e[0].delay - want_d).abs() < 1e-9, "Hold delay {} != max {}", at_e[0].delay, want_d);
    let ld = a.line_delays(l1, 0);
    let e_rows: Vec<&[f64]> = ld.chunks_exact(5).filter(|c| c[0] == 3.0 && c[1] == es as f64).collect();
    assert_eq!(e_rows.len(), 1, "one deduplicated line_delays row at East: {e_rows:?}");
    assert!((e_rows[0][4] - want_d).abs() < 1e-9, "line_delays {} != max {}", e_rows[0][4], want_d);

    // 7. Incremental update parity after adding and removing L3.
    same_as_global(&a.w, "after L3 added");
    assert_eq!(a.remove_line(l3), 0, "{}", a.issue_text());
    a.w.settle_owed();
    same_as_global(&a.w, "after L3 removed");

    // 3. One picked (L1) and one unpicked (L2): L1 held to 1 place, station room holds both at 2 places.
    assert_eq!(a.set_line_exact(l2, false), 0, "{}", a.issue_text());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    a.w.settle_owed();
    let ts = terms_at(&a, es);
    assert_eq!(ts.len(), 2, "L1 platform + station room: {ts:?}");
    assert!(eq_occ(&ts[0].0, &[(l1, occ_1)]), "L1 platform: {:?}", ts[0]);
    assert!(eq_occ(&ts[1].0, &[(l1, occ_2), (l2, occ_2)]), "whole station: {:?}", ts[1]);

    // 4. Same two picks without Terminal: one station room (1 place) holds both, as on master.
    assert_eq!(a.platform_stop(l2, es, side0, k1 as u32), 0, "set L2 at k1 again: {}", a.issue_text());
    assert_eq!(a.set_line_exact(l2, true), 0, "{}", a.issue_text());
    assert_eq!(a.set_station_upgrade(&[es], upgrades::TERMINAL, false), 0, "{}", a.issue_text());
    a.w.settle_owed();
    let ts = terms_at(&a, es);
    assert_eq!(ts.len(), 1, "plain double has one station room: {ts:?}");
    assert!(eq_occ(&ts[0].0, &[(l1, occ_1), (l2, occ_1)]), "plain double shared: {:?}", ts[0]);

    overlapping_platform_sets_share_their_union();
}

/// T-7911: at a 4 platform Terminal, lines turning on {1,2} and {2,3} are held to three places together, besides their
/// own two and the station's four. The sets are given to the service, since today's ends never overlap here.
fn overlapping_platform_sets_share_their_union() {
    use crate::track::net::{AltWay, EndAlt};
    let mut s = crate::track::wasm::test_util::scenes::four_track();
    assert_eq!(s.a.remove_line(s.express), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.set_station_upgrade(&[s.st_c], upgrades::TERMINAL, true), 0, "{}", s.a.issue_text());
    // (with the crossovers between the outer tracks there, the other line's trains get to the platforms this one leaves free)
    crate::track::wasm::test_util::set_end(&mut s.a, s.local);
    assert_eq!(s.a.platform_stop(s.local, s.st_c, 0, 0), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.platform_stop(s.local, s.st_c, 0, 0), 0, "{}", s.a.issue_text());
    let other = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(other, &[s.st_a, s.st_c], 4, 2, 1, 0, 0, "Other".into()), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    s.a.w.settle_owed();
    let net = &s.a.w.net;
    let mut lines = s.a.w.svc.lines.clone();
    let own = [s.local, other].map(|l| lines[l as usize].ends[0].arrival_key);
    assert_ne!(own[0], own[1], "each comes in on a platform of its own");
    let end = |l: u32| net.line_runs(l)[0].last().unwrap().keys();
    assert_eq!((end(s.local), end(other)), (0b1000, 0b11), "the later line has the two free ones side by side");
    let track = net.piece_tracks(net.home_of(s.st_c).unwrap().0).find(|&t| !own.contains(&Some(net.track(t).key))).unwrap();
    let way = AltWay { entries: vec![], join_idx: 0, join_off: None };
    for l in [s.local, other] {
        let alt = EndAlt { key: net.track(track).key, track, way_in: way.clone(), way_out: way.clone() };
        lines.make_mut(l as usize).ends[0].alts = vec![alt];
    }
    let cap = build(net, &lines);
    let mut got: Vec<(Vec<u32>, i64)> = (0..cap.res.len()).filter(|&r| cap.res[r].node == s.st_c && cap.res[r].kind == ResKind::Terminus).map(|r| {
        let mut on: Vec<u32> = cap.users_of(r).iter().map(|u| u.line).collect();
        on.sort_unstable();
        (on, (cap.users_of(r)[0].occ * 1000.0).round() as i64)
    }).collect();
    got.sort();
    let occ = |places: f64| (upgrades::pooled_turn_s(180.0, TERMINUS_MARGIN_S, places) * 1000.0).round() as i64;
    let mut both = vec![s.local, other];
    both.sort_unstable();
    let mut want = vec![(vec![s.local], occ(2.0)), (vec![other], occ(2.0)), (both.clone(), occ(3.0)), (both, occ(4.0))];
    want.sort();
    assert_eq!(got, want);
}

/// T-6542: `Capacity::turn_limits` collapses turning resources at one station so `{p}` and `{all}` never self-tie
/// and suppress a partway-reversal warning.
#[test]
fn t6542_turn_limits_no_self_tie() {
    use super::super::tests::{reversal_fixture, set_rate};
    let (mut w, [_, t, _, m, br]) = reversal_fixture();
    let l = super::super::tests::line(&mut w, &[br, t, m], [3.0, 0.0, 0.0]);
    let d = w.net.odd_stand(l, |s| s.1 = 300.0);
    w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
    set_rate(&mut w, l, [12.0, 6.0, 3.0]);
    for n in [m, br] { set_terminal(&mut w, n, true); }
    let one = partway_limits(&w);
    assert_eq!(one.len(), 1, "T limits the line before the copy: {one:?}");
    let mut cap = w.svc.cap.clone();
    let r = (0..cap.res.len()).find(|&r| cap.res[r].node == t && cap.res[r].kind == ResKind::Terminus).unwrap();
    let (x, us, rho, delay) = (cap.res[r].clone(), cap.users_of(r).to_vec(), cap.rho[r], cap.delay[r]);
    let k = cap.res.len();
    push_res(&mut cap, ResKind::Terminus, x.x, x.y, t, u32::MAX, &us, Tag::Terminus { cross: false, at: TurnAt::Station, why: None });
    (cap.rho[k], cap.delay[k]) = (rho, delay);
    cap.index_attach(k);
    let lines = &w.svc.lines;
    let two = cap.turn_limits(&w.net, |l, r, n| lines[l as usize].runs[r as usize].nodes.last() != Some(&n));
    assert_eq!(two, one, "a second full room at T is the same spot");
}

/// Pre-existing `Capacity::update` bug: `cand()` missed lines that only use a scissors leg on run 1 (`line_back`),
/// dropping both diamond `Crossing` resources when a third line joins the other leg on run 0.
#[test]
fn t6542_update_scissors_diamond_run1_parity() {
    use crate::track::wasm::test_util::{api_bare as api, free};
    use crate::track::wasm::TrackApi;
    let node_near = |a: &TrackApi, x: f64| {
        let n = &a.w.net;
        (0..n.node_count() as u32).filter(|&k| n.node_ok(k))
            .min_by(|&p, &q| (n.node_x[p as usize] - x).abs().total_cmp(&(n.node_x[q as usize] - x).abs())).unwrap()
    };
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issue_text());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issue_text());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issue_text());
    let (ws, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[ws, es], 4, 2, 0, 0, 0, "L1".into()), 0, "{}", a.issue_text());
    assert_eq!(a.set_station_upgrade(&[es], upgrades::TERMINAL, true), 0, "{}", a.issue_text());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[ws, es], 4, 2, 0, 0, 0, "L2".into()), 0, "{}", a.issue_text());
    assert_eq!(a.set_line_exact(l1, true), 0, "{}", a.issue_text());
    let p_edge = a.w.net.home_of(es).unwrap().0;
    let keys: Vec<u8> = a.w.net.edge_recs[p_edge as usize].recs().iter().map(|r| r.key).collect();
    let end1 = *a.w.net.line_runs(l1)[0].last().unwrap();
    let (side0, k0) = (end1.side as u32, end1.place.expect("L1 pinned at E"));
    let k1 = keys.iter().copied().find(|&k| k != k0).unwrap();
    if a.w.net.line_runs(l2)[0].last().unwrap().place != Some(k0) {
        assert_eq!(a.platform_stop(l2, es, side0, k0 as u32), 0, "{}", a.issue_text());
    }
    assert_eq!(a.set_line_exact(l2, true), 0, "{}", a.issue_text());
    let l3 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l3, &[ws, es], 4, 2, 0, 0, 0, "L3".into()), 0, "{}", a.issue_text());
    if a.w.net.line_runs(l3)[0].last().unwrap().place != Some(k1) {
        assert_eq!(a.platform_stop(l3, es, side0, k1 as u32), 0, "{}", a.issue_text());
    }
    assert_eq!(a.set_line_exact(l3, true), 0, "{}", a.issue_text());
    a.w.settle_owed();
    assert!(a.w.svc.cap.res.iter().any(|r| r.kind == ResKind::Crossing), "scissors diamond Crossings built incrementally");
    same_as_global(&a.w, "scissors diamond run 1 parity");
}

/// T-7005 (L2): a line ending unpicked at a non-Terminal quad station gets a 1-place turning resource while the
/// whole-station pool stays 2; at a 4-track Terminal, an unpicked line's 2-place pair pools a picked line whose
/// platform is a subset of that pair.
#[test]
fn t7000_quad_end_counts_its_own_platforms() {
    use crate::track::wasm::test_util::scenes;
    use crate::track::wasm::TrackApi;
    let terms_at = |a: &TrackApi, st: u32| -> Vec<Vec<(u32, f64)>> {
        let cap = &a.w.svc.cap;
        let mut out: Vec<Vec<(u32, f64)>> = (0..cap.res.len())
            .filter(|&r| cap.res[r].node == st && cap.res[r].kind == ResKind::Terminus)
            .map(|r| {
                let mut us: Vec<(u32, f64)> = cap.users_of(r).iter().map(|u| (u.line, u.occ)).collect();
                us.sort_by_key(|x| x.0);
                us
            })
            .collect();
        out.sort_by(|a, b| a.len().cmp(&b.len()).then(b[0].1.total_cmp(&a[0].1)));
        out
    };
    let eq_occ = |got: &[(u32, f64)], want: &[(u32, f64)]| {
        got.len() == want.len() && got.iter().zip(want).all(|(g, w)| g.0 == w.0 && (g.1 - w.1).abs() < 1e-9)
    };

    let mut s = scenes::four_track();
    assert_eq!(s.a.remove_line(s.express), 0, "{}", s.a.issue_text());
    s.a.w.settle_owed();

    let occ_1 = upgrades::pooled_turn_s(180.0, TERMINUS_MARGIN_S, 1.0);
    let occ_2 = upgrades::pooled_turn_s(180.0, TERMINUS_MARGIN_S, 2.0);
    let occ_4 = upgrades::pooled_turn_s(180.0, TERMINUS_MARGIN_S, 4.0);

    // Non-Terminal quad: whole-station pool is 2, but the one unpicked line gets its own 1-place turning resource.
    assert_eq!(turn_places(&s.a.w.net, s.st_c), 2);
    let ts = terms_at(&s.a, s.st_c);
    assert_eq!(ts.len(), 2, "1-place arrival resource + 2-place pool: {ts:?}");
    assert!(eq_occ(&ts[0], &[(s.local, occ_1)]), "1-place resource: {:?}", ts[0]);
    assert!(eq_occ(&ts[1], &[(s.local, occ_2)]), "2-place pool: {:?}", ts[1]);

    // 4-track Terminal: unpicked Local uses its 2-place pair; a second line picked on Local's arrival platform
    // gets its own 1-place resource and also counts toward Local's 2-place pair (subset pooling) and the 4-place pool.
    assert_eq!(s.a.set_station_upgrade(&[s.st_c], upgrades::TERMINAL, true), 0, "{}", s.a.issue_text());
    crate::track::wasm::test_util::light_all_ends(&mut s.a);
    let picked = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(picked, &[s.st_a, s.st_c], 4, 2, 1, 0, 0, "Picked".into()), 0, "{}", s.a.issue_text());
    crate::track::wasm::test_util::light_all_ends(&mut s.a);
    let local_arr_key = s.a.w.svc.lines[s.local as usize].ends[0].arrival_key.expect("Local arrival key at C");
    let end_p = *s.a.w.net.line_runs(picked)[0].last().unwrap();
    // (a click on it where it isn't lit, then one on each other platform that is)
    let others = (0..4).filter(|&p| p != local_arr_key && end_p.lights(p));
    for p in Some(local_arr_key).filter(|&p| !end_p.lights(p)).into_iter().chain(others) {
        assert_eq!(s.a.platform_stop(picked, s.st_c, end_p.side as u32, p as u32), 0, "{}", s.a.issue_text());
    }
    assert_eq!(s.a.set_line_exact(picked, true), 0, "{}", s.a.issue_text());
    s.a.w.settle_owed();

    assert_eq!(turn_places(&s.a.w.net, s.st_c), 4);
    let mut pair = vec![(s.local, occ_2), (picked, occ_2)];
    pair.sort_by_key(|x| x.0);
    let mut pool = vec![(s.local, occ_4), (picked, occ_4)];
    pool.sort_by_key(|x| x.0);
    let ts = terms_at(&s.a, s.st_c);
    assert_eq!(ts.len(), 3, "1-place picked + 2-place pair + 4-place pool: {ts:?}");
    assert!(eq_occ(&ts[0], &[(picked, occ_1)]), "1-place picked: {:?}", ts[0]);
    assert!(eq_occ(&ts[1], &pair), "2-place pair pools picked subset: {:?}", ts[1]);
    assert!(eq_occ(&ts[2], &pool), "4-place whole station pool: {:?}", ts[2]);
    same_as_global(&s.a.w, "quad terminal subset pooling");
}

#[test]
fn a_fleet_beyond_capacity_is_set_to_what_fits() {
    use crate::track::tests::{corridor, line, set_counts, fullest, new_line, terminals_at_dead_ends, node, edge, station};
    let (mut w, ns) = corridor(5);
    let id = line(&mut w, &ns, [8.0, 3.0, 1.0]);
    set_counts(&mut w, id, [6, 3, 0]);
    let (rate, trip) = (w.net.line_tph[id as usize][HIGH], w.svc.lines[id as usize].round_trip[HIGH]);
    assert!((fullest(&w, HIGH) - 1.0).abs() < 1e-4, "{}", fullest(&w, HIGH));
    assert!(rate as f64 * trip / 3600.0 < 6.0, "the fleet is held by the track");
    for n in [30, 300, 3000] {
        set_counts(&mut w, id, [n, 3, 0]);
        assert_eq!(w.net.line_tph[id as usize][HIGH].to_bits(), rate.to_bits(), "{n} trains");
        assert_eq!(w.svc.lines[id as usize].round_trip[HIGH], trip, "surplus trains add no delay");
        assert_eq!(w.svc.lines[id as usize].trains[HIGH], 6, "{n} trains: the count is what fits");
    }
    // a fleet that fits runs at its own rate again
    set_counts(&mut w, id, [4, 3, 0]);
    let ls = &w.svc.lines[id as usize];
    assert!((w.net.line_tph[id as usize][HIGH] as f64 * ls.round_trip[HIGH] / 3600.0 - 4.0).abs() < 1e-3);
    assert!(fullest(&w, HIGH) < 0.9);
}

#[test]
fn a_new_line_on_full_track_takes_only_the_room_left() {
    use crate::track::tests::{corridor, line, set_counts, fullest, new_line, terminals_at_dead_ends, node, edge, station};
    // T-7517: a busy line fills the shared stretch at the peak, then a new line comes onto it
    for headway in [false, true] {
        let (mut w, ns) = corridor(5);
        terminals_at_dead_ends(&mut w);
        let busy = line(&mut w, &ns, [8.0, 3.0, 1.0]);
        set_counts(&mut w, busy, [40, 4, 2]);
        // elsewhere, a line sharing nothing with them
        let far: Vec<u32> = (0..3).map(|i| node(&mut w, i as f64 * 2000.0, 50_000.0, 0)).collect();
        for i in 0..2 { edge(&mut w, far[i], far[i + 1], &[], 0).unwrap(); }
        for &n in &far { station(&mut w, n, 200); }
        let other = line(&mut w, &far, [8.0, 3.0, 1.0]);
        set_counts(&mut w, other, [4, 3, 2]);
        assert!((fullest(&w, HIGH) - 1.0).abs() < 1e-4, "{}", fullest(&w, HIGH));
        let before = w.net.line_tph[busy as usize];
        // as the game adds a line: no trains, then trains or headways
        let new = new_line(&mut w, &ns[1..4], [0, 0, 0]);
        if headway {
            w.apply(Op::AutoTrains { id: new, auto: Some([300, 600, 1800]), trains: Some([0, 0, 0]) }).unwrap();
        } else {
            set_counts(&mut w, new, [8, 4, 2]);
        }
        let at_edit = w.net.line_tph.clone();
        let counts = w.net.line_trains.clone();
        assert_eq!(at_edit[new as usize][HIGH], 0.0, "no room is left at the peak: {:?}", at_edit[new as usize]);
        assert!(at_edit[new as usize][MEDIUM] > 0.5, "there is at other times: {:?}", at_edit[new as usize]);
        assert_eq!(at_edit[busy as usize][HIGH].to_bits(), before[HIGH].to_bits(), "the busy line keeps its trains");
        assert!(fullest(&w, HIGH) <= 1.0 + 1e-4, "{}", fullest(&w, HIGH));
        // the same trains or headways sent again move nothing: the line has its share
        if headway {
            w.apply(Op::AutoTrains { id: new, auto: Some([300, 600, 1800]), trains: counts[new as usize] }).unwrap();
        } else {
            set_counts(&mut w, new, counts[new as usize].unwrap());
        }
        for l in [busy, new, other] {
            assert_eq!(w.net.line_tph[l as usize].map(f32::to_bits), at_edit[l as usize].map(f32::to_bits), "line {l} moved: {:?} -> {:?}", at_edit[l as usize], w.net.line_tph[l as usize]);
        }
        // T-1787: an edit elsewhere leaves them as they are
        set_counts(&mut w, other, [5, 3, 2]);
        for l in [busy, new] {
            assert_eq!(w.net.line_tph[l as usize].map(f32::to_bits), at_edit[l as usize].map(f32::to_bits), "line {l} moved on an edit elsewhere");
        }
    }
}

/// T-8020: an incremental pass leaves the resources in another order than a global one; the holds come out the same.
fn holds_ignore_resource_order() {
    let mut lines = LineSvcs::default();
    lines.resize_default(1);
    let ls = lines.make_mut(0);
    ls.ok = true;
    ls.runs[0].stop_s = vec![0.0, 500.0];

    // Three stop delays whose f64 sum differs by 1 ULP under reversal, plus two holds with equal (s, delay) and different span.
    let items: Vec<(User, [f64; SLOTS])> = vec![
        (User { line: 0, run: 0, owner: true, occ: 0.0, at: 0.0, stop: 1, end: 0.0 }, [16.0, 0.0, 0.0, 0.0, 0.0]),
        (User { line: 0, run: 0, owner: true, occ: 0.0, at: 0.0, stop: 1, end: 0.0 }, [0.2115533933796083, 0.0, 0.0, 0.0, 0.0]),
        (User { line: 0, run: 0, owner: true, occ: 0.0, at: 0.0, stop: 1, end: 0.0 }, [0.2115533933796083, 0.0, 0.0, 0.0, 0.0]),
        (User { line: 0, run: 0, owner: true, occ: 0.0, at: 100.0, stop: -1, end: 250.0 }, [2.5, 0.0, 0.0, 0.0, 0.0]),
        (User { line: 0, run: 0, owner: true, occ: 0.0, at: 100.0, stop: -1, end: 400.0 }, [2.5, 0.0, 0.0, 0.0, 0.0]),
    ];
    let build_cap = |order: &[usize]| {
        let mut cap = Capacity::default();
        cap.worked = [true, false, false, false, false];
        for &idx in order {
            let (u, d) = items[idx];
            let first = cap.users.len() as u32;
            cap.users.push(u);
            cap.res.push(Resource { kind: ResKind::Platform, x: 0.0, y: 0.0, node: 0, edge: u32::MAX, first, count: 1 });
            cap.tag.push(Tag::Node);
            cap.delay.push(d);
        }
        cap
    };
    let fwd = holds_for(&build_cap(&[0, 1, 2, 3, 4]), &lines, None);
    let rev = holds_for(&build_cap(&[4, 3, 2, 1, 0]), &lines, None);
    assert_eq!(fwd[&0][0][0].0, rev[&0][0][0].0, "Hold order must not depend on resource order");
    assert_eq!(fwd[&0][0][0].1[1].to_bits(), rev[&0][0][0].1[1].to_bits(), "stop_holds sum must not depend on resource order");
    // Sanity check that the three floats actually differ under naive addition order.
    let (a, b, c) = (items[0].1[0], items[1].1[0], items[2].1[0]);
    assert_ne!(((a + b) + c).to_bits(), ((c + b) + a).to_bits());
}
