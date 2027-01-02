use super::super::overtake::tests::{set_passing, shinkansen, shinkansen_joined};
use super::super::overtake::PASS_CLEAR_S;
use super::super::profile;
use super::super::service::Trip;
use super::super::tests::{headway_line, set_headway};
use super::super::world::{Op, TrackWorld};
use super::*;

/// The times a trip is at each of `nodes` (game time): reaching it, and leaving or passing it.
fn at_nodes(w: &TrackWorld, t: &Trip, nodes: &[u32], mean: bool) -> Vec<(f64, f64)> {
    let ls = &w.svc.lines[t.line as usize];
    let run = &ls.runs[t.run as usize];
    let p = ls.prof_of(t.run as usize, t.level as usize, if mean { 0 } else { t.var });
    nodes
        .iter()
        .map(|n| {
            let s = run.node_s[run.nodes.iter().position(|x| x == n).unwrap()];
            (t.draw + profile::time_at(&p.phases, (s - 0.5).max(0.0)), t.draw + profile::time_at(&p.phases, s))
        })
        .collect()
}

/// Where the timetable has an express pass a local other than at a passing station with the local
/// standing there and leaving `PASS_CLEAR_S` after it: per direction, over `[t0, t1)`; and how
/// many good passes there were. `mean`: every train on its level's timetable, as before T-3346.
fn bad_passes(w: &TrackWorld, local: u32, express: u32, stations: &[u32], passing: &[u32], t0: f64, t1: f64, mean: bool) -> (Vec<String>, usize) {
    let (mut out, mut good) = (vec![], 0);
    let lt = w.svc.line_trips(&w.net, local as usize, t0 - 7200.0, t1);
    let xt = w.svc.line_trips(&w.net, express as usize, t0 - 7200.0, t1);
    for r in 0..2u8 {
        let order: Vec<u32> = if r == 0 { stations.to_vec() } else { stations.iter().rev().copied().collect() };
        for l in lt.iter().filter(|t| t.run == r) {
            let lp = at_nodes(w, l, &order, mean);
            if lp[0].1 < t0 || lp[0].1 >= t1 {
                continue;
            }
            for x in xt.iter().filter(|t| t.run == r) {
                let xp = at_nodes(w, x, &order, mean);
                for i in 0..order.len() {
                    // the express catches up from behind on the line before node i
                    if i > 0 && xp[i - 1].1 > lp[i - 1].1 && xp[i].0 < lp[i].0 - 1e-6 {
                        out.push(format!("run {r}: express {:.0} through local {:.0} before node {i}", x.dep, l.dep));
                    }
                    // or passes it standing at node i
                    if i > 0 && i + 1 < order.len() && xp[i].0 > lp[i].0 && xp[i].1 < lp[i].1 {
                        let ok = passing.contains(&order[i]) && lp[i].1 >= xp[i].1 + PASS_CLEAR_S - 1e-6;
                        good += ok as usize;
                        if !ok {
                            out.push(format!("run {r}: express {:.0} passes local {:.0} at node {i}, local leaves {:.0} s after", x.dep, l.dep, lp[i].1 - xp[i].1));
                        }
                    }
                }
            }
        }
    }
    (out, good)
}

/// T-3346 stage 2's done-when (notes/T-3346.md): on the 180 km test line with passing tracks at B
/// to F, at 10/10, 30/10 and 10/30 (local/express minutes), every local leaves each passing station
/// at least `PASS_CLEAR_S` after the last express passes, both directions, in the timetable: it
/// once stood every local the plan's mean wait (T-3343). Demand's stop times stay the means.
#[test]
fn every_local_waits_for_its_express() {
    for (hl, hx) in [(10.0f32, 10.0f32), (30.0, 10.0), (10.0, 30.0)] {
        let (mut w, n, local, express) = shinkansen();
        for (id, h) in [(local, hl), (express, hx)] {
            set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
        }
        set_passing(&mut w, &n[1..6], true);
        let t0 = 86400.0 + 8.0 * 3600.0;
        let (bad, good) = bad_passes(&w, local, express, &n, &n[1..6], t0, t0 + 4.0 * 3600.0, false);
        let (was, _) = bad_passes(&w, local, express, &n, &n[1..6], t0, t0 + 4.0 * 3600.0, true);
        eprintln!("{hl}/{hx}: {good} passes at passing stations in 4 h; with the averaged waits {} bad", was.len());
        assert!(good >= 8, "{hl}/{hx}: the expresses pass the locals");
        let lr = &w.svc.lines[local as usize].runs;
        eprintln!("{hl}/{hx}: variants {:?}, patterns {:?}", [lr[0].vars[0].len(), lr[1].vars[0].len()], [&lr[0].pattern[0][..12.min(lr[0].pattern[0].len())], &lr[1].pattern[0][..12.min(lr[1].pattern[0].len())]]);
        for r in 0..2 {
            for v in lr[r].vars[0].iter() {
                let extra: Vec<f64> = v.stop_holds.iter().zip(&lr[r].stop_holds[0]).map(|(a, b)| (a - b).round()).collect();
                eprintln!("  run {r} variant: waits over the mean {extra:?}");
            }
        }
        assert!(bad.is_empty(), "{hl}/{hx}: {} bad passes, first {:?}", bad.len(), &bad[..bad.len().min(6)]);
        assert!(lr[0].vars[0].len() <= MAX_VARS && !lr[0].vars[0].is_empty(), "{hl}/{hx}: the local is timed train by train");
        // demand's stop times are the level's, as before
        let trips = w.svc.line_trips(&w.net, local as usize, t0, t0 + 3600.0);
        assert!(trips.iter().any(|t| t.var > 0));
    }
    // T-8665: a third line of a speed between them waits for the express itself, so the local has to wait for its trains as
    // they run, not on its average waits
    let (mut w, n, local, express) = shinkansen();
    let middle = headway_line(&mut w, &[n[0], n[2], n[3], n[4], n[6]], [5.0, 5.0, 0.0]);
    let mut d = w.net.line_data(middle).unwrap();
    d.pick = TrainType::HighSpeed;
    w.apply(Op::Line { id: middle, data: Some(d) }).unwrap();
    for (id, h) in [(local, 15.0f32), (middle, 15.0), (express, 10.0)] {
        set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
    }
    set_passing(&mut w, &n[1..6], true);
    let t0 = 86400.0 + 8.0 * 3600.0;
    let (bad, good) = bad_passes(&w, local, express, &n, &n[1..6], t0, t0 + 4.0 * 3600.0, false);
    assert!(good >= 8, "three speeds: the expresses pass the locals");
    assert!(bad.is_empty(), "three speeds: {} bad passes, first {:?}", bad.len(), &bad[..bad.len().min(6)]);
    // Worked out again from the trains as they run, the local's waits give the timetables it has; worked out before the
    // middle line has its own waits, they don't. (The middle line can still catch the local where the local's own later
    // waits hold it up: T-8750)
    let lines = [local, middle, express];
    let on: Vec<bool> = (0..w.svc.lines.len() as u32).map(|l| lines.contains(&l)).collect();
    let lats = weekday_lats(&w.net, &w.svc, &on);
    let res: Vec<usize> = (0..w.svc.cap.res.len()).collect();
    let by = wait_resources_of(&w.svc.cap, res.iter().copied());
    let built = || Built { old: HashMap::new(), new: HashMap::new(), moves: w.svc.moves.clone(), around: HashMap::new(), pairs: HashMap::new(), trial: false, days: HashMap::new(), lost: HashMap::new(), plans: HashMap::new(), plan_memos: HashMap::new() };
    let same = |svc: &Service| {
        [0u8, 1].map(|r| {
            let (again, run) = (passing_waits(&w.net, svc, &lats, &mut built(), (local, r), &by[&(local, r)]), &w.svc.lines[local as usize].runs[r as usize]);
            assert!(!again.is_empty(), "the local waits, run {r}");
            again.iter().all(|t| t.vars == *run.vars[t.lev] && t.pattern == run.pattern[t.lev])
        })
    };
    let mut early = w.svc.clone();
    clear(&mut early, &on);
    let lead = lead_in(&w.net, &early, &lats, &mut built(), &res);
    install(&mut early, lead, &lats);
    floor(&w.net, &mut early, &lines, 0..2, &lats, &[], &built());
    assert_eq!(same(&w.svc), [true; 2], "three speeds: the local's waits read the trains as they run");
    assert_eq!(same(&early), [false; 2], "three speeds: the middle line's own waits change the local's");
}

/// T-3929: a count or headway line's return run leaves where its round trip leaves it
/// (`Service::lattice`), so an express and its local can't both run at their overtake plan's best
/// offset in both directions: on this line at 10/10 (headway lines) the express left A just behind
/// a local and caught it before B, the first passing station, 24 times in 4 h. At any phase of the
/// express no express now catches a local before the first passing station either way (`lead_in`);
/// at the phase spacing gives it (by what each offset costs, `spacing`) there is no bad pass at
/// all on headway lines. Count lines too (T-3931, the batch check of T-3929: locals leaving 1 s
/// after their express): their trains drift against each other's, so a run has many different
/// waits to fit in its `MAX_VARS` timetables, and merged by sort order they added enough waiting
/// to put whole runs back on the slot's (`floor`) or waited longer at one station than a train
/// needed, just in front of the next express. The counts (local/express trains) are ones whose local
/// may stand the gaps its waits need; the rest leave closer behind (`end_gaps_take_at_most_a_tenth_of_the_trains`).
#[test]
fn counted_expresses_never_run_through_locals() {
    for counts in [None, Some((20u32, 15u32)), Some((12, 10)), Some((24, 14)), Some((26, 18)), Some((30, 20)), Some((20, 24)), Some((22, 24)), Some((10, 10))] {
        let (mut w, n, local, express) = shinkansen();
        for id in [local, express] {
            match counts {
                None => set_headway(&mut w, id, [6.0, 6.0, 0.0]),
                Some((kl, kx)) => {
                    let k = if id == local { kl } else { kx };
                    w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
                }
            }
        }
        set_passing(&mut w, &n[1..6], true);
        let t0 = 86400.0 + 8.0 * 3600.0;
        let early = |bad: &[String]| bad.iter().filter(|b| b.contains("before node 1")).cloned().collect::<Vec<_>>();
        let (bad, good) = bad_passes(&w, local, express, &n, &n[1..6], t0, t0 + 4.0 * 3600.0, false);
        eprintln!("{counts:?}: {good} passes at passing stations, {} bad", bad.len());
        assert!(good >= 8, "{counts:?}: the expresses pass the locals");
        assert!(bad.is_empty(), "{counts:?}: {} bad passes, first {:?}", bad.len(), &bad[..bad.len().min(6)]);
        let h = 3600.0 / w.net.line_tph[express as usize][0] as f64;
        for k in 0..24 {
            w.net.line_phase[express as usize][0] = (h * k as f64 / 24.0) as f32;
            w.svc.forget_timing();
            w.retime();
            let (bad, _) = bad_passes(&w, local, express, &n, &n[1..6], t0, t0 + 4.0 * 3600.0, false);
            assert!(early(&bad).is_empty(), "{counts:?}, express phase {}/24: {:?}", k, &early(&bad)[..early(&bad).len().min(4)]);
        }
    }
}

/// Without passing tracks the express is timed behind the local ahead of it train by train
/// (T-3271): the timetable never has it through a local, where the averaged following loss did.
#[test]
fn an_express_with_nowhere_to_pass_follows_its_local() {
    let (mut w, n, local, express) = shinkansen();
    for (id, h) in [(local, 10.0f32), (express, 10.0f32)] {
        crate::track::tests::set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
    }
    let t0 = 86400.0 + 8.0 * 3600.0;
    let er = &w.svc.lines[express as usize].runs;
    let mean: Vec<f64> = (0..2).map(|r| er[r].prof[0].duration - er[r].free.duration).collect();
    eprintln!("express variants {:?}, mean loss {mean:.0?} s", [er[0].vars[0].len(), er[1].vars[0].len()]);
    for r in 0..2 {
        for v in er[r].vars[0].iter() {
            eprintln!("  run {r}: {:.0} s over free", v.prof.duration - er[r].free.duration);
        }
    }
    let (bad, _) = bad_passes(&w, local, express, &n, &[], t0, t0 + 4.0 * 3600.0, false);
    let (was, _) = bad_passes(&w, local, express, &n, &[], t0, t0 + 4.0 * 3600.0, true);
    let xs = &w.svc.lines[express as usize];
    let own: Vec<f64> = w.svc.line_trips(&w.net, express as usize, t0, t0 + 4.0 * 3600.0).iter().map(|t| xs.prof_of(t.run as usize, 0, t.var).duration - xs.runs[t.run as usize].free.duration).collect();
    eprintln!("with the averaged loss: {} bad; its trains' own loss a run, mean {:.0} s over {} trips", was.len(), own.iter().sum::<f64>() / own.len().max(1) as f64, own.len());
    assert!(bad.is_empty(), "{} bad passes, first {:?}", bad.len(), &bad[..bad.len().min(6)]);
}

/// Variants are derived: a saved and loaded game times its trains the same.
#[test]
fn variants_come_back_after_a_load() {
    let (mut w, n, local, express) = shinkansen();
    crate::track::tests::set_headway(&mut w, express, [2.0, 2.0, 0.0]);
    set_passing(&mut w, &n[1..6], true);
    let back = TrackWorld::new(super::super::save::decode(&super::super::save::encode(&w.net)).unwrap());
    let t0 = 86400.0 + 8.0 * 3600.0;
    for l in [local, express] {
        assert_eq!(w.svc.line_trips(&w.net, l as usize, t0, t0 + 7200.0), back.svc.line_trips(&back.net, l as usize, t0, t0 + 7200.0));
        assert_eq!(w.svc.lines[l as usize].runs[0].vars, back.svc.lines[l as usize].runs[0].vars);
    }
}

#[test]
fn cluster_keeps_every_departure_under_its_variant() {
    let each: Vec<Vec<i64>> = (0..400).map(|i| vec![(i * 7) % 29, (i * 3) % 31, 0]).collect();
    let (reps, which) = cluster(&each, |_, _| true);
    assert_eq!(reps.len(), MAX_VARS);
    for (e, &k) in each.iter().zip(&which) {
        assert!(reps[k].iter().zip(e).all(|(r, x)| r >= x), "{e:?} under {:?}", reps[k]);
    }

    // `cluster_follow`: (stand, start, delay, lost, v0). No two of these may merge safely, and the cheapest merge is the last
    // two trains' (no stand or delay) with the first
    let mut trains = vec![(2.0, 200.0, 2.0, 2.0, 0)];
    trains.extend((1..MAX_VARS).map(|i| (200.0 * i as f64, 300.0, 2.0, 2.0, i as u8)));
    trains.extend([(0.0, 100.0, 0.0, 40.0, 0), (0.0, 200.0, 0.0, 10.0, 0)]);
    for few in [true, false] {
        let trains = &trains[if few { MAX_VARS - 5 } else { 0 }..];
        let (reps, which) = cluster_follow(trains);
        let n = trains.len();
        assert_eq!(reps.len(), if few { n - 1 } else { MAX_VARS });
        assert_eq!(which[n - 1], which[n - 2], "no stand or delay: one timetable");
        assert!(few || which[n - 1] == which[0], "the merge past the limit");
        for (x, &k) in trains.iter().zip(&which) {
            let r = reps[k];
            assert!(r.0 >= x.0 && r.2 >= x.2, "{x:?} under {r:?}");
            assert!(r.0 + r.2 == 0.0 || r.3 >= x.3,"{x:?} under {r:?}: more than its room");
            assert!(x.2 == 0.0 || r.1 == x.1, "{x:?} under {r:?}: its delay from its own start");
        }
    }
}

/// T-3271: 8 km of ordinary double track, a station every km, a local at all
/// of them and an express at the ends, one train each): the express, timed at its own 907 s round
/// trip against the local's 1,885 s, was drawn through the local where it has nowhere to pass. Now
/// each express trip is timed behind the local ahead of it, losing no more than its stand at the
/// far end allows (its round trip is sized on the averaged loss): every train still makes its next
/// departure, and the timetable has the express through the local no more often than with the
/// averaged loss (past the cap it is drawn held behind it). Prints the figures for the report.
#[test]
fn t1965_track_express_never_through_its_local() {
    use super::super::tests::{edge, line, node, station, world};
    for (nl, nx) in [(1u32, 1u32), (4, 2)] {
        let mut w = world();
        let n: Vec<u32> = (0..9).map(|k| node(&mut w, k as f64 * 1000.0, 0.0, 0)).collect();
        for k in 0..8 {
            edge(&mut w, n[k], n[k + 1], &[], 0).unwrap();
        }
        for &x in &n {
            station(&mut w, x, 200);
        }
        super::super::tests::terminals_at_dead_ends(&mut w);
        let local = line(&mut w, &n, [4.0, 4.0, 4.0]);
        let express = line(&mut w, &[n[0], n[8]], [4.0, 4.0, 4.0]);
        for (id, k) in [(local, nl), (express, nx)] {
            w.apply(Op::TrainCounts { id, trains: Some([k; 3]), tph: [4.0; 3] }).unwrap();
        }
        let t0 = 86400.0 + 8.0 * 3600.0;
        let (bad, _) = bad_passes(&w, local, express, &n, &[], t0, t0 + 4.0 * 3600.0, false);
        let (was, _) = bad_passes(&w, local, express, &n, &[], t0, t0 + 4.0 * 3600.0, true);
        let (ls, xs) = (&w.svc.lines[local as usize], &w.svc.lines[express as usize]);
        let trips = w.svc.line_trips(&w.net, express as usize, t0, t0 + 4.0 * 3600.0);
        let own: Vec<f64> = trips.iter().map(|t| xs.prof_of(t.run as usize, 0, t.var).duration - xs.runs[t.run as usize].free.duration).collect();
        let mean_own = own.iter().sum::<f64>() / own.len().max(1) as f64;
        eprintln!(
            "{nl}+{nx}: round trips local {:.0} s express {:.0} s; express timetabled loss {:.0?} s a run, its trains' own mean {mean_own:.0} s (min {:.0}, max {:.0}); bad passes {} (averaged: {})",
            ls.round_trip[0], xs.round_trip[0],
            (0..2).map(|r| xs.runs[r].prof[0].duration - xs.runs[r].free.duration).collect::<Vec<_>>(),
            own.iter().cloned().fold(f64::INFINITY, f64::min), own.iter().cloned().fold(0.0, f64::max), bad.len(), was.len()
        );
        // every train makes its next departure: its own run no longer than the slot's by more than
        // its stand at the far end less `TURN_MIN_S`
        let late: Vec<f64> = trips
            .iter()
            .map(|t| xs.prof_of(t.run as usize, 0, t.var).duration - xs.runs[t.run as usize].prof[0].duration - (xs.stand.terminus_s - TURN_MIN_S))
            .filter(|&x| x > 0.0)
            .collect();
        eprintln!("{nl}+{nx}: trips missing their next departure {}", late.len());
        assert!(late.is_empty(), "{nl}+{nx}: {} express trips run past their next departure, by {late:?} s", late.len());
        assert!(bad.len() <= was.len(), "{nl}+{nx}: {} bad passes against {} averaged, first {:?}", bad.len(), was.len(), &bad[..bad.len().min(6)]);
    }
}

/// T-3346 stage 2, open: both lines keeping headways (30/10) run at
/// the phase spacing places them, not the plan's best; the trains' own waits there against the
/// averaged waits the round trip is sized on.
#[test]
fn headway_lines_waits_at_the_real_phase() {
    for (hl, hx) in [(600u32, 600u32), (1800, 600), (600, 1800)] {
        let (mut w, n, local, express) = shinkansen();
        for (id, h) in [(local, hl), (express, hx)] {
            let k = w.net.line_trains[id as usize].unwrap_or([6, 6, 0]);
            w.apply(Op::AutoTrains { id, auto: Some([h, h, 0]), trains: Some(k) }).unwrap();
        }
        set_passing(&mut w, &n[1..6], true);
        let ls = &w.svc.lines[local as usize];
        for r in 0..2 {
            let mean: f64 = ls.runs[r].prof[0].duration;
            let t0 = 86400.0 + 8.0 * 3600.0;
            let own: Vec<f64> = w.svc.line_trips(&w.net, local as usize, t0, t0 + 4.0 * 3600.0).iter().filter(|t| t.run as usize == r).map(|t| ls.prof_of(r, 0, t.var).duration - mean).collect();
            eprintln!("{}/{} run {r}: trips' own run over the averaged, s: {:?}; turnaround {} s", hl / 60, hx / 60, own.iter().map(|x| x.round()).collect::<Vec<_>>(), w.net.line_stand_s(local).1);
        }
    }
}

/// T-4369 (T-3931 landing): the two directions of a headway pair can't both run at the overtake
/// plan's best phase, and the one that can't used to be put back on the slot's averaged waits
/// (`floor`), timed for the other phase: its locals left just ahead of the express that caught them.
/// Headway lines now keep their own waits and stand whole headways more at the end instead
/// (`Network::line_end_k`), so at every phase of the express both directions wait at the passing stations
/// and every local in steady service takes its next departure.
#[test]
fn headway_pairs_wait_both_ways_at_every_phase() {
    for (hl, hx) in [(600u32, 600u32), (1800, 600), (600, 1800)] {
        let (mut w, n, local, express) = shinkansen();
        for (id, h) in [(local, hl), (express, hx)] {
            let k = w.net.line_trains[id as usize].unwrap_or([6, 6, 0]);
            w.apply(Op::AutoTrains { id, auto: Some([h, h, 0]), trains: Some(k) }).unwrap();
        }
        set_passing(&mut w, &n[1..6], true);
        let t0 = 86400.0 + 8.0 * 3600.0;
        let mut fleets = std::collections::BTreeSet::new();
        for k in 0..24 {
            w.net.line_phase[express as usize][0] = (hx as f64 * k as f64 / 24.0) as f32;
            w.svc.forget_timing();
            w.end_k_owed = vec![local, express];
            w.retime();
            let (bad, good) = bad_passes(&w, local, express, &n, &n[1..6], t0, t0 + 4.0 * 3600.0, false);
            let trips = w.svc.line_trips(&w.net, local as usize, t0, t0 + 4.0 * 3600.0);
            let lost = trips.iter().filter(|t| t.next.is_none() && t.dep < t0 + 3.0 * 3600.0).count();
            fleets.insert((w.net.line_trains[local as usize].unwrap()[0], [0, 1].map(|r| w.svc.lines[local as usize].gaps_s(&w.net, local as usize, 0, r) as u32)));
            assert!(good >= 4, "{}/{} phase {k}/24: the expresses pass the locals ({good})", hl / 60, hx / 60);
            assert!(bad.is_empty(), "{}/{} phase {k}/24: {} bad passes, first {:?}", hl / 60, hx / 60, bad.len(), &bad[..bad.len().min(4)]);
            assert_eq!(lost, 0, "{}/{} phase {k}/24: every local takes its next departure", hl / 60, hx / 60);
        }
        eprintln!("{}/{}: local trains and stands a headway more, over the phases: {fleets:?}", hl / 60, hx / 60);
    }
}

/// T-7192: count lines (not sharing a merge, not daily, with trains to spare) keep their own waits
/// in both directions and stand whole headways more at each end (`Network::line_end_k`), searched
/// when an edit owes the line: at every express phase both local runs keep variants, every express
/// passes at passing stations with no bad pass, every steady-service local makes its next
/// departure, and a second `retime` with nothing owed moves nothing. Each local needs two gaps, all that
/// `TRAINS_PER_END_GAP` lets it stand. Pairs at a merge and shorter lines first.
#[test]
fn t7192_count_pairs_wait_both_ways_at_every_phase() {
    late_locals_at_a_merge_leave_right_behind();
    a_moved_express_costs_its_local_no_trip();
    end_gaps_take_at_most_a_tenth_of_the_trains();
    for (kl, kx) in [(20u32, 20u32), (22, 24), (20, 15)] {
        let (mut w, n, local, express) = shinkansen();
        for (id, k) in [(local, kl), (express, kx)] {
            w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
        }
        set_passing(&mut w, &n[1..6], true);
        let t0 = 86400.0 + 8.0 * 3600.0;
        let h = 3600.0 / w.net.line_tph[express as usize][0] as f64;
        let mut seen = std::collections::BTreeSet::new();
        for k in 0..24 {
            w.net.line_phase[express as usize][0] = (h * k as f64 / 24.0) as f32;
            w.svc.forget_timing();
            w.end_k_owed = vec![local, express];
            w.retime();
            let ls = &w.svc.lines[local as usize];
            let vars = [ls.runs[0].vars[0].len(), ls.runs[1].vars[0].len()];
            let ek = w.net.end_k_of(local as usize);
            assert_eq!(ek[0], Some([1, 1]), "{kl}/{kx} phase {k}/24: a gap at each end");
            let rt_before = ls.round_trip;
            let tph_before = w.net.line_tph[local as usize];
            seen.insert((ek[0], rt_before[0].round() as u32, (tph_before[0] * 100.0).round() as u32));
            let (bad, good) = bad_passes(&w, local, express, &n, &n[1..6], t0, t0 + 4.0 * 3600.0, false);
            let trips = w.svc.line_trips(&w.net, local as usize, t0, t0 + 4.0 * 3600.0);
            let lost = trips.iter().filter(|t| t.next.is_none() && t.dep < t0 + 3.0 * 3600.0).count();
            w.retime();
            assert!(vars[0] > 0 && vars[1] > 0, "{kl}/{kx} phase {k}/24: both local runs keep variants ({vars:?})");
            assert!(good >= 4, "{kl}/{kx} phase {k}/24: the expresses pass the locals ({good})");
            assert!(bad.is_empty(), "{kl}/{kx} phase {k}/24: {} bad passes, first {:?}", bad.len(), &bad[..bad.len().min(4)]);
            assert_eq!(lost, 0, "{kl}/{kx} phase {k}/24: every local takes its next departure");
            assert_eq!(w.net.end_k_of(local as usize), ek, "{kl}/{kx} phase {k}/24: second retime moved line_end_k");
            assert_eq!(w.svc.lines[local as usize].round_trip, rt_before, "{kl}/{kx} phase {k}/24: second retime moved round_trip");
            assert_eq!(w.net.line_tph[local as usize], tph_before, "{kl}/{kx} phase {k}/24: second retime moved line_tph");
        }
        eprintln!("{kl}/{kx}: local (end_k, round_trip s, tph*100) over phases: {seen:?}");
    }
}

/// T-8683: a count line stands whole gaps on at most 1 in `TRAINS_PER_END_GAP` of its trains, so waits never cost it more
/// of its trains an hour than that. The locals of 3 trains are late at both ends at every phase (a gap at each left one
/// running); past the cap they leave right behind their expresses, and none is run through. One late even so misses its
/// next departure: at most `most`% of the local's trips, a little over what the pair's worst phase gives.
fn end_gaps_take_at_most_a_tenth_of_the_trains() {
    // (3/3 misses 9 of 58 at its worst, still three times the trains a gap at each end left it: T-8704 should bring its 18 down)
    for (kl, kx, most) in [(3u32, 6u32, 8), (9, 6, 5), (10, 10, 2), (10, 12, 2), (11, 12, 8), (12, 7, 2), (12, 9, 2), (13, 9, 2), (3, 3, 18)] {
        let (mut w, n, local, express) = shinkansen();
        for (id, k) in [(local, kl), (express, kx)] {
            w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
        }
        set_passing(&mut w, &n[1..6], true);
        let t0 = 86400.0 + 8.0 * 3600.0;
        let h = 3600.0 / w.net.line_tph[express as usize][0] as f64;
        let mut worst = 0;
        for k in 0..24 {
            w.net.line_phase[express as usize][0] = (h * k as f64 / 24.0) as f32;
            w.svc.forget_timing();
            w.end_k_owed = vec![local, express];
            w.retime();
            let (ls, ek) = (&w.svc.lines[local as usize], w.net.end_k_of(local as usize)[0]);
            let base = ls.round_trip_of(ls.runs[0].prof[0].duration, ls.runs[1].prof[0].duration, ls.close_stands());
            let (tph, all) = (w.net.line_tph[local as usize][0] as f64, kl as f64 * 3600.0 / base);
            if kl == 3 {
                assert_eq!(ek, None, "{kl}/{kx} phase {k}/24: late at its ends, and no gap");
                assert!((tph / all - 1.0).abs() < 0.01, "{kl}/{kx} phase {k}/24: {tph:.3} trains an hour of {all:.3}");
            }
            assert!(ek.map_or(0, |[a, b]| a + b) <= kl / TRAINS_PER_END_GAP, "{kl}/{kx} phase {k}/24: {ek:?}");
            assert!(tph > 0.89 * all, "{kl}/{kx} phase {k}/24: {tph:.3} trains an hour of {all:.3}");
            let (short, _) = bad_passes(&w, local, express, &n, &n[1..6], t0, t0 + 4.0 * 3600.0, false);
            assert!(!short.iter().any(|b| b.contains("through")), "{kl}/{kx} phase {k}/24: {:?}", &short[..short.len().min(4)]);
            let missed = missed_trips(&mut w, local).len();
            let day = DAY_REF as f64 * DAY;
            let ran = w.svc.line_trips(&w.net, local as usize, day, day + DAY).len();
            worst = worst.max((missed * 100).div_ceil(ran + missed));
            assert!(missed * 100 <= most * (ran + missed), "{kl}/{kx} phase {k}/24: {missed} trips missed, {ran} run");
        }
        eprintln!("{kl}/{kx}: at most {worst}% of the local's trips missed");
    }
}

/// T-7192: `Network::line_end_k` survives save/load (`LEK1`), an old save without `LEK1` works it
/// out once on load and keeps it from then on, a `trial_with` edit leaves `line_end_k` and `round_trip`
/// untouched, and undoing an edit that moved `k` puts both back.
#[test]
fn t7192_end_k_survives_a_reload() {
    // A phase of the express at which the local needs k > 0 on slot 0 (HIGH), set before the passing tracks are laid: the edit
    // that lays them then searches with no k stored, as an old save's load does.
    let laid = |step: u32, own_weekend: bool| {
        let (mut w, n, local, express) = shinkansen();
        for (id, k) in [(local, 22u32), (express, 24)] {
            w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
        }
        if step > 0 {
            let off = (3600.0 / w.net.line_tph[express as usize][0] as f64 * step as f64 / 24.0) as f32;
            w.apply(Op::Nudge(vec![crate::track::nudge::NudgeSet { line: express, weekend: false, slot: 0, offset: Some(Some(off)), phase: Some(off) }])).unwrap();
        }
        if own_weekend {
            w.apply(Op::Weekend { id: express, weekend: crate::track::net::Weekend { counts: Some([8, 8, 0]), ..Default::default() } }).unwrap();
        }
        set_passing(&mut w, &n[1..6], true);
        (w, local, express)
    };
    let has_k = |w: &TrackWorld, l: u32| w.net.end_k_of(l as usize)[0].is_some_and(|[a, b]| a + b > 0);
    let (step, (mut w, local, express)) = (0..24).map(|step| (step, laid(step, false))).find(|(_, (w, l, _))| has_k(w, *l)).expect("22/24 pair should need k > 0 at some phase");
    let li = local as usize;
    let ek = w.net.end_k_of(li);
    let rt = w.svc.lines[li].round_trip;
    let tph = w.net.line_tph[li];

    // Save and reload with LEK1: identical end_k, round_trip, line_tph and save bytes.
    let bytes = crate::track::save::encode(&w.net);
    let reloaded = TrackWorld::new(crate::track::save::decode(&bytes).unwrap());
    assert_eq!(reloaded.net.end_k_of(li), ek, "reload kept line_end_k");
    assert_eq!(reloaded.svc.lines[li].round_trip, rt, "reload kept round_trip");
    assert_eq!(reloaded.net.line_tph[li], tph, "reload kept line_tph");
    assert_eq!(crate::track::save::encode(&reloaded.net), bytes, "reload kept save bytes");

    // Strip LEK1 and read below END_GAPS_LEVEL to simulate an older save: works out k once on load, and keeps it from then on.
    // (its evening k may differ from the edit's: one train, the first after the change of period, decides it)
    let lek_pos = bytes.windows(4).rposition(|w| w == b"LEK1").expect("save has LEK1 block");
    let old_world = TrackWorld::new(crate::track::save::decode_at(&bytes[..lek_pos], crate::track::save::END_GAPS_LEVEL - 1).unwrap());
    assert!(has_k(&old_world, local), "old save worked out a morning line_end_k");
    let old_bytes = crate::track::save::encode(&old_world.net);
    let old_again = TrackWorld::new(crate::track::save::decode(&old_bytes).unwrap());
    for l in [li, express as usize] {
        assert_eq!(old_again.net.end_k_of(l), old_world.net.end_k_of(l), "old save's reload kept line_end_k");
        assert_eq!(old_again.svc.lines[l].round_trip, old_world.svc.lines[l].round_trip, "old save's reload kept round_trip");
        assert_eq!(old_again.net.line_tph[l], old_world.net.line_tph[l], "old save's reload kept line_tph");
    }
    assert_eq!(crate::track::save::encode(&old_again.net), old_bytes, "old save's reload kept save bytes");

    // Trial of an edit to the local leaves line_end_k and round_trip as they were, without searching.
    let searches = || END_K_SEARCHES.with(|c| c.get());
    let before_trial = searches();
    let _ = w.trial_with(Op::AutoTrains { id: local, auto: None, trains: Some([9, 9, 0]) }, |_| ()).unwrap();
    assert_eq!(searches(), before_trial, "trial ran no end_k search");
    assert_eq!(w.net.end_k_of(li), ek, "trial left line_end_k untouched");
    assert_eq!(w.svc.lines[li].round_trip, rt, "trial left round_trip untouched");

    // An edit that moves k (one train a slot clears its k) puts k and round_trip back on undo without searching.
    w.apply(Op::AutoTrains { id: local, auto: None, trains: Some([1, 1, 0]) }).unwrap();
    assert_ne!(w.net.end_k_of(li), ek, "one train a slot cleared line_end_k");
    let before_undo = searches();
    assert!(w.undo().is_some());
    assert_eq!(searches(), before_undo, "found undo ran no end_k search");
    assert_eq!(w.net.end_k_of(li), ek, "undo restored line_end_k");
    assert_eq!(w.svc.lines[li].round_trip, rt, "undo restored round_trip");

    // With weekends settled on their own, an edit that moves k updates weekend rates so reload agrees.
    let (w, ..) = laid(step, true);
    assert!(w.net.rest_solved, "weekends are settled on their own");
    assert!(has_k(&w, local), "local regained k > 0 while weekends are settled");
    let bytes_w = crate::track::save::encode(&w.net);
    let reloaded_w = TrackWorld::new(crate::track::save::decode(&bytes_w).unwrap());
    assert_eq!(reloaded_w.net.line_tph_rest[li], w.net.line_tph_rest[li], "weekend reload kept line_tph_rest");
    assert_eq!(crate::track::save::encode(&reloaded_w.net), bytes_w, "weekend reload kept save bytes");
}

/// T-3542 meets stage 2: at four rows the rush is one slot with two stretches a day (6-10 and 16-20),
/// so a run's pattern names each departure by its stretch as well as its place in it: the
/// afternoon's locals wait for their own expresses, not the morning's.
#[test]
fn both_rush_stretches_are_timed_on_their_own() {
    let (mut w, n, local, express) = shinkansen();
    for (id, h) in [(local, 30.0f32), (express, 10.0f32)] {
        set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
    }
    set_passing(&mut w, &n[1..6], true);
    let op = w.rows_ops(None, 4).unwrap();
    w.apply(op).unwrap();
    assert_eq!(w.net.period_slot(), [0, 1, 0, 3, 4]);
    let lr = &w.svc.lines[local as usize].runs;
    let stretches: Vec<u32> = lr[0].pattern[0].iter().map(|x| x.0 >> 16).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    assert!(stretches.len() >= 2, "the rush's two stretches each have places: {stretches:?}");
    for h in [7.0, 16.5] {
        let t0 = 86400.0 + h * 3600.0;
        let (bad, good) = bad_passes(&w, local, express, &n, &n[1..6], t0, t0 + 3.0 * 3600.0, false);
        eprintln!("rush from {h}: {good} passes, {} bad", bad.len());
        assert!(good >= 4, "from {h}: the expresses pass the locals");
        assert!(bad.is_empty(), "from {h}: {} bad passes, first {:?}", bad.len(), &bad[..bad.len().min(6)]);
    }
}

/// Lines running their own weekends: weekday trains timed train by train, weekend trains their
/// slot's timetable (the variants were worked out against the weekday trains).
#[test]
fn own_weekends_run_the_slot_timetable() {
    use super::super::net::Weekend;
    let weekday = 86400.0 + 8.0 * 3600.0;
    // local day 6 is a Saturday (`params::row_of_day`)
    let saturday = 6.0 * 86400.0 + 8.0 * 3600.0;
    let timed = |w: &TrackWorld, l: u32, t: f64| w.svc.line_trips(&w.net, l as usize, t, t + 3.0 * 3600.0).iter().filter(|t| t.var > 0).count();
    // both lines keeping 10-minute headways, so a weekend share runs fewer trains
    let headways = |w: &mut TrackWorld, ids: [u32; 2]| {
        for id in ids {
            let k = w.net.line_trains[id as usize].unwrap_or([6, 6, 0]);
            w.apply(Op::AutoTrains { id, auto: Some([600, 600, 0]), trains: Some(k) }).unwrap();
        }
    };
    let (mut w, n, local, express) = shinkansen();
    headways(&mut w, [local, express]);
    set_passing(&mut w, &n[1..6], true);
    for id in [local, express] {
        w.apply(Op::Weekend { id, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
    }
    for l in [local, express] {
        assert!(w.svc.lattice(&w.net, l as usize).unwrap().rest_on, "line {l} runs its own weekends");
    }
    assert!(timed(&w, local, weekday) > 0, "weekday locals timed train by train");
    assert_eq!(timed(&w, local, saturday), 0, "weekend locals run the slot's timetable");
    // a pair where only one line runs its own weekends is still timed on weekday timetables;
    // the line without its own weekends keeps those weekday variants on weekends too
    let (mut w, n, local, express) = shinkansen();
    headways(&mut w, [local, express]);
    set_passing(&mut w, &n[1..6], true);
    w.apply(Op::Weekend { id: express, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
    assert!(w.svc.lattice(&w.net, express as usize).unwrap().rest_on);
    assert!(!w.svc.lattice(&w.net, local as usize).unwrap().rest_on);
    assert!(timed(&w, local, weekday) > 0, "weekday locals timed train by train");
    assert!(timed(&w, local, saturday) > 0, "local without own weekends keeps weekday variants on Saturday");
    let (bad, good) = bad_passes(&w, local, express, &n, &n[1..6], weekday, weekday + 3.0 * 3600.0, false);
    assert!(bad.is_empty(), "no express runs through a local on weekday: {bad:?}");
    assert!(good > 0, "expresses pass waiting locals on weekday");
}

/// A game with nothing to time (no passing waits, no timed following) has no variants and every
/// trip runs its slot's timetable: master's figures.
#[test]
fn nothing_to_time_leaves_no_variant() {
    let (mut w, _, local, express) = shinkansen();
    // the express alone: no trains of the local to wait or follow
    w.apply(Op::AutoTrains { id: local, auto: None, trains: Some([0; 3]) }).unwrap();
    for l in [local, express] {
        assert!(w.svc.lines[l as usize].runs.iter().all(|r| r.vars.iter().all(|v| v.is_empty())));
        assert!(w.svc.line_trips(&w.net, l as usize, 86400.0, 2.0 * 86400.0).iter().all(|t| t.var == 0));
    }
}

/// A line rebuilt in place (a reload of a live world) loses its variants with its service; the next
/// retime works them out again even though nothing it reads moved.
#[test]
fn variants_come_back_after_a_reload_in_place() {
    let (mut w, n, local, _) = shinkansen();
    set_passing(&mut w, &n[1..6], true);
    let t0 = 86400.0 + 8.0 * 3600.0;
    let timed = |w: &TrackWorld| w.svc.line_trips(&w.net, local as usize, t0, t0 + 7200.0).iter().filter(|t| t.var > 0).count();
    let before = timed(&w);
    assert!(before > 0);
    w.reload();
    let d = w.net.line_data(local).unwrap();
    w.apply(Op::Line { id: local, data: Some(d) }).unwrap();
    assert_eq!(timed(&w), before);
}

/// T-3346 stage 2's 30/10: a local whose own timetable runs longer one way than
/// its round trip leaves room for would miss its next departure at that end and stand a whole
/// headway there, holding the expresses behind it. That run keeps the slot's timetable (`floor`).
/// T-3931: at 10/30 one local in three waits about 6 min for its express, more than any split of
/// the spare time covers, so 8 locals in 3 h left service; the line now stands a headway more at
/// that end (`Network::line_end_k`), with a train more, and every local in steady service takes its next
/// departure.
#[test]
fn headway_locals_make_their_next_departure() {
    for (hl, hx) in [(1800u32, 600u32), (600, 1800), (600, 600)] {
        let (mut w, n, local, express) = shinkansen();
        for (id, h) in [(local, hl), (express, hx)] {
            let k = w.net.line_trains[id as usize].unwrap_or([6, 6, 0]);
            w.apply(Op::AutoTrains { id, auto: Some([h, h, 0]), trains: Some(k) }).unwrap();
        }
        set_passing(&mut w, &n[1..6], true);
        let ends: Vec<Option<f64>> = (0..2).map(|r| stand_at_end(&w.net, &w.svc, local as usize, r, 0)).collect();
        let t0 = 86400.0 + 8.0 * 3600.0;
        let trips = w.svc.line_trips(&w.net, local as usize, t0, t0 + 4.0 * 3600.0);
        let lost = trips.iter().filter(|t| t.next.is_none() && t.dep < t0 + 3.0 * 3600.0).count();
        let timed: Vec<usize> = (0..2u8).map(|r| trips.iter().filter(|t| t.run == r && t.var > 0).count()).collect();
        // what 30/10 did before the floor: a train missing its next departure and standing at the
        // end for the one after (half a headway more than the slot's timetable stands there)
        let ls = &w.svc.lines[local as usize];
        let ew = [0, 1].map(|r| ls.gaps_s(&w.net, local as usize, 0, r));
        let most = |r: u8| ls.close_stand(r as usize) + w.svc.spare(&w.net, local as usize, 0) + ew[r as usize] + 0.5 * hl as f64;
        let long = trips.iter().filter(|t| t.next.is_some() && t.end - (t.draw + ls.prof_of(t.run as usize, t.level as usize, t.var).duration) > most(t.run)).count();
        let fleet = w.net.line_trains[local as usize].unwrap()[0];
        eprintln!("{}/{}: stands at the ends {ends:.0?}, a headway more {ew:?}, {fleet} trains, round trip {:.0} s, trips timed per run {timed:?} of {}, {lost} leave service, {long} stand longer than {:.0?} s", hl / 60, hx / 60, ls.round_trip[0], trips.len(), [most(0), most(1)]);
        assert_eq!(long, 0, "{}/{}: no local stands a headway at an end past its round trip's", hl / 60, hx / 60);
        assert_eq!(lost, 0, "{}/{}: every local takes its next departure", hl / 60, hx / 60);
        // the extra stand is whole headways, so the departures are those its waits were worked on
        let h = 3600.0 / w.net.line_tph[local as usize][0] as f64;
        assert!(ew.iter().all(|&x| (x / h - (x / h).round()).abs() < 1e-9));
        // stored in LEK1: a load keeps the round trip and the fleet the same
        let back = TrackWorld::new(super::super::save::decode(&super::super::save::encode(&w.net)).unwrap());
        assert_eq!(back.net.line_trains[local as usize], w.net.line_trains[local as usize]);
        assert_eq!(back.svc.lines[local as usize].round_trip, ls.round_trip);
        assert_eq!(back.svc.line_trips(&back.net, local as usize, t0, t0 + 4.0 * 3600.0), trips);
        assert!(ends.iter().flatten().all(|&s| s >= TURN_MIN_S - 1.0));
        assert!(timed.iter().sum::<usize>() > 0, "{}/{}: some run timed train by train", hl / 60, hx / 60);
    }
}

/// T-3542's moved hours meet stage 2: with the morning from 5 the hour 5-6 is a piece of the night's
/// slot run at the morning's own rate. It runs the morning's timetable (T-3931: on the night's, its
/// round trip and return departures were sized on the night's averaged waits, so its locals, timed
/// against the morning's expresses, missed their next departures and went back to the slot's
/// timetable), so its locals are timed train by train like the morning's and every local in the
/// night and the moved hour makes its next departure. Headway and count lines, with trains at night.
#[test]
fn a_moved_morning_hour_is_timed_too() {
    for counts in [false, true] {
        moved_morning_hour(counts);
    }
}

fn moved_morning_hour(counts: bool) {
    let (mut w, n, local, express) = shinkansen();
    for (id, medium) in [(local, 1800), (express, 600)] {
        let k = w.net.line_trains[id as usize].unwrap();
        let op = if counts {
            Op::AutoTrains { id, auto: None, trains: Some(if id == local { [20, 4, 2] } else { [15, 9, 2] }) }
        } else {
            Op::AutoTrains { id, auto: Some([600, medium, 3600]), trains: Some([k[0], k[1], k[0]]) }
        };
        w.apply(op).unwrap();
    }
    set_passing(&mut w, &n[1..6], true);
    let op = w.rows_ops(None, 5).unwrap();
    w.apply(op).unwrap();
    w.apply(Op::Hours { line: None, cuts: [5, 10, 16, 20, 24] }).unwrap();
    let lead = w.svc.lattice(&w.net, local as usize).unwrap().lead;
    let t0 = 86400.0 + 5.0 * 3600.0;
    let trips = w.svc.line_trips(&w.net, local as usize, t0 - 6.0 * 3600.0, t0 + 3.0 * 3600.0);
    let piece: Vec<(u8, u8)> = trips.iter().filter(|t| t.dep >= t0 - lead && t.dep < t0 + 3600.0 - lead).map(|t| (t.level, t.var)).collect();
    eprintln!("counts {counts}: rates {:?} / {:?}; 5-6 locals (slot, variant): {piece:?}", w.net.line_tph[local as usize], w.net.line_tph[express as usize]);
    assert!(!piece.is_empty() && piece.iter().all(|x| x.0 == 0 && x.1 > 0), "counts {counts}: locals in the moved hour run the morning's slot, timed train by train");
    // (count lines' locals leave service in the morning itself too: their round trip is sized on
    // the averaged waits, notes/T-3929.md "Left"; exclude the last night train arriving at the
    // LOW->HIGH transition where the gap to the first 10-min morning departure can exceed 10 min)
    let lost: Vec<f64> = trips
        .iter()
        .filter(|t| t.next.is_none() && t.dep >= t0 - 4.0 * 3600.0 && t.dep < t0 + 2.0 * 3600.0 && !(t.level == 4 && t.dep >= t0 - 2.0 * 3600.0))
        .map(|t| ((t.dep - 86400.0) / 36.0).round() / 100.0)
        .collect();
    eprintln!("counts {counts}: locals 1-7 leaving service at (h) {lost:?}");
    assert!(counts || lost.is_empty(), "locals 1-7 leaving service: {lost:?}");
    let (bad, good) = bad_passes(&w, local, express, &n, &n[1..6], t0 - 4.0 * 3600.0, t0 + 2.0 * 3600.0, false);
    eprintln!("counts {counts}: 1-7: {good} passes, {} bad", bad.len());
    assert!(good >= 8, "counts {counts}: the expresses pass the locals");
    // (the count line's moved hour makes its night slot mixed, which stores no end wait: a local short of time there may
    // leave right behind the express)
    let bad: Vec<_> = bad.iter().filter(|b| !counts || b.contains("through")).collect();
    assert!(bad.is_empty(), "counts {counts}: {} bad passes, first {:?}", bad.len(), &bad[..bad.len().min(4)]);
}

/// T-3896: the variants are in a line's phase tables, which the page reads again only for the lines
/// noted as changed (`Service::take_changed`, T-1540), so `retime` notes every line it times
/// otherwise, whatever the edit touched (a station renamed on Tokyo's network timed a line far from
/// it again). Unnoted, the page laid the tables out at their old lengths and read the lines after
/// them from the wrong place: the Speed view's fastest train at 856 km/h.
#[test]
fn a_line_timed_otherwise_is_noted_changed() {
    let (mut w, n, local, _) = shinkansen();
    set_passing(&mut w, &n[1..6], true);
    let timed = w.svc.lines[local as usize].runs[0].vars[0].len();
    assert!(timed > 1);
    // the local's variants as if worked out otherwise before: the next retime puts them back
    std::sync::Arc::make_mut(&mut w.svc.lines.make_mut(local as usize).runs[0].vars[0]).pop();
    w.svc.forget_timing();
    w.svc.take_changed();
    w.retime();
    assert_eq!(w.svc.lines[local as usize].runs[0].vars[0].len(), timed);
    assert_eq!(w.svc.take_changed(), vec![local]);
    // timed the same: nothing noted
    w.svc.forget_timing();
    w.retime();
    assert!(w.svc.take_changed().is_empty());
}

/// T-4546: on the 180 km passing-track line a local moved later as far as it goes keeps every other departure's own
/// timetable but those of locals timed with the expresses it takes along (T-4548), and still makes its next departure (its own waits fitted into the stand its move leaves, `floor`).
/// 30/10 and 20/10 stand a headway more at one end (`Network::line_end_k`); a move once dropped that stand, a train
/// of the fleet and the other run's own timetables.
#[test]
fn a_local_moved_later_keeps_its_runs_other_timetables() {
    const DAY: f64 = 86400.0;
    for (hl, hx) in [(30.0f32, 10.0f32), (20.0, 10.0), (30.0, 30.0)] {
        let (mut w, n, local, express) = shinkansen();
        for (id, h) in [(local, hl), (express, hx)] {
            set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
        }
        set_passing(&mut w, &n[1..6], true);
        // (a move is of one day's departure until T-4547 keys it by the time of day: `retime` times the reference day)
        let day = DAY_REF as f64 * DAY;
        let (a, b) = (day + 6.0 * 3600.0, day + 14.0 * 3600.0);
        // each departure's timetable by what it holds (the variants' numbers may be dealt again)
        let vars = |w: &TrackWorld| -> Vec<(u8, u64, Vec<u64>)> {
            let ls = &w.svc.lines[local as usize];
            let tr = w.svc.line_trips(&w.net, local as usize, a, b);
            let own = |t: &Trip| ls.prof_of(t.run as usize, t.level as usize, t.var).phases.iter().map(|p| p.t.to_bits()).collect::<Vec<u64>>();
            tr.iter().map(|t| (t.run, t.dep.to_bits(), own(t))).collect::<std::collections::BTreeSet<_>>().into_iter().collect()
        };
        let before = vars(&w);
        let timed = w.svc.clone();
        let ts = w.svc.line_trips(&w.net, local as usize, a + 3.0 * 3600.0, a + 5.0 * 3600.0);
        // the train on its own timetable that can move furthest later
        let room = |w: &TrackWorld, t: &Trip| w.move_range(local, t.run, t.dep).map_or(0.0, |r| r.hi);
        let t = *ts.iter().filter(|t| t.run == 0 && t.var > 0).max_by(|x, y| room(&w, x).total_cmp(&room(&w, y))).expect("a local with its own timetable");
        let mut moved_by = 0.0;
        for _ in 0..60 {
            match w.move_op(local, t.run, t.dep, 30.0) {
                Ok(Some(op)) => {
                    w.apply(op).unwrap();
                    moved_by += 30.0;
                }
                _ => break,
            }
        }
        let moved_by = w.move_range(local, t.run, t.dep).unwrap().now.max(moved_by * 0.0);
        eprintln!("{hl}/{hx}: local moved {moved_by:.0} s later; own timetable {}", t.var);
        assert!(moved_by > 0.0, "{hl}/{hx}: the local can move");
        let after = vars(&w);
        let diff: Vec<_> = before.iter().zip(&after).filter(|(x, y)| x != y).collect();
        // the expresses the move took along pass other locals than before: those timed with them, then or now, may change too
        let train = |l: u32, run: u8, key: f64| w.svc.train_at(&w.net, l as usize, run, key);
        let took = w.svc.moves_of(express as usize).iter().filter(|m| m.kind == moves::MoveKind::With).filter_map(|m| train(express, m.run, m.at)).collect::<Vec<_>>();
        let may: Vec<Train> = took.iter().flat_map(|&x| timed.partners(x).into_iter().chain(w.svc.partners(x))).filter(|x| x.line == local).collect();
        let lat = w.svc.lattice(&w.net, local as usize).unwrap();
        for (x, _) in &diff {
            let dep = f64::from_bits(x.1);
            let me = train(local, x.0, moves::key_of(dep, lat.shift + lat.lead)).unwrap();
            assert!((x.0 == t.run && dep == t.dep) || may.contains(&me), "{hl}/{hx}: run {} at {dep}: only the moved train's timetable and those of its expresses' other locals may change: {may:?}", x.0);
        }
        let now = *w.svc.line_trips(&w.net, local as usize, t.draw - 600.0, t.draw + 3.0 * 3600.0).iter().find(|x| x.run == t.run && x.dep == t.dep).unwrap();
        assert!(now.next.is_some_and(|nx| now.end <= nx + 1e-3), "{hl}/{hx}: it makes its next departure ({:?} < {:?})", now.end, now.next);
        // a load keeps `line_end_k`: the moved train is timed on it, as before the save
        let back = TrackWorld::new(super::super::save::decode(&super::super::save::encode(&w.net)).unwrap());
        let gaps = |tw: &TrackWorld| -> [[f64; 2]; SLOTS] {
            std::array::from_fn(|lev| [0, 1].map(|r| tw.svc.lines[local as usize].gaps_s(&tw.net, local as usize, lev, r)))
        };
        assert_eq!(gaps(&back), gaps(&w), "{hl}/{hx}: gaps_s after a load");
        assert_eq!(back.svc.line_trips(&back.net, local as usize, a, b), w.svc.line_trips(&w.net, local as usize, a, b), "{hl}/{hx}: the trips after a load");
    }
}

/// 30/8, where the locals of one run stand a headway more at its end (`gaps_s`), with every one of that run's
/// departures moved earlier (as the gap pass can move them): there is no unmoved train to size `line_end_k` on, and
/// each moved train whose own waits leave it short of its next departure runs the slot's timetable (`floor`).
#[test]
fn a_run_moved_whole_makes_its_next_departures() {
    let (mut w, n, local, express) = shinkansen();
    for (id, h) in [(local, 30.0f32), (express, 8.0)] {
        set_headway(&mut w, id, [60.0 / h, 60.0 / h, 0.0]);
    }
    set_passing(&mut w, &n[1..6], true);
    let r = (0..2).find(|&r| w.svc.lines[local as usize].gaps_s(&w.net, local as usize, 0, r) > 0.0).expect("a run standing a headway more") as u8;
    let lat = w.svc.lattice(&w.net, local as usize).unwrap();
    let day = DAY_REF as f64 * 86400.0;
    let mut keys = std::collections::BTreeMap::new();
    for t in w.svc.line_trips(&w.net, local as usize, day - 4.0 * 3600.0, day + 28.0 * 3600.0).iter().filter(|t| t.run == r) {
        let key = moves::key_of(t.dep, lat.shift + lat.lead);
        keys.entry((key * 10.0).round() as i64).or_insert(Move::new(r, key, -60.0, moves::MoveKind::Own, lat.row_at(t.dep) as u8));
    }
    w.set_moves(local as usize, keys.into_values().collect());
    w.retime();
    let lat = w.svc.lattice(&w.net, local as usize).map(|x| weekday(&x)).unwrap();
    let moved = moved_places(&lat, &w.svc.moves_of(local as usize), r as usize);
    let left: Vec<(f64, u32)> = day_deps(&lat, &[], r as usize)[0].iter().filter(|d| !moved[0].contains(&d.2)).map(|d| (d.0 - day, d.2)).collect();
    let eff: Vec<(f64, f32)> = w.svc.moves_of(local as usize).iter().map(|m| (m.at, m.secs)).collect();
    assert!(left.is_empty(), "every departure of run {r} moved: unmoved {left:?}, moves {eff:?}");
    // a train missing its next departure stands at the end for the one after, a headway more
    let ls = &w.svc.lines[local as usize];
    let hw = 3600.0 / w.net.line_tph[local as usize][0] as f64;
    let most = slot_stand(&w.net, &w.svc, local as usize, r as usize, 0) + ls.gaps_s(&w.net, local as usize, 0, r as usize) + 0.5 * hw;
    let trips = w.svc.line_trips(&w.net, local as usize, day + 6.0 * 3600.0, day + 14.0 * 3600.0);
    let stands: Vec<(u8, f64)> = trips.iter().filter(|t| t.run == r && t.level == 0).map(|t| (t.var, t.next.map_or(f64::INFINITY, |nx| nx - t.draw - ls.prof_of(r as usize, 0, t.var).duration))).collect();
    assert!(!stands.is_empty() && stands.iter().all(|s| s.1 >= TURN_MIN_S - 1.0 && s.1 <= most), "run {r}'s moved locals (timetable, stand at the end) over {most:.0} s: {stands:.0?}");
}

/// The weekday departures of `local` that the slot's timetable would run and its own timetables don't.
fn missed_trips(w: &mut TrackWorld, local: u32) -> std::collections::BTreeSet<(u8, u64)> {
    let l = local as usize;
    let day = DAY_REF as f64 * DAY;
    let run = |w: &TrackWorld| w.svc.line_trips(&w.net, l, day, day + DAY).iter().map(|t| (t.run, t.dep.to_bits())).collect::<std::collections::BTreeSet<_>>();
    let own = run(w);
    // (an untimed line runs every train on the slot's timetable)
    let timed = w.svc.lines.make_mut(l).timed.take();
    let shared = run(w);
    w.svc.lines.make_mut(l).timed = timed;
    shared.difference(&own).copied().collect()
}

/// T-8089, docs/track-and-service.md "The floor": with no end wait to store, the locals leave right behind their expresses
/// when one is short of time, so none misses a trip (19 at each phase with the full gap), no express runs through a local and
/// no local leaves a station well before the one ahead of it.
fn late_locals_at_a_merge_leave_right_behind() {
    let (mut w, n, local, express) = shinkansen_joined(true);
    for id in [local, express] {
        w.apply(Op::AutoTrains { id, auto: None, trains: Some([10, 10, 0]) }).unwrap();
    }
    set_passing(&mut w, &n[1..6], true);
    let h = 3600.0 / w.net.line_tph[express as usize][0] as f64;
    let t0 = DAY_REF as f64 * DAY + 8.0 * 3600.0;
    for k in [8, 18, 19] {
        w.net.line_phase[express as usize][0] = (h * k as f64 / 24.0) as f32;
        w.svc.forget_timing();
        w.end_k_owed = vec![local, express];
        w.retime();
        assert!(w.net.end_k_of(local as usize).iter().all(Option::is_none), "the local stores no end wait");
        assert_eq!(missed_trips(&mut w, local).len(), 0, "phase {k}/24: trips missed");
        // (`bad_passes` holds each local to the full gap: these leave sooner, but after the express)
        let (short, _) = bad_passes(&w, local, express, &n, &n[1..6], t0, t0 + 4.0 * 3600.0, false);
        assert!(!short.is_empty(), "phase {k}/24: no local leaves right behind an express");
        assert!(!short.iter().any(|b| b.contains("through")), "phase {k}/24: {:?}", &short[..short.len().min(4)]);
        let locals = w.svc.line_trips(&w.net, local as usize, t0, t0 + 4.0 * 3600.0);
        for r in 0..2u8 {
            let order: Vec<u32> = if r == 0 { n.to_vec() } else { n.iter().rev().copied().collect() };
            let mut at: Vec<_> = locals.iter().filter(|t| t.run == r).map(|t| at_nodes(&w, t, &order, false)).collect();
            at.sort_by(|a, b| a[0].1.total_cmp(&b[0].1));
            let ahead = at.windows(2).flat_map(|p| (0..order.len() - 1).map(|i| p[0][i].1 - p[1][i].1)).fold(0.0, f64::max);
            assert!(ahead <= 60.0, "phase {k}/24, run {r}: a local leaves {ahead:.0} s before the one ahead");
        }
    }
}

/// T-8028, docs/track-and-service.md "The floor": count lines that share a merge store no end wait, so a moved express
/// can hold a local it newly meets past its next departure, even leaving right behind it: with few expresses a wait is
/// long. At phases where one does, moving it costs no more trips (which departure the fleet misses can change, so they
/// are counted).
fn a_moved_express_costs_its_local_no_trip() {
    let (mut w, n, local, express) = shinkansen_joined(true);
    for (id, k) in [(local, 12), (express, 3)] {
        w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
    }
    set_passing(&mut w, &n[1..6], true);
    assert!(w.svc.cap.shares_merge(&w.net, local));
    let h = 3600.0 / w.net.line_tph[express as usize][0] as f64;
    // the departures of unmoved locals that run the slot's average waits
    let average = |w: &TrackWorld| w.svc.ref_trips(&w.net, local as usize).iter().filter(|t| t.var == 0 && t.moved == 0.0).map(|t| (t.run, t.dep.to_bits())).collect::<std::collections::BTreeSet<_>>();
    let mut put_back = 0;
    for k in [4, 11, 12, 20] {
        w.net.line_phase[express as usize][0] = (h * k as f64 / 24.0) as f32;
        w.svc.forget_timing();
        w.end_k_owed = vec![local, express];
        w.retime();
        assert!(w.net.end_k_of(local as usize).iter().all(Option::is_none), "the local stores no end wait");
        let before = missed_trips(&mut w, local).len();
        let t0 = DAY_REF as f64 * DAY + 8.0 * 3600.0;
        let x = *w.svc.line_trips(&w.net, express as usize, t0, t0 + 3600.0).iter().find(|t| t.run == 0).unwrap();
        let was = average(&w);
        let op = w.move_op(express, x.run, x.dep, -120.0).unwrap().expect("the express moves");
        w.apply(op).unwrap();
        let after = missed_trips(&mut w, local).len();
        assert!(after <= before, "phase {k}/24: {before} trips missed before the move, {after} after");
        put_back += average(&w).difference(&was).count();
        w.undo().unwrap().unwrap();
    }
    assert!(put_back > 0, "no unmoved local went back to the average waits");
}

/// T-7200: `line_rows` gives the wait at each end as a part of the round trip in the same row: without them it is the
/// trip of its slot's runs and turnarounds alone. A line that stores no wait gives exactly 0.
#[test]
fn t7200_line_rows_carry_each_ends_wait() {
    use crate::track::wasm::TrackApi;
    let check = |w: TrackWorld, local: u32, express: u32, headway: Option<f64>| {
        let a = TrackApi::of_world(w);
        let (net, li) = (&a.w.net, local as usize);
        let (ls, slots) = (&a.w.svc.lines[li], net.row_slots(li));
        let figs = a.line_rows(local);
        let rows: Vec<&[f64]> = figs.chunks(figs.len() / slots.len()).collect();
        let [k0, k1] = net.end_k_of(li)[0].unwrap();
        let gap = headway.unwrap_or(ls.round_trip[0] / net.trains_at(li, 0) as f64);
        assert!((rows[0][5] - k0 as f64 * gap).abs() < 1e-6 && (rows[0][6] - k1 as f64 * gap).abs() < 1e-6, "{k0} and {k1} gaps of {gap} s: {:?}", rows[0]);
        for (f, (_, slots)) in rows.iter().zip(&slots).filter(|(f, _)| f[1] > 0.0) {
            let lev = *slots.iter().find(|&&s| ls.round_trip[s] == f[0]).unwrap();
            let base = ls.round_trip_of(ls.runs[0].prof[lev].duration, ls.runs[1].prof[lev].duration, ls.close_stands());
            assert!((f[0] - f[5] - f[6] - base).abs() < 1e-6, "slot {lev}: {f:?} without its waits is not {base}");
        }
        let fast = a.line_rows(express);
        assert!(fast.chunks(rows[0].len()).all(|f| f[5..] == [0.0, 0.0]), "the express waits at no end: {fast:?}");
    };

    let (mut w, n, local, express) = shinkansen();
    for (id, h) in [(local, 600u32), (express, 1800u32)] {
        let k = w.net.line_trains[id as usize].unwrap_or([6, 6, 0]);
        w.apply(Op::AutoTrains { id, auto: Some([h, h, 0]), trains: Some(k) }).unwrap();
    }
    set_passing(&mut w, &n[1..6], true);
    assert!(w.net.end_k_of(local as usize)[0].is_some_and(|[a, b]| a + b > 0), "10/30 local needs gaps");
    check(w, local, express, Some(600.0));

    let (mut w, n, local, express) = shinkansen();
    for (id, k) in [(local, 22u32), (express, 24)] {
        w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
    }
    set_passing(&mut w, &n[1..6], true);
    let h = 3600.0 / w.net.line_tph[express as usize][0] as f64;
    let has_k = |w: &TrackWorld| w.net.end_k_of(local as usize)[0].is_some_and(|[a, b]| a + b > 0);
    for step in 1..24 {
        if has_k(&w) {
            break;
        }
        let off = (h * step as f64 / 24.0) as f32;
        w.apply(Op::Nudge(vec![crate::track::nudge::NudgeSet { line: express, weekend: false, slot: 0, offset: Some(Some(off)), phase: Some(off) }])).unwrap();
    }
    assert!(has_k(&w), "22/24 pair should need k > 0 at some phase");
    check(w, local, express, None);
}

/// T-7202: headway lines store whole-gap end stands in `Network::line_end_k` (saved in `LEK1`),
/// rest across retimes and same-ends rebuilds when nothing is owed, reload identically (including
/// from below `END_GAPS_LEVEL`), undo without searching, count standing trains whole in
/// `busy_trains`, and keep the weekday wait in seconds on weekends.
#[test]
fn t7202_headway_end_gaps_are_stored() {
    let (mut w, n, local, express) = shinkansen();
    for (id, h) in [(local, 600u32), (express, 1800u32)] {
        let k = w.net.line_trains[id as usize].unwrap_or([6, 6, 0]);
        w.apply(Op::AutoTrains { id, auto: Some([h, h, 0]), trains: Some(k) }).unwrap();
    }
    set_passing(&mut w, &n[1..6], true);
    let li = local as usize;
    let ek = w.net.end_k_of(li);
    let k0 = ek[0].expect("10/30 local stores headway end gaps");
    assert!(k0[0] + k0[1] > 0, "10/30 local needs gaps > 0: {ek:?}");
    let rt = w.svc.lines[li].round_trip;
    let tr = w.net.line_trains[li];
    let t0 = 86400.0 + 8.0 * 3600.0;
    let trips = w.svc.line_trips(&w.net, li, t0, t0 + 4.0 * 3600.0);

    // Retime with nothing owed moves nothing.
    w.retime();
    assert_eq!(w.net.end_k_of(li), ek, "retime with nothing owed kept end_k");
    assert_eq!(w.svc.lines[li].round_trip, rt, "retime with nothing owed kept round_trip");
    assert_eq!(w.net.line_trains[li], tr, "retime with nothing owed kept trains");

    // Rebuild with same ends keeps stored gaps, round trip and train count.
    let d = w.net.line_data(local).unwrap();
    w.apply(Op::Line { id: local, data: Some(d) }).unwrap();
    assert_eq!(w.net.end_k_of(li), ek, "same-ends rebuild kept end_k");
    assert_eq!(w.svc.lines[li].round_trip, rt, "same-ends rebuild kept round_trip");
    assert_eq!(w.net.line_trains[li], tr, "same-ends rebuild kept trains");

    // Save and load give identical gaps, round trip, trains, trips and save bytes.
    let bytes = crate::track::save::encode(&w.net);
    let back = TrackWorld::new(crate::track::save::decode(&bytes).unwrap());
    assert_eq!(back.net.end_k_of(li), ek, "reload kept end_k");
    assert_eq!(back.svc.lines[li].round_trip, rt, "reload kept round_trip");
    assert_eq!(back.net.line_trains[li], tr, "reload kept trains");
    assert_eq!(back.svc.line_trips(&back.net, li, t0, t0 + 4.0 * 3600.0), trips, "reload kept trips");
    assert_eq!(crate::track::save::encode(&back.net), bytes, "reload kept save bytes");

    // Same save read below END_GAPS_LEVEL works out the same gaps once.
    let old = TrackWorld::new(crate::track::save::decode_at(&bytes, crate::track::save::END_GAPS_LEVEL - 1).unwrap());
    assert_eq!(old.net.end_k_of(li), ek, "old save worked out same end_k");
    assert_eq!(old.svc.lines[li].round_trip, rt, "old save worked out same round_trip");
    assert_eq!(old.net.line_trains[li], tr, "old save worked out same trains");

    // busy_trains at own headway is round_trip / headway, and at a lower rate still counts standing trains whole.
    let ls = &w.svc.lines[li];
    let hw = 600.0;
    let own_tph = 3600.0 / hw;
    let k_sum = (k0[0] + k0[1]) as f64;
    let busy_own = ls.busy_trains(&w.net, li, 0, rt[0], own_tph);
    assert!((busy_own - rt[0] / hw).abs() < 1e-9, "busy_trains at own headway: {busy_own} vs {}", rt[0] / hw);
    let half_tph = own_tph * 0.5;
    let busy_half = ls.busy_trains(&w.net, li, 0, rt[0], half_tph);
    let want_half = (rt[0] - k_sum * hw) * half_tph / 3600.0 + k_sum;
    assert!((busy_half - want_half).abs() < 1e-9, "busy_trains at lower rate: {busy_half} vs {want_half}");

    // Undo of an edit that moved the gaps puts them back without a search.
    let searches = || END_K_SEARCHES.with(|c| c.get());
    w.apply(Op::AutoTrains { id: local, auto: Some([0, 0, 0]), trains: Some([0, 0, 0]) }).unwrap();
    assert_eq!(w.net.end_k_of(li), [None; SLOTS], "turning off cleared end_k");
    let before_undo = searches();
    assert!(w.undo().is_some());
    assert_eq!(searches(), before_undo, "found undo ran no end_k search");
    assert_eq!(w.net.end_k_of(li), ek, "undo restored end_k");
    assert_eq!(w.svc.lines[li].round_trip, rt, "undo restored round_trip");

    // Weekends (one line only -> keeps wait; both lines -> keeps wait):
    // Setting only local's own weekends keeps the weekday timing without re-searching end_k,
    // so local keeps its stored gaps and fleet; reload agrees.
    let before_wk = searches();
    w.apply(Op::Weekend { id: local, weekend: crate::track::net::Weekend { share: 100, counts: tr, headways: [1200, 1200, 0] } }).unwrap();
    assert_eq!(searches(), before_wk, "one-line weekend edit ran no end_k search");
    assert!(w.net.rest_solved, "weekends are settled on their own");
    assert_eq!(w.net.end_k_of(li), ek, "one-line weekend edit kept local end_k");
    assert_eq!(w.net.line_trains[li], tr, "one-line weekend edit kept local fleet");
    let bytes_one = crate::track::save::encode(&w.net);
    let back_one = TrackWorld::new(crate::track::save::decode(&bytes_one).unwrap());
    assert_eq!(back_one.net.end_k_of(li), ek, "one-line weekend reload kept end_k");
    assert_eq!(back_one.net.line_tph_rest[li], w.net.line_tph_rest[li], "one-line weekend reload kept line_tph_rest");

    // Both lines with their own weekends: local still keeps its stored gaps and fleet, with slower weekend
    // headway keeping weekday wait seconds, and no end_k search.
    let before_wk2 = searches();
    w.apply(Op::Weekend { id: express, weekend: crate::track::net::Weekend { share: 50, counts: None, headways: [0; 3] } }).unwrap();
    assert_eq!(searches(), before_wk2, "both-lines weekend edit ran no end_k search");
    assert_eq!(w.net.end_k_of(li), ek, "both-lines weekend edit restored local end_k");
    assert_eq!(w.net.line_trains[li], tr, "both-lines weekend edit restored local fleet");
    let lost_both = w.svc.line_trips(&w.net, li, t0, t0 + 4.0 * 3600.0).iter().filter(|t| t.next.is_none() && t.dep < t0 + 3.0 * 3600.0).count();
    assert_eq!(lost_both, 0, "every local takes its next departure after both-lines weekend edit");
    let wk_tph = w.net.line_tph_rest[li];
    let wk_cnt = w.weekend_counts(li);
    let wk_stand = [0, 1].map(|r| w.svc.lines[li].gaps_s(&w.net, li, 0, r));
    // While placing weekends (`placing_rest` swaps `line_tph` and `line_tph_rest`), `gaps_s` still reads weekday seconds.
    std::mem::swap(&mut w.net.line_tph, &mut w.net.line_tph_rest);
    w.net.placing_rest = true;
    let placing_stand = [0, 1].map(|r| w.svc.lines[li].gaps_s(&w.net, li, 0, r));
    w.net.placing_rest = false;
    std::mem::swap(&mut w.net.line_tph, &mut w.net.line_tph_rest);
    assert_eq!(placing_stand, wk_stand, "end_room during place_weekend sees weekday wait seconds");

    let bytes_w = crate::track::save::encode(&w.net);
    let back_w = TrackWorld::new(crate::track::save::decode(&bytes_w).unwrap());
    assert_eq!(back_w.net.line_tph_rest[li], wk_tph, "weekend reload kept line_tph_rest");
    assert_eq!(back_w.weekend_counts(li), wk_cnt, "weekend reload kept weekend_counts");
    assert_eq!([0, 1].map(|r| back_w.svc.lines[li].gaps_s(&back_w.net, li, 0, r)), wk_stand, "weekend reload kept gaps_s");

    let old_w = TrackWorld::new(crate::track::save::decode_at(&bytes_w, crate::track::save::END_GAPS_LEVEL - 1).unwrap());
    assert_eq!(old_w.net.line_tph_rest[li], wk_tph, "old-level weekend load kept line_tph_rest");
    assert_eq!(old_w.weekend_counts(li), wk_cnt, "old-level weekend load kept weekend_counts");
    assert_eq!([0, 1].map(|r| old_w.svc.lines[li].gaps_s(&old_w.net, li, 0, r)), wk_stand, "old-level weekend load kept gaps_s");

    // Count line: a weekend edit runs no end_k search and leaves line_end_k and weekday rates unchanged.
    let (mut wc, nc, loc_c, exp_c) = shinkansen();
    for (id, k) in [(loc_c, 22u32), (exp_c, 24)] {
        wc.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
    }
    set_passing(&mut wc, &nc[1..6], true);
    let hc = 3600.0 / wc.net.line_tph[exp_c as usize][0] as f64;
    for step in 1..24 {
        if wc.net.end_k_of(loc_c as usize)[0].is_some_and(|[a, b]| a + b > 0) {
            break;
        }
        let off = (hc * step as f64 / 24.0) as f32;
        wc.apply(Op::Nudge(vec![crate::track::nudge::NudgeSet { line: exp_c, weekend: false, slot: 0, offset: Some(Some(off)), phase: Some(off) }])).unwrap();
    }
    assert!(wc.net.end_k_of(loc_c as usize)[0].is_some_and(|[a, b]| a + b > 0), "count local should have k > 0");
    let ek_c = wc.net.end_k_of(loc_c as usize);
    let tph_c = wc.net.line_tph[loc_c as usize];
    let before_c = searches();
    wc.apply(Op::Weekend { id: loc_c, weekend: crate::track::net::Weekend { share: 50, counts: None, headways: [0; 3] } }).unwrap();
    assert_eq!(searches(), before_c, "count-line weekend edit ran no end_k search");
    assert_eq!(wc.net.end_k_of(loc_c as usize), ek_c, "count-line weekend edit kept end_k");
    assert_eq!(wc.net.line_tph[loc_c as usize], tph_c, "count-line weekend edit kept weekday rates");
    wc.apply(Op::Weekend { id: exp_c, weekend: crate::track::net::Weekend { share: 50, counts: None, headways: [0; 3] } }).unwrap();
    assert_eq!(searches(), before_c, "partner weekend edit ran no end_k search");
    assert_eq!(wc.net.end_k_of(loc_c as usize), ek_c, "partner weekend edit kept end_k");
    assert_eq!(wc.net.line_tph[loc_c as usize], tph_c, "partner weekend edit kept weekday rates");
}

/// T-7202: in a multi-click owed run where click 1 owes `local` and click 2 changes a line sharing
/// only plain track with `local`, undoing click 2 settles as an edit and still searches `local`
/// (`Rates::searched`), leaving the same gaps, round trip and rates as click 1 alone.
#[test]
fn t7202_undo_of_a_later_click_sizes_the_wait_again() {
    let setup = || {
        let (mut w, n, local, express) = shinkansen();
        for (id, h) in [(local, 600u32), (express, 1800u32)] {
            let k = w.net.line_trains[id as usize].unwrap_or([6, 6, 0]);
            w.apply(Op::AutoTrains { id, auto: Some([h, h, 0]), trains: Some(k) }).unwrap();
        }
        set_passing(&mut w, &n[1..6], true);
        // Add a third line on plain track n[0]..n[1] (no passing station or merge with local).
        let plain = crate::track::tests::headway_line(&mut w, &[n[0], n[1]], [1.0, 1.0, 0.0]);
        (w, n, local, express, plain)
    };

    // Baseline: click 1 alone (lower local's speed limit slightly so it owes local).
    let (mut w1, _, local1, _, _) = setup();
    let mut d1 = w1.net.line_data(local1).unwrap();
    d1.limit = 155;
    assert!(matches!(w1.commit_local(Op::Line { id: local1, data: Some(d1.clone()) }).unwrap(), crate::track::world::Local::Answered(_)));
    w1.settle_owed();

    // Two clicks in one owed run: click 1 on local, click 2 on plain (shares only plain track with local), then undo click 2.
    let (mut w2, _, local2, _, plain2) = setup();
    assert!(matches!(w2.commit_local(Op::Line { id: local2, data: Some(d1) }).unwrap(), crate::track::world::Local::Answered(_)));
    let mut dp = w2.net.line_data(plain2).unwrap();
    dp.limit = 150;
    assert!(matches!(w2.commit_local(Op::Line { id: plain2, data: Some(dp) }).unwrap(), crate::track::world::Local::Answered(_)));
    w2.settle_owed();
    let searches = || END_K_SEARCHES.with(|c| c.get());
    let before_undo = searches();
    assert!(w2.undo().is_some());
    assert!(searches() > before_undo, "undoing click 2 of a multi-click run searched again");
    assert_eq!(w2.net.end_k_of(local2 as usize), w1.net.end_k_of(local1 as usize), "same end_k as click 1 alone");
    assert_eq!(w2.svc.lines[local2 as usize].round_trip, w1.svc.lines[local1 as usize].round_trip, "same round_trip as click 1 alone");
    assert_eq!(w2.net.line_tph[local2 as usize], w1.net.line_tph[local1 as usize], "same line_tph as click 1 alone");
}

/// T-7202: switching game periods (`reslot`, 5 periods to 3) owes every line one search so the
/// joined row's end gaps match its new headway, and undoing restores the 5-period gaps without searching.
#[test]
fn t7202_reslot_searches_and_undo_restores_gaps() {
    let (mut w, n, local, express) = shinkansen();
    // Switch to 5 game-wide periods first, then configure 10/30 headway pair on all active periods.
    let op5 = w.rows_ops(None, 5).expect("switch to 5 periods");
    w.apply(op5).unwrap();
    for (id, h) in [(local, 600u32), (express, 1800u32)] {
        let mut d = w.net.line_data(id).unwrap();
        d.auto = Some([h, h, 0]);
        d.x.auto = [h, h];
        d.trains = Some([6, 6, 0]);
        d.x.trains = [6, 6];
        w.apply(Op::Line { id, data: Some(d) }).unwrap();
    }
    set_passing(&mut w, &n[1..6], true);
    let li = local as usize;
    let ek5 = w.net.end_k_of(li);
    let rt5 = w.svc.lines[li].round_trip;
    assert!(ek5[0].is_some_and(|[a, b]| a + b > 0), "5-period local stores end gaps: {ek5:?}");

    // Switch 5 periods -> 3 periods: `reslot` searches every line once.
    let searches = || END_K_SEARCHES.with(|c| c.get());
    let before_reslot = searches();
    let op3 = w.rows_ops(None, 3).expect("switch to 3 periods");
    w.apply(op3).unwrap();
    assert!(searches() > before_reslot, "reslot 5 -> 3 ran an end_k search");
    let ek3 = w.net.end_k_of(li);
    assert!(ek3[0].is_some_and(|[a, b]| a + b > 0), "3-period local keeps valid end gaps: {ek3:?}");

    // Undo puts 5-period stored gaps and round trips back without searching.
    let before_undo = searches();
    assert!(w.undo().is_some());
    assert_eq!(searches(), before_undo, "undo of reslot ran no end_k search");
    assert_eq!(w.net.end_k_of(li), ek5, "undo of reslot restored 5-period end_k");
    assert_eq!(w.svc.lines[li].round_trip, rt5, "undo of reslot restored 5-period round_trip");
}

/// T-5039: a headway line timed with another at passing stations whose round trip is up to 0.5%
/// over whole headways (`AUTO_SLACK`) used to run a slightly longer headway, drifting against its
/// partner all day until locals missed their next departure and `own_ends` added a headway at each
/// end (14 trains where 13 keep 10 minutes). Neither side stretches while timed at passing stations.
#[test]
fn stretched_headway_at_passing_stations_stays_in_step() {
    use super::super::world::{auto_trains, AUTO_SLACK};
    let setup = || {
        let (mut w, n, local, express) = shinkansen();
        for id in [local, express] {
            let k = w.net.line_trains[id as usize].unwrap_or([6, 6, 0]);
            w.apply(Op::AutoTrains { id, auto: Some([600, 600, 0]), trains: Some(k) }).unwrap();
        }
        set_passing(&mut w, &n[1..6], true);
        (w, n, local, express)
    };
    let nudge_into_slack = |w: &mut TrackWorld, id: u32| -> u32 {
        let rt = w.svc.lines[id as usize].round_trip[0];
        let k = (rt / 600.0).floor() as u32;
        let k = if rt > k as f64 * 600.0 && rt <= k as f64 * 600.0 * AUTO_SLACK { k } else { k + 1 };
        // put round_trip ~15 s over k * 600 (inside 0.5% AUTO_SLACK) by adjusting turnaround
        let target = k as f64 * 600.0 + 15.0;
        for _ in 0..4 {
            let cur = w.svc.lines[id as usize].round_trip[0];
            if cur > k as f64 * 600.0 + 2.0 && cur <= k as f64 * 600.0 * AUTO_SLACK - 1.0 {
                break;
            }
            let d = w.net.odd_stand(id, |s| s.1 = (s.1 as f64 + 0.45 * (target - cur)).max(60.0) as f32);
            w.apply(Op::Line { id, data: Some(d) }).unwrap();
        }
        let rt2 = w.svc.lines[id as usize].round_trip[0];
        assert!(rt2 > k as f64 * 600.0 && rt2 <= k as f64 * 600.0 * AUTO_SLACK, "line {id}: round trip {rt2:.1} s inside AUTO_SLACK above {k}*600");
        assert_eq!(auto_trains(rt2, 600), k, "AUTO_SLACK alone would stretch line {id} to {k} trains");
        k
    };
    // Both the slower line (local) and the faster line (express) pushed into the 0.5% slack window
    for stretch_local in [true, false] {
        let (mut w, n, local, express) = setup();
        let who = if stretch_local { local } else { express };
        let k = nudge_into_slack(&mut w, who);
        let fleet = w.net.line_trains[who as usize].unwrap()[0];
        assert_eq!(fleet, k + 1, "stretch_local={stretch_local}: takes k+1={} trains to keep 600 s, not stretched {k} or extra-headway {}", k + 1, k + 2);
        for id in [local, express] {
            let hw = 3600.0 / w.net.line_tph[id as usize][0] as f64;
            assert!((hw - 600.0).abs() < 1e-3, "stretch_local={stretch_local}: line {id} keeps exact 600 s headway, got {hw:.4} s");
        }
        assert_eq!([0, 1].map(|r| w.svc.lines[local as usize].gaps_s(&w.net, local as usize, 0, r)), [0.0, 0.0], "stretch_local={stretch_local}: no headway more at the ends");
        let t0 = 86400.0 + 8.0 * 3600.0;
        let (bad, good) = bad_passes(&w, local, express, &n, &n[1..6], t0, t0 + 4.0 * 3600.0, false);
        assert!(good >= 8 && bad.is_empty(), "stretch_local={stretch_local}: {good} good, {} bad: {:?}", bad.len(), &bad[..bad.len().min(4)]);
        let trips = w.svc.line_trips(&w.net, local as usize, t0, t0 + 4.0 * 3600.0);
        let lost = trips.iter().filter(|t| t.next.is_none() && t.dep < t0 + 3.0 * 3600.0).count();
        assert_eq!(lost, 0, "stretch_local={stretch_local}: every local takes its next departure");
    }
    // Without a partner at passing stations, AUTO_SLACK still holds (T-2607)
    let (mut w, _, local, express) = setup();
    let k = nudge_into_slack(&mut w, express);
    w.apply(Op::AutoTrains { id: local, auto: Some([0, 0, 0]), trains: Some([0, 0, 0]) }).unwrap();
    assert_eq!(w.net.line_trains[express as usize].unwrap()[0], k, "without a partner at passing stations AUTO_SLACK still keeps {k} trains");
}

/// T-4858 (notes/T-4369.md): passing at C only (one middle passing station) used to leave expresses
/// catching locals past C untimed (5-7 bad passes per direction in 4 h on count lines). `tail_follow`
/// now times expresses behind locals past the last passing station.
#[test]
fn t4858_single_passing_station_times_express_after_it() {
    for counts in [None, Some((12u32, 9u32))] {
        let (mut w, n, local, express) = shinkansen();
        for id in [local, express] {
            match counts {
                None => set_headway(&mut w, id, [6.0, 6.0, 0.0]),
                Some((kl, kx)) => {
                    let k = if id == local { kl } else { kx };
                    w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
                }
            }
        }
        set_passing(&mut w, &[n[2]], true);
        let t0 = 86400.0 + 8.0 * 3600.0;
        let (bad, good) = bad_passes(&w, local, express, &n, &[n[2]], t0, t0 + 4.0 * 3600.0, false);
        assert!(good >= 4, "{counts:?}: expresses pass locals at C ({good})");
        if counts.is_none() {
            assert!(bad.is_empty(), "headway: {} bad passes with passing at C only, first {:?}", bad.len(), &bad[..bad.len().min(6)]);
        } else {
            // In count mode, `tail_follow` eliminates all post-C bad passes (D..G); before C the 60 km lead-in can exceed 60 s turnaround slack
            let post_c: Vec<&String> = bad.iter().filter(|m| (3..=6).any(|k| m.contains(&format!("node {}", n[k])))).collect();
            assert!(post_c.is_empty(), "count mode: {} bad passes past C, first {:?}", post_c.len(), &post_c[..post_c.len().min(6)]);
        }
    }
}

/// T-4858 (report 1795769075, different destinations): two locals with different branches sharing a
/// trunk with an express (passing at B) both wait at B and `lead_in` times the express behind both.
#[test]
fn t4858_different_destinations_two_locals_on_trunk_timed_cleanly() {
    use super::super::tests::{headway_line, terminals_at_dead_ends};
    use super::super::wasm::TrackApi;
    let mut api = TrackApi::new(-73.985, 40.758, true);
    api.set_cash(1e9);
    // 60 km trunk A (0, 0) -> J (56 km) -> D2 (70 km, 0), branch from 56 km to D1 (70 km, 5 km),
    // with 4 local stops on the shared trunk so the express gains >6 min and overtakes BOTH locals.
    assert_eq!(api.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 70_000.0, 0.0, 0.0], &[], 2, false), 0, "{}", api.issue_text());
    let trunk_e = (0..api.w.net.edge_count() as u32).find(|&e| api.w.net.edge_ok(e)).unwrap();
    assert_eq!(api.add_route(&[2.0, trunk_e as f64, 56_000.0, 0.0, 0.0, 0.0, 0.0, 70_000.0, 5_000.0, 0.0], &[], 2, false), 0, "{}", api.issue_text());
    let edge_at = |a: &TrackApi, x: f64, y: f64| {
        (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e))
            .min_by(|&p, &q| a.w.net.project(p, x, y).1.total_cmp(&a.w.net.project(q, x, y).1))
            .unwrap()
    };
    let node_near = |a: &TrackApi, x: f64, y: f64| {
        (0..a.w.net.node_count() as u32)
            .filter(|&k| a.w.net.node_ok(k))
            .min_by(|&p, &q| (a.w.net.node_x[p as usize] - x).hypot(a.w.net.node_y[p as usize] - y).total_cmp(&(a.w.net.node_x[q as usize] - x).hypot(a.w.net.node_y[q as usize] - y)))
            .unwrap()
    };
    let a_n = node_near(&api, 0.0, 0.0);
    let d2 = node_near(&api, 70_000.0, 0.0);
    let d1 = node_near(&api, 70_000.0, 5_000.0);
    let a_n = crate::track::wasm::test_util::tool_station(&mut api, a_n, 200, "A");
    let d1 = crate::track::wasm::test_util::tool_station(&mut api, d1, 200, "D1");
    let d2 = crate::track::wasm::test_util::tool_station(&mut api, d2, 200, "D2");
    let mut trunk = vec![a_n];
    for (i, x) in [11_000.0, 22_000.0, 33_000.0, 44_000.0].into_iter().enumerate() {
        let e = edge_at(&api, x, 0.0);
        assert_eq!(api.add_station(2, e, x, 0.0, 200, format!("T{i}")), 0, "{}", api.issue_text());
        trunk.push(node_near(&api, x, 0.0));
    }
    assert_eq!(api.construct_all(), 0, "{}", api.issue_text());
    let mut w = api.w;
    terminals_at_dead_ends(&mut w);
    let mut s1 = trunk.clone();
    s1.push(d1);
    let mut s2 = trunk.clone();
    s2.push(d2);
    let loc1 = headway_line(&mut w, &s1, [4.0, 4.0, 0.0]);
    let loc2 = headway_line(&mut w, &s2, [4.0, 4.0, 0.0]);
    let express = headway_line(&mut w, &[a_n, d2], [10.0, 6.0, 0.0]);
    let pass_nodes = &trunk[1..];
    set_passing(&mut w, pass_nodes, true);
    let t0 = 86400.0 + 8.0 * 3600.0;
    for (name, loc, shared) in [("loc1", loc1, &trunk[..]), ("loc2", loc2, &s2[..])] {
        let (bad, good) = bad_passes(&w, loc, express, shared, pass_nodes, t0, t0 + 4.0 * 3600.0, false);
        assert!(good >= 2, "{name}: express passes {name} on trunk ({good})");
        assert!(bad.is_empty(), "{name}: {} bad passes on shared trunk, first {:?}", bad.len(), &bad[..bad.len().min(6)]);
    }
}
