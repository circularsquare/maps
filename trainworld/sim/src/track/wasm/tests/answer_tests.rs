use super::*;

/// A running line West to East on constructed track, and blueprint track 3 km north of it that no line uses.
fn line_and_blueprint() -> (TrackApi, u32) {
    let mut a = api();
    a.set_cash(6000.0);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    assert_eq!(a.add_station(1, n0, 0.0, 0.0, 200, "West".into()), 0);
    assert_eq!(a.add_station(1, n1, 0.0, 0.0, 200, "East".into()), 0);
    crate::track::tests::terminals_at_dead_ends(&mut a.w);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[n0, n1], 4, 2, 2, 30.0, 420.0, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let ends: Vec<f64> = free(0.0, 3000.0).iter().chain(free(6000.0, 3000.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let blue = a.route_pieces[0];
    (a, blue)
}

type Seen = (Vec<f64>, Vec<f64>, Vec<f64>, u64, [u32; super::super::FLEETS], Vec<(bool, Vec<u32>)>, Vec<Vec<crate::track::service::Era>>, Vec<Vec<(u8, f64, f64)>>);

/// Everything a state reads of the model, the money, and where the trains running through an edit are drawn from.
fn seen(a: &TrackApi) -> Seen {
    let s = &a.w.svc;
    (a.nodes_info(), a.edges_info(), a.lines_info(), a.cash.to_bits(), a.fleet, s.lines.iter().map(|l| (l.running, l.trains.to_vec())).collect(), s.eras.clone(), s.shifts.clone())
}

fn station_at(a: &mut TrackApi, x: f64, y: f64) -> u32 {
    let edge = edge_under(a, x, y);
    a.add_station(2, edge, x, y, 200, String::new())
}

/// T-4272: stations placed and track deleted where no running line goes are answered before their services are
/// worked out, and once those are (`settle_owed`) the model is what the whole path leaves, edit for edit, and so
/// after undoing them all.
#[test]
fn answered_edits_end_as_the_whole_path_does() {
    let (mut a, blue) = line_and_blueprint();
    let (mut b, _) = line_and_blueprint();
    b.set_answer_first(false);
    let start = seen(&b);
    assert_eq!(seen(&a), start);
    assert!(a.w.net.edge_ok(blue));
    for (k, x) in [1500.0, 4000.0].into_iter().enumerate() {
        assert_eq!(station_at(&mut a, x, 3000.0), 0, "{}", a.issues());
        assert!(a.owes(), "station {k} answered before its services");
        assert_eq!(station_at(&mut b, x, 3000.0), 0, "{}", b.issues());
        assert!(!b.owes());
    }
    // the track between the two stations, past their platforms
    let mid = live_edges(&a).into_iter().find(|&e| a.w.net.edge_a[e as usize] != a.w.net.edge_b[e as usize] && a.w.net.lines_on_edge(e).is_empty() && !a.w.net.edge_built[e as usize] && a.w.net.edge_len[e as usize] > 2000.0).expect("the middle piece");
    let ra = a.delete_edge(mid);
    let rb = b.delete_edge(mid);
    assert_eq!((ra, rb), (0, 0), "{} / {}", a.issues(), b.issues());
    assert!(a.owes());
    assert!(a.settle_owed());
    assert!(!a.owes());
    assert_eq!(seen(&a), seen(&b), "after the services were worked out");
    for k in 0..3 {
        assert_eq!(a.undo(), 0, "undo {k}: {}", a.issues());
        assert_eq!(b.undo(), 0, "undo {k}: {}", b.issues());
        assert_eq!(seen(&a), seen(&b), "after undo {k}");
    }
    assert_eq!(seen(&a), start, "all undone");
    for k in 0..3 {
        assert_eq!(a.redo(), 0, "redo {k}");
        assert_eq!(b.redo(), 0, "redo {k}");
        assert_eq!(seen(&a), seen(&b), "after redo {k}");
    }
}

/// T-4272: an answered edit's services are worked out by the next edit that needs them, before it reads them.
#[test]
fn the_next_edit_works_out_what_is_owed_first() {
    let (mut a, _) = line_and_blueprint();
    let (mut b, _) = line_and_blueprint();
    b.set_answer_first(false);
    assert_eq!(station_at(&mut a, 2000.0, 3000.0), 0, "{}", a.issues());
    assert_eq!(station_at(&mut b, 2000.0, 3000.0), 0, "{}", b.issues());
    assert!(a.owes());
    // a train count on the running line: a whole edit
    let line = a.lines_info()[0] as u32;
    assert_eq!(a.set_train_counts(line, 3, 3, 2), 0, "{}", a.issues());
    assert_eq!(b.set_train_counts(line, 3, 3, 2), 0, "{}", b.issues());
    assert!(!a.owes());
    assert_eq!(seen(&a), seen(&b));
}

/// T-4272: a station on a running line's track can move that line's trains (its platforms change the track's capacity,
/// which the settle shares out): answered all the same, its services and the trains they need worked out after, as the
/// whole path's, the trains running through it noted where they were, and so through its undo and redo.
#[test]
fn a_station_on_a_running_lines_track_is_answered_and_ends_as_the_whole_path_does() {
    let (mut a, _) = line_and_blueprint();
    let (mut b, _) = line_and_blueprint();
    b.set_answer_first(false);
    for x in [&mut a, &mut b] {
        x.set_now(8.0 * 3600.0);
    }
    let start = seen(&b);
    assert_eq!(station_at(&mut a, 3000.0, 0.0), 0, "{}", a.issues());
    assert_eq!(station_at(&mut b, 3000.0, 0.0), 0, "{}", b.issues());
    assert!(a.owes(), "answered before its services");
    assert!(a.settle_owed());
    assert_eq!(seen(&a), seen(&b));
    let moved = seen(&b);
    assert!((&moved.5, &moved.6, &moved.7) != (&start.5, &start.6, &start.7), "the station moved the line's trains or where they run from");
    for k in 0..2 {
        assert_eq!(a.undo(), 0, "undo {k}: {}", a.issues());
        assert_eq!(b.undo(), 0, "undo {k}: {}", b.issues());
        assert_eq!(seen(&a), seen(&b), "after undo {k}");
        assert_eq!(a.redo(), 0, "redo {k}: {}", a.issues());
        assert_eq!(b.redo(), 0, "redo {k}: {}", b.issues());
        assert_eq!(seen(&a), seen(&b), "after redo {k}");
        assert_eq!(a.undo(), 0);
        assert_eq!(b.undo(), 0);
    }
    assert_eq!(seen(&a).2, start.2, "undone");
}

/// A headway line West to East on constructed track, with a constructed detour north of its middle (x 1000 to 5000 by
/// way of (3000, 4000)) that it does not run on.
fn headway_and_detour(cash: f64) -> (TrackApi, u32) {
    let mut a = api();
    a.set_cash(6000.0);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let joint = |a: &mut TrackApi, x: f64| {
        assert_eq!(a.add_point(edge_under(a, x, 0.0), x, 0.0), 0, "{}", a.issues());
        let n = &a.w.net;
        (0..n.node_count() as u32).find(|&k| n.node_ok(k) && (n.node_x[k as usize] - x).abs() < 1.0 && n.node_y[k as usize].abs() < 1.0).unwrap()
    };
    let (j1, j2) = (joint(&mut a, 1000.0), joint(&mut a, 5000.0));
    let ends = [1.0, j1 as f64, 0.0, 0.0, 0.0, 1.0, j2 as f64, 0.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[3000.0, 4000.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(1, n0, 0.0, 0.0, 200, "West".into()), 0);
    assert_eq!(a.add_station(1, n1, 0.0, 0.0, 200, "East".into()), 0);
    crate::track::tests::terminals_at_dead_ends(&mut a.w);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[n0, n1], 4, 2, 2, 30.0, 420.0, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    assert_eq!(a.set_auto_headway(id, 240, 480, 900), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.set_cash(cash);
    a.set_now(8.0 * 3600.0);
    (a, id)
}

/// T-4272: an undo right after an answered delete, before its services are worked out, ends as the whole path's: the
/// trains the delete needed are bought first, and kept.
#[test]
fn an_undo_before_the_services_buys_what_the_whole_path_bought() {
    let (mut a, _) = headway_and_detour(6000.0);
    let (mut b, _) = headway_and_detour(6000.0);
    b.set_answer_first(false);
    let mid = edge_under(&a, 3000.0, 0.0);
    assert_eq!(a.delete_edge(mid), 0, "{}", a.issues());
    assert_eq!(b.delete_edge(mid), 0, "{}", b.issues());
    assert!(a.owes());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert!(!a.owes());
    assert_eq!(seen(&a), seen(&b));
    assert!(!a.settle_owed(), "what the services touched went with the undo's own result");
}

/// The running lines short of the cars they need, as a save running more than its fleet, or lines a reload re-derived,
/// can leave them before a click.
fn short_fleet(a: &mut TrackApi) {
    let need = cars_needed(&a.w);
    a.fleet = std::array::from_fn(|k| need[k].saturating_sub(4));
    assert!(trains_to_buy(&a.w, a.fleet) > 1.0, "short");
}

/// T-4272 (review30): a station clicked while the running lines already lack cars is charged that shortfall once its
/// services are worked out, as the whole path charges it at the click (its answer never gives the cars away), and books
/// it to no line, as none of their trains rose.
#[test]
fn a_shortfall_from_before_a_click_is_charged_as_on_the_whole_path() {
    let (mut a, _) = line_and_blueprint();
    let (mut b, _) = line_and_blueprint();
    b.set_answer_first(false);
    for x in [&mut a, &mut b] {
        short_fleet(x);
    }
    let cash = a.cash;
    assert_eq!(station_at(&mut a, 2000.0, 3000.0), 0, "{}", a.issues());
    assert_eq!(station_at(&mut b, 2000.0, 3000.0), 0, "{}", b.issues());
    assert!(b.cash < cash, "the whole path bought the cars at the click");
    assert!(a.owes(), "no running line there");
    assert!(a.settle_owed());
    assert_eq!(seen(&a), seen(&b));
    let got = a.take_trains_bought();
    assert!(got.len() == 2 && got[0] == -1.0 && (got[1] - (cash - a.cash)).abs() < 1e-9, "all to no line: {got:?}, spent {}", cash - a.cash);
}

/// T-4272: a station on constructed track constructs nothing: the re-pricing of the two pieces its split leaves is no
/// purchase (it was charged before, so the click counted as paid and waited for its rows).
#[test]
fn a_station_on_constructed_track_charges_nothing() {
    let (mut a, _) = line_and_blueprint();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let cash = a.cash;
    for x in [700.0, 2300.0, 5100.0] {
        assert_eq!(station_at(&mut a, x, 3000.0), 0, "{}", a.issues());
        assert!(a.owes(), "no line runs there");
        assert_eq!(a.last_charge(), 0.0);
    }
    a.settle_owed();
    assert_eq!(a.cash, cash);
}

/// The platform node nearest (x, y).
fn platform_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32)
        .filter(|&k| n.node_ok(k) && n.platform_len(k) > 0)
        .min_by(|&p, &q| {
            let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
            d(p).total_cmp(&d(q))
        })
        .unwrap()
}

/// `line_and_blueprint` with a planned line on the blueprint track, between stations at its ends.
fn planned_line() -> (TrackApi, u32) {
    let (mut a, _) = line_and_blueprint();
    for x in [300.0, 5700.0] {
        assert_eq!(station_at(&mut a, x, 3000.0), 0, "{}", a.issues());
        a.settle_owed();
    }
    let ends = [platform_near(&a, 300.0, 3000.0), platform_near(&a, 5700.0, 3000.0)];
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &ends, 4, 2, 2, 30.0, 420.0, 0, 0x1f77b4, "Planned".into()), 0, "{}", a.issues());
    assert!(!a.w.svc.lines[id as usize].running);
    (a, id)
}

/// T-4272: an answered station on a planned line's track owes that line's services. Whatever works them out first (an
/// edit refused for money, the Build tab's quote, which trials Construct all) leaves what they touched for
/// `settle_owed`, the worker's step after the answer, which reports it as the whole path's edit would have: the line's
/// profiles and its demand, so its drawn line, rows and trips follow.
#[test]
fn what_a_refused_edit_or_a_trial_worked_out_still_reaches_settle_owed() {
    for first in ["refused", "trial"] {
        let (mut a, planned) = planned_line();
        let (mut b, _) = planned_line();
        b.set_answer_first(false);
        assert_eq!(station_at(&mut a, 3000.0, 3000.0), 0, "{}", a.issues());
        assert_eq!(station_at(&mut b, 3000.0, 3000.0), 0, "{}", b.issues());
        assert!(a.owes(), "{first}: no running line there");
        let (lines, demand) = (b.dirty_lines(), b.dirty_demand_lines());
        assert!(lines.contains(&planned), "{first}: the whole path worked the planned line out again: {lines:?}");
        if first == "refused" {
            for x in [&mut a, &mut b] {
                x.set_cash(0.0);
                assert_ne!(x.construct_all(), 0, "{first}: refused for money");
            }
        } else {
            for x in [&mut a, &mut b] {
                x.blueprint_cost_items();
            }
        }
        assert!(!a.owes(), "{first}: worked out first");
        assert!(a.settle_owed(), "{first}: left for the worker's step");
        let got = a.dirty_lines();
        assert!(lines.iter().all(|l| got.contains(l)), "{first}: {got:?} against {lines:?}");
        assert_eq!(a.take_settled_demand(), demand, "{first}");
        assert!(!a.settle_owed(), "{first}: once");
        assert_eq!(seen(&a), seen(&b), "{first}");
    }
}

/// An answered station at a joint of a running line's track recompiles the pieces there, so until its services are
/// worked out the line's runs name tracks that are gone; the readers the clock worker calls straight after (the changed
/// lines' stamps, the related lines) answer without looking those up.
#[test]
fn reads_after_a_station_at_a_joint_of_running_track_answer_before_the_settle() {
    let mut a = api();
    a.set_cash(6000.0);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let e = edge_under(&a, 3000.0, 0.0);
    assert_eq!(a.add_point(e, 3000.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station(1, n0, 0.0, 0.0, 200, "West".into()), 0);
    assert_eq!(a.add_station(1, n1, 0.0, 0.0, 200, "East".into()), 0);
    crate::track::tests::terminals_at_dead_ends(&mut a.w);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[n0, n1], 4, 2, 2, 30.0, 420.0, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.set_now(8.0 * 3600.0);
    a.set_line_stamps(true);
    if a.owes() {
        assert!(a.settle_owed());
    }
    let _ = a.take_changed_lines();
    assert_eq!(station_at(&mut a, 3000.0, 0.0), 0, "{}", a.issues());
    assert!(a.owes(), "answered before its services");
    assert!(a.w.svc.lines[l as usize].stale(&a.w.net), "its runs name track the station took away");
    let _ = a.take_changed_lines();
    let none = vec![u32::MAX; a.w.net.node_count()];
    assert!(a.line_stretch_speeds(l).is_empty() && a.line_related(l, &none).is_empty());
    assert!(a.w.net.lines_on_edge(u32::MAX).is_empty());
    assert!(a.settle_owed());
    assert!(!a.w.svc.lines[l as usize].stale(&a.w.net));
    assert!(!a.line_stretch_speeds(l).is_empty(), "its speeds again once its services are worked out");
}

/// T-4442 (her 11-27 yes): stations clicked on a running line's track one after another are owed together, the later
/// ones without waiting for the train work of those before, which runs in pieces (`settle_owed_step`): a click between
/// its pieces begins it again over both (after the settle, with the rates it set put back), ending exactly as when both
/// came before it began. On track one line uses, that
/// is also where the same clicks made slowly end. Undoing the whole run puts back exactly what was there before it,
/// also when one of its later clicks was undone and made again first.
#[test]
fn a_quick_run_on_running_track_is_worked_out_as_one_edit() {
    let make = || {
        let (mut a, _) = line_and_blueprint();
        a.set_now(8.0 * 3600.0);
        a
    };
    let (mut a, mut c, mut d, mut b) = (make(), make(), make(), make());
    b.set_answer_first(false);
    let start = seen(&b);
    let rates = |a: &TrackApi| (a.w.net.line_tph.clone(), a.w.net.line_phase.clone(), a.w.net.line_tph_rest.clone());
    let start_rates = rates(&b);
    // a: both clicks before the train work; c: the second between its pieces; d: the second after its settle
    assert_eq!(station_at(&mut a, 2000.0, 0.0), 0, "{}", a.issues());
    assert_eq!(station_at(&mut c, 2000.0, 0.0), 0, "{}", c.issues());
    assert_eq!(station_at(&mut d, 2000.0, 0.0), 0, "{}", d.issues());
    assert!(c.settle_owed_step(), "the trains running noted, more to come");
    assert!(c.settle_owed_step(), "the weekdays' services rebuilt, more to come");
    assert!(c.settle_owed_step(), "their weekend copy, more to come");
    for _ in 0..4 {
        assert!(d.settle_owed_step(), "trains noted, services, weekend copy, settle: more to come");
    }
    assert_eq!(d.owed_piece(), 4, "the timing next");
    assert!(a.w.owes_trains() && c.w.owes_trains() && d.w.owes_trains());
    assert_eq!(station_at(&mut a, 4000.0, 0.0), 0, "{}", a.issues());
    assert_eq!(station_at(&mut c, 4000.0, 0.0), 0, "{}", c.issues());
    assert_eq!(station_at(&mut d, 4000.0, 0.0), 0, "{}", d.issues());
    assert!(a.owes() && c.owes() && d.owes(), "the second click owed with the first, not worked out first");
    assert_eq!(d.cash.to_bits(), start.3, "nothing bought at a click");
    assert_eq!(a.cash.to_bits(), start.3, "nothing bought at a click");
    for x in [2000.0, 4000.0] {
        assert_eq!(station_at(&mut b, x, 0.0), 0, "{}", b.issues());
    }
    assert!(a.settle_owed());
    let mut steps = 0;
    while c.settle_owed_step() {
        steps += 1;
    }
    assert_eq!(steps, 3, "begun again: services, weekend copy, settle, then the timing");
    assert!(c.settle_owed());
    assert!(d.settle_owed());
    for x in [&c, &d] {
        assert_eq!(seen(&a), seen(x), "a click between the pieces ends as one before them");
        assert_eq!(rates(&a), rates(x));
        assert_eq!(a.w.svc.cap.canonical(), x.w.svc.cap.canonical());
    }
    assert_eq!(seen(&a), seen(&b), "on one line's track, as the clicks made slowly");
    let moved = seen(&a);
    assert!((&moved.5, &moved.6, &moved.7) != (&start.5, &start.6, &start.7), "the stations moved the line's trains or where they run from");
    // the whole run undone, and with a later click undone and made again first
    let put_back = || crate::track::world::RUNS_PUT_BACK.with(|x| x.get());
    let p0 = put_back();
    for x in [&mut a, &mut c, &mut d] {
        assert_eq!(x.undo(), 0, "{}", x.issues());
        assert_eq!(x.redo(), 0, "{}", x.issues());
        assert_eq!(x.undo(), 0, "{}", x.issues());
    }
    for x in [&mut a, &mut c, &mut d] {
        assert_eq!(x.undo(), 0, "{}", x.issues());
        assert_eq!(rates(x), start_rates, "the rates before the run, to the bit");
        let now = seen(x);
        assert_eq!((&now.0, &now.1, &now.2, &now.5), (&start.0, &start.1, &start.2, &start.5), "the network and trains before the run");
    }
    assert_eq!(put_back() - p0, 3, "each run's first undo put back the rates from before it");
}

/// Deleting one track of a double-track piece (blueprint and running) uses `run_answered`, matching the whole path
/// after `settle_owed` and through undos and redos.
#[test]
fn delete_station_track_answered_matches_whole_path() {
    let (mut a, blue) = line_and_blueprint();
    let (mut b, _) = line_and_blueprint();
    b.set_answer_first(false);
    for x in [&mut a, &mut b] {
        x.set_now(8.0 * 3600.0);
    }
    let start = seen(&b);
    let run_edge = edge_under(&a, 3000.0, 0.0);
    for edge in [blue, run_edge] {
        assert_eq!(a.delete_station_track(&[edge], &[0], &[], u32::MAX), 0, "{}", a.issues());
        assert_eq!(b.delete_station_track(&[edge], &[0], &[], u32::MAX), 0, "{}", b.issues());
        assert!(a.owes(), "delete_station_track answered before its services");
        assert!(!b.owes());
        assert!(a.settle_owed());
        assert!(!a.owes());
        assert_eq!(seen(&a), seen(&b));
    }
    for _ in 0..2 {
        for _ in 0..2 {
            assert_eq!(a.undo(), 0, "{}", a.issues());
            assert_eq!(b.undo(), 0, "{}", b.issues());
            assert_eq!(seen(&a), seen(&b));
        }
        let now = seen(&a);
        assert_eq!((&now.0, &now.1, &now.2, &now.5), (&start.0, &start.1, &start.2, &start.5), "undone");
        for _ in 0..2 {
            assert_eq!(a.redo(), 0, "{}", a.issues());
            assert_eq!(b.redo(), 0, "{}", b.issues());
            assert_eq!(seen(&a), seen(&b));
        }
    }
}

/// `take_settled_running` survives a whole edit settling owed work, stays false while owed work is still in progress,
/// and stays true after a refused edit settles owed work for `settle_owed`.
#[test]
fn take_settled_running_whole_guard_and_refused() {
    // 1. Whole edit: station on running line's track, then a rename (whole edit) settles it.
    let (mut a, _) = line_and_blueprint();
    a.set_now(8.0 * 3600.0);
    let line = a.lines_info()[0] as u32;
    assert_eq!(station_at(&mut a, 3000.0, 0.0), 0, "{}", a.issues());
    assert!(a.owes());
    assert_eq!(a.set_line_look(line, "Renamed".into(), 0xd7263d), 0, "{}", a.issues());
    assert!(!a.owes());
    assert!(a.take_settled_running(), "whole edit preserves settled_running for the caller");
    assert!(!a.take_settled_running(), "drained on read");

    // 2. Guard: one step of owed work does not expose the flag until all owed work finishes.
    let (mut a, _) = line_and_blueprint();
    a.set_now(8.0 * 3600.0);
    assert_eq!(station_at(&mut a, 3000.0, 0.0), 0, "{}", a.issues());
    assert!(a.settle_owed_step());
    assert!(a.owes());
    assert!(!a.take_settled_running(), "guarded while still owing");
    assert!(a.settle_owed());
    assert!(!a.owes());
    assert!(a.take_settled_running(), "readable once settled");
    assert!(!a.take_settled_running());

    // 3. Refused edit: station on running line's track, then a refused construct_all settles owed work.
    let (mut a, _) = line_and_blueprint();
    a.set_now(8.0 * 3600.0);
    assert_eq!(station_at(&mut a, 3000.0, 0.0), 0, "{}", a.issues());
    assert!(a.owes());
    a.set_cash(0.0);
    assert_ne!(a.construct_all(), 0, "refused for money");
    assert!(!a.owes());
    assert!(a.owed_left());
    assert!(a.settle_owed());
    assert!(a.take_settled_running());
}
