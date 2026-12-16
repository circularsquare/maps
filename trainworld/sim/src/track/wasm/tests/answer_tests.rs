use super::*;

impl TrackApi {
    fn blueprint_node_ops(&mut self, e: u32, s: f64, tip: (f64, f64)) -> (u32, Vec<Op>) {
        let (nd, host, _) = self.w.net.split_plan(e, s).unwrap();
        let ends = [2.0, e as f64, nd.x, nd.y, 0.0, 0.0, 0.0, tip.0, tip.1, nd.level.levels()];
        let (op, _, _, _) = self.route_op_placed(&ends, &[], host.tracks.n(), false).unwrap();
        let Op::Batch(ops) = op else { unreachable!() };
        (self.route_pieces[0], ops)
    }

    fn split_twin(&mut self, e: u32, s: f64) {
        let node = self.w.net.edge_recs[e as usize].blueprint_nodes()[0].node;
        let new_edge = self.w.net.alloc_edge();
        assert_eq!(self.run_answered(Op::Split { edge: e, s, node, new_edge }), 0, "{}", self.issues());
    }
}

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
    a.settle_owed();
    a.take_settled_running();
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

/// Blueprint stations and deletes match the whole path after services settle and through undo.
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
        assert!(a.owes() && !a.owes_trains(), "station {k}");
        assert_eq!(station_at(&mut b, x, 3000.0), 0, "{}", b.issues());
        assert!(!b.owes());
    }
    // the track between the two stations, past their platforms
    let mid = live_edges(&a).into_iter().find(|&e| a.w.net.edge_a[e as usize] != a.w.net.edge_b[e as usize] && a.w.net.lines_on_edge(e).is_empty() && !a.w.net.edge_built[e as usize] && a.w.net.edge_len[e as usize] > 2000.0).expect("the middle piece");
    let ra = a.delete_edge(mid);
    let rb = b.delete_edge(mid);
    assert_eq!((ra, rb), (0, 0), "{} / {}", a.issues(), b.issues());
    assert!(a.owes() && !a.owes_trains());
    assert!(a.settle_owed());
    assert!(!a.take_settled_running());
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
    assert_eq!(station_at(&mut a, 2000.0, 0.0), 0, "{}", a.issues());
    assert_eq!(station_at(&mut b, 2000.0, 0.0), 0, "{}", b.issues());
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

/// Even a blueprint click buys an earlier shortfall when services settle.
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
    assert!(a.owes() && !a.owes_trains());
    assert_eq!(a.cash, cash);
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

/// T-4272: an answered station on a running line's track owes that line's services. Whatever works them out first (an
/// edit refused for money, the Build tab's quote, which trials Construct all) leaves what they touched for
/// `settle_owed`, the worker's step after the answer, which reports it as the whole path's edit would have: the line's
/// profiles and its demand, so its drawn line, rows and trips follow.
#[test]
fn what_a_refused_edit_or_a_trial_worked_out_still_reaches_settle_owed() {
    for first in ["refused", "trial"] {
        let (mut a, _) = planned_line();
        let running = a.lines_info()[0] as u32;
        let (mut b, _) = planned_line();
        b.set_answer_first(false);
        assert_eq!(station_at(&mut a, 2000.0, 0.0), 0, "{}", a.issues());
        assert_eq!(station_at(&mut b, 2000.0, 0.0), 0, "{}", b.issues());
        assert!(a.owes(), "{first}: running line there");
        let (lines, demand) = (b.dirty_lines(), b.dirty_demand_lines());
        assert!(lines.contains(&running), "{first}: the whole path worked the running line out again: {lines:?}");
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
    // R41: placing a station at a joint keeps both pieces separate, so the line's runs stay valid
    assert!(!a.w.svc.lines[l as usize].stale(&a.w.net), "its runs still name live pieces");
    let _ = a.take_changed_lines();
    assert!(a.w.net.lines_on_edge(u32::MAX).is_empty());
    assert!(a.settle_owed());
    assert!(!a.w.svc.lines[l as usize].stale(&a.w.net));
    assert!(!a.line_stretch_speeds(l).is_empty(), "its speeds once its services are worked out");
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
        assert!(a.owes());
        assert_eq!(a.owes_trains(), edge == run_edge);
        assert!(!b.owes());
        assert!(a.settle_owed());
        assert_eq!(a.take_settled_running(), edge == run_edge);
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

/// `headway_and_detour` with two intermediate stations on the main line (x=2000, x=4000) and a second running line
/// sharing the same track, all constructed and settled.
fn headway_with_mid_stops(cash: f64) -> (TrackApi, u32, u32, u32) {
    let (mut a, l1) = headway_and_detour(6000.0);
    assert_eq!(station_at(&mut a, 2000.0, 0.0), 0, "{}", a.issues());
    assert_eq!(station_at(&mut a, 4000.0, 0.0), 0, "{}", a.issues());
    a.settle_owed();
    let s1 = platform_near(&a, 2000.0, 0.0);
    let s2 = platform_near(&a, 4000.0, 0.0);
    let stops = a.line_stops(l1);
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[stops[0], s1, stops[1]], 4, 2, 2, 30.0, 420.0, 0, 0x1f77b4, "Share".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    a.set_cash(cash);
    a.set_now(8.0 * 3600.0);
    (a, l1, s1, s2)
}

/// T-6460: adding and removing a stop on a running headway line sharing track answers before train work:
/// `owes()` and `owes_trains()` are true, `stop_times` is empty while `lines_info`'s trains stay unchanged
/// (and `line_phases` / `run_samples` stay aligned with the old service), then `settle_owed` matches the
/// whole path (`set_answer_first(false)`), as do undo and redo.
#[test]
fn stop_click_is_answered_and_matches_whole_path() {
    let (mut a, l1, s1, _) = headway_with_mid_stops(6000.0);
    let (mut b, _, _, _) = headway_with_mid_stops(6000.0);
    b.set_answer_first(false);
    let info_before = a.lines_info();
    let rows_before = a.line_rows(l1);
    let phases_before = a.line_phases(l1);
    let poly_before = a.run_samples(l1, 0, 100.0, 0.25, 0, usize::MAX);
    assert!(!phases_before.is_empty() && !poly_before.is_empty());

    // Add stop s1 to l1
    assert_eq!(a.toggle_stop(l1, s1), 0, "{}", a.issues());
    assert_eq!(b.toggle_stop(l1, s1), 0, "{}", b.issues());
    assert!(a.owes() && a.owes_trains(), "stop add answered before train work");
    assert!(!b.owes());
    assert!(a.line_stops(l1).contains(&s1), "new stop list visible immediately");
    assert!(a.stop_times(l1, 0, 0).is_empty(), "per-stop times blank while owed");
    assert_eq!(a.lines_info(), info_before, "lines_info trains/round trip unchanged while owed");
    assert_eq!(a.line_rows(l1), rows_before, "line_rows figures unchanged while owed");
    assert_eq!(a.line_phases(l1), phases_before, "phases stay aligned with profile_meta while owed");
    assert_eq!(a.run_samples(l1, 0, 100.0, 0.25, 0, usize::MAX), poly_before, "run_samples stays aligned with running trips while owed");
    assert!(a.settle_owed());
    assert!(!a.owes());
    assert!(!a.stop_times(l1, 0, 0).is_empty(), "stop times back after settle");
    assert_eq!(seen(&a), seen(&b), "add matches whole path");

    // Remove stop s1 from l1
    let info_with = a.lines_info();
    assert_eq!(a.toggle_stop(l1, s1), 0, "{}", a.issues());
    assert_eq!(b.toggle_stop(l1, s1), 0, "{}", b.issues());
    assert!(a.owes() && a.owes_trains(), "stop remove answered before train work");
    assert!(!a.line_stops(l1).contains(&s1), "new stop list visible immediately");
    assert!(a.stop_times(l1, 0, 0).is_empty(), "per-stop times blank while owed");
    assert_eq!(a.lines_info(), info_with, "lines_info unchanged while owed");
    assert!(a.settle_owed());
    assert_eq!(seen(&a), seen(&b), "remove matches whole path");

    // Undo and redo match whole path
    for _ in 0..2 {
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(b.undo(), 0, "{}", b.issues());
        assert_eq!(seen(&a), seen(&b), "undo matches whole path");
    }
    for _ in 0..2 {
        assert_eq!(a.redo(), 0, "{}", a.issues());
        assert_eq!(b.redo(), 0, "{}", b.issues());
        assert_eq!(seen(&a), seen(&b), "redo matches whole path");
    }
}

/// T-6460: a stop click is never refused for money; with `short_fleet` and cash 1, the whole path refuses
/// with `Money:`, while the answered click goes ahead and cash ends below zero by what the whole path with
/// cash to spare spent.
#[test]
fn stop_click_is_never_refused_for_money() {
    let (mut a, l1, s1, _) = headway_with_mid_stops(1.0);
    let (mut b, _, _, _) = headway_with_mid_stops(1.0);
    let (mut rich, _, _, _) = headway_with_mid_stops(6000.0);
    b.set_answer_first(false);
    rich.set_answer_first(false);
    for x in [&mut a, &mut b, &mut rich] {
        short_fleet(x);
    }
    let rich_before = rich.cash;
    assert_eq!(rich.toggle_stop(l1, s1), 0, "{}", rich.issues());
    let spent = rich_before - rich.cash;
    assert!(spent > 1.0, "whole path with cash to spare bought trains: {spent}");

    assert_ne!(b.toggle_stop(l1, s1), 0, "whole path refuses with cash 1");
    assert!(b.issue_kinds().starts_with("Money:"), "expected Money:, got {}", b.issue_kinds());

    assert_eq!(a.toggle_stop(l1, s1), 0, "answered click never refused for money: {}", a.issues());
    assert!(a.owes());
    assert_eq!(a.cash, 1.0, "nothing spent before settle");
    assert!(a.settle_owed());
    assert!(a.cash < 0.0, "cash went below zero: {}", a.cash);
    assert!((a.cash - (1.0 - spent)).abs() < 1e-6, "cash {} vs expected {}", a.cash, 1.0 - spent);
}

/// T-6460: an add that leaves the line broken is refused with `LinePath` via `take_back_local`, leaving
/// nothing owed and cash unchanged; and a refused second click arriving mid-settle also takes back locally
/// without buying trains or settling click 1 (`owed_piece()` drops from 2 to 1).
#[test]
fn refused_stop_click_takes_back_locally() {
    // 1. Standalone broken add refused with nothing owed and cash unchanged.
    let (mut a, l1, s1, _) = headway_with_mid_stops(1000.0);
    // Create and delete a blueprint edge to obtain an in-bounds dead edge id: a path referencing a dead edge
    // passes `apply_checked` with `line_broken[l1] = true`, reaching `broken -> take_back() -> LinePath`.
    let ends: Vec<f64> = free(0.0, 5000.0).iter().chain(free(2000.0, 5000.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let dead_e = edge_under(&a, 1000.0, 5000.0);
    assert_eq!(a.delete_edge(dead_e), 0, "{}", a.issues());
    a.settle_owed();
    a.set_cash(1000.0);
    short_fleet(&mut a);
    let cash0 = a.cash;
    a.auto_crossovers = false;
    a.auto_turnbacks = false;
    let dead_entry = crate::track::net::entry_part(dead_e, 0, 0, 0);
    let mut bad = a.w.net.line_data(l1).unwrap();
    bad.path.push(dead_entry);
    assert_ne!(a.run_line_turnbacks_inner(l1, bad, vec![], false), 0, "broken add must be refused");
    assert_eq!(a.issue_kinds(), "LinePath");
    assert!(!a.owes(), "take_back_local dropped owed work");
    assert_eq!(a.cash, cash0, "no trains bought for refused click");

    // 2. Second click arrives mid-settle (after settle_owed_step), fails via take_back_local without settling click 1.
    assert_eq!(a.toggle_stop(l1, s1), 0, "{}", a.issues());
    assert!(a.owes());
    assert!(a.settle_owed_step(), "step 0: trains noted");
    assert!(a.settle_owed_step(), "step 1: weekdays services begun (o.part.is_some())");
    assert_eq!(a.owed_piece(), 2, "at stage 1 before refused second click");
    assert!(a.owes());
    assert_eq!(a.cash, cash0, "nothing bought yet");
    let mut bad2 = a.w.net.line_data(l1).unwrap();
    bad2.path.push(dead_entry);
    assert_ne!(a.run_line_turnbacks_inner(l1, bad2, vec![], false), 0, "broken second click refused");
    assert_eq!(a.issue_kinds(), "LinePath");
    assert_eq!(a.owed_piece(), 1, "join marked work stale before take_back_local popped click 2");
    assert!(a.owes(), "click 1 still owed after refused click 2");
    assert_eq!(a.cash, cash0, "take_back_local did not pay_owed or buy trains");
    assert!(a.settle_owed(), "click 1 settles cleanly afterwards");
    assert!(a.line_stops(l1).contains(&s1));
}

/// T-6460: two stop clicks, the second after one `settle_owed_step`, are owed together, match both-before-settle
/// bit-for-bit, have stops equal to two whole clicks, and two undos take back one click each.
#[test]
fn two_stop_clicks_mid_settle_are_owed_together() {
    let (mut a, l1, s1, s2) = headway_with_mid_stops(6000.0);
    let (mut a0, _, _, _) = headway_with_mid_stops(6000.0);
    let (mut b, _, _, _) = headway_with_mid_stops(6000.0);
    b.set_answer_first(false);
    let stops0 = a.line_stops(l1);

    assert_eq!(a.toggle_stop(l1, s1), 0, "{}", a.issues());
    assert!(a.owes());
    assert!(a.settle_owed_step(), "trains noted, more to come");
    assert!(a.settle_owed_step(), "weekdays services begun, more to come");
    assert_eq!(a.toggle_stop(l1, s2), 0, "{}", a.issues());
    assert!(a.owes(), "second click owed together with first");

    assert_eq!(a0.toggle_stop(l1, s1), 0, "{}", a0.issues());
    assert_eq!(a0.toggle_stop(l1, s2), 0, "{}", a0.issues());

    assert_eq!(b.toggle_stop(l1, s1), 0, "{}", b.issues());
    assert_eq!(b.toggle_stop(l1, s2), 0, "{}", b.issues());
    assert_eq!(a.line_stops(l1), b.line_stops(l1), "stops match two whole clicks before settle");

    assert!(a.settle_owed());
    assert!(a0.settle_owed());
    assert_eq!(seen(&a), seen(&a0), "mid-settle second click matches both clicks before settle");
    assert_eq!(a.line_stops(l1), b.line_stops(l1), "stops match two whole clicks after settle");

    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.line_stops(l1).contains(&s1) && !a.line_stops(l1).contains(&s2), "first undo takes back click 2");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.line_stops(l1), stops0, "second undo takes back click 1");
}

/// T-6460: `TrackApi::take_back` after an answered stop edit (used by `withAutoFast` when flipping train type)
/// drops the owed work locally without paying for trains: `take_trains_bought` stays empty, `take_bought_vehicle`
/// is 0, and cash and fleets are unchanged.
#[test]
fn take_back_after_answered_stop_edit_buys_no_trains() {
    let (mut a, l1, s1, _) = headway_with_mid_stops(6000.0);
    short_fleet(&mut a);
    let cash0 = a.cash;
    let fleet0 = a.fleet;
    let stops0 = a.line_stops(l1);
    assert_eq!(a.toggle_stop(l1, s1), 0, "{}", a.issues());
    assert!(a.owes());
    a.take_back();
    assert!(!a.owes(), "owed work dropped locally");
    assert_eq!(a.line_stops(l1), stops0, "stop edit taken back");
    assert!(a.take_trains_bought().is_empty(), "no trains booked for taken-back edit");
    assert_eq!(a.take_bought_vehicle(), 0, "no vehicle notice for taken-back edit");
    assert_eq!(a.cash, cash0, "cash unchanged");
    assert_eq!(a.fleet, fleet0, "fleets unchanged");
}

/// T-6460 (second review): at $0 cash, a new 2-station line on built track (`set_line_with_trains`) is still
/// refused with `Money:`, while a stop click on an existing running line is answered and never refused for money.
#[test]
fn new_line_keeps_money_check_while_stop_click_is_unrefused() {
    let (mut a, l1, s1, _) = headway_with_mid_stops(0.0);
    let stops = a.line_stops(l1);
    let fresh = a.new_line_id();
    assert_ne!(
        a.set_line_with_trains(fresh, &[stops[0], stops[1]], 4, 2, 2, 30.0, 420.0, 0, 0x228833, "New".into()),
        0,
        "new 2-station line at $0 cash must be refused"
    );
    assert!(a.issue_kinds().starts_with("Money:"), "expected Money:, got {}", a.issue_kinds());
    assert!(!a.w.net.line_ok(fresh), "refused new line not created");

    short_fleet(&mut a);
    assert_eq!(a.toggle_stop(l1, s1), 0, "stop click at $0 cash must not be refused: {}", a.issues());
    assert!(a.owes());
    assert!(a.settle_owed());
    assert!(a.cash < 0.0, "stop click bought trains taking cash below zero: {}", a.cash);
}

/// T-6460 (close check): a turn end (`turn_end`) at low cash is never refused for money even though it sets
/// `loop_kind` and `one_way`.
#[test]
fn turn_end_at_low_cash_is_not_refused() {
    let (mut s, b) = super::turn_tests::teardrop();
    let id = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(id, &[s.first, b, s.mid], 4, 2, 2, 30.0, 180.0, 0, 0x228833, "Turn".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    short_fleet(&mut s.a);
    s.a.set_cash(0.0);
    assert_eq!(s.a.turn_end(id, s.mid), 0, "turn_end at $0 cash must not be refused: {}", s.a.issues());
    // Turning an end and closing a loop change the timetable, so both edits commit whole.
    assert_eq!((s.a.line_loop(id), s.a.line_one_way(id)), (2, false));
    assert!(s.a.cash < 0.0, "turn_end bought trains taking cash below zero: {}", s.a.cash);
}

/// T-6460 (close check): a stop edit that closes a loop (`set_stops` setting `loop_kind = Circle`) at low cash
/// is never refused for money, while `set_line_one_way` on that closed loop still keeps the money check.
#[test]
fn loop_closing_stop_edit_at_low_cash_is_not_refused() {
    let (w, [s1, s2, s3], _) = crate::track::tests::single_triangle();
    let mut a = api();
    a.w = w;
    a.set_cash(6000.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[s1, s2, s3], 4, 2, 2, 30.0, 180.0, 0, 0x1f77b4, "Ring".into()), 0, "{}", a.issues());
    short_fleet(&mut a);
    a.set_cash(0.0);
    assert_eq!(a.set_stops(l, &[s1, s2, s3, s1]), 0, "loop-closing stop edit at $0 cash must not be refused: {}", a.issues());
    assert_eq!((a.line_loop(l), a.line_one_way(l)), (1, false));
    assert!(a.cash < 0.0, "loop-closing stop edit bought trains taking cash below zero: {}", a.cash);

    // The loop one-way toggle on the closed loop still keeps the money check.
    short_fleet(&mut a);
    a.set_cash(0.0);
    assert_ne!(a.set_line_one_way(l, true), 0, "set_line_one_way at $0 cash must be refused");
    assert!(a.issue_kinds().starts_with("Money:"), "expected Money:, got {}", a.issue_kinds());
}

#[test]
fn blueprint_station_refreshes_planned_rows_without_moving_trains() {
    let (mut a, planned) = planned_line();
    assert_eq!(station_at(&mut a, 2000.0, 3000.0), 0, "{}", a.issues());
    assert!(!a.owes_trains());
    assert!(a.settle_owed());
    assert!(!a.take_settled_running());
    assert!(a.dirty_lines().contains(&planned));
}

#[test]
fn blueprint_draws_leave_running_trains_alone() {
    use crate::track::wasm::test_util::{at_node, ends, node_near, scenes::straight};
    let setup = || {
        let s = straight(2, 6000.0, &[(300.0, "West"), (5700.0, "East")]);
        let mut a = s.a;
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &s.stations, 4, 2, 2, 30.0, 420.0, 0, 0, "Line".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(a.w.svc.lines[l as usize].running);
        a.take_settled_running();
        a
    };
    let (mut a, mut b) = (setup(), setup());
    b.set_answer_first(false);
    let west = at_node(&a, node_near(&a, 0.0, 0.0));
    for path in [
        ends(free(0.0, 3000.0), free(6000.0, 3000.0)),
        ends(west, free(-3000.0, 0.0)),
        ends(free(3000.0, -1500.0), free(3000.0, 1500.0)),
    ] {
        for x in [&mut a, &mut b] {
            assert_eq!(x.add_route(&path, &[], 2, false), 0, "{}", x.issues());
            assert!(!x.owes_trains(), "{path:?}");
        }
        assert!(a.settle_owed());
        assert!(!a.take_settled_running(), "{path:?}");
        assert!(!b.owes());
        assert_eq!(seen(&a), seen(&b));
    }
    for undo in [true, false] {
        for _ in 0..3 {
            for x in [&mut a, &mut b] {
                assert_eq!(if undo { x.undo() } else { x.redo() }, 0, "{}", x.issues());
            }
            assert_eq!(seen(&a), seen(&b));
        }
    }
}

#[test]
fn blueprint_reconnects_a_planned_line_without_moving_trains() {
    use crate::track::wasm::test_util::{at_node, ends, node_near};
    let setup = || {
        let (mut a, l) = planned_line();
        for x in [2000.0, 4000.0] {
            assert_eq!(a.add_point(edge_under(&a, x, 3000.0), x, 3000.0), 0, "{}", a.issues());
        }
        assert_eq!(a.delete_edge(edge_under(&a, 3000.0, 3000.0)), 0, "{}", a.issues());
        assert!(a.line_broken(l));
        a.settle_owed();
        a.take_settled_running();
        (a, l)
    };
    let (mut a, l) = setup();
    let (mut b, _) = setup();
    b.set_answer_first(false);
    for x in [&mut a, &mut b] {
        let joint = |p| at_node(x, node_near(x, p, 3000.0));
        let path = ends(joint(2000.0), joint(4000.0));
        assert_eq!(x.add_route(&path, &[], 2, false), 0, "{}", x.issues());
        assert!(!x.owes_trains() && !x.line_broken(l));
        x.settle_owed();
        assert!(!x.take_settled_running());
        assert!(x.dirty_lines().contains(&l));
    }
    assert_eq!(seen(&a), seen(&b));
}

#[test]
fn blueprint_node_keeps_the_running_line_and_round_trips() {
    let (mut a, _) = line_and_blueprint();
    let e = edge_under(&a, 2000.0, 0.0);
    let before = a.w.net.edge_data(e).unwrap();
    let path = a.w.net.line_path(0).to_vec();
    assert!(!a.save().windows(4).any(|w| w == b"LPN1"));
    let (s, _) = a.w.net.project(e, 2000.0, 0.0);
    let (branch, ops) = a.blueprint_node_ops(e, s, (3500.0, 1500.0));
    assert_eq!(a.run_answered(Op::Batch(ops)), 0, "{}", a.issues());
    assert!(!a.owes_trains());
    assert_eq!(a.w.net.line_path(0), path);
    assert!(crate::track::service::laid_afresh(&a.w.net, 0, &a.w.svc.lines[0]));
    let host = a.w.net.edge_data(e).unwrap();
    let b = &host.tracks.blueprint_nodes()[0];
    assert_eq!(b.node, a.w.net.edge_a[branch as usize]);
    assert!(a.w.net.next_end > b.ids().max().unwrap());
    let pairs = a.w.net.conns_at(b.node).to_vec();
    assert_eq!(pairs.len(), 2);
    let bytes = a.save();
    assert!(bytes.windows(4).any(|w| w == b"LPN1"));
    let mut loaded = api();
    assert!(loaded.load(&bytes));
    let h = edge_under(&loaded, 2000.0, 0.0);
    let saved = &loaded.w.net.edge_recs[h as usize].blueprint_nodes()[0];
    assert_eq!((saved.s, &saved.ends), (b.s, &b.ends));
    assert_eq!(loaded.w.net.conns_at(saved.node), pairs);
    assert_eq!(loaded.w.net.dedges.bp_hosts.get(&saved.node), Some(&h));

    assert_eq!(a.run_answered(Op::DeleteEdge { id: branch }), 0);
    assert_eq!(a.w.net.edge_data(e).unwrap(), before);
    assert!(a.w.net.dedges.bp_hosts.is_empty());
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.edge_data(e).unwrap(), host);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.edge_data(e).unwrap(), before);
}

#[test]
fn blueprint_node_blocks_a_join_until_the_host_goes() {
    let (mut a, blue) = line_and_blueprint();
    assert_eq!(a.construct_all(), 0);
    assert_eq!(a.add_point(blue, 4000.0, 3000.0), 0);
    let host = edge_under(&a, 2000.0, 3000.0);
    let other = edge_under(&a, 5000.0, 3000.0);
    assert!(a.w.net.join_across(host, 1, other, 0).is_some());
    let (s, _) = a.w.net.project(host, 2000.0, 3000.0);
    let (branch, ops) = a.blueprint_node_ops(host, s, (3500.0, 4500.0));
    assert_eq!(a.run_answered(Op::Batch(ops)), 0);
    assert!(a.w.net.join_across(host, 1, other, 0).is_none());
    assert!(a.w.net.join_across(other, 0, host, 1).is_none());
    let node = a.w.net.edge_a[branch as usize];
    assert!(a.w.net.node_compiled(node).ends.iter().any(|x| x.port.real(&a.w.net.node_ports[node as usize]).is_none()));
    assert_eq!(a.run_answered(Op::DeleteEdge { id: host }), 0);
    assert!(a.w.net.dedges.bp_hosts.is_empty());
    assert_eq!(a.w.net.node_ports[node as usize].ends(), &[branch << 1]);
    assert!(a.w.net.node_compiled(node).ends.iter().all(|x| x.port.real(&a.w.net.node_ports[node as usize]).is_some()));
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.dedges.bp_hosts.get(&node), Some(&host));
}

#[test]
fn t6710_construct_carries_the_host_station_onto_the_second_half() {
    let (mut a, _) = line_and_blueprint();
    let host = edge_under(&a, 2000.0, 0.0);
    assert_eq!(station_at(&mut a, 4000.0, 0.0), 0, "{}", a.issues());
    a.settle_owed();
    let station = platform_near(&a, 4000.0, 0.0);
    let (piece, _) = a.w.net.anchor_of(station).unwrap();
    assert_eq!(piece, host);
    assert!(!a.w.net.station_built(station));
    let s = a.w.net.project(host, 2000.0, 0.0).0;
    let (branch, ops) = a.blueprint_node_ops(host, s, (3500.0, 1500.0));
    assert_eq!(a.run_answered(Op::Batch(ops)), 0, "{}", a.issues());
    let node = a.w.net.edge_a[branch as usize];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let net = &a.w.net;
    let (second, at) = net.anchor_of(station).unwrap();
    assert_ne!(second, host);
    assert_eq!((net.edge_b[host as usize], net.edge_a[second as usize]), (node, node));
    assert_eq!(at, 2000.0);
    assert!(net.station_built(station));
    assert!([host, second, branch].iter().all(|&e| net.edge_built[e as usize]));
    assert!(net.dedges.bp_hosts.is_empty());
}

#[test]
fn t6710_construct_keeps_through_trains_and_quote() {
    use crate::track::net::{path_edge, path_span};
    let (mut a, _) = line_and_blueprint();
    let host = edge_under(&a, 2000.0, 0.0);
    let (s, _) = a.w.net.project(host, 2000.0, 0.0);
    let before = a.w.net.line_path(0).to_vec();
    let summary = a.line_summary(0);
    let (branch, ops) = a.blueprint_node_ops(host, s, (3500.0, 1500.0));
    assert_eq!(a.run_answered(Op::Batch(ops)), 0, "{}", a.issues());
    let node = a.w.net.edge_a[branch as usize];
    let split_id = |a: &TrackApi| a.construct_ops(&[branch], &[], &[]).into_iter().find_map(|op| match op {
        Op::Split { new_edge, .. } => Some(new_edge),
        _ => None,
    }).unwrap();
    let id = split_id(&a);
    let quote = a.construct_cost(&[branch], &[], &[]);
    assert!(quote > 0.0);
    assert_eq!(split_id(&a), id);
    assert_eq!(a.construct_cost(&[branch], &[], &[]), quote);
    assert_eq!(split_id(&a), id);
    assert_eq!(a.w.net.line_path(0), before);
    assert_eq!(a.construct(&[branch], &[]), 0, "{}", a.issues());
    assert!((a.last_charge() - quote).abs() < EditResult::CHARGE_EPSILON);
    a.settle_owed();
    let net = &a.w.net;
    assert_eq!((net.edge_b[host as usize], net.edge_a[id as usize]), (node, node));
    assert!(net.dedges.bp_hosts.is_empty());
    assert!(net.line_path(0).iter().all(|&p| path_span(p) == [0, 0]));
    let expected: Vec<_> = before.iter().flat_map(|&p| {
        let e = path_edge(p);
        std::iter::once(e).chain((e == host).then_some(id))
    }).collect();
    assert_eq!(net.line_path(0).iter().copied().map(path_edge).collect::<Vec<_>>(), expected);
    assert_eq!(a.line_summary(0), summary);
}

fn t6710_branch_line(a: &mut TrackApi) -> u32 {
    let far = crate::track::wasm::test_util::node_near(a, 3500.0, 1500.0);
    assert_eq!(a.add_station(1, far, 0.0, 0.0, 200, "North".into()), 0, "{}", a.issues());
    crate::track::tests::terminals_at_dead_ends(&mut a.w);
    let stops = [a.w.net.line_stops(0)[0], far];
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 30.0, 420.0, 0, 0x1f77b4, "Planned".into()), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.line_broken(l));
    l
}

#[test]
fn t6702_blueprint_junction_matches_split() {
    use crate::track::wasm::{polylines::RAIL_STRIDE, snapshot::NODE_INFO_STRIDE};
    let (mut a, _) = line_and_blueprint();
    let (mut twin, _) = line_and_blueprint();
    let e = edge_under(&a, 2000.0, 0.0);
    let s = a.w.net.project(e, 2000.0, 0.0).0;
    let (branch, ops) = a.blueprint_node_ops(e, s, (3500.0, 1500.0));
    assert_eq!(a.run_answered(Op::Batch(ops)), 0, "{}", a.issues());
    assert!(!a.owes_trains());
    let path = [2.0, e as f64, 2000.0, 5.0, 0.0, 0.0, 0.0, 3500.0, 1500.0, 0.0];
    assert_eq!(twin.add_route(&path, &[], 2, false), 0, "{}", twin.issues());
    twin.split_twin(e, s);
    twin.settle_owed();
    let other = twin.route_pieces[0];
    let n = a.w.net.edge_a[branch as usize];
    assert_eq!(a.w.net.port_count(n), 3);
    assert_eq!(a.w.net.built_ports(n), 2);
    assert!(!a.w.net.turn_end(n));
    assert_eq!(a.junction_info(n)[0], 3.0);
    let rows = |api: &TrackApi| {
        let mut rows: Vec<_> = api.nodes_info().chunks_exact(NODE_INFO_STRIDE).map(|r| r[1..].to_vec()).collect();
        rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
        rows
    };
    assert_eq!(rows(&a), rows(&twin));
    assert_eq!(a.w.net.blueprint_cost_items(), twin.w.net.blueprint_cost_items());
    assert_eq!(a.crossings_info(), twin.crossings_info());
    assert_eq!(a.inactive_crossings_info(), twin.inactive_crossings_info());
    let rails = |api: &TrackApi, piece| {
        let mut data = api.rail_polylines_of(&[piece]);
        assert_eq!(data[0], 2.0);
        // A split allocates another piece and its tracks before the branch.
        for row in data[1..1 + 2 * RAIL_STRIDE].chunks_exact_mut(RAIL_STRIDE) {
            row[..2].fill(0.0);
        }
        data
    };
    assert_eq!(rails(&a, branch), rails(&twin, other));
    let mut data = a.w.net.node_data(n).unwrap();
    data.flying = !data.flying;
    assert_eq!(a.run_answered(Op::Node { id: n, data: Some(data) }), 0, "{}", a.issues());
    assert!(!a.owes_trains());
}

#[test]
fn t6710_planned_branch_matches_split() {
    use crate::track::net::{path_key, path_span, path_dir};
    let (mut a, _) = line_and_blueprint();
    let (mut twin, _) = line_and_blueprint();
    let e = edge_under(&a, 2000.0, 0.0);
    let s = a.w.net.project(e, 2000.0, 0.0).0;
    let (_, ops) = a.blueprint_node_ops(e, s, (3500.0, 1500.0));
    assert_eq!(a.run_answered(Op::Batch(ops)), 0, "{}", a.issues());
    let path = [2.0, e as f64, 2000.0, 5.0, 0.0, 0.0, 0.0, 3500.0, 1500.0, 0.0];
    assert_eq!(twin.add_route(&path, &[], 2, false), 0, "{}", twin.issues());
    twin.split_twin(e, s);
    twin.settle_owed();
    let l = t6710_branch_line(&mut a);
    assert_eq!(t6710_branch_line(&mut twin), l);
    let paths = |a: &TrackApi, line| {
        let net = &a.w.net;
        let path = net.line_path(line);
        [path.to_vec(), net.return_path(net.line_stops(line), path, net.back_path(line).as_deref())]
    };
    let routes = |a: &TrackApi, line| paths(a, line).map(|v| v.into_iter().map(|p| {
        let net = &a.w.net;
        let (x, y) = net.path_nodes(p);
        let pos = |n: u32| (net.node_x[n as usize], net.node_y[n as usize]);
        (pos(x), pos(y), path_key(p), path_dir(p), net.entry_time(p))
    }).collect::<Vec<_>>());
    for path in paths(&a, l) {
        assert_eq!(path.iter().filter(|&&p| path_span(p) != [0, 0]).count(), 1);
    }
    assert_eq!(routes(&a, l), routes(&twin, l));
    for api in [&mut a, &mut twin] {
        assert_eq!(api.construct_all(), 0, "{}", api.issues());
        api.settle_owed();
        assert!(api.w.svc.lines[l as usize].running);
    }
    assert_eq!(a.cash, twin.cash);
    for line in [0, l] {
        assert_eq!(routes(&a, line), routes(&twin, line));
        assert_eq!(a.line_summary(line), twin.line_summary(line));
        for (run, other) in a.w.svc.lines[line as usize].runs.iter().zip(&twin.w.svc.lines[line as usize].runs) {
            assert_eq!((&run.node_s, &run.stop_s, &run.turn), (&other.node_s, &other.stop_s, &other.turn));
        }
    }
}

#[test]
fn t6710_unplan_keeps_the_other_branch() {
    use crate::track::net::path_span;
    let (mut a, _) = line_and_blueprint();
    let e = edge_under(&a, 2000.0, 0.0);
    let add = |a: &mut TrackApi, x, tip| {
        let s = a.w.net.project(e, x, 0.0).0;
        let (branch, ops) = a.blueprint_node_ops(e, s, tip);
        assert_eq!(a.run_answered(Op::Batch(ops)), 0, "{}", a.issues());
        branch
    };
    let first = add(&mut a, 1200.0, (2700.0, -1500.0));
    add(&mut a, 2000.0, (3500.0, 1500.0));
    let l = t6710_branch_line(&mut a);
    let route = |a: &TrackApi| a.w.net.line_path(l).iter().map(|&p| (a.w.net.path_nodes(p), a.w.net.entry_time(p))).collect::<Vec<_>>();
    let before = route(&a);
    assert!(a.w.net.line_path(l).iter().any(|&p| path_span(p) == [0, 2]));
    assert_eq!(a.run_answered(Op::DeleteEdge { id: first }), 0, "{}", a.issues());
    assert!(a.w.net.line_path(l).iter().any(|&p| path_span(p) == [0, 1]));
    assert_eq!(route(&a), before);
    assert!(!a.line_broken(l));
}

#[test]
fn branch_splitting_built_track_owes_trains() {
    let (mut a, _) = line_and_blueprint();
    let runs = format!("{:?}", a.w.svc.lines[0].runs);
    let (mut b, _) = line_and_blueprint();
    b.set_answer_first(false);
    let e = edge_under(&a, 2000.0, 0.0);
    let path = [2.0, e as f64, 2000.0, 5.0, 0.0, 0.0, 0.0, 3500.0, 1500.0, 0.0];
    let hover = a.preview_route(&path, &[], 2, false);
    assert_eq!(hover[0], 1.0, "{}", a.issues());
    assert!(a.w.net.dedges.bp_hosts.is_empty());
    for x in [&mut a, &mut b] {
        assert_eq!(x.add_route(&path, &[], 2, false), 0, "{}", x.issues());
    }
    assert!(!a.owes_trains());
    assert_eq!(format!("{:?}", a.w.svc.lines[0].runs), runs);
    // Only the full commit computes the blueprint cost totals.
    let click = b.last.as_ref().unwrap();
    assert!((hover[1] - (click.cost_after - click.cost_before)).abs() < EditResult::CHARGE_EPSILON);
    a.settle_owed();
    assert!((a.cash - b.cash - b.last_charge()).abs() < 1e-9);
    let mut expected = seen(&b);
    expected.3 = a.cash.to_bits();
    assert_eq!(seen(&a), expected);
}

fn planned_branch() -> (TrackApi, u32, u32) {
    let (mut a, _) = line_and_blueprint();
    let e = edge_under(&a, 2000.0, 0.0);
    let path = [2.0, e as f64, 2000.0, 5.0, 0.0, 0.0, 0.0, 3500.0, 1500.0, 0.0];
    assert_eq!(a.add_route(&path, &[], 2, false), 0, "{}", a.issues());
    assert!(!a.owes_trains());
    a.settle_owed();
    let node = a.w.net.edge_recs[e as usize].blueprint_nodes()[0].node;
    (a, e, node)
}

#[test]
fn t6703_construct_at_arc_boundary_keeps_node() {
    use crate::track::lateral::q64;
    let mut a = api();
    a.set_cash(6000.0);
    let ends: Vec<f64> = free(0.0, 0.0).into_iter().chain(free(3000.0, -600.0)).collect();
    assert_eq!(a.add_route(&ends, &[1500.0, 300.0, 150.0, 0.0], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let e = *live_edges(&a).last().unwrap();
    let arc = a.w.net.edge_pieces(e).iter().find(|p| p.k != 0.0).unwrap();
    let boundary = arc.s0;
    let (x, y, _) = arc.at(1.0);
    let path = [2.0, e as f64, x, y, 0.0, 0.0, 0.0, x + 1500.0, y + 1500.0, 0.0];
    assert_eq!(a.add_route(&path, &[], 2, false), 0, "{}", a.issues());
    let branch = a.route_pieces[0];
    let b = &a.w.net.edge_recs[e as usize].blueprint_nodes()[0];
    assert_eq!(b.s, q64(boundary));
    let node = b.node;
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!((a.w.net.edge_b[e as usize], a.w.net.edge_a[branch as usize]), (node, node));
    assert!(a.w.net.blueprint_host(node).is_none());
}

#[test]
fn t6703_plan_then_unplan_preserves_routes() {
    use crate::track::net::path_span;
    let (mut a, e, _) = planned_branch();
    let l = t6710_branch_line(&mut a);
    let paths = |a: &TrackApi| [0, l].map(|id| (a.w.net.line_path(id).to_vec(), a.w.net.back_path(id)));
    let before = paths(&a);
    let path = [2.0, e as f64, 1200.0, 0.0, 0.0, 0.0, 0.0, 2700.0, -1500.0, 0.0];
    assert_eq!(a.add_route(&path, &[], 2, false), 0, "{}", a.issues());
    let branch = a.route_pieces[0];
    assert!(a.w.net.line_path(l).iter().any(|&p| path_span(p) == [0, 2]));
    assert_eq!(a.w.net.line_path(0), before[0].0);
    assert_eq!(a.run_answered(Op::DeleteEdge { id: branch }), 0, "{}", a.issues());
    assert_eq!(paths(&a), before);
}

#[test]
fn t6703_widened_host_pairs_every_track() {
    for planned in [true, false] {
        let (mut a, e, node) = planned_branch();
        let original = a.w.net.conns_at(node).to_vec();
        let mut ops = a.add_track_plan(&[e], -1).unwrap().ops;
        if !planned {
            for op in &mut ops {
                if let Op::Edge { data: Some(d), .. } = op {
                    d.tracks = d.tracks.all_built();
                }
            }
        }
        let (undo, _, _) = a.w.apply_and_derive(Op::Batch(ops)).unwrap();
        let net = &a.w.net;
        assert_eq!(net.edge_b[e as usize], node);
        assert_eq!(net.edge_recs[e as usize].n(), 3);
        let other = net.node_ports[node as usize].ends().iter().map(|c| c >> 1)
            .find(|&id| id != e && net.edge_built[id as usize]).unwrap();
        let pairs = net.conns_at(node);
        assert!(original.iter().all(|p| pairs.contains(p)));
        for (x, y) in net.edge_recs[e as usize].recs().iter().zip(net.edge_recs[other as usize].recs()) {
            assert_ne!(x.end[1], 0);
            assert!(pairs.contains(&(x.end[1], y.end[0])));
        }
        a.w.apply_and_derive(undo).unwrap();
        assert_eq!(a.w.net.conns_at(node), original);
    }
}

#[test]
fn t6703_moved_host_carries_junction() {
    let (mut a, e, node) = planned_branch();
    let net = &a.w.net;
    let old = net.node_data(node).unwrap();
    let moves = [net.edge_a[e as usize], net.edge_b[e as usize]].map(|id| {
        let mut d = net.node_data(id).unwrap();
        d.y += 100.0;
        d.level = d.level.up(1);
        Op::Node { id, data: Some(d) }
    });
    let (undo, _, _) = a.w.apply_and_derive(Op::Batch(moves.to_vec())).unwrap();
    let moved = a.w.net.node_data(node).unwrap();
    assert_eq!((moved.x, moved.y, moved.level), (old.x, old.y + 100.0, old.level.up(1)));
    a.w.apply_and_derive(undo).unwrap();
    assert_eq!(a.w.net.node_data(node).unwrap(), old);
}

#[test]
fn t6703_removing_far_slot_keeps_branch_pairs() {
    let (mut a, e, node) = planned_branch();
    let pairs = a.w.net.conns_at(node).to_vec();
    assert_eq!(pairs.len(), 2);
    let plan = a.w.net.edge_recs[e as usize].blueprint_nodes()[0].clone();
    let side = usize::from(pairs.iter().any(|&(x, y)| x == plan.ends[0].1[0] || y == plan.ends[0].1[0]));
    assert_eq!(a.delete_track_parts(&[e], &[0], &[side as u32]), 0, "{}", a.issues());
    assert!(pairs.iter().all(|p| a.w.net.conns_at(node).contains(p)));
}

#[test]
fn t6703_host_edit_and_undo() {
    let (mut a, e, node) = planned_branch();
    let host = a.w.net.edge_data(e).unwrap();
    assert_eq!(a.part_at(e, 1900.0, 0.0), 0);
    assert_eq!(a.part_at(e, 2100.0, 0.0), 1);
    let at = a.w.net.project(e, 2000.0, 0.0).0;
    assert_eq!(crate::track::lateral::q64(a.part_marks(e)[1]), crate::track::lateral::q64(at));
    let line = t6710_branch_line(&mut a);
    let before = a.w.net.line_path(line).to_vec();
    assert_eq!(station_at(&mut a, 1200.0, 0.0), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.w.net.edge_b[e as usize], node);
    assert!(a.w.net.blueprint_host(node).is_none());
    assert!(!a.line_broken(line));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_data(e).unwrap(), host);
    assert_eq!(a.w.net.line_path(line), before);
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_b[e as usize], node);
    assert!(a.w.net.blueprint_host(node).is_none());
    assert!(!a.line_broken(line));
}

fn line_over_blueprint() -> (TrackApi, u32) {
    use crate::track::wasm::test_util::{edge_at, scenes::{station_named, straight, TEMPLATE_SIDE}};
    let mut s = straight(2, 3000.0, &[(300.0, "W 2nd St")]);
    let mut a = s.a;
    for x in [1100.0, 2030.0] {
        assert_eq!(a.add_point(edge_at(&a, x), x, 0.0), 0, "{}", a.issues());
    }
    assert_eq!(a.add_station_as(3, edge_at(&a, 2000.0), 2000.0, 0.0, 120, "Av E".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
    s.stations.push(station_named(&a, "Av E"));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &s.stations, 6, 2, 1, 30.0, 180.0, 0, 0, "Line 1".into()), 0, "{}", a.issues());
    let past = edge_at(&a, 2050.0);
    assert_eq!(a.set_blueprint_off(&[past], &[], true), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
    (a, l)
}

#[test]
fn deleting_blueprint_under_an_end_platform_owes_trains() {
    use crate::track::wasm::test_util::{edge_at, scenes::station_named};
    let (mut a, _) = line_over_blueprint();
    let stop = station_named(&a, "Av E");
    let past = edge_at(&a, 2050.0);
    let side = (0..2).find(|&s| a.w.net.built_past(stop, s).is_some_and(|d| (d - 30.0).abs() < 1e-6)).unwrap();
    // The delete tool trims around platforms. Exercise the missing continuation directly at the gate.
    let (undo, touch, derived) = a.w.apply_and_derive(Op::Edge { id: past, data: None }).unwrap();
    assert_eq!(a.w.net.built_past(stop, side), None);
    assert!(a.w.net.anchors_covering_with(&derived.moved, Some(&touch.nodes)).contains(&stop));
    assert!(a.w.trains_read(&touch, &derived));
    a.w.apply_and_derive(undo).unwrap();
}

#[test]
fn deleting_a_blueprint_island_releases_its_built_track() {
    use crate::track::wasm::draw::TEMPLATE_ISLAND;
    use crate::track::wasm::test_util::{api_rich, ends, scenes::station_named};
    let mut a = api_rich();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "Island".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", a.issues());
    a.settle_owed();
    let node = station_named(&a, "Island");
    assert!(!a.w.net.station_built(node) && a.w.net.edge_built[e as usize]);
    assert!(a.w.net.stored_spread(node).iter().any(|p| p.piece == e));
    let (undo, touch, derived) = a.w.apply_and_derive(Op::Station { node, data: None }).unwrap();
    assert!(touch.built_edges.contains(&e));
    assert!(a.w.trains_read(&touch, &derived));
    a.w.apply_and_derive(undo).unwrap();
}

#[test]
fn extending_blueprint_under_an_end_platform_owes_trains() {
    use crate::track::wasm::test_util::{at_node, ends, node_near};
    let (mut a, l) = line_over_blueprint();
    let (mut b, _) = line_over_blueprint();
    b.set_answer_first(false);
    let path = ends(at_node(&a, node_near(&a, 3000.0, 0.0)), free(5000.0, 0.0));
    for x in [&mut a, &mut b] {
        assert_eq!(x.add_route(&path, &[], 2, false), 0, "{}", x.issues());
    }
    assert!(a.owes_trains());
    assert!(a.settle_owed());
    let stand = |x: &TrackApi| {
        let r = &x.w.svc.lines[l as usize].runs[0];
        r.node_s[*r.stop_idx.last().unwrap() as usize] - r.stop_s.last().unwrap()
    };
    assert!((stand(&a) - 30.0).abs() < 1e-6);
    assert_eq!(stand(&a), stand(&b));
    assert_eq!(seen(&a), seen(&b));
}
