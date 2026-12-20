use super::*;
use crate::track::wasm::test_util::{at_node, edge_at, ends, scenes::TEMPLATE_SIDE};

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
    let s0 = tool_station(&mut a, n0, 200, "West");
    let s1 = tool_station(&mut a, n1, 200, "East");
    crate::track::tests::terminals_at_dead_ends(&mut a.w);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s0, s1], 4, 2, 2, 30.0, 420.0, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let ends: Vec<f64> = free(0.0, 3000.0).iter().chain(free(6000.0, 3000.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let blue = a.route_pieces[0];
    a.settle_owed();
    a.take_settled_running();
    (a, blue)
}

fn t6710_branch_line(a: &mut TrackApi) -> u32 {
    let far = crate::track::wasm::test_util::node_near(a, 3500.0, 1500.0);
    let north = tool_station(a, far, 200, "North");
    crate::track::tests::terminals_at_dead_ends(&mut a.w);
    let stops = [a.w.net.line_stops(0)[0], north];
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 30.0, 420.0, 0, 0x1f77b4, "Planned".into()), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.line_broken(l));
    l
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
fn t6560_blueprint_undo_and_redo_are_answered() {
    let (mut a, _) = line_and_blueprint();
    let (mut b, _) = line_and_blueprint();
    b.set_answer_first(false);

    // 1. Open-ground blueprint click, undone and redone.
    let before1 = a.save();
    let open = ends(free(0.0, 5000.0), free(2000.0, 5000.0));
    assert_eq!(a.add_route(&open, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(b.add_route(&open, &[], 2, false), 0, "{}", b.issues());
    a.settle_owed();
    a.take_settled_running();

    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert!(a.owes());
    assert!(!a.owes_trains());
    a.settle_owed();
    assert!(!a.take_settled_running());
    assert_eq!(a.save(), b.save());
    assert_eq!(a.save(), before1);

    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(b.redo(), 0, "{}", b.issues());
    assert!(a.owes());
    assert!(!a.owes_trains());
    a.settle_owed();
    assert!(!a.take_settled_running());
    assert_eq!(a.save(), b.save());

    // 2. Blueprint click drawn on from the existing blueprint's end, undone and redone.
    let before2 = a.save();
    let tip_a = crate::track::wasm::test_util::node_near(&a, 6000.0, 3000.0);
    let tip_b = crate::track::wasm::test_util::node_near(&b, 6000.0, 3000.0);
    let ext_a = ends(at_node(&a, tip_a), free(8000.0, 3000.0));
    let ext_b = ends(at_node(&b, tip_b), free(8000.0, 3000.0));
    assert_eq!(a.add_route(&ext_a, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(b.add_route(&ext_b, &[], 2, false), 0, "{}", b.issues());
    a.settle_owed();
    a.take_settled_running();

    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert!(a.owes());
    assert!(!a.owes_trains());
    a.settle_owed();
    assert!(!a.take_settled_running());
    assert_eq!(a.save(), b.save());
    assert_eq!(a.save(), before2);

    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(b.redo(), 0, "{}", b.issues());
    assert!(a.owes());
    assert!(!a.owes_trains());
    a.settle_owed();
    assert!(!a.take_settled_running());
    assert_eq!(a.save(), b.save());

    // 3. Station on the running line's track: undo takes the whole path.
    let ea = edge_at(&a, 3000.0);
    let eb = edge_at(&b, 3000.0);
    assert_eq!(a.add_station_as(2, ea, 3000.0, 0.0, 200, "Mid".into(), TEMPLATE_SIDE, 2, 3000.0, 0.0), 0, "{}", a.issue_text());
    assert_eq!(b.add_station_as(2, eb, 3000.0, 0.0, 200, "Mid".into(), TEMPLATE_SIDE, 2, 3000.0, 0.0), 0, "{}", b.issue_text());
    a.settle_owed();

    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert!(!a.owes());
    assert_eq!(a.save(), b.save());
}

#[test]
fn t6560_a_runs_clicks_undone_answered_put_back_the_run() {
    let setup = || {
        let (mut a, _) = line_and_blueprint();
        let left = ends(free(0.0, 5000.0), free(2000.0, 5000.0));
        assert_eq!(a.add_route(&left, &[], 2, false), 0, "{}", a.issues());
        let n_l = crate::track::wasm::test_util::node_near(&a, 2000.0, 5000.0);
        let mid = ends(at_node(&a, n_l), free(4000.0, 5000.0));
        assert_eq!(a.add_route(&mid, &[], 2, false), 0, "{}", a.issues());
        let mid_edge = a.route_pieces[0];
        let n_r = crate::track::wasm::test_util::node_near(&a, 4000.0, 5000.0);
        let right = ends(at_node(&a, n_r), free(6000.0, 5000.0));
        assert_eq!(a.add_route(&right, &[], 2, false), 0, "{}", a.issues());
        let n_w = crate::track::wasm::test_util::node_near(&a, 0.0, 5000.0);
        let n_e = crate::track::wasm::test_util::node_near(&a, 6000.0, 5000.0);
        let sw = tool_station(&mut a, n_w, 200, "BlueW");
        let se = tool_station(&mut a, n_e, 200, "BlueE");
        crate::track::tests::terminals_at_dead_ends(&mut a.w);
        let planned = a.new_line_id();
        assert_eq!(a.set_line_with_trains(planned, &[sw, se], 4, 2, 2, 30.0, 420.0, 0, 0x1f77b4, "Planned".into()), 0, "{}", a.issues());
        assert_eq!(a.delete_edge(mid_edge), 0, "{}", a.issues());
        a.settle_owed();
        assert!(a.line_broken(planned));
        (a, planned)
    };
    let (mut a, planned) = setup();
    let (mut b, planned_b) = setup();
    assert_eq!(planned, planned_b);
    let before_run = a.save();

    // Two blueprint clicks in one run (before settle_owed): the first mends the planned line.
    for api in [&mut a, &mut b] {
        let n_l = crate::track::wasm::test_util::node_near(api, 2000.0, 5000.0);
        let n_r = crate::track::wasm::test_util::node_near(api, 4000.0, 5000.0);
        let mend = ends(at_node(api, n_l), at_node(api, n_r));
        assert_eq!(api.add_route(&mend, &[], 2, false), 0, "{}", api.issues());
        let extra = ends(free(0.0, 7000.0), free(2000.0, 7000.0));
        assert_eq!(api.add_route(&extra, &[], 2, false), 0, "{}", api.issues());
        api.settle_owed();
        assert!(!api.line_broken(planned));
    }

    b.set_answer_first(false);

    // Undo click 2 (later click of the run).
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.owes());
    assert!(!a.owes_trains());
    a.settle_owed();
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert_eq!(a.save(), b.save());
    assert_eq!(a.line_summary(0), b.line_summary(0));
    assert_eq!(a.line_summary(planned), b.line_summary(planned));

    // Undo click 1 (first click of the run): puts back the run on both.
    let before_a = crate::track::world::RUNS_PUT_BACK.with(|c| c.get());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.owes());
    assert!(!a.owes_trains());
    a.settle_owed();
    let da = crate::track::world::RUNS_PUT_BACK.with(|c| c.get()) - before_a;

    let before_b = crate::track::world::RUNS_PUT_BACK.with(|c| c.get());
    assert_eq!(b.undo(), 0, "{}", b.issues());
    let db = crate::track::world::RUNS_PUT_BACK.with(|c| c.get()) - before_b;

    assert!(da > 0, "answered undo of run's first click should put back the run");
    assert_eq!(da, db);
    assert_eq!(a.save(), b.save());
    assert_eq!(a.save(), before_run);
    assert_eq!(a.line_summary(0), b.line_summary(0));
    assert_eq!(a.line_summary(planned), b.line_summary(planned));

    // Redo both clicks.
    for _ in 0..2 {
        assert_eq!(a.redo(), 0, "{}", a.issues());
        assert!(a.owes());
        assert!(!a.owes_trains());
        a.settle_owed();
        assert_eq!(b.redo(), 0, "{}", b.issues());
        assert_eq!(a.save(), b.save());
        assert_eq!(a.line_summary(0), b.line_summary(0));
        assert_eq!(a.line_summary(planned), b.line_summary(planned));
    }

    // Mixed run: blueprint click joined by a station on the running line's track.
    b.set_answer_first(true);
    for api in [&mut a, &mut b] {
        let open = ends(free(0.0, 9000.0), free(2000.0, 9000.0));
        assert_eq!(api.add_route(&open, &[], 2, false), 0, "{}", api.issues());
        let e = edge_at(api, 3000.0);
        assert_eq!(api.add_station_as(2, e, 3000.0, 0.0, 200, "Mid".into(), TEMPLATE_SIDE, 2, 3000.0, 0.0), 0, "{}", api.issue_text());
        api.settle_owed();
    }
    b.set_answer_first(false);

    // Undo station (click 2) then blueprint (click 1): both take the whole path.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.owes());
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert_eq!(a.save(), b.save());

    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.owes());
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert_eq!(a.save(), b.save());
}
