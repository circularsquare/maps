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
    let (ra, rb) = (routes(&a, l), routes(&twin, l));
    for (va, vb) in ra.iter().zip(&rb) {
        assert_eq!(va.len(), vb.len());
        for (x, y) in va.iter().zip(vb) {
            assert_eq!((x.0, x.1, x.2, x.3), (y.0, y.1, y.2, y.3));
            assert!((x.4 - y.4).abs() <= y.4.abs().max(1.0) * 1e-6, "{} vs {}", x.4, y.4);
        }
    }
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

// Temporary test-only builder for 10a; 10c (T-7227) deletes it once the crossover tool writes blueprint nodes.
fn add_blueprint_crossover(a: &mut TrackApi, twin_single: &EdgeData, e: u32, clicks: [f64; 2], slots: [usize; 2]) -> (u32, [u32; 2]) {
    use crate::track::lateral::q64;
    use crate::track::tracks::BlueprintNode;
    use crate::track::world::{carry_lines, TrackRemap};

    let (nd1, _, _, s1) = a.w.net.split_plan_at(e, clicks[0]).unwrap();
    let (nd2, _, _, s2) = a.w.net.split_plan_at(e, clicks[1]).unwrap();
    let (n1, n2, single) = (a.w.net.alloc_node(), a.w.net.alloc_node(), a.w.net.alloc_edge());
    let mut host = a.w.net.edge_data(e).unwrap();
    let mut ids = a.w.net.next_end;
    let mut bps = host.tracks.blueprint_nodes().to_vec();
    for &(s, node) in &[(s1, n1), (s2, n2)] {
        let ends = host.tracks.recs().iter().map(|r| (r.key, BlueprintNode::fresh_ends(&mut ids))).collect();
        bps.push(BlueprintNode { s: q64(s), node, ends });
    }
    host.tracks.set_blueprint_nodes(bps);
    let sid = ids;
    ids += 2;
    a.w.net.next_end = ids;

    let mut single_data = twin_single.clone();
    single_data.a = n1;
    single_data.b = n2;
    single_data.tracks.recs_mut()[0].end = [sid, sid + 1];

    let (lo_first, k0, k1) = (s1 <= s2, host.tracks.recs()[slots[0]].key, host.tracks.recs()[slots[1]].key);
    let b1 = host.tracks.blueprint_nodes().iter().find(|b| b.node == n1).unwrap();
    let b2 = host.tracks.blueprint_nodes().iter().find(|b| b.node == n2).unwrap();
    let c1 = (b1.end_id(k0, usize::from(lo_first)), sid);
    let c2 = (b2.end_id(k1, usize::from(!lo_first)), sid + 1);

    let mut plans: Vec<_> = [n1, n2].into_iter().map(|node| {
        let i = host.tracks.blueprint_nodes().iter().position(|b| b.node == node).unwrap() as u32 + 1;
        TrackRemap::Plan { edge: e, i }
    }).collect();
    plans.sort_by_key(|r| match *r { TrackRemap::Plan { i, .. } => i, _ => 0 });

    let mut ops = vec![
        Op::Node { id: n1, data: Some(nd1) },
        Op::Node { id: n2, data: Some(nd2) },
        test_util::lay_piece(&a.w.net, e, host),
    ];
    ops.extend(Op::lay(single, single_data));
    ops.extend([Op::Conns { node: n1, conns: vec![c1] }, Op::Conns { node: n2, conns: vec![c2] }]);
    carry_lines(&a.w.net, &mut ops, &[], &plans);
    assert_eq!(a.run_answered(Op::Batch(ops)), 0, "{}", a.issues());
    (single, [n1, n2])
}

#[test]
fn t6565_blueprint_crossover_reads_as_its_split_twin() {
    use crate::track::capacity::crossover_diamonds;
    use crate::track::geom;
    use crate::track::net::{path_dir, path_key};

    let (mut a, _) = line_and_blueprint();
    let (mut twin, _) = line_and_blueprint();
    let e = edge_under(&a, 2000.0, 0.0);
    let plan = twin.plan_crossover(e, [2000.0, 2150.0], [0, 1], 3, false).unwrap();
    let twin_single = plan.ops.iter().find_map(|op| match op {
        Op::Edge { id, data: Some(d) } if *id == plan.single => Some(d.clone()),
        _ => None,
    }).unwrap();
    let (xo_t, n_t) = (plan.single, [plan.ends[0].0, plan.ends[1].0]);
    assert_eq!(twin.run_answered(Op::Batch(plan.ops)), 0, "{}", twin.issues());
    twin.settle_owed();

    let (xo_a, n_a) = add_blueprint_crossover(&mut a, &twin_single, e, [2000.0, 2150.0], [0, 1]);
    assert!(!a.owes_trains(), "blueprint crossover must not owe train work");

    // 1. host_run maps each single chainage to the same world point on both; only_host is None on the blueprint copy.
    let run_a = a.w.net.crossover(xo_a).expect("blueprint crossover recognized");
    let run_t = twin.w.net.crossover(xo_t).expect("split crossover recognized");
    assert_eq!(run_a.only_host(), None);
    assert!(run_t.only_host().is_some());
    let (spans_a, len_a) = run_a.spans(&a.w.net);
    let (spans_t, len_t) = run_t.spans(&twin.w.net);
    assert_eq!(spans_a.len(), 1);
    assert_eq!(spans_t.len(), 1);
    let (ea_len, et_len) = (a.w.net.edge_len[xo_a as usize], twin.w.net.edge_len[xo_t as usize]);
    for i in 0..=4 {
        let u = i as f64 * 0.25;
        let hs_a = spans_a[0].to_host(u * ea_len, ea_len, len_a);
        let hs_t = spans_t[0].to_host(u * et_len, et_len, len_t);
        let (ax, ay, _) = geom::pos_at(a.w.net.edge_pieces(spans_a[0].piece), hs_a);
        let (tx, ty, _) = geom::pos_at(twin.w.net.edge_pieces(spans_t[0].piece), hs_t);
        let dist_m = (ax - tx).hypot(ay - ty) / a.w.net.k_at(ay);
        assert!(dist_m < 1e-3, "host_run world point mismatch at u={u}: {dist_m} m");
        let back_a = spans_a[0].to_single(hs_a, ea_len, len_a);
        assert!((back_a - u * ea_len).abs() < 1e-6, "to_single round-trip mismatch at u={u}");
    }

    // 2. Drawn rail points (and shared double-track midline) match within 1 mm.
    let key_a = a.w.net.edge_recs[xo_a as usize].recs()[0].key;
    let key_t = twin.w.net.edge_recs[xo_t as usize].recs()[0].key;
    let (ra, rt) = (a.w.net.rail(xo_a, key_a), twin.w.net.rail(xo_t, key_t));
    let (ma, mt) = (ra.shared_mid_ctx([0.0, ea_len], [None, None]), rt.shared_mid_ctx([0.0, et_len], [None, None]));
    for i in 0..=4 {
        let u = i as f64 * 0.25;
        let (pa, pt) = (ra.point(u * ea_len), rt.point(u * et_len));
        let dist_m = (pa[0] - pt[0]).hypot(pa[1] - pt[1]) / a.w.net.k_at(pa[1]);
        assert!(dist_m < 1e-3 && (pa[2] - pt[2]).abs() < 1e-3, "drawn rail mismatch at u={u}: {dist_m} m");
        let [tax, tay] = ra.tangent(u * ea_len, 1.0);
        let [ttx, tty] = rt.tangent(u * et_len, 1.0);
        let (sma, smt) = (ra.shared_mid_with(&ma, u * ea_len, pa, [-tay, tax]), rt.shared_mid_with(&mt, u * et_len, pt, [-tty, ttx]));
        assert!((sma - smt).abs() < 1e-3, "shared_mid mismatch at u={u}: {sma} vs {smt}");
    }

    // 3. nodes_info_of badge bits at both nodes are equal (R58).
    let info_a = a.nodes_info_of(&n_a);
    let info_t = twin.nodes_info_of(&n_t);
    assert_eq!([info_a[6], info_a[16]], [info_t[6], info_t[16]], "badge flags mismatch");

    // 4. Construct and settle: routes, runs and cash equal.
    for api in [&mut a, &mut twin] {
        assert_eq!(api.construct_all(), 0, "{}", api.issues());
        api.settle_owed();
    }
    assert_eq!(a.cash, twin.cash);
    let routes = |api: &TrackApi, line| {
        let net = &api.w.net;
        let path = net.line_path(line);
        [path.to_vec(), net.return_path(net.line_stops(line), path, net.back_path(line).as_deref())].map(|v| {
            v.into_iter().map(|p| {
                let (x, y) = net.path_nodes(p);
                let pos = |n: u32| (net.node_x[n as usize], net.node_y[n as usize]);
                (pos(x), pos(y), path_key(p), path_dir(p), net.entry_time(p))
            }).collect::<Vec<_>>()
        })
    };
    assert_eq!(routes(&a, 0), routes(&twin, 0));
    assert_eq!(a.line_summary(0), twin.line_summary(0));
    for (run, other) in a.w.svc.lines[0].runs.iter().zip(&twin.w.svc.lines[0].runs) {
        assert_eq!((&run.node_s, &run.stop_s, &run.turn), (&other.node_s, &other.stop_s, &other.turn));
    }

    // 5. Two separate blueprint crossovers on one host give the same crossover_diamonds as their split twins (no scissors).
    let (mut b, _) = line_and_blueprint();
    let (mut b_twin, _) = line_and_blueprint();
    let eb = edge_under(&b, 2000.0, 0.0);
    let p1 = b_twin.plan_crossover(eb, [1500.0, 1650.0], [0, 1], 3, false).unwrap();
    let s1_data = p1.ops.iter().find_map(|op| match op {
        Op::Edge { id, data: Some(d) } if *id == p1.single => Some(d.clone()),
        _ => None,
    }).unwrap();
    assert_eq!(b_twin.run_answered(Op::Batch(p1.ops)), 0, "{}", b_twin.issues());
    let eb2 = edge_under(&b_twin, 3000.0, 0.0);
    let s_off = b_twin.w.net.project(eb2, 3000.0, 0.0).0;
    let p2 = b_twin.plan_crossover(eb2, [s_off, s_off + 150.0], [1, 0], 3, false).unwrap();
    let s2_data = p2.ops.iter().find_map(|op| match op {
        Op::Edge { id, data: Some(d) } if *id == p2.single => Some(d.clone()),
        _ => None,
    }).unwrap();
    assert_eq!(b_twin.run_answered(Op::Batch(p2.ops)), 0, "{}", b_twin.issues());

    let (xo1, _) = add_blueprint_crossover(&mut b, &s1_data, eb, [1500.0, 1650.0], [0, 1]);
    let (xo2, _) = add_blueprint_crossover(&mut b, &s2_data, eb, [3000.0, 3150.0], [1, 0]);
    assert!(b.w.net.crossover(xo1).is_some(), "first blueprint crossover must be recognized");
    assert!(b.w.net.crossover(xo2).is_some(), "second blueprint crossover must be recognized");
    let diamonds_t = crossover_diamonds(&b_twin.w.net);
    let diamonds_b = crossover_diamonds(&b.w.net);
    assert_eq!(diamonds_b.len(), diamonds_t.len(), "blueprint crossovers must match split twin's crossover_diamonds count");
    assert!(!diamonds_t.iter().any(|d| [p1.single, p2.single].contains(&d.e1) || [p1.single, p2.single].contains(&d.e2)));
    assert!(!diamonds_b.iter().any(|d| [xo1, xo2].contains(&d.e1) || [xo1, xo2].contains(&d.e2)), "disjoint blueprint crossovers must not emit phantom scissors");

    // 6. A split crossover whose middle piece gains a blueprint branch heading toward its far end stays recognized.
    let (mut c, _) = line_and_blueprint();
    let ec = edge_under(&c, 2000.0, 0.0);
    let pc = c.plan_crossover(ec, [2000.0, 2150.0], [0, 1], 3, true).unwrap();
    let xo_c = pc.single;
    assert_eq!(c.run_answered(Op::Batch(pc.ops)), 0, "{}", c.issues());
    c.settle_owed();
    let mid_c = c.w.net.crossover(xo_c).and_then(|r| r.only_host()).expect("split crossover host");
    let s_mid = c.w.net.edge_len[mid_c as usize] * 0.5;
    let (_, branch_ops) = c.blueprint_node_ops(mid_c, s_mid, (3500.0, 1500.0));
    assert_eq!(c.run_answered(Op::Batch(branch_ops)), 0, "{}", c.issues());
    assert_eq!(c.w.net.edge_recs[mid_c as usize].blueprint_nodes().len(), 1, "branch sits on crossover host");
    let run_c = c.w.net.crossover(xo_c).expect("crossover stays recognized past intermediate blueprint branch");
    assert_eq!(run_c.only_host(), Some(mid_c), "merged window stays whole-piece");
}

#[test]
fn t6567_line_delete_and_new_are_answered() {
    let setup = || {
        let (mut a, _) = line_and_blueprint();
        let stops = a.w.net.line_stops(0).to_vec();
        let l2 = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l2, &stops, 4, 2, 2, 30.0, 420.0, 0, 0x1f77b4, "Line 2".into()), 0, "{}", a.issues());
        a.settle_owed();
        (a, l2)
    };
    let (mut a, l2) = setup();
    let (mut b, l2_b) = setup();
    assert_eq!(l2, l2_b);
    b.set_answer_first(false);

    // 1. Delete the first line on both: answered on `a`, identical after settle.
    assert_eq!(a.remove_line(0), 0, "{}", a.issues());
    assert!(a.owes());
    assert!(a.owes_trains());
    assert_eq!(b.remove_line(0), 0, "{}", b.issues());
    a.settle_owed();
    assert_eq!(a.save(), b.save());
    assert_eq!(a.cash(), b.cash());
    assert_eq!(a.fleet(), b.fleet());
    assert_eq!(a.line_summary(l2), b.line_summary(l2));

    // 2. Undo and redo the delete: undo takes the whole path (not local), saves match after each.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.owes());
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert_eq!(a.save(), b.save());

    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert!(!a.owes());
    assert_eq!(b.redo(), 0, "{}", b.issues());
    assert_eq!(a.save(), b.save());

    // 3. New running line by `commit_local` of `Op::Line` against `run` of the same op on `b`.
    let data = a.w.net.line_data(l2).map(|mut d| {
        d.name = "Line 3".into();
        d
    });
    let new_id = a.new_line_id();
    assert_eq!(b.new_line_id(), new_id);
    let op = Op::Line { id: new_id, data };
    assert_eq!(a.run_answered(op.clone()), 0, "{}", a.issues());
    assert!(a.owes());
    assert!(a.owes_trains());
    assert_eq!(b.run(op), 0, "{}", b.issues());
    a.settle_owed();
    assert_eq!(a.save(), b.save());
    assert_eq!(a.cash(), b.cash());
    assert_eq!(a.fleet(), b.fleet());

    // 4. T-7318: Click 1 changes an existing line's trains (`set_line_with_trains` -> `run_answered`); once the settle
    //    piece (`RATES_SET`) has run, Click 2 arrives and restarts the run (`put_back_run`).
    let (mut a1, blue) = line_and_blueprint();
    let (mut b1, blue_b) = line_and_blueprint();
    assert_eq!(blue, blue_b);
    b1.set_answer_first(false);

    let stops = a1.w.net.line_stops(0).to_vec();
    assert_eq!(a1.w.net.line_trains[0], Some([4, 2, 2]));
    assert_eq!(a1.set_line_with_trains(0, &stops, 6, 4, 2, 30.0, 420.0, 0, 0xd7263d, "Line".into()), 0, "{}", a1.issues());
    assert!(a1.owes(), "existing line stop+trains edit is answered");
    while a1.owed_piece() < 4 {
        assert!(a1.settle_owed_step(), "expected settle piece before timing");
    }
    assert_eq!(a1.w.net.line_trains[0], Some([6, 4, 2]), "new count set before second click");
    assert_eq!(a1.add_station(1, blue, 3000.0, 3000.0, 200, "Mid".into()), 0, "{}", a1.issues());
    a1.settle_owed();

    assert_eq!(b1.set_line_with_trains(0, &stops, 6, 4, 2, 30.0, 420.0, 0, 0xd7263d, "Line".into()), 0, "{}", b1.issues());
    assert_eq!(b1.add_station(1, blue_b, 3000.0, 3000.0, 200, "Mid".into()), 0, "{}", b1.issues());

    assert_eq!(a1.w.net.line_trains[0], Some([6, 4, 2]), "second click after settle must keep first click's new train count");
    assert_eq!(a1.save(), b1.save());
    assert_eq!(a1.fleet(), b1.fleet());
    assert_eq!(a1.cash(), b1.cash());

    // Undoing both clicks restores the original train count and matches the whole-path twin.
    assert_eq!(a1.undo(), 0, "{}", a1.issues());
    assert_eq!(a1.undo(), 0, "{}", a1.issues());
    assert_eq!(b1.undo(), 0, "{}", b1.issues());
    assert_eq!(b1.undo(), 0, "{}", b1.issues());
    assert_eq!(a1.w.net.line_trains[0], Some([4, 2, 2]));
    assert_eq!(a1.save(), b1.save());
    assert_eq!(a1.cash(), b1.cash());

    // 5. T-7318 reverse order: Click 1 is a station click; after its settle piece, Click 2 changes an existing line's trains.
    let (mut c, blue_c) = line_and_blueprint();
    let (mut d, blue_d) = line_and_blueprint();
    d.set_answer_first(false);
    let stops_c = c.w.net.line_stops(0).to_vec();
    assert_eq!(c.add_station(1, blue_c, 3000.0, 3000.0, 200, "Mid".into()), 0, "{}", c.issues());
    while c.owed_piece() < 4 {
        assert!(c.settle_owed_step(), "expected settle piece before timing");
    }
    assert_eq!(c.set_line_with_trains(0, &stops_c, 6, 4, 2, 30.0, 420.0, 0, 0xd7263d, "Line".into()), 0, "{}", c.issues());
    c.settle_owed();

    assert_eq!(d.add_station(1, blue_d, 3000.0, 3000.0, 200, "Mid".into()), 0, "{}", d.issues());
    assert_eq!(d.set_line_with_trains(0, &stops_c, 6, 4, 2, 30.0, 420.0, 0, 0xd7263d, "Line".into()), 0, "{}", d.issues());
    assert_eq!(c.w.net.line_trains[0], Some([6, 4, 2]), "second click changing trains after settle must keep its new count");
    assert_eq!(c.save(), d.save());
}

#[test]
fn t7226_auto_crossover_clears_blueprint_nodes_and_stretch() {
    use crate::track::geom;

    let world_ends = |api: &TrackApi, e: u32, span: [f64; 2]| -> [(f64, f64); 2] {
        span.map(|s| {
            let (x, y, _) = geom::pos_at(api.w.net.edge_pieces(e), s);
            (x, y)
        })
    };
    let assert_same_ends = |api: &TrackApi, p: [(f64, f64); 2], q: [(f64, f64); 2], label: &str| {
        for i in 0..2 {
            let dist_m = (p[i].0 - q[i].0).hypot(p[i].1 - q[i].1) / api.w.net.k_at(p[i].1);
            assert!(dist_m < 1e-3, "{label} end {i} mismatch: {dist_m} m ({:?} vs {:?})", p[i], q[i]);
        }
    };

    // 1. Automatic crossover beside a blueprint crossover lands where it lands beside the split twin.
    let (mut a, _) = line_and_blueprint();
    let (mut twin, _) = line_and_blueprint();
    let e = edge_under(&a, 2000.0, 0.0);
    let plan = twin.plan_crossover(e, [2000.0, 2150.0], [0, 1], 3, false).unwrap();
    let twin_single = plan.ops.iter().find_map(|op| match op {
        Op::Edge { id, data: Some(d) } if *id == plan.single => Some(d.clone()),
        _ => None,
    }).unwrap();
    assert_eq!(twin.run_answered(Op::Batch(plan.ops)), 0, "{}", twin.issues());
    twin.settle_owed();

    let (xo_a, _) = add_blueprint_crossover(&mut a, &twin_single, e, [2000.0, 2150.0], [0, 1]);
    assert!(a.w.net.crossover(xo_a).is_some());

    let edge_at_s = |src: &TrackApi, src_e: u32, s: f64, dst: &TrackApi| -> u32 {
        let (x, y, _) = geom::pos_at(src.w.net.edge_pieces(src_e), s);
        edge_under(dst, x, y)
    };
    let e_left = edge_at_s(&a, e, 1500.0, &twin);
    let e_mid = edge_at_s(&a, e, 2075.0, &twin);
    let e_right = edge_at_s(&a, e, 2500.0, &twin);
    let right_len = twin.w.net.edge_len[e_right as usize];

    let spot_a_l = a.spot_on_piece(e, (1000.0, 2200.0), [0, 1], true, None).expect("left spot on blueprint host");
    let spot_t_l = twin.spot_on_piece(e_left, (1000.0, twin.w.net.edge_len[e_left as usize]), [0, 1], true, None).expect("left spot on twin");
    assert_same_ends(&a, world_ends(&a, e, spot_a_l), world_ends(&twin, e_left, spot_t_l), "beside blueprint xo (left)");

    let spot_a_r = a.spot_on_piece(e, (2000.0, 3000.0), [0, 1], false, None).expect("right spot on blueprint host");
    let spot_t_r = twin.spot_on_piece(e_right, (0.0, right_len.min(850.0)), [0, 1], false, None).expect("right spot on twin");
    assert_same_ends(&a, world_ends(&a, e, spot_a_r), world_ends(&twin, e_right, spot_t_r), "beside blueprint xo (right)");

    assert!(a.spot_on_piece(e, (2000.0, 2150.0), [0, 1], false, None).is_none(), "no auto xo inside blueprint xo stretch");
    assert_eq!(a.w.net.xo_room(e, (2000.0, 2150.0), [0, 1]), 0.0, "aggressive xo_room inside blueprint xo stretch is 0");
    let room_a_l = a.w.net.xo_room(e, (1000.0, 2150.0), [0, 1]);
    let room_t_l = twin.w.net.xo_room(e_left, (1000.0, twin.w.net.edge_len[e_left as usize]), [0, 1]);
    assert!((room_a_l - room_t_l).abs() < 1e-3, "aggressive xo_room left mismatch: {room_a_l} vs {room_t_l}");
    let room_a_r = a.w.net.xo_room(e, (2000.0, 3000.0), [0, 1]);
    let room_t_r = twin.w.net.xo_room(e_right, (0.0, 850.0), [0, 1]);
    assert!((room_a_r - room_t_r).abs() < 1e-3, "aggressive xo_room right mismatch: {room_a_r} vs {room_t_r}");

    // 2. Automatic crossover keeps clear of a blueprint branch node, matching the split twin.
    let (mut b, _) = line_and_blueprint();
    let (mut b_twin, _) = line_and_blueprint();
    let eb = edge_under(&b, 2000.0, 0.0);
    let sb = b.w.net.project(eb, 2000.0, 0.0).0;
    let (_, b_ops) = b.blueprint_node_ops(eb, sb, (3500.0, 1500.0));
    assert_eq!(b.run_answered(Op::Batch(b_ops)), 0, "{}", b.issues());
    let path = [2.0, eb as f64, 2000.0, 5.0, 0.0, 0.0, 0.0, 3500.0, 1500.0, 0.0];
    assert_eq!(b_twin.add_route(&path, &[], 2, false), 0, "{}", b_twin.issues());
    b_twin.split_twin(eb, sb);

    let b_left = edge_at_s(&b, eb, sb - 500.0, &b_twin);
    let b_right = edge_at_s(&b, eb, sb + 500.0, &b_twin);
    assert!(b.spot_on_piece(eb, (sb - 35.0, sb + 35.0), [0, 1], false, None).is_none(), "no auto xo across blueprint branch node");

    let sb_a_l = b.spot_on_piece(eb, (sb - 1000.0, sb + 35.0), [0, 1], true, None).expect("left spot beside blueprint branch");
    let sb_t_l = b_twin.spot_on_piece(b_left, (sb - 1000.0, b_twin.w.net.edge_len[b_left as usize]), [0, 1], true, None).expect("left spot beside real branch");
    assert_same_ends(&b, world_ends(&b, eb, sb_a_l), world_ends(&b_twin, b_left, sb_t_l), "beside blueprint branch (left)");

    let sb_a_r = b.spot_on_piece(eb, (sb - 35.0, sb + 1000.0), [0, 1], false, None).expect("right spot beside blueprint branch");
    let sb_t_r = b_twin.spot_on_piece(b_right, (0.0, 1000.0), [0, 1], false, None).expect("right spot beside real branch");
    assert_same_ends(&b, world_ends(&b, eb, sb_a_r), world_ends(&b_twin, b_right, sb_t_r), "beside blueprint branch (right)");

    // 3. stretch_plan matches the split twin's middle piece vertices (straight and curved).
    let assert_same_pis = |api: &TrackApi, got: &[Pi], want: &[Pi], label: &str| {
        assert_eq!(got.len(), want.len(), "{label} vertex count mismatch");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let dist_m = (g.x - w.x).hypot(g.y - w.y) / api.w.net.k_at(g.y);
            assert!(dist_m < 1e-3 && (g.radius - w.radius).abs() < 1e-2 && g.level == w.level, "{label} vertex {i} mismatch: {g:?} vs {w:?}");
        }
    };
    let stretch_straight = a.w.net.stretch_plan(e, 2000.0, 2150.0).unwrap();
    assert_same_pis(&a, &stretch_straight, &twin.w.net.edge_vertices(e_mid), "stretch_plan straight");

    let mut c = api();
    c.set_cash(6000.0);
    let curved_ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(2000.0, 1000.0).iter()).copied().collect();
    assert_eq!(c.add_route(&curved_ends, &[1000.0, 0.0, 500.0, 0.0], 2, false), 0, "{}", c.issues());
    let ec = c.route_pieces[0];
    let len_c = c.w.net.edge_len[ec as usize];
    let (lo_c, hi_c) = (len_c * 0.35, len_c * 0.65);
    let stretch_curved = c.w.net.stretch_plan(ec, lo_c, hi_c).unwrap();
    let half_lo = c.w.net.stretch_plan(ec, 0.0, hi_c).unwrap();
    let half_hi = c.w.net.stretch_plan(ec, lo_c, len_c).unwrap();
    let (_, _, second_edge, s_lo) = c.w.net.split_plan_at(ec, lo_c).unwrap();
    let (_, first_hi, _, _) = c.w.net.split_plan_at(ec, hi_c).unwrap();
    assert_eq!(half_lo[1..half_lo.len() - 1], first_hi.pis[..], "stretch_plan(0, hi) matches split_plan_at first half");
    assert_eq!(half_hi[1..half_hi.len() - 1], second_edge.pis[..], "stretch_plan(lo, len) matches split_plan_at second half");

    let (n1, e1, n2, e2) = (c.w.net.alloc_node(), c.w.net.alloc_edge(), c.w.net.alloc_node(), c.w.net.alloc_edge());
    assert_eq!(c.run(Op::Batch(vec![
        Op::Split { edge: ec, s: lo_c, node: n1, new_edge: e1 },
        Op::Split { edge: e1, s: hi_c - s_lo, node: n2, new_edge: e2 },
    ])), 0, "{}", c.issues());
    assert_same_pis(&c, &stretch_curved, &c.w.net.edge_vertices(e1), "stretch_plan curved");
}
