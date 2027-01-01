use super::*;
use crate::track::wasm::test_util::{at_node, edge_at, ends, scenes::{TEMPLATE_ISLAND, TEMPLATE_SIDE}};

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
        assert_eq!(self.run_answered(Op::Split { edge: e, s, node, new_edge, ends: vec![] }), 0, "{}", self.issues());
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
    assert_eq!(a.set_line_with_trains(id, &[s0, s1], 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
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
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0x1f77b4, "Planned".into()), 0, "{}", a.issues());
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
        assert_eq!(a.set_line_with_trains(planned, &[sw, se], 4, 2, 2, 0, 0x1f77b4, "Planned".into()), 0, "{}", a.issues());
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

    // T-7966: a stop click undone before its train work ends leaves the cash, the fleet and the save as before it.
    let e = edge_at(&a, 3000.0);
    assert_eq!(a.add_station_as(2, e, 3000.0, 0.0, 200, "Mid".into(), TEMPLATE_SIDE, 2, 3000.0, 0.0), 0, "{}", a.issue_text());
    a.settle_owed();
    let mid = crate::track::wasm::test_util::node_near(&a, 3000.0, 0.0);
    let kept = |a: &TrackApi| (a.save(), a.cash(), a.fleet);
    let before = kept(&a);
    for pieces in 0..=3 {
        assert_eq!(a.toggle_stop(0, mid), 0, "{}", a.issues());
        assert!(a.owes_trains());
        for _ in 0..pieces {
            assert!(a.settle_owed_step(), "more to come");
        }
        assert_eq!(a.undo(), 0, "{}", a.issues());
        // (after the settle, the third piece, the undo goes the whole way)
        assert_eq!(a.owes(), (1..3).contains(&pieces), "undone after {pieces} pieces");
        a.settle_owed();
        assert!(kept(&a) == before, "undone after {pieces} pieces");
        assert!(a.can_redo());
    }
}

/// Draw a manual crossover on piece `e` between chainages `clicks` and track `slots` via the player's route tool.
pub(super) fn draw_crossover(a: &mut TrackApi, e: u32, clicks: [f64; 2], slots: [usize; 2]) -> (u32, [u32; 2]) {
    use crate::track::geom;
    let p = clicks.map(|s| geom::pos_at(a.w.net.edge_pieces(e), s));
    let route_ends = [2.0, e as f64, p[0].0, p[0].1, 0.0, 2.0, e as f64, p[1].0, p[1].1, 0.0];
    a.set_route_pick(&[e as f64, slots[0] as f64, clicks[0], e as f64, slots[1] as f64, clicks[1]]);
    assert_eq!(a.add_route(&route_ends, &[], 1, false), 0, "{}", a.issues());
    let single = a.route_pieces[0];
    let ends = [a.w.net.edge_a[single as usize], a.w.net.edge_b[single as usize]];
    (single, ends)
}

#[test]
fn t6565_blueprint_crossover_reads_as_its_split_twin() {
    use crate::track::capacity::crossover_diamonds;
    use crate::track::geom;
    use crate::track::net::{path_dir, path_key};

    let (mut a, _) = line_and_blueprint();
    let (mut twin, _) = line_and_blueprint();
    let e = edge_under(&a, 2000.0, 0.0);
    let plan = twin.plan_crossover(e, [2000.0, 2150.0], [0, 1], 3, false, Fit::Normal).unwrap();
    let (xo_t, n_t) = (plan.single, [plan.ends[0].0, plan.ends[1].0]);
    assert_eq!(twin.run_answered(Op::Batch(plan.ops)), 0, "{}", twin.issues());
    twin.settle_owed();

    let (xo_a, n_a) = draw_crossover(&mut a, e, [2000.0, 2150.0], [0, 1]);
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

    // 2. Drawn rail points match within 1 mm.
    let key_a = a.w.net.edge_recs[xo_a as usize].recs()[0].key;
    let key_t = twin.w.net.edge_recs[xo_t as usize].recs()[0].key;
    let (ra, rt) = (a.w.net.rail(xo_a, key_a), twin.w.net.rail(xo_t, key_t));
    for i in 0..=4 {
        let u = i as f64 * 0.25;
        let (pa, pt) = (ra.point(u * ea_len), rt.point(u * et_len));
        let dist_m = (pa[0] - pt[0]).hypot(pa[1] - pt[1]) / a.w.net.k_at(pa[1]);
        assert!(dist_m < 1e-3 && (pa[2] - pt[2]).abs() < 1e-3, "drawn rail mismatch at u={u}: {dist_m} m");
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
    let p1 = b_twin.plan_crossover(eb, [1500.0, 1650.0], [0, 1], 3, false, Fit::Normal).unwrap();
    assert_eq!(b_twin.run_answered(Op::Batch(p1.ops)), 0, "{}", b_twin.issues());
    let eb2 = edge_under(&b_twin, 3000.0, 0.0);
    let s_off = b_twin.w.net.project(eb2, 3000.0, 0.0).0;
    let p2 = b_twin.plan_crossover(eb2, [s_off, s_off + 150.0], [1, 0], 3, false, Fit::Normal).unwrap();
    assert_eq!(b_twin.run_answered(Op::Batch(p2.ops)), 0, "{}", b_twin.issues());

    let (xo1, _) = draw_crossover(&mut b, eb, [1500.0, 1650.0], [0, 1]);
    let (xo2, _) = draw_crossover(&mut b, eb, [3000.0, 3150.0], [1, 0]);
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
    let pc = c.plan_crossover(ec, [2000.0, 2150.0], [0, 1], 3, true, Fit::Normal).unwrap();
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
        assert_eq!(a.set_line_with_trains(l2, &stops, 4, 2, 2, 0, 0x1f77b4, "Line 2".into()), 0, "{}", a.issues());
        crate::track::wasm::test_util::light_all_ends(&mut a);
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

    // 4. T-7318: Click 1 changes an existing line's trains (`run_answered`); once the settle
    //    piece (`RATES_SET`) has run, Click 2 arrives and restarts the run (`put_back_run`).
    let (mut a1, blue) = line_and_blueprint();
    let (mut b1, blue_b) = line_and_blueprint();
    assert_eq!(blue, blue_b);
    b1.set_answer_first(false);

    let more_trains = |a: &mut TrackApi| {
        let d = a.w.net.line_data(0).unwrap();
        a.run_answered(Op::Line { id: 0, data: Some(crate::track::net::LineData { trains: Some([6, 4, 2]), ..d }) })
    };
    assert_eq!(a1.w.net.line_trains[0], Some([4, 2, 2]));
    assert_eq!(more_trains(&mut a1), 0, "{}", a1.issues());
    assert!(a1.owes(), "an existing line's trains edit is answered");
    while a1.owed_piece() < 3 {
        assert!(a1.settle_owed_step(), "expected settle piece before timing");
    }
    assert_eq!(a1.w.net.line_trains[0], Some([6, 4, 2]), "new count set before second click");
    assert_eq!(a1.add_station(1, blue, 3000.0, 3000.0, 200, "Mid".into()), 0, "{}", a1.issues());
    a1.settle_owed();

    assert_eq!(more_trains(&mut b1), 0, "{}", b1.issues());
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
    assert_eq!(c.add_station(1, blue_c, 3000.0, 3000.0, 200, "Mid".into()), 0, "{}", c.issues());
    while c.owed_piece() < 3 {
        assert!(c.settle_owed_step(), "expected settle piece before timing");
    }
    assert_eq!(more_trains(&mut c), 0, "{}", c.issues());
    c.settle_owed();

    assert_eq!(d.add_station(1, blue_d, 3000.0, 3000.0, 200, "Mid".into()), 0, "{}", d.issues());
    assert_eq!(more_trains(&mut d), 0, "{}", d.issues());
    assert_eq!(c.w.net.line_trains[0], Some([6, 4, 2]), "second click changing trains after settle must keep its new count");
    assert_eq!(c.save(), d.save());

    // The worker lays out phases only for lines still in lines_info, even while service is owed.
    use crate::track::wasm::test_util::meta_phases;
    assert!(c.w.svc.lines[0].running);
    assert!(meta_phases(&c.profile_meta()) > 0);
    assert_eq!(c.remove_line(0), 0, "{}", c.issues());
    assert!(c.owes_trains());
    assert!(c.lines_info().is_empty());
    let counted = meta_phases(&c.profile_meta());
    assert_eq!(counted, 0);
    assert_eq!(c.phases().len(), counted * 4);
    assert!(c.line_phases(0).is_empty());

    t8640_a_drawn_line_gets_its_type_in_the_click();
    t8640_a_drawn_line_starts_with_its_stops_whatever_the_cash();
    t8640_quick_clicks_buy_only_the_last_types_cars();
    t8640_the_type_is_read_after_the_clicks_crossovers();
    t8640_a_try_with_no_route_is_taken_back_owed();
    t8640_loops_and_trams();
    t8640_the_type_sorts_the_passing_station();
}

/// Line `l` as the page draws it: its clicks answered first, its type following its route.
fn drawing(a: &mut TrackApi, l: u32) {
    a.settle_owed();
    a.take_trains_bought();
    a.set_answer_first(true);
    a.auto_type(Some(l));
}

fn type_of(a: &TrackApi, l: u32) -> TrainType {
    a.w.net.line_type(l)
}

fn all_high_speed(a: &mut TrackApi) {
    let edges = live_edges(a);
    assert_eq!(a.set_edges_kind(&edges, TrackKind::HighSpeed as i32 + 1, &[]), 0, "{}", a.issues());
}

fn one_stop(a: &mut TrackApi, stop: u32) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[stop], 6, 4, 2, 0, 0, "Drawn".into()), 0, "{}", a.issues());
    l
}

/// Builds the crossovers one-stop line `l` needs with each of `ways`, so that it runs as soon as it has those stops, then
/// leaves it at its one stop with no cars owned.
fn build_turns(a: &mut TrackApi, l: u32, ways: &[&[u32]]) {
    let one = a.line_stops(l);
    for stops in ways {
        assert_eq!(a.set_stops(l, stops), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(a.line_running(l), "premise: it runs");
    }
    assert_eq!(a.set_stops(l, &one), 0, "{}", a.issues());
    a.settle_owed();
    a.set_fleets(&vec![0; a.fleets().len()]);
}

fn t8640_a_drawn_line_gets_its_type_in_the_click() {
    let (mut a, l, stops) = runrows_tests::one_stop_line(true, None);
    build_turns(&mut a, l, &[&stops]);
    drawing(&mut a, l);
    let (cash, cars) = (a.cash(), a.fleets());
    assert_eq!(a.set_stops(l, &stops), 0, "{}", a.issues());
    assert_eq!(type_of(&a, l), TrainType::HighSpeed, "in the click's own answer");
    assert!(a.owes());
    assert_eq!((a.cash(), a.fleets()), (cash, cars.clone()));
    assert!(a.take_trains_bought().is_empty());
    a.settle_owed();
    let hs = TrainType::HighSpeed.spec().fleet;
    let mut want = cars;
    want[hs] = a.fleets()[hs];
    assert!(want[hs] > 0);
    assert_eq!(a.fleets(), want, "only high-speed cars");
    let paid = want[hs] as f64 * FLEET_ROWS[hs].price;
    assert!((cash - a.cash() - paid).abs() < 1e-6, "paid once: {} of {paid}", cash - a.cash());

    // One undo takes back the stop and the type, and the next click gives the type again, as a redo does.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!((type_of(&a, l), a.line_stops(l)), (TrainType::Train, stops[..1].to_vec()));
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!((type_of(&a, l), a.line_stops(l)), (TrainType::HighSpeed, stops.to_vec()));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.set_stops(l, &stops), 0, "{}", a.issues());
    assert_eq!(type_of(&a, l), TrainType::HighSpeed, "after an undo");

    // No line being drawn, or another one.
    let plain = |other: bool| {
        let (mut a, l, stops) = runrows_tests::one_stop_line(true, None);
        let second = one_stop(&mut a, stops[1]);
        drawing(&mut a, second);
        if !other { a.auto_type(None); }
        assert_eq!(a.set_stops(l, &stops), 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!([l, second].map(|x| type_of(&a, x)), [TrainType::Train; 2]);
        a.save()
    };
    assert_eq!(plain(true), plain(false));

    // Another type is one the player picked.
    let (mut a, l, stops) = runrows_tests::one_stop_line(true, None);
    drawing(&mut a, l);
    assert_eq!(a.set_line_type(l, TrainType::Metro as u8), 0, "{}", a.issues());
    assert_eq!(a.set_stops(l, &stops), 0, "{}", a.issues());
    assert_eq!(type_of(&a, l), TrainType::Metro);
}

/// A track's New line, which starts with both stops, is never refused for money, as its stop clicks aren't.
fn t8640_a_drawn_line_starts_with_its_stops_whatever_the_cash() {
    let start = |drawn: bool, cash: f64| {
        let (mut a, l, stops) = runrows_tests::one_stop_line(true, None);
        build_turns(&mut a, l, &[&stops]);
        a.set_cash(cash);
        let new = a.new_line_id();
        if drawn { a.auto_type(Some(new)); }
        let r = a.set_line_with_trains(new, &stops, 6, 4, 2, 0, 0, "New".into());
        a.settle_owed();
        (r, a, new, stops.to_vec())
    };
    let price = |drawn: bool| {
        let (r, a, ..) = start(drawn, 1e6);
        assert_eq!(r, 0, "{}", a.issues());
        1e6 - a.cash()
    };
    let (ordinary, fast) = (price(false), price(true));
    assert!(0.0 < ordinary && ordinary < fast, "premise: {ordinary}, {fast}");
    let cash = (ordinary + fast) / 2.0;
    let (r, a, new, stops) = start(true, cash);
    assert_eq!(r, 0, "money short: {:?}", a.money_short);
    assert_eq!((type_of(&a, new), a.line_stops(new)), (TrainType::HighSpeed, stops));
    assert!((a.cash() - (cash - fast)).abs() < 1e-6, "{}", a.cash());

    let (r, a, ..) = start(false, ordinary / 2.0);
    assert!(r != 0 && a.money_short.is_some(), "a line not being drawn is refused");
}

fn t8640_quick_clicks_buy_only_the_last_types_cars() {
    for fast_last in [true, false] {
        let mut a = api();
        a.set_cash(1e6);
        a.set_route_hsr(!fast_last);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let joint = at_node(&a, crate::track::wasm::test_util::node_near(&a, 3000.0, 0.0));
        a.set_route_hsr(fast_last);
        assert_eq!(a.add_route(&ends(joint, free(9000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let stops = [(300.0, "West"), (2700.0, "Mid"), (8700.0, "East")].map(|(x, name)| crate::track::wasm::test_util::place(&mut a, x, 0.0, 120, name));
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l = one_stop(&mut a, stops[0]);
        build_turns(&mut a, l, &[&stops[..2], &stops]);
        drawing(&mut a, l);
        let was = a.fleets();
        let [first, last] = if fast_last { [TrainType::Train, TrainType::HighSpeed] } else { [TrainType::HighSpeed, TrainType::Train] };
        for (n, want) in [(2, first), (3, last)] {
            assert_eq!(a.set_stops(l, &stops[..n]), 0, "{}", a.issues());
            assert_eq!(type_of(&a, l), want, "{n} stops");
        }
        a.settle_owed();
        let now = a.fleets();
        assert_eq!(now[first.spec().fleet], was[first.spec().fleet], "none of the first click's type");
        assert!(now[last.spec().fleet] > was[last.spec().fleet]);
    }
}

/// Track that is high-speed for 20 m more than half the way, before the click cuts ordinary crossovers into it.
fn t8640_the_type_is_read_after_the_clicks_crossovers() {
    use crate::track::wasm::test_util::{edge_at, place};
    let mut a = api();
    a.set_route_hsr(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let stops = [place(&mut a, 300.0, 0.0, 120, "West"), place(&mut a, 2700.0, 0.0, 120, "East")];
    for x in [1000.0, 1540.0, 2040.0] {
        assert_eq!(a.add_point(edge_at(&a, x), x, 0.0), 0, "{}", a.issues());
    }
    // (both tracks high-speed for 540 m, neither for 500 m, one elsewhere)
    let [both, neither] = [1300.0, 1800.0].map(|x| edge_at(&a, x));
    let edges: Vec<u32> = live_edges(&a).into_iter().filter(|&e| e != both).collect();
    let slots: Vec<u32> = edges.iter().map(|&e| if e == neither { 3 } else { 1 }).collect();
    assert_eq!(a.set_edges_kind(&edges, TrackKind::Regular as i32 + 1, &slots), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = one_stop(&mut a, stops[0]);
    drawing(&mut a, l);
    assert_eq!(a.set_stops(l, &stops), 0, "{}", a.issues());
    let share = a.w.net.line_fast_share(l);
    assert!(share < 0.5 && share * 4800.0 + 58.0 > 2400.0, "premise: only the crossovers make it less than half, {share}");
    assert_eq!(type_of(&a, l), TrainType::Train);
    a.settle_owed();
    assert_eq!(type_of(&a, l), TrainType::Train);
}

fn t8640_a_try_with_no_route_is_taken_back_owed() {
    let mut s = crate::track::wasm::test_util::scenes::straight(2, 8000.0, &[(500.0, "A"), (4000.0, "B"), (7500.0, "C")]);
    let a = &mut s.a;
    all_high_speed(a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (l, other) = (one_stop(a, s.stations[0]), one_stop(a, s.stations[0]));
    build_turns(a, l, &[&s.stations, &s.stations[..2]]);
    drawing(a, l);
    assert_eq!(a.set_stops(l, &s.stations), 0, "{}", a.issues());
    assert_eq!(type_of(a, l), TrainType::HighSpeed);
    a.settle_owed();
    assert_eq!(a.set_stops(other, &s.stations[..2]), 0, "{}", a.issues());
    assert!(a.owes_trains());
    let kept = |a: &TrackApi| (a.cash(), a.fleets(), type_of(a, l), a.w.net.line_data(l));
    let was = kept(a);

    // What `commit_line_in` does with a removal that ends with no route.
    let mut d = a.w.net.line_data(l).unwrap();
    d.drop_stops(&a.w.net, |_, _, stop| stop.node != s.stations[1]);
    assert_eq!(a.commit_unrouted(l, &d, vec![], crate::track::wasm::crossovers::EditKind::Removal), 0, "{}", a.issues());
    assert!(a.w.net.line_path(l).is_empty(), "premise: no route");
    assert_eq!(type_of(a, l), TrainType::HighSpeed, "a line with no route keeps its type");
    a.take_back();
    assert!(a.owes_trains(), "the other line's click is still owed");
    assert!(kept(a) == was);
}

fn t8640_loops_and_trams() {
    let mut r = crate::track::wasm::test_util::scenes::double_ring();
    // (the ring is built)
    let edges = live_edges(&r.a);
    assert_eq!(r.a.rebuild_pieces(&edges, &[], 99.0, TrackKind::HighSpeed as i32 + 1, &[]), 0, "{}", r.a.issues());
    let l = one_stop(&mut r.a, r.st_a);
    drawing(&mut r.a, l);
    for stops in [&[r.st_a, r.st_b][..], &[r.st_a, r.st_b, r.st_c, r.st_d, r.st_a]] {
        assert_eq!(r.a.set_stops(l, stops), 0, "{}", r.a.issues());
        assert!(r.a.owes() && !r.a.line_broken(l));
        assert_eq!(type_of(&r.a, l), TrainType::HighSpeed);
    }

    let (mut a, [_, tram, east]) = tram_tests::tram_between_rail();
    let rail: Vec<u32> = live_edges(&a).into_iter().filter(|&e| a.w.net.edge_kind[e as usize] == TrackKind::Regular).collect();
    assert_eq!(a.set_edges_kind(&rail, TrackKind::HighSpeed as i32 + 1, &[]), 0, "{}", a.issues());
    let l = one_stop(&mut a, tram);
    drawing(&mut a, l);
    assert_eq!(a.set_stops(l, &[tram, east]), 0, "{}", a.issues());
    assert!(a.w.net.line_fast_share(l) > 0.5, "premise: mostly on high-speed track");
    assert_eq!(type_of(&a, l), TrainType::Tram);
}

/// A line drawn beside an express of the same pace is the faster one once its trains are high-speed.
fn t8640_the_type_sorts_the_passing_station() {
    let scene = |by_hand: bool| {
        let mut s = crate::track::wasm::test_util::scenes::straight(2, 8000.0,
            &[(500.0, "A"), (2250.0, "X"), (4000.0, "B"), (5750.0, "Y"), (7500.0, "C")]);
        let a = &mut s.a;
        all_high_speed(a);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let b = s.stations[2];
        assert_eq!(a.set_station_upgrade(&[b], crate::track::upgrades::PASSING, true), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let quick = [s.stations[0], b, s.stations[4]];
        let [express, _] = [&quick[..], &s.stations].map(|stops| {
            let l = one_stop(a, stops[0]);
            assert_eq!(a.set_stops(l, stops), 0, "{}", a.issues());
            passloop_tests::construct_if_planned(a, l);
            l
        });
        let slots = |a: &TrackApi, l: u32| [0, 1].map(|r| {
            let net = &a.w.net;
            net.place_slot(b, net.line_runs(l)[r].iter().find(|x| x.node == b).unwrap().place.unwrap())
        });
        assert!(slots(a, express).iter().all(|x| [1, 2].contains(x)), "premise: the express is inside, {:?}", slots(a, express));
        let l = one_stop(a, quick[0]);
        drawing(a, l);
        if by_hand { a.auto_type(None); }
        assert_eq!(a.set_stops(l, &quick), 0, "{}", a.issues());
        if by_hand { assert_eq!(a.set_line_type(l, TrainType::HighSpeed as u8), 0, "{}", a.issues()); }
        assert_eq!(type_of(a, l), TrainType::HighSpeed);
        [express, l].map(|l| slots(a, l))
    };
    let drawn = scene(false);
    assert!(drawn[0].iter().all(|x| [0, 3].contains(x)) && drawn[1].iter().all(|x| [1, 2].contains(x)), "{drawn:?}");
    assert_eq!(drawn, scene(true));
}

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
    let plan = twin.plan_crossover(e, [2000.0, 2150.0], [0, 1], 3, false, Fit::Normal).unwrap();
    assert_eq!(twin.run_answered(Op::Batch(plan.ops)), 0, "{}", twin.issues());
    twin.settle_owed();

    let (xo_a, _) = draw_crossover(&mut a, e, [2000.0, 2150.0], [0, 1]);
    assert!(a.w.net.crossover(xo_a).is_some());

    let edge_at_s = |src: &TrackApi, src_e: u32, s: f64, dst: &TrackApi| -> u32 {
        let (x, y, _) = geom::pos_at(src.w.net.edge_pieces(src_e), s);
        edge_under(dst, x, y)
    };
    let e_left = edge_at_s(&a, e, 1500.0, &twin);
    let e_mid = edge_at_s(&a, e, 2075.0, &twin);
    let e_right = edge_at_s(&a, e, 2500.0, &twin);
    let right_len = twin.w.net.edge_len[e_right as usize];

    let spot_a_l = a.w.net.spot_on_piece(e, (1000.0, 2200.0), [0, 1], true, true, None, None, None, Fit::Normal).expect("left spot on blueprint host");
    let spot_t_l = twin.w.net.spot_on_piece(e_left, (1000.0, twin.w.net.edge_len[e_left as usize]), [0, 1], true, true, None, None, None, Fit::Normal).expect("left spot on twin");
    assert_same_ends(&a, world_ends(&a, e, spot_a_l), world_ends(&twin, e_left, spot_t_l), "beside blueprint xo (left)");

    let spot_a_r = a.w.net.spot_on_piece(e, (2000.0, 3000.0), [0, 1], true, false, None, None, None, Fit::Normal).expect("right spot on blueprint host");
    let spot_t_r = twin.w.net.spot_on_piece(e_right, (0.0, right_len.min(850.0)), [0, 1], true, false, None, None, None, Fit::Normal).expect("right spot on twin");
    assert_same_ends(&a, world_ends(&a, e, spot_a_r), world_ends(&twin, e_right, spot_t_r), "beside blueprint xo (right)");

    assert!(a.w.net.spot_on_piece(e, (2000.0, 2150.0), [0, 1], true, false, None, None, None, Fit::Normal).is_none(), "no auto xo inside blueprint xo stretch");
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
    assert!(b.w.net.spot_on_piece(eb, (sb - 35.0, sb + 35.0), [0, 1], true, false, None, None, None, Fit::Normal).is_none(), "no auto xo across blueprint branch node");

    let sb_a_l = b.w.net.spot_on_piece(eb, (sb - 1000.0, sb + 35.0), [0, 1], true, true, None, None, None, Fit::Normal).expect("left spot beside blueprint branch");
    let sb_t_l = b_twin.w.net.spot_on_piece(b_left, (sb - 1000.0, b_twin.w.net.edge_len[b_left as usize]), [0, 1], true, true, None, None, None, Fit::Normal).expect("left spot beside real branch");
    assert_same_ends(&b, world_ends(&b, eb, sb_a_l), world_ends(&b_twin, b_left, sb_t_l), "beside blueprint branch (left)");

    let sb_a_r = b.w.net.spot_on_piece(eb, (sb - 35.0, sb + 1000.0), [0, 1], true, false, None, None, None, Fit::Normal).expect("right spot beside blueprint branch");
    let sb_t_r = b_twin.w.net.spot_on_piece(b_right, (0.0, 1000.0), [0, 1], true, false, None, None, None, Fit::Normal).expect("right spot beside real branch");
    assert_same_ends(&b, world_ends(&b, eb, sb_a_r), world_ends(&b_twin, b_right, sb_t_r), "beside blueprint branch (right)");

    // 3. stretch_plan matches the split twin's middle piece vertices (straight and curved).
    let assert_same_pis = |api: &TrackApi, got: &[Corner], want: &[Corner], label: &str| {
        assert_eq!(got.len(), want.len(), "{label} vertex count mismatch");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let dist_m = (g.x - w.x).hypot(g.y - w.y) / api.w.net.k_at(g.y);
            assert!(dist_m < 1e-3 && (g.radius - w.radius).abs() < 1e-2, "{label} vertex {i} mismatch: {g:?} vs {w:?}");
        }
    };
    let stretch_straight = a.w.net.stretch_plan(e, 2000.0, 2150.0).unwrap();
    let split = twin.w.net.edge_line(e_mid);
    assert_same_pis(&a, &stretch_straight.v, &split.v, "stretch_plan straight");
    assert_eq!((stretch_straight.from, &stretch_straight.ramps), (split.from, &split.ramps), "stretch_plan straight heights");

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
    let (cut, _, second_edge, s_lo) = c.w.net.split_plan_at(ec, lo_c).unwrap();
    let (_, first_hi, _, _) = c.w.net.split_plan_at(ec, hi_c).unwrap();
    assert_eq!(half_lo.corners(), first_hi.pis, "stretch_plan(0, hi) matches split_plan_at first half");
    assert_eq!(half_hi.corners(), second_edge.pis, "stretch_plan(lo, len) matches split_plan_at second half");
    assert_eq!((half_lo.from, &half_lo.ramps), (c.w.net.edge_line(ec).from, &first_hi.ramps), "first half heights");
    assert_eq!((half_hi.from, &half_hi.ramps), (cut.level, &second_edge.ramps), "second half heights");

    let (_, e1, first) = c.w.net.split_op(ec, lo_c);
    let (n2, e2, ends) = (c.w.net.alloc_node(), c.w.net.alloc_edge(), c.w.net.cut_ends(ec));
    assert_eq!(c.run(Op::Batch(vec![
        first,
        Op::Split { edge: e1, s: hi_c - s_lo, node: n2, new_edge: e2, ends },
    ])), 0, "{}", c.issues());
    let split = c.w.net.edge_line(e1);
    assert_same_pis(&c, &stretch_curved.v, &split.v, "stretch_plan curved");
    assert_eq!((stretch_curved.from, &stretch_curved.ramps), (split.from, &split.ramps), "stretch_plan curved heights");
}

/// Lay the same crossover on `a` (drawn with the crossover tool as blueprint nodes on unsplit host `e_a`)
/// and `twin` (really split).
fn add_bp_and_twin_xo(a: &mut TrackApi, twin: &mut TrackApi, e_a: u32, span: [f64; 2], slots: [usize; 2]) -> (u32, u32) {
    use crate::track::geom;
    let pts = span.map(|s| {
        let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(e_a), s);
        (x, y)
    });
    let e_t = edge_under(twin, (pts[0].0 + pts[1].0) * 0.5, (pts[0].1 + pts[1].1) * 0.5);
    let clicks_t = pts.map(|(x, y)| twin.w.net.project(e_t, x, y).0);
    let plan = twin.plan_crossover(e_t, clicks_t, slots, 3, false, Fit::Normal).unwrap();
    let xo_t = plan.single;
    assert_eq!(twin.run_answered(Op::Batch(plan.ops)), 0, "{}", twin.issues());
    twin.settle_owed();
    let (xo_a, _) = draw_crossover(a, e_a, span, slots);
    (xo_a, xo_t)
}

/// Built double track from `(0, 0)` to `(len, 0)` (two pieces joined at `len * 0.5` so West's automatic scissors
/// don't split the East host piece) with Terminal stations at both ends, constructed and settled.
pub(super) fn built_terminal_corridor(len: f64) -> (TrackApi, u32, [u32; 2]) {
    let mut a = api();
    a.set_cash(6000.0);
    let mid = len * 0.5;
    let r0: Vec<f64> = free(0.0, 0.0).iter().chain(free(mid, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&r0, &[], 2, false), 0, "{}", a.issues());
    let nm = crate::track::wasm::test_util::node_near(&a, mid, 0.0);
    let r1: Vec<f64> = at_node(&a, nm).iter().chain(free(len, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&r1, &[], 2, false), 0, "{}", a.issues());
    let n0 = crate::track::wasm::test_util::node_near(&a, 0.0, 0.0);
    let n1 = crate::track::wasm::test_util::node_near(&a, len, 0.0);
    let s0 = tool_station(&mut a, n0, 200, "West");
    let s1 = tool_station(&mut a, n1, 200, "East");
    crate::track::tests::terminals_at_dead_ends(&mut a.w);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    let e = edge_under(&a, mid + len * 0.25, 0.0);
    (a, e, [s0, s1])
}

fn assert_ways_and_alt_match(a: &TrackApi, twin: &TrackApi, l: u32) {
    let sa = runrows_tests::sent(a, l);
    let st = runrows_tests::sent(twin, l);
    assert_eq!(sa.flags, st.flags, "line_run_rows flags mismatch");
    for i in 0..2 {
        assert!((sa.throat[i] - st.throat[i]).abs() <= 0.5, "throat[{i}] mismatch: {} vs {}", sa.throat[i], st.throat[i]);
    }
    assert_eq!(sa.ways.len(), st.ways.len(), "ways count mismatch");
    for (wa, wt) in sa.ways.iter().zip(&st.ways) {
        assert_eq!((wa.run, wa.end), (wt.run, wt.end));
        assert!((wa.s0 - wt.s0).abs() <= 0.5 && (wa.s1 - wt.s1).abs() <= 0.5, "way s mismatch: ({}, {}) vs ({}, {})", wa.s0, wa.s1, wt.s0, wt.s1);
        for (pa, pt) in [(wa.pts.first().unwrap(), wt.pts.first().unwrap()), (wa.pts.last().unwrap(), wt.pts.last().unwrap())] {
            let d = (pa[0] - pt[0]).hypot(pa[1] - pt[1]) / a.w.net.k_at(pa[1]);
            assert!(d <= 0.5, "way endpoint mismatch: {d} m");
        }
    }
    let aa = a.terminal_alt_ends(l);
    let at = twin.terminal_alt_ends(l);
    assert_eq!(aa.len(), at.len(), "terminal_alt_ends count mismatch");
    let alt_m = |api: &TrackApi, rows: &[[f64; super::super::runrows::ROW]]| -> f64 {
        rows.iter().map(|r| (r[3] - r[2]) * api.w.net.edge_len[r[0] as usize]).sum()
    };
    for (xa, xt) in aa.iter().zip(&at) {
        assert_eq!((xa.run, xa.station), (xt.run, xt.station));
        let (ma, mt) = (alt_m(a, &xa.rows), alt_m(twin, &xt.rows));
        assert!((ma - mt).abs() <= 0.5, "terminal_alt_ends metres mismatch: {ma} vs {mt}");
    }
}

#[test]
fn t7227_terminal_end_turns_over_blueprint_scissors() {
    let (mut a, e, stops) = built_terminal_corridor(4000.0);
    let (mut twin, _, stops_t) = built_terminal_corridor(4000.0);
    assert_eq!(stops, stops_t);

    // Two blueprint crossover legs at East (4 blueprint nodes on the unsplit host, piece runs 2000..4000).
    add_bp_and_twin_xo(&mut a, &mut twin, e, [1400.0, 1550.0], [0, 1]);
    add_bp_and_twin_xo(&mut a, &mut twin, e, [1600.0, 1750.0], [1, 0]);

    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(twin.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", twin.issues());
    crate::track::wasm::test_util::light_all_ends(&mut twin);
    a.settle_owed();
    twin.settle_owed();

    let xo_count = |api: &TrackApi| (0..api.w.net.edge_count() as u32).filter(|&i| api.w.net.crossover(i).is_some()).count();
    assert_eq!(xo_count(&a), xo_count(&twin), "same crossover count on both (no extra crossover laid at East)");
    let host_e = edge_under(&a, 3500.0, 0.0);
    assert_eq!(a.w.net.edge_recs[host_e as usize].blueprint_nodes().len(), 4, "East host unsplit with 4 blueprint nodes");
    for r in 0..2 {
        assert_eq!(a.w.svc.lines[l as usize].ends[r].places(), 2, "end {r} turns on two platforms");
        assert_eq!(twin.w.svc.lines[l as usize].ends[r].places(), 2);
    }
    assert_eq!(a.line_summary(l), twin.line_summary(l));
    assert_ways_and_alt_match(&a, &twin, l);

    for api in [&mut a, &mut twin] {
        assert_eq!(api.construct_all(), 0, "{}", api.issues());
        api.settle_owed();
    }
    assert_eq!(a.cash, twin.cash);
    assert_eq!(a.line_summary(l), twin.line_summary(l));
}

#[test]
fn t7326_line_planned_first_then_blueprint_scissors() {
    let (mut a, _, stops) = built_terminal_corridor(4000.0);
    let (mut twin, _, _) = built_terminal_corridor(4000.0);
    // Lay West scissors first so the line can turn at West, then turn auto turnbacks off so East waits for drawn scissors.
    // They are blueprint too: on constructed ones the line would run, and wait for Construct to take East's (T-7337).
    let e_w = edge_under(&a, 500.0, 0.0);
    let plan_w = a.plan_crossover(e_w, [250.0, 400.0], [0, 1], 3, false, Fit::Normal).unwrap();
    assert_eq!(a.run_answered(Op::Batch(plan_w.ops)), 0, "{}", a.issues());
    let e_wt = edge_under(&twin, 500.0, 0.0);
    let plan_wt = twin.plan_crossover(e_wt, [250.0, 400.0], [0, 1], 3, false, Fit::Normal).unwrap();
    assert_eq!(twin.run_answered(Op::Batch(plan_wt.ops)), 0, "{}", twin.issues());
    let e_a = edge_under(&a, 3500.0, 0.0);
    a.settle_owed();
    twin.settle_owed();

    let len_e = a.w.net.edge_len[e_a as usize];
    // Plan the line with no crossover at all at East, then draw both legs with the real tool.
    test_util::auto_off(&mut a);
    test_util::auto_off(&mut twin);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends_bare(&mut a);
    assert_eq!(twin.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", twin.issues());
    crate::track::wasm::test_util::light_all_ends_bare(&mut twin);
    a.settle_owed();
    twin.settle_owed();
    assert_eq!(a.w.svc.lines[l as usize].ends[0].places(), 1);
    assert_eq!(a.w.svc.lines[l as usize].ends[0].why, Some(crate::track::net::EndWhy::MissingCrossover));
    assert!(!a.w.svc.lines[l as usize].running && !twin.w.svc.lines[l as usize].running, "the line is planned");

    add_bp_and_twin_xo(&mut a, &mut twin, e_a, [len_e - 400.0, len_e - 250.0], [1, 0]);
    add_bp_and_twin_xo(&mut a, &mut twin, e_a, [len_e - 600.0, len_e - 450.0], [0, 1]);
    a.settle_owed();
    twin.settle_owed();

    assert_eq!(a.w.svc.lines[l as usize].ends[0].places(), 2, "East turns on two platforms as soon as blueprint scissors are added");
    assert_eq!(twin.w.svc.lines[l as usize].ends[0].places(), 2);
    assert_eq!(a.line_summary(l), twin.line_summary(l));
    assert_ways_and_alt_match(&a, &twin, l);
}

fn running_terminal_corridor() -> (TrackApi, u32) {
    let mut a = api();
    a.set_cash(6000.0);
    a.set_route_kind(3);
    let r0: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&r0, &[], 2, false), 0, "{}", a.issues());
    let nm = crate::track::wasm::test_util::node_near(&a, 3000.0, 0.0);
    let r1: Vec<f64> = at_node(&a, nm).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&r1, &[], 2, false), 0, "{}", a.issues());
    let n0 = crate::track::wasm::test_util::node_near(&a, 0.0, 0.0);
    let n1 = crate::track::wasm::test_util::node_near(&a, 6000.0, 0.0);
    let s0 = tool_station(&mut a, n0, 40, "West");
    let s1 = tool_station(&mut a, n1, 40, "East");
    crate::track::tests::terminals_at_dead_ends(&mut a.w);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    let e = edge_under(&a, 4500.0, 0.0);
    // Built scissors inside THROAT_MAX_M (450 m of East at 6000): 5560..5610 and 5680..5730.
    let p1 = a.plan_crossover(e, [2560.0, 2610.0], [0, 1], 3, true, Fit::Normal).unwrap();
    assert_eq!(a.run_answered(Op::Batch(p1.ops)), 0, "{}", a.issues());
    let e2 = edge_under(&a, 5705.0, 0.0);
    let s2 = a.w.net.project(e2, 5680.0, 0.0).0;
    let p2 = a.plan_crossover(e2, [s2, s2 + 50.0], [1, 0], 3, true, Fit::Normal).unwrap();
    assert_eq!(a.run_answered(Op::Batch(p2.ops)), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[s0, s1], 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    (a, l)
}

#[test]
fn t7227_running_terminal_keeps_its_built_scissors() {
    let (mut a, l) = running_terminal_corridor();
    let (mut twin, _) = running_terminal_corridor();
    assert_eq!(a.w.svc.lines[l as usize].ends[0].places(), 2);

    let snap = |api: &TrackApi| {
        let ls = &api.w.svc.lines[l as usize];
        let runs: Vec<_> = ls.runs.iter().map(|r| (r.node_s.clone(), r.stop_s.clone(), r.turn.clone())).collect();
        let alts: Vec<_> = api.terminal_alt_ends(l).into_iter().map(|t| (t.run, t.station, t.rows)).collect();
        (ls.ends.clone(), runs, api.line_run_rows(l), alts)
    };
    let before = snap(&a);

    // Add an unbuilt blueprint crossover pair nearer East than the built scissors (5790..5840 and 5870..5920).
    let e_near = edge_under(&a, 5850.0, 0.0);
    let s_a = a.w.net.project(e_near, 5790.0, 0.0).0;
    add_bp_and_twin_xo(&mut a, &mut twin, e_near, [s_a, s_a + 50.0], [0, 1]);
    add_bp_and_twin_xo(&mut a, &mut twin, e_near, [s_a + 80.0, s_a + 130.0], [1, 0]);
    a.settle_owed();
    assert_eq!(snap(&a), before, "running Terminal must keep its built scissors when unbuilt pair is added nearer");

    for api in [&mut a, &mut twin] {
        assert_eq!(api.construct_all(), 0, "{}", api.issues());
        api.settle_owed();
    }
    assert_eq!(a.line_summary(l), twin.line_summary(l));
    assert_ways_and_alt_match(&a, &twin, l);
}

#[test]
fn t7326_branch_between_built_legs_adds_no_row() {
    let (mut a, l) = running_terminal_corridor();
    assert_eq!(a.w.svc.lines[l as usize].ends[0].places(), 2);
    let snap = |api: &TrackApi| {
        let ls = &api.w.svc.lines[l as usize];
        let runs: Vec<_> = ls.runs.iter().map(|r| (r.node_s.clone(), r.stop_s.clone(), r.turn.clone())).collect();
        let alts: Vec<_> = api.terminal_alt_ends(l).into_iter().map(|t| (t.run, t.station, t.rows)).collect();
        (ls.ends.clone(), runs, api.line_run_rows(l), alts)
    };
    let before = snap(&a);

    // Blueprint branch between the two built crossovers (5610..5680, at 5645):
    // rebuilds the running line's service and must not emit an extra alt row on track the line already runs.
    let e_between = edge_under(&a, 5645.0, 0.0);
    let s_between = a.w.net.project(e_between, 5645.0, 0.0).0;
    let (_, branch_ops) = a.blueprint_node_ops(e_between, s_between, (5900.0, 1500.0));
    assert_eq!(a.run_answered(Op::Batch(branch_ops)), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(snap(&a), before, "running Terminal keeps its built scissors and alt rows after branch between legs");
}

#[test]
fn t7326_blueprint_branch_between_platform_and_scissors() {
    let (mut a, e, stops) = built_terminal_corridor(4000.0);
    let (mut twin, _, _) = built_terminal_corridor(4000.0);

    add_bp_and_twin_xo(&mut a, &mut twin, e, [1300.0, 1450.0], [0, 1]);
    add_bp_and_twin_xo(&mut a, &mut twin, e, [1500.0, 1650.0], [1, 0]);

    // Blueprint branch between East's platform (3797..3997) and the scissors (3650), at chainage 1720 (3720 m).
    // Twin gets no branch: a blueprint branch in a throat takes nothing from a line.
    let (_, br_ops) = a.blueprint_node_ops(e, 1720.0, (5220.0, 1500.0));
    assert_eq!(a.run_answered(Op::Batch(br_ops)), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_recs[e as usize].blueprint_nodes().len(), 5);

    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(twin.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", twin.issues());
    crate::track::wasm::test_util::light_all_ends(&mut twin);
    a.settle_owed();
    twin.settle_owed();

    for r in 0..2 {
        assert_eq!(a.w.svc.lines[l as usize].ends[r].places(), 2, "end {r} turns on two platforms past blueprint branch");
        assert_eq!(twin.w.svc.lines[l as usize].ends[r].places(), 2);
    }
    assert_eq!(a.line_summary(l), twin.line_summary(l));
    assert_ways_and_alt_match(&a, &twin, l);
}

#[test]
fn t7326_anchor_terminal_turns_over_blueprint_scissors() {
    let setup = || {
        let mut a = api();
        a.set_cash(6000.0);
        let r0: Vec<f64> = free(0.0, 0.0).iter().chain(free(2000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&r0, &[], 2, false), 0, "{}", a.issues());
        let nm = crate::track::wasm::test_util::node_near(&a, 2000.0, 0.0);
        let r1: Vec<f64> = at_node(&a, nm).iter().chain(free(6000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&r1, &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        let n0 = crate::track::wasm::test_util::node_near(&a, 0.0, 0.0);
        let s0 = tool_station(&mut a, n0, 200, "West");
        assert_eq!(a.add_station(0, e, 4000.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
        let s1 = crate::track::wasm::test_util::node_near(&a, 4000.0, 0.0);
        assert_eq!(a.set_station_upgrade(&[s0, s1], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.settle_owed();
        (a, e, [s0, s1])
    };
    let (mut a, e, stops) = setup();
    let (mut twin, _, stops_t) = setup();
    assert_eq!(stops, stops_t);

    add_bp_and_twin_xo(&mut a, &mut twin, e, [1400.0, 1550.0], [0, 1]);
    add_bp_and_twin_xo(&mut a, &mut twin, e, [1600.0, 1750.0], [1, 0]);

    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(twin.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", twin.issues());
    crate::track::wasm::test_util::light_all_ends(&mut twin);
    a.settle_owed();
    twin.settle_owed();

    for r in 0..2 {
        assert_eq!(a.w.svc.lines[l as usize].ends[r].places(), 2, "anchor Terminal end {r} turns on two platforms");
        assert_eq!(twin.w.svc.lines[l as usize].ends[r].places(), 2);
    }
    assert_eq!(a.line_summary(l), twin.line_summary(l));
    assert_ways_and_alt_match(&a, &twin, l);
}

#[test]
fn t7326_loop_keeps_off_its_first_lap() {
    use crate::track::net::{entry, path_dir, path_key};
    use crate::track::shunt::FarTurn;

    let setup = || {
        let mut a = api();
        a.set_cash(6000.0);
        let r0: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&r0, &[], 2, false), 0, "{}", a.issues());
        let na = crate::track::wasm::test_util::node_near(&a, 0.0, 0.0);
        let nb = crate::track::wasm::test_util::node_near(&a, 3000.0, 0.0);
        let r1: Vec<f64> = at_node(&a, nb).iter().chain(free(1500.0, 2600.0).iter()).copied().collect();
        assert_eq!(a.add_route(&r1, &[], 2, false), 0, "{}", a.issues());
        let nc = crate::track::wasm::test_util::node_near(&a, 1500.0, 2600.0);
        let r2: Vec<f64> = at_node(&a, nc).iter().chain(at_node(&a, na).iter()).copied().collect();
        assert_eq!(a.add_route(&r2, &[], 2, false), 0, "{}", a.issues());
        let sa = tool_station(&mut a, na, 200, "A");
        let sb = tool_station(&mut a, nb, 200, "B");
        let sc = tool_station(&mut a, nc, 200, "C");
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.settle_owed();
        let e_ab = edge_under(&a, 1500.0, 0.0);
        (a, e_ab, [sa, sb, sc, sa])
    };
    let (mut a, e_ab, stops) = setup();
    let (mut twin, _, stops_t) = setup();
    assert_eq!(stops, stops_t);

    // Blueprint crossover in the middle of A-B; loop line uses both laps around A-B-C-A.
    add_bp_and_twin_xo(&mut a, &mut twin, e_ab, [1400.0, 1550.0], [0, 1]);

    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Loop".into()), 0, "{}", a.issues());
    assert_eq!(twin.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Loop".into()), 0, "{}", twin.issues());
    a.settle_owed();
    twin.settle_owed();

    // mirror_of bars the same metres and directions (world endpoints) as on the split twin.
    let lap0_a = a.w.net.line_path(l).to_vec();
    let lap0_t = twin.w.net.line_path(l).to_vec();
    let mirror_a = a.w.net.mirror_of(&lap0_a);
    let mirror_t = twin.w.net.mirror_of(&lap0_t);
    let ban_coords = |api: &TrackApi, bans: &[crate::track::shunt::LapBan]| -> Vec<((i64, i64), (i64, i64))> {
        let pos = |n: u32| ((api.w.net.node_x[n as usize] * 100.0).round() as i64, (api.w.net.node_y[n as usize] * 100.0).round() as i64);
        let mut v: Vec<_> = bans.iter().map(|b| (pos(b.nodes.0), pos(b.nodes.1))).collect();
        v.sort_unstable();
        v
    };
    assert_eq!(ban_coords(&a, &mirror_a), ban_coords(&twin, &mirror_t), "mirror_of must bar the same stretches as twin");

    // A whole-piece entry over a barred stretch on e_ab is refused by FarTurn::barred.
    let ab_dir = lap0_a.iter().find(|&&p| path_edge(p) == e_ab).map(|&p| path_dir(p)).unwrap();
    let ab_key = a.w.net.edge_recs[e_ab as usize].recs()[0].key;
    let whole_fwd = entry(e_ab, ab_key, ab_dir);
    let whole_rev = entry(e_ab, ab_key, 1 - ab_dir);
    let far = FarTurn { shunt_m: 100.0, tram: false, mirror: &mirror_a };
    assert!(far.barred(&a.w.net, whole_fwd), "whole-piece entry over barred stretch must be refused");
    assert!(!far.barred(&a.w.net, whole_rev), "opposite direction must be allowed");

    // Both laps' routes equal the twin's.
    let routes = |api: &TrackApi| {
        let net = &api.w.net;
        let p0 = net.line_path(l).to_vec();
        let p1 = net.back_path(l).unwrap_or_default();
        [p0, p1].map(|v| {
            net.stretches(&v).into_iter().map(|st| {
                let (x, y) = net.path_nodes(st.entry);
                let pos = |n: u32| ((net.node_x[n as usize] * 100.0).round() as i64, (net.node_y[n as usize] * 100.0).round() as i64);
                (pos(x), pos(y), path_key(st.entry), path_dir(st.entry))
            }).collect::<Vec<_>>()
        })
    };
    assert_eq!(routes(&a), routes(&twin), "both loop laps must match split twin");
    assert_eq!(a.line_summary(l), twin.line_summary(l));
}

/// The crossover the line itself takes at the end of run 0 is one of two legs between the same two nodes, and the ways
/// of the second platform there go over `over` crossovers.
fn assert_end_turns_over_an_x(a: &TrackApi, l: u32, over: usize, label: &str) {
    use crate::track::net::path_edge;
    let [alt] = &a.w.svc.lines[l as usize].ends[0].alts[..] else { panic!("{label}: one more platform") };
    let crossovers = |path: &[&[PathEntry]]| -> Vec<u32> { path.concat().iter().map(|&p| path_edge(p)).filter(|&e| a.w.net.crossover(e).is_some()).collect() };
    let ways = crossovers(&[&alt.way_in.entries, &alt.way_out.entries]);
    assert_eq!(ways.len(), over, "{label}: crossovers on the second platform's ways {ways:?}");
    let [arrive, depart] = a.w.net.stored_paths(l);
    let mut own = crossovers(&[&arrive[alt.way_in.join_idx as usize + 1..], &depart[..alt.way_out.join_idx as usize]]);
    own.dedup();
    let [leg] = own[..] else { panic!("{label}: the line turns over one crossover: {own:?}") };
    assert_eq!(crossovers_sharing(a, leg).len(), 2, "{label}: both X legs must share the same two nodes");
}

#[test]
fn t7326_running_terminal_x_keeps_second_platform_past_blueprint_station() {
    use crate::track::wasm::test_util::{draw_xo, node_near, scenes};
    let mut a = api();
    a.set_cash(6000.0);
    let r0: Vec<f64> = free(0.0, 0.0).iter().chain(free(2000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&r0, &[], 2, false), 0, "{}", a.issues());
    for (x, name) in [(80.0, "Term"), (1600.0, "Far")] {
        let e = edge_under(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 80, name.into(), scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    // Draw one leg at 460..560, construct it, upgrade Term to Terminal, then let set_line_with_trains lay its
    // overlapping X mate on the exact same two nodes and construct the X before placing the blueprint station.
    draw_xo(&mut a, 460.0, -2.0, 560.0, 2.0);
    draw_xo(&mut a, 1400.0, 2.0, 1500.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let term = node_near(&a, 80.0, 0.0);
    let far = node_near(&a, 1600.0, 0.0);
    let mut sd = a.w.net.station_data(term).unwrap();
    sd.upgrades |= crate::track::upgrades::TERMINAL;
    assert_eq!(a.run(Op::Station { node: term, data: Some(sd) }), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[far, term], 4, 2, 1, 4, 0xff0000, "T".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    assert_end_turns_over_an_x(&a, l, 1, "Terminal X");
    let ep0 = a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize);
    assert_eq!(ep0[0], 2, "baseline Terminal X end_places == 2");
    let alt_m = |api: &TrackApi| -> f64 {
        api.terminal_alt_ends(l).iter().flat_map(|t| &t.rows).map(|r| (r[3] - r[2]) * api.w.net.edge_len[r[0] as usize]).sum()
    };
    let alt0 = alt_m(&a);

    // Place a blueprint station between Term (80) and the built X (460..520).
    let e = edge_under(&a, 250.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 250.0, 0.0, 80, "Mid".into(), scenes::TEMPLATE_SIDE, 2, 250.0, 0.0), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize), ep0, "running Terminal X must keep second platform past blueprint station");
    assert_eq!(a.w.svc.lines[l as usize].ends[0].why, None, "no crossover is missing");
    assert!((alt_m(&a) - alt0).abs() <= 0.5, "alt rows must not shorten at blueprint station cut: {} vs {alt0}", alt_m(&a));
}

#[test]
fn t7326_mirror_shares_only_the_crossover() {
    use crate::track::net::{entry, with_span};
    use crate::track::shunt::FarTurn;

    let setup = || {
        let mut a = api();
        a.set_cash(6000.0);
        let r0: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&r0, &[], 2, false), 0, "{}", a.issues());
        let e_ab = a.route_pieces[0];
        let na = crate::track::wasm::test_util::node_near(&a, 0.0, 0.0);
        let nb = crate::track::wasm::test_util::node_near(&a, 3000.0, 0.0);
        let r1: Vec<f64> = at_node(&a, nb).iter().chain(free(1500.0, 2600.0).iter()).copied().collect();
        assert_eq!(a.add_route(&r1, &[], 2, false), 0, "{}", a.issues());
        let e_bc = a.route_pieces[0];
        let nc = crate::track::wasm::test_util::node_near(&a, 1500.0, 2600.0);
        let r2: Vec<f64> = at_node(&a, nc).iter().chain(at_node(&a, na).iter()).copied().collect();
        assert_eq!(a.add_route(&r2, &[], 2, false), 0, "{}", a.issues());
        let e_ca = a.route_pieces[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.settle_owed();
        assert!(e_ab != e_bc && e_bc != e_ca && e_ab != e_ca, "triangle must stay 3 pieces");
        (a, e_ab, e_bc, e_ca)
    };
    let (mut a, e_ab, e_bc, e_ca) = setup();
    let (mut twin, _, e_bc_t, e_ca_t) = setup();
    let (xo_a, xo_t) = add_bp_and_twin_xo(&mut a, &mut twin, e_ab, [1400.0, 1550.0], [0, 1]);

    let k = |n: &Network, e: u32, s: usize| n.edge_recs[e as usize].recs()[s].key;
    let single = |n: &Network, xo: u32, from: u32| entry(xo, k(n, xo, 0), u32::from(n.edge_a[xo as usize] != from));
    let n1 = a.w.net.edge_recs[e_ab as usize].blueprint_nodes()[0].node;
    let host = |s: usize, span| with_span(entry(e_ab, k(&a.w.net, e_ab, s), 0), span);
    let bc = entry(e_bc, k(&a.w.net, e_bc, 0), 0);
    let ca = entry(e_ca, k(&a.w.net, e_ca, 0), 0);
    let lap_a = [host(0, [0, 1]), single(&a.w.net, xo_a, n1), host(1, [2, 0]), bc, ca];

    let p1 = edge_under(&twin, 700.0, 0.0);
    let p2 = edge_under(&twin, 2200.0, 0.0);
    let n1_t = twin.w.net.edge_b[p1 as usize];
    let bc_t = entry(e_bc_t, k(&twin.w.net, e_bc_t, 0), 0);
    let ca_t = entry(e_ca_t, k(&twin.w.net, e_ca_t, 0), 0);
    let lap_t = [entry(p1, k(&twin.w.net, p1, 0), 0), single(&twin.w.net, xo_t, n1_t), entry(p2, k(&twin.w.net, p2, 1), 0), bc_t, ca_t];

    let mirror_a = a.w.net.mirror_of(&lap_a);
    let mirror_t = twin.w.net.mirror_of(&lap_t);
    assert_eq!(mirror_a.len(), 4, "host stretches before and after crossover plus bc and ca are barred");
    let ban_coords = |api: &TrackApi, bans: &[crate::track::shunt::LapBan]| -> Vec<((i64, i64), (i64, i64))> {
        let pos = |n: u32| ((api.w.net.node_x[n as usize] * 100.0).round() as i64, (api.w.net.node_y[n as usize] * 100.0).round() as i64);
        let mut v: Vec<_> = bans.iter().map(|b| (pos(b.nodes.0), pos(b.nodes.1))).collect();
        v.sort_unstable();
        v
    };
    assert_eq!(ban_coords(&a, &mirror_a), ban_coords(&twin, &mirror_t));

    let far = FarTurn { shunt_m: 100.0, tram: false, mirror: &mirror_a };
    assert!(far.barred(&a.w.net, host(0, [0, 0])), "whole-piece entry over barred stretches is refused");
    assert!(!far.barred(&a.w.net, host(0, [1, 2])), "crossover host stretch itself is shared");
    assert!(!far.barred(&a.w.net, entry(e_ab, k(&a.w.net, e_ab, 0), 1)), "opposite direction is allowed");
}

#[test]
fn t6565_drawn_crossover_on_running_line_owes_nothing() {
    use crate::track::capacity::crossover_diamonds;
    use crate::track::geom;
    use crate::track::net::{path_dir, path_edge, path_key};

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

    let assert_merged_routes = |a: &TrackApi, la: u32, b: &TrackApi, lb: u32| {
        let merge = |api: &TrackApi, line: u32| {
            let net = &api.w.net;
            let path = net.line_path(line);
            [path.to_vec(), net.return_path(net.line_stops(line), path, net.back_path(line).as_deref())].map(|v| {
                let mut out: Vec<((f64, f64), (f64, f64), u8, u8, u32, f64)> = Vec::new();
                for p in v {
                    let (x, y) = net.path_nodes(p);
                    let pos = |n: u32| (net.node_x[n as usize], net.node_y[n as usize]);
                    let (px, py) = (pos(x), pos(y));
                    let (tc, key, dir, t) = (net.edge_tracks[path_edge(p) as usize], path_key(p), path_dir(p), net.entry_time(p));
                    if let Some(last) = out.last_mut().filter(|m| m.2 == tc && m.3 == key && m.4 == dir) {
                        last.1 = py;
                        last.5 += t;
                    } else {
                        out.push((px, py, tc, key, dir, t));
                    }
                }
                out
            })
        };
        for (ra, rb) in merge(a, la).into_iter().zip(merge(b, lb)) {
            assert_eq!(ra.len(), rb.len(), "merged route length mismatch:\n{ra:?}\nvs\n{rb:?}");
            for (ea, eb) in ra.iter().zip(&rb) {
                assert_eq!((ea.0, ea.1, ea.3, ea.4), (eb.0, eb.1, eb.3, eb.4), "merged entry mismatch");
                assert!((ea.5 - eb.5).abs() < 1e-6, "merged time mismatch: {} vs {}", ea.5, eb.5);
            }
        }
    };

    // 1. Drawing a crossover on a running double owes no train work, preview price matches click price (R36),
    //    deleting it restores the host record, and Construct matches the split twin.
    let (mut a, _) = line_and_blueprint();
    let (mut twin, _) = line_and_blueprint();
    let e = edge_under(&a, 2000.0, 0.0);
    let host_before = a.w.net.edge_data(e).unwrap();

    let clicks = [2000.0, 2150.0];
    let p = clicks.map(|s| geom::pos_at(a.w.net.edge_pieces(e), s));
    let route_ends = [2.0, e as f64, p[0].0, p[0].1, 0.0, 2.0, e as f64, p[1].0, p[1].1, 0.0];
    a.set_route_pick(&[e as f64, 0.0, clicks[0], e as f64, 1.0, clicks[1]]);
    let preview = a.preview_route(&route_ends, &[], 1, false);
    assert_eq!(preview[0], 1.0, "preview must succeed: {}", a.issues());
    let hover_cost = preview[1];

    let bp_cost_before = a.blueprint_cost();
    let _ = draw_crossover(&mut a, e, clicks, [0, 1]);
    assert!(!a.owes_trains(), "drawn blueprint crossover must not owe train work");
    assert_eq!(a.w.net.edge_recs[e as usize].blueprint_nodes().len(), 2, "host carries two blueprint nodes");
    let click_cost = a.blueprint_cost() - bp_cost_before;
    assert!((hover_cost - click_cost).abs() < 1e-6, "hover cost {hover_cost} != click cost {click_cost} (R36)");

    // Split twin via plan_crossover (real splits).
    let plan = twin.plan_crossover(e, clicks, [0, 1], 3, false, Fit::Normal).unwrap();
    assert_eq!(twin.run_answered(Op::Batch(plan.ops)), 0, "{}", twin.issues());
    twin.settle_owed();

    // Planned line through the host (as t6710_branch_line) matches the split twin's routes and times.
    let s_br = a.w.net.project(e, 2600.0, 0.0).0;
    let (_, br_ops) = a.blueprint_node_ops(e, s_br, (3500.0, 1500.0));
    assert_eq!(a.run_answered(Op::Batch(br_ops)), 0, "{}", a.issues());
    assert!(!a.owes_trains(), "blueprint branch beside blueprint crossover must not owe train work");
    let e_twin_east = edge_under(&twin, 2600.0, 0.0);
    let br_path = [2.0, e_twin_east as f64, 2600.0, 5.0, 0.0, 0.0, 0.0, 3500.0, 1500.0, 0.0];
    assert_eq!(twin.add_route(&br_path, &[], 2, false), 0, "{}", twin.issues());
    let s_br_twin = twin.w.net.project(e_twin_east, 2600.0, 0.0).0;
    twin.split_twin(e_twin_east, s_br_twin);
    twin.settle_owed();

    let l_a = t6710_branch_line(&mut a);
    let l_t = t6710_branch_line(&mut twin);
    assert_eq!(l_a, l_t);
    assert_merged_routes(&a, l_a, &twin, l_t);
    // (within rounding: equal to the bit on Windows, a last digit apart on Linux)
    let same_summary = |a: Vec<f64>, b: Vec<f64>| {
        assert!(a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x == y || (x - y).abs() <= 1e-12 * x.abs().max(y.abs())), "{a:?} {b:?}");
    };
    same_summary(a.line_summary(l_a), twin.line_summary(l_t));

    // Construct equals the split twin (routes, runs and cash).
    for api in [&mut a, &mut twin] {
        assert_eq!(api.construct_all(), 0, "{}", api.issues());
        api.settle_owed();
    }
    assert_eq!(a.cash(), twin.cash());
    for line in [0, l_a] {
        assert_eq!(routes(&a, line), routes(&twin, line));
        same_summary(a.line_summary(line), twin.line_summary(line));
        for (run, other) in a.w.svc.lines[line as usize].runs.iter().zip(&twin.w.svc.lines[line as usize].runs) {
            assert_eq!((&run.node_s, &run.stop_s, &run.turn), (&other.node_s, &other.stop_s, &other.turn));
        }
    }

    // 2. Deleting a blueprint crossover gives back the host record, and clicking its blueprint nodes
    //    reuses them (scissors second leg, also owing no trains).
    let (mut b, _) = line_and_blueprint();
    let eb = edge_under(&b, 2000.0, 0.0);
    let (xo_b, [bn0, bn1]) = draw_crossover(&mut b, eb, clicks, [0, 1]);
    assert!(!b.owes_trains());
    // Draw scissors second leg reusing both existing blueprint nodes via End::Node.
    let sc_ends = ends(at_node(&b, bn0), at_node(&b, bn1));
    b.set_route_pick(&[eb as f64, 1.0, clicks[0], eb as f64, 0.0, clicks[1]]);
    assert_eq!(b.add_route(&sc_ends, &[], 1, false), 0, "{}", b.issues());
    let xo_sc = b.route_pieces[0];
    assert!(!b.owes_trains(), "scissors leg reusing blueprint nodes must not owe train work");
    assert_eq!(b.w.net.edge_recs[eb as usize].blueprint_nodes().len(), 2, "blueprint nodes reused, not duplicated");
    assert!(crossover_diamonds(&b.w.net).iter().any(|d| [d.e1, d.e2].contains(&xo_b) && [d.e1, d.e2].contains(&xo_sc)), "blueprint scissors diamond found");
    assert_eq!(b.delete_edge(xo_sc), 0, "{}", b.issues());
    assert_eq!(b.delete_edge(xo_b), 0, "{}", b.issues());
    assert!(!b.owes_trains(), "deleting blueprint crossover must not owe train work");
    assert_eq!(b.w.net.edge_data(eb).unwrap(), host_before, "deleting blueprint crossover restores the host record");

    // 3. A planned line actually turning over the blueprint crossover matches its split twin's routes and times.
    let setup_turn = || {
        let mut api = api();
        api.set_cash(6000.0);
        let track_ends = ends(free(0.0, 0.0), free(4000.0, 0.0));
        assert_eq!(api.add_route(&track_ends, &[], 2, false), 0, "{}", api.issues());
        let nodes = api.nodes_info();
        let (nw, ne) = (nodes[0] as u32, nodes[10] as u32);
        let sw = tool_station(&mut api, nw, 200, "W");
        let se = tool_station(&mut api, ne, 200, "E");
        assert_eq!(api.construct_all(), 0, "{}", api.issues());
        api.settle_owed();
        api.take_settled_running();
        let e = edge_under(&api, 2000.0, 0.0);
        (api, e, sw, se)
    };
    let (mut t_bp, e_bp, sw_bp, se_bp) = setup_turn();
    let (mut t_tw, e_tw, sw_tw, se_tw) = setup_turn();
    // Draw a crossover near each terminal so a planned line turns over both blueprint crossovers.
    let (xo_w, _) = draw_crossover(&mut t_bp, e_bp, [400.0, 550.0], [0, 1]);
    let (xo_e, _) = draw_crossover(&mut t_bp, e_bp, [3450.0, 3600.0], [1, 0]);
    assert!(!t_bp.owes_trains());
    let pw = t_tw.plan_crossover(e_tw, [400.0, 550.0], [0, 1], 3, false, Fit::Normal).unwrap();
    assert_eq!(t_tw.run_answered(Op::Batch(pw.ops)), 0, "{}", t_tw.issues());
    let e_tw_r = edge_under(&t_tw, 3500.0, 0.0);
    let s_e_tw = t_tw.w.net.project(e_tw_r, 3450.0, 0.0).0;
    let pe = t_tw.plan_crossover(e_tw_r, [s_e_tw, s_e_tw + 150.0], [1, 0], 3, false, Fit::Normal).unwrap();
    assert_eq!(t_tw.run_answered(Op::Batch(pe.ops)), 0, "{}", t_tw.issues());
    t_tw.settle_owed();

    assert!(t_tw.w.net.fixture_path(&[sw_tw, se_tw]).is_some(), "twin");
    assert!(t_bp.w.net.fixture_path(&[sw_bp, se_bp]).is_some(), "blueprint");
    let lid = t_bp.new_line_id();
    assert_eq!(t_bp.set_line_with_trains(lid, &[sw_bp, se_bp], 4, 2, 2, 0, 0x1f77b4, "Turn".into()), 0, "{}", t_bp.issues());
    assert_eq!(t_tw.set_line_with_trains(lid, &[sw_tw, se_tw], 4, 2, 2, 0, 0x1f77b4, "Turn".into()), 0, "{}", t_tw.issues());
    t_bp.settle_owed();
    t_tw.settle_owed();
    assert!(!t_bp.line_broken(lid));
    let uses_xo = t_bp.w.net.line_path(lid).iter().chain(t_bp.w.net.back_path(lid).iter().flatten()).any(|&p| [xo_w, xo_e].contains(&path_edge(p)));
    assert!(uses_xo, "planned line must turn over the blueprint crossover");
    assert_merged_routes(&t_bp, lid, &t_tw, lid);
    assert_eq!(t_bp.line_summary(lid), t_tw.line_summary(lid));
    for api in [&mut t_bp, &mut t_tw] {
        assert_eq!(api.construct_all(), 0, "{}", api.issues());
        api.settle_owed();
    }
    assert_eq!(t_bp.cash(), t_tw.cash());
    assert_eq!(routes(&t_bp, lid), routes(&t_tw, lid));
    assert_eq!(t_bp.line_summary(lid), t_tw.line_summary(lid));

    // 4. line_plan_info reports 1.0 when only drawn blueprint crossovers remain.
    let mut c = api();
    c.set_cash(1e9);
    assert_eq!(c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0);
    let ec = c.route_pieces[0];
    for (x, n) in [(800.0, "W"), (3200.0, "E")] { assert_eq!(c.add_station(3, ec, x, 0.0, 120, n.into()), 0); }
    assert_eq!(c.construct_all(), 0);
    c.settle_owed();
    for (x0, y0, x1, y1) in [(1000.0, -2.0, 1150.0, 2.0), (2850.0, 2.0, 3000.0, -2.0)] { crate::track::wasm::test_util::draw_xo(&mut c, x0, y0, x1, y1); }
    c.w.net.auto_turnbacks = false;
    let (wc, esc, lc) = (crate::track::wasm::test_util::node_near(&c, 800.0, 0.0), crate::track::wasm::test_util::node_near(&c, 3200.0, 0.0), c.new_line_id());
    assert_eq!(c.set_line_with_trains(lc, &[wc, esc], 4, 2, 0, 0, 0, "L".into()), 0);
    assert_eq!(c.line_plan_info(lc)[1], 1.0, "only drawn crossovers left");
    assert_eq!(c.add_route(&[2.0, ec as f64, 2000.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 1000.0, 0.0], &[], 2, false), 0);
    assert_eq!(c.add_station(3, c.route_pieces[0], 2800.0, 800.0, 120, "B".into()), 0);
    let (bc, lc2) = (crate::track::wasm::test_util::node_near(&c, 2800.0, 800.0), c.new_line_id());
    assert_eq!(c.set_line_with_trains(lc2, &[wc, bc], 4, 2, 0, 0, 0, "L2".into()), 0);
    assert_eq!((c.line_plan_info(lc2)[1], c.construct_line(lc), c.line_plan_info(lc)[1]), (0.0, 0, 0.0));
}

#[test]
fn t7227_one_drawn_leg_gets_its_x() {
    // (first, so that nothing below hides it)
    t7226_auto_crossover_clears_blueprint_nodes_and_stretch();

    let (mut a, e, stops) = built_terminal_corridor(4000.0);
    let (mut twin, _, stops_t) = built_terminal_corridor(4000.0);
    assert_eq!(stops, stops_t);

    // Draw ONE crossover leg at East; on `a` it has planned junctions on the whole host.
    add_bp_and_twin_xo(&mut a, &mut twin, e, [1400.0, 1550.0], [0, 1]);
    assert!(!a.owes_trains(), "drawing one crossover leg must not owe train work");
    assert_eq!(a.w.net.edge_recs[e as usize].blueprint_nodes().len(), 2);

    // Adding a line lays the second Terminal scissors leg as an X sharing the exact same two nodes.
    let (l, len) = (a.new_line_id(), a.w.net.edge_len[e as usize]);
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(twin.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", twin.issues());
    crate::track::wasm::test_util::light_all_ends(&mut twin);
    a.settle_owed();
    twin.settle_owed();
    assert_eq!((a.w.net.edge_recs[e as usize].blueprint_nodes().len(), a.w.net.edge_len[e as usize]), (2, len), "the second leg leaves the host whole");

    let check_x = |api: &TrackApi, label: &str| {
        // (one leg takes the line's own trains over, the other those of the second platform)
        assert_end_turns_over_an_x(api, l, 1, label);
        assert_eq!(api.w.svc.lines[l as usize].ends[0].places(), 2, "{label}: two platforms");
    };
    check_x(&a, "blueprint");
    check_x(&twin, "twin");
    // T-7911: the crossover that saves over 20 s is laid at West and used at once, as at plain stations.
    let (mut plain, e_plain, _) = built_terminal_corridor(4000.0);
    for n in stops {
        assert_eq!(plain.set_station_upgrade(&[n], crate::track::upgrades::TERMINAL, false), 0, "{}", plain.issues());
    }
    draw_crossover(&mut plain, e_plain, [1400.0, 1550.0], [0, 1]);
    assert_eq!(plain.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", plain.issues());
    let trip_s = |api: &TrackApi| api.round_trip_s(l, &crate::track::wasm::crossovers::Laid::default()).unwrap();
    assert!(trip_s(&a) <= trip_s(&plain) + crate::track::params::XO_TIE_S, "{} s at Terminals, {} s at plain stations", trip_s(&a), trip_s(&plain));
    assert_eq!(a.line_summary(l), twin.line_summary(l));
    assert_ways_and_alt_match(&a, &twin, l);

    for api in [&mut a, &mut twin] {
        assert_eq!(api.construct_all(), 0, "{}", api.issues());
        api.settle_owed();
    }
    assert_eq!(a.cash(), twin.cash());
    assert_eq!(a.line_summary(l), twin.line_summary(l));
    assert_same_pieces(&a, &twin);
    legs_on_the_other_pair_share_a_drawn_crossovers_nodes();
    terminal_bought_over_a_drawn_leg_makes_its_junctions_real();
    a_load_repair_leaves_a_drawn_leg_planned();
}

/// Both networks hold the same pieces, by width and length, and no planned junction.
fn assert_same_pieces(a: &TrackApi, twin: &TrackApi) {
    let [pa, pt] = [a, twin].map(|api| {
        let net = &api.w.net;
        assert!(net.dedges.bp_hosts.is_empty(), "built, every junction is real");
        let mut v: Vec<(u8, f64)> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).map(|e| (net.edge_tracks[e as usize], net.edge_len[e as usize])).collect();
        v.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.total_cmp(&y.1)));
        v
    });
    assert!(pa.len() == pt.len() && pa.iter().zip(&pt).all(|(x, y)| x.0 == y.0 && (x.1 - y.1).abs() <= 0.5), "{pa:?} vs {pt:?}");
}

/// The crossovers between the same two nodes as `xo`, itself among them.
fn crossovers_sharing(a: &TrackApi, xo: u32) -> Vec<u32> {
    let net = &a.w.net;
    let nodes = |x: u32| {
        let (p, q) = (net.edge_a[x as usize], net.edge_b[x as usize]);
        (p.min(q), p.max(q))
    };
    (0..net.edge_count() as u32).filter(|&x| net.edge_ok(x) && net.crossover(x).is_some() && nodes(x) == nodes(xo)).collect()
}

/// Four tracks with platforms on 2 and 3 only, and a drawn crossover on 0 and 1 that takes West's whole throat: both
/// legs of West's scissors, on 2 and 3, lie along it.
fn legs_on_the_other_pair_share_a_drawn_crossovers_nodes() {
    let setup = || {
        let mut a = api();
        a.set_quad_by_direction(true);
        a.set_cash(6000.0);
        // (joined in the middle, so the scissors the game splits East's piece for leave West's whole)
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let joint = crate::track::wasm::test_util::node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, joint), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let stops = [(0.0, 1000.0, "W"), (4000.0, 3000.0, "E")].map(|(x, on, name)| {
            let n = crate::track::wasm::test_util::node_near(&a, x, 0.0);
            assert_eq!(a.add_station_as(1, n, x, 0.0, 80, name.into(), TEMPLATE_ISLAND, 4, x, 0.0), 0, "{}", a.issues());
            let (st, e) = (a.last_stations()[0], edge_under(&a, on, 0.0));
            assert_eq!(a.set_tracks_way(&[e, e], &[2, 3], &[2, 1]), 0, "{}", a.issues());
            let bare = [0, 1].map(|slot| a.w.net.edge_recs[e as usize].recs()[slot].key);
            let mut sd = a.w.net.station_data(st).unwrap();
            sd.at.0.retain(|p| !matches!(p, crate::track::net::PlatformAt::On { key, .. } if bare.contains(key)));
            assert_eq!(a.run(Op::Station { node: st, data: Some(sd) }), 0, "{}", a.issues());
            st
        });
        crate::track::tests::terminals_at_dead_ends(&mut a.w);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.settle_owed();
        (a, stops)
    };
    let ((mut a, stops), (mut twin, _)) = (setup(), setup());
    let e = edge_under(&a, 300.0, 0.0);
    let (xo_a, xo_t) = add_bp_and_twin_xo(&mut a, &mut twin, e, [110.0, 560.0], [0, 1]);

    let l = a.new_line_id();
    for (api, xo) in [(&mut a, xo_a), (&mut twin, xo_t)] {
        assert_eq!(api.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", api.issues());
        api.settle_owed();
        assert_eq!(crossovers_sharing(api, xo).len(), 3, "both legs lie along the drawn crossover");
    }
    let planned = [a.w.net.edge_a[xo_a as usize], a.w.net.edge_b[xo_a as usize]].map(|n| a.w.net.blueprint_host(n).is_some());
    assert_eq!(planned, [true; 2], "the drawn crossover's junctions stay planned");
    assert_eq!(a.line_summary(l), twin.line_summary(l));
    assert_ways_and_alt_match(&a, &twin, l);
    for api in [&mut a, &mut twin] {
        assert_eq!(api.construct_all(), 0, "{}", api.issues());
        api.settle_owed();
    }
    assert_eq!((a.cash(), a.line_summary(l)), (twin.cash(), twin.line_summary(l)));
    assert_same_pieces(&a, &twin);
}

fn terminal_bought_over_a_drawn_leg_makes_its_junctions_real() {
    use crate::track::upgrades::TERMINAL;
    let (mut a, e, stops) = built_terminal_corridor(4000.0);
    assert_eq!(a.set_station_upgrade(&[stops[1]], TERMINAL, false), 0, "{}", a.issues());
    let (drawn, _) = draw_crossover(&mut a, e, [1400.0, 1550.0], [0, 1]);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    a.settle_owed();
    assert!(a.w.net.line_ends(l).iter().any(|(_, n)| n.station == stops[1]) && a.w.net.line_crossovers(l).contains(&drawn), "the line turns at East on the drawn leg");
    assert_eq!((crossovers_sharing(&a, drawn).len(), a.w.net.edge_recs[e as usize].blueprint_nodes().len()), (1, 2));
    assert_eq!(a.set_station_upgrade(&[stops[1]], TERMINAL, true), 0, "{}", a.issues());
    a.settle_owed();
    let legs = crossovers_sharing(&a, drawn);
    assert_eq!(legs.len(), 2, "the Terminal lays the other leg over the drawn one");
    assert_eq!(legs.iter().filter(|&&x| a.w.net.edge_built[x as usize]).count(), 1, "and builds it at once");
    assert!(a.w.net.dedges.bp_hosts.is_empty(), "so the junctions it ends at are real");
}

/// A running line turns at East on a built crossover, a second one is drawn nearer the platform, and East's Terminal
/// has no scissors, as in a save from before the game laid them. The missing leg would lie over the drawn one.
fn a_load_repair_leaves_a_drawn_leg_planned() {
    use crate::track::upgrades::TERMINAL;
    let (mut a, e, stops) = built_terminal_corridor(4000.0);
    assert_eq!(a.set_station_upgrade(&[stops[1]], TERMINAL, false), 0, "{}", a.issues());
    draw_crossover(&mut a, e, [1400.0, 1550.0], [0, 1]);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    build(&mut a);
    let near = edge_under(&a, 3700.0, 0.0);
    let (drawn, _) = draw_crossover(&mut a, near, [50.0, 200.0], [0, 1]);
    crate::track::wasm::test_util::auto_off(&mut a);
    assert_eq!(a.set_station_upgrade(&[stops[1]], TERMINAL, true), 0, "{}", a.issues());
    a.set_auto_crossovers(true);
    a.settle_owed();
    assert!(a.line_running(l) && a.w.net.line_constructed(l), "the line runs before the load");
    let host = |a: &TrackApi| (crossovers_sharing(a, drawn), a.w.net.edge_recs[near as usize].blueprint_nodes().len(), a.w.net.edge_len[near as usize]);
    let was = host(&a);
    assert_eq!((was.0.as_slice(), was.1), (&[drawn][..], 2));

    a.relay_load_lines(vec![l], Some(crate::track::wasm::crossovers::MidRun::UntilClosed));
    a.w.rebuild_service();
    assert!(a.line_running(l) && a.w.net.line_constructed(l) && a.w.svc.lines[l as usize].running, "the line runs after the load, on built track");
    assert!(!a.w.net.edge_built[drawn as usize], "the drawn crossover is still planned");
    assert_eq!(host(&a), was, "no leg over it, its junctions still planned and its piece whole");
}

#[test]
fn t7227_longer_platform_drops_blueprint_crossover() {
    let setup = || {
        let mut a = api();
        a.set_cash(6000.0);
        let r0: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&r0, &[], 2, false), 0, "{}", a.issues());
        let n0 = crate::track::wasm::test_util::node_near(&a, 0.0, 0.0);
        let s0 = tool_station(&mut a, n0, 120, "West");
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.settle_owed();
        let e = edge_under(&a, 2000.0, 0.0);
        (a, e, s0)
    };
    let (mut a, e, s0) = setup();
    let (mut twin, _, s0_t) = setup();
    assert_eq!(s0, s0_t);

    // Draw a blueprint crossover at 150..300 m; lengthening West from 120 m to 240 m reaches past 150 m.
    add_bp_and_twin_xo(&mut a, &mut twin, e, [150.0, 300.0], [0, 1]);
    assert_eq!(a.w.net.edge_recs[e as usize].blueprint_nodes().len(), 2);

    assert_eq!(a.set_station_props(s0, 240, "West".into()), 0, "{}", a.issues());
    assert_eq!(twin.set_station_props(s0, 240, "West".into()), 0, "{}", twin.issues());
    a.settle_owed();
    twin.settle_owed();

    let xo_count = |api: &TrackApi| (0..api.w.net.edge_count() as u32).filter(|&i| api.w.net.edge_ok(i) && api.w.net.crossover(i).is_some()).count();
    assert_eq!(xo_count(&a), 0, "blueprint crossover dropped when platform lengthens over it");
    assert_eq!(xo_count(&twin), 0);
    assert!(a.w.net.edge_recs[e as usize].blueprint_nodes().is_empty(), "no blueprint node left on host");
    assert!(a.w.net.dedges.bp_hosts.is_empty(), "bp_hosts cleared");
    assert_eq!(a.w.net.platform_len(s0), twin.w.net.platform_len(s0));
    assert_eq!(a.cash(), twin.cash());
    if a.blueprint_cost() > 0.0 || twin.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(twin.construct_all(), 0, "{}", twin.issues());
    }

    // 2. Other tracks on a 4-track piece: lengthening keeps a blueprint crossover on tracks 2-3, and Construct matches twin cash.
    use crate::track::wasm::stations::TEMPLATE_SINGLE;
    use crate::track::wasm::test_util::node_near;
    let setup4 = || {
        let mut q = api();
        q.set_cash(6000.0);
        let r0 = ends(free(0.0, 0.0), free(2000.0, 0.0));
        assert_eq!(q.add_route(&r0, &[], 4, false), 0, "{}", q.issues());
        let eq = edge_under(&q, 1000.0, 0.0);
        assert_eq!(q.add_station_as(3, eq, 1000.0, 0.0, 120, "Mid".into(), TEMPLATE_SINGLE, 1, 1000.0, 6.0), 0, "{}", q.issues());
        let st = node_near(&q, 1000.0, 0.0);
        assert_eq!(q.construct_all(), 0, "{}", q.issues());
        q.settle_owed();
        let eq = edge_under(&q, 1000.0, 0.0);
        (q, eq, st)
    };
    let (mut q_bp, eq, st) = setup4();
    let (mut q_tw, _, st_t) = setup4();
    assert_eq!(st, st_t);
    add_bp_and_twin_xo(&mut q_bp, &mut q_tw, eq, [1100.0, 1250.0], [2, 3]);
    assert_eq!(q_bp.w.net.edge_recs[eq as usize].blueprint_nodes().len(), 2);
    assert_eq!(q_tw.set_station_props(st, 300, "Mid".into()), 0, "twin: {}", q_tw.issues());
    assert_eq!(q_bp.set_station_props(st, 300, "Mid".into()), 0, "bp: {}", q_bp.issues());
    q_bp.settle_owed();
    q_tw.settle_owed();
    assert_eq!(xo_count(&q_tw), 1, "twin keeps crossover on other tracks");
    assert_eq!(xo_count(&q_bp), 1, "blueprint copy must keep crossover on other tracks");
    assert_eq!(q_bp.w.net.edge_recs[eq as usize].blueprint_nodes().len(), 2, "both blueprint nodes stay on host");
    assert_eq!(q_bp.construct_all(), 0, "bp construct: {}", q_bp.issues());
    assert_eq!(q_tw.construct_all(), 0, "twin construct: {}", q_tw.issues());
    q_bp.settle_owed();
    q_tw.settle_owed();
    assert_eq!(xo_count(&q_bp), 1, "crossover survives construct");
    assert_eq!(q_bp.cash(), q_tw.cash(), "construct cash matches twin");

    // 3. Finding 2a: lengthening a mid-piece station over a blueprint crossover with auto_crossovers off refuses with PlatformCrossing.
    let setup_mid = || {
        let mut m = api();
        m.set_cash(6000.0);
        let r0 = ends(free(0.0, 0.0), free(2000.0, 0.0));
        assert_eq!(m.add_route(&r0, &[], 2, false), 0, "{}", m.issues());
        let em = edge_under(&m, 1000.0, 0.0);
        assert_eq!(m.add_station_as(3, em, 1000.0, 0.0, 120, "Mid".into(), TEMPLATE_SIDE, 2, 1000.0, 0.0), 0, "{}", m.issues());
        let stm = node_near(&m, 1000.0, 0.0);
        // Block the west side at equal clearance to the east crossover so lengthening stays put and hits the crossover.
        assert_eq!(m.add_station_as(3, em, 841.0, 0.0, 120, "West".into(), TEMPLATE_SIDE, 2, 841.0, 0.0), 0, "{}", m.issues());
        assert_eq!(m.construct_all(), 0, "{}", m.issues());
        m.settle_owed();
        let em = edge_under(&m, 1000.0, 0.0);
        (m, em, stm)
    };
    let (mut m_bp, em, stm) = setup_mid();
    let (mut m_tw, _, _) = setup_mid();
    add_bp_and_twin_xo(&mut m_bp, &mut m_tw, em, [1100.0, 1250.0], [0, 1]);
    m_bp.w.net.auto_crossovers = false;
    m_bp.w.net.auto_turnbacks = false;
    m_tw.w.net.auto_crossovers = false;
    m_tw.w.net.auto_turnbacks = false;
    assert_ne!(m_tw.set_station_props(stm, 300, "Mid".into()), 0, "twin refuses lengthen with auto_crossovers=false");
    assert_ne!(m_bp.set_station_props(stm, 300, "Mid".into()), 0, "bp must refuse lengthen with auto_crossovers=false");
    assert!(m_bp.issue_kinds().contains("PlatformCrossing"), "bp lengthen refusal must be PlatformCrossing, got: {}", m_bp.issue_kinds());

    // 4. Finding 2b: adding a platform on another track (outer right side of track 3, y = -9 m) of an existing station over a blueprint crossover refuses with PlatformCrossing.
    let (mut j_bp, ej, _) = setup4();
    let (mut j_tw, _, _) = setup4();
    add_bp_and_twin_xo(&mut j_bp, &mut j_tw, ej, [900.0, 1100.0], [2, 3]);
    let ej_tw = edge_under(&j_tw, 1000.0, 0.0);
    assert_ne!(j_tw.add_station_as(3, ej_tw, 1000.0, -9.0, 120, "Mid".into(), TEMPLATE_SINGLE, 1, 1000.0, -9.0), 0, "twin refuses adding platform over crossover");
    assert!(j_tw.issue_kinds().contains("PlatformCrossing"), "twin add-platform refusal: {}", j_tw.issue_kinds());
    assert_ne!(j_bp.add_station_as(3, ej, 1000.0, -9.0, 120, "Mid".into(), TEMPLATE_SINGLE, 1, 1000.0, -9.0), 0, "bp must refuse adding platform over crossover");
    assert!(j_bp.issue_kinds().contains("PlatformCrossing"), "bp add-platform refusal must be PlatformCrossing, got: {}", j_bp.issue_kinds());

    // 5. Finding 2c: lengthening an end anchor station or a node station over a blueprint crossover with auto_crossovers off refuses.
    let (mut e_bp, es, s0e) = setup();
    let (mut e_tw, _, _) = setup();
    add_bp_and_twin_xo(&mut e_bp, &mut e_tw, es, [150.0, 300.0], [0, 1]);
    e_bp.w.net.auto_crossovers = false;
    e_bp.w.net.auto_turnbacks = false;
    e_tw.w.net.auto_crossovers = false;
    e_tw.w.net.auto_turnbacks = false;
    assert_ne!(e_tw.set_station_props(s0e, 240, "West".into()), 0, "twin refuses end-station lengthen with auto_crossovers=false");
    assert_ne!(e_bp.set_station_props(s0e, 240, "West".into()), 0, "bp must refuse end-station lengthen with auto_crossovers=false");
    assert_eq!(e_bp.issue_kinds(), e_tw.issue_kinds(), "bp end-station lengthen refusal matches twin");
    // True node station (empty `at`, goes through `check_node_station`) refuses with PlatformCrossing.
    let mut ns = api();
    ns.set_cash(6000.0);
    assert_eq!(ns.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", ns.issues());
    let n0 = node_near(&ns, 0.0, 0.0);
    let sd0 = crate::track::net::StationData { platform: 120, name: "Node".into(), named: true, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None };
    assert_eq!(ns.run(Op::Station { node: n0, data: Some(sd0) }), 0, "{}", ns.issues());
    assert_eq!(ns.construct_all(), 0, "{}", ns.issues());
    ns.settle_owed();
    let en = edge_under(&ns, 1000.0, 0.0);
    draw_crossover(&mut ns, en, [150.0, 300.0], [0, 1]);
    ns.w.net.auto_crossovers = false;
    ns.w.net.auto_turnbacks = false;
    assert_ne!(ns.set_station_props(n0, 240, "Node".into()), 0, "node station must refuse lengthen over bp crossover");
    assert!(ns.issue_kinds().contains("PlatformCrossing"), "node station lengthen refusal must be PlatformCrossing, got: {}", ns.issue_kinds());
}

#[test]
fn t7227_cut_and_split_keep_a_planned_line() {
    use crate::track::geom;
    use crate::track::net::{path_dir, path_edge, path_key};

    let setup = |split_branch: bool| {
        let mut a = api();
        a.set_cash(6000.0);
        // Built double e0 (0..2000) with station W at 0, then unbuilt double e1 (2000..4000) with station E at 4000.
        let r0: Vec<f64> = free(0.0, 0.0).iter().chain(free(2000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&r0, &[], 2, false), 0, "{}", a.issues());
        let nw = crate::track::wasm::test_util::node_near(&a, 0.0, 0.0);
        let nm = crate::track::wasm::test_util::node_near(&a, 2000.0, 0.0);
        let _sw = tool_station(&mut a, nw, 200, "W");
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.settle_owed();
        let e0 = edge_under(&a, 1000.0, 0.0);

        let r1: Vec<f64> = at_node(&a, nm).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&r1, &[], 2, false), 0, "{}", a.issues());
        let ne = crate::track::wasm::test_util::node_near(&a, 4000.0, 0.0);
        let se = tool_station(&mut a, ne, 200, "E");

        // Branch leaving built e0 at 1200 m to (200, 1000) with station B.
        let br_path = [2.0, e0 as f64, 1200.0, 0.0, 0.0, 0.0, 0.0, 200.0, 1000.0, 0.0];
        assert_eq!(a.add_route(&br_path, &[], 2, false), 0, "{}", a.issues());
        if split_branch {
            let s_br = a.w.net.project(e0, 1200.0, 0.0).0;
            a.split_twin(e0, s_br);
        }
        let nb = crate::track::wasm::test_util::node_near(&a, 200.0, 1000.0);
        let sb = tool_station(&mut a, nb, 200, "B");

        // Planned line B -> E runs out of the branch onto built e0, then over unbuilt e1 to E.
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[sb, se], 4, 2, 2, 0, 0xd7263d, "L".into()), 0, "{}", a.issues());
        a.settle_owed();
        assert!(!a.line_broken(l), "planned line B-E must be valid before cuts");
        (a, l)
    };
    let (mut a, l) = setup(false);
    let (mut twin, l_t) = setup(true);
    assert_eq!(l, l_t);

    // 1. Crossover drawn across the joint (2000, 0): built e0 (Cut::Plan on `a`, real split on `twin`) to unbuilt e1 (Cut::Split).
    let draw_mixed_xo = |api: &mut TrackApi, split_host: bool| {
        let ea = edge_under(api, 1900.0, 0.0);
        let eb = edge_under(api, 2100.0, 0.0);
        let sa = api.w.net.project(ea, 1900.0, 0.0).0;
        let sb = api.w.net.project(eb, 2100.0, 0.0).0;
        let pa = geom::pos_at(api.w.net.edge_pieces(ea), sa);
        let pb = geom::pos_at(api.w.net.edge_pieces(eb), sb);
        let route_ends = [2.0, ea as f64, pa.0, pa.1, 0.0, 2.0, eb as f64, pb.0, pb.1, 0.0];
        api.set_route_pick(&[ea as f64, 0.0, sa, eb as f64, 1.0, sb]);
        assert_eq!(api.add_route(&route_ends, &[], 1, false), 0, "{}", api.issues());
        if split_host {
            api.split_twin(ea, sa);
        }
        api.settle_owed();
    };
    let save_before_xo = a.save();
    draw_mixed_xo(&mut a, false);
    draw_mixed_xo(&mut twin, true);
    let save_after_xo = a.save();
    assert_eq!(a.line_broken(l), twin.line_broken(l), "line_broken after mixed crossover");
    assert!(!a.line_broken(l), "planned line stays valid after mixed crossover");

    // 2. Route drawn from built e0 before the branch (800, 0) (Cut::Plan) to unbuilt e1 (2800, 0) (Cut::Split).
    let draw_mixed_route = |api: &mut TrackApi, split_host: bool| {
        let ea = edge_under(api, 800.0, 0.0);
        let eb = edge_under(api, 2800.0, 0.0);
        let route_ends = [2.0, ea as f64, 800.0, 0.0, 0.0, 2.0, eb as f64, 2800.0, 0.0, 0.0];
        assert_eq!(api.add_route(&route_ends, &[1400.0, -400.0, 0.0, 0.0, 2200.0, -400.0, 0.0, 0.0], 2, false), 0, "{}", api.issues());
        if split_host {
            let sa = api.w.net.project(ea, 800.0, 0.0).0;
            api.split_twin(ea, sa);
        }
        api.settle_owed();
    };
    draw_mixed_route(&mut a, false);
    draw_mixed_route(&mut twin, true);
    let save_after_route = a.save();
    assert_eq!(a.line_broken(l), twin.line_broken(l), "line_broken after mixed route");
    assert!(!a.line_broken(l), "planned line stays valid after mixed route");

    // Merged routes match the split twin.
    let merge = |api: &TrackApi, line: u32| {
        let net = &api.w.net;
        let path = net.line_path(line);
        [path.to_vec(), net.return_path(net.line_stops(line), path, net.back_path(line).as_deref())].map(|v| {
            let mut out: Vec<((i64, i64), (i64, i64), u8, u8, u32)> = Vec::new();
            for p in v {
                let (x, y) = net.path_nodes(p);
                let pos = |n: u32| ((net.node_x[n as usize] * 100.0).round() as i64, (net.node_y[n as usize] * 100.0).round() as i64);
                let (px, py) = (pos(x), pos(y));
                let (tc, key, dir) = (net.edge_tracks[path_edge(p) as usize], path_key(p), path_dir(p));
                if let Some(last) = out.last_mut().filter(|m| m.2 == tc && m.3 == key && m.4 == dir) {
                    last.1 = py;
                } else {
                    out.push((px, py, tc, key, dir));
                }
            }
            out
        })
    };
    assert_eq!(merge(&a, l), merge(&twin, l), "planned line route must match twin after mixed cuts");

    // Undo and redo give the exact same saves.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), save_after_xo, "undo mixed route restores save");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), save_before_xo, "undo mixed crossover restores save");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(a.save(), save_after_xo, "redo mixed crossover restores save");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(a.save(), save_after_route, "redo mixed route restores save");
}

#[test]
fn t7227_no_room_leaves_the_host_whole() {
    let setup = || {
        let mut a = api();
        a.set_cash(6000.0);
        // Tight 3-track corridor 0..380 m: platforms 80 m at 0 and 380 leave 80..300 m (220 m).
        let r0: Vec<f64> = free(0.0, 0.0).iter().chain(free(380.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&r0, &[], 3, false), 0, "{}", a.issues());
        let nw = crate::track::wasm::test_util::node_near(&a, 0.0, 0.0);
        let ne = crate::track::wasm::test_util::node_near(&a, 380.0, 0.0);
        let sw = tool_station(&mut a, nw, 80, "W");
        let se = tool_station(&mut a, ne, 80, "E");
        let e = edge_under(&a, 190.0, 0.0);
        // Set tracks 1 and 2 to opposite one-way directions and drop track 0's platform faces so a line MUST turn on [1, 2].
        let k0 = a.w.net.edge_recs[e as usize].recs()[0].key;
        assert_eq!(a.set_tracks_way(&[e, e], &[1, 2], &[1, 2]), 0, "{}", a.issues());
        for st in [sw, se] {
            let mut sd = a.w.net.station_data(st).unwrap();
            sd.at.0.retain(|p| !matches!(p, crate::track::net::PlatformAt::On { key, .. } if *key == k0));
            assert_eq!(a.run(Op::Station { node: st, data: Some(sd) }), 0, "{}", a.issues());
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.settle_owed();
        let e = edge_under(&a, 190.0, 0.0);
        (a, e, [sw, se])
    };
    let (mut a, e, stops) = setup();
    let (mut twin, _, stops_t) = setup();
    assert_eq!(stops, stops_t);

    // Draw a blueprint crossover on [0, 1] at 130..250 m: shares slot 1 and leaves only 50 m on each side (no room for [1, 2]).
    add_bp_and_twin_xo(&mut a, &mut twin, e, [130.0, 250.0], [0, 1]);
    assert_eq!(a.w.net.edge_recs[e as usize].blueprint_nodes().len(), 2);

    let l = a.new_line_id();
    let r_a = a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "L".into());
    let r_t = twin.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "L".into());
    assert_eq!(r_a, r_t, "blueprint and twin return the same code");
    assert_eq!(a.issue_kinds(), twin.issue_kinds(), "blueprint and twin report the same issues");
    let xo_count = |api: &TrackApi| (0..api.w.net.edge_count() as u32).filter(|&i| api.w.net.edge_ok(i) && api.w.net.crossover(i).is_some()).count();
    assert_eq!(xo_count(&a), 1, "no extra crossover laid on blueprint copy");
    assert_eq!(xo_count(&twin), 1, "no extra crossover laid on twin");
    // Host must remain completely unsplit with both blueprint nodes still intact.
    assert!(a.w.net.edge_ok(e), "host piece must stay unsplit");
    assert_eq!(a.w.net.edge_recs[e as usize].blueprint_nodes().len(), 2, "both blueprint nodes must remain");

    // A leg laid on the planned junctions through a spot the player dropped is taken back.
    let (mut d, _, stops_d) = built_terminal_corridor(4000.0);
    let ld = d.new_line_id();
    assert_eq!(d.set_line_with_trains(ld, &stops_d, 4, 2, 2, 0, 0xd7263d, "L".into()), 0, "{}", d.issues());
    d.settle_owed();
    let xo_ends = |api: &TrackApi, xo: u32| {
        let (na, nb) = (api.w.net.edge_a[xo as usize], api.w.net.edge_b[xo as usize]);
        let (ax, ay) = (api.w.net.node_x[na as usize], api.w.net.node_y[na as usize]);
        let (bx, by) = (api.w.net.node_x[nb as usize], api.w.net.node_y[nb as usize]);
        ([ax, ay], [bx, by], [(ax + bx) * 0.5, (ay + by) * 0.5])
    };
    let east_legs: Vec<([f64; 2], [f64; 2], [f64; 2])> = (0..d.w.net.edge_count() as u32)
        .filter(|&xo| d.w.net.edge_ok(xo) && d.w.net.is_crossover_single(xo) && xo_ends(&d, xo).2[0] > 2500.0)
        .map(|xo| xo_ends(&d, xo))
        .collect();
    assert_eq!(east_legs.len(), 2, "Terminal East laid two auto scissors legs");
    let (pa, pb, _) = east_legs[0];
    for (_, _, sp) in east_legs {
        assert_eq!(d.drop_auto_crossover(ld, sp[0], sp[1]), 0, "{}", d.issues());
    }
    d.settle_owed();
    let e_east = edge_under(&d, 3000.0, 0.0);
    assert!(d.w.net.edge_len[e_east as usize] > 1500.0, "dropping both legs rejoined the East host");
    let sa = d.w.net.project(e_east, pa[0], pa[1]).0;
    let sb = d.w.net.project(e_east, pb[0], pb[1]).0;
    draw_crossover(&mut d, e_east, [sa.min(sb), sa.max(sb)], [0, 1]);
    assert_eq!(d.w.net.edge_recs[e_east as usize].blueprint_nodes().len(), 2);
    assert_eq!(d.set_stops(ld, &stops_d), 0, "{}", d.issues());
    d.settle_owed();
    assert!(d.w.net.edge_ok(e_east), "the host piece stays whole");
    assert_eq!(d.w.net.edge_recs[e_east as usize].blueprint_nodes().len(), 2, "both blueprint nodes stay");
}

#[test]
fn t7227_crossover_from_joint_to_mid_piece_both_orders() {
    use crate::track::wasm::test_util::node_near;

    let setup = || {
        let mut a = api();
        a.set_cash(6000.0);
        let r0 = ends(free(0.0, 0.0), free(1000.0, 0.0));
        assert_eq!(a.add_route(&r0, &[], 2, false), 0, "{}", a.issues());
        let j = node_near(&a, 1000.0, 0.0);
        let r1 = ends(at_node(&a, j), free(2000.0, 0.0));
        assert_eq!(a.add_route(&r1, &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.settle_owed();
        let j = node_near(&a, 1000.0, 0.0);
        let e1 = edge_under(&a, 1500.0, 0.0);
        (a, j, e1)
    };

    for joint_first in [true, false] {
        let (mut a, j, e1) = setup();
        let mid_s = a.w.net.project(e1, 1150.0, 0.0).0;
        let mid_end = [2.0, e1 as f64, 1150.0, 0.0, 0.0];
        let j_end = at_node(&a, j);
        let (route_ends, pick) = if joint_first {
            (ends(j_end, mid_end), [e1 as f64, 0.0, 0.0, e1 as f64, 1.0, mid_s])
        } else {
            (ends(mid_end, j_end), [e1 as f64, 1.0, mid_s, e1 as f64, 0.0, 0.0])
        };
        a.set_route_pick(&pick);
        assert_eq!(a.add_route(&route_ends, &[], 1, false), 0, "joint_first={joint_first}: {}", a.issues());
        let xo = a.route_pieces[0];
        assert_eq!(a.w.net.edge_recs[e1 as usize].blueprint_nodes().len(), 1, "joint_first={joint_first}: host must keep its new blueprint node");
        assert!(a.w.net.crossover(xo).is_some(), "joint_first={joint_first}: laid piece must be a crossover");
        assert_eq!(a.construct_all(), 0, "joint_first={joint_first}: construct: {}", a.issues());
        assert!(a.w.net.crossover(xo).is_some(), "joint_first={joint_first}: crossover after construct");
    }

    // Finding 1 (review 2): 14 blueprint nodes on one built piece -> 8th crossover's 1st end is node 15 (Cut::Plan)
    // and 2nd end falls back to Cut::Split; wiring must start from the sketched post-split record, not bp_hosts.
    let mut b = api();
    b.set_cash(6000.0);
    let r = ends(free(0.0, 0.0), free(6000.0, 0.0));
    assert_eq!(b.add_route(&r, &[], 2, false), 0, "{}", b.issues());
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    b.settle_owed();
    let e = edge_under(&b, 3000.0, 0.0);
    for k in 0..7 {
        let x0 = 300.0 + 400.0 * k as f64;
        draw_crossover(&mut b, e, [x0, x0 + 150.0], [0, 1]);
    }
    assert_eq!(b.w.net.edge_recs[e as usize].blueprint_nodes().len(), 14, "14 blueprint nodes on host");
    let c8 = [3500.0, 3650.0];
    let p0 = crate::track::geom::pos_at(b.w.net.edge_pieces(e), c8[0]);
    let p1 = crate::track::geom::pos_at(b.w.net.edge_pieces(e), c8[1]);
    let re8 = [2.0, e as f64, p0.0, p0.1, 0.0, 2.0, e as f64, p1.0, p1.1, 0.0];
    b.set_route_pick(&[e as f64, 0.0, c8[0], e as f64, 1.0, c8[1]]);
    assert_eq!(b.add_route(&re8, &[], 1, false), 0, "8th crossover with 14 nodes: {}", b.issues());
    let xo8 = b.route_pieces[0];
    assert!(b.w.net.crossover(xo8).is_some(), "8th crossover must remain a valid crossover");
    assert_eq!(b.construct_all(), 0, "8th crossover construct: {}", b.issues());
}

fn t7227_branch_construct_keeps_auto_joins() {
    use crate::track::compile::UNUSABLE_OUT;
    use crate::track::tracks::Join;
    use crate::track::wasm::{tests::offset_tests::preview_polylines, test_util::{draw_xo, node_near, old_node_station}};

    // Layout A: built double with a blueprint double branch off its middle; Construct -> trunk halves stay Join::Auto,
    // and deleting the branch lets the trunk rejoin.
    let mut a = api();
    a.set_cash(6000.0);
    let r0 = ends(free(0.0, 0.0), free(2000.0, 0.0));
    assert_eq!(a.add_route(&r0, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    let e0 = edge_under(&a, 1000.0, 0.0);
    let br = [2.0, e0 as f64, 1000.0, 0.0, 0.0, 0.0, 0.0, 1600.0, 600.0, 0.0];
    assert_eq!(a.add_route(&br, &[], 2, false), 0, "{}", a.issues());
    let br_e = a.route_pieces[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    let j = node_near(&a, 1000.0, 0.0);
    for &c in a.w.net.ports_at(j).ends() {
        let (e, w) = (c >> 1, (c & 1) as usize);
        if e != br_e {
            for r in a.w.net.edge_recs[e as usize].recs() {
                assert_eq!(r.join[w], Join::Auto, "Layout A: trunk half {e} end {w} must stay Join::Auto after constructing branch");
            }
        }
    }
    assert_eq!(a.delete_edge(br_e), 0, "{}", a.issues());
    a.settle_owed();
    let e_west_a = edge_under(&a, 500.0, 0.0);
    assert!(a.w.net.joint_joinable(e_west_a, 1).is_some(), "Layout A: deleting branch must let trunk halves rejoin");
    let (join_ops, _) = a.w.unjoin_near(e_west_a, a.w.net.edge_len[e_west_a as usize], 500.0).expect("Layout A: unjoin_near rejoins trunk halves");
    assert!(!join_ops.is_empty());

    // Layout B: construct a branch off a built double, then draw a one-way single from the same junction, or to it. It
    // joins the track the player picks, here the one that runs the other way, and the junction is marked: no train can take
    // it. With no track picked it joins the one that runs its way. All as on a real-split twin.
    let setup_b = |real_split: bool, picked: bool, to: bool| {
        let mut b = api();
        b.set_cash(6000.0);
        let r0 = ends(free(0.0, 0.0), free(2000.0, 0.0));
        assert_eq!(b.add_route(&r0, &[], 2, false), 0, "{}", b.issues());
        assert_eq!(b.construct_all(), 0, "{}", b.issues());
        b.settle_owed();
        let e0 = edge_under(&b, 1000.0, 0.0);
        // Track 0 westbound (way=2: b->a), track 1 eastbound (way=1: a->b).
        assert_eq!(b.set_tracks_way(&[e0, e0], &[0, 1], &[2, 1]), 0, "{}", b.issues());
        let br = [2.0, e0 as f64, 1000.0, 0.0, 0.0, 0.0, 0.0, 1600.0, 600.0, 0.0];
        assert_eq!(b.add_route(&br, &[], 2, false), 0, "{}", b.issues());
        if real_split {
            let s = b.w.net.project(e0, 1000.0, 0.0).0;
            b.split_twin(e0, s);
        }
        assert_eq!(b.construct_all(), 0, "{}", b.issues());
        b.settle_owed();
        let j = node_near(&b, 1000.0, 0.0);
        let e_west = edge_under(&b, 500.0, 0.0);
        assert_eq!(b.w.net.node_unusable(j), 0, "premise: no mark");
        // The single runs between j and (1600, -600); trains leaving j on it need the eastbound track (slot 1).
        let len_w = b.w.net.edge_len[e_west as usize];
        let (none, on) = ([-1.0, 0.0, 0.0], [e_west as f64, f64::from(u8::from(to)), len_w]);
        let (s_ends, pick) = if to { (ends(free(1600.0, -600.0), at_node(&b, j)), [none, on]) } else { (ends(at_node(&b, j), free(1600.0, -600.0)), [on, none]) };
        let pick = if picked { pick.concat() } else { vec![] };
        b.set_route_ways(&[1]);
        b.set_route_pick(&pick);
        let ghost = b.preview_route(&s_ends, &[], 1, false);
        let ghost = preview_polylines(&ghost, &b.preview_speeds).concat();
        let ghost = if to { *ghost.last().unwrap() } else { ghost[0] };
        b.set_route_pick(&pick);
        assert_eq!(b.add_route(&s_ends, &[], 1, false), 0, "{}", b.issues());
        b.set_route_ways(&[]);
        let single = b.route_pieces[0];
        let linked = b.w.net.linked_ends(single << 1 | u32::from(to), 0);
        let slot_on_west = linked.iter().find_map(|&(o, sl)| (o >> 1 == e_west).then_some(sl));
        let laid = b.w.net.rail(single, b.w.net.edge_recs[single as usize].recs()[0].key).point(if to { b.w.net.edge_len[single as usize] } else { 0.0 });
        assert!((laid[0] - ghost[0]).hypot(laid[1] - ghost[1]) < 1e-3, "the ghost joins where the track does: {ghost:?} {laid:?}");
        assert_eq!(b.w.net.node_unusable(j) != 0, picked, "marked where no train can take the junction");
        (b, j, e_west, slot_on_west)
    };
    let (b_bp, j_bp, e_west_bp, slot_bp) = setup_b(false, true, false);
    let (_, _, _, slot_tw) = setup_b(true, true, false);
    for r in b_bp.w.net.edge_recs[e_west_bp as usize].recs() {
        assert_eq!(r.join[1], Join::Auto, "Layout B: trunk end at {j_bp} must stay Join::Auto");
    }
    assert_eq!(slot_bp, Some(0), "Layout B: the picked track");
    assert_eq!(slot_bp, slot_tw, "Layout B: blueprint construct must match split twin");
    assert_eq!([setup_b(false, false, false).3, setup_b(true, false, false).3], [Some(1); 2], "Layout B, no track picked");
    assert_eq!([setup_b(false, true, true).3, setup_b(false, false, true).3], [Some(1), Some(0)], "Layout B, drawn to the junction: picked, not picked");

    // T-8401: a double running into a station (on the joint, as older saves have them) and a single drawn on from the track that
    // leads away from it. While the single leads away too, no train can come onto either or turn there, and the station is marked
    // at the platform's end; turned round, it feeds that track.
    for right_hand in [true, false] {
        let mut c = api();
        c.set_right_hand(right_hand);
        assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
        let (host, s) = (c.route_pieces[0], node_near(&c, 3000.0, 0.0));
        // (trains running west keep to slot 0 in right-hand running)
        let (out, y) = if right_hand { (0.0, 2.0) } else { (1.0, -2.0) };
        c.set_route_ways(&[1]);
        c.set_route_pick(&[host as f64, out, 3000.0, -1.0, 0.0, 0.0]);
        assert_eq!(c.add_route(&ends(at_node(&c, s), free(6000.0, y)), &[], 1, false), 0, "{}", c.issues());
        c.set_route_ways(&[]);
        let single = c.route_pieces[0];
        old_node_station(&mut c, s, 200, "S");
        assert_eq!((c.w.net.platform_len(s), c.w.net.node_unusable(s)), (200, UNUSABLE_OUT));
        let at = c.unusable_at(s);
        assert!((at[0] - 2900.0).abs() < 1e-6 && (at[1] - y).abs() < 1e-6, "on the double's track, at the platform's end: {at:?}");
        assert_eq!(c.set_edges_oneway(&[single], &[2]), 0, "{}", c.issues());
        assert_eq!((c.w.net.node_unusable(s), c.unusable_at(s)), (0, vec![]), "turned round");
        assert_eq!(c.set_edges_oneway(&[single], &[1]), 0, "{}", c.issues());
        // a line that ends there and turns on that track, over a crossover before the station: only the single has no train now
        assert_eq!(c.add_station(3, host, 1000.0, 0.0, 200, "W".into()), 0, "{}", c.issues());
        let w = node_near(&c, 1000.0, 0.0);
        for x in [2700.0, 2860.0] {
            let branch = ends([2.0, edge_at(&c, x) as f64, x, 0.0, 0.0], free(x + 600.0, -y * 400.0));
            assert_eq!(c.add_route(&branch, &[], 1, false), 0, "{}", c.issues());
        }
        // the edit lists the station though two junctions stand between it and the crossover
        let listed = |c: &mut TrackApi| { let t = c.take_touched(); t.get(1 + t[0] as usize..).is_some_and(|nodes| nodes.contains(&s)) };
        listed(&mut c);
        draw_xo(&mut c, 2470.0, -y, 2590.0, y);
        assert!(listed(&mut c), "drawn");
        assert_eq!((c.undo(), listed(&mut c), c.redo(), listed(&mut c)), (0, true, 0, true), "undone, redone");
        c.set_cash(1e6);
        let l = c.new_line_id();
        assert_eq!(c.set_line_with_trains(l, &[w, s], 4, 2, 0, 0, 0, "L".into()), 0, "{}", c.issues());
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        c.settle_owed();
        let (net, line) = (&c.w.net, &c.w.svc.lines[l as usize]);
        let used: Vec<_> = line.runs.iter().flat_map(|r| &r.segs).filter_map(|&d| net.entry_track(net.d_path_entry(d))).collect();
        let on_double = net.node_compiled(s).ends.iter().find(|x| net.track(x.track).piece != single && x.leave).unwrap().track;
        assert!(line.running && used.contains(&on_double), "{used:?}");
        assert_eq!(net.unusable_ends(s).iter().map(|x| net.track(net.node_compiled(s).ends[x.0].track).piece).collect::<Vec<_>>(), [single]);
        assert!(c.unusable_at(s)[0] > 3099.0, "on the single, past the platform");
    }

    // T-8401: a station built between a crossover and the station takes the trains that turned there: the edit lists the
    // station both ways, whichever way the double was drawn.
    for (from, to) in [(0.0, 3000.0), (3000.0, 0.0)] {
        let mut c = api();
        assert_eq!(c.add_route(&ends(free(from, 0.0), free(to, 0.0)), &[], 2, false), 0, "{}", c.issues());
        let (host, s) = (c.route_pieces[0], node_near(&c, 3000.0, 0.0));
        // the track that leads away, which runs east
        let (out, at) = if from == 0.0 { (0.0, 3000.0) } else { (1.0, 0.0) };
        c.set_route_ways(&[1]);
        c.set_route_pick(&[host as f64, out, at, -1.0, 0.0, 0.0]);
        assert_eq!(c.add_route(&ends(at_node(&c, s), free(6000.0, 2.0)), &[], 1, false), 0, "{}", c.issues());
        c.set_route_ways(&[]);
        old_node_station(&mut c, s, 200, "S");
        let _ = c.take_touched();
        draw_xo(&mut c, 2370.0, -2.0, 2490.0, 2.0);
        // how many tracks have the mark there, and whether the last edit listed the station
        let marked = |c: &mut TrackApi| {
            let t = c.take_touched();
            (c.w.net.unusable_ends(s).len(), t.get(1 + t[0] as usize..).is_some_and(|nodes| nodes.contains(&s)))
        };
        assert_eq!(marked(&mut c), (1, true), "trains turn there");
        assert_eq!(c.add_station(3, edge_at(&c, 2700.0), 2700.0, 0.0, 100, "Q".into()), 0, "{}", c.issues());
        assert_eq!(marked(&mut c), (2, true), "built");
        let q = node_near(&c, 2700.0, 0.0);
        assert_eq!((c.remove_station(q), marked(&mut c)), (0, (1, true)), "removed");
        assert_eq!((c.undo(), marked(&mut c)), (0, (2, true)), "undone");
    }

    // T-8401: the same away from stations: two one-way singles, two crossovers between them, the second one way. The station
    // takes the turn that train made past it, and with it the mark at that crossover's joint.
    let mut c = api();
    for (y, way) in [(-2.0, 2), (2.0, 1)] {
        c.set_route_ways(&[way]);
        assert_eq!(c.add_route(&ends(free(3000.0, y), free(0.0, y)), &[], 1, false), 0, "{}", c.issues());
    }
    c.set_route_ways(&[]);
    for (on, x, y) in [([0.0, 1.0], 1620.0, -2.0), ([1.0, 0.0], 2450.0, 2.0)] {
        c.set_route_join(&[x, y, x + 120.0, -y]);
        assert_eq!(c.add_route(&[[2.0, on[0], x, y, 0.0], [2.0, on[1], x + 120.0, -y, 0.0]].concat(), &[], 1, false), 0, "{}", c.issues());
    }
    c.set_route_join(&[]);
    assert_eq!(c.set_edges_oneway(&[c.route_pieces[0]], &[1]), 0, "{}", c.issues());
    let marks = |c: &TrackApi| (0..c.w.net.node_count() as u32).filter(|&n| c.w.net.node_unusable(n) != 0).collect::<Vec<u32>>();
    let (_, was) = (c.take_touched(), marks(&c));
    // (piece 5 is the north single between the crossovers)
    assert_eq!(c.add_station(3, 5, 2340.0, 0.0, 100, "Q".into()), 0, "{}", c.issues());
    let t = c.take_touched();
    assert!(was.len() == 1 && marks(&c).is_empty() && t[1 + t[0] as usize..].contains(&was[0]), "{was:?} {t:?}");

    // A single laid as a merge onto the track that carries on past the double, from the double's other rail, which runs the
    // other way: drawn from that rail or to it, it joins there.
    for to in [false, true] {
        let mut c = api();
        assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
        let (host, j) = (c.route_pieces[0], node_near(&c, 1000.0, 0.0));
        // eastbound trains keep to slot 1
        let (loose, len) = (usize::from(to), c.w.net.edge_len[host as usize]);
        let on = c.w.net.rail(host, c.w.net.edge_recs[host as usize].recs()[1 - loose].key).point(len);
        c.set_route_join(&[on[0], on[1], f64::NAN, f64::NAN]);
        assert_eq!(c.add_route(&ends(at_node(&c, j), free(3000.0, on[1])), &[], 1, false), 0, "{}", c.issues());
        c.set_route_join(&[]);
        let onto = [2.0, c.route_pieces[0] as f64, 1200.0, on[1], 0.0];
        let (none, pick) = ([-1.0, 0.0, 0.0], [host as f64, loose as f64, len]);
        let (s_ends, picks) = if to { ([onto, at_node(&c, j)], [none, pick]) } else { ([at_node(&c, j), onto], [pick, none]) };
        c.set_route_ways(&[1]);
        c.set_route_pick(&picks.concat());
        assert_eq!(c.add_route(&s_ends.concat(), &[], 1, false), 0, "to {to}: {}", c.issues());
        let merge = c.route_pieces[0];
        assert!(c.w.net.host_run(merge).is_some_and(|r| r.tail), "to {to}: laid as a merge");
        let joined = c.w.net.linked_ends(merge << 1 | u32::from(to), 0);
        assert!(joined.iter().any(|&(o, sl)| o >> 1 == host && sl == loose) && joined.iter().all(|&(o, sl)| o >> 1 != host || sl == loose), "to {to}: on the picked rail: {joined:?}");
    }
}

#[test]
fn t7227_undo_auto_x_keeps_other_blueprint_node() {
    let (mut a, e, stops) = built_terminal_corridor(4000.0);
    // Blueprint branch near e's a end (x = 2600 on 2000..4000), and one drawn crossover leg near e's b end.
    let br = [2.0, e as f64, 2600.0, 0.0, 0.0, 0.0, 0.0, 2200.0, 500.0, 0.0];
    assert_eq!(a.add_route(&br, &[], 2, false), 0, "{}", a.issues());
    let (drawn, _) = draw_crossover(&mut a, e, [1400.0, 1550.0], [0, 1]);
    let host = |a: &TrackApi| (a.w.net.edge_recs[e as usize].blueprint_nodes().len(), a.w.net.edge_len[e as usize]);
    let before = host(&a);
    assert_eq!(before.0, 3, "branch + 2 crossover blueprint nodes");
    a.settle_owed();
    let save_before = a.save();

    // Add a line so the game lays the X, then undo and redo.
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(host(&a), before, "the X leaves all 3 junctions planned");
    let save_after_line = a.save();
    assert_eq!(a.undo(), 0, "{}", a.issues());
    a.settle_owed();

    assert!(a.w.net.edge_ok(e), "undo must keep host piece whole");
    assert_eq!(a.w.net.edge_recs[e as usize].blueprint_nodes().len(), 3, "undo must restore all 3 blueprint nodes");
    assert_eq!(a.save(), save_before, "undo must restore the exact save");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.save(), save_after_line, "redo must restore the exact line + X save");

    // Dropping the game's leg takes that leg alone.
    assert_eq!(crossovers_sharing(&a, drawn).len(), 2);
    let [(ax, ay), (bx, by)] = [a.w.net.edge_a[drawn as usize], a.w.net.edge_b[drawn as usize]].map(|n| (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]));
    assert_eq!(a.drop_auto_crossover(l, (ax + bx) * 0.5, (ay + by) * 0.5), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(crossovers_sharing(&a, drawn), [drawn], "the drawn leg stays");
    assert_eq!(host(&a), before, "the host is as before");
    t7227_branch_construct_keeps_auto_joins();
}

/// Two-way track, `width` side by side to 2000 and single from there to 8000, and a line over it all.
fn wide_to_single(width: u8) -> (TrackApi, u32, u32) {
    use crate::track::wasm::test_util::{api_rich, scenes};
    let scenes::Chain { mut a, nodes, stations, .. } = scenes::chain_with_tracks(api_rich(), [width, 1, 1, 1], None);
    a.set_route_join(&[]);
    let wide = scenes::piece_near(&a, 1000.0, 0.0);
    for slot in 0..width {
        assert_eq!(a.set_tracks_way(&[wide], &[slot], &[3]), 0, "{}", a.issues());
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stations, 4, 2, 2, 0, 0xd7263d, "Line".into()), 0, "{}", a.issues());
    (a, nodes[1], l)
}

fn build(a: &mut TrackApi) {
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    a.take_settled_running();
}

/// A single from track `slot` of `wide_to_single`'s wide piece at `joint` to `to` on the tail.
fn merge(a: &mut TrackApi, joint: u32, slot: usize, to: [f64; 5]) -> u32 {
    use crate::track::wasm::test_util::scenes;
    let (wide, tail) = (scenes::piece_near(a, 1900.0, 0.0), scenes::piece_near(a, 2400.0, 0.0));
    let len = a.w.net.edge_len[wide as usize];
    let route = ends(at_node(a, joint), to);
    let pick = [wide as f64, slot as f64, len, tail as f64, 0.0, 400.0];
    a.set_route_pick(&pick);
    let hover = a.preview_route(&route, &[], 1, false);
    assert_eq!(hover[0], 1.0, "{}", a.issues());
    let before = a.blueprint_cost();
    a.set_route_pick(&pick);
    assert_eq!(a.add_route(&route, &[], 1, false), 0, "{}", a.issues());
    assert!((a.blueprint_cost() - before - hover[1]).abs() < 1e-6, "hover price is the click's (R36)");
    let single = a.route_pieces[0];
    assert!(a.w.net.host_run(single).is_some_and(|r| r.tail), "read as a merge");
    single
}

fn on_tail(a: &TrackApi) -> [f64; 5] {
    [2.0, crate::track::wasm::test_util::scenes::piece_near(a, 2400.0, 0.0) as f64, 2400.0, 0.0, 0.0]
}

/// The track of a two-wide `wide_to_single` that doesn't carry on into the tail.
fn free_slot(a: &TrackApi, joint: u32) -> usize {
    let net = &a.w.net;
    let end = |x: f64| {
        let e = crate::track::wasm::test_util::scenes::piece_near(a, x, 0.0);
        e << 1 | u32::from(net.edge_b[e as usize] == joint)
    };
    1 - net.linked_slot(end(2400.0), 0, end(1900.0)).expect("the tail carries on one track")
}

#[test]
fn t7422_a_joint_keeps_planned_junctions_planned() {
    use crate::track::tracks::Join;
    use crate::track::wasm::test_util::{lay_piece, node_near, scenes};

    for other in [false, true] {
        // 1. A crossover from the joint at 3000 onto a double a line runs on.
        let (mut a, l) = running_terminal_corridor();
        let (joint, e) = (node_near(&a, 3000.0, 0.0), edge_under(&a, 4500.0, 0.0));
        let branch = |a: &mut TrackApi, e: u32, x: f64| {
            let route = ends([2.0, e as f64, x, 0.0, 0.0], free(x + 1000.0, -1000.0));
            assert_eq!(a.add_route(&route, &[], 2, false), 0, "{}", a.issues());
        };
        if other {
            branch(&mut a, e, 4000.0);
        }
        let len = a.w.net.edge_len[e as usize];
        let mid = a.w.net.project(e, 3150.0, 0.0).0;
        a.set_route_pick(&[e as f64, 0.0, 0.0, e as f64, 1.0, mid]);
        assert_eq!(a.add_route(&ends(at_node(&a, joint), [2.0, e as f64, 3150.0, 0.0, 0.0]), &[], 1, false), 0, "{}", a.issues());
        let xo = a.route_pieces[0];
        assert!(a.w.net.crossover(xo).is_some());
        assert_eq!(a.w.net.edge_recs[e as usize].blueprint_nodes().len(), 1 + usize::from(other), "other={other}: planned junctions stay planned");
        assert_eq!(a.w.net.edge_len[e as usize], len, "other={other}: the host stays whole");
        assert!(!a.owes_trains(), "other={other}: a crossover from a joint owes no train work");
        assert_eq!(a.construct(&[xo], &[]), 0, "{}", a.issues());
        a.settle_owed();
        assert!(a.w.net.crossover(xo).is_some() && a.w.svc.lines[l as usize].running);
        let ends_at = |a: &TrackApi| [a.w.net.edge_a[xo as usize], a.w.net.edge_b[xo as usize]].map(|n| a.w.net.blueprint_host(n).is_none());
        assert_eq!(ends_at(&a), [true; 2], "other={other}: built, its junctions are real");
        assert_eq!(a.w.net.dedges.bp_hosts.len(), usize::from(other), "other={other}: the branch's junction is still planned");

        // 2. A merge from a loose end of a running double.
        let (mut b, joint, _) = wide_to_single(2);
        build(&mut b);
        let slot = free_slot(&b, joint);
        let wide = scenes::piece_near(&b, 1900.0, 0.0);
        let w = usize::from(b.w.net.edge_b[wide as usize] == joint);
        let mut d = b.w.net.edge_data(wide).unwrap();
        d.tracks.recs_mut()[slot].join[w] = Join::Loose;
        assert_eq!(b.run_answered(lay_piece(&b.w.net, wide, d)), 0, "{}", b.issues());
        b.settle_owed();
        if other {
            branch(&mut b, wide, 1000.0);
        }
        let to = on_tail(&b);
        merge(&mut b, joint, slot, to);
        assert_ne!(b.w.net.edge_recs[wide as usize].recs()[slot].join[w], Join::Loose, "the merge joins the loose end");
        assert_eq!(b.w.net.edge_recs[wide as usize].blueprint_nodes().len(), usize::from(other), "other={other}: the double stays whole");
        assert!(!b.owes_trains(), "other={other}: a merge onto a loose end owes no train work");
    }

    // 3. Taking away a move trains make at the joint still owes train work.
    let (mut c, _) = running_terminal_corridor();
    let e = edge_under(&c, 4500.0, 0.0);
    let w = usize::from(c.w.net.edge_b[e as usize] == node_near(&c, 3000.0, 0.0));
    let mut d = c.w.net.edge_data(e).unwrap();
    d.tracks.recs_mut()[0].join[w] = Join::Loose;
    assert_eq!(c.run_answered(lay_piece(&c.w.net, e, d)), 0, "{}", c.issues());
    assert!(c.owes_trains(), "a join trains run through is a change to built track");
}

#[test]
fn t7228_merge_and_flyover_on_a_running_line_owe_nothing() {
    use crate::track::net::{path_dir, path_key};
    use crate::track::wasm::test_util::scenes;

    let setup = wide_to_single;

    // 1. A merge onto the running line's single track, against one drawn while all of it was a blueprint.
    let ((mut a, joint, l), (mut twin, joint_t, l_t)) = (setup(2), setup(2));
    assert_eq!((joint, l), (joint_t, l_t));
    build(&mut a);
    let slot = free_slot(&a, joint);
    assert_eq!(slot, free_slot(&twin, joint));
    let tail = scenes::piece_near(&a, 2400.0, 0.0);
    let to = on_tail(&a);
    let single = merge(&mut a, joint, slot, to);
    assert!(!a.owes_trains(), "a merge onto a running line's track owes no train work");
    assert_eq!(a.w.net.edge_recs[tail as usize].blueprint_nodes().len(), 1, "the tail stays whole");
    let to = on_tail(&twin);
    let single_t = merge(&mut twin, joint, slot, to);
    for api in [&mut a, &mut twin] {
        build(api);
        assert!(api.w.svc.lines[l as usize].running);
    }
    assert!((a.cash() - twin.cash()).abs() < 1e-6, "{} vs {}", a.cash(), twin.cash());
    let rail = |api: &TrackApi, e: u32| {
        let r = api.w.net.rail(e, api.w.net.edge_recs[e as usize].recs()[0].key);
        [0.0, 0.25, 0.5, 0.75, 1.0].map(|u| r.point(u * api.w.net.edge_len[e as usize]).map(|v| (v * 1000.0).round() as i64))
    };
    assert_eq!(rail(&a, single), rail(&twin, single_t));
    let routes = |api: &TrackApi| {
        let net = &api.w.net;
        let path = net.line_path(l);
        [path.to_vec(), net.return_path(net.line_stops(l), path, net.back_path(l).as_deref())].map(|v| {
            v.into_iter().map(|p| {
                let (x, y) = net.path_nodes(p);
                let pos = |n: u32| (net.node_x[n as usize], net.node_y[n as usize]);
                (pos(x), pos(y), path_key(p), path_dir(p), net.entry_time(p))
            }).collect::<Vec<_>>()
        })
    };
    assert_eq!(routes(&a), routes(&twin));
    assert_eq!(a.line_summary(l), twin.line_summary(l));
    for (run, other) in a.w.svc.lines[l as usize].runs.iter().zip(&twin.w.svc.lines[l as usize].runs) {
        assert_eq!((&run.node_s, &run.stop_s, &run.turn), (&other.node_s, &other.stop_s, &other.turn));
    }
    // A branch drawn on from the merge once it is built joins the tail behind it, the same in both.
    let [met, met_twin] = [(&mut a, single), (&mut twin, single_t)].map(|(api, single)| {
        let net = &api.w.net;
        let at = if net.edge_a[single as usize] == joint { net.edge_b[single as usize] } else { net.edge_a[single as usize] };
        assert_eq!(api.add_route(&ends(at_node(api, at), free(3600.0, -700.0)), &[], 1, false), 0, "{}", api.issues());
        let (net, branch) = (&api.w.net, api.route_pieces[0]);
        let w = u32::from(net.edge_b[branch as usize] == at);
        let mut met: Vec<_> = net.linked_ends(branch << 1 | w, 0).into_iter().map(|(c, slot)| {
            let far = net.end_node(c >> 1, 1 - (c & 1)) as usize;
            (c >> 1 == single, net.node_x[far].round() as i64, slot, net.end_join(c))
        }).collect();
        met.sort_by_key(|m| (m.0, m.1, m.2));
        met
    });
    assert!(met.iter().any(|m| !m.0), "the branch joins the tail: {met:?}");
    assert_eq!(met, met_twin);

    // 2. A second merge clicked on the first one's blueprint node shares it; deleting both gives back the host.
    let (mut b, joint, _) = setup(3);
    build(&mut b);
    let tail = scenes::piece_near(&b, 2400.0, 0.0);
    let to = on_tail(&b);
    let first = merge(&mut b, joint, 0, to);
    let node = b.w.net.edge_recs[tail as usize].blueprint_nodes()[0].node;
    let to = at_node(&b, node);
    let second = merge(&mut b, joint, 2, to);
    assert!(!b.owes_trains());
    assert_eq!(b.w.net.edge_recs[tail as usize].blueprint_nodes().len(), 1, "one node for both merges");
    let save = b.save();
    for e in [second, first] {
        assert_eq!(b.delete_edge(e), 0, "{}", b.issues());
    }
    assert!(!b.owes_trains());
    assert!(b.w.net.edge_recs[tail as usize].blueprint_nodes().is_empty());
    assert_eq!((b.undo(), b.undo()), (0, 0), "{}", b.issues());
    assert_eq!(b.save(), save, "undo puts both merges back");
    build(&mut b);

    // 3. A flyover drawn off a running double.
    let (mut f, _) = line_and_blueprint();
    let e = edge_under(&f, 1000.0, 0.0);
    f.set_route_ramp(true);
    assert_eq!(f.add_route(&ends([2.0, e as f64, 1000.0, 0.0, 0.0], free(3500.0, -1500.0)), &[], 2, true), 0, "{}", f.issues());
    assert_eq!(f.route_flyovers_flat(), 0, "laid as a flyover");
    assert!(!f.owes_trains(), "a flyover off a running line's track owes no train work");
    assert!(!f.w.net.edge_recs[e as usize].blueprint_nodes().is_empty(), "the double stays whole");
}
