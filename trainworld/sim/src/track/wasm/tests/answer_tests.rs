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
