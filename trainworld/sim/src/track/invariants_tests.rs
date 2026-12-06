//! T-5477: the runtime invariants pass on valid networks and catch each break put in by hand.

use super::invariants::{self, EditProbe, NONE};
use super::net::{Issue, PathEntry};
use super::wasm::TrackApi;
use super::world::Op;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a
}

/// A `tracks`-track corridor with stations at `xs` (m) and a line through them; the api, the line and its stations.
fn corridor_line(tracks: u8, xs: &[f64], exact: bool) -> (TrackApi, u32, Vec<u32>) {
    let mut t = api();
    let end = xs.last().unwrap() + 600.0;
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, end, 0.0, 0.0], &[], tracks, false), 0, "{}", t.issue_text());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    let mut st = vec![];
    for (i, &x) in xs.iter().enumerate() {
        let name = format!("S{i}");
        assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.clone(), 0, tracks, x, 0.0), 0, "{}", t.issue_text());
        st.push((0..t.w.net.node_count() as u32).find(|&n| t.w.net.is_station(n) && t.w.net.station_name(n) == name).unwrap());
    }
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", t.issue_text());
    if exact {
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    }
    (t, l, st)
}

fn kinds(json: &str) -> Vec<String> {
    json.split(r#""inv":""#).skip(1).map(|s| s[..2].to_string()).collect()
}

#[test]
fn valid_lines_break_nothing() {
    for (tracks, exact) in [(2, false), (2, true), (4, false), (4, true)] {
        let (t, l, _) = corridor_line(tracks, &[500.0, 1500.0, 2500.0], exact);
        assert!(t.w.net.invariant_line(l));
        let back = t.w.net.back_path(l).expect("a way back");
        assert!(t.w.net.runs_join(t.w.net.line_path(l), &back), "{tracks} tracks, exact {exact}");
        assert_eq!(t.w.net.line_breaks(l), vec![], "{tracks} tracks, exact {exact}");
        assert_eq!(t.invariant_lines(), vec![l]);
        assert_eq!(t.check_invariants_lines(&[l]), "", "{tracks} tracks, exact {exact}");
    }
}

/// I1: run 0 with a step left out no longer closes, and says which step.
#[test]
fn i1_catches_a_gap_in_the_cycle() {
    let (mut t, l, _) = corridor_line(2, &[500.0, 1500.0, 2500.0], false);
    let net = &t.w.net;
    let path = net.line_path(l).to_vec();
    let back = net.back_path(l).expect("a way back");
    assert_eq!(net.cycle_gap(&[&path, &back]), None);
    assert!(path.len() >= 3, "{path:?}");
    let cut: Vec<PathEntry> = path.iter().enumerate().filter(|&(i, _)| i != 1).map(|(_, &p)| p).collect();
    assert_eq!(net.cycle_gap(&[&cut, &back]), Some(0), "entry 0 no longer meets entry 2");
    assert!(net.cycle_gap(&[&path]).is_some(), "run 0 alone does not wrap onto itself");

    let mut d = t.w.net.line_data(l).unwrap();
    d.path = cut;
    t.w.net.set_line(l, Some(d)).unwrap();
    let b = t.w.net.line_breaks(l);
    assert!(b.iter().any(|b| b.inv == "I1" && b.line == l && b.node != NONE), "{b:?}");
    assert_eq!(kinds(&t.check_invariants_lines(&[l])).first().map(String::as_str), Some("I1"));
}

/// I2: run 0's stops out of order stand nowhere the path does.
#[test]
fn i2_catches_a_stop_where_no_train_stands() {
    let (mut t, l, st) = corridor_line(2, &[500.0, 1500.0, 2500.0], true);
    let mut d = t.w.net.line_data(l).unwrap();
    d.runs[0].swap(1, 2);
    t.w.net.set_line(l, Some(d)).unwrap();
    let b = t.w.net.line_breaks(l);
    let i2: Vec<_> = b.iter().filter(|b| b.inv == "I2").collect();
    assert!(!i2.is_empty() && i2.iter().all(|b| b.line == l && st.contains(&b.node)), "{b:?}");
    let json = t.check_invariants_lines(&[l]);
    assert!(json.contains(r#""inv":"I2""#) && json.contains(r#""name":"L""#), "{json}");

    // a side the train does not arrive on
    let (mut t, l, _) = corridor_line(2, &[500.0, 1500.0, 2500.0], true);
    let mut d = t.w.net.line_data(l).unwrap();
    let s = &mut d.runs[0][1];
    assert!(s.side < 2, "{s:?}");
    s.side = 1 - s.side;
    s.pin = super::runs::Pin::Pinned;
    t.w.net.set_line(l, Some(d)).unwrap();
    assert!(t.w.net.line_breaks(l).iter().any(|b| b.inv == "I2"), "{:?}", t.w.net.line_breaks(l));
}

/// I0: a dead derived id read answers nothing and is noted once.
#[test]
fn i0_notes_a_dead_derived_id() {
    let (t, l, _) = corridor_line(2, &[500.0, 1500.0], false);
    let _ = invariants::take_noted();
    let net = &t.w.net;
    let dead = net.track_id_count() as u32 + 5;
    assert!(!net.d_live(dead));
    assert_eq!(net.d_window(dead), (0.0, 0.0, true));
    assert_eq!(net.d_time(dead), 0.0);
    let (b, dropped) = invariants::take_noted();
    assert_eq!((b.len(), dropped), (1, 0), "{b:?}");
    assert_eq!(b[0].inv, "I0");
    // live ones note nothing
    for &p in net.line_path(l) {
        let _ = net.entry_len(p);
    }
    assert_eq!(invariants::take_noted().0, vec![]);
}

/// I3 and I4 stay quiet on real edits and their previews with the checks on: a track added beside, a crossover, a
/// station split.
#[test]
fn i3_i4_quiet_on_valid_edits() {
    invariants::set_on(true);
    let (mut t, l, _) = corridor_line(2, &[500.0, 2500.0], false);
    let _ = invariants::take_noted();
    let e = (0..t.w.net.edge_count() as u32).filter(|&e| t.w.net.edge_ok(e)).max_by(|&a, &b| t.w.net.edge_len[a as usize].total_cmp(&t.w.net.edge_len[b as usize])).unwrap();
    let _ = t.preview_add_track(&[e], 1);
    assert_eq!(t.add_track(&[e], 1), 0, "{}", t.issue_text());
    let e = (0..t.w.net.edge_count() as u32).filter(|&e| t.w.net.edge_ok(e)).max_by(|&a, &b| t.w.net.edge_len[a as usize].total_cmp(&t.w.net.edge_len[b as usize])).unwrap();
    assert_eq!(t.add_station_as(3, e, 1500.0, 0.0, 120, "M".into(), 0, 3, 1500.0, 0.0), 0, "{}", t.issue_text());
    let json = t.check_invariants_lines(&[l]);
    invariants::set_on(false);
    assert_eq!(json, "");
}

/// I3: the rails of a piece laid again with another track count are not where they were.
#[test]
fn i3_catches_moved_rails() {
    let (two, _, _) = corridor_line(2, &[500.0], false);
    let (three, _, _) = corridor_line(3, &[500.0], false);
    let e = (0..two.w.net.edge_count() as u32).find(|&e| two.w.net.edge_ok(e)).unwrap();
    assert_eq!(two.w.net.edge_vert(e), three.w.net.edge_vert(e), "laid alike");
    invariants::set_on(true);
    let _ = invariants::take_noted();
    let p = EditProbe::before(&two.w.net, &Op::Edge { id: e, data: None }, false, (0, 0)).unwrap();
    p.after(&two.w.net, &Ok::<(), Vec<Issue>>(()), &[e]);
    assert_eq!(invariants::take_noted().0, vec![], "nothing moved");
    let p = EditProbe::before(&two.w.net, &Op::Edge { id: e, data: None }, false, (0, 0)).unwrap();
    p.after(&three.w.net, &Ok::<(), Vec<Issue>>(()), &[e]);
    let (b, _) = invariants::take_noted();
    invariants::set_on(false);
    assert!(b.len() == 1 && b[0].inv == "I3" && b[0].detail.contains(&format!("piece {e}")), "{b:?}");
}

/// I4: an edit refused where its preview went ahead (or the other way, or for other kinds) on the same world.
#[test]
fn i4_catches_preview_and_edit_apart() {
    let (t, _, _) = corridor_line(2, &[500.0], false);
    let net = &t.w.net;
    let op = Op::Link { pair: [1, 2], on: true };
    let ok = Ok::<(), Vec<Issue>>(());
    let refused = Err::<(), Vec<Issue>>(vec![Issue::BridgeNoRoom]);
    invariants::set_on(true);
    let _ = invariants::take_noted();
    let run = |trial: bool, rev: (usize, usize), r: &Result<(), Vec<Issue>>| EditProbe::before(net, &op, trial, rev).unwrap().after(net, r, &[]);
    run(true, (3, 0), &refused);
    run(false, (3, 0), &refused);
    run(true, (3, 0), &ok);
    run(false, (4, 0), &refused); // (another world: not compared)
    run(true, (4, 0), &ok);
    run(false, (4, 0), &ok);
    assert_eq!(invariants::take_noted().0, vec![]);
    run(true, (4, 0), &ok);
    run(false, (4, 0), &refused);
    let (b, _) = invariants::take_noted();
    invariants::set_on(false);
    assert!(b.len() == 1 && b[0].inv == "I4" && b[0].detail == "preview went ahead, edit refused BridgeNoRoom", "{b:?}");
}

/// Off (a published build), an edit keeps nothing for I3 or I4.
#[test]
fn off_keeps_nothing() {
    let (t, _, _) = corridor_line(2, &[500.0], false);
    invariants::set_on(false);
    assert!(EditProbe::before(&t.w.net, &Op::Link { pair: [1, 2], on: true }, true, (0, 0)).is_none());
}

/// I1 on a double-track line that turns on crossovers laid past each end: the cycle closes through them, nothing breaks.
#[test]
fn i1_quiet_on_crossover_turnbacks() {
    let mut t = api();
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2700.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issue_text());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    let mut st = vec![];
    for (i, x) in [500.0, 1500.0, 2500.0].into_iter().enumerate() {
        let name = format!("S{i}");
        assert_eq!(t.add_station_as(3, e, x, 0.0, 120, name.clone(), 0, 2, x, 0.0), 0, "{}", t.issue_text());
        st.push((0..t.w.net.node_count() as u32).find(|&n| t.w.net.is_station(n) && t.w.net.station_name(n) == name).unwrap());
    }
    t.lay_test_crossover(e, [2580.0, 2650.0]);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 1, 30.0, 180.0, 0, 0, "X".into()), 0, "{}", t.issue_text());
    assert_ne!(t.w.net.leave_side(t.w.net.back_path(l).unwrap()[0]), t.w.net.arrive_side(*t.w.net.line_path(l).last().unwrap()), "turns on the crossover past S2, not in place");
    let back = t.w.net.back_path(l).expect("a way back");
    assert!(t.w.net.runs_join(t.w.net.line_path(l), &back));
    assert_eq!(t.w.net.cycle_gap(&[t.w.net.line_path(l), &back]), None);
    assert_eq!(t.w.net.line_breaks(l), vec![]);
}

/// T-5526 (I1, R1, R9, R13): `runs_join` and `cycle_gap` reject parallel-track jumps without a crossover and
/// non-contiguous same-piece teleports, while accepting valid same-track continuations across anchor cuts.
#[test]
fn i1_rejects_parallel_track_jump_and_teleport() {
    use super::net::{entry_part, path_dir, path_edge, path_key, path_part};
    let (t, l, _) = corridor_line(4, &[500.0, 1500.0, 2500.0], false);
    let net = &t.w.net;
    let path = net.line_path(l);
    let back = net.back_path(l).expect("a way back");
    // Find two consecutive entries on the same piece & dir across an anchor cut (same track key)
    let cut_i = (0..path.len() - 1)
        .find(|&i| path_edge(path[i]) == path_edge(path[i + 1]) && path_dir(path[i]) == path_dir(path[i + 1]))
        .expect("a cut continuation on the 4-track corridor");
    let (a, b) = (path[cut_i], path[cut_i + 1]);
    assert_eq!(path_key(a), path_key(b));
    assert_eq!(net.path_nodes(a).1, net.path_nodes(b).0);
    assert!(net.steps_on(a, b), "same-track continuation across anchor cut is valid");
    assert_eq!(net.cycle_gap(&[path, &back]), None);
    assert!(net.runs_join(path, &back));

    // Find another track key on the same piece running the same direction
    let e = path_edge(a);
    let d = path_dir(a);
    let other_key = (0..net.edge_tracks[e as usize])
        .find(|&k| k != path_key(a) && net.entry_d(entry_part(e, k, path_part(b), d)).is_some())
        .expect("a parallel same-direction track on the 4-track piece");
    let jump_b = entry_part(e, other_key, path_part(b), d);
    assert_eq!(net.path_nodes(a).1, net.path_nodes(jump_b).0, "contiguous at anchor node");
    assert!(!net.steps_on(a, jump_b), "parallel jump without crossover must be rejected");
    assert!(!net.runs_join(&[a], &[jump_b]), "runs_join rejects parallel jump");
    let mut jumped = path.to_vec();
    jumped[cut_i + 1] = jump_b;
    assert_eq!(net.cycle_gap(&[&jumped, &back]), Some(cut_i), "cycle_gap catches parallel jump");

    // Non-contiguous same-entry teleport on the same piece, key, and dir
    assert_ne!(net.path_nodes(a).1, net.path_nodes(a).0);
    assert!(!net.runs_join(&[a], &[a]), "runs_join rejects non-contiguous same-entry teleport");
    assert_eq!(net.cycle_gap(&[&[a]]), Some(0), "cycle_gap rejects non-contiguous same-entry teleport");
}

/// I1 on a double-track circle run both ways: each run is a lap of its own, not one cycle joined to the other.
#[test]
fn i1_quiet_on_a_circle_both_ways() {
    let (mut w, ns) = super::tests::ring_fixture();
    let mut stops = ns.clone();
    stops.push(ns[0]);
    let l = super::tests::headway_line(&mut w, &stops, [12.0, 6.0, 3.0]);
    let net = &w.net;
    assert!(net.invariant_line(l));
    assert!(super::runs::exact_closed(&net.line_runs(l)[0]), "a circle");
    let back = net.back_path(l).expect("a way back");
    assert!(!back.is_empty());
    assert!(net.cycle_gap(&[net.line_path(l), &back]).is_some(), "joined end to end the two laps do not meet");
    let b = net.line_breaks(l);
    assert!(b.iter().all(|b| b.inv != "I1"), "{b:?}");
}

/// I1: a path naming a dead or never-made piece is a break, not a panic.
#[test]
fn i1_catches_a_dead_piece_in_a_path() {
    let (mut t, l, _) = corridor_line(2, &[500.0, 1500.0, 2500.0], false);
    // (the store alone: an edit would mend or break the line)
    let dead = super::net::path_edge(t.w.net.line_path(l)[1]);
    t.w.net.set_edge(dead, None).unwrap();
    assert!(t.w.net.invariant_line(l));
    let b = t.w.net.line_breaks(l);
    assert!(b.len() == 1 && b[0].inv == "I1" && b[0].detail.contains(&format!("dead piece {dead}")), "{b:?}");
}

/// I3: a split whose batch also drops or downgrades one of its parts (`wasm/rebuild.rs`) moved those rails on purpose.
#[test]
fn i3_quiet_on_split_then_delete_or_downgrade() {
    for downgrade in [false, true] {
        let mut t = api();
        assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issue_text());
        let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
        let (node, new_edge) = (t.w.net.alloc_node(), t.w.net.alloc_edge());
        let split = Op::Split { edge: e, s: t.w.net.edge_len[e as usize] / 2.0, node, new_edge };
        // (the part's data as one track, from the piece it is cut from before the split, from itself after)
        let then = |net: &super::net::Network, from: u32| match net.edge_data(from).filter(|_| downgrade) {
            Some(mut d) => {
                d.tracks = super::tracks::Tracks::new(1);
                Op::Edge { id: new_edge, data: Some(d) }
            }
            None => Op::DeleteEdge { id: new_edge },
        };
        invariants::set_on(true);
        let p = EditProbe::before(&t.w.net, &Op::Batch(vec![split.clone(), then(&t.w.net, e)]), false, (0, 0)).unwrap();
        invariants::set_on(false);
        t.w.apply(split).unwrap();
        let op = then(&t.w.net, new_edge);
        t.w.apply(op).unwrap();
        let _ = invariants::take_noted();
        let live: Vec<u32> = (0..t.w.net.edge_count() as u32).filter(|&e| t.w.net.edge_ok(e)).collect();
        p.after(&t.w.net, &Ok::<(), Vec<Issue>>(()), &live);
        let (b, _) = invariants::take_noted();
        assert!(b.iter().all(|b| b.inv != "I3"), "downgrade {downgrade}: {b:?}");
    }
}

/// A middle stretch cut out of one edge is two splits of it; deleting the middle piece must not leave the other
/// split's rails flagged.
#[test]
fn i3_quiet_on_middle_window_split() {
    let mut t = api();
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issue_text());
    let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
    let len = t.w.net.edge_len[e as usize];
    let (n1, e1) = (t.w.net.alloc_node(), t.w.net.alloc_edge());
    let (n2, e2) = (t.w.net.alloc_node(), t.w.net.alloc_edge());
    let s1 = Op::Split { edge: e, s: len / 2.0, node: n1, new_edge: e1 };
    let s2 = Op::Split { edge: e, s: len / 4.0, node: n2, new_edge: e2 };
    invariants::set_on(true);
    let batch = Op::Batch(vec![s1.clone(), s2.clone(), Op::DeleteEdge { id: e2 }]);
    let p = EditProbe::before(&t.w.net, &batch, false, (0, 0)).unwrap();
    invariants::set_on(false);
    t.w.apply(s1).unwrap();
    t.w.apply(s2).unwrap();
    t.w.apply(Op::DeleteEdge { id: e2 }).unwrap();
    let _ = invariants::take_noted();
    let live: Vec<u32> = (0..t.w.net.edge_count() as u32).filter(|&e| t.w.net.edge_ok(e)).collect();
    p.after(&t.w.net, &Ok::<(), Vec<Issue>>(()), &live);
    let (b, _) = invariants::take_noted();
    assert!(b.iter().all(|b| b.inv != "I3"), "{b:?}");
}

/// I1 and I2 on every line of a synthetic network, timed a line at a time (target under 1 ms each in release).
/// Until T-5414 lands, `bench::synth` lays no crossovers at its double-track termini and its lines turn in place, so
/// every one breaks I1 at its wrap (as un-mended pre-v0.5 saves do): this test times them and does not judge them.
#[test]
fn synthetic_network_lines_hold_and_time() {
    let w = super::world::TrackWorld::new(super::bench::synth(300.0, 120, 24, 7));
    let lines: Vec<u32> = (0..w.net.line_count() as u32).filter(|&l| w.net.invariant_line(l)).collect();
    assert!(!lines.is_empty());
    let t0 = super::bench::now_ms();
    let breaks: Vec<_> = lines.iter().flat_map(|&l| w.net.line_breaks(l)).collect();
    let ms = (super::bench::now_ms() - t0) / lines.len() as f64;
    eprintln!("T-5477: {} lines, {ms:.3} ms a line", lines.len());
    eprintln!("T-5477: {} breaks", breaks.len());
}
