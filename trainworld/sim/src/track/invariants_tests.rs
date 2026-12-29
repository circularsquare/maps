//! T-5477: the runtime invariants pass on valid networks and catch each break put in by hand.

use crate::track::wasm::test_util::from_old_save;
use super::geom::Lv;
use super::heights::LaidRamp;
use super::invariants::{self, EditProbe, NONE};
use super::net::{Issue, NodeData, PathEntry};
use super::wasm::test_util::{api_rich as api, lay_piece, scenes};
use super::wasm::TrackApi;
use super::world::{Dirty, Op, TrackWorld};

thread_local! {
    static COLLECTED: std::cell::RefCell<Option<Vec<invariants::Break>>> = const { std::cell::RefCell::new(None) };
}

fn check_breaks(breaks: Vec<invariants::Break>, dropped: u32) {
    assert_eq!(dropped, 0, "incomplete invariant report: {breaks:?}");
    if !breaks.is_empty() {
        COLLECTED.with_borrow_mut(|out| match out {
            Some(out) => out.extend(breaks),
            None => panic!("invariant break: {breaks:?}"),
        });
    }
}

// T-5583: every test edit and every world dropped asserts the rule checks while they are on (`invariants::on`), unless
// the test breaks them on purpose (`allow_invariant_breaks`) or a fixture's raw step (`unchecked`).
impl TrackWorld {
    pub(crate) fn allow_invariant_breaks(&mut self) {
        self.invariants = false;
    }

    pub(crate) fn test_noted_clean(&self) {
        if !invariants::on() {
            return;
        }
        let (breaks, dropped) = invariants::take_noted();
        if !self.invariants {
            return;
        }
        check_breaks(breaks, dropped);
    }

    pub(crate) fn test_lines_clean(&self, dirty: &Dirty) {
        if !invariants::on() || !self.invariants || self.owes() || self.net.cycle_lenient {
            return;
        }
        let mut lines: Vec<u32> = dirty.lines.iter().chain(&dirty.service.rebuilt).copied().collect();
        lines.sort_unstable();
        lines.dedup();
        let breaks: Vec<_> = lines.into_iter().flat_map(|l| self.net.line_breaks(l)).collect();
        check_breaks(breaks, 0);
    }
}

impl TrackApi {
    pub(crate) fn collect_breaks<R>(f: impl FnOnce() -> R) -> (R, Vec<invariants::Break>) {
        assert!(COLLECTED.replace(Some(Vec::new())).is_none());
        let result = f();
        (result, COLLECTED.take().unwrap())
    }

    pub(crate) fn allow_invariant_breaks(&mut self) {
        self.w.allow_invariant_breaks();
    }

    /// A fixture step that lays by a raw `Op` what no player tool can (an old save's shape, a raw relay), or the raw
    /// edits a probe judges by hand: its rule breaks are not the test's, and the checks are back on after it.
    pub(crate) fn unchecked<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.w.test_noted_clean();
        let was = std::mem::replace(&mut self.w.invariants, false);
        let r = f(self);
        self.w.invariants = was;
        r
    }
}

impl Drop for TrackWorld {
    fn drop(&mut self) {
        invariants::forget_preview(self as *const TrackWorld as usize);
        // (a test already failing says why; a second panic here would abort the run)
        if std::thread::panicking() || !invariants::on() {
            return;
        }
        self.test_noted_clean();
        if !self.invariants {
            return;
        }
        if self.owes() || self.net.cycle_lenient {
            return;
        }
        let breaks: Vec<_> = (0..self.net.line_count() as u32).flat_map(|l| self.net.line_breaks(l)).collect();
        check_breaks(breaks, 0);
    }
}

/// The `double_line` scene (2 tracks) or the `four_track` scene's Local line (4): the api, the line and its stations;
/// the line switched to exact stops (a player edit) when `exact`.
fn scene_line(tracks: u8, exact: bool) -> (TrackApi, u32, Vec<u32>) {
    let (mut t, l, st) = match tracks {
        2 => {
            let s = scenes::double_line();
            (s.a, s.line, vec![s.west, s.mid, s.east])
        }
        _ => {
            let s = scenes::four_track();
            (s.a, s.local, vec![s.st_a, s.st_b, s.st_c])
        }
    };
    if exact {
        assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    }
    (t, l, st)
}

#[test]
fn t6439_an_outer_rail_past_30_m_keeps_its_place() {
    use super::wasm::test_util::{at_node, ends, free, node_near};

    let mut a = scenes::straight(13, 2000.0, &[(1000.0, "S")]).a;
    let e = scenes::piece_near(&a, 2000.0, 0.0);
    let net = &a.w.net;
    let (s, _) = net.project(e, 1000.0, 0.0);
    assert!(net.rail(e, 0).off_at(s).own_line_m().abs() > 30.0);
    let end = net.edge_len[e as usize];
    let y = |slot: usize| net.track_pos_at(e, net.edge_recs[e as usize].recs()[slot].key, end).1;
    let join = [2000.0, (y(6) + y(7)) / 2.0, 2600.0, 0.0];
    let route = ends(at_node(&a, node_near(&a, 2000.0, 0.0)), free(2600.0, 0.0));
    a.set_route_join(&join);
    assert_eq!(a.preview_route(&route, &[], 2, false)[0], 1.0, "{}", a.issue_text());
    a.set_route_join(&join);
    assert_eq!(a.add_route(&route, &[], 2, false), 0, "{}", a.issue_text());
}

/// The longest live piece.
fn longest(t: &TrackApi) -> u32 {
    let net = &t.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).max_by(|&a, &b| net.edge_len[a as usize].total_cmp(&net.edge_len[b as usize])).unwrap()
}

fn kinds(json: &str) -> Vec<String> {
    json.split(r#""inv":""#).skip(1).map(|s| s[..2].to_string()).collect()
}

#[test]
fn valid_lines_break_nothing() {
    for (tracks, exact) in [(2, false), (2, true), (4, false), (4, true)] {
        let (t, l, _) = scene_line(tracks, exact);
        assert!(t.w.net.invariant_line(l));
        let back = t.w.net.back_path(l).expect("a way back");
        assert!(t.w.net.runs_gap(false, [t.w.net.line_path(l), &back]).is_none(), "{tracks} tracks, exact {exact}");
        assert_eq!(t.w.net.line_breaks(l), vec![], "{tracks} tracks, exact {exact}");
        assert!(t.invariant_lines().contains(&l));
        assert_eq!(t.check_invariants_lines(&[l]), "", "{tracks} tracks, exact {exact}");
    }
}

/// I1: run 0 with a step left out no longer closes, and says which step.
#[test]
fn i1_catches_a_gap_in_the_cycle() {
    let (mut t, l, _) = scene_line(2, false);
    t.allow_invariant_breaks();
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
    let (mut t, l, st) = scene_line(2, true);
    t.allow_invariant_breaks();
    let mut d = t.w.net.line_data(l).unwrap();
    d.circuit.update_runs(&t.w.net, |runs| runs[0].swap(1, 2));
    t.w.net.set_line(l, Some(d)).unwrap();
    let b = t.w.net.line_breaks(l);
    let i2: Vec<_> = b.iter().filter(|b| b.inv == "I2").collect();
    assert!(!i2.is_empty() && i2.iter().all(|b| b.line == l && st.contains(&b.node)), "{b:?}");
    let json = t.check_invariants_lines(&[l]);
    assert!(json.contains(r#""inv":"I2""#) && json.contains(r#""name":"L""#), "{json}");

    // a side the train does not arrive on
    let (mut t, l, _) = scene_line(2, true);
    t.allow_invariant_breaks();
    let mut d = t.w.net.line_data(l).unwrap();
    d.circuit.change_stop(0, 1, |s| {
        assert!(s.side < 2, "{s:?}");
        s.side = 1 - s.side;
        s.pin = super::runs::Pin::Pinned;
    });
    t.w.net.set_line(l, Some(d)).unwrap();
    assert!(t.w.net.line_breaks(l).iter().any(|b| b.inv == "I2"), "{:?}", t.w.net.line_breaks(l));
}

/// I0: a dead derived id read answers nothing and is noted once.
#[test]
fn i0_notes_a_dead_derived_id() {
    let (t, l, _) = scene_line(2, false);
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
    let (mut t, l, _) = scene_line(2, false);
    let e = longest(&t);
    let _ = t.preview_add_track(&[e], 1);
    assert_eq!(t.add_track(&[e], 1), 0, "{}", t.issue_text());
    let e = scenes::piece_near(&t, 900.0, 0.0);
    assert_eq!(t.w.net.edge_tracks[e as usize], 3);
    assert_eq!(t.add_station_as(3, e, 900.0, 0.0, 120, "M".into(), 0, 3, 900.0, 0.0), 0, "{}", t.issue_text());
    let json = t.check_invariants_lines(&[l]);
    assert_eq!(json, "");
}

/// I3: the rails of a piece laid again with another track count are not where they were.
#[test]
fn i3_catches_moved_rails() {
    // (two worlds laid alike but for the track count, so no scene: a piece's rails as one world has them, read in the other)
    let laid = |tracks: u8| {
        let mut t = api();
        assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1100.0, 0.0, 0.0], &[], tracks, false), 0, "{}", t.issue_text());
        t
    };
    let (two, three) = (laid(2), laid(3));
    let e = (0..two.w.net.edge_count() as u32).find(|&e| two.w.net.edge_ok(e)).unwrap();
    assert_eq!(two.w.net.edge_vert(e), three.w.net.edge_vert(e), "laid alike");
    let p = EditProbe::before(&two.w.net, &Op::Edge { id: e, data: None }, false, (0, 0), 0).unwrap();
    p.after(&two.w.net, &Ok::<(), Vec<Issue>>(()), &[e]);
    assert_eq!(invariants::take_noted().0, vec![], "nothing moved");
    let p = EditProbe::before(&two.w.net, &Op::Edge { id: e, data: None }, false, (0, 0), 0).unwrap();
    p.after(&three.w.net, &Ok::<(), Vec<Issue>>(()), &[e]);
    let (b, _) = invariants::take_noted();
    assert!(b.len() == 1 && b[0].inv == "I3" && b[0].detail.contains(&format!("piece {e}")), "{b:?}");

    // Heights: the same piece with its b end at `level`, and a ramp up to it over `ramp`, m (none: flat at `level`
    // from end to end).
    let high = |ramp: Option<[f64; 2]>, level: i8| {
        let mut t = laid(2);
        let (mut d, to) = (t.w.net.edge_data(e).unwrap(), Lv::of(level));
        d.ramps = ramp.map(|[s0, s1]| LaidRamp::new(s0, s1, to)).into_iter().collect();
        let ends = if ramp.is_some() { vec![d.b] } else { vec![d.a, d.b] };
        t.unchecked(|t| {
            for n in ends {
                let node = NodeData { level: to, ..t.w.net.node_data(n).unwrap() };
                t.w.apply(Op::Node { id: n, data: Some(node) }).unwrap();
            }
            let op = lay_piece(&t.w.net, e, d);
            t.w.apply(op).unwrap();
        });
        t
    };
    // What `op`, probed on `was`, is noted as when it left `now`.
    let noted = |was: &TrackApi, now: &TrackApi, op: &Op| {
        let p = EditProbe::before(&was.w.net, op, false, (0, 0), 0).unwrap();
        p.after(&now.w.net, &Ok::<(), Vec<Issue>>(()), &[e]);
        invariants::take_noted().0.into_iter().map(|b| b.detail).collect::<Vec<_>>()
    };
    // The op that hands `now` over whole: its nodes and its piece.
    let handed = |now: &TrackApi| {
        let d = now.w.net.edge_data(e).unwrap();
        let mut ops: Vec<Op> = [d.a, d.b].map(|n| Op::Node { id: n, data: now.w.net.node_data(n) }).into();
        ops.push(lay_piece(&now.w.net, e, d));
        Op::Batch(ops)
    };
    let (flat, ramp, on) = (high(None, 0), high(Some([500.0, 800.0]), 1), high(Some([505.0, 805.0]), 1));
    let other = Op::Edge { id: e, data: None };
    assert_eq!(noted(&ramp, &high(Some([500.0, 800.0]), 1), &other), Vec::<String>::new(), "the same ramp");
    let slid = noted(&ramp, &on, &other);
    let ramp_moved = |n: &[String]| n.len() == 1 && n[0].starts_with(&format!("piece {e} ramp moved: ")) && n[0].contains(" cm of height at (");
    assert!(ramp_moved(&slid), "{slid:?}");
    // laid shorter about its own middle: the same height at its old ends and middle
    let shorter = noted(&high(Some([300.0, 700.0]), 1), &high(Some([440.0, 560.0]), 1), &other);
    assert!(ramp_moved(&shorter), "{shorter:?}");
    assert_eq!(noted(&ramp, &high(Some([500.0, 800.0]), 2), &other), [format!("piece {e} changed level")]);
    assert_eq!(noted(&ramp, &on, &handed(&on)), Vec::<String>::new(), "the op hands over those ramps");
    // a flat piece raised whole sends its nodes alone; a dead end lifted to a bridge its node and its ramps
    let up = high(None, 1);
    let d = up.w.net.edge_data(e).unwrap();
    let raise = Op::Batch([d.a, d.b].map(|n| Op::Node { id: n, data: up.w.net.node_data(n) }).into());
    assert_eq!(noted(&flat, &up, &raise), Vec::<String>::new(), "raised whole");
    assert_eq!(noted(&flat, &ramp, &handed(&ramp)), Vec::<String>::new(), "a dead end lifted");
    // cut twice, the far cut first: the parts' ramps put end to end are the piece's
    let mut cut = high(Some([500.0, 800.0]), 1);
    let splits: Vec<Op> = [900.0, 400.0]
        .map(|s| Op::Split { edge: e, s, node: cut.w.net.alloc_node(), new_edge: cut.w.net.alloc_edge() })
        .into();
    let p = EditProbe::before(&cut.w.net, &Op::Batch(splits.clone()), false, (0, 0), 0).unwrap();
    cut.unchecked(|t| splits.into_iter().for_each(|op| {
        t.w.apply(op).unwrap();
    }));
    let live: Vec<u32> = (0..cut.w.net.edge_count() as u32).filter(|&e| cut.w.net.edge_ok(e)).collect();
    p.after(&cut.w.net, &Ok::<(), Vec<Issue>>(()), &live);
    assert_eq!(invariants::take_noted().0, vec![], "cut twice");
}

/// I4: an edit refused where its preview went ahead (or the other way, or for other kinds) on the same world.
#[test]
fn i4_catches_preview_and_edit_apart() {
    let (t, _, _) = scene_line(2, false);
    let net = &t.w.net;
    let op = Op::Link { pair: [1, 2], on: true };
    let ok = Ok::<(), Vec<Issue>>(());
    let refused = Err::<(), Vec<Issue>>(vec![Issue::BridgeNoRoom]);
    let run = |trial: bool, rev: (usize, usize), r: &Result<(), Vec<Issue>>| EditProbe::before(net, &op, trial, rev, 0).unwrap().after(net, r, &[]);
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
    assert!(b.len() == 1 && b[0].inv == "I4" && b[0].detail == "preview went ahead, edit refused BridgeNoRoom", "{b:?}");
}

/// Off (a published build), an edit keeps nothing for I3 or I4.
#[test]
fn off_keeps_nothing() {
    let (t, _, _) = scene_line(2, false);
    invariants::set_on(false);
    let probe = EditProbe::before(&t.w.net, &Op::Link { pair: [1, 2], on: true }, true, (0, 0), 0);
    invariants::set_on(true);
    assert!(probe.is_none());
}

/// I1 on a double-track line that turns on crossovers drawn past each end: the cycle closes through them, nothing breaks.
#[test]
fn i1_quiet_on_crossover_turnbacks() {
    let empty = super::wasm::test_util::api_no_auto();
    let scenes::Straight { a: mut t, stations: st } = scenes::straight_on(empty, 2, 2700.0, &[(500.0, "S0"), (1500.0, "S1"), (2500.0, "S2")]);
    super::wasm::test_util::draw_xo(&mut t, 420.0, -2.0, 350.0, 2.0);
    super::wasm::test_util::draw_xo(&mut t, 2580.0, 2.0, 2650.0, -2.0);
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &st, 4, 2, 1, 0, 0, "X".into()), 0, "{}", t.issue_text());
    assert_ne!(t.w.net.leave_side(t.w.net.back_path(l).unwrap()[0]), t.w.net.arrive_side(*t.w.net.line_path(l).last().unwrap()), "turns on the crossover past S2, not in place");
    let back = t.w.net.back_path(l).expect("a way back");
    assert!(t.w.net.runs_gap(false, [t.w.net.line_path(l), &back]).is_none());
    assert_eq!(t.w.net.cycle_gap(&[t.w.net.line_path(l), &back]), None);
    assert_eq!(t.w.net.line_breaks(l), vec![]);
}

/// T-5526 (I1, R1, R9, R13): `cycle_gap` rejects parallel-track jumps without a crossover and
/// non-contiguous same-piece teleports, while accepting valid same-track continuations across anchor cuts.
#[test]
fn i1_rejects_parallel_track_jump_and_teleport() {
    use super::net::{entry_part, path_dir, path_edge, path_key, path_part};
    let (t, l, _) = scene_line(4, false);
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
    assert!(net.runs_gap(false, [path, &back]).is_none());

    // Find another track key on the same piece running the same direction
    let e = path_edge(a);
    let d = path_dir(a);
    let other_key = (0..net.edge_tracks[e as usize])
        .find(|&k| k != path_key(a) && net.entry_d(entry_part(e, k, path_part(b), d)).is_some())
        .expect("a parallel same-direction track on the 4-track piece");
    let jump_b = entry_part(e, other_key, path_part(b), d);
    assert_eq!(net.path_nodes(a).1, net.path_nodes(jump_b).0, "contiguous at anchor node");
    assert!(!net.steps_on(a, jump_b), "parallel jump without crossover must be rejected");
    let mut jumped = path.to_vec();
    jumped[cut_i + 1] = jump_b;
    assert_eq!(net.cycle_gap(&[&jumped, &back]), Some(cut_i), "cycle_gap catches parallel jump");

    // Non-contiguous same-entry teleport on the same piece, key, and dir
    assert_ne!(net.path_nodes(a).1, net.path_nodes(a).0);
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
    let (mut t, l, _) = scene_line(2, false);
    t.allow_invariant_breaks();
    // (the store alone: an edit would mend or break the line)
    let dead = super::net::path_edge(t.w.net.line_path(l)[1]);
    t.w.net.set_edge(dead, None).unwrap();
    assert!(t.w.net.invariant_line(l));
    let b = t.w.net.line_breaks(l);
    assert!(b.len() == 1 && b[0].inv == "I1" && b[0].detail.contains(&format!("dead piece {dead}")), "{b:?}");
}

/// I3 on a split whose batch also drops or downgrades one of its parts (`wasm/rebuild.rs`): a dropped part took its
/// rails (E3), a part going single on its own track keeps it (R3), and one re-centred to a new single track moved it.
/// The same on a `half` the commit cut off that part at a blueprint node.
#[test]
fn i3_on_split_then_delete_or_downgrade() {
    for (arm, moved, on_half) in [("delete", false, false), ("keep one", false, false), ("re-centre", true, false), ("keep one", false, true), ("re-centre", true, true)] {
        let mut t = api();
        assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issue_text());
        let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
        let (node, new_edge) = (t.w.net.alloc_node(), t.w.net.alloc_edge());
        let split = Op::Split { edge: e, s: t.w.net.edge_len[e as usize] / 2.0, node, new_edge };
        let (cut_node, half) = (t.w.net.alloc_node(), t.w.net.alloc_edge());
        // (the part's data as one track, from the piece it is cut from before the split, from itself after)
        let then = |net: &super::net::Network, from: u32, part: u32| match (arm, net.edge_data(from)) {
            ("keep one", Some(mut d)) => {
                d.tracks = d.tracks.keep_one(d.tracks.recs()[0].key, 0).unwrap();
                from_old_save(part, d)
            }
            ("re-centre", Some(mut d)) => {
                d.tracks = super::tracks::Tracks::new(1);
                from_old_save(part, d)
            }
            _ => Op::DeleteEdge { id: part },
        };
        let mut p = EditProbe::before(&t.w.net, &Op::Batch(vec![split.clone(), then(&t.w.net, e, new_edge)]), false, (0, 0), 0).unwrap();
        t.unchecked(|t| {
            t.w.apply(split).unwrap();
            let part = if on_half { half } else { new_edge };
            if on_half {
                let len1 = t.w.net.edge_len[new_edge as usize] / 2.0;
                t.w.apply(Op::Split { edge: new_edge, s: len1, node: cut_node, new_edge: half }).unwrap();
                p.follow_cuts(&[super::world::TrackRemap::Split { edge: new_edge, new_edge: half, len1, c: 0, before: 0, shift: 0 }]);
            }
            let op = then(&t.w.net, part, part);
            t.w.apply(op).unwrap();
        });
        let live: Vec<u32> = (0..t.w.net.edge_count() as u32).filter(|&e| t.w.net.edge_ok(e)).collect();
        p.after(&t.w.net, &Ok::<(), Vec<Issue>>(()), &live);
        let (b, _) = invariants::take_noted();
        assert_eq!(b.iter().any(|b| b.inv == "I3"), moved, "{arm}, on a half {on_half}: {b:?}");
    }
    // The op only gives a piece other tracks and the commit then cuts it: its rails are judged on both halves.
    for (moved, tracks) in [(false, None), (true, Some(super::tracks::Tracks::new(1)))] {
        let mut t = api();
        assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issue_text());
        let e = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e)).unwrap();
        let (node, new_edge, len1) = (t.w.net.alloc_node(), t.w.net.alloc_edge(), t.w.net.edge_len[e as usize] / 2.0);
        let mut d = t.w.net.edge_data(e).unwrap();
        d.tracks = tracks.unwrap_or_else(|| d.tracks.keep_one(d.tracks.recs()[0].key, 0).unwrap());
        let op = from_old_save(e, d);
        let mut p = EditProbe::before(&t.w.net, &op, false, (0, 0), 0).unwrap();
        t.unchecked(|t| {
            t.w.apply(op).unwrap();
            t.w.apply(Op::Split { edge: e, s: len1, node, new_edge }).unwrap();
        });
        p.follow_cuts(&[super::world::TrackRemap::Split { edge: e, new_edge, len1, c: 0, before: 0, shift: 0 }]);
        p.after(&t.w.net, &Ok::<(), Vec<Issue>>(()), &[e, new_edge]);
        let (b, _) = invariants::take_noted();
        assert_eq!(b.iter().any(|b| b.inv == "I3"), moved, "{b:?}");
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
    let batch = Op::Batch(vec![s1.clone(), s2.clone(), Op::DeleteEdge { id: e2 }]);
    let p = EditProbe::before(&t.w.net, &batch, false, (0, 0), 0).unwrap();
    t.unchecked(|t| {
        t.w.apply(s1).unwrap();
        t.w.apply(s2).unwrap();
        t.w.apply(Op::DeleteEdge { id: e2 }).unwrap();
    });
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
    use super::net::{EdgeData, Network};
    use super::params::TrackKind;
    use super::tracks::Tracks;

    let pairs = |net: &Network, n| {
        let ports = net.ports_at(n);
        let ends = net.node_ends(n);
        let at: Vec<_> = ends.iter().map(|x| x.at).collect();
        let connected = net.connector(n, &ports, &at, true);
        let mut pairs = vec![];
        for (i, a) in ends.iter().enumerate() {
            for (j, b) in ends.iter().enumerate() {
                if a.edge < b.edge && connected(i, j) {
                    pairs.push((a.edge, a.slot, b.edge, b.slot));
                }
            }
        }
        pairs.sort_unstable();
        pairs
    };
    for beside in [false, true] {
        let mut net = Network::new(0.0, 0.0, true);
        let node = |net: &mut Network, x, y| {
            let n = net.alloc_node();
            net.set_node(n, Some(NodeData { x, y, level: Lv::of(0), flying: false })).unwrap();
            n
        };
        let joint = node(&mut net, 0.0, 0.0);
        let mut links = vec![];
        let mut stops = vec![];
        for x in [-1000.0, 1000.0] {
            let mut double = |y| {
                let other = node(&mut net, x, y);
                if y == 0.0 {
                    let mut station = super::tests::station_data(other, 160);
                    station.upgrades |= super::upgrades::TERMINAL;
                    net.set_station(other, Some(station)).unwrap();
                    stops.push(other);
                }
                let (a, b) = if x < 0.0 { (other, joint) } else { (joint, other) };
                let e = net.alloc_edge();
                net.set_edge(e, Some(EdgeData {
                    a, b, tracks: Tracks::new(2), pis: vec![], ramps: vec![], built: true, off: false,
                    kind: TrackKind::Regular, sep: true, day: 0, limit: 0, ramp: 0,
                    bundle: Default::default(), shift: Default::default(),
                })).unwrap();
                e
            };
            let first = double(0.0);
            if beside {
                links.push((first, double(6.0), 1));
            }
        }
        let mut world = TrackWorld::new(net);
        super::legacy::lay_bundles(&mut world.net, &links);
        let line = world.net.alloc_line();
        let data = super::tests::line_data(&world, &stops, line, Some([2, 1, 0]));
        let (op, why) = super::wasm::cycle_line(&mut world, line, data);
        assert!(why.is_none(), "{why:?}");
        // The ordinary edit would also store joins on the pieces that carry the turnbacks.
        world.apply_and_derive(op).unwrap();
        world.reload();
        let service = |w: &TrackWorld| {
            let s = &w.svc.lines[line as usize];
            assert!(s.running);
            (s.round_trip, s.runs[0].free.duration)
        };
        let before = service(&world);
        assert_eq!(world.net.unstored_joint(), Some(joint));
        let auto = pairs(&world.net, joint);
        assert!(!auto.is_empty());
        world.store_initial_joins().unwrap();
        assert_eq!(world.net.unstored_joint(), None);
        assert_eq!(pairs(&world.net, joint), auto);
        assert_eq!(service(&world), before);
        world.rebuild_service();
        assert_eq!(service(&world), before);
        let stored = super::save::encode(&world.net);
        world.store_initial_joins().unwrap();
        assert_eq!(super::save::encode(&world.net), stored);
    }

    let mut w = TrackWorld::new(super::bench::synth(300.0, 120, 24, 7));
    assert!((0..w.net.node_count() as u32).any(|n| w.net.is_live_joint(n)));
    assert_eq!(w.net.unstored_joint(), None);
    let stored = super::save::encode(&w.net);
    w.store_initial_joins().unwrap();
    assert_eq!(super::save::encode(&w.net), stored);
    let lines: Vec<u32> = (0..w.net.line_count() as u32).filter(|&l| w.net.invariant_line(l)).collect();
    assert!(!lines.is_empty());
    let t0 = super::bench::now_ms();
    let breaks: Vec<_> = lines.iter().flat_map(|&l| w.net.line_breaks(l)).collect();
    let ms = (super::bench::now_ms() - t0) / lines.len() as f64;
    eprintln!("T-5477: {} lines, {ms:.3} ms a line", lines.len());
    eprintln!("T-5477: {} breaks", breaks.len());
}

/// T-5540: track delete (including while services are owed), toggle two-way + preview, and crossover + track-count
/// rebuild with stub turns never trigger an I0 dead derived id read.
#[test]
fn t5540_no_i0_dead_derived_across_edits_and_previews() {
    let assert_no_i0 = |step: &str| {
        let i0: Vec<_> = invariants::take_noted().0.into_iter().filter(|b| b.inv == "I0").collect();
        assert!(i0.is_empty(), "{step}: {i0:?}");
    };
    let _ = invariants::take_noted();

    // 1. Toggle two-way (preview + commit) and track-count change on a corridor with stub turns
    let (mut t, _l, _) = scene_line(2, false);
    let e = longest(&t);
    let _ = t.track_way_effects(&[e], &[0], &[3]);
    assert_eq!(t.set_tracks_way(&[e], &[0], &[3]), 0, "{}", t.issue_text());
    let _ = t.line_polylines();
    assert_no_i0("toggle two-way");

    // Add a track and undo it while stub turns exist, reading polylines after each edit
    assert!(!t.w.net.stub_moves().is_empty(), "precondition: corridor with terminal crossover has stub turns");
    assert_eq!(t.add_track(&[e], 1), 0, "{}", t.issue_text());
    let _ = t.line_polylines();
    assert_eq!(t.undo(), 0);
    let _ = t.line_polylines();
    assert_no_i0("add_track + undo with stub turns");

    // 2. Track delete with owed services: queries while owed and after settle_owed must not read dead derived ids,
    // and L2 must not remain stale once settled.
    let (mut d, _ld, st) = scene_line(4, false);
    let mid = super::wasm::test_util::node_near(&d, 4000.0, 0.0);
    let ext = [1.0, mid as f64, d.w.net.node_x[mid as usize], d.w.net.node_y[mid as usize], 0.0, 0.0, 0.0, 6000.0, 0.0, 0.0];
    assert_eq!(d.add_route(&ext, &[], 4, false), 0, "{}", d.issue_text());
    let tail = (0..d.w.net.edge_count() as u32)
        .find(|&e| d.w.net.edge_ok(e) && d.w.net.node_x[d.w.net.edge_b[e as usize] as usize].max(d.w.net.node_x[d.w.net.edge_a[e as usize] as usize]) > 5000.0)
        .unwrap();
    assert_eq!(d.add_station_as(3, tail, 5000.0, 0.0, 120, "S3".into(), 0, 4, 5000.0, 0.0), 0, "{}", d.issue_text());
    let s3 = (0..d.w.net.node_count() as u32).find(|&n| d.w.net.is_station(n) && d.w.net.station_name(n) == "S3").unwrap();
    let l2 = d.new_line_id();
    assert_eq!(d.set_line_with_trains(l2, &[st[0], s3], 4, 2, 1, 0, 0, "L2".into()), 0, "{}", d.issue_text());
    d.w.gap_on = true;
    assert_eq!(d.delete_edge(tail), 0, "{}", d.issue_text());
    assert!(d.w.owes() && !d.w.owes_trains());
    let _ = d.line_polylines();
    let _ = d.line_stretch_speeds(l2);
    let _ = d.line_related(l2);
    assert_no_i0("delete_edge on a planned line");
    d.w.settle_owed();
    assert!(!d.w.owes());
    assert!(!d.w.svc.lines[l2 as usize].stale(&d.w.net), "L2 must not stay stale after settle_owed");
    assert!(!d.line_polylines().is_empty(), "surviving line must remain drawn after settle_owed");
    let _ = d.line_stretch_speeds(l2);
    assert_no_i0("delete_edge after settle_owed");
}

/// T-5540: an edit that takes away the derived ids of a piece only a line's return run (run 1) runs over, the line
/// keeping no return (`line_back`), leaves no stale service and no I0 read. (The edit's reroute keeps a return again,
/// so `Touch::backs` names the line here as well as `lines_touched`'s own run 1 check; the debug assertion in
/// `services_begin` fails the test if neither does.)
#[test]
fn t5540_run1_only_piece_edit_rebuilds_line() {
    let _ = invariants::take_noted();
    let mut t = api();
    // Double track A(500,0) - ja(1000,0) - N(3000,0) - jb(5000,0) - B(5500,0), and a double-track bypass from ja to jb
    // through S(3000,-500)
    assert_eq!(t.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issue_text());
    let ja = (0..t.w.net.node_count() as u32).find(|&n| t.w.net.node_ok(n) && (t.w.net.node_x[n as usize] - 1000.0).abs() < 1.0).unwrap();
    assert_eq!(t.add_route(&[1.0, ja as f64, 1000.0, 0.0, 0.0, 0.0, 0.0, 5000.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issue_text());
    let jb = (0..t.w.net.node_count() as u32).find(|&n| t.w.net.node_ok(n) && (t.w.net.node_x[n as usize] - 5000.0).abs() < 1.0).unwrap();
    assert_eq!(t.add_route(&[1.0, jb as f64, 5000.0, 0.0, 0.0, 0.0, 0.0, 6000.0, 0.0, 0.0], &[], 2, false), 0, "{}", t.issue_text());
    let bot = [1.0, ja as f64, 1000.0, 0.0, 0.0, 1.0, jb as f64, 5000.0, 0.0, 0.0];
    let bot_pis = [2000.0, -500.0, 0.0, 0.0, 4000.0, -500.0, 0.0, 0.0];
    assert_eq!(t.add_route(&bot, &bot_pis, 2, false), 0, "{}", t.issue_text());
    let e_a = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e) && t.w.net.edge_vertices(e).iter().all(|v| v.x <= 1001.0)).unwrap();
    let e_n = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e) && t.w.net.edge_a[e as usize] == ja && t.w.net.edge_b[e as usize] == jb && t.w.net.edge_vertices(e).iter().all(|v| v.y.abs() < 1.0)).unwrap();
    let e_b = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e) && t.w.net.edge_vertices(e).iter().all(|v| v.x >= 4999.0)).unwrap();
    let bypass = (0..t.w.net.edge_count() as u32).find(|&e| t.w.net.edge_ok(e) && t.w.net.edge_vertices(e).iter().any(|v| v.y < -100.0)).unwrap();
    assert_eq!(t.add_station_as(3, e_a, 500.0, 0.0, 120, "A".into(), 0, 2, 500.0, 0.0), 0, "{}", t.issue_text());
    assert_eq!(t.add_station_as(3, e_n, 3000.0, 0.0, 120, "N".into(), 0, 2, 3000.0, 0.0), 0, "{}", t.issue_text());
    assert_eq!(t.add_station_as(3, e_b, 5500.0, 0.0, 120, "B".into(), 0, 2, 5500.0, 0.0), 0, "{}", t.issue_text());
    assert_eq!(t.add_station_as(3, bypass, 3000.0, -500.0, 120, "S".into(), 0, 2, 3000.0, -500.0), 0, "{}", t.issue_text());
    let st = |t: &TrackApi, name: &str| (0..t.w.net.node_count() as u32).find(|&n| t.w.net.is_station(n) && t.w.net.station_name(n) == name).unwrap();
    let (sa, sn, sb, ss) = (st(&t, "A"), st(&t, "N"), st(&t, "B"), st(&t, "S"));
    assert_eq!(t.construct_all(), 0, "{}", t.issue_text());
    assert_eq!(t.set_station_upgrade(&[sa], super::upgrades::TERMINAL, true), 0, "{}", t.issue_text());
    assert_eq!(t.set_station_upgrade(&[sb], super::upgrades::TERMINAL, true), 0, "{}", t.issue_text());
    let l = t.new_line_id();
    assert_eq!(t.set_line_with_trains(l, &[sa, sn, sb], 4, 2, 1, 0, 0, "Asym".into()), 0, "{}", t.issue_text());
    assert_eq!(t.set_line_exact(l, true), 0, "{}", t.issue_text());
    // Run 1 pinned back via S; with its kept return dropped below, `back_run` routes it by those stops
    let mut d = t.w.net.line_data(l).unwrap();
    d.circuit.update_runs(&t.w.net, |runs| runs[1] = [sb, ss, sa].into_iter().map(super::runs::RunStop::auto).collect());
    assert!(super::net::CycleInput::on_track(&t.w.net, l, &mut d, super::net::View::Planned), "precondition: asymmetric cycle routes");
    d.circuit.update_runs(&t.w.net, |runs| for rs in &mut runs[1] {
        rs.pin = super::runs::Pin::Pinned;
    });
    assert_eq!(t.run(Op::Line { id: l, data: Some(d) }), 0, "{}", t.issue_text());
    // (the line's own turnbacks are laid as blueprints: built, it runs A to B rather than its built stretch)
    assert_eq!(t.construct_all(), 0, "{}", t.issue_text());
    t.w.settle_owed();
    t.w.net.line_back[l as usize] = None;
    t.w.net.line_broken[l as usize] = t.w.net.check_line(l).is_err();
    assert!(t.w.svc.lines[l as usize].ok, "precondition: line service built");
    let run1: Vec<u32> = t.w.svc.lines[l as usize].runs[1].segs.iter().map(|p| t.w.net.d_piece(p.edge())).collect();
    let e_bot = *run1.iter().find(|&&e| t.w.net.lines_on_edge(e).is_empty() && t.w.net.edge_vertices(e).iter().any(|v| v.y < -100.0)).unwrap_or_else(|| panic!("precondition: run 1 leaves run 0's pieces: {run1:?}"));
    assert!(t.w.net.back_watch(&[e_bot]).is_empty(), "precondition: back_watch does not name l");
    let old: Vec<u32> = t.w.svc.lines[l as usize].runs[1].segs.iter().map(|p| p.edge()).filter(|&d| t.w.net.d_piece(d) == e_bot).collect();

    // A third track gives e_bot a new track block: the ids run 1 was built on go
    assert_eq!(t.add_track(&[e_bot], 1), 0, "{}", t.issue_text());
    t.w.settle_owed();
    assert!(old.iter().any(|&d| !t.w.net.d_live(d)), "precondition: the edit takes away run 1's derived ids on e_bot");
    assert!(!t.w.svc.lines[l as usize].stale(&t.w.net), "line service must be rebuilt when a run-1-only piece changes");
    assert!(!t.line_polylines().is_empty(), "line must remain drawn");
    let i0: Vec<_> = invariants::take_noted().0.into_iter().filter(|b| b.inv == "I0").collect();
    assert!(i0.is_empty(), "zero I0 reads after editing run-1-only piece: {i0:?}");
}
