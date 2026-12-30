use super::*;
use crate::track::net::path_edge;
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near, tool_station};

fn edge_at(a: &TrackApi, x: f64, y: f64) -> u32 {
    (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.project(e, x, y).1 < 1.0).unwrap()
}

fn junctions(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n >= 3).collect()
}

/// Every single-track piece's joins cleared, as a save from before joins has them (T-3137 C2), and so its base offset, which
/// a join gives (T-4727).
fn unjoin(a: &mut TrackApi) {
    let singles: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).collect();
    a.unchecked(|a| {
        for e in singles {
            let d = a.w.net.edge_data(e).unwrap();
            let mut tracks = d.tracks.cleared_at(0).cleared_at(1);
            tracks.recs_mut()[0].off = None;
            // T-6583: Unjoining clears stored ends and offsets.
            a.w.apply(Op::Edge { id: e, data: Some(EdgeData { tracks, ..d }) }).unwrap();
        }
    });
}

/// A double main with a double Y to one side and a single branch to the other, the single branch
/// one way if `oneway` is set; no joins (C1's tests: the move table before joins).
fn network(right_hand: bool, oneway: u8) -> TrackApi {
    let mut a = api(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
    let e = edge_at(&a, 1500.0, 0.0);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1500.0, 0.0, 0.0], free(3500.0, -1500.0)), &[], 2, false), 0);
    let e = edge_at(&a, 3500.0, 0.0);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 3500.0, 0.0, 0.0], free(5000.0, 1500.0)), &[], 1, false), 0);
    unjoin(&mut a);
    if oneway != 0 {
        let s = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).unwrap();
        assert_eq!(a.set_edges_oneway(&[s], &[oneway]), 0, "{}", a.issues());
    }
    a
}

fn on_edge(a: &TrackApi, x: f64, y: f64) -> [f64; 5] {
    [2.0, edge_at(a, x, y) as f64, x, y, 0.0]
}

fn singles(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).collect()
}

fn bare_ends(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n) && a.w.net.node_ports[n as usize].n == 1).collect()
}

fn stations_at_ends(a: &mut TrackApi) -> Vec<u32> {
    bare_ends(a).into_iter().map(|n| tool_station(a, n, 200, "S")).collect()
}

#[derive(Debug, PartialEq)]
struct Joins {
    tracks: Vec<(u32, [Join; 2], [u32; 2])>,
    pairs: Vec<Vec<(u32, u32)>>,
}

fn joins(a: &TrackApi) -> Joins {
    let net = &a.w.net;
    let tracks = (0..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e))
        .flat_map(|e| net.edge_recs[e as usize].recs().iter().map(move |r| (e, r.join, r.end)))
        .collect();
    let pairs = (0..net.node_count() as u32).map(|n| net.conns_at(n).to_vec()).collect();
    Joins { tracks, pairs }
}

fn joins_kept(before: &Joins, after: &TrackApi) {
    assert_eq!(before, &joins(after));
}

#[test]
fn t6487_setting_a_way_keeps_the_link() {
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
        assert_eq!(a.add_route(&ends(on_edge(&a, 2000.0, 0.0), free(3500.0, 1500.0)), &[], 1, false), 0, "{}", a.issues());
        let s = singles(&a)[0];
        let end = (0..2u32).find(|&k| a.w.net.join_applies(s << 1 | k)).expect("one end at the junction");
        let was = a.edge_way(s);
        assert!(was != 0);
        let j = junctions(&a)[0];
        let link = |a: &TrackApi| a.w.net.linked_ends(s << 1 | end, 0)[0];
        let (other, slot_was) = link(&a);
        let before = joins(&a);
        let saved = a.save();
        for (dir, effective) in [(3 - was, 3 - was), (3, 0), (0, was), (was, was)] {
            assert_eq!(a.set_edges_oneway(&[s], &[dir]), 0, "{}", a.issues());
            assert_eq!((a.edge_oneway(s), a.edge_way(s)), (dir, effective));
            assert_eq!(link(&a), (other, slot_was));
            joins_kept(&before, &a);
            if dir == 3 - was {
                assert_ne!(a.w.net.node_unusable(j), 0);
            }
        }
        for _ in 0..4 {
            assert_eq!(a.undo(), 0);
        }
        assert_eq!(a.save(), saved);

        // A return trip needs the linked track to carry trains both ways.
        let d = other >> 1;
        let slot = slot_was as u8;
        assert_eq!(a.set_tracks_way(&[d], &[slot], &[3]), 0, "{}", a.issues());
        joins_kept(&before, &a);
        let sts = stations_at_ends(&mut a);
        let st_near = |x: f64, y: f64| *sts.iter().min_by(|&&p, &&q| {
            let d = |k: u32| (a.w.net.node_x[k as usize] - x).hypot(a.w.net.node_y[k as usize] - y);
            d(p).total_cmp(&d(q))
        }).unwrap();
        let w = st_near(0.0, 0.0);
        let b = st_near(3500.0, 1500.0);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, b], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert!(a.w.net.line_path(l).iter().any(|&p| path_edge(p) == s));
        let before = joins(&a);
        let fx = a.oneway_effects_many(&[s], &[3 - was]);
        assert!(fx.chunks_exact(3).any(|r| r[0] == l as f64 && r[1] == 0.0), "{fx:?}");
        let rows = a.dry(true, |a| a.set_edges_oneway(&[s], &[3 - was])).rows;
        assert_eq!(a.set_edges_oneway(&[s], &[3 - was]), 0, "{}", a.issues());
        assert_eq!(a.edit_impact(), crate::track::world::impact_triples(&rows));
        joins_kept(&before, &a);
        assert_eq!(a.set_tracks_way(&[d], &[slot], &[0]), 0, "{}", a.issues());
        joins_kept(&before, &a);
    }
}

/// Two single pieces meeting at a plain joint b, west (W) and east (E). Pointing into each other or
/// away from each other flags b, a station there or not; one way through does not. A one-way branch off
/// a through double flags its junction only where the track it meets can't feed its way (an unlinked
/// branch, R13), and bare ends never do.
#[test]
fn t3164_one_way_pieces_no_train_can_use() {
    use crate::track::compile::{UNUSABLE_IN, UNUSABLE_OUT};
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let b = node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, b), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let s = singles(&a);
        assert_eq!(s.len(), 2, "two pieces meet at b");
        let (w, e) = if a.w.net.node_x[a.w.net.end_node(s[0], 0) as usize] < 1000.0 || a.w.net.node_x[a.w.net.end_node(s[0], 1) as usize] < 1000.0 { (s[0], s[1]) } else { (s[1], s[0]) };
        // the way (1 a to b, 2 b to a) that runs piece `p` into b
        let into = |a: &TrackApi, p: u32| if a.w.net.end_node(p, 1) == b { 1 } else { 2 };
        let flag = |a: &TrackApi| a.w.net.node_unusable(b);
        let all_but_b = |a: &TrackApi| (0..a.w.net.node_count() as u32).filter(|&n| n != b && a.w.net.node_ok(n)).all(|n| a.w.net.node_unusable(n) == 0);
        assert_eq!(flag(&a), 0, "both ways");
        // W into b, E automatic (both ways): fine
        let (wi, ei) = (into(&a, w), into(&a, e));
        assert_eq!(a.set_edges_oneway(&[w], &[wi]), 0, "{}", a.issues());
        assert_eq!(flag(&a), 0, "one way into a two-way piece");
        // one way through
        assert_eq!(a.set_edges_oneway(&[e], &[3 - ei]), 0, "{}", a.issues());
        assert_eq!(flag(&a), 0, "one way straight through");
        // pointing into each other (asked together, each keeps its own; one alone spreads through b, T-3957)
        assert_eq!(a.set_edges_oneway(&[w, e], &[wi, ei]), 0, "{}", a.issues());
        assert_eq!(flag(&a), UNUSABLE_IN, "converging");
        assert!(all_but_b(&a), "bare ends say nothing");
        // pointing away from each other
        assert_eq!(a.set_edges_oneway(&[w, e], &[3 - wi, 3 - ei]), 0, "{}", a.issues());
        assert_eq!(flag(&a), UNUSABLE_OUT, "diverging");
        assert!(all_but_b(&a));
        // the snapshot's flags column carries it
        let col = a.nodes_info().chunks_exact(10).find(|c| c[0] == b as f64).unwrap()[6] as u8;
        assert_eq!(col >> 2, UNUSABLE_OUT);
        // T-8401: at a station at b (an old save's node station) no train turns on either too; one through or both ways says nothing
        crate::track::wasm::test_util::old_node_station(&mut a, b, 200, "S");
        for (ways, want) in [([3 - wi, 3 - ei], UNUSABLE_OUT), ([wi, ei], UNUSABLE_IN), ([wi, 3 - ei], 0), ([3, 3], 0)] {
            assert_eq!(a.set_edges_oneway(&[w, e], &ways), 0, "{}", a.issues());
            assert_eq!((flag(&a), a.unusable_at(b).len()), (want, if want == 0 { 0 } else { 2 }), "a station, ways {ways:?}");
        }
    }
    // T-6146: an unlinked branch off a through double meets only its side's track (north), so R58 flags the junction where that track can't feed its way.
    for right_hand in [true, false] {
        for way in [1, 2] {
            let a = network(right_hand, way);
            let net = &a.w.net;
            let j = node_near(&a, 3500.0, 0.0);
            let want_flag = (right_hand && way == 1) || (!right_hand && way == 2);
            assert_eq!(net.node_unusable(j) != 0, want_flag, "right_hand {right_hand}, way {way}");
            assert!((0..net.node_count() as u32).filter(|&n| n != j && net.node_ok(n)).all(|n| net.node_unusable(n) == 0), "right_hand {right_hand}, way {way}");
        }
    }
}
