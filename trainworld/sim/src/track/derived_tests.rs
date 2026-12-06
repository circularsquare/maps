//! T-4032: a track cut inside its piece (a derived node with no ports) runs as the same piece split at a node: run
//! times, stops, line figures and every capacity resource agree; an edit of the cut piece and its undo keep every
//! derived id and figure; extra ids never meet a track id.

use super::super::capacity::Resource;
use super::super::params::SLOTS;
use super::super::tests::{edge, edit_line, line, node, station, world};
use super::super::world::{Op, TrackWorld};
use super::*;

/// B0 - A - C - D, A to C with a piece speed limit, curved over its middle (`curved`) or straight, single track
/// (`single`) or double; a line X1 - X2 crossing A to C flat past the middle; line 1 B0 to D passing A, line 2 B0 to D
/// stopping at A and C (the slower, followed on the shared track), line 3 X1 to X2. Returns the world, the A to C
/// piece and its middle.
fn fixture(single: bool, curved: bool) -> (TrackWorld, u32, f64) {
    let mut w = world();
    let b0 = node(&mut w, -3000.0, 0.0, 0);
    let a = node(&mut w, 0.0, 0.0, 0);
    let c = node(&mut w, 6000.0, 0.0, 0);
    let d = node(&mut w, 9000.0, 0.0, 0);
    let x1 = node(&mut w, 4600.0, -2500.0, 0);
    let x2 = node(&mut w, 4600.0, 2500.0, 0);
    edge(&mut w, b0, a, &[], 0).unwrap();
    let ac = edge(&mut w, a, c, if curved { &[(2000.0, 0.0), (3000.0, 1000.0), (4000.0, 0.0)] } else { &[] }, 0).unwrap();
    edge(&mut w, c, d, &[], 0).unwrap();
    edge(&mut w, x1, x2, &[], 0).unwrap();
    let mut data = w.net.edge_data(ac).unwrap();
    data.limit = 150;
    if single {
        data.tracks = super::super::tracks::Tracks::new(1);
    }
    w.apply(Op::Edge { id: ac, data: Some(data) }).unwrap();
    for n in [b0, a, c, d, x1, x2] {
        station(&mut w, n, 200);
    }
    line(&mut w, &[b0, d], [12.0, 8.0, 4.0]);
    line(&mut w, &[b0, a, c, d], [8.0, 6.0, 4.0]);
    line(&mut w, &[x1, x2], [10.0, 6.0, 4.0]);
    let s = w.net.edge_len[ac as usize] / 2.0;
    (w, ac, s)
}

/// T-4035: an anchor at node `m` (no ports): a station whose platforms, `len` m, lie on piece `e`'s tracks of `keys`
/// (at most two) with their middle at chainage `mid`. T-4037: in the same edit the paths of the lines over the piece
/// (both runs, as the game's `anchor_plan` cuts them) are written in parts at the new cut (`cut_path`), as a split
/// rewrites them.
pub(crate) fn anchor(w: &mut TrackWorld, m: u32, e: u32, mid: f64, keys: &[u8], len: u16) -> Result<(), String> {
    use crate::track::net::{path_edge, PlatformAt, PlatformsAt, RoutedBack, StationData};
    let at: Vec<PlatformAt> = keys.iter().map(|&key| PlatformAt::On { piece: e, key, mid, face: 0 }).collect();
    let one = if keys.len() == 1 { 1 } else { 0 };
    let data = StationData { platform: len, name: format!("S{m}"), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one, fare: 0, own: String::new(), road: None, at: PlatformsAt(at), id: None };
    let net = &w.net;
    let k = net.anchors_on(e).filter(|&a| net.anchor_of(a).is_some_and(|x| x.1 < mid)).count() as u32;
    let mut ops = vec![Op::Station { node: m, data: Some(data) }];
    let over = |p: &[crate::track::net::PathEntry]| p.iter().any(|&p| path_edge(p) == e);
    for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l)) {
        let back = net.line_back[l as usize].clone();
        if !over(net.line_path(l)) && !back.as_ref().is_some_and(|b| over(&b.path)) {
            continue;
        }
        let mut d = net.line_data(l).unwrap();
        d.path = net.cut_path(&d.path, e, k);
        ops.push(Op::Line { id: l, data: Some(d) });
        if let Some(b) = back {
            ops.push(Op::Back { id: l, back: Some(RoutedBack { path: net.cut_path(&b.path, e, k), ..b }) });
        }
    }
    let op = if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) };
    w.apply(op).map(|_| ()).map_err(|e| format!("{e:?}"))
}

/// The twins: the piece split at a node (`Op::Split`) with a station there, and the piece whole with an anchor station
/// there (a node of its own with no ports) whose platforms are on every track, the compile cutting them at it.
fn twins(single: bool, curved: bool) -> (TrackWorld, TrackWorld, u32, u32) {
    let (mut split, e, s) = fixture(single, curved);
    let (nd, _, _) = split.net.split_plan(e, s).unwrap();
    let (node_id, new_edge) = (split.net.alloc_node(), split.net.alloc_edge());
    split.apply(Op::Split { edge: e, s, node: node_id, new_edge }).unwrap();
    // on single track one platform, a stop where trains cannot pass, as an anchor's one track has
    // (in one edit: lines are timetabled against each other from the phases they had)
    let one = if single { 1 } else { 0 };
    let data = crate::track::net::StationData { platform: 200, name: format!("S{node_id}"), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one, fare: 0, own: String::new(), road: None, at: Default::default(), id: None };
    split.apply(Op::Station { node: node_id, data: Some(data) }).unwrap();
    split.reload();
    let (mut cut, e2, s2) = fixture(single, curved);
    assert_eq!((e2, s2), (e, s));
    let m = cut.net.alloc_node();
    assert_eq!(m, node_id);
    cut.apply(Op::Node { id: m, data: Some(nd.clone()) }).unwrap();
    // the platforms' middle where the split put its node (a split snaps to a piece end within 2 m)
    let at = cut.net.project(e, nd.x, nd.y).0;
    let keys: Vec<u8> = cut.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
    anchor(&mut cut, m, e, at, &keys, 200).unwrap();
    cut.reload();
    (split, cut, e, m)
}

/// A figure's label and its numbers.
type Fig = (String, Vec<f64>);

/// Every line's run times and figures.
fn run_figures(w: &TrackWorld) -> Vec<Fig> {
    let mut out = vec![];
    for (l, ls) in w.svc.lines.iter().enumerate() {
        out.push((format!("line {l} ok {} trains {:?}", ls.ok, ls.trains), ls.round_trip.iter().chain(&ls.delay).copied().collect()));
        for (k, run) in ls.runs.iter().enumerate() {
            let mut v = vec![run.len, run.free.duration];
            v.extend(&run.stop_s);
            v.extend(run.limits.iter().flatten());
            out.push((format!("  run {k} stops {} limits {}", run.stop_s.len(), run.limits.len()), v));
            for lev in 0..SLOTS {
                let p = &run.prof[lev];
                let v = [p.duration].iter().chain(&p.arr).chain(&p.dep).chain(&run.stop_holds[lev]).copied().collect();
                out.push((format!("    {lev} stops {} {}", p.arr.len(), run.stop_holds[lev].len()), v));
            }
        }
    }
    out
}

/// Every capacity resource, by what it is and where (to 10 cm), without the ids of pieces a split renumbers, sorted.
fn cap_figures(w: &TrackWorld) -> Vec<Fig> {
    let mut out: Vec<Fig> = w
        .svc
        .cap
        .canonical()
        .into_iter()
        .map(|(res, us, rho, delay): (Resource, _, _, _)| {
            let who: Vec<_> = us.iter().map(|u| (u.line, u.run, u.owner, u.stop)).collect();
            let label = if res.kind == crate::track::capacity::ResKind::Section && res.node == u32::MAX {
                // (a plain Section's x,y is its first piece's midpoint, which shifts when turnbacks split the piece)
                format!("{:?} node {} users {who:?}", res.kind, res.node)
            } else {
                format!("{:?} node {} at {:.1},{:.1} users {who:?}", res.kind, res.node, res.x, res.y)
            };
            let coords = if res.kind == crate::track::capacity::ResKind::Section && res.node == u32::MAX { [0.0, 0.0] } else { [res.x, res.y] };
            (label, coords.iter().chain(&rho).chain(&delay).copied().chain(us.iter().flat_map(|u| [u.occ, u.at])).collect())
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// The two lists of figures agree: the same labels, every number within `rel` of its size (at least 10, so a place a
/// few metres into a run is held as closely as the run's length is: on a curve, to the millimetre its nodes are on).
fn agree(what: &str, a: &[Fig], b: &[Fig], rel: f64) {
    assert_eq!(a.len(), b.len(), "{what}: {a:?}\n{b:?}");
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.0, y.0, "{what}");
        assert_eq!(x.1.len(), y.1.len(), "{what}: {}", x.0);
        assert!(x.1.iter().zip(&y.1).all(|(p, q)| (p - q).abs() <= rel * p.abs().max(10.0)), "{what}: {}\n{:?}\n{:?}", x.0, x.1, y.1);
    }
}

#[test]
fn t4032_cut_runs_as_split() {
    for (single, curved) in [(false, false), (true, false), (false, true), (true, true)] {
        let (split, cut, e, m) = twins(single, curved);
        let what = format!("single {single} curved {curved}");
        // the cut is there: line 1's path and run go over two parts of the piece, through the cut's node
        let run = &cut.svc.lines[0].runs[0];
        assert_eq!(cut.net.line_path(0).len(), split.net.line_path(0).len(), "single {single}");
        assert!(run.nodes.contains(&m) && cut.net.node_ports[m as usize].n == 0);
        assert_eq!(run.piece_path(&cut.net), cut.net.line_path(0));
        assert!(!cut.net.line_broken[0] && cut.net.check_line(0).is_ok(), "a path in parts passes the line check");
        assert!(cut.net.d_of_piece(e).any(|d| d >= EXTRA_BASE));
        // and the fixture has power: a flat crossing on the cut piece, a following loss and (single) single track
        let kinds: Vec<String> = cap_figures(&cut).iter().map(|s| s.0.split(' ').next().unwrap().to_string()).collect();
        assert!(kinds.iter().any(|k| k == "Crossing"), "{kinds:?}");
        assert!(kinds.iter().any(|k| k == "Follow"), "{kinds:?}");
        assert_eq!(kinds.iter().any(|k| k == "SingleTrack"), single, "{kinds:?}");
        // a curve's limit and the piece's own on the cut piece
        assert!(!curved || run.limits.len() >= 4, "{:?}", run.limits);
        // a straight piece split is the same alignment to the bit; a curved one is fitted again, its length moving by
        // a fraction of a millimetre (the times and delays with it, by a few millionths)
        let rel = if curved { 2e-5 } else { 1e-12 };
        let len = |w: &TrackWorld| w.svc.lines[0].runs[0].len;
        assert!((len(&split) - len(&cut)).abs() < if curved { 1e-3 } else { 1e-9 }, "{what}: {} {}", len(&split), len(&cut));
        agree(&format!("runs, {what}"), &run_figures(&split), &run_figures(&cut), rel);
        agree(&format!("capacity, {what}"), &cap_figures(&split), &cap_figures(&cut), rel);
    }
}

/// Everything exact: each run's derived entries and offsets, the line figures and every resource to the bit.
fn exact(w: &TrackWorld) -> String {
    let mut s = String::new();
    for ls in &w.svc.lines {
        for run in &ls.runs {
            s += &format!("{:?} {:?} {:?} {:?}\n", run.segs, run.seg_off, run.nodes, run.prof.iter().map(|p| (&p.arr, &p.dep, p.duration)).collect::<Vec<_>>());
        }
        s += &format!("{:?} {:?} {:?}\n", ls.round_trip, ls.trains, ls.delay);
    }
    for x in w.svc.cap.canonical() {
        s += &format!("{x:?}\n");
    }
    s
}

#[test]
fn t4032_cut_ids_kept_by_edit_and_undo() {
    let (_, mut w, e, _) = twins(false, true);
    let before = exact(&w);
    let parts: Vec<u32> = w.net.d_of_piece(e).collect();
    // an edit of the cut piece itself (its speed limit) and its undo: the piece is derived again twice
    let mut d = w.net.edge_data(e).unwrap();
    d.limit = 80;
    w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
    assert_eq!(w.net.d_of_piece(e).collect::<Vec<_>>(), parts);
    assert_ne!(exact(&w), before, "the edit changed nothing");
    w.undo().unwrap().unwrap();
    assert_eq!(w.net.d_of_piece(e).collect::<Vec<_>>(), parts);
    assert_eq!(exact(&w), before);
    // a new piece takes track ids of its own, below the extra ids, and its undo leaves the cut's as they were
    let (p, q) = (node(&mut w, 0.0, -3000.0, 0), node(&mut w, 3000.0, -3000.0, 0));
    let f = edge(&mut w, p, q, &[], 0).unwrap();
    let fresh: Vec<u32> = w.net.d_of_piece(f).collect();
    assert!(!fresh.is_empty() && fresh.iter().all(|&d| d < EXTRA_BASE && !parts.contains(&d)), "{fresh:?} {parts:?}");
    for _ in 0..3 {
        w.undo().unwrap().unwrap();
    }
    assert_eq!(w.net.d_of_piece(e).collect::<Vec<_>>(), parts);
    assert_eq!(exact(&w), before);
}

/// A train's place across an edit is held in piece terms: a train running b to a on single track keeps it when the
/// piece is doubled, though its entry is then on the piece's other track (T-206's trains in flight).
#[test]
fn t4032_place_kept_when_single_is_doubled() {
    use super::super::service::{ground_at, offset_at};
    let mut w = world();
    // (the doubled piece is a middle one: a double end the line turns at would need a turnback)
    let ns: Vec<u32> = (0..4).map(|i| node(&mut w, i as f64 * 3000.0, 0.0, 0)).collect();
    let es: Vec<u32> = (0..3).map(|i| edge(&mut w, ns[i], ns[i + 1], &[], 0).unwrap()).collect();
    for &e in &es {
        let mut d = w.net.edge_data(e).unwrap();
        d.tracks = super::super::tracks::Tracks::new(1);
        w.apply(Op::Edge { id: e, data: Some(d) }).unwrap();
    }
    for &n in &ns {
        station(&mut w, n, 200);
    }
    let l = line(&mut w, &ns, [6.0, 4.0, 2.0]);
    let back = &w.svc.lines[l as usize].runs[1];
    let s = back.len * 0.6;
    let at = ground_at(&w.net, back, s).unwrap();
    let old = back.segs.clone();
    let mut d = w.net.edge_data(es[1]).unwrap();
    d.tracks = super::super::tracks::Tracks::new(2);
    w.apply(Op::Edge { id: es[1], data: Some(d) }).unwrap();
    assert!(!w.net.line_broken[l as usize]);
    let back = &w.svc.lines[l as usize].runs[1];
    assert_ne!(back.segs, old, "the return run is on the doubled piece's other track now");
    assert_eq!(offset_at(&w.net, back, at), Some(s));
}


/// T-4035: the twins with line 1 stopping at the new station as well: by the split twin's route through its station
/// node, by the anchor on the same path with the stop put in (a route to an anchor is stage f's). One edit each, from
/// twins already equal.
fn stopping_twins(single: bool, curved: bool) -> (TrackWorld, TrackWorld, u32, u32) {
    let (mut split, mut cut, e, m) = twins(single, curved);
    let mut stops = split.net.line_stops(1).to_vec();
    stops.insert(2, m);
    let mut d = split.net.line_data(1).unwrap();
    d.stops = stops.clone();
    d.path = split.net.route(&stops, crate::track::net::StopRules::NONE).unwrap();
    edit_line(&mut split, 1, d).unwrap();
    let mut d = cut.net.line_data(1).unwrap();
    d.stops = stops;
    edit_line(&mut cut, 1, d).map_err(|i| format!("{i:?}")).unwrap();
    split.reload();
    cut.reload();
    (split, cut, e, m)
}

/// T-4035 (stage e's capability): a station off the track, its platforms on the piece's tracks (an anchor), runs as
/// the same station at a node splitting the piece: a line stopping there, a line passing, a line crossing; run times,
/// stops, every capacity resource, its price and upkeep share agree; demand sees the stop (a running line's stop).
#[test]
fn t4035_anchor_runs_as_split_station() {
    for (single, curved) in [(false, false), (true, false), (false, true), (true, true)] {
        let what = format!("single {single} curved {curved}");
        let (split, cut, e, m) = stopping_twins(single, curved);
        assert_eq!(cut.net.node_ports[m as usize].n, 0, "{what}");
        assert_eq!(cut.net.anchor_of(m).map(|a| a.0), Some(e), "{what}");
        for w in [&split, &cut] {
            let ls = &w.svc.lines[1];
            assert!(ls.ok && !w.net.line_broken[1], "{what}");
            for run in &ls.runs {
                assert_eq!(run.stop_s.len(), 5, "{what}");
                let k = run.stop_idx[2] as usize;
                assert_eq!(run.nodes[k], m, "{what}: both runs stop at the station");
                assert!(!run.passes(2), "{what}");
            }
        }
        // the stop's platform stands at the anchor for both runs of both lines over it
        let at_m = |w: &TrackWorld| w.svc.cap.res.iter().filter(|r| r.kind == super::super::capacity::ResKind::Platform && r.node == m).count();
        assert_eq!(at_m(&cut), at_m(&split), "{what}");
        assert!(at_m(&cut) >= 1, "{what}");
        assert_eq!(cut.net.station_build_price(m), split.net.station_build_price(m), "{what}: price by its platforms' tracks");
        assert_eq!(cut.net.station_tracks(m), split.net.station_tracks(m), "{what}");
        assert_eq!(cut.net.one_platform(m), split.net.one_platform(m), "{what}: upkeep share");
        // (curved single, the refitted split moves a delay by some 3e-5 of itself)
        let rel = if curved { 5e-5 } else { 1e-12 };
        agree(&format!("runs, {what}"), &run_figures(&split), &run_figures(&cut), rel);
        agree(&format!("capacity, {what}"), &cap_figures(&split), &cap_figures(&cut), rel);
    }
}

/// T-4035: placing an anchor station is an edit whose undo gives every derived id and figure back to the bit, and
/// doing it again gives the placed figures again; an edit splitting its piece under it is refused.
#[test]
fn t4035_anchor_edit_and_undo() {
    let (mut w, e, s) = fixture(false, true);
    let before = exact(&w);
    let ids: Vec<u32> = w.net.d_of_piece(e).collect();
    let (nd, _, _) = w.net.split_plan(e, s).unwrap();
    let m = w.net.alloc_node();
    w.apply(Op::Node { id: m, data: Some(nd.clone()) }).unwrap();
    let keys: Vec<u8> = w.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
    let at = w.net.project(e, nd.x, nd.y).0;
    anchor(&mut w, m, e, at, &keys, 200).unwrap();
    let placed = exact(&w);
    let figures = (run_figures(&w), cap_figures(&w));
    assert_ne!(placed, before);
    assert!(w.net.d_of_piece(e).any(|d| d >= EXTRA_BASE), "the piece is cut at the anchor");
    assert!((w.net.node_heading[m as usize] - geom_heading(&w, e, at)).abs() < 1e-6, "its heading along its piece");
    w.undo().unwrap().unwrap();
    assert!(w.net.d_of_piece(e).all(|d| d < EXTRA_BASE));
    w.undo().unwrap().unwrap();
    assert_eq!(w.net.d_of_piece(e).collect::<Vec<_>>(), ids);
    assert_eq!(exact(&w), before, "undone to the bit");
    w.apply(Op::Node { id: m, data: Some(nd) }).unwrap();
    anchor(&mut w, m, e, at, &keys, 200).unwrap();
    // (its extra ids come off the free list in another order: derived ids are compiled, not restored)
    agree("placed again", &run_figures(&w), &figures.0, 0.0);
    agree("placed again", &cap_figures(&w), &figures.1, 0.0);
    let bytes = super::super::save::encode(&w.net);
    // T-4037: a split of the piece beside it keeps the anchor on its half and the paths in parts, undone to the bit
    let (n2, e2) = (w.net.alloc_node(), w.net.alloc_edge());
    w.apply(Op::Split { edge: e, s: at / 2.0, node: n2, new_edge: e2 }).unwrap();
    let (on, mid) = w.net.anchor_of(m).unwrap();
    assert!(on == e2 && (mid - at / 2.0).abs() < 2.5, "{on} {mid}");
    assert!((0..w.net.line_count() as u32).all(|l| !w.net.line_ok(l) || w.net.check_line(l).is_ok()));
    w.undo().unwrap().unwrap();
    // (records to the bit; the cut's extra ids come off the free list again and a crossing's place is found again to
    // 1e-14, so compare figures, not ids)
    assert_eq!(super::super::save::encode(&w.net), bytes);
    agree("split undone", &run_figures(&w), &figures.0, 1e-12);
    agree("split undone", &cap_figures(&w), &figures.1, 1e-12);
}

fn geom_heading(w: &TrackWorld, e: u32, s: f64) -> f64 {
    super::super::geom::pos_at(w.net.edge_pieces(e), s).2
}

/// T-4035: an anchor saves its platforms' tracks (platform bit 1) and loads them back, the figures the same.
#[test]
fn t4035_anchor_saved_and_loaded() {
    let (_, cut, _, m) = stopping_twins(false, false);
    let bytes = super::super::save::encode(&cut.net);
    let (net, unread) = super::super::save::decode_read(&bytes).unwrap();
    assert_eq!(unread, 0, "nothing unread");
    let mut back = TrackWorld::new(net);
    back.reload();
    assert_eq!(back.net.station_data(m).map(|d| d.at), cut.net.station_data(m).map(|d| d.at));
    assert_eq!(exact(&back), exact(&cut));
    assert_eq!(super::super::save::encode(&back.net), bytes);
}

/// T-4035: an anchor placed as an edit (the incremental derive and settle g's tool will take) gives the figures the
/// same world gives derived from scratch.
#[test]
fn t4035_anchor_placed_incrementally_as_reloaded() {
    for single in [false, true] {
        let (mut w, e, s) = fixture(single, false);
        let (nd, _, _) = w.net.split_plan(e, s).unwrap();
        let m = w.net.alloc_node();
        let keys: Vec<u8> = w.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
        let at = w.net.project(e, nd.x, nd.y).0;
        w.apply(Op::Batch(vec![Op::Node { id: m, data: Some(nd) }])).unwrap();
        anchor(&mut w, m, e, at, &keys, 200).unwrap();
        let (runs, caps) = (run_figures(&w), cap_figures(&w));
        w.reload();
        agree(&format!("single {single}"), &runs, &run_figures(&w), 1e-12);
        agree(&format!("single {single}"), &caps, &cap_figures(&w), 1e-12);
    }
}

/// T-4037: a path entry names a part of a cut track. Each part's entry maps to its derived entry and back (both ways,
/// every track of the cut piece, both directions); a line passing the anchor has its path in parts (the anchor's edit
/// wrote it so), one entry to one derived entry of its run; and it saves the part in the slot varint and loads the same
/// entries, re-saved to the same bytes.
#[test]
fn t4037_path_over_parts() {
    use crate::track::net::{path_edge, path_part, with_part};
    let (_, cut, e, m) = twins(false, false);
    let net = &cut.net;
    for t in net.piece_tracks(e) {
        for dir in (0..2).filter(|&dir| net.track_of(net.track_entry(t, dir)) == Some(t)) {
            for k in 0..2 {
                let p = with_part(net.track_entry(t, dir), k);
                let x = net.d_entry(p).unwrap();
                assert_eq!(net.d_path_entry(x), p, "track {t:?} dir {dir} part {k}");
                let (a, b) = net.d_nodes(x);
                assert!((k == 0) == (if dir == 0 { b == m } else { a == m }), "part {k} dir {dir}: the anchor at its end on the cut side");
                assert_eq!(net.path_nodes(p), (a, b), "a path entry's nodes are its part's");
            }
            assert!(net.d_entry(with_part(net.track_entry(t, dir), 2)).is_none(), "a part past the cuts names nothing");
        }
    }
    // line 0 passes the anchor: its path names both parts of the piece, each entry its run's derived entry
    let path = net.line_path(0).to_vec();
    assert_eq!(path.iter().filter(|&&p| path_edge(p) == e).map(|&p| path_part(p)).collect::<Vec<_>>().len(), 2);
    let segs = &cut.svc.lines[0].runs[0].segs;
    assert_eq!(segs.len(), path.len());
    assert!(path.iter().zip(segs).all(|(&p, &x)| net.d_entry(p) == Some(x)), "one entry to one derived entry");
    // saved and loaded with its parts
    let bytes = super::super::save::encode(net);
    let (back, unread) = super::super::save::decode_read(&bytes).unwrap();
    assert_eq!(unread, 0, "nothing unread");
    assert_eq!(back.line_path(0), &path[..]);
    assert!(back.line_path(0).iter().any(|&p| path_part(p) == 1));
    assert_eq!(super::super::save::encode(&back), bytes);
}

#[path = "legacy_merge_tests.rs"]
mod merge;

#[path = "derived_route_tests.rs"]
mod route;
