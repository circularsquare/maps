//! T-4032: a track cut inside its piece (a derived node with no ports) runs as the same piece split at a node: run
//! times, stops, line figures and every capacity resource agree; an edit of the cut piece and its undo keep every
//! derived id and figure; extra ids never meet a track id.

use super::super::capacity::Resource;
use super::super::params::SLOTS;
use super::super::tests::{edge, line, node, station, world};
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

/// The twins: the piece split at a node (`Op::Split`), and the piece cut there at a node of its own with no ports.
fn twins(single: bool, curved: bool) -> (TrackWorld, TrackWorld, u32, u32) {
    let (mut split, e, s) = fixture(single, curved);
    let (nd, _, _) = split.net.split_plan(e, s).unwrap();
    let (node_id, new_edge) = (split.net.alloc_node(), split.net.alloc_edge());
    split.apply(Op::Split { edge: e, s, node: node_id, new_edge }).unwrap();
    split.reload();
    let (mut cut, e2, s2) = fixture(single, curved);
    assert_eq!((e2, s2), (e, s));
    let m = cut.net.alloc_node();
    assert_eq!(m, node_id);
    cut.apply(Op::Node { id: m, data: Some(nd.clone()) }).unwrap();
    // the cut where the split put its node (a split snaps to a piece end within 2 m)
    let at = cut.net.project(e, nd.x, nd.y).0;
    cut.net.cut_piece(e, at, m);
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
            let label = format!("{:?} node {} at {:.1},{:.1} users {who:?}", res.kind, res.node, res.x, res.y);
            (label, [res.x, res.y].iter().chain(&rho).chain(&delay).copied().chain(us.iter().flat_map(|u| [u.occ, u.at])).collect())
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// The two lists of figures agree: the same labels, every number within `rel` of its size (at least 1).
fn agree(what: &str, a: &[Fig], b: &[Fig], rel: f64) {
    assert_eq!(a.len(), b.len(), "{what}: {a:?}\n{b:?}");
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.0, y.0, "{what}");
        assert_eq!(x.1.len(), y.1.len(), "{what}: {}", x.0);
        assert!(x.1.iter().zip(&y.1).all(|(p, q)| (p - q).abs() <= rel * p.abs().max(1.0)), "{what}: {}\n{:?}\n{:?}", x.0, x.1, y.1);
    }
}

#[test]
fn t4032_cut_runs_as_split() {
    for (single, curved) in [(false, false), (true, false), (false, true), (true, true)] {
        let (split, cut, e, m) = twins(single, curved);
        let what = format!("single {single} curved {curved}");
        // the cut is there: line 1's run goes over two parts of the piece, through the cut's node
        let run = &cut.svc.lines[0].runs[0];
        assert_eq!(run.segs.len(), cut.net.line_path(0).len() + 1, "single {single}");
        assert!(run.nodes.contains(&m) && cut.net.node_ports[m as usize].n == 0);
        assert_eq!(run.piece_path(&cut.net), cut.net.line_path(0));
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
    let ns: Vec<u32> = (0..3).map(|i| node(&mut w, i as f64 * 3000.0, 0.0, 0)).collect();
    let es: Vec<u32> = (0..2).map(|i| edge(&mut w, ns[i], ns[i + 1], &[], 0).unwrap()).collect();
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
    let s = back.len * 0.75;
    let at = ground_at(&w.net, back, s).unwrap();
    let old = back.segs.clone();
    let mut d = w.net.edge_data(es[0]).unwrap();
    d.tracks = super::super::tracks::Tracks::new(2);
    w.apply(Op::Edge { id: es[0], data: Some(d) }).unwrap();
    let back = &w.svc.lines[l as usize].runs[1];
    assert_ne!(back.segs, old, "the return run is on the doubled piece's other track now");
    assert_eq!(offset_at(&w.net, back, at), Some(s));
}
