//! T-3973: a track open only to some lines.

use super::*;
use crate::track::net::PathEntry;
use crate::track::tests::{edge, line, node, station, world};

/// A and B joined by AB, a straight single track, and by a way round over C (BC then CA), each a single track.
fn ring() -> (TrackApi, [u32; 3], [u32; 3]) {
    let mut w = world();
    let n = [node(&mut w, 0.0, 0.0, 0), node(&mut w, 3000.0, 0.0, 0), node(&mut w, 1500.0, 3000.0, 0)];
    let e = [
        edge(&mut w, n[0], n[1], &[], 0).unwrap(),
        edge(&mut w, n[1], n[2], &[(5000.0, 0.0), (5000.0, 3000.0)], 0).unwrap(),
        edge(&mut w, n[2], n[0], &[(-2000.0, 3000.0), (-2000.0, 0.0)], 0).unwrap(),
    ];
    for &x in &e {
        let mut d = w.net.edge_data(x).unwrap();
        d.tracks = crate::track::tracks::Tracks::new(1);
        w.apply(Op::Edge { id: x, data: Some(d) }).unwrap();
    }
    for &x in &n {
        station(&mut w, x, 200);
    }
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.w = w;
    (a, n, e)
}

fn uses(a: &TrackApi, l: u32, e: u32) -> bool {
    a.w.net.line_path(l).iter().any(|&p: &PathEntry| crate::track::net::path_edge(p) == e)
}

/// The express's track is the express's: the local that ran on it goes round, a line made after goes round, and a line
/// with no other way refuses it by name. Saved and loaded, the purpose is the same, and undo takes it back.
#[test]
fn a_track_for_some_lines_sends_the_others_round() {
    let (mut a, n, e) = ring();
    let express = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    let local = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    assert!(uses(&a, express, e[0]) && uses(&a, local, e[0]));
    assert_eq!(a.track_purpose_effects(&[e[0]], &[0], &[express], false), vec![local as f64, 1.0, 0.0], "the local would go round");
    assert_eq!(a.set_tracks_purpose(&[e[0]], &[0], &[express], false), 0, "{}", a.issues());
    assert_eq!(a.track_purposes(), vec![e[0], 0, 1, express]);
    assert!(uses(&a, express, e[0]) && !uses(&a, local, e[0]), "the local runs round by C");
    assert!(a.w.net.line_path(local).len() == 2 && !a.w.net.line_broken[local as usize]);
    // undo puts the track open and the local back on it, one step
    assert_eq!(a.undo(), 0);
    assert!(a.track_purposes().is_empty() && uses(&a, local, e[0]));
    assert_eq!(a.set_tracks_purpose(&[e[0]], &[0], &[express], false), 0);
    // a line made now is routed round too
    let fresh = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    assert!(!uses(&a, fresh, e[0]), "a new line is in no purpose's list");
    // the purpose survives a save, the lines under their dense ids
    let bytes = crate::track::save::encode(&a.w.net);
    let back = crate::track::save::decode(&bytes).unwrap();
    assert_eq!(back.only_lines(back.edge_recs[e[0] as usize].recs()[0].only), &[express]);
    assert_eq!(crate::track::save::encode(&back), bytes, "and writes again as it was");
    // taking the express off the track opens it to any line when it goes
    assert_eq!(a.remove_line(express), 0, "{}", a.issues());
    assert!(a.track_purposes().is_empty(), "no line is left in the purpose: any line");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.track_purposes(), vec![e[0], 0, 1, express], "undo brings the line and its purpose back");
}

#[test]
fn a_line_with_no_other_way_refuses_a_purpose_naming_it() {
    let (mut a, n, e) = ring();
    let express = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    let local = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    a.w.apply(Op::DeleteEdge { id: e[1] }).unwrap();
    assert_eq!(a.track_purpose_effects(&[e[0]], &[0], &[express], false), vec![local as f64, 0.0, 0.0]);
    // T-5417: setting a track purpose with no other way succeeds and reports Broken (undo restores)
    assert_eq!(a.set_tracks_purpose(&[e[0]], &[0], &[express], false), 0, "{}", a.issues());
    assert!(a.line_broken(local));
    assert_eq!(a.edit_impact(), vec![local as f64, 1.0, 0.0]);
    assert_eq!(a.undo(), 0);
    assert!(a.track_purposes().is_empty(), "undo restores");
}

/// A line whose partner track is closed to it by a purpose keeps its return over another way; when that way goes, the
/// line has none, and an edit anywhere looks for one again, as it does where one-way track leaves a line none.
#[test]
fn a_line_whose_return_is_closed_by_a_purpose_is_looked_at_again() {
    let mut w = world();
    let n = [node(&mut w, 0.0, 0.0, 0), node(&mut w, 3000.0, 0.0, 0), node(&mut w, 1500.0, 3000.0, 0)];
    let m = node(&mut w, 5000.0, 1500.0, 0);
    let e0 = edge(&mut w, n[0], n[1], &[], 0).unwrap();
    edge(&mut w, n[1], m, &[(5000.0, 0.0)], 0).unwrap();
    let del = edge(&mut w, m, n[2], &[(5000.0, 3000.0)], 0).unwrap();
    edge(&mut w, n[2], n[0], &[(-2000.0, 3000.0), (-2000.0, 0.0)], 0).unwrap();
    for &x in &n {
        station(&mut w, x, 200);
    }
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.w = w;
    let (l, other) = (line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]), line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]));
    assert!(a.w.net.back_watch(&[]).is_empty(), "double track, no purpose, nothing to look for");
    // the track the line comes back on: whichever slot's purpose leaves the line on the piece and shuts its partner
    let shut = (0..2u8).any(|slot| {
        let kept = a.set_tracks_purpose(&[e0], &[slot], &[other], false) == 0;
        let on = a.w.net.line_path(l)[0];
        let ok = kept && crate::track::net::path_edge(on) == e0 && a.w.net.partner_entry(on).is_some_and(|q| !a.w.net.open_to(q, Some(l)));
        if !ok && kept {
            assert_eq!(a.undo(), 0);
        }
        ok
    });
    assert!(shut, "{}", a.issues());
    assert!(a.w.net.line_back[l as usize].is_some(), "it comes back round by C");
    a.w.apply(Op::DeleteEdge { id: del }).unwrap();
    assert!(a.w.net.line_broken[l as usize], "line is broken now");
}

/// A line that is gone or a hidden twin is no line a track can be kept for (its id would open the track to the next line
/// made), and looking at an edit, or one refused, leaves no set behind: with no set the routes cost one test.
#[test]
fn a_purpose_names_live_lines_and_a_look_leaves_no_set() {
    let (mut a, n, e) = ring();
    let express = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    let local = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    assert_ne!(a.set_tracks_purpose(&[e[0]], &[0], &[express, 99], false), 0, "no line 99");
    assert_eq!(a.issue_kinds(), "NoSuchLine");
    assert_eq!(a.track_purpose_effects(&[e[0]], &[0], &[express], false), vec![local as f64, 1.0, 0.0]);
    assert!(a.w.net.only_sets.is_empty(), "a look keeps no set");
    a.w.apply(Op::DeleteEdge { id: e[1] }).unwrap();
    // T-5417: setting a purpose with no other way succeeds and reports Broken; undo restores
    assert_eq!(a.set_tracks_purpose(&[e[0]], &[0], &[express], false), 0, "{}", a.issues());
    assert!(a.line_broken(local));
    assert_eq!(a.undo(), 0);
    assert!(a.track_purposes().is_empty(), "undo restores");
}

/// A piece's two ids that name the same lines once one is gone are one entry of the save's table, so a save written again is
/// the same bytes; a damaged save naming a line it does not hold is trimmed, and a track left with none is open to any line.
#[test]
fn saved_line_sets_are_one_entry_each_and_a_damaged_one_is_trimmed() {
    let (mut a, n, e) = ring();
    let express = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    let local = line(&mut a.w, &[n[1], n[2]], [8.0, 4.0, 2.0]);
    assert_eq!(a.set_tracks_purpose(&[e[0]], &[0], &[express, local], false), 0, "{}", a.issues());
    assert_eq!(a.set_tracks_purpose(&[e[1]], &[0], &[express], false), 0, "{}", a.issues());
    a.w.net.set_line(local, None).unwrap();
    assert_eq!(a.w.net.only_sets.len(), 2);
    let bytes = crate::track::save::encode(&a.w.net);
    let back = crate::track::save::decode(&bytes).unwrap();
    assert_eq!(back.only_sets, vec![vec![express]], "the two sets are one");
    assert_eq!(crate::track::save::encode(&back), bytes);
    // a set naming lines past the ones the save holds
    let mut net = back;
    let (k, set) = (net.only_sets.len() as u16, vec![express, 7, 9]);
    net.only_sets.push(set);
    let gone = net.only_id(&[8]);
    net.only_sets[gone as usize - 1] = vec![8];
    let mut d = net.edge_data(e[2]).unwrap();
    d.tracks.recs_mut()[0].only = gone;
    net.set_edge(e[2], Some(d)).unwrap();
    net.trim_only_sets(net.line_count() as u32).unwrap();
    assert_eq!(net.only_sets[k as usize], vec![express], "the lines it holds stay");
    assert_eq!(net.edge_recs[e[2] as usize].recs()[0].only, 0, "a track left with none is open to any line");
    assert_eq!(net.only_lines(net.edge_recs[e[0] as usize].recs()[0].only), &[express]);
}
