//! T-3333: a line run on both pairs of quad track through a hidden twin.

use super::*;
use crate::track::twin::Twin;

fn live(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect()
}
fn track_at(a: &TrackApi, x: f64, y: f64) -> u32 {
    live(a).into_iter().min_by(|&p, &q| a.w.net.project(p, x, y).1.total_cmp(&a.w.net.project(q, x, y).1)).unwrap()
}
pub(super) fn station(a: &mut TrackApi, x: f64, y: f64, name: &str) -> u32 {
    assert_eq!(a.add_station(2, track_at(a, x, y), x, y, 200, name.into()), 0, "{}", a.issues());
    a.settle_owed(); // T-4272: its services after its answer
    (0..a.w.net.node_count() as u32)
        .filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0)
        .min_by(|&p, &q| {
            let d = |n: u32| (a.w.net.node_x[n as usize] - x).hypot(a.w.net.node_y[n as usize] - y);
            d(p).total_cmp(&d(q))
        })
        .unwrap()
}
fn trains(a: &TrackApi, l: u32) -> [u32; 3] {
    a.w.net.line_trains[l as usize].unwrap()
}

/// A 4 km quad stretch with a line on its drawn pair between West, Mid and East.
pub(super) fn quad_line() -> (TrackApi, u32, Vec<u32>) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.old_quads = true;
    a.set_route_tangent(true);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
    let stops: Vec<u32> = [(500.0, "West"), (2000.0, "Mid"), (3500.0, "East")].iter().map(|&(x, n)| station(&mut a, x, 0.0, n)).collect();
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &stops, 6, 4, 2, 30.0, 180.0, 0, 0xff0000, "Q".into()), 0, "{}", a.issues());
    (a, id, stops)
}

#[test]
fn t3333_a_line_runs_on_both_pairs_once_every_stop_has_a_twin() {
    let (mut a, l, stops) = quad_line();
    assert!(!a.line_pairs_ok(l), "no stations on the other pair yet");
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 2, "on, one pair for now");
    assert_eq!(a.line_pairs_why(l), vec![1.0, 0.0], "West has nothing beside it");
    assert_eq!(trains(&a, l), [6, 4, 2], "the whole line's trains");
    let west = station(&mut a, 500.0, QUAD_SPACING, "x");
    let mid = station(&mut a, 2000.0, QUAD_SPACING, "x");
    assert_eq!(a.line_pairs_why(l), vec![1.0, 2.0], "East next");
    assert_eq!(a.line_twin(l), -1);
    let east = station(&mut a, 3500.0, QUAD_SPACING, "x");
    // the station's own edit split the line and made its twin
    assert_eq!(a.line_pairs(l), 1, "{:?}", a.line_pairs_why(l));
    let t = a.line_twin(l) as u32;
    assert_eq!(a.line_twin_of(t), l as i32);
    assert_eq!(a.w.net.line_stops(t), &[west, mid, east]);
    assert_eq!(a.w.net.line_stops(l), &stops[..], "the line keeps its own stops");
    assert_eq!(trains(&a, l), [3, 2, 1], "one pair's trains");
    assert_eq!(trains(&a, t), [3, 2, 1]);
    let (lp, tp) = (a.w.net.line_path(l).to_vec(), a.w.net.line_path(t).to_vec());
    assert!(lp.iter().all(|p| !tp.contains(p)), "each pair its own track");
    assert!(a.w.svc.lines[t as usize].ok && a.w.svc.lines[l as usize].ok);
    assert_eq!(a.w.net.line_colour[t as usize], 0xff0000);
    // departures half a headway apart
    let (pp, tq, tph) = (a.w.net.line_phase_of(l), a.w.net.line_phase_of(t), a.w.net.line_tph[l as usize]);
    for lev in 0..3 {
        if tph[lev] > 0.0 {
            let h = 3600.0 / tph[lev] as f64;
            let d = (tq[lev] as f64 - pp[lev] as f64).rem_euclid(h);
            assert!((d - h / 2.0).abs() < 1.0, "level {lev}: {d} of {h}");
        }
    }
    // the whole line's counts, half for each pair
    assert_eq!(a.set_train_counts(l, 9, 4, 2), 0, "{}", a.issues());
    assert_eq!((trains(&a, l), trains(&a, t)), ([5, 2, 1], [5, 2, 1]));
    assert_eq!(a.undo(), 0);
    assert_eq!((trains(&a, l), trains(&a, t)), ([3, 2, 1], [3, 2, 1]));
    // a stop's twin taken away: one pair again, with the whole line's trains, and a reason
    assert_eq!(a.remove_station(mid), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 2);
    assert_eq!(a.line_pairs_why(l), vec![1.0, 1.0], "Mid has nothing beside it");
    assert_eq!(a.line_twin(l), -1, "the twin goes");
    assert!(!(0..a.w.net.line_count() as u32).any(|x| a.w.net.line_ok(x) && a.w.net.is_twin(x)));
    assert_eq!(trains(&a, l), [6, 4, 2]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_pairs(l), 1);
    assert_eq!(a.line_twin(l), t as i32, "undo brings the same twin back");
    assert_eq!(trains(&a, l), [3, 2, 1]);
    // off: the twin goes and the line runs the whole line's trains
    assert_eq!(a.set_line_pairs(l, false), 0, "{}", a.issues());
    assert_eq!((a.line_pairs(l), a.line_twin(l)), (0, -1));
    assert_eq!(trains(&a, l), [6, 4, 2]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_twin(l), t as i32);
    // removing the line takes its twin with it
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    assert!(!a.w.net.line_ok(t));
    assert_eq!(a.undo(), 0);
    assert!(a.w.net.line_ok(t) && a.line_twin(l) == t as i32);
}

#[test]
fn t3333_headways_and_saves() {
    let (mut a, l, _) = quad_line();
    for x in [500.0, 2000.0, 3500.0] {
        station(&mut a, x, QUAD_SPACING, "x");
    }
    assert_eq!(a.set_auto_headway(l, 300, 600, 0), 0, "{}", a.issues());
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    let t = a.line_twin(l) as u32;
    assert_eq!(a.w.net.line_auto[l as usize], Some([600, 1200, 0]), "each pair every 10 minutes");
    assert_eq!(a.w.net.line_auto[t as usize], Some([600, 1200, 0]));
    assert_eq!(a.set_auto_headway(l, 240, 600, 0), 0);
    assert_eq!(a.w.net.line_auto[t as usize], Some([480, 1200, 0]));
    let bytes = save::encode(&a.w.net);
    let (net, unread) = save::decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(net.line_twin_of(l), Twin::Parent { split: true });
    assert_eq!(net.line_twin_of(t), Twin::Of(l));
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!((b.line_pairs(l), b.line_twin(l)), (1, t as i32));
    // a save without the block has no line on two pairs
    let mut c = TrackApi::new(-73.985, 40.758, true);
    let (mut a2, l2, _) = quad_line();
    assert!(!save::encode(&a2.w.net).windows(4).any(|w| w == b"LTW1"));
    assert_eq!(a2.set_line_pairs(l2, true), 0);
    assert!(save::encode(&a2.w.net).windows(4).any(|w| w == b"LTW1"), "on alone is kept too");
    assert!(c.load(&save::encode(&a2.w.net)));
    assert_eq!(c.line_pairs(l2), 2);
}

/// Built track: the twin runs only once the other pair is built too.
#[test]
fn t3333_built_line_waits_for_the_other_pair() {
    let (mut a, l, _) = quad_line();
    let drawn: Vec<u32> = live(&a).into_iter().filter(|&e| a.w.net.node_y[a.w.net.edge_a[e as usize] as usize].abs() < 1.0 && a.w.net.node_y[a.w.net.edge_b[e as usize] as usize].abs() < 1.0).collect();
    let stops = a.w.net.line_stops(l).to_vec();
    a.cash = 1e9;
    assert_eq!(a.construct(&drawn, &stops), 0, "{}", a.issues());
    assert!(a.w.net.line_constructed(l));
    let twins: Vec<u32> = [500.0, 2000.0, 3500.0].iter().map(|&x| station(&mut a, x, QUAD_SPACING, "x")).collect();
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs_why(l), vec![4.0, 0.0]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 1, "{:?}", a.line_pairs_why(l));
    assert_eq!(a.w.net.line_stops(a.line_twin(l) as u32), &twins[..]);
}

/// T-3297: a game turned over to the other running side keeps its line on both pairs.
#[test]
fn t3333_a_flip_keeps_both_pairs() {
    let (mut a, l, _) = quad_line();
    for x in [500.0, 2000.0, 3500.0] {
        station(&mut a, x, QUAD_SPACING, "x");
    }
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    let t = a.line_twin(l) as u32;
    a.flip_right_hand();
    assert_eq!((a.line_pairs(l), a.line_twin(l)), (1, t as i32), "{:?}", a.line_pairs_why(l));
    assert!(a.w.svc.lines[l as usize].ok && a.w.svc.lines[t as usize].ok);
}

/// T-3356: a station beside a stop is any station of its complex on the pair beside, as a player
/// places them (clicked a few tens of metres off level); one past the complex counts once linked.
#[test]
fn t3356_stations_beside_are_the_complex_on_the_other_pair() {
    let (mut a, l, stops) = quad_line();
    let west = station(&mut a, 500.0 + 35.0, QUAD_SPACING, "x");
    let mid = station(&mut a, 2000.0 - 140.0, QUAD_SPACING, "x");
    // 400 m on from East with 200 m platforms: 200 m between their ends, not one complex
    let far = station(&mut a, 3500.0 - 400.0, QUAD_SPACING, "x");
    assert!(a.w.net.complex_of(mid).contains(&stops[1]), "Mid's platforms overlap");
    assert_eq!(a.w.net.station_beside(stops[0]), Some(west));
    assert_eq!(a.w.net.station_beside(stops[1]), Some(mid));
    assert_eq!(a.w.net.station_beside(stops[2]), None);
    assert!(!a.line_pairs_ok(l));
    assert_eq!(a.link_stations(stops[2], far), 0, "{}", a.issues());
    assert_eq!(a.w.net.station_beside(stops[2]), Some(far), "linked into East's complex");
    assert!(a.line_pairs_ok(l));
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    let t = a.line_twin(l) as u32;
    assert_eq!(a.w.net.line_stops(t), &[west, mid, far]);
    // a station of the complex on the same pair is never beside
    let (mut b, _, s2) = quad_line();
    let on = station(&mut b, 2000.0 + 230.0, 0.0, "x");
    assert!(b.w.net.complex_of(s2[1]).contains(&on));
    assert_eq!(b.w.net.station_beside(s2[1]), None);
}

/// T-4048: separating two stations of one complex keeps the distance rule from joining them, one
/// undoable edit; removing one of them takes the pair with it and its undo brings it back; a save keeps it.
#[test]
fn t4048_separated_stations_stay_apart() {
    let (mut a, _, stops) = quad_line();
    // (T-5034: a blueprint station beside would take it as a stop of its own; a built one leaves it a station named alike)
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mid = station(&mut a, 2000.0, QUAD_SPACING, "x");
    let pair = vec![mid.min(stops[1]), mid.max(stops[1])];
    assert!(a.w.net.complex_of(mid).contains(&stops[1]));
    assert_eq!(a.separate(mid, stops[1], &[mid, stops[1]]), 0, "{}", a.issues());
    assert!(!a.w.net.complex_of(mid).contains(&stops[1]), "kept apart");
    assert_eq!(a.station_apart(), pair);
    assert_eq!(a.separate(mid, stops[1], &[stops[1], mid]), 1, "nothing more to do");
    assert_eq!(a.undo(), 0);
    assert!(a.w.net.complex_of(mid).contains(&stops[1]), "the undo joins them again");
    assert_eq!(a.redo(), 0);
    assert_eq!(a.station_apart(), pair);
    assert_eq!(a.remove_station(mid), 0, "{}", a.issues());
    assert!(a.w.net.apart.is_empty(), "the pair goes with the station");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.station_apart(), pair, "and comes back with it");
    // a link between them is removed the same way, the distance rule kept off too
    assert_eq!(a.link_stations(mid, stops[1]), 0, "{}", a.issues());
    let bytes = a.save();
    assert!(a.load(&bytes));
    let kept = a.station_apart();
    assert_eq!(kept.len(), 2, "the save keeps it");
    assert_eq!(a.station_links(), kept, "and the link");
    assert_eq!(a.separate(kept[0], kept[1], &[]), 0, "{}", a.issues());
    assert!(a.station_links().is_empty() && !a.w.net.complex_of(kept[0]).contains(&kept[1]));
    assert_eq!(a.undo(), 0);
    assert_eq!(a.station_links(), kept, "the undo puts the passage back");
}

/// T-4048: a passage removed and then paid for again (off the history) leaves that removal's undo nothing to do,
/// so the undo takes the edit before it, and the redo makes that edit again.
#[test]
fn t4048_an_undo_passes_a_removal_a_new_passage_undid() {
    let (mut a, _, stops) = quad_line();
    let far = station(&mut a, 2400.0, QUAD_SPACING, "x");
    assert!(!a.w.net.complex_of(far).contains(&stops[1]), "400 m on: no complex by distance");
    assert_eq!(a.link_stations(stops[1], far), 0, "{}", a.issues());
    let z = station(&mut a, 3000.0, QUAD_SPACING, "z");
    assert_eq!(a.separate(stops[1], far, &[]), 0, "{}", a.issues());
    assert!(a.station_links().is_empty());
    assert_eq!(a.link_stations(stops[1], far), 0, "{}", a.issues());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(!a.w.net.is_station(z), "the undo takes the station placed before the removal");
    assert_eq!(a.station_links().len(), 2, "and leaves the passage");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert!(a.w.net.is_station(z), "the redo places it again");
    assert_eq!(a.station_links().len(), 2);
}

/// T-4260: with only that removal on the history, there is nothing to undo once its passage is paid for again.
#[test]
fn t4260_no_undo_is_offered_for_a_removal_a_new_passage_undid() {
    let (mut a, _, stops) = quad_line();
    let far = station(&mut a, 2400.0, QUAD_SPACING, "x");
    assert_eq!(a.link_stations(stops[1], far), 0, "{}", a.issues());
    // a load starts with no history
    let bytes = a.save();
    let mut a = TrackApi::new(-73.985, 40.758, true);
    assert!(a.load(&bytes));
    assert!(!a.w.can_undo());
    assert_eq!(a.separate(stops[1], far, &[]), 0, "{}", a.issues());
    assert!(a.w.can_undo(), "the removal can be undone");
    assert_eq!(a.link_stations(stops[1], far), 0, "{}", a.issues());
    assert!(!a.w.can_undo(), "its passage is back: nothing to undo");
}

/// T-4048: a separated pair that a move takes out of joining range is let go in that move (its undo keeps the
/// pair); brought near again, the two join as any two stations do. A move that keeps them near keeps them apart.
#[test]
fn t4048_a_move_out_of_range_lets_a_separated_pair_go() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    for y in [0.0, 30.0] {
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 1000.0, y, 0.0], &[], 2, false), 0, "{}", a.issues());
    }
    let (s, t) = (station(&mut a, 500.0, 0.0, "S"), station(&mut a, 500.0, 30.0, "T"));
    assert!(a.w.net.complex_of(s).contains(&t), "30 m apart: one complex");
    assert_eq!(a.separate(s, t, &[s, t]), 0, "{}", a.issues());
    assert!(!a.w.net.complex_of(s).contains(&t));
    // T's whole stretch: its two ends and its station
    let net = &a.w.net;
    let stretch: Vec<u32> = (0..net.node_count() as u32).filter(|&n| net.node_ok(n) && (net.node_y[n as usize] - 30.0).abs() < 1.0).collect();
    assert_eq!(stretch.len(), 3, "{stretch:?}");
    assert_eq!(a.move_nodes(&stretch, 20.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.station_apart().len(), 2, "still near: still apart");
    assert_eq!(a.move_nodes(&stretch, 0.0, 2000.0), 0, "{}", a.issues());
    assert!(a.station_apart().is_empty(), "2 km off: let go");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.station_apart().len(), 2, "the undo keeps the pair");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert!(a.station_apart().is_empty());
    assert_eq!(a.move_nodes(&stretch, 0.0, -2000.0), 0, "{}", a.issues());
    assert!(a.w.net.complex_of(s).contains(&t), "near again: one complex");
}

/// T-3521: weekend counts are the whole line's as the player sets them, so a line split onto
/// both pairs keeps showing the same counts, each pair running half, and its twin runs the same;
/// back on one pair the line runs them whole again.
#[test]
fn t3333_weekend_counts_split_with_the_line() {
    let (mut a, l, _) = quad_line();
    assert_eq!(a.set_line_weekend_counts(l, 8, 4, 2), 0, "{}", a.issues());
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    for x in [500.0, 2000.0, 3500.0] {
        station(&mut a, x, QUAD_SPACING, "x");
    }
    assert_eq!(a.line_pairs(l), 1);
    let t = a.line_twin(l) as u32;
    assert_eq!(a.line_weekend(l)[2..5], [8.0, 4.0, 2.0], "the whole line's, as set");
    assert_eq!(a.w.net.line_weekend[t as usize], a.w.net.line_weekend[l as usize], "the twin runs the other pair's");
    // set on both pairs: half each
    assert_eq!(a.set_line_weekend_counts(l, 10, 4, 2), 0, "{}", a.issues());
    assert!(a.step_is_service(false), "the twin follows in a weekend edit, which settles only the weekends");
    assert_eq!(a.w.net.line_weekend[l as usize].counts, Some([5, 2, 1]));
    assert_eq!(a.w.net.line_weekend[t as usize], a.w.net.line_weekend[l as usize]);
    assert_eq!(a.set_line_pairs(l, false), 0, "{}", a.issues());
    assert_eq!(a.line_weekend(l)[2..5], [10.0, 4.0, 2.0], "the whole line's on one pair");
}

/// The two pairs' trains take even turns on a weekend too: the twin's departures half that day's
/// headway after its parent's, as on weekdays (`pin_twin_phases`).
#[test]
fn t3333_weekend_trains_take_even_turns() {
    let (mut a, l, _) = quad_line();
    for x in [500.0, 2000.0, 3500.0] {
        station(&mut a, x, QUAD_SPACING, "x");
    }
    a.cash = 1e9;
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let t = a.line_twin(l) as u32;
    assert_eq!(a.set_train_counts(l, 8, 4, 2), 0, "{}", a.issues());
    assert_eq!(a.set_line_weekend_counts(l, 4, 4, 2), 0, "{}", a.issues());
    let (lp, tp) = (a.w.svc.lattice(&a.w.net, l as usize).expect("runs"), a.w.svc.lattice(&a.w.net, t as usize).expect("runs"));
    let tph = lp.rest_tph[HIGH];
    assert!(tph > 0.0 && tph != lp.tph[HIGH], "the weekend runs its own rate");
    assert_eq!(tp.rest_tph[HIGH], tph);
    // the stored phases are pinned for the weekday headway, so only the departures can show the turns
    let h = 3600.0 / tph as f64;
    let d = (tp.rest_phase[HIGH] - lp.rest_phase[HIGH]).rem_euclid(h);
    assert!((d - h / 2.0).abs() < 1.0, "the twin {d} s after its parent, of a {h} s headway");
}

/// T-4765: the other pair made A A under West's and Mid's twins: a twin there serves east only, so West has none
/// beside it serving its ways (it was taken as a twin and its return refused, `Route`).
#[test]
fn t4765_a_twin_serves_the_same_ways() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    let (mut a, l, _) = quad_line();
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    station(&mut a, 500.0, QUAD_SPACING, "x");
    station(&mut a, 2000.0, QUAD_SPACING, "x");
    assert_eq!(a.line_pairs_why(l), vec![1.0, 2.0], "East next");
    let other = track_at(&a, 2000.0, QUAD_SPACING);
    let west = a.w.net.slot_ways(other).iter().position(|&w| w == WAY_BA).unwrap() as u8;
    assert_eq!(a.set_tracks_way(&[other], &[west], &[WAY_AB]), 0, "{}", a.issues());
    assert_eq!(a.line_pairs_why(l), vec![1.0, 0.0], "West's twin serves east only");
}

/// T-3973: a hidden twin runs by its parent's track purposes, whether the twin is made now or already there. Every track
/// is for the line alone: the twin, in no list of its own, still runs on the other pair.
#[test]
fn t3973_a_twin_runs_on_track_kept_for_its_parent() {
    let (mut a, l, _) = quad_line();
    for x in [500.0, 2000.0, 3500.0] {
        station(&mut a, x, QUAD_SPACING, "x");
    }
    let (edges, slots): (Vec<u32>, Vec<u8>) = live(&a)
        .into_iter()
        .flat_map(|e| (0..a.w.net.piece_tracks(e).count() as u8).map(move |s| (e, s)))
        .unzip();
    assert_eq!(a.set_tracks_purpose(&edges, &slots, &[l], false), 0, "{}", a.issues());
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 1, "on both pairs: {:?}", a.line_pairs_why(l));
    let t = a.line_twin(l) as u32;
    assert!(a.w.net.is_twin(t));
    assert_eq!((a.w.net.rule_line(t), a.w.net.rule_line(l)), (l, l), "a twin is its parent for the tracks it may run on");
    assert_eq!(a.w.net.line_rules(t).line, Some(l));
}

/// T-3970: four tracks drawn as one piece, a station across all four at each stop: the line's share on the other pair
/// stops at the same stations, each way on the platform after the line's, half a headway behind; a pick the line moves
/// onto the twin's platforms sends the twin to the ones it left; saved and loaded as it is.
#[test]
fn t3970_a_line_on_a_one_piece_quad_runs_half_its_trains_on_each_pair() {
    use super::draw::TEMPLATE_SIDE;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
    let e = track_at(&a, 2000.0, 0.0);
    assert_eq!(a.w.net.edge_recs[e as usize].n(), 4, "one piece of four");
    let mut stops = vec![];
    for (x, name) in [(500.0, "West"), (2000.0, "Mid"), (3500.0, "East")] {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, name.into(), TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", a.issues());
        a.settle_owed();
        let n = &a.w.net;
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize]);
        let s = (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.platform_len(k) > 0).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap();
        assert_eq!(n.node_platforms(s).count(), 4, "{name}: a platform on every track");
        stops.push(s);
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 30.0, 180.0, 0, 0xff0000, "Q".into()), 0, "{}", a.issues());
    assert!(a.line_pairs_ok(l), "{:?}", a.w.net.twin_plan(l).err());
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 1, "{:?}", a.line_pairs_why(l));
    let t = a.line_twin(l) as u32;
    let apart = |a: &TrackApi| {
        let n = &a.w.net;
        assert_eq!(n.line_stops(t), n.line_stops(l), "the same stations");
        let (lp, tp) = (n.line_plats(l), n.line_plats(t));
        assert_eq!(tp.len(), 4, "a pick each way at Mid, one at each end: {tp:?}");
        for &(s, side, p) in tp {
            let own = lp.iter().find(|x| (x.0, x.1) == (s, side)).map(|x| x.2);
            assert!(own.is_some_and(|o| o != p), "{s} side {side}: the line's {own:?}, the twin's {p}");
        }
        let (lpath, tpath) = (n.line_path(l), n.line_path(t));
        assert!(lpath.iter().all(|p| !tpath.contains(p)), "each pair its own track");
        assert!(n.check_line(l).is_ok() && n.check_line(t).is_ok() && a.w.svc.lines[t as usize].ok && a.w.svc.lines[l as usize].ok);
    };
    apart(&a);
    assert_eq!((trains(&a, l), trains(&a, t)), ([3, 2, 1], [3, 2, 1]), "one pair's trains each");
    let (pp, tq, tph) = (a.w.net.line_phase_of(l), a.w.net.line_phase_of(t), a.w.net.line_tph[l as usize]);
    for lev in 0..3 {
        if tph[lev] > 0.0 {
            let h = 3600.0 / tph[lev] as f64;
            let d = (tq[lev] as f64 - pp[lev] as f64).rem_euclid(h);
            assert!((d - h / 2.0).abs() < 1.0, "level {lev}: {d} of {h}");
        }
    }
    // the line moved onto the twin's platform at Mid (and on with it: no crossovers): the twin takes the line's old ones
    let mid = stops[1];
    let &(_, side, to) = a.w.net.line_plats(t).iter().find(|x| x.0 == mid).unwrap();
    assert_eq!(a.platform_stop(l, mid, side as u32, to as u32), 0, "{}", a.issues());
    assert!(a.w.net.line_plats(l).contains(&(mid, side, to)));
    assert_eq!(a.line_pairs(l), 1, "{:?}", a.line_pairs_why(l));
    apart(&a);
    let bytes = save::encode(&a.w.net);
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert_eq!((b.line_pairs(l), b.line_twin(l)), (1, t as i32));
    assert_eq!(b.w.net.line_plats(t), a.w.net.line_plats(t));
    apart(&b);
    assert_eq!(save::encode(&b.w.net), bytes);
}


// ---- T-5001: a line's figures as the app reads them, the line and its hidden twin added up
//
// Every figure the app used to add a twin's into (trains, headways, rows, upkeep, today) is one number of the line in the
// sim's export. The digests below were taken from the exports of the line and its twin added up by hand, before the
// exports gave the whole line; they stay as they are, so a later change to how a share is made (T-4986) can be held to them.

/// A one-piece quad line with its switch on (as t3970's).
fn piece_line() -> (TrackApi, u32) {
    use super::draw::TEMPLATE_SIDE;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
    let e = track_at(&a, 2000.0, 0.0);
    let mut stops = vec![];
    for (x, name) in [(500.0, "West"), (2000.0, "Mid"), (3500.0, "East")] {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, name.into(), TEMPLATE_SIDE, 4, x, 0.0), 0, "{}", a.issues());
        a.settle_owed();
        let n = &a.w.net;
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize]);
        stops.push((0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.platform_len(k) > 0).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap());
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 30.0, 180.0, 0, 0xff0000, "Q".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 1, "{:?}", a.line_pairs_why(l));
    (a, l)
}

/// An old two-pair quad line (a station beside each stop) with its switch on.
fn beside_line() -> (TrackApi, u32) {
    let (mut a, l, _) = quad_line();
    for x in [500.0, 2000.0, 3500.0] {
        station(&mut a, x, QUAD_SPACING, "x");
    }
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 1, "{:?}", a.line_pairs_why(l));
    (a, l)
}

/// Fixed riders for the line and its twin (a different crowd on each), counted over a day.
fn fixed_riders(a: &mut TrackApi, lines: &[(u32, f32)]) {
    use crate::track::boarding::PERIODS;
    let (mut riders, mut come) = (vec![1.0f32; PERIODS], vec![]);
    for &(l, scale) in lines {
        let n = a.w.net.line_stops(l).len();
        riders.extend([l as f32, n as f32]);
        come.extend([l as f32, n as f32]);
        for p in 0..PERIODS {
            let x = [200.0f32, 120.0, 100.0, 150.0, 30.0][p] * scale;
            let (mut on, mut off, mut came) = (vec![0.0f32; 2 * n], vec![0.0f32; 2 * n], vec![0.0f32; 2 * n]);
            (on[0], off[n - 1], on[1], off[1]) = (x, x, x / 2.0, x / 3.0);
            (on[n], off[2 * n - 1], came[0], came[n]) = (x / 2.0, x / 2.0, 2.0 * x, x);
            riders.extend(on.into_iter().chain(off));
            come.extend(came);
        }
    }
    a.set_riders(riders, 0);
    a.set_arrivals(come, 0);
    a.boarding.ensure(&a.w.net, &a.w.svc);
}

fn rounded(v: impl IntoIterator<Item = f64>) -> String {
    v.into_iter().map(|x| format!("{:.4}", x)).collect::<Vec<_>>().join(" ")
}

/// What the app shows of line `l`, as one text: its trains and trains an hour at each level, its headways, its rows' trains and
/// trains an hour, its weekends, its upkeep, and its day so far.
fn app_figures(a: &mut TrackApi, l: u32) -> String {
    use crate::track::boarding::DAY;
    let t = a.line_twin(l);
    let mut out = vec![];
    let totals = a.line_totals(l);
    // the line's own row and its twin's, added by hand, are what the total is
    let info = a.lines_info();
    let row = |id: u32| info.chunks(22).find(|c| c[0] as u32 == id).unwrap().to_vec();
    let (own, tw) = (row(l), (t >= 0).then(|| row(t as u32)));
    for k in 0..3 {
        assert_eq!(totals[k], own[13 + k] + tw.as_ref().map_or(0.0, |r| r[13 + k]), "trains {k}");
        assert!((totals[3 + k] - own[5 + k] - tw.as_ref().map_or(0.0, |r| r[5 + k])).abs() < 1e-9, "tph {k}");
    }
    out.push(format!("trains {}", rounded(totals[..3].to_vec())));
    out.push(format!("tph {}", rounded(totals[3..].to_vec())));
    let auto = a.line_auto(l);
    out.push(format!("auto {}", rounded(auto)));
    let rows = a.line_rows(l);
    out.push(format!("rows {}", rounded(rows)));
    out.push(format!("rowtrains {}", rounded(a.line_row_trains(l).into_iter().map(|x| x as f64))));
    out.push(format!("weekend {} rest {}", rounded(a.line_weekend(l)), rounded(a.line_tph_rest(l).into_iter().map(|x| x as f64))));
    let hours = [4.0, 4.0, 4.0, 6.0, 6.0];
    let up = a.line_upkeep_periods(&hours);
    let share = |id: u32| up.chunks(2).find(|c| c[0] as u32 == id).map_or(0.0, |c| c[1]);
    if t >= 0 {
        assert_eq!(a.w.net.line_shares(l), vec![l, t as u32]);
        assert!(share(t as u32) > 0.0 && share(l) > share(t as u32), "the twin keeps its own share; the line's has both");
    }
    out.push(format!("upkeep {:.6}", share(l)));
    let day = a.past_day(2.0 * DAY + 23.999 * 3600.0);
    let mut d = day_of(&day, l).unwrap_or_default();
    if let Some(b) = (t >= 0).then(|| day_of(&day, t as u32)).flatten() { d.fold(&b); }
    out.push(format!("today {}", rounded(d.all())));
    out.join("\n")
}

/// A line's block of `past_day`'s answer (`readToday` in the app has the layout; the fares come after it, from the clock worker).
#[derive(Default, Clone)]
struct Day {
    riders: f64, full_trains: f64, left: f64, trains_now: f64, full_now: f64, trains: f64, came: f64, crowd: f64,
    stops: Vec<f64>,
}
impl Day {
    fn all(&self) -> Vec<f64> {
        let mut v = vec![self.riders, self.full_trains, self.left, self.trains_now, self.full_now, self.trains, self.came, self.crowd];
        v.extend(&self.stops);
        v
    }
    fn fold(&mut self, b: &Day) {
        self.riders += b.riders; self.full_trains += b.full_trains; self.left += b.left; self.trains_now += b.trains_now; self.full_now += b.full_now;
        self.trains += b.trains; self.came += b.came; self.crowd = self.crowd.max(b.crowd);
        for (k, x) in b.stops.iter().enumerate() { if let Some(s) = self.stops.get_mut(k) { *s += x; } }
    }
}
fn day_of(d: &[f64], id: u32) -> Option<Day> {
    let (count, mut i) = (d[0] as usize, 1);
    let mut found = vec![];
    for _ in 0..count {
        let (n, spans) = (d[i + 1] as usize, d[i + 6] as usize);
        let s = i + 7 + 2 * spans;
        let e = s + n;
        found.push((d[i] as u32, Day { riders: d[i + 2], full_trains: d[i + 3], left: d[i + 4], trains_now: d[e], full_now: d[e + 1], trains: d[e + 2], came: d[e + 6], crowd: d[e + 7], stops: d[s..e].to_vec() }));
        i = e + 8;
    }
    found.into_iter().find(|f| f.0 == id).map(|f| f.1)
}

/// The figures to hold the exports to (T-5001): the line's, with its twin's added in.
fn digest_of(mut a: TrackApi, l: u32, label: &str) -> String {
    let t = a.line_twin(l) as u32;
    a.set_cash(1e9);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running && a.w.svc.lines[t as usize].running, "built and running");
    fixed_riders(&mut a, &[(l, 1.0), (t, 0.8)]);
    let mut out = vec![format!("{label}: three rows")];
    out.push(app_figures(&mut a, l));
    assert_eq!(a.set_auto_headway(l, 600, 900, 1800), 0, "{}", a.issues());
    out.push(format!("{label}: headways"));
    out.push(app_figures(&mut a, l));
    assert_eq!(a.clear_auto_headway(l), 0, "{}", a.issues());
    assert_eq!(a.set_line_periods(l, 5), 0, "{}", a.issues());
    out.push(format!("{label}: five rows"));
    out.push(app_figures(&mut a, l));
    out.join("
")
}

/// The figures of an old two-pair line (a station beside each stop) and of a line on a one-piece quad, taken before the exports
/// gave the whole line: trains and trains an hour at each level, headways, rows (round trip, trains, delay, trains an hour on
/// weekdays and weekends), weekends, the line's upkeep (US$M a day) and its day so far (`past_day`'s block: riders, full trains,
/// left behind, trains now, full now, trains, came, crowding, then the boardings at each stop), the twin's added in.
const BESIDE_DIGEST: &str = "beside: three rows\n\
trains 6.0000 4.0000 2.0000\n\
tph 28.5237 19.0158 9.5079\n\
auto \n\
rows 757.2646 6.0000 0.0000 28.5237 28.5237 757.2646 4.0000 0.0000 19.0158 19.0158 757.2646 2.0000 0.0000 9.5079 9.5079\n\
rowtrains 6.0000 4.0000 2.0000\n\
weekend 100.0000 0.0000 6.0000 4.0000 2.0000 0.0000 0.0000 0.0000 rest 28.5237 19.0158 9.5079\n\
upkeep 0.580000\n\
today 3780.0000 0.0000 0.0000 4.0000 0.0000 1065.0000 3780.0000 0.0050 2160.0000 540.0000 1080.0000\n\
beside: headways\n\
trains 4.0000 3.0000 2.0000\n\
tph 6.0000 4.0000 2.0000\n\
auto 600.0000 900.0000 1800.0000\n\
rows 757.2646 4.0000 0.0000 6.0000 6.0000 757.2646 3.0000 0.0000 4.0000 4.0000 757.2646 2.0000 0.0000 2.0000 2.0000\n\
rowtrains 6.0000 4.0000 2.0000\n\
weekend 100.0000 0.0000 6.0000 4.0000 2.0000 0.0000 0.0000 0.0000 rest 6.0000 4.0000 2.0000\n\
upkeep 0.580000\n\
today 3780.0000 0.0000 0.0000 4.0000 0.0000 1065.0000 3780.0000 0.0050 2160.0000 540.0000 1080.0000\n\
beside: five rows\n\
trains 6.0000 4.0000 2.0000\n\
tph 28.5237 19.0158 9.5079\n\
auto \n\
rows 757.2646 6.0000 0.0000 28.5237 28.5237 757.2646 6.0000 0.0000 28.5237 28.5237 757.2646 6.0000 0.0000 28.5237 28.5237 757.2646 4.0000 0.0000 19.0158 19.0158 757.2646 2.0000 0.0000 9.5079 9.5079\n\
rowtrains 6.0000 6.0000 6.0000 4.0000 2.0000\n\
weekend 100.0000 0.0000 6.0000 4.0000 2.0000 0.0000 0.0000 0.0000 rest 28.5237 19.0158 9.5079\n\
upkeep 0.580000\n\
today 3780.0000 0.0000 0.0000 4.0000 0.0000 1065.0000 3780.0000 0.0050 2160.0000 540.0000 1080.0000";

const PIECE_DIGEST: &str = "piece: three rows\n\
trains 6.0000 4.0000 2.0000\n\
tph 24.7878 18.1370 9.3730\n\
auto \n\
rows 871.4019 6.0000 114.1372 24.7878 24.7878 793.9577 4.0000 36.6930 18.1370 18.1370 768.1817 2.0000 10.9058 9.3730 9.3730\n\
rowtrains 6.0000 4.0000 2.0000\n\
weekend 100.0000 0.0000 6.0000 4.0000 2.0000 0.0000 0.0000 0.0000 rest 24.7878 18.1370 9.3730\n\
upkeep 0.430000\n\
today 3780.0000 0.0000 0.0000 2.0000 0.0000 952.0000 3780.0000 0.0053 2160.0000 540.0000 1080.0000\n\
piece: headways\n\
trains 4.0000 3.0000 2.0000\n\
tph 6.0000 4.0000 2.0000\n\
auto 600.0000 900.0000 1800.0000\n\
rows 763.2649 4.0000 6.0000 6.0000 6.0000 757.2646 3.0000 0.0000 4.0000 4.0000 757.2646 2.0000 0.0000 2.0000 2.0000\n\
rowtrains 6.0000 4.0000 2.0000\n\
weekend 100.0000 0.0000 6.0000 4.0000 2.0000 0.0000 0.0000 0.0000 rest 6.0000 4.0000 2.0000\n\
upkeep 0.430000\n\
today 3780.0000 0.0000 0.0000 2.0000 0.0000 952.0000 3780.0000 0.0053 2160.0000 540.0000 1080.0000\n\
piece: five rows\n\
trains 6.0000 4.0000 2.0000\n\
tph 24.7878 18.1370 9.3730\n\
auto \n\
rows 871.4015 6.0000 114.1369 24.7878 24.7878 871.4015 6.0000 114.1369 24.7878 24.7878 871.4015 6.0000 114.1369 24.7878 24.7878 793.9577 4.0000 36.6930 18.1370 18.1370 768.1817 2.0000 10.9058 9.3730 9.3730\n\
rowtrains 6.0000 6.0000 6.0000 4.0000 2.0000\n\
weekend 100.0000 0.0000 6.0000 4.0000 2.0000 0.0000 0.0000 0.0000 rest 24.7878 18.1370 9.3730\n\
upkeep 0.430000\n\
today 3780.0000 0.0000 0.0000 2.0000 0.0000 952.0000 3780.0000 0.0053 2160.0000 540.0000 1080.0000";

#[test]
fn t5001_a_line_on_both_pairs_gives_its_whole_figures() {
    let (a, l) = beside_line();
    assert_eq!(digest_of(a, l, "beside"), BESIDE_DIGEST);
    let (a, l) = piece_line();
    assert_eq!(digest_of(a, l, "piece"), PIECE_DIGEST);
}

/// `lines_info` is still one row a line (the twin has its own: demand, drawing and the timetable read it), and a line with no
/// twin is its own total.
#[test]
fn t5001_lines_info_stays_one_row_a_line() {
    let (mut a, l) = beside_line();
    let t = a.line_twin(l) as u32;
    let info = a.lines_info();
    let own = |id: u32| info.chunks(22).find(|c| c[0] as u32 == id).unwrap()[13..16].to_vec();
    assert_eq!(own(l), vec![3.0, 2.0, 1.0], "one pair's trains");
    assert_eq!(own(t), vec![3.0, 2.0, 1.0]);
    assert_eq!(a.line_totals(l)[..3], [6.0, 4.0, 2.0], "the line's total has both");
    assert_eq!(a.line_totals(t)[..3], [3.0, 2.0, 1.0], "a twin is its own total");
    assert_eq!(a.set_line_pairs(l, false), 0, "{}", a.issues());
    assert_eq!(a.line_totals(l)[..3], [6.0, 4.0, 2.0], "no twin: the line's own");
}

/// The two lines as an old save holds them: before a share is a line row of its own (T-4986), a hidden twin is saved as one
/// (`LTW1`). Stored so the later stages can hold their loading to the same figures.
const SAVES: [(&str, &[u8]); 2] = [("beside", include_bytes!("twin_saves/beside.save")), ("piece", include_bytes!("twin_saves/piece.save"))];

fn saves_path(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/track/wasm/twin_saves").join(format!("{name}.save"))
}

/// Writes the fixtures above, from a line made as the tests above make them (run once, with --ignored).
#[test]
#[ignore]
fn t5001_write_the_old_format_saves() {
    for (name, (a, _)) in [("beside", beside_line()), ("piece", piece_line())] {
        let bytes = save::encode(&a.w.net);
        assert!(bytes.windows(4).any(|w| w == b"LTW1"));
        std::fs::create_dir_all(saves_path(name).parent().unwrap()).unwrap();
        std::fs::write(saves_path(name), bytes).unwrap();
    }
}

#[test]
fn t5001_an_old_save_loads_to_the_same_figures() {
    for (name, bytes) in SAVES {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        assert!(a.load(bytes), "{name}");
        let l = (0..a.w.net.line_count() as u32).find(|&l| a.w.net.line_ok(l) && !a.w.net.is_twin(l)).unwrap();
        assert_eq!(a.line_pairs(l), 1, "{name}: {:?}", a.line_pairs_why(l));
        assert!(a.line_twin(l) >= 0);
        assert_eq!(digest_of(a, l, name), if name == "beside" { BESIDE_DIGEST } else { PIECE_DIGEST }, "{name}");
    }
}

#[test]
fn t3335_panel_exports_cover_all_shares() {
    for (name, (mut a, l)) in [("beside", beside_line()), ("piece", piece_line())] {
        assert_eq!(a.construct_all(), 0, "{name}: {}", a.issues());
        let t = a.line_twin(l) as u32;
        let stride = a.line_trip_stride() as usize;
        let t0 = 2.0 * 86400.0 + 8.0 * 3600.0;
        let t1 = t0 + 3600.0;
        let both = a.line_trips(l, t0, t1);
        let twin_only = a.line_trips(t, t0, t1);
        assert!(twin_only.len() > 0, "{name}: twin has trips");
        assert!(both.len() > twin_only.len(), "{name}: line_trips includes both shares ({} vs {})", both.len(), twin_only.len());
        let p_per_line = (2 * crate::track::params::SLOTS * crate::track::timing::PROFILE_VARS) as u32;
        let lines_seen: std::collections::HashSet<u32> = both.chunks(stride).map(|c| (c[0] as u32) / p_per_line).collect();
        assert!(lines_seen.contains(&l) && lines_seen.contains(&t), "{name}: both share profiles present: {:?}", lines_seen);

        // station_departures on stop 0 includes both pairs (beside: twin's station beside stop 0)
        let stop0 = a.line_stops(l)[0];
        let twin0 = a.line_stops(t)[0];
        let deps_both = a.station_departures(l, stop0, t0, t1);
        let deps_twin = a.station_departures(t, twin0, t0, t1);
        assert!(deps_twin.len() > 0, "{name}: twin has departures");
        assert!(deps_both.len() > deps_twin.len(), "{name}: station_departures includes both shares ({} vs {})", deps_both.len(), deps_twin.len());

        // line_held / line_row_held / line_row_limits_rest combine limits across shares (2x capacity -> half headway)
        let held_l = a.line_held(l);
        let held_t = a.line_held(t);
        let lim_l = held_l[7 * 3];
        let lim_t = held_t[7 * 3];
        assert!(lim_l > 0.0 && lim_t > 0.0, "{name}: limits present ({lim_l}, {lim_t})");
        assert!((lim_l - lim_t / 2.0).abs() < 1.0, "{name}: whole-line limit headway {lim_l} should be half single share {lim_t}");
        let row_l = a.line_row_held(l);
        assert!((row_l[7 * 3] - lim_l).abs() < 1e-6, "{name}: line_row_held matches line_held");
        let rest_l = a.line_row_limits_rest(l);
        let rest_t = a.line_row_limits_rest(t);
        assert!((rest_l[7 * 3] - rest_t[7 * 3] / 2.0).abs() < 1.0, "{name}: weekend limit headway halved across 2 shares");

        // station_wait omits the line's own twin as another line
        a.w.gap_on = true;
        assert!(a.station_wait(l, stop0, 0).is_empty(), "{name}: own twin is not another line in station_wait");

        // overloading past both pairs' capacity sums held trains across both shares
        assert_eq!(a.set_train_counts(l, 60, 4, 2), 0, "{name}: {}", a.issues());
        let over_l = a.line_held(l);
        let over_t = a.line_held(t);
        assert!(over_t[0] > 0.0, "{name}: twin holds trains when overloaded");
        assert!(over_l[0] > over_t[0] * 1.5, "{name}: line_held sums both shares' held trains ({} vs {})", over_l[0], over_t[0]);
    }

    // piece_line has capacity delay at high demand: line_delays averages across shares rather than doubling
    let (mut a, l) = piece_line();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let t = a.line_twin(l) as u32;
    let dl = a.line_delays(l, 0);
    let dt = a.line_delays(t, 0);
    assert!(!dl.is_empty() && !dt.is_empty(), "piece line has delays");
    let sum_l: f64 = dl.chunks(5).map(|c| c[4]).sum();
    let sum_t: f64 = dt.chunks(5).map(|c| c[4]).sum();
    assert!((sum_l - sum_t).abs() < 1.0, "per-train delay averaged across shares: {sum_l} vs {sum_t}");
}

/// T-5002: exports the main thread reads never expose a twin id: `line_tph_by_period` sums across shares,
/// `move_train_share` / `line_move_count` / `reset_moves` address a share's train by `(line, share, run, dep)`,
/// and `line_related` skips twin rows.
#[test]
fn t5002_share_exports_hide_twin_identity() {
    for (name, (mut a, l)) in [("beside", beside_line()), ("piece", piece_line())] {
        assert_eq!(a.construct_all(), 0, "{name}: {}", a.issues());
        let t = a.line_twin(l) as u32;

        // line_tph_by_period sums both shares' tph
        let tph_l = a.line_tph_by_period(l);
        let tph_t = a.line_tph_by_period(t);
        assert_eq!(tph_l.len(), 5, "{name}: 5 periods");
        assert!(tph_t[0] > 0.0, "{name}: twin runs trains");
        assert!((tph_l[0] - 2.0 * tph_t[0]).abs() < 1e-3, "{name}: parent tph_by_period sums shares ({:?} vs {:?})", tph_l, tph_t);

        // move_train_share moves a share-1 train by (l, 1, run, dep); line_move_count and reset_moves cover it
        let stride = a.line_trip_stride() as usize;
        let t0 = 2.0 * 86400.0 + 8.0 * 3600.0;
        let t1 = t0 + 3600.0;
        let trips = a.line_trips(l, t0, t1);
        let p_per_line = (2 * crate::track::params::SLOTS * crate::track::timing::PROFILE_VARS) as u32;
        let p_per_run = (crate::track::params::SLOTS * crate::track::timing::PROFILE_VARS) as u32;
        let share1_trip = trips.chunks(stride).find(|c| (c[0] as u32) / p_per_line == t).expect("share 1 trip");
        let run = ((share1_trip[0] as u32) / p_per_run) % 2;
        let dep = share1_trip[4];
        assert_eq!(a.line_move_count(l), 0, "{name}: no moves yet");
        assert_eq!(a.move_train_share(l, 1, run, dep, 30.0), 0, "{name}: move share 1 train: {}", a.move_refusal_share(l, 1, run, dep, 30.0));
        assert_eq!(a.line_move_count(l), 1, "{name}: line_move_count counts share 1 move");
        assert!(!a.train_partners_share(l, 1, run, dep).contains(&t), "{name}: partners exclude twin id");
        assert_eq!(a.reset_moves(l), 0, "{name}: reset_moves resets share 1 move");
        assert_eq!(a.line_move_count(l), 0, "{name}: move count back to 0 after reset");

        // out-of-range share is refused cleanly
        assert_eq!(a.move_train_share(l, 9, run, dep, 30.0), 1, "{name}: bad share refused");
        assert!(a.move_refusal_share(l, 9, run, dep, 30.0).starts_with("TrainMove:NoTrain"), "{name}: bad share refusal");

        // line_related never returns the twin id
        let cx = vec![u32::MAX; a.w.net.node_count()];
        let rel = a.line_related(l, &cx);
        assert!(rel.is_empty(), "{name}: own twin is not returned by line_related: {rel:?}");
    }
}

// ---- T-5003: line shares in the sim behind `Network::shares_on` (stage 4 of T-4986)

/// A 4 km stretch of `tracks` tracks as one piece, with 3 stations (West, Mid, East), `mid_plats`
/// platforms at Mid and `tracks` at West and East, with `shares_on = true`.
fn multi_track_line(tracks: u8, mid_plats: u8) -> (TrackApi, u32, Vec<u32>, u32) {
    use super::draw::TEMPLATE_SIDE;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    a.w.net.shares_on = true;
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], tracks, false), 0, "{}", a.issues());
    let e = track_at(&a, 2000.0, 0.0);
    assert_eq!(a.w.net.edge_recs[e as usize].n(), tracks, "one piece of {tracks}");
    let mut stops = vec![];
    for (x, name, plats) in [(500.0, "West", tracks), (2000.0, "Mid", mid_plats), (3500.0, "East", tracks)] {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, name.into(), TEMPLATE_SIDE, plats, x, 0.0), 0, "{}", a.issues());
        a.settle_owed();
        let n = &a.w.net;
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize]);
        let s = (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.platform_len(k) > 0).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap();
        assert_eq!(n.node_platforms(s).count(), plats as usize, "{name}: {plats} platforms");
        stops.push(s);
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 30.0, 180.0, 0, 0xff0000, "S".into()), 0, "{}", a.issues());
    (a, l, stops, e)
}

/// T-5003: with `shares_on = true`, both baseline fixtures (old two-pair beside and one-piece quad)
/// and both stored `LTW1` saves produce the exact same digests as with `shares_on = false`.
#[test]
fn t5003_digests_match_with_shares_on_and_off() {
    // 1) Old two-pair quad built with shares_on = true
    let (mut a, l, _) = quad_line();
    a.w.net.shares_on = true;
    for x in [500.0, 2000.0, 3500.0] {
        station(&mut a, x, QUAD_SPACING, "x");
    }
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 1, "{:?}", a.line_pairs_why(l));
    let t = a.line_twin(l) as u32;
    assert!(a.w.net.is_share(t) && a.w.net.line_twin_of(t) == Twin::None, "derived share slot, not Twin::Of");
    assert_eq!(digest_of(a, l, "beside"), BESIDE_DIGEST);

    // 2) One-piece 4-track quad built with shares_on = true
    let (mut a, l, _, _) = multi_track_line(4, 4);
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 1, "{:?}", a.line_pairs_why(l));
    let t = a.line_twin(l) as u32;
    assert!(a.w.net.is_share(t) && a.w.net.line_twin_of(t) == Twin::None);
    assert_eq!(digest_of(a, l, "piece"), PIECE_DIGEST);

    // 3) Stored old-format LTW1 saves loaded with shares_on = true
    for (name, bytes) in SAVES {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.w.net.shares_on = true;
        assert!(a.load(bytes), "{name}");
        assert!(a.w.net.shares_on, "shares_on preserved across load");
        let l = a.w.net.player_lines().next().unwrap();
        assert_eq!(a.line_pairs(l), 1, "{name}: {:?}", a.line_pairs_why(l));
        let t = a.line_twin(l) as u32;
        assert!(a.w.net.is_share(t) && a.w.net.line_twin_of(t) == Twin::None, "{name}: adopted into line_share");
        assert_eq!(digest_of(a, l, name), if name == "beside" { BESIDE_DIGEST } else { PIECE_DIGEST }, "{name}");
    }
}

/// T-5003: a 6-track station line runs 3 shares a third of a headway apart on disjoint tracks (weekdays
/// and weekends), rounds counts up to a multiple of 3 (call 2), survives a running-side flip, and
/// removes/restores all shares on line delete + undo.
#[test]
fn t5003_six_track_line_runs_three_shares_third_headway_apart() {
    let (mut a, l, _, _) = multi_track_line(6, 6);
    assert!(a.line_pairs_ok(l), "{:?}", a.w.net.share_plan(l));
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 1, "{:?}", a.line_pairs_why(l));
    assert!(a.line_pairs_why(l).is_empty());
    let shares = a.w.net.line_shares(l);
    assert_eq!(shares.len(), 3, "3 shares on 6 tracks: {shares:?}");
    let (s1, s2) = (shares[1], shares[2]);
    assert_eq!(a.w.net.line_share_of(s1), Some((l, 1)));
    assert_eq!(a.w.net.line_share_of(s2), Some((l, 2)));
    assert_eq!(a.line_twin_of(s1), l as i32);
    assert_eq!(a.line_twin_of(s2), l as i32);
    assert_eq!(a.w.net.player_lines().collect::<Vec<_>>(), vec![l]);

    // All 3 shares on completely disjoint tracks and distinct platforms at every stop
    for i in 0..3 {
        assert!(a.w.net.check_line(shares[i]).is_ok() && a.w.svc.lines[shares[i] as usize].ok);
        for j in (i + 1)..3 {
            let (pi, pj) = (a.w.net.line_path(shares[i]), a.w.net.line_path(shares[j]));
            assert!(pi.iter().all(|p| !pj.contains(p)), "shares {i} and {j} must use disjoint tracks");
            let (pli, plj) = (a.w.net.line_plats(shares[i]), a.w.net.line_plats(shares[j]));
            assert_eq!(pli.len(), 4);
            for &(s, side, place) in pli {
                let other = plj.iter().find(|x| (x.0, x.1) == (s, side)).map(|x| x.2);
                assert!(other.is_some_and(|o| o != place), "shares {i} and {j} collide at station {s} side {side}");
            }
        }
    }

    // [6, 4, 2] split over 3 shares -> [2, 2, 1] each -> whole [6, 6, 3]
    for &s in &shares {
        assert_eq!(trains(&a, s), [2, 2, 1]);
    }
    assert_eq!(a.line_totals(l)[..3], [6.0, 6.0, 3.0]);

    // Departures a third of a headway apart at every active demand level (HIGH, MEDIUM, LOW)
    let (p0, p1, p2) = (a.w.net.line_phase_of(l), a.w.net.line_phase_of(s1), a.w.net.line_phase_of(s2));
    let tph = a.w.net.line_tph[l as usize];
    for lev in [HIGH, MEDIUM, LOW] {
        assert!(tph[lev] > 0.0, "slot {lev}: {tph:?}");
        let h = 3600.0 / tph[lev] as f64;
        let d1 = (p1[lev] as f64 - p0[lev] as f64).rem_euclid(h);
        let d2 = (p2[lev] as f64 - p0[lev] as f64).rem_euclid(h);
        assert!((d1 - h / 3.0).abs() < 1.0, "level {lev} share 1: {d1} of {h}");
        assert!((d2 - 2.0 * h / 3.0).abs() < 1.0, "level {lev} share 2: {d2} of {h}");
    }

    // Call 2: 7 trains on 3 tracks round up to 3 + 3 + 3 = 9
    assert_eq!(a.set_train_counts(l, 7, 4, 2), 0, "{}", a.issues());
    for &s in &shares {
        assert_eq!(trains(&a, s), [3, 2, 1]);
    }
    assert_eq!(a.line_totals(l)[..3], [9.0, 6.0, 3.0]);
    assert!(a.step_is_service(false), "share rows stay out of undo history");

    // Weekends: third of a headway apart too, and whole-line weekend rates sum all 3 shares
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_line_weekend_counts(l, 6, 3, 3), 0, "{}", a.issues());
    assert!(a.step_is_service(false));
    assert_eq!(a.line_weekend(l)[2..5], [6.0, 3.0, 3.0]);
    let l0 = a.w.svc.lattice(&a.w.net, l as usize).unwrap();
    let l1 = a.w.svc.lattice(&a.w.net, s1 as usize).unwrap();
    let l2 = a.w.svc.lattice(&a.w.net, s2 as usize).unwrap();
    let wh = 3600.0 / l0.rest_tph[HIGH] as f64;
    assert!(((l1.rest_phase[HIGH] - l0.rest_phase[HIGH]).rem_euclid(wh) - wh / 3.0).abs() < 1.0);
    assert!(((l2.rest_phase[HIGH] - l0.rest_phase[HIGH]).rem_euclid(wh) - 2.0 * wh / 3.0).abs() < 1.0);
    let rest = a.line_tph_rest(l);
    assert!((rest[HIGH] - (l0.rest_tph[HIGH] + l1.rest_tph[HIGH] + l2.rest_tph[HIGH])).abs() < 1e-3);

    // Deleting the line removes all shares; undo restores all 3 shares with the same ids
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    assert!(!a.w.net.line_ok(l) && !a.w.net.line_ok(s1) && !a.w.net.line_ok(s2));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_shares(l), vec![l, s1, s2]);
    assert!(a.w.svc.lines[s1 as usize].ok && a.w.svc.lines[s2 as usize].ok);

    // Running-side flip keeps all 3 shares valid
    a.flip_right_hand();
    assert_eq!(a.w.net.line_shares(l).len(), 3);
    assert_eq!(a.line_pairs(l), 1, "{:?}", a.line_pairs_why(l));
    for s in a.w.net.line_shares(l) {
        assert!(a.w.net.check_line(s).is_ok() && a.w.svc.lines[s as usize].ok);
    }
}

/// T-5003: a stop with only 2 platforms its way caps shares at 2 (g6), and a track whose purpose
/// closes it to the line is skipped (T-3973).
#[test]
fn t5003_stop_platforms_and_track_purpose_cap_shares() {
    // Mid has 4 platforms (2 its way) while West & East have 6 -> 2 shares, no refusal reason
    let (mut a, l, _, _) = multi_track_line(6, 4);
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_shares(l).len(), 2);
    assert_eq!(a.line_pairs(l), 1);
    assert!(a.line_pairs_why(l).is_empty(), "fewest platforms at any stop is 2, not a refusal");

    // 6-track line where one eastbound track not used by `l` is reserved for another line -> 2 shares
    let (mut a, l, stops, e) = multi_track_line(6, 6);
    let other = a.new_line_id();
    assert_eq!(a.set_line_with_trains(other, &stops, 2, 2, 2, 30.0, 180.0, 0, 0x00ff00, "O".into()), 0, "{}", a.issues());
    let used_keys: Vec<u8> = a.w.net.line_path(l).iter().map(|&p| crate::track::net::path_key(p)).collect();
    let unused_slot = (0..6u8).find(|&s| {
        let key = a.w.net.edge_recs[e as usize].recs()[s as usize].key;
        !used_keys.contains(&key) && a.w.net.slot_ways(e)[s as usize] == crate::track::compile::WAY_AB
    }).unwrap();
    assert_eq!(a.set_tracks_purpose(&[e], &[unused_slot], &[other], false), 0, "{}", a.issues());
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_shares(l).len(), 2, "closed track skipped: 2 shares");
    assert_eq!(a.line_pairs(l), 1);
    assert!(a.line_pairs_why(l).is_empty());
}

/// Three connected 6-track pieces (`0..2000`, `2000..3000`, `3000..4500`) made by splitting one piece
/// so `e_mid` stays a separate stationless section between Mid and East.
fn three_piece_six_track(trains_l: [u32; 3]) -> (TrackApi, u32, u32, Vec<u32>, u32, u32, u32) {
    use super::draw::TEMPLATE_SIDE;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    a.w.net.shares_on = true;
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4500.0, 0.0, 0.0], &[], 6, false), 0, "{}", a.issues());
    let e0 = track_at(&a, 1000.0, 0.0);
    let (n1, e_mid) = (a.w.net.alloc_node(), a.w.net.alloc_edge());
    a.w.apply(Op::Split { edge: e0, s: 2000.0, node: n1, new_edge: e_mid }).unwrap();
    let (n2, e2) = (a.w.net.alloc_node(), a.w.net.alloc_edge());
    a.w.apply(Op::Split { edge: e_mid, s: 1000.0, node: n2, new_edge: e2 }).unwrap();
    assert!(e0 != e_mid && e_mid != e2, "three distinct 6-track pieces");
    let mut stops = vec![];
    for (edge, x, name) in [(e0, 500.0, "West"), (e0, 1500.0, "Mid"), (e2, 3750.0, "East")] {
        assert_eq!(a.add_station_as(3, edge, x, 0.0, 200, name.into(), TEMPLATE_SIDE, 6, x, 0.0), 0, "{}", a.issues());
        a.settle_owed();
        let n = &a.w.net;
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize]);
        stops.push((0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.platform_len(k) > 0).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap());
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, trains_l[0], trains_l[1], trains_l[2], 30.0, 180.0, 0, 0xff0000, "S6".into()), 0, "{}", a.issues());
    let other = a.new_line_id();
    assert_eq!(a.set_line_with_trains(other, &stops, 2, 2, 2, 30.0, 180.0, 0, 0x00ff00, "O".into()), 0, "{}", a.issues());
    (a, l, other, stops, e0, e_mid, e2)
}

/// T-5003 (call 3): when all stops have 3 platforms each way (`most == 3`) but one hop blocks the
/// third share, the line runs on the 2 shares that can reach every stop and reports why not 3.
#[test]
fn t5003_call3_fewer_shares_when_one_hop_blocks_third() {
    let (mut a, l, other, _, _, e_mid, _) = three_piece_six_track([6, 4, 2]);

    // Close one eastbound track on the stationless bridge piece `e_mid` (hop 1: Mid -> East) to `l`
    let used_keys: Vec<u8> = a.w.net.line_path(l).iter().filter(|&&p| crate::track::net::path_edge(p) == e_mid).map(|&p| crate::track::net::path_key(p)).collect();
    let block_slot = (0..6u8).find(|&s| {
        let key = a.w.net.edge_recs[e_mid as usize].recs()[s as usize].key;
        !used_keys.contains(&key) && a.w.net.slot_ways(e_mid)[s as usize] == crate::track::compile::WAY_AB
    }).unwrap();
    assert_eq!(a.set_tracks_purpose(&[e_mid], &[block_slot], &[other], false), 0, "{}", a.issues());

    let plan = a.w.net.share_plan(l);
    assert_eq!(plan.most, 3, "every stop still has 3 open platforms each way");
    assert_eq!(plan.routes.len(), 1, "2 shares total can get through");
    assert_eq!(plan.why, Some(crate::track::twin::Why::Hop(1)), "reports hop 1 as why not 3");

    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(l), 1, "running on 2 shares");
    assert_eq!(a.w.net.line_shares(l).len(), 2);
    assert_eq!(a.line_pairs_why(l), vec![2.0, 1.0], "panel told why not 3");
    assert_eq!(trains(&a, l), [3, 2, 1], "split over the 2 running shares, not 3");
}

/// T-5003: P changing 3 -> 2 -> 3 keeps whole-line counts; undo and redo restore both older `LineData`
/// (with `shares` count) and exact settled rates/phases on every share slot.
#[test]
fn t5003_p_change_and_undo_redo_restore_share_rates() {
    let (mut a, l, other, _, _, e_mid, _) = three_piece_six_track([6, 6, 3]);
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let shares0 = a.w.net.line_shares(l);
    assert_eq!(shares0.len(), 3);
    let (s1, s2) = (shares0[1], shares0[2]);
    let snap = |a: &TrackApi| -> Vec<([f32; crate::track::params::SLOTS], [f32; crate::track::params::SLOTS], [u32; 3])> {
        vec![l, s1, s2].into_iter().map(|id| (a.w.net.line_tph[id as usize], a.w.net.line_phase_of(id), trains(a, id))).collect()
    };
    let orig = snap(&a);
    assert_eq!(orig[0].2, [2, 2, 1]);

    // A) Edit counts -> share rows update -> undo restores older LineData & share rows & exact settled rates -> redo restores edit's rates
    assert_eq!(a.set_train_counts(l, 9, 6, 3), 0, "{}", a.issues());
    let edited = snap(&a);
    assert_eq!(edited[0].2, [3, 2, 1]);
    assert_eq!(edited[1].2, [3, 2, 1]);
    assert_eq!(edited[2].2, [3, 2, 1]);
    assert_ne!(edited[1].0, orig[1].0, "share 1's settled rate moved");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(snap(&a), orig, "undo restores older LineData, share rows, settled rates and phases");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(snap(&a), edited, "redo restores edited rates and phases");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(snap(&a), orig);

    // B) P drops 3 -> 2 -> 3 keeps whole-line count (6 high -> 3x2 -> 2x3 = 6), and undo restores 3 shares + rates
    let s2_keys: Vec<u8> = a.w.net.line_path(s2).iter().filter(|&&p| crate::track::net::path_edge(p) == e_mid).map(|&p| crate::track::net::path_key(p)).collect();
    let block_slot = (0..6u8).find(|&s| {
        let key = a.w.net.edge_recs[e_mid as usize].recs()[s as usize].key;
        s2_keys.contains(&key) && a.w.net.slot_ways(e_mid)[s as usize] == crate::track::compile::WAY_AB
    }).unwrap();
    assert_eq!(a.set_tracks_purpose(&[e_mid], &[block_slot], &[other], false), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_shares(l), vec![l, s1]);
    assert_eq!(a.w.net.line_share_n(l), 2);
    assert_eq!(trains(&a, l), [3, 3, 2], "whole [6, 6, 3] rescaled to 2 shares -> [3, 3, 2]");
    assert_eq!(trains(&a, s1), [3, 3, 2]);
    assert_eq!(a.line_totals(l)[..2], [6.0, 6.0], "whole high and medium counts kept");
    // Open the track back up: P goes 2 -> 3
    assert_eq!(a.set_tracks_purpose(&[e_mid], &[block_slot], &[], true), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_shares(l), vec![l, s1, s2]);
    assert_eq!(a.w.net.line_share_n(l), 3);
    assert_eq!(trains(&a, l), [2, 2, 2], "whole [6, 6, 4] rescaled to 3 shares -> [2, 2, 2]");
    assert_eq!(a.line_totals(l)[..2], [6.0, 6.0], "whole high and medium counts still 6");
    // Undo twice back to before P dropped 3 -> 2: restores exact [2, 2, 1] and original settled rates!
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_shares(l), vec![l, s1]);
    assert_eq!(trains(&a, l), [3, 3, 2]);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_shares(l), vec![l, s1, s2]);
    assert_eq!(a.w.net.line_share_n(l), 3);
    assert_eq!(snap(&a), orig, "undo back across 3->2 puts back LineData, shares=3, and exact share rates");

    // C) Switch OFF then undo restores all 3 shares and their settled rates
    assert_eq!(a.set_line_pairs(l, false), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_shares(l), vec![l]);
    assert_eq!(trains(&a, l), [6, 6, 3]);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_shares(l), vec![l, s1, s2]);
    assert_eq!(snap(&a), orig);
}

/// T-5003: a single station spanning multiple pieces (T-4827 stage S) counts platforms across every
/// stop node of the station.
#[test]
fn t5003_multi_node_station_counts_all_stop_nodes() {
    use super::draw::TEMPLATE_SIDE;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.old_quads = true;
    a.set_route_tangent(true);
    a.w.net.shares_on = true;
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 4, false), 0, "{}", a.issues());
    let k = a.w.net.k_at(0.0);
    let local = track_at(&a, 2000.0, 0.0);
    let mut stops = vec![];
    for (x, name) in [(500.0, "West"), (2000.0, "Mid"), (3500.0, "East")] {
        assert_eq!(a.add_station_as(3, local, x, 0.0, 200, name.into(), TEMPLATE_SIDE, 4, x, 4.0 * k), 0, "{}", a.issues());
        a.settle_owed();
        let n = &a.w.net;
        let s = (0..n.node_count() as u32)
            .filter(|&m| n.node_ok(m) && n.anchor_of(m).is_some_and(|(e, _)| e == local) && n.platform_len(m) > 0)
            .min_by(|&p, &q| (n.node_x[p as usize] - x).abs().total_cmp(&(n.node_x[q as usize] - x).abs()))
            .unwrap();
        let st = n.station_of(s).unwrap();
        assert_eq!(n.station_nodes(st).len(), 2, "{name}: one station across both pairs");
        stops.push(s);
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 30.0, 180.0, 0, 0xff0000, "A".into()), 0, "{}", a.issues());
    assert!(a.line_pairs_ok(l), "{:?}", a.w.net.share_plan(l));
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_shares(l).len(), 2);
    assert_eq!(a.line_pairs(l), 1);
    assert!(a.line_pairs_why(l).is_empty());
}

// ---- T-5004: saves with line shares (`LTW2`) and legacy `LTW1` twin conversion (stage 5 of T-4986)

/// T-5004: the stored Stage 1 `LTW1` saves (`beside.save`, `piece.save`) load with `shares_on = true`
/// converting the legacy twin to share 1, match `BESIDE_DIGEST` / `PIECE_DIGEST`, write `LTW2` (no `LTW1`)
/// with share routes omitted, and round-trip save -> load -> save byte for byte.
#[test]
fn t5004_old_ltw1_saves_load_as_shares_and_round_trip_to_ltw2() {
    for (name, old_bytes) in SAVES {
        assert!(old_bytes.windows(4).any(|w| w == b"LTW1"), "{name}: fixture uses LTW1");
        assert!(!old_bytes.windows(4).any(|w| w == b"LTW2"), "{name}: fixture has no LTW2");

        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.w.net.shares_on = true;
        assert!(a.load(old_bytes), "{name}: load old LTW1 save");
        let l = a.w.net.player_lines().next().unwrap();
        let shares_a = a.w.net.line_shares(l);
        assert_eq!(shares_a.len(), 2, "{name}: 2 shares");
        let t = shares_a[1];
        assert_eq!(a.w.net.line_share_of(t), Some((l, 1)), "{name}: legacy twin converted to share 1");
        assert_eq!(a.w.net.line_twin_of(t), Twin::None, "{name}: Twin::Of cleared");
        assert_eq!(a.w.net.line_share_n(l), 2, "{name}: parent share count 2");

        // Saving writes LTW2 (no LTW1) and omits share 1's route from the file
        let saved1 = a.save();
        assert!(saved1.windows(4).any(|w| w == b"LTW2"), "{name}: writes LTW2");
        assert!(!saved1.windows(4).any(|w| w == b"LTW1"), "{name}: does not write LTW1");
        assert_eq!(TrackApi::save_unread(&saved1), 0, "{name}: LTW2 save read whole");
        let (net_bytes, _) = super::saves::split_eras(&saved1);
        let (decoded, unread) = save::decode_read(net_bytes).unwrap();
        assert_eq!(unread, 0, "{name}");
        assert!(decoded.line_stops(t).is_empty() && decoded.line_path(t).is_empty(), "{name}: share route omitted in LTW2");
        assert_eq!(save::encode(&decoded), net_bytes, "{name}: decode->encode byte-identical");

        // Loading the LTW2 save rebuilds share 1's route, keeps the exact slot id, and re-saves byte-for-byte
        let mut b = TrackApi::new(-73.985, 40.758, true);
        b.w.net.shares_on = true;
        assert!(b.load(&saved1), "{name}: load LTW2 save");
        assert_eq!(b.w.net.line_shares(l), shares_a, "{name}: share slot id preserved across save/load");
        assert_eq!(b.w.net.line_stops(t), a.w.net.line_stops(t), "{name}: share stops rebuilt");
        assert_eq!(b.w.net.line_path(t), a.w.net.line_path(t), "{name}: share path rebuilt");
        assert_eq!(b.w.net.line_plats(t), a.w.net.line_plats(t), "{name}: share plats rebuilt");
        assert_eq!(b.w.net.line_back[t as usize], a.w.net.line_back[t as usize], "{name}: share return rebuilt");
        let saved2 = b.save();
        assert_eq!(saved2, saved1, "{name}: save -> load -> save byte for byte");

        // Digest matches Stage 1 baseline identically
        assert_eq!(digest_of(b, l, name), if name == "beside" { BESIDE_DIGEST } else { PIECE_DIGEST }, "{name}: digest parity");
    }
}

/// T-5004: a 6-track 3-share line (plus an interleaved line and a `shares = 1` switched-alone line) with
/// rates (`LRT1`), phases (`LPH1`), weekends (`LWE1`/`LWP1`), 5 rows + custom hours (`LPD1`/`LHR1`),
/// held offsets (`LOF1`), moved trains on all 3 shares (`LMV1`), boarding-only stops (`LBO2`), platform picks
/// (`LPF1`), headways (`LAU1`), and build days (`LBD1`) round-trips save -> load -> save byte for byte.
#[test]
fn t5004_six_track_three_shares_save_load_save_byte_identical() {
    use crate::track::params::HIGH;

    let (mut a, l, stops, _) = multi_track_line(6, 6);
    a.set_game_day(5);
    // Add an interleaved normal line and a second 2-track stretch with a switched-alone line (`shares = 1`)
    let other = a.new_line_id();
    assert_eq!(a.set_line_with_trains(other, &stops, 2, 2, 2, 30.0, 180.0, 0, 0x00ff00, "O".into()), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 400.0, 0.0, 0.0, 0.0, 2000.0, 400.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let s_a = station(&mut a, 500.0, 400.0, "AloneA");
    let s_b = station(&mut a, 1500.0, 400.0, "AloneB");
    let alone = a.new_line_id();
    assert_eq!(a.set_line_with_trains(alone, &[s_a, s_b], 4, 2, 2, 30.0, 180.0, 0, 0x0000ff, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_pairs(alone, true), 0, "{}", a.issues());
    assert_eq!(a.line_pairs(alone), 2, "alone runs on 1 share");
    assert_eq!(a.w.net.line_share_n(alone), 1);

    // Turn shares ON for the 6-track line (creates 2 share slots after `alone`: interleaved IDs!)
    assert_eq!(a.set_line_pairs(l, true), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let shares = a.w.net.line_shares(l);
    assert_eq!(shares.len(), 3, "3 shares on 6 tracks: {shares:?}");
    let (s1, s2) = (shares[1], shares[2]);
    assert!(s1 > alone && s2 > s1, "share slots interleaved after other lines");

    // First test 3-row shared line in a 5-row game (LPD1 extra slots preserved across share route rebuild on load)
    assert_eq!(a.set_line_periods(other, 5), 0, "{}", a.issues());
    let saved_mix = a.save();
    assert!(saved_mix.windows(4).any(|w| w == b"LPD1") && saved_mix.windows(4).any(|w| w == b"LTW2"));
    assert_eq!(TrackApi::save_unread(&saved_mix), 0);
    let mut bm = TrackApi::new(-73.985, 40.758, true);
    bm.w.net.shares_on = true;
    assert!(bm.load(&saved_mix));
    assert_eq!(bm.w.net.line_tph[s1 as usize], a.w.net.line_tph[s1 as usize], "3-row share slots 0..5 preserved in 5-row game");
    assert_eq!(bm.w.net.line_tph[s2 as usize], a.w.net.line_tph[s2 as usize]);
    assert_eq!(bm.save(), saved_mix, "3-row share in 5-row game save->load->save byte-identical");

    // Exercise LWE1/LWP1, LPD1/LHR1, LBO2, LPF1, LOF1, LMV1, LBD1
    assert_eq!(a.set_line_periods(l, 5), 0, "{}", a.issues());
    assert_eq!(a.set_line_hours(l, vec![6, 10, 15, 20, 23]), 0, "{}", a.issues());
    assert_eq!(a.set_line_weekend_counts(l, 6, 3, 3), 0, "{}", a.issues());
    assert_eq!(a.set_stop_only(l, stops[0], crate::track::net::pack_only(crate::track::net::BOARD_ONLY, 0)), 0, "{}", a.issues());
    // Move one train on each of share 0, share 1 and share 2
    let stride = a.line_trip_stride() as usize;
    let t0 = 2.0 * 86400.0 + 8.0 * 3600.0;
    let t1 = t0 + 3600.0;
    let trips = a.line_trips(l, t0, t1);
    let p_per_line = (2 * crate::track::params::SLOTS * crate::track::timing::PROFILE_VARS) as u32;
    let p_per_run = (crate::track::params::SLOTS * crate::track::timing::PROFILE_VARS) as u32;
    for (k, &slot_id) in shares.iter().enumerate() {
        let trip = trips.chunks(stride).find(|c| (c[0] as u32) / p_per_line == slot_id).expect("share trip");
        let run = ((trip[0] as u32) / p_per_run) % 2;
        let dep = trip[4];
        let delta = [20.0, 30.0, -25.0][k];
        assert_eq!(a.move_train_share(l, k as u32, run, dep, delta), 0, "move share {k}: {}", a.move_refusal_share(l, k as u32, run, dep, delta));
    }
    assert_eq!(a.line_move_count(l), 3, "moves stored on all 3 shares");
    // Held weekday & weekend offsets on parent and share slots
    a.w.net.line_offset.resize(a.w.net.line_count(), [None; crate::track::params::SLOTS]);
    a.w.net.line_offset_rest.resize(a.w.net.line_count(), [None; crate::track::params::SLOTS]);
    a.w.net.line_hold_rest.resize(a.w.net.line_count(), [0.0; crate::track::params::SLOTS]);
    a.w.net.line_offset[s1 as usize][HIGH] = Some(12.5);
    a.w.net.line_offset_rest[s2 as usize][HIGH] = Some(-18.0);
    a.w.net.line_hold_rest[s2 as usize][HIGH] = 60.0;

    let saved1 = a.save();
    for tag in [b"LTW2", b"LRT1", b"LPH1", b"LOF1", b"LMV1", b"LWE1", b"LWP1", b"LPD1", b"LHR1", b"LBO2", b"LBD1"] {
        assert!(saved1.windows(4).any(|w| w == tag), "expected block {}", std::str::from_utf8(tag).unwrap());
    }
    assert!(!saved1.windows(4).any(|w| w == b"LTW1"), "no LTW1 when shares_on");
    assert_eq!(TrackApi::save_unread(&saved1), 0, "saved1 read whole");

    let (net_bytes, _) = super::saves::split_eras(&saved1);
    let (decoded, unread) = save::decode_read(net_bytes).unwrap();
    assert_eq!(unread, 0);
    assert!(decoded.line_stops(s1).is_empty() && decoded.line_path(s1).is_empty());
    assert!(decoded.line_stops(s2).is_empty() && decoded.line_path(s2).is_empty());
    assert_eq!(save::encode(&decoded), net_bytes);

    let mut b = TrackApi::new(-73.985, 40.758, true);
    b.w.net.shares_on = true;
    assert!(b.load(&saved1), "load LTW2 save");
    assert_eq!(b.w.net.line_shares(l), shares, "share slot ids preserved");
    assert_eq!(b.line_pairs(l), 1);
    assert_eq!(b.line_pairs(alone), 2);
    assert_eq!(b.w.net.line_share_n(alone), 1);
    assert_eq!(b.line_move_count(l), 3, "all 3 share moves preserved");
    for &s in &shares {
        assert_eq!(b.w.net.line_stops(s), a.w.net.line_stops(s), "stops for {s}");
        assert_eq!(b.w.net.line_path(s), a.w.net.line_path(s), "path for {s}");
        assert_eq!(b.w.net.line_plats(s), a.w.net.line_plats(s), "plats for {s}");
        assert_eq!(b.w.net.line_back[s as usize], a.w.net.line_back[s as usize], "back for {s}");
        assert_eq!(b.w.net.line_tph[s as usize], a.w.net.line_tph[s as usize], "tph for {s}");
        assert_eq!(b.w.net.line_tph_rest[s as usize], a.w.net.line_tph_rest[s as usize], "rest tph for {s}");
        assert_eq!(b.w.net.line_phase_of(s), a.w.net.line_phase_of(s), "phase for {s}");
        assert_eq!(b.w.net.line_phase_rest_of(s), a.w.net.line_phase_rest_of(s), "rest phase for {s}");
        assert_eq!(b.w.net.stored_moves(s as usize), a.w.net.stored_moves(s as usize), "moves for {s}");
    }
    assert_eq!(b.w.net.offset_at(s1, HIGH), Some(12.5));
    assert_eq!(b.w.net.offset_rest_at(s2, HIGH), Some(-18.0));
    assert_eq!(b.w.net.line_hold_rest[s2 as usize][HIGH], 60.0);
    assert_eq!(b.line_totals(l), a.line_totals(l));
    assert_eq!(b.line_rows(l), a.line_rows(l));
    assert_eq!(b.line_tph_rest(l), a.line_tph_rest(l));
    assert_eq!(b.save(), saved1, "save -> load -> save byte for byte (count mode)");

    // Headway mode (LAU1) + deleting an earlier line (dense renumbering) -> save -> load -> save byte for byte
    assert_eq!(b.set_auto_headway(l, 300, 600, 1200), 0, "{}", b.issues());
    assert_eq!(b.remove_line(other), 0, "{}", b.issues());
    let saved_hw1 = b.save();
    assert!(saved_hw1.windows(4).any(|w| w == b"LAU1") && saved_hw1.windows(4).any(|w| w == b"LTW2"));
    assert_eq!(TrackApi::save_unread(&saved_hw1), 0);
    let mut c = TrackApi::new(-73.985, 40.758, true);
    c.w.net.shares_on = true;
    assert!(c.load(&saved_hw1));
    assert_eq!(c.w.net.line_shares(l).len(), 3);
    for k in 0..3 {
        assert!((c.line_totals(l)[3 + k] - b.line_totals(l)[3 + k]).abs() < 1e-9);
    }
    assert_eq!(c.save(), saved_hw1, "save -> load -> save byte for byte (headway + renumbered ids)");
}
