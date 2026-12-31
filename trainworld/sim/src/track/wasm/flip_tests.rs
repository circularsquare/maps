//! T-3297: a game's running side, set on an empty network and turned over on one with track.

use super::flip::*;
use super::*;
use crate::track::capacity::junction_crosses;
use crate::track::wasm::test_util::{at_node, ends, free, live as alive, node_near, scenes::{piece_near, station_named}, tool_station};

fn crossing(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && junction_crosses(n, k)).collect()
}
fn singles(a: &TrackApi) -> Vec<u32> {
    alive(a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == 1).collect()
}
fn sites(out: &[f64], kind: f64) -> Vec<u32> {
    out.chunks_exact(2).filter(|c| c[0] == kind).map(|c| c[1] as u32).collect()
}
/// The dead end or station nearest (x, y).
fn end_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32)
        .filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n == 1)
        .min_by(|&p, &q| {
            let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
            d(p).total_cmp(&d(q))
        })
        .unwrap()
}

/// A double main from (-3000, 0) to (5000, 0), a double branch from x = 1000 for (3500, 1500) laid with
/// a flyover, stations at the three ends, and a line from the main's west end to the branch's.
fn flyover_game(right_hand: bool) -> (TrackApi, u32) {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    assert_eq!(a.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
    a.set_route_ramp(true);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1000.0, 0.0, 0.0], free(3500.0, 1500.0)), &[], 2, true), 0, "{}", a.issues());
    a.set_route_ramp(false);
    let mut st = vec![];
    for (k, (x, y)) in [(-3000.0, 0.0), (5000.0, 0.0), (3500.0, 1500.0)].into_iter().enumerate() {
        let n = end_near(&a, x, y);
        st.push(tool_station(&mut a, n, 200, &format!("S{k}")));
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[st[0], st[2]], 6, 4, 2, 0, 0, "Branch".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, l)
}

fn stored_sides(mut a: TrackApi, line: u32) {
    let right = a.right_hand();
    let y = 4000.0;
    let pass_y = 12000.0;
    for h in [y, pass_y] {
        assert_eq!(a.add_route(&ends(free(0.0, h), free(4000.0, h)), &[], 1, false), 0, "{}", a.issues());
        for (x, far) in [(0.0, -2000.0), (4000.0, 6000.0)] {
            let joint = at_node(&a, node_near(&a, x, h));
            assert_eq!(a.add_route(&ends(joint, free(far, h)), &[], 2, false), 0, "{}", a.issues());
        }
    }
    let one = piece_near(&a, 2000.0, pass_y);
    assert_eq!(a.set_edges_oneway(&[one], &[1]), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, one, 2000.0, pass_y, 120, "Passing".into()), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(-3000.0, 6000.0), free(5000.0, 6000.0)), &[], 4, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(-3000.0, 8000.0), free(5000.0, 8000.0)), &[], 2, false), 0, "{}", a.issues());

    let mut bytes = a.save();
    let open = |bytes: &[u8]| {
        let mut game = TrackApi::new(-73.985, 40.758, right);
        game.set_cash(1e9);
        assert!(game.load(bytes));
        game
    };
    // Both loads have the same dense ids and the same coordinate rounding.
    let mut home = open(&bytes);
    bytes[22] ^= 1;
    let mut away = open(&bytes);
    assert_eq!(away.right_hand(), !right);
    let service = |game: &TrackApi| {
        assert!(!game.w.net.line_broken[line as usize]);
        let rows = game.line_run_rows(line);
        assert!(!rows.is_empty());
        (game.line_path(line), game.round_trip_s(line, &Default::default()).unwrap(), game.line_trains_now(line as usize), rows)
    };
    let expected = service(&home);
    assert_eq!(service(&away), expected);
    for (x, height) in [(-1500.0, 0.0), (0.0, 6000.0)] {
        let e = piece_near(&away, x, height);
        let before = away.w.net.slot_ways(e);
        assert_eq!(away.set_tracks_way(&[e], &[0], &[0]), 0, "{}", away.issues());
        assert_eq!(away.w.net.slot_ways(e), before);
        assert_eq!(service(&away), expected);
    }

    let ways = if right { [2, 1] } else { [1, 2] };
    let e = piece_near(&away, 2000.0, y);
    assert_eq!(away.add_track(&[e], 1), 0, "{}", away.issues());
    assert_eq!(away.w.net.edge_recs[e as usize].ways(!right), [ways[0], 3]);

    let mut looped = open(&bytes);
    assert_eq!(looped.add_station(2, e, 2000.0, y, 120, "Mid".into()), 0, "{}", looped.issues());
    let loop_piece = piece_near(&looped, 2000.0, y);
    assert_eq!(looped.w.net.edge_recs[loop_piece as usize].ways(!right), ways);

    let mut passing = open(&bytes);
    let mid = station_named(&passing, "Passing");
    assert_eq!(passing.add_passing_tracks(&[mid]), 0, "{}", passing.issues());
    let pass_piece = piece_near(&passing, 2000.0, pass_y);
    let tracks = &passing.w.net.edge_recs[pass_piece as usize];
    assert_eq!(tracks.ways(!right), [1, 1]);
    assert_eq!(tracks.recs().iter().position(|t| t.planned), Some(usize::from(right)));

    let fly = |game: &mut TrackApi| {
        let before = singles(game);
        let main = piece_near(game, 1000.0, 8000.0);
        game.set_auto_crossovers(true);
        game.set_route_ramp(true);
        let branch = ends([2.0, main as f64, 1000.0, 8000.0, 0.0], free(3500.0, 9500.0));
        assert_eq!(game.add_route(&branch, &[], 2, true), 0, "{}", game.issues());
        let legs: Vec<_> = singles(game).into_iter().filter(|e| !before.contains(e))
            .map(|e| (game.w.net.edge_way(e), game.w.net.laid_ramps(e).to_vec())).collect();
        assert!(legs.len() >= 2 && legs.iter().any(|(_, ramps)| !ramps.is_empty()));
        legs
    };
    assert_eq!(fly(&mut home), fly(&mut away));

    let mut turned = open(&bytes);
    for (height, automatic) in [(y, ways), (8000.0, [ways[1], ways[0]])] {
        let e = piece_near(&turned, -1000.0, height);
        assert_eq!(turned.set_tracks_way(&[e, e], &[0, 1], &[ways[1], ways[0]]), 0, "{}", turned.issues());
        assert_eq!(turned.set_tracks_way(&[e, e], &[0, 1], &[0, 0]), 0, "{}", turned.issues());
        assert_eq!(turned.w.net.slot_ways(e), automatic);
    }
}

fn stretch(a: &mut TrackApi, from: f64, to: f64, count: u8) -> u32 {
    let start = if alive(a).is_empty() { free(from, 0.0) } else { at_node(a, node_near(a, from, 0.0)) };
    assert_eq!(a.add_route(&ends(start, free(to, 0.0)), &[], count, false), 0, "{}", a.issues());
    piece_near(a, (from + to) / 2.0, 0.0)
}

fn reversed_main(right: bool) -> (TrackApi, u32) {
    let mut a = TrackApi::new(-73.985, 40.758, right);
    a.set_cash(1e9);
    a.set_auto_crossovers(true);
    let first = stretch(&mut a, 0.0, 3000.0, 2);
    let rev = if right { [1, 2] } else { [2, 1] };
    assert_eq!(a.set_tracks_way(&[first; 2], &[0, 1], &rev), 0, "{}", a.issues());
    (a, first)
}

fn automatic(a: &mut TrackApi, first: u32, pieces: &[u32]) {
    let rev = if a.right_hand() { [1, 2] } else { [2, 1] };
    for &e in pieces {
        assert_eq!(a.w.net.slot_ways(e), rev);
        assert!(a.w.net.edge_recs[e as usize].recs().iter().all(|r| r.set), "piece {e}");
    }
    assert_eq!(a.set_tracks_way(&[first; 2], &[0, 1], &[0, 0]), 0, "{}", a.issues());
    for &e in pieces {
        assert!(a.w.net.edge_recs[e as usize].recs().iter().all(|r| r.way == 0 && !r.set));
    }
}

// Automatic must distinguish a copied reversal from a network's own running side.
fn t8473_drawn_on_reversed_pair() {
    for right in [true, false] {
        let (mut a, first) = reversed_main(right);
        let next = stretch(&mut a, 3000.0, 6000.0, 2);
        automatic(&mut a, first, &[first, next]);
    }
}

// Removing both outer tracks can leave a pair running against the game's side.
fn t8473_outer_tracks_deleted() {
    for right in [true, false] {
        let mut a = TrackApi::new(-73.985, 40.758, right);
        a.set_cash(1e9);
        a.set_quad_by_direction(false);
        let e = stretch(&mut a, 0.0, 3000.0, 4);
        assert_eq!(a.w.net.slot_ways(e), if right { [2, 1, 2, 1] } else { [1, 2, 1, 2] });
        assert_eq!(a.delete_station_track(&[e; 2], &[0, 3], &[], u32::MAX), 0, "{}", a.issues());
        automatic(&mut a, e, &[e]);

        widened_sides(right);
    }
}

// A widened double keeps its original pair in the middle, unlike a drawn alternating quad.
fn widened_sides(right: bool) {
    let [left, right_way] = if right { [2, 1] } else { [1, 2] };
    for (count, one_way, sides) in [(2, false, [1, -1]), (3, false, [1, -1]), (1, false, [1, 1]), (1, true, [-1, -1])] {
        for grouped in [false, true] {
            let mut a = TrackApi::new(-73.985, 40.758, right);
            a.set_cash(1e9);
            a.set_quad_by_direction(grouped);
            let e = stretch(&mut a, 0.0, 3000.0, count);
            if one_way {
                assert_eq!(a.set_edges_oneway(&[e], &[1]), 0, "{}", a.issues());
            }
            for side in sides {
                assert_eq!(a.add_track(&[e], side), 0, "{}", a.issues());
            }
            assert_eq!(a.w.net.side_near(e), right);
            if count == 2 {
                let expected = [e, if right { 1 } else { 2 }];
                assert_eq!(a.own_way_sides(), expected);
                assert_eq!(a.own_way_sides_of(&[e]), expected);
            }
            let slots: Vec<_> = (0..count + 2).collect();
            assert_eq!(a.set_tracks_way(&vec![e; slots.len()], &slots, &vec![0; slots.len()]), 0, "{}", a.issues());
            let ways = match count {
                1 => vec![left, 3, right_way],
                2 if grouped => vec![left, left, right_way, right_way],
                2 => vec![left, right_way, left, right_way],
                _ => vec![left, right_way, 3, left, right_way],
            };
            assert_eq!(a.w.net.slot_ways(e), ways);
            if count != 2 { continue; }
            assert_eq!(a.undo(), 0);
            assert_eq!(a.delete_station_track(&[e; 2], &[0, 3], &[], u32::MAX), 0, "{}", a.issues());
            assert_eq!(a.w.net.slot_ways(e), [left, right_way]);
            assert_eq!(a.w.net.side_near(e), right);
            assert!(a.w.net.edge_recs[e as usize].recs().iter().all(|r| !r.set));
        }
    }
    let mut a = TrackApi::new(-73.985, 40.758, right);
    a.set_cash(1e9);
    stretch(&mut a, 0.0, 3000.0, 2);
    let mut bytes = a.save();
    bytes[22] ^= 1;
    assert!(a.load(&bytes));
    assert_eq!(a.right_hand(), !right);
    let e = piece_near(&a, 1500.0, 0.0);
    for side in [1, -1] {
        assert_eq!(a.add_track(&[e], side), 0, "{}", a.issues());
    }
    assert_eq!(a.w.net.side_near(e), right);
    assert!(a.w.net.edge_recs[e as usize].recs().iter().all(|r| !r.set));
}

// The reversed pair is at the end searched first, so a lost mark would change the side.
fn t8473_single_beside_reversal() {
    for right in [true, false] {
        let (mut a, _) = reversed_main(right);
        a.set_auto_crossovers(false);
        // Drawing the single into a loose double would inherit its width.
        assert_eq!(a.add_route(&ends(free(10000.0, 0.0), free(6000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let [start, joint] = [3000.0, 6000.0].map(|x| at_node(&a, node_near(&a, x, 0.0)));
        assert_eq!(a.add_route(&ends(start, joint), &[], 2, false), 0, "{}", a.issues());
        stretch(&mut a, 10000.0, 13000.0, 2);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let e = piece_near(&a, 8000.0, 0.0);
        assert_eq!(a.w.net.edge_tracks[e as usize], 1);
        let ways = if right { [2, 1] } else { [1, 2] };
        assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issues());
        assert_eq!(a.w.net.edge_recs[e as usize].ways(right), [ways[0], 3]);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.add_station(2, e, 8000.0, 0.0, 120, "Loop".into()), 0, "{}", a.issues());
        assert_eq!(a.w.net.edge_recs[piece_near(&a, 8000.0, 0.0) as usize].ways(right), ways);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.set_edges_oneway(&[e], &[1]), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, e, 8000.0, 0.0, 120, "Pass".into()), 0, "{}", a.issues());
        let n = station_named(&a, "Pass");
        assert_eq!(a.add_passing_tracks(&[n]), 0, "{}", a.issues());
        let t = &a.w.net.edge_recs[piece_near(&a, 8000.0, 0.0) as usize];
        assert_eq!(t.ways(right), [1, 1]);
        assert_eq!(t.recs().iter().position(|t| t.planned), Some(usize::from(right)));
    }
}

// The two halves have opposite nearest doubles but belong to one station.
fn t8473_joint_loop() {
    for right in [true, false] {
        for x in [2000.0, 2060.0] {
            let mut home = TrackApi::new(-73.985, 40.758, right);
            home.set_cash(1e9);
            home.set_auto_crossovers(true);
            stretch(&mut home, 0.0, 2000.0, 1);
            stretch(&mut home, 0.0, -3000.0, 2);
            assert_eq!(home.construct_all(), 0, "{}", home.issues());
            let mut bytes = home.save();
            bytes[22] ^= 1;
            let mut a = TrackApi::new(-73.985, 40.758, right);
            assert!(a.load(&bytes));
            assert_eq!(a.right_hand(), !right);
            a.set_cash(1e9);
            a.set_auto_crossovers(true);
            stretch(&mut a, 2000.0, 4000.0, 1);
            stretch(&mut a, 4000.0, 7000.0, 2);
            let e = piece_near(&a, x, 0.0);
            assert_eq!(a.add_station(2, e, x, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
            let mid = station_named(&a, "Mid");
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            let pic = a.station_picture(mid);
            assert_eq!(pic[6], 2.0);
            let rows = [pic[9] as u8, pic[9 + super::platpic::PICTURE_ROW] as u8];
            let parts = [1990.0, 2010.0].map(|at| piece_near(&a, at, 0.0));
            assert_ne!(parts[0], parts[1]);
            for p in parts {
                assert_eq!(a.w.net.slot_ways(p), rows, "at {x}, piece {p}");
            }
            let stops = [-3000.0, 7000.0].map(|at| {
                let n = end_near(&a, at, 0.0);
                tool_station(&mut a, n, 200, &format!("End{at}"))
            });
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[stops[0], mid, stops[1]], 6, 4, 2, 0, 0, "Joint".into()), 0, "{}", a.issues());
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            assert!(!a.w.net.line_broken[l as usize]);
            assert!(!a.line_run_rows(l).is_empty());
        }
    }
}

// The free track at the join can replace the provisional direction after widening.
fn t8473_added_way_from_free_track() {
    let (mut a, d) = reversed_main(true);
    let len = a.w.net.edge_len[d as usize];
    a.set_route_pick(&[d as f64, 0.0, len, -1.0, -1.0, -1.0, -1.0, -1.0]);
    a.set_route_ways(&[1]);
    let e = stretch(&mut a, 3000.0, 6000.0, 1);
    assert_eq!(a.w.net.slot_ways(e), [1]);
    assert_eq!(a.add_track(&[e], -1), 0, "{}", a.issues());
    automatic(&mut a, d, &[d, e]);
}

fn reopen(a: &mut TrackApi, turn: bool) {
    let side = a.right_hand();
    let mut bytes = a.save();
    if turn { bytes[22] ^= 1; }
    assert!(a.load(&bytes));
    assert_eq!(a.right_hand(), side != turn);
}

// The retained pair needs its mark even when its ways match the game's default.
fn t8473_delete_in_turned_network() {
    for right in [false, true] {
        let edit = |turn| {
            let mut a = TrackApi::new(-73.985, 40.758, right);
            a.set_cash(1e9);
            a.set_quad_by_direction(false);
            stretch(&mut a, 0.0, 3000.0, 4);
            stretch(&mut a, 3000.0, 6000.0, 4);
            reopen(&mut a, turn);
            let e = piece_near(&a, 1500.0, 0.0);
            assert_eq!(a.delete_station_track(&[e; 2], &[0, 3], &[], u32::MAX), 0, "{}", a.issues());
            for reload in [false, true] {
                if reload { reopen(&mut a, false); }
                let e = piece_near(&a, 1500.0, 0.0);
                assert_eq!(a.w.net.slot_ways(e), if right { [1, 2] } else { [2, 1] });
                assert!(a.w.net.edge_recs[e as usize].recs().iter().all(|r| r.set), "turn {turn}, reload {reload}");
                assert_eq!(a.w.net.side_near(e), right);
            }
            let e = piece_near(&a, 1500.0, 0.0);
            assert_eq!(a.set_tracks_way(&[e; 2], &[0, 1], &[0, 0]), 0, "{}", a.issues());
            a.w.net.slot_ways(e)
        };
        let home = edit(false);
        assert_eq!(home, if right { [2, 1] } else { [1, 2] });
        assert_eq!(edit(true), home);
    }
}

// The middle pair runs against the quad's side, the outer pair with it.
fn t8473_branch_off_quad() {
    for (right, slot) in [(true, 0), (true, 1), (false, 1)] {
        let mut a = TrackApi::new(-73.985, 40.758, right);
        a.set_cash(1e9);
        a.set_quad_by_direction(false);
        stretch(&mut a, 0.0, 6000.0, 4);
        if !right { reopen(&mut a, true); }
        let q = piece_near(&a, 1000.0, 0.0);
        a.set_route_pick(&[q as f64, slot as f64, 1000.0, (slot + 1) as f64, -1.0, -1.0, f64::NAN, -1.0]);
        let stroke = ends([2.0, q as f64, 1000.0, 0.0, 0.0], free(3500.0, 1500.0));
        assert_eq!(a.add_route(&stroke, &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        let middle = slot == 1;
        assert_eq!(a.w.net.slot_ways(e), if right == middle { [1, 2] } else { [2, 1] });
        assert!(a.w.net.edge_recs[e as usize].recs().iter().all(|r| r.set == middle), "right {right}, slot {slot}");
        if right && middle {
            assert_eq!(a.set_tracks_way(&[e; 2], &[0, 1], &[0, 0]), 0, "{}", a.issues());
            assert_eq!(a.w.net.slot_ways(e), [2, 1]);
        }
    }
}

fn t8490_continue_widened_double() {
    for right in [true, false] {
        let side = if right { "right-hand" } else { "left-hand" };
        let mut a = TrackApi::new(-73.985, 40.758, right);
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        a.set_quad_by_direction(false);
        let d = stretch(&mut a, 0.0, 3000.0, 2);
        assert_eq!(a.add_track(&[d], 1), 0, "{side} {}", a.issues());
        assert_eq!(a.add_track(&[d], -1), 0, "{side} {}", a.issues());
        let expected = if right { [1, 2, 1, 2] } else { [2, 1, 2, 1] };
        let automatic = if right { [2, 1, 2, 1] } else { [1, 2, 1, 2] };
        assert_eq!(a.w.net.slot_ways(d), expected, "{side}");
        let e = stretch(&mut a, 3000.0, 6000.0, 4);
        for slot in 0..4 {
            assert_eq!(a.w.net.joined_ends(e, 0, slot), [(d, 1, slot)], "{side} slot {slot}");
        }
        assert_eq!(a.w.net.slot_ways(e), expected, "{side}");

        assert!(a.w.net.edge_recs[e as usize].recs().iter().all(|r| r.set), "{side}");
        assert_eq!(a.undo(), 0, "{side}");
        assert_eq!(alive(&a), [d], "{side}");
        for slot in [0, 3] {
            assert_eq!(a.w.net.edge_recs[d as usize].recs()[slot].join[1], crate::track::tracks::Join::Loose, "{side}");
        }
        assert_eq!(a.redo(), 0, "{side}");
        assert_eq!(a.set_tracks_way(&[e; 4], &[0, 1, 2, 3], &[0; 4]), 0, "{side} {}", a.issues());
        assert_eq!(a.w.net.slot_ways(e), automatic, "{side}");
        assert!(a.w.net.edge_recs[e as usize].recs().iter().all(|r| !r.set), "{side}");
        assert_eq!(a.undo(), 0, "{side}");
        assert_eq!(a.w.net.slot_ways(e), expected, "{side}");

        for (piece, x, name) in [(d, 1000.0, "A"), (e, 5000.0, "B")] {
            assert_eq!(a.add_station(3, piece, x, 0.0, 160, name.into()), 0, "{side} {}", a.issues());
        }
        let stops = ["A", "B"].map(|name| station_named(&a, name));
        let line = a.new_line_id();
        assert_eq!(a.set_line_with_trains(line, &stops, 6, 6, 6, 8, 255, "L".into()), 0, "{side} {}", a.issues());
        a.settle_owed();
        assert!(!a.line_broken(line), "{side}");
        assert!(!a.line_run_rows(line).is_empty(), "{side}");
    }
}

// The drawn-on piece is nearer to its source than the network whose side the source left.
fn t8473_drawn_on_in_turned_network() {
    for right in [true, false] {
        let mut a = TrackApi::new(-73.985, 40.758, !right);
        a.set_cash(1e9);
        stretch(&mut a, 3000.0, 6000.0, 1);
        stretch(&mut a, 3000.0, 0.0, 2);
        stretch(&mut a, 6000.0, 9000.0, 2);
        reopen(&mut a, true);
        let [home, d] = [1500.0, 7500.0].map(|x| piece_near(&a, x, 0.0));
        let (theirs, ours) = if right { ([1, 2], [2, 1]) } else { ([2, 1], [1, 2]) };
        assert_eq!([a.w.net.slot_ways(home), a.w.net.slot_ways(d)], [theirs; 2]);
        assert_eq!(a.set_tracks_way(&[d; 2], &[0, 1], &ours), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(home), theirs);
        let e = stretch(&mut a, 9000.0, 12000.0, 2);
        for piece in [d, e] {
            assert_eq!(a.w.net.slot_ways(piece), ours);
            assert!(a.w.net.edge_recs[piece as usize].recs().iter().all(|r| r.set), "right {right}, piece {piece}");
        }
        assert_eq!(a.set_tracks_way(&[d; 2], &[0, 1], &[0, 0]), 0, "{}", a.issues());
        for piece in [d, e] {
            assert_eq!(a.w.net.slot_ways(piece), theirs);
            assert!(a.w.net.edge_recs[piece as usize].recs().iter().all(|r| !r.set), "right {right}, piece {piece}");
        }
    }
}

// Both doubles keep the side they had, though one Add a track covers them.
fn t8473_added_over_both_sides() {
    for right in [true, false] {
        for (clicked, side) in [(0, 1), (0, -1), (1, 1), (1, -1)] {
            let mut a = TrackApi::new(-73.985, 40.758, !right);
            a.set_cash(1e9);
            a.set_quad_by_direction(false);
            stretch(&mut a, 0.0, 3000.0, 2);
            reopen(&mut a, true);
            assert_eq!(a.add_route(&ends(free(6000.0, 0.0), free(9000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let [start, joint] = [3000.0, 6000.0].map(|x| at_node(&a, node_near(&a, x, 0.0)));
            assert_eq!(a.add_route(&ends(start, joint), &[], 2, false), 0, "{}", a.issues());
            let pieces = [1500.0, 7500.0].map(|x| piece_near(&a, x, 0.0));
            assert_ne!(a.w.net.slot_ways(pieces[0]), a.w.net.slot_ways(pieces[1]));
            assert_eq!(a.add_track(&[pieces[clicked]], side), 0, "{}", a.issues());
            for (e, keeps) in pieces.into_iter().zip([!right, right]) {
                let tracks = &a.w.net.edge_recs[e as usize];
                assert_eq!(tracks.n(), 3, "right {right}, clicked {clicked}, side {side}");
                assert!(tracks.recs().iter().all(|r| !r.set), "right {right}, clicked {clicked}, side {side}, piece {e}");
                assert_eq!(a.w.net.side_near(e), keeps);
            }
        }
    }
}

fn t8405_opposite_groups() {
    let mut a = crate::track::wasm::test_util::api_rich();
    for y in [0.0, 2000.0] {
        assert_eq!(a.add_route(&ends(free(0.0, y), free(4000.0, y)), &[], 2, false), 0);
    }
    assert_eq!(a.add_route(&ends(free(0.0, 4000.0), free(4000.0, 4000.0)), &[], 1, false), 0);
    assert_eq!(a.construct_all(), 0);
    let mut turn = vec![false; a.w.net.edge_count()];
    turn[piece_near(&a, 2000.0, 2000.0) as usize] = true;
    let single = piece_near(&a, 2000.0, 4000.0) as usize;
    turn[single] = true;
    a.w.turn_pieces(&turn);
    assert_eq!(a.w.net.edge_recs[single].single_way(), 0);
    let check = |a: &TrackApi| {
        for y in [0.0, 2000.0] {
            assert_eq!(a.w.net.side_of(piece_near(a, 2000.0, y)), a.right_hand() == (y == 0.0));
        }
    };
    check(&a);
    let right = a.right_hand();
    let bytes = a.save();
    assert!(a.load(&bytes));
    check(&a);
    a.flip_right_hand();
    assert_eq!(a.right_hand(), !right);
    check(&a);
    let joint = at_node(&a, node_near(&a, 4000.0, 2000.0));
    assert_eq!(a.add_route(&ends(joint, free(7000.0, 2000.0)), &[], 2, false), 0);
    assert_eq!(a.w.net.side_of(piece_near(&a, 5500.0, 2000.0)), right);
}

#[test]
fn t3297_flip_keeps_a_flyover_grade_separated() {
    t8473_drawn_on_in_turned_network();
    t8473_added_over_both_sides();
    t8490_continue_widened_double();
    t8405_opposite_groups();
    t8473_added_way_from_free_track();
    t8473_delete_in_turned_network();
    t8473_branch_off_quad();
    t8473_drawn_on_reversed_pair();
    t8473_outer_tracks_deleted();
    t8473_single_beside_reversal();
    t8473_joint_loop();
    for right_hand in [true, false] {
        let (mut a, line) = flyover_game(right_hand);
        let legs: Vec<u32> = singles(&a).into_iter().filter(|&e| matches!(a.w.net.oneway_of(e), 1 | 2)).collect();
        let ways: Vec<u8> = legs.iter().map(|&e| a.w.net.oneway_of(e)).collect();
        assert!(legs.len() >= 2 && ways.iter().all(|&w| w == 1 || w == 2), "{ways:?}");
        assert!(crossing(&a).is_empty(), "laid grade-separated");
        let out = a.flip_right_hand();
        assert_eq!(a.right_hand(), !right_hand);
        // every leg turned round, nothing left to fix, the line still running on the legs
        assert_eq!(sites(&out, FLIP_REVERSED).len(), legs.len(), "{out:?}");
        for (&e, &w) in legs.iter().zip(&ways) {
            assert_eq!(a.w.net.oneway_of(e), 3 - w, "leg {e}");
            assert_eq!(a.w.net.edge_way(e), 3 - w, "leg {e} runs its set way");
        }
        assert!(sites(&out, FLIP_BROKEN).is_empty() && sites(&out, FLIP_FLAT).is_empty() && sites(&out, FLIP_UNUSABLE).is_empty(), "{out:?}");
        assert!(crossing(&a).is_empty(), "still grade-separated, right hand {right_hand}");
        assert!(!a.w.net.line_broken[line as usize]);
        // its way out is now the other leg (the one that was its way back), so it is moved there
        assert_eq!(sites(&out, FLIP_MOVED), vec![line], "{out:?}");
        assert!(!a.can_undo(), "the history is dropped");
        // and back
        a.flip_right_hand();
        assert_eq!(a.right_hand(), right_hand);
        for (&e, &w) in legs.iter().zip(&ways) {
            assert_eq!(a.w.net.oneway_of(e), w);
        }
        assert!(crossing(&a).is_empty());
        stored_sides(a, line);
    }
}
