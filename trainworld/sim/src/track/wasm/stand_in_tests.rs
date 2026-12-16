//! T-4909: a line over an old quad's inner two tracks, one stop each way at the station across the pairs, and the tap on its other node.

use super::*;
use super::draw::TEMPLATE_SIDE;
use crate::track::wasm::test_util::{ones_at, plat_of, stand_in_of};

/// An old two-pair quad 4 km long along y = 0 whose pairs meet again past each end (a hub at x = -400 and 4400, a
/// double on to a terminal at x = -1200 and 5200): the api, the two pairs' pieces, the terminals' nodes and the plane scale.
pub(super) fn quad() -> (TrackApi, [u32; 2], [u32; 2], f64) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.old_quads = true;
    a.set_route_tangent(true);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
    let k = a.w.net.k_at(0.0);
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    let at = |y: f64| *live.iter().min_by(|&&p, &&q| a.w.net.project(p, 2000.0, y).1.total_cmp(&a.w.net.project(q, 2000.0, y).1)).unwrap();
    let (local, express) = (at(0.0), at(QUAD_SPACING * k));
    let mut term = [0u32; 2];
    for (i, (x, far)) in [(-400.0, -1200.0), (4400.0, 5200.0)].into_iter().enumerate() {
        let (b, c) = (&a.w.net.edge_b, &a.w.net.edge_a);
        // the pair ends at that side
        let (n_local, n_express) = if i == 0 { (c[local as usize], c[express as usize]) } else { (b[local as usize], b[express as usize]) };
        let join = |a: &mut TrackApi, node: u32, to: [f64; 5]| {
            let ends = [1.0, node as f64, 0.0, 0.0, 0.0, to[0], to[1], to[2], to[3], to[4]];
            assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
            a.route_end()
        };
        let hub = join(&mut a, n_local, [0.0, 0.0, x, 0.0, 0.0]);
        let h = hub as f64;
        let _ = join(&mut a, n_express, [1.0, h, 0.0, 0.0, 0.0]);
        term[i] = join(&mut a, hub, [0.0, 0.0, far, 0.0, 0.0]);
    }
    (a, [local, express], term, k)
}

/// The quad with a station across its inner two tracks at the middle and a terminal at each end: the api, the two ends, and
/// the anchors on the pairs the line may stop at: the one a run going east (x growing) stops at, and the one going west.
pub(super) fn rig() -> (TrackApi, [u32; 2], u32, u32, [u32; 2]) {
    let (mut a, pieces, term, k) = quad();
    for t in term {
        assert_eq!(a.add_station(1, t, 0.0, 0.0, 200, format!("T{t}")), 0, "{}", a.issues());
    }
    assert_eq!(a.add_station_as(3, pieces[0], 2000.0, 0.0, 200, "Gap".into(), TEMPLATE_SIDE, 2, 2000.0, 4.0 * k), 0, "{}", a.issues());
    let (mut east, mut west) = (0, 0);
    for m in 0..a.w.net.node_count() as u32 {
        if a.w.net.anchor_of(m).is_some() && a.w.net.station_name(m) == "Gap" {
            // the express pair's inner track runs east, the local pair's west (a line routed through each shows it, below)
            if a.w.net.anchor_of(m).unwrap().0 == pieces[1] { east = m } else { west = m }
        }
    }
    assert!(east != 0 && west != 0 && a.w.net.station_of(east) == a.w.net.station_of(west));
    (a, pieces, east, west, term)
}
pub(super) fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, stops, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    id
}
/// The pieces a path runs on, in order, each once.
fn on(path: &[crate::track::net::PathEntry]) -> Vec<u32> {
    let mut v: Vec<u32> = path.iter().map(|&p| path_edge(p)).collect();
    v.dedup();
    v
}

/// Verify that every reader of line `l`'s per-run stops agrees with `run_nodes` and the line is cleanly drawn and unbroken.
fn readers_agree(a: &mut TrackApi, l: u32, tag: &str) {
    a.settle_owed();
    let n = &a.w.net;
    assert!(!n.line_broken[l as usize], "{tag}: line broken: {:?}", n.check_line(l));
    assert!(n.line_breaks(l).is_empty(), "{tag}: I1/I2 breaks: {:?}", n.line_breaks(l));
    let runs = n.line_runs(l);
    let stops = n.line_stops(l);
    let fwd = crate::track::runs::run_nodes(runs, stops, 0);
    let bwd = crate::track::runs::run_nodes(runs, stops, 1);
    let svc_r0 = &a.w.svc.lines[l as usize].runs[0];
    assert_eq!(svc_r0.stop_idx.len(), fwd.len(), "{tag}: service run 0 stop count");
    for (j, &exp) in fwd.iter().enumerate() {
        if !svc_r0.passes(j) {
            assert_eq!(svc_r0.nodes[svc_r0.stop_idx[j] as usize], exp, "{tag}: service run 0 stop {j} == run_nodes");
        }
    }
    let want_fwd = if fwd == stops { vec![] } else { fwd.clone() };
    assert_eq!(a.line_fwd_stops(l), want_fwd, "{tag}: line_fwd_stops");
    let want_bwd = if bwd == stops { vec![] } else { bwd.clone() };
    assert_eq!(a.line_back_stops(l), want_bwd, "{tag}: line_back_stops");
    assert_eq!(n.line_ones(l), ones_at(n, l).as_slice(), "{tag}: line_ones cache == ones_at");
    assert_eq!(n.line_plats(l), plat_of(n, l).as_slice(), "{tag}: line_plats cache == plat_of");
    assert!(!a.line_polylines_of(&[l]).is_empty(), "{tag}: line is drawn");
}

fn tier(a: &TrackApi, l: u32, station: u32) -> f64 {
    a.stop_tiers(l).chunks_exact(3).find(|row| row[0] == station as f64).unwrap()[1]
}

/// T-5866 (R44): a line listed at the anchor whose platform its forward run does not pass (`west`) stands in at
/// the station's other anchor (`east`) going out and at `west` coming back; tapping `east` (in use by run 0) takes the
/// stop out, and one undo restores it.
#[test]
fn t4909_tap_on_the_other_nodes_moves_the_forward_run() {
    let (mut a, pieces, east, west, term) = rig();
    let l = line(&mut a, &[term[0], west, term[1]]);
    readers_agree(&mut a, l, "initial");
    let n = &a.w.net;
    assert_eq!(n.line_stops(l), &[term[0], west, term[1]], "listed at west");
    assert_eq!(stand_in_of(n, l), &[(west, east)], "run 0 stands at east");
    assert!(on(n.line_path(l)).contains(&pieces[1]) && !on(n.line_path(l)).contains(&pieces[0]), "{:?}", on(n.line_path(l)));
    let (_, back) = n.back_run(l).unwrap();
    assert!(on(&back).contains(&pieces[0]), "the return runs the local pair");
    assert_eq!(a.line_fwd_stops(l), vec![term[0], east, term[1]]);
    assert!(a.line_back_stops(l).is_empty(), "run 1 stops at the stop's own node");
    let chip = a.line_stop_picks(l);
    assert_eq!((chip[2], chip[3]), (east as f64, west as f64), "each run stops at its own node");
    let cx = crate::track::complexes::ComplexesOnce::new();
    assert!(crate::track::runs::resplit(n, n.line_runs(l), n.line_exact[l as usize], n.line_stops(l), n.line_one_way[l as usize], Some(n.line_path(l)), &cx).is_none(), "resplit on own path is None");
    let same = super::lines::set_stops_data(n, l, &[term[0], west, term[1]]).expect("set_stops_data");
    assert_eq!(same.runs, *n.line_runs(l), "set_stops_data with same stops gives same runs");
    // the stand-in run 0 uses is a stop of the line to the tap: it takes the stop out; one undo restores it
    assert_eq!(tier(&a, l, east), 0.0);
    assert_eq!(a.toggle_stop(l, east), 0, "{}", a.issues());
    readers_agree(&mut a, l, "after tap removes stop");
    assert_eq!(a.w.net.line_stops(l), &[term[0], term[1]]);
    assert!(stand_in_of(&a.w.net, l).is_empty());
    assert_eq!(a.undo(), 0);
    readers_agree(&mut a, l, "after undo");
    assert_eq!(a.w.net.line_stops(l), &[term[0], west, term[1]]);
    assert_eq!(stand_in_of(&a.w.net, l), &[(west, east)]);
}

/// Boarding-only goes when the tap on the forward stand-in removes the stop and comes back with one undo.
#[test]
fn t4909_what_a_stop_keeps_follows_it() {
    let (mut a, _, east, west, term) = rig();
    let l = line(&mut a, &[term[0], west, term[1]]);
    let k = crate::track::net::pack_only(crate::track::net::BOARD_ONLY, crate::track::net::ALIGHT_ONLY);
    assert_eq!(a.set_stop_only(l, west, k), 0, "{}", a.issues());
    assert_eq!(a.toggle_stop(l, east), 0, "{}", a.issues());
    assert!(a.line_stop_only(l).is_empty());
    assert_eq!(a.undo(), 0);
    assert_eq!(a.line_stop_only(l), vec![west, k as u32]);
}

/// A station that is no stand-in of the line's stops is added as a stop as ever, and the hover's path for the tap is the stops'.
#[test]
fn t4909_a_node_of_no_stop_s_station_is_added_as_before() {
    let (mut a, _, east, west, term) = rig();
    let l = line(&mut a, &[term[0], term[1]]);
    assert!(tier(&a, l, east) >= 1.0);
    let click = a.click_path(l, east);
    assert!(click.len() > 2 && click[0] >= 1.0, "sister-node insert preview: {click:?}");
    assert_eq!(a.add_stop(l, east), 0, "{}", a.issues());
    // (one of the station's two nodes, as a one-way platform's tap always went: the one whose route is better)
    let stops = a.w.net.line_stops(l);
    assert!(stops.len() == 3 && [east, west].contains(&stops[1]), "{stops:?}");
}

/// T-4938: a multi-node station where one node (`both`) serves both ways and its sister node (`east_only`) serves
/// only run 1's way: tapping `east_only` picks it for run 1 even though `both` also serves that way, routes run 1
/// over `east_only`'s track, shows both in the track chip, and a second tap takes the stop out.
#[test]
fn t4938_tap_on_sister_node_overrides_own_node_that_serves_too() {
    let (mut a, pieces, term, k) = quad();
    for t in term {
        assert_eq!(a.add_station(1, t, 0.0, 0.0, 200, format!("T{t}")), 0, "{}", a.issues());
    }
    // 3-track station across both tracks of local (`pieces[0]`, serves both ways) and the inner track of express (`pieces[1]`, serves east only)
    assert_eq!(a.add_station_as(3, pieces[0], 2000.0, 0.0, 200, "Span3".into(), TEMPLATE_SIDE, 3, 2000.0, 2.0 * k), 0, "{}", a.issues());
    let (mut both, mut east_only) = (0, 0);
    for m in 0..a.w.net.node_count() as u32 {
        if a.w.net.anchor_of(m).is_some() && a.w.net.station_name(m) == "Span3" {
            if a.w.net.anchor_of(m).unwrap().0 == pieces[0] { both = m } else { east_only = m }
        }
    }
    assert!(both != 0 && east_only != 0 && a.w.net.station_of(both) == a.w.net.station_of(east_only));
    assert!(!a.w.net.way_limited(both), "local anchor serves both ways");
    assert!(a.w.net.way_limited(east_only), "express anchor serves east only");
    // Line running west (term[1] -> both -> term[0]): run 0 goes west, run 1 goes east (which both `both` and `east_only` serve)
    let l = line(&mut a, &[term[1], both, term[0]]);
    let path = a.w.net.line_path(l).to_vec();
    assert!(stand_in_of(&a.w.net, l).is_empty());
    assert_eq!(tier(&a, l, east_only), 2.0);
    let pick_hover = a.click_path(l, east_only);
    assert_eq!((pick_hover[0], pick_hover[1]), (-1.0, -1.0), "pick keeps bulk tier");
    // Tap on `east_only` picks it for run 1
    assert_eq!(a.add_stop(l, east_only), 0, "{}", a.issues());
    a.settle_owed();
    let n = &a.w.net;
    let live_edges: Vec<f64> = {
        let back = n.line_back[l as usize].as_ref().map_or(&[][..], |b| b.path.as_slice());
        crate::track::net::app_path(n.line_path(l))
            .into_iter()
            .chain(crate::track::net::app_path(back))
            .map(|p| (p >> 1) as f64)
            .collect()
    };
    assert_eq!(&pick_hover[2..], live_edges.as_slice(), "pick preview equals live path and return after tap");
    assert_eq!(n.line_stops(l), &[term[1], both, term[0]], "stops unchanged");
    assert_eq!(stand_in_of(n, l), &[(both, east_only)], "sister node picked for run 1");
    assert_eq!(n.line_path(l), &path[..], "forward path unchanged");
    assert!(a.line_fwd_stops(l).is_empty(), "run 0 stays at `both`");
    assert_eq!(a.line_back_stops(l), vec![term[1], east_only, term[0]], "run 1 stops at sister node");
    let (_, back) = n.back_run(l).unwrap();
    assert!(on(&back).contains(&pieces[1]), "return runs over express pair: {:?}", on(&back));
    let chip = a.line_stop_picks(l);
    assert_eq!((chip[2], chip[3]), (both as f64, east_only as f64), "track chip shows both nodes");
    // Second tap on `east_only` (now in use) takes the stop out; undos restore
    assert_eq!(tier(&a, l, east_only), 0.0);
    assert_eq!(a.toggle_stop(l, east_only), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(l), &[term[1], term[0]]);
    assert!(stand_in_of(&a.w.net, l).is_empty());
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.line_stops(l), &[term[1], both, term[0]]);
    assert_eq!(stand_in_of(&a.w.net, l), &[(both, east_only)]);
    assert_eq!(a.undo(), 0);
    assert!(stand_in_of(&a.w.net, l).is_empty());
}

fn span3() -> (TrackApi, [u32; 2], u32, u32) {
    let (mut a, pieces, term, k) = quad();
    for t in term {
        assert_eq!(a.add_station(1, t, 0.0, 0.0, 200, format!("T{t}")), 0, "{}", a.issues());
    }
    assert_eq!(a.add_station_as(3, pieces[0], 2000.0, 0.0, 200, "Span3".into(), TEMPLATE_SIDE, 3, 2000.0, 2.0 * k), 0, "{}", a.issues());
    let (mut both, mut east_only) = (0, 0);
    for m in 0..a.w.net.node_count() as u32 {
        if a.w.net.anchor_of(m).is_some() && a.w.net.station_name(m) == "Span3" {
            if a.w.net.anchor_of(m).unwrap().0 == pieces[0] { both = m } else { east_only = m }
        }
    }
    assert!(both != 0 && east_only != 0 && a.w.net.station_of(both) == a.w.net.station_of(east_only));
    (a, term, both, east_only)
}

#[test]
fn t5866_tap_on_free_sister_node_moves_outbound_visit() {
    let (mut a, term, both, east_only) = span3();
    let l = line(&mut a, &[term[0], both, term[1]]);
    let k = crate::track::net::pack_only(crate::track::net::BOARD_ONLY, crate::track::net::ALIGHT_ONLY);
    assert_eq!(a.set_stop_only(l, both, k), 0, "{}", a.issues());
    readers_agree(&mut a, l, "initial");
    assert_eq!(tier(&a, l, east_only), 2.0);
    assert_eq!(a.add_stop(l, east_only), 0, "{}", a.issues());
    readers_agree(&mut a, l, "after move");
    assert_eq!(a.w.net.line_stops(l), &[term[0], both, term[1]]);
    assert_eq!(stand_in_of(&a.w.net, l), &[(both, east_only)]);
    assert_eq!(a.line_fwd_stops(l), vec![term[0], east_only, term[1]]);
    assert!(a.line_back_stops(l).is_empty());
    assert_eq!(a.line_stop_only(l), vec![both, k as u32]);
    assert_eq!(a.undo(), 0);
    readers_agree(&mut a, l, "after undo");
    assert_eq!(a.w.net.line_stops(l), &[term[0], both, term[1]]);
    assert!(stand_in_of(&a.w.net, l).is_empty());
    assert_eq!(a.line_stop_only(l), vec![both, k as u32]);
}

#[test]
fn t6669_tapping_two_way_sister_at_end_leaves_arrival_side_open() {
    let (mut a, term, both, east_only) = span3();
    let l = line(&mut a, &[term[0], east_only]);
    assert_eq!(super::platforms::platform_sides(&a.w.net, both), &[0, 1]);
    assert_eq!(a.toggle_stop(l, both), 0, "{}", a.issues());
    let runs = a.w.net.line_runs(l);
    for (r, i) in [(0, runs[0].len() - 1), (1, 0)] {
        let end = runs[r][i];
        assert_eq!((end.node, end.serves), (both, east_only));
        assert_eq!(crate::track::runs::end_pin(runs, r, i), crate::track::runs::Pin::Pinned);
        assert_eq!(end.stand().pinned, None);
    }
    assert!(a.w.net.path_reversals(a.w.net.line_path(l)).is_empty());
}

#[test]
fn t6669_sister_platform_moves_one_run_and_keeps_picks() {
    use crate::track::net::{BOARD_ONLY, EXACT_ONLY, pack_only};
    let (mut a, term, both, east_only) = span3();
    let stops = [term[0], both, term[1]];
    let l = line(&mut a, &stops);
    let k = pack_only(BOARD_ONLY, 0);
    assert_eq!(a.set_stop_only(l, both, k), 0, "{}", a.issues());
    let mut runs = a.w.net.line_runs(l).clone();
    runs[1][1].pin = crate::track::runs::Pin::Pinned;
    assert_eq!(a.commit_runs(l, runs, vec![], super::crossovers::EditKind::Add, false), Ok(0));
    let before = a.w.net.line_runs(l).clone();
    assert!(before[1][1].is_pinned());
    let button = |a: &mut TrackApi| a.platform_stop(l, east_only, EXACT_ONLY as u32, super::platforms::NO_PLACE as u32);
    for tap in [true, false] {
        let result = if tap { a.toggle_stop(l, east_only) } else { button(&mut a) };
        assert_eq!(result, 0, "tap={tap}: {}", a.issues());
        let runs = a.w.net.line_runs(l);
        assert_eq!((runs[0][1].node, runs[0][1].serves), (east_only, both));
        assert!(runs[0][1].is_pinned());
        assert_eq!(runs[1][1], before[1][1]);
        assert_eq!(a.w.net.line_stops(l), &stops);
        assert_eq!(a.line_stop_only(l), vec![both, k as u32]);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.w.net.line_runs(l), &before);
    }
    assert_eq!(a.set_line_exact(l, true), 0);
    assert_eq!(button(&mut a), 0, "{}", a.issues());
    let stops = a.w.net.line_stops(l);
    assert_eq!(stops.len(), 4);
    assert!(stops.contains(&both) && stops.contains(&east_only));
}
