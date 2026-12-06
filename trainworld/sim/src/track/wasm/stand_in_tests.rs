//! T-4909: a line over an old quad's inner two tracks, one stop each way at the station across the pairs, and the tap on its other node.

use super::*;
use super::draw::TEMPLATE_SIDE;
use crate::track::perdir::StandIn;

/// An old two-pair quad 4 km long along y = 0 whose pairs meet again past each end (a hub at x = -400 and 4400, a
/// double on to a terminal at x = -1200 and 5200): the api, the two pairs' pieces, the terminals' nodes and the plane scale.
fn quad() -> (TrackApi, [u32; 2], [u32; 2], f64) {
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
fn rig() -> (TrackApi, [u32; 2], u32, u32, [u32; 2]) {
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
fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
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

/// A line listed at the anchor whose platform its forward run does not pass stops there only on its way back (the forward
/// run passes), and a tap on the other pair's anchor moves the forward run to it: the line stops at the express pair's inner
/// track going out and the local pair's coming back, and a tap on the anchor the return uses takes the stop out.
#[test]
fn t4909_tap_on_the_other_nodes_moves_the_forward_run() {
    let (mut a, pieces, east, west, term) = rig();
    let l = line(&mut a, &[term[0], west, term[1]]);
    assert_eq!(a.line_stop_picks(l)[2], -1.0, "run 0 passes the station");
    assert!(!on(a.w.net.line_path(l)).contains(&pieces[1]));
    assert_eq!(a.add_stop(l, east), 0, "{}", a.issues());
    let n = &a.w.net;
    assert_eq!(n.line_stops(l), &[term[0], east, term[1]], "one stop, the node moved");
    assert_eq!(n.line_picks(l), &[(east, west)], "its pick follows the stop, run 1 at the other node");
    assert!(on(n.line_path(l)).contains(&pieces[1]) && !on(n.line_path(l)).contains(&pieces[0]), "{:?}", on(n.line_path(l)));
    assert!(a.line_fwd_stops(l).is_empty(), "run 0 stops at the stop's own node");
    assert_eq!(a.line_back_stops(l), vec![term[0], west, term[1]]);
    let chip = a.line_stop_picks(l);
    assert_eq!((chip[2], chip[3]), (east as f64, west as f64), "each run stops at its own node");
    let (_, back) = n.back_run(l).unwrap();
    assert!(on(&back).contains(&pieces[0]), "the return runs the local pair");
    // the stand-in the return uses is a stop of the line to the tap: it takes the stop out
    assert_eq!(a.stand_in_tier(l, west), Some(0.0));
    assert_eq!(a.add_stop(l, west), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(l), &[term[0], term[1]]);
    assert!(a.w.net.line_picks(l).is_empty());
    // one undo each
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.line_stops(l), &[term[0], east, term[1]]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.line_stops(l), &[term[0], west, term[1]]);
    // the same from the other side: the line at the east node, the tap on the west one is the return's in use
    assert_eq!(a.add_stop(l, east), 0);
    assert_eq!(a.w.net.line_stops(l), &[term[0], east, term[1]]);
}

/// A tap on the node serving the other way, where the stop's pick for it is not that node (or none), sets that run's pick
/// and leaves the stops and the forward path.
#[test]
fn t4909_tap_on_the_return_node_sets_its_pick() {
    let (mut a, _, east, west, term) = rig();
    let l = line(&mut a, &[term[0], east, term[1]]);
    assert_eq!(a.w.net.line_picks(l), &[(east, west)]);
    let mut d = a.w.net.line_data(l).unwrap();
    d.picks.clear();
    for r in &mut d.runs {
        for s in r {
            if s.serves != s.node {
                s.node = s.serves;
            }
        }
    }
    let mut back = a.w.net.line_back[l as usize].clone();
    if let Some(b) = &mut back {
        b.stops.retain(|&s| s != west);
    }
    assert_eq!(a.run(Op::Batch(vec![Op::Line { id: l, data: Some(d) }, Op::Back { id: l, back }])), 0);
    let path = a.w.net.line_path(l).to_vec();
    assert_eq!(a.w.net.stand_in(l, west), Some(StandIn::Pick { stop: east, heading: std::f64::consts::PI }));
    assert_eq!(a.stand_in_tier(l, west), Some(1.0));
    assert!(a.click_path(l, west).is_empty(), "no stroke changes");
    assert_eq!(a.add_stop(l, west), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(l), &[term[0], east, term[1]]);
    assert_eq!(a.w.net.line_picks(l), &[(east, west)]);
    assert_eq!(a.w.net.line_path(l), &path[..]);
}

/// What the line keeps for a stop follows the stop to its new node: boarding only, and the pick it names.
#[test]
fn t4909_what_a_stop_keeps_follows_it() {
    let (mut a, _, east, west, term) = rig();
    let l = line(&mut a, &[term[0], west, term[1]]);
    let k = crate::track::net::pack_only(crate::track::net::BOARD_ONLY, crate::track::net::ALIGHT_ONLY);
    assert_eq!(a.set_stop_only(l, west, k), 0, "{}", a.issues());
    assert_eq!(a.add_stop(l, east), 0, "{}", a.issues());
    assert_eq!(a.line_stop_only(l), vec![east, k as u32]);
}

/// A station that is no stand-in of the line's stops is added as a stop as ever, and the hover's path for the tap is the stops'.
#[test]
fn t4909_a_node_of_no_stop_s_station_is_added_as_before() {
    let (mut a, _, east, west, term) = rig();
    let l = line(&mut a, &[term[0], term[1]]);
    assert_eq!(a.w.net.stand_in(l, east), None);
    assert_eq!(a.stand_in_tier(l, east), None);
    assert!(!a.click_path(l, east).is_empty());
    assert_eq!(a.add_stop(l, east), 0, "{}", a.issues());
    // (one of the station's two nodes, as a one-way platform's tap always went: the one whose route is better)
    let stops = a.w.net.line_stops(l);
    assert!(stops.len() == 3 && [east, west].contains(&stops[1]), "{stops:?}");
}

/// T-4938: a multi-node station where one node (`both`) serves both ways and its sister node (`east_only`) serves
/// only run 1's way: tapping `east_only` picks it for run 1 even though `both` also serves that way, routes run 1
/// over `east_only`'s track, shows both in the track chip, and a second tap takes the stop out. A non-sister station's
/// ignored pick still does not override `both`.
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
    assert!(a.w.net.line_picks(l).is_empty());
    assert_eq!(a.w.net.stand_in(l, east_only), Some(StandIn::Pick { stop: both, heading: 2.0 * std::f64::consts::PI }));
    assert_eq!(a.stand_in_tier(l, east_only), Some(1.0));
    assert!(a.click_path(l, east_only).is_empty(), "no forward stroke change");
    // Tap on `east_only` picks it for run 1
    assert_eq!(a.add_stop(l, east_only), 0, "{}", a.issues());
    let n = &a.w.net;
    assert_eq!(n.line_stops(l), &[term[1], both, term[0]], "stops unchanged");
    assert_eq!(n.line_picks(l), &[(both, east_only)], "sister node picked for run 1");
    assert_eq!(n.line_path(l), &path[..], "forward path unchanged");
    assert!(a.line_fwd_stops(l).is_empty(), "run 0 stays at `both`");
    assert_eq!(a.line_back_stops(l), vec![term[1], east_only, term[0]], "run 1 stops at sister node");
    let (_, back) = n.back_run(l).unwrap();
    assert!(on(&back).contains(&pieces[1]), "return runs over express pair: {:?}", on(&back));
    let chip = a.line_stop_picks(l);
    assert_eq!((chip[2], chip[3]), (both as f64, east_only as f64), "track chip shows both nodes");
    // Second tap on `east_only` (now in use) takes the stop out; undos restore
    assert_eq!(a.w.net.stand_in(l, east_only), Some(StandIn::Out(both)));
    assert_eq!(a.stand_in_tier(l, east_only), Some(0.0));
    assert_eq!(a.add_stop(l, east_only), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(l), &[term[1], term[0]]);
    assert!(a.w.net.line_picks(l).is_empty());
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.line_stops(l), &[term[1], both, term[0]]);
    assert_eq!(a.w.net.line_picks(l), &[(both, east_only)]);
    assert_eq!(a.undo(), 0);
    assert!(a.w.net.line_picks(l).is_empty());
    // A non-sister station's stored pick still does not override `both` (old saves' ignored picks stay ignored)
    assert_eq!(a.add_station_as(3, pieces[1], 2500.0, 0.0, 200, "Other".into(), TEMPLATE_SIDE, 1, 2500.0, QUAD_SPACING * k - 2.0 * k), 0, "{}", a.issues());
    let other = (0..a.w.net.node_count() as u32).find(|&m| a.w.net.anchor_of(m).is_some() && a.w.net.station_name(m) == "Other").unwrap();
    assert_ne!(a.w.net.station_of(other), a.w.net.station_of(both));
    let mut d = a.w.net.line_data(l).unwrap();
    d.picks = vec![(both, other)];
    assert_eq!(a.run(Op::Line { id: l, data: Some(d) }), 0);
    assert!(a.line_back_stops(l).is_empty(), "non-sister pick ignored when own node serves that way");
}
