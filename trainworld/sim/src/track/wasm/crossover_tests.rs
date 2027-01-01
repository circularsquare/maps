use super::platpic::PICTURE_ROW;
use super::*;
use crate::track::runs::exact_closed;
use crate::track::wasm::test_util::{api_bare as api, free};

pub(super) fn on(e: u32, x: f64, y: f64) -> [f64; 5] {
    [2.0, e as f64, x, y, 0.0]
}

pub(super) fn node_near(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize]);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}

/// A straight double (0, 0) to (4000, 0), both tracks running both ways, and single track drawn on it from the track
/// under `from` to the track under `to` (slot 0 is the north one, at y 2), the pointer's join points there. Returns
/// the API and the single.
fn crossover(from: (f64, f64), to: (f64, f64)) -> (TrackApi, u32) {
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    a.set_route_join(&[from.0, from.1, to.0, to.1]);
    assert_eq!(a.add_route(&[on(e, from.0, from.1), on(e, to.0, to.1)].concat(), &[], 1, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let single = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).unwrap();
    (a, single)
}

/// Node `n`'s moves, each end as (piece, slot), sorted.
fn moves(a: &TrackApi, n: u32) -> Vec<((u32, usize), (u32, usize))> {
    let net = &a.w.net;
    let (nt, p) = (net.node_compiled(n), &net.node_ports[n as usize]);
    let at = |x: u16| {
        let y = &nt.ends[x as usize];
        let e = p.end[y.port.real(p).unwrap()] >> 1;
        let key = net.track(y.track).key;
        (e, net.edge_recs[e as usize].recs().iter().position(|r| r.key == key).unwrap())
    };
    let mut v: Vec<_> = nt.moves.iter().map(|&(x, y)| (at(x), at(y))).collect();
    v.sort();
    v
}

/// The single's two nodes, the west one first.
fn nodes_of(a: &TrackApi, single: u32) -> (u32, u32) {
    let net = &a.w.net;
    let (p, q) = (net.edge_a[single as usize], net.edge_b[single as usize]);
    if net.node_x[p as usize] < net.node_x[q as usize] { (p, q) } else { (q, p) }
}

/// Both ways between each pair, sorted.
fn both(pairs: &[((u32, usize), (u32, usize))]) -> Vec<((u32, usize), (u32, usize))> {
    let mut v: Vec<_> = pairs.iter().flat_map(|&(x, y)| [(x, y), (y, x)]).collect();
    v.sort();
    v
}

/// The two-track piece ending at node `n` on its west side (`west`) or east side.
fn half_at(a: &TrackApi, n: u32, west: bool) -> u32 {
    let net = &a.w.net;
    let x = net.node_x[n as usize];
    let mid = |e: u32| (net.node_x[net.edge_a[e as usize] as usize] + net.node_x[net.edge_b[e as usize] as usize]) / 2.0;
    net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).find(|&e| net.edge_tracks[e as usize] == 2 && (mid(e) < x) == west).unwrap()
}

/// T-3974: a crossover runs between its two clicks, each end where it was clicked, in either drawing direction. Its speed is
/// its S's, the track's own where the S allows it (200 m on 4 m across: 160 km/h), lower where it is shorter (60 m). A load times
/// it the same.
#[test]
fn drawn_crossover_runs_between_its_clicks() {
    for (from, to) in [((1500.0, 2.0), (1700.0, -2.0)), ((1700.0, -2.0), (1500.0, 2.0)), ((1500.0, 2.0), (1560.0, -2.0)), ((1560.0, -2.0), (1500.0, 2.0))] {
        let (a, single) = crossover(from, to);
        let net = &a.w.net;
        let (n1, n2) = nodes_of(&a, single);
        let (lo, hi) = (from.0.min(to.0), from.0.max(to.0));
        assert!((net.node_x[n1 as usize] - lo).abs() < 0.1 && (net.node_x[n2 as usize] - hi).abs() < 0.1, "{from:?} to {to:?}: nodes at {} and {}", net.node_x[n1 as usize], net.node_x[n2 as usize]);
        let want = geom::curve_speed(geom::s_radius(hi - lo, 4.0)).min(160.0 / 3.6) * 3.6;
        let kmh = net.v_cap(single) * 3.6;
        assert!((kmh - want).abs() < 0.5, "{from:?} to {to:?}: {kmh} km/h, wanted {want}");
        assert_eq!(hi - lo > 100.0, kmh > 159.0, "{kmh} km/h over {} m", hi - lo);
        let time = net.edge_time[single as usize];
        let mut b = api();
        assert!(b.load(&crate::track::save::encode(&a.w.net)));
        let net = &b.w.net;
        let s = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).unwrap();
        assert!((net.edge_time[s as usize] - time).abs() < 1e-9, "{} after a load, {time} drawn", net.edge_time[s as usize]);
    }
}

/// T-3974: removing the crossover leaves both nodes plain joints, the halves' links gone (each track carries on onto
/// its own there as before); undo brings them back.
#[test]
fn removing_a_drawn_crossover_clears_its_links() {
    let (mut a, single) = crossover((1500.0, 2.0), (1700.0, -2.0));
    let (n1, n2) = nodes_of(&a, single);
    let (w, mid, e) = (half_at(&a, n1, true), half_at(&a, n1, false), half_at(&a, n2, false));
    let links = |a: &TrackApi| [w, mid, e].iter().flat_map(|&q| a.w.net.edge_recs[q as usize].recs().to_vec()).filter(|r| r.join.iter().any(|j| j.is_link())).count();
    assert_eq!(links(&a), 6);
    assert_eq!(a.delete_edge(single), 0, "{}", a.issues());
    assert_eq!(links(&a), 0);
    assert_eq!(moves(&a, n1), both(&[((w, 0), (mid, 0)), ((w, 1), (mid, 1))]));
    assert_eq!(moves(&a, n2), both(&[((mid, 0), (e, 0)), ((mid, 1), (e, 1))]));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(links(&a), 6);
    assert_eq!(moves(&a, n1), both(&[((w, 0), (mid, 0)), ((w, 0), (single, 0)), ((w, 1), (mid, 1))]));
}

/// All live single-track pieces in `a`.
pub(super) fn singles(a: &TrackApi) -> Vec<u32> {
    let net = &a.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect()
}

/// A double (0, 0) to (4000, 0) (high-speed where `hsr`), stations W at 800 and E at 3200 and line W-E on it, auto
/// crossovers on. Returns the API, W, E and the line.
fn w_e_line(hsr: bool) -> (TrackApi, u32, u32, u32) {
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    a.set_route_hsr(hsr);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    (a, w, es, l)
}

/// Single `s`'s two nodes, sorted.
fn ends_of(a: &TrackApi, s: u32) -> (u32, u32) {
    let (p, q) = (a.w.net.edge_a[s as usize], a.w.net.edge_b[s as usize]);
    (p.min(q), p.max(q))
}

/// Single `s`'s length between its nodes, m.
fn span_of(a: &TrackApi, s: u32) -> f64 {
    let (p, q) = ends_of(a, s);
    let n = &a.w.net;
    (n.node_x[p as usize] - n.node_x[q as usize]).hypot(n.node_y[p as usize] - n.node_y[q as usize])
}

/// T-5462: Terminal at a double-track terminus lays the arrival-side scissors as an overlapping X: both legs on the
/// same two nodes of one host span. The line stops at both platforms there (`terminal_alt_ends`), the terminus turns
/// over two places (not single track), turning Terminal off removes the unused blueprint leg, removing the line removes
/// both and rejoins the host, and undo restores each.
#[test]
fn t5462_terminal_overlapping_x_scissors() {
    use crate::track::capacity::{turn_places, ResKind};
    let x_at = |a: &TrackApi, es: u32| -> Option<(u32, u32)> {
        let xs: Vec<u32> = singles(a).into_iter().filter(|&s| (a.w.net.node_x[ends_of(a, s).0 as usize] - a.w.net.node_x[es as usize]).abs() < 400.0).collect();
        (xs.len() == 2 && ends_of(a, xs[0]) == ends_of(a, xs[1])).then(|| ends_of(a, xs[0]))
    };
    let doubles = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).count();
    let (mut a, _, es, l) = w_e_line(false);
    // each crossover splits its host in three
    let plain = doubles(&a) - 2 * singles(&a).len();
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(singles(&a).len(), 3, "1 at W + both scissors legs at E");
    let (n1, n2) = x_at(&a, es).expect("both legs at E share their two nodes");
    let host = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
        .find(|&e| ends_of(&a, e) == (n1, n2));
    assert!(host.is_some(), "one host span between the X's nodes");
    assert!(singles(&a).iter().all(|&s| span_of(&a, s) < 70.0));
    let alts = a.terminal_alt_ends(l);
    assert!(alts.iter().any(|x| x.station == es), "the line stops at both platforms of E");
    assert_eq!(picture_line_platforms(&a, es, l), 2);
    for (x, xs) in [(n1, a.w.net.node_ports[n1 as usize].n), (n2, a.w.net.node_ports[n2 as usize].n)] {
        assert_eq!(xs, 4, "X node {x}: the host's two halves and both legs");
    }

    // Terminal off: the leg the line does not run over is removed, the other stays; undo lays the X again
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, false), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "unused blueprint leg removed");
    assert!(a.terminal_alt_ends(l).is_empty());
    assert!(!a.line_broken(l));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(x_at(&a, es), Some((n1, n2)), "undo restores the X");
    assert_eq!(picture_line_platforms(&a, es, l), 2);

    // Removing the line removes both legs (and W's) and rejoins the host; undo restores them
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    assert!(singles(&a).is_empty(), "{:?}", singles(&a));
    assert_eq!(doubles(&a), plain, "host pieces rejoined");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 3);
    assert_eq!(x_at(&a, es), Some((n1, n2)), "undo restores the X");
    assert!(!a.line_broken(l));
    assert_eq!(picture_line_platforms(&a, es, l), 2);

    // built (a blueprint station's platforms are not yet track), E turns over both platforms through the X
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(x_at(&a, es), Some((n1, n2)));
    assert_eq!(turn_places(&a.w.net, es), 2);
    let cap = &a.w.svc.cap;
    assert!(cap.res.iter().any(|r| r.node == es && r.kind == ResKind::Terminus), "E turns as a terminus");
    assert!(cap.res.iter().all(|r| r.kind != ResKind::SingleTrack), "the X is terminal throat, not single track");

    // T-7082: E's partner ways follow the real track (way_out straight on alt track over host, way_in over the
    // unused leg), and both sampled ways join their run's point within 0.5 m.
    let end_alt = &a.w.svc.lines[l as usize].ends[0].alts[0];
    let stub = a.w.net.track(end_alt.track).piece;
    let host_e = host.unwrap();
    let used_edges: Vec<u32> = a.w.net.line_path(l).iter().chain(a.w.net.back_path(l).iter().flatten()).map(|&p| path_edge(p)).collect();
    let x_legs: Vec<u32> = singles(&a).into_iter().filter(|&s| ends_of(&a, s) == (n1, n2)).collect();
    let unused_leg = x_legs.into_iter().find(|e| !used_edges.contains(e)).expect("one scissors leg unused");
    let way_out_edges: Vec<u32> = end_alt.way_out.entries.iter().map(|&p| path_edge(p)).collect();
    let way_in_edges: Vec<u32> = end_alt.way_in.entries.iter().map(|&p| path_edge(p)).collect();
    assert_eq!(way_out_edges, vec![stub, host_e], "way_out must go straight on alt track over host");
    assert_eq!(way_in_edges, vec![unused_leg, stub], "way_in must take the unused scissors leg");
    let s = super::runrows_tests::sent(&a, l);
    assert!(s.throat[0] > 50.0, "throat[0] must cover platform + X: {}", s.throat[0]);
    let w_in = s.ways.iter().find(|w| w.run == 0 && w.end == 1).expect("way_in in line_run_rows");
    let w_out = s.ways.iter().find(|w| w.run == 1 && w.end == 0).expect("way_out in line_run_rows");
    let r0_pt = a.run_sampler(l, 0, w_in.s0, w_in.s0).sample(w_in.s0).own;
    let r1_pt = a.run_sampler(l, 1, w_out.s1, w_out.s1).sample(w_out.s1).own;
    let gap_in = (w_in.pts[0][0] - r0_pt.0).hypot(w_in.pts[0][1] - r0_pt.1);
    let gap_out = (w_out.pts.last().unwrap()[0] - r1_pt.0).hypot(w_out.pts.last().unwrap()[1] - r1_pt.1);
    assert!(gap_in < 0.5, "way_in join gap {gap_in:.3} m >= 0.5 m");
    assert!(gap_out < 0.5, "way_out join gap {gap_out:.3} m >= 0.5 m");
}

/// T-7089: a running line at a Terminal whose opposing scissors leg is still a blueprint turns on one platform
/// (no spreading, no alt ways) until the blueprint leg is constructed.
#[test]
fn t7089_blueprint_scissors_keeps_running_line_on_one_platform() {
    use super::runrows_tests::sent;
    use crate::track::wasm::test_util::at_node;
    let (mut a, _, es, l) = w_e_line(false);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running, "line must be running before Terminal upgrade");

    // Lay the opposing scissors leg as a blueprint on the built host and enable Terminal without constructing it.
    let built_leg = singles(&a)
        .into_iter()
        .find(|&s| (a.w.net.node_x[ends_of(&a, s).0 as usize] - a.w.net.node_x[es as usize]).abs() < 400.0)
        .expect("built crossover leg near E");
    let (n1, n2) = ends_of(&a, built_leg);
    let slot_at = |node: u32, leg: u32| -> usize {
        let w = u32::from(a.w.net.edge_b[leg as usize] == node);
        a.w.net
            .linked_ends(leg << 1 | w, 0)
            .into_iter()
            .find(|&(c, _)| a.w.net.edge_tracks[(c >> 1) as usize] == 2)
            .expect("leg linked to 2-track")
            .1
    };
    let host = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2 && ends_of(&a, e) == (n1, n2))
        .expect("host piece");
    let (s1, s2) = (1 - slot_at(n1, built_leg), 1 - slot_at(n2, built_leg));
    let pos_at_node = |node: u32, slot: usize| {
        let key = a.w.net.edge_recs[host as usize].recs()[slot].key;
        let t = a.w.net.piece_tracks(host).find(|&t| a.w.net.track(t).key == key).unwrap();
        let rail = a.w.net.track_rail(t);
        let s = if a.w.net.edge_a[host as usize] == node { 0.0 } else { rail.len() };
        let (x, y, _) = rail.pos_at(s);
        (x, y)
    };
    let ((x1, y1), (x2, y2)) = (pos_at_node(n1, s1), pos_at_node(n2, s2));
    a.set_route_join(&[x1, y1, x2, y2]);
    assert_eq!(a.add_route(&[at_node(&a, n1), at_node(&a, n2)].concat(), &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
    let mut d = a.w.net.station_data(es).unwrap();
    d.upgrades |= crate::track::upgrades::TERMINAL;
    assert_eq!(a.run(Op::Station { node: es, data: Some(d) }), 0, "{}", a.issues());
    a.w.settle_owed();
    crate::track::wasm::test_util::light_all_ends(&mut a);

    // Running line must stay on 1 platform while the opposing leg is blueprint.
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 1);
    assert_eq!(sent(&a, l).places[0].len(), 1);
    assert!(!a.terminal_alt_ends(l).iter().any(|x| x.station == es));

    // Constructing the blueprint leg unlocks 2-platform turning and spreading.
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 2);
    assert_eq!(sent(&a, l).places[0].len(), 2);
    assert!(a.terminal_alt_ends(l).iter().any(|x| x.station == es));
}

/// T-6200 (E30): a line ending at a Terminal on a picked platform runs, draws, shows badges and counts turning
/// capacity on that platform alone; the Terminal still lays its X scissors.
#[test]
fn t6200_a_set_end_keeps_its_platform_at_a_terminal() {
    use crate::track::capacity::ResKind;
    use super::runrows_tests::sent;
    let x_at = |a: &TrackApi, es: u32| -> Option<(u32, u32)> {
        let xs: Vec<u32> = singles(a).into_iter().filter(|&s| (a.w.net.node_x[ends_of(a, s).0 as usize] - a.w.net.node_x[es as usize]).abs() < 400.0).collect();
        (xs.len() == 2 && ends_of(a, xs[0]) == ends_of(a, xs[1])).then(|| ends_of(a, xs[0]))
    };
    let term_occ = |a: &TrackApi, es: u32| {
        let cap = &a.w.svc.cap;
        cap.res.iter().enumerate().filter(|(_, r)| r.node == es && r.kind == ResKind::Terminus)
            .map(|(r, _)| cap.users_of(r)[0].occ).reduce(f64::max).expect("E Terminus")
    };
    let (mut a, _, es, l) = w_e_line(false);
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.w.settle_owed();
    let x_nodes = x_at(&a, es).expect("X scissors laid at E");
    let turn_s = a.w.net.line_stand_s(l).1 as f64;
    let occ_2 = crate::track::upgrades::pooled_turn_s(turn_s, crate::track::params::TERMINUS_MARGIN_S, 2.0);
    let occ_1 = crate::track::upgrades::pooled_turn_s(turn_s, crate::track::params::TERMINUS_MARGIN_S, 1.0);

    // Unset: spreads across both platforms of E
    assert!(a.terminal_alt_ends(l).iter().any(|x| x.station == es));
    assert_eq!(picture_line_platforms(&a, es, l), 2);
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 2);
    assert_eq!(sent(&a, l).places[0].len(), 2);
    assert!((term_occ(&a, es) - occ_2).abs() < 1e-9);

    // Exact (picked platform): keeps to its own platform, X still laid
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    crate::track::wasm::test_util::set_end(&mut a, l);
    a.w.settle_owed();
    assert!(!a.terminal_alt_ends(l).iter().any(|x| x.station == es));
    assert_eq!(picture_line_platforms(&a, es, l), 1);
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 1);
    assert_eq!(sent(&a, l).places[0].len(), 1);
    assert!((term_occ(&a, es) - occ_1).abs() < 1e-9);
    assert_eq!(x_at(&a, es), Some(x_nodes), "X scissors stay laid");

    // Back to auto and A clicked: restores spreading across both platforms
    assert_eq!(a.set_line_exact(l, false), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    a.w.settle_owed();
    assert!(a.terminal_alt_ends(l).iter().any(|x| x.station == es));
    assert_eq!(picture_line_platforms(&a, es, l), 2);
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 2);
    assert_eq!(sent(&a, l).places[0].len(), 2);
    assert!((term_occ(&a, es) - occ_2).abs() < 1e-9);
}

fn node_end(n: u32, x: f64, y: f64) -> [f64; 5] {
    [1.0, n as f64, x, y, 0.0]
}

/// T-5208: a mid-corridor terminus sandwiched with zero room for a crossover never refuses with `NoRoomForCrossovers`
/// when the line can already turn around farther down the track past intermediate stations; and when tight room DOES
/// exist at the mid-corridor terminus, it still builds a short-turn crossover aggressively.
#[test]
fn t5208_mid_corridor_terminus_distant_turnback_and_aggressive_short_turn() {
    use crate::track::net::EndWhy;
    // 1. Zero room around C (B at 1000, C at 1130, D at 1260 -> 10 m between platforms, < 19.6 m),
    // while Line 1 already turns around at E (2500) past intermediate station D.
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 400.0, 0.0, 120, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 1000.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 1130.0, 0.0, 120, "C".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 1260.0, 0.0, 120, "D".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 2500.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (na, nc, ne) = (node_near(&a, 400.0), node_near(&a, 1130.0), node_near(&a, 2500.0));
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[na, ne], 4, 2, 0, 0, 0, "L1".into()), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), 2, "L1 lays crossovers at A and E");

    // Line 2 terminates at C (sandwiched tightly between B and D): must succeed without cramming a crossover into the
    // 10 m gap at C. Under R27 (T-5348), L2 no longer turns at non-stop station E, and L1's arrival crossover at E is
    // < shunt_m from E, so L2 lays a crossover in the open stretch past D (never in 1000..1260).
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[na, nc], 4, 2, 0, 0, 0, "L2".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l2));
    assert_eq!(singles(&a).len(), 3, "A reuses its crossover; C lays one in open room past D");
    assert!(
        singles(&a).iter().all(|&s| {
            let x = 0.5 * (a.w.net.node_x[a.w.net.edge_a[s as usize] as usize] + a.w.net.node_x[a.w.net.edge_b[s as usize] as usize]);
            !(1000.0..=1260.0).contains(&x)
        }),
        "no crossover crammed into 10 m gap at C"
    );
    a.take_changed_lines();
    let before = a.save();
    let preview = a.terminal_whys(&[nc], &[l2]);
    assert_eq!(a.save(), before);
    assert_eq!(preview[1], EndWhy::code(Some(EndWhy::NoRoom)));
    assert_eq!(a.set_station_upgrade(&[nc], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    a.w.settle_owed();
    let ends = &a.w.svc.lines[l2 as usize].ends;
    assert_eq!(preview, [l2 as f64, EndWhy::code(ends[0].why), EndWhy::code(ends[1].why)]);
    assert!(a.w.svc.lines[l2 as usize].ends.iter().any(|x| x.station == Some(nc) && x.why == Some(crate::track::net::EndWhy::NoRoom)));
    // only the reason moved: the line is still handed to the app
    assert!(a.take_changed_lines().contains(&l2));

    let before = a.save();
    let preview = a.terminal_whys(&[na], &[l1, l2]);
    assert_eq!(a.save(), before);
    assert_eq!(a.set_station_upgrade(&[na], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    a.w.settle_owed();
    assert_eq!(preview.len(), 6);
    for (row, line) in preview.chunks_exact(3).zip([l1, l2]) {
        let ends = &a.w.svc.lines[line as usize].ends;
        assert_eq!(ends[1].why, None);
        assert_eq!(row, [line as f64, EndWhy::code(ends[0].why), EndWhy::code(ends[1].why)]);
    }

    // 2. When C DOES have tight room (30 m between B and C: B at 1000, C at 1150, D at 1280) AND E has a distant
    // turnback, Line 2 still aggressively builds a short-turn crossover on C's arrival side!
    let mut b = api();
    b.set_cash(1e9);
    assert_eq!(b.add_route(&[free(0.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(b.add_station(3, eb, 400.0, 0.0, 120, "A".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, eb, 1000.0, 0.0, 120, "B".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, eb, 1150.0, 0.0, 120, "C".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, eb, 1280.0, 0.0, 120, "D".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, eb, 2500.0, 0.0, 120, "E".into()), 0, "{}", b.issues());
    let (na, nc, ne) = (node_near(&b, 400.0), node_near(&b, 1150.0), node_near(&b, 2500.0));
    let l1 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l1, &[na, ne], 4, 2, 0, 0, 0, "L1".into()), 0, "{}", b.issues());
    assert_eq!(singles(&b).len(), 2);
    let l2 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l2, &[na, nc], 4, 2, 0, 0, 0, "L2".into()), 0, "{}", b.issues());
    assert!(!b.line_broken(l2));
    assert_eq!(singles(&b).len(), 3, "aggressive short-turn crossover built in 30 m gap before C (T-5294 dropped)");
}

/// T-5233: a 2-stop line whose termini get auto-built crossovers must reverse over those crossovers rather than
/// detouring around a faster-than-600s far end loop (both with and without an intermediate station before the loop).
#[test]
fn t5233_terminus_crossover_beats_far_end_loop() {
    for with_mid_station in [true, false] {
        let mut a = api();
        a.set_cash(1e9);
        // Double-track stem from 0 to 3000, with a ~2 km loop off the east end (node at 3000)
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(3000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        let j = a.w.net.edge_b[e as usize];
        // Attach a 2-track loop off J: J -> (3600, 500) -> (4200, 0) -> (3600, -500) -> J
        let loop_pts = [
            node_end(j, 3000.0, 0.0),
            free(3600.0, 500.0),
            free(4200.0, 0.0),
            free(3600.0, -500.0),
            node_end(j, 3000.0, 0.0),
        ]
        .concat();
        assert_eq!(a.add_route(&loop_pts, &[], 2, false), 0, "loop: {}", a.issues());
        assert_eq!(a.add_station(3, e, 400.0, 0.0, 120, "A".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(3, e, 1400.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
        if with_mid_station {
            assert_eq!(a.add_station(3, e, 2400.0, 0.0, 120, "Madara".into()), 0, "{}", a.issues());
        }
        let (na, nb) = (node_near(&a, 400.0), node_near(&a, 1400.0));
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[na, nb], 4, 2, 0, 0, 0, "L4".into()), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "with_mid={with_mid_station}: line must not be broken");
        assert_eq!(singles(&a).len(), 2, "with_mid={with_mid_station}: crossovers built at both termini");
        let fwd = a.w.net.line_path(l).to_vec();
        let back = a.w.net.back_path(l).expect("return run");
        assert!(
            a.w.net.steps_on(*fwd.last().unwrap(), back[0]),
            "with_mid={with_mid_station}: return must reverse at B over crossover, not continue around far end loop"
        );
        assert!(
            a.w.net.steps_on(*back.last().unwrap(), fwd[0]),
            "with_mid={with_mid_station}: forward must reverse at A over crossover"
        );
        let back_len: f64 = back.iter().map(|&p| a.w.net.entry_len(p)).sum();
        assert!(
            back_len < 1500.0,
            "with_mid={with_mid_station}: return path should be ~1 km via crossover, not around far loop (got {back_len:.0} m)"
        );
    }
}

/// Count how many platform rows in `station_picture(station)` list `line`.
fn picture_line_platforms(a: &TrackApi, station: u32, line: u32) -> usize {
    let pic = a.station_picture(station);
    if pic.len() < 2 {
        return 0;
    }
    let groups = pic[1] as usize;
    let mut k = 2usize;
    let mut hits = 0usize;
    for _ in 0..groups {
        let rows = pic[k + 4] as usize;
        k += 5;
        for _ in 0..rows {
            let nl = pic[k + 7] as usize;
            let lines = &pic[k + PICTURE_ROW..k + PICTURE_ROW + nl];
            if lines.iter().any(|&v| v as u32 == line) {
                hits += 1;
            }
            k += PICTURE_ROW + nl;
        }
    }
    hits
}

/// T-5348: unified turnback invariant across existing-crossover shapes:
/// (1) an existing arrival-side trailing or facing crossover whose stub is still one-way is reused (stub upgraded to
///     `way = 3`) so the line turns back there instead of running past an intermediate station to a distant turnback;
/// (2) when no crossover fits within `TURNBACK_REACH_M` on the arrival side, an existing crossover slightly farther
///     along the same stretch (with no intermediate station between) is reused rather than falling back to a distant
///     turnback past intermediate stations.
#[test]
fn t5348_nearby_crossover_turnback_invariant() {
    use crate::track::net::path_edge;

    // 1. Existing arrival-side crossover (both trailing and facing) with one-way stub + intermediate station beyond.
    for (label, y0, y1) in [("trailing", -2.0, 2.0), ("facing", 2.0, -2.0)] {
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{label}: {}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.add_station(3, e, 500.0, 0.0, 120, "A".into()), 0, "{label}: {}", a.issues());
        assert_eq!(a.add_station(3, e, 2000.0, 0.0, 120, "B".into()), 0, "{label}: {}", a.issues());
        assert_eq!(a.add_station(3, e, 2600.0, 0.0, 120, "C".into()), 0, "{label}: {}", a.issues());
        let (na, nb, nc) = (node_near(&a, 500.0), node_near(&a, 2000.0), node_near(&a, 2600.0));
        // Manually draw a crossover on B's arrival side (1750..1860); its stub to B remains one-way.
        a.set_route_join(&[1750.0, y0, 1860.0, y1]);
        assert_eq!(a.add_route(&[on(e, 1750.0, y0), on(e, 1860.0, y1)].concat(), &[], 1, false), 0, "{label}: {}", a.issues());
        let existing_xo = singles(&a)[0];

        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[na, nb], 4, 2, 0, 0, 0, "L".into()), 0, "{label}: {}", a.issues());
        assert!(!a.line_broken(l), "{label}");
        let xos = singles(&a);
        assert_eq!(xos.len(), 2, "{label}: should reuse existing crossover at B (+ 1 at A), got {xos:?}");
        assert!(xos.contains(&existing_xo), "{label}: existing crossover kept");
        let fwd = a.w.net.line_path(l).to_vec();
        let back = a.w.net.back_path(l).expect("return path");
        let uses_xo = fwd.iter().chain(&back).any(|&p| path_edge(p) == existing_xo);
        assert!(uses_xo, "{label}: line must traverse the existing nearby crossover");
        let passes_c = fwd.iter().chain(&back).any(|&p| {
            let (u, v) = a.w.net.path_nodes(p);
            u == nc || v == nc
        });
        assert!(!passes_c, "{label}: line must not run past intermediate station C when nearby crossover works");
        let (p0, plast) = (*fwd.first().unwrap(), *fwd.last().unwrap());
        let (b0, blast) = (*back.first().unwrap(), *back.last().unwrap());
        assert!(a.w.net.steps_on(plast, b0), "{label}: continuous B turnback");
        assert!(a.w.net.steps_on(blast, p0), "{label}: continuous A turnback");
    }

    // 2. Arrival side blocked within TURNBACK_REACH_M (tight branch turnout near B), while an existing crossover sits
    //    just beyond 200 m (before any station) on B's arrival side: reuse it instead of running past C to bare end.
    let mut b = api();
    b.set_auto_crossovers(true);
    b.set_cash(1e9);
    assert_eq!(b.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", b.issues());
    let e = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(b.add_station(3, e, 400.0, 0.0, 120, "A".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, e, 2000.0, 0.0, 120, "B".into()), 0, "{}", b.issues());
    assert_eq!(b.add_station(3, e, 2130.0, 0.0, 120, "C".into()), 0, "{}", b.issues());
    let (na, nb, nc) = (node_near(&b, 400.0), node_near(&b, 2000.0), node_near(&b, 2130.0));
    // Existing crossover 320 m before B (1520..1620), plus a branch turnout at x=1920 blocking the 200 m window.
    b.set_route_join(&[1520.0, -2.0, 1620.0, 2.0]);
    assert_eq!(b.add_route(&[on(e, 1520.0, -2.0), on(e, 1620.0, 2.0)].concat(), &[], 1, false), 0, "{}", b.issues());
    let far_arr_xo = singles(&b)[0];
    let e_b = b.w.net.anchor_of(nb).unwrap().0;
    assert_eq!(b.add_route(&[on(e_b, 1930.0, 0.0), free(1930.0, -400.0)].concat(), &[], 2, false), 0, "{}", b.issues());

    let l = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l, &[na, nb], 4, 2, 0, 0, 0, "L".into()), 0, "{}", b.issues());
    assert!(!b.line_broken(l));
    let fwd = b.w.net.line_path(l).to_vec();
    let back = b.w.net.back_path(l).expect("return path");
    assert!(
        fwd.iter().chain(&back).any(|&p| path_edge(p) == far_arr_xo),
        "line should reuse the existing crossover {far_arr_xo} at 320 m across the branch (singles={:?}, fwd_edges={:?}, back_edges={:?})",
        singles(&b),
        fwd.iter().map(|&p| path_edge(p)).collect::<Vec<_>>(),
        back.iter().map(|&p| path_edge(p)).collect::<Vec<_>>(),
    );
    let passes_c = fwd.iter().chain(&back).any(|&p| {
        let (u, v) = b.w.net.path_nodes(p);
        u == nc || v == nc
    });
    assert!(!passes_c, "line must not run past intermediate station C");
}

/// T-5830 (R13, E3, R32, R33, R36): deleting a turnback crossover succeeds like any other track, breaking lines
/// left with no cycle (or rerouting onto another crossover when one remains), and removal previews agree with the edit.
#[test]
fn t5830_deleting_turnback_crossover_breaks_or_reroutes_instead_of_refusing() {
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 2000.0, 0.0, 120, "M".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    let (w, m, es) = (node_near(&a, 800.0), node_near(&a, 2000.0), node_near(&a, 3200.0));

    // Line 1 creates auto turnback crossovers at W and E.
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[w, m, es], 4, 2, 0, 0, 0, "A".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l1));
    let xs = singles(&a);
    assert_eq!(xs.len(), 2, "two turnback crossovers: {xs:?}");

    // Each sole turnback crossover previews as removable and broken (`eff == 1`), deletes cleanly breaking l1, and undoes.
    for &xo in &xs {
        let sp = a.removal_spans(&[xo], &[], &[], true);
        assert!(!sp.is_empty(), "turnback crossover {xo} must allow removal_spans: {}", a.issues());
        assert_eq!(a.issue_kinds(), "");
        assert_eq!(a.removal_lines(&[xo], &[]), vec![l1 as f64, 0.0, 1.0, 0.0], "preview must report l1 broken");
        assert_eq!(a.removal_parts_lines(&[xo], &[], &[]), vec![l1 as f64, 0.0, 1.0, 0.0]);
        assert_eq!(a.removal_report(&[xo], &[], &[], &[], u32::MAX), vec![0.0, l1 as f64, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(a.delete_edge(xo), 0, "deleting turnback crossover {xo} must succeed: {}", a.issues());
        assert!(!a.w.net.edge_ok(xo));
        assert!(a.line_broken(l1), "l1 must break when its sole turnback crossover {xo} is deleted");
        assert_eq!(a.undo(), 0);
        assert!(a.w.net.edge_ok(xo) && !a.line_broken(l1), "undo must restore {xo} and l1");
    }

    // Second line sharing a Terminal's X-scissors: deleting one leg of a pair lets lines using it reroute onto the
    // other leg (`eff == 2`), while deleting both legs breaks both lines (`eff == 1`).
    assert_eq!(a.set_station_upgrade(&[w, es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[w, m, es], 4, 2, 0, 0, 0, "B".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l2));
    let shared_xos = singles(&a);
    assert_eq!(shared_xos.len(), 4, "two X-scissors pairs (4 crossovers): {shared_xos:?}");
    let w_xos: Vec<u32> = shared_xos
        .iter()
        .copied()
        .filter(|&xo| a.w.net.node_x[a.w.net.edge_a[xo as usize] as usize] < 2000.0)
        .collect();
    assert_eq!(w_xos.len(), 2, "two scissors legs at W: {w_xos:?}");

    // Removing one scissors leg at W never breaks either line, and at least one leg is in use and reroutes onto the
    // other leg (`eff == 2`); removing both legs breaks both lines (`eff == 1`).
    let mut rerouted_leg = None;
    for &xo in &w_xos {
        let sp = a.removal_spans(&[xo], &[], &[], true);
        assert!(!sp.is_empty(), "scissors leg {xo} must allow removal_spans: {}", a.issues());
        let got = a.removal_lines(&[xo], &[]);
        assert!(!got.chunks_exact(4).any(|c| c[2] == 1.0), "single scissors leg must not break any line: {got:?}");
        if got.chunks_exact(4).any(|c| c[2] == 2.0) {
            rerouted_leg = Some(xo);
        }
    }
    let used_leg = rerouted_leg.expect("at least one W scissors leg must be in use and report reroute (eff == 2)");
    assert_eq!(a.delete_edge(used_leg), 0, "deleting one used scissors leg must succeed: {}", a.issues());
    assert!(!a.line_broken(l1) && !a.line_broken(l2), "both lines stay running via the remaining W scissors leg");
    assert_eq!(a.undo(), 0);
    assert!(a.w.net.edge_ok(used_leg));
    let got_pair = a.removal_lines(&w_xos, &[]);
    assert_eq!(got_pair, vec![l1 as f64, 0.0, 1.0, 0.0, l2 as f64, 0.0, 1.0, 0.0], "removing both W legs breaks both lines: {got_pair:?}");
    assert_eq!(a.delete_pieces(&w_xos, &[]), 0, "{}", a.issues());
    assert!(a.line_broken(l1) && a.line_broken(l2), "both lines break with both W legs deleted");
    assert_eq!(a.undo(), 0);
    assert!(!a.line_broken(l1) && !a.line_broken(l2));

    // An unused mid-line crossover between M and E removes with no affected lines.
    let mid = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
        .max_by(|&p, &q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize]))
        .expect("mid 2-track piece");
    a.set_route_join(&[2500.0, -2.0, 2600.0, 2.0]);
    assert_eq!(a.add_route(&[on(mid, 2500.0, -2.0), on(mid, 2600.0, 2.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let unused_xo = singles(&a).into_iter().find(|x| !shared_xos.contains(x)).expect("unused mid crossover");
    let sp_unused = a.removal_spans(&[unused_xo], &[], &[], true);
    assert!(!sp_unused.is_empty(), "unused crossover must allow removal_spans: {}", a.issues());
    assert!(a.removal_lines(&[unused_xo], &[]).is_empty(), "unused crossover must affect no lines");
}

/// T-6973: arrival-side scissors past a 2-to-4 widening fan are found by the shared scissors finder, so a Terminal
/// turns on both platforms (`terminal_alt_ends`, `line_crossovers`, station picture) and toggling Terminal lays no
/// duplicate crossover.
fn t6973_scissors_past_a_fan_turn_on_both_platforms() {
    use crate::track::net::path_edge;
    use crate::track::wasm::test_util::at_node;

    let mut a = api();
    a.set_cash(1e9);
    // 2-track stub (0..250), then 4-track trunk (250..1250) drawn onto it so each stub track splits into two.
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(250.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let joint = node_near(&a, 250.0);
    assert_eq!(a.add_route(&[at_node(&a, joint), free(1250.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());

    let stub = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
        .expect("2-track stub");
    let trunk = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4)
        .expect("4-track trunk");
    let stub_w = usize::from(a.w.net.edge_b[stub as usize] == joint);
    for slot in [0usize, 1] {
        let targets = a.w.net.tracks_into(stub, stub_w, slot);
        assert_eq!(targets.len(), 2, "stub slot {slot} must fan into 2 targets at joint {joint}: {targets:?}");
    }

    // Terminal station on the 2-track stub (~30 m west of the fan) and a far station on the 4-track trunk (island
    // template so the inner tracks 1 & 2 have platforms at W).
    assert_eq!(a.add_station(3, stub, 140.0, 0.0, 160, "E".into()), 0, "{}", a.issues());
    let es = node_near(&a, 140.0);
    assert_eq!(
        a.add_station_as(3, trunk, 1100.0, 0.0, 160, "W".into(), crate::track::wasm::stations::TEMPLATE_ISLAND, 4, 1100.0, 0.0),
        0,
        "{}",
        a.issues()
    );
    let w = node_near(&a, 1100.0);

    // Scissors joining slots 1 and 2 of the 4-track trunk, 50-110 m east of E's platform (platform ends at x=220).
    let before_xo1 = a.w.net.edge_count() as u32;
    a.set_route_join(&[270.0, 2.0, 330.0, -2.0]);
    assert_eq!(a.add_route(&[on(trunk, 270.0, 0.0), on(trunk, 330.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let xo1 = (before_xo1..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
        .expect("first scissors leg");
    let (n1, n2) = (a.w.net.edge_a[xo1 as usize], a.w.net.edge_b[xo1 as usize]);
    let before_xo2 = a.w.net.edge_count() as u32;
    a.set_route_join(&[270.0, -2.0, 330.0, 2.0]);
    assert_eq!(a.add_route(&[at_node(&a, n1), at_node(&a, n2)].concat(), &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
    let xo2 = (before_xo2..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
        .expect("second scissors leg");
    // Lay a turnback crossover near W on the same inner pair (slots 1, 2) and make the mid trunk directional
    // so both runs use the inner scissors pair (1, 2) rather than an uncrossed outer track.
    let trunk_w = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4)
        .max_by(|&p, &q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize]))
        .expect("4-track piece to W");
    let before_wx = a.w.net.edge_count() as u32;
    a.set_route_join(&[920.0, 2.0, 980.0, -2.0]);
    assert_eq!(a.add_route(&[on(trunk_w, 920.0, 0.0), on(trunk_w, 980.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let wx1 = (before_wx..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
        .expect("W crossover leg 1");
    let (wn1, wn2) = (a.w.net.edge_a[wx1 as usize], a.w.net.edge_b[wx1 as usize]);
    a.set_route_join(&[920.0, -2.0, 980.0, 2.0]);
    assert_eq!(a.add_route(&[at_node(&a, wn1), at_node(&a, wn2)].concat(), &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
    let mid_trunk = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4 && a.w.net.edge_len[e as usize] > 400.0)
        .expect("mid 4-track trunk");
    assert_eq!(a.set_tracks_way(&[mid_trunk, mid_trunk, mid_trunk, mid_trunk], &[0, 1, 2, 3], &[2, 2, 1, 1]), 0, "{}", a.issues());

    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    let (w_piece, _) = a.w.net.anchor_of(w).unwrap();
    let inner_w = a.w.net.edge_recs[w_piece as usize].recs()[1].key;
    let last_back = *a.w.net.back_path(l).unwrap().last().unwrap();
    if crate::track::net::path_key(last_back) != inner_w {
        let side_w = a.w.net.arrive_side(last_back).unwrap() as u32;
        assert_eq!(a.platform_stop(l, w, side_w, inner_w as u32), 0, "{}", a.issues());
        a.w.settle_owed();
    }
    assert!(!a.line_broken(l));

    let alts = a.terminal_alt_ends(l);
    let alt = alts.iter().find(|x| x.station == es).expect("E must be in terminal_alt_ends");
    let used_edges: Vec<u32> = a.w.net.line_path(l).iter().chain(a.w.net.back_path(l).iter().flatten())
        .map(|&p| path_edge(p))
        .collect();
    let unused_leg = [xo1, xo2].into_iter().find(|e| !used_edges.contains(e)).expect("one scissors leg not traversed by route");
    assert!(alt.rows.iter().any(|row| row[0] as u32 == unused_leg), "alt rows must include unused leg {unused_leg}: {:?}", alt.rows);
    let alt_stub_slot = a.w.net.edge_recs[stub as usize]
        .slot_of(a.w.net.track(alt.alt_track).key)
        .expect("alt_track slot on stub") as usize;
    let expected_4_slot = if alt_stub_slot == 0 { 1 } else { 2 };
    let has_4track_alt = alt.rows.iter().any(|row| {
        let pe = row[0] as u32;
        if !a.w.net.edge_ok(pe) || a.w.net.edge_tracks[pe as usize] != 4 {
            return false;
        }
        row[1] as usize == expected_4_slot
    });
    assert!(has_4track_alt, "alt rows must include 4-track slot {expected_4_slot} (alt_stub_slot={alt_stub_slot}): {:?}", alt.rows);

    let found = a.w.net.line_crossovers(l);
    assert!(found.contains(&xo1) && found.contains(&xo2), "the line must take both legs ({xo1}, {xo2}): {found:?}");
    assert_eq!(picture_line_platforms(&a, es, l), 2);

    let singles_before = singles(&a).len();
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, false), 0, "{}", a.issues());
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    assert_eq!(singles(&a).len(), singles_before, "toggling Terminal off and on must lay no new crossover");
}

/// T-7000 (L1, L2): deleting one scissors leg of a Terminal leaves the turning end on one platform across map, station
/// picture, waiting trains (`end_places`), bays (`line_run_rows` places), and capacity (`Terminus` occupancy), and undo restores
/// both platforms. T-7766: the line and the map's dot give the same reason for one platform, no Terminal first.
#[test]
fn t7000_a_terminal_missing_a_leg_turns_on_one_platform() {
    use crate::track::capacity::ResKind;
    use crate::track::net::EndWhy;
    use crate::track::params::TERMINUS_MARGIN_S;
    use crate::track::upgrades;
    use crate::track::wasm::runrows::WHY_0;
    use super::runrows_tests::sent;
    use crate::track::wasm::service::MARKER_STRIDE;
    let (mut a, _, es, l) = w_e_line(false);
    let assert_why = |a: &TrackApi, want: Option<EndWhy>| {
        assert_eq!(a.w.svc.lines[l as usize].ends[0].why, want);
        assert_eq!((a.line_run_rows(l)[0] as u32) / (WHY_0 as u32) % 8, EndWhy::code(want) as u32);
        let dots: Vec<f64> = a.markers(0).chunks(MARKER_STRIDE)
            .filter(|m| m[4] == 3.0 && (m[0] - a.w.net.node_x[es as usize]).abs() < 1.0)
            .map(|m| m[7]).collect();
        assert!(!dots.is_empty() && dots.iter().all(|&d| d == EndWhy::code(want)), "{want:?}: {dots:?}");
    };
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_train_counts(l, 30, 30, 30), 0, "{}", a.issues());
    a.w.settle_owed();
    assert_why(&a, Some(EndWhy::NoTerminal));
    assert_eq!(a.set_station_upgrade(&[es], upgrades::TERMINAL, true), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    a.w.settle_owed();
    assert_eq!(a.w.svc.lines[l as usize].ends[0].why, None);

    let turn_s = a.w.net.line_stand_s(l).1 as f64;
    let occ_1 = upgrades::pooled_turn_s(turn_s, TERMINUS_MARGIN_S, 1.0);
    let occ_2 = upgrades::pooled_turn_s(turn_s, TERMINUS_MARGIN_S, 2.0);
    let max_term_occ = |a: &TrackApi| -> f64 {
        let cap = &a.w.svc.cap;
        (0..cap.res.len())
            .filter(|&r| cap.res[r].node == es && cap.res[r].kind == ResKind::Terminus)
            .flat_map(|r| cap.users_of(r).iter())
            .filter(|u| u.line == l)
            .map(|u| u.occ)
            .fold(0.0_f64, f64::max)
    };

    let e_xos: Vec<u32> = singles(&a)
        .into_iter()
        .filter(|&s| (a.w.net.node_x[ends_of(&a, s).0 as usize] - a.w.net.node_x[es as usize]).abs() < 400.0)
        .collect();
    assert_eq!(e_xos.len(), 2, "two scissors legs at E: {e_xos:?}");
    let used_edges: Vec<u32> = a.w.net.line_path(l).iter().chain(a.w.net.back_path(l).iter().flatten())
        .map(|&p| path_edge(p))
        .collect();
    let unused_leg = e_xos.into_iter().find(|e| !used_edges.contains(e)).expect("one unused scissors leg at E");

    assert!(a.terminal_alt_ends(l).iter().any(|x| x.station == es));
    assert_eq!(picture_line_platforms(&a, es, l), 2);
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 2);
    assert_eq!(sent(&a, l).places[0].len(), 2);
    assert!((max_term_occ(&a) - occ_2).abs() < 1e-9, "before delete: got {}, want {occ_2}", max_term_occ(&a));

    assert_eq!(a.delete_edge(unused_leg), 0, "{}", a.issues());
    a.w.settle_owed();
    assert!(crate::track::service::laid_afresh(&a.w.net, l, &a.w.svc.lines[l as usize]));
    assert!(!a.terminal_alt_ends(l).iter().any(|x| x.station == es));
    assert_eq!(picture_line_platforms(&a, es, l), 1);
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 1);
    assert_eq!(sent(&a, l).places[0].len(), 1);
    // (loaded from a save before the lists, an end whose trains used one platform has none)
    let mut old = api();
    old.set_load_level(crate::track::save::LIT_LEVEL - 1);
    assert!(old.load(&a.save()));
    assert_eq!(old.w.net.line_runs(l)[0].last().unwrap().lit, 0);
    assert!((max_term_occ(&a) - occ_1).abs() < 1e-9, "after delete: got {}, want {occ_1}", max_term_occ(&a));
    assert_why(&a, Some(EndWhy::MissingCrossover));

    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    crate::track::wasm::test_util::set_end(&mut a, l);
    a.w.settle_owed();
    assert_why(&a, None);
    assert_eq!(sent(&a, l).places[0].len(), 1);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    a.w.settle_owed();
    assert_why(&a, Some(EndWhy::MissingCrossover));

    assert_eq!(a.undo(), 0, "{}", a.issues());
    a.w.settle_owed();
    assert!(a.terminal_alt_ends(l).iter().any(|x| x.station == es));
    assert_eq!(picture_line_platforms(&a, es, l), 2);
    assert_eq!(a.w.svc.lines[l as usize].end_places(&a.w.net, l as usize)[0], 2);
    assert_eq!(sent(&a, l).places[0].len(), 2);
    assert!((max_term_occ(&a) - occ_2).abs() < 1e-9, "after undo: got {}, want {occ_2}", max_term_occ(&a));
    assert_eq!(a.w.svc.lines[l as usize].ends[0].why, None);
}

/// A double from (0, 0) to (4000, 0) through `corner` (as `add_route` takes corners), constructed where `built`.
fn double_road(built: bool, corner: &[f64]) -> TrackApi {
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), corner, 2, false), 0, "{}", a.issues());
    if built {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    a
}

/// The node at point `at`.
fn node_on(a: &TrackApi, at: [f64; 2]) -> Option<u32> {
    let n = crate::track::wasm::test_util::node_near(a, at[0], at[1]);
    ((a.w.net.node_x[n as usize] - at[0]).hypot(a.w.net.node_y[n as usize] - at[1]) < 1.0).then_some(n)
}

/// The double's piece at `at`, the later one where two meet there.
fn piece_on(a: &TrackApi, at: [f64; 2]) -> u32 {
    let n = &a.w.net;
    (0..n.edge_count() as u32).rev().find(|&e| n.edge_ok(e) && n.edge_tracks[e as usize] >= 2 && n.project(e, at[0], at[1]).1 < 1.0).expect("a double there")
}

/// A route end on the double at `at`, and its track in `slot` picked there.
fn pick_at(a: &TrackApi, at: [f64; 2], slot: usize) -> ([f64; 5], [f64; 3]) {
    let e = piece_on(a, at);
    let end = node_on(a, at).map_or(on(e, at[0], at[1]), |n| crate::track::wasm::test_util::at_node(a, n));
    (end, [e as f64, slot as f64, a.w.net.project(e, at[0], at[1]).0])
}

/// A single drawn from 1 km west of `at` and `y` m north of it onto the double's track in `slot` there.
fn branch_off(a: &mut TrackApi, at: [f64; 2], y: f64, slot: usize) -> u32 {
    let (end, pick) = pick_at(a, at, slot);
    a.set_route_pick(&[[-1.0; 3], pick].concat());
    assert_eq!(a.add_route(&[free(at[0] - 1000.0, at[1] + y), end].concat(), &[], 1, false), 0, "{}", a.issues());
    a.route_pieces[0]
}

/// T-7400 (R9): a crossover and a branch that end at one node of a double, on the same track, connect there, whichever
/// was drawn first.
#[test]
fn t7400_crossover_and_branch_at_one_node_connect() {
    use crate::track::wasm::test_util::{edge_at, node_near, tool_station};

    /// A track end at the junction as (tracks in its piece, slot, piece end): the double's and each single's differ.
    type EndName = (u8, usize, u32);
    const CROSSOVER: EndName = (1, 0, 0);
    const BRANCH: EndName = (1, 0, 1);

    const J: [f64; 2] = [2000.0, 0.0];
    let double = |built: bool| double_road(built, &[]);
    let junction = |a: &TrackApi| node_on(a, J);
    let draw_crossover = |a: &mut TrackApi| {
        let (end, pick) = pick_at(a, J, 1);
        let e = pick[0] as u32;
        a.set_route_pick(&[pick, [pick[0], 0.0, a.w.net.project(e, 2150.0, 0.0).0]].concat());
        assert_eq!(a.add_route(&[end, on(e, 2150.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
        a.route_pieces[0]
    };
    let draw_branch = |a: &mut TrackApi, y: f64, slot: usize| branch_off(a, J, y, slot);
    let two_way = |a: &mut TrackApi, e: u32| assert_eq!(a.set_tracks_way(&[e], &[0], &[3]), 0, "{}", a.issues());
    let moves_at = |a: &TrackApi| -> Vec<(EndName, EndName)> {
        let (net, j) = (&a.w.net, junction(a).unwrap());
        let nt = net.node_compiled(j);
        let name = |x: u16| {
            let x = &nt.ends[x as usize];
            let (c, t) = (net.port_end(j, x.port).0, net.track(x.track));
            (net.edge_tracks[t.piece as usize], net.edge_recs[t.piece as usize].slot_of(t.key).unwrap() as usize, c & 1)
        };
        let mut v: Vec<_> = nt.moves.iter().map(|&(x, y)| (name(x), name(y))).collect();
        v.sort();
        v
    };

    let cases = [(false, true), (false, false), (true, true), (true, false)].map(|(built, branch_first)| {
        let what = format!("built {built}, branch first {branch_first}");
        let mut a = double(built);
        let (br, xo) = if branch_first {
            let br = draw_branch(&mut a, -400.0, 1);
            (br, draw_crossover(&mut a))
        } else {
            let xo = draw_crossover(&mut a);
            (draw_branch(&mut a, -400.0, 1), xo)
        };
        let tip = node_near(&a, 1000.0, -400.0);
        let b = tool_station(&mut a, tip, 120, "B");
        for (x, name) in [(2500.0, "E1"), (3500.0, "E2")] {
            let e = edge_at(&a, x);
            assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{what}: {}", a.issues());
        }
        let (net, j) = (&a.w.net, junction(&a).unwrap());
        assert!(net.crossover(xo).is_some(), "{what}: a crossover");
        let w = u32::from(net.edge_b[xo as usize] == j);
        let onto = net.linked_ends(xo << 1 | w, 0);
        assert!(onto.len() == 1 && onto[0].1 == 1, "{what}: linked to the south track alone, {onto:?}");
        let end = |e: u32| net.node_compiled(j).ends.iter().find(|x| net.track(x.track).piece == e).unwrap();
        assert!(end(xo).arrive && end(br).leave, "{what}: ways {:?} and {:?}", net.slot_ways(xo), net.slot_ways(br));
        (what, a, br, xo, b)
    });

    for (what, mut a, br, xo, b) in cases {
        assert!(moves_at(&a).contains(&(CROSSOVER, BRANCH)), "{what}: {:?}", moves_at(&a));
        let l = a.new_line_id();
        let stops = [b, node_near(&a, 2500.0, 0.0), node_near(&a, 3500.0, 0.0)];
        assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 0, 0, 0, "L".into()), 0, "{what}: {}", a.issues());
        let runs = |a: &TrackApi| {
            assert!(!a.line_broken(l) && !a.issue_kinds().contains("LinePath"), "{what}: {}", a.issues());
            let back: Vec<u32> = a.w.net.back_path(l).unwrap().iter().map(|&p| path_edge(p)).collect();
            assert!(back.windows(2).any(|p| p == [xo, br]), "{what}: {back:?} takes the crossover {xo} onto the branch {br}");
        };
        runs(&a);
        assert_eq!(a.construct_all(), 0, "{what}: {}", a.issues());
        a.settle_owed();
        assert!(moves_at(&a).contains(&(CROSSOVER, BRANCH)), "{what}, constructed: {:?}", moves_at(&a));
        runs(&a);
        let mut loaded = api();
        assert!(loaded.load(&a.save()));
        assert_eq!(moves_at(&loaded), moves_at(&a), "{what}: after a load");
    }

    for built in [false, true] {
        let [branch_alone, crossover_alone] = [true, false].map(|branch| {
            let mut a = double(built);
            if branch {
                let br = draw_branch(&mut a, -400.0, 1);
                two_way(&mut a, br);
            } else {
                draw_crossover(&mut a);
            }
            moves_at(&a)
        });
        let mut a = double(built);
        let xo = draw_crossover(&mut a);
        let br = draw_branch(&mut a, -400.0, 1);
        two_way(&mut a, br);
        let both = moves_at(&a);
        assert!(both.contains(&(CROSSOVER, BRANCH)) && both.contains(&(BRANCH, CROSSOVER)), "built {built}: {both:?}");
        for (e, left) in [(br, &crossover_alone), (xo, &branch_alone)] {
            assert_eq!(a.delete_edge(e), 0, "{}", a.issues());
            assert_eq!(&moves_at(&a), left, "built {built}: {e} deleted");
            assert_eq!(a.undo(), 0, "{}", a.issues());
            assert_eq!(moves_at(&a), both, "built {built}: {e} back");
        }

        let mut n = double(built);
        draw_crossover(&mut n);
        let north = draw_branch(&mut n, 400.0, 0);
        two_way(&mut n, north);
        let got = moves_at(&n);
        assert!(got.iter().any(|m| m.0 == BRANCH || m.1 == BRANCH), "built {built}: the north branch joins its track, {got:?}");
        assert!(!got.contains(&(CROSSOVER, BRANCH)) && !got.contains(&(BRANCH, CROSSOVER)), "built {built}: {got:?}");
    }
}

/// T-7401's scene: a single off a double at `at`, drawn `y` m to one side, with station B at its end.
struct Fork {
    a: TrackApi,
    at: [f64; 2],
    branch: u32,
    b: u32,
}

impl Fork {
    fn new(mut a: TrackApi, at: [f64; 2], y: f64) -> Self {
        let before = singles(&a).len();
        let branch = branch_off(&mut a, at, y, usize::from(y < 0.0));
        assert_eq!(singles(&a).len(), before + 1, "drawing the single lays nothing else");
        let ends = [a.w.net.edge_a[branch as usize], a.w.net.edge_b[branch as usize]];
        let tip = ends.into_iter().find(|&n| a.w.net.ports_at(n).n == 1).expect("the single's free end");
        let b = crate::track::wasm::test_util::tool_station(&mut a, tip, 120, "B");
        Fork { a, at, branch, b }
    }

    /// The scene loaded from `save`, which numbers pieces and stations anew, and line `l`'s stops in order.
    fn load(save: &[u8], at: [f64; 2], l: u32) -> (Self, Vec<u32>) {
        let mut a = api();
        a.set_auto_crossovers(true);
        assert!(a.load(save));
        let net = &a.w.net;
        let j = node_on(&a, at).unwrap();
        let single = |e: &u32| net.edge_recs[*e as usize].n() == 1 && net.crossover(*e).is_none();
        let branch = net.ports_at(j).ends().iter().map(|&c| c >> 1).find(single).expect("the single");
        let stops = crate::track::wasm::lines::distinct_stops(&net.line_data(l).unwrap().stops);
        (Fork { b: stops[0], a, at, branch }, stops)
    }

    /// The crossovers ending where the single joins.
    fn crossovers(&self) -> Vec<u32> {
        let j = node_on(&self.a, self.at).unwrap();
        self.a.w.net.ports_at(j).ends().iter().map(|&c| c >> 1).filter(|&e| self.a.w.net.crossover(e).is_some()).collect()
    }
}

/// Two lines from B to stops at `far` as a 0.4 save holds them, loaded: neither has a way back, and the track from the
/// double's west end round to B is a long one. Returns the game, the crossovers at the fork and each line's way back, m.
pub(in crate::track::wasm) fn load_detour(far: [f64; 2]) -> (TrackApi, usize, [f64; 2]) {
    use crate::track::wasm::test_util::{at_node, auto_off};
    let mut a = api();
    a.set_cash(1e9);
    auto_off(&mut a);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(far[1] + 1000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let stops = far.map(|x| stop_on(&mut a, [x, 0.0]));
    let mut f = Fork::new(a, [2000.0, 0.0], -400.0);
    let ends = [node_on(&f.a, [0.0, 0.0]).unwrap(), f.b].map(|n| at_node(&f.a, n));
    let around = [[-3500.0, 0.0], [-3500.0, -1400.0], [-1500.0, -1400.0]].map(|[x, y]| [x, y, 0.0, 0.0]).concat();
    assert_eq!(f.a.add_route(&ends.concat(), &around, 1, false), 0, "{}", f.a.issues());
    assert_eq!(f.a.construct_all(), 0, "{}", f.a.issues());
    for l in 0..2 {
        crate::track::wasm::mend::mend_tests::old_line(&mut f.a, l, &[f.b, stops[0], stops[1]]);
        assert!(f.a.line_broken(l), "line {l} has no way back");
    }
    let mut a = api();
    a.set_auto_crossovers(true);
    a.set_load_level(crate::track::save::OLD_CYCLES);
    assert!(a.load(&f.a.save()));
    f.a = a;
    let back = [0, 1].map(|l| f.a.w.net.back_path(l).unwrap_or_default().iter().map(|&p| f.a.w.net.entry_len(p)).sum());
    let laid = f.crossovers().len();
    (f.a, laid, back)
}

fn stop_on(a: &mut TrackApi, at: [f64; 2]) -> u32 {
    let e = piece_on(a, at);
    assert_eq!(a.add_station(3, e, at[0], at[1], 120, format!("S{}", at[0].round())), 0, "{}", a.issues());
    a.last_stations()[0]
}

fn run_line(a: &mut TrackApi, l: u32, stops: &[u32]) -> u32 {
    a.set_line_with_trains(l, stops, 4, 2, 0, 0, 0, "L".into())
}

/// Whether line `l` runs from `x` straight onto `y`, or from `y` onto `x`, in either run.
fn runs_over(a: &TrackApi, l: u32, x: u32, y: u32) -> bool {
    use crate::track::net::path_edge;
    let back = a.w.net.back_path(l).unwrap_or_default();
    [a.w.net.line_path(l), &back[..]].iter().any(|run| run.windows(2).any(|w| [[x, y], [y, x]].contains(&[path_edge(w[0]), path_edge(w[1])])))
}

/// T-7401 (D1, R63): a line with no other route through a one-way join gets one crossover ending there, laid and undone
/// with the line's edit, and not again once the player removes it.
#[test]
fn t7401_line_through_a_one_way_join_gets_its_crossover() {
    let bend: &[f64] = &[2000.0, 600.0, 0.0, 0.0];
    let mut cases = vec![];
    for y in [-400.0, 400.0] {
        cases.extend([(false, false), (false, true), (true, false), (true, true)].map(|(built, line_first)| (y, built, line_first, &[][..])));
        cases.extend([false, true].map(|built| (y, built, false, bend)));
    }
    for (y, built, line_first, corner) in cases {
        let what = format!("branch {y}, built {built}, line first {line_first}, corner {corner:?}");
        let mut a = double_road(built, corner);
        a.set_auto_crossovers(true);
        let whole = piece_on(&a, [0.0, 0.0]);
        let [at, e1, e2] = [2000.0, 2500.0, 3500.0].map(|s| {
            let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(whole), s);
            [x, y]
        });
        let l = a.new_line_id();
        let (e1, e2) = (stop_on(&mut a, e1), stop_on(&mut a, e2));
        if line_first {
            assert_eq!(run_line(&mut a, l, &[e1, e2]), 0, "{what}: {}", a.issues());
        }
        let mut f = Fork::new(a, at, y);
        if !line_first {
            assert_eq!(run_line(&mut f.a, l, &[f.b, e1]), 0, "{what}: {}", f.a.issues());
        }
        assert!(f.crossovers().is_empty(), "{what}");
        let before = singles(&f.a);

        assert_eq!(f.a.set_stops(l, &[f.b, e1, e2]), 0, "{what}: {}", f.a.issues());
        let runs = |f: &Fork, when: &str| {
            assert!(!f.a.line_broken(l) && !f.a.issue_kinds().contains("LinePath"), "{what}, {when}: {}", f.a.issues());
            let xo = f.crossovers();
            assert!(xo.len() == 1 && runs_over(&f.a, l, xo[0], f.branch), "{what}, {when}: crossovers {xo:?}");
        };
        runs(&f, "laid");
        assert_eq!(f.a.undo(), 0, "{what}: {}", f.a.issues());
        assert_eq!(singles(&f.a), before, "{what}: one undo takes the crossover with the line's edit");
        assert_eq!(f.a.redo(), 0, "{what}: {}", f.a.issues());
        runs(&f, "redone");

        let saved = f.a.save();
        assert_eq!(f.a.construct_all(), 0, "{what}: {}", f.a.issues());
        f.a.settle_owed();
        runs(&f, "constructed");
        runs(&Fork::load(&f.a.save(), at, l).0, "loaded");

        let (mut f, stops) = Fork::load(&saved, at, l);
        assert_eq!(stops.len(), 3, "{what}");
        runs(&f, "planned and loaded");
        let xo = f.crossovers()[0];
        let spot = f.a.droppable_crossovers(l).chunks(3).find(|c| c[0] == xo as f64).map(|c| [c[1], c[2]]).expect("the player can remove it");
        assert_eq!(f.a.drop_auto_crossover(l, spot[0], spot[1]), 0, "{what}: {}", f.a.issues());
        assert!(f.crossovers().is_empty(), "{what}: removed");
        assert_eq!(f.a.set_stops(l, &stops[..2]), 0, "{what}: {}", f.a.issues());
        assert!(!f.a.line_broken(l), "{what}: two stops run without it");
        assert_eq!(f.a.set_stops(l, &stops), 0, "{what}: {}", f.a.issues());
        assert_eq!(f.a.w.net.line_data(l).unwrap().stops, stops, "{what}");
        assert!(f.crossovers().is_empty(), "{what}: not laid again");
    }

    // T-8074: and with a crossover the player drew on the built double but hasn't built: between the join and the stop the
    // line cannot turn back past it once it is built, so it gets its own at the join; past the stop it needs none.
    for (y, slots, join_built, drawn, needed) in [-400.0, 400.0].into_iter().flat_map(|y| [[0, 1], [1, 0]].map(|s| (y, s))).flat_map(|(y, s)| {
        [(y, s, false, 2200.0, true), (y, s, true, 2200.0, true), (y, s, false, 2700.0, false), (y, s, true, 2700.0, false)]
    }) {
        let what = format!("branch {y}, join built {join_built}, crossover drawn at {drawn} from track {}", slots[0]);
        let mut a = double_road(true, &[]);
        a.set_auto_crossovers(true);
        let e1 = stop_on(&mut a, [2500.0, 0.0]);
        let mut f = Fork::new(a, [2000.0, 0.0], y);
        if join_built {
            assert_eq!(f.a.construct_all(), 0, "{what}: {}", f.a.issues());
        }
        let e = piece_on(&f.a, [drawn, 0.0]);
        let clicks = [drawn, drawn + 150.0].map(|x| f.a.w.net.project(e, x, 0.0).0);
        super::answer_tests::draw_crossover(&mut f.a, e, clicks, slots);
        let l = f.a.new_line_id();
        assert_eq!(run_line(&mut f.a, l, &[f.b, e1]), 0, "{what}: {}", f.a.issues());
        for built in [false, true] {
            if built {
                assert_eq!(f.a.construct_all(), 0, "{what}: {}", f.a.issues());
                f.a.settle_owed();
            }
            assert!(!f.a.line_broken(l) && !f.a.issue_kinds().contains("LinePath"), "{what}, built {built}: {}", f.a.issues());
            let xo = f.crossovers();
            assert!(xo.len() == usize::from(needed) && xo.iter().all(|&x| runs_over(&f.a, l, x, f.branch)), "{what}, built {built}: crossovers {xo:?}");
        }
    }
}

/// What `t8078_a_line_keeps_its_turn_past_what_is_built_there` puts on the double between the join and the stop.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Across {
    Station,
    Crossover([usize; 2]),
    /// A single ending on the track in this slot, from this far north of the double.
    Branch(usize, f64),
}

/// T-8078 (R33): a line turning back past the join it came in by keeps running when a crossover, a branch or a station
/// built there takes that turn away: its crossover at the join is planned when the thing is drawn and built along with it.
pub(super) fn t8078_a_line_keeps_its_turn_past_what_is_built_there() {
    let things = [Across::Station, Across::Crossover([0, 1]), Across::Crossover([1, 0]), Across::Branch(0, 900.0), Across::Branch(1, -900.0)];
    // (the last with a station just behind the join too)
    let things = things.map(|t| (t, false)).into_iter().chain([(Across::Crossover([1, 0]), true)]);
    for ((thing, behind), auto, runs, all) in things.flat_map(|t| (0..8).map(move |k| (t, k & 1 == 0, k & 2 == 0, k & 4 == 0))) {
        let what = format!("{thing:?}, station behind {behind}, automatic {auto}, line runs already {runs}, all constructed {all}");
        let mut a = double_road(true, &[]);
        a.set_auto_crossovers(true);
        if behind {
            stop_on(&mut a, [1850.0, 0.0]);
        }
        let end = stop_on(&mut a, [2500.0, 0.0]);
        let mut f = Fork::new(a, [2000.0, 0.0], -400.0);
        let l = f.a.new_line_id();
        assert_eq!(run_line(&mut f.a, l, &[f.b, end]), 0, "{what}: {}", f.a.issues());
        if runs {
            assert_eq!(f.a.construct_all(), 0, "{what}: {}", f.a.issues());
            f.a.settle_owed();
        }
        if !auto {
            crate::track::wasm::test_util::auto_off(&mut f.a);
        }
        let metres = |f: &Fork| [f.a.w.net.line_path(l).to_vec(), f.a.w.net.back_path(l).unwrap()].map(|run| run.iter().map(|&p| f.a.w.net.entry_len(p)).sum::<f64>().round());
        let (was, before) = (metres(&f), singles(&f.a));
        assert!(!f.a.line_broken(l) && f.crossovers().is_empty(), "{what}: it turns without a crossover");

        let (edges, stations) = match thing {
            Across::Station => (vec![], vec![stop_on(&mut f.a, [2250.0, 0.0])]),
            Across::Crossover(slots) => {
                let e = piece_on(&f.a, [2275.0, 0.0]);
                let clicks = [2200.0, 2350.0].map(|x| f.a.w.net.project(e, x, 0.0).0);
                (vec![super::answer_tests::draw_crossover(&mut f.a, e, clicks, slots).0], vec![])
            }
            Across::Branch(slot, y) => {
                let (end, pick) = pick_at(&f.a, [2250.0, 0.0], slot);
                f.a.set_route_pick(&[[-1.0; 3], pick].concat());
                assert_eq!(f.a.add_route(&[free(3250.0, y), end].concat(), &[], 1, false), 0, "{what}: {}", f.a.issues());
                (vec![f.a.route_pieces[0]], vec![])
            }
        };
        assert!(!f.a.line_broken(l), "{what}: drawing it breaks nothing");
        let laid = f.crossovers();
        // (the line turns back along the double's south track, slot 1)
        let crossed = !matches!(thing, Across::Branch(0, _));
        assert_eq!(laid.len(), usize::from(auto && crossed), "{what}: laid at the join");
        if runs {
            assert!(metres(&f) == was && f.a.w.net.line_constructed(l), "{what}: it runs on as before");
        }
        let saved = f.a.save();
        assert_eq!(f.a.undo(), 0, "{what}: {}", f.a.issues());
        assert!(singles(&f.a) == before && !f.a.line_broken(l), "{what}: one undo takes both");
        assert_eq!(f.a.redo(), 0, "{what}: {}", f.a.issues());
        assert_eq!(f.crossovers(), laid, "{what}: and redo brings both back");
        if runs {
            // (a planned line has moved onto the crossover, and keeps it)
            assert_eq!(f.a.delete_pieces(&edges, &stations), 0, "{what}: {}", f.a.issues());
            assert_eq!(singles(&f.a), before, "{what}: the laid crossover goes with it");
            assert_eq!(f.a.undo(), 0, "{what}: {}", f.a.issues());
        }

        let r = if all { f.a.construct_all() } else { f.a.construct(&edges, &stations) };
        f.a.settle_owed();
        if auto || !crossed {
            assert_eq!(r, 0, "{what}: {}", f.a.issues());
            assert!(!f.a.line_broken(l) && laid.iter().all(|&x| runs_over(&f.a, l, x, f.branch)), "{what}: it turns at the join");
            assert_eq!(f.a.w.net.line_constructed(l), runs || all, "{what}: on built track");
            let (mut g, _) = Fork::load(&saved, [2000.0, 0.0], l);
            assert_eq!(g.crossovers().len(), laid.len(), "{what}: the save keeps it planned");
            assert_eq!(g.a.construct_all(), 0, "{what}: {}", g.a.issues());
            g.a.settle_owed();
            assert!(!g.a.line_broken(l) && g.a.w.net.line_constructed(l), "{what}: loaded and constructed");
        } else {
            // Nothing is laid for it, so the line ends up without a route, or the Construct that has its end is refused.
            assert!(if r == 0 { f.a.line_broken(l) } else { !runs && all && f.a.issue_kinds().contains("LinePath") }, "{what}: {r} {}", f.a.issues());
        }
    }
}

/// T-8078 (R33): where something is drawn across a line's turn at both its ends, Construct at one end brings the crossover
/// it needs there and leaves the other end's planned.
pub(super) fn t8078_construct_at_one_end_leaves_the_other_planned() {
    for slots in [[0, 1], [1, 0]] {
        let mut a = double_road(false, &[]);
        a.set_auto_crossovers(true);
        assert_eq!(a.add_route(&[free(-1000.0, -800.0), free(3000.0, -800.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let stops = [stop_on(&mut a, [500.0, -800.0]), stop_on(&mut a, [2500.0, 0.0])];
        let ((from, p), (to, q)) = (pick_at(&a, [1000.0, -800.0], 0), pick_at(&a, [2000.0, 0.0], 1));
        a.set_route_pick(&[p, q].concat());
        assert_eq!(a.add_route(&[from, to].concat(), &[], 1, false), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(run_line(&mut a, l, &stops), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.settle_owed();

        let mut draw = |x: f64, y: f64| {
            let (e, before) = (piece_on(&a, [x + 75.0, y]), singles(&a));
            let clicks = [x, x + 150.0].map(|x| a.w.net.project(e, x, y).0);
            let xo = super::answer_tests::draw_crossover(&mut a, e, clicks, slots).0;
            (xo, singles(&a).into_iter().filter(|e| !before.contains(e)).collect::<Vec<_>>())
        };
        let ((one, near), (_, far)) = (draw(2200.0, 0.0), draw(700.0, -800.0));
        assert_eq!([near.len(), far.len()], [2, 2], "each comes with its crossover at the join");
        assert_eq!(a.construct(&[one], &[]), 0, "{}", a.issues());
        a.settle_owed();
        let built = |xs: &[u32]| xs.iter().map(|&x| a.w.net.edge_built[x as usize]).collect::<Vec<_>>();
        assert_eq!([built(&near), built(&far)], [[true; 2], [false; 2]]);
        assert!(!a.line_broken(l) && a.w.net.line_constructed(l), "it runs on built track");
    }
}

/// T-8078 (R33): a planned branch across a running line's turn takes nothing away when a later edit lays crossovers on the
/// same piece, which makes the branch's junction real before the branch is built.
pub(super) fn t8078_a_planned_branch_takes_no_turn_once_its_junction_is_real() {
    let mut a = double_road(true, &[]);
    crate::track::wasm::test_util::auto_off(&mut a);
    let end = stop_on(&mut a, [2500.0, 0.0]);
    let mut f = Fork::new(a, [2000.0, 0.0], -400.0);
    let l = f.a.new_line_id();
    assert_eq!(run_line(&mut f.a, l, &[f.b, end]), 0, "{}", f.a.issues());
    assert_eq!(f.a.construct_all(), 0, "{}", f.a.issues());
    f.a.settle_owed();
    branch_off(&mut f.a, [2250.0, 0.0], -900.0, 1);
    assert!(f.crossovers().is_empty() && f.a.w.net.line_constructed(l), "drawn with automatic crossovers off");

    f.a.set_auto_crossovers(true);
    let second = stop_on(&mut f.a, [2150.0, 0.0]);
    assert_eq!(f.crossovers().len(), 1, "the station lays one at the join");
    assert!(!f.a.line_broken(l) && f.a.w.net.line_constructed(l), "the line stays on its built track");
    assert_eq!(f.a.construct(&[], &[second]), 0, "{}", f.a.issues());
    f.a.settle_owed();
    assert!(!f.a.line_broken(l) && f.a.w.net.line_constructed(l) && runs_over(&f.a, l, f.crossovers()[0], f.branch), "and turns at the join once it is built");
}

/// T-8623: automatic crossovers off, an offer of a crossover to turn on and one to change track on: Done builds both at the
/// offer's price, and one undo takes them and the line's edit back. An offer not taken builds nothing, and short of money
/// both stay planned.
#[test]
fn done_builds_every_crossover_of_a_taken_offer() {
    use crate::track::wasm::test_util::{auto_off, click_via, runs_with_vias_at, scenes};
    let via = [(0, 3500.0)];
    let scenes::Straight { mut a, stations } = scenes::straight(4, 7000.0, &[(1000.0, "West"), (3000.0, "Mid"), (5000.0, "East")]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.set_auto_crossovers(true);
    assert_eq!(a.set_line_with_trains(0, &stations, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(click_via(&mut a, 0, via[0].0, via[0].1, None), 0, "{}", a.issues());
    a.finalize_line_crossovers(0);
    a.settle_owed();
    assert!(a.w.net.line_constructed(0), "premise: it runs");
    auto_off(&mut a);
    let (start, cash, before) = (a.save(), a.cash(), singles(&a));
    let offered = |a: &mut TrackApi| {
        assert_ne!(a.platform_stop(0, stations[1], 1, 2), 0, "no offer");
        assert_eq!(a.issue_kinds(), "NeedCrossovers:0");
        let offer = a.resolved_offer().unwrap();
        let mut turns: Vec<bool> = offer.specs.iter().map(|s| s.turn).collect();
        turns.sort();
        assert_eq!(turns, [false, true], "premise: one of each");
        offer.price
    };

    offered(&mut a);
    a.clear_crossover_offer();
    assert_eq!(a.finalize_line_crossovers(0), [0.0; 5], "not taken");
    assert!(a.save() == start && a.cash() == cash);

    let price = offered(&mut a);
    assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
    let new: Vec<u32> = singles(&a).into_iter().filter(|x| !before.contains(x)).collect();
    let built = |a: &TrackApi| new.iter().filter(|&&x| a.w.net.edge_ok(x) && a.w.net.edge_built[x as usize]).count();
    let left = a.cash();
    a.set_cash(price * 0.75);
    assert_eq!((a.finalize_line_crossovers(0)[..3].to_vec(), built(&a)), (vec![0.0, 0.0, 2.0], 0), "short of money");
    a.set_cash(left);
    let fin = a.finalize_line_crossovers(0);
    a.settle_owed();
    assert_eq!((fin[0], built(&a), new.len()), (2.0, 2, 2), "{fin:?}: {}", a.issues());
    // (to the shown digits: taking the offer lays its crossovers again from their positions, centimetres off)
    assert!((cash - a.cash() - price).abs() < 0.01, "offered at {price}, paid {}", cash - a.cash());
    runs_with_vias_at(&a, 0, &via, "after Done");
    assert!(a.w.net.line_constructed(0), "it runs on built track");

    let done = (a.save(), a.cash());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.save() == start && (a.cash() - cash).abs() < 1e-6, "one undo takes it all back: {} of {cash}", a.cash());
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert!(a.save() == done.0 && (a.cash() - done.1).abs() < 1e-6, "and one redo brings it back");

    // The game takes back only its planned ones, so a line that goes leaves these.
    a.set_auto_crossovers(true);
    assert_eq!(a.remove_line(0), 0, "{}", a.issues());
    assert_eq!(built(&a), 2);
}

/// R124: a stop added and clicked off again after another edit. Crossovers laid for it automatically go with that click. Those
/// of an offer the player took stay, through a save too, until Done builds and charges them all, an undo or the player's
/// delete takes them off, or their line goes, however far off they are. Clicked off at once, the stop takes the offer back.
#[test]
fn a_taken_offers_crossovers_stay_until_done() {
    use crate::track::wasm::test_util::{at_node, auto_off, node_near};
    // `far`: the added stop is on a piece of its own, well over 2 km past the one before it.
    let scene = |auto: bool, far: bool| {
        let mut a = double_road(false, &[]);
        auto_off(&mut a);
        if far {
            let end = at_node(&a, node_near(&a, 4000.0, 0.0));
            assert_eq!(a.add_route(&[end, free(8000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
            assert_ne!(piece_on(&a, [3900.0, 0.0]), piece_on(&a, [4100.0, 0.0]), "premise: two pieces");
        }
        let stops = [2500.0, if far { 7000.0 } else { 3500.0 }].map(|x| stop_on(&mut a, [x, 0.0]));
        let mut f = Fork::new(a, [2000.0, 0.0], -400.0);
        let l = f.a.new_line_id();
        assert_eq!(run_line(&mut f.a, l, &[f.b, stops[0]]), 0, "{}", f.a.issues());
        assert_eq!(f.a.construct_all(), 0, "{}", f.a.issues());
        f.a.settle_owed();
        let (before, cash) = (singles(&f.a), f.a.cash());
        if auto {
            f.a.set_auto_crossovers(true);
            assert_eq!(f.a.toggle_stop(l, stops[1]), 0, "{}", f.a.issues());
        } else {
            assert_ne!(f.a.toggle_stop(l, stops[1]), 0);
            assert_eq!(f.a.accept_crossover_offer(), 0, "{}", f.a.issues());
        }
        let new: Vec<u32> = singles(&f.a).into_iter().filter(|x| !before.contains(x)).collect();
        assert!(!new.is_empty() && f.a.w.net.line_stops(l).contains(&stops[1]), "premise: {}", f.a.issues());
        let past = |x: &u32| f.a.w.net.node_x[f.a.w.net.edge_a[*x as usize] as usize] > 6100.0;
        assert!(new.iter().any(past) == far, "premise: one over 2 km past the piece the line is left on");
        f.a.settle_owed();
        (f.a, l, stops[1], new, before, cash)
    };
    let planned = |a: &TrackApi| {
        let mut xos: Vec<u32> = a.w.net.planned_by_game().collect();
        xos.sort_unstable();
        xos
    };
    let marked = |a: &TrackApi, l: u32| a.w.net.taken_planned(a.w.net.line_xo_taken(l)).len();
    let off = |a: &mut TrackApi, l: u32, stop: u32| {
        assert_eq!(a.toggle_stop(l, stop), 0, "{}", a.issues());
        a.settle_owed();
        assert!(!a.w.net.line_stops(l).contains(&stop) && !a.line_broken(l));
    };
    let other_edit = |a: &mut TrackApi| assert_eq!(a.add_route(&[free(0.0, 5000.0), free(1000.0, 5000.0)].concat(), &[], 2, false), 0, "{}", a.issues());

    let (mut a, l, stop, new, before, _) = scene(true, false);
    assert_eq!(planned(&a), new);
    other_edit(&mut a);
    off(&mut a, l, stop);
    assert_eq!(singles(&a), before, "automatic ones go");

    let (mut a, l, stop, new, before, start) = scene(false, false);
    off(&mut a, l, stop);
    assert!(singles(&a) == before && a.w.net.line_xo_taken(l).is_empty(), "clicked off at once");
    assert_eq!(a.finalize_line_crossovers(l), [0.0; 5]);
    assert!((a.cash() - start).abs() < 1e-6, "nothing is charged: {} of {start}", a.cash());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!((planned(&a), marked(&a, l)), (new.clone(), new.len()), "one undo brings them back, still taken");

    for far in [false, true] {
        let (mut a, l, stop, new, before, _) = scene(false, far);
        other_edit(&mut a);
        off(&mut a, l, stop);
        assert_eq!(planned(&a), new, "taken ones stay");
        assert_eq!(a.w.net.unused_planned(&new, None), new, "premise: no line needs them");
        assert_eq!(a.remove_line(l), 0, "{}", a.issues());
        assert_eq!(singles(&a), before, "far {far}: they go with their line");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!((planned(&a), marked(&a, l)), (new.clone(), new.len()), "far {far}");

        let copy = a.new_line_id();
        assert_eq!(a.copy_line(l, copy, "Copy".into(), None, None, None), 0, "{}", a.issues());
        assert!(a.w.net.line_xo_taken(copy).is_empty() && planned(&a) == new);
        assert_eq!(a.remove_line(l), 0, "{}", a.issues());
        assert_eq!(singles(&a), before, "far {far}: a copy of the line has taken no offer");
    }

    let (mut a, l, stop, new, before, start) = scene(false, false);
    other_edit(&mut a);
    off(&mut a, l, stop);
    let saved = a.save();
    let mut b = api();
    b.set_auto_crossovers(true);
    assert!(b.load(&saved));
    assert_eq!((planned(&b).len(), marked(&b, l)), (new.len(), new.len()), "a load leaves them");
    assert!(b.save() == saved);
    assert_eq!(a.delete_edge(new[0]), 0, "{}", a.issues());
    assert_eq!(planned(&a), new[1..], "the player takes one off");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(planned(&a), new);

    let cash = a.cash();
    let fin = a.finalize_line_crossovers(l);
    let built = |a: &TrackApi| new.iter().filter(|&&x| a.w.net.edge_ok(x) && a.w.net.edge_built[x as usize]).count();
    assert!(fin[0] == new.len() as f64 && fin[1] > 0.0 && (cash - a.cash() - fin[1]).abs() < 1e-6, "{fin:?}: {}", a.issues());
    assert_eq!(built(&a), new.len());
    // (T-8352: an undo builds them again where they still stand planned, so they go with the edit that took the offer)
    for what in ["the stop is back", "the other edit is undone"] {
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert!(a.w.net.line_stops(l).contains(&stop) && built(&a) == new.len() && (cash - a.cash() - fin[1]).abs() < 1e-6, "{what}");
    }
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(singles(&a) == before && a.w.net.line_xo_taken(l).is_empty(), "the offer is not taken");
    assert!((a.cash() - start).abs() < 1e-6, "and paid back: {} of {start}", a.cash());
}

/// Crossovers taken with an offer that a later stop makes useless go when that stop is added, and Done neither builds nor
/// charges them, whether the later stop needs an offer of its own or runs over a crossover that is there already, or is at
/// a station the line has (`closing_a_loop_ends_an_offer`).
#[test]
fn a_later_stop_leaves_out_an_earlier_offers_useless_crossover() {
    use crate::track::wasm::test_util::{auto_off, draw_xo};
    for there in [false, true] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[free(0.0, 0.0), free(8000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        auto_off(&mut a);
        let stops = [2500.0, 3500.0, 7000.0].map(|x| stop_on(&mut a, [x, 0.0]));
        if there {
            draw_xo(&mut a, 6700.0, -2.0, 6780.0, 2.0);
            draw_xo(&mut a, 6820.0, 2.0, 6900.0, -2.0);
        }
        let mut f = Fork::new(a, [2000.0, 0.0], -400.0);
        let l = f.a.new_line_id();
        assert_eq!(run_line(&mut f.a, l, &[f.b, stops[0]]), 0, "{}", f.a.issues());
        assert_eq!(f.a.construct_all(), 0, "{}", f.a.issues());
        f.a.settle_owed();
        let mut a = f.a;
        let before = singles(&a);
        let new = |a: &TrackApi| singles(a).into_iter().filter(|x| !before.contains(x)).collect::<Vec<u32>>();

        assert_ne!(a.toggle_stop(l, stops[1]), 0);
        assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
        let first = new(&a);
        assert_eq!(first.len(), 2, "premise: one to change track on, one to turn on");

        let code = a.toggle_stop(l, stops[2]);
        assert_eq!(code == 0, there, "premise: {}", a.issues());
        if !there {
            assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
        }
        a.settle_owed();
        assert!(a.w.net.line_stops(l).contains(&stops[2]) && !a.line_broken(l), "{}", a.issues());
        let now = new(&a);
        let (left, used) = (first.iter().filter(|x| now.contains(x)).count(), a.w.net.line_crossovers(l));
        assert_eq!(left, 1, "there {there}: the one the line no longer turns on goes, {first:?}, {now:?}");
        assert!(now.iter().all(|x| used.contains(x)), "there {there}: {now:?}, {used:?}");

        // The later stop clicked off at once is its undo: the earlier offer's come back, still taken.
        let taken = |a: &TrackApi| a.w.net.taken_planned(a.w.net.line_xo_taken(l)).len();
        assert_eq!(a.toggle_stop(l, stops[2]), 0, "{}", a.issues());
        assert_eq!((new(&a), taken(&a)), (first.clone(), 2));
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(new(&a), now);
        // After another edit the line may stop running, as a stop always comes off (R35). The stop it now ends at, clicked off
        // and on again, is offered its crossover once more.
        let mut edits = 2;
        assert_eq!(a.add_route(&[free(0.0, 5000.0), free(1000.0, 5000.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.toggle_stop(l, stops[2]), 0, "{}", a.issues());
        a.settle_owed();
        if a.line_broken(l) {
            assert_eq!(a.toggle_stop(l, stops[1]), 0, "{}", a.issues());
            assert_ne!(a.toggle_stop(l, stops[1]), 0, "there {there}: no offer");
            assert_eq!(a.accept_crossover_offer(), 0, "there {there}: {}", a.issues());
            a.settle_owed();
            assert!(a.w.net.line_xo_taken(l).len() > 0);
            edits += 2;
        }
        assert!(!a.line_broken(l) && a.w.net.line_stops(l).contains(&stops[1]), "there {there}: {}", a.issues());
        for _ in 0..edits {
            assert_eq!(a.undo(), 0, "{}", a.issues());
        }
        assert_eq!(new(&a), now);

        let (cash, cost) = (a.cash(), now.iter().map(|&x| a.w.net.edge_cost[x as usize]).sum::<f64>());
        let fin = a.finalize_line_crossovers(l);
        assert_eq!(fin[0], now.len() as f64, "{fin:?}: {}", a.issues());
        assert!((cash - a.cash() - fin[1]).abs() < 1e-6 && fin[1] >= cost - 1e-6, "{fin:?}, {cost}");
        assert!(new(&a) == now && now.iter().all(|&x| a.w.net.edge_built[x as usize]));
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(new(&a), first, "undoing the later stop brings the earlier offer's back");
        // (T-8352: what Done built and still stands stays built, so the one that came back is the only one planned)
        let back: Vec<u32> = first.iter().copied().filter(|x| !now.contains(x)).collect();
        let planned: Vec<u32> = a.w.net.taken_planned(a.w.net.line_xo_taken(l)).iter().map(|x| x.0).collect();
        assert_eq!((a.w.net.line_xo_taken(l).len(), planned), (2, back));
    }
    closing_a_loop_ends_an_offer();
}

/// The line A - B - C, its crossovers taken with an offer, closed at A once the track goes all the way round.
fn closing_a_loop_ends_an_offer() {
    use crate::track::wasm::test_util::{at_node, auto_off, node_near};
    let mut a = api();
    a.set_cash(1e10);
    auto_off(&mut a);
    let corners = [[-2000.0, 0.0], [0.0, 1500.0], [2000.0, 0.0], [0.0, -1500.0]];
    let bends = [[-2000.0, 1500.0], [2000.0, 1500.0], [2000.0, -1500.0], [-2000.0, -1500.0]].map(|[x, y]| [x, y, 400.0, 0.0]);
    let quarter = |a: &mut TrackApi, i: usize| {
        let [from, to] = [corners[i], corners[(i + 1) % 4]];
        let end = |a: &TrackApi, [x, y]: [f64; 2], joined: bool| if joined { at_node(a, node_near(a, x, y)) } else { free(x, y) };
        let ends = [end(a, from, i > 0), end(a, to, i == 3)].concat();
        assert_eq!(a.add_route(&ends, &bends[i], 2, false), 0, "{}", a.issues());
    };
    (0..3).for_each(|i| quarter(&mut a, i));
    let [sa, sb, sc] = [[-800.0, 1500.0], [800.0, 1500.0], [800.0, -1500.0]].map(|at| stop_on(&mut a, at));
    let l = a.new_line_id();
    if run_line(&mut a, l, &[sa, sb]) != 0 {
        assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    let before = singles(&a);
    let new = |a: &TrackApi| singles(a).into_iter().filter(|x| !before.contains(x)).collect::<Vec<u32>>();
    let taken = |a: &TrackApi| a.w.net.taken_planned(a.w.net.line_xo_taken(l)).len();

    assert_ne!(a.toggle_stop(l, sc), 0);
    assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
    let first = new(&a);
    quarter(&mut a, 3);
    assert!(!first.is_empty() && new(&a) == first && taken(&a) == first.len(), "premise: {first:?}, {:?}", new(&a));

    assert_eq!(a.set_stops(l, &[sa, sb, sc, sa]), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.line_broken(l) && exact_closed(&a.w.net.line_runs(l)[0]), "{}", a.issues());
    assert!(new(&a).is_empty(), "no train turns on a loop: {:?}", new(&a));
    let cash = a.cash();
    assert_eq!(a.finalize_line_crossovers(l)[0], 0.0);
    assert_eq!(a.cash(), cash);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!((new(&a), taken(&a)), (first.clone(), first.len()));
    assert_eq!(a.redo(), 0, "{}", a.issues());

    // Which edits of the loop add a stop: not one that starts it elsewhere, or runs it one way.
    let ends = |a: &mut TrackApi, edit: &dyn Fn(&mut TrackApi) -> u32| {
        assert_eq!(edit(a), 0, "{}", a.issues());
        let mut d = a.w.net.line_data(l).unwrap();
        assert_eq!(a.undo(), 0, "{}", a.issues());
        d.xo_taken = vec![1];
        a.w.net.end_offer(l, &mut d);
        d.xo_taken.is_empty()
    };
    assert!(!ends(&mut a, &|a| a.take_stop(l, sa)), "its first stop off");
    assert!(!ends(&mut a, &|a| a.set_line_one_way(l, true)), "one way round");
    assert!(!ends(&mut a, &|a| a.one_way_stop(l, sb)), "a stop made one way");
    assert_eq!(a.one_way_stop(l, sb), 0, "{}", a.issues());
    assert_eq!(a.add_route(&[free(0.0, 5000.0), free(1000.0, 5000.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    assert!(ends(&mut a, &|a| a.one_way_stop(l, sb)), "and both ways again");
}

/// T-7401 (D1): the same crossover is offered where automatic ones are off, and none is laid where there is no room, no
/// need or no edit.
#[test]
fn t7401_join_crossover_is_offered_and_only_where_needed() {
    // B to the first stop runs already, drawn with automatic crossovers off: one would save it time.
    let fork = |auto: bool, xs: &[f64]| {
        let mut a = double_road(false, &[]);
        crate::track::wasm::test_util::auto_off(&mut a);
        let stops: Vec<u32> = xs.iter().map(|&x| stop_on(&mut a, [x, 0.0])).collect();
        let mut f = Fork::new(a, [2000.0, 0.0], -400.0);
        let (l, stops) = (f.a.new_line_id(), [vec![f.b], stops].concat());
        assert_eq!(run_line(&mut f.a, l, &stops[..2]), 0, "{}", f.a.issues());
        assert!(!f.a.line_broken(l) && f.crossovers().is_empty(), "two stops run as before");
        f.a.set_auto_crossovers(auto);
        (f, l, stops)
    };
    let (mut f, l, stops) = fork(true, &[2500.0, 3500.0]);
    assert_eq!(f.a.set_stops(l, &stops), 0, "{}", f.a.issues());
    let laid = span_of(&f.a, f.crossovers()[0]);

    let (mut f, l, stops) = fork(false, &[2500.0, 3500.0]);
    assert_ne!(f.a.set_stops(l, &stops), 0);
    assert!(f.a.issue_kinds().contains("NeedCrossovers") && f.crossovers().is_empty(), "{}", f.a.issue_kinds());
    assert_eq!(f.a.accept_crossover_offer(), 0, "{}", f.a.issues());
    let xo = f.crossovers();
    assert!(xo.len() == 1 && !f.a.line_broken(l) && runs_over(&f.a, l, xo[0], f.branch), "{xo:?}: {}", f.a.issues());
    assert!((span_of(&f.a, xo[0]) - laid).abs() < 0.1, "{} offered, {laid} laid", span_of(&f.a, xo[0]));

    // On constructed track the offer has one to turn on too, and Done builds both.
    let (mut f, l, stops) = fork(false, &[2500.0, 3500.0]);
    assert_eq!(f.a.construct_all(), 0, "{}", f.a.issues());
    let before = singles(&f.a);
    assert_ne!(f.a.set_stops(l, &stops), 0);
    let specs: Vec<_> = f.a.resolved_offer().unwrap().specs.iter().map(|s| (s.ends, s.turn, s.node)).collect();
    assert!(specs.iter().any(|s| s.2.is_some()), "premise: one at the join, {specs:?}");
    assert_eq!(f.a.accept_crossover_offer(), 0, "{}", f.a.issues());
    let new: Vec<u32> = singles(&f.a).into_iter().filter(|x| !before.contains(x)).collect();
    assert_eq!(f.a.finalize_line_crossovers(l)[0], specs.len() as f64, "{specs:?}, {new:?}: {}", f.a.issues());
    assert!(new.len() == specs.len() && new.iter().all(|&x| f.a.w.net.edge_built[x as usize]), "{specs:?}, {new:?}");
    assert!(f.a.w.net.line_constructed(l));

    // A platform right past the join leaves no room: the line stays without a route, as it did.
    let (mut f, l, stops) = fork(true, &[2070.0, 3500.0]);
    assert_eq!(f.a.set_stops(l, &stops), 0, "{}", f.a.issues());
    assert!(f.a.line_broken(l) && f.crossovers().is_empty());

    // Loading a current save neither mends a broken line nor changes a running one. An old one gives the broken line
    // the crossover, and the running one nothing. (Its last stop is near the track's end: a load moves farther turns, R80.)
    let near_end = [3600.0, 3850.0];
    let (mut f, l, stops) = fork(true, &near_end);
    assert_eq!(f.a.set_stops(l, &stops), 0, "{}", f.a.issues());
    let drawn = singles(&f.a).len();
    let load_old = |save: &[u8]| {
        let mut a = api();
        a.set_auto_crossovers(true);
        a.set_load_level(crate::track::save::OLD_CYCLES);
        assert!(a.load(save));
        a
    };
    let (mut f, l, stops) = fork(true, &near_end);
    let alone = load_old(&f.a.save());
    let broken = f.a.new_line_id();
    f.a.set_auto_crossovers(false);
    assert_eq!(run_line(&mut f.a, broken, &stops[..2]), 0, "{}", f.a.issues());
    f.a.set_auto_crossovers(true);
    let d = crate::track::wasm::lines::set_stops_data(&f.a.w.net, broken, &stops).unwrap();
    assert_eq!(f.a.commit_unrouted(broken, &d, vec![], crate::track::wasm::crossovers::EditKind::Add), 0);
    let before = singles(&f.a);
    let mut loaded = api();
    loaded.set_auto_crossovers(true);
    assert!(loaded.load(&f.a.save()));
    assert_eq!(singles(&loaded), before);
    assert!(loaded.line_broken(broken) && !loaded.line_broken(l));
    let old = load_old(&f.a.save());
    assert!(!old.line_broken(broken) && !old.line_broken(l), "{}", old.issues());
    assert_eq!(old.load_changes(&[]), [4, broken, 0]);
    // (a crossover splits pieces the running line uses, so its route is compared by length)
    let length = |a: &TrackApi| -> f64 { a.w.net.stored_paths(l).into_iter().flatten().map(|&p| a.w.net.entry_len(p)).sum() };
    assert_eq!([&alone, &old].map(|a| singles(a).len()), [before.len(), drawn], "only what drawing the broken line lays");
    assert!((length(&old) - length(&alone)).abs() < 1.0, "{} with the broken line, {} alone", length(&old), length(&alone));

    // A double drawn on from a single's end joins it by both tracks.
    let mut a = api();
    a.set_cash(1e9);
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(2000.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let (tip, end) = (node_near(&a, 0.0), node_near(&a, 2000.0));
    let b = crate::track::wasm::test_util::tool_station(&mut a, tip, 120, "B");
    assert_eq!(a.add_route(&[crate::track::wasm::test_util::at_node(&a, end), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let stops = [b, stop_on(&mut a, [2500.0, 0.0]), stop_on(&mut a, [3500.0, 0.0])];
    let l = a.new_line_id();
    assert_eq!(run_line(&mut a, l, &stops), 0, "{}", a.issues());
    let j = node_on(&a, [2000.0, 0.0]).unwrap();
    assert!(!a.line_broken(l) && !a.w.net.ports_at(j).ends().iter().any(|&c| a.w.net.crossover(c >> 1).is_some()));
}

/// Her double into a 7 track last station, a crossover each way on the double: a second line ends on two free platforms side
/// by side, the first keeps its own, and a click on any other platform lays nothing. Without a Terminal each has one.
fn two_lines_past_a_seven_track_fan(terminal: bool, auto: bool) {
    use crate::track::wasm::test_util::{at_node, draw_xo, scenes};
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(2000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let joint = node_near(&a, 2000.0);
    assert_eq!(a.add_route(&[at_node(&a, joint), free(2700.0, 0.0)].concat(), &[], 7, false), 0, "{}", a.issues());
    let piece = |a: &TrackApi, tracks: u8| (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == tracks).unwrap();
    let (double, fan) = (piece(&a, 2), piece(&a, 7));
    assert_eq!(a.add_station(3, double, 200.0, 0.0, 160, "W".into()), 0, "{}", a.issues());
    let w = node_near(&a, 200.0);
    let e = super::plats_tests::anchor_on_every_track(&mut a, fan, 250.0);
    draw_xo(&mut a, 1820.0, 2.0, 1900.0, -2.0);
    let (n1, n2) = (node_near(&a, 1820.0), node_near(&a, 1900.0));
    a.set_route_join(&[1820.0, -2.0, 1900.0, 2.0]);
    assert_eq!(a.add_route(&[at_node(&a, n1), at_node(&a, n2)].concat(), &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
    if terminal {
        assert_eq!(a.set_station_upgrade(&[e], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    }
    let mut add = |a: &mut TrackApi, name: &str| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, e], 4, 2, 0, 0, 0, name.into()), 0, "{}", a.issues());
        l
    };
    let end = |a: &mut TrackApi, l: u32| {
        a.w.settle_owed();
        (a.w.net.line_runs(l)[0].last().unwrap().keys(), a.w.svc.lines[l as usize].ends[0].places())
    };
    let red = add(&mut a, "Red");
    let was = end(&mut a, red);
    if terminal {
        // a last stop gone with its station leaves a new end, which has free platforms too
        let past = scenes::piece_near(&a, 2560.0, 0.0);
        assert_eq!(a.add_station(3, past, 2560.0, 0.0, 120, "Z".into()), 0, "{}", a.issues());
        let (z, green) = (node_near(&a, 2560.0), a.new_line_id());
        assert_eq!(a.set_line_with_trains(green, &[w, e, z], 4, 2, 0, 0, 0, "Green".into()), 0, "{}", a.issues());
        let last = a.w.net.line_runs(green)[0].last().unwrap().node;
        assert_eq!((last, a.delete_pieces(&[], &[z])), (z, 0), "{}", a.issues());
        let new = end(&mut a, green);
        assert!(new.0.count_ones() == 2 && new.0 & was.0 == 0 && new.1 == 2, "{new:?} {was:?}");
        assert_eq!(a.remove_line(green), 0, "{}", a.issues());
    }
    if !auto {
        crate::track::wasm::test_util::auto_off(&mut a);
    }
    let blue = add(&mut a, "Blue");
    let got = end(&mut a, blue);
    let n = 1 + u8::from(terminal);
    let beside = |keys: u16| keys.count_ones() == n as u32 && (keys >> keys.trailing_zeros()) + 1 == 1 << n;
    assert!(beside(was.0) && beside(got.0) && was.0 & got.0 == 0 && (was.1, got.1) == (n, n), "{was:?} {got:?}");
    if !terminal {
        // (a pick of the game's own keeps a list of one; made the player's by Exact stops, it is a platform like any other)
        let one = |a: &TrackApi| *a.w.net.line_runs(blue)[0].last().unwrap();
        let mut settled = a.w.net.line_data(blue).unwrap();
        settled.circuit.change_stop(0, 1, |s| s.light(got.0));
        a.w.net.line_circuit[blue as usize] = settled.circuit.clone();
        assert_eq!((one(&a).lit, one(&a).is_pinned()), (got.0, false));
        let paths = [settled.path.clone(), settled.back.as_ref().unwrap().path.clone()];
        settled.circuit.settle_auto(&a.w.net, &paths, false, true);
        assert_eq!(settled.circuit.runs()[0].last().unwrap().lit, 0);
        assert_eq!(a.set_line_exact(blue, true), 0, "{}", a.issues());
        let pinned = one(&a);
        a.w.reload();
        assert_eq!((pinned.lit, pinned.is_pinned(), one(&a)), (0, true, pinned));
        // (one without a route too)
        let mut d = a.w.net.line_data(blue).unwrap();
        (d.exact, d.path, d.back) = (false, vec![], None);
        d.circuit.each_stop(|s| s.pin = crate::track::runs::Pin::Auto);
        d.circuit.change_stop(0, 1, |s| s.light(got.0));
        assert_eq!(a.run(Op::Line { id: blue, data: Some(d) }), 0, "{}", a.issues());
        assert_eq!((one(&a).lit, a.set_line_exact(blue, true)), (got.0, 0), "{}", a.issues());
        assert_eq!((one(&a).lit, one(&a).is_pinned()), (0, true));
    }
    if terminal && auto {
        // its new end may add 60 s to the trip there was before the first pick, measured on the way found
        let mut laid = crossovers::Laid::default();
        let pair_s = a.round_trip_s(blue, &laid).unwrap();
        assert!(!a.move_end(blue, 0, got.0, pair_s - 1.0, &mut laid) && a.move_end(blue, 0, got.0, pair_s + 0.01, &mut laid));
        for (limit, moves) in [(Some(pair_s - 1.0), false), (None, true)] {
            assert!(a.move_end(blue, 0, was.0, f64::INFINITY, &mut laid));
            let mut d = a.w.net.line_data(blue).unwrap();
            let last = d.circuit.runs()[0].len() - 1;
            d.circuit.change_stop(0, last, |s| s.lit = 0);
            assert!(a.sketch_line(blue, d, &mut laid));
            (laid.from.turned, laid.trip_limit) = (Some(vec![]), limit);
            a.pick_free_platforms(blue, Some(false), &mut laid);
            let keys = a.w.net.line_runs(blue)[0].last().unwrap().keys();
            assert!((keys & was.0 == 0) == moves && laid.trip_limit.is_some_and(|s| moves || Some(s) == limit), "{keys:b}");
        }
        a.unsketch_laid(&mut laid);
    }
    if terminal {
        let xos = singles(&a);
        for p in (0..7).filter(|p| got.0 >> p & 1 == 0) {
            assert_eq!(a.platform_stop(blue, e, 0, p), 0, "{}", a.issues());
        }
        assert_eq!((end(&mut a, blue), end(&mut a, red)), ((0b1111111, 7), was));
        assert_eq!(singles(&a), xos);
    }
}

/// T-7006: arrival-side scissors on the outer tracks (slots 0 and 3) past a 2-to-4 widening fan are found by the
/// shared `throat_walk` finder, mated when one leg is deleted, and stay isolated from a nearer single on slots 1 and 2.
#[test]
fn t7006_scissors_on_the_outer_tracks_past_a_fan() {
    super::plats_tests::a_seven_track_throat_keeps_every_way();
    two_lines_past_a_seven_track_fan(true, true);
    two_lines_past_a_seven_track_fan(true, false);
    two_lines_past_a_seven_track_fan(false, true);
    use crate::track::net::path_edge;
    use crate::track::wasm::test_util::at_node;

    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(250.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let joint = node_near(&a, 250.0);
    assert_eq!(a.add_route(&[at_node(&a, joint), free(1250.0, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());

    let stub = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
        .expect("2-track stub");
    let trunk = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4)
        .expect("4-track trunk");

    assert_eq!(a.add_station(3, stub, 140.0, 0.0, 160, "E".into()), 0, "{}", a.issues());
    let es = node_near(&a, 140.0);
    assert_eq!(a.add_station(3, trunk, 1100.0, 0.0, 160, "W".into()), 0, "{}", a.issues());
    let w = node_near(&a, 1100.0);

    // Outer scissors joining trunk slots 0 and 3, placed at x=380..460 to leave room nearer E for part 3.
    let before_xo1 = a.w.net.edge_count() as u32;
    a.set_route_join(&[380.0, 6.0, 460.0, -6.0]);
    assert_eq!(a.add_route(&[on(trunk, 380.0, 0.0), on(trunk, 460.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let xo1 = (before_xo1..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
        .expect("first outer scissors leg");
    let (n1, n2) = (a.w.net.edge_a[xo1 as usize], a.w.net.edge_b[xo1 as usize]);
    let before_xo2 = a.w.net.edge_count() as u32;
    a.set_route_join(&[380.0, -6.0, 460.0, 6.0]);
    assert_eq!(a.add_route(&[at_node(&a, n1), at_node(&a, n2)].concat(), &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
    let xo2 = (before_xo2..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
        .expect("second outer scissors leg");

    let leg_slots = |a: &TrackApi, xo: u32| -> [usize; 2] {
        let mut slots = [0, 1].map(|w| {
            a.w.net
                .linked_ends(xo << 1 | w, 0)
                .into_iter()
                .find(|&(c, _)| a.w.net.edge_tracks[(c >> 1) as usize] == 4)
                .expect("leg end linked to 4-track piece")
                .1
        });
        slots.sort_unstable();
        slots
    };
    assert_eq!(leg_slots(&a, xo1), [0, 3], "xo1 must join trunk slots 0 and 3");
    assert_eq!(leg_slots(&a, xo2), [0, 3], "xo2 must join trunk slots 0 and 3");
    // Lay a turnback crossover near W on the same outer pair (slots 0, 3) and make the mid trunk directional
    // so both runs use opposite tracks of the outer scissors pair (0, 3).
    let trunk_w = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4)
        .max_by(|&p, &q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize]))
        .expect("4-track piece to W");
    a.set_route_join(&[920.0, 6.0, 980.0, -6.0]);
    assert_eq!(a.add_route(&[on(trunk_w, 920.0, 0.0), on(trunk_w, 980.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[920.0, -6.0, 980.0, 6.0]);
    let (wn1, wn2) = (node_near(&a, 920.0), node_near(&a, 980.0));
    assert_eq!(a.add_route(&[at_node(&a, wn1), at_node(&a, wn2)].concat(), &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
    let mid_trunk = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4 && a.w.net.edge_len[e as usize] > 400.0)
        .expect("mid 4-track trunk");
    assert_eq!(a.set_tracks_way(&[mid_trunk, mid_trunk, mid_trunk, mid_trunk], &[0, 1, 2, 3], &[2, 2, 1, 1]), 0, "{}", a.issues());

    let check_outer = |a: &TrackApi, l: u32, legs: [u32; 2]| -> u32 {
        assert!(!a.line_broken(l));
        let used_edges: Vec<u32> = a.w.net.line_path(l).iter().chain(a.w.net.back_path(l).iter().flatten())
            .map(|&p| path_edge(p))
            .collect();
        let used_leg = legs.into_iter().find(|e| used_edges.contains(e)).expect("line must run one outer scissors leg");
        let unused_leg = legs.into_iter().find(|e| !used_edges.contains(e)).expect("other outer scissors leg unused");
        assert_ne!(used_leg, unused_leg);

        let alts = a.terminal_alt_ends(l);
        let alt = alts.iter().find(|x| x.station == es).expect("E must be in terminal_alt_ends");
        assert!(alt.rows.iter().any(|row| row[0] as u32 == unused_leg), "alt rows must include unused leg {unused_leg}: {:?}", alt.rows);
        let trunk_slots: Vec<usize> = alt
            .rows
            .iter()
            .filter_map(|row| {
                let pe = row[0] as u32;
                if !a.w.net.edge_ok(pe) || a.w.net.edge_tracks[pe as usize] != 4 {
                    return None;
                }
                Some(row[1] as usize)
            })
            .collect();
        assert!(!trunk_slots.is_empty(), "alt rows must include 4-track trunk rows: {:?}", alt.rows);
        assert!(trunk_slots.iter().all(|&s| s == 0 || s == 3), "alt trunk rows must be on slot 0 or 3 only: {trunk_slots:?}");

        let found = a.w.net.line_crossovers(l);
        assert!(legs.iter().all(|x| found.contains(x)), "the line must take both legs {legs:?}: {found:?}");
        assert_eq!(picture_line_platforms(a, es, l), 2);
        unused_leg
    };

    // Part 1: Terminal on at E, line W-E runs outer scissors and turns on both platforms.
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    if a.w.net.line_runs(l)[1].last().is_some_and(|s| s.place != Some(0)) {
        assert_eq!(a.platform_stop(l, w, 0, 0), 0, "{}", a.issues());
    }
    a.w.settle_owed();
    let unused_leg = check_outer(&a, l, [xo1, xo2]);
    let kept_leg = if unused_leg == xo1 { xo2 } else { xo1 };

    // Part 2: delete the unused leg, toggle Terminal off and on -> lays exactly one new leg mating kept_leg on (0, 3).
    assert_eq!(a.delete_edge(unused_leg), 0, "{}", a.issues());
    let singles_before = singles(&a);
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, false), 0, "{}", a.issues());
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    let added: Vec<u32> = singles(&a).into_iter().filter(|s| !singles_before.contains(s)).collect();
    assert_eq!(added.len(), 1, "expected exactly 1 new mate leg, got {added:?}");
    let mate_leg = added[0];
    assert_eq!(leg_slots(&a, mate_leg), [0, 3], "mated leg must join trunk slots 0 and 3");
    a.w.settle_owed();
    let _ = check_outer(&a, l, [kept_leg, mate_leg]);

    // Part 3: lay a single on trunk slots 1 and 2 nearer E's platform (x=270..330).
    let approach = (0..a.w.net.edge_count() as u32)
        .find(|&e| {
            a.w.net.edge_ok(e)
                && a.w.net.edge_tracks[e as usize] == 4
                && (a.w.net.edge_a[e as usize] == joint || a.w.net.edge_b[e as usize] == joint)
        })
        .expect("4-track approach piece from fan");
    let before_inner = a.w.net.edge_count() as u32;
    a.set_route_join(&[270.0, 2.0, 330.0, -2.0]);
    assert_eq!(a.add_route(&[on(approach, 270.0, 0.0), on(approach, 330.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
    let inner_xo = (before_inner..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
        .expect("inner single on slots 1 and 2");
    assert_eq!(leg_slots(&a, inner_xo), [1, 2], "inner single must join trunk slots 1 and 2");

    let found = a.w.net.line_crossovers(l);
    assert!(!found.contains(&inner_xo), "the line must ignore the inner single {inner_xo}: {found:?}");
    a.w.settle_owed();
    let _ = check_outer(&a, l, [kept_leg, mate_leg]);

    t6973_scissors_past_a_fan_turn_on_both_platforms();
    seven_platforms_off_a_double_share_an_x();
    two_lines_share_a_crossover_on_a_double();
    a_shared_crossover_goes_with_the_line_that_needed_it();
    a_free_pair_gets_its_way_out(true);
    a_free_pair_gets_its_way_out(false);
    second_laying_keeps_both_platforms();
}

/// A turn past the Terminal works before laying. Removing the spare beside the platforms
/// must keep both ways over the new crossover on the double.
fn second_laying_keeps_both_platforms() {
    use crate::track::wasm::test_util::{at_node, draw_xo};
    let (mut a, [es, w, _]) = double_into(8);
    let end = node_near(&a, 0.0);
    assert_eq!(a.add_route(&[at_node(&a, end), free(-2000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    draw_xo(&mut a, -1400.0, 2.0, -1320.0, -2.0);
    draw_xo(&mut a, 2100.0, 2.0, 2180.0, -2.0);
    let before = singles(&a).len();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    a.w.settle_owed();
    assert_eq!(a.w.svc.lines[l as usize].ends[0].places(), 2);
    assert_eq!(singles(&a).len(), before + 1);
}

/// A double widening into `tracks` platform tracks at E, a Terminal with its platforms on islands, and W on the double: E, W,
/// and where the tracks widen.
fn double_into(tracks: u8) -> (TrackApi, [u32; 3]) {
    use crate::track::wasm::test_util::at_node;
    let mut a = api();
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[free(2500.0, 0.0), free(500.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let joint = node_near(&a, 500.0);
    assert_eq!(a.add_route(&[at_node(&a, joint), free(0.0, 0.0)].concat(), &[], tracks, false), 0, "{}", a.issues());
    let piece = |a: &TrackApi, n: u8| (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == n).expect("piece");
    let (fan, island) = (piece(&a, tracks), crate::track::wasm::stations::TEMPLATE_ISLAND);
    assert_eq!(a.add_station_as(3, fan, 200.0, 0.0, 160, "E".into(), island, tracks, 200.0, 0.0), 0, "{}", a.issues());
    let double = piece(&a, 2);
    assert_eq!(a.add_station(3, double, 2300.0, 0.0, 160, "W".into()), 0, "{}", a.issues());
    let (es, w) = (node_near(&a, 200.0), node_near(&a, 2300.0));
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    (a, [es, w, joint])
}

/// T-7911: two lines ending on eight platforms off a double, four tracks each way, with nothing drawn. One crossover on the double serves the pair
/// the first line gets and another pair for the second line; the first platform that needs the other direction gets it laid
/// across, and from then on every platform works and no click lays anything.
fn two_lines_share_a_crossover_on_a_double() {
    let (mut a, [es, w, joint]) = double_into(8);
    let at_e = |a: &TrackApi| -> Vec<[u32; 2]> {
        let n = &a.w.net;
        singles(a).into_iter().filter_map(|x| n.crossover_stretch(x)).map(|st| st.nodes).filter(|st| st.iter().all(|&v| n.node_x[v as usize] < 1500.0)).collect()
    };
    let end = |a: &TrackApi, l: u32| *a.w.net.line_runs(l)[0].last().unwrap();
    let mut line = |a: &mut TrackApi, name: &str| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, name.into()), 0, "{}", a.issues());
        a.w.settle_owed();
        assert_eq!((end(a, l).keys().count_ones(), a.w.svc.lines[l as usize].ends[0].places()), (2, 2), "{name}");
        l
    };
    let red = line(&mut a, "Red");
    let first = at_e(&a);
    assert_eq!(first.len(), 1, "one crossover, on the double");
    assert!(first[0].iter().all(|&v| a.w.net.node_x[v as usize] > a.w.net.node_x[joint as usize]));
    let (reds, blue) = (end(&a, red).keys(), line(&mut a, "Blue"));
    assert_eq!((end(&a, blue).keys() & reds, at_e(&a)), (0, first.clone()), "two free platforms, and nothing laid");
    let mut laid = vec![];
    for key in 0..8 {
        if !end(&a, blue).lights(key) {
            let was = at_e(&a).len();
            assert_eq!(a.platform_stop(blue, es, end(&a, blue).side as u32, key as u32), 0, "{}", a.issues());
            laid.push(at_e(&a).len() - was);
        }
    }
    a.w.settle_owed();
    assert_eq!(laid, [1, 0, 0, 0, 0, 0], "the first of the four tracks the other way lays the rest of the X");
    assert_eq!(at_e(&a), [first[0]; 2], "across the first one");
    let turn = &a.w.svc.lines[blue as usize].ends[0];
    assert_eq!((turn.places(), turn.why, end(&a, red).keys()), (8, None, reds));
}

/// T-8352, docs/track-and-service.md "Blueprint, trains and running costs": a crossover two lines use belongs to the edit that laid
/// it, though it was built as the second line's Edit stops closed: the undo of the second line leaves it built and paid, the undo of the first pays it back.
fn a_shared_crossover_goes_with_the_line_that_needed_it() {
    let (mut a, [es, w, _]) = double_into(8);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (start, cash) = (a.save(), a.cash());
    let lines = ["Red", "Blue"].map(|name| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, name.into()), 0, "{}", a.issues());
        l
    });
    let planned: Vec<u32> = singles(&a).into_iter().filter(|&x| a.w.net.is_blueprint_turnback(x)).collect();
    assert!(planned.iter().any(|x| lines.iter().all(|&l| a.w.net.line_crossovers(l).contains(x))), "one is shared: {planned:?}");
    let fin = a.finalize_line_crossovers(lines[1]);
    assert!(fin[0] > 0.0 && fin[1] > 0.0, "{fin:?}");
    let all = (a.save(), a.cash());
    let built = |a: &TrackApi| singles(a).into_iter().filter(|&x| a.w.net.edge_built[x as usize]).collect::<Vec<_>>();
    let stand = built(&a);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!((built(&a), a.line_broken(lines[0])), (stand, false));
    assert!((a.cash() - all.1).abs() < 1e-6, "still paid");
    // the trains stay bought
    let states = [(start, all.1 + fin[1]), (a.save(), a.cash()), all];
    assert!(states[0].1 <= cash);
    for (step, i) in [(false, 0), (true, 1), (true, 2), (false, 1), (false, 0)] {
        assert_eq!(if step { a.redo() } else { a.undo() }, 0, "{}", a.issues());
        assert!((a.cash() - states[i].1).abs() < 1e-6 && a.save() == states[i].0, "state {i}");
    }
}

/// T-7911: a fan whose only crossovers stand beside the first line's platforms, on the middle tracks. Trains get into the
/// four on one side of them and not out again: a second line ends on a free pair there, and gets the one crossover it lacks.
/// With automatic crossovers off it shares the first line's platforms.
fn a_free_pair_gets_its_way_out(auto: bool) {
    let (mut a, [es, w, _]) = double_into(8);
    for y in [-2.0, 2.0] {
        crate::track::wasm::test_util::draw_xo(&mut a, 290.0, y, 370.0, -y);
    }
    let mut line = |a: &mut TrackApi, name: &str| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, name.into()), 0, "{}", a.issues());
        a.w.settle_owed();
        (a.w.net.line_runs(l)[0].last().unwrap().keys(), a.w.svc.lines[l as usize].ends[0].places(), singles(a).len())
    };
    let red = line(&mut a, "Red");
    if !auto {
        crate::track::wasm::test_util::auto_off(&mut a);
    }
    let blue = line(&mut a, "Blue");
    assert_eq!((red.0.count_ones(), red.1, blue.0.count_ones(), blue.1), (2, 2, 2, 2), "{red:?} {blue:?}");
    assert_eq!((red.0 & blue.0 == 0, blue.2 - red.2), (auto, usize::from(auto)), "{red:?} {blue:?}");
}

/// T-7911: a double widening into seven platform tracks. One X on the double gives every platform a way in and out;
/// without its leg the line doesn't run, only the platforms that need that leg lack a way.
fn seven_platforms_off_a_double_share_an_x() {
    use crate::track::net::{path_edge, AltWay, View};
    use crate::track::wasm::test_util::draw_xo;

    let (mut a, [es, w, joint]) = double_into(7);
    draw_xo(&mut a, 560.0, -2.0, 620.0, 2.0);
    draw_xo(&mut a, 560.0, 2.0, 620.0, -2.0);
    let x_legs = singles(&a);
    assert_eq!(x_legs.len(), 2, "an X on the double");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    a.w.settle_owed();

    let e = a.w.net.home_of(es).unwrap().0;
    let tracks: Vec<_> = a.w.net.piece_tracks(e).collect();
    assert_eq!((0..7).filter(|&s| a.w.net.slot_has_platform(es, e, s, false)).count(), 7);
    let over = |a: &TrackApi, way: &AltWay| -> Vec<u32> {
        way.entries.iter().map(|&p| path_edge(p)).filter(|&x| a.w.net.crossover(x).is_some()).collect()
    };
    let ways = |a: &TrackApi| a.w.net.turn_ways(es, &tracks, a.w.net.stored_paths(l), View::Planned);
    let before = ways(&a);
    let crossed: Vec<[Vec<u32>; 2]> = before.iter().map(|w| w.each_ref().map(|w| over(&a, w.as_ref().expect("a way")))).collect();
    let route: Vec<u32> = a.w.net.stored_paths(l).concat().iter().map(|&p| path_edge(p)).collect();
    let spare = x_legs.iter().copied().find(|x| !route.contains(x)).expect("the line runs over one leg");
    // Tracks that meet the line's own track of the double join its run before the X; the others cross by the spare leg.
    let across = crossed.iter().filter(|c| c.concat() == [spare]).count();
    assert!((3..=4).contains(&across) && crossed.iter().all(|c| c.concat().is_empty() || c.concat() == [spare]), "spare {spare}: {crossed:?}");
    let end = &a.w.svc.lines[l as usize].ends[0];
    assert_eq!((end.places(), end.why), (2, None), "the second platform, as before");

    assert_eq!(a.delete_edge(spare), 0, "{}", a.issues());
    for (way, c) in ways(&a).iter().zip(&crossed) {
        assert_eq!(way.each_ref().map(Option::is_some), c.each_ref().map(|c| !c.contains(&spare)), "{crossed:?}");
    }
    assert_eq!(a.undo(), 0, "{}", a.issues());

    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.w.settle_owed();
    let running = |a: &TrackApi| a.w.net.turn_ways(es, &tracks, a.w.net.stored_paths(l), View::AsBuilt);
    let built = running(&a);
    assert!(built.iter().flatten().all(Option::is_some), "{built:?}");

    // Every platform lit: with a track beside the one they arrive on not built, the others stay.
    let mut d = a.w.net.line_data(l).unwrap();
    let last = d.circuit.runs()[0].len() - 1;
    let all = a.w.net.station_places(es).into_iter().fold(0, |keys, p| keys | 1u16 << p);
    d.circuit.change_stop(0, last, |s| s.light(all));
    assert_eq!(a.run(crate::track::world::Op::Line { id: l, data: Some(d) }), 0, "{}", a.issues());
    a.w.settle_owed();
    let used = a.w.net.edge_recs[e as usize].slot_of(crate::track::net::path_key(*a.w.net.line_path(l).last().unwrap())).unwrap() as usize;
    let pair = if used == 0 { 1 } else { used - 1 };
    let places = |a: &TrackApi| crate::track::service::build_line(&a.w.net, l).ends[0].places();
    assert_eq!(places(&a), 7);
    a.w.net.edge_recs[e as usize].recs_mut()[pair].planned = true;
    assert_eq!(places(&a), 6);
    a.w.net.edge_recs[e as usize].recs_mut()[pair].planned = false;

    // An unbuilt station on the joint before the X, as an old save can hold one, doesn't stop a running line's ways.
    crate::track::tests::set_old_station(&mut a.w, joint, crate::track::tests::old_station(40, "Mid", false, 0));
    assert!(a.w.net.is_station(joint) && !a.w.net.station_built(joint));
    assert_eq!(running(&a), built);

    // Trains turning on two at W too: the track they arrive on is the limit, not the stations.
    assert_eq!(a.set_station_upgrade(&[w], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    crate::track::wasm::test_util::light_all_ends(&mut a);
    a.w.settle_owed();
    assert_eq!([0, 1].map(|r| a.w.svc.lines[l as usize].ends[r].places()), [7, 2]);
    let [headway_s, kind] = a.line_held(l)[super::service::HELD_LIMIT..][..2] else { unreachable!() };
    assert!(kind == 0.0 && headway_s > 120.0, "a stretch of track, slower than W's two platforms: {headway_s} s, kind {kind}");
}

/// T-8090: a crossover drawn where the track changes kind has to fit the slower kind, which it is laid as.
pub(super) fn t8090_a_drawn_crossover_fits_the_kind_it_is_laid_as() {
    use crate::track::params::TRACK_PITCH_M;
    use crate::track::throat::min_radius_s_len;
    use TrackKind::{HighSpeed, Regular};
    let least = |kind: TrackKind| min_radius_s_len(TRACK_PITCH_M, kind.spec().min_radius);
    let between = (least(Regular) + least(HighSpeed)) * 0.5;
    for (west, east, len, laid) in [
        (Regular, HighSpeed, between, Some(Regular)),
        (HighSpeed, Regular, between, Some(Regular)),
        (HighSpeed, HighSpeed, between, None),
        (HighSpeed, HighSpeed, least(HighSpeed) + 1.0, Some(HighSpeed)),
        (Regular, HighSpeed, least(Regular) - 1.0, None),
    ] {
        let what = format!("{west:?} to {east:?}, {len:.1} m");
        let mut a = double_road(false, &[]);
        let e = piece_on(&a, [2000.0, 0.0]);
        assert_eq!(a.add_point(e, 2000.0, 0.0), 0, "{}", a.issues());
        for (x, kind) in [(1000.0, west), (3000.0, east)] {
            let e = piece_on(&a, [x, 0.0]);
            if a.w.net.edge_kind[e as usize] != kind {
                assert_eq!(a.set_edges_kind(&[e], if kind == HighSpeed { 2 } else { 1 }, &[]), 0, "{what}: {}", a.issues());
            }
        }
        let [(from, p), (to, q)] = [(-0.5, 0), (0.5, 1)].map(|(k, slot)| pick_at(&a, [2000.0 + k * len, 0.0], slot));
        a.set_route_pick(&[p, q].concat());
        let refused = a.add_route(&[from, to].concat(), &[], 1, false) != 0;
        let Some(laid) = laid else {
            assert!(refused && matches!(a.issues[..], [Issue::NoRoomForCrossover { .. }]), "{what}: {}", a.issues());
            continue;
        };
        assert!(!refused, "{what}: {}", a.issues());
        let net = &a.w.net;
        let single = a.route_pieces[0];
        assert_eq!((net.edge_tracks[single as usize], net.edge_kind[single as usize]), (1, laid), "{what}");
        // The circle through three points of the rail on each of its two curves.
        let (key, half) = (net.edge_recs[single as usize].recs()[0].key, net.edge_len[single as usize] * 0.5);
        for from in [0.0, half] {
            let [a, b, c] = [0.0, 0.5, 1.0].map(|f| net.track_pos_at(single, key, from + f * half));
            let gap = |p: (f64, f64, f64), q: (f64, f64, f64)| (p.0 - q.0).hypot(p.1 - q.1);
            let area = ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs() * 0.5;
            let radius = gap(a, b) * gap(b, c) * gap(a, c) / (4.0 * area);
            assert!(radius >= laid.spec().min_radius && radius < 2.0 * laid.spec().min_radius, "{what}: {radius} m");
        }
        if laid == HighSpeed {
            let hosts: Vec<_> = net.crossover(single).unwrap().chain.iter().map(|s| s.piece).collect();
            assert_eq!(a.set_edges_kind(&[single], 1, &[]), 0, "{}", a.issues());
            assert_eq!(a.w.net.edge_kind[single as usize], Regular);
            // A forbidden target gives the omitted crossover a different reason from both hosts.
            let plan = a.plan_edges(&hosts, None, Some(TrackKind::StreetTram), &Default::default(), false, &[]);
            assert_eq!(plan.refused.len(), hosts.len());
            assert!(matches!(plan.issues[..], [Issue::KeepsKind { kind: HighSpeed, .. }]), "{:?}", plan.issues);
            assert_eq!(a.set_edges_kind(&hosts, 2, &[]), 0, "{}", a.issues());
            assert_eq!(a.w.net.edge_kind[single as usize], HighSpeed);
        }
    }
}
