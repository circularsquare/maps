//! T-5420: a line's crossovers (`turns.rs`) paid for on finalizing, and laid loading a save from before them.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::wasm::test_util::{api_rich as api, draw_xo, edge_at, free, scenes};

fn node_near(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize]);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}

fn singles(a: &TrackApi) -> Vec<u32> {
    let net = &a.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect()
}

/// A double (0, 0) to (4000, 0) with stations W at 800 and E at 3200.
fn double(auto: bool) -> (TrackApi, u32, u32) {
    let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
    a.set_auto_crossovers(auto);
    (a, stations[0], stations[1])
}

fn add_line(a: &mut TrackApi, l: u32, w: u32, es: u32) {
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
}

/// `double` with line `l` between W and E; without `auto`, as a save from before full cycles holds it (T-5414: no
/// crossover, so not running).
fn double_line(auto: bool, l: u32) -> (TrackApi, u32, u32) {
    let (mut a, w, es) = double(auto);
    if auto {
        add_line(&mut a, l, w, es);
    } else {
        crate::track::wasm::mend::mend_tests::old_line(&mut a, l, &[w, es]);
    }
    (a, w, es)
}

/// Finding 3: `finalize_line_crossovers` on built track short of cash builds nothing, reports the unpaid crossovers and
/// keeps the edit; with the cash, builds and charges them exactly.
#[test]
fn t5420_finalize_line_crossovers_low_cash() {
    let mut a = api();
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (w, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
    a.set_cash(0.001);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 0, 0, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let xs = singles(&a);
    assert!(!xs.is_empty(), "the line's turnbacks laid");
    assert!(xs.iter().all(|&s| !a.w.net.edge_built[s as usize]), "blueprint while its stops are edited");

    let short = a.finalize_line_crossovers(l);
    assert_eq!(short[0], 0.0, "short of cash builds nothing: {short:?}");
    assert_eq!(short[2], xs.len() as f64, "every crossover unpaid: {short:?}");
    assert!(short[3] > 0.0, "their cost reported: {short:?}");
    assert!(xs.iter().all(|&s| !a.w.net.edge_built[s as usize]), "left in blueprint");
    assert_eq!(a.w.net.line_stops(l), &[w, es], "the edit stands");

    a.set_cash(1e6);
    let paid = a.finalize_line_crossovers(l);
    assert_eq!(paid[0], xs.len() as f64, "built: {paid:?}");
    assert!(paid[1] > 0.0 && (a.cash() - (1e6 - paid[1])).abs() < 1e-6, "charged exactly: {paid:?}");
    assert!(xs.iter().all(|&s| a.w.net.edge_built[s as usize]), "built");
}

/// Finding 3: a save from before full cycles (`OLD_CYCLES`) loads with its lines' turnbacks laid built and
/// free, and nothing else; the same network saved at the current level loads as it was.
#[test]
fn t5420_old_save_lays_free_built_turnbacks_only() {
    let (mut a, _, _) = double_line(false, 0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(singles(&a).is_empty(), "made without crossovers");
    let bytes = a.save();

    let mut cur = api();
    cur.set_load_level(crate::track::save::LEVEL);
    assert!(cur.load(&bytes));
    assert!(singles(&cur).is_empty(), "a current save lays nothing at load");

    let mut b = api();
    b.set_cash(0.0);
    b.set_load_level(crate::track::save::OLD_CYCLES);
    assert!(b.load(&bytes));
    assert_eq!(b.cash(), 0.0, "free");
    let xs = singles(&b);
    assert_eq!(xs.len(), 2, "a turnback at each end: {xs:?}");
    assert!(xs.iter().all(|&s| b.w.net.edge_built[s as usize]), "built");
    let mid_x = |s: u32| (b.w.net.node_x[b.w.net.edge_a[s as usize] as usize] + b.w.net.node_x[b.w.net.edge_b[s as usize] as usize]) * 0.5;
    for end in [800.0, 3200.0] {
        let near = xs.iter().filter(|&&s| (mid_x(s) - end).abs() < crate::track::throat::THROAT_MAX_M).count();
        assert_eq!(near, 1, "one turnback in the throat at {end}, none mid-run: {:?}", xs.iter().map(|&s| mid_x(s)).collect::<Vec<_>>());
    }
    assert!(!b.line_broken(0) && b.runs_join(0), "the line runs over them");
}

// ---- T-5415 Stage 2 (notes/T-5415.md section 6, T-5415b tests 1-9) ----

fn on(e: u32, x: f64, y: f64) -> [f64; 5] {
    [2.0, e as f64, x, y, 0.0]
}

fn mid_x(a: &TrackApi, s: u32) -> f64 {
    let n = &a.w.net;
    (n.node_x[n.edge_a[s as usize] as usize] + n.node_x[n.edge_b[s as usize] as usize]) * 0.5
}

fn junction_turnback(far_gap: f64, forks: bool) -> (TrackApi, u32, u32) {
    use crate::track::wasm::test_util::at_node;
    use super::draw::TEMPLATE_ISLAND;

    let mut a = api();
    a.set_auto_crossovers(false);
    let x = 3100.0 + far_gap;
    assert_eq!(a.add_route(&[free(2880.0, 0.0), free(x, 0.0)].concat(), &[], 4, false), 0, "{}", a.issues());
    let quad = a.route_pieces[0];
    let near = a.w.net.edge_a[quad as usize];
    let far = a.route_end();
    assert_eq!(a.add_station_as(3, quad, 3000.0, 0.0, 200, "B".into(), TEMPLATE_ISLAND, 2, 3000.0, 0.0), 0, "{}", a.issues());
    let extend = |a: &mut TrackApi, n, p, y, tracks| {
        assert_eq!(a.add_route(&[at_node(a, n), free(p, y)].concat(), &[], tracks, false), 0, "{n} to ({p},{y}): {}", a.issues());
        a.route_end()
    };
    let len = a.w.net.edge_len[quad as usize];
    a.set_route_pick(&[quad as f64, 1.0, 0.0, 2.0, -1.0, -1.0, f64::NAN, -1.0]);
    extend(&mut a, near, 0.0, 0.0, 2);
    let approach = a.route_pieces[0];
    a.set_route_pick(&[quad as f64, 1.0, len, 2.0, -1.0, -1.0, f64::NAN, -1.0]);
    // The short double leaves only the site before the narrowing.
    let joint = extend(&mut a, far, x + if forks { 129.0 } else { 20.0 }, 0.0, 2);
    extend(&mut a, joint, 6000.0, 0.0, 2);
    let onward = a.route_pieces[0];
    for y in [-700.0, 700.0] {
        extend(&mut a, near, 900.0, y, 1);
        if forks {
            extend(&mut a, far, 5100.0, y, 1);
        }
    }
    if forks {
        // Shihoro's old Auto connections let both singles meet all four tracks.
        let net = &a.w.net;
        let mut conns = net.conns_at(far).to_vec();
        let mut ops = vec![];
        for &c in net.node_ports[far as usize].ends() {
            let e = c >> 1;
            if net.edge_tracks[e as usize] != 1 { continue; }
            let mut data = net.edge_data(e).unwrap();
            let w = (c & 1) as usize;
            data.tracks.set_join(w, crate::track::tracks::Join::Auto);
            let id = data.tracks.recs()[0].end[w];
            for r in net.edge_recs[quad as usize].recs() {
                conns.push((id.min(r.end[1]), id.max(r.end[1])));
            }
            ops.push(lay_piece(net, e, data));
        }
        conns.sort_unstable();
        conns.dedup();
        ops.push(Op::Conns { node: far, conns });
        assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
    } else {
        extend(&mut a, joint, 5500.0, 400.0, 2);
    }
    assert_eq!(a.add_station(3, onward, 4800.0, 0.0, 200, "D".into()), 0, "{}", a.issues());
    for (p, name) in [(1500.0, "A"), (2770.0, "C")] {
        assert_eq!(a.add_station(3, approach, p, 0.0, 200, name.into()), 0, "{}", a.issues());
    }

    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (start, end) = (node_near(&a, 1500.0), node_near(&a, 3000.0));
    a.set_auto_crossovers(true);
    add_line(&mut a, 0, start, end);
    assert!(!a.line_broken(0) && a.runs_join(0));
    assert!(no_two_way_double(&a));
    let xs = singles_in(&a, 3100.0, 3550.0);
    assert_eq!(xs.len(), 1, "{xs:?}");
    (a, far, xs[0])
}

#[test]
fn t5951_a_shunt_continues_across_two_single_track_pieces() {
    use crate::track::tests::{edge, node, single, world};

    let mut w = world();
    let [west, switch, joint, next, east] = [-240.0, 0.0, 121.0, 462.0, 1000.0].map(|x| node(&mut w, x, 0.0, 0));
    let approach = edge(&mut w, west, switch, &[], 0).unwrap();
    let first = single(&mut w, switch, joint, &[], 0).unwrap();
    let second = single(&mut w, joint, next, &[], 0).unwrap();
    single(&mut w, next, east, &[], 0).unwrap();
    let net = &w.net;
    let arrival = net.piece_tracks(approach).map(|t| net.track_entry(t, 0)).find(|&p| net.track_of(p).is_some()).unwrap();
    let h = net.shunts_from(arrival).find(|&p| path_edge(p) == first).unwrap();
    let (legs, rem) = net.shunt_walk(h, 240.0, &[], |_| false).unwrap();
    assert_eq!(legs.iter().copied().map(path_edge).collect::<Vec<_>>(), [first, second]);
    assert!((rem - 119.0).abs() < 1e-6);
    let path = [arrival, h, legs[1], net.shunt_back(legs[1]).unwrap(), net.shunt_back(h).unwrap()];
    assert_eq!(net.shunt_span(&path, 3), Some(2));
    assert_eq!(net.shunt_len_at(240.0, &path, 3), Some(rem));
}

#[test]
fn t5951_a_turnback_runs_past_a_junction_beyond_the_crossover() {
    let (a, far, xo) = junction_turnback(42.0, false);
    let net = &a.w.net;
    assert!(mid_x(&a, xo) < net.node_x[far as usize]);
    let back = net.back_path(0).unwrap();
    let stops = net.line_stops(0);
    assert!(net.shunts(net.shunt_m(stops), stops, &back).into_iter().any(|k| {
        let first = k - net.shunt_span(&back, k).unwrap();
        path_edge(back[first - 1]) == xo && back[first..k].iter().any(|&p| net.path_nodes(p).0 == far)
    }), "{back:?}");
}

fn pending_rail_line(a: &TrackApi, stops: &[u32]) -> LineData {
    let mut data = crate::track::tests::line_data(&a.w, stops, 0, Some([4, 2, 0]));
    data.runs = crate::track::runs::autofill(&a.w.net, &data.runs, stops, false, None);
    data
}

#[test]
fn t6705_far_turn_sketch_prices_a_real_turnback() {
    use crate::track::wasm::stubturn_tests::{double, station};
    let mut a = double(9000.0, false);
    let stops = [station(&mut a, 1500.0, "A"), station(&mut a, 4000.0, "E")];
    draw_xo(&mut a, 1300.0, 2.0, 1150.0, -2.0);
    draw_xo(&mut a, 8500.0, -2.0, 8650.0, 2.0);
    let data = pending_rail_line(&a, &stops);
    let inp = CycleInput::of(&a.w.net, 0, &data, false).unwrap();
    let before = a.w.net.route_cycle(&inp.runs()).unwrap();
    let mut laid = Laid::default();
    let mark = laid.mark();
    let after = a.lay_far_end(&inp, &before, false, &mut laid).unwrap();
    assert!(after.cost_s + crate::track::params::XO_TIE_S < before.cost_s);
    assert_eq!(laid.singles.len(), 1);
    assert_eq!(laid.specs.len(), laid.singles.len());
    assert!(laid.specs[0].turn);
    assert!(after.runs.iter().flatten().any(|&p| path_edge(p) == laid.singles[0]));
    a.unlay_to(&mut laid, mark);
    assert_eq!(a.w.net.route_cycle(&inp.runs()).unwrap(), before);
}

#[test]
fn t5951_a_turnback_past_the_platform_steps_past_a_junction() {
    let (a, far, xo) = junction_turnback(20.0, true);
    let net = &a.w.net;
    let x = net.node_x[far as usize];
    assert!((x..x + 129.0).contains(&mid_x(&a, xo)));
    assert!(net.back_path(0).unwrap().iter().any(|&p| path_edge(p) == xo));
}

fn split_beyond_end(approach: bool, room: bool) -> (TrackApi, [u32; 2]) {
    use crate::track::wasm::test_util::{api_no_auto, at_node, ends};
    use crate::track::wasm::stubturn_tests::station;
    let mut a = api_no_auto();
    let join = if room { 3680.0 } else { 6400.0 };
    let start = if approach { 1800.0 } else { 2782.0 };
    assert_eq!(a.add_route(&ends(free(start, 0.0), free(3080.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let west = a.route_end();
    assert_eq!(a.add_route(&ends(free(join, 0.0), free(6680.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let east = node_near(&a, join);
    // Separate bends keep the two singles from merging into one double.
    for sign in [-1.0, 1.0] {
        a.set_route_join(&[3080.0, sign * 2.0, join, sign * 2.0]);
        a.set_route_ways(&[if sign < 0.0 { 1 } else { 2 }]);
        let bend = [(join + 3080.0) / 2.0, sign * 50.0, 400.0, 0.0];
        assert_eq!(a.add_route(&ends(at_node(&a, west), at_node(&a, east)), &bend, 1, false), 0, "{}", a.issues());
    }
    a.set_route_ways(&[]);
    a.set_route_join(&[]);
    let tail = if approach { 0.0 } else { 2600.0 };
    assert_eq!(a.add_route(&ends(at_node(&a, node_near(&a, start)), free(tail, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let first = if approach {
        assert_eq!(a.add_station(3, a.route_pieces[0], 1000.0, 0.0, 120, "A".into()), 0, "{}", a.issues());
        node_near(&a, 1000.0)
    } else {
        station(&mut a, 2862.0, "A")
    };
    let stops = [first, station(&mut a, 3000.0, "E")];
    if approach {
        // A station would also block a wrong-way run from the first fitting piece.
        for x in (2380..=2920).step_by(20) {
            let x = x as f64;
            assert_eq!(a.add_point(edge_at(&a, x), x, 0.0), 0, "{}", a.issues());
        }
    }
    if room { station(&mut a, 3760.0, "D"); }
    draw_xo(&mut a, 6425.0, -2.0, 6575.0, 2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, stops)
}

#[test]
fn t6705_a_crossover_is_laid_along_the_run_past() {
    use crate::track::wasm::stubturn_tests::{cycle, propose};
    for room in [false, true] {
        let (mut a, stops) = split_beyond_end(false, room);
        let base = propose(&a, &stops).unwrap();
        let bare = node_near(&a, 6680.0);
        assert!(base.cycle.runs[1].iter().any(|&p| a.w.net.path_nodes(p).1 == bare));
        let count = singles(&a).len();
        a.set_auto_crossovers(true);
        if room {
            let data = pending_rail_line(&a, &stops);
            let edit = PendingLineEdit::Line { id: 0, data, allow_dup: false };
            let offer = a.plan_crossovers_for_edit_inner(edit).1.unwrap();
            assert!(offer.turns_only());
            assert_eq!(offer.specs.len(), 1);
        }
        add_line(&mut a, 0, stops[0], stops[1]);
        assert!(a.runs_join(0) && !a.line_broken(0));
        assert_eq!(singles(&a).len(), count + usize::from(room));
        let after = cycle(&a, &stops).unwrap();
        if !room {
            assert!(after.runs[1].iter().any(|&p| a.w.net.path_nodes(p).1 == bare));
            continue;
        }
        assert!(after.cost_s + crate::track::params::XO_TIE_S < base.cycle.cost_s);
        let xs = singles_in(&a, 3820.0, 6425.0);
        assert_eq!(xs.len(), 1);
        let net = &a.w.net;
        let back = &after.runs[1];
        assert!(net.shunts(net.shunt_m(&stops), &[stops[1], stops[0]], back).iter()
            .any(|&k| back[..k].iter().any(|&p| path_edge(p) == xs[0])));
        let [x, y] = a.drop_spot(xs[0]);
        assert_eq!(a.drop_auto_crossover(0, x, y), 0, "{}", a.issues());
        assert_eq!(a.set_stops(0, &stops), 0, "{}", a.issues());
        assert!(singles(&a).iter().all(|&s| !a.passes_through(s, [x, y])));
    }
    let (mut a, stops) = split_beyond_end(false, true);
    add_line(&mut a, 0, stops[0], stops[1]);
    let bytes = a.save();
    for (older, auto) in [(false, true), (true, false), (true, true)] {
        let mut b = api();
        if !auto { crate::track::wasm::test_util::auto_off(&mut b); }
        b.set_load_older_update(older);
        assert!(b.load(&bytes));
        assert!(!b.line_broken(0));
        assert_eq!(singles_in(&b, 3820.0, 6425.0).len(), usize::from(older && auto));
        if !older { assert_eq!(a.stored_paths(0), b.stored_paths(0)); }
    }
}

#[test]
fn t6705_a_crossover_is_laid_before_the_stop() {
    let (mut a, stops) = split_beyond_end(true, false);
    a.set_auto_crossovers(true);
    add_line(&mut a, 0, stops[0], stops[1]);
    assert!(a.runs_join(0) && !a.line_broken(0));
    let xs = singles_in(&a, 1560.0, 2380.0);
    assert_eq!(xs.len(), 1);
    let path = a.w.net.line_path(0);
    assert!(path.iter().any(|&p| path_edge(p) == xs[0]));
    assert!(crate::track::wasm::stubturn_tests::wrong_way(&a.w.net, *path.last().unwrap()));
}

#[test]
fn t6390_a_line_turns_back_past_the_platform() {
    let scenes::Straight { mut a, stations } = scenes::straight(2, 6000.0, &[(1500.0, "A"), (2860.0, "C"), (3000.0, "B")]);
    let fork = on(edge_at(&a, 3500.0), 3500.0, 0.0);
    assert_eq!(a.add_route(&[fork, free(5500.0, 900.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.set_auto_crossovers(true);
    add_line(&mut a, 0, stations[0], stations[2]);
    assert!(!a.line_broken(0) && a.runs_join(0), "the line turns back at B");
    let net = &a.w.net;
    let stops = net.line_stops(0);
    let run = net.shunt_m(stops);
    let xs = singles_in(&a, 3000.0, 3500.0);
    assert_eq!(xs.len(), 1, "crossover centres {:?}", singles(&a).iter().map(|&s| mid_x(&a, s)).collect::<Vec<_>>());
    let x = xs[0] as usize;
    for n in [net.edge_a[x], net.edge_b[x]] {
        assert!((3060.0..=3500.0 - run).contains(&net.node_x[n as usize]));
    }
    let back = net.back_path(0).unwrap();
    let reversals = net.shunts(run, &[stations[2], stations[0]], &back);
    assert!(reversals.iter().any(|&k| back[..k].iter().any(|&p| path_edge(p) == xs[0])), "{back:?}");
    assert!(net.line_legacy_ends(0).is_empty());
}

#[test]
fn t6671_a_turnback_past_the_platform_steps_past_a_crossover() {
    let scenes::Straight { mut a, stations } = scenes::straight(2, 6000.0, &[(1500.0, "A"), (2860.0, "C"), (3000.0, "B")]);
    let fork = on(edge_at(&a, 3500.0), 3500.0, 0.0);
    assert_eq!(a.add_route(&[fork, free(5500.0, 900.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    // One-way crossover ~30 m past B's platform end (3060), running westbound (3170 -> 3090): cannot turn the
    // eastbound arrival on the south track and occupies that diagonal on its host, so the walk must step past it.
    let manual = draw_xo(&mut a, 3090.0, -2.0, 3170.0, 2.0);
    assert_eq!(a.set_edge_oneway(manual, 2), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let manual_host = a.w.net.crossover(manual).and_then(|r| r.only_host()).expect("manual crossover host");
    let plain_beyond = edge_at(&a, 3300.0);
    let plain_xs = {
        let n = &a.w.net;
        let (xa, xb) = (n.node_x[n.edge_a[plain_beyond as usize] as usize], n.node_x[n.edge_b[plain_beyond as usize] as usize]);
        (xa.min(xb), xa.max(xb))
    };
    a.set_auto_crossovers(true);
    add_line(&mut a, 0, stations[0], stations[2]);
    assert!(!a.line_broken(0) && a.runs_join(0), "the line turns back at B past the manual crossover");
    let net = &a.w.net;
    let run = net.shunt_m(net.line_stops(0));
    let xs: Vec<u32> = singles_in(&a, 3000.0, 3500.0).into_iter().filter(|&s| s != manual).collect();
    assert_eq!(xs.len(), 1, "crossover centres {:?}", singles(&a).iter().map(|&s| mid_x(&a, s)).collect::<Vec<_>>());
    let x = xs[0];
    assert_ne!(net.crossover(x).and_then(|r| r.only_host()), Some(manual_host), "new S must not sit on the manual crossover's host");
    let (xa, xb) = (net.node_x[net.edge_a[x as usize] as usize], net.node_x[net.edge_b[x as usize] as usize]);
    let (lo, hi) = (xa.min(xb), xa.max(xb));
    assert!(lo >= plain_xs.0 - 1e-6 && hi <= plain_xs.1 + 1e-6, "laid S {lo}..{hi} outside plain piece {plain_xs:?}");
    assert!(lo <= 3060.0 + crate::track::throat::THROAT_MAX_M + 1e-6, "near end {lo} past 450 m from platform end");
    assert!(hi <= 3500.0 - run + 1e-6, "far end {hi} leaves too little room before fork for shunt {run}");
    let back = net.back_path(0).unwrap();
    let reversals = net.shunts(run, &[stations[2], stations[0]], &back);
    assert!(reversals.iter().any(|&k| back[..k].iter().any(|&p| path_edge(p) == x)), "{back:?}");
    assert!(net.line_legacy_ends(0).is_empty());
}

#[test]
fn t6671_node_station_turns_back_past_the_platform() {
    use crate::track::tests::{edge_with, node};
    use crate::track::tracks::Tracks;

    let mut a = api();
    let [west, b_node, east] = [0.0, 3000.0, 6000.0].map(|x| node(&mut a.w, x, 0.0, 0));
    let e_west = edge_with(&mut a.w, west, b_node, &[], 0, Tracks::new(2), false).unwrap();
    edge_with(&mut a.w, b_node, east, &[], 0, Tracks::new(2), false).unwrap();
    assert_eq!(a.add_station(3, e_west, 1500.0, 0.0, 120, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e_west, 2860.0, 0.0, 120, "C".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(1, b_node, 3000.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
    assert!(a.w.net.anchor_of(b_node).is_none(), "B must be a node station, not an anchor");
    let fork = on(edge_at(&a, 3500.0), 3500.0, 0.0);
    assert_eq!(a.add_route(&[fork, free(5500.0, 900.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let start = node_near(&a, 1500.0);
    a.set_auto_crossovers(true);
    add_line(&mut a, 0, start, b_node);
    assert!(!a.line_broken(0) && a.runs_join(0), "the line turns back past node station B");
    let net = &a.w.net;
    let run = net.shunt_m(net.line_stops(0));
    let xs = singles_in(&a, 3000.0, 3500.0);
    assert_eq!(xs.len(), 1, "crossover centres {:?}", singles(&a).iter().map(|&s| mid_x(&a, s)).collect::<Vec<_>>());
    let x = xs[0] as usize;
    for n in [net.edge_a[x], net.edge_b[x]] {
        assert!((3060.0..=3500.0 - run).contains(&net.node_x[n as usize]));
    }
    let back = net.back_path(0).unwrap();
    let reversals = net.shunts(run, &[b_node, start], &back);
    assert!(reversals.iter().any(|&k| back[..k].iter().any(|&p| path_edge(p) == xs[0])), "{back:?}");
    assert!(net.line_legacy_ends(0).is_empty());
}

#[test]
fn t6390_planned_double_turns_at_the_distant_bare_end() {
    use crate::track::tests::{edge_with, node};
    use crate::track::tracks::Tracks;

    let mut a = api();
    let [west, joint, east] = [0.0, 3800.0, 6000.0].map(|x| node(&mut a.w, x, 0.0, 0));
    let main = edge_with(&mut a.w, west, joint, &[], 0, Tracks::new(2), false).unwrap();
    edge_with(&mut a.w, joint, east, &[], 0, Tracks::new(2), false).unwrap();
    for (x, name) in [(1500.0, "A"), (2860.0, "C"), (3000.0, "B")] {
        assert_eq!(a.add_station(3, main, x, 0.0, 120, name.into()), 0, "{}", a.issues());
    }
    let (start, b) = (node_near(&a, 1500.0), node_near(&a, 3000.0));
    a.set_auto_crossovers(true);
    add_line(&mut a, 0, start, b);
    assert!(!a.line_broken(0) && a.runs_join(0));
    let xs = singles_in(&a, 6000.0 - crate::track::throat::THROAT_MAX_M, 6000.0);
    assert_eq!(xs.len(), 1, "crossover centres {:?}", singles(&a).iter().map(|&s| mid_x(&a, s)).collect::<Vec<_>>());
    assert!(singles_in(&a, 3060.0, 3800.0).is_empty());
}

/// An unfaced 200 m platform as in Korea, with the double continuing beyond the line's last stop.
#[test]
fn t6276_a_line_turns_back_at_a_passing_station() {
    let scenes::Straight { mut a, stations } = scenes::straight(2, 6000.0, &[(1500.0, "A"), (4500.0, "C")]);
    // The passing tracks continue past these joints, leaving a turnback on the station piece.
    let e = edge_at(&a, 3000.0);
    let run = crate::track::loops::run_out(&a.w.net, e, a.w.net.edge_kind[e as usize], 4, 2);
    for x in [2900.0 - run, 3100.0 + run] {
        assert_eq!(a.add_point(edge_at(&a, x), x, 0.0), 0, "{}", a.issues());
    }
    let main = edge_at(&a, 3000.0);
    assert_eq!(a.add_station(3, main, 3000.0, 0.0, 200, "B".into()), 0, "{}", a.issues());
    let b = node_near(&a, 3000.0);
    assert_eq!(a.add_passing_tracks(&[b]), 0, "{}", a.issues());
    let net = &a.w.net;
    let e = net.anchor_of(b).unwrap().0 as usize;
    assert_eq!(net.edge_tracks[e], 4);
    assert!(!net.station_faced(b));
    let run = crate::track::loops::run_out(net, e as u32, net.edge_kind[e], 4, 2);
    assert!((net.edge_len[e] - (200.0 + 2.0 * run)).abs() < crate::track::throat::SNAP_SLACK_M, "{}", net.edge_len[e]);
    let cut = net.node_x[net.edge_a[e] as usize].min(net.node_x[net.edge_b[e] as usize]);
    a.set_auto_crossovers(true);
    add_line(&mut a, 0, stations[0], b);
    assert!(!a.line_broken(0) && a.runs_join(0), "the line turns back at B");
    assert!(!singles_in(&a, cut, 2900.0).is_empty(), "turnback between the cut at {cut} and B's platform");
}

#[test]
fn t6313_stub_reaches_the_diverging_platform() {
    use crate::track::tests::{edge, node};
    use crate::track::wasm::test_util::at_node;

    let mut a = api();
    a.set_auto_crossovers(false);
    let [west, fork, east] = [-2000.0, 0.0, 2000.0].map(|x| node(&mut a.w, x, 0.0, 0));
    edge(&mut a.w, west, fork, &[], 0).unwrap();
    edge(&mut a.w, fork, east, &[], 0).unwrap();
    assert_eq!(a.add_route(&[at_node(&a, fork), free(300.0, 100.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let b = a.route_end();
    assert_eq!(a.add_station(1, b, 0.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
    let x = draw_xo(&mut a, -220.0, 2.0, -70.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let net = &a.w.net;
    assert_eq!(net.node_ports[fork as usize].n, 3);
    assert!(net.stub_moves().iter().any(|&(p, q)| {
        (path_edge(p) == x || path_edge(q) == x) && net.stub_w(p, q).is_some_and(|w| w.r == b && w.slow_s == 0.0)
    }), "the crossover serves B even though the other double continues straight");
}

fn junction_turn_scene(branch_tracks: u8) -> (TrackApi, u32, u32, u32) {
    use crate::track::tests::{edge, node};
    use crate::track::wasm::test_util::at_node;

    let mut a = api();
    a.set_auto_crossovers(false);
    let [west, far, joint, fork, east] = [-3000.0, -296.574, 0.0, 356.232, 4000.0].map(|x| node(&mut a.w, x, 0.0, 0));
    for (u, v) in [(west, far), (far, joint), (joint, fork), (fork, east)] {
        edge(&mut a.w, u, v, &[], 0).unwrap();
    }
    // The second fork keeps a far turn from reaching the bare western end.
    for (n, x, tracks) in [(fork, 2500.0, branch_tracks), (far, -2500.0, 2)] {
        assert_eq!(a.add_route(&[at_node(&a, n), free(x, 900.0)].concat(), &[], tracks, false), 0, "{}", a.issues());
    }
    for (x, name) in [(236.232, "B"), (2600.0, "A")] {
        assert_eq!(a.add_station(3, edge_at(&a, x), x, 0.0, 200, name.into()), 0, "{}", a.issues());
    }
    let (b, start) = (node_near(&a, 236.232), node_near(&a, 2600.0));
    let net = &a.w.net;
    let (e, mid) = net.anchor_of(b).unwrap();
    assert!((mid - 236.232).abs() < 0.01 && (net.edge_len[e as usize] - 356.232).abs() < 0.01);
    assert_eq!(net.node_ports[fork as usize].n, 3);
    (a, start, b, fork)
}

/// Without a nearby crossover B runs 2.2 km wrong-way to A's crossover, adding 118 seconds.
#[test]
fn t6313_a_line_turns_back_past_a_junction() {
    let (a, start, b, fork) = junction_turn_scene(2);
    let net = &a.w.net;
    let (e, _) = net.anchor_of(b).unwrap();
    assert!((0..2).all(|s| net.track_on_past_crossover(e, 1, s).is_none()));
    check_junction_turn(a, start, b, fork);
}

#[test]
fn t6604_turn_past_stored_single_branch() {
    let (mut a, start, b, fork) = junction_turn_scene(1);
    // Day 212's conversion stores the same pair as the draw tool, with an Auto end.
    let id = singles(&a)[0];
    let mut d = a.w.net.edge_data(id).unwrap();
    let end = usize::from(d.b == fork);
    d.tracks.recs_mut()[0].join[end] = Join::Auto;
    assert_eq!(a.run(lay_piece(&a.w.net, id, d)), 0, "{}", a.issues());
    let branch = id << 1 | end as u32;
    assert_eq!(a.w.net.end_join(branch), Join::Auto);
    assert_eq!(a.w.net.linked_ends(branch, 0).len(), 1);
    check_junction_turn(a, start, b, fork);
}

fn check_junction_turn(mut a: TrackApi, start: u32, b: u32, fork: u32) {
    use crate::track::throat::THROAT_MAX_M;
    let (_, mid) = a.w.net.anchor_of(b).unwrap();
    a.set_auto_crossovers(true);
    add_line(&mut a, 0, start, b);
    assert!(!a.line_broken(0) && a.runs_join(0));
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let xs = singles_in(&a, 356.232, mid + THROAT_MAX_M);
    assert_eq!(xs.len(), 1);
    let net = &a.w.net;
    let back = net.back_path(0).unwrap();
    let cycle: Vec<_> = net.line_path(0).iter().chain(back.iter()).copied().collect();
    let moves = || cycle.iter().copied().zip(cycle.iter().copied().cycle().skip(1));
    assert!(moves().any(|(p, q)| net.path_nodes(p).1 == b && net.turns_back(p, q)));
    assert!(moves().any(|(p, q)| path_edge(q) == xs[0] && net.stub_w(p, q).is_some_and(|w| w.r == b && w.slow_s == 0.0)));
    let (p, q) = moves().find(|&(p, q)| net.path_nodes(p).1 == fork && net.stub_moves().contains(&(p, q))).unwrap();
    let distance: f64 = [p, q].map(|entry| {
        let (lo, hi, _) = net.d_window(net.entry_d(entry).unwrap());
        hi - lo
    }).iter().sum();
    assert!(distance <= THROAT_MAX_M);
    assert_throat_resources(&a, [path_edge(p), path_edge(q)]);
    assert_eq!(a.check_invariants_lines(&[0]), "");
}

#[test]
fn t6323_a_line_turns_back_past_short_passing_tracks() {
    use crate::track::throat::{SNAP_SLACK_M, THROAT_MAX_M};

    let scenes::Straight { mut a, stations } = scenes::straight(2, 6000.0, &[(1500.0, "A"), (4500.0, "C")]);
    let main = edge_at(&a, 3000.0);
    assert_eq!(a.add_station(3, main, 3000.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
    let b = node_near(&a, 3000.0);
    assert_eq!(a.add_passing_tracks(&[b]), 0, "{}", a.issues());
    assert_eq!(a.set_station_props(b, 240, "B".into()), 0, "{}", a.issues());
    let net = &a.w.net;
    let (piece, mid) = net.anchor_of(b).unwrap();
    let e = piece as usize;
    assert_eq!(net.edge_tracks[e], 4);
    assert!(!net.station_faced(b));
    for distance in [mid, net.edge_len[e] - mid] {
        assert!((distance - net.platform_len(b) as f64 / 2.0 - 20.0).abs() < SNAP_SLACK_M);
    }
    let [west, east] = [net.edge_a[e], net.edge_b[e]].map(|n| net.node_x[n as usize]);
    let cut = west.min(east);
    assert!(singles(&a).is_empty());
    a.set_auto_crossovers(true);
    add_line(&mut a, 0, stations[0], b);
    assert!(!a.line_broken(0) && a.runs_join(0), "the line turns back at B");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let net = &a.w.net;
    let back = net.back_path(0).unwrap();
    let cycle: Vec<_> = net.line_path(0).iter().chain(back.iter()).copied().collect();
    let moves = || cycle.iter().copied().zip(cycle.iter().copied().cycle().skip(1));
    let centres = || singles(&a).iter().map(|&s| mid_x(&a, s)).collect::<Vec<_>>();
    assert!(moves().any(|(p, q)| net.path_nodes(p).1 == b && net.turns_back(p, q)),
        "no turn at B on {cycle:?}, cut {cut}, crossover centres {:?}", centres());
    let xs = singles_in(&a, cut - THROAT_MAX_M, cut);
    assert_eq!(xs.len(), 1, "cut {cut}, crossover centres {:?}", centres());
    assert!(singles_in(&a, cut, west.max(east)).is_empty());
    let x = xs[0];
    assert!(net.crossover(x).unwrap().chain.iter().all(|&(h, _)| net.edge_tracks[h as usize] == 2));
    assert!(moves().any(|(p, q)| (path_edge(p) == x || path_edge(q) == x) && net.stub_w(p, q).is_some_and(|w| w.r == b)));
    let (p, q) = moves().find(|&(p, q)| {
        net.node_x[net.path_nodes(p).1 as usize] == cut && net.stub_moves().contains(&(p, q))
    }).expect("the stub crosses the merge");
    let pieces = [path_edge(p), path_edge(q)];
    assert!(pieces.contains(&net.anchor_of(b).unwrap().0));
    assert!(pieces.iter().any(|&e| net.edge_tracks[e as usize] == 2));
    assert_throat_resources(&a, pieces);
    assert_eq!(a.check_invariants_lines(&[0]), "");
}

fn assert_throat_resources(a: &TrackApi, pieces: [u32; 2]) {
    use crate::track::capacity::ResKind;
    let net = &a.w.net;
    let cap = &a.w.svc.cap;
    for piece in pieces {
        let mut hits = (0..cap.res.len()).filter(|&r| cap.track_edges(net, r).contains(&piece)).peekable();
        assert!(hits.peek().is_some(), "no resource for piece {piece}");
        assert!(hits.all(|r| cap.res[r].kind != ResKind::SingleTrack));
    }
}

/// The crossovers whose middle lies within `lo..hi`.
fn singles_in(a: &TrackApi, lo: f64, hi: f64) -> Vec<u32> {
    singles(a).into_iter().filter(|&s| (lo..hi).contains(&mid_x(a, s))).collect()
}

/// No piece of 2+ tracks has a track set two-way (Option B turns never flip one).
fn no_two_way_double(a: &TrackApi) -> bool {
    let n = &a.w.net;
    (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e) && n.edge_tracks[e as usize] >= 2).all(|e| !n.slot_ways(e).contains(&3))
}

/// Precedence area 2b: line `l`'s cycle with candidates is no dearer than on existing track alone, and uses a candidate
/// only where that beats every existing cycle with its `XO_TIE_S` paid (the cost counts it).
fn cheapest_over_candidates(a: &TrackApi, l: u32) {
    let net = &a.w.net;
    let inp = CycleInput::line(net, l).expect("a rail line");
    let with = net.propose_cycle(&inp.runs(), &mut Candidates::default()).expect("a cycle with candidates");
    match net.route_cycle(&inp.runs()) {
        Some(ex) => {
            assert!(with.cycle.cost_s <= ex.cost_s + 1e-6, "with candidates {} > existing {}", with.cycle.cost_s, ex.cost_s);
            assert!(with.laid.is_empty() || with.cycle.cost_s < ex.cost_s, "a candidate that saves nothing: {with:?} vs {ex:?}");
        }
        None => assert!(!with.laid.is_empty(), "no existing cycle, so the cycle needs a candidate"),
    }
}

/// Test 1 (T-5350): a Terminal whose line can already turn on a drawn far-side crossover with a tail still gets both
/// arrival-side scissors legs.
#[test]
fn t5415_terminal_scissors_with_tail() {
    let (mut a, _, es) = double_line(true, 0);
    draw_xo(&mut a, 3300.0, -2.0, 3450.0, 2.0);
    assert!(!a.line_broken(0));
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    assert!(!a.line_broken(0), "{}", a.issues());
    let arrival = singles_in(&a, 3200.0 - crate::track::throat::THROAT_MAX_M, 3200.0);
    assert_eq!(arrival.len(), 2, "both scissors legs on E's arrival side: {:?}", singles(&a).iter().map(|&s| mid_x(&a, s)).collect::<Vec<_>>());
    let n = &a.w.net;
    let first_on = |s: u32| n.edge_recs[n.crossover(s).unwrap().chain[0].0 as usize].n();
    assert!(arrival.iter().all(|&s| n.is_crossover_single(s) && first_on(s) == 2), "each a crossover of the double");
}

/// Test 2 (section 4.4): on a Terminal the facing leg the cycle does not cross is still the line's: `line_crossovers`
/// lists it, `construct_line` builds it, a later edit keeps it, and deleting it succeeds without affecting the line (T-5830).
#[test]
fn t5415_terminal_facing_leg_used() {
    let (mut a, w, es) = double_line(true, 0);
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let net = &a.w.net;
    let back = net.back_path(0).unwrap_or_default();
    let on_cycle = |s: u32| net.line_path(0).iter().chain(back.iter()).any(|&p| crate::track::net::path_edge(p) == s);
    let at_e = singles_in(&a, 2600.0, 3200.0);
    let facing = *at_e.iter().find(|&&s| !on_cycle(s)).expect("a scissors leg off the cycle's path");
    assert!(a.line_crossovers(0).contains(&facing), "the facing leg is the line's");
    assert_eq!(a.construct_line(0), 0, "{}", a.issues());
    assert!(a.w.net.edge_built[facing as usize], "construct_line builds it");
    assert_eq!(a.set_stops(0, &[es, w]), 0, "{}", a.issues());
    assert!(a.w.net.edge_ok(facing) && a.line_crossovers(0).contains(&facing), "kept by the next edit");
    assert!(a.removal_lines(&[facing], &[]).is_empty(), "off-cycle facing leg does not break or reroute line 0");
    assert_eq!(a.delete_edge(facing), 0, "deleting off-cycle facing leg succeeds: {}", a.issues());
    assert!(!a.line_broken(0), "line 0 keeps running without the unused facing leg");
}

/// Test 3 (section 4.3): the Terminal ports see a scissors whose host is split by leftover inline nodes: upgrading lays
/// no third leg, both platforms are served, and turning Terminal off keeps the drawn legs.
#[test]
fn t5415_terminal_ports() {
    // (the line comes after the temporary crossovers: one drawn under it would carry it, T-5417, and so stay)
    let (mut a, w, es) = double(false);
    for (x0, x1) in [(2840.0, 2900.0), (2950.0, 3010.0)] {
        draw_xo(&mut a, x0, 2.0, x1, -2.0);
        let tmp = singles_in(&a, x0, x1 + 1.0)[0];
        assert_eq!(a.delete_edge(tmp), 0, "{}", a.issues());
    }
    draw_xo(&mut a, 2780.0, -2.0, 3070.0, 2.0);
    // (the second leg on the first's two nodes, as a scissors is drawn)
    let first = singles_in(&a, 2500.0, 3100.0)[0];
    let n = &a.w.net;
    let (p, q) = (n.edge_a[first as usize], n.edge_b[first as usize]);
    let (west, east) = if n.node_x[p as usize] < n.node_x[q as usize] { (p, q) } else { (q, p) };
    a.set_route_join(&[2780.0, 2.0, 3070.0, -2.0]);
    let ends = [[1.0, west as f64, 2780.0, 0.0, 0.0], [1.0, east as f64, 3070.0, 0.0, 0.0]].concat();
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    let drawn = singles(&a).into_iter().filter(|&s| mid_x(&a, s) > 2500.0).collect::<Vec<_>>();
    assert_eq!(drawn.len(), 2, "a scissors drawn across the split");
    assert!(drawn.iter().all(|&s| a.w.net.crossover(s).is_some_and(|r| r.chain.len() >= 3)), "each host split in 3");
    // (after the scissors, so the line turns over it at E rather than laying a turnback of its own there)
    add_line(&mut a, 0, w, es);    a.set_auto_crossovers(true);
    let before = singles(&a).len();
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    assert_eq!(singles_in(&a, 2500.0, 3200.0).len(), 2, "the split scissors is E's; nothing more laid there");
    assert!(singles(&a).len() >= before && !a.line_broken(0));
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, false), 0, "{}", a.issues());
    assert!(drawn.iter().all(|&s| a.w.net.edge_ok(s)), "drawn legs stay");
}

/// Test 4: an existing far-side crossover is kept rather than laying a new arrival-side one (within `XO_TIE_S`).
#[test]
fn t5415_existing_far_beats_new() {
    let mut a = api();
    a.set_auto_crossovers(true);
    // (the far crossover's tail to the track end inside `THROAT_MAX_M`, where a train may run against its way)
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(3500.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = edge_at(&a, 1.0);
    assert_eq!(a.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 3200.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    draw_xo(&mut a, 3290.0, -2.0, 3400.0, 2.0);
    let far = singles(&a)[0];
    let (w, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
    assert_eq!(a.set_line_with_trains(0, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(a.line_crossovers(0).contains(&far), "the far crossover turns the line");
    assert!(singles_in(&a, 2600.0, 3200.0).is_empty(), "no new arrival-side crossover at E");
    assert!(no_two_way_double(&a));
    cheapest_over_candidates(&a, 0);
}

/// Test 5 (T-5348): a crossover just past a junction on the corridor turns the line; no new one is laid.
#[test]
fn t5415_crossover_past_junction() {
    let mut a = api();
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = edge_at(&a, 1.0);
    assert_eq!(a.add_station(3, e, 400.0, 0.0, 120, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, e, 2000.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
    draw_xo(&mut a, 1520.0, -2.0, 1620.0, 2.0);
    let xo = singles(&a)[0];
    let e_b = edge_at(&a, 1800.0);
    assert_eq!(a.add_route(&[on(e_b, 1800.0, 0.0), free(1800.0, -400.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let (na, nb) = (node_near(&a, 400.0), node_near(&a, 2000.0));
    assert_eq!(a.set_line_with_trains(0, &[na, nb], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(0));
    let crossings = a.line_crossovers(0);
    assert!(crossings.contains(&xo), "B turns on the crossover past the junction: {crossings:?}");
    assert!(singles_in(&a, 1650.0, 2000.0).is_empty(), "nothing new laid between the junction and B");
    cheapest_over_candidates(&a, 0);
}

/// Test 6: one line edit gives the same crossovers from every entry point: the edit (`run_line_turnbacks`), its dry run
/// (laying nothing) and an old save's load (`mend_old_cycles`).
#[test]
fn t5415_same_choice_every_entry() {
    let (mut a, _, _) = double_line(true, 0);
    let places = |a: &TrackApi| {
        let mut v: Vec<i64> = singles(a).iter().map(|&s| mid_x(a, s).round() as i64).collect();
        v.sort();
        v
    };
    let edit = places(&a);
    assert!(!edit.is_empty());

    let d = a.w.net.line_data(0).unwrap();
    let out = a.dry(false, |a| a.run_line_turnbacks_kind(0, d, vec![], false, EditKind::Add));
    assert_eq!(out.value, 0, "{:?}", out.issues);
    assert_eq!(places(&a), edit, "the dry run lays nothing more");

    let (mut bare, _, _) = double_line(false, 0);
    assert_eq!(bare.construct_all(), 0, "{}", bare.issues());
    let mut b = api();
    b.set_load_level(crate::track::save::OLD_CYCLES);
    assert!(b.load(&bare.save()));
    let old = places(&b);
    assert_eq!(old.len(), edit.len(), "same count: edit {edit:?}, load {old:?}");
    assert!(old.iter().zip(&edit).all(|(p, q)| (p - q).abs() <= 5), "same places: edit {edit:?}, load {old:?}");
}

/// Test 7 (T-5294 dropped): two lines ending at one plain (not Terminal) station lay nothing beyond what each line's
/// own cycle uses.
#[test]
fn t5415_shared_terminus_no_extra_facing() {
    let mut a = api();
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(2400.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = edge_at(&a, 1.0);
    for (x, name) in [(200.0, "West"), (700.0, "Mid"), (2000.0, "Meadow")] {
        assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{}", a.issues());
    }
    let (west, mid, mc) = (node_near(&a, 200.0), node_near(&a, 700.0), node_near(&a, 2000.0));
    assert_eq!(a.set_line_with_trains(0, &[west, mc], 4, 2, 0, 30.0, 180.0, 0, 0, "WN".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_with_trains(1, &[mid, mc], 4, 2, 0, 30.0, 180.0, 0, 0, "EN".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(0) && !a.line_broken(1));
    let used: Vec<u32> = a.line_crossovers(0).into_iter().chain(a.line_crossovers(1)).collect();
    assert!(singles(&a).iter().all(|s| used.contains(s)), "every crossover is a line's: {:?} vs {used:?}", singles(&a));
    assert_eq!(singles_in(&a, 1300.0, 2400.0).len(), 1, "one turnback at Meadow, shared");
    cheapest_over_candidates(&a, 0);
    cheapest_over_candidates(&a, 1);
}

/// Test 8: a line with a waypoint and a one-way circle each take their cycle from `route_cycle`: the waypoint line's
/// runs join through it, and the circle closes on existing track, laying nothing and turning nowhere.
#[test]
fn t5415_via_and_circle() {
    let (mut a, _, _) = double_line(true, 0);
    let mid = edge_at(&a, 2000.0);
    assert_eq!(a.add_line_via(0, mid, 0, 0.5), 0, "{}", a.issues());
    assert!(!a.line_broken(0) && a.runs_join(0), "the waypoint line's runs join");
    assert!(!a.w.net.line_vias(0).is_empty());
    cheapest_over_candidates(&a, 0);

    // (the T-5209 loop: A - B along the bottom, B - C, C round the top back to A)
    use crate::track::tests::{edge, node, station, world};
    let mut w = world();
    let (s, b, t) = (node(&mut w, 0.0, 0.0, 0), node(&mut w, 6000.0, 0.0, 0), node(&mut w, 6800.0, 1500.0, 0));
    edge(&mut w, s, b, &[], 0).unwrap();
    edge(&mut w, b, t, &[(6800.0, 0.0)], 0).unwrap();
    edge(&mut w, t, s, &[(6800.0, 8000.0), (-800.0, 8000.0), (-800.0, 0.0)], 0).unwrap();
    for n in [s, b, t] {
        station(&mut w, n, 200);
    }
    let mut c = api();
    c.set_auto_crossovers(true);
    c.w = w;
    assert_eq!(c.set_line_with_trains(0, &[s, b, t, s], 4, 2, 0, 30.0, 180.0, 0, 0, "Ring".into()), 0, "{}", c.issues());
    assert_eq!(c.set_line_one_way(0, true), 0, "{}", c.issues());
    let inp = CycleInput::line(&c.w.net, 0).expect("a rail line");
    let cy = c.w.net.route_cycle(&inp.runs()).expect("the circle closes on existing track");
    assert!(c.w.net.path_reversals(&cy.runs[0]).is_empty(), "{cy:?}");
    assert!(singles(&c).is_empty(), "nothing laid for the circle");
}

/// Test 9 (precedence 2b): the Kadaka tee (a line through a tee junction onto a one-way double branch ending at a
/// terminus, the `oneway_tests` spur shape doubled: a spur joined to one track has no way back) and Bastioni (an exact stop partway along a one-way double, on the platform run 0
/// passes): each line's cycle is the cheapest over its candidates, and no track of the double is set two-way.
#[test]
fn t5415_kadaka_and_bastioni() {
    let mut k = api();
    k.set_auto_crossovers(true);
    assert_eq!(k.add_route(&[free(0.0, 0.0), free(4000.0, 0.0)].concat(), &[], 2, false), 0, "{}", k.issues());
    let e = edge_at(&k, 1.0);
    assert_eq!(k.add_station(3, e, 800.0, 0.0, 120, "W".into()), 0, "{}", k.issues());
    assert_eq!(k.add_route(&[on(e, 2400.0, 0.0), free(2400.0, -1600.0)].concat(), &[], 2, false), 0, "{}", k.issues());
    let tee = k.route_end();
    let (tx, ty) = (k.w.net.node_x[tee as usize], k.w.net.node_y[tee as usize]);
    assert_eq!(k.add_station(1, tee, tx, ty, 120, "Kadaka tee".into()), 0, "{}", k.issues());
    let w = node_near(&k, 800.0);
    assert_eq!(k.set_line_with_trains(0, &[w, tee], 4, 2, 0, 30.0, 180.0, 0, 0, "K".into()), 0, "{}", k.issues());
    assert!(!k.line_broken(0), "{}", k.issues());
    assert!(no_two_way_double(&k));
    cheapest_over_candidates(&k, 0);

    let (mut b, _, _) = double_line(true, 0);
    let e = edge_at(&b, 2000.0);
    assert_eq!(b.add_station(3, e, 2000.0, 0.0, 120, "Bastioni".into()), 0, "{}", b.issues());
    let bs = node_near(&b, 2000.0);
    assert_eq!(b.set_line_exact(0, true), 0, "{}", b.issues());
    let side = b.w.net.line_runs(0)[0][1].side;
    let place = b.w.net.side_places(bs, side)[0];
    assert_eq!(b.add_exact_stop_after(0, 0, 0, bs, side as u32, place as u32, None), 0, "{}", b.issues());
    assert!(!b.line_broken(0) && b.w.net.line_runs(0)[0].iter().any(|s| s.node == bs), "{}", b.issues());
    assert!(no_two_way_double(&b));
    cheapest_over_candidates(&b, 0);
}

/// T-5834 (R63): dropping a proposed blueprint auto crossover removes it, records its spot on the line,
/// prevents any auto crossover from being laid through that spot again (even on a later stop edit),
/// and one `undo` restores the crossover and clears the recorded spot.
#[test]
fn t5834_a_dropped_crossover_is_not_laid_again() {
    let (mut a, w, es) = double(true);
    let l = 0;
    add_line(&mut a, l, w, es);
    let droppable = a.droppable(l);
    let xo_x = |a: &TrackApi, xo: u32| {
        let net = &a.w.net;
        let (na, nb) = (net.edge_a[xo as usize], net.edge_b[xo as usize]);
        (net.node_x[na as usize] + net.node_x[nb as usize]) * 0.5
    };
    let e_xo = droppable.iter().copied().find(|&xo| xo_x(&a, xo) > 2000.0).expect("E turnback is droppable");
    let orig_end0 = a.w.net.edge_recs[e_xo as usize].recs()[0].end[0];
    let orig_x = xo_x(&a, e_xo);
    let e_sp = a.drop_spot(e_xo);
    let xo_mid = |a: &TrackApi, xo: u32| {
        let net = &a.w.net;
        let (na, nb) = (net.edge_a[xo as usize], net.edge_b[xo as usize]);
        [(net.node_x[na as usize] + net.node_x[nb as usize]) * 0.5, (net.node_y[na as usize] + net.node_y[nb as usize]) * 0.5]
    };
    let original_mid = xo_mid(&a, e_xo);
    let no_single_near = |a: &TrackApi, spot: [f64; 2]| {
        for s in singles(a) {
            let m = xo_mid(a, s);
            let dist = (m[0] - spot[0]).hypot(m[1] - spot[1]);
            assert!(dist > 30.0, "single {s} at {m:?} was laid within {dist:.1} m of dropped midpoint {spot:?}");
        }
    };

    assert_eq!(a.drop_auto_crossover(l, e_sp[0], e_sp[1]), 0, "{}", a.issues());
    assert!(
        !a.w.net.edge_ok(e_xo) || a.w.net.edge_recs[e_xo as usize].recs()[0].end[0] != orig_end0,
        "dropped crossover single is gone"
    );
    assert_eq!(a.w.net.line_xo_drops(l).len(), 1, "spot recorded on line");
    let spot = a.w.net.line_xo_drops(l)[0];
    assert_eq!(spot, e_sp);
    no_single_near(&a, original_mid);

    // One undo gives back the crossover and an empty drop list.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.w.net.edge_ok(e_xo), "undo brings back the crossover");
    assert_eq!(a.w.net.edge_recs[e_xo as usize].recs()[0].end[0], orig_end0, "undo restores the same crossover");
    assert!((xo_x(&a, e_xo) - orig_x).abs() < 1e-3, "undo restores crossover at original spot");
    assert!(a.w.net.line_xo_drops(l).is_empty(), "undo clears the drop list");

    // Drop again and re-set the same stops: no auto crossover is laid through the dropped spot.
    assert_eq!(a.drop_auto_crossover(l, e_sp[0], e_sp[1]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_xo_drops(l).len(), 1);
    assert_eq!(a.set_stops(l, &[w, es]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_xo_drops(l).len(), 1, "stop edit keeps the dropped spot");
    no_single_near(&a, original_mid);
}

#[test]
fn t6667_a_dropped_scissors_leg_leaves_its_partner_free() {
    let (mut a, w, es) = double(true);
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = 0;
    add_line(&mut a, l, w, es);
    let raw = a.droppable_crossovers(l);
    let legs: Vec<_> = raw.chunks_exact(3).filter(|c| c[1] > 2000.0).collect();
    assert_eq!(legs.len(), 2);
    let keep = legs[1][0] as u32;
    assert_eq!(a.drop_auto_crossover(l, legs[0][1], legs[0][2]), 0, "{}", a.issues());
    assert!(a.w.net.edge_ok(keep));
    assert_eq!(a.w.net.line_xo_drops(l).len(), 1);
    assert!(!a.w.net.line_xo_drops(l).iter().any(|&p| a.passes_through(keep, p)));
}

/// T-5834 (R63): dropping one leg of a Terminal's blueprint arrival-side scissors leaves the other leg standing,
/// and a later stop edit leaves the dropped leg unlaid.
#[test]
fn t5834_a_terminal_scissors_leg_stays_dropped() {
    let (mut a, w, es) = double(true);
    assert_eq!(a.set_station_upgrade(&[es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
    let l = 0;
    add_line(&mut a, l, w, es);
    let xo_x = |a: &TrackApi, xo: u32| {
        let net = &a.w.net;
        let (na, nb) = (net.edge_a[xo as usize], net.edge_b[xo as usize]);
        (net.node_x[na as usize] + net.node_x[nb as usize]) * 0.5
    };
    let e_legs: Vec<u32> = a.droppable(l).into_iter().filter(|&xo| xo_x(&a, xo) > 2000.0).collect();
    assert_eq!(e_legs.len(), 2, "Terminal E has two blueprint scissors legs: {e_legs:?}");
    let (drop_leg, keep_leg) = (e_legs[0], e_legs[1]);
    let drop_sp = a.drop_spot(drop_leg);

    assert_eq!(a.drop_auto_crossover(l, drop_sp[0], drop_sp[1]), 0, "{}", a.issues());
    assert!(!a.w.net.edge_ok(drop_leg), "dropped leg is gone");
    assert!(a.w.net.edge_ok(keep_leg), "other leg stays standing");
    assert_eq!(a.w.net.line_xo_drops(l).len(), 1);

    // Next stop edit leaves the dropped leg unlaid and the other leg standing.
    assert_eq!(a.set_stops(l, &[w, es]), 0, "{}", a.issues());
    assert!(a.w.net.edge_ok(keep_leg), "other leg still standing after stop edit");
    let e_singles_after: Vec<u32> = singles(&a).into_iter().filter(|&xo| xo_x(&a, xo) > 2000.0).collect();
    assert_eq!(e_singles_after, vec![keep_leg], "dropped leg stays unlaid: {e_singles_after:?}");
}

/// T-5834: a blueprint auto crossover used by another rail line is excluded from `droppable`
/// and `drop_auto_crossover` refuses it.
#[test]
fn t5834_a_crossover_another_line_uses_is_not_droppable() {
    let (mut a, w, es) = double(true);
    add_line(&mut a, 0, w, es);
    let xos_before = a.droppable(0);
    assert!(!xos_before.is_empty(), "line 0 alone has droppable turnbacks");
    let shared_xo = xos_before[0];
    let shared_sp = a.drop_spot(shared_xo);

    add_line(&mut a, 1, w, es);
    assert!(!a.droppable(0).contains(&shared_xo), "shared crossover is not droppable");
    assert_ne!(a.drop_auto_crossover(0, shared_sp[0], shared_sp[1]), 0, "dropping a shared crossover is refused");
    assert!(a.w.net.edge_ok(shared_xo), "refused drop leaves crossover standing");
    assert!(a.w.net.line_xo_drops(0).is_empty(), "refused drop records no spot");
}

/// T-6127 (R63): `drop_auto_crossover` names its crossover by its plane spot (not edge id), so a re-lay between
/// picking and dropping still matches the same spot; a miss is refused with `NoSuchEdge` and changes nothing.
#[test]
fn t6127_a_drop_names_its_crossover_by_spot() {
    let (mut a, w, es) = double(true);
    let l = 0;
    add_line(&mut a, l, w, es);
    let raw = a.droppable_crossovers(l);
    assert!(raw.len() % 3 == 0 && !raw.is_empty(), "triples [edge, x, y]: {raw:?}");
    let e_spot = raw.chunks_exact(3).find(|c| c[1] > 2000.0).map(|c| [c[1], c[2]]).expect("E turnback in droppable_crossovers");

    // Re-lay the line with the same stops (edge ids may change) and drop by the spot recorded earlier.
    assert_eq!(a.set_stops(l, &[w, es]), 0, "{}", a.issues());
    assert_eq!(a.drop_auto_crossover(l, e_spot[0], e_spot[1]), 0, "{}", a.issues());
    assert!(!singles(&a).iter().any(|&s| a.passes_through(s, e_spot)), "no single passes through dropped spot");
    let drops_after = a.w.net.line_xo_drops(l).to_vec();
    let xos_after = a.droppable(l);

    // Dropping 200 m away from any crossover is refused with NoSuchEdge and changes nothing.
    assert_ne!(a.drop_auto_crossover(l, e_spot[0], e_spot[1] + 200.0), 0, "miss must be refused");
    assert_eq!(a.issue_kinds(), "NoSuchEdge");
    assert_eq!(a.w.net.line_xo_drops(l), drops_after.as_slice(), "refused drop leaves xo_drops unchanged");
    assert_eq!(a.droppable(l), xos_after, "refused drop leaves crossovers unchanged");

    // One undo still undoes the earlier accepted drop.
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.w.net.line_xo_drops(l).is_empty(), "undo takes back the accepted drop");
    assert!(singles(&a).iter().any(|&s| a.passes_through(s, e_spot)), "undo restores the crossover at the spot");
}

/// T-6666: dropping a proposed crossover that leaves a running line unable to turn back succeeds, breaks the line,
/// records its spot in `line_xo_drops`, and one undo leaves the line running with the crossover back.
#[test]
fn t6666_dropping_the_last_way_to_turn_back_breaks_the_line() {
    let crate::track::wasm::test_util::scenes::Straight { mut a, stations } =
        crate::track::wasm::test_util::scenes::straight(2, 1600.0, &[(300.0, "W"), (1300.0, "E")]);
    let l = 0;
    add_line(&mut a, l, stations[0], stations[1]);
    assert!(a.line_running(l), "line starts running");

    let mut broke_spot = None;
    for round in 0..30 {
        let triples = a.droppable_crossovers(l);
        let spot = triples
            .chunks_exact(3)
            .max_by(|p, q| p[1].total_cmp(&q[1]))
            .map(|c| [c[1], c[2]])
            .expect("droppable crossover present");
        let r = a.drop_auto_crossover(l, spot[0], spot[1]);
        assert_eq!(r, 0, "round {round}: drop must succeed, got {}", a.issues());
        if !a.line_running(l) {
            assert!(a.line_broken(l), "dropped last turnback leaves line broken");
            assert!(a.w.net.line_xo_drops(l).contains(&spot), "dropped spot recorded in line_xo_drops");
            broke_spot = Some(spot);
            break;
        }
    }
    let spot = broke_spot.expect("expected line to break within 30 rounds");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert!(a.line_running(l), "one undo leaves line running");
    assert!(!a.line_broken(l), "one undo clears broken state");
    assert!(!a.w.net.line_xo_drops(l).contains(&spot), "one undo removes dropped spot");
    assert!(
        a.droppable_crossovers(l).chunks_exact(3).any(|c| [c[1], c[2]] == spot),
        "one undo restores the crossover at the spot"
    );
}

/// T-6215 (D2): on a quad with default ways (A A B B, partners 1-2 and 0-3), `other_platform_slot` pairs each track
/// with its partner rather than the nearest lower slot; a two-way track is its own partner and falls back to nearest.
#[test]
fn t6215_a_terminal_x_takes_the_partner_track() {
    let crate::track::wasm::test_util::scenes::Straight { mut a, stations } =
        crate::track::wasm::test_util::scenes::straight(4, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
    let st_e = stations[1];
    let e = a.w.net.anchor_of(st_e).expect("E anchored").0;
    for (s_in, want) in [(1, 2), (2, 1), (0, 3), (3, 0)] {
        assert_eq!(
            other_platform_slot(&a.w.net, st_e, e, s_in),
            Some(want),
            "default quad: slot {s_in} should pair with partner {want}"
        );
    }
    assert_eq!(a.set_tracks_way(&[e], &[0], &[3]), 0, "{}", a.issues());
    assert_eq!(
        other_platform_slot(&a.w.net, st_e, e, 0),
        Some(1),
        "two-way slot 0 is its own partner, so nearest platform slot (1) wins"
    );
}
