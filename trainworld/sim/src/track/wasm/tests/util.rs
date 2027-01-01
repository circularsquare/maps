//! T-5490: helpers the track tests share: the api a test starts from, the route tool's ends, and lookups by place.

use super::stations::{TEMPLATE_OUTER, TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::crossovers::EditKind;
use super::TrackApi;
use crate::track::bus::HandAt;
use crate::track::ends::LaidEnds;
use crate::track::world::Op;
use crate::track::net::{At, EdgeData, Network, SavedStops};
use crate::track::params::SLOTS;
use crate::track::runs::ones_of;
use crate::track::timing::PROFILE_VARS;

#[path = "scenes.rs"]
pub(crate) mod scenes;

/// The place (`Circuit::nth`) of stop `(run, index)` of line `l`.
#[track_caller]
pub(crate) fn place_of(a: &TrackApi, l: u32, run: u32, index: u32) -> u32 {
    a.w.net.circuit(l).number(At::Stop(run as usize, index as usize)).unwrap() as u32
}

/// The place of line `l`'s waypoint `k` in running order.
#[track_caller]
pub(crate) fn via_at(a: &TrackApi, l: u32, k: usize) -> u32 {
    a.w.net.circuit(l).number(At::Via(k)).unwrap() as u32
}

/// A click that puts a waypoint on line `l` at (x, 0), on the track in `slot`, next to place `by` where given.
pub(crate) fn click_via(a: &mut TrackApi, l: u32, slot: u32, x: f64, by: Option<u32>) -> u32 {
    let e = edge_at(a, x);
    let at = a.w.net.project(e, x, 0.0).0 / a.w.net.edge_len[e as usize];
    let r = a.put_via(l, e, slot, at, None, by, false);
    a.settle_owed();
    r
}

/// Line `l` runs, and its waypoints are on the track in the slots and within 1 m of the x's of `want`, in any order.
#[track_caller]
pub(crate) fn runs_with_vias_at(a: &TrackApi, l: u32, want: &[(u32, f64)], what: &str) {
    let net = &a.w.net;
    let seen: Vec<(u32, f64)> = net.line_vias(l).iter().map(|v| {
        (net.edge_recs[v.piece as usize].slot_of(v.key).expect("its track") as u32, net.via_xy(v).0)
    }).collect();
    let stays = |w: &(u32, f64)| seen.iter().any(|s| s.0 == w.0 && (s.1 - w.1).abs() < 1.0);
    assert!(!a.line_broken(l) && a.runs_join(l), "{what}: stopped, waypoints {seen:?}, {}", a.issues());
    assert!(seen.len() == want.len() && want.iter().all(stays), "{what}: waypoints at {seen:?}, not {want:?}");
}

/// Older saves held the original single two-way only until its planned neighbour was built.
pub(crate) fn legacy_held_single(a: &mut TrackApi, e: u32) {
    let mut d = a.w.net.edge_data(e).unwrap();
    let old = d.tracks.recs().iter().position(|t| !t.planned).unwrap();
    d.tracks.set_slot_way(old, 0, a.w.net.right_hand);
    d.tracks.recs_mut()[old].held = true;
    a.w.apply(lay_piece(&a.w.net, e, d)).unwrap();
}

impl TrackApi {
    /// `set_line_with_trains` for a test about how long a line stands: `times` are the seconds at a stop and where it turns
    /// back, in place of its type's (`Network::stands`). They stay with the line's id.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_line_timed(&mut self, id: u32, stops: &[u32], high: u32, medium: u32, low: u32, times: (f32, f32), cars: u8, colour: u32, name: String) -> u32 {
        self.w.net.set_odd_stands(id, times);
        self.set_line_with_trains(id, stops, high, medium, low, cars, colour, name)
    }
}

/// Sets ways, as (piece, slot, way), on those pieces alone. `set_tracks_way` carries each on past the crossovers at a
/// terminal, which leaves no stretch between two terminals to set by itself.
#[track_caller]
pub(crate) fn set_ways_here(a: &mut TrackApi, set: &[(u32, u8, u8)]) {
    let mut pieces: Vec<(u32, EdgeData)> = vec![];
    for &(e, slot, way) in set {
        let k = pieces.iter().position(|x| x.0 == e).unwrap_or_else(|| {
            pieces.push((e, a.w.net.edge_data(e).unwrap()));
            pieces.len() - 1
        });
        pieces[k].1.tracks.set_slot_way(slot as usize, way, a.w.net.right_hand);
    }
    let op = Op::Batch(pieces.into_iter().map(|(id, d)| Op::Edge { id, data: Some(d) }).collect());
    assert_eq!(a.run_way_plan(Ok(op)), 0, "{}", a.issues());
}

#[track_caller]
pub(crate) fn lay_piece(net: &Network, id: u32, data: EdgeData) -> Op {
    let laid = LaidEnds::gained(net, id, &data);
    if laid.ends.is_empty() {
        let stored = &net.edge_recs[id as usize];
        for r in data.tracks.recs() {
            if let Some(slot) = stored.slot_of(r.key) {
                let old = &stored.recs()[slot as usize];
                let same_eases = stored.eases().iter().filter(|e| e.key == r.key)
                    .eq(data.tracks.eases().iter().filter(|e| e.key == r.key));
                assert!(old.end == r.end && old.off == r.off && same_eases,
                    "piece {id} changed ends, offset or eases of kept key {}. Edit edge_data with recs_mut or use set_tracks_way or add_track", r.key);
            }
        }
    }
    let mut ops = vec![Op::Edge { id, data: Some(data) }];
    if !laid.is_empty() { ops.push(Op::Laid(laid)); }
    Op::Batch(ops)
}

/// Write an Auto stand-in `(serves -> stand_in)` into whichever run of line `l` doesn't list `serves`,
/// as a save would hold it, and re-route the line.
pub(crate) fn store_stand_in(a: &mut TrackApi, l: u32, serves: u32, stand_in: u32) {
    let mut d = a.w.net.line_data(l).expect("line data");
    let k = d.stops.iter().position(|&s| s == serves).expect("serves in stops");
    let r = (0..2).find(|&r| !d.circuit.runs()[r].iter().any(|s| s.serves == serves)).expect("a run missing serves");
    let pos = d.circuit.runs()[r].iter().position(|s| {
        d.stops.iter().position(|&x| x == s.serves).is_some_and(|i| if r == 0 { i > k } else { i < k })
    }).unwrap_or(d.circuit.runs()[r].len());
    d.circuit.update_runs(&a.w.net, |runs| runs[r].insert(pos, crate::track::runs::RunStop { serves, ..crate::track::runs::RunStop::auto(stand_in) }));
    assert!(crate::track::net::CycleInput::on_track(&a.w.net, l, &mut d, crate::track::net::View::Planned), "route with stored stand-in");
    a.w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
    a.settle_owed();
}

/// Only for an older save's shape or a break a rule check must catch, never for track the player's tools can lay.
pub(crate) fn from_old_save(id: u32, data: EdgeData) -> Op {
    Op::Edge { id, data: Some(data) }
}

/// Lays the one ramp of piece `e` from `s0` to `s1` whatever it crosses, as an older save or imported track can have it: a
/// drawing's ramp keeps clear.
#[track_caller]
pub(crate) fn lay_ramp_at(a: &mut TrackApi, e: u32, s0: f64, s1: f64) {
    let mut d = a.w.net.edge_data(e).unwrap();
    assert_eq!(d.ramps.len(), 1, "piece {e}");
    d.ramps[0] = crate::track::heights::LaidRamp::new(s0, s1, d.ramps[0].to);
    a.w.apply_and_derive_trial(from_old_save(e, d)).unwrap();
}

pub(crate) fn mid_of(a: &TrackApi, e: u32) -> (f64, f64) {
    let len = a.w.net.edge_len[e as usize];
    let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), len / 2.0);
    (x, y)
}

/// `profile_meta`'s row of a profile index (the app's `metaAt`, map/profiles.ts).
pub(crate) fn meta_row(meta: &[f32], profile: usize) -> [f32; 4] {
    let row = |i: usize| -> [f32; 4] { meta[i * 4..][..4].try_into().unwrap() };
    let lines = meta[2] as usize;
    let [first, width, ..] = row((profile / (2 * SLOTS * PROFILE_VARS)).min(lines)).map(|x| x as usize);
    let (slot, var) = (profile / PROFILE_VARS % (2 * SLOTS), profile % PROFILE_VARS);
    row(if var < width { first + slot * width + var } else { lines })
}

/// Line `l`'s profiles' rows in `profile_meta`, in the order of their index.
pub(crate) fn meta_line(meta: &[f32], l: usize) -> impl Iterator<Item = [f32; 4]> + '_ {
    let block = 2 * SLOTS * PROFILE_VARS;
    (l * block..(l + 1) * block).map(move |p| meta_row(meta, p))
}

/// The phases `profile_meta` counts over every line.
pub(crate) fn meta_phases(meta: &[f32]) -> usize {
    (0..meta[2] as usize).flat_map(|l| meta_line(meta, l)).map(|r| r[1] as usize).sum()
}

/// The api at the tests' place, with a new game's money.
pub(crate) fn api_bare() -> TrackApi {
    TrackApi::new(-73.985, 40.758, true)
}

/// T-6067: the first `PlatformRoom` kind of `kinds` (`issue_kinds`): what it meets, the node (-1: none), room (-1:
/// moving fits).
pub(crate) fn room_kind(kinds: &str) -> Option<(String, i64, f64)> {
    let k = kinds.lines().find_map(|k| k.strip_prefix("PlatformRoom:"))?;
    let p: Vec<&str> = k.split(':').collect();
    Some((p[0].to_string(), p[1].parse().ok()?, p[2].parse().ok()?))
}

/// What a refusal of one `PlatformRoom` kind meets; any other `kinds` whole, so a mismatch shows them.
pub(crate) fn meets_of(kinds: &str) -> String {
    match (kinds.lines().count(), room_kind(kinds)) {
        (1, Some((meets, ..))) => meets,
        _ => kinds.to_string(),
    }
}

/// The lines' running cost an hour in demand period `k % 5` on kind of day `k / 5`, US$M (`TrackApi::line_run_rates`).
pub(crate) fn run_hour(a: &TrackApi, k: usize) -> f64 {
    (0..a.w.svc.lines.len() as u32).map(|l| a.line_run_rates(l)[k]).sum::<f64>() / 1e6
}

/// `api_bare`, money no object.
pub(crate) fn api_rich() -> TrackApi {
    api_rich_side(true)
}

/// `api_rich` driving on the given side.
pub(crate) fn api_rich_side(right_hand: bool) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_cash(1e9);
    a
}

/// `api_rich` with auto crossovers off.
pub(crate) fn api_no_auto() -> TrackApi {
    let mut a = api_rich();
    auto_off(&mut a);
    a
}

/// Auto crossovers off as the player turns them off: the game then lays no turnbacks either (`turnbacks_enabled`).
pub(crate) fn auto_off(a: &mut TrackApi) {
    a.set_auto_crossovers(false);
    a.auto_turnbacks = false;
}

/// A route end at a free point (sim frame).
pub(crate) fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}

/// A route end at node `n`.
pub(crate) fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
    [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
}

/// The two ends of a route, as `add_route` takes them.
pub(crate) fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}

#[track_caller]
pub(crate) fn place(a: &mut TrackApi, x: f64, y: f64, len: u16, name: &str) -> u32 {
    assert_eq!(a.add_station_as(3, edge_at(a, x), x, 0.0, len, name.into(), scenes::TEMPLATE_SIDE, 2, x, y), 0, "{name}: {}", a.issues());
    a.last_stations()[0]
}

/// The piece of 2+ tracks under (x, 0).
pub(crate) fn edge_at(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    (0..n.edge_count() as u32).find(|&e| n.edge_ok(e) && n.edge_tracks[e as usize] >= 2 && n.project(e, x, 0.0).1 < 1.0).expect("a double under x")
}

/// A crossover drawn by hand from the track at (x0, y0) to the one at (x1, y1) of a double along y = 0 (y 2 the north
/// track, -2 the south): its single.
#[track_caller]
pub(crate) fn draw_xo(a: &mut TrackApi, x0: f64, y0: f64, x1: f64, y1: f64) -> u32 {
    let (e0, e1) = (edge_at(a, x0), edge_at(a, x1));
    a.set_route_join(&[x0, y0, x1, y1]);
    assert_eq!(a.add_route(&[[2.0, e0 as f64, x0, y0, 0.0], [2.0, e1 as f64, x1, y1, 0.0]].concat(), &[], 1, false), 0, "{}", a.issues());
    let n = &a.w.net;
    let at = |e: u32, x: f64| [n.edge_a[e as usize], n.edge_b[e as usize]].iter().any(|&k| (n.node_x[k as usize] - x).abs() < 5.0);
    (0..n.edge_count() as u32).find(|&e| n.is_crossover_single(e) && at(e, x0) && at(e, x1)).expect("the drawn crossover")
}

/// Place a station on node `n` through the station tool (`add_station_as` kind 1): Single when `set_station_one` is
/// set, Outer across 3+ tracks, else Side count 2; returns the placed station anchor.
#[track_caller]
pub(crate) fn tool_station(a: &mut TrackApi, n: u32, platform: u16, name: &str) -> u32 {
    let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
    let tracks = a.w.net.node_ports[n as usize].ends().first().map_or(2, |&c| a.w.net.edge_tracks[(c >> 1) as usize]);
    let (template, count, [px, py]) = match a.station_one {
        Some(pt) => (TEMPLATE_SINGLE, 1, pt),
        None if tracks >= 3 => (TEMPLATE_OUTER, tracks, [x, y]),
        None => (TEMPLATE_SIDE, 2, [x, y]),
    };
    assert_eq!(a.add_station_as(1, n, x, y, platform, name.into(), template, count, px, py), 0, "station {name}: {}", a.issue_text());
    a.last_stations()[0]
}

/// Turn every line's trains back on two platforms at its ends at Terminals, as clicking the second one there does, which
/// lays the crossovers it lacks. Where they don't fit the list stays, as an old save can hold one.
pub(crate) fn light_all_ends(a: &mut TrackApi) {
    let Some(op) = crate::track::tests::light_op(&a.w.net) else { return };
    for op in if let Op::Batch(ops) = op { ops } else { vec![op] } {
        let Op::Line { id, data: Some(d) } = &op else { unreachable!() };
        match a.commit_line(*id, d.clone(), vec![], EditKind::Light, false) {
            Ok(0) => {}
            Err(super::platforms::PlatReach::NoRoom { .. }) => assert_eq!(a.run(op), 0, "{}", a.issues()),
            other => panic!("{other:?}: {}", a.issues()),
        }
    }
}

/// `light_all_ends` with no crossover laid for the platforms, as an old save can hold them.
pub(crate) fn light_all_ends_bare(a: &mut TrackApi) {
    let op = crate::track::tests::light_op(&a.w.net).expect("an end with one platform");
    assert_eq!(a.run(op), 0, "{}", a.issues());
}

/// Buy station `n` in world `w` a Terminal and turn its lines' trains back on two platforms, with the crossovers they need,
/// or sell it: one undoable edit, already built.
pub(crate) fn set_terminal(w: &mut crate::track::world::TrackWorld, n: u32, on: bool) {
    use crate::track::upgrades::TERMINAL;
    let mut d = w.net.station_data(n).unwrap();
    d.upgrades = if on { d.upgrades | TERMINAL } else { d.upgrades & !TERMINAL };
    let mut ops = vec![Op::Station { node: n, data: Some(d) }];
    let empty = crate::track::world::TrackWorld::new(Network::new(0.0, 0.0, true));
    let mut a = TrackApi::of_world(std::mem::replace(w, empty));
    let inv = a.w.sketch(ops[0].clone(), false).unwrap();
    ops.extend(crate::track::tests::light_op(&a.w.net));
    a.w.unsketch(inv);
    ops.extend(a.plan_terminal_turns_ops(&ops, &[n], on).0);
    *w = a.into_world();
    w.apply(Op::Batch(ops)).unwrap();
}

/// Click off the other lit platforms where line `l`'s way out ends, which leaves the one it arrives at.
pub(crate) fn set_end(a: &mut TrackApi, l: u32) {
    let end = *a.w.net.line_runs(l)[0].last().unwrap();
    for p in (0..16).filter(|&p| end.lights(p) && Some(p) != end.place) {
        assert_eq!(a.platform_stop(l, end.node, end.side as u32, p as u32), 0, "{}", a.issues());
    }
}

/// A running three-row bus in a five-slot game, with its lanes still planned.
pub(crate) fn planned_brt(a: &mut TrackApi) -> u32 {
    let pop = [30_000.0f32, 30_000.0, 50.0];
    let jobs = [20_000.0f32, 20_000.0, 5.0];
    assert!(a.add_pack_streets(2000.0, -1000.0, -1000.0, 3, 1, &pop, &jobs, &[0, 1, 2], &[0, 1, 2], &[0, 0, 0], &[], &[1, 1, 1], 0.0, 0.0) >= 0);
    let mut bus = |y| {
        let l = a.new_line_id();
        assert_eq!(a.set_bus_line(l, &[0.0, y, 1.0, 6000.0, y, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        l
    };
    let (three, five) = (bus(500.0), bus(800.0));
    assert_eq!(a.set_line_periods(five, 5), 0);
    assert_eq!(a.set_line_periods(three, 3), 0);
    assert_eq!(a.set_line_weekend_share(three, 50), 0);
    assert_eq!(a.set_bus_brt(three, true), 0);
    a.settle_owed();
    assert!(a.bus_brt_bp(three) && a.line_running(three));
    // A save can hold different settled rates within one row.
    let rates = &mut a.w.net.line_tph[three as usize];
    assert!(rates[0] > 0.0);
    rates[1] = rates[0] * 0.5;
    rates[2] = rates[0] * 0.75;
    let n = &a.w.net;
    let extra = n.extra_of(n.line_tph[three as usize]);
    assert_ne!(n.line_x[three as usize].tph, extra);
    assert_eq!(n.line_data(three).unwrap().x.tph, extra);
    three
}

/// T-6267: a line of three rows in a game of three at the default hours, built and run.
pub(crate) fn three_row_line() -> (TrackApi, u32) {
    let mut a = api_bare();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(5000.0, 0.0)), &[2500.0, 0.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let s0 = tool_station(&mut a, n0, 200, "West");
    let s1 = tool_station(&mut a, n1, 200, "East");
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s0, s1], 4, 3, 1, 0, 0xd7263d, "Line".into()), 0);
    assert_eq!(a.construct_all(), 0);
    assert_eq!(a.line_period_count(id), 3);
    (a, id)
}

/// Set an old-save node station at node `n` and load it as a save does (`home_saved`), for tests that exercise the
/// saved node-station shape.
pub(crate) fn old_node_station(a: &mut TrackApi, n: u32, platform: u16, name: &str) {
    let st = crate::track::net::StationData {
        platform, name: name.into(), named: false, built: false, off: false, upgrades: 0,
        berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None,
    };
    crate::track::tests::set_old_station(&mut a.w, n, st);
    a.w.reload_with(false, true);
    a.w.rebuild_service();
}

/// The live node nearest (x, y).
pub(crate) fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}

/// R11 with no exceptions: each place more than `SHARED_NODE_CLEAR` from a node two pieces share where their center lines
/// and rails cross less than a level apart, one of them not on one level, and `net.crossings` doesn't have it.
pub(crate) fn unlisted_crossings(net: &Network) -> Vec<String> {
    use crate::track::{cross, frame, geom, net::CrossKind, params::SHARED_NODE_CLEAR};
    let mut out = vec![];
    for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
        for f in net.grid.near(net.edge_pieces(e)).into_iter().filter(|&f| f > e && net.edge_ok(f)) {
            let moved = cross::same_copy(net.edge_pieces(e), net.edge_pieces(f));
            let mut hits = vec![];
            cross::intersect_alignments(net.edge_pieces(e), moved.as_deref().unwrap_or(net.edge_pieces(f)), false, &mut hits);
            let shared: Vec<u32> = net.piece_nodes(e).filter(|&n| net.piece_nodes(f).any(|m| m == n)).collect();
            let far = |x: f64, y: f64| shared.iter().all(|&n| frame::wrap_dx(net.node_x[n as usize] - x).hypot(net.node_y[n as usize] - y) > SHARED_NODE_CLEAR * net.k_at(y));
            let kind = |s: f64, t: f64| CrossKind::at(net.edge_vert(e), s, net.edge_vert(f), t);
            let mut centers = hits.clone();
            hits.retain(|&(s, t, _)| {
                let (x, y, _) = geom::pos_at(net.edge_pieces(e), s);
                far(x, y) && kind(s, t).is_some() && !net.crossings.iter().any(|c| (c.e1, c.e2) == (e, f) && (c.s1 - s).abs() < 1.0)
            });
            if hits.is_empty() {
                continue;
            }
            // Each rail crossing belongs to the nearest one of the center lines.
            centers.sort_by(|a, b| a.0.total_cmp(&b.0));
            let rails: Vec<_> = net.rail_hits(e, f).into_iter().filter(|r| far(r.3, r.4))
                .map(|r| (r, centers.iter().map(|c| c.0).min_by(|a, b| (a - r.0).abs().total_cmp(&(b - r.0).abs())).unwrap())).collect();
            for (s, t, _) in hits {
                let mine: Vec<_> = rails.iter().filter(|r| r.1 == s).map(|r| (r.0.0, r.0.1)).collect();
                for (s, t) in mine.iter().copied().chain((!mine.is_empty()).then_some((s, t))) {
                    if matches!(kind(s, t), Some(CrossKind::Bad)) {
                        let (x, y, _) = geom::pos_at(net.edge_pieces(e), s);
                        let apart = (geom::height_at(net.edge_vert(e), s) - geom::height_at(net.edge_vert(f), t)).abs();
                        out.push(format!("pieces {e} and {f} cross {apart:.2} m apart at ({x:.1}, {y:.1}), nodes {shared:?}"));
                    }
                }
            }
        }
    }
    out
}

/// Every live piece.
pub(crate) fn live(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect()
}

// The three readers below read line `l`'s runs, so a test asserts the stop the train makes rather than a stored copy
// worked out from it (T-5679).

/// Line `l`'s stand-ins: `(station listed, node stopped at)` for each stop made at another node than its station's,
/// run 0's first, each pair once.
pub(crate) fn stand_in_of(net: &Network, l: u32) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = vec![];
    for s in net.line_runs(l).iter().flatten().filter(|s| s.serves != s.node) {
        if !out.contains(&(s.serves, s.node)) {
            out.push((s.serves, s.node));
        }
    }
    out
}

/// Line `l`'s platform picks: `(node, side, place)` where it stops at one of 2 or more platforms on that side, the
/// first for each node and side.
pub(crate) fn plat_of(net: &Network, l: u32) -> Vec<(u32, u8, u8)> {
    net.line_places(l as usize, false)
}

/// Line `l`'s one-way stops: `(station, side)` for each station a player can make one-way that only one run stops at.
pub(crate) fn ones_at(net: &Network, l: u32) -> Vec<(u32, u8)> {
    ones_of(net, net.line_runs(l))
}

/// Strip the trailing `LRS1` block when a test appends an earlier block to an encoded save.
pub(crate) fn strip_lrs1(bytes: &[u8]) -> Vec<u8> {
    match bytes.windows(4).rposition(|w| w == b"LRS1") {
        Some(pos) => bytes[..pos].to_vec(),
        None => bytes.to_vec(),
    }
}

/// A save of `a` as an older build wrote it, with `list` for line `l`'s way back.
pub(crate) fn save_with_back_list(a: &mut TrackApi, l: u32, list: &[u32]) -> Vec<u8> {
    assert!(a.w.net.load_table.lines.is_empty(), "premise: loaded");
    let net = &a.w.net;
    let mut rows: Vec<_> = (0..net.line_count() as u32).map(|k| if net.line_ok(k) { saved_row(net, k) } else { Default::default() }).collect();
    rows[l as usize].back = Some(list.to_vec());
    a.w.net.load_table.lines = rows;
    let bytes = a.save();
    a.w.net.load_table.lines.clear();
    bytes
}
/// Line `l`'s pre-LRS1 `SavedStops` row, derived from its runs.
pub(crate) fn saved_row(net: &Network, l: u32) -> SavedStops {
    SavedStops { ones: ones_at(net, l), picks: stand_in_of(net, l), plats: plat_of(net, l), back: net.line_back[l as usize].as_ref().map(|_| net.back_rows(l)) }
}

/// Distance from `p` to segment `a`-`b` in the same coordinates.
pub(crate) fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (a[0] + dx * t - p[0]).hypot(a[1] + dy * t - p[1])
}

/// Closest distance from `p` to polyline `poly` (closest point on its segments).
pub(crate) fn dist_to(p: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    if poly.len() == 1 {
        return (p[0] - poly[0][0]).hypot(p[1] - poly[0][1]);
    }
    poly.windows(2).map(|w| seg_dist(p, w[0], w[1])).fold(f64::INFINITY, f64::min)
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn artifacts_dir() -> std::path::PathBuf {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for anc in manifest.ancestors() {
        let dir = anc.join("artifacts").join("trainworld");
        if dir.is_dir() {
            return dir;
        }
    }
    manifest.join("..").join("..").join("artifacts").join("trainworld")
}

/// Remote runs lack the untracked saves. The local follow-up selects every caller by test name.
pub(crate) fn kept_save(file: &str) -> Option<std::path::PathBuf> {
    let thread = std::thread::current();
    let name = thread.name().expect("load the save before starting an unnamed thread");
    assert!(name == "main" || name.contains("kept_save"), "include kept_save in the test name: {name}");
    let dir = artifacts_dir().join("saves");
    if !dir.is_dir() {
        assert!(std::env::var_os("TW_NEED_SAVES").is_none(), "missing save folder {}", dir.display());
        eprintln!("skipped: no artifacts/trainworld/saves");
        return None;
    }
    let path = dir.join(file);
    assert!(path.is_file(), "no save at {}", path.display());
    Some(path)
}

fn util_rs_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("track").join("wasm").join("tests").join("util.rs")
}

const NYC_SAVE: &str = "T-007-real-nyc.save";

fn copied_city_hash(nyc: &std::path::Path) -> String {
    let nyc = std::fs::read(nyc).expect("read T-007-real-nyc.save");
    let util = std::fs::read(util_rs_path()).expect("read util.rs");
    let mut h = 0xcbf29ce484222325u64;
    h = fnv1a_update(h, &nyc);
    h = fnv1a_update(h, &[0xff]);
    h = fnv1a_update(h, &util);
    format!("{h:016x}")
}

/// Cache path for the `copies`-sized NYC fixture under `artifacts/trainworld/save-size/`.
pub(crate) fn copied_city_path(copies: usize) -> Option<std::path::PathBuf> {
    let nyc = kept_save(NYC_SAVE)?;
    Some(artifacts_dir().join("save-size").join(format!("nyc-x{copies}-{}.save", copied_city_hash(&nyc))))
}

fn enrich_nyc(a: &mut TrackApi) {
    use super::stations::TEMPLATE_ISLAND;
    use crate::track::bus::{K_BUSWAY, K_CORNER, K_ROAD};
    use crate::track::ferry::K_PORT;
    use crate::track::params::TrackKind;
    const N: usize = 20;
    let road_pt = (K_CORNER | K_ROAD) as f64;
    let busway_pt = (K_CORNER | K_ROAD | K_BUSWAY) as f64;

    let added_edges = |before: &[u32], api: &TrackApi| -> Vec<u32> {
        live(api).into_iter().filter(|e| before.binary_search(e).is_err()).collect()
    };

    a.set_cash(1e12);
    let net = &a.w.net;
    let (mut max_x, mut min_y, mut max_y) = (f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for n in 0..net.node_count() {
        if net.node_alive[n] {
            max_x = max_x.max(net.node_x[n]);
            min_y = min_y.min(net.node_y[n]);
            max_y = max_y.max(net.node_y[n]);
        }
    }
    let bx = (max_x / 1000.0).ceil() * 1000.0 + 3000.0;
    let by = ((min_y + max_y) * 0.5 / 1000.0).round() * 1000.0 - (N as f64) * 100.0;

    // 1. 20 built 2-track corridors with island stations (spread tracks), buildings, planned moves,
    //    and blueprint branches (BlueprintNode on built track + blueprint pieces).
    let mut spread_edges = Vec::with_capacity(N);
    let mut all_spread_edges = Vec::with_capacity(N * 2);
    let mut spread_stations = Vec::with_capacity(N);
    let mut left_nodes = Vec::with_capacity(N);
    for i in 0..N {
        let y = by + i as f64 * 250.0;
        let before = live(a);
        assert_eq!(a.add_route(&ends(free(bx, y), free(bx + 1000.0, y)), &[], 2, false), 0, "spread corridor {i}: {}", a.issues());
        let e = added_edges(&before, a)[0];
        let ln = a.w.net.edge_a[e as usize];
        let mx = bx + 500.0;
        assert_eq!(a.add_station_as(2, e, mx, y, 200, format!("Spread {i}"), TEMPLATE_ISLAND, 2, mx, y), 0, "spread st {i}: {}", a.issues());
        let st = a.last_stations()[0];
        let built_edges = added_edges(&before, a);
        all_spread_edges.extend_from_slice(&built_edges);
        spread_edges.push(built_edges);
        spread_stations.push(st);
        left_nodes.push(ln);
    }
    assert_eq!(a.construct(&all_spread_edges, &spread_stations), 0, "construct spread: {}", a.issues());
    for (i, &st) in spread_stations.iter().enumerate() {
        let (sx, sy) = (a.w.net.node_x[st as usize], a.w.net.node_y[st as usize]);
        let corners = [sx - 25.0, sy - 25.0, sx + 25.0, sy - 25.0, sx + 25.0, sy + 25.0, sx - 25.0, sy + 25.0];
        assert_eq!(a.add_building(&corners, format!("Bldg {i}")), 0, "building {i}: {}", a.issues());
    }
    for (i, edges) in spread_edges.iter().enumerate() {
        let host = edges.iter().copied().find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_len[e as usize] >= 300.0)
            .expect("spread half piece");
        let y = by + i as f64 * 250.0;
        let branch = ends([2.0, host as f64, bx + 800.0, y, 0.0], free(bx + 1050.0, y + 120.0));
        assert_eq!(a.add_route(&branch, &[], 2, false), 0, "bp branch {i}: {}", a.issues());
    }
    for (i, &ln) in left_nodes.iter().enumerate() {
        let (nx, ny) = (a.w.net.node_x[ln as usize], a.w.net.node_y[ln as usize]);
        assert_eq!(a.move_node(ln, nx - 15.0, ny), 0, "move_plan {i}: {}", a.issues());
    }

    // 2. 20 broken rail lines: 3 pieces, 2 stations on the outer pieces, line created, middle piece deleted.
    for i in 0..N {
        let x0 = bx + 2000.0;
        let y = by + i as f64 * 250.0;
        let b1 = live(a);
        assert_eq!(a.add_route(&ends(free(x0, y), free(x0 + 400.0, y)), &[], 2, false), 0, "brk e1 {i}: {}", a.issues());
        let e1 = added_edges(&b1, a)[0];
        let n1 = a.w.net.edge_b[e1 as usize];
        let b2 = live(a);
        assert_eq!(a.add_route(&ends(at_node(a, n1), free(x0 + 800.0, y)), &[], 2, false), 0, "brk mid {i}: {}", a.issues());
        let mid = added_edges(&b2, a)[0];
        let n2 = a.w.net.edge_b[mid as usize];
        let b3 = live(a);
        assert_eq!(a.add_route(&ends(at_node(a, n2), free(x0 + 1200.0, y)), &[], 2, false), 0, "brk e3 {i}: {}", a.issues());
        let e3 = added_edges(&b3, a)[0];
        assert_eq!(a.add_station_as(2, e1, x0 + 200.0, y, 200, format!("BrkA {i}"), TEMPLATE_SIDE, 2, x0 + 200.0, y), 0, "brk stA {i}: {}", a.issues());
        let sa = a.last_stations()[0];
        assert_eq!(a.add_station_as(2, e3, x0 + 1000.0, y, 200, format!("BrkB {i}"), TEMPLATE_SIDE, 2, x0 + 1000.0, y), 0, "brk stB {i}: {}", a.issues());
        let sb = a.last_stations()[0];
        let lid = a.new_line_id();
        assert_eq!(a.set_line_with_trains(lid, &[sa, sb], 2, 2, 1, 4, 0xcc3333, format!("Broken {i}")), 0, "brk line {i}: {}", a.issues());
        assert_eq!(a.delete_edge(mid), 0, "delete mid {i}: {}", a.issues());
        assert!(a.w.net.line_broken[lid as usize], "line {lid} should be broken");
    }

    // 3. 20 passages (links) and 20 separated pairs (apart).
    let mut link_pairs = Vec::with_capacity(N);
    let mut sep_pairs = Vec::with_capacity(N);
    let mut pair_edges = Vec::with_capacity(N * 4);
    let mut pair_stations = Vec::with_capacity(N * 4);
    for i in 0..N {
        let x0 = bx + 4000.0;
        let y = by + i as f64 * 250.0;
        let before = live(a);
        assert_eq!(a.add_route(&ends(free(x0, y), free(x0 + 400.0, y)), &[], 2, false), 0, "linkA {i}: {}", a.issues());
        let ea = added_edges(&before, a)[0];
        assert_eq!(a.add_station_as(2, ea, x0 + 200.0, y, 200, format!("LinkA {i}"), TEMPLATE_SIDE, 2, x0 + 200.0, y), 0, "linkStA {i}: {}", a.issues());
        let sa = a.last_stations()[0];
        let before_b = live(a);
        assert_eq!(a.add_route(&ends(free(x0, y + 110.0), free(x0 + 400.0, y + 110.0)), &[], 2, false), 0, "linkB {i}: {}", a.issues());
        let eb = added_edges(&before_b, a)[0];
        assert_eq!(a.add_station_as(2, eb, x0 + 200.0, y + 110.0, 200, format!("LinkB {i}"), TEMPLATE_SIDE, 2, x0 + 200.0, y + 110.0), 0, "linkStB {i}: {}", a.issues());
        let sb = a.last_stations()[0];
        pair_edges.extend(added_edges(&before, a));
        pair_stations.extend([sa, sb]);
        link_pairs.push((sa, sb));

        let x1 = bx + 5000.0;
        let before_s = live(a);
        assert_eq!(a.add_route(&ends(free(x1, y), free(x1 + 400.0, y)), &[], 2, false), 0, "sepA {i}: {}", a.issues());
        let sea = added_edges(&before_s, a)[0];
        assert_eq!(a.add_station_as(2, sea, x1 + 200.0, y, 200, format!("SepA {i}"), TEMPLATE_SIDE, 2, x1 + 200.0, y), 0, "sepStA {i}: {}", a.issues());
        let ssa = a.last_stations()[0];
        let before_sb = live(a);
        assert_eq!(a.add_route(&ends(free(x1, y + 60.0), free(x1 + 400.0, y + 60.0)), &[], 2, false), 0, "sepB {i}: {}", a.issues());
        let seb = added_edges(&before_sb, a)[0];
        assert_eq!(a.add_station_as(2, seb, x1 + 200.0, y + 60.0, 200, format!("SepB {i}"), TEMPLATE_SIDE, 2, x1 + 200.0, y + 60.0), 0, "sepStB {i}: {}", a.issues());
        let ssb = a.last_stations()[0];
        pair_edges.extend(added_edges(&before_s, a));
        pair_stations.extend([ssa, ssb]);
        sep_pairs.push((ssa, ssb));
    }
    assert_eq!(a.construct(&pair_edges, &pair_stations), 0, "construct pairs: {}", a.issues());
    for (i, (sa, sb)) in link_pairs.into_iter().enumerate() {
        assert_eq!(a.link_stations(sa, sb), 0, "link_stations {i}: {}", a.issues());
    }
    for (i, (ssa, ssb)) in sep_pairs.into_iter().enumerate() {
        assert_eq!(a.separate(ssa, ssb, &[ssa, ssb]), 0, "separate {i}: {}", a.issues());
    }

    // 4. 20 bus lines + 20 kept stops.
    let mut bus_ids = Vec::with_capacity(N);
    for i in 0..N {
        let x0 = bx + 6000.0;
        let y = by + i as f64 * 250.0;
        let lid = a.new_line_id();
        let pts = [x0, y, K_CORNER as f64, x0 + 1000.0, y, road_pt];
        assert_eq!(a.set_bus_line(lid, &pts, 600, 900, 1200, 0x2288cc, format!("Bus {i}")), 0, "bus {i}: {}", a.issues());
        bus_ids.push(lid);
        assert_eq!(a.name_keep(u32::MAX, x0 + 500.0, y, format!("Keep {i}")), 0, "keep {i}: {}", a.issues());
    }
    assert_eq!(a.construct_with_buses(&[], &[], &bus_ids), 0, "construct buses: {}", a.issues());

    // 5. 20 busways + 20 busway lines (same setup as t6427_a_bus_line_needs_the_busway_it_was_drawn_along).
    let mut busway_edges = Vec::with_capacity(N);
    let mut busway_lines = Vec::with_capacity(N);
    for i in 0..N {
        let x0 = bx + 8000.0;
        let y = by + i as f64 * 250.0;
        let before = live(a);
        a.set_route_kind(TrackKind::Busway as u8);
        assert_eq!(a.add_route(&ends(free(x0, y), free(x0 + 1000.0, y)), &[], 2, false), 0, "busway {i}: {}", a.issues());
        busway_edges.extend(added_edges(&before, a));
        a.set_route_kind(TrackKind::Regular as u8);
        let lid = a.new_line_id();
        let pts = [x0, y, K_CORNER as f64, x0 + 1000.0, y, busway_pt];
        assert_eq!(a.set_bus_line(lid, &pts, 480, 720, 960, 0x22aa66, format!("Busway {i}")), 0, "busway line {i}: {}", a.issues());
        busway_lines.push(lid);
    }
    assert_eq!(a.construct_with_buses(&busway_edges, &[], &busway_lines), 0, "construct busways: {}", a.issues());

    // 6. 20 ferry lines (40 ports).
    let mut ferry_ports = Vec::with_capacity(N * 2);
    let mut ferry_lines = Vec::with_capacity(N);
    for i in 0..N {
        let x0 = bx + 10000.0;
        let y = by + i as f64 * 250.0;
        assert_eq!(a.add_port(x0, y, x0, y + 20.0, format!("PortA {i}")), 0, "portA {i}: {}", a.issues());
        let pa = a.last_port();
        assert_eq!(a.add_port(x0 + 1000.0, y, x0 + 1000.0, y + 20.0, format!("PortB {i}")), 0, "portB {i}: {}", a.issues());
        let pb = a.last_port();
        let lid = a.new_line_id();
        let pts = [x0, y + 20.0, K_PORT as f64, 15.0, x0 + 1000.0, y + 20.0, K_PORT as f64, 15.0];
        assert_eq!(a.set_ferry_line(lid, &[pa, pb], &pts, 900, 1200, 1800, 0x3366dd, format!("Ferry {i}")), 0, "ferry {i}: {}", a.issues());
        ferry_ports.extend([pa, pb]);
        ferry_lines.push(lid);
    }
    assert_eq!(a.construct_with_buses(&[], &ferry_ports, &ferry_lines), 0, "construct ferries: {}", a.issues());

    // 7. 20 blueprint pieces and 20 blueprint stations.
    for i in 0..N {
        let x0 = bx + 12000.0;
        let y = by + i as f64 * 250.0;
        let before = live(a);
        assert_eq!(a.add_route(&ends(free(x0, y), free(x0 + 800.0, y)), &[], 2, false), 0, "bp track {i}: {}", a.issues());
        let e = added_edges(&before, a)[0];
        assert_eq!(a.add_station_as(2, e, x0 + 400.0, y, 200, format!("BPSt {i}"), TEMPLATE_SIDE, 2, x0 + 400.0, y), 0, "bp st {i}: {}", a.issues());
    }
}

/// Loaded NYC enriched with the player tools before copying (water and terrain off).
pub(crate) fn enriched_nyc() -> Option<TrackApi> {
    let nyc_path = kept_save(NYC_SAVE)?;
    let mut seed = super::mend::mend_tests::load_real(nyc_path.to_str().unwrap()).expect("T-007-real-nyc.save");
    enrich_nyc(&mut seed);
    Some(seed)
}

struct Copy0 {
    nodes: u32,
    edges: u32,
    lines: u32,
    stations: u32,
    keeps: u32,
    buildings: usize,
    ends: u32,
    bundles: u32,
    groups: u32,
    links: Vec<[u32; 2]>,
    apart: Vec<[u32; 2]>,
    move_plan: crate::track::net::MovePlan,
}

impl Copy0 {
    fn from_net(net: &Network) -> Self {
        let groups = net
            .line_group
            .iter()
            .copied()
            .chain(net.line_group_outer.iter().flat_map(|v| v.iter().map(|g| g.group)))
            .max()
            .unwrap_or(0)
            + 1;
        Self {
            nodes: net.node_count() as u32,
            edges: net.edge_count() as u32,
            lines: net.line_count() as u32,
            stations: net.stations.len() as u32,
            keeps: net.keeps.len() as u32,
            buildings: net.buildings.len(),
            ends: net.next_end.max(1),
            bundles: net.next_bundle.max(1),
            groups,
            links: net.links.clone(),
            apart: net.apart.clone(),
            move_plan: net.move_plan.clone(),
        }
    }
}

fn copy_width(net: &Network) -> f64 {
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    for n in 0..net.node_count() {
        if net.node_alive[n] {
            min_x = min_x.min(net.node_x[n]);
            max_x = max_x.max(net.node_x[n]);
        }
    }
    ((max_x - min_x + 20_000.0) / 1000.0).ceil() * 1000.0
}

/// Append copy `k` of copy 0's records through the network's setters, shifted east by `k * step`.
fn append_copy(net: &mut Network, base: &Copy0, k: usize, step: f64) {
    use crate::track::building::Building;
    use crate::track::bus::keep::KeepLink;
    use crate::track::geom::Corner;
    use crate::track::net::{path_edge, with_piece, PlannedShape, PlatformAt, Push, StationId};
    use crate::track::tracks::BlueprintNode;

    let ku = k as u32;
    let dx = k as f64 * step;
    let (n_off, e_off, l_off) = (ku * base.nodes, ku * base.edges, ku * base.lines);
    let (s_off, k_off) = (ku * base.stations, ku * base.keeps);
    let (end_off, b_off, g_off) = (ku * base.ends, ku * base.bundles, ku * base.groups);
    let remap_end = |id: u32| if id == 0 { 0 } else { id + end_off };
    let remap_group = |id: u32| if id == 0 { 0 } else { id + g_off };

    for n in 0..base.nodes {
        let Some(mut d) = net.node_data(n) else { continue };
        d.x += dx;
        net.set_node(n + n_off, Some(d)).expect("copy node");
    }
    for e in 0..base.edges {
        let Some(mut d) = net.edge_data(e) else { continue };
        d.a += n_off;
        d.b += n_off;
        for r in d.tracks.recs_mut() {
            r.end = [remap_end(r.end[0]), remap_end(r.end[1])];
        }
        let bps: Vec<BlueprintNode> = d
            .tracks
            .blueprint_nodes()
            .iter()
            .map(|bp| BlueprintNode {
                s: bp.s,
                node: bp.node + n_off,
                ends: bp.ends.iter().map(|&(key, [a, b])| (key, [remap_end(a), remap_end(b)])).collect(),
            })
            .collect();
        if !bps.is_empty() {
            d.tracks.set_blueprint_nodes(bps);
        }
        if d.bundle.is_some() {
            d.bundle.id += b_off;
        }
        for p in &mut d.pis {
            p.x += dx;
        }
        net.set_edge(e + e_off, Some(d)).expect("copy edge");
    }
    for n in 0..base.nodes {
        let cs = net.conns_at(n);
        if !cs.is_empty() {
            let shifted = cs.iter().map(|&(a, b)| (remap_end(a), remap_end(b))).collect();
            net.set_conns(n + n_off, shifted);
        }
    }
    for n in 0..base.nodes {
        let Some(mut d) = net.station_data(n) else { continue };
        let s = net.station_of(n).unwrap();
        d.id = Some(StationId(s.0 + s_off));
        d.at = d
            .at
            .iter()
            .map(|&PlatformAt::On { piece, key, along, face }| PlatformAt::On { piece: piece + e_off, key, along, face })
            .collect();
        if let Some([x, y]) = d.berth {
            d.berth = Some([x + dx, y]);
        }
        net.set_station(n + n_off, Some(d)).expect("copy station");
    }
    for s in 0..base.stations {
        let Some(st) = net.stations.get(s as usize).and_then(Option::as_ref) else { continue };
        if st.spread.is_empty() {
            continue;
        }
        let Some(&n0) = st.nodes.first() else { continue };
        let pushes: Vec<Push> = st.spread.iter().map(|&p| Push { piece: p.piece + e_off, ..p }).collect();
        net.set_station_spread(n0 + n_off, pushes);
    }
    for l in 0..base.lines {
        let Some(mut d) = net.line_data(l) else { continue };
        for n in &mut d.stops {
            *n += n_off;
        }
        for p in &mut d.path {
            *p = with_piece(*p, path_edge(*p) + e_off);
        }
        d.circuit.each_stop(|rs| {
            rs.node += n_off;
            rs.serves += n_off;
        });
        d.circuit.each_spot(|v| v.piece += e_off);
        for (n, _) in &mut d.only {
            *n += n_off;
        }
        if let Some(b) = &mut d.back {
            for p in &mut b.path {
                *p = with_piece(*p, path_edge(*p) + e_off);
            }
        }
        d.group = remap_group(d.group);
        for g in &mut d.outer {
            g.group = remap_group(g.group);
        }
        if let Some(br) = &mut d.bus {
            for p in &mut br.points {
                p[0] += dx;
            }
            for h in br.placed_mut() {
                h.p[0] += dx;
            }
            for at in br.stations_mut() {
                if let HandAt::Station(n) = at {
                    *n += n_off;
                }
            }
            for (p, ..) in &mut br.only {
                p[0] += dx;
            }
        }
        if let Some(fr) = &mut d.ferry {
            for p in &mut fr.points {
                p[0] += dx;
            }
        }
        for p in &mut d.xo_drops {
            p[0] += dx;
        }
        let running = !net.line_broken[l as usize];
        net.put_line_with_service(l + l_off, Some(d), running).expect("copy line");
    }
    for &[a, b] in &base.links {
        net.set_pair(false, [a + n_off, b + n_off], true);
    }
    for &[a, b] in &base.apart {
        net.set_pair(true, [a + n_off, b + n_off], true);
    }
    for id in 0..base.keeps {
        let Some(mut kp) = net.keep(id).cloned() else { continue };
        kp.x += dx;
        for lk in &mut kp.links {
            match lk {
                KeepLink::Station(n) => *n += n_off,
                KeepLink::Keep(kid) => *kid += k_off,
            }
        }
        net.set_keep(id + k_off, Some(kp)).expect("copy keep");
    }
    for i in 0..base.buildings {
        let b = net.buildings[i].as_ref().map(|bldg| Building {
            name: bldg.name.clone(),
            corners: bldg.corners.iter().map(|&[x, y]| [x + dx, y]).collect(),
        });
        net.buildings.push(b);
    }
    for (&n, &(x, y, lv)) in &base.move_plan.nodes {
        net.move_plan.nodes.insert(n + n_off, (x + dx, y, lv));
    }
    for (&e, shape) in &base.move_plan.edges {
        let pis = shape.pis.iter().map(|&p| Corner { x: p.x + dx, ..p }).collect();
        net.move_plan.edges.insert(e + e_off, PlannedShape { pis, ..shape.clone() });
    }
    for (&n, &mid) in &base.move_plan.anchors {
        net.move_plan.anchors.insert(n + n_off, mid);
    }
    for &root in &base.move_plan.off {
        let shifted = if root & 1 == 0 {
            ((root >> 1) + n_off) << 1
        } else {
            (((root >> 1) + e_off) << 1) | 1
        };
        net.move_plan.off.insert(shifted);
    }
}

/// Enriched NYC copied `copies` times side by side (water and terrain off), cached under
/// `artifacts/trainworld/save-size/nyc-x{copies}-{hash}.save`.
pub(crate) fn copied_city(copies: usize) -> Option<TrackApi> {
    assert!(copies >= 1);
    let path = copied_city_path(copies)?;
    if let Ok(bytes) = std::fs::read(&path) {
        let mut api = TrackApi::new(-73.985, 40.758, true);
        assert!(api.load(&bytes), "cached fixture {} loads", path.display());
        return Some(api);
    }
    let mut seed = enriched_nyc()?;
    let seed_auto = seed.auto_xos();
    let mut auto_xos = seed_auto.clone();
    if copies > 1 {
        let base = Copy0::from_net(&seed.w.net);
        let step = copy_width(&seed.w.net);
        for k in 1..copies {
            append_copy(&mut seed.w.net, &base, k, step);
            let e_off = k as u32 * base.edges;
            auto_xos.extend(seed_auto.iter().map(|&e| e + e_off));
        }
        seed.w.net.touch_all();
        let touch = seed.w.net.take_touch();
        seed.w.net.derive(&touch);
    }
    let raw = crate::track::save::encode_with_auto(&seed.w.net, &auto_xos);
    let mut api = TrackApi::new(seed.w.net.origin_lon, seed.w.net.origin_lat, seed.w.net.right_hand);
    assert!(api.load(&raw), "copied NYC x{copies} loads");
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let saved = api.save();
    let _ = std::fs::write(&path, &saved);
    Some(api)
}

/// Station tool preview rows past `ok` (`preview_station_pick[1..]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pick_rows(a: &mut TrackApi, edge: u32, x: f64, y: f64, platform: u16, template: u8, count: u8, px: f64, py: f64) -> Vec<f64> {
    let v = a.preview_station_pick(edge, x, y, platform, template, count, px, py);
    if v.len() > 1 { v[1..].to_vec() } else { vec![] }
}

/// The hover's boxes (`preview_boxes`), each `(piece, [left, right], platform line)`.
pub(crate) fn preview_boxes_of(a: &TrackApi) -> Vec<(u32, [f64; 2], Vec<f64>)> {
    let v = a.preview_boxes();
    let h = super::station_hover::STATION_BOX_HEADER;
    let (mut out, mut i) = (vec![], 0);
    while i + h <= v.len() {
        let len = v[i + 5] as usize;
        out.push((v[i] as u32, [v[i + 3], v[i + 4]], v[i + h..i + h + len].to_vec()));
        i += h + len;
    }
    out
}

/// Hover (`preview_station_pick`) then click (`add_station_as`) the same spot, assert the click succeeds and matches
/// the hover's new platforms (same tracks and middles) and joined station, and return the hover's rows past `ok`.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub(crate) fn hover_is_click(
    a: &mut TrackApi,
    edge: u32,
    x: f64,
    y: f64,
    platform: u16,
    template: u8,
    count: u8,
    px: f64,
    py: f64,
    name: &str,
) -> Vec<f64> {
    let preview = a.preview_station_pick(edge, x, y, platform, template, count, px, py);
    assert_eq!(preview.first().copied(), Some(1.0), "hover refused: {}", a.issue_kinds());
    let boxes = preview_boxes_of(a);
    let rows = preview[1..].to_vec();
    let h = super::stations::STATION_PICK_HEADER;
    let st = super::stations::STATION_PICK_STRIDE;
    let hover_joined = rows[0];
    let hover_new: Vec<(f64, f64)> = rows[h..]
        .chunks_exact(st)
        .filter(|r| r[5] == 1.0)
        .map(|r| ((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5))
        .collect();
    assert!(!hover_new.is_empty(), "hover drew no new platforms: {rows:?}");
    let hover_tracks: Vec<(u32, u8, f64)> = hover_new
        .iter()
        .map(|&(hx, hy)| {
            let net = &a.w.net;
            let mut best: Option<(f64, u32, u8, f64)> = None;
            for pe in 0..net.edge_count() as u32 {
                if !net.edge_ok(pe) {
                    continue;
                }
                let (ps, _) = net.project(pe, hx, hy);
                let (cx, cy, th) = crate::track::geom::pos_at(net.edge_pieces(pe), ps);
                let k = net.k_at(cy);
                for r in net.edge_recs[pe as usize].recs() {
                    let off = net.rail(pe, r.key).off_at(ps).own_line_m() * k;
                    let d = crate::track::frame::wrap_dx(hx - (cx - off * th.sin())).hypot(hy - (cy + off * th.cos())) / k;
                    if best.is_none_or(|b| d < b.0) {
                        best = Some((d, pe, r.key, ps));
                    }
                }
            }
            let (d, pe, key, ps) = best.expect("hover row must lie on a live track");
            assert!(d < 0.25, "hover row ({hx}, {hy}) not on any track (nearest piece {pe} key {key}, d={d})");
            (pe, key, ps)
        })
        .collect();
    let before_have: Vec<(u32, Vec<(u32, u8)>)> = (0..a.w.net.node_count() as u32)
        .filter(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0)
        .map(|n| {
            let ks = a.w.net.station_data(n).map_or(vec![], |d| {
                d.at.all().map(|&crate::track::net::PlatformAt::On { piece, key, .. }| (piece, key)).collect()
            });
            (n, ks)
        })
        .collect();

    assert_eq!(a.add_station_as(3, edge, x, y, platform, name.into(), template, count, px, py), 0, "click refused: {}", a.issues());
    let placed = a.last_stations();
    assert!(!placed.is_empty(), "click placed no stations");

    // Each box's line middle (half arc length of the first track's polyline) must match the placed anchor on the box's
    // piece (or `placed[0]` where the click made none there).
    for (piece, _, way) in &boxes {
        let n_rows = way.first().copied().unwrap_or(0.0) as usize;
        let pt_base = 1 + n_rows * 4;
        if n_rows < 1 || way.len() < pt_base + 3 {
            continue;
        }
        let first_pt = way[3] as usize;
        let pt_count = way[4] as usize;
        if pt_count >= 2 && way.len() >= pt_base + (first_pt + pt_count) * 3 {
            let pt = |i: usize| {
                let b = pt_base + (first_pt + i) * 3;
                (way[b], way[b + 1])
            };
            let total: f64 = (1..pt_count)
                .map(|i| {
                    let (ax, ay) = pt(i - 1);
                    let (bx, by) = pt(i);
                    crate::track::frame::wrap_dx(bx - ax).hypot(by - ay)
                })
                .sum();
            let mut acc = 0.0;
            let (mut wx, mut wy) = pt(0);
            for i in 1..pt_count {
                let (ax, ay) = pt(i - 1);
                let (bx, by) = pt(i);
                let seg = crate::track::frame::wrap_dx(bx - ax).hypot(by - ay);
                if acc + seg >= total * 0.5 && seg > 0.0 {
                    let t = (total * 0.5 - acc) / seg;
                    wx = ax + crate::track::frame::wrap_dx(bx - ax) * t;
                    wy = ay + (by - ay) * t;
                    break;
                }
                acc += seg;
            }
            let primary = placed
                .iter()
                .copied()
                .find(|&m| a.w.net.anchor_of(m).is_some_and(|(pe, _)| pe == *piece))
                .unwrap_or(placed[0]);
            if let Some((home, mid)) = a.w.net.anchor_of(primary) {
                let (proj_s, _) = a.w.net.project(home, wx, wy);
                assert!((proj_s - mid).abs() < 0.2, "preview box mid {proj_s} != placed mid {mid} on piece {home}");
            }
        }
    }

    if hover_joined >= 0.0 {
        let j = hover_joined as u32;
        let j_sid = a.w.net.station_of(j);
        assert!(
            placed.iter().any(|&m| m == j || a.w.net.station_of(m) == j_sid),
            "hover joined {j} ({j_sid:?}) but click placed {placed:?}"
        );
    } else {
        for &m in &placed {
            assert!(!before_have.iter().any(|&(n, _)| n == m), "hover said new station (-1), but click joined existing {m}");
        }
    }

    let net = &a.w.net;
    let mut click_new: Vec<(u32, u8, f64)> = vec![];
    for &m in &placed {
        let prev = before_have.iter().find(|&&(n, _)| n == m).map(|x| x.1.as_slice()).unwrap_or(&[]);
        let Some((_, mid)) = net.anchor_of(m) else { continue };
        let Some(d) = net.station_data(m) else { continue };
        for &crate::track::net::PlatformAt::On { piece, key, .. } in d.at.all() {
            if !prev.contains(&(piece, key)) {
                click_new.push((piece, key, mid));
            }
        }
    }
    assert_eq!(hover_tracks.len(), click_new.len(), "hover new count {} != click new count {}", hover_tracks.len(), click_new.len());
    let mut used = vec![false; hover_tracks.len()];
    for &(piece, key, mid) in &click_new {
        let idx = hover_tracks
            .iter()
            .enumerate()
            .find(|&(i, &(hp, hk, hs))| !used[i] && hp == piece && hk == key && (hs - mid).abs() < 0.05)
            .map(|(i, _)| i);
        assert!(
            idx.is_some(),
            "no hover row matched click platform on piece {piece} key {key} mid {mid}; hover_tracks={hover_tracks:?}"
        );
        used[idx.unwrap()] = true;
    }
    rows
}

/// The slot of piece `e`'s track running `way`.
pub(crate) fn slot(a: &TrackApi, e: u32, way: u8) -> u8 {
    a.w.net.slot_ways(e).iter().position(|&w| w == way).unwrap() as u8
}
