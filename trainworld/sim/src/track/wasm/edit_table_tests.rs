use super::offset_tests::snapshot_rails;
use crate::track::net::{face_plan, path_dir, path_edge, path_key, CrossKind, Network, PlatformAt, FACE_LEFT, FACE_RIGHT};
use crate::track::params::{TrackKind, TrainType, LEVEL_H, PLATFORM_STRIP_MIN_M, TRACK_PITCH_M};
use crate::track::world::Op;
use crate::track::wasm::draw::{TEMPLATE_ISLAND, TEMPLATE_OUTER, TEMPLATE_SIDE};
use crate::track::wasm::polylines::polylines_tests::i5_breaks;
use crate::track::wasm::test_util::{api_rich, at_node, dist_to, ends, free, from_old_save, lay_ramp_at, live, node_near, scenes::piece_near, unlisted_crossings};
use crate::track::wasm::TrackApi;
use std::collections::BTreeMap;
use Edit::*;

struct Layout {
    api: TrackApi,
    piece: u32,
    station: u32,
    stretch: Vec<u32>,
}

#[derive(Clone, Debug)]
enum Edit {
    Add(i32),
    Delete(Vec<u8>),
    DeleteAll(Vec<u8>),
    DeleteSouth,
    Station(Vec<u8>, u32),
    Whole(u8),
    Branch,
    StationShortcut,
    /// A branch from the station's marker (or its track at y `click`), naming no track, to (-350, `to`), whose junction
    /// is at (0, `lands`); `back` draws it from the far end.
    Unnamed { click: Option<f64>, to: f64, lands: f64, back: bool },
    /// Track drawn with one end clicked at y `click` of the track on x = 0, whose junction is within `by` m of y `lands`.
    Near { draw: Draw, click: f64, lands: f64, by: f64 },
    /// Add a point on the track on x = 0 at y.
    Point(f64),
    ReusePoint(f64),
    CloseBranch,
    /// Draw a branch starting on the first crossover single in the network.
    BranchCrossover,
    /// Move `piece` to level `lv`, checking that undo and redo match.
    Level(f64),
    Construct,
    Lengthen(u16),
    RemoveStation,
    /// Click the station for line 0.
    Stop,
    Undo,
}

#[derive(Clone, Copy, Debug)]
enum Draw {
    /// A branch to this point.
    To(f64, f64),
    /// A crossover to the other track at this y.
    Crossover(f64),
    /// A merge from the free track of the double ending at (0, 0) onto the single track past it.
    Merge,
}

/// `Near`: the hover shows what the click lays, undo and redo give back exactly what was there, no track already there moves.
fn draw_near(a: &mut TrackApi, draw: Draw, click: f64, lands: f64, by: f64) -> u32 {
    let on = |a: &TrackApi, x: f64, y: f64| [2.0, piece_near(a, 0.0, y) as f64, x, y, 0.0];
    let (mut join, mut pick) = (vec![], None);
    let route = match draw {
        Draw::To(x, y) => ends(on(a, 0.0, click), free(x, y)),
        Draw::Crossover(to) => {
            join = vec![-2.0, click, 2.0, to];
            ends(on(a, -2.0, click), on(a, 2.0, to))
        }
        Draw::Merge => {
            let (net, joint) = (&a.w.net, node_near(a, 0.0, 0.0));
            let end = |y: f64| {
                let e = piece_near(a, 0.0, y);
                e << 1 | u32::from(net.edge_b[e as usize] == joint)
            };
            let (wide, tail) = (end(50.0), end(-50.0));
            let slot = 1 - net.linked_slot(tail, 0, wide).expect("the tail carries on one track");
            let onto = on(a, 0.0, click);
            pick = Some([(wide >> 1) as f64, slot as f64, net.port_s(joint, wide), onto[1], 0.0, net.project(onto[1] as u32, 0.0, click).0]);
            ends(at_node(a, joint), onto)
        }
    };
    let aim = |a: &mut TrackApi| {
        a.set_route_join(&join);
        if let Some(p) = pick { a.set_route_pick(&p); }
    };
    let (rails, save) = (snapshot_rails(&a.w.net, 5.0), a.save());
    aim(a);
    let hover = a.preview_route(&route, &[], 1, false);
    aim(a);
    let code = a.add_route(&route, &[], 1, false);
    a.set_route_join(&[]);
    assert_eq!(hover[0] == 1.0, code == 0, "{draw:?} at {click}: the hover and the click disagree: {}", a.issue_kinds());
    if code != 0 {
        return code;
    }
    let net = &a.w.net;
    let (first, last) = (a.route_pieces[0], *a.route_pieces.last().unwrap());
    match draw {
        Draw::To(..) => {}
        Draw::Crossover(_) => assert!(net.is_crossover_single(first), "laid as a crossover"),
        Draw::Merge => assert!(net.host_run(first).is_some_and(|r| r.tail) && !net.is_crossover_single(first), "laid as a merge"),
    }
    let laid: Vec<_> = [first, last].iter().flat_map(|&e| [0, 1].map(|w| net.end_node(e, w) as usize)).map(|n| [net.node_x[n], net.node_y[n]]).collect();
    // (a single track drawn on from a double has its middle line up to half a double's width off x = 0)
    assert!(laid.iter().any(|p| p[0].abs() < 4.0 && (p[1] - lands).abs() < by), "{draw:?} at {click}: no junction at y {lands}: {laid:?}");
    // The hover's line, as x, y, height after its vertices (`preview_route`).
    let line = &hover[5 + 4 * hover[3] as usize..];
    let shown = [line[1], line[line.len() - 2]];
    assert!(shown.iter().any(|y| laid.iter().any(|p| (p[1] - lands).abs() < by && (y - p[1]).abs() < 0.1)),
        "{draw:?} at {click}: the hover ends at y {shown:?}, the click at {laid:?}");
    let after = snapshot_rails(net, 5.0);
    for (e, key, pts) in &rails {
        // (a point may be on another piece now, where the edit cut its own)
        let off = pts.iter().map(|&p| after.iter().map(|r| dist_to(p, &r.2)).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
        assert!(off < 0.001, "{draw:?} at {click}: track {key} of piece {e} moved by {off} m");
    }
    let drawn = a.save();
    assert_eq!(a.undo(), 0, "{}", a.issue_kinds());
    assert!(a.save() == save, "{draw:?} at {click}: undo leaves something");
    assert_eq!(a.redo(), 0, "{}", a.issue_kinds());
    assert!(a.save() == drawn, "{draw:?} at {click}: redo differs");
    0
}

impl Edit {
    fn apply(&self, layout: &mut Layout) -> u32 {
        let Layout { api, piece, station, stretch } = layout;
        match self {
            Add(side) => api.add_track(&[*piece], *side),
            Delete(slots) => api.delete_station_track(&vec![*piece; slots.len()], slots, &[], u32::MAX),
            DeleteAll(slots) => {
                let edges: Vec<_> = stretch.iter().flat_map(|&e| slots.iter().map(move |_| e)).collect();
                api.delete_station_track(&edges, &slots.repeat(stretch.len()), &[], u32::MAX)
            }
            DeleteSouth => api.delete_station_track(&[stretch[1]], &[8], &[], u32::MAX),
            Station(slots, part) => api.delete_station_track(&vec![*piece; slots.len()], slots,
                &vec![*part; slots.len()], *station),
            Whole(slot) => api.delete_station_track(&[*piece], &[*slot], &[u32::MAX], u32::MAX),
            Branch => {
                let from = at_node(api, node_near(api, 0.0, 0.0));
                api.add_route(&ends(from, free(350.0, -700.0)), &[], 1, false)
            }
            StationShortcut => {
                let far = piece_near(api, 720.0, -800.0);
                assert_ne!(far, *piece);
                let route = ends(at_node(api, *station), [2.0, far as f64, 720.0, -800.0, 0.0]);
                let hover = api.preview_route(&route, &[], 1, false);
                let code = api.add_route(&route, &[], 1, false);
                assert_eq!(hover[0] == 1.0, code == 0);
                if code == 0 {
                    assert!(!api.w.net.is_crossover_single(api.route_pieces[0]));
                }
                code
            }
            Unnamed { click, to, lands, back } => {
                let near = click.map_or_else(|| at_node(api, *station), |y| [2.0, piece_near(api, 0.0, y) as f64, 0.0, y, 0.0]);
                let far = free(-350.0, *to);
                let code = api.add_route(&if *back { ends(far, near) } else { ends(near, far) }, &[], 1, false);
                let net = &api.w.net;
                let at = |n: u32| [net.node_x[n as usize], net.node_y[n as usize]];
                let joined: Vec<_> = api.route_pieces.iter().flat_map(|&e| [0, 1].map(|w| at(net.end_node(e, w)))).collect();
                assert!(code != 0 || joined.iter().any(|p| p[0].hypot(p[1] - lands) < 1.0), "no junction at y {lands}: {joined:?}");
                code
            }
            Near { draw, click, lands, by } => draw_near(api, *draw, *click, *lands, *by),
            Point(y) => {
                let save = api.save();
                let code = api.add_point(piece_near(api, 0.0, *y), 0.0, *y);
                if code == 0 {
                    let drawn = api.save();
                    assert!(drawn != save && !api.last_noop(), "no point added at {y}");
                    assert_eq!(api.undo(), 0);
                    assert!(api.save() == save);
                    assert_eq!(api.redo(), 0);
                    assert!(api.save() == drawn);
                }
                code
            }
            ReusePoint(y) => {
                let save = api.save();
                let code = api.add_point(piece_near(api, 0.0, *y), 0.0, *y);
                assert!(api.save() == save && (code != 0 || api.last_noop()), "point at {y} changed the track");
                code
            }
            CloseBranch => {
                let on = |y| [2.0, *piece as f64, 0.0, y, 0.0];
                let ends = ends(on(0.0), on(3.0));
                let pis = [350.0, 350.0, 100.0, 0.0];
                let hover = api.preview_route(&ends, &pis, 1, false);
                let code = api.add_route(&ends, &pis, 1, false);
                assert_eq!(hover[0] == 1.0, code == 0);
                code
            }
            BranchCrossover => {
                let xo = (0..api.w.net.edge_count() as u32).find(|&e| api.w.net.is_crossover_single(e)).expect("a crossover single");
                let (x, y, _) = crate::track::geom::pos_at(api.w.net.edge_pieces(xo), api.w.net.edge_len[xo as usize] * 0.5);
                api.add_route(&ends([2.0, xo as f64, x, y, 0.0], free(-350.0, -700.0)), &[], 1, false)
            }
            Level(lv) => {
                let save = api.save();
                let code = api.set_edges_level(&[*piece], *lv);
                if code == 0 {
                    let moved = api.save();
                    assert_eq!(api.undo(), 0, "{}", api.issue_kinds());
                    assert!(api.save() == save, "level {lv}: undo leaves something");
                    assert_eq!(api.redo(), 0, "{}", api.issue_kinds());
                    assert!(api.save() == moved, "level {lv}: redo differs");
                }
                code
            }
            Construct => api.construct_all(),
            Lengthen(len) => api.set_station_props(*station, *len, "S".into()),
            RemoveStation => api.remove_station(*station),
            Stop => api.add_stop(0, *station),
            Undo => api.undo(),
        }
    }
}

#[derive(Debug, PartialEq)]
enum Outcome {
    Laid,
    Refused(String),
}

struct Row {
    id: String,
    build: Box<dyn FnOnce() -> Layout>,
    steps: Vec<(Edit, Outcome)>,
    held: Option<&'static str>,
}

impl Row {
    fn laid(id: String, build: impl FnOnce() -> Layout + 'static, edits: Vec<Edit>) -> Self {
        Self { id, build: Box::new(build), steps: edits.into_iter().map(|e| (e, Outcome::Laid)).collect(), held: None }
    }
    fn refused(id: String, build: impl FnOnce() -> Layout + 'static, edit: Edit, why: &str) -> Self {
        Self { id, build: Box::new(build), steps: vec![(edit, Outcome::Refused(why.into()))], held: None }
    }
}

fn run_rows(group: &str, rows: Vec<Row>) {
    let mut failures = Vec::new();
    for Row { id, build, steps, held } in rows {
        let mut layout = build();
        let a = &layout.api;
        let ran: Vec<_> = (0..a.w.net.line_count() as u32).filter(|&l| a.line_running(l)).collect();
        let gaps = i5_breaks(a).1;
        let before = snapshot_rails(&a.w.net, 5.0);
        let mut faults = Vec::new();
        for (i, (edit, expected)) in steps.into_iter().enumerate() {
            let label = format!("step {} {edit:?}", i + 1);
            let saved = matches!(expected, Outcome::Refused(_)).then(|| snapshot_rails(&layout.api.w.net, 5.0));
            let (code, breaks) = TrackApi::collect_breaks(|| edit.apply(&mut layout));
            let a = &layout.api;
            if saved.is_some_and(|rails| rails != snapshot_rails(&a.w.net, 5.0)) {
                faults.push(format!("{label}: refused edit changed rails"));
            }
            let actual = if code == 0 { Outcome::Laid } else { Outcome::Refused(a.issue_kinds()) };
            if actual != expected {
                let why = match (&expected, &actual) {
                    (Outcome::Refused(_), Outcome::Laid) => "a refusal went: make this row Laid and give it the follow-on edits",
                    _ => "unexpected outcome",
                };
                failures.push(format!("{id} {label}: {why}, {expected:?} -> {actual:?}"));
            }
            faults.extend(breaks.iter().map(|b| format!("{label}: {b:?}")));
            for &l in &ran {
                if !a.line_running(l) {
                    faults.push(format!("{label}: line {l} stopped"));
                }
            }
            for gap in i5_breaks(a).1 {
                if !gaps.contains(&gap) {
                    faults.push(format!("{label}: I5 {gap}"));
                }
            }
            if let Some(gap) = overlap(&a.w.net, &before) {
                faults.push(format!("{label}: {gap}"));
            }
            faults.extend(unlisted_crossings(&a.w.net).iter().map(|x| format!("{label}: {x}")));
        }
        let (_, breaks) = TrackApi::collect_breaks(|| drop(layout));
        faults.extend(breaks.iter().map(|b| format!("on drop: {b:?}")));
        match held {
            Some(task) if faults.is_empty() => failures.push(format!("{id}: {task} no longer faults here: clear held")),
            None => failures.extend(faults.iter().map(|f| format!("{id}: {f}"))),
            _ => {}
        }
    }
    assert!(failures.is_empty(), "{group}:\n{}", failures.join("\n"));
}

type Rail = (u32, u8, Vec<[f64; 2]>);

fn overlap(net: &Network, before: &[Rail]) -> Option<String> {
    let rails = snapshot_rails(net, 5.0);
    for (e, key, pts) in &rails {
        let known = before.iter().any(|r| r.0 == *e);
        if before.iter().any(|(old, k, path)| k == key && (*old == *e ||
            (!known && dist_to(pts[pts.len()/2], path) < net.k_at(pts[0][1])))) {
            continue;
        }
        let tracks = &net.edge_recs[*e as usize];
        let platforms = net.platforms_on(*e, 0.0);
        for (_, other, line) in rails.iter().filter(|r| r.0 == *e && r.1 != *key) {
            let left = tracks.slot_of(*key) < tracks.slot_of(*other);
            let mut spans = Vec::new();
            for p in &platforms {
                for (_, q) in net.node_platforms(p.node) {
                    let Some(PlatformAt::On { key: own, face, .. }) = q.at() else { continue };
                    let Some(k) = crate::track::net::Network::key_on(&p.own, &p.keys, own) else { continue };
                    if k != *key && k != *other { continue; }
                    let toward_left = left ^ (k == *key) ^ p.flip;
                    if (face | face_plan(face)) & if toward_left { FACE_LEFT } else { FACE_RIGHT } != 0 {
                        spans.push((p.mid, net.platform_len(p.node) as f64 / 2.0));
                    }
                }
            }
            for &xy in &pts[1..pts.len()-1] {
                let s = net.project(*e, xy[0], xy[1]).0;
                if s < 5.0 || net.edge_len[*e as usize] - s < 5.0 { continue; }
                let gap = dist_to(xy, line) / net.k_at(xy[1]);
                let min = if spans.iter().any(|&(mid, half)| (mid - s).abs() <= half) {
                    TRACK_PITCH_M + PLATFORM_STRIP_MIN_M - 0.1
                } else { TRACK_PITCH_M - 0.5 };
                if gap < min {
                    return Some(format!("piece {e}, new rail {key} to {other} at {s:.2} m: {gap:.3} m < {min} m"));
                }
            }
        }
    }
    None
}

fn route(a: &mut TrackApi, from: [f64; 5], to: [f64; 5], tracks: u8) -> u32 {
    assert_eq!(a.add_route(&ends(from, to), &[], tracks, false), 0, "route {from:?} to {to:?}: {}", a.issue_kinds());
    a.route_pieces[0]
}

fn extend(a: &mut TrackApi, e: u32, x: f64, y: f64, n: u8) -> u32 {
    let from = at_node(a, a.w.net.edge_b[e as usize]);
    route(a, from, free(x, y), n)
}

fn fork(a: &mut TrackApi, e: u32, n: u8, straight: f64, away: (f64, f64)) -> [u32; 2] {
    let r = if n == 2 { 1 } else { 2 };
    let len = a.w.net.edge_len[e as usize];
    let mut branch = |first: u8, count: u8, x, y| {
        let last = if count > 1 { (first + count - 1) as f64 } else { -1.0 };
        a.set_route_pick(&[e as f64, first as f64, len, last, -1.0, 0.0, 0.0, -1.0]);
        extend(a, e, x, y, count)
    };
    [branch(r, n - r, 0.0, straight), branch(0, r, away.0, away.1)]
}

#[derive(Clone, Copy)]
enum Past {
    Through,
    Joint(i32),
    Fork(i32),
}

#[derive(Clone, Copy)]
struct Shape {
    n: u8,
    template: u8,
    past: Past,
}

impl Shape {
    fn station_table(self) -> Layout {
        let Self { n, template, past } = self;
        let mut a = api_rich();
        a.set_auto_crossovers(false);
        let end = if matches!(past, Past::Through) { -900.0 } else { 0.0 };
        let piece = route(&mut a, free(0.0, 900.0), free(0.0, end), n);
        let at = match past {
            Past::Through => 0.0,
            Past::Joint(d) => {
                extend(&mut a, piece, 0.0, -900.0, n);
                100.0 + d as f64
            }
            Past::Fork(d) => {
                fork(&mut a, piece, n, -900.0, (350.0, -700.0));
                100.0 + d as f64
            }
        };
        assert_eq!(a.add_station_as(2, piece, 0.0, at, 200, "S".into(), template, n, 0.0, at), 0, "{}", a.issue_kinds());
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        Layout { station: node_near(&a, 0.0, at), api: a, piece, stretch: vec![] }
    }

    fn row(self, action: String, edits: Vec<Edit>) -> Row {
        let tmpl = match self.template {
            TEMPLATE_SIDE => "side", TEMPLATE_ISLAND => "island", TEMPLATE_OUTER => "outer", _ => unreachable!(),
        };
        let past = match self.past {
            Past::Through => "no joint".into(),
            Past::Joint(d) => format!("plain joint {d} m past"),
            Past::Fork(d) => format!("fork {d} m past"),
        };
        Row::laid(format!("{} tracks, {tmpl}, {past}, {action}", self.n), move || self.station_table(), edits)
    }
}

fn shapes(counts: &[u8], pasts: &[Past]) -> Vec<Shape> {
    let mut shapes = vec![];
    for template in [TEMPLATE_SIDE, TEMPLATE_ISLAND, TEMPLATE_OUTER] {
        for &n in counts {
            for &past in pasts {
                shapes.push(Shape { n, template, past });
            }
        }
    }
    shapes
}

#[test]
fn branch_off_a_station() {
    let mut rows = vec![];
    for shape in shapes(&[2, 4], &[Past::Joint(30), Past::Joint(50), Past::Joint(100)]) {
        rows.push(shape.row("branch".into(), vec![Branch]));
        rows.push(shape.row("branch and lengthen".into(), vec![Branch, Lengthen(280)]));
        rows.push(shape.row("branch and remove".into(), vec![Branch, RemoveStation]));
    }
    for n in [2, 4] {
        let shape = Shape { n, template: TEMPLATE_OUTER, past: Past::Fork(8) };
        for (back, name) in [(false, "from"), (true, "to")] {
            let branch = || Unnamed { click: None, to: -700.0, lands: 0.0, back };
            rows.push(shape.row(format!("branch {name} the station and undo"), vec![branch(), Undo]));
            rows.push(shape.row(format!("branch {name} the station and remove"), vec![branch(), RemoveStation]));
        }
    }
    for (back, name) in [(false, "from"), (true, "to")] {
        let branch = || Unnamed { click: Some(-168.0), to: 700.0, lands: 175.0, back };
        rows.push(Row::laid(format!("over a crossover, branch {name} the far piece and undo"), over_a_crossover, vec![branch(), Undo]));
        rows.push(Row::laid(format!("over a crossover, branch {name} the far piece and remove"), over_a_crossover, vec![branch(), RemoveStation]));
    }
    rows.extend(near_a_junction());
    run_rows("branch off a station", rows);
}

/// docs/ui-building.md "Drawing track" (T-8668): a run into a station leaves it past the platform's end on the side it goes on to.
#[test]
fn t8668_a_run_goes_on_past_a_stations_far_end() {
    let lone = |n: u8| move || {
        let mut a = api_rich();
        assert_eq!(a.add_free_station(&ends(free(0.0, 110.0), free(0.0, -110.0)), n, 200, "S".into()), 0, "{}", a.issue_kinds());
        (a, n)
    };
    let through = || (Shape { n: 2, template: TEMPLATE_SIDE, past: Past::Through }.station_table().api, 2);
    let dead_end = || {
        let mut a = api_rich();
        let e = route(&mut a, free(0.0, 900.0), free(0.0, 0.0), 2);
        let end = a.w.net.edge_b[e as usize];
        assert_eq!(a.add_station(1, end, 0.0, 0.0, 200, "S".into()), 0, "{}", a.issue_kinds());
        (a, 2)
    };
    let layouts: [(&str, Box<dyn Fn() -> (TrackApi, u8)>); 4] = [
        ("on long track", Box::new(through)),
        ("on its own", Box::new(lone(2))),
        ("on single track", Box::new(lone(1))),
        ("at a dead end", Box::new(dead_end)),
    ];
    for (name, build) in layouts {
        for side in [1.0, -1.0] {
            let (mut a, n) = build();
            let station = a.last_stations()[0];
            let net = &a.w.net;
            assert!(net.anchor_of(station).is_some(), "{name}: the node is the platforms' middle");
            let (mid, half) = (net.node_y[station as usize], net.platform_len(station) as f64 / 2.0);
            let far = |way: f64| free(-350.0, mid + way * 800.0);
            let to = at_node(&a, station);
            route(&mut a, far(side), to, n);
            let next = a.route_next();
            assert_eq!(next, station, "{name} from {side}: the run goes on from the station");
            // Back out on the side it came in on: where it would from the segment's end, at most 8 m on.
            let joint = a.route_end();
            let [old, new] = [joint, next].map(|n0| {
                let from = at_node(&a, n0);
                route(&mut a, from, free(350.0, mid + side * 800.0), n);
                let y = a.w.net.node_y[a.w.net.end_node(a.route_pieces[0], 0) as usize];
                assert_eq!(a.undo(), 0, "{}", a.issue_kinds());
                y
            });
            let at = a.w.net.node_y[joint as usize];
            assert!((new - old).abs() < 0.01 && (new - at).abs() < 8.0, "{name} from {side}: from the station {new}, from the end {old}, the end {at}");
            for again in [false, true] {
                let from = at_node(&a, next);
                route(&mut a, from, far(-side), n);
                let net = &a.w.net;
                let ys: Vec<f64> = a.route_pieces.iter().flat_map(|&e| {
                    let len = net.edge_len[e as usize];
                    (0..=40).map(move |k| crate::track::geom::pos_at(net.edge_pieces(e), len * f64::from(k) / 40.0).1)
                }).collect();
                assert!(ys.iter().all(|y| (mid - y) * side > half), "{name} from {side}, again {again}: the next segment lies over the platforms: {ys:?}");
                if !again { assert_eq!(a.undo(), 0, "{}", a.issue_kinds()); }
            }
        }
    }
}

/// docs/ui-building.md "Drawing track" (T-8668): a run goes on from the end of a crossover placed after a segment into a station.
#[test]
fn t8668_a_run_goes_on_from_a_crossovers_end() {
    let Layout { api: mut a, station, .. } = Shape { n: 2, template: TEMPLATE_SIDE, past: Past::Through }.station_table();
    let to = at_node(&a, station);
    route(&mut a, free(-350.0, 800.0), to, 2);
    assert_eq!(a.route_next(), station);
    let on = |a: &TrackApi, x: f64, y: f64| [2.0, piece_near(a, 0.0, y) as f64, x, y, 0.0];
    let cut = ends(on(&a, -2.0, -300.0), on(&a, 2.0, -380.0));
    a.set_route_join(&[-2.0, -300.0, 2.0, -380.0]);
    assert_eq!(a.add_route(&cut, &[], 1, false), 0, "{}", a.issue_kinds());
    a.set_route_join(&[]);
    assert!(a.w.net.is_crossover_single(a.route_pieces[0]), "laid as a crossover");
    let next = a.route_next();
    assert_eq!(next, a.route_end());
    let from = at_node(&a, next);
    let e = route(&mut a, from, free(350.0, -800.0), 1);
    let start = a.w.net.end_node(e, 0) as usize;
    assert!((a.w.net.node_y[start] + 380.0).abs() < 10.0, "starts at y {}", a.w.net.node_y[start]);
}

/// T-7411: clicks under 5 m from a junction, planned or built, land the same.
fn near_a_junction() -> Vec<Row> {
    // A built double on x = 0 (`tail`: single track south of y = 0) with branches planned at these y to these points.
    let host = |corner: &'static [f64], tail: bool, branches: &'static [(f64, [f64; 2])], built: bool| move || {
        let mut a = api_rich();
        a.set_auto_crossovers(false);
        let end = if tail { free(0.0, 0.0) } else if corner.is_empty() { free(0.0, -900.0) } else { free(900.0, -900.0) };
        assert_eq!(a.add_route(&ends(free(0.0, 900.0), end), corner, 2, false), 0, "{}", a.issue_kinds());
        let piece = a.route_pieces[0];
        if tail {
            a.set_route_join(&[0.0, 0.0, f64::NAN, f64::NAN]);
            extend(&mut a, piece, 0.0, -900.0, 1);
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        for &(y, [tx, ty]) in branches {
            let e = piece_near(&a, 0.0, y);
            route(&mut a, [2.0, e as f64, 0.0, y, 0.0], free(tx, ty), 1);
        }
        if built { assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds()); }
        Layout { station: u32::MAX, api: a, piece, stretch: vec![] }
    };
    const NORTH: [f64; 2] = [350.0, 700.0];
    const SOUTH: [f64; 2] = [350.0, -700.0];
    let near = |draw: Draw, click: f64, lands: f64| vec![Near { draw, click, lands, by: 0.05 }, Construct];
    let mut rows = vec![];
    for (built, name) in [(false, "planned"), (true, "built")] {
        for (click, lands) in [(-1.0, -5.1), (-3.0, -5.1), (-4.9, -5.1), (3.0, 5.1)] {
            rows.push(Row::laid(format!("branch at {click} m from a {name} junction"),
                host(&[], false, &[(0.0, NORTH)], built), near(Draw::To(-350.0, -700.0), click, lands)));
        }
        rows.push(Row::laid(format!("crossover at 3 m from a {name} junction"),
            host(&[], false, &[(0.0, NORTH)], built), near(Draw::Crossover(-153.0), -3.0, -5.1)));
        rows.push(Row::laid(format!("merge at 3 m from a {name} junction"),
            host(&[], true, &[(-400.0, SOUTH)], built), near(Draw::Merge, -397.0, -394.9)));
        for (click, lands) in [(-3.0, 0.0), (-6.0, -9.0)] {
            rows.push(Row::laid(format!("branch at {click} m between {name} junctions 9 m apart"),
                host(&[], false, &[(0.0, NORTH), (-9.0, SOUTH)], built), near(Draw::To(-350.0, -700.0), click, lands)));
        }
        rows.push(Row::laid(format!("branch midway between {name} junctions 10.1 m apart"),
            host(&[], false, &[(0.0, NORTH), (-10.1, SOUTH)], built), near(Draw::To(-350.0, -700.0), -5.05, -5.05)));
    }
    // The platform and its clearance end 105 m south, 3 m short of the planned junction.
    for (back, name) in [(false, "from"), (true, "to")] {
        let station = Shape { n: 2, template: TEMPLATE_SIDE, past: Past::Through };
        rows.push(Row::laid(format!("branch {name} a station whose platform ends just short of a planned junction"), move || {
            let mut l = station.station_table();
            let e = piece_near(&l.api, 0.0, -108.0);
            route(&mut l.api, [2.0, e as f64, 0.0, -108.0, 0.0], free(350.0, -800.0), 1);
            l
        }, vec![Unnamed { click: None, to: -700.0, lands: -108.0, back }, Undo]));
    }
    // A curve that starts 4 m past the junction, where a cut 5 m past it would snap back to.
    const CURVED: &[f64] = &[0.0, -400.0, 300.0, 0.0];
    let a = host(CURVED, false, &[], false)().api;
    let curve = 900.0 - a.w.net.edge_pieces(piece_near(&a, 0.0, 900.0)).iter().find(|p| p.k != 0.0).unwrap().s0;
    // On a whole host a cut up to about 8 m into the curve still snaps to its start, so past a planned junction it goes
    // 5 to 15 m along; a built one leaves the curve's start too near the piece's end to snap to.
    for (built, name, lands, by) in [(true, "built", curve - 2.1, 0.05), (false, "planned", curve - 6.0, 5.0)] {
        rows.push(Row::laid(format!("branch at 3 m from a {name} junction, short of a curve"), move || {
            let mut l = host(CURVED, false, &[], false)();
            let e = piece_near(&l.api, 0.0, curve + 4.0);
            route(&mut l.api, [2.0, e as f64, 0.0, curve + 4.0, 0.0], free(350.0, 700.0), 1);
            if built { assert_eq!(l.api.construct_all(), 0, "{}", l.api.issue_kinds()); }
            l
        }, vec![Near { draw: Draw::To(-350.0, -700.0), click: curve + 1.0, lands, by }, Construct]));
    }
    let ramped = || {
        let mut a = api_rich();
        a.set_auto_crossovers(false);
        assert_eq!(a.add_route(&ends(free(0.0, 900.0), [0.0, 0.0, 0.0, -900.0, 1.0]), &[], 2, false), 0, "{}", a.issue_kinds());
        let piece = a.route_pieces[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        Layout { station: u32::MAX, api: a, piece, stretch: vec![] }
    };
    let ramp_y = {
        let l = ramped();
        let (r0, r1) = l.api.w.net.ramp_spans(l.piece)[0];
        900.0 - (r0 + r1) * 0.5
    };
    rows.push(Row::refused("branch on a ramp".into(), ramped, Near { draw: Draw::To(-350.0, -700.0), click: ramp_y, lands: 0.0, by: 0.0 }, "SplitRamp:Branch"));
    let crossover = |click, to| Near { draw: Draw::Crossover(to), click, lands: 0.0, by: 0.0 };
    rows.push(Row::refused("crossover on a ramp".into(), ramped, crossover(ramp_y, ramp_y - 150.0), "SplitRamp:Crossover"));
    rows.push(Row::refused("point on a ramp".into(), ramped, Point(ramp_y), "SplitRamp:Point"));
    let joint = move |y: f64| move || {
        let mut l = host(&[], false, &[], false)();
        assert_eq!(l.api.add_point(l.piece, 0.0, y), 0, "{}", l.api.issue_kinds());
        l
    };
    rows.push(Row::laid("point 3 m from an end".into(), host(&[], false, &[], false), vec![ReusePoint(897.0)]));
    rows.push(Row::laid("point 3 m from a joint".into(), joint(0.0), vec![ReusePoint(3.0)]));
    rows.push(Row::laid("point 3 m from a planned junction".into(), host(&[], false, &[(0.0, NORTH)], false), vec![ReusePoint(-3.0)]));
    rows.push(Row::laid("point 6 m from an end with a curve 4.5 m in".into(), host(CURVED, false, &[], false),
        vec![Point(curve + 4.5), Point(curve - 1.5)]));
    rows.push(Row::laid("crossover 3 m from a joint".into(), joint(0.0), near(Draw::Crossover(-147.0), 3.0, 0.0)));
    for (click, lands) in [(-3.5, 0.0), (-5.5, -9.0)] {
        rows.push(Row::laid(format!("crossover at {click} between built junctions 9 m apart"),
            host(&[], false, &[(0.0, NORTH), (-9.0, SOUTH)], true), near(Draw::Crossover(click - 150.0), click, lands)));
    }
    rows.push(Row::refused("crossover 3 m either side of a joint".into(), joint(0.0), crossover(3.0, -3.0), "NoRoomForCrossover"));
    rows.push(Row::laid("single track from an end station past a joint on a curved double".into(), move || {
        let mut l = host(CURVED, false, &[], false)();
        l.station = node_near(&l.api, 0.0, 900.0);
        assert_eq!(l.api.add_point(l.piece, 0.0, 0.0), 0, "{}", l.api.issue_kinds());
        assert_eq!(l.api.set_station(l.station, 120, "S".into()), 0, "{}", l.api.issue_kinds());
        assert_eq!(l.api.construct_all(), 0, "{}", l.api.issue_kinds());
        l
    }, vec![StationShortcut]));
    for (click, to) in [(898.0, 748.0), (748.0, 898.0), (898.0, 896.0), (893.0, 889.0)] {
        rows.push(Row::refused(format!("crossover at an end station from {click} to {to}"), move || {
            let mut l = host(&[], false, &[], false)();
            l.station = node_near(&l.api, 0.0, 900.0);
            assert_eq!(l.api.add_station_as(1, l.station, 0.0, 900.0, 120, "S".into(), TEMPLATE_SIDE, 2, 0.0, 900.0), 0, "{}", l.api.issue_kinds());
            assert_eq!(l.api.construct_all(), 0, "{}", l.api.issue_kinds());
            assert_eq!(l.api.add_point(l.piece, 0.0, 891.0), 0, "{}", l.api.issue_kinds());
            l
        }, crossover(click, to), "CrossoverOnPlatform"));
    }
    rows.push(Row::refused("crossover at a loose end on a 9 m piece".into(), joint(891.0),
        crossover(897.0, 747.0), "NoRoomForCrossover"));
    rows.push(Row::refused("branch with ends 3 m apart".into(), host(&[], false, &[], false), CloseBranch, "EdgeLoop"));
    rows.push(Row::laid("branch 3 m from the end of a piece waiting to get longer".into(), move || {
        let mut l = host(&[], false, &[], false)();
        let south = node_near(&l.api, 0.0, -900.0);
        assert_eq!(l.api.move_node(south, 0.0, -1500.0), 0, "{}", l.api.issue_kinds());
        assert!(!l.api.w.net.move_plan.is_empty());
        l
    }, near(Draw::To(-350.0, -700.0), 897.0, 894.9)));
    rows.push(Row::refused("branch from a crossover".into(), over_a_crossover, BranchCrossover, "PointOnCrossover"));
    rows.push(Row::laid(
        "planned double to -1 across a built tunnel".into(),
        || {
            let mut a = api_rich();
            a.set_auto_crossovers(false);
            assert_eq!(a.add_route(&ends([0.0, 0.0, -900.0, 0.0, -1.0], [0.0, 0.0, 900.0, 0.0, -1.0]), &[], 2, false), 0, "{}", a.issue_kinds());
            assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
            assert_eq!(a.add_route(&ends(free(0.0, 900.0), free(0.0, -900.0)), &[], 2, false), 0, "{}", a.issue_kinds());
            let piece = a.route_pieces[0];
            Layout { station: u32::MAX, api: a, piece, stretch: vec![] }
        },
        vec![Level(-1.0), Construct],
    ));
    rows
}

/// A double along y = 0 with a joint at (0, 0), built or planned.
fn double_with_a_joint(built: bool) -> TrackApi {
    let mut a = api_rich();
    a.set_auto_crossovers(false);
    let west = route(&mut a, free(-900.0, 0.0), free(0.0, 0.0), 2);
    extend(&mut a, west, 900.0, 0.0, 2);
    if built { assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds()); }
    a
}

/// Draws a single off the far rail of `double_with_a_joint` at its joint: a curve of radius `r` to the left (`side` 1) or
/// right (-1), `len` m long, ending at `level`.
fn over_the_near_rail(a: &mut TrackApi, r: f64, side: f64, len: f64, level: f64) -> u32 {
    let (west, node) = (piece_near(a, -400.0, 0.0), node_near(a, 0.0, 0.0));
    let slot = if side > 0.0 { 1.0 } else { 0.0 };
    a.set_route_pick(&[west as f64, slot, a.w.net.edge_len[west as usize], -1.0, -1.0, 0.0, 0.0, -1.0]);
    a.set_route_tangent(true);
    let turn = len / r;
    let to = [0.0, 0.0, r * turn.sin(), side * (r * (1.0 - turn.cos()) - TRACK_PITCH_M / 2.0), level];
    let code = a.add_route(&ends(at_node(a, node), to), &[], 1, false);
    a.set_route_tangent(false);
    code
}

/// Where the center lines of pieces `e` and `f` cross, their heights there and whether either is on a ramp there.
fn passes(net: &Network, e: u32, f: u32) -> Vec<([f64; 2], [f64; 2], bool)> {
    use crate::track::{cross, geom};
    let mut hits = vec![];
    cross::intersect_alignments(net.edge_pieces(e), net.edge_pieces(f), false, &mut hits);
    hits.iter().map(|&(s, t, _)| {
        let (x, y, _) = geom::pos_at(net.edge_pieces(e), s);
        let (v, w) = (net.edge_vert(e), net.edge_vert(f));
        ([x, y], [geom::height_at(v, s), geom::height_at(w, t)], geom::on_ramp(v, s - 1.0, s + 1.0) || geom::on_ramp(w, t - 1.0, t + 1.0))
    }).collect()
}

/// T-8186, R11: a crossing beside a junction is the junction's own only on one level. Less than a level apart it is refused
/// as anywhere else, and a drawing's ramp is laid clear of what it crosses where there is room.
#[test]
fn t8186_a_ramp_beside_a_junction_clears_what_it_crosses() {
    let mut wrong = vec![];
    // Off the junction's own track, with room past the crossing and without.
    for (r, crosses_at, near_rail) in [(300.0, 35.0, 49.0), (1000.0, 63.0, 89.0)] {
        for side in [1.0, -1.0] {
            // The shortest ramp, 120 m, fits past where the center lines cross but not past the near rail.
            let tight = (crosses_at + near_rail) / 2.0 + 121.0;
            for (level, len, refused) in [(0.0, 400.0, false), (-1.0, 400.0, false), (1.0, 400.0, false), (-1.0, tight, true), (1.0, tight, true), (-1.0, 140.0, true)] {
                let mut a = double_with_a_joint(true);
                let id = format!("radius {r}, side {side}, to level {level} in {len} m");
                let code = over_the_near_rail(&mut a, r, side, len, level);
                if refused {
                    if code == 0 || a.issue_kinds() != "Crossing" { wrong.push(format!("{id}: {code} {}, not refused as a crossing", a.issue_kinds())); }
                    continue;
                }
                if code != 0 {
                    wrong.push(format!("{id}: refused, {}", a.issue_kinds()));
                    continue;
                }
                let (e, east) = (a.route_pieces[0], piece_near(&a, 400.0, 0.0));
                let at = passes(&a.w.net, e, east);
                let own = at.iter().any(|p| (p.0[0] - crosses_at).abs() < 5.0 && p.1[0] == p.1[1] && !p.2);
                let ramp = a.w.net.laid_ramps(e).first().map(|r| r.span().0);
                if !own || ramp.is_some_and(|s| s < near_rail) || !a.w.net.crossings.is_empty() || !unlisted_crossings(&a.w.net).is_empty() {
                    wrong.push(format!("{id}: {at:?}, {:?}, {:?}", a.w.net.crossings, a.w.net.laid_ramps(e)));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));

    // Over track that isn't the junction's: by itself, and after the junction's own.
    let to = |x: f64, y: f64, level: f64| [0.0, 0.0, x, y, level];
    for (half, refused) in [(400.0, false), (100.0, true)] {
        let mut a = double_with_a_joint(true);
        let code = a.add_route(&ends(free(450.0, -half), to(450.0, half, -1.0)), &[], 2, false);
        assert_eq!((code != 0, a.issue_kinds() == "Crossing"), (refused, refused), "across, {half} m either side: {}", a.issue_kinds());
        assert!(a.w.net.crossings.iter().all(|c| matches!(c.kind, CrossKind::Flat(_))), "{:?}", a.w.net.crossings);
    }
    // A cable crosses nothing on its level, so its ramp goes the longer way, to a full level apart.
    let mut a = api_rich();
    assert_eq!(a.add_route(&ends(to(42.0, -300.0, 1.0), to(42.0, 300.0, 1.0)), &[], 2, false), 0, "{}", a.issue_kinds());
    let other = a.route_pieces[0];
    a.set_route_kind(crate::track::params::TrackKind::Cable as u8);
    assert_eq!(a.add_route(&ends(to(0.0, 0.0, 1.0), to(100.0, 0.0, 2.0)), &[], 2, false), 0, "a cable up a level: {}", a.issue_kinds());
    let at = passes(&a.w.net, a.route_pieces[0], other);
    assert!(at.len() == 1 && at[0].1 == [2.0 * LEVEL_H, LEVEL_H], "a cable over track: {at:?}");

    let mut a = double_with_a_joint(true);
    route(&mut a, free(250.0, 15.0), free(250.0, 400.0), 2);
    let other = a.route_pieces[0];
    assert_eq!(over_the_near_rail(&mut a, 1000.0, 1.0, 400.0, -1.0), 0, "{}", a.issue_kinds());
    let at = passes(&a.w.net, a.route_pieces[0], other);
    assert!(at.len() == 1 && at[0].1 == [-LEVEL_H, 0.0], "between its junction's crossing and another: {at:?}");
    assert!(unlisted_crossings(&a.w.net).is_empty() && a.w.net.crossings.is_empty());

    // Laid over the crossing, as 0.5.2 did: it stays, and nothing done beside it is refused for it.
    for built in [true, false] {
        let mut a = double_with_a_joint(true);
        assert_eq!(over_the_near_rail(&mut a, 300.0, 1.0, 400.0, -1.0), 0, "{}", a.issue_kinds());
        let e = a.route_pieces[0];
        if built { assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds()); }
        lay_ramp_at(&mut a, e, 10.0, 210.0);
        let save = a.save();
        let mut a = api_rich();
        a.set_auto_crossovers(false);
        assert!(a.load(&save), "it loads");
        a.set_cash(1e9);
        let marked = |a: &TrackApi| a.w.net.crossings.iter().filter(|c| c.kind == CrossKind::Bad && (c.e1 == e || c.e2 == e)).count();
        assert_eq!(marked(&a), 1, "{:?}", a.w.net.crossings);
        // A joint either side of the crossing, so that it falls on each half of the piece in turn.
        for x in [15.0, 200.0] {
            let at = [2.0, piece_near(&a, x, 0.0) as f64, x, 0.0, 0.0];
            let beside = route(&mut a, at, free(x + 400.0, -300.0), 1);
            assert_eq!(a.construct(&[beside], &[]), 0, "a branch at {x} m built: {}", a.issue_kinds());
            assert_ne!(piece_near(&a, x - 5.0, 0.0), piece_near(&a, x + 5.0, 0.0), "a joint at {x} m");
            assert_eq!(a.delete_pieces(&[beside], &[]), 0, "the branch at {x} m deleted: {}", a.issue_kinds());
            // Its joint stays until a platform needs the room, which then joins the pieces like this.
            let onto = piece_near(&a, x - 5.0, 0.0);
            let (ops, _) = a.w.unjoin_near(onto, a.w.net.project(onto, x, 0.0).0, 1e-3).expect("a plain joint");
            let joined = a.w.apply(Op::Batch(ops));
            assert!(joined.is_ok(), "the joint at {x} m taken out: {:?}", joined.err());
            assert_eq!(piece_near(&a, x - 5.0, 0.0), piece_near(&a, x + 5.0, 0.0), "no joint at {x} m");
            assert_eq!(marked(&a), 1, "{:?}", a.w.net.crossings);
        }
        assert_ne!(a.add_route(&ends(free(35.0, -300.0), free(35.0, 300.0)), &[], 1, false), 0, "new track across the same spot");
        assert_eq!(a.issue_kinds(), "Crossing");
        if built {
            let east = piece_near(&a, 400.0, 0.0);
            assert_eq!(a.add_track(&[east], -1), 0, "a third track beside it: {}", a.issue_kinds());
            assert_eq!(a.construct_all(), 0, "the third track built: {}", a.issue_kinds());
        } else {
            let before = a.save();
            let east = piece_near(&a, 400.0, 0.0);
            assert_ne!(a.construct(&[e], &[]), 0, "a blueprint with one is constructed");
            assert_eq!(a.issue_kinds(), "Crossing");
            let mut expected = [e, east].map(|id| [a.w.net.end_node(id, 0), a.w.net.end_node(id, 1)]).concat();
            let mut actual = a.issue_nodes();
            expected.sort_unstable();
            actual.sort_unstable();
            assert_eq!(actual, expected);
            assert_eq!(a.save(), before);
        }
    }

    for built in [false, true] {
        for fault in ["GroundOverWater", "PlatformCrossing"] {
            let mut a = api_rich();
            a.set_auto_crossovers(false);
            let e = route(&mut a, free(0.0, 900.0), free(0.0, -900.0), 2);
            let station = if fault == "PlatformCrossing" {
                route(&mut a, free(-400.0, 80.0), free(400.0, 80.0), 2);
                assert_eq!(a.add_station_as(2, e, 0.0, 0.0, 80, "S".into(), TEMPLATE_SIDE, 2, 0.0, 0.0), 0, "{}", a.issue_kinds());
                Some(node_near(&a, 0.0, 0.0))
            } else {
                None
            };
            if built { assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds()); }
            if let Some(node) = station {
                let mut data = a.w.net.station_data(node).unwrap();
                data.platform = 200;
                a.w.apply_and_derive(Op::Station { node, data: Some(data) }).unwrap();
                // The unchecked length change bypasses the API's price updates.
                a.reset_kept();
            } else {
                a.append_water(200.0, -100.0, -100.0, 1, 1, &[0, 2], &[0, 1], 0.0, 0.0, 1.0, 1.0);
            }
            if built {
                let issues = a.w.net.validate(&[e], station.as_slice(), &[]);
                assert!(issues.iter().any(|i| super::super::issue_kind(&a.w.net, i) == fault), "{fault}: {issues:?}");
                assert_eq!(a.add_track(&[e], -1), 0, "beside {fault}: {}", a.issue_kinds());
            } else {
                let before = a.save();
                assert_ne!(a.construct_all(), 0, "constructed {fault}");
                assert!(a.issue_kinds().contains(fault), "{fault}: {}", a.issue_kinds());
                let expected = match station {
                    Some(node) => vec![node],
                    None => vec![a.w.net.end_node(e, 0), a.w.net.end_node(e, 1)],
                };
                assert_eq!(a.issue_nodes(), expected, "{fault}");
                assert_eq!(a.save(), before, "{fault}");
            }
        }
    }

    let mut a = double_with_a_joint(false);
    let west = piece_near(&a, -400.0, 0.0);
    let east = piece_near(&a, 400.0, 0.0);
    assert_eq!(a.construct(&[west], &[]), 0, "{}", a.issue_kinds());
    let mut data = a.w.net.edge_data(east).unwrap();
    data.kind = crate::track::params::TrackKind::Monorail;
    a.w.apply_and_derive(from_old_save(east, data)).unwrap();
    a.reset_kept();
    let joint = node_near(&a, 0.0, 0.0);
    assert_eq!(a.w.net.built_ports(joint), 1);
    assert!(matches!(a.w.net.validate(&[east], &[joint], &[]).as_slice(), [crate::track::net::Issue::JoinsOwnOnly { .. }]));
    let before = a.save();
    assert_ne!(a.construct(&[east], &[]), 0, "constructed a monorail joined to train track");
    assert_eq!(a.issue_kinds(), "JoinsOwnOnly:Monorail");
    assert_eq!(a.save(), before);

    let mut a = double_with_a_joint(true);
    assert_eq!(over_the_near_rail(&mut a, 300.0, 1.0, 400.0, 0.0), 0, "{}", a.issue_kinds());
    let branch = a.route_pieces[0];
    let joint = node_near(&a, 0.0, 0.0);
    let west = piece_near(&a, -400.0, 0.0);
    let mut data = a.w.net.edge_data(west).unwrap();
    // Only the west piece leaves the joint outside its heading tolerance.
    data.pis.push(crate::track::geom::Corner { x: -450.0, y: 3.0, radius: 200.0 });
    a.w.apply_and_derive(from_old_save(west, data)).unwrap();
    a.reset_kept();
    let issues = a.w.net.validate(&[branch], &[joint], &[]);
    assert!(matches!(issues[..], [crate::track::net::Issue::NodeHeading { edge, .. }] if edge == west), "{issues:?}");
    assert_eq!(a.construct(&[branch], &[]), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.net.built_ports(joint), 3);

    let scene = crate::track::wasm::test_util::scenes::straight(1, 3000.0, &[(300.0, "A"), (2700.0, "B")]);
    let mut a = scene.a;
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &scene.stations, 4, 2, 1, 0, 0, "AB".into()), 0, "{}", a.issue_kinds());
    let e = piece_near(&a, 1500.0, 0.0);
    assert_eq!(a.set_edges_oneway(&[e], &[1]), 0, "{}", a.issue_kinds());
    assert!(a.line_broken(line) && !a.w.net.line_path(line).is_empty());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.net.built_tracks(e), 1);
    assert!(scene.stations.iter().all(|&n| a.w.net.station_built(n)));
    assert!(a.line_broken(line));

    t8192_edits_lay_ramps_clear();
}

/// The rows of T-8192: a change of level or type, a moved end and a bridge over water lay their ramps by the same rule: the
/// fewest crossings on one level, then the longest ramp, then the nearest place.
fn t8192_edits_lay_ramps_clear() {
    let mut wrong: Vec<String> = vec![];
    // Piece `e`'s ramps, to the metre, and how many crossings on one level there are. None too close, listed or not.
    let laid = |a: &TrackApi, e: u32| {
        let n = &a.w.net;
        assert!(unlisted_crossings(n).is_empty() && n.crossings.iter().all(|c| matches!(c.kind, CrossKind::Flat(_))), "{:?}", n.crossings);
        (n.ramp_spans(e).iter().map(|r| [r.0.round(), r.1.round()]).collect::<Vec<_>>(), n.crossings.len())
    };
    let mut row = |id: String, a: &TrackApi, code: u32, e: u32, ramps: &[[f64; 2]], flat: usize| {
        if code != 0 {
            wrong.push(format!("{id}: refused, {}", a.issue_kinds()));
        } else if laid(a, e) != (ramps.to_vec(), flat) {
            wrong.push(format!("{id}: {:?}, not {ramps:?} and {flat}", laid(a, e)));
        }
    };
    let new = || {
        let mut a = api_rich();
        a.set_auto_crossovers(false);
        a
    };
    let to = |x: f64, y: f64, level: f64| [0.0, 0.0, x, y, level];
    let across = |a: &mut TrackApi, x: f64, level: f64| route(a, to(x, -600.0, level), to(x, 600.0, level), 2);
    // Track along y = 0 from -900 to `len`, joined at 0: the piece east of the joint.
    let joined = |a: &mut TrackApi, len: f64| {
        let west = route(a, free(-900.0, 0.0), free(0.0, 0.0), 2);
        extend(a, west, len, 0.0, 2)
    };
    let relevel = |a: &mut TrackApi, e: u32, level: f64| {
        if a.w.net.edge_built[e as usize] { a.rebuild_pieces(&[e], &[], level, 0, &[]) } else { a.set_edges_level(&[e], level) }
    };

    for built in [false, true] {
        for level in [-1.0, 1.0] {
            // A branch over the near rail of the track it leaves.
            for (len, ramp) in [(260.0, [100.0, 220.0]), (600.0, [91.0, 291.0])] {
                let mut a = double_with_a_joint(true);
                assert_eq!(over_the_near_rail(&mut a, 1000.0, 1.0, len, 0.0), 0, "{}", a.issue_kinds());
                let e = a.route_pieces[0];
                if built { assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds()); }
                let code = relevel(&mut a, e, level);
                row(format!("a {len} m branch to {level}, built {built}"), &a, code, e, &[ramp], 0);
            }
            // A wide curve has room for a shorter ramp before the branch's own crossing at 124 m, which doesn't count: the
            // ramp goes past the near rail at 231 m.
            let mut a = double_with_a_joint(true);
            assert_eq!(over_the_near_rail(&mut a, 24500.0, 1.0, 900.0, 0.0), 0, "{}", a.issue_kinds());
            let e = a.route_pieces[0];
            if built { assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds()); }
            let code = relevel(&mut a, e, level);
            row(format!("a wide branch to {level}, built {built}"), &a, code, e, &[[233.0, 433.0]], 0);
            // Track across it on the ground: short of it is a level apart, past it is a crossing on one level.
            for (x, ramp, flat) in [(100.0, [101.0, 301.0], 1), (150.0, [30.0, 150.0], 0)] {
                let mut a = new();
                let e = joined(&mut a, 900.0);
                across(&mut a, x, 0.0);
                if built { assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds()); }
                let code = relevel(&mut a, e, level);
                row(format!("track with other track at {x} m to {level}, built {built}"), &a, code, e, &[ramp], flat);
            }
        }
    }

    // Built track with a line.
    let mut a = new();
    let e = joined(&mut a, 900.0);
    let west = piece_near(&a, -400.0, 0.0);
    across(&mut a, 150.0, 0.0);
    for (p, x) in [(west, -700.0), (e, 700.0)] {
        assert_eq!(a.add_station(0, p, x, 0.0, 120, format!("S{x}")), 0, "{}", a.issue_kinds());
    }
    let stops = [-700.0, 700.0].map(|x| node_near(&a, x, 0.0));
    assert_eq!(a.set_line_with_trains(0, &stops, 2, 1, 0, 0, 0, "L".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let code = a.rebuild_pieces(&[e], &[], -1.0, 0, &[]);
    assert!(a.line_running(0), "the line runs on");
    let first = laid(&a, e).0[0];
    row("built track with a line".into(), &a, code, e, &laid(&a, e).0, 0);
    assert_eq!(first, [30.0, 150.0], "built track with a line");

    // Room only where it crosses other track on one level: the crossing is in the price.
    let mut a = new();
    let e = joined(&mut a, 260.0);
    across(&mut a, 150.0, -1.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let (quote, cash) = (a.rebuild_quote(&[e], &[], -1.0, 0, &[])[0], a.cash());
    let code = a.rebuild_pieces(&[e], &[], -1.0, 0, &[]);
    row("only the flat side has room".into(), &a, code, e, &[[29.0, 149.0]], 1);
    let want = a.w.net.edge_cost[e as usize] + crate::track::cost::crossing_cost(crate::track::geom::Lv::of(-1), false);
    assert!((quote - want).abs() < 1e-3 && (cash - a.cash() - want).abs() < 1e-3, "quoted {quote}, paid {}, wanted {want}", cash - a.cash());

    // At least 1 m of the piece stays on the level asked for: other track at 100 m leaves a 120 m ramp from 101 m on.
    for (len, fits) in [(222.5, true), (221.5, false)] {
        let mut a = new();
        let e = joined(&mut a, len);
        across(&mut a, 100.0, 0.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        let code = a.rebuild_pieces(&[e], &[], -1.0, 0, &[]);
        if fits {
            row(format!("{len} m with other track at 100 m"), &a, code, e, &[[101.0, 221.0]], 1);
        } else {
            assert_eq!((code != 0, a.issue_kinds().as_str()), (true, "Crossing"), "0.5 m left on the level");
        }
    }

    // Its station's platform: the ramp goes between the branch's junction and that, shorter where it must.
    for (x, ramp) in [(300.0, [91.0, 211.0]), (380.0, [91.0, 291.0])] {
        let mut a = double_with_a_joint(true);
        assert_eq!(over_the_near_rail(&mut a, 1000.0, 1.0, 600.0, 0.0), 0, "{}", a.issue_kinds());
        let e = a.route_pieces[0];
        let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), x);
        assert_eq!(a.add_station(0, e, px, py, 80, "S".into()), 0, "{}", a.issue_kinds());
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        let code = a.rebuild_pieces(&[e], &[], -1.0, 0, &[]);
        row(format!("a platform at {x} m"), &a, code, e, &[ramp], 0);
    }

    // Past a station: the price goes as far as the ramp does, and the next change takes the ramp for the station's.
    for steps in [&[1.0][..], &[1.0, 0.0, 1.0], &[1.0, 2.0], &[1.0, 0.0]] {
        let mut a = new();
        let home = route(&mut a, free(0.0, 0.0), free(2000.0, 0.0), 2);
        let beyond = extend(&mut a, home, 4000.0, 0.0, 2);
        across(&mut a, 2150.0, 0.0);
        assert_eq!(a.add_station(0, home, 1900.0, 0.0, 200, "S".into()), 0, "{}", a.issue_kinds());
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        let (mut end, mut code) = (0.0, 0);
        for &level in steps {
            let q = a.rebuild_quote(&[home], &[], level, 0, &[]);
            end = q[4 + q[3] as usize + q[1] as usize + 2];
            code = a.rebuild_pieces(&[home], &[], level, 0, &[]);
        }
        let (ramps, want, flat) = match steps.last() {
            Some(&2.0) => (vec![[2.0, 402.0]], 402.0, 0),
            Some(&0.0) => (vec![], 350.0, 1),
            _ => (vec![[150.0, 350.0]], 350.0, 0),
        };
        row(format!("past a station to {steps:?}"), &a, code, beyond, &ramps, flat);
        assert!((end - want).abs() < 1.0, "past a station to {steps:?}: priced for {end} m");
    }

    // A ramp that was there before stays, though short of the other track at 2900 m it would cross nothing on one level.
    let mut a = new();
    let home = route(&mut a, free(0.0, 0.0), free(2000.0, 0.0), 2);
    let node = at_node(&a, a.w.net.edge_b[home as usize]);
    let beyond = route(&mut a, node, to(4000.0, 0.0, -1.0), 2);
    lay_ramp_at(&mut a, beyond, 1000.0, 1200.0);
    for x in [2150.0, 2900.0] { across(&mut a, x, 0.0); }
    assert_eq!(a.add_station(0, home, 1900.0, 0.0, 200, "S".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let code = a.rebuild_pieces(&[home], &[], 1.0, 0, &[]);
    row("past a station, a ramp there before".into(), &a, code, beyond, &[[150.0, 350.0], [1000.0, 1200.0]], 1);

    // The nearest ramp is the station's where the station would lay one of its length now: one ramp after a second change
    // and none back on the ground, on track with its own longer ramps and where only a shorter one fitted too.
    let past = |own: u16, len: f64, x: f64| {
        let mut a = new();
        let home = route(&mut a, free(0.0, 0.0), free(2000.0, 0.0), 2);
        let beyond = extend(&mut a, home, 2000.0 + len, 0.0, 2);
        if len < 1000.0 {
            let node = at_node(&a, a.w.net.edge_b[beyond as usize]);
            for side in [100.0, -100.0] { route(&mut a, node, free(2300.0 + len, side), 2); }
        }
        let mut d = a.w.net.edge_data(beyond).unwrap();
        d.ramp = own;
        a.w.apply_and_derive_trial(from_old_save(beyond, d)).unwrap();
        let other = across(&mut a, 2000.0 + x, 0.0);
        assert_eq!(a.add_station(0, home, 1900.0, 0.0, 200, "S".into()), 0, "{}", a.issue_kinds());
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        (a, home, beyond, other)
    };
    for (own, len, x, one, two) in [
        (0, 2000.0, 150.0, [150.0, 350.0], [2.0, 402.0]), (300, 2000.0, 150.0, [150.0, 450.0], [2.0, 602.0]),
        (0, 330.0, 100.0, [100.0, 300.0], [2.0, 242.0]), (120, 330.0, 100.0, [100.0, 220.0], [2.0, 242.0]),
    ] {
        for (steps, ramps, flat) in [(&[1.0][..], vec![one], 0), (&[1.0, 2.0], vec![two], 0), (&[1.0, 0.0], vec![], 1), (&[1.0, 2.0, 0.0], vec![], 1)] {
            let (mut a, home, beyond, _) = past(own, len, x);
            let code = steps.iter().map(|&l| a.rebuild_pieces(&[home], &[], l, 0, &[])).sum();
            row(format!("{len} m past a station with {own} m ramps to {steps:?}"), &a, code, beyond, &ramps, flat);
        }
    }
    let (mut a, home, beyond, _) = past(0, 330.0, 150.0);
    let code = a.rebuild_pieces(&[home], &[], 1.0, 0, &[]);
    row("a shorter ramp past a station".into(), &a, code, beyond, &[[150.0, 270.0]], 0);
    let code = a.rebuild_pieces(&[home], &[], 0.0, 0, &[]);
    row("a shorter ramp past a station, back".into(), &a, code, beyond, &[], 1);
    // The player's ramp of another length right there goes with the station too.
    let mut a = new();
    let home = route(&mut a, free(0.0, 0.0), free(2000.0, 0.0), 2);
    let beyond = extend(&mut a, home, 4000.0, 0.0, 2);
    assert_eq!(a.add_station(0, home, 1900.0, 0.0, 200, "S".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.set_edges_level(&[home], 1.0), 0, "{}", a.issue_kinds());
    let near = a.w.net.ramp_spans(beyond)[0].0;
    lay_ramp_at(&mut a, beyond, near, near + 120.0);
    let code = a.set_edges_level(&[home], 2.0);
    row("the player's ramp right past the platform".into(), &a, code, beyond, &[[2.0, 402.0]], 0);

    // One further out than that is placed track and stays, with a ramp of the station's own in front of it: the player's
    // ramp 50 m on, or the other track gone (it had moved less than its length, so only a lower ramp fits there).
    for (gone, players, to, own, place) in [
        (false, true, 2.0, [2.0, 202.0], [250.0, 450.0]), (true, true, 0.0, [2.0, 202.0], [250.0, 450.0]),
        (true, false, 1.2, [2.0, 42.0], [200.0, 400.0]), (true, false, 0.8, [2.0, 42.0], [200.0, 400.0]),
    ] {
        let mut a = new();
        let home = route(&mut a, free(0.0, 0.0), free(2000.0, 0.0), 2);
        let beyond = extend(&mut a, home, 4000.0, 0.0, 2);
        let other = across(&mut a, 2200.0, 0.0);
        assert_eq!(a.add_station(0, home, 1900.0, 0.0, 200, "S".into()), 0, "{}", a.issue_kinds());
        assert_eq!(a.set_edges_level(&[home], 1.0), 0, "{}", a.issue_kinds());
        if gone {
            assert_eq!(a.delete_pieces(&[other], &[]), 0, "{}", a.issue_kinds());
        }
        if players {
            lay_ramp_at(&mut a, beyond, place[0], place[1]);
        }
        let stays = a.w.net.laid_ramps(beyond).to_vec();
        let code = a.set_edges_level(&[home], to);
        let id = format!("a placed ramp past a station to {to}, the player's {players}");
        assert_eq!((stays.len(), a.w.net.laid_ramps(beyond).get(1)), (1, stays.first()), "{id}");
        row(id, &a, code, beyond, &[own, place], 0);
    }

    // The player's ramp just past a line it bridges, far from the station: the station's own ramp is clear right at the
    // platform, so this one isn't the station's, though a ramp moved past that line would stand there.
    let mut a = new();
    let home = route(&mut a, to(0.0, 0.0, 1.0), to(2000.0, 0.0, 1.0), 2);
    let beyond = extend(&mut a, home, 4000.0, 0.0, 2);
    lay_ramp_at(&mut a, beyond, 500.0, 700.0);
    across(&mut a, 2500.0, 0.0);
    assert_eq!(a.add_station(0, home, 1900.0, 0.0, 200, "S".into()), 0, "{}", a.issue_kinds());
    let code = a.set_edges_level(&[home], 0.0);
    row("the player's bridge past a station".into(), &a, code, beyond, &[[2.0, 202.0], [500.0, 700.0]], 0);

    // From -1 to 1 the ramp past the station has the same place and end, but goes the other way: it is a new one, and moves
    // clear of the track at 1 that the old one passed under.
    let mut a = new();
    let home = route(&mut a, free(0.0, 0.0), free(2000.0, 0.0), 2);
    let beyond = extend(&mut a, home, 4000.0, 0.0, 2);
    assert_eq!(a.add_station(0, home, 1900.0, 0.0, 200, "S".into()), 0, "{}", a.issue_kinds());
    across(&mut a, 2100.0, 1.0);
    let code = a.set_edges_level(&[home], -1.0);
    row("a station lowered".into(), &a, code, beyond, &[[2.0, 202.0]], 0);
    let code = a.set_edges_level(&[home], 1.0);
    row("then raised from -1 to 1".into(), &a, code, beyond, &[[101.0, 301.0]], 1);

    // A ramp laid again a rounding off its old place is the old one still, and doesn't move for a crossing it could clear.
    use crate::track::{geom::Ramps, heights};
    let level = crate::track::geom::Lv::of;
    let ramp = |by: f64| heights::LaidRamp::new(300.0 + by, 500.0 + by, level(-1));
    let ground = [[0.0, 0.0], [100.0, 0.0]];
    let old = heights::with_starts(level(0), &[ramp(0.0)]);
    let crossed = vec![heights::Crossed { s: 200.0, vert: &ground, t: 50.0, flat: true, own: false }];
    let moves = |old: &[(crate::track::geom::Lv, heights::LaidRamp)]| {
        let crossed = crossed.iter().map(|c| heights::Crossed { ..*c }).collect();
        let room = heights::Room { crossed, old, ..Default::default() };
        heights::clear_of(level(0), 900.0, vec![(Ramps::exact(150.0), vec![ramp(0.0001)])], &room).unwrap().0
    };
    assert_eq!((moves(&old), moves(&[])), (vec![ramp(0.0001)], vec![ramp(-300.0)]));

    // Track with a planned move: where it lies now and where it goes are each laid clear.
    for (other, now, then, flat) in [
        ([[3150.0, -600.0], [3150.0, 600.0]], [30.0, 150.0], [30.0, 150.0], [0, 0]),
        ([[1800.0, -600.0], [4500.0, 600.0]], [151.0, 351.0], [123.0, 323.0], [1, 0]),
    ] {
        let mut a = new();
        let built = route(&mut a, free(0.0, 0.0), free(3000.0, 0.0), 2);
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        let e = extend(&mut a, built, 6000.0, 0.0, 2);
        let joint = a.w.net.edge_a[e as usize];
        assert_eq!(a.move_node(joint, 3000.0, 200.0), 0, "{}", a.issue_kinds());
        route(&mut a, free(other[0][0], other[0][1]), free(other[1][0], other[1][1]), 2);
        let code = a.set_edges_level(&[e], -1.0);
        let id = format!("track with a planned move, other track from {other:?}");
        row(format!("{id}, now"), &a, code, e, &[now], flat[0]);
        a.try_with_planned_view(false, |a| Ok(row(format!("{id}, planned"), a, code, e, &[then], flat[1]))).unwrap();
    }

    // Drawn under a river from 550 to 700 m, other track at -1 at 490 m: no ramp in the river, though past it is clear.
    let mut a = new();
    across(&mut a, 490.0, -1.0);
    a.w.net.set_water_mask(Box::new(|x: f64, _y: f64| x > 550.0 && x < 700.0));
    a.w.reload();
    let code = a.add_route(&ends(free(0.0, 0.0), to(900.0, 0.0, -1.0)), &[], 2, false);
    let e = a.route_pieces[0];
    row("drawn under a river".into(), &a, code, e, &[[289.0, 489.0]], 1);

    // A narrow river right under the middle of the ramp: before it there is room, up to its shore, and past it the track
    // would cross the river on the ground.
    for (others, ramp) in [(&[410.0, 600.0][..], [209.0, 409.0]), (&[540.0], [211.0, 411.0])] {
        let mut a = new();
        a.w.net.set_water_mask(Box::new(|x: f64, _y: f64| x > 425.0 && x < 575.0));
        a.w.reload();
        for &x in others {
            across(&mut a, x, -1.0);
        }
        let code = a.add_route(&ends(free(0.0, 0.0), to(900.0, 0.0, -1.0)), &[], 2, false);
        let e = a.route_pieces[0];
        row(format!("down before a narrow river, other track at {others:?}"), &a, code, e, &[ramp], others.len());
    }

    // Right up to a crossing a level apart: a 260 m piece has 0.5 m to spare.
    let mut a = new();
    let e = joined(&mut a, 260.0);
    across(&mut a, 121.6, 0.0);
    let code = a.set_edges_level(&[e], 1.0);
    let end = a.w.net.ramp_spans(e)[0].1;
    row("right up to other track".into(), &a, code, e, &[[2.0, 122.0]], 0);
    assert!((end - 121.6).abs() < 0.001, "the ramp ends at {end}");

    // Another type has longer ramps. No crossing goes between one level and a level apart for it.
    for (at, x, level, flat) in [(300.0, 440.0, 0.0, 0), (300.0, 440.0, -1.0, 1), (2.0, 150.0, 0.0, 0)] {
        let mut a = new();
        let e = route(&mut a, free(0.0, 0.0), to(900.0, 0.0, -1.0), 2);
        lay_ramp_at(&mut a, e, at, at + 120.0);
        across(&mut a, x, level);
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        let code = a.rebuild_pieces(&[e], &[], f64::NAN, 2, &[]);
        if at == 300.0 {
            row(format!("high speed, other track at level {level}"), &a, code, e, &[if level == 0.0 { [240.0, 440.0] } else { [239.0, 439.0] }], flat);
        } else {
            assert_eq!((code != 0, a.issue_kinds().as_str()), (true, "Crossing"), "past it is the only room");
            assert_eq!(laid(&a, e), (vec![[2.0, 122.0]], flat));
        }
    }

    // A branch's end moved up the ramp of the track it leaves, with track on the ground across the branch.
    for (y, ramp) in [(500.0, [966.0, 1166.0]), (600.0, [1073.0, 1273.0])] {
        let mut a = new();
        let e = route(&mut a, free(0.0, 0.0), to(4000.0, 0.0, 1.0), 2);
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        let branch = route(&mut a, [2.0, e as f64, 1000.0, 0.0, 0.0], free(3400.0, 1500.0), 2);
        let joint = a.w.net.joints_on(e).next().unwrap();
        route(&mut a, free(1000.0, y), free(4000.0, y), 2);
        assert_eq!(a.move_node(joint, 2400.0, 0.0), 0, "{}", a.issue_kinds());
        let code = a.construct_all();
        row(format!("a moved end, other track at {y}"), &a, code, branch, &[ramp], 0);
    }

    // A drawn branch: past the other track is nearer, short of it is a level apart.
    for level in [-1.0, 1.0] {
        let mut a = double_with_a_joint(true);
        let x = 1000.0 * f64::sin(0.38);
        route(&mut a, free(x, 12.0), free(x, 400.0), 2);
        let code = over_the_near_rail(&mut a, 1000.0, 1.0, 600.0, level);
        let e = a.route_pieces[0];
        row(format!("a drawn branch to {level}"), &a, code, e, &[[180.0, 380.0]], 0);
    }

    // A bridge over water from 500 to 625 m, other track a level up `off` m short of the shore.
    for (off, ramp) in [(20.0, [279.0, 479.0]), (60.0, [239.0, 439.0]), (110.0, [189.0, 389.0]), (150.0, [366.0, 486.0])] {
        let mut a = new();
        across(&mut a, 500.0 - off, 1.0);
        a.w.net.set_water_mask(Box::new(|x: f64, _y: f64| x > 500.0 && x < 625.0));
        a.w.reload();
        let ends = ends(free(0.0, 0.0), free(1200.0, 0.0));
        let shown = a.preview_route(&ends, &[], 2, false);
        assert_eq!(shown[0], 1.0, "{off} m off: {}", a.issue_kinds());
        assert_eq!(a.preview_ramp_labels().is_empty(), off != 150.0, "a 120 m ramp's speed is shown, a 200 m one's isn't");
        let raised: Vec<f64> = shown[13..].chunks_exact(3).filter(|p| p[2] > LEVEL_H - 1e-6).map(|p| p[0].round()).collect();
        let code = a.add_route(&ends, &[], 2, false);
        let e = a.route_pieces[0];
        let far = if off == 150.0 { [640.0, 760.0] } else { [640.0, 840.0] };
        row(format!("a bridge, other track {off} m off"), &a, code, e, &[ramp, far], usize::from(off != 150.0));
        assert_eq!([raised[0], raised[raised.len() - 1]], [ramp[1], far[0]], "the preview's bridge, {off} m off");
    }

    // Two rivers, other track a level up 20 m short of the first: every ramp keeps its 200 m, also those with nothing in
    // the way, and between rivers with no room for two of them the track stays up.
    for (second, ramps) in [(1525.0, vec![[279.0, 479.0], [640.0, 840.0], [1311.0, 1511.0], [1665.0, 1865.0]]), (955.0, vec![[279.0, 479.0], [1090.0, 1290.0]])] {
        let mut a = new();
        across(&mut a, 480.0, 1.0);
        a.w.net.set_water_mask(Box::new(move |x: f64, _y: f64| x > 500.0 && x < 625.0 || x > second && x < second + 125.0));
        a.w.reload();
        let code = a.add_route(&ends(free(0.0, 0.0), free(2400.0, 0.0)), &[], 2, false);
        let e = a.route_pieces[0];
        row(format!("rivers at 500 and {second} m"), &a, code, e, &ramps, 1);
    }

    // Shorter ramps where they cross less on one level: a second track lies under the far 200 m ramp, past the 120 m one.
    let mut a = new();
    across(&mut a, 480.0, 1.0);
    across(&mut a, 805.0, 1.0);
    a.w.net.set_water_mask(Box::new(|x: f64, _y: f64| x > 500.0 && x < 625.0));
    a.w.reload();
    let ends = ends(free(0.0, 0.0), free(2400.0, 0.0));
    a.preview_route(&ends, &[], 2, false);
    let labels: Vec<f64> = a.preview_ramp_labels().chunks_exact(3).map(|l| l[0].round()).collect();
    let code = a.add_route(&ends, &[], 2, false);
    let e = a.route_pieces[0];
    row("shorter for fewer on one level".into(), &a, code, e, &[[319.0, 479.0], [640.0, 800.0]], 1);
    assert_eq!(labels, [399.0, 720.0], "the hover's speed labels, in the middle of the ramps");

    // Between close rivers too, where the shorter ones go down under track that the longer ones would stay up to meet.
    let mut a = new();
    across(&mut a, 480.0, 1.0);
    across(&mut a, 790.0, 1.0);
    a.w.net.set_water_mask(Box::new(|x: f64, _y: f64| x > 500.0 && x < 625.0 || x > 955.0 && x < 1080.0));
    a.w.reload();
    let code = a.add_route(&ends, &[], 2, false);
    let e = a.route_pieces[0];
    row("down between close rivers".into(), &a, code, e, &[[359.0, 479.0], [640.0, 760.0], [816.0, 936.0], [1090.0, 1210.0]], 1);

    // A ramp the edit doesn't lay stays, and the edit is refused for it.
    let mut a = new();
    let e = route(&mut a, free(0.0, 0.0), to(900.0, 0.0, -1.0), 2);
    lay_ramp_at(&mut a, e, 300.0, 500.0);
    let over = across(&mut a, 400.0, 1.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let code = a.rebuild_pieces(&[over], &[], 0.0, 0, &[]);
    assert_eq!((code != 0, a.issue_kinds().as_str()), (true, "Crossing"));
    assert_eq!(laid(&a, e), (vec![[300.0, 500.0]], 0), "a ramp the edit doesn't lay");

    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A blueprint station lengthened to reach over a built crossover 80 to 160 m south of its middle.
fn over_a_crossover() -> Layout {
    let mut a = api_rich();
    let host = route(&mut a, free(0.0, 900.0), free(0.0, -900.0), 2);
    let on = |x, y| [2.0, host as f64, x, y, 0.0];
    a.set_route_join(&[-2.0, -80.0, 2.0, -160.0]);
    route(&mut a, on(-2.0, -80.0), on(2.0, -160.0), 1);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let piece = piece_near(&a, 0.0, 0.0);
    assert_eq!(a.add_station_as(2, piece, 0.0, 250.0, 80, "Blk".into(), TEMPLATE_SIDE, 2, 0.0, 250.0), 0, "{}", a.issue_kinds());
    let blk = node_near(&a, 0.0, 250.0);
    assert_eq!(a.construct(&[], &[blk]), 0, "{}", a.issue_kinds());
    assert_eq!(a.add_station_as(2, piece, 0.0, 0.0, 80, "S".into(), TEMPLATE_SIDE, 2, 0.0, 0.0), 0, "{}", a.issue_kinds());
    let station = node_near(&a, 0.0, 0.0);
    assert_eq!(a.set_station_props(station, 340, "S".into()), 0, "{}", a.issue_kinds());
    Layout { api: a, piece, station, stretch: vec![] }
}

#[test]
fn add_a_track() {
    use Past::*;
    let mut rows = vec![];
    for shape in shapes(&[2, 4, 6], &[Through, Joint(30), Joint(220), Fork(30), Fork(220)]) {
        for (side, slot, name) in [(1, 0, "east"), (-1, shape.n, "west")] {
            rows.push(shape.row(format!("add {name}"), vec![Add(side), Delete(vec![slot]), Add(side)]));
        }
    }
    run_rows("add a track", rows);
}

fn numbers(slots: &[u8]) -> String {
    slots.iter().map(|s| (s + 1).to_string()).collect::<Vec<_>>().join("+")
}

#[test]
fn delete_at_station() {
    use Past::*;
    let mut rows = vec![];
    for shape in shapes(&[4, 6], &[Through, Joint(30), Fork(30)]) {
        let slots: &[&[u8]] = match shape.n {
            4 => &[&[0], &[1], &[3], &[0, 1], &[1, 2], &[2, 3]],
            _ => &[&[0], &[1], &[2], &[5], &[0, 1], &[1, 2], &[2, 3], &[4, 5], &[1, 2, 3]],
        };
        for &s in slots {
            rows.push(shape.row(format!("delete {}", numbers(s)), vec![Station(s.to_vec(), u32::MAX)]));
        }
    }
    run_rows("delete at station", rows);
}

fn plain_pieces(n: u8) -> Layout {
    let mut a = api_rich();
    let first = route(&mut a, free(0.0, 0.0), free(0.0, -600.0), n);
    let piece = extend(&mut a, first, 0.0, -1400.0, n);
    Layout { api: a, piece, station: u32::MAX, stretch: vec![] }
}

fn three_lines(a: &mut TrackApi, stops: &[u32]) {
    for l in 0..3 {
        assert_eq!(a.set_line_with_trains(l, stops, 3, 2, 1, 6, 0xff0000 + l, format!("L{l}")),
            0, "{}", a.issue_kinds());
    }
    assert!((0..3).all(|l| a.line_running(l)));
}

fn six_track_three_lines() -> Layout {
    let mut a = api_rich();
    let first = route(&mut a, free(0.0, 0.0), free(0.0, -1200.0), 6);
    let piece = extend(&mut a, first, 0.0, -2000.0, 6);
    let last = extend(&mut a, piece, 0.0, -3200.0, 6);
    let stops = [(first, "A", -500.0), (piece, "B", -1600.0), (last, "C", -2700.0)].map(|(e, name, y)| {
        assert_eq!(a.add_station_as(0, e, 0.0, y, 120, name.into(), TEMPLATE_SIDE, 0, 0.0, y), 0, "{}", a.issue_kinds());
        node_near(&a, 0.0, y)
    });
    three_lines(&mut a, &stops);
    Layout { api: a, piece, station: stops[1], stretch: vec![] }
}

fn add_three(side: i32, delete: Edit) -> Vec<Edit> {
    vec![Add(side), Add(side), Add(side), delete, Undo]
}

#[test]
fn berlin_steps() {
    let mut rows = vec![];
    let along = |s| Station(vec![s], 0);
    for (xo, prefix) in [(true, "as saved"), (false, "no crossover")] {
        for (name, deletes) in [
            ("9 along the station", vec![along(8)]),
            ("9 whole", vec![Whole(8)]),
            ("8 along the station (hers)", vec![along(7)]),
            ("8 whole", vec![Whole(7)]),
            ("9, 8, 7 one at a time", vec![along(8), along(7), along(6)]),
            ("7 along the station", vec![along(6)]),
        ] {
            let mut edits = vec![Add(-1); 3];
            edits.extend(deletes);
            edits.push(Add(-1));
            rows.push(Row::laid(format!("{prefix}, add 3 below, delete {name}, add again"), move || berlin_central(xo), edits));
        }
    }
    let berlin = || berlin_central(true);
    for (side, vertical, horizontal) in [(1, "above", "left"), (-1, "below", "right")] {
        let slot = |k| if side == 1 { k } else { 8 - k };
        for n in 1..=2 {
            for (scope, op) in [("on the station's piece", Delete as fn(Vec<u8>) -> Edit), ("on all three pieces", DeleteAll)] {
                rows.push(Row::laid(format!("add 3 {vertical}, delete {n} {scope}, undo"), berlin,
                    add_three(side, op((0..n).map(slot).collect()))));
            }
        }
        for which in [vec![0], vec![1], vec![0, 1]] {
            rows.push(Row::laid(format!("6 track station, add 3 {horizontal}, delete outer {}, undo", numbers(&which)),
                six_track_three_lines, add_three(side, Delete(which.into_iter().map(slot).collect()))));
        }
    }
    rows.push(Row::laid("add 3 below, delete all three on the station's piece, undo".into(), berlin,
        add_three(-1, Delete(vec![6, 7, 8]))));
    rows.push(Row::laid("add 3 below, delete one on the south piece, undo".into(), berlin, add_three(-1, DeleteSouth)));
    rows.push(Row::laid("add 1 above, undo".into(), berlin, vec![Add(1), Undo]));
    for n in [6, 4] {
        let right = || Delete(vec![n - 2, n - 1]);
        let left = || Delete(vec![0, 1]);
        for edits in [
            vec![right()], vec![left()], vec![Delete(vec![n - 1]), Add(-1)], vec![Delete(vec![0]), Add(1)],
            vec![left(), Add(1)], vec![right(), Add(-1)], vec![right(), Add(1)], vec![Add(1), Delete(vec![n])],
            vec![Add(-1), Delete(vec![0])], vec![Add(1), Add(1), Add(1), Delete(vec![n, n + 1, n + 2])],
        ] {
            let seq = edits.iter().map(|e| match e {
                Delete(s) => format!("delete {}", numbers(s)),
                Add(1) => "add left".into(),
                Add(-1) => "add right".into(),
                _ => unreachable!(),
            }).collect::<Vec<_>>().join(", ");
            rows.push(Row::laid(format!("{n} tracks: {seq}"), move || plain_pieces(n), edits));
        }
    }
    rows.push(Row::laid("narrow 4 m island, add left, undo".into(), narrow_island_layout, vec![Add(1), Undo]));
    rows.push(Row::refused("a train line's stop that only tram track leads to".into(), || {
        let (mut api, st) = super::tram_tests::tram_between_rail();
        assert_eq!(api.set_line_with_trains(0, &st[..1], 2, 1, 0, 0, 0, "Train".into()), 0, "{}", api.issues());
        Layout { piece: 0, station: st[2], stretch: vec![], api }
    }, Stop, "TramTrack"));
    run_rows("Berlin steps", rows);
}

/// What the kind's rules leave a cable: no other track count, way, branch, line or crossing on its level (R115, R116).
#[test]
fn t7883_what_a_cable_refuses() {
    use crate::track::net::Issue;
    use crate::track::wasm::test_util::{live, tool_station};
    let at = |x: f64, y: f64, level: f64| [0.0, 0.0, x, y, level];
    let mut a = api_rich();
    let water = |x: f64, _: f64| (5000.0..6200.0).contains(&x) || (8000.0..8900.0).contains(&x);
    a.w.net.set_water_mask(Box::new(water));
    a.w.reload();
    let draw = |a: &mut TrackApi, kind: TrackKind, from: [f64; 5], to: [f64; 5], tracks: u8| {
        a.set_route_kind(kind as u8);
        a.add_route(&ends(from, to), &[], tracks, false)
    };
    assert_eq!(draw(&mut a, TrackKind::Cable, at(0.0, 0.0, 1.0), at(1000.0, 0.0, 1.0), 2), 0, "{}", a.issue_kinds());
    let e = live(&a)[0];
    let [first, joint] = [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]];
    let onto = [1.0, joint as f64, 1000.0, 0.0, 1.0];
    assert_eq!(draw(&mut a, TrackKind::Cable, onto, at(2000.0, 0.0, 1.0), 2), 0, "{}", a.issue_kinds());
    let last = node_near(&a, 2000.0, 0.0);
    assert_eq!(draw(&mut a, TrackKind::Regular, at(0.0, -3000.0, 1.0), at(1000.0, -3000.0, 1.0), 2), 0, "{}", a.issue_kinds());
    let rail_end = node_near(&a, 1000.0, -3000.0);
    let rail_stops = [(200.0, "Rail West"), (800.0, "Rail East")].map(|(x, name)| {
        let on = piece_near(&a, x, -3000.0);
        assert_eq!(a.add_station_as(2, on, x, -3000.0, 120, name.into(), TEMPLATE_SIDE, 2, x, -3000.0), 0, "{}", a.issue_kinds());
        a.last_stations()[0]
    });
    let stops = [tool_station(&mut a, first, 20, "West"), tool_station(&mut a, last, 20, "East")];
    // the same cable goes on with two more stations, and another one starts 400 m past its end
    let from = at_node(&a, last);
    assert_eq!(draw(&mut a, TrackKind::Cable, from, at(3200.0, 0.0, 1.0), 2), 0, "{}", a.issue_kinds());
    let (on, end) = (piece_near(&a, 2600.0, 0.0), node_near(&a, 3200.0, 0.0));
    let preview = a.preview_station_pick(on, 2600.0, 0.0, 20, TEMPLATE_ISLAND, 4, 2600.0, 0.0);
    assert_eq!(preview, a.preview_station_pick(on, 2600.0, 0.0, 20, TEMPLATE_SIDE, 2, 2600.0, 0.0));
    assert_eq!((preview[0], preview[2], preview[3]), (1.0, 2.0, 0.0));
    assert_eq!(a.add_station_as(2, on, 2600.0, 0.0, 20, "Mid".into(), TEMPLATE_ISLAND, 4, 2600.0, 0.0), 0, "{}", a.issue_kinds());
    let mid = a.last_stations()[0];
    assert_eq!(a.w.net.station_build_price(mid), 10.0);
    assert_eq!(crate::track::wasm::station_upkeep(&a.w.net, mid as usize) * 1e6, 2_000.0);
    assert_eq!(a.w.net.station_tracks(mid), 2);
    let further = [a.last_stations()[0], tool_station(&mut a, end, 20, "End")];
    assert_eq!(draw(&mut a, TrackKind::Cable, at(3600.0, 0.0, 1.0), at(4200.0, 0.0, 1.0), 2), 0, "{}", a.issue_kinds());
    let apart = [node_near(&a, 3600.0, 0.0), node_near(&a, 4200.0, 0.0)];
    let other = [tool_station(&mut a, apart[0], 20, "Other West"), tool_station(&mut a, apart[1], 20, "Other East")];
    let line = |a: &mut TrackApi, stops: [u32; 2]| {
        let id = a.new_line_id();
        a.set_line_with_trains(id, &stops, 2, 2, 2, 0, 0xff0000, format!("L{id}"))
    };
    let bill = a.w.net.blueprint_cost_items();
    let stations: Vec<_> = bill.chunks_exact(7).filter(|r| r[0] == 1.0 && r[1] == 1.0).collect();
    assert_eq!(stations.len(), 2, "{stations:?}");
    assert!(stations.iter().any(|r| r[5] == 6.0 && r[6] == 60.0), "{stations:?}");
    let cable_line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(cable_line, &stops[..1], 2, 2, 2, 0, 0xff0000, "West".into()), 0, "{}", a.issue_kinds());
    assert!(a.w.net.line_path(cable_line).is_empty());
    assert_ne!(a.set_line_exact(cable_line, true), 0);
    assert_eq!(a.set_line_with_trains(cable_line, &stops, 2, 2, 2, 0, 0xff0000, "West".into()), 0, "{}", a.issue_kinds());
    for s in [other, rail_stops, rail_stops] {
        assert_eq!(line(&mut a, s), 0, "{}", a.issue_kinds());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());

    assert!(a.passing_cost(&[further[0]]).is_nan());
    assert_ne!(a.add_passing_tracks(&[further[0]]), 0);
    assert_ne!(a.set_line_daily_mode(cable_line, true), 0);
    assert!(a.line_stop_times(cable_line).is_empty());
    assert_ne!(a.set_stop_time(cable_line, 0, 1, 240), 0);
    assert_ne!(a.set_line_daily_count(cable_line, 0, 2, false), 0);
    let is_pair = |i: &Issue| matches!(i, Issue::Cable { why: "Pair", .. });
    let is_branch = |i: &Issue| matches!(i, Issue::Cable { why: "Branch", .. });
    let is_shared = |i: &Issue| matches!(i, Issue::Cable { why: "Shared", .. });
    let is_flat = |i: &Issue| matches!(i, Issue::FlatCrossing { .. });
    type Try<'a> = Box<dyn Fn(&mut TrackApi) -> u32 + 'a>;
    type Why<'a> = Box<dyn Fn(&Issue) -> bool + 'a>;
    let cable = |from: [f64; 5], to: [f64; 5], tracks: u8| -> Try { Box::new(move |a| draw(a, TrackKind::Cable, from, to, tracks)) };
    let rail = |from: [f64; 5], to: [f64; 5]| -> Try { Box::new(move |a| draw(a, TrackKind::Regular, from, to, 2)) };
    let refused: Vec<(&str, Try, Why)> = vec![
        ("a third track", Box::new(|a| a.add_track(&[e], 1)), Box::new(|i| matches!(i, Issue::AddTrack { .. }))),
        ("one track taken away", Box::new(|a| a.delete_station_track(&[e], &[0], &[], u32::MAX)), Box::new(is_pair)),
        ("one track drawn", cable(at(0.0, 3000.0, 1.0), at(1000.0, 3000.0, 1.0), 1), Box::new(is_pair)),
        ("both tracks one way", Box::new(|a| a.set_tracks_way(&[e], &[0], &[1])), Box::new(is_pair)),
        ("a track both ways", Box::new(|a| a.set_tracks_way(&[e], &[0], &[3])), Box::new(is_pair)),
        ("a branch at a point", cable(onto, at(1800.0, 500.0, 1.0), 2), Box::new(is_branch)),
        ("a branch planned mid-piece", cable([2.0, e as f64, 500.0, 0.0, 1.0], at(1300.0, 500.0, 1.0), 2), Box::new(is_branch)),
        ("a second line", Box::new(|a| line(a, stops)), Box::new(is_shared)),
        ("a second line further along", Box::new(|a| line(a, further)), Box::new(is_shared)),
        ("two cables with a line each joined", Box::new(|a| { let ends = [end, apart[0]].map(|n| at_node(a, n)); draw(a, TrackKind::Cable, ends[0], ends[1], 2) }), Box::new(is_shared)),
        // (only the joint: the two lines on the train track are none of the cable's)
        ("a cable from train track", Box::new(|a| { let from = at_node(a, rail_end); draw(a, TrackKind::Cable, from, at(2000.0, -3000.0, 1.0), 2) }), Box::new(|i| matches!(i, Issue::JoinsOwnOnly { .. }))),
        ("ground level", cable(at(0.0, 3000.0, 0.0), at(1000.0, 3000.0, 0.0), 2), Box::new(|i| matches!(i, Issue::Geom { issue: crate::track::geom::GeomIssue::LevelRange(_), .. }))),
        ("train track across it", rail(at(500.0, -600.0, 1.0), at(500.0, 600.0, 1.0)), Box::new(is_flat)),
        ("a cable across train track", cable(at(500.0, -3600.0, 1.0), at(500.0, -2400.0, 1.0), 2), Box::new(is_flat)),
    ];
    let mut wrong = vec![];
    for (name, go, why) in &refused {
        let before = a.save();
        if go(&mut a) == 0 {
            wrong.push(format!("{name}: allowed"));
            assert_eq!(a.undo(), 0);
        } else if a.issues.is_empty() || !a.issues.iter().all(why) {
            wrong.push(format!("{name}: {:?}", a.issues));
        }
        if *name == "a cable across train track" {
            assert_eq!(a.issue_kinds(), "FlatCrossing");
        }
        assert_eq!(a.save(), before, "{name}");
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    let allowed: [(&str, Try); 6] = [
        ("a cable with a 3 m corner", Box::new(|a| { a.set_route_kind(TrackKind::Cable as u8); a.add_route(&ends(at(0.0, 6000.0, 1.0), at(300.0, 6300.0, 1.0)), &[300.0, 6000.0, 3.0, 1.0], 2, false) })),
        ("train track a level over it", rail(at(500.0, -600.0, 2.0), at(500.0, 600.0, 2.0))),
        ("a second cable at Mid", cable(at(2600.0, 0.0, 2.0), at(2600.0, 800.0, 2.0), 2)),
        ("a cable a level over train track", cable(at(500.0, -3600.0, 2.0), at(500.0, -2400.0, 2.0), 2)),
        ("1.2 km of water", cable(at(4500.0, 0.0, 1.0), at(6700.0, 0.0, 1.0), 2)),
        ("900 m of water", cable(at(7500.0, 0.0, 1.0), at(9400.0, 0.0, 1.0), 2)),
    ];
    for (name, go) in &allowed {
        assert_eq!(go(&mut a), 0, "{name}: {}", a.issue_kinds());
    }
    let upper = piece_near(&a, 2600.0, 400.0) as usize;
    let upper_ends = [a.w.net.edge_a[upper], a.w.net.edge_b[upper]];
    let upper_stops = [tool_station(&mut a, upper_ends[0], 20, "Upper Mid"), tool_station(&mut a, upper_ends[1], 20, "Hill")];
    let id = a.new_line_id();
    let set = |a: &mut TrackApi, stops: &[u32]| a.set_line_with_trains(id, stops, 2, 2, 2, 0, 0xff0000, "Hill".into());
    assert_eq!(set(&mut a, &upper_stops[1..]), 0, "{}", a.issue_kinds());
    let tiers = a.marker_tiers(id);
    let tier = |n: u32| tiers.chunks_exact(3).find(|row| row[0] == n as f64).unwrap()[1];
    assert_eq!(tier(mid), 2.0);
    assert_eq!(tier(upper_stops[0]), 1.0);
    assert_eq!(set(&mut a, &upper_stops), 0, "{}", a.issue_kinds());
    // other track may be lowered into a flat crossing, but not onto a cable
    let (over, before) = (piece_near(&a, 500.0, 300.0), a.save());
    assert_ne!(a.set_edges_level(&[over], 1.0), 0);
    assert!(!a.issues.is_empty() && a.issues.iter().all(is_flat), "{:?}", a.issues);
    assert_eq!(a.save(), before);
    // from a station on open ground with one end taken, a cable to a point behind it is laid from the open end
    a.set_route_kind(TrackKind::Cable as u8);
    assert_eq!(a.add_free_station(&ends(at(0.0, 9000.0, 1.0), at(40.0, 9000.0, 1.0)), 2, 20, "Lone".into()), 0, "{}", a.issue_kinds());
    let lone = a.last_stations()[0];
    let [west, east] = [0.0, 40.0].map(|x| node_near(&a, x, 9000.0));
    let from = at_node(&a, east);
    assert_eq!(draw(&mut a, TrackKind::Cable, from, at(1000.0, 9000.0, 1.0), 2), 0, "{}", a.issue_kinds());
    let behind = at(800.0, 9600.0, 1.0);
    for start in [west, lone] {
        let from = at_node(&a, start);
        assert_eq!(draw(&mut a, TrackKind::Cable, from, behind, 2), 0, "from {start}: {}", a.issue_kinds());
        assert_eq!(a.undo(), 0);
    }
}

fn narrow_island_layout() -> Layout {
    let mut a = api_rich();
    let e = route(&mut a, free(0.0, 0.0), free(0.0, -800.0), 2);
    // Side station at -120 (platform [-20..-220]), island at -340 (platform [-240..-440]): 20 m gap fits only at 4 m.
    assert_eq!(a.add_station_as(3, e, 0.0, -120.0, 200, "North".into(), TEMPLATE_SIDE, 2, 0.0, -120.0), 0, "{}", a.issue_kinds());
    assert_eq!(a.add_station_as(3, e, 0.0, -340.0, 200, "Narrow".into(), TEMPLATE_ISLAND, 2, 0.0, -340.0), 0, "{}", a.issue_kinds());
    let st = node_near(&a, 0.0, -340.0);
    Layout { api: a, piece: e, station: st, stretch: vec![] }
}

/// Tracks `slots` of every piece of `n` tracks rebuilt as `kind`, and what it cost.
fn rebuild_tracks(a: &mut TrackApi, n: u8, slots: &[u8], kind: TrackKind) -> f64 {
    let edges: Vec<u32> = live(a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == n).collect();
    let masks = vec![slots.iter().map(|s| 1 << s).sum(); edges.len()];
    let (code, cash) = (kind as i32 + 1, a.cash());
    let quote = a.rebuild_quote(&edges, &[], 99.0, code, &masks)[0];
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, code, &masks), 0, "{slots:?} of {n}: {}", a.issue_kinds());
    let paid = cash - a.cash();
    assert!((paid - quote).abs() < 1e-6, "{slots:?} of {n}: quoted {quote}, paid {paid}");
    a.set_cash(cash);
    paid
}

/// A high-speed quad that forks into two doubles, `ordinary` of its tracks made ordinary, with a high-speed line running on
/// to each double.
fn quad_with_a_line_on_each_pair(ordinary: &[u8], lines_first: bool) -> TrackApi {
    let mut a = api_rich();
    a.set_route_kind(TrackKind::HighSpeed as u8);
    a.set_route_hsr(true);
    let quad = route(&mut a, free(0.0, 0.0), free(0.0, -20_000.0), 4);
    let [straight, away] = fork(&mut a, quad, 4, -28_000.0, (3_000.0, -28_000.0));
    let stops = [(quad, "A", -500.0, 4), (quad, "M", -10_000.0, 4), (straight, "S", -27_000.0, 2)].map(|(e, name, y, n)| {
        assert_eq!(a.add_station_as(0, e, 0.0, y, 200, name.into(), TEMPLATE_SIDE, n, 0.0, y), 0, "{name}: {}", a.issue_kinds());
        node_near(&a, 0.0, y)
    });
    let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(away), a.w.net.edge_len[away as usize] - 1_000.0);
    assert_eq!(a.add_station_as(0, away, x, y, 200, "W".into(), TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issue_kinds());
    let west = node_near(&a, x, y);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let make_ordinary = |a: &mut TrackApi| if !ordinary.is_empty() {
        rebuild_tracks(a, 4, ordinary, TrackKind::Regular);
    };
    if !lines_first {
        make_ordinary(&mut a);
    }
    for (l, end) in [(0, west), (1, stops[2])] {
        assert_eq!(a.set_line_with_trains(l, &[stops[0], stops[1], end], 3, 2, 1, 6, 0xff0000 + l, format!("L{l}")), 0, "{}", a.issue_kinds());
        assert_eq!(a.set_line_type(l, TrainType::HighSpeed as u8), 0, "{}", a.issue_kinds());
    }
    if lines_first {
        make_ordinary(&mut a);
    }
    a
}

#[test]
fn tracks_of_two_types_in_one_piece() {
    lines_on_tracks_of_two_types();
    some_tracks_rebuilt();
    planned_track_beside_a_widened_station();
    planned_track_on_a_tight_curve();
    tracks_taken_out_stay_where_they_are();
    tracks_taken_out_change_type();
    tracks_taken_out_of_any_bundle();
    a_line_with_no_way_stays();
    tracks_taken_out_between_terminals();
    planned_tracks_taken_out_are_free();
}

/// What a network looks like with each piece named `old(piece)`: per track its rails, heights and way; per platform where it
/// stands; per line its way, stops, times and trains.
fn looks(a: &TrackApi, old: impl Fn(u32) -> u32) -> [Vec<String>; 3] {
    let net = &a.w.net;
    // (to the mm, read every metre: `snapshot_rails` also reads where a piece's own tracks are pushed, which differs for a part of them)
    let rails = live(a).into_iter().flat_map(|e| net.edge_recs[e as usize].recs().iter().enumerate().map(move |(s, t)| (e, s, t.key))).map(|(e, slot, key)| {
        let (len, n) = (net.edge_len[e as usize], net.edge_len[e as usize].ceil() as usize);
        let pts: Vec<_> = (0..=n).map(|j| net.track_pos_at(e, key, len * j as f64 / n as f64)).map(|(x, y, _)| [x, y].map(|v| (v * 1e3).round() as i64)).collect();
        format!("{} {key} {:?} {} {pts:?}", old(e), net.edge_vert(e), net.slot_ways(e)[slot])
    });
    let spot = |n: u32| (net.node_x[n as usize], net.node_y[n as usize], net.station_name(n));
    let platforms = (0..net.node_count() as u32).filter(|&n| net.node_ok(n)).flat_map(|n| net.node_platforms(n).map(move |p| (n, p.1))).map(|(n, p)| {
        let Some(PlatformAt::On { piece, key, along, face }) = p.at() else { panic!("{p:?}") };
        format!("{:?} {} {key} {along:?} {face} {}", spot(n), old(piece), p.len)
    });
    let lines = (0..net.line_count() as u32).filter(|&l| net.line_ok(l)).map(|l| {
        let way: Vec<_> = net.line_path(l).iter().copied().chain(net.back_path(l).into_iter().flatten()).map(|p| (old(path_edge(p)), path_key(p), path_dir(p))).collect();
        let mut passed = way.clone();
        passed.dedup();
        let stops: Vec<_> = net.line_runs(l).iter().map(|r| r.iter().map(|s| (spot(s.node), s.side, s.place, s.lit)).collect::<Vec<_>>()).collect();
        let i = l as usize;
        let svc = &a.w.svc.lines[i];
        let times = svc.runs.each_ref().map(|r| (r.limits.clone(), r.free.clone()));
        format!("{l} {passed:?} {stops:?} {times:?} {:?} {:?} {:?} {}", net.line_tph[i], net.line_phase.get(i), net.line_trains[i], svc.running)
    });
    let mut all = [rails.collect::<Vec<_>>(), platforms.collect(), lines.collect()];
    all.iter_mut().for_each(|v| v.sort());
    all
}

/// The tracks a line runs on, as slots of the pieces of `n` tracks.
fn slots_of_line(a: &TrackApi, l: u32, n: u8) -> Vec<u8> {
    let net = &a.w.net;
    let way = net.line_path(l).iter().copied().chain(net.back_path(l).into_iter().flatten());
    let mut slots: Vec<u8> = way.filter(|&p| net.edge_tracks[path_edge(p) as usize] == n).map(|p| net.edge_recs[path_edge(p) as usize].slot_of(path_key(p)).unwrap()).collect();
    slots.sort_unstable();
    slots.dedup();
    slots
}

/// Tracks taken out of a bundle with their type unchanged: nothing moves, no line runs otherwise, and one undo puts it back.
fn tracks_taken_out_stay_where_they_are() {
    use super::{carve::carve, rebuild::TrackPicks};
    use crate::track::wasm::test_util::scenes::four_track_in_pairs;
    let scene = four_track_in_pairs();
    for l in [scene.local, scene.express] {
        let mut a = four_track_in_pairs().a;
        let picked = slots_of_line(&a, l, 4);
        let before = a.save();
        let was = looks(&a, |e| e);
        let edges: Vec<u32> = live(&a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == 4).collect();
        let masks = vec![picked.iter().map(|s| 1 << s).sum::<u32>(); edges.len()];
        let picks = TrackPicks::of(&a.w.net, &edges, &masks);
        let (c, refused) = carve(&a.w.net, &edges, &picks, TrackKind::Monorail, &Default::default());
        assert!(refused.is_empty(), "line {l} on {picked:?}: {:?}", refused.iter().map(|r| &r.why).collect::<Vec<_>>());
        assert_eq!(c.piece.len(), edges.len());
        assert_eq!(a.run(c.op()), 0, "{}", a.issues());
        let now = looks(&a, |e| c.old(e));
        for (k, what) in ["rails", "platforms", "lines"].into_iter().enumerate() {
            for (x, y) in was[k].iter().zip(&now[k]) {
                let at = x.bytes().zip(y.bytes()).take_while(|(p, q)| p == q).count();
                let near = |s: &str| s.chars().skip(at.saturating_sub(300)).take(600).collect::<String>();
                assert!(x == y, "line {l} on {picked:?}: {what} changed:\n{}\n{}", near(x), near(y));
            }
            assert_eq!(was[k].len(), now[k].len(), "{what}");
        }
        for (&e, &f) in &c.piece {
            assert_eq!([e, f].map(|e| a.w.net.edge_tracks[e as usize] as usize), [4 - picked.len(), picked.len()]);
        }
        let nodes: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).collect();
        assert_eq!(a.w.net.validate(&live(&a), &nodes, &[0, 1]), vec![]);
        assert_eq!(a.check_invariants_lines(&a.invariant_lines()), "");
        let saved = a.save();
        let mut loaded = api_rich();
        assert!(loaded.load(&saved));
        assert!(loaded.save() == saved, "saved again");
        assert_eq!(a.undo(), 0);
        assert!(a.save() == before, "one undo");
    }
}

/// Built tracks of a quad made a type that shares no piece with the rest: they cost what they would on a piece of their own,
/// nothing moves, and each line runs on.
fn tracks_taken_out_change_type() {
    use super::{carve::carve, rebuild::TrackPicks};
    use crate::track::wasm::test_util::scenes::{four_track, four_track_in_pairs};
    let scene = four_track_in_pairs();
    for kind in [TrackKind::Monorail, TrackKind::RubberTyred, TrackKind::Maglev] {
        for l in [scene.local, scene.express] {
            let [mut a, mut alone] = [(); 2].map(|_| four_track_in_pairs().a);
            let picked = slots_of_line(&a, l, 4);
            let row = format!("{kind:?}, line {l} on {picked:?}");
            let was = looks(&a, |e| e);
            let paid = rebuild_tracks(&mut a, 4, &picked, kind);
            let pairs: BTreeMap<u32, u32> = a.last_taken_out().chunks(2).map(|p| (p[0], p[1])).collect();
            assert!(!pairs.is_empty(), "{row}");
            let now = looks(&a, |e| pairs.iter().find(|p| *p.1 == e).map_or(e, |p| *p.0));
            assert!(was[0] == now[0], "{row}: rails moved");
            assert!(was[1] == now[1], "{row}: platforms:\n{:?}\n{:?}", was[1], now[1]);
            for (&e, &f) in &pairs {
                assert_eq!([e, f].map(|e| a.w.net.edge_kind[e as usize]), [TrackKind::Regular, kind], "{row}");
            }
            for l in [scene.local, scene.express] {
                assert!(!a.w.net.line_broken[l as usize], "{row}: line {l}");
            }
            assert_eq!(a.check_invariants_lines(&a.invariant_lines()), "", "{row}");
            let saved = a.save();
            let mut loaded = api_rich();
            assert!(loaded.load(&saved));
            assert!(loaded.save() == saved, "{row}: saved again");

            // the same tracks a piece of their own before the change
            let edges: Vec<u32> = pairs.keys().copied().collect();
            let masks = vec![picked.iter().map(|s| 1 << s).sum::<u32>(); edges.len()];
            let (c, _) = carve(&alone.w.net, &edges, &TrackPicks::of(&alone.w.net, &edges, &masks), kind, &Default::default());
            assert_eq!(alone.run(c.op()), 0, "{row}: {}", alone.issues());
            let own: Vec<u32> = c.piece.values().copied().collect();
            let quote = alone.rebuild_quote(&own, &[], 99.0, kind as i32 + 1, &[])[0];
            assert!((quote - paid).abs() < 1e-6, "{row}: paid {paid}, {quote} on a piece of their own");
        }
    }

    // What is joined to a track that stays changes nothing.
    let refused = |a: &mut TrackApi, n: u8, slots: &[u8], kind: TrackKind, why: &str| tracks_refused(a, n, None, slots, kind, why);
    // the outer pair's own crossovers run over the middle pair, whichever of the two is picked
    let mut outer = four_track();
    for l in [outer.local, outer.express] {
        let picked = slots_of_line(&outer.a, l, 4);
        refused(&mut outer.a, 4, &picked, TrackKind::Monorail, "CrossoverBetween");
    }
    // a line out on one track of a double and back on the other
    let (mut double, _) = run_with_a_crossover(2);
    refused(&mut double, 2, &[0], TrackKind::Monorail, "JoinsOwnOnly:Monorail");
    // a crossover from a picked track to one that stays; between two picked ones it goes along
    let (mut quad, xo) = run_with_a_crossover(4);
    assert_eq!(quad.remove_line(0), 0);
    refused(&mut quad, 4, &[0, 1, 2], TrackKind::Monorail, "JoinsOwnOnly:Monorail");
    refused(&mut quad, 4, &[2, 3], TrackKind::Tram, "KeepsKind:Regular");
    rebuild_tracks(&mut quad, 4, &[2, 3], TrackKind::Monorail);
    assert_eq!(quad.w.net.edge_kind[xo as usize], TrackKind::Monorail);

    // in the blueprint, one undo
    let mut a = api_rich();
    let e = route(&mut a, free(0.0, 0.0), free(0.0, -6_000.0), 4);
    for (name, y) in [("A", -500.0), ("Z", -5_500.0)] {
        let on = piece_near(&a, 0.0, y);
        assert_eq!(a.add_station_as(0, on, 0.0, y, 200, name.into(), TEMPLATE_SIDE, 4, 0.0, y), 0, "{name}: {}", a.issue_kinds());
    }
    let before = a.save();
    assert_eq!(a.set_edges_kind(&[e], TrackKind::Maglev as i32 + 1, &[0b1100]), 0, "{}", a.issue_kinds());
    let pair = a.last_taken_out();
    assert_eq!([pair[0], pair[1]].map(|e| a.w.net.edge_kind[e as usize]), [TrackKind::Regular, TrackKind::Maglev]);
    let after = a.save();
    assert_eq!(a.undo(), 0);
    assert!(a.save() == before);
    assert_eq!(a.redo(), 0);
    assert!(a.save() == after, "redo");
}

/// Tracks `slots` of `edges`, or of every piece of `n` tracks, can't be `kind`, for `why`: a quote of nothing, and nothing changed.
fn tracks_refused(a: &mut TrackApi, n: u8, edges: Option<&[u32]>, slots: &[u8], kind: TrackKind, why: &str) {
    let before = a.save();
    let edges = edges.map_or_else(|| live(a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == n).collect(), <[u32]>::to_vec);
    let masks = vec![slots.iter().map(|s| 1 << s).sum(); edges.len()];
    let quote = a.rebuild_quote(&edges, &[], 99.0, kind as i32 + 1, &masks);
    assert_eq!((quote[0], quote[3] as usize), (0.0, edges.len()), "{slots:?} of {n}");
    assert_ne!(a.rebuild_pieces(&edges, &[], 99.0, kind as i32 + 1, &masks), 0, "{slots:?} of {n}");
    assert_eq!(a.issue_kinds(), why, "{slots:?} of {n}");
    assert!(a.save() == before, "{slots:?} of {n}");
}

/// `n` built tracks along y = 0 from 0 to 8 km, in two joined pieces, over cross streets, with stations A 240 m before the
/// joint (so its platforms push track past it) and Z.
fn two_pieces_and_stations(n: u8, template: u8) -> TrackApi {
    let mut a = api_rich();
    let e = route(&mut a, free(0.0, 0.0), free(4_000.0, 0.0), n);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    extend(&mut a, e, 8_000.0, 0.0, n);
    super::ground_tests::add_road_grid(&mut a, -500.0, -500.0, 8_500.0, 500.0, 200);
    for (name, x) in [("A", 3_700.0), ("Z", 7_000.0)] {
        let on = piece_near(&a, x, 0.0);
        assert_eq!(a.add_station_as(0, on, x, 0.0, 120, name.into(), template, n, x, 0.0), 0, "{name}: {}", a.issue_kinds());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    a
}

/// Which tracks are picked, and what stands on and beside them, makes no difference.
fn tracks_taken_out_of_any_bundle() {
    use super::{carve::carve, rebuild::TrackPicks};
    use crate::track::net::Issue;
    use crate::track::wasm::test_util::draw_xo;
    let mono = TrackKind::Monorail;
    let stations = |a: &TrackApi| {
        let net = &a.w.net;
        let mut all: Vec<_> = (0..net.node_count() as u32).filter(|&n| net.node_ok(n) && net.is_station(n)).map(|n| (net.station_of(n), net.station_name(n).to_string())).collect();
        all.sort();
        all.dedup();
        all
    };
    for (n, slots) in [(4, &[2, 3][..]), (4, &[0, 1]), (4, &[1, 2]), (4, &[0, 1, 2]), (2, &[0])] {
        for template in [TEMPLATE_SIDE, TEMPLATE_ISLAND] {
            let row = format!("{slots:?} of {n}, template {template}");
            let mut a = two_pieces_and_stations(n, template);
            let mut alone = two_pieces_and_stations(n, template); // (a save holds no roads)
            assert!(alone.save() == a.save(), "{row}");
            let (was, names) = (looks(&a, |e| e), stations(&a));
            let edges: Vec<u32> = live(&alone).into_iter().filter(|&e| alone.w.net.edge_tracks[e as usize] == n).collect();
            assert!(edges.len() > 1 && edges.iter().any(|&e| !alone.w.net.edge_roads(e).is_empty()), "{row}");

            let paid = rebuild_tracks(&mut a, n, slots, mono);
            let pairs: BTreeMap<u32, u32> = a.last_taken_out().chunks(2).map(|p| (p[1], p[0])).collect();
            let now = looks(&a, |e| pairs.get(&e).copied().unwrap_or(e));
            assert!(was[0] == now[0], "{row}: rails moved");
            assert!(was[1] == now[1], "{row}: platforms:\n{:?}\n{:?}", was[1], now[1]);
            assert_eq!(stations(&a), names, "{row}");
            assert_eq!(a.check_invariants_lines(&a.invariant_lines()), "", "{row}");

            let masks = vec![slots.iter().map(|s| 1 << s).sum::<u32>(); edges.len()];
            let (c, _) = carve(&alone.w.net, &edges, &TrackPicks::of(&alone.w.net, &edges, &masks), mono, &Default::default());
            assert_eq!(alone.run(c.op()), 0, "{row}: {}", alone.issues());
            let own: Vec<u32> = c.piece.values().copied().collect();
            let quote = alone.rebuild_quote(&own, &[], 99.0, mono as i32 + 1, &[])[0];
            assert!(paid > 0.0 && (quote - paid).abs() < 1e-6, "{row}: paid {paid}, {quote} on a piece of their own");
        }
    }

    // a pick that ends where its tracks go on
    let mut a = two_pieces_and_stations(4, TEMPLATE_SIDE);
    let first = piece_near(&a, 1_000.0, 0.0);
    tracks_refused(&mut a, 4, Some(&[first]), &[2, 3], mono, "JoinsOwnOnly:Monorail");
    // a planned crossover from a picked track to one that stays; one between picked tracks goes along, free
    draw_xo(&mut a, 5_000.0, 2.0, 5_100.0, -2.0);
    tracks_refused(&mut a, 4, None, &[2, 3], mono, "JoinsOwnOnly:Monorail");
    // (so a piece it cuts is paid for whole, as an own piece, as some tracks of a piece and as the whole piece)
    for (n, kind, y) in [(4, mono, [6.0, 2.0]), (4, TrackKind::HighSpeed, [6.0, 2.0]), (2, TrackKind::HighSpeed, [2.0, -2.0])] {
        let [mut a, mut without] = [(); 2].map(|_| two_pieces_and_stations(n, TEMPLATE_SIDE));
        let xo = draw_xo(&mut a, 5_000.0, y[0], 5_100.0, y[1]);
        let paid = [&mut a, &mut without].map(|a| rebuild_tracks(a, n, &[0, 1], kind));
        assert!(paid[1] > 0.0 && (paid[0] - paid[1]).abs() < 1e-6, "{kind:?} on {n}: {paid:?}");
        assert!(!a.w.net.edge_built[xo as usize]);
        assert!(kind != mono || a.w.net.edge_kind[xo as usize] == mono);
    }

    // What is wrong already doesn't block it: built on the ground where the water is now.
    let mut a = two_pieces_and_stations(4, TEMPLATE_SIDE);
    a.w.net.set_water_mask(Box::new(|x: f64, _y: f64| x > 5_000.0 && x < 5_300.0));
    a.w.reload();
    let wet = |a: &TrackApi| a.w.net.validate(&live(a), &[], &[]).iter().filter(|i| matches!(i, Issue::GroundOverWater { .. })).count();
    assert_eq!(wet(&a), 1);
    rebuild_tracks(&mut a, 4, &[2, 3], mono);
    assert_eq!(wet(&a), 2, "on both pieces");
}

/// A line with no way, its stop at A on a platform of each half: it stays, and lets go of the one that goes.
fn a_line_with_no_way_stays() {
    use crate::track::runs::RunStop;
    let mut a = two_pieces_and_stations(4, TEMPLATE_ISLAND);
    let far = route(&mut a, free(0.0, 3_000.0), free(4_000.0, 3_000.0), 2);
    assert_eq!(a.add_station_as(0, far, 2_000.0, 3_000.0, 120, "D".into(), TEMPLATE_SIDE, 2, 2_000.0, 3_000.0), 0, "{}", a.issue_kinds());
    let [st, z, off] = [(3_700.0, 0.0), (7_000.0, 0.0), (2_000.0, 3_000.0)].map(|(x, y)| node_near(&a, x, y));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[st, z], 4, 2, 1, 0, 0, "Lost".into()), 0, "{}", a.issues());
    let keys: Vec<u8> = a.w.net.edge_recs[piece_near(&a, 3_700.0, 0.0) as usize].recs().iter().map(|t| t.key).collect();
    let mut d = a.w.net.line_data(l).unwrap();
    d.path.clear();
    d.back = None;
    d.stops = vec![z, st, off];
    // (in the middle of the line: an end's two stops are always at one platform)
    let at = |key: u8| RunStop::pinned(st, 0, Some(key));
    let [west, east] = [z, off].map(RunStop::auto);
    d.circuit.set_runs(&a.w.net, [vec![west, at(keys[0]), east], vec![east, at(keys[3]), west]]);
    a.w.net.set_line(l, Some(d)).unwrap();
    let held = |a: &TrackApi| {
        let net = &a.w.net;
        net.line_runs(l).iter().flatten().filter(|s| net.station_of(s.node) == net.station_of(st)).map(|s| (s.node, s.place)).collect::<Vec<_>>()
    };
    assert_eq!(held(&a), [(st, Some(keys[0])), (st, Some(keys[3]))]);
    rebuild_tracks(&mut a, 4, &[2, 3], TrackKind::Monorail);
    assert_eq!(a.w.net.line_stops(l), &[z, st, off]);
    assert_eq!(held(&a), [(st, Some(keys[0])), (st, None)]);
}

/// A line on one pair of a quad, Terminals at the ends and a platform the player picked: taking its pair out changes nothing
/// of where it stops.
fn tracks_taken_out_between_terminals() {
    use crate::track::upgrades::TERMINAL;
    use crate::track::wasm::test_util::{light_all_ends, scenes::four_track_in_pairs};
    let mut scene = four_track_in_pairs();
    // (at the Terminals its trains would turn back over both pairs)
    assert_eq!(scene.a.remove_line(scene.express), 0, "{}", scene.a.issues());
    assert_eq!(scene.a.set_station_upgrade(&[scene.st_a, scene.st_c], TERMINAL, true), 0, "{}", scene.a.issues());
    light_all_ends(&mut scene.a);
    let mut d = scene.a.w.net.line_data(scene.local).unwrap();
    d.circuit.each_stop(|s| if s.node == scene.st_b { s.pin_to(s.node, s.side, s.place) });
    assert_eq!(scene.a.run(Op::Line { id: scene.local, data: Some(d) }), 0, "{}", scene.a.issues());
    let l = scene.local;
    let stands = |a: &TrackApi| {
        assert!(!a.w.net.line_broken[l as usize] && a.w.svc.lines[l as usize].running);
        a.w.net.line_runs(l).iter().flatten().map(|s| (a.w.net.station_name(s.node).to_string(), a.w.net.station_data(s.node).unwrap().upgrades, s.side, s.place, s.lit, s.pin)).collect::<Vec<_>>()
    };
    let was = stands(&scene.a);
    assert!(was.iter().any(|s| s.4.count_ones() == 2), "two platforms to turn back on: {was:?}");
    let picked = slots_of_line(&scene.a, l, 4);
    rebuild_tracks(&mut scene.a, 4, &picked, TrackKind::Monorail);
    assert_eq!(stands(&scene.a), was);
}

/// Tracks still in the blueprint beside built ones, picked alone: they change type free, and Construct charges them once, with
/// the platform a built station has planned on one of them.
fn planned_tracks_taken_out_are_free() {
    let mut a = api_rich();
    let e = route(&mut a, free(0.0, 0.0), free(4_000.0, 0.0), 2);
    assert_eq!(a.add_station_as(0, e, 2_000.0, 0.0, 120, "B".into(), TEMPLATE_SIDE, 2, 2_000.0, 0.0), 0, "{}", a.issue_kinds());
    let st = node_near(&a, 2_000.0, 0.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    for _ in 0..2 {
        assert_eq!(a.add_track(&[e], -1), 0, "{}", a.issue_kinds());
    }
    let recs = a.w.net.edge_recs[e as usize].recs().to_vec();
    let right = a.station_picture(st)[0];
    assert_eq!(a.add_station_platform(st, recs[3].key, right, 0, 1), 0, "{}", a.issue_kinds());
    let planned: Vec<u8> = (0..4).filter(|&s| recs[s as usize].planned).collect();
    assert_eq!(planned, [2, 3]);
    let built = |a: &TrackApi| a.w.net.total_and_built_cost().1;
    let worth = built(&a);

    assert_eq!(rebuild_tracks(&mut a, 4, &planned, TrackKind::Monorail), 0.0);
    let own = a.last_taken_out()[1];
    assert_eq!([e, own].map(|e| (a.w.net.edge_kind[e as usize], a.w.net.edge_built[e as usize], a.w.net.edge_tracks[e as usize])), [(TrackKind::Regular, true, 2), (TrackKind::Monorail, false, 2)]);
    assert!((built(&a) - worth).abs() < 1e-6, "{worth}, then {}", built(&a));
    let held = |a: &TrackApi| (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n) && !a.station_planned_slots(n).is_empty()).collect::<Vec<_>>();
    let [stop] = held(&a)[..] else { panic!("the planned platform: {:?}", held(&a)) };
    assert_eq!(a.w.net.station_base_built(stop as usize, || false), 0.0, "no platform laid at it");
    let (saved, mut loaded) = (a.save(), api_rich());
    assert!(loaded.load(&saved));
    assert!(loaded.save() == saved, "saved again");

    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let (paid, rise) = (cash - a.cash(), built(&a) - worth);
    assert!(paid > 0.0 && (paid - rise).abs() < 1e-6, "paid {paid} for {rise}");
    assert_eq!((held(&a), a.w.net.edge_built[own as usize]), (vec![], true));
}

fn lines_on_tracks_of_two_types() {
    let laid = |a: &TrackApi| {
        let net = &a.w.net;
        let tracks = |path: &[crate::track::net::PathEntry]| path.iter().map(|&p| (path_edge(p), path_key(p), path_dir(p))).collect::<Vec<_>>();
        let lines: Vec<_> = (0..2).map(|l| (tracks(net.line_path(l)), net.back_path(l).map(|p| tracks(&p)), net.line_runs(l).clone())).collect();
        let ways: Vec<_> = live(a).into_iter().map(|e| (e, net.edge_recs[e as usize].ways(net.right_hand))).collect();
        (lines, ways, snapshot_rails(net, 5.0))
    };
    let timed = |a: &TrackApi, l: usize| a.w.svc.lines[l].runs.each_ref().map(|r| (r.limits.clone(), r.free.clone()));
    let quad = |a: &TrackApi| piece_near(a, 0.0, -5_000.0);
    let [fast, mixed, slow] = [&[][..], &[2, 3], &[0, 1, 2, 3]].map(|s| quad_with_a_line_on_each_pair(s, true));
    let (now, was) = (laid(&mixed), laid(&fast));
    assert_eq!((now.0, now.1), (was.0, was.1), "only times change");
    assert!(now.2 == was.2, "rails moved");
    assert_eq!([&fast, &mixed, &slow].map(|a| a.w.net.edge_kind[quad(a) as usize]), [TrackKind::HighSpeed, TrackKind::HighSpeed, TrackKind::Regular]);
    assert!(!slow.w.net.edge_recs[quad(&slow) as usize].any_ordinary(), "all ordinary has no marks");
    assert_eq!(timed(&mixed, 0), timed(&fast, 0), "the line on the high-speed pair");
    assert_ne!(timed(&mixed, 1), timed(&fast, 1));
    assert_eq!(timed(&mixed, 1), timed(&slow, 1), "the line on the ordinary pair");

    // Laid after the marks, both lines take the high-speed pair between A and M, and the one for the other double changes
    // lanes once.
    let [fast, mixed] = [&[][..], &[2, 3]].map(|s| quad_with_a_line_on_each_pair(s, false));
    assert_eq!(mixed.w.net.line_runs(0), fast.w.net.line_runs(0), "the line for the high-speed double");
    let (net, e) = (&mixed.w.net, quad(&mixed));
    for l in 0..2 {
        for path in [net.line_path(l).to_vec(), net.back_path(l).unwrap()] {
            let on: Vec<u8> = path.iter().filter(|&&p| path_edge(p) == e).map(|&p| path_key(p)).collect();
            assert!(!on.is_empty() && on.iter().all(|&k| net.track_kind(e, k).is_hsr()), "line {l} runs on {on:?}: {path:?}");
        }
    }
}

/// An ordinary run of `n` tracks with three stations, a line, and a crossover between its two tracks on the right.
fn run_with_a_crossover(n: u8) -> (TrackApi, u32) {
    let mut a = api_rich();
    a.set_auto_crossovers(false);
    route(&mut a, free(0.0, 0.0), free(0.0, -10_000.0), n);
    let stops = [("A", -500.0), ("M", -5_000.0), ("Z", -9_500.0)].map(|(name, y)| {
        let on = piece_near(&a, 0.0, y);
        assert_eq!(a.add_station_as(0, on, 0.0, y, 200, name.into(), TEMPLATE_SIDE, n, 0.0, y), 0, "{name}: {}", a.issue_kinds());
        node_near(&a, 0.0, y)
    });
    let on = piece_near(&a, 0.0, -2_500.0) as f64;
    let (x, to) = if n == 2 { (-2.0, 2.0) } else { (-6.0, -2.0) };
    a.set_route_join(&[x, -2_500.0, to, -2_600.0]);
    let xo = route(&mut a, [2.0, on, x, -2_500.0, 0.0], [2.0, on, to, -2_600.0, 0.0], 1);
    a.set_route_join(&[]);
    assert!(a.w.net.is_crossover_single(xo));
    assert_eq!(a.set_line_with_trains(0, &stops, 3, 2, 1, 6, 0xff0000, "L".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.set_line_type(0, TrainType::HighSpeed as u8), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    (a, xo)
}

/// A platform between two tracks widens them, so the station's price holds track: built tracks are priced as their own
/// type, whatever a planned track beside them is, and everything is paid once.
fn planned_track_beside_a_widened_station() {
    let near = |a: f64, b: f64| (a - b).abs() < 1e-6;
    let copy = |a: &TrackApi| {
        let mut b = api_rich();
        assert!(b.load(&a.save()));
        b
    };
    let at = |a: &TrackApi| piece_near(a, 0.0, -3_000.0);
    let station = |a: &TrackApi| node_near(a, 0.0, -5_000.0);
    // (what stands, built new: the pieces and the station)
    let worth = |a: &TrackApi| live(a).into_iter().map(|e| a.w.net.built_edge_cost(e)).sum::<f64>() + a.w.net.station_build_price(station(a));
    let slots = |a: &TrackApi, planned: bool| a.w.net.edge_recs[at(a) as usize].recs().iter().enumerate().filter(|(_, t)| t.planned == planned).map(|(s, _)| 1 << s).collect::<Vec<u32>>();
    let kinds = |a: &TrackApi, planned: bool| a.w.net.edge_recs[at(a) as usize].recs().iter().filter(|t| t.planned == planned).map(|t| a.w.net.track_kind(at(a), t.key)).collect::<Vec<_>>();
    let (fast, slow) = (TrackKind::HighSpeed as i32 + 1, TrackKind::Regular as i32 + 1);

    let mut built = api_rich();
    let on = route(&mut built, free(0.0, 0.0), free(0.0, -10_000.0), 2);
    assert_eq!(built.add_station_as(0, on, 0.0, -5_000.0, 200, "I".into(), TEMPLATE_ISLAND, 2, 0.0, -5_000.0), 0, "{}", built.issue_kinds());
    assert_eq!(built.construct_all(), 0, "{}", built.issue_kinds());
    assert!(built.w.net.spread_split(station(&built)).1 > 0.0, "the station widens the built tracks");
    let mut mixed = copy(&built);
    rebuild_tracks(&mut mixed, 2, &[0], TrackKind::HighSpeed);

    for side in [-1, 1] {
        // the built tracks ordinary, then one of each, each with a planned track beside them
        let [mut ordinary_wide, mixed_wide] = [&built, &mixed].map(|a| {
            let mut a = copy(a);
            let on = at(&a);
            assert_eq!(a.add_track(&[on], side), 0, "side {side}: {}", a.issue_kinds());
            a
        });
        let planned: u32 = slots(&ordinary_wide, true).iter().sum();
        let on = at(&ordinary_wide);

        // A planned track can't be tram on its own.
        let before = ordinary_wide.save();
        assert_ne!(ordinary_wide.rebuild_pieces(&[on], &[], 99.0, TrackKind::Tram as i32 + 1, &[planned]), 0, "side {side}");
        assert!(ordinary_wide.save() == before, "side {side}: tram refused");

        let (start, cash) = (worth(&ordinary_wide), ordinary_wide.cash());
        assert_eq!(ordinary_wide.rebuild_pieces(&[on], &[], 99.0, fast, &[planned]), 0, "side {side}: {}", ordinary_wide.issue_kinds());
        assert_eq!((kinds(&ordinary_wide, true), kinds(&ordinary_wide, false)), (vec![TrackKind::HighSpeed], vec![TrackKind::Regular; 2]), "side {side}");
        assert!(ordinary_wide.cash() == cash && near(worth(&ordinary_wide), start), "side {side}: paid once: a planned track changes no built price, {start} then {}", worth(&ordinary_wide));
        let turned = copy(&ordinary_wide);
        assert_eq!(ordinary_wide.construct_all(), 0, "side {side}: {}", ordinary_wide.issue_kinds());
        let (paid, rise) = (cash - ordinary_wide.cash(), worth(&ordinary_wide) - start);
        assert!(near(paid, rise), "side {side}: paid once: {paid} for {rise}");

        // Beside a planned high-speed track the built ones rebuild at the price they have without it, and Construct then
        // charges only what isn't built yet: a high-speed track back to ordinary, and ordinary track raised.
        let mut mixed_wide = mixed_wide;
        let one = at(&mixed_wide);
        let planned: u32 = slots(&mixed_wide, true).iter().sum();
        // (1 where it is high speed already)
        let _ = mixed_wide.rebuild_pieces(&[one], &[], 99.0, fast, &[planned]);
        assert_eq!(kinds(&mixed_wide, true), vec![TrackKind::HighSpeed], "side {side}");
        for (beside, plain, level, code) in [(&mixed_wide, &mixed, 99.0, slow), (&turned, &built, 1.0, 0)] {
            let [mut beside, mut plain] = [beside, plain].map(copy);
            let picks = [&beside, &plain].map(|a| if code == 0 {
                vec![]
            } else {
                vec![a.w.net.edge_recs[at(a) as usize].recs().iter().enumerate().filter(|(_, t)| !t.planned && a.w.net.track_kind(at(a), t.key).is_hsr()).map(|(s, _)| 1 << s).sum::<u32>()]
            });
            let (from, to) = (at(&beside), at(&plain));
            let without = plain.rebuild_quote(&[to], &[], level, code, &picks[1])[0];
            let quote = beside.rebuild_quote(&[from], &[], level, code, &picks[0])[0];
            assert!(without > 0.0 && near(quote, without), "side {side}, level {level}: paid once: {quote}, without the planned track {without}");
            let cash = beside.cash();
            assert_eq!(beside.rebuild_pieces(&[from], &[], level, code, &picks[0]), 0, "side {side}, level {level}: {}", beside.issue_kinds());
            assert!(near(cash - beside.cash(), quote), "side {side}, level {level}");
            let (stood, cash) = (worth(&beside), beside.cash());
            assert_eq!(beside.construct_all(), 0, "side {side}, level {level}: {}", beside.issue_kinds());
            let (paid, rise) = (cash - beside.cash(), worth(&beside) - stood);
            assert!(near(paid, rise), "side {side}, level {level}: paid once: {paid} for {rise}");
        }
    }
}

/// A planned track beside an ordinary curve too tight for high speed stays ordinary.
fn planned_track_on_a_tight_curve() {
    let mut a = api_rich();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 3000.0, 0.0], &[3000.0, 0.0, 40.0, 0.0], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let curve = live(&a)[0];
    assert_eq!(a.add_track(&[curve], 1), 0, "{}", a.issue_kinds());
    let slot: u32 = a.w.net.edge_recs[curve as usize].recs().iter().enumerate().filter(|(_, t)| t.planned).map(|(s, _)| 1 << s).sum();
    assert!(slot > 0);
    let before = a.save();
    assert_ne!(a.rebuild_pieces(&[curve], &[], 99.0, TrackKind::HighSpeed as i32 + 1, &[slot]), 0);
    assert_eq!(a.issue_kinds(), "Geom:RadiusTooSmall");
    assert!(a.save() == before);
}

fn some_tracks_rebuilt() {
    use crate::track::net::Priced;
    use crate::track::wasm::money::edge_upkeep;
    let near = |a: f64, b: f64| (a - b).abs() < 1e-6;
    for (n, picked) in [(2u8, &[0u8][..]), (4, &[1, 2]), (4, &[0]), (4, &[2, 3])] {
        let row = format!("{picked:?} of {n}");
        let rest: Vec<u8> = (0..n).filter(|s| !picked.contains(s)).collect();
        let all: Vec<u8> = (0..n).collect();
        let (slow, xo) = run_with_a_crossover(n);
        let [mut mixed, mut fast] = [(); 2].map(|_| run_with_a_crossover(n).0);
        let before = mixed.save();
        assert!(before == slow.save() && before == fast.save());
        let paid = rebuild_tracks(&mut mixed, n, picked, TrackKind::HighSpeed);
        let paid_all = rebuild_tracks(&mut fast, n, &all, TrackKind::HighSpeed);

        // Rails, heights, directions, stops and crossovers as before; the prices are the tracks' shares.
        let laid = |a: &TrackApi| {
            let net = &a.w.net;
            let at: Vec<_> = live(a).into_iter().map(|e| (e, net.edge_recs[e as usize].ways(net.right_hand), net.edge_vert(e).to_vec(), net.is_crossover_single(e))).collect();
            (at, a.line_stops(0), snapshot_rails(net, 5.0))
        };
        assert!(laid(&mixed) == laid(&slow), "{row}: something moved");
        let nets = [&slow, &mixed, &fast].map(|a| &a.w.net);
        let part = picked.len() as f64 / n as f64;
        for e in live(&mixed) {
            let cost = nets.map(|net| net.built_edge_cost(e));
            let upkeep = nets.map(|net| edge_upkeep(net, e as usize).unwrap());
            if nets[1].edge_tracks[e as usize] != n {
                // (the line has crossovers of its own, to turn back)
                let as_in = if nets[1].edge_kind[e as usize].is_hsr() { 2 } else { 0 };
                assert!(e != xo || (as_in == 2) == (picked == [2, 3]), "{row}: the crossover is as the slower track it joins");
                assert!(near(cost[1], cost[as_in]) && near(upkeep[1], upkeep[as_in]), "{row}: the crossover costs {cost:?}");
                continue;
            }
            assert!(cost[2] > cost[0] && near(cost[1], cost[0] + part * (cost[2] - cost[0])), "{row}: {cost:?}");
            assert!(near(upkeep[1], upkeep[0] + part * (upkeep[2] - upkeep[0])), "{row}: {upkeep:?}");
            let shares: f64 = nets[1].track_shares(e, Priced::Built).iter().map(|s| s.1).sum();
            assert!(near(shares, crate::track::cost::tracks_share(n)));
            for (s, t) in nets[1].edge_recs[e as usize].recs().iter().enumerate() {
                let as_in = if picked.contains(&(s as u8)) { 2 } else { 0 };
                let time = nets.map(|net| net.track_time(e, t.key));
                assert_eq!(time[1], time[as_in], "{row}: track {s} of {time:?}");
                assert!(time[2] < time[0], "{row}: {time:?}");
            }
        }

        let pushed: Vec<[f64; 3]> = slow.line_stops(0).iter().map(|&s| nets.map(|net| net.pushes_price(&net.spread_all().pushes.iter().filter(|p| p.0 == s).map(|p| p.1.clone()).collect::<Vec<_>>()).1)).collect();

        // Saved and loaded, split by a station and joined again, each track keeps its type.
        let kinds = |a: &TrackApi| live(a).into_iter().map(|e| a.w.net.edge_recs[e as usize].recs().iter().map(|t| a.w.net.track_kind(e, t.key)).collect::<Vec<_>>()).collect::<Vec<_>>();
        let saved = mixed.save();
        let mut loaded = api_rich();
        assert!(loaded.load(&saved), "{row}: it loads");
        assert_eq!(kinds(&loaded), kinds(&mixed), "{row}: loaded");
        assert!(loaded.save() == saved, "{row}: saved again");
        let (whole, on) = (kinds(&loaded), piece_near(&loaded, 0.0, -7_000.0));
        assert_eq!(loaded.add_station_as(0, on, 0.0, -7_000.0, 200, "New".into(), TEMPLATE_SIDE, n, 0.0, -7_000.0), 0, "{row}: {}", loaded.issue_kinds());
        let own = |a: &TrackApi, e: u32| a.w.net.edge_recs[e as usize].recs().iter().map(|t| a.w.net.track_kind(e, t.key)).collect::<Vec<_>>();
        for y in [-6_500.0, -7_500.0] {
            assert_eq!(own(&loaded, piece_near(&loaded, 0.0, y)), own(&mixed, piece_near(&mixed, 0.0, y)), "{row}: split at {y}");
        }
        let new = node_near(&loaded, 0.0, -7_000.0);
        assert_eq!(loaded.remove_station(new), 0, "{row}: {}", loaded.issue_kinds());
        assert_eq!(kinds(&loaded), whole, "{row}: joined again");

        // A track planned beside either type is quoted with no row below zero, and Construct charges the rows' sum.
        for side in if n == 2 { &[-1, 1][..] } else { &[] } {
            let mut wide = api_rich();
            assert!(wide.load(&saved));
            // (the app keeps the trains owned and hands them back)
            wide.set_fleets(&mixed.fleets());
            let on = piece_near(&wide, 0.0, -7_000.0);
            assert_eq!(wide.add_track(&[on], *side), 0, "{row}, side {side}: {}", wide.issue_kinds());
            assert!(wide.w.net.edge_planned(on) && wide.w.net.edge_recs[on as usize].any_ordinary());
            // The planned track picked alone changes type free, also where it turns a piece of ordinary built track.
            let planned_slot: u32 = wide.w.net.edge_recs[on as usize].recs().iter().enumerate().filter(|(_, t)| t.planned).map(|(s, _)| 1 << s).sum();
            let mut alone = api_rich();
            assert!(alone.load(&wide.save()));
            alone.set_fleets(&mixed.fleets());
            // (all ordinary first; 1 where it already is)
            let _ = alone.rebuild_pieces(&[on], &[], 99.0, TrackKind::Regular as i32 + 1, &[]);
            let (code, cash) = (TrackKind::HighSpeed as i32 + 1, alone.cash());
            assert_eq!(alone.rebuild_quote(&[on], &[], 99.0, code, &[planned_slot])[0], 0.0, "{row}, side {side}");
            assert_eq!(alone.rebuild_pieces(&[on], &[], 99.0, code, &[planned_slot]), 0, "{row}, side {side}: {}", alone.issue_kinds());
            assert_eq!(alone.cash(), cash, "{row}, side {side}: a planned track is paid on Construct");
            let kinds_of = |a: &TrackApi, planned: bool| a.w.net.edge_recs[on as usize].recs().iter().filter(|t| t.planned == planned).map(|t| a.w.net.track_kind(on, t.key)).collect::<Vec<_>>();
            assert_eq!((kinds_of(&alone, true), kinds_of(&alone, false)), (vec![TrackKind::HighSpeed], vec![TrackKind::Regular; 2]), "{row}, side {side}");

            // Rebuilt whole as the other type, the planned track goes along free and only the built track that changes is
            // paid; asked again, nothing changes and nothing is paid.
            let types = |a: &TrackApi, planned: bool| a.w.net.edge_recs[on as usize].recs().iter().filter(|t| t.planned == planned).map(|t| a.w.net.track_kind(on, t.key)).collect::<Vec<_>>();
            let own = types(&wide, true);
            let other = if own[0].is_hsr() { TrackKind::Regular } else { TrackKind::HighSpeed };
            let mut whole = api_rich();
            assert!(whole.load(&wide.save()));
            whole.set_fleets(&mixed.fleets());
            let code = other as i32 + 1;
            let quote = whole.rebuild_quote(&[on], &[], 99.0, code, &[])[0];
            let cash = whole.cash();
            assert_eq!(whole.rebuild_pieces(&[on], &[], 99.0, code, &[]), 0, "{row}, side {side}: {}", whole.issue_kinds());
            assert_eq!((types(&whole, true), types(&whole, false)), (vec![other; own.len()], vec![other; 2]), "{row}, side {side}");
            // (no road crossing or station comes from the planned track: the price is that of the piece without it)
            let mut plain = api_rich();
            assert!(plain.load(&saved));
            plain.set_fleets(&mixed.fleets());
            let without = plain.rebuild_quote(&[on], &[], 99.0, code, &[])[0];
            assert!(near(quote, without), "{row}, side {side}: {quote}, without the planned track {without}");
            assert!(near(cash - whole.cash(), quote), "{row}, side {side}: quoted {quote}, paid {}", cash - whole.cash());
            let (saved, cash) = (whole.save(), whole.cash());
            assert_eq!(whole.rebuild_quote(&[on], &[], 99.0, code, &[])[0], 0.0);
            assert_ne!(whole.rebuild_pieces(&[on], &[], 99.0, code, &[]), 0);
            assert!(whole.save() == saved && whole.cash() == cash, "{row}, side {side}: nothing left to rebuild");
            for rows in [wide.w.net.blueprint_cost_items(), wide.blueprint_cost_items()] {
                assert!(!rows.is_empty() && rows.chunks_exact(7).all(|r| r[6] >= 0.0), "{row}, side {side}: {rows:?}");
            }
            let quoted: f64 = wide.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum();
            let cash = wide.cash();
            assert_eq!(wide.construct_all(), 0, "{row}, side {side}: {}", wide.issue_kinds());
            assert!(near(cash - wide.cash(), quoted), "{row}, side {side}: quoted {quoted}, paid {}", cash - wide.cash());
        }

        // The rest next equals all at once, saved bytes included, and back again gives what was there.
        let paid_rest = rebuild_tracks(&mut mixed, n, &rest, TrackKind::HighSpeed);
        assert!(near(paid + paid_rest, paid_all), "{row}: paid {paid} and {paid_rest}, all at once {paid_all}; the track each station pushes aside, ordinary, mixed and high speed: {pushed:?}");
        assert!(mixed.save() == fast.save(), "{row}: in two steps differs from all at once");
        let limits = |a: &TrackApi| a.w.svc.lines[0].runs.each_ref().map(|r| (r.limits.clone(), r.free.clone()));
        assert_eq!(limits(&mixed), limits(&fast), "{row}: the line's times");
        rebuild_tracks(&mut mixed, n, picked, TrackKind::Regular);
        rebuild_tracks(&mut mixed, n, &rest, TrackKind::Regular);
        assert!(mixed.save() == before, "{row}: back again");
        assert_eq!(limits(&mixed), limits(&slow), "{row}: the line's times, back again");
    }
}

// Northbound like piece 43. Straighten the approaches, retaining the distances to the fork and crossover.
fn berlin_central(crossover: bool) -> Layout {
    let mut a = api_rich();
    a.set_auto_crossovers(false);
    let approach = route(&mut a, free(0.0, -276.98), free(0.0, 0.0), 6);
    let piece = extend(&mut a, approach, 0.0, 374.44, 6);
    let north = extend(&mut a, piece, 0.0, 1100.19, 6);
    let start = at_node(&a, a.w.net.edge_a[approach as usize]);
    a.set_route_pick(&[approach as f64, 0.0, 0.0, 3.0, -1.0, 0.0, 0.0, -1.0]);
    let through = route(&mut a, start, free(0.0, -759.34), 4);
    a.set_route_pick(&[approach as f64, 4.0, 0.0, 5.0, -1.0, 0.0, 0.0, -1.0]);
    route(&mut a, start, free(350.0, -976.98), 2);
    let on = |x, y| [2.0, approach as f64, x, y, 0.0];
    a.set_route_join(&[-2.0, -253.65, 2.0, -174.91]);
    route(&mut a, on(-2.0, -253.65), on(2.0, -174.91), 1);
    let south = piece_near(&a, 0.0, -80.0);
    let stops = [(through, "South", -520.0, 4), (piece, "Central", 112.925, 6), (north, "North", 750.0, 6)]
        .map(|(e, name, y, n)| {
            assert_eq!(a.add_station_as(2, e, 0.0, y, 200, name.into(), TEMPLATE_SIDE, n, 0.0, y),
                0, "{name}: {}", a.issue_kinds());
            node_near(&a, 0.0, y)
        });
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    if !crossover {
        let single = crate::track::wasm::test_util::live(&a).into_iter().find(|&e| a.w.net.edge_tracks[e as usize] == 1).unwrap();
        assert_eq!(a.delete_pieces(&[single], &[]), 0, "{}", a.issue_kinds());
    }
    three_lines(&mut a, &stops);
    Layout { api: a, piece, station: stops[1], stretch: vec![piece, south, north] }
}
