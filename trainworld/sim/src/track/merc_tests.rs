use crate::track::lv::Lv;
use super::frame::{self, merc_k, FrameKind};
use super::geom::{self, Corner, Pi};
use super::net::Network;
use super::params::*;
use super::tests::{cuts_gone_wrong, quarters};
use super::wasm::test_util::{api_rich, ends, free, node_near, scenes, terrain_block};
use super::wasm::TrackApi;
use super::world::TrackWorld;

fn world_in(kind: FrameKind) -> TrackWorld {
    TrackWorld::new(Network::new_in(kind, -73.985, 40.758, true))
}

#[test]
fn t6145_a_clamped_corner_stored_back_keeps_its_arc() {
    let w = world_in(FrameKind::Merc);
    let (x, y) = w.net.frame().from_lonlat(-73.985, 40.758);
    let mut v = [
        Pi::new(x, y, 0.0, Lv::GROUND),
        Pi::new(x + 5000.0, y, 9000.0, Lv::GROUND),
        Pi::new(x + 10000.0, y + 6000.0, 0.0, Lv::GROUND),
    ];
    let midpoint = |f: &geom::Fit| {
        let arc = f.pieces.iter().find(|p| p.k != 0.0).unwrap();
        arc.at(arc.len / 2.0)
    };
    let f = geom::fit_in(&v, true);
    assert_eq!(f.clamped, [1]);
    v[1].radius = floor_mm(f.radius[1]);
    let g = geom::fit_in(&v, true);
    let (x0, y0, _) = midpoint(&f);
    let (x1, y1, _) = midpoint(&g);
    let gap = (x1 - x0).hypot(y1 - y0) / merc_k(y0);
    assert!(gap < QUANT, "arc middle moved {gap} m");
    assert!((g.tangent[1] - 5000.0).abs() < QUANT, "tangent {} m", g.tangent[1]);

    // T-7549: a 25 m curve at latitude 60 cut anywhere stays one: rounded down, its radius would be too small.
    let (x, y) = w.net.frame().from_lonlat(-73.985, 60.0);
    let k = merc_k(y);
    let (sin, cos) = 60_f64.to_radians().sin_cos();
    let corner = |dx: f64, dy: f64, r: f64| Corner::new(quant(x + dx * k), quant(y + dy * k), r);
    let tight = [corner(0.0, 0.0, 0.0), corner(60.0, 0.0, 25.0), corner(60.0 + 60.0 * cos, 60.0 * sin, 0.0)];
    let straight = 60.0 - 25.0 * 30_f64.to_radians().tan();
    let wrong = cuts_gone_wrong(|| world_in(FrameKind::Merc), &tight, quarters(straight + 2.1, straight + 24.0), None);
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}

/// One network and where its middle lies, so an edit is written in metres from there wherever the seam is.
struct Scene {
    a: TrackApi,
    x0: f64,
}

/// The scenes' latitude (Fiji's), plane y.
const Y0: f64 = -1_900_000.0;

impl Scene {
    /// As the page gives it, -180 to 180.
    fn x(&self, dx: f64) -> f64 {
        frame::fold(quant(self.x0 + dx))
    }
    fn end(&self, dx: f64, dy: f64) -> [f64; 5] {
        free(self.x(dx), Y0 + dy)
    }
    /// `rows` of `wide` numbers starting with x and y, as an edit takes them.
    fn at(&self, rows: &[f64], wide: usize) -> Vec<f64> {
        rows.chunks(wide).flat_map(|r| [self.x(r[0]), Y0 + r[1]].into_iter().chain(r[2..].iter().copied())).collect()
    }
    fn node(&self, dx: f64, dy: f64) -> u32 {
        node_near(&self.a, self.a.w.net.home(self.x(dx)), Y0 + dy)
    }
    fn piece(&self, dx: f64, dy: f64) -> u32 {
        scenes::piece_near(&self.a, self.a.w.net.home(self.x(dx)), Y0 + dy)
    }
    fn station(&self, name: &str) -> u32 {
        scenes::station_named(&self.a, name)
    }

    /// Everything the seam may not change, a line each, to the bit: the save, and what is worked out from its records.
    fn picture(&self) -> Vec<String> {
        let (net, svc) = (&self.a.w.net, &self.a.w.svc);
        let mut out = vec![];
        for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
            let i = e as usize;
            out.push(format!("piece {e}: {:?} {:?} {:?}", net.edge_len[i], net.edge_cost[i], net.edge_time[i]));
            out.push(format!("piece {e} shape: {:?}", net.pieces.get(net.edge_pieces[i]).iter().map(|p| (p.len, p.y0, p.k, p.plen)).collect::<Vec<_>>()));
            // (roads landing later are read off the piece as it lies, so to a few nanometres)
            let roads: Vec<_> = net.edge_roads(e).iter().map(|r| format!("{:.4} x{}", r[0], r[1])).collect();
            out.push(format!("piece {e} ground: water {:?} roads {roads:?} terrain {:?}", net.edge_water(e), net.edge_terrain(e)));
        }
        for n in (0..net.node_count() as u32).filter(|&n| net.node_ok(n)) {
            out.push(format!("node {n}: {:?} {:?} {:?}", frame::fold(net.node_x[n as usize]), net.node_y[n as usize], net.station_berth(n).map(|b| (frame::fold(b[0]), b[1]))));
        }
        for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l)) {
            let i = l as usize;
            out.push(format!("line {l}: {:?} {:?} {:?}", net.line_tph[i], net.trains_of(i), net.line_phase.get(i)));
            out.push(format!("line {l} at weekends: {:?} {:?}", net.line_tph_rest.get(i), net.line_phase_rest.get(i)));
            for dir in 0..2 {
                out.push(format!("line {l} way {dir}: {:?}", self.a.stop_times(l, dir, 0)));
            }
            if let Some(s) = svc.lines.get(l as usize) {
                out.push(format!("line {l} round: {:?} {:?} {:?}", s.round_trip, s.trains, s.delay));
            }
        }
        for day in [0.0, 5.0, 6.0] {
            out.push(format!("trips on day {day}: {:?}", self.a.trips_whole((day * 24.0 + 8.0) * 3600.0)));
        }
        out.push(format!("gaps {:?} untimed {:?} eras {:?}", self.a.w.gap_left, self.a.untimed_lines(), svc.encode_eras(net)));
        out.push(format!("save: {:?}", self.a.save()));
        out
    }
}

/// Lengths, m, and times, s: what a player reads, which another longitude changes by no more than its millimetres.
fn measures(a: &TrackApi) -> Vec<f64> {
    let net = &a.w.net;
    let lens = (0..net.edge_count()).filter(|&e| net.edge_ok(e as u32)).map(|e| net.edge_len[e]);
    let times = (0..net.line_count() as u32).filter(|&l| net.line_ok(l)).flat_map(|l| [a.stop_times(l, 0, 0), a.stop_times(l, 1, 0)].concat());
    lens.chain(times).collect()
}

type Step = (&'static str, fn(&mut Scene) -> u32);

/// A curve, a flyover, crossings, stations with a line, and a move of built track; a bus and a ferry line; a building
/// and a named bus stop; undo and redo.
const STEPS: &[Step] = &[
    ("double track on a curve", |s| {
        let v = s.at(&[0.0, 400.0, 900.0, 0.0], 4);
        s.a.add_route(&ends(s.end(-3000.0, 0.0), s.end(3000.0, 0.0)), &v, 2, false)
    }),
    ("station West", |s| { let n = s.node(-3000.0, 0.0); s.a.add_station(1, n, 0.0, 0.0, 120, "West".into()) }),
    ("station East", |s| { let n = s.node(3000.0, 0.0); s.a.add_station(1, n, 0.0, 0.0, 120, "East".into()) }),
    ("station Mid", |s| {
        let (x, y) = (s.x(40.0), Y0 + 200.0);
        let e = s.piece(40.0, 200.0);
        s.a.add_station(2, e, x, y, 120, "Mid".into())
    }),
    ("line", |s| {
        let (l, stops) = (s.a.new_line_id(), [s.station("West"), s.station("Mid"), s.station("East")]);
        s.a.set_line_with_trains(l, &stops, 6, 3, 2, 6, 0xcc0000, "L".into())
    }),
    ("construct", |s| s.a.construct_all()),
    ("track over it on a ramp", |s| {
        s.a.set_route_ramp(true);
        let r = s.a.add_route(&ends(s.end(900.0, -2500.0), s.end(-700.0, 2500.0)), &[], 2, false);
        s.a.set_route_ramp(false);
        r
    }),
    ("a branch", |s| {
        let (x, y) = (s.x(1500.0), Y0 + 200.0);
        let e = s.piece(1500.0, 200.0);
        s.a.add_route(&ends([2.0, e as f64, x, y, 0.0], s.end(-1200.0, -1800.0)), &[], 1, false)
    }),
    ("single track across both", |s| s.a.add_route(&ends(s.end(-2000.0, -900.0), s.end(2500.0, -1100.0)), &[], 1, false)),
    ("undo", |s| s.a.undo()),
    ("redo", |s| s.a.redo()),
    ("reshape it", |s| {
        let (e, v) = (s.piece(-1500.0, -950.0), s.at(&[-1200.0, -600.0, 400.0], 3));
        let shown = s.a.preview_edge(e, &v)[0];
        s.a.set_edge_pis(e, &v) + u32::from(shown != 1.0)
    }),
    ("a free station", |s| {
        let v = ends(s.end(-90.0, 2900.0), s.end(110.0, 2900.0));
        s.a.preview_free_station(&v, 2, 120) + s.a.add_free_station(&v, 2, 120, "Free".into())
    }),
    ("move the free station", |s| {
        let n = [s.node(-90.0, 2900.0), s.node(110.0, 2900.0)];
        let shown = s.a.preview_move_nodes(&n, 30.0, 200.0)[0];
        s.a.move_nodes(&n, 30.0, 200.0) + u32::from(shown != 1.0)
    }),
    ("a station by its pointer", |s| {
        let (e, x) = (s.piece(-2100.0, 60.0), s.x(-2100.0));
        let pick = scenes::TEMPLATE_SIDE;
        s.a.preview_station_as(3, e, x, Y0 + 60.0, 120, pick, 2, x, Y0 + 60.0) + s.a.add_station_as(3, e, x, Y0 + 60.0, 120, "Picked".into(), pick, 2, x, Y0 + 60.0)
    }),
    ("a point on it", |s| {
        let (x, y) = (s.x(5.0), Y0 - 1000.0);
        let e = s.piece(5.0, -1000.0);
        s.a.add_point(e, x, y)
    }),
    ("move its end", |s| { let n = s.node(2500.0, -1100.0); let x = s.x(-2400.0); s.a.move_node(n, x, Y0 - 1500.0) }),
    ("undo the move", |s| s.a.undo()),
    ("move built track", |s| { let n = s.node(3000.0, 0.0); let x = s.x(3100.0); s.a.move_node(n, x, Y0 + 60.0) }),
    ("a bus line", |s| {
        let (l, p) = (s.a.new_line_id(), s.at(&[-900.0, 700.0, 1.0, 100.0, 800.0, 0.0, 1300.0, 650.0, 1.0], 3));
        assert!(s.a.bus_quote(u32::MAX, &p)[2] == 1.0);
        s.a.set_bus_line(l, &p, 480, 600, 1200, 0, "B".into())
    }),
    ("the bus line drawn again", |s| {
        let (l, p) = (s.a.bus_lines()[0], s.at(&[-900.0, 700.0, 1.0, 100.0, 800.0, 0.0, 1500.0, 700.0, 1.0], 3));
        s.a.set_bus_route(l, &p)
    }),
    ("a busway station", |s| { let x = s.x(700.0); s.a.preview_brt_station(x, Y0 + 830.0, 0.0) + s.a.add_brt_station(x, Y0 + 830.0, 0.0, "Way".into()) }),
    ("its stops placed by hand", |s| { let l = s.a.bus_lines()[0]; s.a.set_bus_hand(l) }),
    ("a bus stop by hand", |s| { let l = s.a.bus_lines()[0]; let x = s.x(20.0); s.a.set_bus_stop(l, x, Y0 + 790.0, true) }),
    ("that stop for one way only", |s| { let l = s.a.bus_lines()[0]; let x = s.x(20.0); assert!(s.a.bus_stop_turn(l, x, Y0 + 790.0) != 0); s.a.turn_bus_stop(l, x, Y0 + 790.0) }),
    ("a stop for the other way", |s| { let l = s.a.bus_lines()[0]; let x = s.x(600.0); s.a.shift_bus_stop(l, x, Y0 + 770.0, false, u32::MAX, 0.0) }),
    ("a named bus stop", |s| { let x = s.x(-10.0); s.a.name_keep(u32::MAX, x, Y0 + 800.0, "Corner".into()) }),
    ("that stop joined to a station", |s| {
        let (x, t) = (s.x(-10.0), s.station("Way"));
        assert!(s.a.keep_at(x, Y0 + 800.0) != u32::MAX);
        s.a.connect_keep(u32::MAX, x, Y0 + 800.0, 0, t, 0.0, 0.0)
    }),
    ("a building", |s| {
        let n = s.station("Mid") as usize;
        let (x, y) = (s.a.w.net.node_x[n], s.a.w.net.node_y[n]);
        s.a.add_building(&[x - 60.0, y - 40.0, x + 50.0, y - 40.0, x + 50.0, y + 40.0, x - 60.0, y + 40.0], "Hall".into())
    }),
    ("port A", |s| { let (x, b) = (s.x(-4000.0), s.x(-3990.0)); s.a.add_port(x, Y0 - 5000.0, b, Y0 - 5100.0, "A".into()) }),
    ("port B", |s| { let (x, b) = (s.x(-20.0), s.x(20.0)); s.a.add_port(x, Y0 - 5000.0, b, Y0 - 5100.0, "B".into()) }),
    ("port C", |s| { let (x, b) = (s.x(4000.0), s.x(3990.0)); s.a.add_port(x, Y0 - 5000.0, b, Y0 - 5100.0, "C".into()) }),
    ("a ferry line", |s| {
        use super::ferry::{K_PORT, K_ROUTE};
        let (l, ports, kinds) = (s.a.new_line_id(), [s.station("A"), s.station("B"), s.station("C")], [K_PORT as f64, K_ROUTE as f64]);
        let p = s.at(&[-3990.0, -5100.0, kinds[0], 7.0, -900.0, -5600.0, kinds[1], 7.0, 20.0, -5100.0, kinds[0], 7.0, 3990.0, -5100.0, kinds[0], 7.0], 4);
        s.a.set_ferry_line(l, &ports, &p, 900, 1200, 1800, 0, "F".into())
    }),
    ("delete the bus line", |s| { let l = s.a.bus_lines()[0]; s.a.remove_line(l) }),
    ("bring it back", |s| s.a.undo()),
    ("delete the ferry line", |s| { let l = s.a.ferry_lines()[0]; s.a.remove_line(l) }),
    ("bring that back", |s| s.a.undo()),
    ("delete it again", |s| s.a.redo()),
    ("and back", |s| s.a.undo()),
    ("the ferry's route drawn again", |s| {
        let (l, ports) = (s.a.ferry_lines()[0], [s.station("A"), s.station("B"), s.station("C")]);
        let p = s.at(&[-3990.0, -5100.0, super::ferry::K_PORT as f64, 7.0, 20.0, -5100.0, super::ferry::K_PORT as f64, 7.0, 3990.0, -5100.0, super::ferry::K_PORT as f64, 7.0], 4);
        assert!(s.a.ferry_quote(l, &ports, &p, 60.0)[3] == 1.0);
        s.a.set_ferry_route(l, &ports, &p)
    }),
    ("construct the rest", |s| s.a.construct_all()),
];

/// The scene round `lon`, laid with the seam at `seams[0]` and before step k moved to `seams[k % len]`: a picture after
/// each step, and one after a save and load.
fn laid_round(lon: f64, seams: &[f64], late: bool) -> Vec<Vec<String>> {
    scene_round(lon, seams, late).0
}

/// `laid_round`, and the `measures` of what it laid.
fn scene_round(lon: f64, seams: &[f64], late: bool) -> (Vec<Vec<String>>, Vec<f64>) {
    let mut s = Scene { a: api_rich(), x0: quant(frame::EARTH_R * lon.to_radians()) };
    s.a.move_seam(seams[0]);
    let mut out = vec![];
    for (k, (name, step)) in STEPS.iter().enumerate() {
        if late {
            s.a.move_seam(seams[k % seams.len()]);
        }
        assert_eq!(step(&mut s), 0, "{name} at {lon} with the seam at {:?}: {}", s.a.w.net.seam, s.a.issue_text());
        out.push(s.picture());
    }
    // a move in the middle of the game, with a line on another continent
    let (x, y) = (frame::fold(s.x0 + frame::WORLD_W / 3.0), Y0 + 6e6);
    assert_eq!(s.a.add_route(&ends(free(x, y), free(x + 4000.0, y)), &[], 2, false), 0);
    let stops = [x, x + 4000.0].map(|x| {
        let n = node_near(&s.a, s.a.w.net.home(x), y);
        assert_eq!(s.a.add_station(1, n, 0.0, 0.0, 120, "Far".into()), 0, "{}", s.a.issue_text());
        s.a.last_stations()[0]
    });
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &stops, 6, 3, 2, 6, 0xcc, "Far".into()), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issue_text());
    out.push(s.picture());
    let seam = s.a.w.net.seam;
    s.a.move_seam(quant(frame::fold(s.x0 - frame::WORLD_W / 5.0)));
    assert!(s.a.w.net.seam != seam);
    assert_same("a move in the middle of the game", &out[out.len() - 1..], &[s.picture()]);
    let bytes = s.a.save();
    let mut b = api_rich();
    assert!(b.load(&bytes));
    out.push(Scene { a: b, x0: s.x0 }.picture());
    (out, measures(&s.a))
}

fn assert_same(what: &str, was: &[Vec<String>], now: &[Vec<String>]) {
    let steps = STEPS.iter().map(|s| s.0).chain(["a line far away", "saved and loaded"]);
    for ((step, p), q) in steps.zip(was).zip(now) {
        let wrong: Vec<_> = p.iter().zip(q).filter(|(p, q)| p != q).take(3).map(|(p, q)| (&p[..p.len().min(400)], &q[..q.len().min(400)])).collect();
        assert!(wrong.is_empty() && p.len() == q.len(), "{what}, after {step}: {wrong:#?}");
    }
}

#[test]
fn the_same_scene_across_the_meridian_is_the_same_network() {
    scenes_are_the_same();
    ferries_lie_over_180();
    ground_is_read_the_same();
    seam_moves_only_for_what_it_would_part();
    opened_as_players_have_it();
    the_gap_is_clear();
    poles_are_refused();
}

fn scenes_are_the_same() {
    let at = |lon: f64| quant(frame::EARTH_R * lon.to_radians());
    // away from 180: the seam in its place, elsewhere from the start, and moved before every edit
    let still = laid_round(100.0, &[frame::SEAM_180], false);
    assert_same("seam first at 20 east", &still, &laid_round(100.0, &[at(20.0)], false));
    assert_same("seam first at 100.1 east", &still, &laid_round(100.0, &[at(100.1)], false));
    let kept = laid_round(100.0, &[frame::SEAM_180], true);
    assert_same("seam moved each time", &kept, &laid_round(100.0, &[at(20.0), frame::SEAM_180, at(-60.0)], true));
    // over 180
    let (over, long) = scene_round(180.0, &[0.0], false);
    let (_, away) = scene_round(0.0, &[frame::SEAM_180], false);
    let apart = long.iter().zip(&away).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(long.len() == away.len() && apart < 0.01, "over 180 and at 0 differ by {apart}");
    assert_same("over 180, seam at 90 west", &over, &laid_round(180.0, &[at(-90.0)], false));
    let kept = laid_round(180.0, &[0.0], true);
    // from 180, where it moves out of the way by itself
    assert_same("over 180, seam at 180", &over, &laid_round(180.0, &[frame::SEAM_180], false));
    assert_same("over 180, seam moved each time", &kept, &laid_round(180.0, &[at(-90.0), 0.0, at(90.0)], true));
}

/// In the game's own place for the seam, 180, a ferry goes over it the short way (T-4248).
fn ferries_lie_over_180() {
    use super::ferry::{K_PORT, K_WAYPOINT};
    let at = |lon: f64| quant(frame::EARTH_R * lon.to_radians());
    // each point `dx`, `dy` from the middle and its kind; a port's landing lies 40 m on to the east and 90 m to the south
    let sail = |lon: f64, pts: &[(f64, f64, u8)]| -> Vec<Vec<f64>> {
        let mut s = Scene { a: api_rich(), x0: at(lon) };
        let mut ports = vec![];
        for (i, p) in pts.iter().enumerate().filter(|(_, p)| p.2 == K_PORT) {
            let (x, bx) = (s.x(p.0 + 40.0), s.x(p.0));
            assert_eq!(s.a.preview_port(x, Y0 + p.1 - 90.0, bx, Y0 + p.1), 0, "port {i} at {lon}");
            assert_eq!(s.a.add_port(x, Y0 + p.1 - 90.0, bx, Y0 + p.1, format!("P{i}")), 0, "port {i} at {lon}");
            // (a landing by the seam moves it in a test; in the game it stays)
            s.a.move_seam(frame::SEAM_180);
            ports.push(s.a.last_port());
            let berth = s.a.port_berth(s.a.last_port());
            assert!((berth[0] - bx).abs() < 2e-3 && berth[1] == quant(Y0 + p.1), "berth {i} at {lon}: {berth:?}, asked {bx}");
        }
        let rows: Vec<f64> = pts.iter().flat_map(|p| [p.0, p.1, p.2 as f64, 7.0]).collect();
        let (l, route) = (s.a.new_line_id(), s.at(&rows, 4));
        let quote = s.a.ferry_quote(l, &ports, &route, 60.0);
        assert_eq!(s.a.set_ferry_line(l, &ports, &route, 900, 1200, 1800, 0, "F".into()), 0);
        assert_eq!(s.a.construct_all(), 0);
        assert_eq!(s.a.w.net.seam, frame::SEAM_180);
        let figures = |a: &TrackApi| -> Vec<Vec<f64>> {
            let samples = a.run_samples(l, 0, 200.0, 0.25, 0, usize::MAX);
            // each step between two samples, which runs on over 180
            let steps = samples[4..1 + 3 * samples[0] as usize].chunks(3).zip(samples[1..].chunks(3)).flat_map(|(b, a)| [b[0] - a[0], b[1] - a[1]]).collect();
            vec![vec![a.ferry_m(l)], a.stop_times(l, 0, 0), a.stop_times(l, 1, 0), a.line_trips(l, 0.0, 86_400.0).into_iter().map(|v| if v.is_nan() { -1.0 } else { v }).collect(), steps]
        };
        let was = figures(&s.a);
        assert_eq!(s.a.remove_line(l), 0);
        assert_eq!(s.a.undo(), 0);
        assert_eq!(s.a.redo(), 0);
        assert_eq!(s.a.undo(), 0);
        assert_eq!(figures(&s.a), was, "after undo at {lon}");
        let saved = s.a.save();
        let mut b = api_rich();
        assert!(b.load(&saved), "the save at {lon} opens");
        assert!(b.save() == saved, "the save at {lon} loads as it was");
        assert_eq!(figures(&b), was, "loaded at {lon}");
        if lon == 180.0 {
            // a save from before: its line keeps going the long way
            let mut old = api_rich();
            old.set_load_level(crate::track::save::SHORT_WAY_LEVEL - 1);
            assert!(old.load(&saved));
            assert!(pts.len() > 2 || old.ferry_m(l) > 1e7 && old.ferry_m(l) + was[0][0] < 4.1e7, "{} m the long way", old.ferry_m(l));
        }
        [vec![quote], was].concat()
    };
    let (p, w) = (K_PORT, K_WAYPOINT);
    let trips: [&[(f64, f64, u8)]; 5] = [
        &[(-4000.0, 0.0, p), (5000.0, 300.0, p)],
        // back over it, by a waypoint on 180, and a landing and its berth on either side
        &[(6000.0, 0.0, p), (0.0, -900.0, w), (-20.0, 2000.0, p)],
        &[(-9000.0, 0.0, p), (0.0, 700.0, w), (0.0, 1400.0, w), (3000.0, 0.0, p), (-3000.0, -4000.0, p)],
        // the width of the Pacific, Yokohama to Seattle
        &[(-4.49e6, 0.0, p), (6.4e6, 400.0, p)],
        &[(6.4e6, 0.0, p), (1000.0, 9000.0, w), (-4.49e6, 400.0, p)],
    ];
    for (k, pts) in trips.iter().enumerate() {
        let (over, home) = (sail(180.0, pts), sail(if k < 3 { 100.0 } else { 0.0 }, pts));
        for (part, (a, b)) in over.iter().zip(&home).enumerate() {
            let apart = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(a.len() == b.len() && apart < 0.01, "trip {k}, part {part}: {} and {} figures, {apart} apart", a.len(), b.len());
        }
    }
}

/// Water, roads, terrain and street speeds round (`lon`, `lat`), each over both sides of it.
fn add_ground(a: &mut TrackApi, lon: f64, lat: f64) {
    use super::roads::{merc, EXTENT, TILES};
    // a river 200 m wide, 600 m east of the middle, and another in the middle
    let row: Vec<u32> = (0..=60).map(|r| r * 4).collect();
    let xs: Vec<u16> = (0..60).flat_map(|_| [9, 11, 16, 18]).collect();
    a.add_pack_water(100.0, -1000.0, -3000.0, 30, 60, &row, &xs, lon, lat);
    // a road north and south about every 300 m
    let (x, y) = merc(lon, lat);
    let (tx, ty) = ((x / EXTENT).floor() as i64, (y / EXTENT).floor() as i64);
    for (dx, dy) in (-4..=4).flat_map(|dx| (-3..=3).map(move |dy| (dx, dy))) {
        let (mut pts, starts) = (vec![], [0, 2, 4, 6, 8]);
        for k in 0..5 {
            pts.extend([400 + 800 * k, -64, 400 + 800 * k, EXTENT as i32 + 64]);
        }
        assert!(a.add_road_tile((tx + dx).rem_euclid(TILES as i64) as u32, (ty + dy) as u32, EXTENT, &pts, &starts, &[1; 5]));
    }
    // mountains in the degree either side
    for lo in [lon - 0.5, lon + 0.5] {
        assert!(a.add_terrain(&terrain_block(if lo < 180.0 { lo } else { lo - 360.0 }, lat, 3)));
    }
    let (people, zones) = ([40_000.0f32, 10.0, 10.0, 10.0], [0, 1, 2, 3]);
    a.add_pack_streets(2000.0, -4000.0, -1000.0, 4, 1, &people, &people, &zones, &[0, 1, 2, 3], &[0; 4], &[], &[1; 4], lon, lat);
}

/// Elevated track, track on the ground and a bus over the ground of `add_ground`, which comes `before` or after them, with the seam at `seam`.
fn over_ground(lon: f64, seam: f64, before: bool) -> Vec<String> {
    let mut s = Scene { a: api_rich(), x0: quant(frame::EARTH_R * lon.to_radians()) };
    s.a.move_seam(seam);
    let (_, lat) = s.a.w.net.frame().to_lonlat(0.0, Y0);
    if before {
        add_ground(&mut s.a, lon, lat);
    }
    let up = |p: [f64; 5]| [p[0], p[1], p[2], p[3], 1.0];
    let v = s.at(&[-200.0, 300.0, 1200.0, 1.0], 4);
    assert_eq!(s.a.add_route(&ends(up(s.end(-3000.0, 0.0)), up(s.end(2500.0, 100.0))), &v, 2, false), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.add_route(&ends(s.end(-3000.0, 4000.0), s.end(2800.0, 3900.0)), &[], 2, false), 0, "{}", s.a.issue_text());
    let (l, p) = (s.a.new_line_id(), s.at(&[-3500.0, 500.0, 1.0, 100.0, 520.0, 0.0, 3300.0, 450.0, 1.0], 3));
    assert_eq!(s.a.set_bus_line(l, &p, 480, 600, 1200, 0, "B".into()), 0, "{}", s.a.issue_text());
    if !before {
        let dry = s.picture();
        s.a.add_pack_water(100.0, -1000.0, -1000.0, 1, 1, &[0, 2], &[0, 1], if lon < 0.0 { lon + 3.0 } else { lon - 3.0 }, lat);
        assert!(s.picture() == dry, "water far away changes nothing");
        add_ground(&mut s.a, lon, lat);
        // as working out the whole network again gives
        let added = s.picture();
        s.a.rebuild_water();
        assert!(s.picture() == added);
    }
    let [up, down] = [0.0, 4000.0].map(|dy| s.piece(0.0, dy));
    let found = [s.a.w.net.edge_water(up).len(), s.a.w.net.edge_roads(down).len(), s.a.w.net.edge_terrain(down).len()];
    assert!(found[0] == 2 && found[1] > 10 && found[2] > 0, "at {lon} with the seam at {seam}: {found:?}");
    s.picture()
}

fn ground_is_read_the_same() {
    let at = |lon: f64| quant(frame::EARTH_R * lon.to_radians());
    for (lon, seams) in [(100.0, [frame::SEAM_180, at(20.0), at(100.2)]), (180.0, [0.0, at(-90.0), at(90.0)])] {
        let was = over_ground(lon, seams[0], true);
        for seam in seams {
            for before in [true, false] {
                let now = over_ground(lon, seam, before);
                let wrong: Vec<_> = was.iter().zip(&now).filter(|(p, q)| p != q).take(3).collect();
                assert!(wrong.is_empty() && was.len() == now.len(), "at {lon}, seam at {seam}, ground first {before}: {wrong:#?}");
            }
        }
    }
}

/// A game with nothing in it, its middle at 180.
fn at_180() -> Scene {
    Scene { a: api_rich(), x0: -frame::SEAM_180 }
}

impl Scene {
    /// Single track between two free ends, x and y from the middle.
    fn lay(&mut self, a: (f64, f64), b: (f64, f64)) -> u32 {
        self.a.add_route(&ends(self.end(a.0, a.1), self.end(b.0, b.1)), &[], 1, false)
    }
    fn seam(&self) -> f64 {
        self.a.w.net.seam
    }
}

fn seam_moves_only_for_what_it_would_part() {
    use frame::{SEAM_180, WORLD_W};
    // one thing near 180 leaves it, so does one across it but far; the next near them moves it
    let mut s = at_180();
    assert_eq!(s.lay((-3000.0, 0.0), (-1000.0, 0.0)), 0);
    assert_eq!(s.lay((9000.0, 0.0), (12000.0, 0.0)), 0);
    assert_eq!(s.seam(), SEAM_180);
    assert_eq!(s.lay((500.0, 300.0), (2500.0, 300.0)), 0);
    assert!(s.seam() != SEAM_180 && s.a.w.net.edge_count() == 3);

    // a click between two ends on one side whose track bows over it: the preview says what the click does
    let mut s = at_180();
    let v = s.at(&[100.0, 0.0, 200.0, 0.0], 4);
    let e = ends(s.end(-2000.0, -2000.0), s.end(-2000.0, 2000.0));
    assert_eq!(s.a.preview_route(&e, &v, 1, false)[0], 1.0, "{}", s.a.issue_text());
    assert!(s.seam() != SEAM_180);
    s.a.move_seam(SEAM_180);
    assert_eq!(s.a.add_route(&e, &v, 1, false), 0, "{}", s.a.issue_text());
    assert!(s.seam() != SEAM_180);

    // the piece at a node dragged over it: only its other end says so
    let mut s = at_180();
    assert_eq!(s.lay((-9000.0, 0.0), (-7000.0, 0.0)), 0);
    let (n, x) = (s.node(-7000.0, 0.0), s.x(8000.0));
    assert_eq!(s.a.move_node(n, x, Y0), 0, "{}", s.a.issue_text());
    assert!(s.seam() != SEAM_180 && (s.a.w.net.edge_len[0] * frame::merc_k(Y0) - 17000.0).abs() < 1.0);

    // undo and redo of a move that needs room, with the seam back at 180 meanwhile
    let far = s.a.save();
    assert_eq!(s.a.undo(), 0);
    let near = s.a.save();
    for (redo, now) in [(true, &far), (false, &near), (true, &far)] {
        if redo { s.a.move_seam(SEAM_180) }
        assert_eq!(if redo { s.a.redo() } else { s.a.undo() }, 0, "{}", s.a.issue_text());
        assert!(&s.a.save() == now && s.seam() != SEAM_180);
    }

    // track all the way round leaves no room: the piece that closes the ring is refused, as today, and no other edit is
    let mut s = at_180();
    let step = WORLD_W / 200.0;
    let mut last = s.end(3000.0, 0.0);
    for k in 1..200 {
        let to = s.end(3000.0 + step * k as f64 - if k == 199 { 6000.0 - step } else { 0.0 }, 0.0);
        let r = s.a.add_route(&ends(last, to), &[], 1, false);
        assert_eq!(r, 0, "piece {k}: {}", s.a.issue_text());
        last = to;
    }
    let seam = s.seam();
    assert_ne!(s.lay((-3000.0, 0.0), (3000.0, 0.0)), 0);
    assert!(s.a.issue_kinds().contains("OutsideWorld") && s.seam() == seam, "{}", s.a.issue_kinds());
    assert_eq!(s.lay((-9000.0, 900.0), (-7000.0, 900.0)), 0, "{}", s.a.issue_text());
}

/// A save with a bus, or track, over 180 opened in the game as players have it, where the seam stays at 180 but for one.
fn opened_as_players_have_it() {
    let bus: Step = ("a bus line", |s| {
        let (l, p) = (s.a.new_line_id(), s.at(&[-900.0, 700.0, 1.0, 100.0, 800.0, 0.0, 1500.0, 700.0, 1.0], 3));
        s.a.set_bus_line(l, &p, 480, 600, 1200, 0, "B".into())
    });
    for (what, lon, step) in [("a bus over 180", 180.0f64, bus), ("track over 180", 180.0, STEPS[0]), ("a bus elsewhere", 100.0, bus)] {
        let mut s = Scene { a: api_rich(), x0: quant(frame::EARTH_R * lon.to_radians()) };
        assert_eq!((step.1)(&mut s), 0, "{what}: {}", s.a.issue_text());
        assert_eq!(s.a.construct_all(), 0, "{what}: {}", s.a.issue_text());
        let (was, bytes, moved) = (s.picture(), s.a.save(), lon == 180.0);
        assert_eq!(s.seam() != frame::SEAM_180, moved, "{what}");
        frame::SHUT.set(true);
        let mut t = Scene { a: api_rich(), x0: s.x0 };
        assert!(t.a.load(&bytes), "{what}");
        assert_eq!(t.seam() != frame::SEAM_180, moved, "{what}, opened");
        assert_same(&format!("{what}, opened"), &[was], &[t.picture()]);
        assert!(t.a.save() == bytes, "{what}, saved again");
        // one with nothing over 180 stays at 180, and takes nothing over it
        let (near, l) = (quant(-frame::SEAM_180 - 500.0), t.a.new_line_id());
        let r = t.a.set_bus_line(l, &[near, Y0 - 900.0, 1.0, near + 1500.0, Y0 - 900.0, 1.0], 480, 600, 1200, 0, "C".into());
        assert_eq!(r == 0, moved, "{what}, another over 180: {}", t.a.issue_text());
        frame::SHUT.set(false);
    }
}

/// The gap in a network that goes nearly all the way round is clear of a piece over 180 too.
fn the_gap_is_clear() {
    use frame::{home, SEAM_180, WORLD_W};
    let deg = |d: f64| quant(frame::EARTH_R * d.to_radians());
    // from -100 east to 60, then 70 to 175; and 170 over 180 to -164, over a place at -175
    let spans = [[deg(-100.0), deg(60.0)], [deg(-175.0), deg(-175.0)], [deg(-160.0), deg(-105.0)], [deg(65.0), deg(175.0)], [deg(170.0), deg(196.0)]];
    let (at, wide) = Network::widest_gap(&spans).unwrap();
    assert!((at - deg(-102.5)).abs() < 1.0 || (at - deg(62.5)).abs() < 1.0, "cut at {at}");
    assert!((wide - deg(5.0)).abs() < 1.0);
    for b in spans {
        assert!(home(b[0], at) + (b[1] - b[0]) < at + WORLD_W, "{b:?}");
    }
    assert_eq!(Network::widest_gap(&[[SEAM_180, SEAM_180 + WORLD_W]]), None);
}

fn poles_are_refused() {
    let pole = frame::EARTH_R * 85.0f64.to_radians().sin().atanh();
    for y in [pole + 50.0, -pole - 50.0] {
        let mut a = api_rich();
        assert_ne!(a.add_route(&ends(free(0.0, y), free(500.0, y)), &[], 1, false), 0);
        assert!(a.issue_kinds().contains("OutsideWorld"), "{}", a.issue_kinds());
        assert_ne!(a.add_port(0.0, y, 5.0, y, "P".into()), 0);
    }
}
