use crate::track::lv::Lv;
use super::frame::{self, merc_k, FrameKind};
use super::geom::{self, Corner, Pi};
use super::net::Network;
use super::params::*;
use super::tests::{cuts_gone_wrong, quarters};
use super::wasm::test_util::{api_rich, ends, free, node_near, scenes};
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
    fn x(&self, dx: f64) -> f64 {
        self.a.w.net.home(quant(self.x0 + dx))
    }
    fn end(&self, dx: f64, dy: f64) -> [f64; 5] {
        free(self.x(dx), Y0 + dy)
    }
    /// `rows` of `wide` numbers starting with x and y, as an edit takes them.
    fn at(&self, rows: &[f64], wide: usize) -> Vec<f64> {
        rows.chunks(wide).flat_map(|r| [self.x(r[0]), Y0 + r[1]].into_iter().chain(r[2..].iter().copied())).collect()
    }
    fn node(&self, dx: f64, dy: f64) -> u32 {
        node_near(&self.a, self.x(dx), Y0 + dy)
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
            out.push(format!("line {l}: {:?} {:?}", net.line_tph[l as usize], net.trains_of(l as usize)));
            for dir in 0..2 {
                out.push(format!("line {l} way {dir}: {:?}", self.a.stop_times(l, dir, 0)));
            }
            if let Some(s) = svc.lines.get(l as usize) {
                out.push(format!("line {l} round: {:?} {:?} {:?}", s.round_trip, s.trains, s.delay));
            }
        }
        out.push(format!("trips: {:?}", self.a.trips_whole(8.0 * 3600.0)));
        out.push(format!("gaps {:?} untimed {:?} eras {:?}", self.a.w.gap_left, self.a.untimed_lines(), svc.encode_eras(net)));
        out.push(format!("save: {:?}", self.a.save()));
        out
    }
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
        let e = scenes::piece_near(&s.a, x, y);
        s.a.add_station(2, e, x, y, 120, "Mid".into())
    }),
    ("line", |s| {
        let (l, stops) = (s.a.new_line_id(), [s.station("West"), s.station("Mid"), s.station("East")]);
        s.a.set_line_with_trains(l, &stops, 6, 3, 2, 30.0, 180.0, 6, 0xcc0000, "L".into())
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
        let e = scenes::piece_near(&s.a, x, y);
        s.a.add_route(&ends([2.0, e as f64, x, y, 0.0], s.end(-1200.0, -1800.0)), &[], 1, false)
    }),
    ("single track across both", |s| s.a.add_route(&ends(s.end(-2000.0, -900.0), s.end(2500.0, -1100.0)), &[], 1, false)),
    ("undo", |s| s.a.undo()),
    ("redo", |s| s.a.redo()),
    ("a point on it", |s| {
        let (x, y) = (s.x(5.0), Y0 - 1000.0);
        let e = scenes::piece_near(&s.a, x, y);
        s.a.add_point(e, x, y)
    }),
    ("move its end", |s| { let n = s.node(2500.0, -1100.0); let x = s.x(-2400.0); s.a.move_node(n, x, Y0 - 1500.0) }),
    ("undo the move", |s| s.a.undo()),
    ("move built track", |s| { let n = s.node(3000.0, 0.0); let x = s.x(3100.0); s.a.move_node(n, x, Y0 + 60.0) }),
    ("a bus line", |s| {
        let (l, p) = (s.a.new_line_id(), s.at(&[-900.0, 700.0, 1.0, 100.0, 800.0, 0.0, 1300.0, 650.0, 1.0], 3));
        s.a.set_bus_line(l, &p, 480, 600, 1200, 30.0, 120.0, 0, "B".into())
    }),
    ("its stops placed by hand", |s| { let l = s.a.bus_lines()[0]; s.a.set_bus_hand(l) }),
    ("a bus stop by hand", |s| { let l = s.a.bus_lines()[0]; let x = s.x(20.0); s.a.set_bus_stop(l, x, Y0 + 790.0, true) }),
    ("a named bus stop", |s| { let x = s.x(-10.0); s.a.name_keep(u32::MAX, x, Y0 + 800.0, "Corner".into()) }),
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
        s.a.set_ferry_line(l, &ports, &p, 900, 1200, 1800, 60.0, 300.0, 0, "F".into())
    }),
    ("delete the bus line", |s| { let l = s.a.bus_lines()[0]; s.a.remove_line(l) }),
    ("bring it back", |s| s.a.undo()),
    ("delete the ferry line", |s| { let l = s.a.ferry_lines()[0]; s.a.remove_line(l) }),
    ("bring that back", |s| s.a.undo()),
    ("delete it again", |s| s.a.redo()),
    ("and back", |s| s.a.undo()),
    ("construct the rest", |s| s.a.construct_all()),
];

/// The scene round `lon`, laid with the seam at `seams[0]` and before step k moved to `seams[k % len]`: a picture after
/// each step, and one after a save and load.
fn laid_round(lon: f64, seams: &[f64], late: bool) -> Vec<Vec<String>> {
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
    let bytes = s.a.save();
    let mut b = api_rich();
    assert!(b.load(&bytes));
    out.push(Scene { a: b, x0: s.x0 }.picture());
    out
}

fn assert_same(what: &str, was: &[Vec<String>], now: &[Vec<String>]) {
    let steps = STEPS.iter().map(|s| s.0).chain(["saved and loaded"]);
    for ((step, p), q) in steps.zip(was).zip(now) {
        let wrong: Vec<_> = p.iter().zip(q).filter(|(p, q)| p != q).take(3).map(|(p, q)| (&p[..p.len().min(400)], &q[..q.len().min(400)])).collect();
        assert!(wrong.is_empty() && p.len() == q.len(), "{what}, after {step}: {wrong:#?}");
    }
}

#[test]
fn the_same_scene_across_the_meridian_is_the_same_network() {
    let at = |lon: f64| quant(frame::EARTH_R * lon.to_radians());
    let near_180 = 180.0;
    // away from 180: the seam in its place, elsewhere from the start, and moved before every edit
    let still = laid_round(100.0, &[frame::SEAM_180], false);
    assert_same("seam first at 20 east", &still, &laid_round(100.0, &[at(20.0)], false));
    assert_same("seam first at 100.1 east", &still, &laid_round(100.0, &[at(100.1)], false));
    let kept = laid_round(100.0, &[frame::SEAM_180], true);
    assert_same("seam moved each time", &kept, &laid_round(100.0, &[at(20.0), frame::SEAM_180, at(-60.0)], true));
    // over 180
    let over = laid_round(near_180, &[0.0], false);
    assert_same("over 180, seam at 90 west", &over, &laid_round(near_180, &[at(-90.0)], false));
    let kept = laid_round(near_180, &[0.0], true);
    assert_same("over 180, seam moved each time", &kept, &laid_round(near_180, &[at(-90.0), 0.0, at(90.0)], true));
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
    assert_eq!(s.a.set_bus_line(l, &p, 480, 600, 1200, 30.0, 120.0, 0, "B".into()), 0, "{}", s.a.issue_text());
    if !before {
        add_ground(&mut s.a, lon, lat);
    }
    let [up, down] = [0.0, 4000.0].map(|dy| scenes::piece_near(&s.a, s.x(0.0), Y0 + dy));
    let found = [s.a.w.net.edge_water(up).len(), s.a.w.net.edge_roads(down).len()];
    assert!(found[0] == 2 && found[1] > 10, "at {lon} with the seam at {seam}: {found:?}");
    s.picture()
}

#[test]
fn the_ground_is_read_the_same_wherever_the_seam_is() {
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
