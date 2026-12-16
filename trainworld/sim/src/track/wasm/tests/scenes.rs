//! T-5590: ready-made track scenes for tests (docs/test-scenes.md). Each is laid only with the player's tools, at its
//! final track count, and passes the rule checks (`track/invariants.rs`: I0-I4) as it is built; a test takes a scene and
//! its named handles instead of building its own.

use super::{api_rich, at_node, ends, free, node_near};
use crate::track::params::PLATFORM_MIN;
use crate::track::upgrades::TERMINAL;
pub(crate) use crate::track::wasm::stations::{TEMPLATE_ISLAND, TEMPLATE_SIDE, TEMPLATE_SINGLE};
use crate::track::wasm::TrackApi;

/// A scene being laid: the api, with I3 (placed rails never move) and I4 (preview equals edit) noted on every edit.
struct Build {
    a: TrackApi,
    scene: &'static str,
}

impl Build {
    fn new(scene: &'static str) -> Self {
        Self::on(api_rich(), scene)
    }

    fn on(a: TrackApi, scene: &'static str) -> Self {
        Self { a, scene }
    }

    /// An edit the player's tools must take (0); a refusal fails the scene, naming the step.
    fn ok(&self, r: u32, step: &str) {
        assert_eq!(r, 0, "scene {}: {step} refused: {}", self.scene, self.a.issue_text());
    }

    fn route(&mut self, from: [f64; 5], to: [f64; 5], pis: &[f64], tracks: u8) {
        let r = self.a.add_route(&ends(from, to), pis, tracks, false);
        self.ok(r, &format!("{tracks}-track route to ({}, {})", to[2], to[3]));
    }

    fn chain_routes(&mut self, widths: [u8; 4], bypass_y: Option<f64>) -> [u32; 5] {
        let [wx, xm, my, ye] = widths;
        let joint = |a: &TrackApi, x| at_node(a, node_near(a, x, 0.0));
        self.route(free(0.0, 0.0), free(2000.0, 0.0), &[], wx);
        self.route(joint(&self.a, 2000.0), free(4000.0, 0.0), &[], xm);
        // Only new rails can fan onto an existing approach. Drawing the narrow end last picks a subset.
        if my > ye {
            self.route(free(6000.0, 0.0), free(8000.0, 0.0), &[], ye);
            self.route(joint(&self.a, 4000.0), joint(&self.a, 6000.0), &[], my);
        } else {
            self.route(joint(&self.a, 4000.0), free(6000.0, 0.0), &[], my);
            self.route(joint(&self.a, 6000.0), free(8000.0, 0.0), &[], ye);
        }
        let nodes = [0, 1, 2, 3, 4].map(|k| node_near(&self.a, 2000.0 * k as f64, 0.0));
        if let Some(y) = bypass_y {
            self.route(at_node(&self.a, nodes[1]), at_node(&self.a, nodes[3]), &[4000.0, y, 0.0, 0.0], 1);
        }
        nodes
    }

    /// A station placed with the station tool on the piece under (x, y), the pointer at (x, y + py); its node.
    #[allow(clippy::too_many_arguments)]
    fn station(&mut self, name: &str, x: f64, y: f64, platform: u16, template: u8, count: u8, py: f64) -> u32 {
        let e = piece_near(&self.a, x, y);
        let r = self.a.add_station_as(3, e, x, y, platform, name.into(), template, count, x, y + py);
        self.ok(r, &format!("station {name}"));
        station_named(&self.a, name)
    }

    /// A station placed with the station tool on node `n`; `n`.
    fn node_station(&mut self, name: &str, n: u32, platform: u16) -> u32 {
        let (x, y) = (self.a.w.net.node_x[n as usize], self.a.w.net.node_y[n as usize]);
        let r = self.a.add_station(1, n, x, y, platform, name.into());
        self.ok(r, &format!("station {name}"));
        n
    }

    fn line(&mut self, name: &str, stops: &[u32]) -> u32 {
        let l = self.a.new_line_id();
        let r = self.a.set_line_with_trains(l, stops, 4, 2, 1, 30.0, 180.0, 0, 0, name.into());
        self.ok(r, &format!("line {name}"));
        l
    }

    fn construct_all(&mut self) {
        let r = self.a.construct_all();
        self.ok(r, "construct all");
    }

    fn terminals(&mut self, at: &[u32]) {
        let r = self.a.set_station_upgrade(at, TERMINAL, true);
        self.ok(r, "Terminals");
    }

    /// The rule checks on the scene as built: nothing noted while laying it (I0, I3, I4), and each of `lines` running,
    /// checked by I1 and I2 (a broken line is left out of them, so it fails here) and breaking neither.
    fn finish(mut self, lines: &[u32]) -> TrackApi {
        self.a.w.settle_owed();
        for &l in lines {
            assert!(!self.a.line_broken(l) && self.a.w.net.invariant_line(l), "scene {}: line {} does not run", self.scene, self.a.line_name(l));
        }
        let breaks = self.a.check_invariants_lines(&self.a.invariant_lines());
        assert_eq!(breaks, "", "scene {}: rule checks", self.scene);
        self.a
    }
}

/// The live piece nearest (x, y).
pub(crate) fn piece_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap()
}

/// The station node named `name`.
pub(crate) fn station_named(a: &TrackApi, name: &str) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32).find(|&m| n.node_ok(m) && n.is_station(m) && n.station_name(m) == name).unwrap_or_else(|| panic!("no station {name}"))
}

/// Scene 1: double track west to east 0..3000, built. Stations West (300, 120 m) and East (2700, 120 m) with
/// Terminals bought after the line, so their scissors are laid; Mid (1500) at the 60 m minimum. Line L runs West, Mid,
/// East.
pub(crate) struct DoubleLine {
    pub a: TrackApi,
    pub west: u32,
    pub mid: u32,
    pub east: u32,
    pub line: u32,
    /// The piece under Mid (pieces past the Terminals' scissors are split by them).
    pub main: u32,
    /// The track's open ends, at 0 and 3000.
    pub west_end: u32,
    pub east_end: u32,
}

pub(crate) fn double_line() -> DoubleLine {
    let mut b = Build::new("double_line");
    b.route(free(0.0, 0.0), free(3000.0, 0.0), &[], 2);
    let west = b.station("West", 300.0, 0.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let mid = b.station("Mid", 1500.0, 0.0, PLATFORM_MIN, TEMPLATE_SIDE, 2, 0.0);
    let east = b.station("East", 2700.0, 0.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let line = b.line("L", &[west, mid, east]);
    b.construct_all();
    b.terminals(&[west, east]);
    let a = b.finish(&[line]);
    let (main, west_end, east_end) = (piece_near(&a, 1500.0, 0.0), node_near(&a, 0.0, 0.0), node_near(&a, 3000.0, 0.0));
    DoubleLine { a, west, mid, east, line, main, west_end, east_end }
}

/// Scene 2: single track west to east 0..6000, built. West (300) and East (5700) have one 60 m platform south of the
/// track, where trains reverse; Loop (3000) has two 60 m platforms on the passing loop the station tool lays. Line L runs
/// West, Loop, East.
pub(crate) struct SingleLoop {
    pub a: TrackApi,
    pub west: u32,
    pub loop_station: u32,
    pub east: u32,
    pub line: u32,
    /// The loop's double piece under Loop.
    pub loop_piece: u32,
}

pub(crate) fn single_loop() -> SingleLoop {
    let mut b = Build::new("single_loop");
    b.route(free(0.0, 0.0), free(6000.0, 0.0), &[], 1);
    let west = b.station("West", 300.0, 0.0, PLATFORM_MIN, TEMPLATE_SINGLE, 0, -10.0);
    let loop_station = b.station("Loop", 3000.0, 0.0, PLATFORM_MIN, TEMPLATE_SIDE, 2, 0.0);
    let east = b.station("East", 5700.0, 0.0, PLATFORM_MIN, TEMPLATE_SINGLE, 0, -10.0);
    let line = b.line("L", &[west, loop_station, east]);
    b.construct_all();
    let a = b.finish(&[line]);
    let loop_piece = piece_near(&a, 3000.0, 0.0);
    SingleLoop { a, west, loop_station, east, line, loop_piece }
}

/// Scene 3: eased joints, built. A double drawn at 12 m spacing 0..1500 meets one at 4 m 1500..3000 (T-5418's 12 m meets
/// 4 m joint, at `taper`); a single leaves the 4 m double's end at `single_joint` (3000) into a 150 m curve to (3500,
/// 400). Stations Wide (600, 120 m) and Narrow (2400, 120 m); line L runs Wide, Narrow across the taper.
pub(crate) struct EasedJoint {
    pub a: TrackApi,
    pub wide: u32,
    pub narrow: u32,
    pub line: u32,
    pub taper: u32,
    pub single_joint: u32,
    pub wide_piece: u32,
    pub narrow_piece: u32,
    pub single: u32,
}

pub(crate) fn eased_joint() -> EasedJoint {
    eased_joint_with_pick(false)
}

pub(crate) fn eased_joint_with_pick(north: bool) -> EasedJoint {
    let mut b = Build::new("eased_joint");
    b.a.set_track_spacing(12.0);
    b.route(free(0.0, 0.0), free(1500.0, 0.0), &[], 2);
    let taper = node_near(&b.a, 1500.0, 0.0);
    b.a.set_track_spacing(4.0);
    b.route(at_node(&b.a, taper), free(3000.0, 0.0), &[], 2);
    let single_joint = node_near(&b.a, 3000.0, 0.0);
    if north {
        b.a.set_route_join(&[3000.0, 3.0, f64::NAN, f64::NAN]);
    }
    b.route(at_node(&b.a, single_joint), free(3500.0, 400.0), &[3300.0, 0.0, 150.0, 0.0], 1);
    let wide = b.station("Wide", 600.0, 0.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let narrow = b.station("Narrow", 2400.0, 0.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let line = b.line("L", &[wide, narrow]);
    b.construct_all();
    let a = b.finish(&[line]);
    let (wide_piece, narrow_piece, single) = (piece_near(&a, 1000.0, 0.0), piece_near(&a, 2000.0, 0.0), piece_near(&a, 3490.0, 390.0));
    EasedJoint { a, wide, narrow, line, taper, single_joint, wide_piece, narrow_piece, single }
}

/// Scene 4: a double-track Y, built. The trunk runs 0..5000 along y = 0 and a branch leaves it at `junction` (2500) for
/// (4500, 2000). Stations Trunk (600), Main (4400) and Branch (4150, 1650), 120 m each; line M runs Trunk, Main and
/// line B runs Trunk, Branch.
pub(crate) struct YJunction {
    pub a: TrackApi,
    pub trunk: u32,
    pub main: u32,
    pub branch: u32,
    pub main_line: u32,
    pub branch_line: u32,
    pub junction: u32,
    pub trunk_piece: u32,
    pub main_piece: u32,
    pub branch_piece: u32,
}

pub(crate) fn y_junction() -> YJunction {
    let mut b = Build::new("y_junction");
    b.route(free(0.0, 0.0), free(5000.0, 0.0), &[], 2);
    let e = piece_near(&b.a, 2500.0, 0.0);
    b.route([2.0, e as f64, 2500.0, 0.0, 0.0], free(4500.0, 2000.0), &[], 2);
    let junction = node_near(&b.a, 2500.0, 0.0);
    let trunk = b.station("Trunk", 600.0, 0.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let main = b.station("Main", 4400.0, 0.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let branch = b.station("Branch", 4150.0, 1650.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let main_line = b.line("M", &[trunk, main]);
    let branch_line = b.line("B", &[trunk, branch]);
    b.construct_all();
    let a = b.finish(&[main_line, branch_line]);
    let (trunk_piece, main_piece, branch_piece) = (piece_near(&a, 1500.0, 0.0), piece_near(&a, 3500.0, 0.0), piece_near(&a, 3500.0, 1000.0));
    YJunction { a, trunk, main, branch, main_line, branch_line, junction, trunk_piece, main_piece, branch_piece }
}

/// Scene 5: four tracks west to east 0..4000, built, one piece. Stations A (500), B (2000) and C (3500), 120 m, each two
/// island platforms across all four tracks. Line Local runs A, B, C; line Express runs A, C.
pub(crate) struct FourTrack {
    pub a: TrackApi,
    pub st_a: u32,
    pub st_b: u32,
    pub st_c: u32,
    pub local: u32,
    pub express: u32,
    /// The piece under B.
    pub main: u32,
}

pub(crate) fn four_track() -> FourTrack {
    let mut b = Build::new("four_track");
    b.route(free(0.0, 0.0), free(4000.0, 0.0), &[], 4);
    let st_a = b.station("A", 500.0, 0.0, 120, TEMPLATE_ISLAND, 4, 0.0);
    let st_b = b.station("B", 2000.0, 0.0, 120, TEMPLATE_ISLAND, 4, 0.0);
    let st_c = b.station("C", 3500.0, 0.0, 120, TEMPLATE_ISLAND, 4, 0.0);
    let local = b.line("Local", &[st_a, st_b, st_c]);
    let express = b.line("Express", &[st_a, st_c]);
    b.construct_all();
    let a = b.finish(&[local, express]);
    let main = piece_near(&a, 2000.0, 0.0);
    FourTrack { a, st_a, st_b, st_c, local, express, main }
}

/// Scene 6: a single off a double's eased end, built. A double 0..1500 ends at `joint`, where a single leaves it: with
/// `curve`, into a curve of that radius (its corner at (1620, 0), so a 150 m one starts about 30 m from the joint) and
/// on straight to (2180, 1040); without, straight on east to (2800, 0). Stations Double (600, 120 m) on the double; Loop
/// ((1900, 520), straight (2200, 0)), two 60 m platforms on the passing loop the station tool lays; End ((2124, 936),
/// straight (2680, 0)), one 60 m platform, where trains reverse. Line L runs Double, Loop, End.
pub(crate) struct SingleOffDouble {
    pub a: TrackApi,
    pub double: u32,
    pub loop_station: u32,
    pub end: u32,
    pub line: u32,
    pub joint: u32,
    pub double_piece: u32,
    /// The single piece leaving `joint`.
    pub single: u32,
    pub loop_piece: u32,
}

pub(crate) fn single_curve() -> SingleOffDouble {
    single_off_double(Some(150.0))
}

pub(crate) fn single_off_double(curve: Option<f64>) -> SingleOffDouble {
    let mut b = Build::new("single_off_double");
    let (far, pis, loop_at, end_at) = match curve {
        Some(r) => ([2180.0, 1040.0], vec![1620.0, 0.0, r, 0.0], [1900.0, 520.0], [2124.0, 936.0]),
        None => ([2800.0, 0.0], vec![], [2200.0, 0.0], [2680.0, 0.0]),
    };
    // The single first and the double drawn on from its end, so both of the double's tracks meet it (a single drawn
    // off a double's end joins one track, and a line onto it is refused); End before Loop, so the single already runs
    // both ways (a station on it) and the station tool lays Loop's passing loop rather than one platform.
    b.route(free(far[0], far[1]), free(1500.0, 0.0), &pis, 1);
    let joint = node_near(&b.a, 1500.0, 0.0);
    b.route(at_node(&b.a, joint), free(0.0, 0.0), &[], 2);
    let end = b.station("End", end_at[0], end_at[1], PLATFORM_MIN, TEMPLATE_SINGLE, 0, -10.0);
    let loop_station = b.station("Loop", loop_at[0], loop_at[1], PLATFORM_MIN, TEMPLATE_SIDE, 2, 0.0);
    let double = b.station("Double", 600.0, 0.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let line = b.line("L", &[double, loop_station, end]);
    b.construct_all();
    let a = b.finish(&[line]);
    let net = &a.w.net;
    let single = net.node_ports[joint as usize].ends().iter().map(|&c| c >> 1).find(|&e| net.edge_tracks[e as usize] == 1).expect("a single leaves the joint");
    let (double_piece, loop_piece) = (piece_near(&a, 1000.0, 0.0), piece_near(&a, loop_at[0], loop_at[1]));
    SingleOffDouble { a, double, loop_station, end, line, joint, double_piece, single, loop_piece }
}

/// Scene 7: a station on a node, by track. Doubles W (0) - X (2000) - M (4000) - Y (6000) - E (8000) and a single X - Y
/// bowed 400 m north, so X and Y are junctions and X - M - Y is one segment. West, Mid and East placed with the station
/// tool on the nodes W, M and E (200 m); line L runs West, Mid, East; then Add a track on X - M - Y, so Mid stands on
/// three tracks with its platforms on its home piece.
pub(crate) struct NodeStation {
    pub a: TrackApi,
    pub west: u32,
    pub mid: u32,
    pub east: u32,
    pub line: u32,
    pub x: u32,
    pub y: u32,
    /// The three-track pieces X - M and M - Y.
    pub xm: u32,
    pub my: u32,
}

pub(crate) fn node_station() -> NodeStation {
    let mut b = Build::new("node_station");
    let [w, x, m, y, e] = b.chain_routes([2; 4], Some(400.0));
    let [west, mid, east] = [(w, "West"), (m, "Mid"), (e, "East")].map(|(n, name)| b.node_station(name, n, 200));
    let line = b.line("L", &[west, mid, east]);
    b.construct_all();
    let xm = piece_between(&b.a, x, m);
    let r = b.a.add_track(&[xm], 0);
    b.ok(r, "Add a track on X - M - Y");
    b.construct_all();
    let a = b.finish(&[line]);
    let (xm, my) = (piece_between(&a, x, m), piece_between(&a, m, y));
    NodeStation { a, west, mid, east, line, x, y, xm, my }
}

/// The live piece from node `m` to node `n`.
pub(crate) fn piece_between(a: &TrackApi, m: u32, n: u32) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_a[e as usize] == m && net.edge_b[e as usize] == n).unwrap_or_else(|| panic!("no piece {m} - {n}"))
}

/// Scene 8: a teardrop (balloon) with a tail behind its first stop, built. A single tail 0..400 (its bare end at
/// `tail_end`) meets a double at `tail_joint`, drawn on from the single so both tracks meet it; the double runs to
/// `junction` (4000), where two straight double legs leave east, `loop_out` to (5000, 400) and `loop_back` to
/// (5000, -400), joined by a double arc around through K (6000, 0). First (700), Mid (2400) and K, 120 m, no Terminal.
/// No line: the writer cannot store a balloon lap yet, so tests route First, Mid, K, Mid, First themselves.
/// `teardrop` lays it in other shapes (`TeardropShape`).
pub(crate) struct TeardropTail {
    pub a: TrackApi,
    pub first: u32,
    pub mid: u32,
    pub k: u32,
    pub tail_end: u32,
    pub tail_joint: u32,
    pub junction: u32,
    /// The double under Mid.
    pub stem: u32,
    pub loop_out: u32,
    pub loop_back: u32,
}

pub(crate) fn teardrop_tail() -> TeardropTail {
    teardrop(TeardropShape::default())
}

pub(crate) fn teardrop_tail_len(stem_len: f64) -> TeardropTail {
    teardrop(TeardropShape { stem_len, ..TeardropShape::default() })
}

/// How `teardrop` lays scene 8; the default is `teardrop_tail`.
#[derive(Clone, Copy)]
pub(crate) struct TeardropShape {
    /// From `tail_joint` to `junction`.
    pub stem_len: f64,
    /// Tracks on the loop and its legs; on a single loop K has one platform, and its station splits the arc there.
    pub loop_tracks: u8,
    /// The loop's size against the default's (legs, arc and K's place from `junction`).
    pub loop_scale: f64,
}

impl Default for TeardropShape {
    fn default() -> Self {
        Self { stem_len: 3600.0, loop_tracks: 2, loop_scale: 1.0 }
    }
}

pub(crate) fn one_way_legs(a: &mut TrackApi, west: u32, east: u32, x: f64, gap: f64) {
    // A later reversal cannot move a leg to the matching track of either double.
    for (y, way) in [(gap, 1), (-gap, 2)] {
        a.set_route_ways(&[way]);
        assert_eq!(a.add_route(&ends(at_node(a, west), at_node(a, east)), &[x, y, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    }
    a.set_route_ways(&[]);
}

pub(crate) fn teardrop(shape: TeardropShape) -> TeardropTail {
    let TeardropShape { stem_len, loop_tracks, loop_scale: s } = shape;
    let jx = 400.0 + stem_len;
    let mut b = Build::new("teardrop_tail");
    b.route(free(0.0, 0.0), free(400.0, 0.0), &[], 1);
    let tail_joint = node_near(&b.a, 400.0, 0.0);
    b.route(at_node(&b.a, tail_joint), free(jx, 0.0), &[], 2);
    let junction = node_near(&b.a, jx, 0.0);
    // (the legs leave the junction straight, apart, as a branch leaves `y_junction`'s trunk; the arc is tangent to both)
    for (y, way) in [(400.0, 1), (-400.0, 2)] {
        if loop_tracks == 1 {
            b.a.set_route_ways(&[way]);
        }
        b.route(at_node(&b.a, junction), free(jx + 1000.0 * s, y * s), &[], loop_tracks);
    }
    b.a.set_route_ways(&[]);
    let (north, south) = (node_near(&b.a, jx + 1000.0 * s, 400.0 * s), node_near(&b.a, jx + 1000.0 * s, -400.0 * s));
    let (px, py, r) = (jx + 2000.0 * s, 800.0 * s, 400.0 * s);
    b.route(at_node(&b.a, north), at_node(&b.a, south), &[px, py, r, 0.0, px, -py, r, 0.0], loop_tracks);
    let first = b.station("First", 700.0, 0.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let mid = b.station("Mid", 2400.0, 0.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let k = match loop_tracks {
        1 => b.station("K", jx + 2000.0 * s, 0.0, 120, TEMPLATE_SINGLE, 0, 0.0),
        n => b.station("K", jx + 2000.0 * s, 0.0, 120, TEMPLATE_SIDE, n, 0.0),
    };
    b.construct_all();
    let a = b.finish(&[]);
    let (tail_end, stem, loop_out, loop_back) = (node_near(&a, 0.0, 0.0), piece_near(&a, 2400.0, 0.0), piece_near(&a, jx + 700.0 * s, 200.0 * s), piece_near(&a, jx + 700.0 * s, -200.0 * s));
    TeardropTail { a, first, mid, k, tail_end, tail_joint, junction, stem, loop_out, loop_back }
}

/// Scene 9: a straight route of `tracks` west to east 0..`len`, with 120 m stations at the places and names given (side
/// platforms on 1 or 2 tracks, islands across more), not built, no line: a test adds its own lines and crossovers.
pub(crate) struct Straight {
    pub a: TrackApi,
    /// In the order given.
    pub stations: Vec<u32>,
}

pub(crate) fn straight(tracks: u8, len: f64, stations: &[(f64, &str)]) -> Straight {
    straight_on(api_rich(), tracks, len, stations)
}

/// Scene 10: a plain closed double-track oval (four curved pieces meeting tangentially at west, north, east, south),
/// built, with four 120 m stations A, B, C, D placed partway along each piece (as anchors, cutting their pieces into
/// two parts). No line pre-built: tests add open or closed lines as needed.
pub(crate) struct DoubleRing {
    pub a: TrackApi,
    pub st_a: u32,
    pub st_b: u32,
    pub st_c: u32,
    pub st_d: u32,
}

pub(crate) fn double_ring() -> DoubleRing {
    let mut b = Build::new("double_ring");
    b.route(free(-2000.0, 0.0), free(0.0, 1500.0), &[-2000.0, 1500.0, 400.0, 0.0], 2);
    let (west, north) = (node_near(&b.a, -2000.0, 0.0), node_near(&b.a, 0.0, 1500.0));
    b.route(at_node(&b.a, north), free(2000.0, 0.0), &[2000.0, 1500.0, 400.0, 0.0], 2);
    let east = node_near(&b.a, 2000.0, 0.0);
    b.route(at_node(&b.a, east), free(0.0, -1500.0), &[2000.0, -1500.0, 400.0, 0.0], 2);
    let south = node_near(&b.a, 0.0, -1500.0);
    b.route(at_node(&b.a, south), at_node(&b.a, west), &[-2000.0, -1500.0, 400.0, 0.0], 2);
    let st_a = b.station("A", -800.0, 1500.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let st_b = b.station("B", 800.0, 1500.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let st_c = b.station("C", 800.0, -1500.0, 120, TEMPLATE_SIDE, 2, 0.0);
    let st_d = b.station("D", -800.0, -1500.0, 120, TEMPLATE_SIDE, 2, 0.0);
    b.construct_all();
    let a = b.finish(&[]);
    DoubleRing { a, st_a, st_b, st_c, st_d }
}

/// `straight` laid on `a`, for a test that needs the other running side.
pub(crate) fn straight_on(a: TrackApi, tracks: u8, len: f64, stations: &[(f64, &str)]) -> Straight {
    let mut b = Build::on(a, "straight");
    b.route(free(0.0, 0.0), free(len, 0.0), &[], tracks);
    let template = if tracks > 2 { TEMPLATE_ISLAND } else { TEMPLATE_SIDE };
    let stations = stations.iter().map(|&(x, name)| b.station(name, x, 0.0, 120, template, tracks, 0.0)).collect();
    Straight { a: b.finish(&[]), stations }
}

/// Scene 11 keeps the plain joints of W - X - M - Y - E available for track edits before construction.
pub(crate) struct Chain {
    pub a: TrackApi,
    pub nodes: [u32; 5],
    pub xm: u32,
    pub my: u32,
}

pub(crate) fn chain(a: TrackApi, bypass_y: Option<f64>) -> Chain {
    chain_with_tracks(a, [2; 4], bypass_y)
}

pub(crate) fn chain_with_tracks(a: TrackApi, widths: [u8; 4], bypass_y: Option<f64>) -> Chain {
    let mut b = Build::on(a, "chain");
    let nodes = b.chain_routes(widths, bypass_y);
    let [w, x, m, y, e] = nodes;
    for n in [w, e] {
        b.node_station("S", n, 200);
    }
    let a = b.finish(&[]);
    let (xm, my) = (piece_between(&a, x, m), piece_between(&a, m, y));
    Chain { a, nodes, xm, my }
}

/// Each scene builds with the player's tools and passes the rule checks (`Build::finish`); the asserts here pin the
/// handles docs/test-scenes.md promises.
mod scene_tests {
    use super::*;

    fn platform(a: &TrackApi, m: u32) -> u16 {
        a.w.net.station_data(m).unwrap().platform
    }

    /// Whether line `l` stops at `stops`, in order, and runs over `pieces`.
    fn runs(a: &TrackApi, l: u32, stops: &[u32], pieces: &[u32]) -> bool {
        let net = &a.w.net;
        net.line_stops(l) == stops && pieces.iter().all(|&e| net.lines_on_edge(e).contains(&l))
    }

    #[test]
    fn scene_double_line() {
        let s = double_line();
        let net = &s.a.w.net;
        assert_eq!(platform(&s.a, s.mid), PLATFORM_MIN);
        assert!([s.west, s.east].iter().all(|&m| net.station_data(m).unwrap().upgrades & TERMINAL != 0));
        assert_eq!(net.edge_tracks[s.main as usize], 2);
        assert!(runs(&s.a, s.line, &[s.west, s.mid, s.east], &[s.main]));
        assert!([s.west_end, s.east_end].iter().all(|&n| net.node_ports[n as usize].n == 1), "open ends");
    }

    #[test]
    fn scene_single_loop() {
        let s = single_loop();
        let net = &s.a.w.net;
        assert_eq!(net.edge_tracks[s.loop_piece as usize], 2, "the loop");
        assert_eq!(net.edge_tracks[piece_near(&s.a, 1500.0, 0.0) as usize], 1);
        assert!([s.west, s.loop_station, s.east].iter().all(|&m| platform(&s.a, m) == PLATFORM_MIN));
        assert!(runs(&s.a, s.line, &[s.west, s.loop_station, s.east], &[s.loop_piece]));
    }

    #[test]
    fn scene_eased_joint() {
        let s = eased_joint();
        let net = &s.a.w.net;
        assert_eq!([s.wide_piece, s.narrow_piece, s.single].map(|e| net.edge_tracks[e as usize]), [2, 2, 1]);
        assert!([s.taper, s.single_joint].iter().all(|&n| net.node_ports[n as usize].n == 2), "inline joints");
        let spacing = |e: u32| {
            let offs: Vec<f64> = net.piece_tracks(e).map(|t| net.track(t).off as f64).collect();
            offs.iter().fold(f64::MIN, |m, &o| m.max(o)) - offs.iter().fold(f64::MAX, |m, &o| m.min(o))
        };
        assert!((spacing(s.wide_piece) - 12.0).abs() < 0.05 && (spacing(s.narrow_piece) - 4.0).abs() < 0.05, "12 m meets 4 m");
        assert!(runs(&s.a, s.line, &[s.wide, s.narrow], &[s.wide_piece, s.narrow_piece]));
    }

    #[test]
    fn scene_y_junction() {
        let s = y_junction();
        let net = &s.a.w.net;
        assert_eq!(net.node_ports[s.junction as usize].n, 3, "a junction");
        assert!(runs(&s.a, s.main_line, &[s.trunk, s.main], &[s.trunk_piece, s.main_piece]));
        assert!(runs(&s.a, s.branch_line, &[s.trunk, s.branch], &[s.trunk_piece, s.branch_piece]));
        assert!(!net.lines_on_edge(s.branch_piece).contains(&s.main_line));
    }

    #[test]
    fn scene_four_track() {
        let s = four_track();
        assert_eq!(s.a.w.net.edge_tracks[s.main as usize], 4);
        assert!(runs(&s.a, s.local, &[s.st_a, s.st_b, s.st_c], &[s.main]));
        assert!(runs(&s.a, s.express, &[s.st_a, s.st_c], &[s.main]));
    }

    #[test]
    fn scene_single_curve() {
        let s = single_curve();
        let net = &s.a.w.net;
        assert_eq!([s.double_piece, s.single, s.loop_piece].map(|e| net.edge_tracks[e as usize]), [2, 1, 2]);
        assert_eq!(net.node_ports[s.joint as usize].n, 2, "an inline joint");
        assert!(net.edge_pieces(s.single).iter().any(|p| p.k != 0.0 && (1.0 / p.k.abs() - 150.0).abs() < 2.0), "a 150 m curve");
        assert!([s.loop_station, s.end].iter().all(|&m| platform(&s.a, m) == PLATFORM_MIN));
        assert!(runs(&s.a, s.line, &[s.double, s.loop_station, s.end], &[s.double_piece, s.single, s.loop_piece]));
    }

    #[test]
    fn scene_single_straight() {
        let s = single_off_double(None);
        let net = &s.a.w.net;
        assert_eq!([s.double_piece, s.single, s.loop_piece].map(|e| net.edge_tracks[e as usize]), [2, 1, 2]);
        assert_eq!(net.node_ports[s.joint as usize].n, 2, "an inline joint");
        assert!(net.edge_pieces(s.single).iter().all(|p| p.k == 0.0), "straight");
        assert!([s.loop_station, s.end].iter().all(|&m| platform(&s.a, m) == PLATFORM_MIN));
        assert!(runs(&s.a, s.line, &[s.double, s.loop_station, s.end], &[s.double_piece, s.single, s.loop_piece]));
    }

    #[test]
    fn scene_straight() {
        let s = straight(4, 3600.0, &[(600.0, "A"), (3000.0, "B")]);
        let net = &s.a.w.net;
        let e = piece_near(&s.a, 1800.0, 0.0);
        assert_eq!(net.edge_tracks[e as usize], 4);
        assert!(!net.edge_built[e as usize] && net.lines_on_edge(e).is_empty(), "a blueprint with no line");
        assert_eq!(s.stations, [station_named(&s.a, "A"), station_named(&s.a, "B")]);
    }

    #[test]
    fn scene_chain() {
        for bow in [None, Some(400.0), Some(-400.0)] {
            let Chain { a, nodes: [w, x, m, y, e], xm, my } = chain(api_rich(), bow);
            let net = &a.w.net;
            assert_eq!([w, e].map(|n| platform(&a, n)), [200; 2]);
            assert_eq!([xm, my], [piece_between(&a, x, m), piece_between(&a, m, y)]);
            assert_eq!([xm, my].map(|p| net.edge_tracks[p as usize]), [2; 2]);
            assert_eq!(net.node_ports[m as usize].n, 2);
            assert_eq!([x, y].map(|n| net.node_ports[n as usize].n), [if bow.is_some() { 3 } else { 2 }; 2]);
            if let Some(offset) = bow {
                let p = piece_between(&a, x, y);
                assert_eq!(net.edge_tracks[p as usize], 1);
                assert_eq!(piece_near(&a, 4000.0, offset), p);
            }
        }
    }

    #[test]
    fn scene_node_station() {
        let s = node_station();
        let net = &s.a.w.net;
        assert!([s.x, s.y].iter().all(|&n| net.node_ports[n as usize].n == 3), "junctions");
        assert_eq!([s.xm, s.my].map(|e| net.edge_tracks[e as usize]), [3, 3]);
        assert!(net.is_station(s.mid) && net.node_ports[s.mid as usize].n == 2 && net.by_track(s.mid), "Mid on a node, by track");
        assert!(net.node_heading[s.mid as usize].cos() > 0.0, "Mid points east");
        assert!(net.home_end(s.mid).is_some(), "on its home piece");
        let mut slots: Vec<u8> = net.node_platforms(s.mid).filter_map(|p| p.1.at()).filter_map(|at| net.slot_on(s.mid, s.xm, at)).collect();
        slots.sort();
        assert_eq!(slots, [1, 2], "platforms on one side of the three tracks");
        assert!(net.line_back[s.line as usize].is_some(), "L keeps its return");
        assert!(runs(&s.a, s.line, &[s.west, s.mid, s.east], &[s.xm, s.my]));
    }

    #[test]
    fn scene_teardrop_tail() {
        let s = teardrop_tail();
        let net = &s.a.w.net;
        assert_eq!([s.stem, s.loop_out, s.loop_back].map(|e| net.edge_tracks[e as usize]), [2, 2, 2]);
        assert_eq!(net.edge_tracks[piece_near(&s.a, 200.0, 0.0) as usize], 1, "the tail");
        assert_eq!(net.node_ports[s.tail_end as usize].n, 1, "the tail's bare end");
        assert_eq!(net.node_ports[s.junction as usize].n, 3, "the loop's junction");
        assert!([s.first, s.mid, s.k].iter().all(|&m| platform(&s.a, m) == 120));
    }

    #[test]
    fn scene_teardrop_single_small_loop() {
        let s = teardrop(TeardropShape { stem_len: 2500.0, loop_tracks: 1, loop_scale: 0.5 });
        let net = &s.a.w.net;
        assert_eq!([s.stem, s.loop_out, s.loop_back].map(|e| net.edge_tracks[e as usize]), [2, 1, 1]);
        assert_eq!(net.node_ports[s.junction as usize].n, 3, "the loop's junction");
        assert!((net.node_x[s.junction as usize] - 2900.0).abs() < 1.0 && (net.node_x[s.k as usize] - 3900.0).abs() < 5.0, "the stem's and the loop's sizes");
        assert_eq!(platform(&s.a, s.k), 120);
    }

    #[test]
    fn scene_double_ring() {
        let s = double_ring();
        let net = &s.a.w.net;
        for st in [s.st_a, s.st_b, s.st_c, s.st_d] {
            assert_eq!(platform(&s.a, st), 120);
            let (e, _) = net.anchor_of(st).expect("station sits partway along a piece");
            assert_eq!(net.edge_tracks[e as usize], 2);
        }
    }
}
