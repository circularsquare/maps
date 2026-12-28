//! R6 (notes/T-7617.md): a drawn stroke is the curve the same clicks give between two loose single tracks standing at the
//! rails it takes. There a node is the rail, so the reference holds nothing of how a stroke is stored.

use super::test_util::{at_node, draw_xo, ends, free, lay_piece, live, node_near, scenes};
use super::*;
use crate::track::lateral::{ease_sum, LineOff};
use crate::track::net::{EndShift, Network};
use crate::track::params::HEADING_TOL;
use crate::track::world::TrackWorld;
use std::f64::consts::PI;

/// A point and heading on the map.
type Pose = (f64, f64, f64);

/// An empty map, places on it given in ground metres east and north of its middle.
struct Map {
    a: TrackApi,
    x: f64,
    y: f64,
    k: f64,
}

/// The tests' flat map, and a real one at 60 degrees north.
fn map(north: bool) -> Map {
    if !north {
        let a = super::test_util::api_no_auto();
        let k = a.w.net.k_at(0.0);
        return Map { a, x: 0.0, y: 0.0, k };
    }
    let mut a = TrackApi::new(24.75, 60.0, true);
    a.w = TrackWorld::new(Network::new(24.75, 60.0, true));
    super::test_util::auto_off(&mut a);
    a.set_cash(1e9);
    let p = a.from_lonlat(24.75, 60.0);
    let k = a.w.net.k_at(p[1]);
    Map { a, x: p[0], y: p[1], k }
}

impl Map {
    fn at(&self, east: f64, north: f64) -> (f64, f64) {
        (self.x + east * self.k, self.y + north * self.k)
    }
    /// Straight track along `north` from `east[0]` to `east[1]`; its piece.
    #[track_caller]
    fn lay(&mut self, east: [f64; 2], north: f64, tracks: u8) -> u32 {
        let [p, q] = east.map(|x| self.at(x, north));
        assert_eq!(self.a.add_route(&ends(free(p.0, p.1), free(q.0, q.1)), &[], tracks, false), 0, "{}", self.a.issues());
        self.a.route_pieces[0]
    }
    fn rail(&self, e: u32, slot: usize, end: usize) -> Pose {
        let net = &self.a.w.net;
        net.track_pos_at(e, net.edge_recs[e as usize].recs()[slot].key, net.edge_len[e as usize] * end as f64)
    }
    /// The middle of `k` rails from `slot` at an end of piece `e`.
    fn middle(&self, e: u32, slot: usize, k: usize, end: usize) -> Pose {
        let (p, q) = (self.rail(e, slot, end), self.rail(e, slot + k - 1, end));
        ((p.0 + q.0) / 2.0, (p.1 + q.1) / 2.0, p.2)
    }
    fn node(&self, e: u32, end: usize) -> [f64; 5] {
        at_node(&self.a, self.a.w.net.end_node(e, end as u32))
    }
}

/// A stroke as laid: its middle every metre, its curves' speed labels, or why it was refused.
struct Laid {
    pieces: Vec<u32>,
    mid: Vec<Pose>,
    labels: Vec<f64>,
    refused: String,
}

/// Draw from `a` to `b`, taking the rails around the points of `on` (NaN: open ground).
fn stroke(m: &mut Map, a: [f64; 5], b: [f64; 5], on: [Pose; 2], clicks: &[f64], tracks: u8) -> Laid {
    let join = [on[0].0, on[0].1, on[1].0, on[1].1];
    let api = &mut m.a;
    api.set_route_join(&join);
    let pv = api.preview_route(&ends(a, b), clicks, tracks, false);
    let labels = pv[5..].chunks_exact(4).take(pv[3] as usize).filter(|r| r[2] > 0.0).map(|r| r[3]).collect();
    api.set_route_join(&join);
    let refused = if api.add_route(&ends(a, b), clicks, tracks, false) == 0 { String::new() } else { api.issue_kinds() };
    api.set_route_join(&[]);
    let pieces = if refused.is_empty() { api.route_pieces.clone() } else { vec![] };
    let net = &api.w.net;
    let mut mid = vec![];
    for &e in &pieces {
        let (len, key) = (net.edge_len[e as usize], net.edge_recs[e as usize].recs()[0].key);
        for i in 0..=len.ceil() as usize {
            let s = (i as f64).min(len);
            // (one track is measured on its rail, more on their line)
            mid.push(if tracks == 1 { net.track_pos_at(e, key, s) } else { geom::pos_at(net.edge_pieces(e), s) });
        }
    }
    Laid { pieces, mid, labels, refused }
}

/// The same clicks between two loose singles on an empty map. A `to` with no heading is open ground.
fn reference(north: bool, from: Pose, to: Pose, clicks: &[f64], reversed: bool) -> Laid {
    let mut m = map(north);
    let mut end = |p: Pose, way: f64| -> [f64; 5] {
        if p.2.is_nan() {
            return free(p.0, p.1);
        }
        let back = free(p.0 + way * 1500.0 * m.k * p.2.cos(), p.1 + way * 1500.0 * m.k * p.2.sin());
        assert_eq!(m.a.add_route(&ends(back, free(p.0, p.1)), &[], 1, false), 0, "{}", m.a.issues());
        at_node(&m.a, node_near(&m.a, p.0, p.1))
    };
    let (a, b) = (end(from, -1.0), end(to, 1.0));
    let none = (f64::NAN, f64::NAN, 0.0);
    if reversed { stroke(&mut m, b, a, [none; 2], clicks, 1) } else { stroke(&mut m, a, b, [none; 2], clicks, 1) }
}

/// The tightest bend over any 5 m, as a radius.
fn tightest(mid: &[Pose], k: f64) -> f64 {
    mid.windows(6)
        .map(|w| {
            let run: f64 = w.windows(2).map(|p| (p[1].0 - p[0].0).hypot(p[1].1 - p[0].1) / k).sum();
            run / geom::wrap(w[5].2 - w[0].2).abs().max(1e-9)
        })
        .fold(f64::INFINITY, f64::min)
}

fn off_path(p: &Pose, path: &[Pose]) -> f64 {
    path.windows(2)
        .map(|w| {
            let (ux, uy) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            let t = (((p.0 - w[0].0) * ux + (p.1 - w[0].1) * uy) / (ux * ux + uy * uy).max(1e-12)).clamp(0.0, 1.0);
            (p.0 - w[0].0 - t * ux).hypot(p.1 - w[0].1 - t * uy)
        })
        .fold(f64::INFINITY, f64::min)
}

/// `got` is `want`'s curve: within 5 cm all along, no tighter, the same labels and the same answer to "too tight".
fn direct_faults(k: f64, got: &Laid, want: &Laid) -> Vec<String> {
    if got.refused != want.refused {
        return vec![format!("answers {:?}, the reference {:?}", got.refused, want.refused)];
    }
    if !want.refused.is_empty() {
        return vec![];
    }
    let mut out = vec![];
    for (one, other, who) in [(&got.mid, &want.mid, "stroke"), (&want.mid, &got.mid, "reference")] {
        let far = one.iter().map(|p| off_path(p, other) / k).fold(0.0, f64::max);
        if far >= 0.05 {
            out.push(format!("the {who} strays {far:.3} m"));
        }
    }
    let (r, r0) = (tightest(&got.mid, k), tightest(&want.mid, k));
    if r <= r0 * 0.98 && r <= 20_000.0 {
        out.push(format!("{r:.0} m radius, the reference {r0:.0} m"));
    }
    if got.labels.len() != want.labels.len() || got.labels.iter().zip(&want.labels).any(|(v, v0)| (v - v0).abs() >= 0.5) {
        out.push(format!("labels {:?} and {:?}", got.labels, want.labels));
    }
    out
}

/// Each end of the stroke lies on the middle of its rails, on their heading.
fn end_faults(k: f64, got: &Laid, on: [Pose; 2]) -> Vec<String> {
    let mut out = vec![];
    for (p, q) in [(got.mid[0], on[0]), (got.mid[got.mid.len() - 1], on[1])] {
        let off = (p.0 - q.0).hypot(p.1 - q.1) / k;
        if off >= 1e-3 {
            out.push(format!("an end {off:.4} m off its rails"));
        }
        let turn = geom::wrap(p.2 - q.2).abs();
        if !q.2.is_nan() && turn >= HEADING_TOL && PI - turn >= HEADING_TOL {
            out.push(format!("an end {turn:.4} rad off its rails"));
        }
    }
    out
}

/// A bundle of `n` tracks ending at 0 east, plain or held open to its end by a station.
fn bundle(m: &mut Map, n: u8, template: Option<u8>) -> u32 {
    let e = m.lay([-2000.0, 0.0], 0.0, n);
    if let Some(t) = template {
        let (x, y) = m.at(-135.0, 0.0);
        assert_eq!(m.a.add_station_as(3, e, x, y, 200, "S".into(), t, n, x, y), 0, "{n} tracks: {}", m.a.issues());
    }
    e
}

/// Stroke `case` drawn to a loose end, a slot of another bundle or open ground, against its reference.
fn check_direct(tag: &str, m: &mut Map, north: bool, e: u32, slot: usize, tracks: u8, dist: f64, aside: f64, i: usize) -> Vec<String> {
    let (target, clicked, reversed) = (i % 3, i / 3 % 2 == 1, i / 6 % 2 == 1);
    let case = format!("{tag} slot {slot}, {tracks} tracks, {dist} m on and {aside} m aside, target {target}, clicked {clicked}, reversed {reversed}, north {north}");
    let from = m.middle(e, slot, tracks as usize, 1);
    let left = (from.1 - m.y) / m.k + aside;
    let (b, to) = match target {
        0 => {
            let t = m.lay([dist, dist + 1500.0], left, tracks);
            (m.node(t, 0), m.middle(t, 0, tracks as usize, 0))
        }
        1 => {
            // slots 1 on of a bundle two tracks wider
            let t = m.lay([dist, dist + 1500.0], left, tracks + 2);
            (m.node(t, 0), m.middle(t, 1, tracks as usize, 0))
        }
        _ => {
            let p = m.at(dist, left);
            (free(p.0, p.1), (p.0, p.1, f64::NAN))
        }
    };
    let clicks = if clicked {
        let p = m.at(dist / 2.0, left - aside / 2.0 + dist / 40.0);
        vec![p.0, p.1, 0.0, 0.0]
    } else {
        vec![]
    };
    let (a, open) = (m.node(e, 1), (f64::NAN, f64::NAN, 0.0));
    let rails = if target == 2 { open } else { to };
    let (got, on) = if reversed {
        (stroke(m, b, a, [rails, from], &clicks, tracks), [to, from])
    } else {
        (stroke(m, a, b, [from, rails], &clicks, tracks), [from, to])
    };
    let want = reference(north, from, to, &clicks, reversed);
    let mut faults = direct_faults(m.k, &got, &want);
    if got.refused.is_empty() {
        faults.extend(end_faults(m.k, &got, on));
        // worked out by hand: the S between two parallel tracks
        if clicks.is_empty() && target < 2 && aside != 0.0 {
            let s = (dist * dist + aside * aside) / (4.0 * aside.abs());
            let r = tightest(&got.mid, m.k);
            // (`lead_in_capped` gives 0.76 of the speed setting's widest curve where a wider S would fit)
            let cap = m.a.route_cap;
            let least = if s < cap { 0.8 * s } else { 0.75 * cap };
            if r <= least {
                faults.push(format!("{r:.0} m radius where {s:.0} m fits, {cap:.0} m the widest allowed"));
            }
        }
    }
    let edits = 1 + usize::from(target < 2);
    for _ in 0..edits - usize::from(!got.refused.is_empty()) {
        assert_eq!(m.a.undo(), 0, "{case}");
    }
    faults.into_iter().map(|f| format!("{case}: {f}")).collect()
}

#[test]
fn t7617_strokes_are_the_direct_curve() {
    let (mut i, mut faults) = (0, vec![]);
    for north in [false, true] {
        for n in [2u8, 4, 7] {
            for (name, template) in [("plain", None), ("island", Some(scenes::TEMPLATE_ISLAND)), ("side", Some(scenes::TEMPLATE_SIDE))] {
                let mut m = map(north);
                let e = bundle(&mut m, n, template);
                let tag = format!("{n} {name}");
                for tracks in [1u8, 2, 4] {
                    // (rails a platform parts have no one middle spacing; `t7617_tracks_never_all_slide_one_way` has those)
                    if tracks > n || tracks > 1 && template.is_some() {
                        continue;
                    }
                    for slot in 0..=(n - tracks) as usize {
                        for dist in [66.0, 150.0, 600.0] {
                            for aside in [0.0, 3.0, -16.0] {
                                faults.extend(check_direct(&tag, &mut m, north, e, slot, tracks, dist, aside, i));
                                i += 1;
                            }
                        }
                        // (9 cases a slot: moves which target, click and direction each distance gets)
                        i += 1;
                    }
                }
            }
        }
    }
    assert!(faults.is_empty(), "{} faults\n{}", faults.len(), faults.join("\n"));
}

/// Between two curves of different size, off one rail of a bundle: the direct stroke, and trains are held to its labels.
#[test]
fn t7617_strokes_at_an_angle_hold_trains_to_their_labels() {
    // Each target's end, metres east and north of the rail the stroke starts on, its heading and length: places from
    // Anita's Helsinki game.
    for (to, len, radii, labels) in [
        ((66.0076, 2.8008, -0.018072), 123.0, [319.0f64, 288.0], [67.0f64, 64.0]),
        ((65.4733, 16.1724, 0.047726), 59.0, [72.0, 82.0], [32.0, 34.0]),
    ] {
        let mut m = map(true);
        m.a.set_route_hsr(true);
        m.a.set_design_speed(320.0);
        let lay = |m: &mut Map, from: Pose, len: f64, tracks: u8| {
            let far = free(from.0 + len * m.k * from.2.cos(), from.1 + len * m.k * from.2.sin());
            assert_eq!(m.a.add_route(&ends(free(from.0, from.1), far), &[], tracks, false), 0, "{}", m.a.issues());
            m.a.route_pieces[0]
        };
        let at = (m.x, m.y, -0.006895);
        let e = lay(&mut m, at, 383.0, 7);
        let from = m.rail(e, 5, 1);
        let at = (from.0 + to.0 * m.k, from.1 + to.1 * m.k, to.2);
        let t = lay(&mut m, at, len, 1);
        let (a, b) = (m.node(e, 1), m.node(t, 0));
        let got = stroke(&mut m, a, b, [from, (b[2], b[3], 0.0)], &[], 1);
        assert_eq!(got.refused, "", "to {to:?}: {}", m.a.issues());
        assert!(got.labels.len() == 2 && got.labels.iter().zip(labels).all(|(v, w)| (v - w).abs() < 1.0), "to {to:?}: labels {:?}, not {labels:?}", got.labels);
        let r = tightest(&got.mid, m.k);
        let want = radii[0].min(radii[1]);
        assert!((r - want).abs() < 0.03 * want, "to {to:?}: {r:.0} m radius, not {want}");
        assert!((got.mid[0].0 - from.0).hypot(got.mid[0].1 - from.1) / m.k < 1e-3, "to {to:?}: starts on the clicked rail");
        // what trains are held to is what the labels say
        let net = &m.a.w.net;
        let slowest = got.pieces.iter().flat_map(|&e| net.edge_limits(e, net.v_cap(e))).map(|l| l.v * 3.6).fold(f64::INFINITY, f64::min);
        assert!((slowest - labels[0].min(labels[1])).abs() < 1.5, "to {to:?}: trains are held to {slowest:.0} km/h");
    }
}

/// New track moves off its line only to change its spacing, so at no end do all its tracks lie to one side of where their
/// spacing puts them.
#[test]
fn t7617_tracks_never_all_slide_one_way() {
    for template in [scenes::TEMPLATE_ISLAND, scenes::TEMPLATE_SIDE] {
        for tracks in [1u8, 2, 4] {
            let mut m = map(false);
            let e = bundle(&mut m, 7, Some(template));
            let t = m.lay([600.0, 2000.0], 5.0, tracks);
            for slot in 0..=7 - tracks as usize {
                let case = format!("template {template}, {tracks} tracks from slot {slot}");
                let on = [m.middle(e, slot, tracks as usize, 1), m.middle(t, 0, tracks as usize, 0)];
                let (a, b) = (m.node(e, 1), m.node(t, 0));
                let got = stroke(&mut m, a, b, on, &[], tracks);
                assert_eq!(got.refused, "", "{case}: {}", m.a.issues());
                let net = &m.a.w.net;
                for &p in &got.pieces {
                    let recs = &net.edge_recs[p as usize];
                    assert!(recs.recs().iter().all(|r| r.off.is_none()), "{case}: a base offset {recs:?}");
                    for s in [0.0, net.edge_len[p as usize]] {
                        let by: Vec<f64> = recs.recs().iter().map(|r| ease_sum(recs.eases(), r.key, s).own_line_m()).collect();
                        assert!(by.iter().any(|&v| v < 1e-3) && by.iter().any(|&v| v > -1e-3), "{case}: all slide {by:?}");
                    }
                }
                assert_eq!(m.a.undo(), 0, "{case}");
            }
        }
    }
}

#[test]
fn t7617_crossovers_and_tail_merges_are_one_curve() {
    // One S along east, its ends on the rails `y` m to either side: always moving across, bending one way and then the
    // other. A smooth ramp's tightest bend is 0.69 of the S of two arcs.
    let one_s = |case: &str, a: &TrackApi, pieces: &[u32], y: f64| {
        let net = &a.w.net;
        let mut at: Vec<(f64, f64)> = vec![];
        for &e in pieces {
            let (len, key) = (net.edge_len[e as usize], net.edge_recs[e as usize].recs()[0].key);
            at.extend((0..=len.ceil() as usize).map(|i| net.track_pos_at(e, key, (i as f64).min(len))).map(|p| (p.0, p.1)));
        }
        at.sort_by(|p, q| p.0.total_cmp(&q.0));
        at.dedup_by(|p, q| (p.0 - q.0).abs() < 0.5);
        let (p, q) = (at[0], at[at.len() - 1]);
        assert!((p.1 - y).abs() < 1e-3 && (q.1 + y).abs() < 1e-3, "{case}: from {p:?} to {q:?}");
        let across: Vec<f64> = at.windows(2).map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0) * -y.signum()).collect();
        assert!(across.iter().all(|&v| v > -1e-4), "{case}: turns back");
        let bends: Vec<f64> = across.windows(6).map(|w| w[5].atan() - w[0].atan()).collect();
        let turned = bends.iter().rposition(|&b| b > 1e-4).unwrap();
        assert!(bends[..turned].iter().all(|&b| b > -1e-4), "{case}: bends more than twice");
        let (r, d) = (5.0 / bends.iter().fold(0.0, |m, b| b.abs().max(m)), 2.0 * y.abs());
        let s = ((q.0 - p.0).powi(2) + d * d) / (4.0 * d);
        assert!(r > 0.65 * s, "{case}: {r:.0} m radius where {s:.0} m fits");
    };
    for (x, y) in [(120.0, 2.0), (200.0, -2.0)] {
        let mut m = map(false);
        m.lay([0.0, 3000.0], 0.0, 2);
        let xo = draw_xo(&mut m.a, 1000.0, y, 1000.0 + x, -y);
        one_s("crossover", &m.a, &[xo], y);
    }
    for (slot, back) in [(0usize, false), (0, true), (1, false), (1, true)] {
        let mut m = map(false);
        let e = m.lay([0.0, 1000.0], 0.0, 2);
        let j = m.node(e, 1);
        // the tail carries on from the other track
        let on = m.rail(e, 1 - slot, 1);
        m.a.set_route_join(&[on.0, on.1, f64::NAN, f64::NAN]);
        assert_eq!(m.a.add_route(&ends(j, free(3000.0, on.1)), &[], 1, false), 0, "{}", m.a.issues());
        m.a.set_route_join(&[]);
        let tail = m.a.route_pieces[0];
        let from = m.rail(e, slot, 1);
        let to = (1200.0, on.1, 0.0);
        let onto = [2.0, tail as f64, to.0, to.1, 0.0];
        let got = if back { stroke(&mut m, onto, j, [to, from], &[], 1) } else { stroke(&mut m, j, onto, [from, to], &[], 1) };
        assert_eq!(got.refused, "", "back {back}: {}", m.a.issues());
        one_s("tail merge", &m.a, &got.pieces, from.1);
    }
}

/// Where every rail lies, each piece's tracks every metre.
fn rails(a: &TrackApi) -> Vec<Vec<Pose>> {
    let net = &a.w.net;
    let keys = |e: u32| net.edge_recs[e as usize].recs().iter().map(move |r| (e, r.key));
    live(a).into_iter().flat_map(keys).map(|(e, key)| {
        let len = net.edge_len[e as usize];
        (0..=len.ceil() as usize).map(|i| net.track_pos_at(e, key, (i as f64).min(len))).collect()
    }).collect()
}

/// Two pieces whose rails run on across a node their lines pass on either side of work as any track does: a crossover goes
/// over the joint, new track runs beside both, and they can join into one.
#[test]
fn t7617_joints_whose_lines_do_not_meet() {
    // (an island alone parts its tracks evenly about the line, so its lines meet)
    for (island, back) in [(false, false), (false, true), (true, false), (true, true)] {
        let tag = format!("island {island}, drawn back to it {back}");
        let mut m = map(false);
        let old = m.lay([-2000.0, 0.0], 0.0, if island { 5 } else { 3 });
        assert_eq!(m.a.delete_tracks(&[old], &[0]), 0, "{tag}: {}", m.a.issues());
        if island {
            let (x, y) = m.at(-135.0, -2.0);
            assert_eq!(m.a.add_station_as(3, old, x, y, 200, "S".into(), scenes::TEMPLATE_ISLAND, 2, x, y), 0, "{tag}: {}", m.a.issues());
        }
        let k = m.a.w.net.edge_tracks[old as usize];
        let (j, on) = (m.node(old, 1), m.middle(old, 0, k as usize, 1));
        let far = free(1500.0, on.1);
        let none = (f64::NAN, f64::NAN, 0.0);
        let got = if back { stroke(&mut m, far, j, [none, on], &[], k) } else { stroke(&mut m, j, far, [on, none], &[], k) };
        assert_eq!(got.refused, "", "{tag}: {}", m.a.issues());
        let new = got.pieces[0];
        let step = m.a.w.net.line_step(m.a.w.net.end_node(old, 1), old << 1 | 1, new << 1 | u32::from(back));
        assert!(step.abs() > 0.5, "{tag}: the lines meet");

        // a crossover over the joint, between the outer tracks (seen from the new piece where it runs back)
        let slot = |e: u32, s: usize| if e == new && back { k as usize - 1 - s } else { s };
        let place = |m: &Map, e: u32, x: f64, s: usize| {
            let net = &m.a.w.net;
            net.track_pos_at(e, net.edge_recs[e as usize].recs()[slot(e, s)].key, net.project(e, x, 0.0).0)
        };
        let before = rails(&m.a);
        for (from, to) in [(0, k as usize - 1), (k as usize - 1, 0)] {
            let (p, q) = (place(&m, old, -25.0, from), place(&m, new, 200.0, to));
            let on = |e: u32, p: Pose| [2.0, e as f64, p.0, p.1, 0.0];
            let got = stroke(&mut m, on(old, p), on(new, q), [p, q], &[], 1);
            assert_eq!(got.refused, "", "{tag}: {}", m.a.issues());
            let xo = got.pieces[0];
            let net = &m.a.w.net;
            let run = net.crossover(xo).unwrap_or_else(|| panic!("{tag}: no track found beside the crossover"));
            assert!(run.chain.len() >= 2 && run.chain.iter().any(|h| h.aside.abs() > 0.5), "{tag}: {:?}", run.chain);
            let at = |s: f64| net.track_pos_at(xo, net.edge_recs[xo as usize].recs()[0].key, s);
            let len = net.edge_len[xo as usize];
            for (s, want) in [(0.0, p), (len, q)] {
                assert!((at(s).0 - want.0).abs() < 1.0 && (at(s).1 - want.1).abs() < 0.02, "{tag}: the crossover ends at {:?}, not {want:?}", at(s));
            }
            let across: Vec<f64> = (0..=len as usize).map(|i| at(i as f64).1).collect();
            let way = (q.1 - p.1).signum();
            assert!(island || across.windows(2).all(|w| (w[1] - w[0]) * way > -1e-4), "{tag}: the crossover turns back");
            assert_eq!(m.a.undo(), 0, "{tag}");
        }

        // track drawn beside, from the old piece to the new one and the other way
        // (not past an island, whose parted tracks reach out to where that track would lie)
        for (x0, x1, a, b) in [(-600.0, 900.0, old, new), (900.0, -600.0, new, old)].into_iter().filter(|_| !island) {
            for side in [1.0, -1.0] {
                let near = |m: &Map, x: f64, e: u32| (0..k as usize).map(|s| place(m, e, x, s).1 * side).fold(f64::NEG_INFINITY, f64::max);
                m.a.set_route_beside(a, b);
                assert_eq!(m.a.add_route(&ends(free(x0, side * 14.0), free(x1, side * 14.0)), &[], 1, false), 0, "{tag}: {}", m.a.issues());
                let e = m.a.route_pieces[0];
                let (p, q) = (m.rail(e, 0, 0), m.rail(e, 0, 1));
                assert!((p.1 - q.1).abs() < 0.01, "{tag}, beside from {x0}: {p:?} to {q:?} is not along the track");
                let gap = p.1 * side - near(&m, x0, a).max(near(&m, x1, b));
                // (more on the side a track was deleted from: the gap is taken from the outermost track on either side)
                assert!(gap > 3.99 && gap < 8.01, "{tag}, beside from {x0}: {gap:.3} m from the track");
                assert_eq!(m.a.undo(), 0, "{tag}");
            }
        }
        for (r, s) in rails(&m.a).iter().zip(&before) {
            assert!(r.iter().all(|p| off_path(p, s) < 1e-3), "{tag}: a rail moved");
        }

    }

    // Such pieces join into one where any would, from either of them, also before a curve (the outer piece's is moved
    // onto the other's line about the same middle), and no rail moves.
    let mut faults: Vec<String> = vec![];
    for (n, gone, side) in [(2, vec![0], 1.0), (2, vec![1], 1.0), (2, vec![1], -1.0), (5, vec![0, 1, 2], 1.0), (5, vec![0, 1, 2], -1.0)] {
        for first in [true, false] {
            let tag = format!("{n} tracks, {gone:?} deleted, curve to {side}, onto the old piece {first}");
            let mut m = map(false);
            let old = m.lay([-2000.0, 0.0], 0.0, n);
            for _ in &gone {
                assert_eq!(m.a.delete_tracks(&[old], &[gone[0]]), 0, "{tag}: {}", m.a.issues());
            }
            let k = n - gone.len() as u8;
            if k == 1 {
                // the track a double leaves stays one-way, and joins no two-way track
                assert_eq!(m.a.set_tracks_way(&[old], &[0], &[0]), 0, "{tag}: {}", m.a.issues());
            }
            let (j, on) = (m.node(old, 1), m.middle(old, 0, k as usize, 1));
            let got = stroke(&mut m, j, free(1500.0, side * 500.0), [on, (f64::NAN, f64::NAN, 0.0)], &[600.0, on.1, 0.0, 0.0], k);
            assert_eq!(got.refused, "", "{tag}: {}", m.a.issues());
            let new = got.pieces[0];
            let (was, len) = (rails(&m.a), m.a.w.net.edge_len[old as usize]);
            let (e, s) = if first { (old, len - 10.0) } else { (new, 10.0) };
            let Some((ops, _)) = m.a.w.unjoin_near(e, s, 60.0) else {
                faults.push(format!("{tag}: the pieces stay apart: {:?}", [old, new].map(|e| m.a.w.net.edge_data(e))));
                continue;
            };
            if let Err(i) = m.a.w.apply(Op::Batch(ops)) {
                faults.push(format!("{tag}: the join is refused: {i:?}"));
                continue;
            }
            let far = rails(&m.a).iter().flatten().map(|p| was.iter().map(|w| off_path(p, w)).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
            let mut again = map(false).a;
            let reopens = again.load(&m.a.save()) && again.save() == m.a.save();
            if live(&m.a) != [e] || far > 0.02 || !reopens {
                faults.push(format!("{tag}: pieces {:?}, a rail moved {far:.3} m, reopens as it was {reopens}", live(&m.a)));
            }
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

/// How far the two networks' rails lie apart, by piece and track; their pieces, pairs and crossings must be the same.
#[track_caller]
fn assert_same_rails(case: &str, a: &TrackApi, b: &TrackApi) {
    let (p, q) = (&a.w.net, &b.w.net);
    let pieces = |a: &TrackApi| -> Vec<[u32; 4]> {
        let net = &a.w.net;
        live(a).into_iter().map(|e| [e, net.edge_a[e as usize], net.edge_b[e as usize], net.edge_tracks[e as usize] as u32]).collect()
    };
    assert_eq!(pieces(a), pieces(b), "{case}: pieces, their ends and track counts");
    for e in live(a) {
        let i = e as usize;
        for (r, t) in p.edge_recs[i].recs().iter().zip(q.edge_recs[i].recs()) {
            assert_eq!((r.key, r.join, r.end), (t.key, t.join, t.end), "{case}: piece {e}'s joins");
            for f in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let (u, v) = (p.track_pos_at(e, r.key, p.edge_len[i] * f), q.track_pos_at(e, t.key, q.edge_len[i] * f));
                let off = (u.0 - v.0).hypot(u.1 - v.1);
                assert!(off < 2e-3, "{case}: piece {e} track {} at {f} lies {off} m apart", r.key);
            }
        }
    }
    for n in (0..p.node_count() as u32).filter(|&n| p.node_ok(n)) {
        assert_eq!(p.conns_at(n), q.conns_at(n), "{case}: pairs at {n}");
    }
    let crossed = |net: &Network| net.crossings.iter().map(|c| (c.e1, c.e2)).collect::<Vec<_>>();
    assert_eq!(crossed(p), crossed(q), "{case}: crossings");
}

/// A quad with a double beyond it, its lines `by` m left of the nodes and its rails where they were.
fn moved_line(by: i64) -> (TrackApi, u32, u32) {
    let mut m = map(false);
    let e = m.lay([0.0, 2000.0], 0.0, 4);
    let j = m.node(e, 1);
    assert_eq!(m.a.add_route(&ends(j, free(4000.0, 0.0)), &[], 4, false), 0, "{}", m.a.issues());
    let f = m.a.route_pieces[0];
    if by != 0 {
        for p in [e, f] {
            let mut d = m.a.w.net.edge_data(p).unwrap();
            let at: Vec<f64> = (0..4).map(|s| d.tracks.slot_off_m(s).own_line_m()).collect();
            for (r, off) in d.tracks.recs_mut().iter_mut().zip(at) {
                r.off = Some(LineOff::left(off - by as f64).cm()).map(LineOff::from_cm);
            }
            d.shift = [EndShift::from_saved(by * 10_000).unwrap(); 2];
            let op = lay_piece(&m.a.w.net, p, d);
            m.a.w.apply(op).unwrap();
        }
    }
    m.a.settle_owed();
    (m.a, e, f)
}

/// The next number under `n` of a fixed sequence.
fn next(seed: &mut u64, n: u64) -> u64 {
    *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 33) % n
}

/// The main under `x`; a branch's line can run nearer.
fn main_at(a: &TrackApi, x: f64) -> u32 {
    let net = &a.w.net;
    let gap = |e: &u32| net.project(*e, x, 0.0).1;
    live(a).into_iter().filter(|&e| net.edge_tracks[e as usize] > 1).min_by(|e, f| gap(e).total_cmp(&gap(f))).unwrap()
}

/// A single off one track of the main under `x`, out to open ground.
fn branch(a: &mut TrackApi, x: f64, slot: usize, side: f64) -> u32 {
    let host = main_at(a, x);
    let net = &a.w.net;
    let slot = slot % net.edge_recs[host as usize].recs().len();
    let (s, _) = net.project(host, x, 0.0);
    a.set_route_pick(&[host as f64, slot as f64, s, -1.0, -1.0, -1.0, f64::NAN, -1.0]);
    a.add_route(&ends([2.0, host as f64, x, 0.0, 0.0], free(x + 700.0, side * 300.0)), &[], 1, false)
}

#[test]
fn t7617_the_same_rails_from_a_moved_line() {
    let ((mut a, ..), (mut b, ..)) = (moved_line(0), moved_line(3));
    assert_same_rails("laid", &a, &b);
    // The same edits on both.
    let mut seed = 7617;
    for step in 0..60 {
        let (what, x, slot, side) = (next(&mut seed, 7), 300.0 + 100.0 * next(&mut seed, 34) as f64, next(&mut seed, 4) as usize, [1.0, -1.0][next(&mut seed, 2) as usize]);
        let edit = |a: &mut TrackApi| -> u32 {
            match what {
                0 | 1 => branch(a, x, slot, side),
                // (its cut joins up again)
                2 => {
                    let single = live(a).into_iter().rev().find(|&e| a.w.net.edge_tracks[e as usize] == 1);
                    single.map_or(9, |e| a.delete_edge(e))
                }
                3 => a.undo(),
                4 => a.redo(),
                5 => {
                    a.flip_right_hand();
                    0
                }
                _ => {
                    let saved = a.save();
                    assert!(a.load(&saved), "step {step}: reopens");
                    a.set_cash(1e9);
                    assert!(a.save() == saved, "step {step}: saves the same again");
                    0
                }
            }
        };
        let case = format!("step {step}, edit {what} at {x}, slot {slot}");
        assert_eq!(edit(&mut a), edit(&mut b), "{case}: {} and {}", a.issue_kinds(), b.issue_kinds());
        assert_eq!(a.issue_kinds(), b.issue_kinds(), "{case}");
        assert_same_rails(&case, &a, &b);
    }

    // Strokes off a track to the side, then any edit: nothing breaks, undo gives the old save, and it reopens as it was.
    for round in 0..4 {
        let (mut a, _, f) = moved_line(0);
        for step in 0..25 {
            let (what, x, slot, side) = (next(&mut seed, 6), 300.0 + 100.0 * next(&mut seed, 34) as f64, next(&mut seed, 4) as usize, [1.0, -1.0][next(&mut seed, 2) as usize]);
            let case = format!("round {round} step {step}, edit {what} at {x}, slot {slot}");
            let before = a.save();
            let (r, breaks) = TrackApi::collect_breaks(|| match what {
                0 | 1 => branch(&mut a, x, slot, side),
                2 => {
                    let single = live(&a).into_iter().rev().find(|&e| a.w.net.edge_tracks[e as usize] == 1);
                    single.map_or(9, |e| a.delete_edge(e))
                }
                // drag the far end of a branch, or of the quad
                3 | 4 => {
                    let e = live(&a).into_iter().rev().find(|&e| what == 3 && a.w.net.edge_tracks[e as usize] == 1).unwrap_or(f);
                    if !a.w.net.edge_ok(e) {
                        return 9;
                    }
                    let n = a.w.net.edge_b[e as usize];
                    let (nx, ny) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
                    a.move_node(n, nx + 40.0, ny + side * 25.0)
                }
                _ => {
                    let (sx, sy) = (x, 0.0);
                    let e = main_at(&a, sx);
                    a.add_station_as(3, e, sx, sy, 120, "S".into(), scenes::TEMPLATE_SIDE, 2, sx, sy)
                }
            });
            assert!(breaks.is_empty(), "{case}: {breaks:?}");
            let after = a.save();
            if r != 0 {
                assert!(after == before, "{case}: a refused edit changes nothing");
                continue;
            }
            assert_eq!(a.undo(), 0, "{case}");
            assert!(a.save() == before, "{case}: undo");
            assert_eq!(a.redo(), 0, "{case}");
            assert!(a.save() == after, "{case}: redo");
            let mut again = map(false).a;
            assert!(again.load(&after), "{case}: reopens");
            assert!(again.save() == after, "{case}: saves the same again");
            // (saving closes the gaps in the piece numbers, in order)
            let (p, q, was, now) = (&a.w.net, &again.w.net, live(&a), live(&again));
            assert_eq!(was.len(), now.len(), "{case}: reopens with its pieces");
            for (e, g) in was.into_iter().zip(now) {
                for r in p.edge_recs[e as usize].recs() {
                    for f in [0.0, 0.5, 1.0] {
                        let (u, v) = (p.track_pos_at(e, r.key, p.edge_len[e as usize] * f), q.track_pos_at(g, r.key, q.edge_len[g as usize] * f));
                        assert!((u.0 - v.0).hypot(u.1 - v.1) < 2e-3, "{case}: piece {e} reopens elsewhere");
                    }
                }
            }
        }
    }
}
