//! Each platform strip adds its width to the track pitch. Its S curves follow connected tracks and slow
//! where room is short. Storing pushes in `Station::spread` (LSS1) keeps unrelated edits from moving rails.

use super::corridor::{Through, LANE_GAP_M};
use super::*;
use crate::track::tracks::{TrackRec, MAX_TRACKS};
use crate::track::world::{Op, TrackRemap};

mod lanes;
mod parting;
mod readers;
mod upgrade;

const LANE_REACH_M: f64 = MAX_TRACKS as f64 * LANE_GAP_M;
mod way;
use way::{Leg, Way, WayOut};

type SpreadPlatform = (u32, u8, f64, f64, u8);

fn sort_platforms(plats: &mut [SpreadPlatform]) {
    plats.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2)));
}

fn gather_members(members: &[u32], station: impl Fn(u32) -> (Vec<u32>, Vec<SpreadPlatform>)) -> (Vec<u32>, Vec<SpreadPlatform>) {
    let mut nodes = vec![];
    let mut plats = vec![];
    for &m in members {
        let (mn, mp) = station(m);
        for x in mn {
            if !nodes.contains(&x) {
                nodes.push(x);
            }
        }
        plats.extend(mp);
    }
    if members.len() > 1 {
        sort_platforms(&mut plats);
    }
    (nodes, plats)
}

/// A restricted refit must remember exactly which tracks the station moved. At the
/// platforms even unmoved tracks count when finding neighbouring lanes.
#[derive(Clone)]
pub(crate) struct Covered(Vec<(u32, u8)>);

impl Covered {
    fn has_piece(&self, piece: u32) -> bool {
        self.0.binary_search_by_key(&piece, |&(e, _)| e).is_ok()
    }

    fn has_track(&self, piece: u32, key: u8) -> bool {
        self.0.binary_search(&(piece, key)).is_ok()
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Room<'a> {
    Others(&'a [u32]),
    Own,
    Squeeze,
}

#[derive(Clone)]
pub(crate) struct Before {
    pub(crate) pushes: Vec<Push>,
    plats: Vec<SpreadPlatform>,
}

impl Before {
    pub(crate) fn combined<'a>(mut groups: impl Iterator<Item = &'a Self>) -> Option<std::borrow::Cow<'a, Self>> {
        let mut all = std::borrow::Cow::Borrowed(groups.next()?);
        for group in groups {
            let merged = all.to_mut();
            for &p in &group.pushes {
                if !merged.pushes.contains(&p) {
                    merged.pushes.push(p);
                }
            }
            for &p in &group.plats {
                if !merged.plats.contains(&p) {
                    merged.plats.push(p);
                }
            }
        }
        Some(all)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SpreadAsk<'a> {
    pub(crate) added: Option<&'a [(u32, u8)]>,
    pub(crate) relaid: Option<(u32, &'a PlatformsAt)>,
    pub(crate) before: Option<&'a Before>,
    pub(crate) node: u32,
    pub(crate) planned: bool,
    pub(crate) built_only: bool,
    pub(crate) allowed: Option<&'a Covered>,
    pub(crate) room: Room<'a>,
}

impl Default for SpreadAsk<'_> {
    fn default() -> Self {
        Self { before: None, added: None, relaid: None, node: u32::MAX, planned: false, built_only: false, allowed: None, room: Room::Others(&[]) }
    }
}

struct LaneShifts {
    lanes: Vec<Lane>,
    corrs: Vec<Vec<(u32, u8, bool, f64)>>,
    outside: [Option<f64>; 2],
    faces: Vec<Option<u8>>,
    shift: Vec<f64>,
    k: f64,
    rel: [f64; 2],
}

fn hits_outside(ls: &LaneShifts) -> bool {
    let last = ls.lanes.len() - 1;
    ls.outside[0].is_some_and(|o| ls.shift[0] > 1e-6 && (o - ls.lanes[0].off) / ls.k - ls.shift[0] < TRACK_PITCH_M - 1e-6)
        || ls.outside[1].is_some_and(|o| ls.shift[last] < -1e-6 && (ls.lanes[last].off - o) / ls.k + ls.shift[last] < TRACK_PITCH_M - 1e-6)
}

/// The most the headings of two pieces side by side may differ by (sin).
const LANE_SIN: f64 = 0.1;
/// How far one end of a platform's span may sit off the other's lateral position on a piece beside, ground m: further
/// and the pieces part company (a branch) under the platform.
const LANE_PARALLEL_M: f64 = 1.0;
/// Two tracks this near (ground m) are one lane.
const LANE_SAME_M: f64 = 1.0;
/// T-4940: how often a piece beside is measured against the station's along an S, m.
const BESIDE_STEP_M: f64 = 10.0;
/// T-5088: how often a moved track is checked for clearance against neighbouring tracks along its spread, m.
const CLEAR_STEP_M: f64 = 5.0;
/// T-5088: least centre-to-centre clearance a moved track keeps from an unmoved or oppositely-moved neighbour, ground m.
const CLEAR_OTHER_M: f64 = TRACK_PITCH_M - 0.1;
/// T-5088: least clearance between two tracks moved the same way by one station (allows small arc-length phase shift on curves), ground m.
const CLEAR_SAME_M: f64 = TRACK_PITCH_M - 0.5;
/// The most a track beside may differ in height from the hovered piece's, m.
const LANE_LEVEL_M: f64 = 2.0;

/// A track of the tracks side by side at a station (T-4827).
#[derive(Clone, Copy, Debug)]
pub struct Lane {
    pub piece: u32,
    /// Chainage on `piece` level with the click.
    pub chain: f64,
    pub slot: usize,
    pub key: u8,
    /// Plane distance left of the hovered piece's centre line looking a to b (right negative).
    pub off: f64,
    /// `piece` runs against the hovered piece.
    pub turned: bool,
}

/// T-3976: a track a station's platforms push sideways.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Push {
    pub piece: u32,
    pub key: u8,
    /// The platforms' span on `piece`, chainage m; the track is moved all along it. T-4940: on a piece an S runs on into
    /// past a plain joint, the span lies beyond its end, in its chainage.
    pub s: [f64; 2],
    /// How far it moves, ground m, to the left of `piece` looking a to b (right negative).
    pub d: f64,
    /// Each S's length along the track, m: the one before `s[0]` and the one after `s[1]`.
    pub l: [f64; 2],
    /// T-4940: the speed each S is laid for, m/s: the track's over the platforms, lower where the S was shortened to fit.
    pub v: [f64; 2],
}

impl Push {
    pub(crate) fn throat(&self) -> (f64, f64) {
        (self.s[0] - self.l[0] - SPREAD_CLEAR_M, self.s[1] + self.l[1] + SPREAD_CLEAR_M)
    }
}

fn zero_seam_meets(q: &Push, bp: &Push) -> bool {
    q.piece == bp.piece
        && q.key == bp.key
        && ((q.l[0] == 0.0 && (bp.s[1] - q.s[0]).abs() < 1.0)
            || (q.l[1] == 0.0 && (bp.s[0] - q.s[1]).abs() < 1.0))
}

/// T-5088, T-5089: how far `p` pushes its track aside (ground m, left looking a to b) at chainage `s` on a piece
/// `len` m long. Half-open on a zero-length right S inside the piece (`l[1] == 0 && b < len`)
/// so two adjacent stations sharing a spread across a gap meet without double-counting at their seam.
pub fn push_at(p: &Push, s: f64, len: f64) -> f64 {
    let (a, b, d) = (p.s[0], p.s[1], p.d);
    let lo_ok = if p.l[0] <= 0.0 { s >= a - if a > 1e-6 { 1e-9 } else { 1e-6 } } else { s >= a };
    let hi_ok = if p.l[1] <= 0.0 { if b < len - 1e-6 { s < b - 1e-9 } else { s <= b + 1e-6 } } else { s <= b };
    if lo_ok && hi_ok {
        return d;
    }
    let l = if s < a { p.l[0] } else { p.l[1] };
    if l <= 0.0 {
        return 0.0;
    }
    let x = if s < a { s - (a - l) } else { b + l - s };
    if x <= 0.0 {
        return 0.0;
    }
    if x >= l {
        return d;
    }
    let m = d.abs();
    let r = (l * l + m * m) / (4.0 * m);
    let half = |u: f64| r - (r * r - u * u).max(0.0).sqrt();
    d.signum() * if x <= l / 2.0 { half(x) } else { m - half(l - x) }
}

/// T-5089: what limits a moved track's way out from its platforms (`Network::room_out`).
#[derive(Clone, Copy, Debug)]
enum Stop {
    /// Hard obstacle (junction, ramp, end-node station, branching piece beside) at `dist` m.
    Hard(f64),
    /// Loose (dead) end at `dist` m, with no closer hard obstacle.
    Loose(f64),
    /// Another station's anchor platform on this track at `dist` m, with no closer hard obstacle.
    Station { dist: f64, node: u32, piece: u32, key: u8, span: [f64; 2] },
}

impl Stop {
    fn dist(self) -> f64 {
        match self {
            Stop::Hard(d) | Stop::Loose(d) | Stop::Station { dist: d, .. } => d,
        }
    }
}

/// T-4828, T-5170: flat index over every station's stored spread (`Network::spread_all`): each moved track with its
/// station's first stop node, the pieces they are on (`Network::drawn_by_track`), and S-curve speed caps.
#[derive(Default, Debug)]
pub struct Spreads {
    pub pushes: Vec<(u32, Push)>,
    pub pieces: std::collections::HashSet<u32>,
    /// Indices into `pushes` by piece, in push order.
    pub by_piece: std::collections::HashMap<u32, Vec<usize>>,
    /// T-5170: owners in `pushes` whose live pushes span 2 or more distinct pieces (for O(1) fast path in `stored_spread_group`).
    pub multi_piece_owners: Vec<u32>,
    /// T-4940: per track (piece, key), the stretches of it its S hold trains to: chainage from, to, m/s.
    pub slow: std::collections::HashMap<(u32, u8), Vec<(f64, f64, f64)>>,
}

impl Spreads {
    pub(crate) fn owners_on<'a>(&self, pieces: impl IntoIterator<Item = &'a u32>) -> std::collections::BTreeSet<u32> {
        pieces.into_iter().flat_map(|&e| self.on(e)).map(|&i| self.pushes[i].0).collect()
    }

    /// Indices into `pushes` for piece `e`, in push order.
    pub fn on(&self, e: u32) -> &[usize] {
        self.by_piece.get(&e).map_or(&[], Vec::as_slice)
    }
}

/// A face's left and right swapped (the other way along its track), each edge keeping its use (T-3977), its planned
/// sides too (T-4829), and its blueprint flag (T-5066).
pub fn swap_face(f: u16) -> u16 {
    let sides = |s: u16| ((s & FACE_LEFT) << 1) | ((s & FACE_RIGHT) >> 1);
    with_face_plan(sides(f & FACE_SIDES) | (u16::from(face_use(f, false)) << 4) | (u16::from(face_use(f, true)) << 2) | (f & FACE_BLUEPRINT), sides(face_plan(f)))
}

/// T-4941: whether any platform in `plats` faces into a gap between two tracks of `lanes` (making a strip).
fn has_inward_face(lanes: &[Lane], plats: &[SpreadPlatform]) -> bool {
    lanes.iter().enumerate().any(|(i, l)| {
        let f = u16::from(plats.iter().filter(|p| p.0 == l.piece && p.1 == l.key).fold(0u8, |a, p| a | p.4));
        let f = if l.turned { swap_face(f) } else { f };
        (i > 0 && f & FACE_LEFT != 0) || (i + 1 < lanes.len() && f & FACE_RIGHT != 0)
    })
}

/// A carried platform can change piece, key, chainage and face without editing the station.
pub(crate) fn split_parts(op: &Op) -> (Vec<(u32, Vec<u32>)>, Vec<TrackRemap>) {
    fn walk(op: &Op, out: &mut Vec<(u32, Vec<u32>)>, joins: &mut Vec<TrackRemap>) {
        match op {
            Op::Batch(v) => v.iter().for_each(|o| walk(o, out, joins)),
            Op::JoinSpread { target, parts } => joins.push(TrackRemap::Join { onto: *target, parts: parts.clone() }),
            Op::Split { edge, new_edge, .. } => {
                let i = out.iter().position(|x| x.1.contains(edge)).unwrap_or_else(|| {
                    out.push((*edge, vec![*edge]));
                    out.len() - 1
                });
                out[i].1.push(*new_edge);
            }
            _ => {}
        }
    }
    let (mut splits, mut joins) = (vec![], vec![]);
    walk(op, &mut splits, &mut joins);
    (splits, joins)
}

#[derive(Clone, Copy)]
pub(crate) struct StationTrack {
    piece: u32,
    key: u8,
    follow: Option<u32>,
}

#[derive(Clone)]
pub(crate) enum StationEdit {
    Place,
    Remove,
    Reassign,
    Resize,
    Platforms { laid: Vec<StationTrack>, held: Vec<StationTrack> },
}

impl StationEdit {
    pub(crate) fn before(net: &Network, node: u32, new: Option<&StationData>, splits: &[(u32, Vec<u32>)], joins: &[TrackRemap]) -> Option<Self> {
        let mut old = net.station_data(node);
        let new = new.filter(|d| d.platform > 0);
        let (old, new) = match (&mut old, new) {
            (None, None) => return None,
            (None, Some(_)) => return Some(Self::Place),
            (Some(_), None) => return Some(Self::Remove),
            (Some(o), Some(d)) => (o, d),
        };
        if new.id.is_some() && new.id != net.station_of(node) {
            return Some(Self::Reassign);
        }
        if old.platform != new.platform || old.one != new.one {
            return Some(Self::Resize);
        }
        for join in joins {
            for platform in old.at.all_mut() {
                join.platform(platform);
            }
        }
        let root = |e| splits.iter().find(|(_, parts)| parts.contains(&e)).map_or(e, |x| x.0);
        let mut laid = vec![];
        let mut held = vec![];
        for (a, b, follow) in [(&*old, new, Some(node)), (new, &*old, None)] {
            for &PlatformAt::On { piece, key, along, face } in a.at.all() {
                let source = root(piece);
                if net.live_track(source, key).is_none() {
                    continue;
                }
                let matches = |sides: fn(u16) -> Option<u16>| {
                    b.at.all().any(|&PlatformAt::On { piece: q, key: k, along: at, face: f }| {
                        // A split changes the origin of chainage on the new part.
                        source == root(q) && key == k && sides(face) == sides(f) && (piece != q || match (along, at) {
                            (Where::Mid(x), Where::Mid(y)) => (x * 1000.0).round() == (y * 1000.0).round(),
                            _ => along == at,
                        })
                    })
                };
                let track = StationTrack { piece, key, follow };
                if !face_blueprint(face) && !matches(|f| (!face_blueprint(f)).then_some(f & FACE_SIDES)) {
                    laid.push(track);
                }
                if !matches(|f| Some(face_plan(f) | (f & FACE_BLUEPRINT))) {
                    held.push(track);
                }
            }
        }
        (!laid.is_empty() || !held.is_empty()).then_some(Self::Platforms { laid, held })
    }

    pub(crate) fn needs_old_spread(&self) -> bool {
        match self {
            Self::Place => false,
            Self::Platforms { laid, .. } => !laid.is_empty(),
            _ => true,
        }
    }

    /// A platform lost with its track cannot move the remaining rails. Held sides only need validation.
    pub(crate) fn own_station_edit(&self, net: &Network, splits: &[(u32, Vec<u32>)]) -> (bool, bool) {
        let Self::Platforms { laid, held } = self else { return (true, false) };
        let kept = |&StationTrack { piece, key, follow }: &StationTrack| {
            // The split can snap. Only the old platform needs to follow the station to its actual part.
            let part = follow.and_then(|node| {
                let (_, parts) = splits.iter().find(|(old, _)| *old == piece)?;
                net.home_of(node).map(|(e, _)| e).filter(|e| parts.contains(e))
            });
            net.live_track(part.unwrap_or(piece), key).is_some()
        };
        (laid.iter().any(kept), held.iter().any(kept))
    }
}

impl Network {
    pub(crate) fn live_piece(&self, e: u32) -> bool {
        self.edge_ok(e) && !self.edge_pieces(e).is_empty()
    }

    pub(crate) fn live_track(&self, e: u32, key: u8) -> Option<(u32, u8)> {
        (self.live_piece(e) && self.edge_recs.get(e as usize)?.slot_of(key).is_some()).then_some((e, key))
    }

    /// T-5656: where `faces_old` (a save below `save::FACE_LEVEL`), every platform face, stored as left and right looking
    /// along `one_for_travel` of its track there, turned once to its own piece's left and right looking a to b, after the
    /// first derive and before anything reads them (load, paste). Not an edit.
    pub fn faces_onto_pieces(&mut self) {
        if !std::mem::take(&mut self.faces_old) {
            return;
        }
        for n in 0..self.node_count() as u32 {
            let Some(mut d) = self.station_data(n) else { continue };
            let mut changed = false;
            for p in d.at.all_mut() {
                if let PlatformAt::On { piece, along: Where::Mid(m), face, .. } = p {
                    let th = || geom::pos_at(self.edge_pieces(*piece), m.clamp(0.0, self.edge_len[*piece as usize])).2;
                    if *face != 0 && self.edge_ok(*piece) && one_for_travel(th()) != 1 {
                        *face = swap_face(*face);
                        changed = true;
                    }
                }
            }
            if changed {
                let _ = self.set_station(n, Some(d));
            }
        }
        let t = self.take_touch();
        self.derive(&t);
    }

    /// T-4827: the tracks side by side at chainage `s` of piece `e` over a span `span` m long, left to right looking a to
    /// b: `e`'s own, and those of the live pieces beside it (parallel there and at the span's ends, level, of its kind,
    /// long enough for the span), chained outward according to `lane_gap_max`.
    /// T-3976: and the offsets of the nearest such track past that run on the left and on the right, where there is one.
    pub fn lanes_around(&self, e: u32, s: f64, span: f64) -> (Vec<Lane>, [Option<f64>; 2]) {
        self.lanes_around_in(e, s, span, None, false)
    }

    /// T-5170: `lanes_around`, optionally restricted to pieces in `allowed` (so S-only refreshes and stored-subset
    /// pricing never pull in parallel track drawn since the spread was stored). When `keep_own`, a gap between two
    /// tracks of `e` itself never ends the group (a first-row add or middle-track delete leaves a wide gap inside `e`).
    fn lanes_around_in(&self, e: u32, s: f64, span: f64, allowed: Option<&Covered>, keep_own: bool) -> (Vec<Lane>, [Option<f64>; 2]) {
        let len = self.edge_len[e as usize];
        let s = s.clamp(0.0, len);
        let (x, y, th) = geom::pos_at(self.edge_pieces(e), s);
        let k = self.k_at(y);
        let pitch = TRACK_PITCH_M * k;
        let half = span / 2.0;
        let h0 = geom::height_at(self.edge_vert(e), s);
        let left = |px: f64, py: f64, th: f64| super::frame::wrap_dx(px - x) * -th.sin() + (py - y) * th.cos();
        // a track's place left of its piece's centre line, plane m: its slot's, or its own base offset (T-4727)
        let place = |r: &TrackRec, i: usize, n: usize| r.off.map_or(((n - 1 - i) as f64 - (n as f64 - 1.0) / 2.0) * pitch, |c| c as f64 / 100.0 * k);
        let n = self.edge_recs[e as usize].recs().len();
        let mut lanes: Vec<Lane> = self.edge_recs[e as usize].recs().iter().enumerate().map(|(i, r)| Lane { piece: e, chain: s, slot: i, key: r.key, off: place(r, i, n), turned: false }).collect();
        let reach = LANE_REACH_M * k;
        // T-5418: split track is the same track, so spans and the parallel test run on across inline nodes; `e`'s own
        // corridor is `e`, and of a piece beside split near the click only the half nearest it counts
        let span_e = self.corridor_span(e, s, half + reach).0;
        let mut spans: Vec<(u32, Vec<u32>)> = vec![(e, span_e.iter().map(|w| w.piece).collect())];
        let b = [x - reach, y - reach, x + reach, y + reach];
        let near = self.grid.in_box(b).unwrap_or_else(|| (0..self.edge_count() as u32).collect());
        for f in near {
            if spans[0].1.contains(&f) || !self.edge_ok(f) || allowed.is_some_and(|a| !a.has_piece(f)) || self.edge_kind[f as usize].spec().family != self.edge_kind[e as usize].spec().family {
                continue;
            }
            let (sf, dist) = self.project(f, x, y);
            if dist > reach {
                continue;
            }
            let (span_f, whole) = self.corridor_span(f, sf, half);
            let nearer = |g: u32| g != f && (self.project(g, x, y).1, g) < (dist, f);
            if !whole || span_f.iter().any(|w| nearer(w.piece)) {
                continue;
            }
            let (px, py, thf) = geom::pos_at(self.edge_pieces(f), sf);
            if (thf - th).sin().abs() > LANE_SIN || (geom::height_at(self.edge_vert(f), sf) - h0).abs() > LANE_LEVEL_M {
                continue;
            }
            // parallel over the span: as far to the side of `e` at its ends as at the click, each read square to `e` where it
            // is nearest, so a piece beside a curve is beside it
            let end_at = |w: &super::Win, last: bool| geom::pos_at(self.edge_pieces(w.piece), w.at(last));
            let (qa, qb) = (end_at(&span_f[0], false), end_at(&span_f[span_f.len() - 1], true));
            let lat = left(px, py, th);
            let aside = |qx: f64, qy: f64| {
                let (w, sp, _) = self.project_span(&span_e, qx, qy);
                let (ex, ey, eth) = geom::pos_at(self.edge_pieces(w.piece), sp);
                let side = super::frame::wrap_dx(qx - ex) * -eth.sin() + (qy - ey) * eth.cos();
                if w.rev { -side } else { side }
            };
            let mid_aside = aside(px, py);
            if [qa, qb].iter().any(|q| (aside(q.0, q.1) - mid_aside).abs() > LANE_PARALLEL_M * k) {
                continue;
            }
            let turned = (thf - th).cos() < 0.0;
            let nf = self.edge_recs[f as usize].recs().len();
            for (i, r) in self.edge_recs[f as usize].recs().iter().enumerate() {
                let own = place(r, i, nf);
                lanes.push(Lane { piece: f, chain: sf, slot: i, key: r.key, off: lat + if turned { -own } else { own }, turned });
            }
            spans.push((f, span_f.iter().map(|w| w.piece).collect()));
        }
        lanes.sort_by(|a, b| b.off.total_cmp(&a.off));
        // the run of lanes with no gap over `lane_gap_max` that holds the hovered piece's, a lane within `LANE_SAME_M` of
        // its neighbour dropped
        let joined = |a: &Lane, b: &Lane| spans.iter().any(|(p, ps)| *p == a.piece && ps.contains(&b.piece));
        let gap_max = |a: &Lane, b: &Lane| self.lane_gap_max(a, b, joined(a, b), k);
        let e_min = lanes.iter().filter(|l| l.piece == e).map(|l| l.off).fold(f64::INFINITY, f64::min);
        let mut run: Vec<Lane> = vec![];
        let mut out = [None; 2];
        for l in lanes {
            match run.last() {
                Some(p) if p.off - l.off < LANE_SAME_M * k => {
                    if l.piece == e {
                        *run.last_mut().unwrap() = l;
                    }
                }
                Some(p) if p.off - l.off > gap_max(p, &l) && !(keep_own && run.iter().any(|r| r.piece == e) && l.off >= e_min) => {
                    if run.iter().any(|r| r.piece == e) {
                        out[1] = Some(l.off);
                        break;
                    }
                    out[0] = Some(p.off);
                    run.clear();
                    run.push(l);
                }
                _ => run.push(l),
            }
        }
        (run, out)
    }

    /// T-5170: raw stored spread pushes of station `n` (any of its stop nodes).
    pub fn stored_spread(&self, n: u32) -> &[Push] {
        self.station(n).map_or(&[], |s| s.spread.as_slice())
    }

    /// T-5170: stored spread pushes of station `n`, filtered to live pieces and live track keys.
    pub fn live_stored_spread(&self, n: u32) -> Vec<Push> {
        self.stored_spread(n)
            .iter()
            .copied()
            .filter(|p| self.edge_ok(p.piece) && self.edge_recs[p.piece as usize].slot_of(p.key).is_some())
            .collect()
    }

    /// T-3976, T-5170: how the tracks at station `n` (any of its stop nodes) are pushed apart as currently laid:
    /// reads the stored `Station::spread` (never re-computing or refusing on unrelated edits). For a non-leader
    /// member of a coordinated side-by-side cluster whose own `spread` is empty while its cluster owner stores the
    /// shared pushes, returns the owner's stored pushes.
    pub fn station_spread(&self, n: u32) -> Result<Vec<Push>, Issue> {
        let own = self.live_stored_spread(n);
        if !own.is_empty() {
            return Ok(own);
        }
        if self.station_faced(n) {
            let sn = self.spread_node(n);
            let (owner, _) = self.stored_spread_group(sn);
            if owner != sn {
                return Ok(self.live_stored_spread(owner));
            }
        }
        Ok(vec![])
    }

    /// Chainage inside `e` at `mid` when on-piece, else the middle of `[mid - half, mid + half]` clamped to `e`, and `sample - mid`.
    fn cover_sample(&self, e: u32, mid: f64, half: f64) -> (f64, f64) {
        let len = self.edge_len[e as usize];
        if (0.0..=len).contains(&mid) {
            return (mid, 0.0);
        }
        let s = ((mid - half).max(0.0) + (mid + half).min(len)) / 2.0;
        (s, s - mid)
    }

    /// T-5170: whether `owner_pushes` covers faced station `m`'s platform span (directly on one of `m`'s pieces, or
    /// straddling `m`'s piece on both sides when `m` sits at zero shift in the middle of a symmetric cluster), and `m`
    /// has an inward face in its `lanes_around` run whenever neighbours exist there (matching `expand_cluster`).
    fn spread_covers_member(&self, owner_pushes: &[Push], m: u32) -> bool {
        let (_, m_plats) = self.station_plats(m, false);
        if !m_plats.iter().any(|p| p.4 != 0) {
            return false;
        }
        let direct = m_plats.iter().any(|&(pe, _, mid, half, f)| {
            f != 0
                && owner_pushes
                    .iter()
                    .any(|p| p.piece == pe && p.s[1] > mid - half + 1e-6 && p.s[0] < mid + half - 1e-6)
        });
        let mut seen_pieces: Vec<u32> = vec![];
        let mut has_neighbor_lane = false;
        for &(pe, _, mid, half, f) in &m_plats {
            if f == 0 || seen_pieces.contains(&pe) || !self.edge_ok(pe) || self.edge_vert(pe).is_empty() {
                continue;
            }
            seen_pieces.push(pe);
            let (sample, ds) = self.cover_sample(pe, mid, half);
            let (lanes, _) = self.lanes_around_in(pe, sample, half * 2.0, None, true);
            if lanes.iter().any(|l| l.piece != pe) {
                has_neighbor_lane = true;
            }
            if lanes.len() < 2 || !has_inward_face(&lanes, &m_plats) {
                continue;
            }
            if direct {
                return true;
            }
            let (mut m_lo, mut m_hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for l in &lanes {
                if l.piece == pe {
                    m_lo = m_lo.min(l.off);
                    m_hi = m_hi.max(l.off);
                }
            }
            let (mut left_pushed, mut right_pushed) = (false, false);
            for l in &lanes {
                if l.piece == pe {
                    continue;
                }
                let lmid = if l.turned { l.chain + ds } else { l.chain - ds };
                let hit = owner_pushes
                    .iter()
                    .any(|p| p.piece == l.piece && p.s[1] > lmid - half + 1e-6 && p.s[0] < lmid + half - 1e-6);
                if hit {
                    if l.off > m_hi + 1e-6 {
                        left_pushed = true;
                    } else if l.off < m_lo - 1e-6 {
                        right_pushed = true;
                    }
                }
            }
            if left_pushed && right_pushed {
                return true;
            }
        }
        direct && !has_neighbor_lane
    }

    /// T-5170: the stored spread cluster containing faced station `n` (`n == spread_node(n)`): `(owner, members)`
    /// where `owner` is the station whose `Station::spread` holds the cluster's pushes (or `n` alone when `n` is
    /// unspread or owns an independent spread). Independent stations that each store their own pushes stay in separate
    /// groups even if a track-only edit puts them into the same live `spread_cluster`.
    pub(crate) fn stored_spread_group(&self, n: u32) -> (u32, Vec<u32>) {
        let sn = self.spread_node(n);
        let own = self.live_stored_spread(sn);
        if !own.is_empty()
            && !own
                .iter()
                .any(|p| self.platforms_on(p.piece, 0.0).into_iter().any(|m| self.spread_node(m.node) != sn && self.station_faced(m.node)))
        {
            return (sn, vec![sn]);
        }
        let spreads = self.spread_all();
        let owner_for_empty = |m: u32| -> Option<u32> {
            if spreads.pushes.is_empty() {
                return None;
            }
            let (_, plats) = self.station_plats(m, false);
            let mut cands: Vec<u32> = vec![];
            for &(pe, _, mid, half, f) in &plats {
                if f == 0 || !spreads.pieces.contains(&pe) {
                    continue;
                }
                for &i in spreads.on(pe) {
                    let (o, p) = spreads.pushes[i];
                    if o < m && p.s[1] > mid - half + 1e-6 && p.s[0] < mid + half - 1e-6 && !cands.contains(&o) {
                        cands.push(o);
                    }
                }
            }
            if cands.is_empty() && !spreads.multi_piece_owners.is_empty() {
                let (mx, my) = (self.node_x[m as usize], self.node_y[m as usize]);
                let reach = 1000.0 * self.k_at(my);
                for &o in &spreads.multi_piece_owners {
                    if o < m
                        && super::frame::wrap_dx(self.node_x[o as usize] - mx).hypot(self.node_y[o as usize] - my) <= reach
                        && !cands.contains(&o)
                    {
                        cands.push(o);
                    }
                }
            }
            cands.sort_unstable();
            // A held push can span a distant station. Only overlapping platforms form a cluster.
            cands.into_iter().find(|&o| self.spread_covers_member(&self.live_stored_spread(o), m)
                && self.spread_cluster(o, false).contains(&m))
        };

        let (owner, owner_pushes) = if !own.is_empty() {
            (sn, own)
        } else {
            let Some(o) = owner_for_empty(sn) else {
                return (sn, vec![sn]);
            };
            (o, self.live_stored_spread(o))
        };

        let mut cands: Vec<u32> = vec![];
        let mut seen_pieces: Vec<u32> = vec![];
        for p in &owner_pushes {
            if seen_pieces.contains(&p.piece) {
                continue;
            }
            seen_pieces.push(p.piece);
            for m in self.platforms_on(p.piece, 0.0) {
                let sm = self.spread_node(m.node);
                if sm > owner && self.station_faced(sm) && !cands.contains(&sm) {
                    cands.push(sm);
                }
            }
        }
        if seen_pieces.len() >= 2 {
            for sm in self.spread_cluster(owner, false) {
                if sm > owner && self.station_faced(sm) && !cands.contains(&sm) {
                    cands.push(sm);
                }
            }
        }
        let mut members = vec![owner];
        for sm in cands {
            if self.live_stored_spread(sm).is_empty() && owner_for_empty(sm) == Some(owner) {
                members.push(sm);
            }
        }
        members.sort_unstable();
        (owner, members)
    }

    /// T-4829, T-5170: `station_spread`, `planned`: with each platform's sides as Construct will leave them
    /// (`face_plan`, computed on demand when the station has held sides waiting for Construct).
    pub fn station_spread_as(&self, n: u32, planned: bool) -> Result<Vec<Push>, Issue> {
        if !planned || !self.station_planned(n) {
            return self.station_spread(n);
        }
        self.planned_spread(n).1
    }

    pub(crate) fn spread_before(&self, n: u32, owner: u32) -> Before {
        let (nodes, plats) = self.station_plats(n, false);
        let (_, plats, _) = self.expand_cluster(&nodes, plats, false, None);
        Before { pushes: self.stored_spread(owner).to_vec(), plats }
    }

    pub(crate) fn planned_spread(&self, n: u32) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        self.planned_spread_with(n, None, &[], None)
    }

    fn planned_spread_with(&self, n: u32, active: Option<&[u32]>, off: &[u32], widen: Option<(u32, u8)>)
        -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>)
    {
        let before = self.spread_before(n, self.stored_spread_group(n).0);
        let ask = SpreadAsk { node: n, planned: true, before: Some(&before), built_only: !off.is_empty(), room: Room::Others(off), ..Default::default() };
        match active {
            None => self.compute_station_spread(n, ask),
            Some(members) => {
                let (nodes, plats) = gather_members(members, |m| self.station_plats_with(m, true, (m == n).then_some(widen).flatten(), None));
                self.solve_cluster(&nodes, &plats, members.to_vec(), ask)
            }
        }
    }

    /// T-5170: compute station `n`'s spread from its platforms for a platform edit (or held-plan validation /
    /// `MovePlan` preview): returns `(cluster spread_nodes, pushes or NoRoomToSpread, seamed neighbor spread_nodes)`.
    pub(crate) fn compute_station_spread_full(&self, n: u32, planned: bool) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        self.compute_station_spread(n, SpreadAsk { planned, ..Default::default() })
    }

    pub(crate) fn compute_station_spread(&self, n: u32, ask: SpreadAsk<'_>) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        let (nodes, plats) = self.station_plats_with(n, ask.planned, None, ask.relaid);
        let (all_nodes, all_plats, cluster) = self.expand_cluster(&nodes, plats, ask.planned, ask.allowed);
        self.solve_cluster(&all_nodes, &all_plats, cluster, SpreadAsk { node: n, ..ask })
    }

    fn solve_cluster(&self, nodes: &[u32], plats: &[SpreadPlatform], cluster: Vec<u32>, ask: SpreadAsk<'_>)
        -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>)
    {
        match self.spread_groups(nodes, plats, ask) {
            Ok((pushes, seamed)) => (cluster, Ok(pushes), seamed),
            Err(e) => (cluster, Err(e), vec![]),
        }
    }

    pub(crate) fn covered(&self, stored: &[Push], members: &[u32], extra: &[u32], planned: bool) -> Covered {
        let mut tracks: Vec<_> = stored.iter().map(|p| (p.piece, p.key)).collect();
        let platforms = members.iter().flat_map(|&m| self.station_plats(m, planned).1.into_iter().map(|p| p.0));
        for e in platforms.chain(extra.iter().copied()) {
            if self.edge_ok(e) {
                tracks.extend(self.edge_recs[e as usize].recs().iter().map(|r| (e, r.key)));
            }
        }
        tracks.sort_unstable();
        tracks.dedup();
        Covered(tracks)
    }

    /// T-5170: refresh ONLY the S-curve lengths / open seams of already-spread station `n` (and its existing stored
    /// cluster members) on their existing stored pieces, never pulling in newly drawn parallel lanes or cluster partners.
    pub(crate) fn refresh_stored_spread_s(&self, n: u32, planned: bool) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        let (owner, members) = self.stored_spread_group(n);
        let stored = self.live_stored_spread(owner);
        let allowed = self.covered(&stored, &members, &[], planned);
        let (all_nodes, all_plats) = gather_members(&members, |m| self.station_plats(m, planned));
        let before = Before { pushes: stored, plats: all_plats };
        let ask = SpreadAsk { node: owner, planned, before: Some(&before), allowed: Some(&allowed), ..Default::default() };
        self.solve_cluster(&all_nodes, &before.plats, members, ask)
    }

    pub(crate) fn platform_spans(&self, node: u32, held: bool) -> Vec<(u32, u8, f64, f64)> {
        let nodes = self.station_of(node).map_or(std::slice::from_ref(&node), |s| self.station_nodes(s));
        let mut spans = vec![];
        for &m in nodes {
            let h = self.platform_len(m) as f64 / 2.0;
            for (_, p) in self.node_platforms(m) {
                if let Some(PlatformAt::On { piece, key, along: Where::Mid(s), face }) = p.at() {
                    if self.edge_ok(piece) && (held || !face_blueprint(face)) {
                        spans.push((piece, key, s - h, s + h));
                    }
                }
            }
        }
        spans
    }

    fn spread_affected_by(&self, own: &[Push], plats: &[(u32, u8, f64, f64)], pushes: &[Push]) -> bool {
        for q in own {
            if !self.edge_ok(q.piece) {
                continue;
            }
            let Some(slot) = self.edge_recs[q.piece as usize].slot_of(q.key) else { continue };
            let (qlo, qhi) = q.throat();
            if plats.iter().any(|&(pe, pk, lo, hi)| pe == q.piece && pk == q.key && hi >= qlo - 1.0 && lo <= qhi + 1.0) {
                return true;
            }
            if pushes.iter().any(|bp| zero_seam_meets(q, bp)) {
                return true;
            }
            let len = self.edge_len[q.piece as usize];
            for side in 0..2 {
                let tip = if side == 0 { q.s[0] - q.l[0] } else { q.s[1] + q.l[1] };
                let reach = if q.l[side] == 0.0 { 60.0 } else { SPREAD_CLEAR_M + 1.0 };
                let near_end = if side == 0 { tip >= -1e-6 && tip < reach } else { tip <= len + 1e-6 && len - tip < reach };
                if !near_end {
                    continue;
                }
                let way = self.way_out(q.piece, slot as usize, tip.clamp(0.0, len), side == 1, reach);
                for g in way.main.legs.iter().skip(1) {
                    let gk = self.edge_recs[g.piece as usize].recs()[g.slot].key;
                    let (glo, ghi) = g.span();
                    if plats.iter().any(|&(pe, pk, lo, hi)| pe == g.piece && pk == gk && hi >= glo - 1e-6 && lo <= ghi + 1e-6) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Old platforms can release a curve. Only a platform still there can require it to fit.
    pub(crate) fn edit_neighbours(
        &self,
        spreads: &Spreads,
        now: &[(u32, u8, f64, f64)],
        was: &[(u32, u8, f64, f64)],
        pushes: &[Push],
        before: &std::collections::BTreeMap<u32, Vec<Push>>,
        met: &[u32],
    ) -> Vec<(u32, bool)> {
        let plats: Vec<_> = now.iter().chain(was).copied().collect();
        let mut pieces: std::collections::BTreeSet<_> = plats.iter().map(|p| p.0).chain(pushes.iter().map(|p| p.piece)).collect();
        let ends: Vec<_> = pieces.iter().copied().filter(|&e| self.edge_ok(e))
            .flat_map(|e| [self.edge_a[e as usize], self.edge_b[e as usize]]).collect();
        for n in ends {
            pieces.extend(self.node_ports[n as usize].ends().iter().map(|c| c >> 1));
        }
        let mut owners = spreads.owners_on(&pieces);
        // A new half-seam can stop several short pieces before the other station's old curve.
        owners.extend(met.iter().copied());
        owners.extend(before.iter().filter(|(_, ps)| ps.iter().any(|p| pieces.contains(&p.piece))).map(|(&o, _)| o));
        owners.into_iter().filter_map(|owner| {
            let current = self.stored_spread(owner);
            let under = current.iter().any(|q| {
                let (qlo, qhi) = q.throat();
                now.iter().any(|&(pe, pk, lo, hi)| q.piece == pe && q.key == pk && hi > qlo + 1e-6 && lo < qhi - 1e-6)
            });
            (under || met.contains(&owner) || self.spread_affected_by(current, &plats, pushes)
                || before.get(&owner).is_some_and(|old| self.spread_affected_by(old, &plats, pushes)))
                .then_some((owner, under))
        }).collect()
    }

    /// T-5170: pairwise clearance check between two stations' push lists (used for held-until-Construct validation).
    pub(crate) fn spread_clear_pushes(&self, pushes: &[Push], others: &[Push]) -> bool {
        self.spread_clear(pushes, others, None)
    }

    /// T-4941: the sorted `spread_node`s of the side-by-side spread cluster containing station `n`.
    fn spread_cluster(&self, n: u32, planned: bool) -> Vec<u32> {
        let sn = self.spread_node(n);
        if !self.station_faced(sn) {
            return vec![sn];
        }
        let (nodes, plats) = self.station_plats(sn, planned);
        self.expand_cluster(&nodes, plats, planned, None).2
    }

    /// Every platform of station `n` on a live piece (and every piece its platform walk covers): stop nodes and
    /// `(piece, key, mid, half_len, faces as that piece's left/right)`.
    fn station_plats(&self, n: u32, planned: bool) -> (Vec<u32>, Vec<SpreadPlatform>) {
        self.station_plats_with(n, planned, None, None)
    }

    fn station_plats_with(&self, n: u32, planned: bool, widen: Option<(u32, u8)>, relaid: Option<(u32, &PlatformsAt)>) -> (Vec<u32>, Vec<SpreadPlatform>) {
        let nodes: Vec<u32> = match self.station_of(n) {
            Some(s) => self.station_nodes(s).to_vec(),
            None => vec![n],
        };
        let mut plats: Vec<SpreadPlatform> = vec![];
        for &m in &nodes {
            let half = self.platform_len(m) as f64 / 2.0;
            let at = relaid.filter(|&(node, _)| node == m).map(|(_, at)| at);
            let covers = self.platform_cover_with(m, at);
            let anchor_piece = covers.first().map(|c| c.piece);
            let own = covers.first().map_or(&[][..], |c| c.keys.as_slice());
            for p in self.platform_places(m, at) {
                if let PlatformAt::On { piece, key, along: Where::Mid(m_s), face } = p {
                    if self.edge_ok(piece) && (planned || !face_blueprint(face)) {
                        let f = if planned { face_planned(face) } else { face };
                        let mut sides = (f & FACE_SIDES) as u8;
                        if anchor_piece == Some(piece) {
                            if let Some(idx) = own.iter().position(|&k| k == key) {
                                if widen.is_some_and(|(wp, wk)| covers.iter().any(|c| c.piece == wp && c.keys.get(idx) == Some(&wk))) {
                                    sides = FACE_SIDES as u8;
                                }
                                for c in &covers {
                                    if let Some(&ck) = c.keys.get(idx) {
                                        let cf = if c.flip { swap_face(u16::from(sides)) as u8 } else { sides };
                                        plats.push((c.piece, ck, c.mid, half, cf));
                                    }
                                }
                                continue;
                            }
                        }
                        if widen == Some((piece, key)) {
                            sides = FACE_SIDES as u8;
                        }
                        plats.push((piece, key, m_s, half, sides));
                    }
                }
            }
        }
        (nodes, plats)
    }

    /// T-4941: expand a station's `(nodes, plats)` to include any side-by-side faced stations on adjacent parallel pieces
    /// whose platform spans overlap and that also face into a gap between tracks in the same `lanes_around` run.
    fn expand_cluster(&self, nodes: &[u32], plats: Vec<SpreadPlatform>, planned: bool, allowed: Option<&Covered>) -> (Vec<u32>, Vec<SpreadPlatform>, Vec<u32>) {
        let mut cluster: Vec<u32> = nodes.iter().map(|&m| self.spread_node(m)).collect();
        cluster.sort_unstable();
        cluster.dedup();
        if !plats.iter().any(|p| p.4 != 0) {
            return (nodes.to_vec(), plats, cluster);
        }
        let mut all_nodes = nodes.to_vec();
        let mut all_plats = plats;
        let mut scanned_pieces: Vec<u32> = vec![];
        let mut cursor = 0usize;
        let mut found_partner = false;
        while cursor < all_plats.len() {
            let (e, _, mid, half, _) = all_plats[cursor];
            cursor += 1;
            if scanned_pieces.contains(&e) || !self.edge_ok(e) || self.edge_vert(e).is_empty() {
                continue;
            }
            scanned_pieces.push(e);
            let (sample, ds) = self.cover_sample(e, mid, half);
            let (lanes, _) = self.lanes_around_in(e, sample, half * 2.0, allowed, true);
            if lanes.len() < 2 || !has_inward_face(&lanes, &all_plats) {
                continue;
            }
            let mut lane_pieces: Vec<u32> = lanes.iter().map(|l| l.piece).collect();
            lane_pieces.sort_unstable();
            lane_pieces.dedup();
            for p in lane_pieces {
                for po in self.platforms_on(p, 0.0) {
                    let m = po.node;
                    if all_nodes.contains(&m) {
                        continue;
                    }
                    let sm = self.spread_node(m);
                    if all_nodes.contains(&sm) || !self.station_faced(sm) {
                        continue;
                    }
                    let (m_nodes, m_plats) = self.station_plats(sm, planned);
                    let overlaps = m_plats.iter().any(|&(mp, mk, mm, mh, mf)| {
                        mf != 0
                            && lanes.iter().any(|l| {
                                let lmid = if l.turned { l.chain + ds } else { l.chain - ds };
                                l.piece == mp && l.key == mk && mm - mh < lmid + half - 1e-6 && mm + mh > lmid - half + 1e-6
                            })
                    });
                    if !overlaps || !has_inward_face(&lanes, &m_plats) {
                        continue;
                    }
                    found_partner = true;
                    for mn in m_nodes {
                        if !all_nodes.contains(&mn) {
                            all_nodes.push(mn);
                        }
                    }
                    if !cluster.contains(&sm) {
                        cluster.push(sm);
                    }
                    all_plats.extend(m_plats);
                }
            }
        }
        cluster.sort_unstable();
        cluster.dedup();
        if found_partner {
            sort_platforms(&mut all_plats);
        }
        (all_nodes, all_plats, cluster)
    }

    /// T-5089, T-5170: how far station `m` pushes track `(piece, key)` aside (ground m, left of `piece` looking a to b).
    /// Reads stored pushes once `spreads_known` (so an unspread station beside new track reports 0); falls back to
    /// `lane_shifts` only during legacy load (`!spreads_known`) or for held `planned` faces.
    fn station_track_shift(&self, m: u32, piece: u32, key: u8, planned: bool) -> f64 {
        if !self.station_faced(m) {
            return 0.0;
        }
        if self.spreads_known && !(planned && self.station_planned(m)) {
            if let Ok(pushes) = self.station_spread(m) {
                if let Some(p) = pushes.iter().find(|p| p.piece == piece && p.key == key) {
                    return p.d;
                }
            }
            return 0.0;
        }
        let (nodes, plats) = self.station_plats(m, planned);
        let (_, plats, _) = self.expand_cluster(&nodes, plats, planned, None);
        if !plats.iter().any(|p| p.4 != 0) {
            return 0.0;
        }
        let mut seen: Vec<u32> = vec![];
        for &(em, _, mid, half, _) in &plats {
            if seen.contains(&em) || self.edge_vert(em).is_empty() {
                continue;
            }
            let Some(mut ls) = self.lane_shifts(em, mid, half * 2.0, &plats, None) else {
                seen.push(em);
                continue;
            };
            for l in &ls.lanes {
                if !seen.contains(&l.piece) {
                    seen.push(l.piece);
                }
            }
            if let Some(i) = ls.lanes.iter().position(|l| l.piece == piece && l.key == key) {
                // A full walk here could ask the same question back across the seam.
                if self.spreads_known {
                    self.spread_delta(&mut ls, &self.spread_before(m, self.stored_spread_group(m).0), None);
                }
                return if ls.lanes[i].turned { -ls.shift[i] } else { ls.shift[i] };
            }
        }
        0.0
    }

    /// T-5089 / T-5169: whether track `slot` of `piece` terminates in a loose (dead) end at `end` (0 a, 1 b), with no
    /// station at that node and no connected track across it.
    fn is_loose_end(&self, piece: u32, end: usize, slot: usize) -> bool {
        let n = self.end_node(piece, end as u32);
        self.unconnected_end(piece, end, slot) && self.platform_len(n) == 0
    }

    // The route picks the original station end before end_station_shift moves the platform back.
    pub(crate) fn unconnected_end(&self, piece: u32, end: usize, slot: usize) -> bool {
        let n = self.end_node(piece, end as u32);
        self.node_ok(n) && (self.node_ports[n as usize].n <= 1 || !self.has_track_partner(piece, end, slot))
    }

    fn expand_ghost(&self, nodes: &[u32], plats: &[(u32, u8, f64, u8)], plen: f64) -> (Vec<u32>, Vec<SpreadPlatform>) {
        let half = plen / 2.0;
        let with_len: Vec<SpreadPlatform> = plats.iter().map(|&(p, k, m, f)| (p, k, m, half, f)).collect();
        let (all_nodes, all_plats, _) = self.expand_cluster(nodes, with_len, false, None);
        (all_nodes, all_plats)
    }

    fn for_each_group<E>(
        &self,
        plats: &[SpreadPlatform],
        allowed: Option<&Covered>,
        mut visit: impl FnMut(u32, f64, LaneShifts) -> Result<(), E>,
    ) -> Result<(), E> {
        if !plats.iter().any(|p| p.4 != 0) {
            return Ok(());
        }
        let fallback_plen = plats.first().map_or(0.0, |p| p.3 * 2.0);
        let mut seen: Vec<u32> = vec![];
        for &(e, _, mid, half, _) in plats {
            // Start groups only from on-piece (anchor) tuples; fanned cover tuples have off-piece `mid`.
            if seen.contains(&e) || !self.edge_ok(e) || self.edge_vert(e).is_empty() || !(0.0..=self.edge_len[e as usize]).contains(&mid) {
                continue;
            }
            let group_plen = if half > 0.0 { half * 2.0 } else { fallback_plen };
            let Some(ls) = self.lane_shifts(e, mid, group_plen, plats, allowed) else {
                seen.push(e);
                continue;
            };
            for c in &ls.corrs {
                seen.extend(c.iter().map(|x| x.0));
            }
            seen.push(e);
            visit(e, mid, ls)?;
        }
        Ok(())
    }

    /// T-4941: `station_spread` for the platforms a ghost click would add, returning every stop node coordinated
    /// into the cluster so previews exclude those stations' existing stored pushes instead of double-counting them.
    pub fn spread_of_with_nodes(&self, nodes: &[u32], plats: &[(u32, u8, f64, u8)], plen: f64) -> (Vec<u32>, Result<Vec<Push>, Issue>) {
        let (all_nodes, all_plats) = self.expand_ghost(nodes, plats, plen);
        let res = self.spread_groups(&all_nodes, &all_plats, SpreadAsk::default()).map(|(p, _)| p);
        (all_nodes, res)
    }

    /// Track-shift offsets `(piece, key, d)` for a hover preview already validated by `trial_check`,
    /// skipping S-curve room searches and `spread_clear` while keeping identical per-track shifts.
    pub fn spread_shifts_with_nodes(&self, nodes: &[u32], plats: &[(u32, u8, f64, u8)], plen: f64) -> (Vec<u32>, Vec<(u32, u8, f64)>) {
        if !plats.iter().any(|p| p.3 != 0) {
            return (nodes.to_vec(), vec![]);
        }
        let (all_nodes, all_plats) = self.expand_ghost(nodes, plats, plen);
        let mut out: Vec<(u32, u8, f64)> = vec![];
        let ok = self.for_each_group(&all_plats, None, |_, _, ls| {
            if hits_outside(&ls) {
                return Err(());
            }
            for ((l, corr), &d) in ls.lanes.iter().zip(&ls.corrs).zip(&ls.shift) {
                if d.abs() < 1e-6 {
                    continue;
                }
                for &(cp, ck, crev, _) in corr {
                    if !out.iter().any(|x| x.0 == cp && x.1 == ck) {
                        out.push((cp, ck, if l.turned ^ crev { -d } else { d }));
                    }
                }
            }
            Ok(())
        });
        (all_nodes, if ok.is_ok() { out } else { vec![] })
    }

    /// T-5170: derive pushes for an active subset `subset` of a stored spread cluster (`stored` on `members`),
    /// restricted to the stored cluster's pieces and never failing on later turnouts or clearances (so mixed-cluster
    /// and switched-off-partner pricing never drifts when unrelated track is drawn or constructed beside the cluster).
    fn stored_subset_pushes(&self, stored: &[Push], members: &[u32], subset: &[u32], built_only: bool) -> Vec<Push> {
        if stored.is_empty() || subset.is_empty() {
            return vec![];
        }
        let allowed = self.covered(stored, members, &[], false);
        let (nodes, plats) = gather_members(subset, |m| self.station_plats(m, false));
        let ask = SpreadAsk { node: subset[0], built_only, allowed: Some(&allowed), room: Room::Squeeze, ..Default::default() };
        self.spread_groups(&nodes, &plats, ask).map_or_else(|_| vec![], |(p, _)| p)
    }

    /// T-3979, T-5170: partition `plats` into parallel groups under `lanes_around`, compute each group's track pushes
    /// independently, and (under `Room::Others` / `Room::Own`) verify `spread_clear` passes.
    fn spread_groups(&self, nodes: &[u32], plats: &[SpreadPlatform], ask: SpreadAsk<'_>) -> Result<(Vec<Push>, Vec<u32>), Issue> {
        let mut out: Vec<Push> = vec![];
        let mut seamed: Vec<u32> = vec![];
        self.for_each_group(plats, ask.allowed, |e, mid, mut ls| {
            if let Some(before) = ask.before {
                self.spread_delta(&mut ls, before, ask.added);
            }
            out.extend(self.spread_group(e, mid, ls, nodes, ask, &mut seamed)?);
            Ok(())
        })?;
        seamed.sort_unstable();
        seamed.dedup();
        if !matches!(ask.room, Room::Squeeze) {
            let others: Vec<Push> = match ask.room {
                Room::Others(skip_clear) => {
                    let cluster: Vec<u32> = nodes.iter().map(|&m| self.spread_node(m)).collect();
                    self.spread_all()
                        .pushes
                        .iter()
                        .filter(|&&(owner, _)| !cluster.contains(&owner) && !seamed.contains(&owner) && !skip_clear.contains(&owner))
                        .map(|&(_, p)| p)
                        .collect()
                }
                Room::Own | Room::Squeeze => vec![],
            };
            if !self.spread_clear(&out, &others, ask.allowed) {
                return Err(Issue::NoRoomToSpread { node: ask.node });
            }
        }
        Ok((out, seamed))
    }

    fn spread_group(&self, e: u32, mid: f64, ls: LaneShifts, nodes: &[u32], ask: SpreadAsk<'_>, seamed: &mut Vec<u32>) -> Result<Vec<Push>, Issue> {
        let clamp_room = matches!(ask.room, Room::Squeeze);
        let none = Issue::NoRoomToSpread { node: ask.node };
        if !clamp_room && hits_outside(&ls) {
            return Err(none);
        }
        let LaneShifts { lanes, faces, shift, k, rel: [rel_lo, rel_hi], .. } = ls;
        let (planned, built_only, allowed) = (ask.planned, ask.built_only, ask.allowed);
        // each moved lane: its move, the speed over its platforms and the full S that speed asks for
        #[derive(Clone, Copy)]
        enum Return { Curve, Loose(f64), Open }
        struct Moved {
            d: f64,
            vt: f64,
            least: f64,
            span: [f64; 2],
            ls: [f64; 2],
            vs: [f64; 2],
            returns: [Return; 2],
            hold: [f64; 2],
            ways: [WayOut; 2],
            joint_clamped: [bool; 2],
        }
        let mut max_full = 0.0f64;
        let mut specs: Vec<Option<(f64, f64, f64)>> = vec![None; lanes.len()];
        for (i, (l, &d)) in lanes.iter().zip(&shift).enumerate() {
            if d.abs() >= 1e-6 {
                let (s0, s1) = if l.turned { (l.chain - rel_hi, l.chain - rel_lo) } else { (l.chain + rel_lo, l.chain + rel_hi) };
                let vt = self.spread_speed(l.piece, s0, s1);
                let full = geom::s_len(d.abs(), vt);
                max_full = max_full.max(full);
                specs[i] = Some((d, vt, full));
            }
        }
        // the station's own track and the pieces it runs on into, for a piece beside to stay beside (`room_out`)
        let reach = rel_hi.max(-rel_lo) + max_full + SPREAD_CLEAR_M;
        let own_way = std::cell::OnceCell::new();
        let mut leaving = parting::Leaving::default();
        struct LaneWalk<R, C> { i: usize, d: f64, vt: f64, full: f64, least: f64, span: [f64; 2], initial: [Approach; 2], reach: f64, room: R, choice: C }
        struct Approach { way: WayOut, stop: Stop, cap: f64, even: Option<usize>, extra: Option<(WayOut, Stop)>, joint_cap: Option<f64> }
        let mut walks = Vec::new();
        let mut moved: Vec<Option<Moved>> = (0..lanes.len()).map(|_| None).collect();
        for (i, (l, spec)) in lanes.iter().zip(&specs).enumerate() {
            let Some(&(d, vt, full)) = spec.as_ref() else { continue };
            let (p, c) = (l.piece, l.chain);
            // T-5089: on a neighbouring track pushed aside, if another station's platform overlaps our platform span
            // lengthwise (e.g. offset side-by-side stations or curved parallel pieces), keep the track uniformly shifted
            // across that overlapping platform too instead of starting an S through it
            let mut span = if l.turned { [c - rel_hi, c - rel_lo] } else { [c + rel_lo, c + rel_hi] };
            if faces[i].is_none() {
                for po in self.platforms_on(p, 0.0).into_iter().filter(|po| !nodes.contains(&po.node) && (!built_only || self.station_built(po.node))) {
                    let hm = self.platform_len(po.node) as f64 / 2.0;
                    let ap = self.anchor_of(po.node).map(|(ae, _)| ae);
                    for (_, plat) in self.node_platforms(po.node) {
                        if let Some(PlatformAt::On { piece: pp, key: pk, face, .. }) = plat.at() {
                            if ap == Some(pp) && po.key_on(pk) == Some(l.key) && (planned || !face_blueprint(face)) && po.mid - hm < span[1] - 1e-6 && po.mid + hm > span[0] + 1e-6 {
                                span[0] = span[0].min(po.mid - hm);
                                span[1] = span[1].max(po.mid + hm);
                            }
                        }
                    }
                }
            }
            // (T-5418: the span may run on across inline nodes, its S then starting on the piece it runs into)
            let (wins, whole) = self.corridor_span(p, (span[0] + span[1]) / 2.0, (span[1] - span[0]) / 2.0);
            let ramp = wins.iter().any(|w| geom::on_ramp(self.edge_vert(w.piece), w.from, w.to));
            if !full.is_finite() || (!clamp_room && (!whole || ramp)) {
                return Err(none);
            }
            let beside = if p == e || self.same_bundle(p, e) {
                None
            } else {
                let way = own_way.get_or_init(|| {
                    let mut v = vec![e];
                    let n_e = self.edge_recs[e as usize].recs().len();
                    for slot in 0..n_e {
                        for fwd in [false, true] {
                            v.extend(self.way_out(e, slot, mid, fwd, reach).main.legs.iter().skip(1).map(|g| g.piece));
                        }
                    }
                    v.sort_unstable();
                    v.dedup();
                    v
                });
                let (x, y, _) = geom::pos_at(self.edge_pieces(p), c);
                Some((&way[..], self.project(e, x, y).1, full + SPREAD_CLEAR_M))
            };
            let dp = if l.turned { -d } else { d };
            let station_reach = (full + geom::s_len(d.abs(), self.v_cap(p))).max(full + SPREAD_CLEAR_M);
            let room = move |side: usize, way: &Way| self.room_out(&way.legs, way.ended, nodes, beside, k, built_only, planned, (dp, side == 1));
            let least = geom::s_len(d.abs(), S_LEAST_V.min(vt));
            let choice = move |side, way: &Way, stop| self.seam_choice(way, stop, dp, side == 1, planned, full, least);
            let initial = [0, 1].map(|side| {
                let way = self.way_out(p, l.slot, span[side], side == 1, station_reach);
                let stop = room(side, &way.main);
                Approach { way, stop, cap: f64::INFINITY, even: None, extra: None, joint_cap: None }
            });
            walks.push(LaneWalk { i, d, vt, full, least, span, initial, reach: station_reach, room, choice });
        }
        let max_reach = walks.iter().map(|w| w.reach).fold(0.0, f64::max);
        let mut stationary = Vec::new();
        for (i, l) in lanes.iter().enumerate().filter(|(i, _)| specs[*i].is_none() && max_reach > 0.0) {
            let span = if l.turned { [l.chain - rel_hi, l.chain - rel_lo] } else { [l.chain + rel_lo, l.chain + rel_hi] };
            for (side, from) in span.into_iter().enumerate() {
                let way = self.way_out(l.piece, l.slot, from, side == 1, max_reach);
                let stop = self.room_out(&way.main.legs, way.main.ended, nodes, None, k, built_only, planned, (0.0, side == 1));
                stationary.push((i, side, way, stop, None));
            }
        }
        let mut claims = Vec::with_capacity(lanes.len() * 2);
        for lane in &mut walks {
            let dp = if lanes[lane.i].turned { -lane.d } else { lane.d };
            for (side, a) in lane.initial.iter_mut().enumerate() {
                claims.push(parting::WayClaim { lane: lane.i, side, dp, way: &mut a.way, stop: &mut a.stop, joint_cap: &mut a.joint_cap });
            }
        }
        for (i, side, way, stop, joint_cap) in &mut stationary {
            claims.push(parting::WayClaim { lane: *i, side: *side, dp: 0.0, way, stop, joint_cap });
        }
        self.resolve_joint_claims(&mut claims, &mut leaving);
        for lane in &mut walks {
            for (side, a) in lane.initial.iter_mut().enumerate() {
                a.cap = self.finish_branches(&mut a.way, &mut a.stop, allowed, |w| (lane.room)(side, w));
            }
        }

        let dir = |i: usize, side| if lanes[i].turned { 1 - side } else { side };
        let mut seams = [0, 1].map(|_| parting::Seams::new(&shift));
        for lane in &mut walks {
            for (side, a) in lane.initial.iter_mut().enumerate() {
                a.even = if a.joint_cap.is_some() { None } else { leaving.first_even(self, &a.way.main, a.stop, lane.full) };
                let ahead = if a.joint_cap.is_some() || a.even.is_some() { (parting::Ahead::Separate, false) } else { (lane.choice)(side, &a.way.main, a.stop) };
                seams[dir(lane.i, side)].record(lane.i, ahead, lane.reach);
            }
        }
        // Only a neighbour that needs to stay open can extend a short walk. Keep Leaving
        // and the original way unchanged unless the longer walk joins an open run.
        for lane in &mut walks {
            let l = lanes[lane.i];
            for (side, a) in lane.initial.iter_mut().enumerate() {
                if a.joint_cap.is_none() && a.even.is_none() && matches!(a.stop, Stop::Hard(f64::INFINITY)) {
                    a.extra = seams[dir(lane.i, side)].extend(lane.i, lane.reach, |limit| {
                        let (way, stop, _) = self.spread_walk(l.piece, l.slot, lane.span[side], side == 1, limit, allowed, |w| (lane.room)(side, w));
                        let ahead = (lane.choice)(side, &way.main, stop);
                        (way, stop, ahead)
                    });
                }
            }
        }
        for seam in &mut seams { seam.decide(); }

        for LaneWalk { i, d, vt, full, least, span, initial, .. } in walks {
            let (mut ls, mut vs) = ([full; 2], [vt; 2]);
            let (mut returns, mut hold, mut joint_clamped) = ([Return::Curve; 2], [0.0; 2], [false; 2]);
            let mut ways: [WayOut; 2] = Default::default();
            for (side, Approach { way, stop, cap, even, extra, joint_cap }) in initial.into_iter().enumerate() {
                let open = joint_cap.is_none() && seams[dir(i, side)].open(i);
                let (mut way, stop) = extra.filter(|_| open).unwrap_or((way, stop));
                let fit_room = |room: f64| parting::fit_room(room, d, vt, full, least, clamp_room).ok_or_else(|| none.clone());
                if let Some(first) = even {
                    let dp = if lanes[i].turned { -d } else { d };
                    let profile = |start: f64, stop: Stop| parting::even_profile(start, stop, d, vt, full, least, clamp_room).ok_or_else(|| none.clone());
                    let end = self.even_stop(&mut way, first, allowed, full, nodes, dp, side == 1, profile)?;
                    (hold[side], ls[side], vs[side]) = profile(0.0, end)?;
                    if matches!(end, Stop::Loose(_)) { returns[side] = Return::Open; }
                    ways[side] = way;
                    continue;
                }
                match stop {
                    Stop::Hard(dist) => (ls[side], vs[side]) = fit_room((dist - SPREAD_CLEAR_M).min(cap).min(full))?,
                    Stop::Loose(end) if !open => {
                        returns[side] = Return::Loose(end);
                        (ls[side], vs[side]) = fit_room((end - SPREAD_CLEAR_M).min(full))?;
                    }
                    Stop::Station { dist, .. } if !open => (ls[side], vs[side]) = fit_room((dist - SPREAD_CLEAR_M).min(full))?,
                    Stop::Loose(_) | Stop::Station { .. } => {
                        returns[side] = Return::Open;
                        ls[side] = 0.0;
                        hold[side] = if let Stop::Station { dist, node, .. } = stop {
                            seamed.push(self.spread_node(node));
                            dist / 2.0
                        } else { stop.dist() };
                    }
                }
                if let Some(len) = joint_cap.filter(|&at| at < ls[side]) {
                    ls[side] = len;
                    vs[side] = if len > 0.0 { geom::s_speed(len, d.abs()).min(vt) } else { vt };
                    joint_clamped[side] = true;
                }
                ways[side] = way;
            }
            moved[i] = Some(Moved { d, vt, least, span, ls, vs, returns, hold, ways, joint_clamped });
        }
        // T-5088: an inner track pushed the same way as an outer neighbour must return at least as soon as the outer
        // track, so a shortened S on the outer track (e.g. for another station ahead) never lets the inner track cross it
        for direction in 0..2 {
            for positive in [true, false] {
                let order = parting::inward(&shift, positive).map(|i| (i, dir(i, direction)));
                let base = |m: &Moved, i: usize, side: usize| if side == 1 { m.span[1] - lanes[i].chain } else { lanes[i].chain - m.span[0] };
                // Closing a loose outer rail alongside a held inner rail would squeeze their gap.
                let mut held = f64::NEG_INFINITY;
                for (i, side) in order.clone().rev() {
                    let m = moved[i].as_mut().unwrap();
                    let start = base(m, i, side);
                    if let Return::Loose(end) = m.returns[side] {
                        if start + end <= held + 1e-6 {
                            m.returns[side] = Return::Open;
                            m.hold[side] = end;
                            m.ls[side] = 0.0;
                            m.vs[side] = m.vt;
                        }
                    }
                    held = held.max(start + m.hold[side]);
                }
                let (mut cap, mut cap_soft) = (f64::INFINITY, false);
                for (i, side) in order {
                    let m = moved[i].as_mut().unwrap();
                    if matches!(m.returns[side], Return::Open) { continue; }
                    let ext = base(m, i, side) + m.hold[side];
                    if ext + m.ls[side] > cap {
                        let need = cap - ext;
                        if need < m.least - 1e-9 && !clamp_room && !cap_soft { return Err(none); }
                        let length = need.max(0.0);
                        m.ls[side] = length;
                        m.vs[side] = if length > 0.0 { geom::s_speed(length, m.d.abs()).min(m.vt) } else { m.vt };
                    } else {
                        cap_soft = m.joint_clamped[side];
                    }
                    cap = ext + m.ls[side];
                }
            }
        }
        let mut out = vec![];
        let mut written = std::collections::HashSet::new();
        for (l, m) in lanes.iter().zip(&moved) {
            let Some(m) = m.as_ref() else { continue };
            let d = if l.turned { -m.d } else { m.d };
            let s = [m.span[0] - m.hold[0], m.span[1] + m.hold[1]];
            let push = Push { piece: l.piece, key: l.key, s, d, l: m.ls, v: m.vs };
            out.push(push);
            for (side, way) in m.ways.iter().enumerate() {
                for (arm, skip) in std::iter::once((&way.main, 1)).chain(way.branches.iter().filter(|b| b.admitted).map(|b| (b, 0))) {
                    let mut p = push;
                    let (hold, length, speed) = arm.profile.unwrap_or((m.hold[side], m.ls[side], m.vs[side]));
                    p.s[side] = m.span[side] + if side == 1 { hold } else { -hold };
                    p.l[side] = length;
                    p.v[side] = speed;
                    for g in self.pushed_legs(&arm.legs, hold + length, skip) {
                        if written.insert((g.piece, g.slot, g.fwd)) {
                            out.push(self.on_leg(p, g, side, m.span[side]));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// T-5088: whether every moved track of `pushes` keeps clearance from every other track in the network (at the same
    /// level, with `others` applied as existing spreads), never moving closer into or crossing a neighbour along the
    /// platforms or either S. Crossing tracks on one level are not neighbours (R87): the moved tracks cross them flat,
    /// and only a crossing at the platforms refuses (`PlatformCrossing`). When `allowed` is `Some`, unpushed tracks on
    /// pieces outside `allowed` are skipped (so S-only refreshes do not fail against parallel track drawn after the
    /// spread was stored).
    fn spread_clear(&self, pushes: &[Push], others: &[Push], allowed: Option<&Covered>) -> bool {
        if pushes.is_empty() { return true; }
        let siblings = self.spread_siblings(pushes);
        let reach = |e: u32| {
            let shift = pushes.iter().chain(others).filter(|q| q.piece == e).map(|q| q.d.abs()).fold(0.0, f64::max);
            self.edge_recs[e as usize].reach_m() + shift
        };
        // R87: flat crossings of pushed pieces as `(other_piece, s_on_other, 1 / sin(angle))` for per-sample bands.
        let mut flat_cross: Vec<(u32, f64, f64)> = vec![];
        for c in self.crossings.iter().filter(|c| matches!(c.kind, CrossKind::Flat(_)) && c.e1 != c.e2) {
            let (p1, p2) = (pushes.iter().any(|p| p.piece == c.e1), pushes.iter().any(|p| p.piece == c.e2));
            if !(p1 || p2) { continue; }
            let sin_a = (geom::pos_at(self.edge_pieces(c.e1), c.s1).2 - geom::pos_at(self.edge_pieces(c.e2), c.s2).2).sin().abs();
            let inv_sin = if sin_a > 1e-6 { 1.0 / sin_a } else { f64::INFINITY };
            if p1 { flat_cross.push((c.e2, c.s2, inv_sin)); }
            if p2 { flat_cross.push((c.e1, c.s1, inv_sin)); }
        }
        for p in pushes {
            let ep = p.piece;
            let len = self.edge_len[ep as usize];
            let (s_lo, s_hi) = ((p.s[0] - p.l[0]).max(0.0), (p.s[1] + p.l[1]).min(len));
            if s_hi <= s_lo { continue; }
            let recs_p = self.edge_recs[ep as usize].recs();
            if !recs_p.iter().any(|r| r.key == p.key) { continue; }
            let n_p = recs_p.len();
            let steps = ((s_hi - s_lo) / CLEAR_STEP_M).ceil().max(1.0) as usize;
            let ep_pcs = self.edge_pieces(ep);
            let mut samples: Vec<(f64, f64, f64, f64, f64)> = Vec::with_capacity(steps + 1);
            let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut k_max = 1.0f64;
            for i in 0..=steps {
                let s = s_lo + (s_hi - s_lo) * i as f64 / steps as f64;
                let (x, y, th) = geom::pos_at(ep_pcs, s);
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                let k = self.k_at(y);
                k_max = k_max.max(k);
                samples.push((s, x, y, th, k));
            }
            let moved = reach(ep) + p.d.abs();
            let pad_for = |width: f64| (moved + width + TRACK_PITCH_M + 10.0) * k_max;
            let pad = pad_for(outer_offset_at(MAX_TRACKS, TRACK_PITCH_MAX_M));
            let bbox = [x0 - pad, y0 - pad, x1 + pad, y1 + pad];
            let cand = self.grid.in_box(bbox).unwrap_or_else(|| (0..self.edge_count() as u32).collect());
            let near: Vec<(u32, f64, Vec<&Push>, Vec<&Push>)> = cand
                .into_iter()
                .filter(|&f| self.edge_ok(f) && !self.is_crossover_single(f) && (f != ep || n_p > 1 || others.iter().any(|q| q.piece == f)))
                .filter(|&f| ep == f || !siblings(ep, f))
                .filter_map(|f| {
                    let width = reach(f);
                    let margin = pad_for(width);
                    let [l, b, r, t] = self.edge_pieces(f).iter().map(geom::Piece::bbox).reduce(|a, b| {
                        [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
                    })?;
                    // Grid neighbours can lie across the antimeridian.
                    let dx = super::frame::wrap_dx((l + r - x0 - x1) * 0.5).abs();
                    if b > y1 + margin || t < y0 - margin || dx > (r - l + x1 - x0) * 0.5 + margin {
                        return None;
                    }
                    let own_f: Vec<&Push> = pushes.iter().filter(|q| q.piece == f).collect();
                    let oth_f: Vec<&Push> = others.iter().filter(|q| q.piece == f).collect();
                    Some((f, width + TRACK_PITCH_M, own_f, oth_f))
                })
                .collect();
            if near.is_empty() { continue; }
            let oth_ep: Vec<&Push> = others.iter().filter(|q| q.piece == ep && q.key == p.key).collect();
            let (ea, eb) = (self.edge_a[ep as usize], self.edge_b[ep as usize]);
            for &(s, px, py, th0, k) in &samples {
                let dp = push_at(p, s, len);
                if dp.abs() < 1e-3 { continue; }
                let base_p = self.track_laid_at(ep, p.key, s);
                let dp_other: f64 = oth_ep.iter().map(|q| push_at(q, s, len)).sum();
                let (nx, ny) = (-th0.sin(), th0.cos());
                let pb = (px + (base_p + dp_other) * k * nx, py + (base_p + dp_other) * k * ny);
                let pa = (px + (base_p + dp_other + dp) * k * nx, py + (base_p + dp_other + dp) * k * ny);
                let (mx, my) = ((pb.0 + pa.0) * 0.5, (pb.1 + pa.1) * 0.5);
                let mut z0_cache: Option<f64> = None;
                for (f, max_f, own_f, oth_f) in &near {
                    let f = *f;
                    if f == ep {
                        // Same piece: tracks share the normal at chainage `s` (exact on straights and circular arcs).
                        let p0 = base_p + dp_other;
                        let p1 = p0 + dp;
                        for rf in recs_p {
                            if rf.key == p.key { continue; }
                            let base_f = self.track_laid_at(ep, rf.key, s);
                            let dq_own: f64 = own_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, s, len)).sum();
                            let dq_other: f64 = oth_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, s, len)).sum();
                            let a0 = p0 - (base_f + dq_other);
                            let a1 = p1 - (base_f + dq_other + dq_own);
                            let dist0 = a0.abs();
                            let dist_min = if a0 * a1 <= 0.0 { 0.0 } else { dist0.min(a1.abs()) };
                            let same_way = dq_own.abs() > 1e-6 && dp * dq_own > 0.0;
                            let clear = if same_way { CLEAR_SAME_M } else { CLEAR_OTHER_M };
                            if dist_min < clear && dist_min < dist0 - 0.05 { return false; }
                        }
                        continue;
                    }
                    let (sf, dist_mid) = self.project(f, mx, my);
                    if dist_mid > (dp.abs() * 0.5 + *max_f + 2.0) * k { continue; }
                    if flat_cross.iter().any(|&(cf, csf, inv_sin)| cf == f && (sf - csf).abs() <= (moved + *max_f) * inv_sin) { continue; }
                    let lf = self.edge_len[f as usize];
                    let (fa, fb) = (self.edge_a[f as usize], self.edge_b[f as usize]);
                    if fa == ea || fa == eb || fb == ea || fb == eb { continue; }
                    let z0 = *z0_cache.get_or_insert_with(|| geom::height_at(self.edge_vert(ep), s));
                    let zf = geom::height_at(self.edge_vert(f), sf);
                    if (zf - z0).abs() >= LEVEL_H - 1e-6 { continue; }
                    let (fx, fy, fth) = geom::pos_at(self.edge_pieces(f), sf);
                    let (fnx, fny) = (-fth.sin(), fth.cos());
                    let recs_f = self.edge_recs[f as usize].recs();
                    for rf in recs_f {
                        let base_f = self.track_laid_at(f, rf.key, sf);
                        let dq_own: f64 = own_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, sf, lf)).sum();
                        let dq_other: f64 = oth_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, sf, lf)).sum();
                        if allowed.is_some_and(|a| !a.has_piece(f)) && own_f.is_empty() && dq_other.abs() < 1e-6 {
                            continue;
                        }
                        let qb = (fx + (base_f + dq_other) * k * fnx, fy + (base_f + dq_other) * k * fny);
                        let qa = (fx + (base_f + dq_other + dq_own) * k * fnx, fy + (base_f + dq_other + dq_own) * k * fny);
                        let d0 = (super::frame::wrap_dx(pb.0 - qb.0), pb.1 - qb.1);
                        let d1 = (super::frame::wrap_dx(pa.0 - qa.0), pa.1 - qa.1);
                        let dist0 = d0.0.hypot(d0.1) / k;
                        let v = (d1.0 - d0.0, d1.1 - d0.1);
                        let vv = v.0 * v.0 + v.1 * v.1;
                        let t = if vv > 1e-12 { (-(d0.0 * v.0 + d0.1 * v.1) / vv).clamp(0.0, 1.0) } else { 0.0 };
                        let dist_min = (d0.0 + t * v.0).hypot(d0.1 + t * v.1) / k;
                        let same_way = dq_own.abs() > 1e-6 && ((th0 - fth).cos() * dp * dq_own > 0.0);
                        let clear = if same_way { CLEAR_SAME_M } else { CLEAR_OTHER_M };
                        if dist_min < clear && dist_min < dist0 - 0.05 {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// T-4940, T-5089: what first limits a moved track's way out from its platforms along `way`: where the way stops
    /// (`ended`: a loose end or a junction/non-plain joint), a platform of a station not of `own` (at a node, or an anchor
    /// on this track inside a piece), a ramp, or (`beside`: the station's track and the pieces it runs on into, and the
    /// track's distance from it at the platforms) where the piece beside parts from the station's track by more than
    /// `LANE_PARALLEL_M` (a branch). `Stop::Hard(INFINITY)` where nothing is in the way.
    #[allow(clippy::too_many_arguments)]
    fn room_out(&self, way: &[Leg], ended: bool, own: &[u32], beside: Option<(&[u32], f64, f64)>, k: f64, built_only: bool, planned: bool, shift: (f64, bool)) -> Stop {
        let mut hard = f64::INFINITY;
        let mut soft = Stop::Hard(f64::INFINITY);
        if ended {
            if let Some(g) = way.last() {
                let d_end = g.at + g.len;
                let here = (g.piece, g.fwd as usize, g.slot);
                if self.is_loose_end(here.0, here.1, here.2) || self.joined_ends(here.0, here.1, here.2).into_iter().any(|x| self.holds_own_shift(here, x)) {
                    soft = Stop::Loose(d_end);
                } else {
                    hard = hard.min(d_end);
                }
            }
        }
        for g in way {
            let (lo, hi) = g.span();
            // (where a stretch from `a` to `b` overlapping the way's part of the piece starts, along the way)
            let first = |a: f64, b: f64| g.along(if g.fwd { a.max(lo) } else { b.min(hi) });
            // a station at the node ahead stands its platform back along the piece
            let n = self.end_node(g.piece, g.fwd as u32);
            if self.platform_len(n) > 0 && !own.contains(&n) {
                let (len, r) = (self.edge_len[g.piece as usize], self.platform_reach(n));
                let (a, b) = if g.fwd { (len - r, len) } else { (0.0, r) };
                if b > lo && a < hi {
                    hard = hard.min(first(a, b));
                }
            }
            for w in self.edge_vert(g.piece).windows(2) {
                if w[0][1] != w[1][1] && w[1][0] > lo + 1e-6 && w[0][0] < hi - 1e-6 {
                    hard = hard.min(first(w[0][0], w[1][0]));
                }
            }
            // another station's platform or active push on this track (one beside the platforms, as a pair's on an old
            // quad, moves with them; one on other tracks of the piece that doesn't push this track is not in the way)
            let key = self.edge_recs[g.piece as usize].recs()[g.slot].key;
            let spreads = self.spread_all();
            for po in self.platforms_on(g.piece, 0.0).into_iter().filter(|po| !own.contains(&po.node) && (!built_only || self.station_built(po.node))) {
                let h = self.platform_len(po.node) as f64 / 2.0;
                if !(po.mid + h > lo + 1e-6 && po.mid - h < hi - 1e-6) {
                    continue;
                }
                let ap = self.anchor_of(po.node).map(|(ae, _)| ae);
                let has_plat = self.node_platforms(po.node).into_iter().any(|(_, p)| {
                    matches!(p.at(), Some(PlatformAt::On { piece: pp, key: k, face, .. }) if ap == Some(pp) && po.key_on(k) == Some(key) && (planned || !face_blueprint(face)))
                });
                let (owner, dp_g) = (self.spread_node(po.node), g.signed(shift.0, shift.1));
                let has_push = spreads.pieces.contains(&g.piece)
                    && spreads.on(g.piece).iter().any(|&i| spreads.pushes[i].0 == owner && spreads.pushes[i].1.key == key && (spreads.pushes[i].1.d - dp_g).abs() < parting::EVEN_M);
                if has_plat || has_push {
                    let d_st = first(po.mid - h, po.mid + h);
                    if d_st < soft.dist() {
                        soft = Stop::Station { dist: d_st, node: po.node, piece: g.piece, key, span: [po.mid - h, po.mid + h] };
                    }
                }
            }
            if let Some((pieces, gap, max_w)) = beside {
                let bound = hard.min(soft.dist()).min(max_w);
                let steps = (g.len / BESIDE_STEP_M).ceil().max(1.0);
                for i in 0..=steps as usize {
                    let w = g.at + g.len * i as f64 / steps;
                    if w >= bound {
                        break;
                    }
                    let (x, y, _) = geom::pos_at(self.edge_pieces(g.piece), g.chain(w).clamp(0.0, self.edge_len[g.piece as usize]));
                    let dist = pieces.iter().map(|&q| self.project(q, x, y).1).fold(f64::INFINITY, f64::min);
                    if (dist - gap).abs() > LANE_PARALLEL_M * k {
                        hard = hard.min(w);
                        break;
                    }
                }
            }
        }
        if hard <= soft.dist() + 1e-6 {
            Stop::Hard(hard)
        } else {
            soft
        }
    }

    /// T-3976: the speed an S of piece `e` is laid for beside platforms over chainage `s0` to `s1`, m/s: the least of
    /// the piece's limits there (its kind's and the player's caps, its curves), as fast as its trains may run past them.
    fn spread_speed(&self, e: u32, s0: f64, s1: f64) -> f64 {
        let cap = self.v_cap(e);
        self.edge_limits(e, cap).iter().filter(|l| l.s1 > s0 && l.s0 < s1).map(|l| l.v).fold(cap, f64::min)
    }

    /// T-5170: auto-compute and store spreads once on load for older saves written without `LSS1`.
    pub fn init_legacy_spreads(&mut self) {
        let mut done: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut computed: Vec<(u32, Vec<Push>)> = vec![];
        for n in 0..self.node_count() as u32 {
            if done.contains(&n) || !self.node_ok(n) || self.spread_node(n) != n || !self.station_faced(n) {
                continue;
            }
            let (cluster, res, _) = self.compute_station_spread(n, SpreadAsk { room: Room::Own, ..Default::default() });
            let leader = cluster.first().copied().unwrap_or(n);
            if leader != n {
                continue;
            }
            if let Ok(pushes) = res {
                if !pushes.is_empty() {
                    computed.push((leader, pushes));
                }
                for &m in &cluster {
                    done.insert(m);
                }
            }
        }
        for (leader, pushes) in computed {
            if let Some(st) = self.station_mut(leader) {
                st.spread = pushes;
            }
        }
        self.spreads_known = true;
        *self.spread_index.get_mut() = None;
    }

    /// T-4828, T-5170: flat index over every station's stored spread (`Station::spread`), built lazily in O(pushes).
    pub fn spread_all(&self) -> std::sync::Arc<Spreads> {
        if let Some(s) = self.spread_index.borrow().as_ref() {
            return s.clone();
        }
        #[cfg(test)]
        crate::track::scans::note(crate::track::scans::Scan::SpreadAll);
        let mut out = Spreads::default();
        for st in self.stations.iter().flatten() {
            if st.spread.is_empty() {
                continue;
            }
            let Some(&leader) = st.nodes.first() else { continue };
            if !self.node_ok(leader) {
                continue;
            }
            let mut first_piece: Option<u32> = None;
            let mut multi_piece = false;
            for &p in &st.spread {
                if !self.edge_ok(p.piece) || self.edge_recs[p.piece as usize].slot_of(p.key).is_none() {
                    continue;
                }
                match first_piece {
                    None => first_piece = Some(p.piece),
                    Some(fp) if fp != p.piece => multi_piece = true,
                    _ => {}
                }
                out.pieces.insert(p.piece);
                let len = self.edge_len[p.piece as usize];
                for (a, b, v) in [(p.s[0] - p.l[0], p.s[0], p.v[0]), (p.s[1], p.s[1] + p.l[1], p.v[1])] {
                    let (a, b) = (a.max(0.0), b.min(len));
                    if b > a {
                        out.slow.entry((p.piece, p.key)).or_default().push((a, b, v));
                    }
                }
                out.by_piece.entry(p.piece).or_default().push(out.pushes.len());
                out.pushes.push((leader, p));
            }
            if multi_piece {
                out.multi_piece_owners.push(leader);
            }
        }
        let s = std::sync::Arc::new(out);
        *self.spread_index.borrow_mut() = Some(s.clone());
        s
    }

    /// T-4940: the speed limits of track `key` of piece `e` from its a end, capped at `cap`: the piece's (`edge_limits`),
    /// held to the speed of each S a station's spread lays on that track (`Spreads::slow`), so trains on the other tracks
    /// run as before.
    pub fn track_limits(&self, e: u32, key: u8, cap: f64) -> Vec<geom::Limit> {
        let lims = self.edge_limits(e, cap);
        let spreads = self.spread_all();
        match spreads.slow.get(&(e, key)) {
            Some(slow) => geom::cap_limits(&lims, slow),
            None => lims,
        }
    }

    /// T-3976: the stop node station `n` (any of its stop nodes) counts its spread and its price at: its station's first.
    pub fn spread_node(&self, n: u32) -> u32 {
        self.station_of(n).and_then(|s| self.station_nodes(s).first().copied()).unwrap_or(n)
    }

    /// T-3976: whether any platform of station `n` (any of its stop nodes) has a laid or planned face side: no other station has a spread.
    pub fn station_faced(&self, n: u32) -> bool {
        self.station_faces_any(n, |f| (f & FACE_SIDES) != 0 || face_plan(f) != 0)
    }

    /// T-4829: whether any platform of station `n` (any of its stop nodes) has sides held until Construct (`face_plan`).
    pub fn station_planned(&self, n: u32) -> bool {
        self.station_faces_any(n, |f| face_plan(f) != 0)
    }

    fn station_faces_any(&self, n: u32, hit: impl Fn(u16) -> bool) -> bool {
        let any = |m: u32| self.node_platforms(m).any(|(_, p)| matches!(p.at(), Some(PlatformAt::On { face, .. }) if hit(face)));
        match self.station_of(n) {
            Some(s) => self.station_nodes(s).iter().any(|&m| any(m)),
            None => any(n),
        }
    }

    pub(crate) fn store_split(&self, n: u32) -> (f64, f64) {
        let (owner, members) = self.stored_spread_group(n);
        let stored = self.live_stored_spread(owner);
        if members.len() <= 1 {
            return self.pushes_price(&stored);
        }
        let built_m: Vec<u32> = members.iter().copied().filter(|&m| self.station_built(m)).collect();
        let bp_m: Vec<u32> = members.iter().copied().filter(|&m| !self.station_built(m) && !self.station_off(m)).collect();
        let has_off = built_m.len() + bp_m.len() < members.len();
        if built_m.is_empty() {
            if bp_m.first() != Some(&n) {
                return (0.0, 0.0);
            }
            return if !has_off { self.pushes_price(&stored) } else { self.pushes_price(&self.stored_subset_pushes(&stored, &members, &bp_m, true)) };
        }
        if bp_m.is_empty() {
            if built_m.first() != Some(&n) {
                return (0.0, 0.0);
            }
            return if !has_off { self.pushes_price(&stored) } else { self.pushes_price(&self.stored_subset_pushes(&stored, &members, &built_m, true)) };
        }
        if built_m.first() == Some(&n) {
            self.pushes_price(&self.stored_subset_pushes(&stored, &members, &built_m, true))
        } else if bp_m.first() == Some(&n) {
            let b_all = self.pushes_price(&self.stored_subset_pushes(&stored, &members, &built_m, true)).0;
            let f_all = if !has_off {
                self.pushes_price(&stored).0
            } else {
                let mut active = built_m;
                active.extend(bp_m);
                active.sort_unstable();
                self.pushes_price(&self.stored_subset_pushes(&stored, &members, &active, true)).0
            };
            ((f_all - b_all).max(0.0), 0.0)
        } else {
            (0.0, 0.0)
        }
    }

    /// Active and switched-off members of `n`'s held group, closed over stored groups and planned side-by-side partners.
    pub(crate) fn held_members(&self, n: u32, widen: Option<(u32, u8)>) -> (Vec<u32>, Vec<u32>) {
        let mut all_m = self.stored_spread_group(n).1;
        loop {
            let prev = all_m.len();
            let (nodes, plats) = gather_members(&all_m, |m| self.station_plats_with(m, true, (m == n).then_some(widen).flatten(), None));
            let (_, _, expanded) = self.expand_cluster(&nodes, plats, true, None);
            for m in expanded {
                if !all_m.contains(&m) {
                    all_m.extend(self.stored_spread_group(m).1);
                }
            }
            all_m.sort_unstable();
            all_m.dedup();
            if all_m.len() == prev {
                break;
            }
        }
        let (off, active): (Vec<u32>, Vec<u32>) = all_m.into_iter().partition(|&m| !self.station_built(m) && self.station_off(m));
        (active, off)
    }

    fn held_price(&self, active: &[u32], off: &[u32], n: u32, widen: Option<(u32, u8)>) -> Option<f64> {
        if active.is_empty() {
            return Some(0.0);
        }
        let pushes = self.planned_spread_with(n, Some(active), off, widen).1.ok()?;
        Some(self.pushes_price(&pushes).0)
    }

    /// Active members and full planned spread price (US$M) for a built station with held sides (or a hovered edge add).
    pub(crate) fn held_group(&self, n: u32, widen: Option<(u32, u8)>) -> Option<(Vec<u32>, f64)> {
        let (active, off) = self.held_members(n, widen);
        let full = self.held_price(&active, &off, n, widen)?;
        Some((active, full))
    }

    /// Only moved tracks contribute to (all, built) in US$M. The piece already paid for road crossings.
    /// The quote is all after Construct minus built now. A group with held platform sides is priced once by
    /// `held_group`, with the first built held station carrying the extra over its partners' store prices and
    /// never refunding its own laid spread.
    pub fn spread_split(&self, n: u32) -> (f64, f64) {
        if !self.station_faced(n) || self.spread_node(n) != n {
            return (0.0, 0.0);
        }
        let own = self.store_split(n);
        if !self.station_built(n) || !self.station_planned(n) {
            return own;
        }
        let (members, off) = self.held_members(n, None);
        if members.iter().copied().find(|&m| self.station_built(m) && self.station_planned(m)) != Some(n) {
            return own;
        }
        let Some(full) = self.held_price(&members, &off, n, None) else {
            return (own.1, own.1);
        };
        let others: f64 = members.iter().copied().filter(|&m| m != n).map(|m| self.store_split(m).0).sum();
        ((full - others).max(own.1), own.1)
    }

    /// `spread_split` of the moved tracks `pushes`.
    pub(crate) fn pushes_price(&self, pushes: &[Push]) -> (f64, f64) {
        let mut pieces: Vec<(u32, [(f64, f64); 2])> = Vec::new();
        for p in pushes {
            let i = p.piece as usize;
            if !self.edge_built[i] && self.edge_off[i] {
                continue;
            }
            // (T-4940: the part on this piece, where the S runs on past its end)
            let on = (p.s[1] + p.l[1]).min(self.edge_len[i]) - (p.s[0] - p.l[0]).max(0.0);
            if on <= 0.0 {
                continue;
            }
            let fraction = on / self.edge_len[i].max(1.0);
            let idx = pieces.iter().position(|&(e, _)| e == p.piece).unwrap_or_else(|| {
                pieces.push((p.piece, [(0.0, 0.0); 2]));
                pieces.len() - 1
            });
            let [all, built] = &mut pieces[idx].1;
            let add = |(longest, total): &mut (f64, f64)| {
                *longest = longest.max(fraction);
                *total += fraction;
            };
            add(all);
            if self.edge_built[i] && !self.edge_recs[i].recs().iter().any(|r| r.key == p.key && r.planned) {
                add(built);
            }
        }
        let (mut all, mut built) = (0.0, 0.0);
        for (e, lengths) in pieces {
            let i = e as usize;
            let double = cost::track_cost_s(self.edge_len[i], self.edge_vert(e), self.edge_water(e), self.edge_terrain(e), 1.0, self.edge_kind[i]);
            let [full, laid] = lengths.map(|(longest, total)| double * cost::tracks_share_by_len(longest, total));
            all += full;
            built += laid;
        }
        (all, built)
    }

    /// T-3976: `spread_split`'s `all`: the price of station `n`'s whole spread.
    pub fn spread_price(&self, n: u32) -> f64 {
        self.spread_split(n).0
    }

    /// T-4998: the additional spread price (US$M) Construct will charge if the platform on `(piece, key)` of built
    /// station `n` gets both sides (`FACE_SIDES`). 0 if `n` is not built, adding the edge moves no more track, or
    /// there is no room.
    pub fn edge_add_price(&self, n: u32, piece: u32, key: u8) -> f64 {
        if !self.station_built(n) {
            return 0.0;
        }
        let sn = self.spread_node(n);
        if !self.station_plats(sn, true).1.iter().any(|p| p.0 == piece && p.1 == key && p.4 != FACE_SIDES as u8) {
            return 0.0;
        }
        let Some((members, full)) = self.held_group(sn, Some((piece, key))) else {
            return 0.0;
        };
        let before: f64 = members.iter().map(|&m| self.spread_split(m).0).sum();
        (full - before).max(0.0)
    }

    /// The way trains head where they run right in the station panel's picture (the station's heading or its reverse,
    /// whichever is east or north by the nearest of the four compass words).
    pub(crate) fn picture_right(h: f64) -> f64 {
        let a = h.rem_euclid(2.0 * std::f64::consts::PI);
        if a < 0.75 * std::f64::consts::PI || a >= 1.75 * std::f64::consts::PI {
            a
        } else {
            (a + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI)
        }
    }

    /// T-3977: the picture's up is the left of `piece` at `mid` (looking a to b) where the piece runs the picture's way.
    pub(crate) fn up_is_piece_left(&self, piece: u32, mid: f64, right: f64) -> bool {
        let th = geom::pos_at(self.edge_pieces(piece), mid.clamp(0.0, self.edge_len[piece as usize])).2;
        (th - right).cos() > 0.0
    }

    /// T-5024: the side a platform from before faces (`face & FACE_SIDES == 0`) is drawn on in the picture (above the
    /// upper half's tracks, below the lower half's), as a left or right of the piece.
    pub(crate) fn drawn_face(&self, piece: u32, key: u8, mid: f64, right: f64) -> Option<u16> {
        if !self.edge_ok(piece) {
            return None;
        }
        let recs = &self.edge_recs[piece as usize];
        let n = recs.recs().len();
        let slot = recs.slot_of(key)? as usize;
        let up_is_left = self.up_is_piece_left(piece, mid, right);
        let row_i = if up_is_left { slot } else { n - 1 - slot };
        let drawn_up = 2 * row_i < n;
        Some(if drawn_up == up_is_left { FACE_LEFT } else { FACE_RIGHT })
    }

    /// T-5024: whether `node` is a single-track anchor with both platforms on its one track (a drawn passing loop).
    pub(crate) fn is_looped_single(&self, node: u32, piece: u32, key: u8) -> bool {
        self.edge_ok(piece)
            && self.edge_recs[piece as usize].recs().len() == 1
            && self.node_platforms(node).filter(|(_, q)| matches!(q.at(), Some(PlatformAt::On { piece: pe, key: pk, .. }) if pe == piece && pk == key)).count() > 1
    }
}
