//! Each platform strip adds its width to the track pitch. Its S curves follow connected tracks and slow
//! where room is short. Storing pushes in `Station::spread` (LSS1) keeps unrelated edits from moving rails.

use super::corridor::{Through, LANE_GAP_M};
use super::*;
use crate::track::tracks::{LineOff, TrackRec, MAX_TRACKS};
use crate::track::world::{Op, TrackRemap};

mod held;
pub(crate) use held::{HeldMoved, HeldSpreads, Reads, Shown};
mod lanes;
mod layout;
pub(crate) use layout::Sides;
pub(crate) use lanes::platform_gap_need;
mod parting;
mod push;
pub use push::{push_at, Push};
mod readers;
mod turns;
pub(crate) use turns::{Had, Turns};
use turns::Group;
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
    fn has_piece(&self, piece: u32) -> bool { self.0.binary_search_by_key(&piece, |&(e, _)| e).is_ok() }
    fn has_track(&self, piece: u32, key: u8) -> bool { self.0.binary_search(&(piece, key)).is_ok() }
    pub(crate) fn follow_cut(&mut self, cut: &crate::track::world::TrackRemap) {
        let crate::track::world::TrackRemap::Split { edge, new_edge, .. } = *cut else { return };
        let add: Vec<_> = self.0.iter().filter(|&&(e, _)| e == edge).map(|&(_, k)| (new_edge, k)).collect();
        if !add.is_empty() { self.0.extend(add); self.0.sort_unstable(); self.0.dedup(); }
    }
}

/// Scope of a spread solve: optional track restriction (`allowed`) and built crossovers (`gone`)
/// that constructing its blueprint stations will remove.
#[derive(Clone, Copy, Default)]
pub(super) struct SpreadScope<'a> { pub(super) allowed: Option<&'a Covered>, pub(super) gone: &'a [u32] }

#[derive(Clone, Copy)]
pub(crate) enum Room<'a> {
    Others(&'a [u32]),
    Own,
    Squeeze,
}

#[derive(Clone)]
pub(crate) struct Before { by_owner: Vec<(u32, Vec<Push>)>, plats: Vec<SpreadPlatform> }

impl Before {
    pub(crate) fn pushes(&self) -> impl Iterator<Item = &Push> { self.by_owner.iter().flat_map(|(_, ps)| ps.iter()) }
    pub(super) fn has_pushes(&self) -> bool { self.by_owner.iter().any(|(_, ps)| !ps.is_empty()) }
    pub(super) fn all_pushes(&self) -> Vec<Push> { self.pushes().copied().collect() }

    pub(crate) fn combined<'a>(mut groups: impl Iterator<Item = &'a Self>) -> Option<std::borrow::Cow<'a, Self>> {
        let mut all = std::borrow::Cow::Borrowed(groups.next()?);
        for group in groups {
            let m = all.to_mut();
            for (owner, ps) in &group.by_owner {
                if !m.by_owner.iter().any(|(o, _)| o == owner) { m.by_owner.push((*owner, ps.clone())); }
            }
            for &p in &group.plats { if !m.plats.contains(&p) { m.plats.push(p); } }
        }
        Some(all)
    }

    pub(crate) fn follow_cut(&mut self, cut: &crate::track::world::TrackRemap) {
        let crate::track::world::TrackRemap::Split { edge, new_edge, len1, .. } = *cut else { return };
        for (_, ps) in &mut self.by_owner {
            if ps.iter().any(|p| p.piece == edge) {
                let mut next = Vec::with_capacity(ps.len() + 2);
                for p in std::mem::take(ps) {
                    if p.piece == edge { crate::track::lateral::slice_push(p, [edge, new_edge], len1, 0.0, [0.0; 2], &mut next); } else { next.push(p); }
                }
                *ps = next;
            }
        }
        if self.plats.iter().any(|&(e, ..)| e == edge) {
            let mut next = Vec::with_capacity(self.plats.len() + 2);
            for (e, k, lo, hi, f) in std::mem::take(&mut self.plats) {
                if e != edge { next.push((e, k, lo, hi, f)); continue; }
                if lo < len1 - 1e-6 { next.push((edge, k, lo, hi.min(len1), f)); }
                if hi > len1 + 1e-6 { next.push((new_edge, k, (lo - len1).max(0.0), hi - len1, f)); }
            }
            self.plats = next;
        }
    }
}

pub(crate) struct Beside {
    tracks: Covered,
    shifts: std::collections::HashMap<(u32, u32, u8), f64>,
}

#[derive(Clone, Copy)]
pub(crate) struct SpreadAsk<'a> {
    pub(crate) added: Option<&'a [(u32, u8)]>,
    pub(crate) beside: Option<&'a Beside>,
    pub(crate) relaid: Option<(u32, &'a PlatformsAt)>,
    pub(crate) before: Option<&'a Before>,
    pub(crate) node: u32,
    /// Platforms are read with their planned sides.
    pub(crate) planned: bool,
    /// What a solve finds of another stop node's station where stations are laid in turn (`Turns`). None: its laid sides, or
    /// with `planned` all of them.
    pub(crate) there: Option<&'a (dyn Fn(u32) -> Sides + 'a)>,
    pub(crate) allowed: Option<&'a Covered>,
    pub(crate) room: Room<'a>,
    /// Filled with what the solve reads along the track.
    pub(crate) reads: Option<&'a std::cell::RefCell<Reads>>,
}

impl Default for SpreadAsk<'_> {
    fn default() -> Self {
        Self { before: None, added: None, beside: None, relaid: None, node: u32::MAX, planned: false, there: None, allowed: None, room: Room::Others(&[]), reads: None }
    }
}

struct LaneShifts {
    lanes: Vec<Lane>,
    corrs: Vec<Vec<(u32, u8, bool, f64)>>,
    outside: [Option<f64>; 2],
    faces: Vec<Option<u8>>,
    gaps: Vec<f64>,
    shift: Vec<f64>,
    k: f64,
    rel: [f64; 2],
    gone: Vec<u32>,
}

fn hits_outside(ls: &LaneShifts) -> bool {
    let last = ls.lanes.len() - 1;
    ls.outside[0].is_some_and(|o| ls.shift[0] > 1e-6 && (o - ls.lanes[0].off) / ls.k - ls.shift[0] < TRACK_PITCH_M - 1e-6)
        || ls.outside[1].is_some_and(|o| ls.shift[last] < -1e-6 && (ls.lanes[last].off - o) / ls.k + ls.shift[last] < TRACK_PITCH_M - 1e-6)
}

/// Distance kept from a loose end or parting when deciding whether tracks close or stay apart, and for legacy pre-LSS1 saves.
pub(crate) const SPREAD_OPEN_CLEAR_M: f64 = 20.0;

/// The most the headings of two pieces side by side may differ by (sin).
const LANE_SIN: f64 = 0.1;

pub(super) fn parallel(a: f64, b: f64) -> bool {
    (a - b).sin().abs() <= LANE_SIN
}

/// How far one end of a platform's span may sit off the other's lateral position on a piece beside, ground m: further
/// and the pieces part company (a branch) under the platform.
const LANE_PARALLEL_M: f64 = 1.0;
/// Two tracks this near (ground m) are one lane.
pub(super) const LANE_SAME_M: f64 = 1.0;
/// T-4940: how often a piece beside is measured against the station's along an S, m.
const BESIDE_STEP_M: f64 = 10.0;
/// T-5088: how often a moved track is checked for clearance against neighbouring tracks along its spread, m.
const CLEAR_STEP_M: f64 = 5.0;
/// T-5088: least centre-to-centre clearance a moved track keeps from an unmoved or oppositely-moved neighbour, ground m.
pub(crate) const CLEAR_OTHER_M: f64 = TRACK_PITCH_M - 0.1;
/// T-5088: least clearance between two tracks moved the same way by one station (allows small arc-length phase shift on curves), ground m.
const CLEAR_SAME_M: f64 = TRACK_PITCH_M - 0.5;
/// The most a track beside may differ in height from the hovered piece's, m.
pub(super) const LANE_LEVEL_M: f64 = 2.0;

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

fn zero_seam_meets(q: &Push, bp: &Push) -> bool {
    q.piece == bp.piece
        && q.key == bp.key
        && ((q.l[0] == 0.0 && (bp.s[1] - q.s[0]).abs() < 1.0)
            || (q.l[1] == 0.0 && (bp.s[0] - q.s[1]).abs() < 1.0))
}

/// T-5089: what limits a moved track's way out from its platforms (`Network::room_out`).
#[derive(Clone, Copy, Debug)]
enum Stop {
    /// Hard obstacle (junction, end-node station, branching piece beside) at `dist` m.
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
#[derive(Clone, Default, Debug)]
pub struct Spreads {
    pub pushes: Vec<(u32, Push)>,
    pub pieces: std::collections::HashSet<u32>,
    /// Indices into `pushes` by piece, in push order.
    pub by_piece: std::collections::HashMap<u32, Vec<usize>>,
    /// T-5170: owners in `pushes` whose live pushes span 2 or more distinct pieces (for O(1) fast path in `stored_spread_group`).
    pub multi_piece_owners: Vec<u32>,
    /// T-4940: per track (piece, key), the stretches of it its S hold trains to: chainage from, to, m/s.
    pub slow: std::collections::HashMap<(u32, u8), Vec<(f64, f64, f64)>>,
    /// In a layout that isn't today's: each station laid in it (`Network::lay_over`), the one holding its pushes, and at that
    /// one their pieces.
    relaid: std::collections::HashMap<u32, (u32, Vec<u32>)>,
    /// The eases of the pieces whose ends are laid again in it (`Network::ease_over`).
    eases: std::collections::HashMap<u32, std::sync::Arc<[crate::track::lateral::TrackEase]>>,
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
            Op::Split { edge, new_edge, .. } => add_part(out, *edge, *new_edge),
            _ => {}
        }
    }
    let (mut splits, mut joins) = (vec![], vec![]);
    walk(op, &mut splits, &mut joins);
    (splits, joins)
}

/// Lists `half`, cut off the far end of `edge`, among the parts of the piece `edge` is or is part of, in order along it.
pub(crate) fn add_part(splits: &mut Vec<(u32, Vec<u32>)>, edge: u32, half: u32) {
    let i = splits.iter().position(|x| x.1.contains(&edge)).unwrap_or_else(|| {
        splits.push((edge, vec![edge]));
        splits.len() - 1
    });
    let parts = &mut splits[i].1;
    let at = parts.iter().position(|&q| q == edge).map_or(parts.len(), |at| at + 1);
    parts.insert(at, half);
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
        // Switched on, its platforms are new to the stations that left it out.
        let back = net.left_out(node) && (new.built || !new.off);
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
                if face_laid(face) && (back || !matches(|f| face_laid(f).then_some(f & FACE_SIDES))) {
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

    pub(crate) fn least_curve(&self, piece: u32, d: f64, full: f64) -> f64 {
        crate::track::throat::min_radius_s_len(d.abs(), self.edge_kind[piece as usize].spec().min_radius).min(full)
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
        let (m_nodes, m_plats) = self.station_plats(m, false);
        if !m_plats.iter().any(|p| p.4 != 0) {
            return false;
        }
        let gone = self.gone_crossovers(&m_nodes);
        let scope = SpreadScope { allowed: None, gone: &gone };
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
            let (lanes, _, _) = self.lanes_around_in(pe, sample, half * 2.0, scope, true, None);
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
        let (_, plats, cluster) = self.expand_cluster(&nodes, plats, false, None);
        let mut by_owner = vec![(owner, self.stored_spread(owner).to_vec())];
        for &m in &cluster {
            let o = self.stored_spread_group(m).0;
            if !by_owner.iter().any(|(x, _)| *x == o) { by_owner.push((o, self.stored_spread(o).to_vec())); }
        }
        Before { by_owner, plats }
    }

    pub(crate) fn planned_spread(&self, n: u32) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        let before = self.spread_before(n, self.stored_spread_group(n).0);
        self.compute_station_spread(n, SpreadAsk { node: n, planned: true, before: Some(&before), ..Default::default() })
    }

    /// On a constructed station, lay the planned sides of blueprint platforms in `indices` when doing so in the
    /// committed laid spread moves no built track.
    pub(crate) fn lay_blueprint_platforms(&self, node: u32, at: &mut PlatformsAt, indices: std::ops::Range<usize>) {
        if !self.station_built(node) {
            return;
        }
        let mut candidate = at.clone();
        let mut changed = false;
        for i in indices {
            if let Some(PlatformAt::On { face, .. }) = candidate.0.get_mut(i) {
                if face_blueprint(*face) {
                    let next = (*face & !FACE_SIDES) | face_plan(*face);
                    if next != *face {
                        *face = next;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return;
        }
        let sn = self.spread_node(node);
        let (owner, _) = self.stored_spread_group(sn);
        let before = self.spread_before(sn, owner);
        let ask = SpreadAsk { node: sn, before: Some(&before), relaid: Some((node, &candidate)), ..Default::default() };
        let (_, Ok(pushes), _) = self.compute_station_spread(sn, ask) else { return };
        if !self.moves_built_tracks(&before.all_pushes(), &pushes) {
            *at = candidate;
        }
    }

    pub(crate) fn built_track(built: &[bool], tracks: &[Tracks], piece: u32, key: u8) -> bool {
        let i = piece as usize;
        built.get(i) == Some(&true) && tracks[i].recs().iter().any(|r| r.key == key && !r.planned)
    }

    pub(crate) fn pushes_differ(old: &[Push], new: &[Push]) -> bool {
        if old.len() != new.len() { return true; }
        let by_span = |a: &Push, b: &Push| (a.piece, a.key).cmp(&(b.piece, b.key))
            .then_with(|| a.s[0].total_cmp(&b.s[0])).then_with(|| a.s[1].total_cmp(&b.s[1]));
        let (mut old_s, mut new_s) = (old.to_vec(), new.to_vec());
        old_s.sort_unstable_by(by_span);
        new_s.sort_unstable_by(by_span);
        !old_s.iter().zip(&new_s).all(|(a, b)| a.piece == b.piece && a.key == b.key && a.d.gap(b.d).abs() <= 1e-3
            && (a.s[0] - b.s[0]).abs() <= 1e-3 && (a.s[1] - b.s[1]).abs() <= 1e-3
            && (a.l[0] - b.l[0]).abs() <= 1e-3 && (a.l[1] - b.l[1]).abs() <= 1e-3)
    }

    pub(crate) fn moves_built_tracks(&self, old: &[Push], new: &[Push]) -> bool {
        let built = |p: &&Push| Self::built_track(&self.edge_built, &self.edge_recs, p.piece, p.key);
        let old_built: Vec<_> = old.iter().filter(built).copied().collect();
        let new_built: Vec<_> = new.iter().filter(built).copied().collect();
        Self::pushes_differ(&old_built, &new_built)
    }

    /// T-5170: compute station `n`'s spread from its platforms for a platform edit (or held-plan validation /
    /// `MovePlan` preview): returns `(cluster spread_nodes, pushes or NoRoomToSpread, seamed neighbor spread_nodes)`.
    pub(crate) fn compute_station_spread(&self, n: u32, ask: SpreadAsk<'_>) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        self.solve_cluster(self.station_group(n, ask), SpreadAsk { node: n, ..ask })
    }

    /// The stations solved together with `n`.
    pub(crate) fn station_group(&self, n: u32, ask: SpreadAsk<'_>) -> Group {
        let plats_of = |m: u32| self.station_plats_with(m, ask.planned, None, ask.relaid);
        let (nodes, plats) = plats_of(n);
        let (mut nodes, mut plats, mut stations) = self.expand_cluster(&nodes, plats, ask.planned, ask.allowed);
        if stations.iter().any(|&m| self.left_out(m)) {
            let own = self.stored_spread_group(n).1;
            stations.retain(|&m| own.contains(&m) || !self.left_out(m));
            (nodes, plats) = gather_members(&stations, plats_of);
        }
        Group { stations, nodes, plats }
    }

    /// Whether station `n` is switched off, so Construct leaves it out: no other station's solve finds it or its pushes.
    /// One that shares stored pushes with a station that stays is there with it.
    /// (a save from before stored pushes opens as it was laid, together)
    pub(crate) fn left_out(&self, n: u32) -> bool {
        self.spreads_known && self.switched_off(n) && self.stored_spread_group(n).1.into_iter().all(|m| self.switched_off(m))
    }

    fn switched_off(&self, n: u32) -> bool {
        !self.station_built(n) && self.station_off(n)
    }

    fn solve_cluster(&self, group: Group, ask: SpreadAsk<'_>) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        // The piece may have been built on its own with the station's previous curve already in place.
        if !ask.planned && group.plats.is_empty() && self.fully_held(ask.node) {
            return (group.stations, Ok(self.live_stored_spread(ask.node)), vec![]);
        }
        match self.spread_groups(&group.nodes, &group.plats, ask) {
            Ok((pushes, seamed)) => (group.stations, Ok(pushes), seamed),
            Err(e) => (group.stations, Err(e), vec![]),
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
        self.refresh_spread_s(owner, members, self.live_stored_spread(owner), false, SpreadAsk { planned, ..Default::default() })
    }

    /// `refresh_stored_spread_s` of `members` with the pushes `laid` held at `owner`, laid for their planned sides too
    /// (`laid_planned`) or not.
    fn refresh_spread_s(&self, owner: u32, members: Vec<u32>, laid: Vec<Push>, laid_planned: bool, ask: SpreadAsk<'_>) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        if let Some(reads) = ask.reads {
            let mut reads = reads.borrow_mut();
            reads.pieces.extend(laid.iter().map(|p| p.piece));
            reads.stations.extend(&members);
        }
        let allowed = self.covered(&laid, &members, &[], ask.planned);
        let (nodes, plats) = gather_members(&members, |m| self.station_plats(m, ask.planned));
        let laid_plats = if laid_planned == ask.planned { plats.clone() } else { gather_members(&members, |m| self.station_plats(m, laid_planned)).1 };
        let before = Before { by_owner: vec![(owner, laid)], plats: laid_plats };
        self.solve_cluster(Group { stations: members, nodes, plats }, SpreadAsk { node: owner, before: Some(&before), allowed: Some(&allowed), ..ask })
    }

    pub(crate) fn platform_spans(&self, node: u32, held: bool) -> Vec<(u32, u8, f64, f64)> {
        let nodes = self.station_of(node).map_or(std::slice::from_ref(&node), |s| self.station_nodes(s));
        let mut spans = vec![];
        for &m in nodes {
            let h = self.platform_len(m) as f64 / 2.0;
            for (_, p) in self.node_platforms(m) {
                if let Some(PlatformAt::On { piece, key, along: Where::Mid(s), face }) = p.at() {
                    if self.edge_ok(piece) && (held || face_laid(face)) {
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
                let way = self.way_out(q.piece, slot as usize, tip.clamp(0.0, len), side == 1, reach, None);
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
            .flat_map(|e| self.piece_nodes(e)).collect();
        for n in ends {
            pieces.extend(self.ports_at(n).ends().iter().map(|c| c >> 1));
        }
        let mut owners = spreads.owners_on(&pieces);
        // A new half-seam can stop several short pieces before the other station's old curve.
        owners.extend(met.iter().copied());
        owners.extend(before.iter().filter(|(_, ps)| ps.iter().any(|p| pieces.contains(&p.piece))).map(|(&o, _)| o));
        owners.into_iter().filter_map(|owner| {
            let current = self.pushes_in(spreads, owner);
            let under = current.iter().any(|q| now.iter().any(|&(pe, pk, lo, hi)| q.piece == pe && q.key == pk && q.is_under(lo, hi)));
            (under || met.contains(&owner) || self.spread_affected_by(&current, &plats, pushes)
                || before.get(&owner).is_some_and(|old| self.spread_affected_by(old, &plats, pushes)))
                .then_some((owner, under))
        }).collect()
    }

    /// T-5170: pairwise clearance check between two stations' push lists (used for held-until-Construct validation).
    pub(crate) fn spread_clear_pushes(&self, pushes: &[Push], others: &[Push]) -> bool {
        self.spread_clear(&[], pushes, |e| others.iter().filter(move |p| p.piece == e), SpreadScope::default())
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
                    if self.edge_ok(piece) && (planned || face_laid(face)) {
                        let f = if planned { face_planned(face) } else { face };
                        let mut sides = (f & FACE_SIDES) as u8;
                        if anchor_piece == Some(piece) {
                            if own.contains(&key) {
                                if widen.is_some_and(|(wp, wk)| covers.iter().any(|c| c.piece == wp && Self::key_on(&c.own, &c.keys, key) == Some(wk))) {
                                    sides = FACE_SIDES as u8;
                                }
                                for c in &covers {
                                    if let Some(ck) = Self::key_on(&c.own, &c.keys, key) {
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

    pub(super) fn gone_crossovers(&self, nodes: &[u32]) -> Vec<u32> {
        let mut out = vec![];
        for &n in nodes {
            for xo in self.crossovers_in_way(n) {
                if !out.contains(&xo) {
                    out.push(xo);
                }
            }
        }
        out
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
        let mut gone = self.gone_crossovers(&all_nodes);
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
            let (lanes, _, _) = self.lanes_around_in(e, sample, half * 2.0, SpreadScope { allowed, gone: &gone }, true, None);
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
                    let m_half = m_plats.iter().map(|p| p.3).fold(0.0_f64, f64::max);
                    let wider;
                    let (check_lanes, check_ds) = if m_half > half {
                        let (s2, ds2) = self.cover_sample(e, mid, m_half);
                        wider = self.lanes_around_in(e, s2, m_half * 2.0, SpreadScope { allowed, gone: &gone }, true, None).0;
                        (&wider[..], ds2)
                    } else {
                        (&lanes[..], ds)
                    };
                    let overlaps = m_plats.iter().any(|&(mp, mk, mm, mh, mf)| {
                        mf != 0
                            && check_lanes.iter().any(|l| {
                                let lmid = if l.turned { l.chain + check_ds } else { l.chain - check_ds };
                                l.piece == mp && l.key == mk && mm - mh < lmid + half - 1e-6 && mm + mh > lmid - half + 1e-6
                            })
                    });
                    if !overlaps || !has_inward_face(check_lanes, &m_plats) {
                        continue;
                    }
                    found_partner = true;
                    for mn in m_nodes {
                        if !all_nodes.contains(&mn) {
                            all_nodes.push(mn);
                            for xo in self.crossovers_in_way(mn) {
                                if !gone.contains(&xo) {
                                    gone.push(xo);
                                }
                            }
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

    /// T-5089 / T-5169: whether track `slot` of `piece` terminates in a loose (dead) end at `end` (0 a, 1 b), with no
    /// station at that node and no connected track across it.
    fn is_loose_end(&self, piece: u32, end: usize, slot: usize) -> bool {
        let n = self.end_node(piece, end as u32);
        self.unconnected_end(piece, end, slot) && self.platform_len(n) == 0
    }

    // The route picks the original station end before end_station_shift moves the platform back.
    pub(crate) fn unconnected_end(&self, piece: u32, end: usize, slot: usize) -> bool {
        let n = self.end_node(piece, end as u32);
        self.node_ok(n) && (self.port_count(n) <= 1 || !self.has_track_partner(piece, end, slot))
    }

    fn expand_ghost(&self, nodes: &[u32], plats: &[SpreadPlatform]) -> (Vec<u32>, Vec<SpreadPlatform>) {
        let (all_nodes, all_plats, _) = self.expand_cluster(nodes, plats.to_vec(), false, None);
        (all_nodes, all_plats)
    }

    pub(super) fn spread_clear_m(&self) -> f64 {
        if self.spreads_known { SPREAD_CLEAR_M } else { SPREAD_OPEN_CLEAR_M }
    }

    fn for_each_group<E>(
        &self,
        plats: &[SpreadPlatform],
        scope: SpreadScope<'_>,
        partial: Option<&[(u32, u8)]>,
        strip_m: f64,
        mut visit: impl FnMut(u32, f64, LaneShifts) -> Result<(), E>,
    ) -> Result<(), E> {
        if !plats.iter().any(|p| p.4 != 0) {
            return Ok(());
        }
        let group_plen = plats.iter().map(|p| p.3 * 2.0).fold(0.0_f64, f64::max);
        let mut seen: Vec<u32> = vec![];
        for &(e, _, mid, _, _) in plats {
            // Start groups only from on-piece (anchor) tuples; fanned cover tuples have off-piece `mid`.
            if seen.contains(&e) || !self.edge_ok(e) || self.edge_vert(e).is_empty() || !(0.0..=self.edge_len[e as usize]).contains(&mid) {
                continue;
            }
            let Some(ls) = self.lane_shifts(e, mid, group_plen, plats, scope, partial, strip_m) else {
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
    pub(crate) fn spread_of_with_nodes(&self, nodes: &[u32], plats: &[(u32, u8, f64, f64, u8)], before: Option<&Before>) -> (Vec<u32>, Result<Vec<Push>, Issue>) {
        let (all_nodes, all_plats) = self.expand_ghost(nodes, plats);
        let res = self.spread_groups(&all_nodes, &all_plats, SpreadAsk { before, ..Default::default() }).map(|(p, _)| p);
        (all_nodes, res)
    }

    /// T-5170: derive pushes for an active subset `subset` of a stored spread cluster (`stored` on `members`),
    /// restricted to the stored cluster's pieces and never failing on later turnouts or clearances (so mixed-cluster
    /// and switched-off-partner pricing never drifts when unrelated track is drawn or constructed beside the cluster).
    fn stored_subset_pushes(&self, stored: &[Push], members: &[u32], subset: &[u32]) -> Vec<Push> {
        self.subset_pushes(stored, members, gather_members(subset, |m| self.station_plats(m, false)), false)
    }

    /// `stored_subset_pushes` of the subset's nodes and platforms, with its held ones as Construct lays them if `planned`.
    fn subset_pushes(&self, stored: &[Push], members: &[u32], (nodes, plats): (Vec<u32>, Vec<SpreadPlatform>), planned: bool) -> Vec<Push> {
        if stored.is_empty() || nodes.is_empty() {
            return vec![];
        }
        let allowed = self.covered(stored, members, &[], planned);
        let there = |m: u32| match self.station_built(m) {
            _ if planned && self.is_held(m) => Sides::Planned,
            true => Sides::Laid,
            false => Sides::Gone,
        };
        let ask = SpreadAsk { node: nodes[0], planned, there: Some(&there), allowed: Some(&allowed), room: Room::Squeeze, ..Default::default() };
        self.spread_groups(&nodes, &plats, ask).map_or_else(|_| vec![], |(p, _)| p)
    }

    /// T-3979, T-5170, T-7878: partition `plats` into parallel groups under `lanes_around`, compute each group's track
    /// pushes independently (trying 6 m first, then 4 m once on `NoRoomToSpread`), and verify `spread_clear` passes.
    fn spread_groups(&self, nodes: &[u32], plats: &[SpreadPlatform], ask: SpreadAsk<'_>) -> Result<(Vec<Push>, Vec<u32>), Issue> {
        match self.spread_groups_at(nodes, plats, ask, PLATFORM_STRIP_M) {
            Err(Issue::NoRoomToSpread { .. }) if self.spreads_known => {
                self.spread_groups_at(nodes, plats, ask, PLATFORM_STRIP_MIN_M)
            }
            res => res,
        }
    }

    fn spread_groups_at(&self, nodes: &[u32], plats: &[SpreadPlatform], ask: SpreadAsk<'_>, strip_m: f64) -> Result<(Vec<Push>, Vec<u32>), Issue> {
        let mut out: Vec<Push> = vec![];
        let mut seamed: Vec<u32> = vec![];
        let gone = self.gone_crossovers(nodes);
        let mut all_gone = gone.clone();
        let scope = SpreadScope { allowed: ask.allowed, gone: &gone };
        self.for_each_group(plats, scope, None, strip_m, |e, mid, mut ls| {
            if let Some(before) = ask.before {
                self.spread_delta(&mut ls, before, ask.added, strip_m);
            }
            for &xo in &ls.gone {
                if !all_gone.contains(&xo) {
                    all_gone.push(xo);
                }
            }
            out.extend(self.spread_group(e, mid, ls, nodes, ask, &mut seamed)?);
            Ok(())
        })?;
        seamed.sort_unstable();
        seamed.dedup();
        if !matches!(ask.room, Room::Squeeze) {
            let (all, mut skip) = match ask.room {
                Room::Others(skip_clear) => (self.spread_all(), skip_clear.to_vec()),
                Room::Own | Room::Squeeze => Default::default(),
            };
            skip.extend(nodes.iter().map(|&m| self.spread_node(m)));
            skip.extend_from_slice(&seamed);
            let others = |e| all.on(e).iter().filter_map(|&i| {
                let (owner, p) = &all.pushes[i];
                (!skip.contains(owner) && !self.left_out(*owner)).then_some(p)
            });
            if !self.spread_clear(plats, &out, others, SpreadScope { allowed: ask.allowed, gone: &all_gone }) {
                return Err(Issue::NoRoomToSpread { node: ask.node, split: false });
            }
        }
        Ok((out, seamed))
    }

    fn spread_group(&self, e: u32, mid: f64, ls: LaneShifts, nodes: &[u32], ask: SpreadAsk<'_>, seamed: &mut Vec<u32>) -> Result<Vec<Push>, Issue> {
        let clamp_room = matches!(ask.room, Room::Squeeze);
        let none = Issue::NoRoomToSpread { node: ask.node, split: false };
        if !clamp_room && hits_outside(&ls) {
            return Err(none);
        }
        let LaneShifts { lanes, faces, shift, k, rel: [rel_lo, rel_hi], gone, .. } = ls;
        let allowed = ask.allowed;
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
            branch_clamped: [bool; 2],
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
        let clear = self.spread_clear_m();
        let reach = rel_hi.max(-rel_lo) + max_full + SPREAD_OPEN_CLEAR_M;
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
                for po in self.platforms_on(p, 0.0).into_iter().filter(|po| !nodes.contains(&po.node)) {
                    let sides = self.sides_there(ask, po.node);
                    let hm = self.platform_len(po.node) as f64 / 2.0;
                    let ap = self.anchor_of(po.node).map(|(ae, _)| ae);
                    for (_, plat) in self.node_platforms(po.node) {
                        if let Some(PlatformAt::On { piece: pp, key: pk, face, .. }) = plat.at() {
                            if ap == Some(pp) && Self::key_on(&po.own, &po.keys, pk) == Some(l.key) && sides.has(pp, pk, face) && po.mid - hm < span[1] - 1e-6 && po.mid + hm > span[0] + 1e-6 {
                                span[0] = span[0].min(po.mid - hm);
                                span[1] = span[1].max(po.mid + hm);
                            }
                        }
                    }
                }
            }
            // (T-5418: the span follows the moved track, its S then starting on the piece it runs into)
            let (wins, whole) = self.track_span(p, l.slot, (span[0] + span[1]) / 2.0, (span[1] - span[0]) / 2.0, &gone);
            let ramp = wins.iter().any(|(w, _)| geom::on_ramp(self.edge_vert(w.piece), w.from, w.to));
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
                            v.extend(self.way_out(e, slot, mid, fwd, reach, None).main.legs.iter().skip(1).map(|g| g.piece));
                        }
                    }
                    v.sort_unstable();
                    v.dedup();
                    if let Some(r) = ask.reads { r.borrow_mut().pieces.extend(&v); }
                    v
                });
                let (x, y, _) = geom::pos_at(self.edge_pieces(p), c);
                Some((&way[..], self.project(e, x, y).1, full + SPREAD_OPEN_CLEAR_M))
            };
            let dp = if l.turned { -d } else { d };
            let station_reach = (full + geom::s_len(d.abs(), self.v_cap(p))).max(full + SPREAD_OPEN_CLEAR_M);
            let room = move |side: usize, way: &Way| self.room_out(&way.legs, way.ended, nodes, beside, k, ask, (dp, side == 1));
            let least = self.least_curve(p, d, full);
            let choice = move |side, way: &Way, stop| self.seam_choice(way, stop, dp, side == 1, ask, full, least);
            let initial = [0, 1].map(|side| {
                let way = self.way_out(p, l.slot, span[side], side == 1, station_reach, ask.beside);
                self.note_read(ask, &way);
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
                let way = self.way_out(l.piece, l.slot, from, side == 1, max_reach, None);
                self.note_read(ask, &way);
                let stop = self.room_out(&way.main.legs, way.main.ended, nodes, None, k, ask, (0.0, side == 1));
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
                        let (way, stop, _) = self.spread_walk(l.piece, l.slot, lane.span[side], side == 1, limit, ask, |w| (lane.room)(side, w));
                        self.note_read(ask, &way);
                        let ahead = (lane.choice)(side, &way.main, stop);
                        (way, stop, ahead)
                    });
                }
            }
        }
        for seam in &mut seams { seam.decide(); }

        for LaneWalk { i, d, vt, full, least, span, initial, .. } in walks {
            let (mut ls, mut vs) = ([full; 2], [vt; 2]);
            let (mut returns, mut hold, mut branch_clamped) = ([Return::Curve; 2], [0.0; 2], [false; 2]);
            let mut ways: [WayOut; 2] = Default::default();
            for (side, Approach { way, stop, cap, even, extra, joint_cap }) in initial.into_iter().enumerate() {
                let open = joint_cap.is_none() && seams[dir(i, side)].open(i);
                let (mut way, stop) = extra.filter(|_| open).unwrap_or((way, stop));
                let fit_room = |room: f64| parting::fit_room(room, d, vt, full, least, clamp_room).ok_or_else(|| none.clone());
                if let Some(first) = even {
                    let dp = if lanes[i].turned { -d } else { d };
                    let profile = |start: f64, stop: Stop| parting::even_profile(start, stop, d, vt, full, least, clear, clamp_room).ok_or_else(|| none.clone());
                    let end = self.even_stop(&mut way, first, ask.beside.map(|b| &b.tracks).or(allowed), full, nodes, dp, side == 1, profile);
                    self.note_read(ask, &way);
                    let end = end?;
                    (hold[side], ls[side], vs[side]) = profile(0.0, end)?;
                    if matches!(end, Stop::Loose(_)) { returns[side] = Return::Open; }
                    ways[side] = way;
                    continue;
                }
                match stop {
                    Stop::Hard(dist) => (ls[side], vs[side]) = fit_room((dist - clear).min(cap).min(full))?,
                    Stop::Loose(end) if !open => {
                        returns[side] = Return::Loose(end);
                        (ls[side], vs[side]) = fit_room((end - SPREAD_OPEN_CLEAR_M).min(full))?;
                    }
                    Stop::Station { dist, .. } if !open => (ls[side], vs[side]) = fit_room((dist - clear).min(full))?,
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
                    (ls[side], vs[side]) = parting::fit_room(len, d, vt, full, least, clamp_room)
                        .ok_or(Issue::NoRoomToSpread { node: ask.node, split: true })?;
                    branch_clamped[side] = true;
                }
                ways[side] = way;
            }
            moved[i] = Some(Moved { d, vt, least, span, ls, vs, returns, hold, ways, branch_clamped });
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
                let (mut cap, mut cap_split) = (f64::INFINITY, false);
                for (i, side) in order {
                    let m = moved[i].as_mut().unwrap();
                    if matches!(m.returns[side], Return::Open) { continue; }
                    let ext = base(m, i, side) + m.hold[side];
                    if ext + m.ls[side] > cap {
                        let need = cap - ext;
                        if need < m.least - 1e-9 && !clamp_room {
                            return Err(Issue::NoRoomToSpread { node: ask.node, split: cap_split });
                        }
                        let length = need.max(0.0);
                        m.ls[side] = length;
                        m.vs[side] = if length > 0.0 { geom::s_speed(length, m.d.abs()).min(m.vt) } else { m.vt };
                    } else {
                        cap_split = m.branch_clamped[side];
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
            let push = Push { piece: l.piece, key: l.key, s, d: LineOff::left(d), l: m.ls, v: m.vs };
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

    fn clearance_neighbor(&self, e: u32, f: u32) -> bool {
        let (a, b) = (self.edge_a[e as usize], self.edge_b[e as usize]);
        self.edge_ok(f) && !self.is_crossover_single(f)
            && (e == f || ![self.edge_a[f as usize], self.edge_b[f as usize]].iter().any(|&n| n == a || n == b))
    }

    /// T-5088: whether every moved track of `pushes` keeps clearance from every other track in the network (at the same
    /// level, with `others` applied as existing spreads), never moving closer into or crossing a neighbour along the
    /// platforms or either S. Crossing tracks on one level are not neighbours (R87): the moved tracks cross them flat,
    /// and only a crossing at the platforms refuses (`PlatformCrossing`). When `allowed` is `Some`, unpushed tracks on
    /// pieces outside `allowed` are skipped (so S-only refreshes do not fail against parallel track drawn after the
    /// spread was stored).
    fn spread_clear<'a, I: Iterator<Item = &'a Push>>(&self, plats: &[SpreadPlatform], pushes: &'a [Push], others: impl Fn(u32) -> I, scope: SpreadScope<'_>) -> bool {
        if !self.strips_clear(plats, pushes, &others, scope) { return false; }
        let siblings = self.spread_siblings(pushes);
        let reach = |e: u32| {
            let shift = pushes.iter().filter(|q| q.piece == e).chain(others(e)).map(|q| q.d.out()).fold(0.0, f64::max);
            self.edge_recs[e as usize].reach_m() + shift
        };
        // R87: flat crossings of pushed pieces as `(other_piece, s_on_other, 1 / sin(angle))` for per-sample bands.
        let mut flat_cross: Vec<(u32, f64, f64)> = vec![];
        let crossings = if pushes.is_empty() { &[][..] } else { &self.crossings[..] };
        for c in crossings.iter().filter(|c| matches!(c.kind, CrossKind::Flat(_)) && c.e1 != c.e2) {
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
            let [a, b] = p.held(len);
            let (s_lo, s_hi) = ((a - p.l[0]).max(0.0), (b + p.l[1]).min(len));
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
            let moved = reach(ep) + p.d.out();
            let pad_for = |width: f64| (moved + width + TRACK_PITCH_M + 10.0) * k_max;
            let pad = pad_for(outer_offset_at(MAX_TRACKS, TRACK_PITCH_MAX_M));
            let bbox = [x0 - pad, y0 - pad, x1 + pad, y1 + pad];
            let cand = self.grid.in_box(bbox).unwrap_or_else(|| (0..self.edge_count() as u32).collect());
            let near: Vec<(u32, f64, Vec<&Push>, Vec<&Push>)> = cand
                .into_iter()
                .filter(|&f| self.clearance_neighbor(ep, f) && (f != ep || n_p > 1 || others(f).next().is_some()))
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
                    let oth_f: Vec<&Push> = others(f).collect();
                    Some((f, width + TRACK_PITCH_M, own_f, oth_f))
                })
                .collect();
            if near.is_empty() { continue; }
            let oth_ep: Vec<&Push> = others(ep).filter(|q| q.key == p.key).collect();
            for &(s, px, py, th0, k) in &samples {
                let dp = push_at(p, s, len).own_line_m();
                if dp.abs() < 1e-3 { continue; }
                let base_p = self.track_laid_at(ep, p.key, s).own_line_m();
                let dp_other: f64 = oth_ep.iter().map(|q| push_at(q, s, len).own_line_m()).sum();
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
                            let base_f = self.track_laid_at(ep, rf.key, s).own_line_m();
                            let dq_own: f64 = own_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, s, len).own_line_m()).sum();
                            let dq_other: f64 = oth_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, s, len).own_line_m()).sum();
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
                    let z0 = *z0_cache.get_or_insert_with(|| geom::height_at(self.edge_vert(ep), s));
                    let zf = geom::height_at(self.edge_vert(f), sf);
                    if (zf - z0).abs() >= LEVEL_H - 1e-6 { continue; }
                    let (fx, fy, fth) = geom::pos_at(self.edge_pieces(f), sf);
                    let (fnx, fny) = (-fth.sin(), fth.cos());
                    let recs_f = self.edge_recs[f as usize].recs();
                    for rf in recs_f {
                        let base_f = self.track_laid_at(f, rf.key, sf).own_line_m();
                        let dq_own: f64 = own_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, sf, lf).own_line_m()).sum();
                        let dq_other: f64 = oth_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, sf, lf).own_line_m()).sum();
                        if scope.allowed.is_some_and(|a| !a.has_piece(f)) && own_f.is_empty() && dq_other.abs() < 1e-6 {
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
    /// on this track inside a piece), or (`beside`: the station's track and the pieces it runs on into, and the
    /// track's distance from it at the platforms) where the piece beside parts from the station's track by more than
    /// `LANE_PARALLEL_M` (a branch). `Stop::Hard(INFINITY)` where nothing is in the way.
    #[allow(clippy::too_many_arguments)]
    fn room_out(&self, way: &[Leg], ended: bool, own: &[u32], beside: Option<(&[u32], f64, f64)>, k: f64, ask: SpreadAsk<'_>, shift: (f64, bool)) -> Stop {
        let mut hard = f64::INFINITY;
        let mut soft = Stop::Hard(f64::INFINITY);
        if ended {
            if let Some(g) = way.last() {
                let d_end = g.at + g.len;
                let here = (g.piece, g.fwd as usize, g.slot);
                if self.is_loose_end(here.0, here.1, here.2) || ask.beside.is_none() && self.joined_ends(here.0, here.1, here.2).into_iter().any(|x| self.holds_own_shift(here, x)) {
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
            // another station's platform or active push on this track (one beside the platforms, as a pair's on an old
            // quad, moves with them; one on other tracks of the piece that doesn't push this track is not in the way)
            let key = self.edge_recs[g.piece as usize].recs()[g.slot].key;
            let spreads = ask.beside.is_none().then(|| self.spread_all());
            for po in self.platforms_on(g.piece, 0.0).into_iter().filter(|po| !own.contains(&po.node)) {
                let h = self.platform_len(po.node) as f64 / 2.0;
                if !(po.mid + h > lo + 1e-6 && po.mid - h < hi - 1e-6) {
                    continue;
                }
                let ap = self.anchor_of(po.node).map(|(ae, _)| ae);
                let sides = self.sides_there(ask, po.node);
                if matches!(sides, Sides::Gone) {
                    continue;
                }
                let has_plat = self.node_platforms(po.node).into_iter().any(|(_, p)| {
                    matches!(p.at(), Some(PlatformAt::On { piece: pp, key: k, face, .. }) if ap == Some(pp) && Self::key_on(&po.own, &po.keys, k) == Some(key) && sides.has(pp, k, face))
                });
                let (owner, dp_g) = (self.spread_node(po.node), g.signed(shift.0, shift.1));
                let even = |d: f64| (d - dp_g).abs() < parting::EVEN_M;
                let has_push = || ask.beside.and_then(|b| b.shifts.get(&(owner, g.piece, key))).is_some_and(|&d| even(d))
                    || spreads.as_ref().is_some_and(|all| all.on(g.piece).iter().any(|&i| {
                        let (m, p) = all.pushes[i];
                        m == owner && p.key == key && even(p.d.own_line_m())
                    }));
                if has_plat || has_push() {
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

    fn sides_there(&self, ask: SpreadAsk<'_>, n: u32) -> Sides {
        match ask.there {
            _ if self.left_out(n) => Sides::Gone,
            Some(there) => there(n),
            None if ask.planned && self.station_planned(n) => Sides::Planned,
            None => Sides::Laid,
        }
    }

    fn note_read(&self, ask: SpreadAsk<'_>, out: &WayOut) {
        let Some(reads) = ask.reads else { return };
        let mut reads = reads.borrow_mut();
        for g in std::iter::once(&out.main).chain(&out.branches).flat_map(|w| &w.legs) {
            if reads.pieces.insert(g.piece) {
                reads.stations.extend(self.platforms_on(g.piece, 0.0).into_iter().map(|po| self.spread_node(po.node)));
            }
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
        for st in self.stations.iter().flatten().filter(|st| !st.spread.is_empty()) {
            if let Some(&leader) = st.nodes.first().filter(|&&n| self.node_ok(n)) {
                out.add(self, leader, &st.spread);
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

    pub(crate) fn fully_held(&self, n: u32) -> bool {
        !self.station_built(n) && self.station_planned(n) && !self.station_faces_any(n, face_laid)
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
            return if !has_off { self.pushes_price(&stored) } else { self.pushes_price(&self.stored_subset_pushes(&stored, &members, &bp_m)) };
        }
        if bp_m.is_empty() {
            if built_m.first() != Some(&n) {
                return (0.0, 0.0);
            }
            return if !has_off { self.pushes_price(&stored) } else { self.pushes_price(&self.stored_subset_pushes(&stored, &members, &built_m)) };
        }
        if built_m.first() == Some(&n) {
            self.pushes_price(&self.stored_subset_pushes(&stored, &members, &built_m))
        } else if bp_m.first() == Some(&n) {
            let b_all = self.pushes_price(&self.stored_subset_pushes(&stored, &members, &built_m)).0;
            let f_all = if !has_off {
                self.pushes_price(&stored).0
            } else {
                let mut active = built_m;
                active.extend(bp_m);
                active.sort_unstable();
                self.pushes_price(&self.stored_subset_pushes(&stored, &members, &active)).0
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
        all_m.into_iter().partition(|&m| !self.left_out(m))
    }

    /// The planned spread of the active (not switched-off) members of a held group in its turn, None without room. `first` is
    /// the one Construct solves it from. Shared by `held_price` and `solve_held`.
    fn lay_held(&self, turns: &mut Turns, active: &[u32], first: u32, widen: Option<(u32, (u32, u8))>, reads: Option<&std::cell::RefCell<Reads>>) -> Option<Vec<Push>> {
        let before = self.spread_before(first, self.stored_spread_group(first).0);
        let (nodes, plats) = gather_members(active, |m| self.station_plats_with(m, true, widen.filter(|w| w.0 == m).map(|w| w.1), None));
        let group = Group { stations: active.to_vec(), nodes, plats };
        turns.solve(self, group, SpreadAsk { node: first, before: Some(&before), reads, ..Default::default() }).1.ok()
    }

    /// Priced as if it came last: the other held ones laid. With `widen` the platform edge there of `n` too. A switched-off
    /// member is solved with them and not priced, as in `store_split`.
    fn held_price(&self, active: &[u32], n: u32, widen: Option<(u32, u8)>) -> Option<(f64, f64)> {
        let laying: std::collections::BTreeSet<u32> = active.iter().copied().filter(|&m| self.is_held(m) || widen.is_some() && m == n).collect();
        let first = self.first_of(laying.iter().copied()).map_or(n, |w| w.1);
        let mut turns = Turns::new(self.others_laid(), true, laying, Default::default());
        let pushes = self.lay_held(&mut turns, active, first, widen.map(|w| (n, w)), None)?;
        let on: Vec<u32> = active.iter().copied().filter(|&m| !self.switched_off(m)).collect();
        if on.len() == active.len() {
            return Some(self.pushes_price(&pushes));
        }
        turns.finish(self);
        let plats = gather_members(&on, |m| self.station_plats_with(m, true, widen.filter(|_| m == n), None));
        Some(self.pushes_price(&self.in_layout(turns.layout.clone(), |net| net.subset_pushes(&pushes, active, plats, true))))
    }

    /// Active members and full planned spread price (US$M) for a built station with held sides (or a hovered edge add).
    pub(crate) fn held_group(&self, n: u32, widen: Option<(u32, u8)>) -> Option<(Vec<u32>, f64)> {
        let active = self.held_members(n, widen).0;
        let (full, _) = self.held_price(&active, n, widen)?;
        Some((active, full))
    }

    /// A quote includes planned pushes on built track, but only built stations contribute to the built total.
    pub(crate) fn built_spread_price(&self, n: u32) -> f64 {
        if self.station_built(n) { self.spread_split(n).1 } else { 0.0 }
    }

    /// Only moved tracks contribute to (all, built) in US$M. The piece already paid for road crossings.
    /// The quote is all after Construct minus built now. A group with held platform sides is priced once by
    /// `held_group`, with the first active held station carrying the extra over its partners' store prices and
    /// never refunding its own laid spread.
    pub fn spread_split(&self, n: u32) -> (f64, f64) {
        if !self.station_faced(n) || self.spread_node(n) != n {
            return (0.0, 0.0);
        }
        let own = self.store_split(n);
        if self.station_off(n) || !self.station_planned(n) {
            return own;
        }
        let members = self.held_members(n, None).0;
        if members.iter().copied().find(|&m| self.station_planned(m)) != Some(n) {
            return own;
        }
        let Some((full, built)) = self.held_price(&members, n, None) else {
            return (own.1, own.1);
        };
        let others = members.iter().copied().filter(|&m| m != n).map(|m| self.store_split(m))
            .fold((0.0, 0.0), |(a, b), (x, y)| (a + x, b + y));
        let all = (full - others.0).max(own.1);
        let laid = if self.station_built(n) { own.1 } else { (built - others.1).clamp(0.0, all) };
        (all, laid)
    }

    /// `spread_split` of the moved tracks `pushes`.
    pub(crate) fn pushes_price(&self, pushes: &[Push]) -> (f64, f64) {
        let mut pieces: Vec<(u32, [(f64, f64); 2])> = Vec::new();
        // A copied bend and the extra platform clearance can cover the same length of rail.
        let mut spans: Vec<_> = pushes.iter().map(|p| ((p.piece, p.key), p.s[0] - p.l[0], p.s[1] + p.l[1])).collect();
        spans.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        for track in spans.chunk_by(|a, b| a.0 == b.0) {
            let (piece, key) = track[0].0;
            let i = piece as usize;
            if !self.edge_built[i] && self.edge_off[i] {
                continue;
            }
            let mut end = 0.0_f64;
            let mut on = 0.0;
            for &(_, lo, hi) in track {
                let hi = hi.min(self.edge_len[i]);
                on += (hi - lo.max(end)).max(0.0);
                end = end.max(hi);
            }
            if on <= 0.0 {
                continue;
            }
            let fraction = on / self.edge_len[i].max(1.0);
            let idx = pieces.iter().position(|&(e, _)| e == piece).unwrap_or_else(|| {
                pieces.push((piece, [(0.0, 0.0); 2]));
                pieces.len() - 1
            });
            let [all, built] = &mut pieces[idx].1;
            let add = |(longest, total): &mut (f64, f64)| {
                *longest = longest.max(fraction);
                *total += fraction;
            };
            add(all);
            if Self::built_track(&self.edge_built, &self.edge_recs, piece, key) {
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
