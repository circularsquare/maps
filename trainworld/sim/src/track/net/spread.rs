//! T-3976, T-5170: platforms take room. A platform edge between two tracks (its face, `PlatformAt::On`) stands on a
//! strip `PLATFORM_STRIP_M` wide, so the tracks side by side at its station, whatever piece they are on, are pushed apart
//! from the station's middle until each gap holding a strip is `TRACK_PITCH_M` plus the strip, an S at each end of the
//! platforms laid for the track's speed, shorter and slower where its room is short (T-4940), running on per track
//! through mutual 1-to-1 links (`Network::track_on`, T-5169). The spread is computed and stored (`Station::spread`,
//! saved in `LSS1`) only when placing or editing platforms; unrelated track edits never re-validate or shift existing
//! spreads, and splits and joins carry stored pushes along. The map draws them (T-4828); trains run the moved tracks at
//! the piece's length, held to each S's speed (`Network::track_limits`).

use super::corridor::{Through, LANE_GAP_M};
use super::*;
use crate::track::tracks::{TrackRec, MAX_TRACKS};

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

/// T-4940: one piece along a moved track's way out from its platforms, through plain joints where the track carries on
/// (`Network::way_out`).
#[derive(Clone, Copy, Debug)]
struct Leg {
    piece: u32,
    slot: usize,
    /// Chainage where the way enters the piece (the platforms' end on the first).
    from: f64,
    /// The way runs toward the piece's b end.
    fwd: bool,
    /// Metres of the way before this piece.
    at: f64,
    /// Metres of the way on this piece.
    len: f64,
}

impl Leg {
    /// The piece's chainage `w` m along the way (the platforms' end is 0).
    fn chain(&self, w: f64) -> f64 {
        if self.fwd { self.from + (w - self.at) } else { self.from - (w - self.at) }
    }
    /// How far along the way chainage `y` of the piece is.
    fn along(&self, y: f64) -> f64 {
        self.at + if self.fwd { y - self.from } else { self.from - y }
    }
    /// The chainage of the piece the way covers, low to high.
    fn span(&self) -> (f64, f64) {
        if self.fwd { (self.from, self.from + self.len) } else { (self.from - self.len, self.from) }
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
fn has_inward_face(lanes: &[Lane], plats: &[(u32, u8, f64, f64, u8)]) -> bool {
    lanes.iter().enumerate().any(|(i, l)| {
        let f = u16::from(plats.iter().filter(|p| p.0 == l.piece && p.1 == l.key).fold(0u8, |a, p| a | p.4));
        let f = if l.turned { swap_face(f) } else { f };
        (i > 0 && f & FACE_LEFT != 0) || (i + 1 < lanes.len() && f & FACE_RIGHT != 0)
    })
}

impl Network {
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
        self.lanes_around_in(e, s, span, None)
    }

    /// T-5170: `lanes_around`, optionally restricted to pieces in `allowed` (so S-only refreshes and stored-subset
    /// pricing never pull in parallel track drawn since the spread was stored).
    fn lanes_around_in(&self, e: u32, s: f64, span: f64, allowed: Option<&[u32]>) -> (Vec<Lane>, [Option<f64>; 2]) {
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
        let reach = MAX_TRACKS as f64 * LANE_GAP_M * k;
        // T-5418: split track is the same track, so spans and the parallel test run on across inline nodes; `e`'s own
        // corridor is `e`, and of a piece beside split near the click only the half nearest it counts
        let span_e = self.corridor_span(e, s, half + reach).0;
        let mut spans: Vec<(u32, Vec<u32>)> = vec![(e, span_e.iter().map(|w| w.piece).collect())];
        let b = [x - reach, y - reach, x + reach, y + reach];
        let near = self.grid.in_box(b).unwrap_or_else(|| (0..self.edge_count() as u32).collect());
        for f in near {
            if spans[0].1.contains(&f) || !self.edge_ok(f) || allowed.is_some_and(|a| !a.contains(&f)) || self.edge_kind[f as usize].spec().family != self.edge_kind[e as usize].spec().family {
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
        let mut run: Vec<Lane> = vec![];
        let mut out = [None; 2];
        for l in lanes {
            match run.last() {
                Some(p) if p.off - l.off < LANE_SAME_M * k => {
                    if l.piece == e {
                        *run.last_mut().unwrap() = l;
                    }
                }
                Some(p) if p.off - l.off > gap_max(p, &l) => {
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
            let (lanes, _) = self.lanes_around(pe, sample, half * 2.0);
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
            cands.into_iter().find(|&o| self.spread_covers_member(&self.live_stored_spread(o), m))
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
        self.compute_station_spread_full(n, true).1
    }

    /// T-5170: compute station `n`'s spread from its platforms for a platform edit (or held-plan validation /
    /// `MovePlan` preview): returns `(cluster spread_nodes, pushes or NoRoomToSpread, seamed neighbor spread_nodes)`.
    pub(crate) fn compute_station_spread_full(&self, n: u32, planned: bool) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        self.compute_station_spread_with(n, planned, true, &[], None)
    }

    /// T-5170: `compute_station_spread_full`, skipping `spread_clear` against existing stations in `skip_clear`
    /// (used when a platform edit overlaps those stations' stored S-zones and will strictly recompute them right after).
    pub(crate) fn compute_station_spread_excluding(&self, n: u32, planned: bool, skip_clear: &[u32]) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        self.compute_station_spread_with(n, planned, true, skip_clear, None)
    }

    /// T-5170: recompute a former coordinated cluster partner's spread restricted to `allowed_pieces` (plus its own
    /// platform pieces) so deleting or editing one partner never pulls newly drawn parallel track into a survivor.
    pub(crate) fn compute_station_spread_in(&self, n: u32, allowed_pieces: &[u32], skip_clear: &[u32]) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        let mut allowed = allowed_pieces.to_vec();
        let (_, plats) = self.station_plats(n, false);
        for (pe, _, _, _, _) in plats {
            allowed.push(pe);
        }
        allowed.sort_unstable();
        allowed.dedup();
        self.compute_station_spread_with(n, false, true, skip_clear, Some(&allowed))
    }

    /// T-5170: refresh ONLY the S-curve lengths / open seams of already-spread station `n` (and its existing stored
    /// cluster members) on their existing stored pieces, never pulling in newly drawn parallel lanes or cluster partners.
    pub(crate) fn refresh_stored_spread_s(&self, n: u32, skip_clear: &[u32]) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        self.refresh_stored_spread_s_with(n, skip_clear, false)
    }

    /// `refresh_stored_spread_s`, optionally reading held (`FACE_BLUEPRINT`) platform faces when `planned` is true.
    pub(crate) fn refresh_stored_spread_s_with(&self, n: u32, skip_clear: &[u32], planned: bool) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        let (owner, members) = self.stored_spread_group(n);
        let stored = self.live_stored_spread(owner);
        let mut allowed: Vec<u32> = stored.iter().map(|p| p.piece).collect();
        let mut all_nodes = vec![];
        let mut all_plats = vec![];
        for &m in &members {
            let (mn, mp) = self.station_plats(m, planned);
            for x in mn {
                if !all_nodes.contains(&x) {
                    all_nodes.push(x);
                }
            }
            for &(pe, _, _, _, _) in &mp {
                allowed.push(pe);
            }
            all_plats.extend(mp);
        }
        if members.len() > 1 {
            all_plats.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2)));
        }
        allowed.sort_unstable();
        allowed.dedup();
        let plen = all_plats.first().map_or(self.platform_len(owner) as f64, |p| p.3 * 2.0);
        let mut seamed = vec![];
        let res = self.spread_groups_raw(owner, &all_nodes, &all_plats, plen, planned, false, &members, true, skip_clear, Some(&allowed), false, &mut seamed);
        seamed.sort_unstable();
        seamed.dedup();
        (members, res, seamed)
    }

    /// T-5170: whether already-spread station `owner` had its stored spread shortened, seamed, or span-extended by
    /// another station whose laid platforms are `plats` (`(piece, key, lo, hi)`) and stored spread is `pushes`.
    pub(crate) fn spread_affected_by(&self, owner: u32, plats: &[(u32, u8, f64, f64)], pushes: &[Push]) -> bool {
        let own = self.stored_spread(owner);
        if own.is_empty() || plats.is_empty() {
            return false;
        }
        for q in own {
            if !self.edge_ok(q.piece) {
                continue;
            }
            let Some(slot) = self.edge_recs[q.piece as usize].slot_of(q.key) else { continue };
            let (qlo, qhi) = (q.s[0] - q.l[0], q.s[1] + q.l[1]);
            if plats.iter().any(|&(pe, pk, lo, hi)| {
                pe == q.piece && pk == q.key && hi >= qlo - SPREAD_CLEAR_M - 1.0 && lo <= qhi + SPREAD_CLEAR_M + 1.0
            }) {
                return true;
            }
            if (q.l[0] == 0.0 && pushes.iter().any(|bp| bp.piece == q.piece && bp.key == q.key && (bp.s[1] - q.s[0]).abs() < 1.0))
                || (q.l[1] == 0.0 && pushes.iter().any(|bp| bp.piece == q.piece && bp.key == q.key && (bp.s[0] - q.s[1]).abs() < 1.0))
            {
                return true;
            }
            let len = self.edge_len[q.piece as usize];
            for side in 0..2 {
                let tip = if side == 0 { qlo } else { qhi };
                let reach = if q.l[side] == 0.0 { 60.0 } else { SPREAD_CLEAR_M + 1.0 };
                let near_end = if side == 0 { tip >= -1e-6 && tip < reach } else { tip <= len + 1e-6 && len - tip < reach };
                if !near_end {
                    continue;
                }
                let (way, _) = self.way_out(q.piece, slot as usize, tip.clamp(0.0, len), side == 1, reach, None, false);
                for g in way.iter().skip(1) {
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

    /// T-5170: pairwise clearance check between two stations' push lists (used for held-until-Construct validation).
    pub(crate) fn spread_clear_pushes(&self, pushes: &[Push], others: &[Push]) -> bool {
        self.spread_clear(pushes, others, None)
    }

    fn compute_station_spread_with(
        &self,
        n: u32,
        planned: bool,
        check_others: bool,
        skip_clear: &[u32],
        allowed: Option<&[u32]>,
    ) -> (Vec<u32>, Result<Vec<Push>, Issue>, Vec<u32>) {
        let (nodes, plats) = self.station_plats(n, planned);
        let (all_nodes, all_plats, cluster) = self.expand_cluster(&nodes, plats, planned, allowed);
        let plen = all_plats.first().map_or(self.platform_len(n) as f64, |p| p.3 * 2.0);
        let mut seamed = vec![];
        let res = self.spread_groups_raw(n, &all_nodes, &all_plats, plen, planned, false, &cluster, check_others, skip_clear, allowed, false, &mut seamed);
        seamed.sort_unstable();
        seamed.dedup();
        (cluster, res, seamed)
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
    fn station_plats(&self, n: u32, planned: bool) -> (Vec<u32>, Vec<(u32, u8, f64, f64, u8)>) {
        self.station_plats_with(n, planned, None)
    }

    fn station_plats_with(&self, n: u32, planned: bool, widen: Option<(u32, u8)>) -> (Vec<u32>, Vec<(u32, u8, f64, f64, u8)>) {
        let nodes: Vec<u32> = match self.station_of(n) {
            Some(s) => self.station_nodes(s).to_vec(),
            None => vec![n],
        };
        let mut plats: Vec<(u32, u8, f64, f64, u8)> = vec![];
        for &m in &nodes {
            let half = self.platform_len(m) as f64 / 2.0;
            let covers = self.platform_cover(m);
            let anchor_piece = covers.first().map(|c| c.piece);
            let own = covers.first().map_or(&[][..], |c| c.keys.as_slice());
            for (_, p) in self.node_platforms(m) {
                if let Some(PlatformAt::On { piece, key, along: Where::Mid(m_s), face }) = p.at() {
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
    fn expand_cluster(&self, nodes: &[u32], plats: Vec<(u32, u8, f64, f64, u8)>, planned: bool, allowed: Option<&[u32]>) -> (Vec<u32>, Vec<(u32, u8, f64, f64, u8)>, Vec<u32>) {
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
            let (lanes, _) = self.lanes_around_in(e, sample, half * 2.0, allowed);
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
            all_plats.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2)));
        }
        (all_nodes, all_plats, cluster)
    }

    /// Each lane around `(e, mid)` over `plen`, its corridor pieces, outside neighbours, faces (in `e`'s frame),
    /// shift (ground m, left of `e`), `k` at `(e, mid)`, and the union `[rel_lo, rel_hi]` span across its corridor
    /// platforms. None when no lane has a platform face.
    #[allow(clippy::type_complexity)]
    fn lane_shifts(&self, e: u32, mid: f64, plen: f64, plats: &[(u32, u8, f64, f64, u8)], allowed: Option<&[u32]>) -> Option<(Vec<Lane>, Vec<Vec<(u32, u8, bool, f64)>>, [Option<f64>; 2], Vec<Option<u8>>, Vec<f64>, f64, [f64; 2])> {
        let (s, _) = self.cover_sample(e, mid, plen / 2.0);
        let (lanes, outside) = self.lanes_around_in(e, s, plen, allowed);
        let k = self.k_at(geom::pos_at(self.edge_pieces(e), s).1);
        let (mut slo, mut shi) = (-plen / 2.0, plen / 2.0);
        for l in &lanes {
            for &(pp, pk, pm, ph, _) in plats {
                if pp == l.piece && pk == l.key {
                    let (lo, hi) = if l.turned { (l.chain - (pm + ph), l.chain - (pm - ph)) } else { (pm - ph - l.chain, pm + ph - l.chain) };
                    slo = slo.min(lo);
                    shi = shi.max(hi);
                }
            }
        }
        let corrs: Vec<Vec<(u32, u8, bool, f64)>> = lanes.iter().map(|l| self.lane_corridor(l, slo, shi)).collect();
        let (mut rel_lo, mut rel_hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let faces: Vec<Option<u8>> = lanes
            .iter()
            .zip(&corrs)
            .map(|(l, corr)| {
                corr.iter().fold(None, |a: Option<u8>, &(cp, ck, crev, cchain)| {
                    plats.iter().filter(|p| p.0 == cp && p.1 == ck).fold(a, |acc, &(_, _, pm, ph, pf)| {
                        let turned = l.turned ^ crev;
                        let (lo, hi) = if turned { (cchain - (pm + ph), cchain - (pm - ph)) } else { (pm - ph - cchain, pm + ph - cchain) };
                        rel_lo = rel_lo.min(lo);
                        rel_hi = rel_hi.max(hi);
                        Some(acc.unwrap_or(0) | if turned { swap_face(u16::from(pf)) as u8 } else { pf })
                    })
                })
            })
            .collect();
        if !rel_lo.is_finite() {
            (rel_lo, rel_hi) = (-plen / 2.0, plen / 2.0);
        }
        let (i0, i1) = (faces.iter().position(Option::is_some)?, faces.iter().rposition(Option::is_some)?);
        let middle = (lanes[i0].off + lanes[i1].off) / 2.0;
        let mut shift = vec![0.0f64; lanes.len()];
        // A negative deficit absorbs movement from the next track in, including room already made by a jog.
        let deficit = |g: usize| {
            let strip = faces[g].is_some_and(|f| u16::from(f) & FACE_RIGHT != 0) || faces[g + 1].is_some_and(|f| u16::from(f) & FACE_LEFT != 0);
            let need = TRACK_PITCH_M + if strip { PLATFORM_STRIP_M } else { 0.0 };
            let short = need - (lanes[g].off - lanes[g + 1].off) / k;
            if !strip && (0.0..QUANT).contains(&short) { 0.0 } else { short }
        };
        let at = |g: usize| (lanes[g].off + lanes[g + 1].off) / 2.0;
        let last = lanes.len() - 1;
        let left = (0..last).take_while(|&g| at(g) > middle + 0.01 * k).count();
        let right = left + usize::from(left < last && at(left) >= middle - 0.01 * k);
        if right != left {
            shift[left] = deficit(left).max(0.0) / 2.0;
            shift[right] = -shift[left];
        }
        for g in (0..left).rev() {
            shift[g] = (shift[g + 1] + deficit(g)).max(0.0);
        }
        for g in right..last {
            shift[g + 1] = (shift[g] - deficit(g)).min(0.0);
        }
        Some((lanes, corrs, outside, faces, shift, k, [rel_lo, rel_hi]))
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
            let Some((lanes, _, _, _, shift, _, _)) = self.lane_shifts(em, mid, half * 2.0, &plats, None) else {
                seen.push(em);
                continue;
            };
            for l in &lanes {
                if !seen.contains(&l.piece) {
                    seen.push(l.piece);
                }
            }
            if let Some((l, &d)) = lanes.iter().zip(&shift).find(|(l, _)| l.piece == piece && l.key == key) {
                return if l.turned { -d } else { d };
            }
        }
        0.0
    }

    /// T-5089 / T-5169: whether track `slot` of `piece` terminates in a loose (dead) end at `end` (0 a, 1 b), with no
    /// station at that node and no connected track across it.
    fn is_loose_end(&self, piece: u32, end: usize, slot: usize) -> bool {
        let n = self.end_node(piece, end as u32);
        if !self.node_ok(n) || self.platform_len(n) > 0 {
            return false;
        }
        if self.node_ports[n as usize].n <= 1 {
            return true;
        }
        !self.has_track_partner(piece, end, slot)
    }

    /// T-4991: `station_spread` for the platforms `plats` (`(piece, key, mid, faces as that piece's own left and right)`)
    /// of a station whose stop nodes are `nodes`: the station tool's ghost asks it for the platforms a click would add,
    /// before they exist. `n` names the station in a refusal.
    pub fn spread_of(&self, n: u32, nodes: &[u32], plats: &[(u32, u8, f64, u8)], plen: f64) -> Result<Vec<Push>, Issue> {
        self.spread_of_with_nodes(n, nodes, plats, plen).1
    }

    /// T-4941: `spread_of`, also returning every stop node coordinated into the cluster (so ghost previews can exclude
    /// those stations' existing stored pushes instead of double-counting them).
    pub fn spread_of_with_nodes(&self, n: u32, nodes: &[u32], plats: &[(u32, u8, f64, u8)], plen: f64) -> (Vec<u32>, Result<Vec<Push>, Issue>) {
        let half = plen / 2.0;
        let with_len: Vec<(u32, u8, f64, f64, u8)> = plats.iter().map(|&(p, k, m, f)| (p, k, m, half, f)).collect();
        let (all_nodes, all_plats, cluster) = self.expand_cluster(nodes, with_len, false, None);
        let ref_plen = all_plats.first().map_or(plen, |p| p.3 * 2.0);
        let mut seamed = vec![];
        let res = self.spread_groups_raw(n, &all_nodes, &all_plats, ref_plen, false, false, &cluster, true, &[], None, false, &mut seamed);
        (all_nodes, res)
    }

    /// Track-shift offsets `(piece, key, d)` for a hover preview already validated by `trial_check`,
    /// skipping S-curve room searches and `spread_clear` while keeping identical per-track shifts.
    pub fn spread_shifts_with_nodes(&self, nodes: &[u32], plats: &[(u32, u8, f64, u8)], plen: f64) -> (Vec<u32>, Vec<(u32, u8, f64)>) {
        if !plats.iter().any(|p| p.3 != 0) {
            return (nodes.to_vec(), vec![]);
        }
        let half = plen / 2.0;
        let with_len: Vec<(u32, u8, f64, f64, u8)> = plats.iter().map(|&(p, k, m, f)| (p, k, m, half, f)).collect();
        let (all_nodes, all_plats, _) = self.expand_cluster(nodes, with_len, false, None);
        let ref_plen = all_plats.first().map_or(plen, |p| p.3 * 2.0);
        let mut seen: Vec<u32> = vec![];
        let mut out: Vec<(u32, u8, f64)> = vec![];
        for &(e, _, mid, half, _) in &all_plats {
            if seen.contains(&e) || !self.edge_ok(e) || self.edge_vert(e).is_empty() {
                continue;
            }
            let group_plen = if half > 0.0 { half * 2.0 } else { ref_plen };
            let Some((lanes, _, outside, _faces, shift, k, _)) = self.lane_shifts(e, mid, group_plen, &all_plats, None) else {
                seen.push(e);
                continue;
            };
            let last = lanes.len() - 1;
            if outside[0].is_some_and(|o| shift[0] > 1e-6 && (o - lanes[0].off) / k - shift[0] < TRACK_PITCH_M - 1e-6)
                || outside[1].is_some_and(|o| shift[last] < -1e-6 && (lanes[last].off - o) / k + shift[last] < TRACK_PITCH_M - 1e-6)
            {
                return (all_nodes, vec![]);
            }
            for (l, &d) in lanes.iter().zip(&shift) {
                if !seen.contains(&l.piece) {
                    seen.push(l.piece);
                }
                if d.abs() >= 1e-6 {
                    out.push((l.piece, l.key, if l.turned { -d } else { d }));
                }
            }
            if !seen.contains(&e) {
                seen.push(e);
            }
        }
        (all_nodes, out)
    }

    /// T-4941: spread of a specific set of `spread_node`s without expanding further (for held `face_plan` pricing
    /// on clusters).
    fn spread_of_members(&self, members: &[u32], planned: bool, built_only: bool) -> Result<Vec<Push>, Issue> {
        let mut nodes = vec![];
        let mut plats = vec![];
        for &m in members {
            let (mn, mp) = self.station_plats(m, planned);
            for x in mn {
                if !nodes.contains(&x) {
                    nodes.push(x);
                }
            }
            plats.extend(mp);
        }
        if members.len() > 1 {
            plats.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2)));
        }
        let plen = plats.first().map_or(0.0, |p| p.3 * 2.0);
        let mut seamed = vec![];
        self.spread_groups_raw(members[0], &nodes, &plats, plen, planned, built_only, members, false, &[], None, false, &mut seamed)
    }

    /// T-5170: derive pushes for an active subset `subset` of a stored spread cluster (`stored` on `members`),
    /// restricted to the stored cluster's pieces and never failing on later turnouts or clearances (so mixed-cluster
    /// and switched-off-partner pricing never drifts when unrelated track is drawn or constructed beside the cluster).
    fn stored_subset_pushes(&self, stored: &[Push], members: &[u32], subset: &[u32], built_only: bool) -> Vec<Push> {
        if stored.is_empty() || subset.is_empty() {
            return vec![];
        }
        let mut allowed: Vec<u32> = stored.iter().map(|p| p.piece).collect();
        for &m in members {
            let (_, mp) = self.station_plats(m, false);
            for (pe, _, _, _, _) in mp {
                allowed.push(pe);
            }
        }
        allowed.sort_unstable();
        allowed.dedup();
        let mut nodes = vec![];
        let mut plats = vec![];
        for &m in subset {
            let (mn, mp) = self.station_plats(m, false);
            for x in mn {
                if !nodes.contains(&x) {
                    nodes.push(x);
                }
            }
            plats.extend(mp);
        }
        if subset.len() > 1 {
            plats.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2)));
        }
        if !plats.iter().any(|p| p.4 != 0) {
            return vec![];
        }
        let plen = plats.first().map_or(0.0, |p| p.3 * 2.0);
        let mut seamed = vec![];
        self.spread_groups_raw(subset[0], &nodes, &plats, plen, false, built_only, subset, false, &[], Some(&allowed), true, &mut seamed)
            .unwrap_or_default()
    }

    /// T-3979, T-5170: partition `plats` into parallel groups under `lanes_around`, compute each group's track pushes
    /// independently, and (when `!clamp_room`) verify `spread_clear` passes against existing stored spreads of other
    /// stations (excluding the cluster, seamed neighbors, and `skip_clear`).
    #[allow(clippy::too_many_arguments)]
    fn spread_groups_raw(
        &self,
        n: u32,
        nodes: &[u32],
        plats: &[(u32, u8, f64, f64, u8)],
        plen: f64,
        planned: bool,
        built_only: bool,
        cluster: &[u32],
        check_others: bool,
        skip_clear: &[u32],
        allowed: Option<&[u32]>,
        clamp_room: bool,
        seamed: &mut Vec<u32>,
    ) -> Result<Vec<Push>, Issue> {
        let none = Issue::NoRoomToSpread { node: n };
        let mut seen: Vec<u32> = vec![];
        let mut out: Vec<Push> = vec![];
        if plats.iter().any(|p| p.4 != 0) {
            for &(e, _, mid, half, _) in plats {
                // Start groups only from on-piece (anchor) tuples; fanned cover tuples have off-piece `mid`.
                if seen.contains(&e) || !self.edge_ok(e) || self.edge_vert(e).is_empty() || !(0.0..=self.edge_len[e as usize]).contains(&mid) {
                    continue;
                }
                let group_plen = if half > 0.0 { half * 2.0 } else { plen };
                let (pieces, pushes) = self.spread_group(n, e, mid, group_plen, nodes, plats, planned, built_only, allowed, clamp_room, seamed)?;
                seen.extend(pieces.iter().copied());
                seen.push(e);
                out.extend(pushes);
            }
        }
        if !clamp_room {
            let others: Vec<Push> = if check_others {
                let spreads = self.spread_all();
                spreads
                    .pushes
                    .iter()
                    .filter(|&&(owner, _)| !cluster.contains(&owner) && !seamed.contains(&owner) && !skip_clear.contains(&owner))
                    .map(|&(_, p)| p)
                    .collect()
            } else {
                vec![]
            };
            if !self.spread_clear(&out, &others, allowed) {
                return Err(none);
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn spread_group(
        &self,
        n: u32,
        e: u32,
        mid: f64,
        plen: f64,
        nodes: &[u32],
        plats: &[(u32, u8, f64, f64, u8)],
        planned: bool,
        built_only: bool,
        allowed: Option<&[u32]>,
        clamp_room: bool,
        seamed: &mut Vec<u32>,
    ) -> Result<(Vec<u32>, Vec<Push>), Issue> {
        let Some((lanes, corrs, outside, faces, shift, k, [rel_lo, rel_hi])) = self.lane_shifts(e, mid, plen, plats, allowed) else { return Ok((vec![e], vec![])) };
        let group_pieces: Vec<u32> = corrs.iter().flat_map(|c| c.iter().map(|x| x.0)).collect();
        let none = Issue::NoRoomToSpread { node: n };
        let last = lanes.len() - 1;
        if !clamp_room
            && (outside[0].is_some_and(|o| shift[0] > 1e-6 && (o - lanes[0].off) / k - shift[0] < TRACK_PITCH_M - 1e-6)
                || outside[1].is_some_and(|o| shift[last] < -1e-6 && (lanes[last].off - o) / k + shift[last] < TRACK_PITCH_M - 1e-6))
        {
            return Err(none);
        }
        // each moved lane: its move, the speed over its platforms and the full S that speed asks for
        struct Moved {
            d: f64,
            vt: f64,
            least: f64,
            span: [f64; 2],
            ls: [f64; 2],
            vs: [f64; 2],
            open: [bool; 2],
            open_len: [f64; 2],
            ways: [Vec<Leg>; 2],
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
        let mut own_way: Option<Vec<u32>> = None;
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
                let way = own_way.get_or_insert_with(|| {
                    let mut v = vec![e];
                    let n_e = self.edge_recs[e as usize].recs().len();
                    for slot in 0..n_e {
                        for fwd in [false, true] {
                            v.extend(self.way_out(e, slot, mid, fwd, reach, allowed, clamp_room).0.iter().skip(1).map(|g| g.piece));
                        }
                    }
                    v.sort_unstable();
                    v.dedup();
                    v
                });
                let (x, y, _) = geom::pos_at(self.edge_pieces(p), c);
                Some((&way[..], self.project(e, x, y).1, full + SPREAD_CLEAR_M))
            };
            // each S as long as the track's speed asks where it has the room, else as long as the room allows down to
            // the `S_LEAST_V` length, at the speed that length allows; T-5089: near a loose end or a matching adjacent
            // spread station where an S does not fit, stay pushed out without rejoining
            let dp = if l.turned { -d } else { d };
            let least = geom::s_len(d.abs(), S_LEAST_V.min(vt));
            let (mut ls, mut vs) = ([full; 2], [vt; 2]);
            let (mut open, mut open_len) = ([false; 2], [0.0; 2]);
            let mut ways: [Vec<Leg>; 2] = [vec![], vec![]];
            let fit_room = |room: f64| -> Option<(f64, f64)> {
                if room >= least - 1e-9 {
                    Some(if room < full { (room, geom::s_speed(room, d.abs()).min(vt)) } else { (full, vt) })
                } else if clamp_room {
                    let c = room.clamp(0.0, full);
                    Some((c, if c > 0.0 { geom::s_speed(c, d.abs()).min(vt) } else { vt }))
                } else {
                    None
                }
            };
            let station_reach = (full + geom::s_len(d.abs(), self.v_cap(p))).max(full + SPREAD_CLEAR_M);
            for side in 0..2 {
                let fwd = side == 1;
                let (way, ended) = self.way_out(p, l.slot, span[side], fwd, station_reach, allowed, clamp_room);
                match self.room_out(&way, ended, &nodes, beside, k, built_only, planned, (dp, fwd)) {
                    Stop::Hard(dist) => (ls[side], vs[side]) = fit_room(dist - SPREAD_CLEAR_M).ok_or_else(|| none.clone())?,
                    Stop::Loose(dist) => {
                        let room = dist - SPREAD_CLEAR_M;
                        if room >= least - 1e-9 {
                            (ls[side], vs[side]) = fit_room(room).ok_or_else(|| none.clone())?;
                        } else {
                            open[side] = true;
                            open_len[side] = dist;
                            ls[side] = 0.0;
                        }
                    }
                    Stop::Station { dist, node: m, piece: mp, key: mk, span: m_span } => {
                        let d_m = self.station_track_shift(m, mp, mk, planned);
                        let g_m = way.iter().find(|g| g.piece == mp).unwrap();
                        let dp_m = if g_m.fwd == fwd { dp } else { -dp };
                        let full_m = geom::s_len(d.abs(), self.spread_speed(mp, m_span[0], m_span[1]));
                        if (d_m - dp_m).abs() < 1e-3 && full + full_m > dist {
                            open[side] = true;
                            open_len[side] = dist / 2.0;
                            ls[side] = 0.0;
                            seamed.push(self.spread_node(m));
                        } else {
                            (ls[side], vs[side]) = fit_room(dist - SPREAD_CLEAR_M).ok_or_else(|| none.clone())?;
                        }
                    }
                }
                ways[side] = way;
            }
            moved[i] = Some(Moved { d, vt, least, span, ls, vs, open, open_len, ways });
        }
        // T-5088: an inner track pushed the same way as an outer neighbour must return at least as soon as the outer
        // track, so a shortened S on the outer track (e.g. for another station ahead) never lets the inner track cross it
        for dir in 0..2 {
            let mut cap = f64::INFINITY;
            for i in 0..lanes.len() {
                if shift[i] > 1e-6 {
                    let m = moved[i].as_mut().unwrap();
                    let side = if lanes[i].turned { 1 - dir } else { dir };
                    if m.open[side] {
                        continue;
                    }
                    let ext = if side == 1 { m.span[1] - lanes[i].chain } else { lanes[i].chain - m.span[0] };
                    if ext + m.ls[side] > cap {
                        let need = cap - ext;
                        if !(need >= m.least - 1e-9) {
                            if !clamp_room {
                                return Err(none);
                            }
                            let clamped = need.max(0.0);
                            m.ls[side] = clamped;
                            m.vs[side] = if clamped > 0.0 { geom::s_speed(clamped, m.d.abs()).min(m.vt) } else { m.vt };
                        } else {
                            m.ls[side] = need;
                            m.vs[side] = geom::s_speed(need, m.d.abs()).min(m.vt);
                        }
                    }
                    cap = ext + m.ls[side];
                }
            }
            let mut cap = f64::INFINITY;
            for i in (0..lanes.len()).rev() {
                if shift[i] < -1e-6 {
                    let m = moved[i].as_mut().unwrap();
                    let side = if lanes[i].turned { 1 - dir } else { dir };
                    if m.open[side] {
                        continue;
                    }
                    let ext = if side == 1 { m.span[1] - lanes[i].chain } else { lanes[i].chain - m.span[0] };
                    if ext + m.ls[side] > cap {
                        let need = cap - ext;
                        if !(need >= m.least - 1e-9) {
                            if !clamp_room {
                                return Err(none);
                            }
                            let clamped = need.max(0.0);
                            m.ls[side] = clamped;
                            m.vs[side] = if clamped > 0.0 { geom::s_speed(clamped, m.d.abs()).min(m.vt) } else { m.vt };
                        } else {
                            m.ls[side] = need;
                            m.vs[side] = geom::s_speed(need, m.d.abs()).min(m.vt);
                        }
                    }
                    cap = ext + m.ls[side];
                }
            }
        }
        let mut out = vec![];
        for (l, m) in lanes.iter().zip(&moved) {
            let Some(m) = m.as_ref() else { continue };
            let (p, ls, vs) = (l.piece, m.ls, m.vs);
            let dp = if l.turned { -m.d } else { m.d };
            let s0 = m.span[0] - if m.open[0] { m.open_len[0] } else { 0.0 };
            let s1 = m.span[1] + if m.open[1] { m.open_len[1] } else { 0.0 };
            out.push(Push { piece: p, key: l.key, s: [s0, s1], d: dp, l: ls, v: vs });
            // and the pieces its S (or open stretch) runs on into past a plain joint, the same push in each one's chainage
            for (side, way) in m.ways.iter().enumerate() {
                let end = m.span[side];
                let reach = if m.open[side] { m.open_len[side] } else { ls[side] };
                for g in self.pushed_legs(way, reach) {
                    let same = g.fwd == (side == 1);
                    let at = |x: f64| if same { g.chain(0.0) + (x - end) } else { g.chain(0.0) - (x - end) };
                    let (a, b) = (at(s0), at(s1));
                    let key = self.edge_recs[g.piece as usize].recs()[g.slot].key;
                    out.push(if same {
                        Push { piece: g.piece, key, s: [a, b], d: dp, l: ls, v: vs }
                    } else {
                        Push { piece: g.piece, key, s: [b, a], d: -dp, l: [ls[1], ls[0]], v: [vs[1], vs[0]] }
                    });
                }
            }
        }
        Ok((group_pieces, out))
    }

    /// T-5088: whether every moved track of `pushes` keeps clearance from every other track in the network (at the same
    /// level, with `others` applied as existing spreads), never moving closer into or crossing a neighbour along the
    /// platforms or either S. Crossing tracks on one level are not neighbours (R72): the moved tracks cross them flat,
    /// and only a crossing at the platforms refuses (`PlatformCrossing`). When `allowed` is `Some`, unpushed tracks on
    /// pieces outside `allowed` are skipped (so S-only refreshes do not fail against parallel track drawn after the
    /// spread was stored).
    fn spread_clear(&self, pushes: &[Push], others: &[Push], allowed: Option<&[u32]>) -> bool {
        if pushes.is_empty() { return true; }
        // R72: flat crossings of pushed pieces as `(other_piece, s_on_other, 1 / sin(angle))` for per-sample bands.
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
            let pad = (p.d.abs() + outer_offset_m(n_p) + outer_offset_m(MAX_TRACKS) + TRACK_PITCH_M + 10.0) * k_max;
            let bbox = [x0 - pad, y0 - pad, x1 + pad, y1 + pad];
            let cand = self.grid.in_box(bbox).unwrap_or_else(|| (0..self.edge_count() as u32).collect());
            let near: Vec<(u32, f64, Vec<&Push>, Vec<&Push>)> = cand
                .into_iter()
                .filter(|&f| self.edge_ok(f) && !self.is_crossover_single(f) && (f != ep || n_p > 1 || others.iter().any(|q| q.piece == f)))
                .map(|f| {
                    let nf = self.edge_recs[f as usize].recs().len();
                    let own_f: Vec<&Push> = pushes.iter().filter(|q| q.piece == f).collect();
                    let oth_f: Vec<&Push> = others.iter().filter(|q| q.piece == f).collect();
                    let push_f = own_f.iter().chain(&oth_f).map(|q| q.d.abs()).fold(0.0, f64::max);
                    (f, outer_offset_m(nf) + push_f + TRACK_PITCH_M, own_f, oth_f)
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
                    if flat_cross.iter().any(|&(cf, csf, inv_sin)| cf == f && (sf - csf).abs() <= (outer_offset_m(n_p) + p.d.abs() + *max_f) * inv_sin) { continue; }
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
                        if allowed.is_some_and(|a| !a.contains(&f)) && own_f.is_empty() && dq_other.abs() < 1e-6 {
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

    /// The legs past the first of a way out that a push moving its track `reach` m beyond the platforms' end runs on
    /// into: each whose piece the moved stretch enters, so one the platforms themselves run onto (entered before the
    /// way starts, across an inline node) even with no S beyond (T-5418).
    fn pushed_legs<'a>(&'a self, way: &'a [Leg], reach: f64) -> impl Iterator<Item = &'a Leg> {
        way.iter().skip(1).filter(move |g| g.along(if g.fwd { 0.0 } else { self.edge_len[g.piece as usize] }) < reach)
    }

    /// The pieces `pushed_legs` gives on the way out from `s` along track `slot` of `e`, to test it.
    #[cfg(test)]
    pub(crate) fn pushed_pieces(&self, e: u32, slot: usize, s: f64, fwd: bool, reach: f64) -> Vec<u32> {
        let (way, _) = self.way_out(e, slot, s, fwd, reach + 100.0, None, false);
        self.pushed_legs(&way, reach).map(|g| g.piece).collect()
    }

    /// T-4940 / T-5169: the way out along track `slot` of piece `e` from chainage `s`, toward its b end (`fwd`) or its
    /// a end, piece after piece through the nodes the track carries on through (`track_step`: past crossovers; past
    /// turnouts too on legacy load or where told to (T-5170), or onto a piece of `allowed`), for `reach` m; and whether
    /// it stops sooner.
    fn way_out(&self, e: u32, slot: usize, s: f64, fwd: bool, reach: f64, allowed: Option<&[u32]>, allow_turnout: bool) -> (Vec<Leg>, bool) {
        let mut legs: Vec<Leg> = vec![];
        let (mut p, mut slot, mut from, mut fwd, mut at) = (e, slot, s, fwd, 0.0);
        let through = if !self.spreads_known || allow_turnout { Through::PastTurnout } else { Through::PastCrossover };
        loop {
            let len = if fwd { self.edge_len[p as usize] - from } else { from }.max(0.0);
            legs.push(Leg { piece: p, slot, from, fwd, at, len });
            if at + len >= reach {
                return (legs, false);
            }
            let past_turnout = || self.track_step(p, fwd as usize, slot, Through::PastTurnout).filter(|&(o, _, _)| allowed.is_some_and(|a| a.contains(&o)));
            let next = self.track_step(p, fwd as usize, slot, through).or_else(past_turnout).filter(|&(o, _, _)| !legs.iter().any(|g| g.piece == o));
            let Some((o, which, s)) = next else { return (legs, true) };
            // (a way starting past its piece's end, as from a platform running on across an inline node, starts that far
            // into the next)
            let over = if fwd { from - self.edge_len[p as usize] } else { -from }.max(0.0);
            at += len;
            (p, slot, fwd) = (o, s, which == 0);
            from = if fwd { over } else { self.edge_len[o as usize] - over };
        }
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
                if self.is_loose_end(g.piece, g.fwd as usize, g.slot) {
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
                let (owner, dp_g) = (self.spread_node(po.node), if g.fwd == shift.1 { shift.0 } else { -shift.0 });
                let has_push = spreads.pieces.contains(&g.piece)
                    && spreads.on(g.piece).iter().any(|&i| spreads.pushes[i].0 == owner && spreads.pushes[i].1.key == key && (spreads.pushes[i].1.d - dp_g).abs() < 1e-3);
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
            let (cluster, res, _) = self.compute_station_spread_with(n, false, false, &[], None);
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

    /// T-3976: what laying station `n`'s spread costs, US$M: each moved track rebuilt over the platforms and both S, as its
    /// share of the piece's price per metre. Counted at the station's first stop node only, and 0 where the spread has no
    /// room. `(all, built)`: `all` counts the tracks Construct will have laid (a piece constructed, or in the blueprint and
    /// not switched off), `built` those laid now (a constructed piece, the track not one of its planned ones), so the quote
    /// of a station or piece still to be constructed is `all - built` whatever the pieces' state, and what Construct adds
    /// to the built cost is the same. A spread on blueprint track is priced as on built track, the price of the moved
    /// track's metres, since the one price per metre is all there is. T-4829: with sides held until Construct (`face_plan`),
    /// `all` is the dearer of `built` and the held sides' `all`: Construct lays the held sides, never the tracks of the laid
    /// spread still to lay (on a planned track or a blueprint piece beside), so a held change that takes a spread away is
    /// quoted and charged nothing and refunds nothing, as removing constructed track refunds nothing (SPEC 6.4).
    pub fn spread_split(&self, n: u32) -> (f64, f64) {
        if !self.station_faced(n) || self.spread_node(n) != n {
            return (0.0, 0.0);
        }
        let (owner, members) = self.stored_spread_group(n);
        let stored = self.live_stored_spread(owner);
        if members.len() <= 1 {
            let (all, built) = self.pushes_price(&stored);
            if !self.station_planned(n) {
                return (all, built);
            }
            let planned = self.station_spread_as(n, true).map_or(0.0, |p| self.pushes_price(&p).0);
            return (built.max(planned), built);
        }
        // T-4941, T-5170: coordinated side-by-side stored cluster priced once across its active members.
        // Switched-off blueprint members are excluded from the price; when built and active blueprint stations share
        // a stored cluster, the first built station carries the built-only spread (so placing a blueprint partner
        // never changes built cost) and the first active blueprint station carries the extra spread Construct adds.
        let built_m: Vec<u32> = members.iter().copied().filter(|&m| self.station_built(m)).collect();
        let bp_m: Vec<u32> = members.iter().copied().filter(|&m| !self.station_built(m) && !self.station_off(m)).collect();
        let has_off = built_m.len() + bp_m.len() < members.len();
        if built_m.is_empty() {
            if bp_m.first() != Some(&n) {
                return (0.0, 0.0);
            }
            if !has_off {
                return self.pushes_price(&stored);
            }
            return self.pushes_price(&self.stored_subset_pushes(&stored, &members, &bp_m, true));
        }
        if bp_m.is_empty() {
            if built_m.first() != Some(&n) {
                return (0.0, 0.0);
            }
            let (all, built) = if !has_off {
                self.pushes_price(&stored)
            } else {
                self.pushes_price(&self.stored_subset_pushes(&stored, &members, &built_m, true))
            };
            if !built_m.iter().any(|&m| self.station_planned(m)) {
                return (all, built);
            }
            let planned = self.spread_of_members(&built_m, true, has_off).map_or(0.0, |p| self.pushes_price(&p).0);
            return (built.max(planned), built);
        }
        if built_m.first() == Some(&n) {
            let (all, built) = self.pushes_price(&self.stored_subset_pushes(&stored, &members, &built_m, true));
            if !built_m.iter().any(|&m| self.station_planned(m)) {
                return (all, built);
            }
            let planned = self.spread_of_members(&built_m, true, true).map_or(0.0, |p| self.pushes_price(&p).0);
            (built.max(planned), built)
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

    /// `spread_split` of the moved tracks `pushes`.
    fn pushes_price(&self, pushes: &[Push]) -> (f64, f64) {
        let (mut all, mut built) = (0.0, 0.0);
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
            let price = on / self.edge_len[i].max(1.0) * self.edge_cost[i] / self.edge_recs[i].n().max(1) as f64;
            all += price;
            if self.edge_built[i] && !self.edge_recs[i].recs().iter().any(|r| r.key == p.key && r.planned) {
                built += price;
            }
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
        let (nodes, plats) = self.station_plats_with(sn, true, Some((piece, key)));
        let (all_nodes, all_plats, cluster) = self.expand_cluster(&nodes, plats, true, None);
        let built_m: Vec<u32> = cluster.iter().copied().filter(|&m| self.station_built(m)).collect();
        let mixed = built_m.len() < cluster.len();
        let (before, built_before) = built_m.iter().fold((0.0, 0.0), |(a, b), &m| {
            let (ma, mb) = self.spread_split(m);
            (a + ma, b + mb)
        });
        let pushes = if !mixed {
            let plen = all_plats.first().map_or(self.platform_len(sn) as f64, |p| p.3 * 2.0);
            let mut seamed = vec![];
            self.spread_groups_raw(sn, &all_nodes, &all_plats, plen, true, false, &cluster, true, &[], None, false, &mut seamed)
        } else {
            let mut bnodes = vec![];
            let mut bplats = vec![];
            for &m in &built_m {
                let (mn, mp) = self.station_plats_with(m, true, (m == sn).then_some((piece, key)));
                for x in mn {
                    if !bnodes.contains(&x) {
                        bnodes.push(x);
                    }
                }
                bplats.extend(mp);
            }
            if built_m.len() > 1 {
                bplats.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2)));
            }
            let plen = bplats.first().map_or(0.0, |p| p.3 * 2.0);
            let mut seamed = vec![];
            self.spread_groups_raw(built_m[0], &bnodes, &bplats, plen, true, true, &built_m, false, &[], None, false, &mut seamed)
        };
        let Ok(pushes) = pushes else { return 0.0 };
        let after = built_before.max(self.pushes_price(&pushes).0);
        (after - before).max(0.0)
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

    pub(crate) fn mark_legacy_stations(&mut self) {
        for i in 0..self.stations.len() {
            if let Some(s) = &self.stations[i] {
                let n = s.nodes[0];
                if self.is_unfaced_station(n) {
                    self.station_mut(n).unwrap().legacy = true;
                }
            }
        }
    }

    pub fn is_legacy_station(&self, n: u32) -> bool {
        self.station(n).is_some_and(|s| s.legacy) && self.is_unfaced_station(n)
    }

    pub(crate) fn is_unfaced_station(&self, n: u32) -> bool {
        if !self.node_ok(n) || self.platform_len(n) == 0 || self.trackless(n) || self.station_faced(n) {
            return false;
        }
        let nodes = match self.station_of(n) {
            Some(s) => self.station_nodes(s),
            None => std::slice::from_ref(&n),
        };
        nodes.iter().any(|&m| {
            self.node_ok(m)
                && self.anchor_of(m).is_some()
                && self.node_platforms(m).any(|(_, p)| {
                    matches!(p.at(), Some(PlatformAt::On { piece, key, face, .. })
                        if self.edge_ok(piece)
                            && (face & FACE_SIDES) == 0
                            && face_plan(face) == 0
                            && !face_blueprint(face)
                            && !self.is_looped_single(m, piece, key))
                })
        })
    }

    /// T-5226: number of unique legacy unfaced anchor stations in the network (counted by `spread_node`).
    pub fn legacy_station_count(&self) -> u32 {
        (0..self.node_count() as u32)
            .filter(|&n| self.node_ok(n) && self.spread_node(n) == n && self.is_legacy_station(n))
            .count() as u32
    }

    /// T-5226: `StationData` for stop node `m` with every unfaced non-looped `PlatformAt::On` promoted to its drawn face
    /// (preserving any `face_use`), or `None` if no platform changes.
    pub(crate) fn legacy_upgrade_data(&self, m: u32) -> Option<StationData> {
        let mut d = self.station_data(m)?;
        let right = Self::picture_right(self.node_heading[m as usize]);
        let mut changed = false;
        for p in d.at.all_mut() {
            let PlatformAt::On { piece, key, along: Where::Mid(m_s), face } = p else { continue };
            if !self.edge_ok(*piece)
                || (*face & FACE_SIDES) != 0
                || face_plan(*face) != 0
                || face_blueprint(*face)
                || self.is_looped_single(m, *piece, *key)
            {
                continue;
            }
            let Some(drawn) = self.drawn_face(*piece, *key, *m_s, right) else { continue };
            let u = face_use(*face, false).max(face_use(*face, true));
            *face = with_face_use(drawn, drawn == FACE_RIGHT, u);
            changed = true;
        }
        changed.then_some(d)
    }

    /// T-5226: sorted, deduplicated stop nodes of all unfaced stations overlapping `spans` (`(piece, mid, platform_len)`)
    /// on parallel lanes (`lanes_around`), expanded transitively across overlapping side-by-side unfaced stations so a
    /// coordinated quad or multi-pair cluster upgrades together.
    pub(crate) fn legacy_cluster_around_spans(&self, spans: &[(u32, f64, f64)]) -> Vec<u32> {
        let mut queue: Vec<(u32, f64, f64)> = spans.to_vec();
        let mut seen_roots: Vec<u32> = vec![];
        let mut out_nodes: Vec<u32> = vec![];
        let mut cursor = 0usize;
        while cursor < queue.len() {
            let (e, mid, plen) = queue[cursor];
            cursor += 1;
            if !self.edge_ok(e) || self.edge_vert(e).is_empty() || plen <= 0.0 {
                continue;
            }
            let half = plen / 2.0;
            let (sample, ds) = self.cover_sample(e, mid, half);
            let (lanes, _) = self.lanes_around(e, sample, plen);
            let mut lane_pieces: Vec<u32> = lanes.iter().map(|l| l.piece).collect();
            lane_pieces.sort_unstable();
            lane_pieces.dedup();
            for p in lane_pieces {
                for po in self.platforms_on(p, 0.0) {
                    let sm = self.spread_node(po.node);
                    if seen_roots.contains(&sm) || !self.is_unfaced_station(sm) {
                        continue;
                    }
                    let (m_nodes, m_plats) = self.station_plats(sm, false);
                    let overlaps = m_plats.iter().any(|&(mp, mk, mm, mh, _)| {
                        lanes.iter().any(|l| {
                            let lmid = if l.turned { l.chain + ds } else { l.chain - ds };
                            l.piece == mp && l.key == mk && mm - mh < lmid + half - 1e-6 && mm + mh > lmid - half + 1e-6
                        })
                    });
                    if !overlaps {
                        continue;
                    }
                    seen_roots.push(sm);
                    for &mn in &m_nodes {
                        if !out_nodes.contains(&mn) {
                            out_nodes.push(mn);
                        }
                        for c in self.platform_cover(mn) {
                            queue.push((c.piece, c.mid, self.platform_len(mn) as f64));
                        }
                    }
                }
            }
        }
        out_nodes.sort_unstable();
        out_nodes
    }

    /// T-5226: `legacy_cluster_around_spans` seeded from unfaced station `n` itself.
    pub(crate) fn legacy_cluster_of(&self, n: u32) -> Vec<u32> {
        if !self.is_unfaced_station(n) {
            return vec![];
        }
        let sn = self.spread_node(n);
        let nodes: Vec<u32> = match self.station_of(sn) {
            Some(s) => self.station_nodes(s).to_vec(),
            None => vec![sn],
        };
        let mut spans = vec![];
        for &mn in &nodes {
            for c in self.platform_cover(mn) {
                spans.push((c.piece, c.mid, self.platform_len(mn) as f64));
            }
        }
        let mut out = self.legacy_cluster_around_spans(&spans);
        for mn in nodes {
            if !out.contains(&mn) {
                out.push(mn);
            }
        }
        out.sort_unstable();
        out
    }
}
