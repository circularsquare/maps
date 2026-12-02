//! T-3976 (notes/T-4758.md stage W1, notes/T-3976.md): platforms take room. A platform edge between two tracks (its
//! face, `PlatformAt::On`) stands on a strip `PLATFORM_STRIP_M` wide, so the tracks side by side at its station, whatever
//! piece they are on, are pushed apart from the station's middle until each gap holding a strip is `TRACK_PITCH_M` plus
//! the strip, an S at each end of the platforms laid for the track's speed, shorter and slower where its room is short
//! (T-4940), running on through plain joints into the pieces past them. The spread is worked out from the faces whenever
//! it is asked for (none of it is saved), and refused where even the slowest S has no room (`check_anchor`). The map draws
//! it (T-4828); trains run the moved tracks at the piece's length, held to each S's speed (`Network::track_limits`).

use super::*;
use crate::track::tracks::{TrackRec, MAX_TRACKS};

/// The most the headings of two pieces side by side may differ by (sin), as `twin::BESIDE_SIN`.
const LANE_SIN: f64 = 0.1;
/// The widest gap between neighbouring tracks that still counts as one station's tracks side by side, ground m: the
/// 8 m `beside_spacing` keeps between the nearest tracks of two pieces drawn beside each other, and a little more.
const LANE_GAP_M: f64 = 8.5;
/// How far one end of a platform's span may sit off the other's lateral position on a piece beside, ground m: further
/// and the pieces part company (a branch) under the platform.
const LANE_PARALLEL_M: f64 = 1.0;
/// Two tracks this near (ground m) are one lane.
const LANE_SAME_M: f64 = 1.0;
/// T-4940: the most pieces a moved track's way out from its platforms runs through (`Network::way_out`).
const WAY_LEGS: usize = 16;
/// T-4940: how often a piece beside is measured against the station's along an S, m.
const BESIDE_STEP_M: f64 = 10.0;
/// T-5088: how often a moved track is checked for clearance against neighbouring tracks along its spread, m.
const CLEAR_STEP_M: f64 = 5.0;
/// T-5088: least centre-to-centre clearance a moved track keeps from an unmoved or oppositely-moved neighbour, ground m.
const CLEAR_OTHER_M: f64 = TRACK_PITCH_M - 0.1;
/// T-5088: least clearance between two tracks moved the same way by one station (allows small arc-length phase shift on curves), ground m.
const CLEAR_SAME_M: f64 = TRACK_PITCH_M - 0.5;
/// T-4940: how far from a new platform another station's spread is read again for room (`Network::spread_blocked`), m:
/// past any platform half, S and clearance (6 m moved at 320 km/h is an S of 415 m).
const SPREAD_LOOK_M: f64 = 1000.0;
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
/// `len` m long, matching `network.ts::spreadAt`. Half-open on a zero-length right S inside the piece (`l[1] == 0 && b < len`)
/// so two adjacent stations sharing a spread across a gap meet without double-counting at their seam.
pub fn push_at(p: &Push, s: f64, len: f64) -> f64 {
    let (a, b, d) = (p.s[0], p.s[1], p.d);
    if s >= a && (s < b || (s <= b && (p.l[1] > 0.0 || b >= len - 1e-6))) {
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
    Station { dist: f64, node: u32, piece: u32, key: u8 },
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

/// T-4828: every station's spread (`Network::spread_all`): each moved track with its station's first stop node, and the
/// pieces they are on, which the map draws track by track (`Network::drawn_by_track`).
#[derive(Default, Debug)]
pub struct Spreads {
    pub pushes: Vec<(u32, Push)>,
    pub pieces: std::collections::HashSet<u32>,
    /// T-4940: per track (piece, key), the stretches of it its S hold trains to: chainage from, to, m/s.
    pub slow: std::collections::HashMap<(u32, u8), Vec<(f64, f64, f64)>>,
    /// T-5124: per station's first stop node (`spread_node`), its pushes, for O(1) `spread_split` and incremental `derive`.
    pub by_node: std::collections::HashMap<u32, Vec<Push>>,
    /// T-4941: for each non-leader station in a coordinated side-by-side spread cluster, its cluster leader's `spread_node`.
    pub cluster_of: std::collections::HashMap<u32, u32>,
}

/// T-4940: the pieces whose pushes differ between two spreads: a line running on one runs other times.
pub fn changed_pieces(was: &Spreads, now: &Spreads) -> Vec<u32> {
    let by_piece = |s: &Spreads| {
        let mut m: std::collections::HashMap<u32, Vec<Push>> = std::collections::HashMap::new();
        for (_, p) in &s.pushes {
            m.entry(p.piece).or_default().push(*p);
        }
        for v in m.values_mut() {
            v.sort_by(|a, b| a.key.cmp(&b.key).then(a.s[0].total_cmp(&b.s[0])));
        }
        m
    };
    let (a, b) = (by_piece(was), by_piece(now));
    let mut out: Vec<u32> = a.keys().chain(b.keys()).copied().filter(|e| a.get(e) != b.get(e)).collect();
    out.sort_unstable();
    out.dedup();
    out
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
    /// T-3976: `face` (`FACE_LEFT`, `FACE_RIGHT`, stored against the fixed axis) as the left and right of piece `e`
    /// looking a to b at chainage `s`; the same turns a piece's own back.
    pub fn face_on_piece(&self, e: u32, s: f64, face: u16) -> u16 {
        let th = geom::pos_at(self.edge_pieces(e), s.clamp(0.0, self.edge_len[e as usize])).2;
        if one_for_travel(th) == 1 { face } else { swap_face(face) }
    }

    /// T-4827: the tracks side by side at chainage `s` of piece `e` over a span `span` m long, left to right looking a to
    /// b: `e`'s own, and those of the live pieces beside it (parallel there and at the span's ends, level, of its kind,
    /// long enough for the span), chained outward while the gap between neighbouring tracks is at most `LANE_GAP_M`.
    /// T-3976: and the offsets of the nearest such track past that run on the left and on the right, where there is one.
    pub fn lanes_around(&self, e: u32, s: f64, span: f64) -> (Vec<Lane>, [Option<f64>; 2]) {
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
        let b = [x - reach, y - reach, x + reach, y + reach];
        let near = self.grid.in_box(b).unwrap_or_else(|| (0..self.edge_count() as u32).collect());
        for f in near {
            if f == e || !self.edge_ok(f) || self.edge_kind[f as usize].spec().family != self.edge_kind[e as usize].spec().family {
                continue;
            }
            let (sf, dist) = self.project(f, x, y);
            let lf = self.edge_len[f as usize];
            if dist > reach || sf - half < 0.0 || sf + half > lf {
                continue;
            }
            let (px, py, thf) = geom::pos_at(self.edge_pieces(f), sf);
            if (thf - th).sin().abs() > LANE_SIN || (geom::height_at(self.edge_vert(f), sf) - h0).abs() > LANE_LEVEL_M {
                continue;
            }
            // parallel over the span: as far to the side of `e` at its ends as at the click, each read square to `e` where it
            // is nearest, so a piece beside a curve is beside it
            let (qa, qb) = (geom::pos_at(self.edge_pieces(f), sf - half), geom::pos_at(self.edge_pieces(f), sf + half));
            let lat = left(px, py, th);
            let aside = |qx: f64, qy: f64| {
                let (ex, ey, eth) = geom::pos_at(self.edge_pieces(e), self.project(e, qx, qy).0);
                super::frame::wrap_dx(qx - ex) * -eth.sin() + (qy - ey) * eth.cos()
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
        }
        lanes.sort_by(|a, b| b.off.total_cmp(&a.off));
        // the run of lanes with no gap over `LANE_GAP_M` that holds the hovered piece's, a lane within `LANE_SAME_M` of its neighbour dropped
        let mut run: Vec<Lane> = vec![];
        let mut out = [None; 2];
        for l in lanes {
            match run.last() {
                Some(p) if p.off - l.off < LANE_SAME_M * k => {
                    if l.piece == e {
                        *run.last_mut().unwrap() = l;
                    }
                }
                Some(p) if p.off - l.off > LANE_GAP_M * k => {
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

    /// T-3976: how the tracks at station `n` (any of its stop nodes) are pushed apart to give its platforms room: each
    /// moved track, none where no platform has a face between two tracks (every station from before faces). The gaps are
    /// read across `lanes_around` at its first platform's piece. A gap with a face in it (a strip) is widened to
    /// `TRACK_PITCH_M` plus the strip, the tracks on the far side of it from the station's middle (the middle of its
    /// outer platforms' tracks) moving out, half each way for a strip at the middle; a gap already that wide moves nothing.
    /// Each S is laid for the speed its track allows over the platforms (`geom::s_len`), on through plain joints its
    /// track carries on through (a push on each piece it reaches, T-4940), and where it and `SPREAD_CLEAR_M` past it would
    /// reach a node it cannot pass, a ramp, another station's platform or where a piece beside parts from the track it
    /// ran beside, it is shorter and laid for the speed that length allows (`Push::v`). `NoRoomToSpread` where a moved
    /// track would come within `TRACK_PITCH_M` of a track past the station's, or an S has less room than the `S_LEAST_V`
    /// length.
    /// T-4941: side-by-side faced stations on adjacent parallel pieces coordinate their spread together as one cluster
    /// so shared gaps take one strip instead of each station pushing the other's tracks.
    /// The sides laid now: what trains run past and the map draws.
    pub fn station_spread(&self, n: u32) -> Result<Vec<Push>, Issue> {
        self.station_spread_as(n, false)
    }

    /// T-4829: `station_spread`, `planned`: with each platform's sides as Construct will leave them (`face_plan`).
    pub fn station_spread_as(&self, n: u32, planned: bool) -> Result<Vec<Push>, Issue> {
        self.station_spread_with_cluster(n, planned).1
    }

    /// T-4941: station `n`'s coordinated spread cluster (sorted `spread_node`s) and its spread pushes.
    fn station_spread_with_cluster(&self, n: u32, planned: bool) -> (Vec<u32>, Result<Vec<Push>, Issue>) {
        let (nodes, plats) = self.station_plats(n, planned);
        let (all_nodes, all_plats, cluster) = self.expand_cluster(&nodes, plats, planned);
        let plen = all_plats.first().map_or(self.platform_len(n) as f64, |p| p.3 * 2.0);
        let res = self.spread_groups_raw(n, &all_nodes, &all_plats, plen, planned, false);
        (cluster, res)
    }

    /// T-4941: the sorted `spread_node`s of the side-by-side spread cluster containing station `n`.
    fn spread_cluster(&self, n: u32, planned: bool) -> Vec<u32> {
        let sn = self.spread_node(n);
        if !self.station_faced(sn) {
            return vec![sn];
        }
        let (nodes, plats) = self.station_plats(sn, planned);
        self.expand_cluster(&nodes, plats, planned).2
    }

    /// Every platform of station `n` on a live piece: stop nodes and `(piece, key, mid, half_len, faces as that piece's left/right)`.
    fn station_plats(&self, n: u32, planned: bool) -> (Vec<u32>, Vec<(u32, u8, f64, f64, u8)>) {
        let nodes: Vec<u32> = match self.station_of(n) {
            Some(s) => self.station_nodes(s).to_vec(),
            None => vec![n],
        };
        let mut plats: Vec<(u32, u8, f64, f64, u8)> = vec![];
        for &m in &nodes {
            let half = self.platform_len(m) as f64 / 2.0;
            for (_, p) in self.node_platforms(m) {
                if let Some(PlatformAt::On { piece, key, mid, face }) = p.at() {
                    if self.edge_ok(piece) && (planned || !face_blueprint(face)) {
                        let f = if planned { face_planned(face) } else { face };
                        plats.push((piece, key, mid, half, (self.face_on_piece(piece, mid, f) & FACE_SIDES) as u8));
                    }
                }
            }
        }
        (nodes, plats)
    }

    /// T-4941: expand a station's `(nodes, plats)` to include any side-by-side faced stations on adjacent parallel pieces
    /// whose platform spans overlap and that also face into a gap between tracks in the same `lanes_around` run.
    fn expand_cluster(&self, nodes: &[u32], plats: Vec<(u32, u8, f64, f64, u8)>, planned: bool) -> (Vec<u32>, Vec<(u32, u8, f64, f64, u8)>, Vec<u32>) {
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
            let (lanes, _) = self.lanes_around(e, mid, half * 2.0);
            if lanes.len() < 2 || !has_inward_face(&lanes, &all_plats) {
                continue;
            }
            let mut lane_pieces: Vec<u32> = lanes.iter().map(|l| l.piece).collect();
            lane_pieces.sort_unstable();
            lane_pieces.dedup();
            for p in lane_pieces {
                for m in self.anchors_on(p) {
                    if all_nodes.contains(&m) {
                        continue;
                    }
                    let sm = self.spread_node(m);
                    if all_nodes.contains(&sm) || !self.station_faced(sm) {
                        continue;
                    }
                    let (m_nodes, m_plats) = self.station_plats(sm, planned);
                    let overlaps = m_plats.iter().any(|&(mp, mk, mm, mh, mf)| {
                        mf != 0 && lanes.iter().any(|l| l.piece == mp && l.key == mk && mm - mh < l.chain + half - 1e-6 && mm + mh > l.chain - half + 1e-6)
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

    /// Each lane around `(e, mid)` over `plen`, its outside neighbours, its faces (in `e`'s frame), its shift (ground m,
    /// left of `e`), and `k` at `(e, mid)`. None when no lane has a platform face.
    fn lane_shifts(&self, e: u32, mid: f64, plen: f64, plats: &[(u32, u8, f64, f64, u8)]) -> Option<(Vec<Lane>, [Option<f64>; 2], Vec<Option<u8>>, Vec<f64>, f64)> {
        let (lanes, outside) = self.lanes_around(e, mid, plen);
        let k = self.k_at(geom::pos_at(self.edge_pieces(e), mid.clamp(0.0, self.edge_len[e as usize])).1);
        let faces: Vec<Option<u8>> = lanes
            .iter()
            .map(|l| plats.iter().filter(|p| p.0 == l.piece && p.1 == l.key).fold(None, |a: Option<u8>, p| Some(a.unwrap_or(0) | p.4)).map(|f| if l.turned { swap_face(u16::from(f)) as u8 } else { f }))
            .collect();
        let covered: Vec<usize> = (0..lanes.len()).filter(|&i| faces[i].is_some()).collect();
        let (Some(&i0), Some(&i1)) = (covered.first(), covered.last()) else { return None };
        let middle = (lanes[i0].off + lanes[i1].off) / 2.0;
        let mut shift = vec![0.0f64; lanes.len()];
        for g in 0..lanes.len().saturating_sub(1) {
            let strip = faces[g].is_some_and(|f| u16::from(f) & FACE_RIGHT != 0) || faces[g + 1].is_some_and(|f| u16::from(f) & FACE_LEFT != 0);
            let push = if strip { TRACK_PITCH_M + PLATFORM_STRIP_M - (lanes[g].off - lanes[g + 1].off) / k } else { 0.0 };
            if push < 1e-6 {
                continue;
            }
            let at = (lanes[g].off + lanes[g + 1].off) / 2.0;
            let (out_left, out_right) = if at > middle + 0.01 * k {
                (push, 0.0)
            } else if at < middle - 0.01 * k {
                (0.0, push)
            } else {
                (push / 2.0, push / 2.0)
            };
            shift[..=g].iter_mut().for_each(|s| *s += out_left);
            shift[g + 1..].iter_mut().for_each(|s| *s -= out_right);
        }
        Some((lanes, outside, faces, shift, k))
    }

    /// T-5089: how far station `m` (and its side-by-side spread cluster, T-4941) wants to push track `(piece, key)` aside
    /// (ground m, left of `piece` looking a to b), read from its faces alone without recursing into `station_spread`.
    fn station_track_shift(&self, m: u32, piece: u32, key: u8, planned: bool) -> f64 {
        if !self.station_faced(m) {
            return 0.0;
        }
        let (nodes, plats) = self.station_plats(m, planned);
        let (_, plats, _) = self.expand_cluster(&nodes, plats, planned);
        if !plats.iter().any(|p| p.4 != 0) {
            return 0.0;
        }
        let mut seen: Vec<u32> = vec![];
        for &(em, _, mid, half, _) in &plats {
            if seen.contains(&em) || self.edge_vert(em).is_empty() {
                continue;
            }
            let Some((lanes, _, _, shift, _)) = self.lane_shifts(em, mid, half * 2.0, &plats) else {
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
    /// those stations' existing cached pushes instead of double-counting them).
    pub fn spread_of_with_nodes(&self, n: u32, nodes: &[u32], plats: &[(u32, u8, f64, u8)], plen: f64) -> (Vec<u32>, Result<Vec<Push>, Issue>) {
        let half = plen / 2.0;
        let with_len: Vec<(u32, u8, f64, f64, u8)> = plats.iter().map(|&(p, k, m, f)| (p, k, m, half, f)).collect();
        let (all_nodes, all_plats, _) = self.expand_cluster(nodes, with_len, false);
        let ref_plen = all_plats.first().map_or(plen, |p| p.3 * 2.0);
        let res = self.spread_groups_raw(n, &all_nodes, &all_plats, ref_plen, false, false);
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
        let (all_nodes, all_plats, _) = self.expand_cluster(nodes, with_len, false);
        let ref_plen = all_plats.first().map_or(plen, |p| p.3 * 2.0);
        let mut seen: Vec<u32> = vec![];
        let mut out: Vec<(u32, u8, f64)> = vec![];
        for &(e, _, mid, half, _) in &all_plats {
            if seen.contains(&e) || !self.edge_ok(e) || self.edge_vert(e).is_empty() {
                continue;
            }
            let group_plen = if half > 0.0 { half * 2.0 } else { ref_plen };
            let Some((lanes, outside, _faces, shift, k)) = self.lane_shifts(e, mid, group_plen, &all_plats) else {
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

    /// T-4941: spread of a specific set of `spread_node`s without expanding further (for `spread_split` on mixed
    /// built/blueprint clusters).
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
        self.spread_groups_raw(members[0], &nodes, &plats, plen, planned, built_only)
    }

    /// T-3979: partition `plats` into parallel groups under `lanes_around`, compute each group's track pushes
    /// independently, and check `spread_clear` across the union so non-parallel legs (wedges, joined stations) each
    /// spread internally without spreading diverging legs apart.
    fn spread_groups_raw(&self, n: u32, nodes: &[u32], plats: &[(u32, u8, f64, f64, u8)], plen: f64, planned: bool, built_only: bool) -> Result<Vec<Push>, Issue> {
        if !plats.iter().any(|p| p.4 != 0) {
            return Ok(vec![]);
        }
        let none = Issue::NoRoomToSpread { node: n };
        let mut seen: Vec<u32> = vec![];
        let mut out: Vec<Push> = vec![];
        for &(e, _, mid, half, _) in plats {
            if seen.contains(&e) || !self.edge_ok(e) || self.edge_vert(e).is_empty() {
                continue;
            }
            let group_plen = if half > 0.0 { half * 2.0 } else { plen };
            let (pieces, pushes) = self.spread_group(n, e, mid, group_plen, nodes, plats, planned, built_only)?;
            for p in pieces {
                if !seen.contains(&p) {
                    seen.push(p);
                }
            }
            if !seen.contains(&e) {
                seen.push(e);
            }
            out.extend(pushes);
        }
        if !self.spread_clear(&out, &[]) {
            return Err(none);
        }
        Ok(out)
    }

    fn spread_group(&self, n: u32, e: u32, mid: f64, plen: f64, nodes: &[u32], plats: &[(u32, u8, f64, f64, u8)], planned: bool, built_only: bool) -> Result<(Vec<u32>, Vec<Push>), Issue> {
        let Some((lanes, outside, faces, shift, k)) = self.lane_shifts(e, mid, plen, plats) else { return Ok((vec![e], vec![])) };
        let group_pieces: Vec<u32> = lanes.iter().map(|l| l.piece).collect();
        let none = Issue::NoRoomToSpread { node: n };
        let last = lanes.len() - 1;
        if outside[0].is_some_and(|o| shift[0] > 1e-6 && (o - lanes[0].off) / k - shift[0] < TRACK_PITCH_M - 1e-6)
            || outside[1].is_some_and(|o| shift[last] < -1e-6 && (lanes[last].off - o) / k + shift[last] < TRACK_PITCH_M - 1e-6)
        {
            return Err(none);
        }
        let half = plen / 2.0;
        // T-4941: for coordinated side-by-side stations of differing platform lengths or slight stagger, cover the
        // union of all cluster platforms in this lane group so every moved track stays spread across all of them
        let (mut rel_lo, mut rel_hi) = (-half, half);
        for l in &lanes {
            for &(pp, pk, pm, ph, _) in plats {
                if pp == l.piece && pk == l.key {
                    let (lo, hi) = if l.turned { (l.chain - (pm + ph), l.chain - (pm - ph)) } else { (pm - ph - l.chain, pm + ph - l.chain) };
                    rel_lo = rel_lo.min(lo);
                    rel_hi = rel_hi.max(hi);
                }
            }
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
                for m in self.anchors_on(p).filter(|m| !nodes.contains(m) && (!built_only || self.station_built(*m))) {
                    let hm = self.platform_len(m) as f64 / 2.0;
                    for (_, plat) in self.node_platforms(m) {
                        if let Some(PlatformAt::On { piece, key: pk, mid: mm, .. }) = plat.at() {
                            if piece == p && pk == l.key && mm - hm < span[1] - 1e-6 && mm + hm > span[0] + 1e-6 {
                                span[0] = span[0].min(mm - hm);
                                span[1] = span[1].max(mm + hm);
                            }
                        }
                    }
                }
            }
            if !full.is_finite() || span[0] < -1e-6 || span[1] > self.edge_len[p as usize] + 1e-6 || geom::on_ramp(self.edge_vert(p), span[0], span[1]) {
                return Err(none);
            }
            let beside = if p == e {
                None
            } else {
                let way = own_way.get_or_insert_with(|| {
                    let mut v = vec![e];
                    let n_e = self.edge_recs[e as usize].recs().len();
                    for slot in 0..n_e {
                        for fwd in [false, true] {
                            v.extend(self.way_out(e, slot, mid, fwd, reach).0.iter().skip(1).map(|g| g.piece));
                        }
                    }
                    v.sort_unstable();
                    v.dedup();
                    v
                });
                let (x, y, _) = geom::pos_at(self.edge_pieces(p), c);
                Some((&way[..], self.project(e, x, y).1))
            };
            // each S as long as the track's speed asks where it has the room, else as long as the room allows down to
            // the `S_LEAST_V` length, at the speed that length allows; T-5089: near a loose end or a matching adjacent
            // spread station where an S does not fit, stay pushed out without rejoining
            let dp = if l.turned { -d } else { d };
            let least = geom::s_len(d.abs(), S_LEAST_V.min(vt));
            let (mut ls, mut vs) = ([full; 2], [vt; 2]);
            let (mut open, mut open_len) = ([false; 2], [0.0; 2]);
            let mut ways: [Vec<Leg>; 2] = [vec![], vec![]];
            for side in 0..2 {
                let fwd = side == 1;
                let (way, ended) = self.way_out(p, l.slot, span[side], fwd, full + SPREAD_CLEAR_M);
                match self.room_out(&way, ended, &nodes, beside, k, built_only) {
                    Stop::Hard(dist) => {
                        let room = dist - SPREAD_CLEAR_M;
                        if !(room >= least - 1e-9) {
                            return Err(none);
                        }
                        if room < full {
                            ls[side] = room;
                            vs[side] = geom::s_speed(room, d.abs()).min(vt);
                        }
                    }
                    Stop::Loose(dist) => {
                        let room = dist - SPREAD_CLEAR_M;
                        if room >= least - 1e-9 {
                            if room < full {
                                ls[side] = room;
                                vs[side] = geom::s_speed(room, d.abs()).min(vt);
                            }
                        } else {
                            open[side] = true;
                            open_len[side] = dist;
                            ls[side] = 0.0;
                        }
                    }
                    Stop::Station { dist, node: m, piece: mp, key: mk } => {
                        let room = dist - SPREAD_CLEAR_M;
                        if room >= least - 1e-9 {
                            if room < full {
                                ls[side] = room;
                                vs[side] = geom::s_speed(room, d.abs()).min(vt);
                            }
                        } else {
                            let d_m = self.station_track_shift(m, mp, mk, planned);
                            let g_m = way.iter().find(|g| g.piece == mp).unwrap();
                            let dp_m = if g_m.fwd == fwd { dp } else { -dp };
                            if (d_m - dp_m).abs() < 1e-3 {
                                open[side] = true;
                                open_len[side] = dist / 2.0;
                                ls[side] = 0.0;
                            } else {
                                return Err(none);
                            }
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
                            return Err(none);
                        }
                        m.ls[side] = need;
                        m.vs[side] = geom::s_speed(need, m.d.abs()).min(m.vt);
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
                            return Err(none);
                        }
                        m.ls[side] = need;
                        m.vs[side] = geom::s_speed(need, m.d.abs()).min(m.vt);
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
                for g in way.iter().skip(1).filter(|g| g.at < reach) {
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
    /// platforms or either S.
    fn spread_clear(&self, pushes: &[Push], others: &[Push]) -> bool {
        if pushes.is_empty() {
            return true;
        }
        let place_m = |r: &TrackRec, i: usize, n: usize| r.off.map_or(((n - 1 - i) as f64 - (n as f64 - 1.0) / 2.0) * TRACK_PITCH_M, |c| c as f64 / 100.0);
        for p in pushes {
            let ep = p.piece;
            let len = self.edge_len[ep as usize];
            let (s_lo, s_hi) = ((p.s[0] - p.l[0]).max(0.0), (p.s[1] + p.l[1]).min(len));
            if s_hi <= s_lo {
                continue;
            }
            let recs_p = self.edge_recs[ep as usize].recs();
            let Some(slot_p) = recs_p.iter().position(|r| r.key == p.key) else { continue };
            let n_p = recs_p.len();
            let base_p = place_m(&recs_p[slot_p], slot_p, n_p);
            let steps = ((s_hi - s_lo) / CLEAR_STEP_M).ceil().max(1.0) as usize;
            let ep_pcs = self.edge_pieces(ep);
            let mut samples: Vec<(f64, f64, f64, f64, f64)> = Vec::with_capacity(steps + 1);
            let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut k_max = 1.0f64;
            for i in 0..=steps {
                let s = s_lo + (s_hi - s_lo) * i as f64 / steps as f64;
                let (x, y, th) = geom::pos_at(ep_pcs, s);
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                let k = self.k_at(y);
                k_max = k_max.max(k);
                samples.push((s, x, y, th, k));
            }
            let pad = (p.d.abs() + outer_offset_m(n_p) + outer_offset_m(MAX_TRACKS) + TRACK_PITCH_M + 10.0) * k_max;
            let bbox = [x0 - pad, y0 - pad, x1 + pad, y1 + pad];
            let cand = self.grid.in_box(bbox).unwrap_or_else(|| (0..self.edge_count() as u32).collect());
            let near: Vec<(u32, f64, Vec<&Push>, Vec<&Push>)> = cand
                .into_iter()
                .filter(|&f| self.edge_ok(f) && (f != ep || n_p > 1 || others.iter().any(|q| q.piece == f)))
                .map(|f| {
                    let nf = self.edge_recs[f as usize].recs().len();
                    let own_f: Vec<&Push> = pushes.iter().filter(|q| q.piece == f).collect();
                    let oth_f: Vec<&Push> = others.iter().filter(|q| q.piece == f).collect();
                    let push_f = own_f.iter().chain(&oth_f).map(|q| q.d.abs()).fold(0.0, f64::max);
                    (f, outer_offset_m(nf) + push_f + TRACK_PITCH_M, own_f, oth_f)
                })
                .collect();
            if near.is_empty() {
                continue;
            }
            let oth_ep: Vec<&Push> = others.iter().filter(|q| q.piece == ep && q.key == p.key).collect();
            let (ea, eb) = (self.edge_a[ep as usize], self.edge_b[ep as usize]);
            for &(s, px, py, th0, k) in &samples {
                let dp = push_at(p, s, len);
                if dp.abs() < 1e-3 {
                    continue;
                }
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
                        for (j, rf) in recs_p.iter().enumerate() {
                            if rf.key == p.key {
                                continue;
                            }
                            let base_f = place_m(rf, j, n_p);
                            let dq_own: f64 = own_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, s, len)).sum();
                            let dq_other: f64 = oth_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, s, len)).sum();
                            let a0 = p0 - (base_f + dq_other);
                            let a1 = p1 - (base_f + dq_other + dq_own);
                            let dist0 = a0.abs();
                            let dist_min = if a0 * a1 <= 0.0 { 0.0 } else { dist0.min(a1.abs()) };
                            let same_way = dq_own.abs() > 1e-6 && dp * dq_own > 0.0;
                            let clear = if same_way { CLEAR_SAME_M } else { CLEAR_OTHER_M };
                            if dist_min < clear && dist_min < dist0 - 0.05 {
                                return false;
                            }
                        }
                        continue;
                    }
                    let (sf, dist_mid) = self.project(f, mx, my);
                    if dist_mid > (dp.abs() * 0.5 + *max_f + 2.0) * k {
                        continue;
                    }
                    let lf = self.edge_len[f as usize];
                    let (fa, fb) = (self.edge_a[f as usize], self.edge_b[f as usize]);
                    if fa == ea || fa == eb || fb == ea || fb == eb {
                        continue;
                    }
                    let z0 = *z0_cache.get_or_insert_with(|| geom::height_at(self.edge_vert(ep), s));
                    let zf = geom::height_at(self.edge_vert(f), sf);
                    if (zf - z0).abs() >= LEVEL_H - 1e-6 {
                        continue;
                    }
                    let (fx, fy, fth) = geom::pos_at(self.edge_pieces(f), sf);
                    let (fnx, fny) = (-fth.sin(), fth.cos());
                    let recs_f = self.edge_recs[f as usize].recs();
                    let nf = recs_f.len();
                    for (j, rf) in recs_f.iter().enumerate() {
                        let base_f = place_m(rf, j, nf);
                        let dq_own: f64 = own_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, sf, lf)).sum();
                        let dq_other: f64 = oth_f.iter().filter(|q| q.key == rf.key).map(|q| push_at(q, sf, lf)).sum();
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

    /// T-5168 / T-5169: per-track continuation for station spread `way_out`. Uses `Network::track_on` (mutual 1-to-1
    /// via saved links, handling plain joints, unaffected parallel tracks, and track-count changes); while spreads are
    /// still re-derived on every edit (until stored spreads land), also steps through a turnout or crossover node onto
    /// a unique same-width continuing piece across the node when all extra ports have fewer tracks (preserving T-5168
    /// branches and manual crossovers inside S-curves while same-width Y-junctions still stop spreads).
    fn spread_track_on(&self, e: u32, end: usize, slot: usize) -> Option<(u32, usize, usize)> {
        if let Some(next) = self.track_on(e, end, slot) {
            return Some(next);
        }
        let node = self.end_node(e, end as u32);
        if !self.node_ok(node) || self.platform_len(node) > 0 {
            return None;
        }
        let p = &self.node_ports[node as usize];
        let mine = p.find(e, end as u32)?;
        let my_side = p.side[mine];
        let m = self.edge_recs[e as usize].n();
        let mut other: Option<(u32, usize)> = None;
        for j in 0..p.n as usize {
            if j == mine {
                continue;
            }
            let (q, qw) = (p.end[j] >> 1, (p.end[j] & 1) as usize);
            if !self.edge_ok(q) {
                return None;
            }
            let qn = self.edge_recs[q as usize].n();
            if qn >= m {
                if p.side[j] == my_side || qn != m || other.is_some() || self.end_node(q, 1 - qw as u32) == node {
                    return None;
                }
                other = Some((q, qw));
            }
        }
        let (o, which) = other?;
        let s = self.joint_slot(e, end, o, which, slot)?;
        let loose = |piece: u32, w: usize, sl: usize| {
            self.edge_recs[piece as usize].recs()[sl].join[w] == crate::track::tracks::Join::Loose
        };
        (!loose(e, end, slot) && !loose(o, which, s)).then_some((o, which, s))
    }

    /// T-4940 / T-5169: the way out along track `slot` of piece `e` from chainage `s`, toward its b end (`fwd`) or its
    /// a end, piece after piece through joints the track carries on through (`spread_track_on`), for `reach` m; and
    /// whether it stops sooner.
    fn way_out(&self, e: u32, slot: usize, s: f64, fwd: bool, reach: f64) -> (Vec<Leg>, bool) {
        let mut legs: Vec<Leg> = vec![];
        let (mut p, mut slot, mut from, mut fwd, mut at) = (e, slot, s, fwd, 0.0);
        loop {
            let len = if fwd { self.edge_len[p as usize] - from } else { from }.max(0.0);
            legs.push(Leg { piece: p, slot, from, fwd, at, len });
            if at + len >= reach {
                return (legs, false);
            }
            let next = self.spread_track_on(p, fwd as usize, slot).filter(|&(o, _, _)| legs.len() < WAY_LEGS && !legs.iter().any(|g| g.piece == o));
            let Some((o, which, s)) = next else { return (legs, true) };
            at += len;
            (p, slot, fwd) = (o, s, which == 0);
            from = if fwd { 0.0 } else { self.edge_len[o as usize] };
        }
    }

    /// T-4940, T-5089: what first limits a moved track's way out from its platforms along `way`: where the way stops
    /// (`ended`: a loose end or a junction/non-plain joint), a platform of a station not of `own` (at a node, or an anchor
    /// on this track inside a piece), a ramp, or (`beside`: the station's track and the pieces it runs on into, and the
    /// track's distance from it at the platforms) where the piece beside parts from the station's track by more than
    /// `LANE_PARALLEL_M` (a branch). `Stop::Hard(INFINITY)` where nothing is in the way.
    fn room_out(&self, way: &[Leg], ended: bool, own: &[u32], beside: Option<(&[u32], f64)>, k: f64, built_only: bool) -> Stop {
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
            // another station's platform on this track (one beside the platforms, as a pair's on an old quad, moves with
            // them; one on other tracks of the piece is not in the way)
            let key = self.edge_recs[g.piece as usize].recs()[g.slot].key;
            for m in self.anchors_on(g.piece).filter(|m| !own.contains(m) && (!built_only || self.station_built(*m))) {
                let h = self.platform_len(m) as f64 / 2.0;
                for (_, p) in self.node_platforms(m) {
                    if let Some(PlatformAt::On { piece, key: k, mid, .. }) = p.at() {
                        if piece == g.piece && k == key && mid + h > lo + 1e-6 && mid - h < hi - 1e-6 {
                            let d_st = first(mid - h, mid + h);
                            if d_st < soft.dist() {
                                soft = Stop::Station { dist: d_st, node: m, piece: g.piece, key };
                            }
                        }
                    }
                }
            }
            if let Some((pieces, gap)) = beside {
                let bound = hard.min(soft.dist());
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

    /// T-3976, T-4940, T-5088: whether station `n` (its first platform on piece `e` at `mid`) leaves a station near it
    /// with a face no room for its spread, or pushes a track into/across a track moved by another nearby station's spread
    /// (`station_spread`, read again as it would be with `n` there; T-4829: and as Construct will lay its sides held
    /// until then, `station_spread_as`).
    pub fn spread_blocked(&self, n: u32, e: u32, mid: f64) -> bool {
        self.spread_blocked_with(n, e, mid, None)
    }

    /// T-5124: `spread_blocked` reusing `n`'s already-computed `(laid, planned)` pushes when available, and reading
    /// nearby stations' spreads from `spread_cache` when warm.
    pub(super) fn spread_blocked_with(&self, n: u32, e: u32, mid: f64, own: Option<(Vec<Push>, Option<Vec<Push>>)>) -> bool {
        let cached = self.spread_cache.borrow().clone();
        let (lanes, _) = self.lanes_around(e, mid, self.platform_len(n) as f64);
        let mut pieces = vec![e];
        for l in &lanes {
            for fwd in [false, true] {
                pieces.extend(self.way_out(l.piece, l.slot, l.chain, fwd, SPREAD_LOOK_M).0.iter().map(|g| g.piece));
            }
        }
        pieces.sort_unstable();
        pieces.dedup();
        let mates = self.station_of(n);
        let mut seen_m: std::collections::HashMap<u32, Vec<Push>> = std::collections::HashMap::new();
        for &p in &pieces {
            for m in self.anchors_on(p) {
                if m == n || (mates.is_some() && self.station_of(m) == mates) || !self.station_faced(m) {
                    continue;
                }
                let sm = self.spread_node(m);
                if seen_m.contains_key(&sm) {
                    continue;
                }
                let pm = match &cached {
                    Some(s) => {
                        let key = s.cluster_of.get(&sm).copied().unwrap_or(sm);
                        match s.by_node.get(&key) {
                            Some(v) => v.clone(),
                            None => return true,
                        }
                    }
                    None => match self.station_spread(sm) {
                        Ok(v) => v,
                        Err(_) => return true,
                    },
                };
                if self.station_planned(sm) && self.station_spread_as(sm, true).is_err() {
                    return true;
                }
                seen_m.insert(sm, pm);
            }
        }
        // T-5088: check clearance against any nearby faced station's spread (including pieces outside `LANE_GAP_M`)
        let mut own_pushes: Vec<Vec<Push>> = vec![];
        if let Some((laid, planned)) = own {
            if !laid.is_empty() {
                own_pushes.push(laid);
            }
            if let Some(p) = planned {
                if !p.is_empty() {
                    own_pushes.push(p);
                }
            }
        } else if self.station_faced(n) {
            let laid = match &cached {
                Some(s) => {
                    let sn = self.spread_node(n);
                    let key = s.cluster_of.get(&sn).copied().unwrap_or(sn);
                    s.by_node.get(&key).cloned()
                }
                None => self.station_spread(n).ok(),
            };
            if let Some(p) = laid {
                if !p.is_empty() {
                    own_pushes.push(p);
                }
            }
            if self.station_planned(n) {
                if let Ok(p) = self.station_spread_as(n, true) {
                    if !p.is_empty() {
                        own_pushes.push(p);
                    }
                }
            }
        }
        if own_pushes.is_empty() {
            return false;
        }
        let mut own_cluster = self.spread_cluster(n, false);
        if self.station_planned(n) {
            own_cluster.extend(self.spread_cluster(n, true));
        }
        let (x, y, _) = geom::pos_at(self.edge_pieces(e), mid.clamp(0.0, self.edge_len[e as usize]));
        let look = SPREAD_LOOK_M * self.k_at(y);
        for m in 0..self.node_count() as u32 {
            if m == n || !self.node_ok(m) || self.anchor_of(m).is_none() || self.spread_node(m) != m || !self.station_faced(m) {
                continue;
            }
            if (mates.is_some() && self.station_of(m) == mates) || own_cluster.contains(&m) {
                continue;
            }
            if super::frame::wrap_dx(self.node_x[m as usize] - x).hypot(self.node_y[m as usize] - y) > look {
                continue;
            }
            if cached.as_ref().is_some_and(|s| s.cluster_of.contains_key(&m)) {
                continue;
            }
            let pm = if let Some(v) = seen_m.get(&m) {
                v.as_slice()
            } else if let Some(s) = &cached {
                let Some(v) = s.by_node.get(&m) else { continue };
                v.as_slice()
            } else {
                let (mc, res) = self.station_spread_with_cluster(m, false);
                if mc.first() != Some(&m) {
                    continue;
                }
                let Ok(v) = res else { continue };
                seen_m.insert(m, v);
                seen_m.get(&m).unwrap().as_slice()
            };
            if !pm.is_empty() && own_pushes.iter().any(|pn| !self.spread_clear(pn, pm)) {
                return true;
            }
            if self.station_planned(m) {
                if let Ok(pmp) = self.station_spread_as(m, true) {
                    if !pmp.is_empty() && own_pushes.iter().any(|pn| !self.spread_clear(pn, &pmp)) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// T-3976: the speed an S of piece `e` is laid for beside platforms over chainage `s0` to `s1`, m/s: the least of
    /// the piece's limits there (its kind's and the player's caps, its curves), as fast as its trains may run past them.
    fn spread_speed(&self, e: u32, s0: f64, s1: f64) -> f64 {
        let cap = self.v_cap(e);
        self.edge_limits(e, cap).iter().filter(|l| l.s1 > s0 && l.s0 < s1).map(|l| l.v).fold(cap, f64::min)
    }

    fn record_station_pushes(&self, out: &mut Spreads, n: u32, pushes: Vec<Push>) {
        for &p in &pushes {
            out.pieces.insert(p.piece);
            let len = self.edge_len[p.piece as usize];
            for (a, b, v) in [(p.s[0] - p.l[0], p.s[0], p.v[0]), (p.s[1], p.s[1] + p.l[1], p.v[1])] {
                let (a, b) = (a.max(0.0), b.min(len));
                if b > a {
                    out.slow.entry((p.piece, p.key)).or_default().push((a, b, v));
                }
            }
            out.pushes.push((n, p));
        }
        out.by_node.insert(n, pushes);
    }

    /// T-5124: clone or restore the cached `Spreads` across temporary trials and sketches.
    pub(crate) fn spread_cache_cloned(&self) -> Option<std::sync::Arc<Spreads>> {
        self.spread_cache.borrow().clone()
    }
    pub(crate) fn restore_spread_cache(&self, s: Option<std::sync::Arc<Spreads>>) {
        *self.spread_cache.borrow_mut() = s;
    }

    /// T-5124: incrementally update `prev` after `derive` touched `touched_edges` (sorted), `touched_nodes` (sorted),
    /// and an optional padded box `(cx, cy, half_w, half_h)` covering touched geometry. Untouched stations keep their
    /// cached pushes without recomputing `station_spread`.
    pub(super) fn spread_update(
        &self,
        prev: std::sync::Arc<Spreads>,
        touched_edges: &[u32],
        touched_nodes: &[u32],
        region: Option<(f64, f64, f64, f64)>,
    ) -> std::sync::Arc<Spreads> {
        let in_region = |n: u32| {
            region.is_some_and(|(cx, cy, hw, hh)| {
                let i = n as usize;
                super::frame::wrap_dx(self.node_x[i] - cx).abs() <= hw && (self.node_y[i] - cy).abs() <= hh
            })
        };
        let mut dirty: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for (&n, pushes) in &prev.by_node {
            let live = self.node_ok(n) && self.anchor_of(n).is_some() && self.spread_node(n) == n && self.station_faced(n);
            if !live
                || in_region(n)
                || pushes.iter().any(|p| touched_edges.binary_search(&p.piece).is_ok())
                || self.station_of(n).map_or(
                    touched_nodes.binary_search(&n).is_ok(),
                    |s| self.station_nodes(s).iter().any(|m| touched_nodes.binary_search(m).is_ok()),
                )
            {
                dirty.insert(n);
            }
        }
        for (&m, &leader) in &prev.cluster_of {
            let live = self.node_ok(m) && self.anchor_of(m).is_some() && self.spread_node(m) == m && self.station_faced(m);
            if !live
                || dirty.contains(&leader)
                || in_region(m)
                || self.station_of(m).map_or(
                    touched_nodes.binary_search(&m).is_ok(),
                    |s| self.station_nodes(s).iter().any(|x| touched_nodes.binary_search(x).is_ok()),
                )
            {
                dirty.insert(leader);
                dirty.insert(m);
            }
        }
        for &n in touched_nodes {
            if self.node_ok(n) && self.anchor_of(n).is_some() && self.station_faced(n) {
                for m in self.spread_cluster(n, false) {
                    dirty.insert(m);
                }
            }
        }
        if region.is_some() {
            for n in 0..self.node_count() as u32 {
                if !self.node_alive[n as usize] || !in_region(n) {
                    continue;
                }
                if self.anchor_of(n).is_some() && self.spread_node(n) == n && self.station_faced(n) {
                    dirty.insert(n);
                }
            }
        }
        // T-4941: if a cluster leader became dirty, mark all its previous cluster members dirty too so a surviving
        // partner is recomputed as the new leader if the old leader was deleted or separated
        let extra: Vec<u32> = prev.cluster_of.iter().filter(|&(_, l)| dirty.contains(l)).map(|(&m, _)| m).collect();
        dirty.extend(extra);
        if dirty.is_empty() {
            *self.spread_cache.borrow_mut() = Some(prev.clone());
            return prev;
        }
        let mut out = Spreads::default();
        for (&n, pushes) in &prev.by_node {
            if !dirty.contains(&n) {
                self.record_station_pushes(&mut out, n, pushes.clone());
            }
        }
        for (&m, &leader) in &prev.cluster_of {
            if !dirty.contains(&leader) && !dirty.contains(&m) {
                out.cluster_of.insert(m, leader);
            }
        }
        let mut todo: Vec<u32> = dirty.into_iter().collect();
        todo.sort_unstable();
        let mut done: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for n in todo {
            if done.contains(&n) || !self.node_ok(n) || self.anchor_of(n).is_none() || self.spread_node(n) != n || !self.station_faced(n) {
                continue;
            }
            let (cluster, res) = self.station_spread_with_cluster(n, false);
            let leader = cluster.first().copied().unwrap_or(n);
            if leader != n && out.by_node.contains_key(&leader) {
                out.cluster_of.insert(n, leader);
                continue;
            }
            if leader != n {
                continue;
            }
            if let Ok(pushes) = res {
                self.record_station_pushes(&mut out, leader, pushes);
                for &m in cluster.iter().skip(1) {
                    out.cluster_of.insert(m, leader);
                    done.insert(m);
                }
            }
        }
        let s = std::sync::Arc::new(out);
        *self.spread_cache.borrow_mut() = Some(s.clone());
        s
    }

    /// T-4828: every station's spread (`station_spread`, at its first stop node; a station with no room has none), worked
    /// out once after each derive, when first asked: the map draws it each state read, and every line's tracks ask which
    /// pieces it moves.
    pub fn spread_all(&self) -> std::sync::Arc<Spreads> {
        if let Some(s) = self.spread_cache.borrow().as_ref() {
            return s.clone();
        }
        let mut out = Spreads::default();
        let mut done: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for n in 0..self.node_count() as u32 {
            if done.contains(&n) || !self.node_ok(n) || self.anchor_of(n).is_none() || self.spread_node(n) != n || !self.station_faced(n) {
                continue;
            }
            let (cluster, res) = self.station_spread_with_cluster(n, false);
            let leader = cluster.first().copied().unwrap_or(n);
            if leader != n {
                continue;
            }
            if let Ok(pushes) = res {
                self.record_station_pushes(&mut out, leader, pushes);
                for &m in cluster.iter().skip(1) {
                    out.cluster_of.insert(m, leader);
                    done.insert(m);
                }
            }
        }
        let s = std::sync::Arc::new(out);
        *self.spread_cache.borrow_mut() = Some(s.clone());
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
        let cached = self.spread_cache.borrow().clone();
        let in_multi = cached.as_ref().map_or(true, |s| s.cluster_of.contains_key(&n) || s.cluster_of.values().any(|&l| l == n));
        if !in_multi {
            let (all, built) = if let Some(s) = cached.as_ref().filter(|_| self.anchor_of(n).is_some()) {
                match s.by_node.get(&n) {
                    Some(pushes) => self.pushes_price(pushes),
                    None => return (0.0, 0.0),
                }
            } else {
                let Ok(pushes) = self.station_spread(n) else { return (0.0, 0.0) };
                self.pushes_price(&pushes)
            };
            if !self.station_planned(n) {
                return (all, built);
            }
            let planned = self.station_spread_as(n, true).map_or(0.0, |p| self.pushes_price(&p).0);
            return (built.max(planned), built);
        }
        let cluster = self.spread_cluster(n, false);
        if cluster.len() <= 1 {
            let (all, built) = match self.station_spread(n) {
                Ok(pushes) => self.pushes_price(&pushes),
                Err(_) => return (0.0, 0.0),
            };
            if !self.station_planned(n) {
                return (all, built);
            }
            let planned = self.station_spread_as(n, true).map_or(0.0, |p| self.pushes_price(&p).0);
            return (built.max(planned), built);
        }
        // T-4941: side-by-side cluster priced once across its members. When built and blueprint stations share a
        // cluster, the first built station carries the built-only spread (so placing a blueprint partner never changes
        // built cost) and the first active blueprint station carries the extra spread Construct will add.
        let built_m: Vec<u32> = cluster.iter().copied().filter(|&m| self.station_built(m)).collect();
        let bp_m: Vec<u32> = cluster.iter().copied().filter(|&m| !self.station_built(m) && !self.station_off(m)).collect();
        if built_m.is_empty() {
            if bp_m.first() != Some(&n) {
                return (0.0, 0.0);
            }
            return self.spread_of_members(&bp_m, false, false).map_or((0.0, 0.0), |p| self.pushes_price(&p));
        }
        if bp_m.is_empty() {
            if built_m.first() != Some(&n) {
                return (0.0, 0.0);
            }
            let (all, built) = self.spread_of_members(&built_m, false, false).map_or((0.0, 0.0), |p| self.pushes_price(&p));
            if !built_m.iter().any(|&m| self.station_planned(m)) {
                return (all, built);
            }
            let planned = self.spread_of_members(&built_m, true, false).map_or(0.0, |p| self.pushes_price(&p).0);
            return (built.max(planned), built);
        }
        if built_m.first() == Some(&n) {
            let (all, built) = self.spread_of_members(&built_m, false, true).map_or((0.0, 0.0), |p| self.pushes_price(&p));
            if !built_m.iter().any(|&m| self.station_planned(m)) {
                return (all, built);
            }
            let planned = self.spread_of_members(&built_m, true, true).map_or(0.0, |p| self.pushes_price(&p).0);
            (built.max(planned), built)
        } else if bp_m.first() == Some(&n) {
            let b_all = self.spread_of_members(&built_m, false, true).map_or(0.0, |p| self.pushes_price(&p).0);
            let mut active = built_m;
            active.extend(bp_m);
            active.sort_unstable();
            let f_all = self.spread_of_members(&active, false, false).map_or(0.0, |p| self.pushes_price(&p).0);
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
        let (nodes, mut plats) = self.station_plats(sn, true);
        let Some(p) = plats.iter_mut().find(|p| p.0 == piece && p.1 == key) else {
            return 0.0;
        };
        if p.4 == FACE_SIDES as u8 {
            return 0.0;
        }
        p.4 = FACE_SIDES as u8;
        let (all_nodes, all_plats, cluster) = self.expand_cluster(&nodes, plats, true);
        let built_m: Vec<u32> = cluster.iter().copied().filter(|&m| self.station_built(m)).collect();
        let mixed = built_m.len() < cluster.len();
        let (before, built_before) = built_m.iter().fold((0.0, 0.0), |(a, b), &m| {
            let (ma, mb) = self.spread_split(m);
            (a + ma, b + mb)
        });
        let pushes = if !mixed {
            let plen = all_plats.first().map_or(self.platform_len(sn) as f64, |p| p.3 * 2.0);
            self.spread_groups_raw(sn, &all_nodes, &all_plats, plen, true, false)
        } else {
            let mut bnodes = vec![];
            let mut bplats = vec![];
            for &m in &built_m {
                let (mn, mut mp) = self.station_plats(m, true);
                if m == sn {
                    if let Some(p) = mp.iter_mut().find(|p| p.0 == piece && p.1 == key) {
                        p.4 = FACE_SIDES as u8;
                    }
                }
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
            self.spread_groups_raw(built_m[0], &bnodes, &bplats, plen, true, true)
        };
        let Ok(pushes) = pushes else { return 0.0 };
        let after = built_before.max(self.pushes_price(&pushes).0);
        (after - before).max(0.0)
    }
}
