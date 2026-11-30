//! T-3976 (notes/T-4758.md stage W1, notes/T-3976.md): platforms take room. A platform edge between two tracks (its
//! face, `PlatformAt::On`) stands on a strip `PLATFORM_STRIP_M` wide, so the tracks side by side at its station, whatever
//! piece they are on, are pushed apart from the station's middle until each gap holding a strip is `TRACK_PITCH_M` plus
//! the strip, an S at each end of the platforms laid for the track's speed. The spread is worked out from the faces
//! whenever it is asked for (none of it is saved), and refused where it has no room (`check_anchor`). The map draws it
//! (T-4828); trains run the moved tracks as before (their length is the piece's).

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
    /// The platforms' span on `piece`, chainage m; the track is moved all along it.
    pub s: [f64; 2],
    /// How far it moves, ground m, to the left of `piece` looking a to b (right negative).
    pub d: f64,
    /// Each S's length along the piece, m, from the span's ends outward.
    pub l: f64,
}

/// T-4828: every station's spread (`Network::spread_all`): each moved track with its station's first stop node, and the
/// pieces they are on, which the map draws track by track (`Network::drawn_by_track`).
#[derive(Default, Debug)]
pub struct Spreads {
    pub pushes: Vec<(u32, Push)>,
    pub pieces: std::collections::HashSet<u32>,
}

/// A face's left and right swapped (the other way along its track), each edge keeping its use (T-3977).
pub fn swap_face(f: u8) -> u8 {
    ((f & FACE_LEFT) << 1) | ((f & FACE_RIGHT) >> 1) | (face_use(f, false) << 4) | (face_use(f, true) << 2)
}

impl Network {
    /// T-3976: `face` (`FACE_LEFT`, `FACE_RIGHT`, stored against the fixed axis) as the left and right of piece `e`
    /// looking a to b at chainage `s`; the same turns a piece's own back.
    pub fn face_on_piece(&self, e: u32, s: f64, face: u8) -> u8 {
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
            let (qa, qb) = (geom::pos_at(self.edge_pieces(f), sf - half), geom::pos_at(self.edge_pieces(f), sf + half));
            let lat = left(px, py, th);
            if [qa, qb].iter().any(|q| (left(q.0, q.1, th) - lat).abs() > LANE_PARALLEL_M * k) {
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
    /// Each S is laid for the speed its track allows over the platforms (`geom::s_len`). `NoRoomToSpread` where a moved
    /// track would come within `TRACK_PITCH_M` of a track past the station's, or an S with `SPREAD_CLEAR_M` beyond it
    /// would pass its piece's end (a node), another station's platform or a ramp, or part from the track it ran beside.
    /// Other stations' faces are not read: two stations side by side on pieces beside each push the other's tracks (T-4941).
    pub fn station_spread(&self, n: u32) -> Result<Vec<Push>, Issue> {
        let nodes: Vec<u32> = match self.station_of(n) {
            Some(s) => self.station_nodes(s).to_vec(),
            None => vec![n],
        };
        // every platform of the station on a live piece: piece, key, faces as that piece's own left and right, and the first one's place
        let mut plats: Vec<(u32, u8, u8)> = vec![];
        let mut first = None;
        for &m in &nodes {
            for (_, p) in self.node_platforms(m) {
                if let Some(PlatformAt::On { piece, key, mid, face }) = p.at {
                    if self.edge_ok(piece) {
                        first = first.or(Some((piece, mid)));
                        plats.push((piece, key, self.face_on_piece(piece, mid, face) & FACE_SIDES));
                    }
                }
            }
        }
        self.spread_of(n, &nodes, &plats, first)
    }

    /// T-4991: `station_spread` for the platforms `plats` (piece, key, faces as that piece's own left and right; `first`
    /// the first one's piece and middle) of a station whose stop nodes are `nodes`: the station tool's ghost asks it for
    /// the platforms a click would add, before they exist. `n` names the station in a refusal.
    pub fn spread_of(&self, n: u32, nodes: &[u32], plats: &[(u32, u8, u8)], first: Option<(u32, f64)>) -> Result<Vec<Push>, Issue> {
        // (a network not derived yet, a load's, has no shapes to read)
        let Some((e, mid)) = first.filter(|&(e, _)| plats.iter().any(|p| p.2 != 0) && !self.edge_vert(e).is_empty()) else { return Ok(vec![]) };
        let plen = self.platform_len(n) as f64;
        let (lanes, outside) = self.lanes_around(e, mid, plen);
        let k = self.k_at(geom::pos_at(self.edge_pieces(e), mid.clamp(0.0, self.edge_len[e as usize])).1);
        // each lane's faces as the left and right of `e` (a piece running against it turned), None where the station has no platform on it
        let faces: Vec<Option<u8>> = lanes
            .iter()
            .map(|l| plats.iter().filter(|p| p.0 == l.piece && p.1 == l.key).fold(None, |a: Option<u8>, p| Some(a.unwrap_or(0) | p.2)).map(|f| if l.turned { swap_face(f) } else { f }))
            .collect();
        let covered: Vec<usize> = (0..lanes.len()).filter(|&i| faces[i].is_some()).collect();
        let (Some(&i0), Some(&i1)) = (covered.first(), covered.last()) else { return Ok(vec![]) };
        let middle = (lanes[i0].off + lanes[i1].off) / 2.0;
        // each lane's move, ground m, to the left of `e`
        let mut shift = vec![0.0f64; lanes.len()];
        for g in 0..lanes.len().saturating_sub(1) {
            let strip = faces[g].is_some_and(|f| f & FACE_RIGHT != 0) || faces[g + 1].is_some_and(|f| f & FACE_LEFT != 0);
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
        let none = Issue::NoRoomToSpread { node: n };
        let last = lanes.len() - 1;
        if outside[0].is_some_and(|o| shift[0] > 1e-6 && (o - lanes[0].off) / k - shift[0] < TRACK_PITCH_M - 1e-6)
            || outside[1].is_some_and(|o| shift[last] < -1e-6 && (lanes[last].off - o) / k + shift[last] < TRACK_PITCH_M - 1e-6)
        {
            return Err(none);
        }
        let half = plen / 2.0;
        let mut out = vec![];
        for (l, &d) in lanes.iter().zip(&shift) {
            if d.abs() < 1e-6 {
                continue;
            }
            let p = l.piece;
            let (len, c) = (self.edge_len[p as usize], l.chain);
            let sl = geom::s_len(d.abs(), self.spread_speed(p, c - half, c + half));
            let (a, b) = (c - half - sl - SPREAD_CLEAR_M, c + half + sl + SPREAD_CLEAR_M);
            if !sl.is_finite() || a < 0.0 || b > len || geom::on_ramp(self.edge_vert(p), a, b) {
                return Err(none);
            }
            // another station's platform in an S (one beside the platforms, as a pair's on an old quad, moves with them)
            let other = |m: &u32| !nodes.contains(m);
            let in_s = |m: u32| {
                let Some((_, mm)) = self.anchor_of(m) else { return false };
                let h = self.platform_len(m) as f64 / 2.0;
                [(a, c - half), (c + half, b)].iter().any(|&(lo, hi)| mm + h > lo && mm - h < hi)
            };
            if self.anchors_on(p).filter(other).any(in_s) {
                return Err(none);
            }
            // a piece beside stays beside `e` over the whole spread
            if p != e {
                let dist = |s: f64| {
                    let (x, y, _) = geom::pos_at(self.edge_pieces(p), s);
                    self.project(e, x, y).1
                };
                let at = dist(c);
                if [a, b].iter().any(|&s| (dist(s) - at).abs() > LANE_PARALLEL_M * k) {
                    return Err(none);
                }
            }
            out.push(Push { piece: p, key: l.key, s: [c - half, c + half], d: if l.turned { -d } else { d }, l: sl });
        }
        Ok(out)
    }

    /// T-3976: the speed an S of piece `e` is laid for beside platforms over chainage `s0` to `s1`, m/s: the least of
    /// the piece's limits there (its kind's and the player's caps, its curves), as fast as its trains may run past them.
    fn spread_speed(&self, e: u32, s0: f64, s1: f64) -> f64 {
        let cap = self.v_cap(e);
        self.edge_limits(e, cap).iter().filter(|l| l.s1 > s0 && l.s0 < s1).map(|l| l.v).fold(cap, f64::min)
    }

    /// T-4828: every station's spread (`station_spread`, at its first stop node; a station with no room has none), worked
    /// out once after each derive, when first asked: the map draws it each state read, and every line's tracks ask which
    /// pieces it moves.
    pub fn spread_all(&self) -> std::sync::Arc<Spreads> {
        if let Some(s) = self.spread_cache.borrow().as_ref() {
            return s.clone();
        }
        let mut out = Spreads::default();
        for n in 0..self.node_count() as u32 {
            if !self.node_ok(n) || self.anchor_of(n).is_none() || self.station_of(n).is_some_and(|s| self.station_nodes(s).first() != Some(&n)) || !self.station_faced(n) {
                continue;
            }
            for p in self.station_spread(n).unwrap_or_default() {
                out.pieces.insert(p.piece);
                out.pushes.push((n, p));
            }
        }
        let s = std::sync::Arc::new(out);
        *self.spread_cache.borrow_mut() = Some(s.clone());
        s
    }

    /// T-3976: whether any platform of station `n` (any of its stop nodes) has a face: no other station has a spread.
    pub fn station_faced(&self, n: u32) -> bool {
        let faced = |m: u32| self.node_platforms(m).any(|(_, p)| matches!(p.at, Some(PlatformAt::On { face, .. }) if face != 0));
        match self.station_of(n) {
            Some(s) => self.station_nodes(s).iter().any(|&m| faced(m)),
            None => faced(n),
        }
    }

    /// T-3976: what laying station `n`'s spread costs, US$M: each moved track rebuilt over the platforms and both S, as its
    /// share of the piece's price per metre. Counted at the station's first stop node only, and 0 where the spread has no
    /// room. `(all, built)`: `all` counts the tracks Construct will have laid (a piece constructed, or in the blueprint and
    /// not switched off), `built` those laid now (a constructed piece, the track not one of its planned ones), so the quote
    /// of a station or piece still to be constructed is `all - built` whatever the pieces' state, and what Construct adds
    /// to the built cost is the same. A spread on blueprint track is priced as on built track, the price of the moved
    /// track's metres, since the one price per metre is all there is.
    pub fn spread_split(&self, n: u32) -> (f64, f64) {
        if !self.station_faced(n) || self.station_of(n).is_some_and(|s| self.station_nodes(s).first() != Some(&n)) {
            return (0.0, 0.0);
        }
        let Ok(pushes) = self.station_spread(n) else { return (0.0, 0.0) };
        let (mut all, mut built) = (0.0, 0.0);
        for p in &pushes {
            let i = p.piece as usize;
            if !self.edge_built[i] && self.edge_off[i] {
                continue;
            }
            let price = (p.s[1] - p.s[0] + 2.0 * p.l) / self.edge_len[i].max(1.0) * self.edge_cost[i] / self.edge_recs[i].n().max(1) as f64;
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
}
