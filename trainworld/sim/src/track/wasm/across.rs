//! T-4827: one station across tracks of several pieces. The tracks side by side at a click (the hovered piece's and the
//! pieces parallel to it, an old two-pair quad's other pair, a double drawn beside a double), the station tool's
//! window over them (T-4774), and each covered piece's part of it as a slot mask (`Pick::mask`).

use super::draw::{Pick, TEMPLATE_SINGLE};
use super::*;
use crate::track::net::{PlatformAt, PlatformsAt};
use crate::track::tracks::MAX_TRACKS;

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

/// A track of the tracks side by side at a click.
#[derive(Clone, Copy, Debug)]
pub(super) struct Lane {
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

/// A covered piece's part of the window: the piece, the chainage its platforms are centred on, its slots (bit i: slot i).
pub(super) type Part = (u32, f64, u32);

fn key_of(p: &PlatformAt) -> Option<u8> {
    match p {
        PlatformAt::On { key, .. } => Some(*key),
        _ => None,
    }
}

/// The slots of `mask`, ascending.
pub(super) fn slots_of(mask: u32) -> Vec<usize> {
    (0..MAX_TRACKS).filter(|&i| mask >> i & 1 != 0).collect()
}

impl TrackApi {
    /// The tracks side by side at chainage `s` of piece `e` for a platform `platform` m long, left to right looking a to b:
    /// `e`'s own, and those of the live pieces beside it (parallel there and at the platform's ends, level, of its kind,
    /// long enough for the platform), chained outward while the gap between neighbouring tracks is at most `LANE_GAP_M`.
    pub(super) fn lanes_at(&self, e: u32, s: f64, platform: u16) -> Vec<Lane> {
        let net = &self.w.net;
        let len = net.edge_len[e as usize];
        let s = s.clamp(0.0, len);
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), s);
        let k = net.k_at(y);
        let pitch = TRACK_PITCH_M * k;
        let half = platform as f64 / 2.0;
        let h0 = geom::height_at(net.edge_vert(e), s);
        let left = |px: f64, py: f64, th: f64| crate::track::frame::wrap_dx(px - x) * -th.sin() + (py - y) * th.cos();
        let n = net.edge_recs[e as usize].recs().len();
        let mut lanes: Vec<Lane> = (0..n)
            .map(|i| Lane { piece: e, chain: s, slot: i, key: net.edge_recs[e as usize].recs()[i].key, off: ((n - 1 - i) as f64 - (n as f64 - 1.0) / 2.0) * pitch, turned: false })
            .collect();
        let reach = MAX_TRACKS as f64 * LANE_GAP_M * k;
        let b = [x - reach, y - reach, x + reach, y + reach];
        let near = net.grid.in_box(b).unwrap_or_else(|| (0..net.edge_count() as u32).collect());
        for f in near {
            if f == e || !net.edge_ok(f) || net.edge_crossover[f as usize] || net.edge_kind[f as usize].spec().family != net.edge_kind[e as usize].spec().family {
                continue;
            }
            let (sf, dist) = net.project(f, x, y);
            let lf = net.edge_len[f as usize];
            if dist > reach || sf - half < 0.0 || sf + half > lf {
                continue;
            }
            let (px, py, thf) = geom::pos_at(net.edge_pieces(f), sf);
            if (thf - th).sin().abs() > LANE_SIN || (geom::height_at(net.edge_vert(f), sf) - h0).abs() > LANE_LEVEL_M {
                continue;
            }
            let (qa, qb) = (geom::pos_at(net.edge_pieces(f), sf - half), geom::pos_at(net.edge_pieces(f), sf + half));
            let lat = left(px, py, th);
            if [qa, qb].iter().any(|q| (left(q.0, q.1, th) - lat).abs() > LANE_PARALLEL_M * k) {
                continue;
            }
            let turned = (thf - th).cos() < 0.0;
            let nf = net.edge_recs[f as usize].recs().len();
            for (i, r) in net.edge_recs[f as usize].recs().iter().enumerate() {
                let own = ((nf - 1 - i) as f64 - (nf as f64 - 1.0) / 2.0) * pitch;
                lanes.push(Lane { piece: f, chain: sf, slot: i, key: r.key, off: lat + if turned { -own } else { own }, turned });
            }
        }
        lanes.sort_by(|a, b| b.off.total_cmp(&a.off));
        // the run of lanes with no gap over `LANE_GAP_M` that holds the hovered piece's, a lane within `LANE_SAME_M` of its neighbour dropped
        let mut run: Vec<Lane> = vec![];
        for l in lanes {
            match run.last() {
                Some(p) if p.off - l.off < LANE_SAME_M * k => {
                    if l.piece == e {
                        *run.last_mut().unwrap() = l;
                    }
                }
                Some(p) if p.off - l.off > LANE_GAP_M * k => {
                    if run.iter().any(|r| r.piece == e) {
                        break;
                    }
                    run.clear();
                    run.push(l);
                }
                _ => run.push(l),
            }
        }
        run
    }

    /// The window of `count` lanes the pointer `pt` picks among `lanes` (T-4774's rule over the lanes: its start is the lane
    /// under the pointer less half the count, rounded down, kept inside), as its first lane's index and its size. The
    /// pointer's place between lanes reads across their own offsets.
    pub(super) fn lane_window(&self, e: u32, s: f64, lanes: &[Lane], count: usize, pt: [f64; 2]) -> (usize, usize) {
        let net = &self.w.net;
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), s.clamp(0.0, net.edge_len[e as usize]));
        let pitch = TRACK_PITCH_M * net.k_at(y);
        let lp = crate::track::frame::wrap_dx(pt[0] - x) * -th.sin() + (pt[1] - y) * th.cos();
        let m = lanes.len();
        let u = match lanes.iter().position(|l| l.off < lp) {
            Some(0) => (lanes[0].off - lp) / pitch,
            Some(j) => j as f64 - 1.0 + (lanes[j - 1].off - lp) / (lanes[j - 1].off - lanes[j].off),
            None => m as f64 - 1.0 + (lanes[m - 1].off - lp) / pitch,
        };
        let c = count.clamp(2, MAX_TRACKS).min(m);
        (((u + 1.0 - c as f64 / 2.0).floor().max(0.0) as usize).min(m - c), c)
    }

    /// T-4827: the pieces the station tool's window covers where it is not wholly on piece `e` (the click's), each with
    /// its slots and its chainage: None where it is (the station is placed on `e` as before), where there is no pointer or
    /// the template is one platform, or where no piece is beside `e`.
    pub(super) fn across_parts(&self, e: u32, s: f64, platform: u16, pick: Pick) -> Option<Vec<Part>> {
        let pt = pick.pt.filter(|_| pick.template != TEMPLATE_SINGLE && pick.mask == 0)?;
        if !self.w.net.edge_ok(e) {
            return None;
        }
        let lanes = self.lanes_at(e, s, platform);
        if lanes.iter().all(|l| l.piece == e) {
            return None;
        }
        let (first, c) = self.lane_window(e, s, &lanes, (pick.count as usize).max(2), pt);
        let mut parts: Vec<Part> = vec![];
        for l in &lanes[first..first + c] {
            match parts.iter_mut().find(|p| p.0 == l.piece) {
                Some(p) => p.2 |= 1 << l.slot,
                None => parts.push((l.piece, l.chain, 1 << l.slot)),
            }
        }
        (!(parts.len() == 1 && parts[0].0 == e)).then_some(parts)
    }

    /// The platforms a station lays on piece `e` over the tracks in `window` (slots, ascending), their middle at `mid`, and
    /// its `StationData::one`: on two or more tracks the axis two by `window_axis` and the rest extras; on one track that
    /// track's platform, on the axis place of the way it runs (the first, where it runs both).
    pub(super) fn part_platforms(&self, e: u32, mid: f64, window: &[usize]) -> (PlatformsAt, u8) {
        let net = &self.w.net;
        let recs = net.edge_recs[e as usize].recs();
        let ways = net.slot_ways(e);
        let th = geom::pos_at(net.edge_pieces(e), mid.clamp(0.0, net.edge_len[e as usize])).2;
        let along = crate::track::net::one_for_travel(th);
        let on = |s: usize| PlatformAt::On { piece: e, key: recs[s].key, mid };
        if let [j] = *window {
            let w = ways.get(j).copied().unwrap_or(0);
            let k = (0..2).find(|&k| w & Network::platform_way(along, k) != 0).unwrap_or(0);
            let mut axis = [None; 2];
            axis[k] = Some(on(j));
            return (axis.into(), k as u8 + 1);
        }
        let axis = draw::window_axis(window, &ways, along, net.right_hand);
        (PlatformsAt { axis: axis.map(|s| s.map(on)), extra: window.iter().copied().filter(|&s| !axis.contains(&Some(s))).map(on).collect() }, 0)
    }
    /// T-4827: one station across the pieces of `parts` (`across_parts`): an anchor on each, platforms on the tracks of its part, all
    /// stops of one station. Where a covered piece has a station there already its platforms are added to it
    /// (`join_op`), and the new anchors join that station if it is still a blueprint with no upgrades (they share its built
    /// flag and upgrades), else are a station of their own named alike. One undoable edit.
    pub(super) fn station_across(&mut self, parts: &[Part], st: &StationData, dry: bool, pick: Pick) -> u32 {
        let net = &self.w.net;
        // a covered piece whose station there has platforms on all its part's tracks adds nothing and is left out
        let mut parts_in: Vec<Part> = vec![];
        let (mut joined, mut full) = (None, None);
        for &(p, s, mask) in parts {
            let pk = Pick { mask, ..pick };
            if let Some(m) = self.anchor_joined(p, s, st.platform, pk) {
                joined = joined.or(Some(m));
                let (Some(d), Some((_, mid))) = (net.station_data(m), net.anchor_of(m)) else { continue };
                let have: Vec<u8> = d.at.all().filter_map(key_of).collect();
                if self.template_at(p, mid, d.one, pk).all().filter_map(key_of).all(|k| have.contains(&k)) {
                    full = Some(m);
                    continue;
                }
            }
            parts_in.push((p, s, mask));
        }
        let parts = &parts_in[..];
        if parts.is_empty() {
            return self.refuse(Issue::PlatformsThere { node: full.unwrap_or(u32::MAX) });
        }
        let shared = joined.and_then(|m| net.station_of(m).zip(net.station_data(m))).filter(|(_, d)| !d.built && d.upgrades == 0);
        let st = match shared {
            Some((id, d)) => StationData { platform: st.platform, one: 0, at: Default::default(), id: Some(id), ..d },
            None => StationData { id: Some(net.next_station_id()), ..st.clone() },
        };
        let at: Vec<(u32, f64)> = parts.iter().map(|p| (p.0, p.1)).collect();
        let masks: Vec<u32> = parts.iter().map(|p| p.2).collect();
        self.station_ops(None, &at, &masks, &st, dry, true, pick)
    }

    /// T-4827: `station_pick`'s rows where the window covers pieces beside: every track side by side, left to right, each
    /// with its platform's ends (along its own piece, ends in the hovered piece's direction), way (in that direction),
    /// state and offset.
    pub(super) fn station_pick_across(&self, e: u32, s: f64, platform: u16, parts: &[Part], pick: Pick) -> Vec<f64> {
        let net = &self.w.net;
        // per covered piece: its platforms' middle, the keys it has and those it would get
        let mut joined = -1.0;
        let mut plan: Vec<(u32, f64, Vec<u8>, Vec<u8>)> = vec![];
        for &(p, sp, mask) in parts {
            let pk = Pick { mask, ..pick };
            let (mid, have) = match self.anchor_joined(p, sp, platform, pk) {
                Some(m) => {
                    let Some((d, mid)) = net.station_data(m).zip(net.anchor_of(m).map(|x| x.1)) else { return vec![] };
                    if joined < 0.0 {
                        joined = m as f64;
                    }
                    (mid, d.at.all().filter_map(key_of).collect())
                }
                None => (sp, vec![]),
            };
            let want = self.template_at(p, mid, 0, pk).all().filter_map(key_of).collect();
            plan.push((p, mid, have, want));
        }
        let lanes = self.lanes_at(e, s, platform);
        let half = platform as f64 / 2.0;
        let kh = net.k_at(geom::pos_at(net.edge_pieces(e), s.clamp(0.0, net.edge_len[e as usize])).1);
        let mut out = vec![joined, lanes.len() as f64];
        for l in &lanes {
            let (mid, have, want) = plan.iter().find(|q| q.0 == l.piece).map_or((l.chain, &[][..], &[][..]), |q| (q.1, q.2.as_slice(), q.3.as_slice()));
            let len = net.edge_len[l.piece as usize];
            let at = |c: f64| geom::pos_at(net.edge_pieces(l.piece), c.clamp(0.0, len));
            let n = net.edge_recs[l.piece as usize].recs().len();
            let k = net.k_at(at(mid).1);
            let own = ((n - 1 - l.slot) as f64 - (n as f64 - 1.0) / 2.0) * TRACK_PITCH_M * k;
            let (mut a, mut b) = (at(mid - half), at(mid + half));
            if l.turned {
                (a, b) = (b, a);
            }
            let w = net.slot_ways(l.piece).get(l.slot).copied().unwrap_or(0);
            let (ab, ba) = if l.turned { (crate::track::compile::WAY_BA, crate::track::compile::WAY_AB) } else { (crate::track::compile::WAY_AB, crate::track::compile::WAY_BA) };
            let way = (w & ab != 0) as u8 + 2 * (w & ba != 0) as u8;
            let state = if have.contains(&l.key) { 2.0 } else if want.contains(&l.key) { 1.0 } else { 0.0 };
            out.extend([a.0 - own * a.2.sin(), a.1 + own * a.2.cos(), b.0 - own * b.2.sin(), b.1 + own * b.2.cos(), way as f64, state, l.off / kh]);
        }
        out
    }
}
