//! T-4827: one station across tracks of several pieces. The tracks side by side at a click (the hovered piece's and the
//! pieces parallel to it, an old two-pair quad's other pair, a double drawn beside a double), the station tool's
//! window over them (T-4774), and each covered piece's part of it as a slot mask (`Pick::mask`).

use super::draw::{template_faces, Pick, TEMPLATE_SINGLE};
use super::*;
use crate::track::net::{face_planned, spread_face_swap, Lane, PlatformAt, PlatformsAt, Push, FACE_SIDES};
use crate::track::tracks::MAX_TRACKS;

/// A covered piece's part of the window: the piece, the chainage its platforms are centred on, its slots (bit i: slot i)
/// and their faces (T-3976: two bits a slot from bit 2i, the piece's own left and right, `template_faces`).
pub(super) type Part = (u32, f64, u32, u32);

fn key_of(p: &PlatformAt) -> Option<u8> {
    match p {
        PlatformAt::On { key, .. } => Some(*key),
        _ => None,
    }
}

/// T-5034: the fractional index, among tracks side by side at offsets `offs` (left first, falling), of the place `lp`:
/// between two it reads across their own gap, past the outer ones `pitch` a track.
pub(super) fn slot_at(offs: &[f64], lp: f64, pitch: f64) -> f64 {
    let m = offs.len();
    match offs.iter().position(|&o| o < lp) {
        Some(0) => (offs[0] - lp) / pitch,
        Some(j) => j as f64 - 1.0 + (offs[j - 1] - lp) / (offs[j - 1] - offs[j]),
        None => m as f64 - 1.0 + (offs[m.saturating_sub(1)] - lp) / pitch,
    }
}

/// The slots of `mask`, ascending.
pub(super) fn slots_of(mask: u32) -> Vec<usize> {
    (0..MAX_TRACKS).filter(|&i| mask >> i & 1 != 0).collect()
}

impl TrackApi {
    fn pick_spread_inputs(&self, joined: Option<u32>, new: &[PlatformAt], platform: u16) -> (Vec<u32>, Vec<(u32, u8, f64, u8)>, f64) {
        let net = &self.w.net;
        let nodes: Vec<u32> = joined.map(|m| net.station_of(m).map_or(vec![m], |s| net.station_nodes(s).to_vec())).unwrap_or_default();
        let mut plats = vec![];
        let all = nodes.iter().flat_map(|&m| net.node_platforms(m).filter_map(|(_, p)| p.at)).chain(new.iter().copied());
        for p in all {
            if let PlatformAt::On { piece, key, mid, face } = p {
                if net.edge_ok(piece) {
                    plats.push((piece, key, mid, (net.face_on_piece(piece, mid, face_planned(face)) & FACE_SIDES) as u8));
                }
            }
        }
        let plen = joined.map(|m| net.platform_len(m)).filter(|&l| l > 0).unwrap_or(platform) as f64;
        (nodes, plats, plen)
    }

    /// T-4991: the tracks the platforms of a station tool pick (`new`, what `template_at` gives) would push apart, with the
    /// station `joined` they are added to (its own platforms count too): the spread `station_spread` gives once placed; none
    /// where there is no room (the ghost shows the refusal itself).
    pub(super) fn pick_pushes(&self, joined: Option<u32>, new: &[PlatformAt], platform: u16) -> (Vec<Push>, Vec<u32>) {
        let (nodes, plats, plen) = self.pick_spread_inputs(joined, new, platform);
        match self.w.net.spread_of_with_nodes(u32::MAX, &nodes, &plats, plen) {
            (cluster_nodes, Ok(pushes)) => (pushes, cluster_nodes),
            (_, Err(_)) => (vec![], nodes),
        }
    }

    /// Track shift `(piece, key, d)` and cluster nodes for `station_pick`: skips `spread_clear` when `fast` is true
    /// (caller already validated the placement via `trial_check`).
    pub(super) fn pick_shifts(&self, joined: Option<u32>, new: &[PlatformAt], platform: u16, fast: bool) -> (Vec<(u32, u8, f64)>, Vec<u32>) {
        if fast {
            let (nodes, plats, plen) = self.pick_spread_inputs(joined, new, platform);
            let (cluster_nodes, shifts) = self.w.net.spread_shifts_with_nodes(&nodes, &plats, plen);
            (shifts, cluster_nodes)
        } else {
            let (pushes, cluster_nodes) = self.pick_pushes(joined, new, platform);
            (pushes.into_iter().map(|p| (p.piece, p.key, p.d)).collect(), cluster_nodes)
        }
    }

    /// The tracks side by side at chainage `s` of piece `e` for a platform `platform` m long (`Network::lanes_around`).
    pub(super) fn lanes_at(&self, e: u32, s: f64, platform: u16) -> Vec<Lane> {
        self.w.net.lanes_around(e, s, platform as f64).0
    }

    /// The window of `count` lanes the pointer `pt` picks among `lanes` (T-4774's rule over the lanes: its start is the lane
    /// under the pointer less half the count, rounded down, kept inside), as its first lane's index and its size. The
    /// pointer's place between lanes reads across their offsets as drawn (T-5034: pushed aside at stations, `pushed_at`).
    pub(super) fn lane_window(&self, e: u32, s: f64, lanes: &[Lane], count: usize, pt: [f64; 2]) -> (usize, usize) {
        let net = &self.w.net;
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), s.clamp(0.0, net.edge_len[e as usize]));
        let k = net.k_at(y);
        let lp = crate::track::frame::wrap_dx(pt[0] - x) * -th.sin() + (pt[1] - y) * th.cos();
        let offs: Vec<f64> = lanes.iter().map(|l| l.off + k * if l.turned { -1.0 } else { 1.0 } * self.pushed_at(l.piece, l.key, l.chain)).collect();
        let u = slot_at(&offs, lp, TRACK_PITCH_M * k);
        let m = lanes.len();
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
        self.across_parts_from_lanes(e, s, &lanes, pick, pt)
    }

    pub(super) fn across_parts_from_lanes(&self, e: u32, s: f64, lanes: &[Lane], pick: Pick, pt: [f64; 2]) -> Option<Vec<Part>> {
        if lanes.iter().all(|l| l.piece == e) {
            return None;
        }
        let (first, c) = self.lane_window(e, s, lanes, (pick.count as usize).max(2), pt);
        // T-3976: the template's faces over the whole window, each turned to its own piece's left and right
        let faces = if pick.room { template_faces(pick.template, c) } else { vec![0; c] };
        let mut parts: Vec<Part> = vec![];
        for (l, &f) in lanes[first..first + c].iter().zip(&faces) {
            let f = (if l.turned { spread_face_swap(f) } else { f }) as u32;
            match parts.iter_mut().find(|p| p.0 == l.piece) {
                Some(p) => {
                    p.2 |= 1 << l.slot;
                    p.3 |= f << (2 * l.slot);
                }
                None => parts.push((l.piece, l.chain, 1 << l.slot, f << (2 * l.slot))),
            }
        }
        (!(parts.len() == 1 && parts[0].0 == e)).then_some(parts)
    }

    /// The platforms a station lays on piece `e` over the tracks in `window` (slots, ascending), their middle at `mid`, and
    /// its `StationData::one`: on two or more tracks the axis two by `window_axis` and the rest extras; on one track that
    /// track's platform, on the axis place of the way it runs (the first, where it runs both). T-3976: each with its faces
    /// from `faces` (`Part`'s).
    pub(super) fn part_platforms(&self, e: u32, mid: f64, window: &[usize], faces: u32) -> (PlatformsAt, u8) {
        let (at, one) = self.part_platforms_bare(e, mid, window);
        (self.with_faces(e, mid, at, |s| (faces >> (2 * s) & 3) as u16), one)
    }

    fn part_platforms_bare(&self, e: u32, mid: f64, window: &[usize]) -> (PlatformsAt, u8) {
        let net = &self.w.net;
        let recs = net.edge_recs[e as usize].recs();
        let ways = net.slot_ways(e);
        let th = geom::pos_at(net.edge_pieces(e), mid.clamp(0.0, net.edge_len[e as usize])).2;
        let along = crate::track::net::one_for_travel(th);
        let on = |s: usize| PlatformAt::On { piece: e, key: recs[s].key, mid, face: 0 };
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
        self.station_across_with(parts, st, dry, false, pick)
    }

    pub(super) fn station_across_with(&mut self, parts: &[Part], st: &StationData, dry: bool, fast_check: bool, pick: Pick) -> u32 {
        let net = &self.w.net;
        // a covered piece whose station there has platforms on all its part's tracks adds nothing and is left out
        let mut parts_in: Vec<Part> = vec![];
        let (mut joined, mut full) = (None, None);
        for &(p, s, mask, faces) in parts {
            let pk = Pick { mask, faces, ..pick };
            if let Some(m) = self.anchor_joined(p, s, st.platform) {
                joined = joined.or(Some(m));
                let (Some(d), Some((_, mid))) = (net.station_data(m), net.anchor_of(m)) else { continue };
                let have: Vec<u8> = d.at.all().filter_map(key_of).collect();
                if self.template_at(p, mid, d.one, pk).all().filter_map(key_of).all(|k| have.contains(&k)) {
                    full = Some(m);
                    continue;
                }
            }
            parts_in.push((p, s, mask, faces));
        }
        let parts = &parts_in[..];
        if parts.is_empty() {
            return self.refuse(Issue::PlatformsThere { node: full.unwrap_or(u32::MAX) });
        }
        let st = StationData { id: Some(net.next_station_id()), ..st.clone() };
        let st = match joined {
            Some(m) => self.joining(m, &st),
            None => st,
        };
        let at: Vec<(u32, f64)> = parts.iter().map(|p| (p.0, p.1)).collect();
        let masks: Vec<(u32, u32)> = parts.iter().map(|p| (p.2, p.3)).collect();
        self.station_ops_with(None, &at, &masks, &st, dry, true, fast_check, pick)
    }

    /// T-4827, T-5034: whether new platforms joining station `m`'s go in that station: while it is a blueprint with no
    /// upgrades (they share its built flag and upgrades).
    pub(super) fn joins_into(&self, m: u32) -> bool {
        self.w.net.station_data(m).is_some_and(|d| !d.built && d.upgrades == 0)
    }

    /// T-4827, T-5034: `st` for new platforms joining station `m`'s: in that station where it can take them (`joins_into`),
    /// else a station of their own named alike.
    pub(super) fn joining(&self, m: u32, st: &StationData) -> StationData {
        let net = &self.w.net;
        match net.station_of(m).zip(net.station_data(m)).filter(|_| self.joins_into(m)) {
            Some((id, d)) => StationData { platform: st.platform, one: st.one, at: Default::default(), id: Some(id), ..d },
            None => StationData { name: net.station_name(m).to_string(), named: net.station_named(m), own: net.station_own(m).to_string(), ..st.clone() },
        }
    }

    /// T-4827: `station_pick`'s rows where the window covers pieces beside: every track side by side, left to right, each
    /// with its platform's ends (along its own piece, ends in the hovered piece's direction), way (in that direction),
    /// state and offset.
    pub(super) fn station_pick_across(&self, e: u32, s: f64, platform: u16, parts: &[Part], pick: Pick) -> Vec<f64> {
        let lanes = self.lanes_at(e, s, platform);
        self.station_pick_across_with(e, s, platform, parts, &lanes, pick, false)
    }

    pub(super) fn station_pick_across_with(&self, e: u32, s: f64, platform: u16, parts: &[Part], lanes: &[Lane], pick: Pick, fast_spread: bool) -> Vec<f64> {
        let net = &self.w.net;
        // per covered piece: its platforms' middle, platform length, the keys it has and those it would get
        let mut joined = -1.0;
        let mut snapped: Option<u32> = None;
        let mut plan: Vec<(u32, f64, u16, Vec<u8>, Vec<u8>)> = vec![];
        let mut added: Vec<PlatformAt> = vec![];
        for &(p, sp, mask, faces) in parts {
            let pk = Pick { mask, faces, ..pick };
            let (mid, plat, have) = match self.anchor_joined(p, sp, platform) {
                Some(m) => {
                    let Some((d, mid)) = net.station_data(m).zip(net.anchor_of(m).map(|x| x.1)) else { return vec![] };
                    if joined < 0.0 {
                        joined = m as f64;
                    }
                    snapped = snapped.or(Some(m));
                    (mid, d.platform, d.at.all().filter_map(key_of).collect())
                }
                // T-5034: level with a station on the tracks beside (`station_ops` places it there)
                None => match self.beside_level(p, sp, platform) {
                    Some((m, level)) => {
                        if joined < 0.0 && self.joins_into(m) {
                            joined = m as f64;
                        }
                        snapped = snapped.or(Some(m));
                        (level, platform, vec![])
                    }
                    None => (sp, platform, vec![]),
                },
            };
            let at = self.template_at(p, mid, 0, pk);
            added.extend(at.all().copied());
            let want = at.all().filter_map(key_of).collect();
            plan.push((p, mid, plat, have, want));
        }
        let (shifts, joined_nodes) = self.pick_shifts((joined >= 0.0).then_some(joined as u32), &added, platform, fast_spread);
        let kh = net.k_at(geom::pos_at(net.edge_pieces(e), s.clamp(0.0, net.edge_len[e as usize])).1);
        let mut out = vec![joined, lanes.len() as f64];
        for l in lanes {
            let fallback = snapped.map_or(l.chain, |m| net.project(l.piece, net.node_x[m as usize], net.node_y[m as usize]).0);
            let (mid, plat, have, want) = plan.iter().find(|q| q.0 == l.piece).map_or((fallback, platform, &[][..], &[][..]), |q| (q.1, q.2, q.3.as_slice(), q.4.as_slice()));
            let half = plat as f64 / 2.0;
            let len = net.edge_len[l.piece as usize];
            let at = |c: f64| geom::pos_at(net.edge_pieces(l.piece), c.clamp(0.0, len));
            let k = net.k_at(at(mid).1);
            // T-5090: arrow ends stay at each track's current (pre-spread) drawn position; the 7th value keeps the post-spread offset (T-4991, T-5126) for the ghost box
            let own = (net.edge_recs[l.piece as usize].slot_off_m(l.slot) + self.pushed_at(l.piece, l.key, mid)) * k;
            let pushed: f64 = shifts.iter().filter(|p| p.0 == l.piece && p.1 == l.key).map(|p| p.2).sum();
            let post_push = self.pushed_at_excluding(l.piece, l.key, mid, &joined_nodes) + pushed;
            let (mut a, mut b) = (at(mid - half), at(mid + half));
            if l.turned {
                (a, b) = (b, a);
            }
            let w = net.slot_ways(l.piece).get(l.slot).copied().unwrap_or(0);
            let (ab, ba) = if l.turned { (crate::track::compile::WAY_BA, crate::track::compile::WAY_AB) } else { (crate::track::compile::WAY_AB, crate::track::compile::WAY_BA) };
            let way = (w & ab != 0) as u8 + 2 * (w & ba != 0) as u8;
            let state = if have.contains(&l.key) { 2.0 } else if want.contains(&l.key) { 1.0 } else { 0.0 };
            out.extend([a.0 - own * a.2.sin(), a.1 + own * a.2.cos(), b.0 - own * b.2.sin(), b.1 + own * b.2.cos(), way as f64, state, l.off / kh + if l.turned { -post_push } else { post_push }]);
        }
        out
    }
}

#[path = "wedge.rs"]
pub(super) mod wedge;

#[cfg(test)]
#[path = "spread_tests.rs"]
mod spread_tests;

#[wasm_bindgen]
impl TrackApi {
    /// T-3976: every track pushed sideways to give platforms room (`Network::station_spread`), for the map to draw
    /// (T-4828): per track the station (its first stop node), piece, the track's index in id order (`track_rows`' order),
    /// the platforms' span on the piece as shares of the piece's length (from a; so the map lays them on its drawn line
    /// whatever that measures), how far it moves (ground m, left of the piece looking a to b), the S before the span and the
    /// S after it as shares of the piece's length, and 1 where the station is constructed (0 while it is a blueprint).
    /// T-4940: a piece an S runs on into past a plain joint has the same row, its span beyond its end. Stations whose
    /// spread has no room are left out.
    pub fn spreads(&self) -> Vec<f64> {
        let net = &self.w.net;
        let mut out = vec![];
        for &(n, p) in &net.spread_all().pushes {
            let len = net.edge_len[p.piece as usize];
            let Some(t) = net.piece_tracks(p.piece).position(|t| net.track(t).key == p.key) else { continue };
            if len <= 0.0 {
                continue;
            }
            out.extend([n as f64, p.piece as f64, t as f64, p.s[0] / len, p.s[1] / len, p.d, p.l[0] / len, p.l[1] / len, net.station_built(n) as u8 as f64]);
        }
        out
    }
}
