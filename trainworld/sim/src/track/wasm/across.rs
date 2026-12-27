//! T-4827, T-5062: unified single-track station picking and placement across one piece or tracks side by side on
//! parallel pieces (an old two-pair quad's other pair, a double drawn beside a double).

use super::draw::{template_faces, Pick, TEMPLATE_ISLAND, TEMPLATE_OUTER, TEMPLATE_SINGLE};
use super::*;
use crate::track::net::{face_planned, spread_face_swap, Lane, PlatformAt, Push, StationId, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
use crate::track::tracks::MAX_TRACKS;

/// Where a planned piece's station stands along its piece, resolved once by `TrackApi::resolve_place`.
#[derive(Clone, Debug)]
pub(super) enum Place {
    /// Joins existing anchor `node` on this piece at its middle (`mid`), keeping its `platform` length.
    Join { node: u32, mid: f64, platform: u16 },
    /// Slides against a loose end (`end_node`, `dist` m from click to end); `mid` is on `piece` (after any hop).
    End { end_node: u32, dist: f64, mid: f64, away_stop: Option<(u32, u32, f64, crate::track::net::Meets)> },
    /// Level with station `node` on a piece beside, at chainage `mid`.
    Beside { node: u32, mid: f64 },
    /// Where clicked (`mid`).
    Here { mid: f64 },
}

impl Place {
    pub(super) fn mid(&self) -> f64 {
        match *self {
            Self::Join { mid, .. } | Self::End { mid, .. } | Self::Beside { mid, .. } | Self::Here { mid } => mid,
        }
    }
    pub(super) fn platform(&self, default: u16) -> u16 {
        match *self {
            Self::Join { platform, .. } => platform,
            _ => default,
        }
    }
    pub(super) fn anchor(&self) -> Option<u32> {
        match *self {
            Self::Join { node, .. } => Some(node),
            _ => None,
        }
    }
    pub(super) fn snapped(&self) -> Option<u32> {
        match *self {
            Self::Join { node, .. } | Self::Beside { node, .. } => Some(node),
            _ => None,
        }
    }
}

/// One piece's planned platforms and resolved place, with faces applied in the piece's fixed-axis frame.
#[derive(Clone, Debug)]
pub(super) struct PlannedPiece {
    pub piece: u32,
    /// Piece the pick started on before any loose-end hop (checked for pending moves).
    pub from: u32,
    pub place: Place,
    pub plats: Vec<PlatformAt>,
}

/// Result of resolving a station tool hover or click on an edge: the runs of tracks side by side it covers (`runs`,
/// `plan_runs`), one `PlannedPiece` per covered piece, and any facing island partner across a qualifying gap.
pub(super) struct StationPlan {
    pub runs: Vec<Vec<Lane>>,
    pub parts: Vec<PlannedPiece>,
    pub facing: Option<wedge::FacingJoin>,
}

/// The station node a new anchor at `place` joins of its own: the one it is level with, or its facing side platform.
pub(super) fn leg_join(place: &Place, facing: Option<wedge::FacingJoin>) -> Option<u32> {
    match *place {
        Place::Beside { node, .. } => Some(node),
        Place::Here { .. } => facing.map(|f| f.partner),
        _ => None,
    }
}

/// The station node all the legs of a pick across pieces start from: the first one added to, else the facing side
/// platform's. A leg level with a station beside is not counted (`leg_join` is that leg's alone).
pub(super) fn join_target(plan: &StationPlan) -> Option<u32> {
    plan.parts.iter().find_map(|p| p.place.anchor()).or_else(|| plan.facing.map(|f| f.partner))
}

pub(super) fn key_of(p: &PlatformAt) -> Option<u8> {
    let PlatformAt::On { key, .. } = p;
    Some(*key)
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

impl TrackApi {
    fn pick_spread_inputs(&self, joined: Option<u32>, new: &[PlatformAt], platform: u16) -> (Vec<u32>, Vec<(u32, u8, f64, f64, u8)>) {
        let net = &self.w.net;
        let mut nodes: Vec<u32> = joined.map(|m| net.station_of(m).map_or(vec![m], |s| net.station_nodes(s).to_vec())).unwrap_or_default();
        let mut plats = vec![];
        let mut push_plat = |p: PlatformAt, half: f64| {
            if let PlatformAt::On { piece, key, along: Where::Mid(m), face } = p {
                if net.edge_ok(piece) {
                    plats.push((piece, key, m, half, (face_planned(face) & FACE_SIDES) as u8));
                }
            }
        };
        for &m in &nodes {
            let half = net.platform_len(m) as f64 / 2.0;
            if net.is_unfaced_station(m) {
                if let Some(d) = net.legacy_upgrade_data(m) {
                    for &p in d.at.all() {
                        push_plat(p, half);
                    }
                    continue;
                }
            }
            for (_, p) in net.node_platforms(m) {
                if let Some(at) = p.at() {
                    push_plat(at, half);
                }
            }
        }
        let mut spans: Vec<(u32, f64, f64)> = vec![];
        for &p in new {
            let PlatformAt::On { piece, .. } = p;
            let p_len = nodes
                .iter()
                .find(|&&m| net.anchor_of(m).is_some_and(|(e, _)| e == piece))
                .map(|&m| net.platform_len(m))
                .filter(|&l| l > 0)
                .unwrap_or(platform) as f64;
            push_plat(p, p_len / 2.0);
            if let PlatformAt::On { piece, along: Where::Mid(m), .. } = p {
                spans.push((piece, m, p_len));
            }
        }
        // Preview with overlapping unfaced stations upgraded so the spread matches `station_ops_with`.
        for lm in net.legacy_cluster_around_spans(&spans) {
            if nodes.contains(&lm) {
                continue;
            }
            nodes.push(lm);
            let half = net.platform_len(lm) as f64 / 2.0;
            if let Some(d) = net.legacy_upgrade_data(lm) {
                for &p in d.at.all() {
                    push_plat(p, half);
                }
            }
        }
        (nodes, plats)
    }

    fn pick_before(&self, joined: Option<u32>) -> Option<crate::track::net::Before> {
        let j = joined.filter(|&j| self.w.net.station_faced(j))?;
        Some(self.w.net.spread_before(j, self.w.net.stored_spread_group(j).0))
    }

    /// T-4991: the tracks the platforms of a station tool pick (`new`, what `pick_plan` gives) would push apart, with the
    /// station `joined` they are added to (its own platforms count too): the spread `station_spread` gives once placed; none
    /// where there is no room (the ghost shows the refusal itself).
    pub(super) fn pick_pushes(&self, joined: Option<u32>, new: &[PlatformAt], platform: u16) -> (Vec<Push>, Vec<u32>) {
        let (nodes, plats) = self.pick_spread_inputs(joined, new, platform);
        let before = self.pick_before(joined);
        match self.w.net.spread_of_with_nodes(&nodes, &plats, before.as_ref()) {
            (cluster_nodes, Ok(pushes)) => (pushes, cluster_nodes),
            (_, Err(_)) => (vec![], nodes),
        }
    }

    /// The unbroken run of tracks of `e`'s family side by side at chainage `s` of piece `e` for a platform `platform` m
    /// long: a click lays platforms of one kind at that kind's length (`Network::lanes_around` still sees every track).
    pub(super) fn lanes_at(&self, e: u32, s: f64, platform: u16) -> Vec<Lane> {
        let net = &self.w.net;
        let lanes = net.lanes_around(e, s, platform as f64).0;
        let fam = net.edge_kind[e as usize].spec().family;
        let same = |l: &Lane| net.edge_kind[l.piece as usize].spec().family == fam;
        let Some(at) = lanes.iter().position(|l| l.piece == e) else { return lanes };
        let lo = (0..at).rev().take_while(|&i| same(&lanes[i])).last().unwrap_or(at);
        let hi = (at + 1..lanes.len()).take_while(|&i| same(&lanes[i])).last().map_or(at + 1, |i| i + 1);
        lanes[lo..hi].to_vec()
    }

    /// Only piece `e`'s own tracks at chainage `s` as `Lane`s (left to right looking a to b), for picks that stay on `e`
    /// (`old_pick`, `free_station`).
    pub(super) fn own_lanes(&self, e: u32, s: f64) -> Vec<Lane> {
        let net = &self.w.net;
        if !net.edge_ok(e) {
            return vec![];
        }
        let s = s.clamp(0.0, net.edge_len[e as usize]);
        let k = net.k_at(geom::pos_at(net.edge_pieces(e), s).1);
        let recs = &net.edge_recs[e as usize];
        recs.recs()
            .iter()
            .enumerate()
            .map(|(i, r)| Lane { piece: e, chain: s, slot: i, key: r.key, off: recs.slot_off_m(i).own_line_m() * k, turned: false })
            .collect()
    }

    /// T-4774, T-5062: the window of `count` (`1..=MAX_TRACKS`) lanes the pointer `pt` picks among `lanes`: its start is
    /// the lane under the pointer less half the count, rounded down, kept inside. Returns `(first, len, u)` where `u` is
    /// the pointer's fractional lane index (for `TEMPLATE_SINGLE`'s face side). The pointer's place between lanes reads
    /// across their offsets as drawn (T-5034 / T-5168: base + end easing + smooth station spread).
    pub(super) fn lane_window(&self, e: u32, s: f64, lanes: &[Lane], count: usize, pt: [f64; 2]) -> (usize, usize, f64) {
        let net = &self.w.net;
        let s = s.clamp(0.0, net.edge_len[e as usize]);
        let s_ptr = net.project(e, pt[0], pt[1]).0.clamp(0.0, net.edge_len[e as usize]);
        let k_s = net.k_at(geom::pos_at(net.edge_pieces(e), s).1);
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), s_ptr);
        let k_ptr = net.k_at(y);
        let lp_m = (crate::track::frame::wrap_dx(pt[0] - x) * -th.sin() + (pt[1] - y) * th.cos()) / k_ptr;
        let mut piece_offs: Vec<(u32, Vec<crate::track::lateral::LineOff>)> = vec![];
        let offs_m: Vec<f64> = lanes
            .iter()
            .map(|l| {
                let drawn = match piece_offs.iter().find(|x| x.0 == l.piece) {
                    Some((_, v)) => v[l.slot],
                    None => {
                        let v = net.slot_offs_at(l.piece, l.chain);
                        let d = v[l.slot];
                        piece_offs.push((l.piece, v));
                        d
                    }
                };
                let base = net.edge_recs[l.piece as usize].slot_off_m(l.slot);
                let delta = drawn.gap(base);
                l.off / k_s + if l.turned { -delta } else { delta }
            })
            .collect();
        let u = slot_at(&offs_m, lp_m, TRACK_PITCH_M);
        let m = lanes.len();
        let c = count.clamp(1, MAX_TRACKS).min(m);
        let first = ((u + 1.0 - c as f64 / 2.0).floor().max(0.0) as usize).min(m - c);
        (first, c, u)
    }

    /// T-5062: unified single-track planner over `lanes` (single piece or parallel bundle). Returns one
    /// `(piece, mid, Vec<PlatformAt>)` per covered piece with faces applied uniformly in each piece's fixed-axis frame.
    /// Refuses `IslandHere` on standalone single track (`lanes.len() == 1`); keeps two-way single-track passing loops
    /// (two platforms on the one track so `with_loops` doubles it).
    pub(super) fn pick_plan(&self, e: u32, s: f64, lanes: &[Lane], pick: Pick) -> Result<Vec<(u32, f64, Vec<PlatformAt>)>, Issue> {
        let net = &self.w.net;
        if !net.edge_ok(e) {
            return Err(Issue::NoSuchEdge { edge: e });
        }
        if pick.template == TEMPLATE_ISLAND && lanes.len() <= 1 {
            return Err(Issue::IslandHere { node: u32::MAX });
        }
        let Some(pt) = pick.pt else {
            // Legacy no-pointer placement (`add_station` without `set_station_one`, `free_station` on 1-2 tracks):
            // one-way single gets 1 platform; two-way single gets 2 (passing loop); 2+ tracks gets outer two.
            let one = if net.edge_recs[e as usize].n() == 1 && matches!(net.edge_way(e), 1 | 2) {
                self.single_one(e, s)
            } else {
                0
            };
            return Ok(vec![(e, s, net.anchor_at(e, s, one).0)]);
        };
        if lanes.is_empty() {
            return Ok(vec![]);
        }
        let single_face = |first: usize, u: f64| if (first as f64) > u { FACE_LEFT } else { FACE_RIGHT };
        // Standalone single track: Side on two-way lays 2 platforms so `with_loops` builds a passing loop;
        // one-way single track or Single template gets 1 platform.
        if lanes.len() == 1 {
            let l = lanes[0];
            let one_way = matches!(net.edge_way(l.piece), 1 | 2);
            if pick.template != TEMPLATE_SINGLE && !one_way {
                let p = PlatformAt::On { piece: l.piece, key: l.key, along: Where::Mid(l.chain), face: 0 };
                return Ok(vec![(l.piece, l.chain, vec![p, p])]);
            }
            let face = if pick.room && pick.template == TEMPLATE_SINGLE {
                let (_, _, u) = self.lane_window(e, s, lanes, 1, pt);
                let f = single_face(0, u);
                if l.turned { spread_face_swap(f) } else { f }
            } else {
                0
            };
            return Ok(vec![(l.piece, l.chain, vec![PlatformAt::On { piece: l.piece, key: l.key, along: Where::Mid(l.chain), face }])]);
        }
        let want = match pick.template {
            TEMPLATE_SINGLE => 1,
            TEMPLATE_OUTER => (pick.count as usize).max(3),
            _ => (pick.count as usize).max(2),
        };
        let (first, c, u) = self.lane_window(e, s, lanes, want, pt);
        let faces: Vec<Option<u16>> = if pick.template == TEMPLATE_SINGLE {
            // T-5254: on 3+ track bundles, outer tracks face outward so a single platform places without spreading;
            // inner tracks and 2-track bundles keep the pointer's side.
            let face = if !pick.room {
                0
            } else if lanes.len() >= 3 && first == 0 {
                FACE_LEFT
            } else if lanes.len() >= 3 && first + 1 == lanes.len() {
                FACE_RIGHT
            } else {
                single_face(first, u)
            };
            vec![Some(face)]
        } else {
            let f = template_faces(pick.template, c);
            if pick.room { f } else { f.into_iter().map(|o| o.map(|_| 0)).collect() }
        };
        let mut parts: Vec<(u32, f64, Vec<PlatformAt>)> = vec![];
        for (l, &f) in lanes[first..first + c].iter().zip(&faces) {
            let Some(f) = f else { continue };
            let face = if l.turned { spread_face_swap(f) } else { f };
            let plat = PlatformAt::On { piece: l.piece, key: l.key, along: Where::Mid(l.chain), face };
            match parts.iter_mut().find(|p| p.0 == l.piece) {
                Some(p) => p.2.push(plat),
                None => parts.push((l.piece, l.chain, vec![plat])),
            }
        }
        Ok(parts)
    }

    /// The tracks the resolved `parts` cover, as runs of tracks side by side: one from one piece, or from `lanes_at`
    /// where its row covers every part; else (diverging Y legs, or a part that hopped past the row) one per part, its own
    /// tracks left to right in its own piece's direction, the leg furthest left of the hovered one first.
    fn plan_runs(&self, ref_e: u32, ref_s: f64, parts: &[PlannedPiece], platform: u16, pick: Pick) -> Vec<Vec<Lane>> {
        let net = &self.w.net;
        if parts.len() <= 1 {
            return parts.iter().map(|p| self.own_lanes(p.piece, p.place.mid())).collect();
        }
        let (re, rs) = parts.iter().find(|p| p.piece == ref_e || p.from == ref_e).map_or((ref_e, ref_s), |p| (p.piece, p.place.mid()));
        let parallel = if pick.room && pick.pt.is_some() { self.lanes_at(re, rs, platform) } else { self.own_lanes(re, rs) };
        if parts.iter().all(|p| parallel.iter().any(|l| l.piece == p.piece)) {
            return vec![parallel];
        }
        let rs_c = rs.clamp(0.0, net.edge_len[re as usize]);
        let (ex, ey, eth) = geom::pos_at(net.edge_pieces(re), rs_c);
        let mut by_leg: Vec<(f64, Vec<Lane>)> = parts
            .iter()
            .map(|part| {
                let mid = part.place.mid().clamp(0.0, net.edge_len[part.piece as usize]);
                let (px, py, _) = geom::pos_at(net.edge_pieces(part.piece), mid);
                let lat = crate::track::frame::wrap_dx(px - ex) * -eth.sin() + (py - ey) * eth.cos();
                (lat, self.own_lanes(part.piece, mid))
            })
            .collect();
        by_leg.sort_by(|a, b| b.0.total_cmp(&a.0));
        by_leg.into_iter().map(|(_, run)| run).collect()
    }

    /// T-5062: resolve a station tool hover or click on piece `e` at chainage `s` into one `StationPlan` (tracks side
    /// by side, each covered piece's platforms and resolved place, and any facing island partner). Parallel
    /// across-piece windows take precedence over a Y wedge.
    pub(super) fn resolve_edge_pick(&self, e: u32, s: f64, platform: u16, pick: Pick) -> Result<StationPlan, Issue> {
        if !self.w.net.edge_ok(e) {
            return Err(Issue::NoSuchEdge { edge: e });
        }
        let (pick_e, pick_s, slid, pick_lanes) = if let Some((at_b, _, dist)) = self.bare_end_at(e, s, platform) {
            let keys: Vec<_> = self.w.net.edge_recs[e as usize].recs().iter().map(|t| t.key).collect();
            let (he, hs) = self.end_slide(e, s, at_b, dist, &keys, platform).map_or((e, s), |sl| (sl.home, sl.s));
            let lanes = if pick.room && pick.pt.is_some() { self.lanes_at(he, hs, platform) } else { self.own_lanes(he, hs) };
            (he, hs, true, lanes)
        } else if pick.room && pick.pt.is_some() {
            (e, s, false, self.lanes_at(e, s, platform))
        } else {
            (e, s, false, self.own_lanes(e, s))
        };
        let plan = self.pick_plan(pick_e, pick_s, &pick_lanes, pick);
        let stays_on_e = match &plan {
            Ok(parts) => parts.len() == 1 && parts[0].0 == pick_e,
            Err(Issue::IslandHere { .. }) => true,
            Err(_) => false,
        };
        let raw_parts = if pick.template == TEMPLATE_ISLAND && pick.pt.is_some() && stays_on_e {
            // near an end the platform slides back onto the track, as side platforms do
            if let Some(w) = self.wedge_parts(e, if pick_e == e { pick_s } else { s }, platform, pick) {
                match w {
                    wedge::WedgePick::Parts(parts) => parts,
                    wedge::WedgePick::TooNarrow => return Err(Issue::NoRoomToSpread { node: u32::MAX, split: false }),
                    wedge::WedgePick::TooFar => return Err(Issue::IslandTooFar { node: u32::MAX }),
                }
            } else {
                plan?
            }
        } else {
            plan?
        };
        let mut parts = Vec::with_capacity(raw_parts.len());
        for (p, sp, plats) in raw_parts {
            let part_s = if slid && p == e { s } else { sp };
            parts.push(self.resolve_place(p, part_s, plats, platform, true)?);
        }
        let runs = self.plan_runs(pick_e, pick_s, &parts, platform, pick);
        let facing = self.facing_island_partner(&parts, platform, pick);
        Ok(StationPlan { runs, parts, facing })
    }

    /// T-4827, T-5062: place one station over `plan` (one piece or several pieces across a bundle / wedge). Where a
    /// covered piece has an aligned station (`Place::Join`), its platforms are added to it (`join_op`, as priced
    /// blueprints when built: T-5066); on a multi-piece pick, pieces whose station already has all picked tracks are
    /// left out, and new anchors join that station while it is a blueprint with no upgrades (`joins_into`), else form
    /// a station of their own named alike. One undoable edit.
    pub(super) fn place_planned(&mut self, plan: &StationPlan, st: &StationData, dry: bool, trial: Option<&mut Option<(Vec<Push>, Vec<u32>)>>, pick: Pick) -> u32 {
        if plan.parts.iter().any(|p| self.w.net.move_plan.touches_edge(&self.w.net, p.from) || self.w.net.move_plan.touches_edge(&self.w.net, p.piece)) {
            return self.refuse(Issue::PendingMove);
        }
        if plan.parts.len() <= 1 {
            return self.station_ops_with(None, &plan.parts, plan.facing, st, dry, trial, pick, &[]);
        }
        let net = &self.w.net;
        let mut parts_in: Vec<PlannedPiece> = vec![];
        let mut full = None;
        for part in &plan.parts {
            if let Some(m) = part.place.anchor() {
                let Some(d) = net.station_data(m) else { continue };
                let have: Vec<u8> = d.at.all().filter_map(key_of).collect();
                if part.plats.iter().filter_map(key_of).all(|k| have.contains(&k)) {
                    full = Some(m);
                    continue;
                }
            }
            parts_in.push(part.clone());
        }
        if parts_in.is_empty() {
            return self.refuse(Issue::PlatformsThere { node: full.unwrap_or(u32::MAX) });
        }
        let st = StationData { id: Some(net.next_station_id()), ..st.clone() };
        let st = match join_target(plan) {
            Some(m) => self.joining(m, &st),
            None => st,
        };
        self.station_ops_with(None, &parts_in, plan.facing, &st, dry, trial, pick, &[])
    }

    /// The station the click puts `part`'s platforms in, None for the new one: the one it adds to (`Place::Join`), else
    /// the one it joins itself (`leg_join`), else the one all the legs start from (`join_target`), where that can take
    /// them (`joins_into`).
    pub(super) fn leg_station(&self, plan: &StationPlan, part: &PlannedPiece) -> Option<StationId> {
        let net = &self.w.net;
        if let Some(m) = part.place.anchor() {
            return net.station_of(m);
        }
        [leg_join(&part.place, plan.facing), join_target(plan)].into_iter().flatten().find(|&m| self.joins_into(m)).and_then(|m| net.station_of(m))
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

    /// T-3963, T-4827, T-5062, T-5253: unified preview row builder for single-piece, across-piece, and Y-wedge picks:
    /// `[joined, count, island, x0, y0, x1, y1, way, state, off, face, ...]`: every track of `plan.runs`, run after run,
    /// each run left to right. Also, per run, the next track on another piece left and right of it (`Network::beside_at`,
    /// in that run's `off`, NaN for none).
    pub(super) fn station_pick_with(&self, platform: u16, plan: &StationPlan, trial: Option<(Vec<Push>, Vec<u32>)>) -> (Vec<f64>, Vec<[f64; 2]>) {
        let net = &self.w.net;
        let mut joined = -1.0;
        let mut snapped: Option<u32> = None;
        let mut rows_plan: Vec<(u32, f64, u16, Vec<(u8, u16)>, Vec<(u8, u16)>)> = vec![];
        let mut added: Vec<PlatformAt> = vec![];
        let collect_faces = |piece: u32, items: &[PlatformAt]| -> Vec<(u8, u16)> {
            let recs = &net.edge_recs[piece as usize];
            let n = recs.n() as usize;
            let mut out: Vec<(u8, u16)> = vec![];
            for &at in items {
                let PlatformAt::On { piece: pp, key, face, .. } = at;
                if pp != piece {
                    continue;
                }
                let mut f = face_planned(face) & FACE_SIDES;
                if f == 0 && n >= 2 {
                    if let Some(slot) = recs.slot_of(key) {
                        f = if 2 * (slot as usize) < n { FACE_LEFT } else { FACE_RIGHT };
                    }
                }
                if let Some(x) = out.iter_mut().find(|x| x.0 == key) {
                    x.1 = if f == 0 && x.1 == 0 { FACE_LEFT | FACE_RIGHT } else { x.1 | f };
                } else {
                    out.push((key, f));
                }
            }
            out
        };
        for part in &plan.parts {
            if joined < 0.0 {
                if let Some(m) = match part.place {
                    Place::Join { node, .. } => Some(node),
                    Place::Beside { node, .. } => self.joins_into(node).then_some(node),
                    _ => None,
                } {
                    joined = m as f64;
                }
            }
            snapped = snapped.or(part.place.snapped());
            let have = match part.place.anchor() {
                Some(m) => {
                    let Some(d) = net.station_data(m) else { return (vec![], vec![]) };
                    let existing: Vec<PlatformAt> = d.at.all().copied().collect();
                    collect_faces(part.piece, &existing)
                }
                None => vec![],
            };
            let mid = part.place.mid();
            let plat = part.place.platform(platform);
            let want = collect_faces(part.piece, &part.plats);
            for &at in &part.plats {
                if let Some(k) = key_of(&at) {
                    if !have.iter().any(|h| h.0 == k) {
                        added.push(at.at_mid(mid));
                    }
                }
            }
            rows_plan.push((part.piece, mid, plat, have, want));
        }
        let mut is_island = false;
        if joined < 0.0 {
            if let Some(fj) = plan.facing {
                if self.joins_into(fj.partner) {
                    joined = fj.partner as f64;
                    is_island = true;
                }
            }
        }
        let (pushes, joined_nodes) = trial.unwrap_or_else(|| self.pick_pushes((joined >= 0.0).then_some(joined as u32), &added, platform));
        // a track's offset on its piece as drawn once placed (eased, ramped, then pushed)
        let drawn = |piece: u32, key: u8, c: f64| {
            let pushed: f64 = pushes.iter().filter(|p| p.piece == piece && p.key == key).map(|p| p.d.own_line_m()).sum();
            net.rail(piece, key).unpushed_at(c).own_line_m() + self.pushed_at_excluding(piece, key, c, &joined_nodes) + pushed
        };
        let count: usize = plan.runs.iter().map(Vec::len).sum();
        let header: [f64; super::stations::STATION_PICK_HEADER] = [joined, count as f64, is_island as u8 as f64];
        let mut out = header.to_vec();
        let mut besides = vec![[f64::NAN; 2]; plan.runs.len()];
        let mut ends_cache: Vec<(u32, u64, u16, Vec<(u8, (f64, f64), (f64, f64))>)> = vec![];
        let mut looked: Option<(u32, [Option<f64>; 2])> = None;
        for (run, i, l) in plan.runs.iter().enumerate().flat_map(|(r, run)| run.iter().enumerate().map(move |(i, l)| (r, i, l))) {
            let first = &plan.runs[run][0];
            let kr = net.k_at(geom::pos_at(net.edge_pieces(first.piece), first.chain.clamp(0.0, net.edge_len[first.piece as usize])).1);
            let fallback = snapped.map_or(l.chain, |m| net.project(l.piece, net.node_x[m as usize], net.node_y[m as usize]).0);
            let (mid, plat, have, want) = rows_plan.iter().find(|q| q.0 == l.piece).map_or((fallback, platform, &[][..], &[][..]), |q| (q.1, q.2, q.3.as_slice(), q.4.as_slice()));
            let half = plat as f64 / 2.0;
            let len = net.edge_len[l.piece as usize];
            let at = |c: f64| geom::pos_at(net.edge_pieces(l.piece), c.clamp(0.0, len));
            let k = net.k_at(at(mid).1);
            // arrow ends stay at each track's current (pre-spread) drawn position; the 7th value is the track's
            // offset as drawn there once placed, for the ghost box
            let rail = net.rail(l.piece, l.key);
            let own = rail.off_at(mid).own_line_m() * k;
            let to = drawn(l.piece, l.key, mid);
            let sign = if l.turned { -1.0 } else { 1.0 };
            let off = l.off / kr + sign * (to - rail.own.own_line_m());
            for (side, end) in [(0, 0), (1, plan.runs[run].len() - 1)] {
                if i != end { continue; }
                let beside = match looked {
                    Some((p, b)) if p == l.piece => b,
                    _ => net.beside_at(l.piece, mid, plat, &drawn),
                };
                looked = Some((l.piece, beside));
                if let Some(o) = beside[if l.turned { 1 - side } else { side }] {
                    besides[run][side] = off + sign * (o - to);
                }
            }
            let ci = match ends_cache.iter().position(|c| c.0 == l.piece && c.1 == mid.to_bits() && c.2 == plat) {
                Some(i) => i,
                None => {
                    ends_cache.push((l.piece, mid.to_bits(), plat, super::polylines::platform_ends_in(net, l.piece, mid, plat, &[])));
                    ends_cache.len() - 1
                }
            };
            let (mut pa, mut pb) = ends_cache[ci]
                .3
                .iter()
                .find(|x| x.0 == l.key)
                .map(|x| (x.1, x.2))
                .unwrap_or_else(|| {
                    let (a, b) = (at(mid - half), at(mid + half));
                    ((a.0 - own * a.2.sin(), a.1 + own * a.2.cos()), (b.0 - own * b.2.sin(), b.1 + own * b.2.cos()))
                });
            if l.turned {
                (pa, pb) = (pb, pa);
            }
            let w = net.slot_ways(l.piece).get(l.slot).copied().unwrap_or(0);
            let (ab, ba) = if l.turned { (crate::track::compile::WAY_BA, crate::track::compile::WAY_AB) } else { (crate::track::compile::WAY_AB, crate::track::compile::WAY_BA) };
            let way = (w & ab != 0) as u8 + 2 * (w & ba != 0) as u8;
            let h_face = have.iter().find(|x| x.0 == l.key).map(|x| x.1);
            let w_face = want.iter().find(|x| x.0 == l.key).map(|x| x.1);
            let state = if h_face.is_some() { 2.0 } else if w_face.is_some() { 1.0 } else { 0.0 };
            let raw_face = h_face.unwrap_or(0) | w_face.unwrap_or(0);
            let face = if l.turned { spread_face_swap(raw_face) } else { raw_face };
            let row: [f64; super::stations::STATION_PICK_STRIDE] = [
                pa.0,
                pa.1,
                pb.0,
                pb.1,
                way as f64,
                state,
                off,
                face as f64,
            ];
            out.extend(row);
        }
        (out, besides)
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
        self.spreads_from(self.w.net.spread_all().pushes.iter())
    }

    pub fn spreads_of(&self, ids: &[u32]) -> Vec<f64> {
        let all = self.w.net.spread_all();
        self.spreads_from(ids.iter().filter(|&&e| self.w.net.edge_ok(e)).flat_map(|&e| all.on(e)).map(|&i| &all.pushes[i]))
    }
}

impl TrackApi {
    fn spreads_from<'a>(&self, pushes: impl Iterator<Item = &'a (u32, crate::track::net::Push)>) -> Vec<f64> {
        let net = &self.w.net;
        let mut out = vec![];
        for &(n, p) in pushes {
            let len = net.edge_len[p.piece as usize];
            let Some(t) = net.piece_tracks(p.piece).position(|t| net.track(t).key == p.key) else { continue };
            if len <= 0.0 {
                continue;
            }
            out.extend([n as f64, p.piece as f64, t as f64, p.s[0] / len, p.s[1] / len, p.d.own_line_m(), p.l[0] / len, p.l[1] / len, net.station_built(n) as u8 as f64]);
        }
        out
    }
}
