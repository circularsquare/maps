//! T-4827, T-5062: unified single-track station picking and placement across one piece or tracks side by side on
//! parallel pieces (an old two-pair quad's other pair, a double drawn beside a double).

use super::draw::{template_faces, Pick, TEMPLATE_ISLAND, TEMPLATE_OUTER, TEMPLATE_SINGLE};
use super::*;
use crate::track::net::{face_planned, spread_face_swap, Lane, PlatformAt, Push, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
use crate::track::tracks::MAX_TRACKS;

/// A covered piece's part of a wedge or drawn-platform pick: the piece, the chainage its platforms are centred on, its
/// slots (bit i: slot i) and their faces (T-3976: two bits a slot from bit 2i, the piece's own left and right).
pub(super) type Part = (u32, f64, u32, u32);

/// T-5062: one piece's planned platforms from the unified picker: `(piece, mid, platforms)`, with faces already applied
/// in the piece's fixed-axis frame.
pub(super) type PlannedPiece = (u32, f64, Vec<PlatformAt>);

/// Result of resolving a station tool hover or click on an edge.
pub(super) enum EdgePlan {
    /// Parallel or single-piece plan from `lanes_around` + `lane_window`, keeping `lanes` for `station_pick`.
    Lanes { lanes: Vec<Lane>, parts: Vec<PlannedPiece> },
    /// Diverging Y auto-wedge plan (`wedge_parts`).
    Wedge(Vec<Part>),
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

/// The slots of `mask`, ascending.
pub(super) fn slots_of(mask: u32) -> Vec<usize> {
    (0..MAX_TRACKS).filter(|&i| mask >> i & 1 != 0).collect()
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

    /// Track shift `(piece, key, d)` and cluster nodes for `station_pick`: skips `spread_clear` when `fast` is true
    /// (caller already validated the placement via `trial_check`).
    pub(super) fn pick_shifts(&self, joined: Option<u32>, new: &[PlatformAt], platform: u16, fast: bool) -> (Vec<(u32, u8, f64)>, Vec<u32>) {
        if fast {
            let (nodes, plats) = self.pick_spread_inputs(joined, new, platform);
            let before = self.pick_before(joined);
            let (cluster_nodes, shifts) = self.w.net.spread_shifts_with_nodes(&nodes, &plats, before.as_ref());
            (shifts, cluster_nodes)
        } else {
            let (pushes, cluster_nodes) = self.pick_pushes(joined, new, platform);
            (pushes.into_iter().map(|p| (p.piece, p.key, p.d.own_line_m())).collect(), cluster_nodes)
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

    /// Convert a wedge or drawn-platform `Part` `(piece, mid, mask, faces)` into a `PlannedPiece`, applying faces
    /// uniformly in the piece's fixed-axis frame.
    pub(super) fn part_to_planned(&self, (e, mid, mask, faces): Part, room: bool) -> PlannedPiece {
        let net = &self.w.net;
        let plats = if net.edge_ok(e) {
            let recs = net.edge_recs[e as usize].recs();
            slots_of(mask)
                .into_iter()
                .filter_map(|slot| {
                    let key = recs.get(slot)?.key;
                    let face = if room { ((faces >> (2 * slot)) & 3) as u16 } else { 0 };
                    Some(PlatformAt::On { piece: e, key, along: Where::Mid(mid), face })
                })
                .collect()
        } else {
            vec![]
        };
        (e, mid, plats)
    }

    /// Convert a slice of `Part`s (wedge or drawn polygon) into `Vec<PlannedPiece>`.
    pub(super) fn parts_to_planned(&self, parts: &[Part], room: bool) -> Vec<PlannedPiece> {
        parts.iter().map(|&p| self.part_to_planned(p, room)).collect()
    }

    /// T-5062: unified single-track planner over `lanes` (single piece or parallel bundle). Returns one
    /// `(piece, mid, Vec<PlatformAt>)` per covered piece with faces applied uniformly in each piece's fixed-axis frame.
    /// Refuses `IslandHere` on standalone single track (`lanes.len() == 1`); keeps two-way single-track passing loops
    /// (two platforms on the one track so `with_loops` doubles it).
    pub(super) fn pick_plan(&self, e: u32, s: f64, lanes: &[Lane], pick: Pick) -> Result<Vec<PlannedPiece>, Issue> {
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
        let mut parts: Vec<PlannedPiece> = vec![];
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

    /// T-5062: resolve a station tool hover or click on piece `e` at chainage `s` into either a parallel/single-piece
    /// lane plan or a diverging Y auto-wedge plan. Parallel across-piece windows take precedence over a Y wedge.
    pub(super) fn resolve_edge_pick(&self, e: u32, s: f64, platform: u16, pick: Pick) -> Result<EdgePlan, Issue> {
        if !self.w.net.edge_ok(e) {
            return Err(Issue::NoSuchEdge { edge: e });
        }
        let (pick_e, pick_s, slid, lanes) = if let Some((at_b, _, dist)) = self.bare_end_at(e, s, platform) {
            let keys: Vec<_> = self.w.net.edge_recs[e as usize].recs().iter().map(|t| t.key).collect();
            let (he, hs) = self.end_slide(e, s, at_b, dist, &keys, platform).map_or((e, s), |sl| (sl.home, sl.s));
            let lanes = if pick.room && pick.pt.is_some() { self.lanes_at(he, hs, platform) } else { self.own_lanes(he, hs) };
            (he, hs, true, lanes)
        } else if pick.room && pick.pt.is_some() {
            (e, s, false, self.lanes_at(e, s, platform))
        } else {
            (e, s, false, self.own_lanes(e, s))
        };
        let mut plan = self.pick_plan(pick_e, pick_s, &lanes, pick);
        if slid && pick_e == e {
            if let Ok(parts) = &mut plan {
                for part in parts.iter_mut() {
                    if part.0 == e {
                        part.1 = s;
                    }
                }
            }
        }
        let stays_on_e = match &plan {
            Ok(parts) => parts.len() == 1 && parts[0].0 == pick_e,
            Err(Issue::IslandHere { .. }) => true,
            Err(_) => false,
        };
        if pick.template == TEMPLATE_ISLAND && pick.pt.is_some() && stays_on_e {
            if let Some(w) = self.wedge_parts(e, s, platform, pick) {
                return match w {
                    wedge::WedgePick::Parts(parts) => Ok(EdgePlan::Wedge(parts)),
                    wedge::WedgePick::TooNarrow => Err(Issue::NoRoomToSpread { node: u32::MAX, split: false }),
                };
            }
        }
        plan.map(|parts| EdgePlan::Lanes { lanes, parts })
    }

    /// T-4827, T-5062: place one station over `parts` (one piece or several pieces across a bundle / wedge / drawn
    /// polygon). Where a covered piece has an aligned station (`anchor_joined`), its platforms are added to it
    /// (`join_op`, as priced blueprints when built: T-5066); on a multi-piece pick, pieces whose station already has
    /// all picked tracks are left out, and new anchors join that station while it is a blueprint with no upgrades
    /// (`joins_into`), else form a station of their own named alike. One undoable edit.
    pub(super) fn place_planned(&mut self, parts: &[PlannedPiece], st: &StationData, dry: bool, fast_check: bool, pick: Pick) -> u32 {
        if parts.len() <= 1 {
            return self.station_ops_with(None, parts, st, dry, fast_check, pick, &[]);
        }
        let net = &self.w.net;
        let mut parts_in: Vec<PlannedPiece> = vec![];
        let (mut joined, mut full) = (None, None);
        for (p, s, plats) in parts {
            if let Some(m) = self.anchor_joined(*p, *s, st.platform) {
                joined = joined.or(Some(m));
                let Some(d) = net.station_data(m) else { continue };
                let have: Vec<u8> = d.at.all().filter_map(key_of).collect();
                if plats.iter().filter_map(key_of).all(|k| have.contains(&k)) {
                    full = Some(m);
                    continue;
                }
            }
            parts_in.push((*p, *s, plats.clone()));
        }
        if parts_in.is_empty() {
            return self.refuse(Issue::PlatformsThere { node: full.unwrap_or(u32::MAX) });
        }
        let st = StationData { id: Some(net.next_station_id()), ..st.clone() };
        let join_target = joined.or_else(|| self.facing_island_partner(&parts_in, st.platform, pick).map(|fj| fj.partner));
        let st = match join_target {
            Some(m) => self.joining(m, &st),
            None => st,
        };
        self.station_ops_with(None, &parts_in, &st, dry, fast_check, pick, &[])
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

    /// T-3963, T-4827, T-5062, T-5253: unified `station_pick` row builder for single-piece and across-piece picks:
    /// `[joined, count, x0, y0, x1, y1, way, state, off, face, ...]`. When `planned` stays wholly on `e`, emits `e`'s
    /// tracks only; when it covers another piece, emits every track side by side in `lanes`, left to right in `e`'s direction.
    pub(super) fn station_pick_with(&self, e: u32, s: f64, platform: u16, lanes: &[Lane], planned: &[PlannedPiece], fast_spread: bool, pick: Pick) -> Vec<f64> {
        let net = &self.w.net;
        let mut joined = -1.0;
        let mut snapped: Option<u32> = None;
        let mut plan: Vec<(u32, f64, u16, Vec<(u8, u16)>, Vec<(u8, u16)>)> = vec![];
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
        for (p, sp, plats) in planned {
            let pm = self.planned_mid(*p, *sp, platform, true);
            if joined < 0.0 {
                if let Some(m) = pm.joined {
                    joined = m as f64;
                }
            }
            snapped = snapped.or(pm.snapped);
            let have = match pm.anchor {
                Some(m) => {
                    let Some(d) = net.station_data(m) else { return vec![] };
                    let existing: Vec<PlatformAt> = d.at.all().copied().collect();
                    collect_faces(*p, &existing)
                }
                None => vec![],
            };
            let (mid, plat) = (pm.mid, pm.platform);
            let want = collect_faces(*p, plats);
            for &at in plats {
                if let Some(k) = key_of(&at) {
                    if !have.iter().any(|h| h.0 == k) {
                        added.push(at.at_mid(mid));
                    }
                }
            }
            plan.push((*p, mid, plat, have, want));
        }
        let mut is_island = false;
        if joined < 0.0 {
            if let Some(fj) = self.facing_island_partner(planned, platform, pick) {
                if self.joins_into(fj.partner) {
                    joined = fj.partner as f64;
                    is_island = true;
                }
            }
        }
        let rows_lanes: Vec<Lane> = if planned.len() == 1 && lanes.iter().any(|l| l.piece == planned[0].0) {
            lanes.iter().copied().filter(|l| l.piece == planned[0].0).collect()
        } else {
            lanes.to_vec()
        };
        let (shifts, joined_nodes) = self.pick_shifts((joined >= 0.0).then_some(joined as u32), &added, platform, fast_spread);
        let kh = net.k_at(geom::pos_at(net.edge_pieces(e), s.clamp(0.0, net.edge_len[e as usize])).1);
        let header: [f64; super::stations::STATION_PICK_HEADER] = [joined, rows_lanes.len() as f64, is_island as u8 as f64];
        let mut out = header.to_vec();
        let mut ends_cache: Vec<(u32, u64, u16, Vec<(u8, (f64, f64), (f64, f64))>)> = vec![];
        for l in &rows_lanes {
            let fallback = snapped.map_or(l.chain, |m| net.project(l.piece, net.node_x[m as usize], net.node_y[m as usize]).0);
            let (mid, plat, have, want) = plan.iter().find(|q| q.0 == l.piece).map_or((fallback, platform, &[][..], &[][..]), |q| (q.1, q.2, q.3.as_slice(), q.4.as_slice()));
            let half = plat as f64 / 2.0;
            let len = net.edge_len[l.piece as usize];
            let at = |c: f64| geom::pos_at(net.edge_pieces(l.piece), c.clamp(0.0, len));
            let k = net.k_at(at(mid).1);
            // arrow ends stay at each track's current (pre-spread) drawn position; the 7th value is the track's
            // offset as drawn there (eased, ramped, then pushed) for the ghost box (`wedge::station_pick_wedge` writes
            // the wedge's side of the same column)
            let rail = net.rail(l.piece, l.key);
            let own = rail.off_at(mid).own_line_m() * k;
            let ease = rail.unpushed_at(mid).gap(rail.own);
            let pushed: f64 = shifts.iter().filter(|p| p.0 == l.piece && p.1 == l.key).map(|p| p.2).sum();
            let post_push = self.pushed_at_excluding(l.piece, l.key, mid, &joined_nodes) + pushed;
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
                l.off / kh + if l.turned { -(ease + post_push) } else { ease + post_push },
                face as f64,
            ];
            out.extend(row);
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
