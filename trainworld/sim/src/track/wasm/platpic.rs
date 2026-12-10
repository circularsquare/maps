//! The station panel's platform picture (T-3964, track rework stage 4e; notes/T-3444-design/03-tools.md "The station
//! panel's platform picture"): a station across its tracks, each track with its way, its platform and the lines that
//! stop beside it, and on quad the pair beside with its twin station (or the place one would go).

use super::*;
use crate::track::compile::{TrackId, WAY_AB, WAY_BA};
use crate::track::net::{face_blueprint, face_plan, face_planned, face_use, path_dir, path_edge, with_face_plan, with_face_use, LoopKind, PlatformAt, PlatformId, PlatformsAt, FACE_BLUEPRINT, FACE_LEFT, FACE_RIGHT, FACE_SIDES};

/// One track across the picture.
struct Row {
    t: TrackId,
    piece: u32,
    key: u8,
    /// 1 its trains head right (east, or north on north-south track), 2 left, 3 both ways.
    way: u8,
    /// Its platform's id, -1 for none.
    platform: f64,
    x: f64,
    y: f64,
    /// Across the picture, m, up positive.
    lat: f64,
    /// T-3977: its platform's edges, `edge_state` of the one above the track plus 4 times the one below; 0 for none.
    /// T-4829: as Construct will leave them, plus 16 where the edge above is held until Construct (to be laid or taken
    /// away), 32 the one below.
    edges: u8,
    /// T-4998: additional spread price (US$M) Construct will charge on a built station when the missing edge on this
    /// track is added; 0 for none, a blueprint station, or no extra spread.
    edge_price: f64,
    lines: Vec<u32>,
}

/// T-3977: a platform edge in the picture: 0 none, 1 riders board and disembark, 2 only board, 3 only disembark.
fn edge_state(face: u16, right: bool) -> u8 {
    if face & if right { FACE_RIGHT } else { FACE_LEFT } == 0 { 0 } else { 1 + face_use(face, right) }
}

pub(super) fn right_of(h: f64) -> f64 {
    Network::picture_right(h)
}

fn up_is_piece_left(net: &Network, piece: u32, mid: f64, right: f64) -> bool {
    net.up_is_piece_left(piece, mid, right)
}

/// Convert `up`/`down` edge states from the picture's `right` frame into a piece-axis face mask.
fn face_from_picture(net: &Network, piece: u32, mid: f64, right: f64, up: u8, down: u8) -> u16 {
    let (left, right_edge) = if up_is_piece_left(net, piece, mid, right) { (up, down) } else { (down, up) };
    let mut new = 0;
    for (right_side, state) in [(false, left), (true, right_edge)] {
        if state > 0 {
            new |= if right_side { FACE_RIGHT } else { FACE_LEFT };
            new = with_face_use(new, right_side, state - 1);
        }
    }
    new
}

/// T-5024: the side a platform from before faces (`face & FACE_SIDES == 0`) is drawn on in the picture (above the
/// upper half's tracks, below the lower half's).
fn drawn_face(net: &Network, piece: u32, key: u8, mid: f64, right: f64) -> Option<u16> {
    net.drawn_face(piece, key, mid, right)
}

fn is_looped_single(net: &Network, node: u32, piece: u32, key: u8) -> bool {
    net.is_looped_single(node, piece, key)
}

#[wasm_bindgen]
impl TrackApi {
    /// The platform picture of station `node`: [the heading trains running right take (radians, world frame), group
    /// count], then per group (the side up first; one per stop node of a joined station, T-3964): its stop node (-1
    /// none: the pair beside with no station yet), its
    /// kind (0 a station by its node's axis, 3 one whose platforms name their tracks, T-4035, either plus 4 where its
    /// platforms may move between its tracks, T-5444 `platforms_move`; with no station, where one would go: 1 on node
    /// `id`, 2 on piece `id`), `id`, what a constructed one-track station pays for its second
    /// platform (US$M, `station_tracks_cost`; 0 for a blueprint or any other), row count, then per
    /// track (up first): piece, track key, way (1 right, 2 left, 3 both), platform id (-1 none), x, y (world), across
    /// (m, up positive), line count, its platform's edges (T-3977: the one above the track's state, 0 none, 1 both
    /// ways, 2 boarding only, 3 disembarking only, plus 4 times the one below's; T-4829: as Construct will leave them, plus
    /// 16 where the one above is held until Construct, 32 the one below), the additional spread price (US$M, T-4998)
    /// Construct will charge on a built station when the missing edge on this track is added (0 for none), and the lines stopping beside it. A station on single track with a passing loop
    /// has two rows on its one track, one each way. Empty for no station, a port or a BRT station.
    /// T-5227: every station of `level_set` draws the same picture, turned by its first node.
    pub fn station_picture(&self, node: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !Self::pictured(net, node) {
            return vec![];
        }
        let set = self.level_set(node);
        let first = set[0];
        let right = right_of(net.node_heading[first as usize]);
        let (sx, sy) = (net.node_x[first as usize], net.node_y[first as usize]);
        let k = net.k_at(sy);
        let up = (-right.sin(), right.cos());
        let lat = |x: f64, y: f64| ((x - sx) * up.0 + (y - sy) * up.1) / k;
        let moves = |m: u32| net.station_data(m).is_some_and(|d| self.platforms_move(m, &d));
        let kind = |m: u32| if net.by_track(m) { 3.0 } else { 0.0 } + if moves(m) { 4.0 } else { 0.0 };
        // (this stop node first, so it leads a joined station's groups on the same tracks; the sort below is stable)
        let order = std::iter::once(node).chain(set.iter().copied().filter(|&m| m != node));
        let mut groups: Vec<(f64, f64, f64, Vec<Row>)> = order.map(|m| (m as f64, kind(m), m as f64, self.station_rows(m, right, &lat))).collect();
        // with no station level with it, the pair beside it, where one would go
        let own = net.station_of(node);
        let alone = set.iter().all(|&m| m == node || (own.is_some() && net.station_of(m) == own));
        if let Some((e, s)) = self.station_place(first).filter(|_| alone) {
            if self.station_beside(e, s).is_none() {
                if let Some((f, fs)) = self.pair_beside(e, s) {
                    let rows = if f == u32::MAX {
                        let m = fs as u32;
                        self.node_place(m).map_or(vec![], |(g, gs)| self.piece_rows(g, gs, right, &lat))
                    } else {
                        self.piece_rows(f, fs, right, &lat)
                    };
                    if !rows.is_empty() {
                        groups.push((-1.0, if f == u32::MAX { 1.0 } else { 2.0 }, if f == u32::MAX { fs } else { f as f64 }, rows));
                    }
                }
            }
        }
        let mean = |r: &[Row]| r.iter().map(|x| x.lat).sum::<f64>() / r.len().max(1) as f64;
        groups.sort_by(|a, b| mean(&b.3).total_cmp(&mean(&a.3)));
        let mut out = vec![right, groups.len() as f64];
        for (st, kind, id, mut rows) in groups {
            rows.sort_by(|a, b| b.lat.total_cmp(&a.lat));
            let price = if st >= 0.0 && net.station_built(st as u32) { self.station_tracks_cost(st as u32) } else { 0.0 };
            out.extend([st, kind, id, price, rows.len() as f64]);
            for r in rows {
                out.extend([r.piece as f64, r.key as f64, r.way as f64, r.platform, r.x, r.y, r.lat, r.lines.len() as f64, r.edges as f64, r.edge_price]);
                out.extend(r.lines.iter().map(|&l| l as f64));
            }
        }
        out
    }
    /// T-3977: what the edges of platform `platform` of stop node `node` are, as the station panel's picture has it (`right`,
    /// its first number): `up` and `down` each 0 for no edge on that side of its track, 1 riders board and disembark,
    /// 2 only board, 3 only disembark (the Spanish solution: one side to get off, the other to get on). Both 0 removes
    /// the platform when the station has another (adjusting stopping lines, T-5249 / T-5295), and is refused on a
    /// station's last platform, on a platform not on a piece, or on a single-track passing loop. T-5445: a by-track node
    /// station's platform (`PlatformAt::Slot`) has no edges, so only both 0 (removing it) is taken there.
    /// T-5024: a platform from before faces (`face == 0`) starts on its drawn side (`drawn_face`), and on a constructed
    /// station holds side changes with laid = 0 so built track stays unmoved until Construct. A side with no edge
    /// before gets one, which spreads the tracks beside as any face does (`station_spread`, refused where there is no room).
    /// T-4829: on a constructed station a change of sides moves built track, so it is held until Construct (`face_plan`),
    /// which lays it and charges its spread; sides set back to those laid drop the plan. Always an undoable edit, uncharged.
    /// No rule reads what an edge is for yet (decision 22).
    pub fn set_platform_edges(&mut self, node: u32, platform: u32, right: f64, up: u8, down: u8) -> u32 {
        self.edit_platform_edges(node, platform, None, right, up, down)
    }

    /// T-5183, T-5431: move platform `platform` of stop node `node` to another track `key` of the station's piece, as the
    /// picture's drag does, whatever the platform's place: on an anchor (`PlatformAt::On`) with edges `up`/`down` in the
    /// picture's `right` frame (as `set_platform_edges`), at a by-track node station (`PlatformAt::Slot`) to that track's
    /// slot. A platform of `node` already on `key` trades tracks with it, keeping its own sides. A by-axis node station's
    /// one-track platform moves to the other track, serving its way or on two-way track its side of the axis
    /// (`axis_heading`, `set_station_way`); T-5444: its two platforms become by-track slots where they are drawn
    /// (`axis_slots`), then trade as those do. Refused where `platforms_move` says no, where `key` is not a track of the
    /// piece, or on a single-track passing loop. On a constructed anchor a move that shifts a laid platform
    /// (the dragged one, or the one it trades with) is charged as any station edit (`run_charged`); a blueprint one
    /// stays held. A node station's trade stays undoable (`run`).
    pub fn move_platform(&mut self, node: u32, platform: u32, key: u8, right: f64, up: u8, down: u8) -> u32 {
        let net = &self.w.net;
        let (Some(old), Some(p)) = (net.station_data(node).filter(|d| d.berth.is_none() && d.road.is_none()), net.platform(PlatformId(platform)).filter(|p| p.node == node)) else {
            return self.refuse(Issue::NoSuchNode { node });
        };
        if let Some(PlatformAt::On { .. }) = p.at() {
            return self.edit_platform_edges(node, platform, Some(key), right, up, down);
        }
        let Some((piece, s)) = self.node_place(node) else {
            return self.refuse(Issue::NoSuchNode { node });
        };
        let Some(t) = net.piece_tracks(piece).find(|&t| net.track(t).key == key) else {
            return self.refuse(Issue::PlatformOffTrack { node });
        };
        if old.at.is_empty() && old.one != 0 {
            let Some(r) = self.piece_rows(piece, s, right, &|_, _| 0.0).into_iter().find(|r| r.t == t) else {
                return self.refuse(Issue::PlatformOffTrack { node });
            };
            return self.set_station_way(node, self.axis_heading(node, &r, right));
        }
        // T-5444: two platforms by the node's axis name their tracks first, so every node station's platforms trade alike
        let Some(mut at) = (if old.at.is_empty() { self.axis_slots(node) } else { Some(old.at.clone()) }) else {
            return self.refuse(Issue::PlatformsThere { node });
        };
        let i = net.node_platforms(node).position(|x| x.0 .0 == platform);
        let (Some(from), Some(to)) = (i.and_then(|i| at.0.get(i)).map(|q| q.place()), net.axis_slot(node, t)) else {
            return self.refuse(Issue::PlatformOffTrack { node });
        };
        if to == from {
            return 0;
        }
        for q in at.all_mut() {
            if let PlatformAt::Slot(s) = q {
                *s = if *s == from { to } else if *s == to { from } else { *s };
            }
        }
        // (a node station's platforms lay no track of their own, so a trade there moves nothing built: an undoable edit,
        // still paying whatever it comes to and refused without the money)
        self.run_station_platform_edit(node, StationData { at, ..old }, false)
    }

    /// T-5229: add a platform to stop node `node` on track `key` of its piece with edges `up`/`down` in the picture's
    /// `right` frame (as `set_platform_edges`). On a constructed anchor station the new platform lands as a blueprint
    /// (`FACE_BLUEPRINT` + planned sides, laid and charged at Construct); on a blueprint station it lands directly.
    /// On a by-track node station (`PlatformAt::Slot`), appends its slot (charged if built).
    pub fn add_station_platform(&mut self, node: u32, key: u8, right: f64, up: u8, down: u8) -> u32 {
        let net = &self.w.net;
        let Some(old) = net.station_data(node).filter(|d| d.berth.is_none() && d.road.is_none()) else {
            return self.refuse(Issue::NoSuchNode { node });
        };
        if up > 3 || down > 3 || up + down == 0 {
            return self.refuse(Issue::NoSuchNode { node });
        }
        if let Some((piece, w)) = net.home_of(node) {
            if !net.edge_ok(piece) {
                return self.refuse(Issue::NoSuchNode { node });
            }
            if net.edge_recs[piece as usize].slot_of(key).is_none() {
                return self.refuse(Issue::PlatformOffTrack { node });
            }
            if old.at.all().any(|q| matches!(q, PlatformAt::On { piece: pe, key: pk, .. } if *pe == piece && *pk == key)) {
                return self.refuse(Issue::PlatformsThere { node });
            }
            let face = match w {
                Where::Mid(mid) => {
                    let new = face_from_picture(net, piece, mid, right, up, down);
                    if old.built {
                        with_face_plan(FACE_BLUEPRINT | (new & !FACE_SIDES), new & FACE_SIDES)
                    } else {
                        new
                    }
                }
                Where::End(_) => 0,
            };
            let mut at = old.at.clone();
            at.push(PlatformAt::On { piece, key, along: w, face });
            let op = Op::Station { node, data: Some(StationData { at, one: 0, ..old }) };
            return if matches!(w, Where::End(_)) && old.built { self.run_charged(op) } else { self.run(op) };
        }
        if net.by_track(node) {
            let Some((piece, _)) = self.node_place(node) else {
                return self.refuse(Issue::NoSuchNode { node });
            };
            let Some(t) = net.piece_tracks(piece).find(|&t| net.track(t).key == key) else {
                return self.refuse(Issue::PlatformOffTrack { node });
            };
            let Some(slot) = net.axis_slot(node, t) else {
                return self.refuse(Issue::PlatformOffTrack { node });
            };
            if old.at.all().any(|q| matches!(q, PlatformAt::Slot(s) if *s == slot)) {
                return self.refuse(Issue::PlatformsThere { node });
            }
            let mut at = old.at.clone();
            at.push(PlatformAt::Slot(slot));
            let op = Op::Station { node, data: Some(StationData { at, one: 0, ..old }) };
            return if old.built { self.run_charged(op) } else { self.run(op) };
        }
        self.refuse(Issue::NoSuchNode { node })
    }
}

impl TrackApi {
    fn edit_platform_edges(&mut self, node: u32, platform: u32, target_key: Option<u8>, right: f64, up: u8, down: u8) -> u32 {
        let net = &self.w.net;
        let id = PlatformId(platform);
        let (Some(old), Some(p)) = (net.station_data(node).filter(|d| d.berth.is_none() && d.road.is_none()), net.platform(id).filter(|p| p.node == node)) else {
            return self.refuse(Issue::NoSuchNode { node });
        };
        if up > 3 || down > 3 {
            return self.refuse(Issue::NoSuchNode { node });
        }
        // T-5445: a by-track node station's platform has no edges to set, only to be taken away, as an anchor's is,
        // except one of a single-track passing loop's two (both on its one slot)
        let slot_of = |q: &PlatformAt| match q {
            PlatformAt::Slot(s) => Some(*s),
            _ => None,
        };
        let removing = target_key.is_none() && up + down == 0;
        let on = match p.at() {
            Some(PlatformAt::On { piece, key, along, face }) => Some((piece, key, along, face)),
            Some(PlatformAt::Slot(s)) if removing && old.at.all().filter(|q| slot_of(q) == Some(s)).count() == 1 => None,
            _ => return self.refuse(Issue::NoSuchNode { node }),
        };
        if on.is_some_and(|(piece, key, _, face)| !net.edge_ok(piece) || (face & FACE_SIDES == 0 && !face_blueprint(face) && is_looped_single(net, node, piece, key))) {
            return self.refuse(Issue::NoSuchNode { node });
        }
        if removing {
            if old.at.0.len() <= 1 {
                return self.refuse(Issue::NoSuchNode { node });
            }
            let Some(idx) = net.node_platforms(node).position(|x| x.0 == id) else {
                return self.refuse(Issue::NoSuchNode { node });
            };
            if idx >= old.at.0.len() {
                return self.refuse(Issue::NoSuchNode { node });
            }
            let mut d = old.clone();
            d.at.0.remove(idx);
            d.one = 0;
            return self.run_station_platform_edit(node, d, false);
        }
        let Some((piece, key, along, face)) = on else {
            return self.refuse(Issue::NoSuchNode { node });
        };
        if matches!(along, Where::End(_)) && target_key.is_none() {
            return self.refuse(Issue::NoSuchNode { node });
        }
        let next_key = target_key.unwrap_or(key);
        let moved_track = next_key != key;
        if moved_track && net.edge_recs[piece as usize].slot_of(next_key).is_none() {
            return self.refuse(Issue::PlatformOffTrack { node });
        }
        // T-5431: the station's platform already on the track it moves to trades tracks with it
        let there = old.at.all().position(|q| moved_track && matches!(q, PlatformAt::On { piece: pe, key: pk, .. } if *pe == piece && *pk == next_key));
        let idx = net.node_platforms(node).position(|x| x.0 == id);
        let with_face = |base: &StationData, k: u8, f: u16| -> Option<StationData> {
            let i = idx?;
            let mut d = base.clone();
            if let Some(PlatformAt::On { key: kj, .. }) = there.and_then(|j| d.at.get_mut(j)) {
                *kj = key;
            }
            *d.at.get_mut(i)? = PlatformAt::On { piece, key: k, along, face: f };
            Some(d)
        };
        if matches!(along, Where::End(_)) {
            if !moved_track {
                return 0;
            }
            let Some(d) = with_face(&old, next_key, 0) else {
                return self.refuse(Issue::NoSuchNode { node });
            };
            return self.run_station_platform_edit(node, d, false);
        }
        if up + down == 0 {
            return self.refuse(Issue::NoSuchNode { node });
        }
        let new = face_from_picture(net, piece, along.s(net.edge_len[piece as usize]), right, up, down);
        let hold = |laid: u16| {
            let uses = [false, true].iter().fold(laid, |f, &r| {
                let bit = if r { FACE_RIGHT } else { FACE_LEFT };
                with_face_use(f, r, if new & bit != 0 { face_use(new, r) } else if laid & bit != 0 { face_use(face, r) } else { 0 })
            });
            with_face_plan(uses, new & FACE_SIDES)
        };
        // T-5066: a blueprint platform on a constructed station keeps FACE_BLUEPRINT until Construct, updating its plan and uses.
        // T-4829: a constructed station keeps the sides laid now until Construct, each edge laid now or planned with the use asked
        // for (a laid edge going away keeps its own). T-5024: a platform from before faces keeps laid = 0 on a use-only change
        // (free, moves no track, even beside another piece or on a blueprint) and while held on a built station so built track
        // never shifts before Construct; back to its drawn side drops any plan.
        let new = if face_blueprint(face) {
            hold(FACE_BLUEPRINT)
        } else if moved_track {
            new
        } else {
            let had_sides = face & FACE_SIDES != 0;
            let drawn = if had_sides {
                face & FACE_SIDES
            } else {
                let Some(d) = drawn_face(net, piece, key, along.s(net.edge_len[piece as usize]), right) else {
                    return self.refuse(Issue::NoSuchNode { node });
                };
                d
            };
            if !had_sides && new & FACE_SIDES == drawn {
                new & !FACE_SIDES
            } else if old.built && new & FACE_SIDES != drawn {
                hold(face & FACE_SIDES)
            } else {
                new
            }
        };
        if !moved_track && new == face {
            return 0;
        }
        let Some(d) = with_face(&old, next_key, new) else {
            return self.refuse(Issue::NoSuchNode { node });
        };
        if moved_track {
            let laid = |f: u16| !face_blueprint(f);
            let laid_there = there.is_some_and(|j| matches!(old.at.0.get(j), Some(PlatformAt::On { face: f, .. }) if laid(*f)));
            self.run_station_platform_edit(node, d, old.built && (laid(face) || laid_there))
        } else {
            // (nothing moves until Construct on a constructed station, which pays the spread then)
            self.run(Op::Station { node, data: Some(d) })
        }
    }
}

impl TrackApi {
    /// Whether stop node `n` has a platform picture: a station, not a port or a BRT station.
    fn pictured(net: &Network, n: u32) -> bool {
        net.node_ok(n) && net.platform_len(n) > 0 && net.station_berth(n).is_none() && net.station_road(n).is_none()
    }

    /// T-5227: station `n`'s stop nodes, the stations `level` with them on the other pairs of their bundles, and those
    /// level with these in turn, ascending. The same set from any of them, so a station and its twin show one picture
    /// (the nearest pair beside is not mutual: beside a middle pair of three the nearest may be the empty outer one).
    fn level_set(&self, n: u32) -> Vec<u32> {
        let net = &self.w.net;
        let joined = |m: u32| net.station_of(m).map_or(vec![m], |s| net.station_nodes(s).to_vec());
        let mut set = joined(n);
        if !set.contains(&n) {
            set.push(n);
        }
        let mut i = 0;
        while i < set.len() {
            let m = set[i];
            i += 1;
            // an anchor's covered pieces, or every piece at a node station (one of them may be outside the bundle)
            let pieces: Vec<u32> = if net.anchor_of(m).is_some() {
                net.platform_cover(m).into_iter().map(|c| c.piece).collect()
            } else {
                net.node_ports[m as usize].ends().iter().map(|&c| c >> 1).collect()
            };
            for f in pieces.into_iter().flat_map(move |p| net.across(p)) {
                for c in [net.edge_a[f as usize], net.edge_b[f as usize]]
                    .into_iter()
                    .chain(net.platforms_on(f, 0.0).into_iter().map(|p| p.node))
                {
                    if set.contains(&c) || !Self::pictured(net, c) || !self.level(m, c) {
                        continue;
                    }
                    for j in joined(c).into_iter().chain([c]) {
                        if !set.contains(&j) {
                            set.push(j);
                        }
                    }
                }
            }
        }
        set.sort_unstable();
        set
    }

    /// T-5227: stations `a` and `b` stand level across their bundle: at most `LEVEL_WITH_M` apart across the track, and
    /// either one's middle beside the other's platform. The same both ways round.
    fn level(&self, a: u32, b: u32) -> bool {
        let net = &self.w.net;
        let (i, j) = (a as usize, b as usize);
        let (ha, mut hb) = (net.node_heading[i], net.node_heading[j]);
        if (ha - hb).cos() < 0.0 {
            hb += PI;
        }
        let h = (ha.sin() + hb.sin()).atan2(ha.cos() + hb.cos());
        let (dx, dy) = (crate::track::frame::wrap_dx(net.node_x[j] - net.node_x[i]), net.node_y[j] - net.node_y[i]);
        let k = net.k_at((net.node_y[i] + net.node_y[j]) / 2.0);
        let along = (dx * h.cos() + dy * h.sin()).abs() / k;
        let across = (dy * h.cos() - dx * h.sin()).abs() / k;
        across <= LEVEL_WITH_M && along <= net.platform_len(a).max(net.platform_len(b)) as f64 / 2.0
    }

    /// The piece a station stands on and its chainage there: its `slot_place`, else its first piece end's.
    fn station_place(&self, n: u32) -> Option<(u32, f64)> {
        self.w.net.slot_place(n).or_else(|| self.node_place(n))
    }

    fn node_place(&self, n: u32) -> Option<(u32, f64)> {
        let net = &self.w.net;
        let c = *net.node_ports[n as usize].ends().first()?;
        let e = c >> 1;
        Some((e, if c & 1 == 0 { 0.0 } else { net.edge_len[e as usize] }))
    }

    /// Piece `e`'s tracks at chainage `s`, with their ways in the picture (trains heading `right` run right).
    fn piece_rows(&self, e: u32, s: f64, right: f64, lat: &dyn Fn(f64, f64) -> f64) -> Vec<Row> {
        let net = &self.w.net;
        let (px, py, th) = geom::pos_at(net.edge_pieces(e), s);
        let k = net.k_at(py);
        let ab_right = (th - right).cos() > 0.0;
        net.piece_tracks(e)
            .map(|t| {
                let tr = net.track(t);
                let off = tr.off as f64 * k;
                let (x, y) = (px - th.sin() * off, py + th.cos() * off);
                let way = match tr.way {
                    w if w == WAY_AB | WAY_BA => 3,
                    WAY_AB => if ab_right { 1 } else { 2 },
                    _ => if ab_right { 2 } else { 1 },
                };
                Row { t, piece: e, key: tr.key, way, platform: -1.0, x, y, lat: lat(x, y), edges: 0, edge_price: 0.0, lines: vec![] }
            })
            .collect()
    }

    /// The heading of the trains that stop beside row `r` of by-axis node station `n` (of two or more tracks): its way,
    /// or on a two-way track its side of the axis, as the station tool places one (`one_at`).
    fn axis_heading(&self, n: u32, r: &Row, right: f64) -> f64 {
        let net = &self.w.net;
        match r.way {
            1 => right,
            2 => right + PI,
            _ => {
                let axis = net.node_heading[n as usize];
                let left = axis.cos() * (r.y - net.node_y[n as usize]) - axis.sin() * (r.x - net.node_x[n as usize]) > 0.0;
                if left != net.right_hand { axis } else { axis + PI }
            }
        }
    }

    /// T-5444: station `n`'s (data `d`) platforms may move between its tracks, the one rule the picture's drag targets and
    /// `move_platform` share: where they name their tracks; one by the node's axis where it may serve the other way
    /// (`way_refusal`); two by its axis where they can name their tracks (`axis_slots`).
    fn platforms_move(&self, n: u32, d: &StationData) -> bool {
        if !d.at.is_empty() {
            true
        } else if d.one != 0 {
            self.way_refusal(n, d).is_none()
        } else {
            self.axis_slots(n).is_some()
        }
    }

    /// T-5444: by-axis node station `n`'s two platforms (in `node_platforms` order) as by-track slots, each on the track
    /// the picture draws it beside (`axis_heading`); None unless it has two tracks, one platform each, and every piece
    /// there has as many tracks (`validate`: a by-track node carries each slot on as itself).
    fn axis_slots(&self, n: u32) -> Option<PlatformsAt> {
        let net = &self.w.net;
        let (piece, s) = self.node_place(n)?;
        let count = net.edge_recs[piece as usize].n();
        if net.node_ports[n as usize].ends().iter().any(|&c| net.edge_recs[(c >> 1) as usize].n() != count) {
            return None;
        }
        let right = right_of(net.node_heading[n as usize]);
        let rows = self.piece_rows(piece, s, right, &|_, _| 0.0);
        let along = |r: &Row| crate::track::net::one_for_travel(self.axis_heading(n, r, right)) == 1;
        let [Some(first), Some(_)] = net.axis_platform_ids(n) else { return None };
        if rows.len() != 2 || along(&rows[0]) == along(&rows[1]) || net.node_platforms(n).count() != 2 {
            return None;
        }
        net.node_platforms(n)
            .map(|(id, _)| rows.iter().find(|r| along(r) == (id == first)).and_then(|r| net.axis_slot(n, r.t)).map(PlatformAt::Slot))
            .collect::<Option<Vec<_>>>()
            .map(PlatformsAt)
    }

    /// Station `n`'s rows: its tracks with their platforms and the lines stopping beside each.
    fn station_rows(&self, n: u32, right: f64, lat: &dyn Fn(f64, f64) -> f64) -> Vec<Row> {
        let net = &self.w.net;
        let Some((e, s)) = self.station_place(n) else { return vec![] };
        let mut rows = self.piece_rows(e, s, right, lat);
        let [along_id, against_id] = if net.by_track(n) {
            let mut it = net.node_platforms(n).map(|x| x.0 .0 as f64);
            [it.next(), it.next()]
        } else {
            net.axis_platform_ids(n).map(|p| p.map(|p| p.0 as f64))
        };
        // the platform by the node's axis that trains heading `h` stop at (`StationData::one`'s fixed axis)
        let by_axis = |h: f64| -> f64 {
            if crate::track::net::one_for_travel(h) == 1 {
                along_id.unwrap_or(-1.0)
            } else if let Some(id) = against_id {
                id
            } else {
                -1.0
            }
        };
        let heading = |way: u8| if way == 1 { right } else { right + PI };
        // (an anchor on single track has both platforms on its one track: a passing loop as at a node)
        let looped = rows.len() == 1 && net.node_platforms(n).count() >= 2;
        if net.by_track(n) && !looped {
            for r in &mut rows {
                r.platform = net.platform_on(n, r.t).map_or(-1.0, |p| p.0 as f64);
            }
        } else if looped {
            // the passing loop (drawn, not yet track): a row each way, trains keeping to the running side
            let r = rows.pop().unwrap();
            let k = net.k_at(r.y);
            for (way, side) in [(1u8, -1.0), (2, 1.0)] {
                let side = if net.right_hand { side } else { -side };
                let (x, y) = (r.x - right.sin() * side * 2.0 * k, r.y + right.cos() * side * 2.0 * k);
                rows.push(Row { t: r.t, piece: r.piece, key: r.key, way, platform: by_axis(heading(way)), x, y, lat: lat(x, y), edges: 0, edge_price: 0.0, lines: vec![] });
            }
        } else if rows.len() == 1 {
            rows[0].platform = along_id.or(against_id).unwrap_or(-1.0);
        } else {
            for r in &mut rows {
                r.platform = by_axis(self.axis_heading(n, r, right));
            }
        }
        // the lines stopping here, each beside the platform it stops at (its stop point, found as `run_passes` finds
        // it); in a passing loop, on the loop track its way takes; at a track end, on the track it arrives on or
        // leaves by
        let through = net.by_track(n) || net.node_ports[n as usize].n == 2;
        for (l, ls) in self.w.svc.lines.iter().enumerate() {
            if !self.svc_live(ls) || !net.line_ok(l as u32) {
                continue;
            }
            let circle = ls.kind == LoopKind::Circle;
            for run in ls.runs.iter().take(ls.live_runs()) {
                for (j, &i) in run.stop_idx.iter().enumerate() {
                    let i = i as usize;
                    // (a stop its trains pass on a track with no platform, T-3332)
                    if run.nodes.get(i) != Some(&n) || run.segs.is_empty() || run.pass.get(j) == Some(&true) {
                        continue;
                    }
                    let last = *run.segs.last().unwrap();
                    let (side, x) = if i > 0 {
                        (net.d_arrive_side(run.segs[i - 1]), run.segs[i - 1])
                    } else if circle {
                        (net.d_arrive_side(last), last)
                    } else {
                        let p = net.d_pentry(run.segs[0]);
                        (net.port_side(path_edge(p), path_dir(p)), run.segs[0])
                    };
                    let row = if looped {
                        let (_, _, th) = geom::pos_at(net.edge_pieces(e), s);
                        let travel = th + if x.dir() == 1 { PI } else { 0.0 };
                        let way = if (travel - right).cos() > 0.0 { 1 } else { 2 };
                        rows.iter_mut().find(|r| r.way == way)
                    } else if !through {
                        // a track end: one stop point for every train (`stop_point`), so the track it is on
                        let t = net.d_track(x.edge());
                        rows.iter_mut().find(|r| r.t == t)
                    } else {
                        let side = if net.d_inner_to(x) { Some(0) } else { side };
                        let sp = if i == 0 && !circle { net.first_stop_point(n, net.d_path_entry(x)) } else { side.and_then(|sd| net.stop_point(n, sd, net.d_track(x.edge()))) };
                        sp.and_then(|sp| rows.iter_mut().find(|r| r.platform == sp.platform.0 as f64))
                    };
                    if let Some(r) = row {
                        if !r.lines.contains(&(l as u32)) {
                            r.lines.push(l as u32);
                        }
                    }
                }
            }
            // T-5350: a line terminating at a 2-platform Terminal with a two-way (scissors) crossover can stop on both platforms.
            if !looped && net.station_upgrades(n) & crate::track::upgrades::TERMINAL != 0 {
                for alt in self.terminal_alt_ends(l as u32) {
                    if alt.station == n {
                        if let Some(r) = rows.iter_mut().find(|r| r.t == alt.alt_track) {
                            if !r.lines.contains(&(l as u32)) {
                                r.lines.push(l as u32);
                            }
                        }
                    }
                }
            }
        }
        // T-3977: each platform's edges, as the picture's up and down, read on the platform's own piece (a joined station's
        // other stop node can run the other way round the picture's). T-5024: a platform from before faces (`face & FACE_SIDES == 0`,
        // not a single-track passing loop) takes its drawn side.
        if !looped {
            for r in &mut rows {
                let at = net.platform(PlatformId(r.platform.max(0.0) as u32)).filter(|_| r.platform >= 0.0).and_then(|p| match p.at() {
                    Some(PlatformAt::On { piece, key, along: Where::Mid(mid), face }) => Some((piece, key, mid, face)),
                    _ => None,
                });
                if let Some((piece, key, mid, face)) = at {
                    let laid = if face & FACE_SIDES != 0 || face_blueprint(face) {
                        face
                    } else {
                        let Some(d) = drawn_face(net, piece, key, mid, right) else { continue };
                        d | (face & 0x3c)
                    };
                    // T-4829: drawn as Construct will leave it, each edge to be laid or taken away then marked
                    let f = if face_plan(face) != 0 { face_planned(face) } else { laid };
                    let up_is_left = up_is_piece_left(net, piece, mid, right);
                    let held = |right_side: bool| {
                        face_plan(face) != 0 && (edge_state(f, right_side) == 0) != (edge_state(laid, right_side) == 0)
                    };
                    r.edges = edge_state(f, !up_is_left) + 4 * edge_state(f, up_is_left) + 16 * held(!up_is_left) as u8 + 32 * held(up_is_left) as u8;
                    if net.station_built(n) && (f & FACE_SIDES) != FACE_SIDES {
                        r.edge_price = net.edge_add_price(n, piece, key);
                    }
                }
            }
        }
        rows
    }
}
