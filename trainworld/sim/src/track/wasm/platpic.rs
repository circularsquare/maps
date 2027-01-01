//! The station panel's platform picture (T-3964, track rework stage 4e; notes/T-3444-design/03-tools.md "The station
//! panel's platform picture"): a station across its tracks, each track with its way, its platform and the lines that
//! stop beside it, and on quad the pair beside with its twin station (or the place one would go).

use super::*;
use crate::track::compile::{TrackId, WAY_AB, WAY_BA};
use crate::track::service::LineSvc;
use crate::track::net::{face_blueprint, face_plan, face_planned, with_face_plan, LoopKind, PlatformAt, PlatformId, FACE_BLUEPRINT, FACE_LEFT, FACE_RIGHT, FACE_SIDES};

pub(crate) const PICTURE_ROW: usize = 11;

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
    /// T-3977: its platform's edges, 1 for one above the track plus 4 for one below; 0 for none.
    /// T-4829: as Construct will leave them, plus 16 where the edge above is held until Construct (to be laid or taken
    /// away), 32 the one below.
    edges: u8,
    /// T-4998: additional spread price (US$M) Construct will charge on a built station when the missing edge on this
    /// track is added; 0 for none, a blueprint station, or no extra spread.
    edge_price: f64,
    lines: Vec<u32>,
}

fn has_edge(face: u16, right: bool) -> bool {
    face & if right { FACE_RIGHT } else { FACE_LEFT } != 0
}

pub(super) fn right_of(h: f64) -> f64 {
    Network::picture_right(h)
}

fn up_is_piece_left(net: &Network, piece: u32, mid: f64, right: f64) -> bool {
    net.up_is_piece_left(piece, mid, right)
}

/// Convert the `up`/`down` edges (0 none, 1 one) from the picture's `right` frame into a piece-axis face mask.
fn face_from_picture(net: &Network, piece: u32, mid: f64, right: f64, up: u8, down: u8) -> u16 {
    let (left, right_edge) = if up_is_piece_left(net, piece, mid, right) { (up, down) } else { (down, up) };
    (if left > 0 { FACE_LEFT } else { 0 }) | (if right_edge > 0 { FACE_RIGHT } else { 0 })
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
    /// (m, up positive), line count, its platform's edges (T-3977: 1 for one above the track, plus 4 for one
    /// below; T-4829: as Construct will leave them, plus
    /// 16 where the one above is held until Construct, 32 the one below), the additional spread price (US$M, T-4998)
    /// Construct will charge on a built station when the missing edge on this track is added (0 for none), the track
    /// slot for direction edits, and the lines stopping beside it. A station on single track with a passing loop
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
        let moves = |m: u32| self.platforms_move(m);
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
                    let rows = self.piece_rows(f, fs, right, &lat);
                    if !rows.is_empty() {
                        groups.push((-1.0, 2.0, f as f64, rows));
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
                let slot = net.edge_recs[r.piece as usize].slot_of(r.key).unwrap();
                let row: [f64; PICTURE_ROW] = [r.piece as f64, r.key as f64, r.way as f64, r.platform, r.x, r.y, r.lat, r.lines.len() as f64, r.edges as f64, r.edge_price, slot as f64];
                out.extend(row);
                out.extend(r.lines.iter().map(|&l| l as f64));
            }
        }
        out
    }
    /// T-3977: the edges of platform `platform` of stop node `node`, as the station panel's picture has it (`right`,
    /// its first number): `up` and `down` each 1 for an edge on that side of its track, 0 for none. Both 0 removes
    /// the platform when the station has another (adjusting stopping lines, T-5249 / T-5295), and is refused on a
    /// station's last platform, on a platform not on a piece, or on a single-track passing loop. A home-end station's
    /// platform (`Where::End`) has no edges, so only both 0 (removing it) is taken there.
    /// T-5024: a platform from before faces (`face == 0`) starts on its drawn side (`drawn_face`), and on a constructed
    /// station holds side changes with laid = 0 so built track stays unmoved until Construct. A side with no edge
    /// before gets one, which spreads the tracks beside as any face does (`station_spread`, refused where there is no room).
    /// T-4829: on a constructed station a change of sides moves built track, so it is held until Construct (`face_plan`),
    /// which lays it and charges its spread; sides set back to those laid drop the plan. Always an undoable edit, uncharged.
    pub fn set_platform_edges(&mut self, node: u32, platform: u32, right: f64, up: u8, down: u8) -> u32 {
        self.edit_platform_edges(node, platform, None, right, up, down)
    }

    /// T-5183, T-5431: move platform `platform` of stop node `node` to another track `key` of its home piece, with edges
    /// `up`/`down` in the picture's `right` frame (as `set_platform_edges`). A platform of `node` already on `key` trades
    /// tracks with it, keeping its own sides. Refused where the platform does not name a track on a home piece, where
    /// `key` is not a track of the piece, or on a single-track passing loop. On a constructed anchor a move that shifts a
    /// laid platform (the dragged one, or the one it trades with) is charged as any station edit (`run_charged`); a
    /// blueprint one stays held.
    pub fn move_platform(&mut self, node: u32, platform: u32, key: u8, right: f64, up: u8, down: u8) -> u32 {
        let net = &self.w.net;
        let (Some(_), Some(p)) = (net.station_data(node).filter(|d| d.berth.is_none() && d.road.is_none()), net.platform(PlatformId(platform)).filter(|p| p.node == node)) else {
            return self.refuse(Issue::NoSuchNode { node });
        };
        if let Some(PlatformAt::On { .. }) = p.at() {
            return self.edit_platform_edges(node, platform, Some(key), right, up, down);
        }
        self.refuse(Issue::PlatformOffTrack { node })
    }

    /// T-5229: add a platform to stop node `node` on track `key` of its piece with edges `up`/`down` in the picture's
    /// `right` frame (as `set_platform_edges`). On a constructed anchor station the new platform lands as a blueprint
    /// (`FACE_BLUEPRINT` + planned sides, laid and charged at Construct); on a blueprint station it lands directly.
    /// On a home-end station (`Where::End`), appends on `key` (charged if built).
    pub fn add_station_platform(&mut self, node: u32, key: u8, right: f64, up: u8, down: u8) -> u32 {
        let net = &self.w.net;
        let Some(old) = net.station_data(node).filter(|d| d.berth.is_none() && d.road.is_none()) else {
            return self.refuse(Issue::NoSuchNode { node });
        };
        if up > 1 || down > 1 || up + down == 0 {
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
                        with_face_plan(FACE_BLUEPRINT, new)
                    } else {
                        new
                    }
                }
                Where::End(_) => 0,
            };
            let mut at = old.at.clone();
            at.push(PlatformAt::On { piece, key, along: w, face });
            if old.built {
                let i = at.len() - 1;
                net.lay_blueprint_platforms(node, &mut at, i..i + 1);
            }
            let op = Op::Station { node, data: Some(StationData { at, one: 0, ..old }) };
            return self.commit_platform_edit(node, vec![op], matches!(w, Where::End(_)) && old.built);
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
        if up > 1 || down > 1 {
            return self.refuse(Issue::NoSuchNode { node });
        }
        let removing = target_key.is_none() && up + down == 0;
        let Some(PlatformAt::On { piece, key, along, face }) = p.at() else {
            return self.refuse(Issue::NoSuchNode { node });
        };
        if !net.edge_ok(piece) || (face & FACE_SIDES == 0 && !face_blueprint(face) && is_looped_single(net, node, piece, key)) {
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
        // T-5066: a blueprint platform on a constructed station keeps FACE_BLUEPRINT until Construct, updating its plan.
        // T-4829: a constructed station keeps the sides laid now until Construct. T-5024: a platform from before faces keeps
        // laid = 0 while held on a built station so built track never shifts before Construct; back to its drawn side drops
        // any plan.
        let new = if face_blueprint(face) {
            with_face_plan(FACE_BLUEPRINT | if moved_track { 0 } else { face & FACE_SIDES }, new)
        } else if moved_track {
            new
        } else {
            let had_sides = face & FACE_SIDES != 0 || (!old.built && face_plan(face) != 0);
            let drawn = if had_sides {
                face & FACE_SIDES
            } else {
                let Some(d) = drawn_face(net, piece, key, along.s(net.edge_len[piece as usize]), right) else {
                    return self.refuse(Issue::NoSuchNode { node });
                };
                d
            };
            if !had_sides && new == drawn {
                0
            } else if old.built && new != drawn {
                with_face_plan(face & FACE_SIDES, new)
            } else {
                new
            }
        };
        let (Some(i), Some(mut d)) = (idx, with_face(&old, next_key, new)) else {
            return self.refuse(Issue::NoSuchNode { node });
        };
        if face_blueprint(face) {
            net.lay_blueprint_platforms(node, &mut d.at, i..i + 1);
        }
        if !moved_track && d.at == old.at {
            return 0;
        }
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

/// What every line and direction stopping at a platform is kept to, as (stop node, platform id, `BOARD_ONLY` or
/// `ALIGHT_ONLY`), ascending; a platform where they differ, or one allows both, isn't in it.
pub(super) type PlatformMarks = Vec<(u32, u32, u8)>;

/// Where a line's trains stand for a stop: run, stop row, index into the run's nodes, and that node.
fn stands_of(ls: &LineSvc) -> impl Iterator<Item = (usize, usize, usize, u32)> + '_ {
    ls.runs.iter().enumerate().take(ls.live_runs()).filter(|(_, run)| !run.segs.is_empty())
        .flat_map(|(r, run)| run.stands().filter_map(move |(k, i)| Some((r, k, i, *run.nodes.get(i)?))))
}

impl TrackApi {
    /// The lines the station panel lists beside the platforms they stop at.
    fn listed_lines(&self) -> impl Iterator<Item = (u32, &LineSvc)> + '_ {
        self.w.svc.lines.iter().enumerate().map(|(l, ls)| (l as u32, ls)).filter(|&(l, ls)| self.svc_live(l, ls) && self.w.net.line_ok(l))
    }

    /// The `PlatformMarks` of the services as they are. Only stations where some line has a setting are looked at twice.
    fn platform_marks(&self) -> PlatformMarks {
        let net = &self.w.net;
        let nodes: BTreeSet<u32> = self.listed_lines()
            .filter(|(_, ls)| ls.only.iter().any(|kinds| !kinds.is_empty()))
            .flat_map(|(_, ls)| stands_of(ls).filter(|&(r, k, ..)| ls.stop_only_at(r, k) != 0).map(|x| x.3))
            .collect();
        if nodes.is_empty() {
            return vec![];
        }
        let mut marks: BTreeMap<(u32, u32), u8> = BTreeMap::new();
        let mut add = |n: u32, p: Option<PlatformId>, kind: u8| {
            if let Some(p) = p {
                marks.entry((n, p.0)).and_modify(|m| *m &= kind).or_insert(kind);
            }
        };
        for (l, ls) in self.listed_lines() {
            for (r, k, i, n) in stands_of(ls).filter(|x| nodes.contains(&x.3)) {
                add(n, ls.stop_platform(net, r, i, ls.running), ls.stop_only_at(r, k));
            }
            if ls.ends.iter().any(|e| !e.alts.is_empty() && e.station.is_some_and(|n| nodes.contains(&n))) {
                for alt in self.terminal_alt_ends(l).into_iter().filter(|x| nodes.contains(&x.station)) {
                    let (r, p) = (alt.run as usize, net.platform_on(alt.station, alt.alt_track));
                    // (the train arrives there on one run and leaves on the next)
                    add(alt.station, p, ls.stop_only_at(r, ls.run_stop_count(r).saturating_sub(1)));
                    add(alt.station, p, ls.stop_only_at(ls.after(r), 0));
                }
            }
        }
        marks.into_iter().filter(|x| x.1 != 0).map(|((n, p), kind)| (n, p, kind)).collect()
    }

    /// Bring the kept marks up to the services, and name the stations whose marks moved for the rows to read again. While
    /// answered edits owe services the marks stay: a line still owed would count as not stopping.
    pub(super) fn sync_marks(&mut self) {
        if self.w.owes() {
            return;
        }
        let now = self.platform_marks();
        let was = std::mem::replace(&mut self.marks, now);
        if was != self.marks {
            let moved = |a: &PlatformMarks, b: &PlatformMarks| a.iter().filter(|x| b.binary_search(x).is_err()).map(|x| x.0).collect::<Vec<_>>();
            self.touched.note_nodes(&moved(&was, &self.marks));
            self.touched.note_nodes(&moved(&self.marks, &was));
        }
    }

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

    /// The piece a station stands on and its chainage there (`slot_place`).
    fn station_place(&self, n: u32) -> Option<(u32, f64)> {
        self.w.net.slot_place(n)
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
                let off = tr.off.own_line_m() * k;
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

    /// T-5444: station `n`'s platforms may move between its tracks, the one rule the picture's drag targets and
    /// `move_platform` share: its platforms name their tracks on a home piece.
    fn platforms_move(&self, n: u32) -> bool {
        self.w.net.home_of(n).is_some()
    }

    /// Station `n`'s rows: its tracks with their platforms and the lines stopping beside each.
    fn station_rows(&self, n: u32, right: f64, lat: &dyn Fn(f64, f64) -> f64) -> Vec<Row> {
        let net = &self.w.net;
        let Some((e, s)) = self.station_place(n) else { return vec![] };
        let mut rows = self.piece_rows(e, s, right, lat);
        // (an anchor on single track has both platforms on its one track: a passing loop as at a node)
        let looped = rows.len() == 1 && net.node_platforms(n).count() >= 2;
        if !looped {
            for r in &mut rows {
                r.platform = net.platform_on(n, r.t).map_or(-1.0, |p| p.0 as f64);
            }
        } else {
            let mut it = net.node_platforms(n).map(|x| x.0 .0 as f64);
            let [along_id, against_id] = [it.next(), it.next()];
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
            // the passing loop (drawn, not yet track): a row each way, trains keeping to the running side
            let r = rows.pop().unwrap();
            let k = net.k_at(r.y);
            let keep_right = net.station_sides(n).near;
            for (way, side) in [(1u8, -1.0), (2, 1.0)] {
                let side = if keep_right { side } else { -side };
                let (x, y) = (r.x - right.sin() * side * 2.0 * k, r.y + right.cos() * side * 2.0 * k);
                rows.push(Row { t: r.t, piece: r.piece, key: r.key, way, platform: by_axis(heading(way)), x, y, lat: lat(x, y), edges: 0, edge_price: 0.0, lines: vec![] });
            }
        }
        // the lines stopping here, each beside the platforms its trains stand at (`LineSvc::stop_platform`); in a
        // passing loop, on the loop track its way takes
        for (l, ls) in self.listed_lines() {
            let circle = ls.kind == LoopKind::Circle;
            for (r, _, i, _) in stands_of(ls).filter(|x| x.3 == n) {
                let row = if looped {
                    let segs = &ls.runs[r].segs;
                    let x = if i > 0 { segs[i - 1] } else if circle { *segs.last().unwrap() } else { segs[0] };
                    let (_, _, th) = geom::pos_at(net.edge_pieces(e), s);
                    let travel = th + if x.dir() == 1 { PI } else { 0.0 };
                    let way = if (travel - right).cos() > 0.0 { 1 } else { 2 };
                    rows.iter_mut().find(|r| r.way == way)
                } else {
                    let plat = ls.stop_platform(net, r, i, ls.running);
                    plat.and_then(|p| rows.iter_mut().find(|row| row.platform == p.0 as f64))
                };
                if let Some(row) = row.filter(|row| !row.lines.contains(&l)) {
                    row.lines.push(l);
                }
            }
            // T-5350, T-7000: the other platforms an end uses, from `LineSvc::ends` (`terminal_alt_ends`).
            if !looped {
                for alt in self.terminal_alt_ends(l).into_iter().filter(|x| x.station == n) {
                    if let Some(row) = rows.iter_mut().find(|r| r.t == alt.alt_track).filter(|row| !row.lines.contains(&l)) {
                        row.lines.push(l);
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
                    // Blueprint platforms are never built yet, even when their sides are laid for blueprint track spread;
                    // an unbuilt station with held planned sides and no laid sides has nothing laid yet either.
                    let laid = if face_blueprint(face) || (!net.station_built(n) && face & FACE_SIDES == 0 && face_plan(face) != 0) {
                        0
                    } else if face & FACE_SIDES != 0 {
                        face
                    } else {
                        let Some(d) = drawn_face(net, piece, key, mid, right) else { continue };
                        d
                    };
                    // T-4829: drawn as Construct will leave it, each edge to be laid or taken away then marked
                    let f = if face_plan(face) != 0 { face_planned(face) } else { laid };
                    let up_is_left = up_is_piece_left(net, piece, mid, right);
                    let held = |right_side: bool| {
                        face_plan(face) != 0 && has_edge(f, right_side) != has_edge(laid, right_side)
                    };
                    r.edges = has_edge(f, !up_is_left) as u8 + 4 * has_edge(f, up_is_left) as u8 + 16 * held(!up_is_left) as u8 + 32 * held(up_is_left) as u8;
                    if net.station_built(n) && (f & FACE_SIDES) != FACE_SIDES {
                        r.edge_price = net.edge_add_price(n, piece, key);
                    }
                }
            }
        }
        rows
    }
}
