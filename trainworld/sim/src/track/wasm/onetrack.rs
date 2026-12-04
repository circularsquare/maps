//! T-3332: one-track stations (`StationData::one`): a station's platform on one track only, switched
//! from the station panel. Placing one is `set_station_one` before `add_station` (draw.rs).

use super::*;
use crate::track::upgrades;

#[wasm_bindgen]
impl TrackApi {
    /// T-3332: put a station's platforms on one track (`one` true) or on both. On double track a
    /// station going to one track keeps the way that leaves every line stopping there able to (the
    /// way along the station's axis first), and loses a terminal or passing tracks; on single track it
    /// becomes a stop where trains cannot pass. A blueprint station changes free; a constructed one
    /// pays the difference going to both tracks and gets nothing back going to one. A change a line
    /// stopping there cannot take is refused (`OneTrackStop` names it). One undoable edit.
    pub fn set_station_tracks(&mut self, node: u32, one: bool) -> u32 {
        let Some(old) = self.w.net.station_data(node).filter(|d| d.berth.is_none() && d.road.is_none()) else { return self.refuse(Issue::NoSuchNode { node }) };
        if (old.one != 0) == one {
            return 0;
        }
        if !one {
            return self.station_one_op(node, self.station_for_one(node, &old, 0));
        }
        if !self.one_fits(node) {
            return self.refuse(Issue::OneTrackHere { node });
        }
        if self.joined_keeps_both(node, &old) {
            return self.refuse(Issue::OneTrackJoined { node });
        }
        let d = StationData { upgrades: old.upgrades & !upgrades::TERMINAL, ..old };
        if self.w.net.node_tracks(node) == 1 {
            return self.station_one_op(node, self.station_for_one(node, &d, 1));
        }
        // the way a trial takes without refusal, else the first way's refusal
        let first = self.station_for_one(node, &d, 1);
        if self.w.trial(Op::Station { node, data: Some(first.clone()) }).is_ok() {
            return self.station_one_op(node, first);
        }
        let second = self.station_for_one(node, &d, 2);
        if self.w.trial(Op::Station { node, data: Some(second.clone()) }).is_ok() {
            return self.station_one_op(node, second);
        }
        self.station_one_op(node, first)
    }

    /// T-3332: put a station on double track on the one track that serves trains going `heading` (radians,
    /// world frame), from both tracks or from the other track: one undoable edit, charged as
    /// `set_station_tracks` is. A line stopping there that cannot take it refuses the change.
    pub fn set_station_way(&mut self, node: u32, heading: f64) -> u32 {
        let Some(old) = self.w.net.station_data(node).filter(|d| d.berth.is_none() && d.road.is_none()) else { return self.refuse(Issue::NoSuchNode { node }) };
        if let Some(issue) = self.way_refusal(node, &old) {
            return self.refuse(issue);
        }
        let way = crate::track::net::one_for_travel(heading);
        if old.one == way {
            return 0;
        }
        let d = StationData { upgrades: old.upgrades & !upgrades::TERMINAL, ..old };
        self.station_one_op(node, self.station_for_one(node, &d, way))
    }

    /// T-3332: turn a one-track station on double track round: its platform to the other track, so its
    /// trains are those running the other way. Free, undoable; refused where a line stopping there
    /// cannot take it.
    pub fn reverse_station(&mut self, node: u32) -> u32 {
        let Some(old) = self.w.net.station_data(node).filter(|d| d.one != 0) else { return self.refuse(Issue::NoSuchNode { node }) };
        if self.w.net.one_side(node).is_none() {
            return 0;
        }
        let way = 3 - old.one;
        self.station_one_op(node, self.station_for_one(node, &old, way))
    }

    /// T-3332: what a constructed one-track station pays, US$M, going to platforms on both tracks (the
    /// price difference, as `set_station_tracks` charges it); 0 for any other node.
    pub fn station_tracks_cost(&self, node: u32) -> f64 {
        let net = &self.w.net;
        if !net.one_track(node) {
            return 0.0;
        }
        let i = node as usize;
        let wet = net.water_mask.is_water(net.node_x[i], net.node_y[i]);
        let price = |tracks: u8| crate::track::cost::station_cost_k(net.node_kind(node), net.node_level[i], net.platform_len(i as u32), tracks, wet);
        // on a passing loop both platforms are priced as the one-track station (`priced_tracks`): going back to both is free
        (price(net.priced_tracks(i, net.node_tracks(node), true)) - price(1)).max(0.0)
    }

    /// T-3332: the station's platforms are on one track: 0 both, 1 one track on double track
    /// (`station_one_heading` gives its trains' way), 2 a stop with no passing loop on single track.
    pub fn station_one(&self, node: u32) -> u8 {
        let net = &self.w.net;
        if !net.one_track(node) { 0 } else if net.one_side(node).is_some() { 1 } else { 2 }
    }

    /// T-3332: the heading (radians, world frame) of the trains a one-track station on double track
    /// serves; NaN for any other node.
    pub fn station_one_heading(&self, node: u32) -> f64 {
        let net = &self.w.net;
        net.one_side(node).map_or(f64::NAN, |s| net.node_heading[node as usize] + if s == 0 { 0.0 } else { std::f64::consts::PI })
    }

    /// T-4037: the piece an anchor stands on and its platforms' middle there, m; empty for any other node. The map
    /// draws its platform along that piece.
    pub fn station_anchor(&self, node: u32) -> Vec<f64> {
        self.w.net.anchor_of(node).map_or(vec![], |(e, mid)| vec![e as f64, mid])
    }

    /// The constructed-or-not stations with one platform track (`Network::one_platform`), for the
    /// upkeep the app shows.
    pub fn one_platform_stations(&self) -> Vec<u32> {
        let net = &self.w.net;
        (0..net.node_count() as u32).filter(|&n| net.one_platform(n)).collect()
    }

    /// T-3332: the one-track stations, `[node, one]` each (`StationData::one`), for the map's drawing.
    pub fn one_track_stations(&self) -> Vec<f64> {
        let net = &self.w.net;
        (0..net.node_count() as u32).filter(|&n| net.one_track(n)).flat_map(|n| [n as f64, self.station_one(n) as f64]).collect()
    }
}

impl TrackApi {
    /// `old` with its platforms set for `one` (0 both tracks, 1 along axis, 2 against it): anchors re-lay via
    /// `anchor_at` keeping surviving faces; pinned node stations update their slot list; by-axis stations set `one`.
    fn station_for_one(&self, node: u32, old: &StationData, one: u8) -> StationData {
        use crate::track::net::{PlatformAt, PlatformsAt};
        if let Some((e, mid)) = self.w.net.anchor_of(node) {
            let mut at = self.w.net.anchor_at(e, mid, one);
            crate::track::net::Network::keep_faces(&old.at, &mut at);
            return StationData { one, at, ..old.clone() };
        }
        if !old.at.is_empty() {
            let at = if one == 0 {
                if self.w.net.node_tracks(node) == 2 {
                    let mut list = old.at.0.clone();
                    for s in 0..2u8 {
                        if !list.contains(&PlatformAt::Slot(s)) {
                            list.push(PlatformAt::Slot(s));
                        }
                    }
                    PlatformsAt(list)
                } else {
                    PlatformsAt::default()
                }
            } else {
                let side = if (one == 1) == self.w.net.axis_along_heading(node) { 0 } else { 1 };
                let p = &self.w.net.node_ports[node as usize];
                let slot = (0..2u8)
                    .find(|&s| {
                        (0..p.n as usize).any(|k| {
                            if p.side[k] != side {
                                return false;
                            }
                            let (c, e) = (p.end[k], p.end[k] >> 1);
                            let n_tr = self.w.net.edge_recs[e as usize].recs().len();
                            let as_is = (p.side[k] == 1) == (c & 1 == 0);
                            let ps = if as_is { s as usize } else { n_tr.wrapping_sub(1 + s as usize) };
                            let inn = if c & 1 == 0 { crate::track::compile::WAY_BA } else { crate::track::compile::WAY_AB };
                            self.w.net.slot_ways(e).get(ps).is_some_and(|&w| w & inn != 0)
                        })
                    })
                    .unwrap_or_else(|| if (side == 0) == self.w.net.right_hand { 1 } else { 0 });
                PlatformsAt(vec![PlatformAt::Slot(slot)])
            };
            return StationData { one, at, ..old.clone() };
        }
        StationData { one, ..old.clone() }
    }

    /// A station change from the panel: charged when constructed (going to both tracks costs the
    /// difference; to one, nothing back). T-5249: removing a platform adjusts or drops affected stops cleanly.
    fn station_one_op(&mut self, node: u32, d: StationData) -> u32 {
        if d.one != 0 {
            return self.run_station_platform_edit(node, d, false);
        }
        let op = Op::Station { node, data: Some(d.clone()) };
        // T-3971: a platform each way on two-way single track takes its passing loop in the edit
        let (ops, fresh) = self.with_loops(vec![op], &[node]);
        let op = Op::Batch(ops);
        let r = if d.built { self.run_charged(op) } else { self.run(op) };
        if r != 0 {
            self.release(&fresh.0, &fresh.1);
        }
        r
    }

    /// T-5249: apply a station platform edit (`Op::Station { node, data: Some(d) }`) together with any
    /// line stop adjustments needed so removing or moving a platform with stopping lines succeeds and
    /// undoes as one atomic edit.
    pub(super) fn run_station_platform_edit(&mut self, node: u32, d: StationData, charged: bool) -> u32 {
        let station_op = Op::Station { node, data: Some(d) };
        let line_ops = self.adjust_lines_for_platform_change(node, &station_op);
        let op = if line_ops.is_empty() {
            station_op
        } else {
            let mut batch = Vec::with_capacity(1 + line_ops.len());
            batch.push(station_op);
            batch.extend(line_ops);
            Op::Batch(batch)
        };
        if charged { self.run_charged(op) } else { self.run(op) }
    }

    /// T-5249: sketch `station_op` on `node` and compute ops for affected rail lines: re-assigning to
    /// another platform at `node` when a valid route exists, otherwise dropping `node` (and leaving the
    /// line broken with an empty path if no route remains).
    fn adjust_lines_for_platform_change(&mut self, node: u32, station_op: &Op) -> Vec<Op> {
        let affected: Vec<(u32, LineData, Option<crate::track::net::RoutedBack>, bool)> = {
            let net = &self.w.net;
            (0..net.line_count() as u32)
                .filter(|&l| {
                    net.line_ok(l)
                        && !net.is_share(l)
                        && !net.line_broken[l as usize]
                        && !net.is_bus(l)
                        && !net.is_ferry(l)
                        && (net.line_stops(l).contains(&node)
                            || net.line_picks(l).iter().any(|x| x.0 == node || x.1 == node)
                            || net.line_exact_stops(l).iter().any(|r| r.iter().any(|s| s.node == node))
                            || net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| b.stops.contains(&node)))
                })
                .filter_map(|l| {
                    let d = net.line_data(l)?;
                    let back = net.line_back.get(l as usize).and_then(|b| b.as_ref()).cloned();
                    let asym = net.exact_asymmetric(l);
                    Some((l, d, back, asym))
                })
                .collect()
        };
        if affected.is_empty() {
            return vec![];
        }
        let Ok(inv) = self.w.sketch(station_op.clone(), false) else {
            return vec![];
        };
        let mut ops = vec![];
        for (l, mut d, had_back, was_asym) in affected {
            let net = &self.w.net;
            let orig_d = d.clone();
            let orig_back = had_back.clone();
            let rule_line = net.rule_line(l);

            if d.exact && (!d.exact_stops[0].is_empty() || !d.exact_stops[1].is_empty()) {
                let stop_valid = |es: &crate::track::net::ExactStop| -> bool {
                    if es.node != node {
                        return true;
                    }
                    if !net.node_ok(node) || !net.is_station(node) {
                        return false;
                    }
                    if es.side < 2 {
                        if net.by_track(node) {
                            let sp = net.side_places(node, es.side);
                            !sp.is_empty() && es.place.map_or(true, |p| sp.contains(&p))
                        } else {
                            net.one_side(node).map_or(true, |w| w == es.side)
                        }
                    } else {
                        true
                    }
                };
                let was_closed = crate::track::net::exact_closed(&d.exact_stops[0]);
                let mut changed = false;
                for run in &mut d.exact_stops {
                    let before = run.len();
                    run.retain(stop_valid);
                    run.dedup();
                    if run.len() != before {
                        changed = true;
                    }
                }
                crate::track::net::reclose_exact_loop(&mut d.exact_stops[0], was_closed);
                let path_passes_node = |stops: &[u32], path: &[crate::track::net::PathEntry], run: u8| -> bool {
                    if path.is_empty() || !stops.contains(&node) {
                        return false;
                    }
                    let rules = d.rules(rule_line).for_run(run);
                    let sn = net.stop_nodes_for(path, stops);
                    let turns = net.stop_turns(&sn, path);
                    net.match_run(&sn.nodes, stops, &turns, rules, &sn.arr).map_or(true, |(at, _)| {
                        let idx: Vec<u32> = at.iter().map(|&k| k as u32).collect();
                        let pass = net.run_passes(path, &idx, false);
                        stops.iter().enumerate().any(|(i, &s)| s == node && pass.get(i).copied().unwrap_or(true))
                    })
                };
                let needs_reroute = changed
                    || (!d.path.is_empty() && path_passes_node(&d.stops, &d.path, 0))
                    || had_back.as_ref().is_some_and(|b| path_passes_node(&b.stops, &b.path, 1));
                if needs_reroute {
                    if changed {
                        d.stops = d.exact_stops[0].iter().map(|s| s.node).collect();
                        d.picks.retain(|x| x.0 != node && x.1 != node);
                        d.ones.retain(|x| x.0 != node);
                        d.plats.retain(|x| x.0 != node);
                        d.only.retain(|x| x.0 != node || d.exact_stops.iter().any(|r| r.iter().any(|s| s.node == node)));
                    }
                    let back_nodes: Vec<u32> = d.exact_stops[1].iter().map(|s| s.node).collect();
                    let tram = net.stops_tram(&d.stops) || net.stops_tram(&back_nodes) || net.path_tram(&d.path);
                    let rules = d.rules(rule_line);
                    let fwd = if d.exact_stops[0].len() >= 2 {
                        net.route_exact_hops(&d.exact_stops[0], rules.for_run(0), tram, crate::track::net::Arrived::None).ok()
                    } else {
                        None
                    };
                    let back = if d.exact_stops[1].len() >= 2 {
                        net.route_exact_hops(&d.exact_stops[1], rules.for_run(1), tram, crate::track::net::Arrived::None)
                            .ok()
                            .map(|bp| crate::track::net::RoutedBack { stops: back_nodes.clone(), path: bp })
                    } else {
                        None
                    };
                    let back_needed = d.exact_stops[1].len() >= 2;
                    if let Some(fp) = fwd.filter(|_| !back_needed || back.is_some()) {
                        net.fill_first_exact_stop(&mut d.exact_stops[0], &fp);
                        d.path = fp;
                        ops.push(Op::Line { id: l, data: Some(d) });
                        if back != orig_back || back.is_some() {
                            ops.push(Op::Back { id: l, back });
                        }
                    } else {
                        d.path = vec![];
                        ops.push(Op::Line { id: l, data: Some(d) });
                        if had_back.is_some() {
                            ops.push(Op::Back { id: l, back: None });
                        }
                    }
                }
                continue;
            }

            let mut new_back: Option<Option<crate::track::net::RoutedBack>> = None;
            if !d.picks.is_empty() {
                let gone = net.picks_gone(l);
                if !gone.is_empty() {
                    d.picks.retain(|x| !gone.contains(&x.0) && !gone.contains(&x.1));
                    if !was_asym && had_back.is_some() {
                        new_back = Some(None);
                    }
                }
            }

            let stale_plats = d.plats.iter().any(|&(st, side, place)| {
                st == node && !net.side_places(node, side).contains(&place)
            });
            if stale_plats {
                d.plats.retain(|&(st, side, place)| st != node || net.side_places(node, side).contains(&place));
            }

            let forced_side_gone = d.ones.iter().find(|x| x.0 == node).is_some_and(|&(_, w)| {
                w < 2 && (net.one_side(node).is_some_and(|s| s != w) || (net.by_track(node) && net.side_places(node, w).is_empty()))
            });

            if was_asym {
                if let Some(ref b) = had_back {
                    if b.stops.contains(&node) {
                        let rules1 = d.rules(rule_line).for_run(1);
                        let run_stops_at_node = |bs: &[u32], bp: &[crate::track::net::PathEntry]| {
                            let sn = net.stop_nodes_for(bp, bs);
                            let turns = net.stop_turns(&sn, bp);
                            net.match_run(&sn.nodes, bs, &turns, rules1, bp).is_some_and(|(at, _)| {
                                let idx: Vec<u32> = at.iter().map(|&k| k as u32).collect();
                                let pass = net.run_passes(bp, &idx, false);
                                bs.iter().enumerate().all(|(i, &s)| s != node || !pass.get(i).copied().unwrap_or(true))
                            })
                        };
                        let back_ok = !forced_side_gone && !stale_plats && run_stops_at_node(&b.stops, &b.path);
                        if !back_ok {
                            let tram = net.stops_tram(&d.stops) || net.stops_tram(&b.stops) || net.path_tram(&d.path);
                            let kept_same = (!forced_side_gone)
                                .then(|| net.route_hops_t(&b.stops, rules1, tram).ok().filter(|bp| run_stops_at_node(&b.stops, bp)))
                                .flatten();
                            if let Some(bp) = kept_same {
                                new_back = Some(Some(crate::track::net::RoutedBack { stops: b.stops.clone(), path: bp }));
                            } else {
                                let mut b_kept: Vec<u32> = b.stops.iter().copied().filter(|&s| s != node).collect();
                                b_kept.dedup();
                                if b_kept.len() >= 2 {
                                    new_back = Some(net.route_hops_t(&b_kept, rules1, tram).ok().map(|bp| crate::track::net::RoutedBack { stops: b_kept, path: bp }));
                                } else {
                                    new_back = Some(None);
                                }
                            }
                        }
                    }
                }
            }

            fn cur_back<'a>(nb: &'a Option<Option<crate::track::net::RoutedBack>>, hb: &'a Option<crate::track::net::RoutedBack>) -> Option<&'a crate::track::net::RoutedBack> {
                match nb {
                    Some(b) => b.as_ref(),
                    None => hb.as_ref(),
                }
            }
            let check_cur = |d: &LineData, back: Option<&crate::track::net::RoutedBack>| {
                let once = d.one_way || net.runs_once(l, &d.stops, &d.path);
                net.check_route_back(l, &d.stops, &d.path, once, back, d.rules(rule_line), &d.picks).is_ok()
            };
            let line_valid_now = !forced_side_gone && !stale_plats && if was_asym {
                let b_ref = cur_back(&new_back, &had_back);
                b_ref.is_some() && check_cur(&d, b_ref)
            } else {
                check_cur(&d, None)
            };

            if !line_valid_now {
                let mut reassigned = false;
                if !forced_side_gone && d.stops.contains(&node) {
                    let rules = d.rules(rule_line);
                    if let Some((st, path)) = super::lines::edited_stops(net, &d.stops, d.keeps_order(), rules) {
                        let once = d.one_way || net.runs_once(l, &st, &path);
                        let b_ref = if was_asym { cur_back(&new_back, &had_back) } else { None };
                        if net.check_route_back(l, &st, &path, once, b_ref, rules, &d.picks).is_ok() {
                            d.stops = st;
                            d.path = path;
                            reassigned = true;
                            if !was_asym && had_back.is_some() {
                                new_back = Some(None);
                            }
                        }
                    }
                }

                if !reassigned && d.stops.contains(&node) {
                    let old_stops = d.stops.clone();
                    let mut kept: Vec<u32> = d.stops.iter().copied().filter(|&s| s != node).collect();
                    kept.dedup();
                    if closed(&old_stops) && kept.len() >= 2 && kept[0] != kept[kept.len() - 1] {
                        kept.push(kept[0]);
                    }
                    d.ones.retain(|x| x.0 != node);
                    d.plats.retain(|x| x.0 != node);
                    d.picks.retain(|x| x.0 != node && x.1 != node);
                    d.only.retain(|x| x.0 != node);
                    super::lines::drop_promoted_end_ones(&old_stops, &kept, &mut d.ones);
                    if kept.len() < 2 {
                        d.stops = kept;
                        d.path = vec![];
                        if had_back.is_some() {
                            new_back = Some(None);
                        }
                    } else {
                        let rules = d.rules(rule_line);
                        let b_ref = if was_asym { cur_back(&new_back, &had_back) } else { None };
                        let routed = super::lines::edited_stops(net, &kept, d.keeps_order(), rules).filter(|(st, path)| {
                            let once = d.one_way || net.runs_once(l, st, path);
                            net.check_route_back(l, st, path, once, b_ref, rules, &d.picks).is_ok()
                        });
                        match routed {
                            Some((st, path)) => {
                                d.stops = st;
                                d.path = path;
                                if !was_asym && had_back.is_some() {
                                    new_back = Some(None);
                                }
                            }
                            None => {
                                d.stops = kept;
                                d.path = vec![];
                                if had_back.is_some() {
                                    new_back = Some(None);
                                }
                            }
                        }
                    }
                } else if !reassigned && !check_cur(&d, if was_asym { cur_back(&new_back, &had_back) } else { None }) {
                    // `node` was only in `picks` or `line_back`, yet the line is now unroutable: leave broken.
                    d.path = vec![];
                    if had_back.is_some() {
                        new_back = Some(None);
                    }
                }
            }

            let path_changed = d.path != orig_d.path;
            if d != orig_d {
                ops.push(Op::Line { id: l, data: Some(d) });
            }
            if let Some(nb) = new_back {
                if nb != orig_back || (path_changed && nb.is_some()) {
                    ops.push(Op::Back { id: l, back: nb });
                }
            } else if path_changed && was_asym && had_back.is_some() {
                // `Op::Line` clears `line_back` when `path` changes; preserve a still-valid asymmetric return run.
                ops.push(Op::Back { id: l, back: had_back });
            }
        }
        self.w.unsketch(inv);
        ops
    }

    /// T-3964: a station of several stop nodes with a terminal, which every stop node shares: one going to one track
    /// would take it from the others too.
    fn joined_keeps_both(&self, node: u32, d: &StationData) -> bool {
        d.upgrades & upgrades::TERMINAL != 0 && self.w.net.station_of(node).is_some_and(|s| self.w.net.station_nodes(s).len() > 1)
    }

    /// Why station `node` (its data `d`) cannot serve one way of its double track (`set_station_way`), None where it can;
    /// the platform picture offers a one-track station's platform the other track by it too (`platforms_move`).
    pub(super) fn way_refusal(&self, node: u32, d: &StationData) -> Option<Issue> {
        if !self.one_fits(node) || self.w.net.node_tracks(node) != 2 {
            return Some(Issue::OneTrackHere { node });
        }
        self.joined_keeps_both(node, d).then_some(Issue::OneTrackJoined { node })
    }

    /// A one-track station can go on node `node`: through track with the same tracks both sides
    /// (one-way single track included: its natural station, one platform, players asked 2026-11-13), or
    /// the end of single track.
    pub(super) fn one_fits(&self, node: u32) -> bool {
        let net = &self.w.net;
        // T-4037: an anchor lies inside one piece, the same tracks both sides
        if let Some((e, _)) = net.anchor_of(node) {
            return matches!(net.edge_tracks[e as usize], 1 | 2);
        }
        let p = &net.node_ports[node as usize];
        // the end of single track is a one-platform stop too (T-3411)
        if p.n == 1 {
            return net.edge_tracks[(p.end[0] >> 1) as usize] == 1;
        }
        if p.n != 2 || p.side[0] == p.side[1] {
            return false;
        }
        let (e0, e1) = (p.end[0] >> 1, p.end[1] >> 1);
        let t = net.edge_tracks[e0 as usize];
        t == net.edge_tracks[e1 as usize] && (t == 1 || t == 2)
    }
}
