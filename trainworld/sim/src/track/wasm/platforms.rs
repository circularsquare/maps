//! T-4749: the line tool's platform buttons (track-and-service.md "Platform stops"): each platform of a station a line
//! may stop at is on or off by itself, a through station's two (one each way) and a one-way or one-track station's one.

use super::lines::{edited_stops, settle_picks, settle_stops};
use super::*;
use crate::track::perdir::pick_of;

/// The side of a station's only platform (`Network::way_limited`): a one-way station's or a one-track station's.
const ONLY: u8 = 2;
/// A `line_platforms` row's place where its platform names no track (a station by the node's axis, one platform a way).
const NO_PLACE: f64 = 255.0;

/// The way trains run at a one-way or one-track station (radians, world frame), as `line_stop_ways` draws it.
fn only_heading(net: &Network, s: u32) -> Option<f64> {
    net.leg_heading(s).or_else(|| net.one_side(s).map(|w| net.node_heading[s as usize] + if w == 0 { 0.0 } else { PI }))
}

/// The sides of station `s` with a button each: a through station's two (`can_one_stop`; the port side its trains
/// arrive by, as `LineData::ones`), else a station's only platform where it serves one way.
fn platform_sides(net: &Network, s: u32) -> &'static [u8] {
    if !net.node_ok(s) || !net.is_station(s) || net.is_port(s) || net.trackless(s) {
        &[]
    } else if net.can_one_stop(s) {
        &[0, 1]
    } else if only_heading(net, s).is_some() {
        &[ONLY]
    } else if let Some(side) = buffer_side(net, s) {
        if side == 0 { &[0] } else { &[1] }
    } else {
        &[]
    }
}

/// T-4773: the one port side of a buffer-stop terminal (a station at a track's end) where two or more of its platforms,
/// each on its own track, serve the trains arriving there: a line's pick there says which one it ends at.
fn buffer_side(net: &Network, s: u32) -> Option<u8> {
    let p = &net.node_ports[s as usize];
    (p.n == 1 && net.by_track(s) && net.side_places(s, p.side[0]).len() > 1).then_some(p.side[0])
}

/// The way trains run at platform `side` of station `s`: arriving by side 0 runs along the node's heading.
fn heading(net: &Network, s: u32, side: u8) -> Option<f64> {
    if side == ONLY { only_heading(net, s) } else { Some(net.node_heading[s as usize] + if side == 0 { 0.0 } else { PI }) }
}

/// The side of through station `p` whose trains run against those of stop `t` served one way (`t`'s pick).
fn side_against(net: &Network, t: u32, p: u32) -> Option<u8> {
    let a = only_heading(net, t)?;
    [0u8, 1].into_iter().find(|&w| heading(net, p, w).is_some_and(|b| (a + PI - b).cos() > 0.0))
}

/// T-5122: the single platform side (0 or 1) that an exact line uses at end stop `k` of `d`.
pub(super) fn exact_end_side(net: &Network, d: &LineData, k: usize) -> Option<u8> {
    let s = *d.stops.get(k)?;
    if d.stops.len() == 1 || d.path.is_empty() {
        return d.ones.iter().find(|x| x.0 == s).and_then(|&(_, w)| (w < 2).then_some(w));
    }
    if k + 1 == d.stops.len() {
        d.path.last().and_then(|&p| net.arrive_side(p))
    } else {
        d.path.first().and_then(|&p| net.leave_side(p).map(|w| 1 - w))
    }
}

/// T-5122: on an exact line, a former simple terminus that becomes an interior stop after a new stop is added
/// keeps only the single platform side it had, rather than implicitly auto-adding its opposite platform.
pub(super) fn preserve_exact_ends(net: &Network, before: &LineData, d: &mut LineData, new_stops: &[u32]) {
    if !before.exact || before.stops.len() < 2 || new_stops.len() <= before.stops.len() || closed(new_stops) {
        return;
    }
    let old_n = before.stops.len();
    for (old_k, &s) in [(0, &before.stops[0]), (old_n - 1, &before.stops[old_n - 1])] {
        let now_interior = new_stops.iter().position(|&x| x == s).is_some_and(|k| k > 0 && k + 1 < new_stops.len());
        if !now_interior || !net.can_one_stop(s) || net.station_upgrades(s) & crate::track::upgrades::TERMINAL != 0 {
            continue;
        }
        if let Some(side) = exact_end_side(net, before, old_k) {
            if net.side_places(s, side).len() < 2 {
                d.ones.retain(|x| x.0 != s);
                d.ones.push((s, side));
            }
        }
    }
}

/// Whether line `d`'s trains stop at platform `side` of station `s`. At an end both of a through station's are
/// (a stop there is served as any stop, T-3711), except on an exact line at a simple terminus (no Terminal upgrade
/// and 1 platform on this side), which uses only the single platform its trains arrive/depart on (T-5122); a station
/// another stop picked for its other way (`LineData::picks`) has the platform that way.
fn platform_on(net: &Network, d: &LineData, s: u32, side: u8) -> bool {
    let n = d.stops.len();
    if let Some(k) = d.stops.iter().position(|&x| x == s) {
        if side == ONLY {
            return true;
        }
        if k == 0 || k + 1 == n {
            if d.exact && net.station_upgrades(s) & crate::track::upgrades::TERMINAL == 0 && net.side_places(s, side).len() < 2 {
                if let Some(w) = exact_end_side(net, d, k) {
                    return w == side;
                }
            }
            return true;
        }
        return match d.ones.iter().find(|x| x.0 == s) {
            Some(&(_, w)) if w < 2 => w == side,
            _ => true,
        };
    }
    let Some(&(t, _)) = d.picks.iter().find(|x| x.1 == s) else { return false };
    side == ONLY || side_against(net, t, s).map_or(true, |w| w == side)
}

#[wasm_bindgen]
impl TrackApi {
    /// T-4749: the platforms of the network line `line` could stop at by their own buttons, `[node, side, heading, on,
    /// place, across]` each: side 0 and 1 a through station's two, 2 a one-way or one-track station's one
    /// (`platform_sides`); heading the way its trains run there (radians, world frame); on 1 where the line's trains stop
    /// there (`platform_on`). T-4773: one row per platform a side has, `place` its key for `platform_stop` (255 where
    /// the platform names no track) and `across` where it lies across the station, in tracks, growing to the right of
    /// the heading side 0 runs along; where a side has two or more platforms `on` is the one the line's pick names
    /// there. At a line's end only the side its trains arrive by has rows. Empty for a loop and a bus or ferry line,
    /// whose stops are clicked whole.
    pub fn line_platforms(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if d.bus.is_some() || d.ferry.is_some() || closed(&d.stops) {
            return vec![];
        }
        let mut out = vec![];
        let n = d.stops.len();
        for s in 0..net.node_count() as u32 {
            for &side in platform_sides(net, s) {
                let Some(h) = heading(net, s, side) else { continue };
                let on = platform_on(net, &d, s, side);
                let places = if side < 2 { net.side_places(s, side) } else { vec![] };
                // T-3973: no button for a platform on a track closed to the line
                let all = places.len();
                let open = net.line_rules(line).line;
                let places: Vec<_> = places.into_iter().filter(|&p| net.anchor_of(s).map_or(true, |(e, _)| net.key_open_to(e, p, open))).collect();
                if all > 0 && places.is_empty() {
                    continue;
                }
                let row = |on: bool, place: f64, across: f64| [s as f64, side as f64, h, if on { 1.0 } else { 0.0 }, place, across];
                if places.len() < 2 {
                    // (one platform: as before; across by the running side where its place is no track)
                    let at = places.first().map_or_else(
                        || match side {
                            ONLY => 0.0,
                            _ => if (side == 0) == net.right_hand { 0.5 } else { -0.5 },
                        },
                        |&p| net.place_slot(s, p) as f64,
                    );
                    out.extend(row(on, places.first().map_or(NO_PLACE, |&p| p as f64), at));
                    continue;
                }
                let end = d.stops.iter().position(|&x| x == s).is_some_and(|k| k == 0 || k + 1 == n);
                if end && !d.plats.iter().any(|x| x.0 == s && x.1 == side) {
                    continue;
                }
                for p in places {
                    out.extend(row(on && d.plats.contains(&(s, side, p)), p as f64, net.place_slot(s, p) as f64));
                }
            }
        }
        out
    }

    /// T-4749: a click on platform `side` of `station` (as `line_platforms` lists them) for line `id`. Off, the
    /// line's trains stop there that way: a stop of its own served one way, or, where its other platform is already
    /// stopped at, served both ways. On, they stop there no more and the station's other platform keeps its trains: a
    /// through station served both ways is served the other way only; a stop's only platform goes, and the station
    /// picked for its other way becomes the stop. At a line's end the stop goes. 2 when there is nowhere to put it.
    ///
    /// T-4773: `place` is the platform's key from `line_platforms` (255 where it names none). Where its side has two or
    /// more platforms, a click on one the line's pick there is not on moves the pick (the stop served that way again if
    /// it was not, the station added with the pick if the line did not stop there): the line is routed with its other
    /// picks as they are, and with only the new one where they leave it no way to reach it, else refused (2).
    pub fn platform_stop(&mut self, id: u32, station: u32, side: u32, place: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let side = side.min(ONLY as u32) as u8;
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || closed(&d.stops) || !platform_sides(net, station).contains(&side) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let on = platform_on(net, &d, station, side);
        let n = d.stops.len();
        let places = if side < 2 { net.side_places(station, side) } else { vec![] };
        let want = u8::try_from(place).ok().filter(|p| places.len() > 1 && places.contains(p)).map(|p| (side, p));
        if let (Some((_, p)), true) = (want, d.stops.contains(&station)) {
            if !on || !d.plats.contains(&(station, side, p)) {
                return self.move_pick(id, station, side, p, on);
            }
        }
        let Some(k) = d.stops.iter().position(|&x| x == station) else {
            let picked_by = d.picks.iter().find(|x| x.1 == station).map(|x| x.0);
            return match (picked_by, on) {
                // another stop's pick: that stop served one way
                (Some(t), true) => {
                    settle_picks(net, id, &mut d, Some((t, false)));
                    self.run_line_turnbacks(id, d, None)
                }
                // its other platform a stop's pick: a stop served both ways (the pick goes as it becomes a stop)
                (Some(_), false) => self.add_platform(id, station, None, None, None),
                (None, _) if side == ONLY => self.add_platform(id, station, None, Some((station, false)), None),
                (None, _) => self.add_platform(id, station, Some(side), None, want),
            };
        };
        let end = k == 0 || k + 1 == n;
        let mut stops = d.stops.clone();
        if !on {
            if end && d.exact && n >= 2 {
                return 0;
            }
            if end && d.exact && n == 1 {
                d.ones.retain(|x| x.0 != station);
                d.ones.push((station, side));
            } else {
                // served the other way only: both ways again
                d.ones.retain(|x| x.0 != station);
            }
        } else if side != ONLY && !end && !d.ones.iter().any(|x| x.0 == station && x.1 < 2) {
            d.ones.retain(|x| x.0 != station);
            d.ones.push((station, 1 - side));
        } else if let Some(p) = pick_of(&d.picks, station).filter(|_| !end) {
            // its pick stands in for it, served the way it was
            for s in stops.iter_mut().filter(|s| **s == station) {
                *s = p;
            }
            d.ones.retain(|x| x.0 != station);
            if let Some(w) = net.can_one_stop(p).then(|| side_against(net, station, p)).flatten() {
                d.ones.push((p, w));
            }
            let Some((st, path)) = edited_stops(net, &stops, d.keeps_order(), d.rules(id)) else { return self.refuse(Issue::LinePath { line: id }) };
            (d.stops, d.path) = (st, path);
            if !settle_stops(net, id, &mut d, Some((p, false))) {
                return self.refuse(Issue::LinePath { line: id });
            }
            return self.run_line_turnbacks(id, d, None);
        } else {
            return self.take_stop(id, station);
        }
        stops = d.stops.clone();
        let Some((st, path)) = edited_stops(net, &stops, d.keeps_order(), d.rules(id)) else { return self.refuse(Issue::LinePath { line: id }) };
        (d.stops, d.path) = (st, path);
        if !settle_stops(net, id, &mut d, None) {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run_line_turnbacks(id, d, None)
    }
}

impl TrackApi {
    /// T-4749: `station` put in line `id`'s stops as itself (`best_insert_exact`), a one-way stop the player set served
    /// by `side` where given, the picks settled with `force`. T-4773: `pick` (side, platform key) the platform it stops
    /// at, tried with the line's other picks as they are, then alone; None of them reaching it, the click is refused.
    fn add_platform(&mut self, id: u32, station: u32, side: Option<u8>, force: Option<(u32, bool)>, pick: Option<(u8, u8)>) -> u32 {
        let tries = if pick.is_some() { 2 } else { 1 };
        for t in 0..tries {
            let last = t + 1 == tries;
            let Some(before) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
            let mut d = before.clone();
            d.ones.retain(|x| x.0 != station);
            if let Some(w) = side {
                d.ones.push((station, w));
            }
            if let Some((s, p)) = pick {
                if t == 1 {
                    d.plats.clear();
                }
                d.plats.retain(|x| !(x.0 == station && x.1 == s));
                d.plats.push((station, s, p));
            }
            let Some((stops, _)) = best_insert_exact(&self.w.net, id, station, &mut HopMemo::new(), d.rules(id)) else {
                if !last {
                    continue;
                }
                if self.train_kept_off(&d.stops, station) {
                    return self.refuse(Issue::TramTrack { line: id });
                }
                if let Some(code) = self.offer_add_platform(id, station, side, force, pick) {
                    return code;
                }
                self.issues.clear();
                self.money_short = None;
                return 2;
            };
            let net = &self.w.net;
            preserve_exact_ends(net, &before, &mut d, &stops);
            let Some((stops, path)) = edited_stops(net, &stops, d.keeps_order(), d.rules(id)) else {
                if !last {
                    continue;
                }
                if let Some(code) = self.offer_add_platform(id, station, side, force, pick) {
                    return code;
                }
                return self.refuse(Issue::LinePath { line: id });
            };
            (d.stops, d.path) = (stops, path);
            if !settle_stops(net, id, &mut d, force) || pick.is_some_and(|(s, p)| !stops_at_pick(net, id, &d, station, s, p)) {
                if !last {
                    continue;
                }
                if let Some(code) = self.offer_add_platform(id, station, side, force, pick) {
                    return code;
                }
                return self.refuse(Issue::LinePath { line: id });
            }
            return self.run_line_or_offer(id, d, None, pick.map(|(s, p)| (station, s, p)), force);
        }
        2
    }

    /// T-3975: plan crossovers when `add_platform` cannot reach `station` / `pick` without them.
    fn offer_add_platform(&mut self, id: u32, station: u32, side: Option<u8>, force: Option<(u32, bool)>, pick: Option<(u8, u8)>) -> Option<u32> {
        let tries = if pick.is_some() { 2 } else { 1 };
        let mut no_room: Option<(u32, u32)> = None;
        for t in 0..tries {
            let mut d = self.w.net.line_data(id)?;
            d.ones.retain(|x| x.0 != station);
            if let Some(w) = side {
                d.ones.push((station, w));
            }
            if let Some((s, p)) = pick {
                if t == 1 {
                    d.plats.clear();
                }
                d.plats.retain(|x| !(x.0 == station && x.1 == s));
                d.plats.push((station, s, p));
            }
            let Some(stops) = crossovers::relaxed_insert_stops(&self.w.net, &d.stops, station, d.rules(id)) else { continue };
            d.stops = stops;
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                id,
                data: d,
                pick: pick.map(|(s, p)| (station, s, p)),
                force,
                drop_back: false,
            });
            match outcome {
                crossovers::PlacerOutcome::Offer => return self.finish_placer(id, outcome),
                crossovers::PlacerOutcome::NoRoom { from, to } => {
                    if no_room.is_none() {
                        no_room = Some((from, to));
                    }
                }
                crossovers::PlacerOutcome::Unreachable => {}
            }
        }
        no_room.and_then(|(from, to)| self.finish_placer(id, crossovers::PlacerOutcome::NoRoom { from, to }))
    }

    /// T-4773: line `id`'s pick at `station` for trains arriving by `side` moved to platform `place` (`platform_stop`):
    /// the stop served both ways again if `on` is false. Routed with the line's other picks as they are; where they
    /// leave no way to it (trains keep their track between stations), with only this one, the others following where the
    /// line then stops (the reconcile after the edit). Neither reaching it, refused. The kept return goes with it: it
    /// would be read as where the line stops.
    fn move_pick(&mut self, id: u32, station: u32, side: u8, place: u8, on: bool) -> u32 {
        let Some(d0) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let net = &self.w.net;
        let cand_for = |keep: bool| -> LineData {
            let mut d = d0.clone();
            if !on {
                d.ones.retain(|x| x.0 != station);
            }
            if !keep {
                d.plats.clear();
            }
            d.plats.retain(|x| !(x.0 == station && x.1 == side));
            d.plats.push((station, side, place));
            d
        };
        let routed = |keep: bool| -> Option<LineData> {
            let mut d = cand_for(keep);
            let (stops, path) = edited_stops(net, &d.stops, d.keeps_order(), d.rules(id))?;
            (d.stops, d.path) = (stops, path);
            (settle_stops(net, id, &mut d, None) && stops_at_pick(net, id, &d, station, side, place)).then_some(d)
        };
        let Some(d) = routed(true).or_else(|| routed(false)) else {
            let mut no_room: Option<(u32, u32)> = None;
            for keep in [true, false] {
                let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                    id,
                    data: cand_for(keep),
                    pick: Some((station, side, place)),
                    force: None,
                    drop_back: true,
                });
                match outcome {
                    crossovers::PlacerOutcome::Offer => {
                        if let Some(code) = self.finish_placer(id, outcome) {
                            return code;
                        }
                    }
                    crossovers::PlacerOutcome::NoRoom { from, to } => {
                        if no_room.is_none() {
                            no_room = Some((from, to));
                        }
                    }
                    crossovers::PlacerOutcome::Unreachable => {}
                }
            }
            if let Some((from, to)) = no_room {
                if let Some(code) = self.finish_placer(id, crossovers::PlacerOutcome::NoRoom { from, to }) {
                    return code;
                }
            }
            return self.refuse(Issue::LinePath { line: id });
        };
        self.run_line_or_offer(id, d, Some(Op::Back { id, back: None }), Some((station, side, place)), None)
    }
}

/// T-4773: whether line data `d`'s trains stop at platform `place` of `station` for those arriving by `side`, as the
/// reconcile after the edit will set its pick (`Network::plats_now`): where its path stops, else its return run (the
/// partner lookup where it stops at the picks, else routed to them).
pub(super) fn stops_at_pick(net: &Network, id: u32, d: &LineData, station: u32, side: u8, place: u8) -> bool {
    let rules = d.rules(id);
    let mut now = net.run_plats(&d.stops, &d.path, rules);
    if let Some((own, back)) = net.back_run_of(&d.stops, &d.path, rules) {
        for x in net.run_plats(&own, &back, rules) {
            if !now.iter().any(|y| (y.0, y.1) == (x.0, x.1)) {
                now.push(x);
            }
        }
    }
    now.contains(&(station, side, place))
}
