//! T-4749: the line tool's platform buttons (track-and-service.md "Platform stops"): each platform of a station a line
//! may stop at is on or off by itself, a through station's two (one each way) and a one-way or one-track station's one.

use super::lines::{edited_stops, settle_picks, settle_stops};
use super::*;
use crate::track::perdir::pick_of;

/// The side of a station's only platform (`Network::way_limited`): a one-way station's or a one-track station's.
const ONLY: u8 = 2;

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
    } else {
        &[]
    }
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

/// Whether line `d`'s trains stop at platform `side` of station `s`. At an end both of a through station's are
/// (a stop there is served as any stop, T-3711); a station another stop picked for its other way (`LineData::picks`)
/// has the platform that way.
fn platform_on(net: &Network, d: &LineData, s: u32, side: u8) -> bool {
    let n = d.stops.len();
    if let Some(k) = d.stops.iter().position(|&x| x == s) {
        if side == ONLY || k == 0 || k + 1 == n {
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
    /// T-4749: the platforms of the network line `line` could stop at by their own buttons, `[node, side, heading, on]`
    /// each: side 0 and 1 a through station's two, 2 a one-way or one-track station's one (`platform_sides`); heading the
    /// way its trains run there (radians, world frame); on 1 where the line's trains stop there (`platform_on`). Empty
    /// for a loop and a bus or ferry line, whose stops are clicked whole.
    pub fn line_platforms(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if d.bus.is_some() || d.ferry.is_some() || closed(&d.stops) {
            return vec![];
        }
        let mut out = vec![];
        for s in 0..net.node_count() as u32 {
            for &side in platform_sides(net, s) {
                if let Some(h) = heading(net, s, side) {
                    out.extend([s as f64, side as f64, h, if platform_on(net, &d, s, side) { 1.0 } else { 0.0 }]);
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
    pub fn platform_stop(&mut self, id: u32, station: u32, side: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let side = side.min(ONLY as u32) as u8;
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || closed(&d.stops) || !platform_sides(net, station).contains(&side) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let on = platform_on(net, &d, station, side);
        let n = d.stops.len();
        let Some(k) = d.stops.iter().position(|&x| x == station) else {
            let picked_by = d.picks.iter().find(|x| x.1 == station).map(|x| x.0);
            return match (picked_by, on) {
                // another stop's pick: that stop served one way
                (Some(t), true) => {
                    settle_picks(net, id, &mut d, Some((t, false)));
                    self.run(Op::Line { id, data: Some(d) })
                }
                // its other platform a stop's pick: a stop served both ways (the pick goes as it becomes a stop)
                (Some(_), false) => self.add_platform(id, station, None, None),
                (None, _) if side == ONLY => self.add_platform(id, station, None, Some((station, false))),
                (None, _) => self.add_platform(id, station, Some(side), None),
            };
        };
        let end = k == 0 || k + 1 == n;
        let mut stops = d.stops.clone();
        if !on {
            // served the other way only: both ways again
            d.ones.retain(|x| x.0 != station);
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
            let Some((st, path)) = edited_stops(net, &stops, d.hand, d.rules()) else { return self.refuse(Issue::LinePath { line: id }) };
            (d.stops, d.path) = (st, path);
            if !settle_stops(net, id, &mut d, Some((p, false))) {
                return self.refuse(Issue::LinePath { line: id });
            }
            return self.run(Op::Line { id, data: Some(d) });
        } else {
            return self.take_stop(id, station);
        }
        stops = d.stops.clone();
        let Some((st, path)) = edited_stops(net, &stops, d.hand, d.rules()) else { return self.refuse(Issue::LinePath { line: id }) };
        (d.stops, d.path) = (st, path);
        if !settle_stops(net, id, &mut d, None) {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run(Op::Line { id, data: Some(d) })
    }
}

impl TrackApi {
    /// T-4749: `station` put in line `id`'s stops as itself (`best_insert_exact`), a one-way stop the player set served
    /// by `side` where given, the picks settled with `force`.
    fn add_platform(&mut self, id: u32, station: u32, side: Option<u8>, force: Option<(u32, bool)>) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        d.ones.retain(|x| x.0 != station);
        if let Some(w) = side {
            d.ones.push((station, w));
        }
        let Some((stops, _)) = best_insert_exact(&self.w.net, id, station, &mut HopMemo::new(), d.rules()) else {
            if self.train_kept_off(&d.stops, station) {
                return self.refuse(Issue::TramTrack { line: id });
            }
            self.issues.clear();
            self.money_short = None;
            return 2;
        };
        let net = &self.w.net;
        let Some((stops, path)) = edited_stops(net, &stops, d.hand, d.rules()) else { return self.refuse(Issue::LinePath { line: id }) };
        (d.stops, d.path) = (stops, path);
        if !settle_stops(net, id, &mut d, force) {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run(Op::Line { id, data: Some(d) })
    }
}
