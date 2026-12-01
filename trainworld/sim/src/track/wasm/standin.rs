//! T-4909: a tap on another stop node of the station a line stops at, the stand-in a stop's runs may use
//! (`Network::stand_in`, notes/T-4909.md): it moves one run's stop to that node, or takes the stop out where it is in use.

use super::*;
use super::lines::{drawn_edges_memo, edited_stops, edited_stops_memo, settle_stops};
use crate::track::perdir::StandIn;

impl TrackApi {
    /// The line tool's tap on `station`, no stop of line `id`, where it stands in for one of the stops: 0 done, otherwise
    /// refused. None where it is no stand-in (`add_stop` adds it).
    pub(super) fn stand_in_tap(&mut self, id: u32, station: u32) -> Option<u32> {
        Some(match self.w.net.stand_in(id, station)? {
            StandIn::Out(s) => self.take_stop(id, s),
            StandIn::Pick { stop, heading } => match self.set_stop_pick(id, stop, heading, station) {
                1 => {
                    self.issues.clear();
                    self.money_short = None;
                    0
                }
                r => r,
            },
            StandIn::Swap(s) => self.swap_stop(id, s, station),
        })
    }

    /// Line `id`'s stops with `m` in place of stop `s` (every visit), the path routed again and the stops' picks and
    /// settings following the stop. 0 done, otherwise refused.
    fn swap_stop(&mut self, id: u32, s: u32, m: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let net = &self.w.net;
        swap_in(&mut d, s, m);
        let Some((stops, path)) = edited_stops(net, &d.stops, d.hand, d.rules(id)) else { return self.refuse(Issue::LinePath { line: id }) };
        (d.stops, d.path) = (stops, path);
        if !settle_stops(net, id, &mut d, None) {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run_line_turnbacks(id, d, None)
    }

    /// The edges (path order) `stand_in_tap` would leave the line's strokes drawing, for the hover (`click_path`'s own
    /// twin): Some(empty) where a run's pick changes and the stops stay.
    pub(super) fn stand_in_path(&self, line: u32, station: u32) -> Option<Vec<f64>> {
        let net = &self.w.net;
        Some(match net.stand_in(line, station)? {
            StandIn::Out(s) => self.take_path(line, s),
            StandIn::Pick { .. } => vec![],
            StandIn::Swap(s) => {
                let mut d = net.line_data(line)?;
                swap_in(&mut d, s, station);
                let mut memo = HopMemo::new();
                let (stops, path) = edited_stops_memo(net, &d.stops, d.hand, d.rules(line), &mut memo)?;
                drawn_edges_memo(net, line, &stops, &path, d.rules(line), &mut memo)
            }
        })
    }

    /// `stop_tiers`' tier for station node `n` that stands in for a stop of line `line` (0 in use, 1 a run's pick would
    /// change, 2 the path would, 3 it has no route), or None where it stands in for none.
    #[cfg(test)]
    pub(super) fn stand_in_tier(&self, line: u32, n: u32) -> Option<f64> {
        self.stand_in_tier_with(line, n, &mut HopMemo::new())
    }

    pub(super) fn stand_in_tier_with(&self, line: u32, n: u32, memo: &mut HopMemo) -> Option<f64> {
        let net = &self.w.net;
        Some(match net.stand_in(line, n)? {
            StandIn::Out(_) => 0.0,
            StandIn::Pick { .. } => 1.0,
            StandIn::Swap(s) => {
                let mut d = net.line_data(line)?;
                swap_in(&mut d, s, n);
                memo.try_station(n);
                if edited_stops_memo(net, &d.stops, d.hand, d.rules(line), memo).is_some() { 2.0 } else { 3.0 }
            }
        })
    }
}

/// `d` with node `m` for stop `s`: its stops, and what the line keeps per stop (picks, platform picks, boarding-only,
/// one-way stops) following the stop where its meaning is the stop's alone. A one-way stop's side and a platform pick's
/// place belong to the node, so they go.
fn swap_in(d: &mut LineData, s: u32, m: u32) {
    let sub = |x: u32| if x == s { m } else { x };
    d.stops = d.stops.iter().map(|&x| sub(x)).collect();
    d.picks = d.picks.iter().filter(|x| x.1 != m).map(|&(a, b)| (sub(a), b)).collect();
    d.only = d.only.iter().map(|&(a, k)| (sub(a), k)).collect();
    d.plats.retain(|x| x.0 != s);
    d.ones.retain(|x| x.0 != s);
}
