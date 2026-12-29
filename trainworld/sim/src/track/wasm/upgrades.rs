//! Station upgrades (T-1281): bought like a flyover, into the blueprint with a blueprint station or
//! paid at once on a constructed one.

use super::*;
use crate::track::upgrades;

/// T-3740: a new station within this many ground metres of a station with a fare zone takes the nearest one's
/// (DECISIONS 2026-11-19): about half the widest stop spacing inside a fare area, so infill joins and a line
/// drawn far out of the area does not.
pub(super) const NEIGHBOUR_FARE_M: f64 = 2000.0;

#[wasm_bindgen]
impl TrackApi {
    /// [line, outward reason, return reason] for each running line after building the Terminals together.
    pub fn terminal_whys(&mut self, nodes: &[u32], lines: &[u32]) -> Vec<f64> {
        use crate::track::net::EndWhy;
        self.dry(true, |a| {
            let mut rows = vec![];
            if a.set_station_upgrade(nodes, upgrades::TERMINAL, true) != 0 {
                return rows;
            }
            for &line in lines {
                let ls = crate::track::service::build_line(&a.w.net, line);
                // Match line_run_rows: a missing line must not count as a turn using both platforms.
                if ls.ok && !ls.runs[0].segs.is_empty() {
                    let back = ls.live_runs() > 1 && !ls.runs[1].segs.is_empty();
                    rows.extend([line as f64, EndWhy::code(ls.ends[0].why), EndWhy::code(if back { ls.ends[1].why } else { None })]);
                }
            }
            rows
        }).value
    }

    /// Add or remove one station upgrade (`upgrades::TERMINAL` and the like) at each of `nodes`, in
    /// one edit. On a constructed station it is paid at once and final, and removing one refunds
    /// nothing; at blueprint stations only it is an undoable blueprint edit. 1 when nothing changed.
    pub fn set_station_upgrade(&mut self, nodes: &[u32], bit: u8, on: bool) -> u32 {
        if bit.count_ones() != 1 || bit & upgrades::ALL == 0 {
            return self.refuse(Issue::NoSuchNode { node: nodes.first().copied().unwrap_or(u32::MAX) });
        }
        // T-3972: passing tracks are track, laid by `add_passing_tracks`; taken away as track is
        if bit == upgrades::PASSING {
            return if on { self.add_passing_tracks(nodes) } else { self.refuse(Issue::PassingHere { node: nodes.first().copied().unwrap_or(u32::MAX) }) };
        }
        let (mut ops, mut built, mut quoted) = (vec![], false, 0.0);
        for node in self.stop_nodes(nodes) {
            let Some(mut d) = self.w.net.station_data(node) else { return self.refuse(Issue::NoSuchNode { node }) };
            // T-3332: a one-track station has no terminal, nor a cable's, whose cabins need no other platform to turn
            if on && bit == upgrades::TERMINAL && (d.one != 0 || self.w.net.node_kind(node).spec().ring) {
                return self.refuse(Issue::OneTrackHere { node });
            }
            // T-3419: a port takes the waiting room and nothing else
            if on && d.berth.is_some() && bit != upgrades::WAITING_ROOM {
                return self.refuse(Issue::NotAtPort { node });
            }
            // T-3378, T-4012: a BRT station has its waiting room built in and sells no upgrade (the passage is another
            // edit); a park and ride from an older save can still be removed
            if d.road.is_some() && (on || bit == upgrades::WAITING_ROOM) {
                return self.refuse(Issue::NotAtBrtStation { node });
            }
            let ups = if on { d.upgrades | bit } else { d.upgrades & !bit };
            if ups != d.upgrades {
                if d.built {
                    built = true;
                    if on {
                        quoted += self.node_upgrade_price(node, bit);
                    }
                }
                d.upgrades = ups;
                ops.push(Op::Station { node, data: Some(d) });
            }
        }
        if ops.is_empty() {
            self.money_short = None;
            self.issues.clear();
            return 1;
        }
        // (trains turn back on several platforms only at a Terminal, E30)
        if bit == upgrades::TERMINAL && !on {
            let gone: Vec<u32> = ops.iter().filter_map(|op| if let Op::Station { node, .. } = op { Some(*node) } else { None }).collect();
            for l in self.rail_lines() {
                let listed = |s: &crate::track::runs::RunStop| s.lit != 0 && gone.contains(&s.node);
                if self.w.net.line_runs(l).iter().flatten().any(listed) {
                    let mut d = self.w.net.line_data(l).unwrap();
                    d.circuit.each_stop(|s| if listed(s) { s.lit = 0 });
                    ops.push(Op::Line { id: l, data: Some(d) });
                }
            }
        }
        if bit == upgrades::TERMINAL && on {
            if let Ok(inv) = self.w.sketch(Op::Batch(ops.clone()), false) {
                ops.extend(self.second_platforms(&self.stop_nodes(nodes)));
                self.w.unsketch(inv);
            }
        }
        // T-5049, T-5350: turning Terminal on lays the opposing crossover of the two-way (scissors) crossover
        // for any line already terminating here (built on built station+track at the quoted upgrade price,
        // blueprint on blueprint, degrading cleanly if room only allows one leg); turning it off cleans up
        // unused blueprint facing crossovers.
        if bit == upgrades::TERMINAL && self.turnbacks_enabled() {
            let stops = self.stop_nodes(nodes);
            let (extra_ops, alloc_nodes, alloc_edges, placed) = self.plan_terminal_scissors_ops(&ops, &stops, on);
            if !extra_ops.is_empty() {
                let mut all = ops.clone();
                all.extend(extra_ops);
                let r = if built {
                    self.commit(Op::Batch(all), EditMode::priced(quoted, true))
                } else {
                    self.commit(Op::Batch(all), EditMode::free(false))
                };
                if r == 0 {
                    self.placed_turnbacks.extend(placed);
                    return 0;
                }
                self.release(&alloc_nodes, &alloc_edges);
                if self.money_short.is_some() {
                    return r;
                }
            }
        }
        let op = if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) };
        if built { self.commit(op, EditMode::charged()) } else { self.run(op) }
    }

    #[cfg(test)]
    pub(crate) fn apply_terminal_with_scissors(w: &mut crate::track::world::TrackWorld, n: u32, on: bool) {
        let mut d = w.net.station_data(n).unwrap();
        d.upgrades = if on { d.upgrades | upgrades::TERMINAL } else { d.upgrades & !upgrades::TERMINAL };
        let base = Op::Station { node: n, data: Some(d) };
        let mut a = TrackApi::of_world(std::mem::replace(w, crate::track::world::TrackWorld::new(crate::track::net::Network::new(0.0, 0.0, true))));
        let (extra, _, _, _) = a.plan_terminal_scissors_ops(std::slice::from_ref(&base), &[n], on);
        *w = a.into_world();
        let mut all = vec![base];
        all.extend(extra);
        w.apply(if all.len() == 1 { all.pop().unwrap() } else { Op::Batch(all) }).unwrap();
    }

    fn node_upgrade_price(&self, node: u32, bit: u8) -> f64 {
        let net = &self.w.net;
        let i = node as usize;
        upgrades::price(bit, net.node_level[i], net.water_mask.is_water(net.node_x[i], net.node_y[i]), net.node_price_kind(node))
    }

    /// One upgrade's price at a station, US$M (0 for no station): at each of its stop nodes, as `set_station_upgrade`
    /// through `node` charges it. T-3972: for passing tracks what laying them adds to the blueprint (`add_passing_tracks`),
    /// where refused what `passing_cost` says.
    pub fn station_upgrade_cost(&mut self, node: u32, bit: u8) -> f64 {
        if bit == upgrades::PASSING {
            return self.passing_cost(&[node]);
        }
        if !self.w.net.is_station(node) {
            return 0.0;
        }
        self.stop_nodes(&[node])
            .into_iter()
            .map(|n| self.node_upgrade_price(n, bit))
            .sum()
    }

    /// T-3972 (notes/T-4758.md "Passing tracks as real track"; `track::passing`): passing tracks at each station of
    /// `nodes` as real track, one more track each way outside its tracks with a platform, in one undoable edit; on
    /// constructed track the new tracks wait in the blueprint for Construct. A station they can't go at is skipped, and
    /// with none left the edit is refused with the first one's reason.
    pub fn add_passing_tracks(&mut self, nodes: &[u32]) -> u32 {
        match self.passing_plan(nodes) {
            Ok((ops, fresh)) => {
                let r = self.run(Op::Batch(ops));
                if r != 0 {
                    self.release(&fresh.0, &fresh.1);
                }
                r
            }
            Err(i) => self.refuse(i),
        }
    }

    /// T-3972: read-only quote of what `add_passing_tracks` at `nodes` adds to the blueprint, US$M. Where refused,
    /// infinity if a station lacks only the room to join the line (`Network::passing_no_room`), else NaN.
    pub fn passing_cost(&mut self, nodes: &[u32]) -> f64 {
        let (mut sum, mut any, mut no_room) = (0.0, false, false);
        for node in self.stop_nodes(nodes) {
            let c = if self.w.net.node_tracks(node) == 1 {
                // Single-track stations can change base station price (loop vs 2-track), so price via the edit's own dry run.
                match self.w.passing_ops(node, false) {
                    Ok((ops, fresh)) => {
                        let c = self.w.trial(Op::Batch(ops)).map_or(f64::NAN, |r| (r.cost_after - r.built_after) - (r.cost_before - r.built_before));
                        self.release(&fresh.0, &fresh.1);
                        c
                    }
                    Err(_) => f64::NAN,
                }
            } else {
                self.w.net.passing_quote(node)
            };
            if c.is_finite() {
                sum += c;
                any = true;
            } else {
                no_room |= self.w.net.passing_no_room(node);
            }
        }
        if any { sum } else if no_room { f64::INFINITY } else { f64::NAN }
    }

    /// T-3972: whether station `node` already has passing tracks: 0 = none, 1 = planned in the blueprint, 2 = built.
    pub fn station_passing_state(&self, node: u32) -> u8 {
        self.w.net.station_passing_state(node)
    }

    /// T-2231: where `line` (all shares, T-3335) waits for faster trains at passing stations at a demand level
    /// (resource kind 13): per station, direction and faster line, `[station, faster line, wait per train s]`,
    /// flat, largest first.
    pub fn line_waits(&self, line: u32, level: usize) -> Vec<f64> {
        self.line_waits_at(line, self.w.net.row_slot(line as usize, level.min(crate::track::params::ROWS - 1)))
    }
    /// T-3542: `line_waits` in demand period `period` (0-4), at the slot serving it.
    pub fn line_waits_in(&self, line: u32, period: usize) -> Vec<f64> {
        self.line_waits_at(line, self.w.net.period_slot()[period.min(4)])
    }
    fn line_waits_at(&self, line: u32, lev: usize) -> Vec<f64> {
        let cap = &self.w.svc.cap;
        let mut v: Vec<[f64; 3]> = (0..cap.res.len())
            .filter_map(|r| {
                let f = cap.wait_for(r)?;
                let d = cap.delay[r][lev];
                if d <= 0.0 || !cap.users_of(r).iter().any(|u| u.owner && u.line == line) {
                    return None;
                }
                Some([cap.res[r].node as f64, f as f64, d])
            })
            .collect();
        v.sort_by(|a, b| b[2].total_cmp(&a[2]));
        v.into_iter().flatten().collect()
    }

    /// Stations with upgrades: node, upgrade bits, flat.
    pub fn station_upgrades(&self) -> Vec<u32> {
        let net = &self.w.net;
        (0..net.node_count() as u32)
            .filter(|&n| net.is_station(n) && net.station_upgrades(n) != 0)
            .flat_map(|n| [n, net.station_upgrades(n) as u32])
            .collect()
    }

    /// T-3922: stations whose upgrades pay upkeep (`Network::upgrade_upkeep_by_node`): node, upkeep a game day
    /// US$M, flat.
    pub fn station_upgrade_upkeep(&mut self) -> Vec<f64> {
        self.kept_now();
        self.kept.upgrade_upkeep()
    }

    /// T-3740: stations with a fare zone: node, code (`StationData::fare`), flat.
    pub fn station_fares(&self) -> Vec<u32> {
        let net = &self.w.net;
        (0..net.node_count() as u32)
            .filter(|&n| net.is_station(n) && net.station_fare(n) != 0)
            .flat_map(|n| [n, net.station_fare(n)])
            .collect()
    }

    /// T-3740: give stations `nodes` the fare zone codes `codes` (one each, or one for all; 0 none),
    /// as one edit, free at constructed stations too. Nodes that are no station, and stations already
    /// so, are left out; 1 when none is left (no edit).
    pub fn set_station_fares(&mut self, nodes: &[u32], codes: &[u32]) -> u32 {
        if codes.len() != nodes.len() && codes.len() != 1 {
            return self.refuse(Issue::NoSuchNode { node: nodes.first().copied().unwrap_or(u32::MAX) });
        }
        let mut ops = vec![];
        for (k, &node) in nodes.iter().enumerate() {
            let fare = codes[if codes.len() == 1 { 0 } else { k }];
            let Some(old) = self.w.net.station_data(node) else { continue };
            if old.fare != fare && !ops.iter().any(|o| matches!(o, Op::Station { node: n, .. } if *n == node)) {
                ops.push(Op::Station { node, data: Some(StationData { fare, ..old }) });
            }
        }
        if ops.is_empty() {
            self.money_short = None;
            self.issues.clear();
            return 1;
        }
        self.run(if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) })
    }

    /// T-3740: take every station whose code names an area not in `areas` (the fares' area ids) out of its
    /// fare zone, as one edit on neither undo nor redo: removing an area is a setting, not undone, and an
    /// undo or redo may bring back a code from before it went. How many stations changed (0: none).
    pub fn tidy_station_fares(&mut self, areas: &[u32]) -> u32 {
        let net = &self.w.net;
        let ops: Vec<Op> = (0..net.node_count() as u32)
            .filter(|&n| net.is_station(n) && net.station_fare(n) != 0 && !areas.contains(&(net.station_fare(n) >> 8)))
            .filter_map(|node| net.station_data(node).map(|d| Op::Station { node, data: Some(StationData { fare: 0, ..d }) }))
            .collect();
        let n = ops.len() as u32;
        if n == 0 {
            return 0;
        }
        // the edit before (an undo this follows) stays the last one, whose changes the caller still reads
        let last = self.last.take();
        let r = self.commit(Op::Batch(ops), EditMode::off_history(false));
        self.last = last;
        if r != 0 { 0 } else { n }
    }

    /// T-3740: the fare zone code a new station at plane (x, y) takes: the code of the nearest station with
    /// one within `NEIGHBOUR_FARE_M` on the ground, else 0. Codes of removed areas are never left on the
    /// model (`tidy_station_fares`), so any code found is live.
    pub(super) fn neighbour_fare(&self, x: f64, y: f64) -> u32 {
        let net = &self.w.net;
        let reach = NEIGHBOUR_FARE_M * net.k_at(y);
        let (mut best, mut code) = (reach * reach, 0);
        for n in 0..net.node_count() {
            if net.station_fare(n as u32) == 0 || !net.is_station(n as u32) {
                continue;
            }
            let d = crate::track::frame::wrap_dx(net.node_x[n] - x).powi(2) + (net.node_y[n] - y).powi(2);
            if d <= best {
                (best, code) = (d, net.station_fare(n as u32));
            }
        }
        code
    }

    /// Stations whose name the player typed (T-2683): their nodes.
    pub fn named_stations(&self) -> Vec<u32> {
        let net = &self.w.net;
        (0..net.node_count() as u32).filter(|&n| net.is_station(n) && net.station_named(n)).collect()
    }
}

impl TrackApi {
    /// T-3972: `add_passing_tracks`' ops and the node and edge ids they take: each station's laid on the network as the
    /// ones before it leave it (sketched, so stations on one piece each cut it as it then is), refused stations skipped.
    fn passing_plan(&mut self, nodes: &[u32]) -> Result<(Vec<Op>, (Vec<u32>, Vec<u32>)), Issue> {
        let (mut ops, mut fresh, mut invs, mut why) = (vec![], (vec![], vec![]), vec![], None);
        for node in self.stop_nodes(nodes) {
            let r = self.w.passing_ops(node, false).and_then(|(o, f)| match self.w.sketch(Op::Batch(o.clone()), false) {
                Ok(inv) => Ok((o, f, inv)),
                Err(v) => {
                    self.release(&f.0, &f.1);
                    Err(v.into_iter().next().unwrap_or(Issue::PassingHere { node }))
                }
            });
            match r {
                Ok((o, f, inv)) => {
                    ops.extend(o);
                    fresh.0.extend(f.0);
                    fresh.1.extend(f.1);
                    invs.push(inv);
                }
                Err(i) => {
                    why.get_or_insert(i);
                }
            }
        }
        for inv in invs.into_iter().rev() {
            self.w.unsketch(inv);
        }
        match (ops.is_empty(), why) {
            (true, Some(i)) => Err(i.placing(Placing::Station)),
            (true, None) => Err(Issue::NoSuchNode { node: nodes.first().copied().unwrap_or(u32::MAX) }),
            _ => Ok((ops, fresh)),
        }
    }
}
