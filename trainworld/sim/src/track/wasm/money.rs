//! Cash, the fleet, running costs, upkeep and the quotes for what an edit costs.

use super::*;

/// Pieces shorter than this (m) set no stretch's limit when longer ones are on it (`line_stretch_speeds`).
const SHORT_PIECE_M: f64 = 10.0;

#[wasm_bindgen]
impl TrackApi {
    // ---- money
    pub fn cash(&self) -> f64 {
        self.cash
    }
    pub fn set_cash(&mut self, v: f64) {
        self.cash = v;
    }
    pub fn set_unlimited(&mut self, on: bool) {
        self.unlimited = on;
    }
    /// What an edit may spend: the cash, or anything in a sandbox.
    pub(super) fn spendable(&self) -> f64 {
        if self.unlimited { f64::INFINITY } else { self.cash }
    }
    /// Cars owned (T-028).
    pub fn fleet(&self) -> u32 {
        self.fleet[0]
    }
    pub fn set_fleet(&mut self, cars: u32) {
        self.fleet[0] = cars;
    }
    /// High-speed cars owned (T-817).
    pub fn fleet_fast(&self) -> u32 {
        self.fleet[1]
    }
    pub fn set_fleet_fast(&mut self, cars: u32) {
        self.fleet[1] = cars;
    }
    /// Buses owned (T-1464).
    pub fn fleet_bus(&self) -> u32 {
        self.fleet[2]
    }
    pub fn set_fleet_bus(&mut self, buses: u32) {
        self.fleet[2] = buses;
    }
    /// Buses the running bus lines need now (T-1464).
    pub fn buses_needed(&self) -> u32 {
        cars_needed(&self.w)[2]
    }
    /// Articulated buses owned (T-5565; `fleet_bus` is Standard's).
    pub fn fleet_bus_art(&self) -> u32 {
        self.fleet[7]
    }
    pub fn set_fleet_bus_art(&mut self, buses: u32) {
        self.fleet[7] = buses;
    }
    /// Articulated buses the running bus lines need now (T-5565).
    pub fn buses_needed_art(&self) -> u32 {
        cars_needed(&self.w)[7]
    }
    /// Boats owned (T-2193).
    pub fn fleet_ferry(&self) -> u32 {
        self.fleet[3]
    }
    pub fn set_fleet_ferry(&mut self, boats: u32) {
        self.fleet[3] = boats;
    }
    /// Medium boats the running ferry lines need now (T-2193).
    pub fn boats_needed(&self) -> u32 {
        cars_needed(&self.w)[3]
    }
    /// Small boats owned (T-3892).
    pub fn fleet_ferry_small(&self) -> u32 {
        self.fleet[5]
    }
    pub fn set_fleet_ferry_small(&mut self, boats: u32) {
        self.fleet[5] = boats;
    }
    /// Large boats owned (T-3892).
    pub fn fleet_ferry_large(&self) -> u32 {
        self.fleet[6]
    }
    pub fn set_fleet_ferry_large(&mut self, boats: u32) {
        self.fleet[6] = boats;
    }
    /// Small and Large boats the running ferry lines need now (T-3892).
    pub fn boats_needed_small(&self) -> u32 {
        cars_needed(&self.w)[5]
    }
    pub fn boats_needed_large(&self) -> u32 {
        cars_needed(&self.w)[6]
    }
    /// The `TrackKind` number of an edge (0 rail, 1 high speed, 2 street tram, 3 tram); 0 for none.
    pub fn edge_kind(&self, e: u32) -> u8 {
        if self.w.net.edge_ok(e) { self.w.net.edge_kind[e as usize] as u8 } else { 0 }
    }
    /// The `TrackKind` number of the track at a node (its first edge's).
    pub fn node_kind(&self, n: u32) -> u8 {
        if self.w.net.node_ok(n) { self.w.net.node_kind(n) as u8 } else { 0 }
    }
    /// Whether a line runs on tram track (fleet, defaults and platform sizes differ).
    pub fn line_tram(&self, line: u32) -> bool {
        self.w.net.line_ok(line) && self.w.net.line_tram(line)
    }
    /// What a new line of a kind starts with: [dwell s, turnaround s, platform min m, platform max m,
    /// car price US$M, whether stations on it are a flat price (1) or the rail formula (0)].
    pub fn kind_defaults(kind: u8) -> Vec<f64> {
        let k = TrackKind::from_u8(kind).unwrap_or_default();
        let s = k.spec();
        vec![s.dwell_s as f64, s.turnaround_s as f64, s.platform.0 as f64, s.platform.1 as f64, s.car.price, s.station_flat.is_some() as u8 as f64]
    }
    /// Tram sections owned (T-2926).
    pub fn fleet_tram(&self) -> u32 {
        self.fleet[4]
    }
    pub fn set_fleet_tram(&mut self, sections: u32) {
        self.fleet[4] = sections;
    }
    /// Tram sections the running tram lines need now.
    pub fn trams_needed(&self) -> u32 {
        cars_needed(&self.w)[4]
    }
    /// Ordinary cars the running lines need now.
    pub fn cars_needed(&self) -> u32 {
        cars_needed(&self.w)[0]
    }
    /// T-4291: what the running lines need now of every fleet at once (`cars_needed`, `cars_needed_fast`, `buses_needed`,
    /// `boats_needed`, `trams_needed`, `boats_needed_small`, `boats_needed_large`, `buses_needed_art`, in that order): one working out of
    /// every line's weekends (a pass over the whole network's track limits) where each of those makes its own.
    pub fn fleet_needed(&mut self) -> Vec<u32> {
        self.kept_now();
        self.kept.fleet().to_vec()
    }
    /// High-speed cars the running lines need now (T-817).
    pub fn cars_needed_fast(&self) -> u32 {
        cars_needed(&self.w)[1]
    }
    /// [price of a car US$M, running cost per car-km US$, economy scale, running cost per train-km
    /// US$, then a high-speed car's price, its car-km and train-km costs, upkeep a day per km of
    /// double track and per station at grade or above US$, and single and high-speed track's upkeep over double
    /// track's (T-867)] (params.rs). The real running costs; the game counts them, and fares,
    /// `ECONOMY` times (T-081).
    pub fn money_params(&self) -> Vec<f64> {
        vec![
            CAR_PRICE, RUN_COST_CAR_KM, ECONOMY, RUN_COST_TRAIN_KM, HS_CAR_PRICE, HS_RUN_COST_CAR_KM, HS_RUN_COST_TRAIN_KM,
            UPKEEP_GROUND_KM, UPKEEP_STATION, crate::track::cost::track_factor(1, TrackKind::Regular), crate::track::cost::track_factor(2, TrackKind::HighSpeed),
            // T-1464: a bus's price US$M, running cost per bus-km and a route's upkeep a day per
            // road-km US$, a route's price per road-km US$M
            BUS_PRICE, RUN_COST_BUS_KM, UPKEEP_BUS_KM, BUS_ROUTE_COST_PER_KM,
            // T-1931: upkeep a day per km of double track on a viaduct, in cut and cover and in a
            // bored tunnel, US$ (index 7 is the ground rate)
            UPKEEP_VIADUCT_KM, UPKEEP_CUT_KM, UPKEEP_BORED_KM,
            // T-2193: a boat's price US$M, running cost per boat-km US$, a port's upkeep a day US$
            // and its price US$M
            BOAT_PRICE, RUN_COST_BOAT_KM, UPKEEP_PORT, PORT_COST,
            // T-2619: an underground station's upkeep a day US$ (index 8 is any other station's)
            UPKEEP_STATION_UNDER,
            // a one-platform station's share of either station figure
            UPKEEP_ONE_PLATFORM_SHARE,
            // T-3892: a Small boat's price US$M and running cost per boat-km US$, then a Large one's
            // (indices 18 and 19 are Medium's)
            SMALL_BOAT_PRICE, SMALL_RUN_COST_BOAT_KM, LARGE_BOAT_PRICE, LARGE_RUN_COST_BOAT_KM,
            // T-3907: BRT's price per road-km US$M, its upkeep a day per road-km in place of a bus route's US$, and
            // its buses' least moving speed km/h
            BRT_COST_PER_KM, UPKEEP_BRT_KM, crate::track::streets::lane_kmh(true),
            // T-3922: the upkeep a game day of what is bought on a station over its price
            crate::track::upgrades::UPKEEP_SHARE,
            // T-5565: an Articulated bus's price US$M and running cost per bus-km US$ (indices 11 and 12 are a
            // Standard one's)
            ART_BUS_PRICE, ART_RUN_COST_BUS_KM,
        ]
    }
    /// Running cost of the running lines per hour at a demand level, US$M: trains an hour in each
    /// direction times the line's length and cars, at the game's economy scale (T-081). T-3521: `level` 3
    /// to 5 is a weekend's (3 + level), each line at its own trains then (`Network::line_tph_on`).
    pub fn running_cost(&self, level: usize) -> f64 {
        self.running_cost_in(level, f64::NAN)
    }
    /// T-2669: each line's running cost over the world price list, as `[line id, factor]` pairs (its
    /// countries' prices, worked out by the app); a line not listed pays the world price. Replaces
    /// the last list. T-4299: the lines whose factor moved are named to the kept money, which the clock drains the cash by.
    pub fn set_line_run_factors(&mut self, pairs: &[f64]) {
        let mut now: Vec<f64> = vec![];
        for p in pairs.chunks_exact(2) {
            let (id, f) = (p[0] as usize, p[1]);
            if !f.is_finite() || f <= 0.0 { continue }
            if now.len() <= id { now.resize(id + 1, 1.0) }
            now[id] = f;
        }
        let at = |v: &[f64], l: usize| v.get(l).copied().unwrap_or(1.0).to_bits();
        let moved: Vec<u32> = (0..now.len().max(self.run_factor.len())).filter(|&l| at(&now, l) != at(&self.run_factor, l)).map(|l| l as u32).collect();
        self.kept.note_lines(&moved);
        self.run_factor = now;
    }
    /// T-2669: a line's running cost over the world price list (1 unless the app set one).
    pub fn line_run_factor(&self, line: u32) -> f64 {
        self.run_factor.get(line as usize).copied().unwrap_or(1.0)
    }
    /// `running_cost` of the lines on one local time (`running_shifts`, T-309); NaN: every line.
    pub fn running_cost_in(&self, level: usize, shift: f64) -> f64 {
        // `level`: a row (high, medium, low), plus 3 for weekends
        let (row, slot) = ((level / ROWS).min(DAY_ROWS - 1), ROW_SLOT[level % ROWS]);
        self.running_cost_at(row, slot, shift)
    }
    /// T-3542: `running_cost` in demand period `k % 5` (`PERIOD_HOURS`) on kind of day `k / 5`
    /// (weekdays, weekends): at the slot serving the period.
    pub fn running_cost_period(&mut self, k: usize) -> f64 {
        self.kept_now();
        self.kept.running((k / 5).min(DAY_ROWS - 1) * 5 + k % 5)
    }
    /// T-3542: `running_cost_period` of the lines on one local time, as `running_cost_in`.
    pub fn running_cost_period_in(&self, k: usize, shift: f64) -> f64 {
        let row = (k / 5).min(DAY_ROWS - 1);
        self.running_cost_at(row, self.w.net.period_slot()[k % 5], shift)
    }
    /// Upkeep a game day (T-867): [total US$M, track US$M, stations US$M, route-km of constructed
    /// track, constructed stations, bus routes US$M, road-km of constructed bus route (T-1464), ports
    /// US$M, constructed ports (T-2193), upgrades US$M (T-3922)]. Ports are not among the stations. The
    /// upgrades are in the stations' and ports' figures too: a port's own in the ports', the rest (passages and
    /// buildings too) in the stations'.
    pub fn upkeep(&mut self) -> Vec<f64> {
        self.kept_now();
        self.kept.upkeep(&self.w)
    }
    /// T-4299: what the model's kept money (`wasm/kept.rs`) gives against the same worked out from nothing, and against
    /// the whole sums it stands for (to a part in 1e9: those add in another order): "" when both agree, else what
    /// differs. For `?patch=check` and the tests. The kept money is read as any read between states reads it (not the
    /// state's full read, which would mend a change nothing named); a change that full read found is reported too.
    pub fn kept_check(&mut self, hours: &[f64]) -> String {
        self.kept_now();
        let mut whole = kept::Kept::from_whole(&self.w, &self.run_factor, hours.to_vec());
        let mut out = vec![];
        let same = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let near = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1e-6));
        let (cross, meta, guards, plats) = (self.crossings_whole(), self.profile_meta_whole(), self.guard_conflicts_whole(), self.guard_platforms_whole());
        let (k, h) = (&mut self.kept, &self.w);
        let pairs: [(&str, Vec<f64>, Vec<f64>, Vec<f64>); 10] = [
            ("upkeep", k.upkeep(h), whole.upkeep(h), self_whole_upkeep(h)),
            ("costs", k.costs(h).to_vec(), whole.costs(h).to_vec(), { let (t, b) = h.net.total_and_built_cost(); vec![t, b] }),
            ("fleet", k.fleet().iter().map(|&x| x as f64).collect(), whole.fleet().iter().map(|&x| x as f64).collect(), cars_needed(h).iter().map(|&x| x as f64).collect()),
            ("running", (0..10).map(|i| k.running(i)).collect(), (0..10).map(|i| whole.running(i)).collect(), (0..10).map(|i| running_cost_with(h, &self.run_factor, (i / 5).min(DAY_ROWS - 1), h.net.period_slot()[i % 5], f64::NAN)).collect::<Vec<f64>>()),
            ("shares", k.shares_for(h, hours), whole.shares_for(h, hours), shares_whole(h, hours)),
            ("station upgrade upkeep", k.upgrade_upkeep(), whole.upgrade_upkeep(), upgrade_upkeep_whole(h)),
            ("crossings", k.crossings(h), whole.crossings(h), cross),
            ("guard conflicts", k.conflicts(h), whole.conflicts(h), guards),
            ("guard platforms", k.platforms(), whole.platforms(), plats),
            ("profile meta", k.meta().iter().map(|&x| x as f64).collect(), whole.meta().iter().map(|&x| x as f64).collect(), meta.iter().map(|&x| x as f64).collect()),
        ];
        let flags = self.kept.flags_differ(&whole);
        if !flags.is_empty() {
            out.push(flags);
        }
        for (what, kept, fresh, sums) in pairs {
            if !same(&kept, &fresh) {
                out.push(format!("{what} kept {kept:?} against {fresh:?} from nothing"));
            } else if !near(&kept, &sums) {
                out.push(format!("{what} kept {kept:?} against the whole sums' {sums:?}"));
            }
        }
        // (what the state's full read found since the last check, and what it would find now)
        let found = self.kept.take_unnamed();
        self.kept_with(true);
        for why in [found, self.kept.take_unnamed()].into_iter().flatten() {
            out.push(format!("{why} moved with nothing naming it to the kept money"));
        }
        out.join("; ")
    }
}

/// `TrackApi::upkeep` worked out whole.
fn self_whole_upkeep(w: &TrackWorld) -> Vec<f64> {
    {
        let n = &w.net;
        let (mut km, mut track) = (0.0, 0.0);
        for e in 0..n.edge_alive.len() {
            if let Some(u) = edge_upkeep(n, e) {
                km += n.edge_len[e] / 1000.0;
                track += u;
            }
        }
        let upkept: Vec<usize> = (0..n.node_alive.len()).filter(|&i| upkept_station(n, i)).collect();
        let count = upkept.len() as f64;
        // T-3922: everything bought on the stations
        let [own, at_ports, passages, buildings] = n.upkept_upgrades_value().map(crate::track::upgrades::upkeep);
        let ups = own + at_ports + passages + buildings;
        let stations: f64 = upkept.iter().map(|&i| station_upkeep(n, i)).sum::<f64>() + own + passages + buildings;
        let lanes = n.brt_upkeep_m();
        let bus_km: f64 = n.bus_lines().into_iter().filter_map(|l| bus_upkeep(n, l, &lanes).map(|_| n.bus_road_m(l) / 1000.0)).sum();
        // T-3907: a BRT route at its own rate
        let buses: f64 = n.bus_lines().into_iter().filter_map(|l| bus_upkeep(n, l, &lanes)).sum();
        let port_count = (0..n.node_alive.len()).filter(|&i| upkept_port(n, i)).count() as f64;
        let ports = port_count * port_upkeep() + at_ports;
        vec![track + stations + buses + ports, track, stations, km, count, buses, bus_km, ports, port_count, ups]
    }
}

/// `TrackApi::line_upkeep_periods` worked out whole (before T-4299).
fn shares_whole(w: &TrackWorld, hours: &[f64]) -> Vec<f64> {
    let n = &w.net;
    let mut slot_hours = [0.0; SLOTS];
    for (p, &s) in n.period_slot().iter().enumerate() { slot_hours[s] += hours.get(p).copied().unwrap_or(0.0); }
    let weights: Vec<f64> = w.svc.lines.iter().enumerate().map(|(l, s)| {
        if !s.running { return 0.0 }
        n.slots().map(|k| n.line_tph[l][k] as f64 * slot_hours[k]).sum()
    }).collect();
    upkeep_shares_of(w, weights)
}

/// `TrackApi::station_upgrade_upkeep` worked out whole (before T-4299).
fn upgrade_upkeep_whole(w: &TrackWorld) -> Vec<f64> {
    let (v, _) = w.net.upgrade_upkeep_by_node();
    v.iter().enumerate().filter(|(_, &u)| u > 0.0).flat_map(|(n, &u)| [n as f64, u]).collect()
}

#[wasm_bindgen]
impl TrackApi {
    /// Each running line's share of the upkeep a game day, US$M, as `[line, share]` pairs, then
    /// `[-1, rest]` for the track and stations no running line uses (T-867). Each edge's upkeep is
    /// split between the lines on it by their trains a day, each station's between the lines
    /// stopping there. `hours`: hours a day at each demand level.
    pub fn line_upkeep(&self, hours: &[f64]) -> Vec<f64> {
        let n = &self.w.net;
        let w: Vec<f64> = self.w.svc.lines.iter().enumerate().map(|(l, s)| {
            if !s.running { return 0.0 }
            (0..ROWS).map(|k| n.line_tph[l][n.row_slot(l, k)] as f64 * hours.get(k).copied().unwrap_or(0.0)).sum()
        }).collect();
        self.upkeep_shares(w)
    }
    /// T-3542: `line_upkeep` with `hours` a day in each demand period (`PERIOD_HOURS`), each period
    /// at the slot serving it; periods sharing a slot weigh as one stretch, so with every line on
    /// three rows it gives `line_upkeep`'s shares.
    ///
    pub fn line_upkeep_periods(&mut self, hours: &[f64]) -> Vec<f64> {
        self.kept_now();
        self.kept.shares_for(&self.w, hours)
    }
}

impl TrackApi {
    /// The running lines' running cost per hour on kind of day `row` with each line at its rate in
    /// slot `lev`, US$M (`running_cost`).
    fn running_cost_at(&self, row: usize, lev: usize, shift: f64) -> f64 {
        running_cost_with(&self.w, &self.run_factor, row, lev, shift)
    }
    /// The upkeep shares from each line's weight (its trains a day), as `line_upkeep` gives them.
    fn upkeep_shares(&self, w: Vec<f64>) -> Vec<f64> {
        upkeep_shares_of(&self.w, w)
    }
}

/// `TrackApi::running_cost_at` with each line's price factor in `run_factor` (T-2669; 1 for a line not in it).
pub(super) fn running_cost_with(world: &TrackWorld, run_factor: &[f64], row: usize, lev: usize, shift: f64) -> f64 {
    {
        let n = &world.net;
        let (mut train_km, mut car_km) = ([0.0; FLEETS], [0.0; FLEETS]);
        for (l, s) in world.svc.lines.iter().enumerate() {
            if s.running && (shift.is_nan() || s.shift == shift) {
                // T-2669: priced in its countries' money, so a km costs the factor's share
                let tk = n.line_tph_on(l, row, lev) as f64 * s.live_runs() as f64 * s.runs[0].len / 1000.0 * run_factor.get(l).copied().unwrap_or(1.0);
                let k = fleet_kind(n, l);
                train_km[k] += tk;
                car_km[k] += tk * s.cars as f64;
            }
        }
        let ordinary = train_km[0] * RUN_COST_TRAIN_KM + car_km[0] * RUN_COST_CAR_KM;
        let fast = train_km[1] * HS_RUN_COST_TRAIN_KM + car_km[1] * HS_RUN_COST_CAR_KM;
        let bus = train_km[2] * RUN_COST_BUS_KM + train_km[7] * ART_RUN_COST_BUS_KM;
        let boats = train_km[3] * RUN_COST_BOAT_KM + train_km[5] * SMALL_RUN_COST_BOAT_KM + train_km[6] * LARGE_RUN_COST_BOAT_KM;
        let tram = &TrackKind::Tram.spec().car;
        let trams = train_km[4] * tram.run_train_km + car_km[4] * tram.run_car_km;
        (ordinary + fast + bus + boats + trams) * ECONOMY / 1e6
    }
}

/// `TrackApi::upkeep_shares` of `world` (each line's weight in `w`).
fn upkeep_shares_of(world: &TrackWorld, w: Vec<f64>) -> Vec<f64> {
    {
        let n = &world.net;
        let svc = &world.svc.lines;
        let weight = |l: u32| w.get(l as usize).copied().unwrap_or(0.0);
        // T-3474: a line running part of its plan shares only the track its trains take
        let weight_on = |l: u32, e: u32| if svc.get(l as usize).map_or(true, |s| s.runs_on(n, e)) { weight(l) } else { 0.0 };
        let mut share = vec![0.0; w.len()];
        let mut rest = 0.0;
        for e in 0..n.edge_alive.len() {
            let Some(u) = edge_upkeep(n, e) else { continue };
            let on = n.lines_on_edge(e as u32);
            let total: f64 = on.iter().map(|&l| weight_on(l, e as u32)).sum();
            if total > 0.0 {
                for &l in on { share[l as usize] += u * weight_on(l, e as u32) / total; }
            } else {
                rest += u;
            }
        }
        let mut stopping: std::collections::HashMap<u32, (f64, Vec<u32>)> = Default::default();
        for l in 0..w.len() as u32 {
            if weight(l) <= 0.0 || !n.line_ok(l) { continue }
            let mut stops = if svc[l as usize].part.is_some() { svc[l as usize].stops.clone() } else { n.line_stops(l).to_vec() };
            // T-3348: and the platforms each run stops at
            if let Some(ls) = world.svc.lines.get(l as usize).filter(|s| !s.is_bus()) {
                for r in 0..2 {
                    stops.extend((0..ls.runs[r].stop_idx.len()).filter_map(|k| ls.stop_node(r, k)));
                }
            }
            stops.sort_unstable();
            stops.dedup();
            for s in stops {
                let e = stopping.entry(s).or_default();
                e.0 += weight(l);
                e.1.push(l);
            }
        }
        // T-3922: each station's upgrades go with it
        let (ups, empty) = n.upgrade_upkeep_by_node();
        rest += empty;
        for i in 0..n.node_alive.len() {
            let u = ups[i] + if upkept_station(n, i) { station_upkeep(n, i) } else if upkept_port(n, i) { port_upkeep() } else { continue };
            match stopping.get(&(i as u32)) {
                Some((total, lines)) => for &l in lines { share[l as usize] += u * weight(l) / total },
                None => rest += u,
            }
        }
        // a bus route's upkeep is its own line's (T-1464)
        let lanes = n.brt_upkeep_m();
        for l in n.bus_lines() {
            let Some(u) = bus_upkeep(n, l, &lanes) else { continue };
            if weight(l) > 0.0 { share[l as usize] += u } else { rest += u }
        }
        let mut out: Vec<f64> = share.iter().enumerate().filter(|(_, &s)| s > 0.0).flat_map(|(l, &s)| [l as f64, s]).collect();
        out.extend([-1.0, rest]);
        out
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// What the trains a planned line needs would cost once it runs, US$M, after the spare cars of
    /// its kind.
    pub fn line_train_cost(&self, line: u32) -> f64 {
        let Some(s) = self.svc_line(line).filter(|s| !s.running) else { return 0.0 };
        let want = s.trains.iter().copied().max().unwrap_or(0) * s.cars;
        let k = fleet_kind(&self.w.net, line as usize);
        let spare = self.fleet[k].saturating_sub(cars_needed(&self.w)[k]);
        want.saturating_sub(spare) as f64 * CAR_PRICES[k]
    }
    /// Whether a line runs high-speed trains (T-817).
    pub fn line_fast(&self, line: u32) -> bool {
        self.w.net.line_fast.get(line as usize).copied().unwrap_or(false)
    }
    /// A line's trains: high-speed (true) or ordinary (T-817). Choosing high-speed buys the cars
    /// the line needs beyond the spare high-speed ones; its ordinary cars stay as spares, and the
    /// other way round.
    pub fn set_line_fast(&mut self, id: u32, fast: bool) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        d.fast = fast;
        self.run(Op::Line { id, data: Some(d) })
    }
    /// Per stretch between stops of run 0 (T-817): the highest speed the trains reach there, the
    /// highest the limits allow, km/h, and what sets that limit: 0 the trains' top speed, 1 the
    /// track (ordinary track's 160), 2 curves, 3 a crossover, 4 a piece's own speed limit (T-3405), 5 a ramp
    /// (T-3027).
    pub fn line_stretch_speeds(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(s) = self.svc_line(line) else { return vec![] };
        let run = &s.runs[0];
        let top = net.line_run_top(line);
        let mut out = vec![];
        for i in 0..run.stop_idx.len().saturating_sub(1) {
            let (n0, n1) = (run.stop_idx[i] as usize, run.stop_idx[i + 1] as usize);
            let (mut best, mut why) = (0.0f64, 0.0);
            // T-2927: a few metres of straight (the ends of a street route's off-street corner, at
            // 80 km/h amid street track's 60) are no limit a train could reach
            // T-5466: a stale run's dead entries name no piece
            let segs = || (n0..n1).filter(|&i| net.d_live(run.segs[i].edge()));
            let long = segs().any(|i| net.edge_pieces(net.d_piece(run.segs[i].edge())).iter().any(|pc| pc.len >= SHORT_PIECE_M));
            for i in segs() {
                let e = net.d_piece(run.segs[i].edge());
                let cap = net.v_cap(e);
                let pcs = net.edge_pieces(e);
                let (w0, w1, whole) = run.window(net, i);
                for l in net.edge_limits(e, f64::INFINITY) {
                    if (long && pcs[l.piece].len < SHORT_PIECE_M) || !(whole || (l.s1 > w0 && l.s0 < w1)) {
                        continue;
                    }
                    // the curve's or (T-3027) the ramp's own limit
                    let own = l.v;
                    let v = own.min(cap).min(top);
                    if v > best + 1e-9 {
                        best = v;
                        why = if top <= cap && top <= own { 0.0 } else if cap <= own { if cap < net.v_kind_cap(e) { 4.0 } else { 1.0 } } else if l.ramp { 5.0 } else { 2.0 };
                    }
                }
            }
            let reached = profile::v_max(&run.free.phases, run.stop_s[i], run.stop_s[i + 1]);
            out.extend([reached * 3.6, best * 3.6, why]);
        }
        out
    }
    /// Longest unbroken stretch of water along a rail line's path at any level (bridge or tunnel,
    /// bored tunnels included), m (T-2150). Returns 0 for buses, ferries, or lines without a service.
    pub fn line_water_m(&self, line: u32) -> f64 {
        let Some(s) = self.svc_line(line) else { return 0.0 };
        if s.is_bus() {
            return 0.0;
        }
        s.runs[..s.live_runs()].iter().map(|r| self.w.net.run_water_m(&r.segs)).fold(0.0, f64::max)
    }
    /// What the last edit paid for trains, US$M (also in `last_charge`).
    pub fn last_train_charge(&self) -> f64 {
        self.last_trains
    }
    /// T-5816: what the last removal call (`delete_parts`, `delete_station_track` and their wrappers) took: flat
    /// `(piece, from, to, tracks left)` per stretch losing track, in metres along each piece as it was before the edit;
    /// empty when that call was refused. Read right after the removal (other edits leave it as it is).
    pub fn removal_done(&self) -> Vec<f64> {
        self.removal_done.clone()
    }
    /// Cost of everything drawn, blueprint included, US$M.
    pub fn total_cost(&self) -> f64 {
        self.w.net.total_cost()
    }
    /// Cost of what is constructed.
    pub fn built_cost(&self) -> f64 {
        self.w.net.built_cost()
    }
    /// Whether the water under a node is kept between pricings (on by default); the rows check
    /// turns it off in one of two models to compare the costs of the two (T-1540).
    pub fn set_wet_cache(&mut self, on: bool) {
        self.w.net.wet_cache = on;
    }
    /// `[total_cost, built_cost]` in one pass (T-1540).
    pub fn costs(&mut self) -> Vec<f64> {
        self.kept_now();
        self.kept.costs(&self.w).to_vec()
    }
    /// What constructing the whole blueprint would cost now.
    pub fn blueprint_cost(&self) -> f64 {
        let (t, b) = self.w.net.total_and_built_cost();
        (t - b).max(0.0)
    }

    /// T-2269: the blueprint priced piece by piece (`Network::blueprint_piece_costs`).
    pub fn blueprint_piece_costs(&self) -> Vec<f64> {
        self.w.net.blueprint_piece_costs()
    }

    /// Cost rows for Construct all, including new cars after using the spare fleet.
    /// Infrastructure rows come from the same pricing intervals as track_cost.
    pub fn blueprint_cost_items(&mut self) -> Vec<f64> {
        // (T-4272: the trains owed services need are bought first, as on the whole path, so the quote prices only its own)
        self.pay_owed();
        let mut rows = self.w.net.blueprint_cost_items();
        let net = &self.w.net;
        let moves = if net.move_plan.is_empty() { 0 } else { net.move_plan.groups(net).iter().filter(|g| !g.off).count() };
        if rows.is_empty() && moves == 0 {
            return rows;
        }
        // T-5441: the very edit Construct all makes (`construct_batch`: the lines a held track's way moves, the passing
        // tracks' outer platforms, the move groups), tried with its services, so the quote is its charge and the cars it
        // buys, running lines' included; starting several lines together can change junction delays and their fleet needs
        let ops = self.construct_all_ops();
        let fleet = self.fleet;
        let tried = if ops.is_empty() { None } else { self.construct_batch(ops).ok().and_then(|op| self.w.trial_with(op, cars_needed).ok()) };
        let Some((r, need)) = tried else {
            // (Construct all is refused then, charging nothing: the blueprint's own prices and the moves' own are all there is
            // to show, and a row keeps Construct pressable so the refusal reaches the player)
            if moves > 0 {
                let cost = self.move_plan_cost().max(0.0);
                rows.extend([18.0, 0.0, 0.0, 0.0, 0.0, moves as f64, cost]);
            }
            return rows;
        };
        let infra: f64 = rows.chunks_exact(7).map(|r| r[6]).sum();
        if moves > 0 {
            // signed, as the busway credit is: a move can shorten an attached blueprint edge below its own price, so the rows
            // sum to the charge
            rows.extend([18.0, 0.0, 0.0, 0.0, 0.0, moves as f64, r.charge - infra]);
        }
        let buy: [u32; FLEETS] = std::array::from_fn(|k| need[k].saturating_sub(fleet[k]));
        let cost = buy[0] as f64 * CAR_PRICES[0] + buy[1] as f64 * CAR_PRICES[1];
        if cost > 0.0 {
            rows.extend([5.0, 0.0, 0.0, 0.0, 0.0, (buy[0] + buy[1]) as f64, cost]);
        }
        // T-1464: buses, kind 11, of every size (T-5565)
        let buses: u32 = BUS_FLEETS.iter().map(|&k| buy[k]).sum();
        if buses > 0 {
            rows.extend([11.0, 0.0, 0.0, 0.0, 0.0, buses as f64, BUS_FLEETS.iter().map(|&k| buy[k] as f64 * CAR_PRICES[k]).sum()]);
        }
        // T-2926: tram sections, kind 15 (14 is the ferry routes' metres, net.rs)
        if buy[4] > 0 {
            rows.extend([15.0, 0.0, 0.0, 0.0, 0.0, buy[4] as f64, buy[4] as f64 * CAR_PRICES[4]]);
        }
        // T-2193: boats, kind 13 (ports are kind 12), of every size (T-3892)
        let boats: u32 = BOAT_FLEETS.iter().map(|&k| buy[k]).sum();
        if boats > 0 {
            rows.extend([13.0, 0.0, 0.0, 0.0, 0.0, boats as f64, BOAT_FLEETS.iter().map(|&k| buy[k] as f64 * CAR_PRICES[k]).sum()]);
        }
        rows
    }
}

/// Cars the running lines need: each line's busiest schedule's trains times its cars (T-028).
/// Ordinary cars, then high-speed ones (T-817), then buses (T-1464), then boats (T-2193), then trams (T-2926).
pub(super) fn cars_needed(w: &TrackWorld) -> [u32; FLEETS] {
    cars_needed_with(w, &mut None)
}

/// `cars_needed` with the track limits the weekend counts read shared through `most` (T-4299).
pub(super) fn cars_needed_with(w: &TrackWorld, most: &mut lines::Limits) -> [u32; FLEETS] {
    let mut out = [0; FLEETS];
    // T-3521: a train runs on whichever kind of day needs the most at any level
    let mut weekend = vec![0u32; w.svc.lines.len()];
    for (l, c) in w.weekend_own_in(most) {
        // (T-3542: at the places its rows use)
        let used = ROW_PLACES[w.net.rows(l) - ROWS_MIN];
        if let Some(x) = weekend.get_mut(l) { *x = used.iter().map(|&k| c[k]).max().unwrap_or(0); }
    }
    for (i, l) in w.svc.lines.iter().enumerate() {
        if l.running {
            let need_trains = if let Some(daily) = w.net.daily_of(i) {
                let trip_len = [l.trip_len(&w.net, i as u32, 0, MEDIUM), l.trip_len(&w.net, i as u32, 1, MEDIUM)];
                let wk = daily.fleet_needed(WEEKDAYS, trip_len, l.one_way, l.is_loop());
                let we = if daily.has_weekend() { daily.fleet_needed(WEEKEND, trip_len, l.one_way, l.is_loop()) } else { wk };
                wk.max(we)
            } else {
                let rest = weekend[i];
                l.trains.iter().copied().max().unwrap_or(0).max(rest)
            };
            out[fleet_kind(&w.net, i)] += need_trains * l.cars;
        }
    }
    out
}

/// The fleets: ordinary cars, high-speed cars, Standard buses, Medium boats, trams, Small boats, Large boats
/// (T-3892, `ferry::Boat::fleet`), Articulated buses (T-5565, `bus::BusSize::fleet`).
pub(super) const FLEETS: usize = 8;
/// The boat fleets, Small, Medium and Large.
pub(super) const BOAT_FLEETS: [usize; 3] = [5, 3, 6];
/// The bus fleets, Standard and Articulated.
pub(super) const BUS_FLEETS: [usize; 2] = [2, 7];

/// Which fleet a line's trains come from: 0 ordinary cars, 1 high-speed cars, 2 Standard buses, 3 Medium boats,
/// 4 trams, 5 Small boats, 6 Large boats, 7 Articulated buses.
pub(super) fn fleet_kind(n: &Network, l: usize) -> usize {
    if let Some(r) = n.line_bus[l].as_ref() { r.size.fleet() } else if let Some(r) = n.line_ferry[l].as_ref() { r.boat.fleet() } else if n.line_tram(l as u32) { 4 } else { n.line_fast[l] as usize }
}

/// Price of a car of each kind (a bus or a boat counting as one), US$M.
pub(super) const CAR_PRICES: [f64; FLEETS] = [CAR_PRICE, HS_CAR_PRICE, BUS_PRICE, BOAT_PRICE, TRAM_CAR_PRICE, SMALL_BOAT_PRICE, LARGE_BOAT_PRICE, ART_BUS_PRICE];

/// What buying the cars the running lines need beyond `fleet` costs, US$M.
pub(super) fn trains_to_buy(w: &TrackWorld, fleet: [u32; FLEETS]) -> f64 {
    let need = cars_needed(w);
    (0..FLEETS).map(|k| need[k].saturating_sub(fleet[k]) as f64 * CAR_PRICES[k]).sum()
}

/// A constructed edge's upkeep a game day, US$M; None for blueprint.
pub(super) fn edge_upkeep(n: &Network, e: usize) -> Option<f64> {
    (n.edge_alive[e] && n.edge_built[e])
        .then(|| n.edge_len[e] / 1000.0 * edge_upkeep_km(n, e) * crate::track::cost::share_factor(n.built_share(e as u32), n.edge_kind[e]) * ECONOMY / 1e6)
}
/// An edge's upkeep rate a route-km, real US$ (T-1931): the dearest structure between its lowest and
/// highest level. The app reads the same two levels from `edges_info`, so its figures match
/// (`edgeUpkeep`, game/regionMoney.ts).
pub(super) fn edge_upkeep_km(n: &Network, e: usize) -> f64 {
    crate::track::cost::upkeep_km_along(n.edge_vert(e as u32))
}
pub(super) fn upkept_station(n: &Network, i: usize) -> bool {
    n.node_alive[i] && n.platform_len(i as u32) > 0 && n.station_built(i as u32) && n.station_berth(i as u32).is_none()
}
/// A constructed port (T-2193), upkept at `UPKEEP_PORT`.
pub(super) fn upkept_port(n: &Network, i: usize) -> bool {
    n.node_alive[i] && n.platform_len(i as u32) > 0 && n.station_built(i as u32) && n.station_berth(i as u32).is_some()
}
pub(super) fn port_upkeep() -> f64 {
    UPKEEP_PORT * ECONOMY / 1e6
}
/// A constructed bus route's upkeep a game day, US$M, a BRT one's lanes included (T-3907); None for a
/// planned one (T-1464). `lanes`: each line's part of the lanes' upkeep, road metres (`Network::brt_upkeep_m`).
pub(super) fn bus_upkeep(n: &Network, l: u32, lanes: &[f64]) -> Option<f64> {
    bus_upkeep_with(n, l, n.bus_road_m(l), lanes)
}
/// `bus_upkeep` with the route's road metres `road` (`Network::bus_road_m`) known (T-4299).
pub(super) fn bus_upkeep_with(n: &Network, l: u32, road: f64, lanes: &[f64]) -> Option<f64> {
    n.line_bus.get(l as usize)?.as_ref().filter(|r| r.built && n.line_ok(l)).map(|_| {
        // T-3907: a BRT route's road in town at street tram track's rate; T-3378: a lane two lines share, half each
        let town = lanes.get(l as usize).copied().unwrap_or(0.0);
        ((road - town) * UPKEEP_BUS_KM + town * UPKEEP_BRT_KM) / 1000.0 * ECONOMY / 1e6
    })
}
pub(super) fn station_upkeep(n: &Network, i: usize) -> f64 {
    if n.station_road(i as u32).is_some() {
        return UPKEEP_BRT_STATION * ECONOMY / 1e6;
    }
    let share = if n.one_platform(i as u32) { UPKEEP_ONE_PLATFORM_SHARE } else { 1.0 };
    n.node_kind(i as u32).spec().station_upkeep.unwrap_or_else(|| crate::track::cost::station_upkeep(n.node_level[i]) * share) * ECONOMY / 1e6
}
