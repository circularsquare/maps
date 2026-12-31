//! Cash, the fleet, running costs, upkeep and the quotes for what an edit costs.

use super::*;
use crate::track::inactive::{bus_paid, edge_inactive, inactive_at};
use crate::track::net::ConstructionBill;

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
    /// Vehicles owned, by fleet number (`FLEET_ROWS`).
    pub fn fleets(&self) -> Vec<u32> {
        self.fleet.to_vec()
    }
    pub fn set_fleets(&mut self, counts: &[u32]) {
        self.fleet = std::array::from_fn(|i| counts.get(i).copied().unwrap_or(0));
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
    /// Vehicles the running lines need now, by fleet number (`FLEET_ROWS`).
    pub fn fleet_needed(&mut self) -> Vec<u32> {
        self.kept_now();
        self.kept.fleet().to_vec()
    }
    /// [price of a car US$M, running cost per car-km US$, economy scale, running cost per train-km
    /// US$, then a high-speed car's price, its car-km and train-km costs, upkeep a day per km of
    /// double track and per station at grade or above US$, and single and high-speed track's upkeep over double
    /// track's (T-867)] (params.rs). The real running costs; the game counts them, and fares,
    /// `ECONOMY` times (T-081).
    pub fn money_params(&self) -> Vec<f64> {
        let (train, high_speed) = (TrainType::Train.spec(), TrainType::HighSpeed.spec());
        let (boat_km, rates) = (|t: TrainType| t.spec().run_train_km, upkeep_rates());
        vec![
            CAR_PRICE, train.run_car_km, ECONOMY, train.run_train_km, HS_CAR_PRICE, high_speed.run_car_km, high_speed.run_train_km,
            UPKEEP_GROUND_KM, rates.station, crate::track::cost::tracks_share(1), TrackKind::HighSpeed.spec().upkeep,
            // T-1464: a bus's price US$M, running cost per bus-km and a route's upkeep a day per
            // road-km US$, a route's price per road-km US$M
            BUS_PRICE, RUN_COST_BUS_KM, UPKEEP_BUS_KM, BUS_ROUTE_COST_PER_KM,
            // T-1931: upkeep a day per km of double track on a viaduct, in cut and cover and in a
            // bored tunnel, US$ (index 7 is the ground rate)
            UPKEEP_VIADUCT_KM, UPKEEP_CUT_KM, UPKEEP_BORED_KM,
            // T-2193: a boat's price US$M, running cost per boat-km US$, a port's upkeep a day US$
            // and its price US$M
            BOAT_PRICE, boat_km(TrainType::MediumBoat), rates.port, PORT_COST,
            // T-2619: an underground station's upkeep a day US$ (index 8 is any other station's)
            rates.station_under,
            // a one-platform station's share of either station figure
            UPKEEP_ONE_PLATFORM_SHARE,
            // T-3892: a Small boat's price US$M and running cost per boat-km US$, then a Large one's
            // (indices 18 and 19 are Medium's)
            SMALL_BOAT_PRICE, boat_km(TrainType::SmallBoat), LARGE_BOAT_PRICE, boat_km(TrainType::LargeBoat),
            // T-3907: BRT's price per road-km US$M, its upkeep a day per road-km in place of a bus route's US$, and
            // its buses' least moving speed km/h
            BRT_COST_PER_KM, UPKEEP_BRT_KM, crate::track::streets::lane_kmh(true),
            // T-3922: the upkeep a game day of what is bought on a station over its price
            crate::track::upgrades::UPKEEP_SHARE,
            // T-5565: an Articulated bus's price US$M and running cost per bus-km US$ (indices 11 and 12 are a
            // Standard one's)
            ART_BUS_PRICE, ART_RUN_COST_BUS_KM,
            // a tram stop's and a bus station's upkeep a day US$, then what each rider on or off costs at a station or
            // port, a tram stop and a bus station US$
            rates.stop, rates.bus_station, rates.rider, rates.rider_stop, rates.rider_bus,
        ]
    }
    /// Line `line`'s running cost, US$ a game hour at world prices, in each demand period (`PERIOD_HOURS`) on weekdays,
    /// then on weekends; zeros for a line not running. The clock charges these and every profit figure reads them, times
    /// the line's countries' prices (the app's `runFactorOf`). T-835: before a period with no service trains run to their
    /// period's own end, not half a run before it, so that half run is in the period's rate.
    pub fn line_run_rates(&self, line: u32) -> Vec<f64> {
        let (n, l) = (&self.w.net, line as usize);
        let Some(s) = self.w.svc_any(line).filter(|s| s.running) else { return vec![0.0; DAY_ROWS * PERIOD_HOURS.len()] };
        let (train_km, car_km) = run_costs(n, l);
        let trip = s.lap_m() / 1000.0 * (train_km + s.cars as f64 * car_km) * ECONOMY * (1.0 - s.saving());
        let (lead_h, slots) = (s.lead(n, l) / 3600.0, n.period_slot());
        (0..DAY_ROWS).flat_map(|row| {
            let tph = move |q: usize| n.line_tph_on(l, row, slots[q]) as f64;
            PERIOD_HOURS.iter().enumerate().map(move |(q, &(from, to))| {
                let next = PERIOD_HOURS.iter().position(|p| p.0 == to % 24.0).unwrap();
                let tail = if tph(next) > 0.0 { 0.0 } else { lead_h / (to - from) };
                tph(q) * trip * (1.0 + tail)
            })
        }).collect()
    }
    /// Upkeep a game day (T-867): [total US$M, track US$M, stations US$M, route-km of constructed
    /// track, constructed stations, bus routes US$M, road-km of constructed bus route (T-1464), ports
    /// US$M, constructed ports (T-2193), upgrades US$M (T-3922)]. Ports are not among the stations. The
    /// upgrades are in the stations' and ports' figures too: a port's (its part of passages and buildings too) in the
    /// ports', the rest in the stations'. What is in an inactive city is in none of them (T-7662).
    pub fn upkeep(&mut self) -> Vec<f64> {
        self.kept_now();
        self.kept.upkeep(&self.w)
    }
    /// T-4299: what the model's kept money (`wasm/kept.rs`) gives against the same worked out from nothing (and `costs`
    /// against `total_and_built_cost` to 1e-9; both edits and the HUD read the kept figures and the whole sum checks them): "" when
    /// they agree, else what differs. For `?patch=check` and the tests. The kept money is read as any read between states
    /// reads it (not the state's full read, which would mend a change nothing named); a change that full read found is
    /// reported too.
    pub fn kept_check(&mut self, hours: &[f64]) -> String {
        self.kept_now();
        let mut whole = kept::Kept::from_whole(&self.w, hours.to_vec());
        let mut out = vec![];
        let same = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let near = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1e-6));
        let (k, h) = (&mut self.kept, &self.w);
        if k.groups != whole.groups { out.push("station groups".into()); }
        let costs = k.costs(h).to_vec();
        let (t, b) = h.net.total_and_built_cost();
        let pairs: [(&str, Vec<f64>, Vec<f64>); 9] = [
            ("upkeep", k.upkeep(h), whole.upkeep(h)),
            ("costs", costs.clone(), whole.costs(h).to_vec()),
            ("fleet", k.fleet().iter().map(|&x| x as f64).collect(), whole.fleet().iter().map(|&x| x as f64).collect()),
            ("shares", k.shares_for(h, hours), whole.shares_for(h, hours)),
            ("station upgrade upkeep", k.upgrade_upkeep(), whole.upgrade_upkeep()),
            ("crossings", k.crossings(h), whole.crossings(h)),
            ("guard conflicts", k.conflicts(h), whole.conflicts(h)),
            ("guard platforms", k.platforms(), whole.platforms()),
            ("profile meta", k.meta().iter().map(|&x| x as f64).collect(), whole.meta().iter().map(|&x| x as f64).collect()),
        ];
        if self.kept.bus_at != whole.bus_at {
            out.push("busway lines differ".into());
        }
        let flags = self.kept.flags_differ(&whole);
        if !flags.is_empty() {
            out.push(flags);
        }
        let list_pairs: [(&str, Vec<u32>, Vec<u32>); 14] = [
            ("off_edges", self.kept.edge_flag_list(0, false), self.off_edges()),
            ("hsr_edges", self.kept.edge_flag_list(1, false), self.hsr_edges()),
            ("oneway_edges", self.kept.edge_flag_list(2, true), self.oneway_edges()),
            ("join_edges", self.kept.edge_flag_list(3, true), self.join_edges()),
            ("edge_limits", self.kept.edge_flag_list(4, true), self.edge_limits()),
            ("edge_ramps", self.kept.edge_flag_list(5, true), self.edge_ramps()),
            ("ordinary_tracks", self.kept.edge_flag_list(6, true), self.ordinary_tracks()),
            ("off_stations", self.kept.node_flag_list(0, false), self.off_stations()),
            ("named_stations", self.kept.node_flag_list(1, false), self.named_stations()),
            ("unbound_stations", self.kept.node_flag_list(2, false), self.unbound_stations()),
            ("one_track_stations", self.kept.node_flag_list(3, true), self.one_track_stations().into_iter().map(|x| x as u32).collect()),
            ("one_platform_stations", self.kept.node_flag_list(4, false), self.one_platform_stations()),
            ("station_fares", self.kept.node_flag_list(5, true), self.station_fares()),
            ("station_upgrades", self.kept.node_flag_list(6, true), self.station_upgrades()),
        ];
        for (what, kept, live) in list_pairs {
            if kept != live {
                out.push(format!("{what} kept {kept:?} against getter {live:?}"));
            }
        }
        for (what, kept, fresh) in pairs {
            if !same(&kept, &fresh) {
                out.push(format!("{what} kept {kept:?} against {fresh:?} from nothing"));
            }
        }
        if !near(&costs, &[t, b]) {
            out.push(format!("costs kept {costs:?} against total_and_built_cost [{t:?}, {b:?}]"));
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

#[wasm_bindgen]
impl TrackApi {
    /// Each running line's share of the upkeep a game day, US$M, as `[line, share]` pairs, then
    /// `[-1, rest]` for the track and stations no running line uses (T-867). Each edge's upkeep is
    /// split between the lines on it by their vehicles a day, each station's between the lines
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
    /// The upkeep shares from each line's weight (its trains a day), as `line_upkeep` gives them.
    fn upkeep_shares(&self, w: Vec<f64>) -> Vec<f64> {
        upkeep_shares_of(&self.w, w)
    }
}

/// The rail index excludes buses because they never occupy rail capacity.
pub(super) fn edge_shares(n: &Network, e: usize, bus_at: &std::collections::HashMap<u32, Vec<u32>>, weight: impl Fn(u32) -> f64, mut put: impl FnMut(u32, f64)) {
    let Some(u) = edge_upkeep(n, e) else { return };
    let e = e as u32;
    let on = n.lines_on_edge(e).iter().chain(bus_at.get(&e).into_iter().flatten()).copied();
    let total: f64 = on.clone().map(&weight).sum();
    if total > 0.0 {
        for l in on {
            put(l, u * weight(l) / total);
        }
    } else {
        put(super::kept::REST, u);
    }
}

/// `TrackApi::upkeep_shares` of `world` (each line's weight in `w`).
fn upkeep_shares_of(world: &TrackWorld, w: Vec<f64>) -> Vec<f64> {
    {
        let n = &world.net;
        let weight = |l: u32| w.get(l as usize).copied().unwrap_or(0.0);
        let mut share = vec![0.0; w.len()];
        let mut rest = 0.0;
        let lanes = n.brt_upkeep_m();
        let mut bus_at = std::collections::HashMap::<u32, Vec<u32>>::new();
        let grid = std::cell::OnceCell::new();
        for l in n.bus_lines() {
            let usage = n.bus_busways(l, || grid.get_or_init(|| n.busways()).clone());
            if let Some(u) = bus_upkeep_with(n, l, n.bus_road_m(l), usage.built_m, bus_paid(n, l), &lanes) {
                if weight(l) > 0.0 { share[l as usize] += u } else { rest += u }
            }
            for e in usage.edges {
                bus_at.entry(e).or_default().push(l);
            }
        }
        for e in 0..n.edge_alive.len() {
            edge_shares(n, e, &bus_at, weight, |l, part| {
                if l == super::kept::REST { rest += part } else { share[l as usize] += part }
            });
        }
        let mut stopping: std::collections::HashMap<u32, (f64, Vec<u32>)> = Default::default();
        for l in 0..w.len() as u32 {
            if weight(l) <= 0.0 || !n.line_ok(l) { continue }
            let mut stops = n.line_stops(l).to_vec();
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
        let mut out: Vec<f64> = share.iter().enumerate().filter(|(_, &s)| s > 0.0).flat_map(|(l, &s)| [l as f64, s]).collect();
        out.extend([-1.0, rest]);
        out
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// Even one piece or station can put a line into service. A refused edit has no price.
    pub fn construct_cost(&mut self, edges: &[u32], stations: &[u32]) -> Option<f64> {
        if !self.begin_quote() { return None; }
        let ops = self.construct_ops(edges, stations, &[]);
        self.construct_quote(ops, None).map(|(r, buy)| r.charge + fleet_price(buy))
    }
    /// Fleet cost of constructing the line, including changes on shared track, US$M.
    pub fn line_train_cost(&mut self, line: u32) -> f64 {
        self.line_costs(line)[1]
    }
    /// Infrastructure and fleet, US$M. Even a running line can have construction pending.
    pub fn line_costs(&mut self, line: u32) -> Vec<f64> {
        if !self.begin_quote() { return vec![0.0; 2]; }
        let Some((edges, stops, buses)) = self.line_parts(line) else { return vec![0.0; 2] };
        let ops = self.construct_ops(&edges, &stops, &buses);
        self.construct_quote(ops, None).map_or_else(|| vec![0.0; 2], |(r, buy)| vec![r.charge, fleet_price(buy)])
    }
    /// The type of train a line runs, its place in `TRAIN_TYPES`; 255 for a bus or ferry line, or no line.
    pub fn line_type(&self, line: u32) -> u8 {
        let net = &self.w.net;
        if net.line_ok(line) && !net.is_bus(line) && !net.is_ferry(line) { net.line_type(line) as u8 } else { u8::MAX }
    }
    /// Pick the type of train a line runs (`TrainType::PICKS`), by its place in `TRAIN_TYPES`: any but Train needs stops that
    /// are all train stations. It buys the cars the line needs beyond the spare ones of that type's fleet; the ones it ran
    /// stay as spares.
    pub fn set_line_type(&mut self, id: u32, code: u8) -> u32 {
        self.set_line_types(&[id], code)
    }
    /// Pick the type of train for several lines in one undo step (`Op::Batch`).
    pub fn set_line_types(&mut self, ids: &[u32], code: u8) -> u32 {
        if ids.is_empty() { return 0; }
        match self.line_types_batch(ids, code) {
            Ok(op) => self.run(op),
            Err(issue) => self.refuse(issue),
        }
    }
    /// Cars `set_line_types(ids, code)` would buy beyond what the game owns, by fleet (`FLEET_ROWS`).
    pub fn line_types_cars(&mut self, ids: &[u32], code: u8) -> Vec<u32> {
        self.pay_owed();
        if ids.is_empty() { return vec![]; }
        let Ok(op) = self.line_types_batch(ids, code) else { return vec![] };
        self.batch_quote(op, &super::crossovers::MovedCrossovers::default(), None)
            .map_or_else(Vec::new, |(_, buy)| buy.to_vec())
    }
    /// Ids of built lines running `from` that `to` would cover from first stop to last sooner on straight level track
    /// and whose trains fit `to`'s car limit.
    pub fn faster_lines(&self, from: u8, to: u8) -> Vec<u32> {
        let Some(from) = TrainType::ALL.into_iter().find(|&t| t as u8 == from) else { return vec![] };
        let Some(to) = TrainType::ALL.into_iter().find(|&t| t as u8 == to) else { return vec![] };
        let max_cars = u32::from(to.spec().max_cars);
        let net = &self.w.net;
        let mut out = vec![];
        for (i, s) in self.w.svc.lines.iter().enumerate() {
            let id = i as u32;
            if !s.built || !net.line_ok(id) || net.is_bus(id) || net.is_ferry(id) || net.line_type(id) != from || s.cars > max_cars {
                continue;
            }
            let stops = &s.runs[0].stop_s;
            if stops.len() < 2 {
                continue;
            }
            let (mut t_from, mut t_to) = (0.0, 0.0);
            for w in stops.windows(2) {
                let d = (w[1] - w[0]).max(0.0);
                t_from += profile::stop_to_stop_s(from, d);
                t_to += profile::stop_to_stop_s(to, d);
            }
            if t_to < t_from {
                out.push(id);
            }
        }
        out
    }
    /// Per stretch between stops of run 0 (T-817): the highest speed the trains reach there, the
    /// highest the limits allow, km/h, and what sets that limit: 0 the trains' top speed, 1 the
    /// track (ordinary track's 160), 2 curves, 3 a crossover, 4 a piece's own speed limit (T-3405), 5 a ramp
    /// (T-3027), 6 street-running tram track, 7 dedicated tram track.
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
                let track = net.track(net.d_track(run.segs[i].edge()));
                let e = track.piece;
                let (cap, kind) = (net.track_cap(e, track.key), net.track_kind(e, track.key));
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
                        why = if top <= cap && top <= own {
                            0.0
                        } else if cap <= own {
                            if cap < net.v_kind_cap(e, kind) {
                                4.0
                            } else {
                                match kind {
                                    TrackKind::StreetTram => 6.0,
                                    TrackKind::Tram => 7.0,
                                    _ => 1.0,
                                }
                            }
                        } else if l.ramp { 5.0 } else { 2.0 };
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

    /// T-2269: the blueprint priced piece by piece (`Network::blueprint_piece_costs`), adding each switched-on
    /// station's crossover replacement price from `construct_batch`'s single sketch so per-part rows match the total.
    pub fn blueprint_piece_costs(&mut self) -> Vec<f64> {
        let mut out = self.w.net.blueprint_piece_costs();
        let needs_clear = out.chunks_exact(5).any(|r| {
            r[0] == 1.0 && r[4] > 0.5 && !self.w.net.crossovers_in_way(r[1] as u32).is_empty()
        });
        if needs_clear {
            let ops = self.construct_all_ops();
            if let Ok((_, laid, moved)) = self.construct_batch(ops) {
                self.release(&laid.nodes, &laid.edges);
                for (n, rep) in moved.by_station {
                    if let Some(row) = out.chunks_exact_mut(5).find(|r| r[0] == 1.0 && r[1] as u32 == n) {
                        row[3] += rep;
                    }
                }
            }
        }
        out
    }

    /// US$M left unbuilt, then Construct all's seven-number rows including new cars.
    pub fn blueprint_quote(&mut self) -> Vec<f64> {
        // (T-4272: the trains owed services need are bought first, as on the whole path, so the quote prices only its own)
        if !self.begin_quote() { return vec![]; }
        let ops = self.construct_all_ops();
        if ops.is_empty() { return vec![self.kept_unbuilt()]; }
        let net = &self.w.net;
        let moves = if net.move_plan.is_empty() { 0 } else { net.move_plan.groups(net).iter().filter(|g| !g.off).count() };
        let ferries = ops.iter().filter_map(|op| match op {
            Op::Line { id, data: Some(d) } if d.ferry.is_some() => Some(*id),
            _ => None,
        }).collect();
        let mut bill = ConstructionBill::new(moves, ferries);
        let Some((r, buy)) = self.construct_quote(ops, Some(&mut bill)) else {
            if self.w.net.hover.called_off() { return vec![]; }
            // (Construct all is refused then, charging nothing: the blueprint's own prices and the moves' own are all there is
            // to show, and a row keeps Construct pressable so the refusal reaches the player)
            let mut rows = self.w.net.blueprint_cost_items();
            // Move charges aren't part of the standing network's value.
            let off = self.kept_unbuilt() - rows.chunks_exact(7).map(|r| r[6]).sum::<f64>();
            rows.insert(0, off);
            if moves > 0 {
                let cost = self.move_plan_cost().max(0.0);
                rows.extend([18.0, 0.0, 0.0, 0.0, 0.0, moves as f64, cost]);
            }
            return rows;
        };
        let mut rows = bill.finish(&self.w.net, &r);
        // A crossover laid again costs money without reducing the unbuilt value.
        rows.insert(0, (r.cost_after - r.built_after).max(0.0));
        for (row_kind, vehicle) in [(5.0, 1), (11.0, 3), (15.0, 2), (13.0, 4), (19.0, 5)] {
            let mut qty = 0u32;
            let mut cost = 0.0;
            for (k, r) in FLEET_ROWS.iter().enumerate() {
                if r.vehicle == vehicle && buy[k] > 0 {
                    qty += buy[k];
                    cost += buy[k] as f64 * r.price;
                }
            }
            if qty > 0 {
                rows.extend([row_kind, 0.0, 0.0, 0.0, 0.0, qty as f64, cost]);
            }
        }
        rows
    }
}

impl TrackApi {
    pub(super) fn begin_quote(&mut self) -> bool {
        crate::track::hover::without_sign(self, |a| &a.w.net.hover, Self::pay_owed);
        !self.w.net.hover.called_off()
    }

    fn line_type_op(&self, id: u32, code: u8) -> Result<Op, Issue> {
        let Some(mut d) = self.w.net.line_data(id) else { return Err(Issue::NoSuchLine { line: id }) };
        let pick = TrainType::PICKS.into_iter().find(|&t| t as u8 == code);
        let Some(pick) = pick.filter(|&t| d.bus.is_none() && d.ferry.is_none() && (t == TrainType::Train || self.w.net.stops_family(&d.stops) == 0)) else {
            return Err(Issue::LineSchedule { line: id });
        };
        d.pick = pick;
        Ok(Op::Line { id, data: Some(d) })
    }

    fn line_types_batch(&self, ids: &[u32], code: u8) -> Result<Op, Issue> {
        let ops: Result<Vec<Op>, Issue> = ids.iter().map(|&id| self.line_type_op(id, code)).collect();
        let ops = ops?;
        Ok(if ops.len() == 1 { ops.into_iter().next().unwrap() } else { Op::Batch(ops) })
    }

    fn kept_unbuilt(&mut self) -> f64 {
        self.kept_now();
        let [total, built] = self.kept.costs(&self.w);
        (total - built).max(0.0)
    }

    /// Unbuilt value including switched-off pieces, summed whole and apart from the kept money.
    #[cfg(test)]
    pub(crate) fn blueprint_cost(&self) -> f64 {
        let (t, b) = self.w.net.total_and_built_cost();
        (t - b).max(0.0)
    }

    /// Ordinary cars owned.
    #[cfg(test)]
    pub(super) fn fleet(&self) -> u32 {
        self.fleet[0]
    }

    #[cfg(test)]
    pub(super) fn blueprint_cost_items(&mut self) -> Vec<f64> {
        self.blueprint_quote()[1..].to_vec()
    }

    // Construction can change both the train caps and the fleet needed on lines already running.
    fn construct_quote(&mut self, ops: Vec<Op>, bill: Option<&mut ConstructionBill>) -> Option<(EditResult, [u32; FLEETS])> {
        self.construct_with(ops, |a, op, laid, moved| {
            let out = a.batch_quote(op, &moved, bill);
            a.release(&laid.nodes, &laid.edges);
            out
        }).ok()?
    }

    pub(super) fn batch_cost(&mut self, op: Op) -> f64 {
        self.batch_quote(op, &super::crossovers::MovedCrossovers::default(), None).map_or(0.0, |(r, buy)| r.charge + fleet_price(buy))
    }

    fn batch_quote(&mut self, op: Op, moved: &super::crossovers::MovedCrossovers, mut bill: Option<&mut ConstructionBill>) -> Option<(EditResult, [u32; FLEETS])> {
        if let Some(b) = bill.as_deref_mut() {
            b.set_moved(&moved.edges, &moved.junctions);
        }
        let (mut r, need) = self.with_trial_reader(|w, reader| w.service_trial(op, cars_needed, Some((bill, reader)))).ok()?;
        if moved.value > 0.0 {
            r.charge = r.replacement_charge(moved.value);
            r.rise += moved.value;
        }
        Some((r, fleet_shortfall(need, self.fleet)))
    }
}

/// Trains line `l` needs: its busiest schedule's (T-028), on whichever kind of day needs the most at any level (T-3521).
/// `weekend`: its trains per place on weekends where it runs others then (`TrackWorld::weekend_own`).
pub(super) fn trains_needed(w: &TrackWorld, l: usize, weekend: Option<[u32; 5]>) -> u32 {
    if w.net.daily_of(l).is_some() {
        return w.svc.daily_fleet_most(&w.net, l);
    }
    // (T-3542: at the places its rows use)
    let rest = weekend.and_then(|c| ROW_PLACES[w.net.rows(l) - ROWS_MIN].iter().map(|&k| c[k]).max());
    w.svc.lines[l].trains.iter().copied().max().max(rest).unwrap_or(0)
}

/// Cars the built lines need, an inactive city's too, by fleet number (`FLEET_ROWS`): each line's trains (`trains_needed`) times its cars.
pub(super) fn cars_needed(w: &TrackWorld) -> [u32; FLEETS] {
    let mut out = [0; FLEETS];
    let mut weekend = vec![None; w.svc.lines.len()];
    for (l, c) in w.weekend_own() {
        if let Some(x) = weekend.get_mut(l) { *x = Some(c); }
    }
    for (i, l) in w.svc.lines.iter().enumerate() {
        if l.built {
            out[fleet_kind(&w.net, i)] += trains_needed(w, i, weekend[i]) * l.cars;
        }
    }
    out
}

/// One fleet: price per car/vehicle (US$M), a bus's running cost per km (real US$; None for cars and boats, whose
/// type's row has it), and vehicle noun (1 trains, 2 trams, 3 buses, 4 boats, 5 cabins).
pub(crate) struct FleetRow {
    pub price: f64,
    pub run_km: Option<f64>,
    pub vehicle: u32,
}

/// Every fleet, by fleet number: 0 ordinary cars, 1 high-speed cars, 2 Standard buses, 3 Medium boats,
/// 4 trams, 5 Small boats, 6 Large boats, 7 Articulated buses, 8 monorail cars, 9 rubber-tyred metro cars,
/// 10 cable cars, 11 maglev cars.
pub(crate) const FLEET_ROWS: [FleetRow; 12] = [
    FleetRow { price: CAR_PRICE, run_km: None, vehicle: 1 },
    FleetRow { price: HS_CAR_PRICE, run_km: None, vehicle: 1 },
    FleetRow { price: BUS_PRICE, run_km: Some(RUN_COST_BUS_KM), vehicle: 3 },
    FleetRow { price: BOAT_PRICE, run_km: None, vehicle: 4 },
    FleetRow { price: TRAM_CAR_PRICE, run_km: None, vehicle: 2 },
    FleetRow { price: SMALL_BOAT_PRICE, run_km: None, vehicle: 4 },
    FleetRow { price: LARGE_BOAT_PRICE, run_km: None, vehicle: 4 },
    FleetRow { price: ART_BUS_PRICE, run_km: Some(ART_RUN_COST_BUS_KM), vehicle: 3 },
    FleetRow { price: MONORAIL_CAR_PRICE, run_km: None, vehicle: 1 },
    FleetRow { price: RUBBER_CAR_PRICE, run_km: None, vehicle: 1 },
    FleetRow { price: CABIN_PRICE, run_km: None, vehicle: 5 },
    FleetRow { price: MAGLEV_CAR_PRICE, run_km: None, vehicle: 1 },
];

pub(super) const FLEETS: usize = FLEET_ROWS.len();

/// Which fleet number (`FLEET_ROWS`) a line's vehicles come from.
pub(super) fn fleet_kind(n: &Network, l: usize) -> usize {
    match &n.line_bus[l] {
        Some(r) => r.size.fleet(),
        None => n.line_type(l as u32).spec().fleet,
    }
}

/// What a line's vehicles cost to run, real US$: per train-km, and per car-km on top.
fn run_costs(n: &Network, l: usize) -> (f64, f64) {
    match FLEET_ROWS[fleet_kind(n, l)].run_km {
        Some(km) => (km, 0.0),
        None => {
            let t = n.line_type(l as u32).spec();
            (t.run_train_km, t.run_car_km)
        }
    }
}

/// What buying the cars the running lines need beyond `fleet` costs, US$M.
pub(super) fn trains_to_buy(w: &TrackWorld, fleet: [u32; FLEETS]) -> f64 {
    fleet_price(fleet_shortfall(cars_needed(w), fleet))
}

fn fleet_shortfall(need: [u32; FLEETS], fleet: [u32; FLEETS]) -> [u32; FLEETS] {
    std::array::from_fn(|k| need[k].saturating_sub(fleet[k]))
}

/// Price of buying `buy` cars, by fleet number (`FLEET_ROWS`), US$M.
fn fleet_price(buy: [u32; FLEETS]) -> f64 {
    (0..FLEETS).map(|k| buy[k] as f64 * FLEET_ROWS[k].price).sum()
}

/// A constructed edge's upkeep a game day, US$M; None for blueprint and in an inactive city.
pub(super) fn edge_upkeep(n: &Network, e: usize) -> Option<f64> {
    (n.edge_alive[e] && n.edge_built[e] && !edge_inactive(n, e)).then(|| {
        let (km, rate) = (n.edge_len[e] / 1000.0, edge_upkeep_km(n, e));
        let [own, ordinary] = n.track_shares(e as u32, crate::track::net::Priced::Built)
            .map(|(kind, share)| crate::track::cost::track_upkeep(km, rate, share, kind));
        (own + ordinary) * ECONOMY / 1e6
    })
}
/// An edge's upkeep rate a route-km, real US$ (T-1931): the dearest structure between its lowest and
/// highest level. The app reads the same two levels from `edges_info`, so its figures match
/// (`edgeUpkeep`, game/regionMoney.ts).
pub(super) fn edge_upkeep_km(n: &Network, e: usize) -> f64 {
    crate::track::cost::upkeep_km_along(n.edge_vert(e as u32))
}
/// A constructed station, no port, outside the inactive cities.
pub(super) fn upkept_station(n: &Network, i: usize) -> bool {
    n.station_berth(i as u32).is_none() && upkept_node(n, i)
}
/// A constructed port (T-2193) outside the inactive cities.
pub(super) fn upkept_port(n: &Network, i: usize) -> bool {
    n.station_berth(i as u32).is_some() && upkept_node(n, i)
}
fn upkept_node(n: &Network, i: usize) -> bool {
    n.node_alive[i] && n.platform_len(i as u32) > 0 && n.station_built(i as u32) && !inactive_at(n.node_x[i], n.node_y[i])
}
pub(super) fn port_upkeep() -> f64 {
    upkeep_rates().port * ECONOMY / 1e6
}
/// A constructed bus route's upkeep a game day, US$M, a BRT one's lanes included (T-3907); None for a
/// planned one (T-1464). `lanes`: each line's part of the lanes' upkeep, road metres (`Network::brt_upkeep_m`); `paid`:
/// the share of its road outside the inactive cities (`bus_paid`), which its upkeep is spread evenly over.
pub(super) fn bus_upkeep_with(n: &Network, l: u32, road: f64, busway_m: f64, paid: f64, lanes: &[f64]) -> Option<f64> {
    n.line_bus.get(l as usize)?.as_ref().filter(|r| r.built && n.line_ok(l)).map(|_| {
        // T-3907: a BRT route's road in town at street tram track's rate; T-3378: a lane two lines share, half each
        let road = (road - busway_m).max(0.0);
        let town = lanes.get(l as usize).copied().unwrap_or(0.0).min(road);
        ((road - town) * UPKEEP_BUS_KM + town * UPKEEP_BRT_KM) / 1000.0 * ECONOMY / 1e6 * paid
    })
}
pub(super) fn station_upkeep(n: &Network, i: usize) -> f64 {
    let kind = if n.station_road(i as u32).is_some() { StationRate::BusStation } else { n.node_kind(i as u32).spec().station_rate };
    let day = match kind {
        StationRate::BusStation => upkeep_rates().bus_station,
        StationRate::Stop => upkeep_rates().stop,
        StationRate::Cable => upkeep_rates().port,
        StationRate::Station => {
            let share = if n.one_platform(i as u32) { UPKEEP_ONE_PLATFORM_SHARE } else { 1.0 };
            crate::track::cost::station_upkeep(n.node_level[i]) * share
        }
    };
    day * ECONOMY / 1e6
}
