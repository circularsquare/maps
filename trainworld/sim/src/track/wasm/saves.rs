//! Save/load exports, save-tail eras, build dates and load-time migrations.

use super::*;

pub(super) struct LoadNames {
    xy_mm: Vec<f64>,
    stations: Vec<String>,
    ids: Vec<u32>,
    lines: Vec<String>,
}

impl LoadNames {
    fn apply(self, net: &mut Network) {
        // A resave can renumber nodes. A city can have two stations with the same name.
        let stations: HashMap<_, _> = self.xy_mm.chunks_exact(2).zip(self.stations.chunks_exact(2))
            .map(|(xy, names)| ((names[0].as_str(), xy[0] as i64, xy[1] as i64), &names[1]))
            .collect();
        for station in net.stations.iter_mut().flatten() {
            let n = station.nodes[0] as usize;
            let key = (station.name.as_str(), mm(net.node_x[n]), mm(net.node_y[n]));
            if let Some(name) = stations.get(&key) {
                station.name.clone_from(name);
            }
        }
        for (id, row) in self.ids.into_iter().zip(self.lines.chunks_exact(3)) {
            let i = id as usize;
            if net.line_ok(id) && net.line_name[i] == row[0] {
                net.line_name[i].clone_from(&row[1]);
                if net.line_symbol[i].is_empty() {
                    net.line_symbol[i].clone_from(&row[2]);
                }
            }
        }
    }
}

fn mm(v: f64) -> i64 {
    (v / QUANT).round() as i64
}

/// Every stop node of the stations at `xy_mm`, x and y in turn. None where a place has no station.
pub fn stations_at(net: &Network, xy_mm: &[f64]) -> Option<Vec<u32>> {
    let places: HashMap<_, _> = net.stations.iter().flatten().flat_map(|station| {
        station.nodes.iter().map(move |&n| ((mm(net.node_x[n as usize]), mm(net.node_y[n as usize])), &station.nodes))
    }).collect();
    let mut nodes = vec![];
    for xy in xy_mm.chunks_exact(2) {
        nodes.extend_from_slice(places.get(&(xy[0] as i64, xy[1] as i64))?);
    }
    nodes.sort_unstable();
    nodes.dedup();
    Some(nodes)
}

/// T-2871: the stored build days as the game days `edge_built_days` documents.
fn built_days(days: &[u32]) -> Vec<i32> {
    days.iter().map(|&d| match d {
        0 => -2,
        crate::track::net::DAY_UNKNOWN => -1,
        d => (d - 2).min(i32::MAX as u32) as i32,
    }).collect()
}

/// T-1071: the end of a track save that carries the service's eras (`Service::encode_eras`):
/// the eras, their length as a u32, then this tag. The network's decoder stops before them.
/// `ERA2` (T-1925) eras carry departure phases; `ERA1`, older saves', do not.
pub(super) const ERAS_TAG: &[u8; 4] = b"ERA2";
const ERAS_TAG_1: &[u8; 4] = b"ERA1";
/// T-3542: `ERA3` eras carry every slot and each period's slot, written only where some era runs
/// other slots than three rows' (`Service::eras_wide`).
const ERAS_TAG_3: &[u8; 4] = b"ERA3";
/// T-3542: `ERA4` eras are `ERA3`'s with the pieces of moved hours (`Service::eras_hours`).
const ERAS_TAG_4: &[u8; 4] = b"ERA4";

/// The stations `save_stations` lists, in its order, which `save_line_stops` counts places in.
fn built_stations(net: &Network) -> impl Iterator<Item = u32> + '_ {
    (0..net.node_count() as u32).filter(|&k| net.node_ok(k) && net.platform_len(k) > 0 && net.station_built(k))
}

/// A save's network bytes and its eras, if it has any, whether they carry phases and whether
/// every slot (`ERA3`).
pub(super) fn split_eras(bytes: &[u8]) -> (&[u8], Option<(&[u8], bool, bool, bool)>) {
    let n = bytes.len();
    if n < 8 || ![ERAS_TAG, ERAS_TAG_1, ERAS_TAG_3, ERAS_TAG_4].iter().any(|t| &bytes[n - 4..] == *t) {
        return (bytes, None);
    }
    let (phases, hours) = (&bytes[n - 4..] != ERAS_TAG_1, &bytes[n - 4..] == ERAS_TAG_4);
    let wide = hours || &bytes[n - 4..] == ERAS_TAG_3;
    let len = u32::from_le_bytes(bytes[n - 8..n - 4].try_into().unwrap()) as usize;
    match (n - 8).checked_sub(len) {
        Some(start) => (&bytes[..start], Some((&bytes[start..n - 8], phases, wide, hours))),
        None => (bytes, None),
    }
}

/// T-3672: every rail line of a loaded save whose path runs against the way its track now takes (a
/// save made before a way rule changed: legs that split and join again now run one way) through its
/// same stops by a way that runs, as the single affected-line pass moves broken lines. A line
/// with no such way is left as it was, broken. Adds the lines changed to `changed`.
fn reroute_against_ways(w: &mut TrackWorld, changed: &mut Vec<u32>) {
    for l in 0..w.net.line_count() as u32 {
        let net = &w.net;
        if !net.line_ok(l) || net.line_bus[l as usize].is_some() || net.line_ferry[l as usize].is_some() {
            continue;
        }
        let own = net.line_run_stops(l);
        let e = net.shunt_m(&own);
        let unbuilt_turn = |run_stops: &[u32], path: &[crate::track::net::PathEntry]| {
            net.stop_reversals(e, run_stops, path).into_iter().any(|k| {
                let p = path[k - 1];
                !run_stops.contains(&net.path_nodes(p).1) && net.platform_turn(p) && !net.turn_point(p)
            })
        };
        let path_ok = net.line_path(l).iter().all(|&p| net.dir_ok(p)) && !unbuilt_turn(&own[0], net.line_path(l));
        let back_ok = net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_none_or(|b| {
            b.path.iter().all(|&p| net.dir_ok(p)) && !unbuilt_turn(&own[1], &b.path)
        });
        if path_ok && back_ok {
            continue;
        }
        let mut d = net.line_data(l).unwrap();
        if crate::track::net::CycleInput::on_track(net, l, &mut d, crate::track::net::View::of_built(w.was_built(l))) {
            if w.net.set_line(l, Some(d)).is_ok() {
                changed.push(l);
            }
        }
    }
}

fn enters_passing_side(net: &Network, l: u32, path: &[crate::track::net::PathEntry]) -> bool {
    for w in path.windows(2) {
        let (e0, e1) = (crate::track::net::path_edge(w[0]), crate::track::net::path_edge(w[1]));
        if e1 == e0 || !net.edge_ok(e1) || net.edge_tracks[e1 as usize] < 2 {
            continue;
        }
        if net.line_stops(l).iter().any(|&st| net.anchor_of(st).is_some_and(|(pe, _)| pe == e1)) {
            continue;
        }
        let (mut took_bent, mut has_straight) = (false, false);
        for (q, _, bent) in net.moves_from_bent(w[0]) {
            if q == w[1] && bent {
                took_bent = true;
            }
            if crate::track::net::path_edge(q) == e1 && !bent {
                has_straight = true;
            }
        }
        if took_bent && has_straight && net.entry_track(w[1]).is_some_and(|t| net.passes_beside_track(e1, t, crate::track::net::path_dir(w[1]), false)) {
            return true;
        }
    }
    false
}

fn move_off_through_tracks(w: &mut TrackWorld) -> Vec<u32> {
    w.derive_pending();
    let stations: Vec<u32> = (0..w.net.node_count() as u32).filter(|&n| w.net.station_built(n) && w.net.station_passing_state(n) == 2).collect();
    let mut moved = vec![];
    for op in w.outer_plat_ops(&stations, &Default::default()) {
        let Op::Line { id, data: Some(d) } = op else { continue };
        if w.net.set_line(id, Some(d)).is_ok() {
            moved.push(id);
        }
    }
    moved
}

/// T-7194: route rail lines in older saves again once on load when a stored path takes a passing
/// stretch's side track without stopping on that piece, keeping the new route only on the same way.
fn reroute_off_passing_sides(w: &mut TrackWorld) -> Vec<u32> {
    let mut changed = vec![];
    for l in 0..w.net.line_count() as u32 {
        let net = &w.net;
        if !net.line_ok(l) || net.line_bus[l as usize].is_some() || net.line_ferry[l as usize].is_some() || net.line_exact[l as usize] {
            continue;
        }
        let takes_side = enters_passing_side(net, l, net.line_path(l))
            || net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| enters_passing_side(net, l, &b.path));
        if !takes_side {
            continue;
        }
        let old = net.line_data(l).unwrap();
        let mut d = old.clone();
        if !crate::track::net::CycleInput::on_track(net, l, &mut d, crate::track::net::View::of_built(w.was_built(l))) {
            continue;
        }
        if crate::track::passing::same_way(net, l, &old, &d) && w.net.set_line(l, Some(d)).is_ok() {
            changed.push(l);
        }
    }
    changed
}

/// T-6111 / T-6146 / T-6150: whether `path` steps between two opposite pieces at an unconverted node (2+ ports) on an
/// Auto move that `connector(.., false)` now refuses (a hidden cross-rank, branch-single, or off-fan switch).
fn has_auto_off_track_step(net: &Network, path: &[crate::track::net::PathEntry]) -> bool {
    for w in path.windows(2) {
        let (e1, d1) = (crate::track::net::path_edge(w[0]), crate::track::net::path_dir(w[0]));
        let (e2, d2) = (crate::track::net::path_edge(w[1]), crate::track::net::path_dir(w[1]));
        if e1 == e2 || !net.edge_ok(e1) || !net.edge_ok(e2) {
            continue;
        }
        let node = if d1 == 0 { net.edge_b[e1 as usize] } else { net.edge_a[e1 as usize] };
        let node2 = if d2 == 0 { net.edge_a[e2 as usize] } else { net.edge_b[e2 as usize] };
        if node != node2 || !net.node_ok(node) || !net.conns_at(node).is_empty() || net.port_count(node) < 2 {
            continue;
        }
        let p = &net.ports_at(node);
        let (w1, w2) = (if d1 == 0 { 1 } else { 0 }, if d2 == 0 { 0 } else { 1 });
        let (Some(p1), Some(p2)) = (p.find(e1, w1), p.find(e2, w2)) else { continue };
        if p.side[p1] == p.side[p2] {
            continue;
        }
        let (Some(t1), Some(t2)) = (net.entry_track(w[0]), net.entry_track(w[1])) else { continue };
        let (k1, k2) = (net.track(t1).key, net.track(t2).key);
        let (Some(s1), Some(s2)) = (net.edge_recs[e1 as usize].slot_of(k1), net.edge_recs[e2 as usize].slot_of(k2)) else { continue };
        let ends = net.node_ends(node);
        let at: Vec<_> = ends.iter().map(|x| x.at).collect();
        let (Some(a), Some(b)) = (
            ends.iter().position(|x| x.edge == e1 && x.w == w1 as usize && x.slot == s1 as usize),
            ends.iter().position(|x| x.edge == e2 && x.w == w2 as usize && x.slot == s2 as usize),
        ) else {
            continue;
        };
        if at[a].loose || at[b].loose || at[a].linked || at[b].linked {
            continue;
        }
        if !net.connector(node, p, &at, false)(a, b) {
            return true;
        }
    }
    false
}

impl TrackApi {
    fn broken_by_joins(&mut self, change: fn(&mut Network) -> Vec<u32>) -> Vec<u32> {
        let mut lines: Vec<_> = self.rail_lines().filter(|&l| self.w.net.check_line(l).is_ok()).collect();
        if change(&mut self.w.net).is_empty() {
            lines.clear();
        } else {
            let t = self.w.net.take_touch();
            self.w.net.derive(&t);
            lines.retain(|&l| self.w.net.check_line(l).is_err());
        }
        lines
    }

    /// Run a one-time load step that moves lines to other tracks, putting back any it left worse (`undo_worse`).
    fn move_lines_once(&mut self, step: fn(&mut TrackWorld) -> Vec<u32>) {
        let was = self.lines_before_repairs();
        let moved = step(&mut self.w);
        if moved.is_empty() {
            return;
        }
        // Derive only (not `settle_net`), so neither moved nor unmoved lines re-route past the step's guard.
        self.w.derive_pending();
        let restored = self.undo_worse(&was, &moved);
        if !restored.is_empty() {
            self.w.derive_pending();
        }
        self.mend.relaid.extend(moved.into_iter().filter(|l| !restored.contains(l)));
    }

    /// Drop what the edits before now left to be read, on a network other than the one they made.
    pub(super) fn forget_edits(&mut self) {
        self.last = None;
        self.impact.clear();
        self.removal_done.clear();
        self.crossover_offer = None;
        self.trains_bought.clear();
        self.bought_fleets = 0;
        self.owed_pending = None;
        self.owed_from = None;
        self.settled_demand.clear();
        self.settled_running = false;
        self.last_trains = 0.0;
        self.touched.everything();
        self.kept.everything();
        let mut placed = std::mem::take(&mut self.placed_turnbacks);
        placed.retain(|&(xo, end)| self.w.net.edge_ok(xo) && self.w.net.edge_recs[xo as usize].recs()[0].end[0] == end);
        self.placed_turnbacks = placed;
    }

    /// Replace the network with a saved one, without posting loading progress. False if the bytes are not a save.
    pub(super) fn open_save(&mut self, bytes: &[u8]) -> bool {
        crate::progress::step("decoding the network");
        let level = std::mem::replace(&mut self.load_level, save::LEVEL);
        let names = self.load_names.take();
        let drop = std::mem::take(&mut self.load_drop);
        let (bytes, eras) = split_eras(bytes);
        // One conversion path (`save::convert_frame`): legacy equirect/conic saves convert to Mercator before decoding.
        let converted;
        let bytes = if save::is_merc(bytes) {
            bytes
        } else {
            let Ok(c) = save::convert_frame(bytes, FrameKind::Merc) else { return false };
            converted = c;
            &converted
        };
        match save::decode_at(bytes, level) {
            Ok(mut net) => {
                let Some(dropped) = stations_at(&net, &drop) else { return false };
                // saves made from a real network before T-1442 carry its untidy names
                super::super::names::tidy_network(&mut net);
                if let Some(names) = names {
                    names.apply(&mut net);
                }
                // T-3234: set the masks before the one derive (set after it, they would derive and settle again)
                if !self.rasters.is_empty() || self.world_water.is_some() {
                    net.set_water_mask(Box::new(self.mask_set()));
                } else {
                    std::mem::swap(&mut net.water_mask, &mut self.w.net.water_mask);
                }
                net.time_zones = self.w.net.time_zones.clone();
                net.terrain = self.w.net.terrain.clone();
                net.roads = self.w.net.roads.clone();
                net.streets = self.w.net.streets.clone();
                // T-3750: names those saves gave buildings are copies of a station's name, the typed
                // ones not told apart: each building then shows its complex's name
                if level <= save::OLD_BUILDING_NAMES {
                    for b in net.buildings.iter_mut().flatten() {
                        b.name.clear();
                    }
                }
                // a save from before full cycles is derived as its build judged its lines, until `mend_old_cycles`
                net.cycle_lenient = level <= save::OLD_CYCLES;
                self.mend = Default::default();
                // T-3961: a save from before stations were anchors has its station nodes joined into anchors
                self.w = TrackWorld::opened(net, level <= save::OLD_NODE_STATIONS);
                self.forget_edits();
                self.old_names = level <= save::OLD_BOUND_NAMES;
                // (a station pinned two-way may now want its passing loop, T-3971: laid by the reload)
                if level <= save::OLD_STATION_WAYS && self.w.net.pin_station_runs() {
                    crate::progress::step("old single track pinned two-way");
                    self.w.reload_with(false, true);
                }
                // T-6111 / T-6146 / T-6150: drop old off-track pairs once after ports are derived; rail lines that ran
                // before and break after (or broke on an unconverted Auto off-track jump) go to `mend_old_cycles` for crossovers.
                let mut link_broken = vec![];
                if self.w.net.conns_old {
                    crate::progress::step("old off-track links");
                    let auto_jumped: Vec<u32> = self
                        .rail_lines()
                        .filter(|&l| {
                            self.w.net.check_line(l).is_err()
                                && (has_auto_off_track_step(&self.w.net, self.w.net.line_path(l))
                                    || self.w.net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| has_auto_off_track_step(&self.w.net, &b.path)))
                        })
                        .collect();
                    link_broken = self.broken_by_joins(Network::drop_cross_pairs);
                    link_broken.extend(auto_jumped);
                    link_broken.sort_unstable();
                    link_broken.dedup();
                }
                // (before `reroute_against_ways`, so mid-run reversals at headshunts and switchbacks keep their crossovers)
                let mut unmended = vec![];
                if self.w.net.cycle_lenient || level < save::LOOPS_LEVEL || !link_broken.is_empty() {
                    unmended = self.mend_old_cycles(level < save::LOOPS_LEVEL, &link_broken, &[]);
                }
                crate::progress::step("line repairs");
                let was = self.lines_before_repairs();
                let mut changed = vec![];
                reroute_against_ways(&mut self.w, &mut changed);
                if !changed.is_empty() {
                    self.w.settle_net();
                    changed.sort_unstable();
                    changed.dedup();
                    // T-5420: only a line a repair moved has its runs joined again, each on its own so one
                    // that cannot be leaves the others joined; every other line with a stored return stays as
                    // saved (rule 2; a two-way line saved without a return gets the load fill).
                    let mut plan = super::crossovers::Laid::default();
                    for &l in &changed {
                        let view = crate::track::net::View::of_built(self.w.was_built(l));
                        self.write_cycle_runs(l, false, view, &mut plan, &mut None);
                    }
                    self.w.keep(plan.sketched);
                    if !plan.ops.is_empty() {
                        self.w.settle_net();
                    }
                    let restored = self.undo_worse(&was, &changed);
                    if !restored.is_empty() {
                        changed.retain(|l| restored.binary_search(l).is_err());
                        self.w.settle_net();
                    }
                }
                self.mend.no_passing = std::mem::take(&mut self.w.load_no_passing);
                self.mend.no_passing.sort_unstable();
                self.mend.no_passing.dedup();
                let mut routed = std::mem::take(&mut self.w.load_routed);
                routed.extend(changed);
                if level <= save::OLD_CYCLES && self.turnbacks_enabled() {
                    routed.extend(self.far_end_lines());
                }
                routed.retain(|l| self.mend.mended.binary_search(l).is_err());
                self.relay_load_lines(routed, Some(super::crossovers::MidRun::UntilClosed));
                // Both old cycles and relayed lines need their original joins to place turnbacks.
                if self.w.net.conns_old {
                    let broken = self.broken_by_joins(Network::settle_old_joins);
                    // A line can find its way back only now that the joins it needs are stored.
                    unmended.retain(|&l| broken.binary_search(&l).is_err() && self.w.net.check_line(l).is_err());
                    self.mend_old_cycles(false, &broken, &unmended);
                }
                self.w.net.old_side_joins.clear();
                if level < save::MEETING_JOINS_LEVEL {
                    self.w.net.meet_old_joins();
                }
                if level < save::MET_PAIRS_LEVEL {
                    self.w.net.pair_met_ends();
                }
                if level < save::CUT_JOINED_LEVEL && self.w.net.join_cut_singles() || level < save::ONE_CROSSOVER_LEVEL {
                    self.route_broken_lines();
                }
                if level <= save::LEGACY_04_LEVEL {
                    self.one_way_old_loops();
                }
                if level < save::LIT_LEVEL {
                    self.relay_old_ends();
                }
                if level < save::THROUGH_TRACK_LEVEL {
                    self.move_lines_once(reroute_off_passing_sides);
                }
                self.relay_detours(level > save::LEGACY_04_LEVEL && level < save::DETOURS_LEVEL);
                if level <= save::LEGACY_04_LEVEL {
                    self.build_old_returns();
                }
                if level < save::LIT_LEVEL {
                    self.w.net.light_old_ends(&self.mend.relaid);
                }
                // Terminal platform pairs must be known before automatic stops can move.
                if level < save::LOCALS_OUT_LEVEL {
                    self.move_lines_once(move_off_through_tracks);
                }
                if level < save::END_STATIONS_LEVEL {
                    crate::track::bus::store_end_stations(&mut self.w.net);
                }
                if level < save::HAND_STATIONS_LEVEL {
                    crate::track::bus::store_hand_stations(&mut self.w.net, level < save::BUS_STATIONS_LEVEL);
                }
                self.w.rebuild_service();
                crate::progress::step("trains and stops");
                self.placed_turnbacks.clear();
                if std::mem::take(&mut self.w.net.unmarked_crossovers) {
                    self.w.net.mark_laid_crossovers();
                }
                for xo in std::mem::take(&mut self.w.net.auto_turnbacks) {
                    if self.w.net.edge_ok(xo) && self.w.net.edge_tracks[xo as usize] == 1 {
                        let end0 = self.w.net.edge_recs[xo as usize].recs()[0].end[0];
                        if end0 != 0 {
                            self.placed_turnbacks.insert((xo, end0));
                        }
                    }
                }
                self.joints_onto_track();
                // lines saved at a frequency, not trains, are given trains (T-1146), and derived
                // again with them
                if self.w.allocate_unallocated() {
                    self.w.resettle();
                }
                // T-4080: the kept bus stops no bus stop took are forgotten; none holds a stop, so nothing moves
                if self.w.net.keep_ids().next().is_some() {
                    let taken: Vec<u32> = self.w.svc.lines.iter().filter_map(|l| l.bus.as_ref()).flat_map(|p| p.stops.iter().filter_map(|s| s.keep)).collect();
                    let left = self.w.net.drop_keeps_except(&taken);
                    // a bare one held a stop: its line's stops are placed again without it
                    if !left.is_empty() {
                        self.w.resettle();
                    }
                }
                // a save made while trains changed over loads with them where they were (T-1071)
                if let Some((e, phases, wide, hours)) = eras {
                    if self.w.svc.decode_eras(e, phases, wide, hours).is_err() {
                        self.w.svc.eras.clear();
                        self.w.svc.shifts.clear();
                    }
                }
                self.mend.was = self.w.load_lines.take().unwrap_or_default();
                let moved = self.w.net.refresh_all_held();
                self.note_held(&moved);
                dropped.is_empty() || self.cut_regions(&dropped).is_ok()
            }
            Err(_) => false,
        }
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-3647: the save level (the game header's `level`) of the player's game the next `load` opens, so a game
    /// saved before 0.4 keeps the way its single track ran then (`Network::pin_station_runs`). Taken by that load.
    pub fn set_load_level(&mut self, level: u32) {
        self.load_level = level;
    }

    /// Only the next load gets these names. Each xy pair has old and new names, each line id also its old bullet.
    pub fn set_load_names(&mut self, xy_mm: Vec<f64>, stations: Vec<String>, ids: Vec<u32>, lines: Vec<String>) {
        self.load_names = Some(LoadNames { xy_mm, stations, ids, lines });
    }

    /// Only the next load leaves out the stations at these places, x and y in whole millimetres, with the lines cut there
    /// (`cut_regions`). It fails where a place has no station.
    pub fn set_load_drop(&mut self, xy_mm: Vec<f64>) {
        self.load_drop = xy_mm;
    }

    /// Replace the network with a saved one. False if the bytes are not a save.
    pub fn load(&mut self, bytes: &[u8]) -> bool {
        let _posting = crate::progress::during_load();
        self.open_save(bytes)
    }

    /// [kind, id, 0] triples in display order: 0 stopped, 1 lost over half its trains, 2 a longer route, 3 a loop
    /// set One way, 4 crossovers laid, 5 a station that lost its passing tracks. `ran`: the lines that ran in the save, which its track bytes
    /// don't say. Read before any edit.
    pub fn load_changes(&self, ran: &[u32]) -> Vec<u32> {
        let m = &self.mend;
        let (mut stopped, mut fewer, mut longer) = (vec![], vec![], vec![]);
        for &l in ran {
            let (true, Some(was)) = (self.w.net.line_ok(l), m.was.get(l as usize)) else { continue };
            if !self.w.svc_any(l).is_some_and(|s| s.built) {
                stopped.extend([0, l, 0]);
                continue;
            }
            let now = crate::track::world::LineNote::of(&self.w.net, l);
            if was.lost_trains(&now) {
                fewer.extend([1, l, 0]);
            }
            if was.longer(&now) {
                longer.extend([2, l, 0]);
            }
        }
        let mut out = [stopped, fewer, longer].concat();
        for (kind, lines) in [(3, &m.one_way), (4, &m.laid)] {
            for &line in lines {
                out.extend([kind, line, 0]);
            }
        }
        for &n in &m.no_passing {
            if self.w.net.node_ok(n) && self.w.net.is_station(n) {
                out.extend([5, n, 0]);
            }
        }
        out
    }

    /// The lines the last load's one-time cycle mend mended (a save from before full cycles).
    pub fn load_mended(&self) -> Vec<u32> {
        self.mend.mended.clone()
    }
    /// The save's bytes in another frame (`frame_kind` numbers), see `save::convert_frame`. Empty if
    /// the bytes are not a save.
    pub fn convert_save_frame(bytes: &[u8], kind: u8) -> Vec<u8> {
        let Some(to) = FrameKind::from_u8(kind) else { return vec![] };
        save::convert_frame(bytes, to).unwrap_or_default()
    }
    /// T-1826: how much of a save's network bytes this build does not read (`save::decode_read`,
    /// with a trailing eras tail it does not know counted too); 0 if it reads them all or they do
    /// not decode (the load says so).
    pub fn save_unread(bytes: &[u8]) -> u32 {
        let (bytes, _) = split_eras(bytes);
        save::decode_read(bytes).map_or(0, |(_, n)| n as u32)
    }
    /// T-1826: the save level this build writes and reads up to (`save::LEVEL`).
    pub fn save_level() -> u32 {
        save::LEVEL
    }
    /// A save's node and curve points, x, y flat, read without deriving it (T-737: the clock worker
    /// fetches the water masks they fall in before the one real load). Empty if it does not decode.
    pub fn save_points(bytes: &[u8]) -> Vec<f64> {
        let Ok(net) = save::decode(bytes) else { return vec![] };
        let mut out = Vec::with_capacity(2 * (net.node_x.len() + net.pis.data.len()));
        for (i, &alive) in net.node_alive.iter().enumerate() {
            if alive {
                out.extend([net.node_x[i], net.node_y[i]]);
            }
        }
        for (e, &alive) in net.edge_alive.iter().enumerate() {
            if alive {
                for p in net.pis.get(net.edge_pis[e]) {
                    out.extend([p.x, p.y]);
                }
            }
        }
        out
    }
    /// T-4193: a save's bus routes' points, x, y flat, read without deriving it, as `bus_route` gives them once loaded:
    /// the clock worker puts the street speeds they meet in before the one real load, so it times its buses on them
    /// and settles once. Empty if it does not decode or has no bus line.
    pub fn save_bus_points(bytes: &[u8]) -> Vec<f64> {
        let Ok(net) = save::decode(split_eras(bytes).0) else { return vec![] };
        let mut out = vec![];
        for l in net.bus_lines() {
            if let Some(r) = &net.line_bus[l as usize] {
                out.extend(r.points.iter().flat_map(|p| [p[0], p[1]]));
            }
        }
        out
    }
    /// T-889: a save's built stations as `nodes_info` lists them, read without deriving it: the
    /// frame (kind, origin lon, lat), then x, y per station in node order. The demand pool opens the
    /// zones they reach while the clock worker works the network out. Empty if it does not decode.
    pub fn save_stations(bytes: &[u8]) -> Vec<f64> {
        let Ok(net) = save::decode(bytes) else { return vec![] };
        let mut out = vec![net.frame_kind as u8 as f64, net.origin_lon, net.origin_lat];
        for i in built_stations(&net) {
            out.extend([net.node_x[i as usize], net.node_y[i as usize]]);
        }
        out
    }
    /// T-7916: a save's lines beside `save_stations`: per line, how many of those stations it stops at, then each
    /// one's place in that list, in the line's order. Sizes the loading card's time left before the network is worked
    /// out. A bus line's stops are only known then, so it has none here.
    pub fn save_line_stops(bytes: &[u8]) -> Vec<u32> {
        let Ok(net) = save::decode(bytes) else { return vec![] };
        let mut place = vec![u32::MAX; net.node_count()];
        for (k, i) in built_stations(&net).enumerate() {
            place[i as usize] = k as u32;
        }
        let mut out = vec![];
        for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l)) {
            let at = out.len();
            out.push(0);
            out.extend(net.line_stops(l).iter().map(|&s| place[s as usize]).filter(|&p| p != u32::MAX));
            out[at] = (out.len() - at - 1) as u32;
        }
        out
    }
    /// T-2871: the game day, set by the clock worker before each edit: what is constructed now is
    /// dated with it.
    pub fn set_game_day(&mut self, day: u32) {
        self.w.net.today = day.min(1 << 30) + 2;
    }
    /// T-2871: per edge id, the game day it was first constructed; -1 built before recording
    /// began, -2 not constructed. `station_built_days` per node id and `line_built_days` per
    /// line id likewise (a line: the day it was added, a bus or ferry line its route constructed).
    pub fn edge_built_days(&self) -> Vec<i32> {
        built_days(&self.w.net.edge_day)
    }
    pub fn station_built_days(&self) -> Vec<i32> {
        built_days(&self.w.net.station_days())
    }
    pub fn line_built_days(&self) -> Vec<i32> {
        built_days(&self.w.net.line_day)
    }
    /// T-4457: whether a model opened from `save` has this one's node and edge ids and hands out the same new ones:
    /// no id is free below the highest one in use (a save renumbers densely; the free ones past it are handed out lowest
    /// first, as the opened model appends). Line ids may differ: the clock worker translates those (clockPanic.ts).
    pub fn save_keeps_ids(&self) -> bool {
        fn prefix(count: usize, ok: impl Fn(u32) -> bool) -> bool {
            let mut gap = false;
            for i in 0..count as u32 {
                if !ok(i) {
                    gap = true;
                } else if gap {
                    return false;
                }
            }
            true
        }
        let n = &self.w.net;
        prefix(n.node_count(), |i| n.node_ok(i)) && prefix(n.edge_count(), |i| n.edge_ok(i))
    }
    pub(super) fn auto_xos(&self) -> Vec<u32> {
        self.placed_turnbacks
            .iter()
            .map(|&(xo, _)| xo)
            .filter(|&xo| self.is_auto_turnback(xo))
            .collect()
    }

    pub fn save(&self) -> Vec<u8> {
        let mut out = save::encode_with_auto(&self.w.net, &self.auto_xos());
        let eras = self.w.svc.encode_eras(&self.w.net);
        if !eras.is_empty() {
            let n = eras.len() as u32;
            out.extend(eras);
            out.extend(n.to_le_bytes());
            out.extend_from_slice(if self.w.svc.eras_hours(&self.w.net) { ERAS_TAG_4 } else if self.w.svc.eras_wide(&self.w.net) { ERAS_TAG_3 } else { ERAS_TAG });
        }
        out
    }
}
