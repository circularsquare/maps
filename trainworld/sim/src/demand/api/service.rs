//! The demand network a snapshot packs (`Service`): stations merged, the per-stop inputs checked and
//! carried over to the demand stations, and which periods a new snapshot leaves as they were.

use super::*;
use crate::demand::network::{LineKind, Plane};

/// One demand station for snapshot stations within `merge_m` of each other (single linkage), or
/// sharing a non-zero island platform id (`islands`, T-5166: long overhanging islands whose centres
/// are past `merge_m` still change at one station while keeping the real platform walk), so two
/// lines' platforms built side by side or on top of each other (a station node takes one route's
/// track, so crossing lines need a node each) are one station for access and change trains there
/// without a walk. Two stations next to each other on one line are never merged, nor two the player
/// separated (`apart`, snapshot station pairs, flat; T-4048), even through a third near both.
/// Returns the merged positions (means) and the map snapshot station -> demand station.
pub(crate) fn merge_stations(plane: Plane, st_xy: &[f32], line_off: &[u32], stops: &[u32], merge_m: f32, apart: &[u32], back: &[u32], islands: &[u32]) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    let n = st_xy.len() / 2;
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let has_islands = islands.len() == 2 * stops.len() && islands.iter().any(|&v| v != 0);
    if n > 1 && (merge_m > 0.0 || has_islands) {
        let mut adjacent = std::collections::HashSet::new();
        for l in 0..line_off.len().saturating_sub(1) {
            for k in line_off[l] as usize + 1..line_off[l + 1] as usize {
                let (a, b) = (stops[k - 1], stops[k]);
                adjacent.insert((a.min(b), a.max(b)));
            }
        }
        // T-4048: per merged group (by its root), the stations it may never take: its members' separated partners
        let mut foes: Vec<Vec<u32>> = if apart.is_empty() { vec![] } else { vec![vec![]; n] };
        for p in apart.chunks_exact(2).filter(|p| (p[0] as usize) < n && (p[1] as usize) < n) {
            foes[p[0] as usize].push(p[1]);
            foes[p[1] as usize].push(p[0]);
        }
        let try_merge = |parent: &mut [usize], foes: &mut [Vec<u32>], i: usize, j: usize| {
            let (a, b) = (find(parent, i), find(parent, j));
            if a == b {
                return;
            }
            if !foes.is_empty() {
                if foes[a].iter().any(|&f| find(parent, f as usize) == b) || foes[b].iter().any(|&f| find(parent, f as usize) == a) {
                    return;
                }
                let gone = std::mem::take(&mut foes[a.max(b)]);
                foes[a.min(b)].extend(gone);
            }
            parent[a.max(b)] = a.min(b);
        };
        if merge_m > 0.0 {
            let mut cells: std::collections::HashMap<(i32, i32), Vec<usize>> = std::collections::HashMap::new();
            let key = |i: usize| ((st_xy[2 * i] / merge_m).floor() as i32, (st_xy[2 * i + 1] / merge_m).floor() as i32);
            for i in 0..n {
                cells.entry(key(i)).or_default().push(i);
            }
            let m2 = merge_m * merge_m;
            for i in 0..n {
                let (_, cy) = key(i);
                let a = (st_xy[2 * i], st_xy[2 * i + 1]);
                for cx in plane.columns(a.0, a.1, 0., merge_m) {
                    for dy in -1..=1 {
                        let Some(js) = cells.get(&(cx, cy + dy)) else { continue };
                        for &j in js {
                            if j <= i || adjacent.contains(&(i as u32, j as u32)) {
                                continue;
                            }
                            let (dx, dy) = plane.step(a, (st_xy[2 * j], st_xy[2 * j + 1]));
                            let d2 = dx.powi(2) + dy.powi(2);
                            if d2 <= m2 {
                                try_merge(&mut parent, &mut foes, i, j);
                            }
                        }
                    }
                }
            }
        }
        if has_islands {
            let mut isl_first: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
            let use_back = back.len() == stops.len();
            for l in 0..line_off.len().saturating_sub(1) {
                let (a, b) = (line_off[l] as usize, line_off[l + 1] as usize);
                let len = b - a;
                for dir in 0..2 {
                    for idx in 0..len {
                        let isl = islands[2 * a + dir * len + idx];
                        if isl == 0 {
                            continue;
                        }
                        let k = if dir == 0 { a + idx } else { b - 1 - idx };
                        let st = if dir == 0 || !use_back { stops[k] } else { back[k] } as usize;
                        if st >= n {
                            continue;
                        }
                        if let Some(&prev) = isl_first.get(&isl) {
                            if prev != st && !adjacent.contains(&(prev.min(st) as u32, prev.max(st) as u32)) {
                                try_merge(&mut parent, &mut foes, prev, st);
                            }
                        } else {
                            isl_first.insert(isl, st);
                        }
                    }
                }
            }
        }
    }
    let mut id = vec![u32::MAX; n];
    let mut map = vec![0u32; n];
    let (mut sx, mut sy, mut cnt) = (vec![], vec![], vec![]);
    for i in 0..n {
        let r = find(&mut parent, i);
        if id[r] == u32::MAX {
            id[r] = sx.len() as u32;
            sx.push(0.0f32);
            sy.push(0.0f32);
            cnt.push(0.0f32);
        }
        let k = id[r] as usize;
        map[i] = k as u32;
        plane.add_x(&mut sx[k], cnt[k], st_xy[2 * i]);
        sy[k] += st_xy[2 * i + 1];
        cnt[k] += 1.0;
    }
    for k in 0..sx.len() {
        sx[k] /= cnt[k];
        sy[k] /= cnt[k];
    }
    (sx, sy, map)
}

/// Each demand station's complex (T-161): the snapshot stations' complexes (`complex`, one
/// number per snapshot station, sim/src/track/complexes.rs with the player's links) carried over to the
/// demand stations they were merged into (`st_map`); two complexes sharing a demand station become
/// one. Numbered by the complex's first demand station. Empty when `complex` does not match.
pub(crate) fn demand_groups(st_map: &[u32], n: usize, complex: &[u32]) -> Vec<u32> {
    if complex.len() != st_map.len() || n == 0 {
        return vec![];
    }
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut first: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for (i, &c) in complex.iter().enumerate() {
        let d = st_map[i] as usize;
        let f = *first.entry(c).or_insert(d);
        let (a, b) = (find(&mut parent, f), find(&mut parent, d));
        if a != b {
            parent[a.max(b)] = a.min(b);
        }
    }
    (0..n).map(|d| find(&mut parent, d) as u32).collect()
}

/// Each demand station's upgrades (T-1281): those of the snapshot stations merged into it
/// (`ups`, one per snapshot station), together. Empty when `ups` does not match or has none.
pub(crate) fn demand_ups(st_map: &[u32], n: usize, ups: &[u8]) -> Vec<u8> {
    if ups.len() != st_map.len() || ups.iter().all(|&u| u == 0) {
        return vec![];
    }
    let mut out = vec![0u8; n];
    for (i, &u) in ups.iter().enumerate() {
        out[st_map[i] as usize] |= u;
    }
    out
}

/// Each demand station's group of `way_back`: the smallest of the snapshot stations merged into it, 0 being the largest
/// group, so a doubt never takes riders away. Empty when `way_back` does not match or all are in one group.
pub(crate) fn demand_way_back(st_map: &[u32], n: usize, way_back: &[u32]) -> Vec<u32> {
    if way_back.len() != st_map.len() {
        return vec![];
    }
    let mut out = vec![u32::MAX; n];
    for (&d, &g) in st_map.iter().zip(way_back) {
        out[d as usize] = out[d as usize].min(g);
    }
    if out.windows(2).all(|w| w[0] == w[1]) { vec![] } else { out }
}

/// The passages between demand stations (T-1281): `pairs` of snapshot stations, flat, carried
/// over to the demand stations they were merged into; a pair merged into one station is dropped.
pub(crate) fn demand_passages(st_map: &[u32], pairs: &[u32]) -> Vec<[u32; 2]> {
    let mut out: Vec<[u32; 2]> = pairs
        .chunks_exact(2)
        .filter(|p| (p[0] as usize) < st_map.len() && (p[1] as usize) < st_map.len())
        .map(|p| (st_map[p[0] as usize], st_map[p[1] as usize]))
        .filter(|(a, b)| a != b)
        .map(|(a, b)| [a.min(b), a.max(b)])
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The bus corridors (T-1464): `catch_n` points per stop (parallel to `stops`, 0 for a stop with no
/// stretch of route), `catch_xy` their x, y after one another, the stretches carried over to the
/// demand stations the stops were merged into; and per demand station whether every stop there has
/// a stretch (a bus stop only). Both empty when `catch_n` does not match or has none.
pub(crate) fn demand_catches(st_map: &[u32], n: usize, stops: &[u32], catch_n: &[u32], catch_xy: &[f32]) -> (Vec<Catch>, Vec<bool>) {
    let total: usize = catch_n.iter().map(|&c| c as usize).sum();
    if catch_n.len() != stops.len() || total == 0 || catch_xy.len() != 2 * total {
        return (vec![], vec![]);
    }
    let mut out = vec![];
    let (mut bus, mut rail) = (vec![false; n], vec![false; n]);
    let mut at = 0;
    for (k, &c) in catch_n.iter().enumerate() {
        let s = st_map[stops[k] as usize];
        let c = c as usize;
        if c >= 2 {
            out.push(Catch { st: s, pts: catch_xy[2 * at..2 * (at + c)].chunks_exact(2).map(|p| [p[0], p[1]]).collect() });
            bus[s as usize] = true;
        } else {
            rail[s as usize] = true;
        }
        at += c;
    }
    let only: Vec<bool> = (0..n).map(|s| bus[s] && !rail[s]).collect();
    (out, only)
}

/// The network as the snapshot packs it (`set_network`).
pub(crate) struct Service {
    pub(crate) plane: Plane,
    /// Demand stations: the snapshot's stations, those within `Params::station_merge_m` of each
    /// other merged into one (`st_map`: snapshot station -> demand station).
    pub(crate) st_x: Vec<f32>,
    pub(crate) st_y: Vec<f32>,
    pub(crate) st_map: Vec<u32>,
    pub(crate) line_off: Vec<u32>,
    pub(crate) stops: Vec<u32>,
    /// Each stop's platform, x and y: its snapshot station's position (`Network::stop_x`).
    pub(crate) stop_xy: Vec<f32>,
    /// Seconds, 10 per stop: per run and period (T-3542; per level before), `(run * 5 + period) *
    /// n + k` from the line's offset x 10. Run 0: stop k to k + 1 (0 at the last); run 1: stop k to
    /// k - 1 (0 at the first). On a circle (T-798) the last of run 0 and the first of run 1 are the
    /// stand at the first stop, riding on round.
    pub(crate) times: Vec<f32>,
    /// Trains an hour per line and period.
    pub(crate) tph: Vec<[f32; PERIODS]>,
    pub(crate) cars: Vec<f32>,
    /// Each demand station's complex (`demand_groups`), empty if none were given.
    pub(crate) group: Vec<u32>,
    /// `Network::span` (T-842), empty for 1 everywhere.
    pub(crate) span: Vec<f32>,
    /// `Network::gap_f` (T-4514), empty for 1 everywhere.
    pub(crate) gaps: Vec<f32>,
    /// `Network::stay_s`, empty for 0 everywhere.
    pub(crate) stay_s: Vec<f32>,
    /// `Network::rn_island` (T-3978), empty for none.
    pub(crate) islands: Vec<u32>,
    /// `Network::st_ups` (`demand_ups`, T-1281).
    pub(crate) ups: Vec<u8>,
    /// Each demand station's group of `way_back` (`demand_way_back`), empty where every station is in one (`rides_back`).
    pub(crate) way_back: Vec<u32>,
    /// `Network::st_passage` (`demand_passages`, T-1281).
    pub(crate) passages: Vec<[u32; 2]>,
    /// `Network::st_apart` (`demand_passages` of the separated pairs, T-4048).
    pub(crate) apart: Vec<[u32; 2]>,
    /// `Network::catches` and `Network::st_bus` (`demand_catches`, T-1464).
    pub(crate) catches: Vec<Catch>,
    pub(crate) st_bus: Vec<bool>,
    /// `Network::st_tram` (`NetIn::kind`, T-2926).
    pub(crate) st_tram: Vec<bool>,
    /// `Network::back_stops` (`NetIn::back`, T-3348), demand stations; empty where every
    /// reverse stop is the listed stop's.
    pub(crate) back: Vec<u32>,
    /// `Network::line_on` (`NetIn::on`, T-6632); empty where no run carries on.
    pub(crate) on: Vec<[u32; 2]>,
    pub(crate) kind: Vec<LineKind>,
    pub(crate) street: Vec<bool>,
    /// T-4094: the bus stops merged along lines (`busmerge`); None where nothing merged, and the demand
    /// network is the snapshot's.
    pub(crate) fold: Option<Fold>,
}

/// What a network holds besides its stations, lines, stops, times, trains and cars: `set_network`'s last argument, taken
/// whole and dropped with the call. Each array is empty (none) or of the length its network wants (`check`); "a route
/// node" is as `hopKm`, each line's stops in order then reversed.
#[wasm_bindgen(getter_with_clone)]
#[derive(Default, Clone)]
pub struct NetIn {
    /// Per station, its complex (T-161): equal numbers are one complex (sim/src/track/complexes.rs, with the player's
    /// links). Riders change between any two stations of a complex on foot, the walk costed by distance like any
    /// walking transfer. Empty: no complexes, only the walks within `xfer_walk_m`.
    pub complex: Vec<u32>,
    /// Per station, its `track::upgrades` bits (T-1281).
    pub ups: Vec<u8>,
    /// Per station, its group of `way_back`, of the whole network: riders who need a way home ride only within one.
    /// Empty: every station is in the same.
    pub way_back: Vec<u32>,
    /// Station pairs joined by a passage, flat (T-1281): a change between the two walks the straight line at
    /// `PASSAGE_MPS`.
    pub passages: Vec<u32>,
    /// Station pairs the player separated, flat (T-4048): never one demand station, and no walk joins them (a
    /// complex's do only where a passage or building still joins it).
    pub apart: Vec<u32>,
    /// Per stop (parallel to `stops`), the points of its stretch of bus route, 0 for a stop with none (T-1464).
    pub bus_n: Vec<u32>,
    /// Those points' x, y after one another, in the units of the call's stations: the pack's plane, or longitude and
    /// latitude (`set_network_ll`).
    pub bus_pts: Vec<f64>,
    /// LineKind codes, empty for all trains.
    pub kind: Vec<u8>,
    /// Per stop, 1 for a street tram stop (docs/demand-rules.md M117).
    pub street: Vec<u8>,
    /// Per stop, the station the line's reverse run stops at, the stop's own where it is the same (T-3348). Empty:
    /// every reverse stop is the listed stop.
    pub back: Vec<u32>,
    /// Per line and direction (2 per line), the packed `2 * line + dir` whose first stop trains carry on into from
    /// this direction's last stop, or `u32::MAX` where they turn back (T-6632).
    pub on: Vec<u32>,
    /// Per period and route node (`q * 2 x stops + r`), the share of the period's riders there with a train due within
    /// their tolerance (`track::span`, T-842). Empty: 1 everywhere.
    pub span: Vec<f32>,
    /// Per period and route node as `span`, the shared stretches' factors on their evenly spaced waits (T-4514,
    /// `Network::gap_f`). Empty: 1 everywhere.
    pub gaps: Vec<f32>,
    /// Per period and route node as `span`, the seconds of the stop there beyond the line's normal stop, in the run times
    /// too (`Network::stay_s`). Empty: 0 everywhere.
    pub stay_s: Vec<f32>,
    /// Per route node, its island platform id (`Network::rn_island`, 0 for none, T-3978).
    pub islands: Vec<u32>,
}

#[wasm_bindgen]
impl NetIn {
    /// A network with none of them.
    pub fn none() -> NetIn {
        NetIn::default()
    }
}

impl NetIn {
    /// Any length but none or the network's is an error, since the page's copy of a field for a view that misses an
    /// item would otherwise be read as none (T-3903).
    pub(crate) fn check(&self, stations: usize, off: &[u32]) -> Result<Vec<LineKind>, String> {
        let lines = off.len() - 1;
        let stops = off[lines] as usize;
        let mut bad: Vec<String> = [
            ("complexes", self.complex.len(), stations, "station"),
            ("upgrades", self.ups.len(), stations, "station"),
            ("ways back", self.way_back.len(), stations, "station"),
            ("bus stretches", self.bus_n.len(), stops, "stop"),
            ("line kinds", self.kind.len(), lines, "line"),
            ("stops at grade", self.street.len(), stops, "stop"),
            ("back stops", self.back.len(), stops, "stop"),
            ("runs on", self.on.len(), 2 * lines, "line and direction"),
            ("span", self.span.len(), PERIODS * 2 * stops, "period and route node"),
            ("gaps", self.gaps.len(), PERIODS * 2 * stops, "period and route node"),
            ("extra stop times", self.stay_s.len(), PERIODS * 2 * stops, "period and route node"),
            ("islands", self.islands.len(), 2 * stops, "route node"),
        ]
        .iter()
        .filter(|&&(_, got, want, _)| got != 0 && got != want)
        .map(|&(what, got, want, per)| format!("{what}: {got} entries, one per {per} wants {want}"))
        .collect();
        if self.on.len() == 2 * lines {
            let mut seen = vec![false; 2 * lines];
            for &v in &self.on {
                if v == u32::MAX {
                    continue;
                }
                if (v as usize) >= 2 * lines {
                    bad.push(format!("runs on: target {v} out of range for {lines} lines"));
                    break;
                }
                if seen[v as usize] {
                    bad.push(format!("runs on: target {v} ridden into twice"));
                    break;
                }
                seen[v as usize] = true;
            }
        }
        if !bad.is_empty() {
            return Err(format!("network inputs disagree ({})", bad.join("; ")));
        }
        let kind = self.kind.iter().map(|&code| LineKind::from_code(code).ok_or_else(|| format!("unknown line kind {code}"))).collect::<Result<Vec<_>, _>>()?;
        if !self.bus_n.is_empty() {
            for (l, ends) in off.windows(2).enumerate() {
                if kind.get(l) != Some(&LineKind::Bus) && self.bus_n[ends[0] as usize..ends[1] as usize].iter().any(|&n| n >= 2) {
                    return Err(format!("bus stretch on non-bus line {l}"));
                }
            }
        }
        Ok(kind)
    }
}

impl Service {
    /// The demand network of a snapshot, `bus_pts` being `net`'s bus points in the frame of `st_xy`:
    /// stations within `merge.0` one place, a line's runs of bus places within `merge.1` one station (T-4094,
    /// `busmerge`; its stops weighed equally until `Fold::weigh`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(plane: Plane, st_xy: &[f32], line_off: Vec<u32>, stops: &[u32], times: Vec<f32>, tph: Vec<[f32; PERIODS]>, cars: &[f32], net: &NetIn, bus_pts: &[f32], merge: (f32, f32)) -> Result<Service, String> {
        let kind = net.check(st_xy.len() / 2, &line_off)?;
        // every field by name, so a new one doesn't compile until it is read
        let NetIn { complex, ups, way_back, passages, apart, bus_n, bus_pts: _, kind: _, street, back, on, span, gaps, stay_s, islands } = net;
        let nl = line_off.len() - 1;
        let nstops = stops.len();
        let (px, py, places) = merge_stations(plane, st_xy, &line_off, stops, merge.0, apart, back, islands);
        let ok = if merge.1 > 0.0 && !bus_n.is_empty() {
            let n = px.len();
            let (_, bus) = demand_catches(&places, n, stops, bus_n, bus_pts);
            let tram = tram_stops(&places, n, stops, &line_off, &kind, ups);
            let mut ok = busmerge::places_ok(&places, n, &line_off, stops, &bus, &tram, &demand_ups(&places, n, ups), back, span);
            busmerge::unmerge_connected(&mut ok, &places, complex);
            ok
        } else {
            vec![]
        };
        let on = runs_on_for(on, nl);
        let real = busmerge::Real { plane, st_xy, off: &line_off, stops, times: &times, st_map: &places, px: &px, py: &py, place_ok: &ok, on: &on };
        let busmerge::Layout { st_x, st_y, st_map, line_off: d_off, stops: d_stops, times: d_times, stop_xy, fold } = busmerge::layout(&real, merge.1);
        let n = st_x.len();
        let back = demand_back(&st_map, stops, back);
        let street = flags_for(street, nstops);
        let span = span_for(span, nstops);
        let gaps = gaps_for(gaps, nstops);
        let stay_s = stay_for(stay_s, nstops);
        let islands = islands_for(islands, nstops);
        let (back, street, span, gaps, stay_s, islands) = match &fold {
            Some(f) => (f.in_stops(&back), f.in_stops(&street), f.in_max(&span), f.in_max(&gaps), f.in_max(&stay_s), f.in_first_u32(&islands)),
            None => (back, street, span, gaps, stay_s, islands),
        };
        let (catches, st_bus) = demand_catches(&st_map, n, stops, bus_n, bus_pts);
        Ok(Service {
            plane,
            catches,
            st_bus,
            st_tram: tram_stops(&st_map, n, stops, &line_off, &kind, ups),
            back,
            on,
            kind,
            street,
            group: demand_groups(&st_map, n, complex),
            ups: demand_ups(&st_map, n, ups),
            way_back: demand_way_back(&st_map, n, way_back),
            passages: demand_passages(&st_map, passages),
            apart: demand_passages(&st_map, apart),
            st_x,
            st_y,
            st_map,
            line_off: d_off,
            stops: d_stops,
            stop_xy,
            times: d_times,
            tph,
            cars: cars.to_vec(),
            span,
            gaps,
            stay_s,
            islands,
            fold,
        })
    }
}

/// One flag per stop from a `NetIn` byte array, or none where it has another length or no item is flagged.
pub(crate) fn flags_for(flags: &[u8], n: usize) -> Vec<bool> {
    if flags.len() == n && flags.iter().any(|&f| f != 0) { flags.iter().map(|&f| f != 0).collect() } else { vec![] }
}

/// `span` if it is one per period and route node of `stops` stops, else empty (T-842); its shares
/// held to 0..1, its marks kept (`network::span_clamped`).
pub(crate) fn span_for(span: &[f32], stops: usize) -> Vec<f32> {
    if span.len() == PERIODS * 2 * stops && span.iter().any(|&v| v != 1.0) { span.iter().map(|&v| crate::demand::network::span_clamped(v)).collect() } else { vec![] }
}

/// T-4514: `gaps` if it is one per period and route node of `stops` stops with one past 1, else empty; each held to
/// 1 or more.
pub(crate) fn gaps_for(gaps: &[f32], stops: usize) -> Vec<f32> {
    if gaps.len() == PERIODS * 2 * stops && gaps.iter().any(|&v| v > 1.0) { gaps.iter().map(|&v| if v > 1.0 && v.is_finite() { v } else { 1.0 }).collect() } else { vec![] }
}

/// `stay_s` if it is one per period and route node of `stops` stops with one past 0, else empty; each held to 0 or more.
pub(crate) fn stay_for(stay_s: &[f32], stops: usize) -> Vec<f32> {
    if stay_s.len() == PERIODS * 2 * stops && stay_s.iter().any(|&v| v > 0.0) { stay_s.iter().map(|&v| if v > 0.0 && v.is_finite() { v } else { 0.0 }).collect() } else { vec![] }
}

/// T-3978: `islands` if it is one per route node of `stops` stops with one non-zero, else empty.
pub(crate) fn islands_for(islands: &[u32], stops: usize) -> Vec<u32> {
    if islands.len() == 2 * stops && islands.iter().any(|&v| v != 0) { islands.to_vec() } else { vec![] }
}

/// T-6632: `on` as `[u32; 2]` per line where any run carries on, else empty.
pub(crate) fn runs_on_for(on: &[u32], nl: usize) -> Vec<[u32; 2]> {
    if on.len() == 2 * nl && on.iter().any(|&v| v != u32::MAX) {
        on.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
    } else {
        vec![]
    }
}

/// Equal to the bit (T-124: a kept period must be exactly what a fresh solve would give).
pub(crate) fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

impl Service {
    /// Stations, lines, stops, cars and complexes equal: station access, subzones and the
    /// served pairs come out the same, since they never read run times or trains an hour.
    pub(crate) fn same_layout(&self, o: &Service) -> bool {
        self.plane == o.plane
            && same_bits(&self.st_x, &o.st_x)
            && same_bits(&self.st_y, &o.st_y)
            && self.st_map == o.st_map
            && self.line_off == o.line_off
            && self.stops == o.stops
            && same_bits(&self.stop_xy, &o.stop_xy)
            && same_bits(&self.cars, &o.cars)
            && self.group == o.group
            && self.ups == o.ups
            && self.way_back == o.way_back
            && self.passages == o.passages
            && self.apart == o.apart
            && self.catches == o.catches
            && self.st_bus == o.st_bus
            && self.st_tram == o.st_tram
            && self.back == o.back
            && self.on == o.on
            && self.kind == o.kind
            && self.street == o.street
            && self.islands == o.islands
            && match (&self.fold, &o.fold) {
                (None, None) => true,
                (Some(a), Some(b)) => a.same(b),
                _ => false,
            }
    }

    // T-4094: the page's arrays per route node are the snapshot's (real); the kernel's are the demand
    // network's. Identity with no fold.

    /// Route nodes as the page lays them out.
    pub(crate) fn real_rn(&self) -> usize {
        self.fold.as_ref().map_or(2 * self.stops.len(), |f| f.sizes().0)
    }
    pub(crate) fn out_load(&self, v: Vec<f32>) -> Vec<f32> {
        match &self.fold { Some(f) => f.out_load(&v), None => v }
    }
    pub(crate) fn out_split(&self, v: Vec<f32>) -> Vec<f32> {
        match &self.fold { Some(f) => f.out_split(&v), None => v }
    }
    pub(crate) fn out_loads3(&self, v: Vec<f32>) -> Vec<f32> {
        match &self.fold { Some(f) => f.out_loads3(&v), None => v }
    }
    pub(crate) fn out_pairs(&self, v: Vec<f32>, sel: &[u8]) -> Vec<f32> {
        match &self.fold { Some(f) => f.out_pairs_in(&v, sel), None => v }
    }
    pub(crate) fn out_copy(&self, v: Vec<u32>) -> Vec<u32> {
        match &self.fold { Some(f) => f.out_copy(&v), None => v }
    }
    /// Loads per route node of every population together, as a crowding round takes them.
    pub(crate) fn in_total<'a>(svc: &Option<Service>, v: &'a [f32]) -> std::borrow::Cow<'a, [f32]> {
        match svc.as_ref().and_then(|s| s.fold.as_ref()) { Some(f) => f.in_total(v).into(), None => v.into() }
    }
    pub(crate) fn in_hop(&self, v: &[f32]) -> Vec<f32> {
        match &self.fold { Some(f) => f.in_hop(v), None => v.to_vec() }
    }
    pub(crate) fn in_first(&self, v: &[f32]) -> Vec<f32> {
        match &self.fold { Some(f) if !v.is_empty() => f.in_first(v), _ => v.to_vec() }
    }
    pub(crate) fn in_any<'a>(&self, v: &'a [u8]) -> std::borrow::Cow<'a, [u8]> {
        match &self.fold { Some(f) if !v.is_empty() => f.in_any(v).into(), _ => v.into() }
    }
    pub(crate) fn in_pass(&self, off: &[u32], pass: &[u32]) -> (Vec<u32>, Vec<u32>) {
        match &self.fold { Some(f) if !pass.is_empty() => f.in_pass(off, pass), _ => (off.to_vec(), pass.to_vec()) }
    }
    /// T-124: the periods (bit q) whose inputs are the same in `o`: the same layout, and the run
    /// times and trains an hour of the period. A period reads no other period's.
    pub(crate) fn same_periods(&self, o: &Service) -> u32 {
        if !self.same_layout(o) {
            return 0;
        }
        let period_same = |q: usize| {
            self.tph.iter().zip(&o.tph).all(|(a, b)| a[q].to_bits() == b[q].to_bits())
                && self.line_off.windows(2).all(|w| {
                    let (a, n) = (w[0] as usize, (w[1] - w[0]) as usize);
                    [q, PERIODS + q].iter().all(|&r| same_bits(&self.times[TIMES_PER_STOP * a + r * n..TIMES_PER_STOP * a + (r + 1) * n], &o.times[TIMES_PER_STOP * a + r * n..TIMES_PER_STOP * a + (r + 1) * n]))
                })
        };
        let same: [bool; PERIODS] = std::array::from_fn(period_same);
        let nr = 2 * self.stops.len();
        // a period's span (T-842), gaps (T-4514) and extra stop times, each empty for `none` everywhere
        fn rows_same(a: &[f32], b: &[f32], none: f32, q: usize, nr: usize) -> bool {
            let at = |s: &[f32]| if s.is_empty() { None } else { Some(s[q * nr..(q + 1) * nr].to_vec()) };
            match (at(a), at(b)) {
                (None, None) => true,
                (Some(a), Some(b)) => same_bits(&a, &b),
                (Some(a), None) | (None, Some(a)) => a.iter().all(|&v| v == none),
            }
        }
        (0..PERIODS).filter(|&q| same[q] && rows_same(&self.span, &o.span, 1.0, q, nr) && rows_same(&self.gaps, &o.gaps, 1.0, q, nr) && rows_same(&self.stay_s, &o.stay_s, 0.0, q, nr)).fold(0, |m, q| m | 1 << q)
    }
}

/// T-3542: run times per stop in `Service::times`: two runs by five periods.
pub(crate) const TIMES_PER_STOP: usize = 2 * PERIODS;

/// T-3542: a snapshot's run times and trains an hour per period, from `times` and `tph` given per
/// period (10 a stop, 5 a line) or per row as before periods (6 a stop and 3 a line: high, medium,
/// low, spread over their periods by `PERIOD_ROW`); None for any other length. `line_off`: each
/// line's first stop, and the stop count last.
pub(crate) fn per_period(line_off: &[u32], times: &[f32], tph: &[f32]) -> Option<(Vec<f32>, Vec<[f32; PERIODS]>)> {
    let (nstops, nl) = (*line_off.last()? as usize, line_off.len() - 1);
    if times.len() == TIMES_PER_STOP * nstops && tph.len() == PERIODS * nl {
        return Some((times.to_vec(), tph.chunks_exact(PERIODS).map(|c| std::array::from_fn(|q| c[q])).collect()));
    }
    if times.len() != 6 * nstops || tph.len() != 3 * nl {
        return None;
    }
    let mut out = vec![0f32; TIMES_PER_STOP * nstops];
    for w in line_off.windows(2) {
        let (a, n) = (w[0] as usize, (w[1] - w[0]) as usize);
        for run in 0..2 {
            for q in 0..PERIODS {
                let (to, from) = (TIMES_PER_STOP * a + (run * PERIODS + q) * n, 6 * a + (run * 3 + PERIOD_ROW[q]) * n);
                out[to..to + n].copy_from_slice(&times[from..from + n]);
            }
        }
    }
    Some((out, tph.chunks_exact(3).map(|c| PERIOD_ROW.map(|r| c[r])).collect()))
}

/// T-3348: `Service::back` from the snapshot's reverse stops `back` (parallel to `stops`), as demand
/// stations; empty when it is not one per stop, names a station not in the list, or every reverse
/// stop merges with its listed stop.
pub(crate) fn demand_back(st_map: &[u32], stops: &[u32], back: &[u32]) -> Vec<u32> {
    if back.len() != stops.len() || back.iter().any(|&s| s as usize >= st_map.len()) {
        return vec![];
    }
    let out: Vec<u32> = back.iter().map(|&s| st_map[s as usize]).collect();
    if out.iter().zip(stops).all(|(&b, &s)| b == st_map[s as usize]) { vec![] } else { out }
}

/// Per merged station, whether only tram lines serve it (`Service::st_tram`); empty with no tram lines and no
/// BRT station. T-3378: a stop at a BRT station (`upgrades::BRT_STATION` in `ups`, per snapshot station) counts
/// as a tram line's, so a station of BRT stations alone takes a tram stop's slot.
pub(crate) fn tram_stops(st_map: &[u32], n: usize, stops: &[u32], line_off: &[u32], kind: &[LineKind], ups: &[u8]) -> Vec<bool> {
    let brt = |s: u32| ups.get(s as usize).is_some_and(|&u| u & crate::shared::BRT_STATION != 0);
    let nl = line_off.len().saturating_sub(1);
    if !kind.contains(&LineKind::Tram) && !stops.iter().any(|&s| brt(s)) {
        return vec![];
    }
    let (mut tram, mut other) = (vec![false; n], vec![false; n]);
    for l in 0..nl {
        let t = kind.get(l) == Some(&LineKind::Tram);
        for &s in &stops[line_off[l] as usize..line_off[l + 1] as usize] {
            let m = st_map[s as usize] as usize;
            if t || brt(s) { tram[m] = true } else { other[m] = true }
        }
    }
    (0..n).map(|s| tram[s] && !other[s]).collect()
}
