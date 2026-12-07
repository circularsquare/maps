//! Fixed border-commuter slice for cross-border job-magnet hubs (docs/demand-worldwide.md).
//!
//! Placed before Furness balancing in `bin/joint_gravity.rs` from `pipeline/net_commuting.json`:
//! - Feeder zones `g` in `from_country` within `cut_km` (150 km) of the hub packs are weighted by
//!   `o_g * f_home(d) * jobs_j` with no border factor (the published count is the count).
//! - Cumulative outflow from any feeder zone across all hub rows is capped at `max_feeder_share * o_g`
//!   (0.5 by default) via exact water-filling.
//! - Any 6 km home square with no slice pair >= `min_trips` returns its workers to `ob[g]` before
//!   balancing so worker conservation holds exactly.
//! - Sliced cross-country pack pairs emit a blended effective creation factor in `slice_named` so
//!   sandbox border multipliers (`market.national.named`) hold open borders near 1x instead of 20x
//!   while still scaling closed borders down to 0.
//! - An empty table (or a solve with no matching hub packs) returns immediately and changes no bit.

use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};

pub const DEFAULT_MAX_FEEDER_SHARE: f64 = 0.5;

#[derive(Clone, Debug)]
pub struct NetCommuteRow {
    pub hubs: Vec<String>,
    pub from_country: String,
    pub to_country: Option<String>,
    pub workers: f64,
    pub max_km: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct NetCommuting {
    pub max_feeder_share: f64,
    pub rows: Vec<NetCommuteRow>,
}

impl Default for NetCommuting {
    fn default() -> Self {
        Self { max_feeder_share: DEFAULT_MAX_FEEDER_SHARE, rows: vec![] }
    }
}

#[derive(Clone, Debug)]
pub struct SliceRowReport {
    pub key: String,
    pub target: f64,
    pub placed: f64,
    pub kept: f64,
    pub capped_zones: usize,
    pub active_zones: usize,
}

#[derive(Clone, Debug)]
pub struct SliceResult {
    /// Per global zone `g`: effective workers sent via border slice (after returning any workers
    /// whose 6 km home squares had no pair >= `min_trips`). Always in `[0, max_feeder_share * o_g]`.
    pub slice_out: Vec<f64>,
    /// Kept 6 km market-zone pairs `((mh, mw), trips)` with at least one non-fixed end.
    pub market_pairs: Vec<((u32, u32), f64)>,
    /// Pack-to-pack kept slice totals (`np * np`, row-major home * np + work), non-fixed pairs only.
    pub by_pack: Vec<f64>,
    /// Per pack: `(row_key, workers)` for every row touching this pack (recorded in `gravity.joint`).
    pub pack_rows: Vec<Vec<(String, f64)>>,
    /// Per-row diagnostics for logging and `--report`.
    pub reports: Vec<SliceRowReport>,
}

impl SliceResult {
    pub fn empty(nz: usize, np: usize) -> Self {
        Self {
            slice_out: vec![0.0; nz],
            market_pairs: vec![],
            by_pack: vec![0.0; np * np],
            pack_rows: vec![vec![]; np],
            reports: vec![],
        }
    }

    pub fn is_empty(&self) -> bool {
        self.reports.is_empty()
    }
}

/// Canonical row key: `"FROM->hub1+hub2"` (sorted hub pack ids).
pub fn row_key(row: &NetCommuteRow) -> String {
    let mut hubs = row.hubs.clone();
    hubs.sort();
    format!("{}->{}", row.from_country, hubs.join("+"))
}

/// Parse `pipeline/net_commuting.json` content.
pub fn parse_net_commuting(v: &Value) -> NetCommuting {
    let max_feeder_share = v["max_feeder_share"].as_f64().unwrap_or(DEFAULT_MAX_FEEDER_SHARE);
    assert!(
        max_feeder_share.is_finite() && max_feeder_share > 0.0 && max_feeder_share <= 1.0,
        "net_commuting max_feeder_share must be in (0, 1], got {max_feeder_share}"
    );
    let mut rows = vec![];
    for r in v["rows"].as_array().into_iter().flatten() {
        let hubs: Vec<String> = r["hubs"]
            .as_array()
            .expect("net_commuting row requires hubs array")
            .iter()
            .map(|h| h.as_str().expect("net_commuting hub id must be string").to_string())
            .collect();
        assert!(!hubs.is_empty(), "net_commuting row hubs must not be empty");
        let from_country = r["from_country"]
            .as_str()
            .expect("net_commuting row requires from_country")
            .to_uppercase();
        let to_country = r["to_country"].as_str().map(|s| s.to_uppercase());
        let workers = r["workers"].as_f64().expect("net_commuting row requires numeric workers");
        assert!(workers.is_finite() && workers >= 0.0, "net_commuting row workers must be >= 0, got {workers}");
        let max_km = r["max_km"].as_f64();
        if let Some(km) = max_km {
            assert!(km.is_finite() && km > 0.0, "net_commuting row max_km must be > 0, got {km}");
        }
        rows.push(NetCommuteRow { hubs, from_country, to_country, workers, max_km });
    }
    NetCommuting { max_feeder_share, rows }
}

/// Load `pipeline/net_commuting.json`; a missing file yields an empty table.
pub fn load_net_commuting(path: &str) -> NetCommuting {
    match std::fs::read_to_string(path) {
        Ok(text) => {
            let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
            parse_net_commuting(&v)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => NetCommuting::default(),
        Err(e) => panic!("{path}: {e}"),
    }
}

/// Exact water-filling: find `alpha >= 0` so `sum_g min(alpha * w_g, cap_rem[g]) = min(target, sum cap_rem[g])`.
/// Returns `(allocations sorted by zone index, capped_zone_count, placed_total)`.
pub fn water_fill(weights: &[(usize, f64)], cap_rem: &[f64], target: f64) -> (Vec<(usize, f64)>, usize, f64) {
    if target <= 0.0 || weights.is_empty() {
        return (vec![], 0, 0.0);
    }
    let mut items: Vec<(usize, f64, f64)> = weights
        .iter()
        .filter_map(|&(g, w)| {
            let c = cap_rem[g];
            (w > 0.0 && c > 0.0).then_some((g, w, c))
        })
        .collect();
    if items.is_empty() {
        return (vec![], 0, 0.0);
    }
    let total_cap: f64 = items.iter().map(|x| x.2).sum();
    if total_cap <= target {
        items.sort_by_key(|x| x.0);
        let n = items.len();
        let out = items.into_iter().map(|(g, _, c)| (g, c)).collect();
        return (out, n, total_cap);
    }
    // Sort by saturation threshold `cap / weight` ascending (zone index tie-break for determinism).
    items.sort_by(|a, b| (a.2 / a.1).total_cmp(&(b.2 / b.1)).then_with(|| a.0.cmp(&b.0)));
    let mut rem_target = target;
    let mut rem_w: f64 = items.iter().map(|x| x.1).sum();
    let mut capped = 0usize;
    let mut out = Vec::with_capacity(items.len());
    for &(g, w, c) in &items {
        if rem_w > 0.0 && rem_target <= (c / w) * rem_w {
            break;
        }
        out.push((g, c));
        rem_target -= c;
        rem_w -= w;
        capped += 1;
    }
    let alpha = if rem_w > 0.0 && rem_target > 0.0 { rem_target / rem_w } else { 0.0 };
    for &(g, w, c) in &items[capped..] {
        out.push((g, (alpha * w).min(c)));
    }
    out.sort_by_key(|x| x.0);
    let placed: f64 = out.iter().map(|x| x.1).sum();
    (out, capped, placed)
}

/// Effective blended creation factor for a sliced cross-country pack pair, written to
/// `market.national.named`. Balanced commuters were created at `base_factor` and slice commuters at
/// `1.0` (un-damped); `Borders::of` scales sandbox commutes by `min(k, 1 / f_eff)`, so opening a
/// border (`k >= 1`) holds slice-dominated pairs near `1x` instead of `1 / base_factor` (20x), while
/// closing a border (`k = 0`) still scales them to `0`.
pub fn blended_border_factor(t_bal: f64, base_factor: f64, t_slice: f64) -> Option<f64> {
    if t_slice <= 0.0 {
        return None;
    }
    let bal = t_bal.max(0.0);
    let total = bal + t_slice;
    let f = (bal * base_factor.clamp(0.0, 1.0) + t_slice) / total;
    Some(f.clamp(1e-6, 1.0))
}

/// Compute `market.national.named` overrides (`"pack_a|pack_b" -> f_eff`) for every cross-country
/// pack pair carrying positive border-slice flow.
pub fn slice_named_factors(
    pack_ids: &[String],
    pack_countries: &[String],
    by_pack_bal: &[f64],
    by_pack_slice: &[f64],
    base_factor: &dyn Fn(usize, usize) -> f64,
) -> BTreeMap<String, f64> {
    let np = pack_ids.len();
    let mut out = BTreeMap::new();
    for a in 0..np {
        for b in a + 1..np {
            if pack_countries[a] == pack_countries[b] {
                continue;
            }
            let t_slice = by_pack_slice[a * np + b] + by_pack_slice[b * np + a];
            if t_slice <= 0.0 {
                continue;
            }
            let t_bal = by_pack_bal[a * np + b] + by_pack_bal[b * np + a];
            if let Some(f) = blended_border_factor(t_bal, base_factor(a, b), t_slice) {
                let key = if pack_ids[a] < pack_ids[b] {
                    format!("{}|{}", pack_ids[a], pack_ids[b])
                } else {
                    format!("{}|{}", pack_ids[b], pack_ids[a])
                };
                out.insert(key, f);
            }
        }
    }
    out
}

/// Inputs to `place_border_slices`, borrowed from `joint_gravity`'s loaded pack arrays.
pub struct SliceInput<'a> {
    pub pack_ids: &'a [String],
    pub pack_countries: &'a [String],
    pub pack_ranges: &'a [(usize, usize)],
    pub pack_fixed: &'a [bool],
    pub px: &'a [f64],
    pub py: &'a [f64],
    pub o: &'a [f64],
    /// Workers remaining per zone after `long_share` add-back (upper bound so `ob` stays >= 0).
    pub ob_avail: &'a [f64],
    pub jobs: &'a [f64],
    pub cross_tab: &'a [Vec<f32>],
    pub step: f64,
    pub cut_km: f64,
    /// Per global zone: `(market_zone_id, share)` for homes and jobs.
    pub hsplit: &'a [Vec<(u32, f64)>],
    pub wsplit: &'a [Vec<(u32, f64)>],
    /// Pack index of each market zone `mz`.
    pub mz_pack: &'a [usize],
    pub min_trips: f64,
}

/// Place all applicable border-commuter slice rows from `net`.
///
/// `each_hub_zone(feeder_zone, hub_pack, cut_km, &mut |hub_zone, d2|)` yields every zone `h` in
/// `hub_pack` within `cut_km` of `feeder_zone` along with squared distance `d2` (m^2).
pub fn place_border_slices(
    net: &NetCommuting,
    inp: &SliceInput<'_>,
    each_hub_zone: &dyn Fn(usize, usize, f64, &mut dyn FnMut(usize, f64)),
) -> SliceResult {
    let nz = inp.o.len();
    let np = inp.pack_ids.len();
    if net.rows.is_empty() || np == 0 || nz == 0 {
        return SliceResult::empty(nz, np);
    }

    let mut cum_out = vec![0.0f64; nz];
    let mut cap_rem = vec![0.0f64; nz];
    // Raw zone-to-zone slice flows across all rows: (row_idx, feeder_g, hub_h, trips).
    let mut raw_flows: Vec<(usize, usize, usize, f64)> = vec![];
    let mut reports: Vec<SliceRowReport> = vec![];
    let mut pack_rows: Vec<Vec<(String, f64)>> = vec![vec![]; np];

    for row in &net.rows {
        let hub_pis: Vec<usize> = (0..np)
            .filter(|&pi| row.hubs.iter().any(|h| h == &inp.pack_ids[pi]))
            .collect();
        if hub_pis.is_empty() {
            continue;
        }
        // Validate every loaded hub pack's country against the table before placing anything.
        if let Some(ref tc) = row.to_country {
            assert!(
                tc != &row.from_country,
                "net_commuting row {}: from_country and to_country are both {tc}",
                row_key(row)
            );
            for &hp in &hub_pis {
                assert_eq!(
                    inp.pack_countries[hp], *tc,
                    "net_commuting row {}: pack {} has country {}, expected {tc}",
                    row_key(row),
                    inp.pack_ids[hp],
                    inp.pack_countries[hp]
                );
            }
        }
        for &hp in &hub_pis {
            assert_ne!(
                inp.pack_countries[hp], row.from_country,
                "net_commuting row {}: hub pack {} is in from_country {}",
                row_key(row),
                inp.pack_ids[hp],
                row.from_country
            );
        }
        let feeder_pis: Vec<usize> = (0..np)
            .filter(|&pi| inp.pack_countries[pi] == row.from_country && !hub_pis.contains(&pi))
            .collect();
        // Record the row on every solved hub and every solved feeder-country pack that loaded it,
        // even when workers == 0 or no feeders/flows remain, so seam_record never leaves them stale.
        let key = row_key(row);
        for &pi in hub_pis.iter().chain(feeder_pis.iter()) {
            if !inp.pack_fixed[pi] {
                pack_rows[pi].push((key.clone(), row.workers));
            }
        }
        if row.workers <= 0.0 || feeder_pis.is_empty() {
            continue;
        }

        let row_cut_km = row.max_km.unwrap_or(inp.cut_km).min(inp.cut_km);
        let row_cut2 = (row_cut_km * 1000.0).powi(2);

        let mut weights: Vec<(usize, f64)> = vec![];
        let mut targets: HashMap<usize, (f64, Vec<(usize, f64)>)> = HashMap::new();
        for &fp in &feeder_pis {
            let (off, n) = inp.pack_ranges[fp];
            let tab = &inp.cross_tab[fp];
            for g in off..off + n {
                let rem = (net.max_feeder_share * inp.o[g] - cum_out[g])
                    .min(inp.ob_avail[g] - cum_out[g])
                    .max(0.0);
                cap_rem[g] = rem;
                if inp.o[g] <= 0.0 || rem <= 0.0 {
                    continue;
                }
                let mut sum_w = 0.0;
                let mut hs: Vec<(usize, f64)> = vec![];
                for &hp in &hub_pis {
                    each_hub_zone(g, hp, row_cut_km, &mut |h, d2| {
                        if d2 > row_cut2 || inp.jobs[h] <= 0.0 {
                            return;
                        }
                        let idx = ((d2.sqrt() / 1000.0 / inp.step) as usize).min(tab.len() - 1);
                        let w = tab[idx] as f64 * inp.jobs[h];
                        if w > 0.0 {
                            sum_w += w;
                            hs.push((h, w));
                        }
                    });
                }
                if sum_w > 0.0 {
                    weights.push((g, inp.o[g] * sum_w));
                    targets.insert(g, (sum_w, hs));
                }
            }
        }

        let active_zones = weights.len();
        let (alloc, capped_zones, placed) = water_fill(&weights, &cap_rem, row.workers);
        let ridx = reports.len();
        for (g, sent) in alloc {
            if sent <= 0.0 {
                continue;
            }
            cum_out[g] += sent;
            let (sum_w, hs) = &targets[&g];
            for &(h, w) in hs {
                let t = sent * (w / sum_w);
                if t > 0.0 {
                    raw_flows.push((ridx, g, h, t));
                }
            }
        }
        reports.push(SliceRowReport {
            key,
            target: row.workers,
            placed,
            kept: 0.0,
            capped_zones,
            active_zones,
        });
    }

    for rows in &mut pack_rows {
        rows.sort_by(|a, b| a.0.cmp(&b.0));
    }

    if reports.is_empty() {
        let mut res = SliceResult::empty(nz, np);
        res.pack_rows = pack_rows;
        return res;
    }

    // Spread all zone-to-zone slice flows to 6 km market zones first (including fixed-fixed pairs so
    // both hub solves and feeder solves agree on the exact same kept 6 km home squares).
    let mut mz_flows: HashMap<(u32, u32), f64> = HashMap::new();
    let mut row_mz_flows: Vec<HashMap<(u32, u32), f64>> = vec![HashMap::new(); reports.len()];
    for &(ridx, g, h, t) in &raw_flows {
        for &(mh, sh) in &inp.hsplit[g] {
            for &(mw, sw) in &inp.wsplit[h] {
                let v = t * sh * sw;
                if v > 0.0 {
                    *mz_flows.entry((mh, mw)).or_default() += v;
                    *row_mz_flows[ridx].entry((mh, mw)).or_default() += v;
                }
            }
        }
    }

    // Identify 6 km home squares that have at least one kept pair >= min_trips. Any home square with
    // no kept pair returns its slice workers to ob[g] so worker conservation (I2) holds strictly.
    let mut home_all: HashMap<u32, f64> = HashMap::new();
    let mut home_kept: HashMap<u32, f64> = HashMap::new();
    for (&(mh, _), &t) in &mz_flows {
        *home_all.entry(mh).or_default() += t;
        if t >= inp.min_trips {
            *home_kept.entry(mh).or_default() += t;
        }
    }
    let kept_mh: HashSet<u32> = home_kept.keys().copied().collect();

    let mut slice_out = vec![0.0f64; nz];
    for g in 0..nz {
        if cum_out[g] <= 0.0 {
            continue;
        }
        let kept_share: f64 = inp.hsplit[g]
            .iter()
            .filter(|(mh, _)| kept_mh.contains(mh))
            .map(|(_, sh)| *sh)
            .sum();
        slice_out[g] = (cum_out[g] * kept_share).min(cum_out[g]);
    }

    // Keep pairs >= min_trips, redistributing dropped sub-min pairs onto each kept home square's
    // kept pairs in proportion; then filter to pairs with at least one non-fixed end.
    let mut market_pairs: Vec<((u32, u32), f64)> = vec![];
    let mut by_pack = vec![0.0f64; np * np];
    for (ridx, rmap) in row_mz_flows.iter().enumerate() {
        let mut rkept = 0.0;
        for (&(mh, _), &t) in rmap {
            if kept_mh.contains(&mh) {
                rkept += t;
            }
        }
        reports[ridx].kept = rkept;
    }
    for ((mh, mw), t) in mz_flows {
        if t < inp.min_trips {
            continue;
        }
        let scaled = t * home_all[&mh] / home_kept[&mh];
        let pa = inp.mz_pack[mh as usize];
        let pb = inp.mz_pack[mw as usize];
        if inp.pack_fixed[pa] && inp.pack_fixed[pb] {
            continue;
        }
        by_pack[pa * np + pb] += scaled;
        market_pairs.push(((mh, mw), scaled));
    }
    market_pairs.sort_by(|a, b| a.0.cmp(&b.0));

    SliceResult { slice_out, market_pairs, by_pack, pack_rows, reports }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn exp_tab(nsteps: usize, step: f64, scale_km: f64) -> Vec<f32> {
        (0..nsteps).map(|k| (-(k as f64 * step) / scale_km).exp() as f32).collect()
    }

    fn make_two_pack_input<'a>(
        pack_ids: &'a [String],
        pack_countries: &'a [String],
        pack_ranges: &'a [(usize, usize)],
        pack_fixed: &'a [bool],
        px: &'a [f64],
        py: &'a [f64],
        o: &'a [f64],
        ob_avail: &'a [f64],
        jobs: &'a [f64],
        cross_tab: &'a [Vec<f32>],
        hsplit: &'a [Vec<(u32, f64)>],
        wsplit: &'a [Vec<(u32, f64)>],
        mz_pack: &'a [usize],
        min_trips: f64,
    ) -> SliceInput<'a> {
        SliceInput {
            pack_ids,
            pack_countries,
            pack_ranges,
            pack_fixed,
            px,
            py,
            o,
            ob_avail,
            jobs,
            cross_tab,
            step: 0.01,
            cut_km: 150.0,
            hsplit,
            wsplit,
            mz_pack,
            min_trips,
        }
    }

    /// (a) Empty table produces zero shift and leaves ob/db/kappa bit-identical.
    #[test]
    fn empty_table_is_bit_identical() {
        let net = parse_net_commuting(&json!({"max_feeder_share": 0.5, "rows": []}));
        let pack_ids = vec!["mol".into(), "lum".into()];
        let pack_countries = vec!["FR".into(), "LU".into()];
        let pack_ranges = vec![(0, 2), (2, 2)];
        let pack_fixed = vec![false, false];
        let px = vec![0.0, 5_000.0, 20_000.0, 25_000.0];
        let py = vec![0.0; 4];
        let o = vec![50_000.0, 40_000.0, 30_000.0, 30_000.0];
        let ob_before = vec![49_500.0, 39_600.0, 29_700.0, 29_700.0];
        let jobs = o.clone();
        let tabs = vec![exp_tab(16000, 0.01, 20.0); 2];
        let hsplit: Vec<Vec<(u32, f64)>> = (0..4).map(|g| vec![(g as u32, 1.0)]).collect();
        let wsplit = hsplit.clone();
        let mz_pack = vec![0, 0, 1, 1];
        let inp = make_two_pack_input(
            &pack_ids, &pack_countries, &pack_ranges, &pack_fixed,
            &px, &py, &o, &ob_before, &jobs, &tabs, &hsplit, &wsplit, &mz_pack, 1.0,
        );
        let res = place_border_slices(&net, &inp, &|g, hp, _, f| {
            let (off, n) = pack_ranges[hp];
            for h in off..off + n {
                let d2 = (px[h] - px[g]).powi(2) + (py[h] - py[g]).powi(2);
                f(h, d2);
            }
        });
        assert!(res.is_empty());
        assert!(res.market_pairs.is_empty());
        assert!(res.slice_out.iter().all(|&x| x.to_bits() == 0.0f64.to_bits()));
        let mut ob_after = ob_before.clone();
        for g in 0..4 {
            ob_after[g] -= res.slice_out[g];
            assert_eq!(ob_after[g].to_bits(), ob_before[g].to_bits());
        }
        let named = slice_named_factors(&pack_ids, &pack_countries, &[0.0, 500.0, 500.0, 0.0], &res.by_pack, &|_, _| 0.05);
        assert!(named.is_empty());
    }

    /// (b) Synthetic hub inflow hits target net count cleanly and conserves workers (including
    /// returning sub-min_trips dropped 6 km home squares to ob[g]).
    #[test]
    fn synthetic_hub_inflow_hits_target_and_conserves_workers() {
        let net = parse_net_commuting(&json!({
            "max_feeder_share": 0.5,
            "rows": [{"hubs": ["lum"], "from_country": "FR", "to_country": "LU", "workers": 10_000.0}]
        }));
        let pack_ids = vec!["mol".into(), "lum".into()];
        let pack_countries = vec!["FR".into(), "LU".into()];
        let pack_ranges = vec![(0, 3), (3, 2)];
        let pack_fixed = vec![false, false];
        // Zone 2 is tiny (1 worker) and far (140 km) so its pair falls below min_trips = 1.0
        let px = vec![0.0, 10_000.0, -120_000.0, 20_000.0, 25_000.0];
        let py = vec![0.0; 5];
        let o = vec![30_000.0, 20_000.0, 1.0, 25_000.0, 25_000.0];
        let ob_avail: Vec<f64> = o.iter().map(|&v| v * 0.99).collect();
        let jobs = vec![30_000.0, 20_000.0, 1.0, 30_000.0, 20_000.0];
        let tabs = vec![exp_tab(16000, 0.01, 20.0); 2];
        let hsplit: Vec<Vec<(u32, f64)>> = (0..5).map(|g| vec![(g as u32, 1.0)]).collect();
        let wsplit = hsplit.clone();
        let mz_pack = vec![0, 0, 0, 1, 1];
        let inp = make_two_pack_input(
            &pack_ids, &pack_countries, &pack_ranges, &pack_fixed,
            &px, &py, &o, &ob_avail, &jobs, &tabs, &hsplit, &wsplit, &mz_pack, 1.0,
        );
        let res = place_border_slices(&net, &inp, &|g, hp, _, f| {
            let (off, n) = pack_ranges[hp];
            for h in off..off + n {
                let d2 = (px[h] - px[g]).powi(2) + (py[h] - py[g]).powi(2);
                f(h, d2);
            }
        });
        assert_eq!(res.reports.len(), 1);
        assert!((res.reports[0].placed - 10_000.0).abs() < 1e-6);
        // Kept market pairs sum equals effective slice_out sum to machine precision (I2).
        let market_sum: f64 = res.market_pairs.iter().map(|x| x.1).sum();
        let out_sum: f64 = res.slice_out.iter().sum();
        assert!((market_sum - out_sum).abs() < 1e-9, "market {market_sum} vs slice_out {out_sum}");
        assert!((res.by_pack[0 * 2 + 1] - market_sum).abs() < 1e-9);
        // Tiny far zone 2 had sub-min pair -> returned to ob[2], so slice_out[2] == 0.
        assert_eq!(res.slice_out[2], 0.0);
        // Hub zones send zero slice out.
        assert_eq!(res.slice_out[3], 0.0);
        assert_eq!(res.slice_out[4], 0.0);
        // Every feeder zone obeys <= 0.5 * o[g] and ob[g] >= 0.
        for g in 0..3 {
            assert!(res.slice_out[g] <= 0.5 * o[g] + 1e-9);
            assert!(ob_avail[g] - res.slice_out[g] >= 0.0);
        }
        // Target inflow hit cleanly (within the tiny dropped zone's <0.01 commuters).
        assert!((market_sum - 10_000.0).abs() < 1.0);
    }

    /// (c) Cumulative 0.5 * o_g feeder cap holds across 2 hubs sharing a feeder zone.
    #[test]
    fn cumulative_half_cap_holds_across_two_hubs_sharing_feeder() {
        let net = parse_net_commuting(&json!({
            "max_feeder_share": 0.5,
            "rows": [
                {"hubs": ["gee"], "from_country": "FR", "to_country": "CH", "workers": 8_000.0},
                {"hubs": ["vux"], "from_country": "FR", "to_country": "CH", "workers": 8_000.0}
            ]
        }));
        let pack_ids = vec!["ain".into(), "gee".into(), "vux".into()];
        let pack_countries = vec!["FR".into(), "CH".into(), "CH".into()];
        let pack_ranges = vec![(0, 2), (2, 1), (3, 1)];
        let pack_fixed = vec![false, false, false];
        // Feeder zone 0 sits right between both hubs (5 km from each) with o = 10,000 (cap = 5,000).
        // Feeder zone 1 sits further away (30 km) with o = 40,000 (cap = 20,000) to absorb water-fill.
        let px = vec![0.0, -30_000.0, 5_000.0, -5_000.0];
        let py = vec![0.0; 4];
        let o = vec![10_000.0, 40_000.0, 20_000.0, 20_000.0];
        let ob_avail: Vec<f64> = o.iter().map(|&v| v * 0.99).collect();
        let jobs = o.clone();
        let tabs = vec![exp_tab(16000, 0.01, 15.0); 3];
        let hsplit: Vec<Vec<(u32, f64)>> = (0..4).map(|g| vec![(g as u32, 1.0)]).collect();
        let wsplit = hsplit.clone();
        let mz_pack = vec![0, 0, 1, 2];
        let inp = make_two_pack_input(
            &pack_ids, &pack_countries, &pack_ranges, &pack_fixed,
            &px, &py, &o, &ob_avail, &jobs, &tabs, &hsplit, &wsplit, &mz_pack, 1.0,
        );
        let res = place_border_slices(&net, &inp, &|g, hp, _, f| {
            let (off, n) = pack_ranges[hp];
            for h in off..off + n {
                let d2 = (px[h] - px[g]).powi(2) + (py[h] - py[g]).powi(2);
                f(h, d2);
            }
        });
        assert_eq!(res.reports.len(), 2);
        // Both hubs hit their exact 8,000 targets (total 16,000) via water-filling onto zone 1.
        assert!((res.reports[0].placed - 8_000.0).abs() < 1e-6);
        assert!((res.reports[1].placed - 8_000.0).abs() < 1e-6);
        assert!((res.by_pack[0 * 3 + 1] - 8_000.0).abs() < 1e-6);
        assert!((res.by_pack[0 * 3 + 2] - 8_000.0).abs() < 1e-6);
        // Zone 0 is strictly capped at 0.5 * o[0] = 5,000 across BOTH hubs combined!
        assert!(
            res.slice_out[0] <= 0.5 * o[0] + 1e-9,
            "zone 0 exceeded 0.5*o_g cap: {} > {}",
            res.slice_out[0],
            0.5 * o[0]
        );
        assert!((res.slice_out[0] - 5_000.0).abs() < 1e-6, "zone 0 should saturate at 5,000, got {}", res.slice_out[0]);
        assert!((res.slice_out[1] - 11_000.0).abs() < 1e-6, "zone 1 should take remaining 11,000, got {}", res.slice_out[1]);
        assert!(res.slice_out[1] <= 0.5 * o[1] + 1e-9);
    }

    /// (d) Sandbox 20x national multiplier guard holds via `market.national.named` + `Borders::of`.
    #[test]
    fn named_sandbox_20x_multiplier_guard_holds() {
        let pack_ids = vec!["mol".into(), "lum".into(), "nan".into()];
        let pack_countries = vec!["FR".into(), "LU".into(), "FR".into()];
        // mol <-> lum has 3,000 balanced (at 0.05) + 120,000 slice (at 1.0); nan <-> lum has 200 balanced + 0 slice.
        let by_pack_bal = vec![
            0.0, 2_000.0, 5_000.0,
            1_000.0, 0.0, 100.0,
            5_000.0, 100.0, 0.0,
        ];
        let by_pack_slice = vec![
            0.0, 120_000.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ];
        let named = slice_named_factors(&pack_ids, &pack_countries, &by_pack_bal, &by_pack_slice, &|_, _| 0.05);
        assert_eq!(named.len(), 1);
        let f_eff = named["lum|mol"];
        assert!(f_eff > 0.95 && f_eff <= 1.0, "expected f_eff near 1.0, got {f_eff}");
        assert!(!named.contains_key("lum|nan"), "unsliced pair must not get a named override");

        // Apply the exact sandbox multiplier rule from intercity/borders.rs (`r.k.min(1.0 / f)`):
        // open border (k = 1e6, kc = 1 / 0.05 = 20.0):
        let sandbox_mult = |k: f64, kc: f64, pair: &str| -> f64 {
            match named.get(pair) {
                Some(&f) if f > 0.0 => k.min(1.0 / f),
                _ => kc,
            }
        };
        let mult_sliced = sandbox_mult(1e6, 20.0, "lum|mol");
        let mult_unsliced = sandbox_mult(1e6, 20.0, "lum|nan");
        assert!(mult_sliced < 1.05 && mult_sliced >= 1.0, "sliced pair must stay near 1x on open border, got {mult_sliced}");
        assert_eq!(mult_unsliced, 20.0, "unsliced pair keeps normal 1/0.05 = 20x");
        // Verify total commutes on open border do NOT explode 20x (stays near 123k, not 2.46M).
        let open_total = (3_000.0 + 120_000.0) * mult_sliced;
        assert!(open_total < 130_000.0, "open border total exploded: {open_total}");
        // Closing the border (k = 0) scales sliced commutes down to 0.
        assert_eq!(sandbox_mult(0.0, 0.0, "lum|mol"), 0.0);
        // Halving the border (k = 0.5) scales sliced commutes to 0.5x.
        assert_eq!(sandbox_mult(0.5, 0.5, "lum|mol"), 0.5);
    }

    /// (e) US, CA, MX, JP and all non-hub packs are 100% bit-identical even when EU hub rows exist.
    #[test]
    fn us_and_non_hub_packs_unchanged() {
        let net = parse_net_commuting(&json!({
            "max_feeder_share": 0.5,
            "rows": [
                {"hubs": ["lum"], "from_country": "FR", "to_country": "LU", "workers": 120_000.0},
                {"hubs": ["hon"], "from_country": "CN", "to_country": "HK", "workers": 25_300.0}
            ]
        }));
        let pack_ids = vec!["nyc".into(), "tor".into(), "tij".into(), "tok".into()];
        let pack_countries = vec!["US".into(), "CA".into(), "MX".into(), "JP".into()];
        let pack_ranges = vec![(0, 1), (1, 1), (2, 1), (3, 1)];
        let pack_fixed = vec![false; 4];
        let px = vec![0.0, 10_000.0, 20_000.0, 30_000.0];
        let py = vec![0.0; 4];
        let o = vec![100_000.0; 4];
        let ob_avail = vec![99_000.0; 4];
        let jobs = o.clone();
        let tabs = vec![exp_tab(16000, 0.01, 20.0); 4];
        let hsplit: Vec<Vec<(u32, f64)>> = (0..4).map(|g| vec![(g as u32, 1.0)]).collect();
        let wsplit = hsplit.clone();
        let mz_pack = vec![0, 1, 2, 3];
        let inp = make_two_pack_input(
            &pack_ids, &pack_countries, &pack_ranges, &pack_fixed,
            &px, &py, &o, &ob_avail, &jobs, &tabs, &hsplit, &wsplit, &mz_pack, 1.0,
        );
        let res = place_border_slices(&net, &inp, &|g, hp, _, f| {
            let (off, n) = pack_ranges[hp];
            for h in off..off + n {
                let d2 = (px[h] - px[g]).powi(2) + (py[h] - py[g]).powi(2);
                f(h, d2);
            }
        });
        assert!(res.is_empty());
        assert!(res.market_pairs.is_empty());
        assert!(res.slice_out.iter().all(|&x| x.to_bits() == 0.0f64.to_bits()));
        assert!(res.by_pack.iter().all(|&x| x.to_bits() == 0.0f64.to_bits()));
    }

    #[test]
    #[should_panic(expected = "expected LU")]
    fn country_mismatch_panics() {
        let net = parse_net_commuting(&json!({
            "max_feeder_share": 0.5,
            "rows": [{"hubs": ["lum"], "from_country": "FR", "to_country": "LU", "workers": 10_000.0}]
        }));
        let pack_ids = vec!["mol".into(), "lum".into()];
        let pack_countries = vec!["FR".into(), "DE".into()]; // wrong country for lum!
        let pack_ranges = vec![(0, 1), (1, 1)];
        let pack_fixed = vec![false, false];
        let px = vec![0.0, 10_000.0];
        let py = vec![0.0, 0.0];
        let o = vec![50_000.0, 50_000.0];
        let ob_avail = o.clone();
        let jobs = o.clone();
        let tabs = vec![exp_tab(16000, 0.01, 20.0); 2];
        let hsplit = vec![vec![(0, 1.0)], vec![(1, 1.0)]];
        let wsplit = hsplit.clone();
        let mz_pack = vec![0, 1];
        let inp = make_two_pack_input(
            &pack_ids, &pack_countries, &pack_ranges, &pack_fixed,
            &px, &py, &o, &ob_avail, &jobs, &tabs, &hsplit, &wsplit, &mz_pack, 1.0,
        );
        let _ = place_border_slices(&net, &inp, &|_, _, _, _| {});
    }

    /// Every solved pack in `from_country` that loaded the hub records `pack_rows` even with zero
    /// kept flows, and solved hubs record `pack_rows` even when `workers == 0` or no feeders load.
    #[test]
    fn pack_rows_recorded_for_zero_flow_feeders_and_zero_worker_hubs() {
        let net = parse_net_commuting(&json!({
            "max_feeder_share": 0.5,
            "rows": [
                {"hubs": ["lum"], "from_country": "FR", "to_country": "LU", "workers": 10_000.0},
                {"hubs": ["lum"], "from_country": "BE", "to_country": "LU", "workers": 0.0}
            ]
        }));
        // Feeder pack "far" is in FR (>150 km from lum -> 0 flows), hub "lum" is fixed in FR unit.
        let pack_ids = vec!["far".into(), "lum".into()];
        let pack_countries = vec!["FR".into(), "LU".into()];
        let pack_ranges = vec![(0, 1), (1, 1)];
        let pack_fixed = vec![false, true];
        let px = vec![0.0, 200_000.0];
        let py = vec![0.0, 0.0];
        let o = vec![50_000.0, 50_000.0];
        let ob_avail = o.clone();
        let jobs = o.clone();
        let tabs = vec![exp_tab(16000, 0.01, 20.0); 2];
        let hsplit = vec![vec![(0, 1.0)], vec![(1, 1.0)]];
        let wsplit = hsplit.clone();
        let mz_pack = vec![0, 1];
        let inp = make_two_pack_input(
            &pack_ids, &pack_countries, &pack_ranges, &pack_fixed,
            &px, &py, &o, &ob_avail, &jobs, &tabs, &hsplit, &wsplit, &mz_pack, 1.0,
        );
        let res = place_border_slices(&net, &inp, &|_, _, _, _| {});
        assert_eq!(res.pack_rows[0], vec![("FR->lum".into(), 10_000.0)]);
        assert!(res.pack_rows[1].is_empty(), "fixed hub should not record pack_rows");

        // Hub-only solve with no FR/BE feeders loaded still records both rows on solved hub "lum".
        let hub_ids = vec!["lum".into()];
        let hub_cc = vec!["LU".into()];
        let hub_ranges = vec![(0, 1)];
        let hub_fixed = vec![false];
        let h_px = vec![0.0];
        let h_py = vec![0.0];
        let h_o = vec![50_000.0];
        let h_tabs = vec![exp_tab(16000, 0.01, 20.0)];
        let h_split = vec![vec![(0, 1.0)]];
        let h_mz = vec![0];
        let hub_inp = make_two_pack_input(
            &hub_ids, &hub_cc, &hub_ranges, &hub_fixed,
            &h_px, &h_py, &h_o, &h_o, &h_o, &h_tabs, &h_split, &h_split, &h_mz, 1.0,
        );
        let hres = place_border_slices(&net, &hub_inp, &|_, _, _, _| {});
        assert!(hres.is_empty());
        assert_eq!(
            hres.pack_rows[0],
            vec![("BE->lum".into(), 0.0), ("FR->lum".into(), 10_000.0)]
        );
    }

    #[test]
    fn shipped_net_commuting_json_parses_cleanly() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../pipeline/net_commuting.json");
        let net = load_net_commuting(path);
        assert!(net.max_feeder_share > 0.0 && net.max_feeder_share <= 1.0);
        assert!(!net.rows.is_empty(), "shipped net_commuting.json should have populated rows");
        let mut keys = HashSet::new();
        for row in &net.rows {
            assert!(!row.hubs.is_empty());
            assert_eq!(row.from_country.len(), 2);
            let tc = row.to_country.as_deref().expect("shipped row should specify to_country");
            assert_eq!(tc.len(), 2);
            assert_ne!(tc, row.from_country);
            assert_ne!(tc, "MC", "Monaco stays inside Nice");
            assert!(row.workers > 0.0);
            assert!(keys.insert(row_key(row)), "duplicate row key {}", row_key(row));
        }
    }
}
