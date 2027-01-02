//! City pack format 1 (notes/T-004.md): a JSON header plus little-endian arrays back to back,
//! per cell and per 2 km gravity zone. The reader takes the arrays it knows and ignores the rest.

use serde_json::{json, Value};

use super::trip::ATTRACTION_REACH_M;

pub const FORMAT: u64 = 1;

pub struct City {
    pub name: String,
    pub h3: Vec<u64>,
    /// Cell centre, metres east / north of the pack origin.
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    /// The home-end and work-end weights of local commuting. From a pack with `commute_home`
    /// and `commute_work` (T-042: residents and jobs less those working from home) they are
    /// those arrays; otherwise the pack's `pop` and `jobs`. The gravity balances on them.
    pub pop: Vec<f32>,
    pub jobs: Vec<f32>,
    /// First-level region of each cell (a US state; elsewhere admin-1), an index into the
    /// header's `regions` list (T-162). Empty if the pack has none: one region.
    pub region: Vec<u8>,
    /// The zone gravity solved by the pipeline; None if the pack has none (then the kernel
    /// solves it, which is what the pipeline itself does).
    pub gravity: Option<PackGravity>,
    /// The attractions with a cell of their own: the last cells, in this order (`add_attractions`).
    pub attractions: Vec<Attraction>,
}

/// An attraction's own cell.
pub struct Attraction {
    /// Its index in the list given.
    pub i: u32,
    /// The pack's own cell nearest to it.
    pub near: u32,
    /// Visitors a year.
    pub visitors: f32,
}

impl City {
    /// Every cell, the attractions' included.
    pub fn len(&self) -> usize {
        self.x.len()
    }
    /// The pack's own cells: 0..this.
    pub fn real_cells(&self) -> usize {
        self.len() - self.attractions.len()
    }
    /// The pack's own cell nearest (x, y) within `reach` metres.
    pub fn nearest_within(&self, x: f32, y: f32, reach: f32) -> Option<usize> {
        let mut best = (reach * reach, None);
        for c in 0..self.real_cells() {
            let d2 = (self.x[c] - x).powi(2) + (self.y[c] - y).powi(2);
            if d2 <= best.0 {
                best = (d2, Some(c));
            }
        }
        best.1
    }
    /// Give each attraction within `ATTRACTION_REACH_M` of a cell one of its own, with no homes or jobs: `a` is
    /// (x, y, visitors a year) triples in the pack's frame. Every opening of a pack must be given the same list,
    /// or its cell numbers differ between workers.
    pub fn add_attractions(&mut self, a: &[f32]) {
        let span = |v: &[f32]| v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        let ((x0, x1), (y0, y1)) = (span(&self.x), span(&self.y));
        let r = ATTRACTION_REACH_M;
        for (i, t) in a.chunks_exact(3).enumerate() {
            let (x, y, visitors) = (t[0], t[1], t[2]);
            if !(visitors > 0.0) || x < x0 - r || x > x1 + r || y < y0 - r || y > y1 + r {
                continue;
            }
            if let Some(near) = self.nearest_within(x, y, r) {
                // together, as `real_cells` is the difference of the two counts
                self.attractions.push(Attraction { i: i as u32, near: near as u32, visitors });
                self.x.push(x);
                self.y.push(y);
                self.pop.push(0.0);
                self.jobs.push(0.0);
            }
        }
        let mut h3 = std::mem::take(&mut self.h3);
        self.near_too(&mut h3);
        self.h3 = h3;
        let mut region = std::mem::take(&mut self.region);
        if !region.is_empty() {
            self.near_too(&mut region);
        }
        self.region = region;
    }
    /// Takes out the attraction at cell `c`: nobody visits it.
    pub(crate) fn drop_attraction(&mut self, c: usize) {
        self.attractions.remove(c - self.real_cells());
        for v in [&mut self.x, &mut self.y, &mut self.pop, &mut self.jobs] {
            v.remove(c);
        }
        self.h3.remove(c);
        if !self.region.is_empty() {
            self.region.remove(c);
        }
    }
    /// A value per cell of the pack's own, carried on to the attractions' cells: each its nearest cell's.
    pub fn near_too<T: Copy>(&self, v: &mut Vec<T>) {
        v.extend(self.attractions.iter().map(|a| v[a.near as usize]).collect::<Vec<T>>());
    }
    /// `cell_weights` of the pack this city was read from, 0 at the attractions' cells.
    pub(crate) fn weights(&self, header: &str, bin: &[u8], name: &str) -> Result<Option<Vec<f32>>, String> {
        let mut v = cell_weights(header, bin, name, self.real_cells())?;
        if let Some(v) = &mut v {
            v.resize(self.len(), 0.0);
        }
        Ok(v)
    }
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }
    pub fn totals(&self) -> (f64, f64) {
        let p = self.pop.iter().map(|&v| v as f64).sum();
        let j = self.jobs.iter().map(|&v| v as f64).sum();
        (p, j)
    }
    /// The cells `keep` (indices), named "t", with no regions and no gravity: the caller solves
    /// it.
    #[cfg(test)]
    pub fn subset(&self, keep: &[usize]) -> City {
        City {
            name: "t".into(),
            h3: keep.iter().map(|&c| self.h3[c]).collect(),
            x: keep.iter().map(|&c| self.x[c]).collect(),
            y: keep.iter().map(|&c| self.y[c]).collect(),
            pop: keep.iter().map(|&c| self.pop[c]).collect(),
            jobs: keep.iter().map(|&c| self.jobs[c]).collect(),
            region: vec![],
            gravity: None, attractions: vec![],
        }
    }
    /// `subset` of the cells within `radius_m` of the origin.
    #[cfg(test)]
    pub fn inner(&self, radius_m: f32) -> City {
        let keep: Vec<usize> = (0..self.len()).filter(|&c| self.x[c].hypot(self.y[c]) < radius_m).collect();
        self.subset(&keep)
    }
}

/// Doubly constrained gravity between square zones, as shipped: zone trips
/// T_IJ = row_I * col_J * d_IJ^-decay_pow * exp(-d_IJ / decay_km) * k_IJ, d by zone grid offset
/// (SPEC 4.4), k_IJ = `border_factor` when the two zones are in different regions, else 1
/// (T-162). In the header: `"decay": "exp"` (decay_pow 0) or `"pow_exp"` with `decay_pow`.
#[derive(Clone, Debug)]
pub struct PackGravity {
    pub zone_m: f32,
    pub decay_km: f32,
    pub decay_pow: f32,
    /// T-1091: the decay is held at its value here inside this many km (`decay_flat_km`; 0, or
    /// absent in the header: none, as every pack solved before it).
    pub flat_km: f32,
    /// The decay's factor between zones of different regions; 1 (no effect) in a pack without it.
    pub border_factor: f32,
    /// Lower-left corner of the zone grid, metres from the pack origin, and its size in zones.
    pub grid_x0: f32,
    pub grid_y0: f32,
    pub grid_w: i32,
    pub grid_h: i32,
    /// Per cell.
    pub cell_zone: Vec<u32>,
    /// Per zone: grid column and row, region (empty: all one region; a square cut by a region
    /// border is one zone per region), and the two balancing factors (A_I O_I and B_J D_J).
    pub gx: Vec<i32>,
    pub gy: Vec<i32>,
    pub zone_region: Vec<u8>,
    pub row: Vec<f64>,
    pub col: Vec<f64>,
    pub iters: usize,
    pub max_err: f64,
    pub mean_km: f64,
    pub trips: f64,
    /// T-276: with a joint gravity (every zone pack solved together, `bin/joint_gravity.rs`), the
    /// trips each zone's homes and jobs keep inside this pack (`zone_home`, `zone_work`); the rest
    /// cross into another pack and travel in the regional layer. Empty: the pack's own gravity,
    /// where every zone's commuters stay in the pack.
    pub home: Vec<f64>,
    pub work: Vec<f64>,
    /// T-276: the joint solve's header block (`gravity.joint`), kept as it is
    pub joint: Option<Value>,
    /// T-1000: the pull cap's block (`gravity.pull`: cap, band of `col / jobs`, fill of the columns
    /// inside it, share of jobs held at its edges), kept as it is
    pub pull: Option<Value>,
    /// Per zone, its res-9 cells before merging (`zone_cells9`, T-466): a merged cell's land is
    /// not in its index. Empty: counted from the cells (`kernel::res9_cells`).
    pub cells9: Vec<u32>,
    /// T-852: per zone its side in squares (`zone_size`, 1 or 2); empty: every zone one square.
    pub size: Vec<u8>,
}

fn dtype_size(dtype: &str) -> Result<usize, String> {
    Ok(match dtype {
        "u8" => 1,
        "u16" => 2,
        "f32" | "u32" | "i32" => 4,
        "f64" | "u64" => 8,
        _ => return Err(format!("dtype {dtype} not readable as numbers")),
    })
}

fn slice<'a>(bin: &'a [u8], off: usize, count: usize, dtype: &str) -> Result<&'a [u8], String> {
    let end = off + count * dtype_size(dtype)?;
    if end > bin.len() {
        return Err(format!("array at {off} runs past the end of the .bin ({end} > {})", bin.len()));
    }
    Ok(&bin[off..end])
}

fn read_f64s(bin: &[u8], off: usize, count: usize, dtype: &str) -> Result<Vec<f64>, String> {
    let b = slice(bin, off, count, dtype)?;
    Ok(match dtype {
        "f32" => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        "f64" => b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
        "u32" => b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        "i32" => b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        "u64" => b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        "u16" => b.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        "u8" => b.iter().map(|&v| v as f64).collect(),
        _ => unreachable!(),
    })
}

fn read_f32s(bin: &[u8], off: usize, count: usize, dtype: &str) -> Result<Vec<f32>, String> {
    Ok(read_f64s(bin, off, count, dtype)?.into_iter().map(|v| v as f32).collect())
}

/// Optional, source-neutral per-cell inputs for additional purpose layers.
pub(crate) fn cell_weights(header: &str, bin: &[u8], name: &str, n: usize) -> Result<Option<Vec<f32>>, String> {
    let h: Value = serde_json::from_str(header).map_err(|e| e.to_string())?;
    let arrays = h["arrays"].as_array().ok_or("missing arrays")?;
    let Some(a) = arrays.iter().find(|a| a["name"] == name) else { return Ok(None) };
    if a["per"].as_str().unwrap_or("cell") != "cell" || a["count"].as_u64() != Some(n as u64) {
        return Err(format!("invalid cell weights {name}"));
    }
    let v = read_f32s(bin, a["offset"].as_u64().ok_or("missing offset")? as usize, n, a["dtype"].as_str().ok_or("missing dtype")?)?;
    if v.iter().any(|v| !v.is_finite() || *v < 0.0) { return Err(format!("invalid weights in {name}")); }
    Ok(Some(v))
}

/// A per-zone array of `nz` values in 0..1 (T-1175's `everyday_kept_<purpose>`); None when the
/// pack lacks it or holds it for another zone count (a pack rebuilt since it was written).
pub(crate) fn zone_shares(header: &str, bin: &[u8], name: &str, nz: usize) -> Result<Option<Vec<f32>>, String> {
    let h: Value = serde_json::from_str(header).map_err(|e| e.to_string())?;
    let arrays = h["arrays"].as_array().ok_or("missing arrays")?;
    let Some(a) = arrays.iter().find(|a| a["name"] == name && a["per"] == "zone") else { return Ok(None) };
    if a["count"].as_u64() != Some(nz as u64) {
        return Ok(None);
    }
    let v = read_f32s(bin, a["offset"].as_u64().ok_or("missing offset")? as usize, nz, a["dtype"].as_str().ok_or("missing dtype")?)?;
    Ok(Some(v.into_iter().map(|x| if x.is_finite() { x.clamp(0.0, 1.0) } else { 1.0 }).collect()))
}

/// Integer arrays (ids, grid positions): any unsigned or signed integer dtype up to 32 bits.
fn read_ints(bin: &[u8], off: usize, count: usize, dtype: &str) -> Result<Vec<i64>, String> {
    let b = slice(bin, off, count, dtype)?;
    Ok(match dtype {
        "u8" => b.iter().map(|&v| v as i64).collect(),
        "u16" => b.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
        "u32" => b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
        "i32" => b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
        _ => return Err(format!("dtype {dtype} is not an integer type")),
    })
}

/// Parse a pack from its header text and its .bin bytes.
pub fn parse(header: &str, bin: &[u8]) -> Result<City, String> {
    let v: Value = serde_json::from_str(header).map_err(|e| format!("header: {e}"))?;
    let format = v["format"].as_u64().ok_or("header has no format")?;
    if format != FORMAT {
        return Err(format!("pack format {format}, this reader knows {FORMAT}"));
    }
    let cells = v["cells"].as_u64().ok_or("header has no cells")? as usize;
    let zones = v["zones"].as_u64().unwrap_or(0) as usize;
    let name = v["city"].as_str().unwrap_or("?").to_string();
    let mut city = City { name, h3: vec![], x: vec![], y: vec![], pop: vec![], jobs: vec![], region: vec![], gravity: None, attractions: vec![] };
    let (mut cz, mut gx, mut gy, mut row, mut col, mut zr) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut ch, mut cw) = (vec![], vec![]);
    let (mut zhome, mut zwork, mut zc9, mut zsize) = (vec![], vec![], vec![], vec![]);
    for a in v["arrays"].as_array().ok_or("header has no arrays")? {
        let aname = a["name"].as_str().unwrap_or("");
        let dtype = a["dtype"].as_str().unwrap_or("");
        let per = a["per"].as_str().unwrap_or("cell");
        let off = a["offset"].as_u64().unwrap_or(0) as usize;
        let count = a["count"].as_u64().unwrap_or(0) as usize;
        let known = match per {
            "cell" => matches!(aname, "h3" | "x_m" | "y_m" | "pop" | "jobs" | "zone" | "commute_home" | "commute_work" | "region"),
            "zone" => matches!(aname, "zone_gx" | "zone_gy" | "zone_row" | "zone_col" | "zone_region" | "zone_home" | "zone_work" | "zone_cells9" | "zone_size"),
            _ => false,
        };
        if !known {
            continue; // unknown arrays are allowed and ignored
        }
        let want = if per == "zone" { zones } else { cells };
        if count != want {
            return Err(format!("array {aname} has {count} entries, header says {want} {per}s"));
        }
        match aname {
            "h3" => {
                if dtype != "u64" {
                    return Err("h3 must be u64".into());
                }
                city.h3 = slice(bin, off, count, dtype)?.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
            }
            "x_m" => city.x = read_f32s(bin, off, count, dtype)?,
            "y_m" => city.y = read_f32s(bin, off, count, dtype)?,
            "pop" => city.pop = read_f32s(bin, off, count, dtype)?,
            "jobs" => city.jobs = read_f32s(bin, off, count, dtype)?,
            "commute_home" => ch = read_f32s(bin, off, count, dtype)?,
            "commute_work" => cw = read_f32s(bin, off, count, dtype)?,
            "zone" => cz = read_ints(bin, off, count, dtype)?.into_iter().map(|v| v as u32).collect(),
            "zone_gx" => gx = read_ints(bin, off, count, dtype)?.into_iter().map(|v| v as i32).collect(),
            "zone_gy" => gy = read_ints(bin, off, count, dtype)?.into_iter().map(|v| v as i32).collect(),
            "zone_row" => row = read_f64s(bin, off, count, dtype)?,
            "zone_col" => col = read_f64s(bin, off, count, dtype)?,
            "zone_home" => zhome = read_f64s(bin, off, count, dtype)?,
            "zone_work" => zwork = read_f64s(bin, off, count, dtype)?,
            "zone_cells9" => zc9 = read_ints(bin, off, count, dtype)?.into_iter().map(|v| v.max(0) as u32).collect(),
            "zone_size" => {
                let v = read_ints(bin, off, count, dtype)?;
                if v.iter().any(|&s| s != 1 && s != 2) {
                    return Err("zone_size holds a size other than 1 or 2".into());
                }
                zsize = v.into_iter().map(|s| s as u8).collect();
            }
            "region" | "zone_region" => {
                let v = read_ints(bin, off, count, dtype)?;
                if v.iter().any(|&r| !(0..=255).contains(&r)) {
                    return Err(format!("{aname} holds a region id outside 0..255"));
                }
                let v: Vec<u8> = v.into_iter().map(|r| r as u8).collect();
                if aname == "region" { city.region = v } else { zr = v }
            }
            _ => unreachable!(),
        }
    }
    for (n, a) in [("x_m", &city.x), ("y_m", &city.y), ("pop", &city.pop), ("jobs", &city.jobs)] {
        if a.len() != cells {
            return Err(format!("pack lacks array {n}"));
        }
    }
    if city.h3.is_empty() {
        city.h3 = (0..cells as u64).collect();
    }
    if !city.region.is_empty() && city.region.len() != cells {
        return Err("region does not have one entry per cell".into());
    }
    match (ch.len() == cells, cw.len() == cells) {
        (true, true) => {
            city.pop = ch;
            city.jobs = cw;
        }
        (false, false) => {}
        _ => return Err("pack has one of commute_home, commute_work but not the other".into()),
    }
    let g = &v["gravity"];
    if g.is_object() {
        if cz.len() != cells || gx.len() != zones || gy.len() != zones || row.len() != zones || col.len() != zones {
            return Err("pack has a gravity block but lacks one of zone, zone_gx, zone_gy, zone_row, zone_col".into());
        }
        if cz.iter().any(|&z| z as usize >= zones) {
            return Err("a cell's zone id is out of range".into());
        }
        let num = |k: &str| g[k].as_f64().ok_or(format!("gravity block lacks {k}"));
        let decay_pow = match g["decay"].as_str().unwrap_or("") {
            "exp" => 0.0,
            "pow_exp" => num("decay_pow")? as f32,
            d => return Err(format!("gravity decay {d:?}, this reader knows \"exp\" and \"pow_exp\"")),
        };
        let flat_km = g["decay_flat_km"].as_f64().unwrap_or(0.0) as f32;
        if !(flat_km >= 0.0 && flat_km.is_finite()) {
            return Err(format!("gravity decay_flat_km {flat_km} is not a distance"));
        }
        let o = g["grid_origin_m"].as_array().ok_or("gravity block lacks grid_origin_m")?;
        let s = g["grid"].as_array().ok_or("gravity block lacks grid")?;
        // T-162: a pack from before region-aware gravity has neither: one region, factor 1
        let border_factor = g["border_factor"].as_f64().unwrap_or(1.0) as f32;
        if !(border_factor > 0.0 && border_factor.is_finite()) {
            return Err(format!("gravity border_factor {border_factor} is not a positive number"));
        }
        if !zr.is_empty() && zr.len() != zones {
            return Err("zone_region does not have one entry per zone".into());
        }
        if zhome.len() != zwork.len() || zhome.iter().chain(&zwork).any(|v| !v.is_finite() || *v < 0.0) {
            return Err("zone_home and zone_work must come together, finite and not negative".into());
        }
        city.gravity = Some(PackGravity {
            zone_m: num("zone_m")? as f32,
            decay_km: num("decay_km")? as f32,
            decay_pow,
            flat_km,
            border_factor,
            grid_x0: o[0].as_f64().unwrap_or(0.0) as f32,
            grid_y0: o[1].as_f64().unwrap_or(0.0) as f32,
            grid_w: s[0].as_i64().unwrap_or(0) as i32,
            grid_h: s[1].as_i64().unwrap_or(0) as i32,
            cell_zone: cz,
            gx,
            gy,
            zone_region: zr,
            row,
            col,
            iters: num("iterations").unwrap_or(0.0) as usize,
            max_err: num("max_error").unwrap_or(0.0),
            mean_km: num("mean_trip_km")?,
            trips: num("trips")?,
            home: zhome,
            work: zwork,
            joint: g.get("joint").cloned(),
            pull: g.get("pull").cloned(),
            cells9: zc9,
            size: zsize,
        });
    }
    Ok(city)
}

/// Appends arrays to a .bin and their entries to the header's array list, 8-byte aligned.
struct Writer {
    bin: Vec<u8>,
    entries: Vec<Value>,
}

impl Writer {
    fn push(&mut self, name: &str, dtype: &str, per: &str, count: usize, bytes: Vec<u8>) {
        while self.bin.len() % 8 != 0 {
            self.bin.push(0);
        }
        self.entries.push(json!({ "name": name, "dtype": dtype, "per": per, "offset": self.bin.len(), "count": count }));
        self.bin.extend_from_slice(&bytes);
    }
}

fn le_f32(a: impl Iterator<Item = f32>) -> Vec<u8> {
    a.flat_map(|v| v.to_le_bytes()).collect()
}

/// Add (or replace) the zone gravity in a format-1 pack: the per-zone arrays go on the end of
/// the .bin, the `gravity` block and `zones` count into the header. Everything else in the
/// header (origin, totals, sources) is kept. Used by the pipeline (`bin/pack_gravity.rs`), on a
/// cells-only pack or (T-162) on a finished one, whose old gravity arrays are dropped and the
/// .bin rewritten without their bytes.
pub fn with_gravity(header: &str, bin: &[u8], g: &PackGravity) -> Result<(String, Vec<u8>), String> {
    let mut v: Value = serde_json::from_str(header).map_err(|e| format!("header: {e}"))?;
    let cells = v["cells"].as_u64().ok_or("header has no cells")? as usize;
    if g.cell_zone.len() != cells {
        return Err(format!("{} cell zone ids for {cells} cells", g.cell_zone.len()));
    }
    let nz = g.gx.len();
    if !g.zone_region.is_empty() && g.zone_region.len() != nz {
        return Err(format!("{} zone regions for {nz} zones", g.zone_region.len()));
    }
    let gravity_array = |a: &Value| matches!(a["name"].as_str().unwrap_or(""), "zone" | "zone_gx" | "zone_gy" | "zone_row" | "zone_col" | "zone_region" | "zone_home" | "zone_work" | "zone_cells9" | "zone_size");
    if !g.home.is_empty() && (g.home.len() != nz || g.work.len() != nz) {
        return Err(format!("{} zone_home and {} zone_work for {nz} zones", g.home.len(), g.work.len()));
    }
    let old: Vec<Value> = v["arrays"].as_array().cloned().unwrap_or_default();
    // the other arrays, copied into a fresh .bin so no dead bytes are left behind (as they were
    // if a dtype is not one this reader can size)
    let sizes: Option<Vec<usize>> = old.iter().map(|a| dtype_size(a["dtype"].as_str().unwrap_or("")).ok().map(|s| s * a["count"].as_u64().unwrap_or(0) as usize)).collect();
    let (mut w, mut arrays) = match sizes {
        Some(sizes) => {
            let mut w = Writer { bin: Vec::with_capacity(bin.len()), entries: vec![] };
            for (a, size) in old.iter().zip(sizes) {
                if gravity_array(a) {
                    continue;
                }
                let off = a["offset"].as_u64().ok_or("array without an offset")? as usize;
                let bytes = bin.get(off..off + size).ok_or(format!("array {} runs past the end of the .bin", a["name"]))?;
                w.push(a["name"].as_str().unwrap_or(""), a["dtype"].as_str().unwrap_or(""), a["per"].as_str().unwrap_or("cell"), a["count"].as_u64().unwrap_or(0) as usize, bytes.to_vec());
            }
            let kept = std::mem::take(&mut w.entries);
            (w, kept)
        }
        None => (Writer { bin: bin.to_vec(), entries: vec![] }, old.into_iter().filter(|a| !gravity_array(a)).collect()),
    };
    w.push("zone", "u32", "cell", cells, g.cell_zone.iter().flat_map(|v| v.to_le_bytes()).collect());
    w.push("zone_gx", "u16", "zone", nz, g.gx.iter().flat_map(|&v| (v as u16).to_le_bytes()).collect());
    w.push("zone_gy", "u16", "zone", nz, g.gy.iter().flat_map(|&v| (v as u16).to_le_bytes()).collect());
    if !g.zone_region.is_empty() {
        w.push("zone_region", "u8", "zone", nz, g.zone_region.clone());
    }
    if g.size.contains(&2) {
        w.push("zone_size", "u8", "zone", nz, g.size.clone());
    }
    // a merged pack's zones re-solved as they are keep their land (T-466)
    if g.cells9.len() == nz {
        w.push("zone_cells9", "u32", "zone", nz, g.cells9.iter().flat_map(|v| v.to_le_bytes()).collect());
    }
    w.push("zone_row", "f32", "zone", nz, le_f32(g.row.iter().map(|&v| v as f32)));
    w.push("zone_col", "f32", "zone", nz, le_f32(g.col.iter().map(|&v| v as f32)));
    if !g.home.is_empty() {
        w.push("zone_home", "f32", "zone", nz, le_f32(g.home.iter().map(|&v| v as f32)));
        w.push("zone_work", "f32", "zone", nz, le_f32(g.work.iter().map(|&v| v as f32)));
    }
    arrays.extend(w.entries);
    // T-852: the rule the blocks were made by (`pack_gravity --coarse`), kept while they stand
    let coarse = v["gravity"]["coarse"].clone();
    v["format"] = json!(FORMAT);
    v["zones"] = json!(nz);
    v["arrays"] = Value::Array(arrays);
    v["gravity"] = json!({
        "zone_m": g.zone_m,
        "grid_origin_m": [g.grid_x0, g.grid_y0],
        "grid": [g.grid_w, g.grid_h],
        "decay": if g.decay_pow == 0.0 { "exp" } else { "pow_exp" },
        "decay_km": g.decay_km,
        "decay_pow": g.decay_pow,
        "border_factor": (g.border_factor as f64 * 1e6).round() / 1e6,
        "border": "the decay x border_factor when the home and work zones are in different regions (zone_region; T-162)",
        "intrazonal_km": 0.52 * g.zone_m as f64 / 1000.0,
        "workers": "home-end weights (commute_home if the pack has it, else pop) scaled to the work-end total",
        "iterations": g.iters,
        "max_error": g.max_err,
        "mean_trip_km": g.mean_km,
        "trips": g.trips,
        "solver": "trainworld-sim kernel::gravity (sim/src/bin/pack_gravity.rs)",
    });
    if g.flat_km > 0.0 {
        v["gravity"]["decay_flat_km"] = json!(g.flat_km);
        v["gravity"]["flat"] = json!("the decay at decay_flat_km for any pair closer than that (T-1091)");
    }
    if g.size.contains(&2) && !coarse.is_null() {
        v["gravity"]["coarse"] = coarse;
    }
    if let Some(p) = &g.pull {
        v["gravity"]["pull"] = p.clone();
    }
    if let Some(j) = &g.joint {
        v["gravity"]["joint"] = j.clone();
        v["gravity"]["solver"] = json!("trainworld-sim bin/joint_gravity.rs: every zone pack's gravity solved together (T-276)");
    }
    let text = serde_json::to_string_pretty(&v).map_err(|e| e.to_string())? + "\n";
    Ok((text, w.bin))
}

/// Write a pack as (header, bin), with the gravity if the city has it. Used for synthetic packs
/// and tests, so the loader is exercised end to end.
pub fn write(city: &City) -> (String, Vec<u8>) {
    let n = city.len();
    let mut w = Writer { bin: Vec::with_capacity(n * 24), entries: vec![] };
    w.push("h3", "u64", "cell", n, city.h3.iter().flat_map(|v| v.to_le_bytes()).collect());
    for (name, a) in [("x_m", &city.x), ("y_m", &city.y), ("pop", &city.pop), ("jobs", &city.jobs)] {
        w.push(name, "f32", "cell", n, le_f32(a.iter().cloned()));
    }
    if !city.region.is_empty() {
        w.push("region", "u8", "cell", n, city.region.clone());
    }
    let (p, j) = city.totals();
    let v = json!({
        "format": FORMAT,
        "city": city.name,
        "built": "synthetic",
        "origin": { "lon": -73.985, "lat": 40.758 },
        "h3_res": 9,
        "cells": n,
        "arrays": w.entries,
        "totals": { "pop": p.round(), "jobs": j.round() },
        "sources": [ { "what": "everything", "name": "synthetic, trainworld-sim demand::synth", "url": "" } ],
    });
    let header = serde_json::to_string_pretty(&v).unwrap() + "\n";
    match &city.gravity {
        Some(g) => with_gravity(&header, &w.bin, g).unwrap(),
        None => (header, w.bin),
    }
}

/// Load `<stem>.json` + `<stem>.bin` from disk.
#[cfg(not(target_arch = "wasm32"))]
pub fn load(json_path: &str) -> Result<City, String> {
    let (header, bin) = load_raw(json_path)?;
    parse(&header, &bin)
}

/// The header text and .bin bytes of `<stem>.json`, unparsed.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_raw(json_path: &str) -> Result<(String, Vec<u8>), String> {
    let header = std::fs::read_to_string(json_path).map_err(|e| format!("{json_path}: {e}"))?;
    let bin_path = json_path.strip_suffix(".json").unwrap_or(json_path).to_string() + ".bin";
    let bin = std::fs::read(&bin_path).map_err(|e| format!("{bin_path}: {e}"))?;
    Ok((header, bin))
}

/// `app/src/game/attractions.json` as the native tools read it.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct AttractionList {
    /// `[lon, lat, annual_visits]`
    pub rows: Vec<[f64; 3]>,
    /// By row, each zone's part of the visitors where zones share them (M37a; `game/attractions.ts` `sharesOf`).
    shares: std::collections::HashMap<usize, Vec<(String, f64)>>,
}

#[cfg(not(target_arch = "wasm32"))]
pub fn parse_attractions(json: &str) -> Result<AttractionList, String> {
    let v: Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let mut out = AttractionList::default();
    for (i, r) in v["rows"].as_array().ok_or("attractions missing rows")?.iter().enumerate() {
        out.rows.push([r[2].as_f64().ok_or("bad attraction lon")?, r[3].as_f64().ok_or("bad attraction lat")?, r[4].as_f64().ok_or("bad attraction visits")?]);
        if let Some(s) = v["shares"][r[0].to_string()].as_array() {
            let part = |p: &[Value]| Some((p[0].as_str()?.to_string(), p.get(1)?.as_f64()? / 1000.0));
            out.shares.insert(i, s.chunks(2).map(part).collect::<Option<_>>().ok_or("bad attraction shares")?);
        }
    }
    Ok(out)
}

/// The visits zone `id` sends each attraction, in its pack's equirectangular frame (`City::add_attractions`),
/// skipping rows outside `max_m` on either axis when `max_m.is_finite()`.
#[cfg(not(target_arch = "wasm32"))]
pub fn project_attractions(list: &AttractionList, id: &str, lon0: f64, lat0: f64, max_m: f64) -> Vec<f32> {
    let f = crate::shared::frame::Frame::equirect(lon0, lat0);
    let mut out = Vec::new();
    for (i, &[lon, lat, visits]) in list.rows.iter().enumerate() {
        let (x, y) = f.from_lonlat(lon, lat);
        if !max_m.is_finite() || (x.abs() < max_m && y.abs() < max_m) {
            let part = list.shares.get(&i).map_or(1.0, |s| s.iter().find(|(z, _)| z == id).map_or(0.0, |p| p.1));
            out.extend([x as f32, y as f32, (visits * part) as f32]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // docs/demand-rules.md "Who travels and where to" M37a
    #[test]
    fn zones_near_an_attraction_share_its_visitors() {
        // thousandths by the row's id; a row without an entry goes whole to its one zone
        let rows = r#""rows": [[7, "Wall", 0.0, 0.0, 1000], [-8, "Zoo", 0.0, 0.0, 500]]"#;
        let visits = |json: &str, id: &str| -> Vec<f32> {
            project_attractions(&parse_attractions(json).unwrap(), id, 0.0, 0.0, f64::INFINITY).chunks(3).map(|t| t[2]).collect()
        };
        let shared = format!(r#"{{{rows}, "shares": {{"7": ["ram", 622, "jer", 378]}}}}"#);
        assert_eq!(visits(&shared, "jer"), [378.0, 500.0]);
        assert_eq!(visits(&shared, "ram"), [622.0, 500.0]);
        assert_eq!(visits(&shared, "tlv"), [0.0, 500.0]);
        assert_eq!(visits(&format!("{{{rows}}}"), "jer"), [1000.0, 500.0], "a list no freeze has made yet");
    }

    fn small() -> City {
        City {
            name: "t".into(),
            h3: vec![10, 20, 30],
            x: vec![1.0, 2.0, 3.0],
            y: vec![-1.0, -2.0, -3.0],
            pop: vec![5.0, 0.0, 7.0],
            jobs: vec![0.0, 9.0, 1.0],
            region: vec![],
            gravity: None, attractions: vec![],
        }
    }

    #[test]
    fn roundtrip_and_ignores_unknown_arrays() {
        let city = small();
        let (h, mut b) = write(&city);
        // add an unknown array the reader must skip
        let off = b.len();
        b.extend_from_slice(&[0u8; 12]);
        let h = h.replacen(
            "\"arrays\": [\n",
            &format!("\"arrays\": [\n    {{ \"name\": \"road_kmh\", \"dtype\": \"f32\", \"per\": \"cell\", \"offset\": {off}, \"count\": 3 }},\n"),
            1,
        );
        let c = parse(&h, &b).unwrap();
        assert_eq!(c.h3, city.h3);
        assert_eq!(c.x, city.x);
        assert_eq!(c.y, city.y);
        assert_eq!(c.pop, city.pop);
        assert_eq!(c.jobs, city.jobs);
        assert!(c.gravity.is_none());
    }

    #[test]
    fn commute_arrays_become_the_demand_weights() {
        // T-042: commute_home / commute_work replace pop / jobs as the kernel's weights
        let city = small();
        let (h, mut b) = write(&city);
        let mut w = Writer { bin: std::mem::take(&mut b), entries: vec![] };
        w.push("commute_home", "f32", "cell", 3, le_f32([4.0f32, 0.0, 6.0].into_iter()));
        w.push("commute_work", "f32", "cell", 3, le_f32([0.0f32, 8.0, 0.5].into_iter()));
        let extra: Vec<String> = w.entries.iter().map(|e| e.to_string()).collect();
        let h2 = h.replacen("\"arrays\": [\n", &format!("\"arrays\": [\n{},\n", extra.join(",\n")), 1);
        let c = parse(&h2, &w.bin).unwrap();
        assert_eq!(c.pop, vec![4.0, 0.0, 6.0]);
        assert_eq!(c.jobs, vec![0.0, 8.0, 0.5]);
        // only one of the two is an error
        let h3 = h.replacen("\"arrays\": [\n", &format!("\"arrays\": [\n{},\n", extra[0]), 1);
        assert!(parse(&h3, &w.bin).is_err());
    }

    fn small_gravity(zone_region: Vec<u8>, border_factor: f32) -> PackGravity {
        PackGravity {
            zone_m: 2000.0,
            decay_km: 9.0,
            decay_pow: 0.5,
            flat_km: 0.0,
            border_factor,
            grid_x0: 1.0,
            grid_y0: -3.0,
            grid_w: 1,
            grid_h: 2,
            cell_zone: vec![1, 0, 1],
            gx: vec![0, 0],
            gy: vec![1, 0],
            zone_region,
            row: vec![0.5, 2.25],
            col: vec![3.0, 0.125],
            iters: 7,
            max_err: 1e-5,
            mean_km: 1.5,
            trips: 10.0,
            home: vec![],
            work: vec![],
            joint: None,
            pull: None,
            cells9: vec![],
            size: vec![],
        }
    }

    #[test]
    fn joint_gravity_roundtrip() {
        // T-276: the trips each zone keeps in the pack, and the joint block, survive a write
        let mut city = small();
        let mut g = small_gravity(vec![], 1.0);
        g.home = vec![1.5, 2.5];
        g.work = vec![3.0, 0.25];
        g.joint = Some(json!({"packs": ["t", "u"], "cross_out": 4.0}));
        city.gravity = Some(g);
        let (h, b) = write(&city);
        let c = parse(&h, &b).unwrap().gravity.unwrap();
        assert_eq!((c.home, c.work), (vec![1.5, 2.5], vec![3.0, 0.25]));
        assert_eq!(c.joint.unwrap()["cross_out"], 4.0);
        // solving the pack alone again drops them
        let (h2, b2) = with_gravity(&h, &b, &small_gravity(vec![], 1.0)).unwrap();
        let c2 = parse(&h2, &b2).unwrap().gravity.unwrap();
        assert!(c2.home.is_empty() && c2.joint.is_none());
        assert!(!h2.contains("zone_home"));
    }

    #[test]
    fn gravity_roundtrip() {
        let mut city = small();
        city.region = vec![0, 1, 0];
        city.gravity = Some(small_gravity(vec![0, 1], 0.25));
        let (h, b) = write(&city);
        let c = parse(&h, &b).unwrap();
        assert_eq!(c.region, city.region);
        let (g, g0) = (c.gravity.unwrap(), city.gravity.unwrap());
        assert_eq!(g.cell_zone, g0.cell_zone);
        assert_eq!((g.gx, g.gy), (g0.gx, g0.gy));
        assert_eq!(g.zone_region, g0.zone_region);
        assert_eq!((g.row, g.col), (g0.row, g0.col));
        assert_eq!((g.grid_w, g.grid_h, g.zone_m, g.decay_km, g.decay_pow, g.border_factor), (1, 2, 2000.0, 9.0, 0.5, 0.25));
        assert_eq!(g.trips, 10.0);
        // T-1091: no flat near end is written as none, and one survives a write
        assert!(g.flat_km == 0.0 && !h.contains("decay_flat_km"));
        let g1 = PackGravity { flat_km: 2.0, cells9: vec![9, 5], ..small_gravity(vec![0, 1], 0.25) };
        let (h1, b1) = with_gravity(&h, &b, &g1).unwrap();
        let back = parse(&h1, &b1).unwrap().gravity.unwrap();
        assert_eq!((back.flat_km, back.cells9), (2.0, vec![9, 5]));
        assert!(parse(&h1.replace("\"decay_flat_km\": 2.0", "\"decay_flat_km\": -1.0"), &b1).is_err());
    }

    #[test]
    fn pack_without_regions_has_factor_one() {
        // T-162: a pack written before region-aware gravity (no zone_region, no border_factor)
        let mut city = small();
        city.gravity = Some(small_gravity(vec![], 1.0));
        let (h, b) = write(&city);
        let h = h.replace("\"border_factor\": 1.0,", "");
        assert!(!h.contains("border_factor\""));
        let c = parse(&h, &b).unwrap();
        let g = c.gravity.unwrap();
        assert!(c.region.is_empty() && g.zone_region.is_empty());
        assert_eq!(g.border_factor, 1.0);
    }

    #[test]
    fn regravity_drops_the_old_arrays() {
        // solving again on a finished pack replaces the gravity and leaves no dead bytes
        let mut city = small();
        city.gravity = Some(small_gravity(vec![], 1.0));
        let (h, b) = write(&city);
        let (h2, b2) = with_gravity(&h, &b, &small_gravity(vec![1, 0], 0.5)).unwrap();
        let c = parse(&h2, &b2).unwrap();
        assert_eq!(c.x, city.x);
        assert_eq!(c.jobs, city.jobs);
        let g = c.gravity.unwrap();
        assert_eq!((g.zone_region, g.border_factor), (vec![1, 0], 0.5));
        assert_eq!(h2.matches("\"zone_gx\"").count(), 1);
        assert!(b2.len() <= b.len() + 8, "{} bytes after, {} before", b2.len(), b.len());
    }
}
