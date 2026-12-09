//! The zone-level destination draw: decay between zones by table (T-172), its running sums over
//! the destination zones, and the central mixture (T-1092).
use crate::demand::kernel::*;

/// exp(-d / decay) between two zone centres by their grid offset (T-172). Zones of one square
/// (the same zone, or zones a region border splits, T-162) are 0.52 of a zone apart. With blocks
/// (T-852) a table by `Gravity`'s layout (`kernel::pair_decay`, `kernel::PairKey`).
pub(super) struct DecayTable {
    span: usize,
    v: Vec<f32>,
    layout: Option<PairKey>,
    pub(super) decay_m: f32,
}

impl DecayTable {
    pub(super) fn new(z: &Zones, decay: f32) -> DecayTable {
        if z.mixed() {
            return DecayTable { span: 0, v: pair_decay(z, |d_km| (-d_km * 1000.0 / decay).exp()), layout: Some(PairKey::of(z)), decay_m: decay };
        }
        let (gx, gy, zone_m) = (&z.gx, &z.gy, z.zone_m);
        let range = |g: &[i32]| g.iter().max().zip(g.iter().min()).map_or(1, |(a, b)| (a - b) as usize + 1);
        let (wx, wy) = (range(gx), range(gy));
        let mut v = vec![0.0; wx * wy];
        for ax in 0..wx {
            for ay in 0..wy {
                let (dx, dy) = (ax as f32 * zone_m, ay as f32 * zone_m);
                let d = if ax == 0 && ay == 0 { 0.52 * zone_m } else { (dx * dx + dy * dy).sqrt() };
                v[ax * wy + ay] = (-d / decay).exp();
            }
        }
        DecayTable { span: wy, v, layout: None, decay_m: decay }
    }
    /// The decay from zone `o` to listed zone `k` (`places`: `zx`, `zy`).
    #[inline]
    pub(super) fn at(&self, z: &Zones, o: usize, zx: &[i32], zy: &[i32], k: usize) -> f32 {
        match &self.layout {
            Some(g) => self.v[(g.base(z, o) + zx[k]) as usize],
            None => self.v[(zx[k] - z.gx[o]).unsigned_abs() as usize * self.span + (zy[k] - z.gy[o]).unsigned_abs() as usize],
        }
    }
    /// The listed zones' positions as `cdf` takes them.
    pub(super) fn places(&self, z: &Zones, zones: &[usize]) -> (Vec<i32>, Vec<i32>) {
        match &self.layout {
            Some(g) => (zones.iter().map(|&k| g.key(z, k)).collect(), vec![]),
            None => (zones.iter().map(|&k| z.gx[k]).collect(), zones.iter().map(|&k| z.gy[k]).collect()),
        }
    }
    /// The running sum of `mass` x decay from zone `o` to each listed zone (`places`), into
    /// `cdf`; returns the total. Kept out of line: a browser optimises a WebAssembly function only
    /// between calls (no on-stack replacement), so this one is fast after the first few origins
    /// while one long loop inside the constructor would stay in the baseline compiler throughout.
    #[inline(never)]
    pub(super) fn cdf(&self, z: &Zones, o: usize, zx: &[i32], zy: &[i32], mass: &[f64], cdf: &mut Vec<f64>) -> f64 {
        cdf.clear();
        let mut total = 0.0;
        if let Some(g) = &self.layout {
            let base = g.base(z, o);
            for k in 0..zx.len() {
                total += mass[k] * self.v[(base + zx[k]) as usize] as f64;
                cdf.push(total);
            }
            return total;
        }
        let (gx, gy) = (z.gx[o], z.gy[o]);
        for k in 0..zx.len() {
            let o = (zx[k] - gx).unsigned_abs() as usize * self.span + (zy[k] - gy).unsigned_abs() as usize;
            total += mass[k] * self.v[o] as f64;
            cdf.push(total);
        }
        total
    }
}

/// T-3502: `DecayTable::cdf` with each listed zone's own table (`which`, into `tables`, all built
/// on the same zones), for airports whose decay lengths differ.
#[inline(never)]
pub(super) fn cdf_each(tables: &[DecayTable], which: &[u8], z: &Zones, o: usize, zx: &[i32], zy: &[i32], mass: &[f64], cdf: &mut Vec<f64>) -> f64 {
    cdf.clear();
    let mut total = 0.0;
    for k in 0..zx.len() {
        total += mass[k] * tables[which[k] as usize].at(z, o, zx, zy, k) as f64;
        cdf.push(total);
    }
    total
}

/// T-1092: `cdf` (the local draw, summing to `local`) becomes the mixture, a share `q` drawn
/// from `central` (summing to `tc`) appended after it, over the same zones; returns its total. A
/// part with nothing in reach leaves the other the whole draw.
pub(super) fn mix_central(cdf: &mut Vec<f64>, local: f64, central: &[f64], tc: f64, q: f64) -> f64 {
    let (wl, wc) = match (local > 0.0, tc > 0.0) {
        (true, true) => ((1.0 - q) / local, q / tc),
        (true, false) => (1.0 / local, 0.0),
        (false, true) => (0.0, 1.0 / tc),
        (false, false) => return 0.0,
    };
    cdf.iter_mut().for_each(|v| *v *= wl);
    let base = local * wl;
    cdf.extend(central.iter().map(|&v| base + v * wc));
    base + tc * wc
}
