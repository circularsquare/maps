//! Both directions take the same sandbox ratio, so the rows' two-way near totals scale directly.

use super::*;

#[derive(Clone, Default)]
pub(super) struct BorderIn {
    pub(super) table: BTreeMap<(String, String), Ratios>,
}
/// Named pack pairs have their own creation factors. The page knows the player's value
/// and sends their final multipliers, including zero.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Ratios {
    pub(super) k: f64,
    pub(super) kc: f64,
    pub(super) named: BTreeMap<(String, String), f64>,
}
/// A pair `"A|B"` as its two codes in order; None for anything else.
fn border_pair(s: &str) -> Option<(String, String)> {
    let (a, b) = s.split_once('|')?;
    if a.is_empty() || b.is_empty() || a == b || b.contains('|') {
        return None;
    }
    Some(if a < b { (a.into(), b.into()) } else { (b.into(), a.into()) })
}
impl BorderIn {
    /// All three parts of {"A|B": [k, kc, {"x|y": multiplier}]} are final ratios.
    pub(super) fn table_of(json: &str) -> Result<BTreeMap<(String, String), Ratios>, String> {
        #[derive(Deserialize)]
        struct Raw(f64, f64, #[serde(default)] Option<BTreeMap<String, f64>>);
        let raw: BTreeMap<String, Raw> = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let mut out = BTreeMap::new();
        for (key, Raw(k, kc, named)) in raw {
            let p = border_pair(&key).ok_or_else(|| format!("border {key:?} is not two country codes"))?;
            if !(k.is_finite() && k >= 0. && kc.is_finite() && kc >= 0.) {
                return Err(format!("border {key}: ratios {k} and {kc}"));
            }
            let mut pairs = BTreeMap::new();
            for (name, f) in named.unwrap_or_default() {
                let q = border_pair(&name).ok_or_else(|| format!("border {key}: {name:?} is not two pack ids"))?;
                if !(f.is_finite() && f >= 0.) {
                    return Err(format!("border {key}: {name} has factor {f}"));
                }
                pairs.insert(q, f);
            }
            if out.insert(p, Ratios { k, kc, named: pairs }).is_some() {
                return Err(format!("border {key} given twice"));
            }
        }
        Ok(out)
    }
}

/// `BorderIn` by the composition's country ids.
#[derive(Default)]
pub(super) struct Borders {
    n: usize,
    long: Vec<f64>,
    /// A near total already includes the rule's two directed numbers.
    near: Vec<f64>,
    /// the same for commutes and everyday outings; empty: 1
    local: Vec<f64>,
    /// per ordered pair of places a hand-listed pair of packs holds: the same, held at 1 over the pair's own factor
    named: HashMap<(u32, u32), f64>,
}
impl Borders {
    /// `zones`: each place's pack id.
    pub(super) fn of(rule: &Rule, countries: &[String], b: &BorderIn, zones: &[&str]) -> Borders {
        let n = countries.len();
        let id = |c: &str| countries.iter().position(|x| x == c);
        let mut out = Borders { n, long: vec![0.; n * n], ..Borders::default() };
        let ids: Vec<_> = rule.border_table.keys().map(|c| id(c)).collect();
        for (&from, row) in ids.iter().zip(rule.border_table.values()) {
            if let Some(i) = from {
                for (&to, &value) in ids.iter().zip(row) {
                    if let Some(j) = to {
                        out.long[i * n + j] = value;
                    }
                }
            }
        }
        let set = |v: &mut Vec<f64>, i: usize, j: usize, x: f64| {
            if v.is_empty() && x == 1. {
                return;
            }
            if v.is_empty() {
                *v = vec![1.; n * n];
            }
            v[i * n + j] = x;
            v[j * n + i] = x;
        };
        let place = |z: &str| zones.iter().position(|x| *x == z);
        for ((a, c), r) in &b.table {
            if let (Some(i), Some(j)) = (id(a), id(c)) {
                out.long[i * n + j] *= r.k;
                out.long[j * n + i] *= r.k;
                set(&mut out.near, i, j, r.k);
                set(&mut out.local, i, j, r.kc);
                for ((x, y), &f) in &r.named {
                    if let (Some(p), Some(q)) = (place(x), place(y)) {
                        out.named.insert((p as u32, q as u32), f);
                        out.named.insert((q as u32, p as u32), f);
                    }
                }
            }
        }
        out
    }
    #[inline(always)]
    pub(super) fn long_b(&self, a: u32, c: u32) -> f64 {
        self.long[a as usize * self.n + c as usize]
    }
    pub(super) fn any_local(&self) -> bool {
        !self.local.is_empty() || !self.named.is_empty()
    }
    /// What a commute or outing from place `p` to place `q` is multiplied by.
    #[inline]
    pub(super) fn local(&self, places: &[Place], p: usize, q: usize) -> f64 {
        if let Some(&x) = self.named.get(&(p as u32, q as u32)) {
            return x;
        }
        if self.local.is_empty() { 1. } else { self.local[places[p].country as usize * self.n + places[q].country as usize] }
    }
}

impl Market {
    pub(super) fn scale_near(&mut self) {
        if self.borders.near.is_empty() {
            return;
        }
        for (&(p, q), trips) in &mut self.near {
            let a = self.places[p as usize].country as usize;
            let b = self.places[q as usize].country as usize;
            *trips *= self.borders.near[a * self.borders.n + b];
        }
    }
}
