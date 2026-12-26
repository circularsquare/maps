//! T-4632, T-4634 (notes/T-4617.md): the market's factors by country pair beyond the rule's. A closed border (the
//! world's `closed`) takes 0 on its long trips' border factor; a sandbox's table gives a pair two ratios, `k` on its
//! long trips' border factor (held at 1) and `kc` on its commutes and everyday outings across a zone line, held at 1
//! over the factor they were made with: the country pair's, or a hand-listed pack pair's own (`named`, T-4683). Applied at
//! composition: to the pair rules (`pair_trip_rule`, `TripPrep::factors`), to the near totals the rows carry
//! (`Market::scale_near`), and to the commute and outing lists and the rows' commutes.

use super::*;

/// What a composition is told about borders: the world's closed pairs and a sandbox's table, each pair's codes in order.
#[derive(Clone, Default)]
pub(super) struct BorderIn {
    pub(super) closed: Vec<(String, String)>,
    pub(super) table: BTreeMap<(String, String), Ratios>,
}
/// One pair's ratios: `k` on the long trips' border factor, `kc` on the commutes and outings made at the country
/// pair's factor, and for each hand-listed pair of packs across it (border_pairs.json, ids in order) the factor its
/// commutes and outings were made at, over which they are held at 1.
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
    /// The world's `closed` list.
    pub(super) fn closed_of(list: &[String]) -> Result<Vec<(String, String)>, String> {
        let mut v = list.iter().map(|s| border_pair(s).ok_or_else(|| format!("closed border {s:?} is not two country codes"))).collect::<Result<Vec<_>, _>>()?;
        v.sort();
        v.dedup();
        Ok(v)
    }
    /// A table as `MarketPacks::set_borders` takes it, `{"A|B": [k, kc, {"x|y": f}]}` (the last, the factors of the
    /// pack pairs across it, optional), each ratio finite and at least 0 and each factor finite and at least 0.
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
    /// per ordered pair of countries (`a * n + b`): what the long trips' border factor is multiplied by; empty: 1
    long: Vec<f64>,
    /// the same for commutes and everyday outings; empty: 1
    local: Vec<f64>,
    /// per ordered pair of places a hand-listed pair of packs holds: the same, held at 1 over the pair's own factor
    named: HashMap<(u32, u32), f64>,
}
impl Borders {
    /// `zones`: each place's pack id.
    pub(super) fn of(countries: &[String], b: &BorderIn, zones: &[&str]) -> Borders {
        let n = countries.len();
        let id = |c: &str| countries.iter().position(|x| x == c);
        let mut out = Borders { n, ..Borders::default() };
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
        for (a, c) in &b.closed {
            if let (Some(i), Some(j)) = (id(a), id(c)) {
                set(&mut out.long, i, j, 0.);
            }
        }
        // (a sandbox's ratio on a closed pair scales the rule's factor)
        let place = |z: &str| zones.iter().position(|x| *x == z);
        for ((a, c), r) in &b.table {
            if let (Some(i), Some(j)) = (id(a), id(c)) {
                set(&mut out.long, i, j, r.k);
                set(&mut out.local, i, j, r.kc);
                for ((x, y), &f) in &r.named {
                    // (a pair made at 0 has no trips to scale)
                    if let (Some(p), Some(q), true) = (place(x), place(y), f > 0.) {
                        out.named.insert((p as u32, q as u32), r.k.min(1. / f));
                        out.named.insert((q as u32, p as u32), r.k.min(1. / f));
                    }
                }
            }
        }
        out
    }
    /// The long trips' border factor `b` (the rule's) from a place in country `a` to one in `c`.
    #[inline(always)]
    pub(super) fn long_b(&self, b: f64, a: u32, c: u32) -> f64 {
        if self.long.is_empty() {
            return b;
        }
        let x = self.long[a as usize * self.n + c as usize];
        if x == 1. { b } else { (b * x).min(1.) }
    }
    /// Whether the long trips between countries `a` and `c` are not the rule's.
    #[inline(always)]
    pub(super) fn moved(&self, a: u32, c: u32) -> bool {
        !self.long.is_empty() && self.long[a as usize * self.n + c as usize] != 1.
    }
    pub(super) fn any_long(&self) -> bool {
        !self.long.is_empty()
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
    /// The rule's ground and far factors from place i to place j (`pair_trip_rule`'s before `Borders`).
    fn rule_b(&self, i: usize, j: usize) -> (f64, f64) {
        let (p, q) = (&self.places[i], &self.places[j]);
        if p.country == q.country {
            let [kr, kt] = self.rule.domestic_of(&self.countries[p.country as usize]);
            (kr, kt)
        } else {
            let b = border_factor(&self.rule, &self.countries[p.country as usize], p.inc, &self.countries[q.country as usize]);
            (b, b)
        }
    }
    /// The rows' near totals were made with the rule's border factors: each near pair across a border `Borders` moves
    /// is multiplied by `near_scale`.
    pub(super) fn scale_near(&mut self) {
        if !self.borders.any_long() {
            return;
        }
        let moved: Vec<(u32, u32)> = self.near.keys().filter(|&&(p, q)| p != q && self.borders.moved(self.places[p as usize].country, self.places[q as usize].country)).copied().collect();
        for k in moved {
            let (was, s) = (self.near[&k], self.near_scale(k.0 as usize, k.1 as usize));
            self.near.insert(k, was * s);
        }
    }
    /// A near pair's trips both ways at the places' centres, with its border factors against the rule's.
    fn near_scale(&self, i: usize, j: usize) -> f64 {
        let (r, back) = (self.pr(i, j), self.pr(j, i));
        let (p, q) = (self.places[i].pair_rates(r.home), self.places[j].pair_rates(r.home));
        let by_rule = |r: PairRule, (bg, bt): (f64, f64)| PairRule { bg, bt, ..r };
        let (r0, back0) = (by_rule(r, self.rule_b(i, j)), by_rule(back, self.rule_b(j, i)));
        let both = |r: &PairRule, back: &PairRule, d: f64| self.directed_by(r, &p, &q, d) + self.directed_by(back, &q, &p, d);
        let at = |d: f64| (both(&r, &back, d), both(&r0, &back0, d));
        let (mut now, mut was) = at(r.km);
        // (centres nearer than the ground's onset: the curve is common to both ways, so judged where it is on)
        if was <= 0. {
            (now, was) = at(r.km.max(self.rule.onset_km[1]));
        }
        if was > 0. { now / was } else { 1. }
    }
}
