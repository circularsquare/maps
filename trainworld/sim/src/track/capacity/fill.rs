use super::*;

/// How far under full a resource may come out on the rates lines already run and still carry them all: rates are stored
/// as f32, so a full track read back can be a hair over.
const BASE_FITS: f64 = 1.0 - 1e-6;

/// One limiting resource of a fill.
struct Limit {
    /// utilisation from the lines the fill can't hold back
    fixed: f64,
    /// per wanted line, its utilisation per train an hour
    coef: Vec<(u32, f64)>,
    /// whether it also limits on the rates the lines keep: a flat crossing or junction with trains on both sides then
    at_base: bool,
}

impl Capacity {
    /// T-517, T-7517: the rates `want` (line, trains an hour) at one level, cut so that no limiting
    /// resource exceeds its capacity. First come, first served: `base` (one per wanted line) is what each line already
    /// runs, and only the room left goes to what it wants past that. Where even those don't fit, or several lines want
    /// the same room, they are cut by the same percentage. An empty `base`: every line starts level.
    /// `next` (one per wanted line, or empty): the rate a line gets of the room left before any line gets more, which is what
    /// a line whose stops or route the edit changed ran before it.
    /// `ask` (one per wanted line, never under its `want`, or empty: the same): what lines short of room share it by, each
    /// still stopping at its `want`.
    /// Lines not in `want` keep their rates and only take room. A rate that fits comes back unchanged.
    /// A wanted line takes room where it cannot be held back at the rate this fill gives it.
    pub fn fill(&self, net: &Network, want: &[(u32, f64)], ask: &[f64], base: &[f64], next: &[f64], lev: usize) -> Vec<f64> {
        debug_assert!(ask.is_empty() || ask.len() == want.len());
        debug_assert!(base.is_empty() || base.len() == want.len());
        debug_assert!(next.is_empty() || next.len() == want.len());
        let mut slot = vec![u32::MAX; net.line_count()];
        for (i, w) in want.iter().enumerate() {
            slot[w.0 as usize] = i as u32;
        }
        let lines: Vec<u32> = want.iter().map(|w| w.0).collect();
        self.read_lines(&lines, |rs| {
            let (rates, retry) = self.fill_pass(net, want, ask, base, next, lev, &slot, rs, None);
            if retry { self.fill_pass(net, want, ask, base, next, lev, &slot, rs, Some(&rates)).0 } else { rates }
        })
    }

    /// One pass of `fill` over the resources `rs`.
    #[allow(clippy::too_many_arguments)]
    fn fill_pass(&self, net: &Network, want: &[(u32, f64)], ask: &[f64], base: &[f64], next: &[f64], lev: usize, slot: &[u32], rs: &[u32], first_rates: Option<&[f64]>) -> (Vec<f64>, bool) {
        let mut retry = false;
        let mut limits: Vec<Limit> = vec![];
        for r in rs.iter().map(|&r| r as usize).filter(|&r| self.limits(r)) {
            let (mut fixed, mut coef) = (0.0, vec![]);
            let single = self.res[r].kind == ResKind::SingleTrack;
            let rate = |u: &User| match slot[u.line as usize] {
                u32::MAX => net.line_tph[u.line as usize][lev] as f64,
                s => match first_rates {
                    Some(rates) if !self.caps(r, u) => rates[s as usize],
                    _ => want[s as usize].1,
                },
            };
            if !sides(self.users_of(r), self.res[r].kind, rate).iter().all(|&s| s) {
                continue;
            }
            for u in self.users_of(r) {
                let occ = occ_at(net.schedule(), self.users_of(r), single, u, lev);
                match slot[u.line as usize] {
                    s if s == u32::MAX || !self.caps(r, u) => {
                        retry |= s != u32::MAX;
                        fixed += rate(u) * occ / 3600.0;
                    }
                    s => match coef.iter_mut().find(|c: &&mut (u32, f64)| c.0 == s) {
                        Some(c) => c.1 += occ / 3600.0,
                        None => coef.push((s, occ / 3600.0)),
                    },
                }
            }
            if coef.is_empty() { continue; }
            // a new line's trains across a junction limit only the new line where the others met no one before
            let kept = |u: &User| match slot[u.line as usize] {
                s if s != u32::MAX && self.caps(r, u) => rate(u).min(base.get(s as usize).copied().unwrap_or(f64::INFINITY)),
                _ => rate(u),
            };
            let at_base = sides(self.users_of(r), self.res[r].kind, kept).iter().all(|&s| s);
            limits.push(Limit { fixed, coef, at_base });
        }
        let all: Vec<f64> = want.iter().map(|w| w.1).collect();
        let none = vec![0.0; want.len()];
        let ask = if ask.is_empty() { &all[..] } else { ask };
        let level = grow(limits.iter(), &none, ask, &all, 1.0);
        if level.iter().all(|x| x.is_none()) {
            return (all, retry);
        }
        // Floor cut rates to the largest f32 <= the rate so callers storing `got as f32` never round rho above 1.0.
        let floored = |raw: f64| {
            let f = raw as f32;
            (if f > 0.0 && (f as f64) > raw * (1.0 + 1e-12) { f32::from_bits(f.to_bits() - 1) } else { f }) as f64
        };
        if base.is_empty() {
            return (all.iter().zip(ask).zip(&level).map(|((w, a), x)| x.map_or(*w, |s| floored(a * s))).collect(), retry);
        }
        let keep: Vec<f64> = all.iter().zip(base).map(|(w, b)| w.min(*b)).collect();
        let cut = grow(limits.iter().filter(|l| l.at_base), &none, &keep, &keep, BASE_FITS);
        let mut rates: Vec<f64> = keep.iter().zip(&cut).map(|(k, x)| x.map_or(*k, |s| floored(k * s))).collect();
        // a line cut short in one round is on full track: nothing more for it in a later one
        let mut full: Vec<bool> = cut.iter().map(|x| x.is_some()).collect();
        let next: Vec<f64> = all.iter().zip(next).map(|(w, n)| w.min(*n)).collect();
        for (up_to, by) in [(&next[..], &next[..]), (&all[..], ask)].into_iter().filter(|u| !u.0.is_empty()) {
            let room = |to: &[f64]| -> Vec<f64> { (0..want.len()).map(|i| if full[i] { 0.0 } else { (to[i] - rates[i]).max(0.0) }).collect() };
            let (most, more) = (room(up_to), room(by));
            let got = grow(limits.iter(), &rates, &more, &most, 1.0);
            for i in (0..want.len()).filter(|&i| most[i] > 0.0) {
                full[i] = got[i].is_some();
                rates[i] = match got[i] {
                    None => up_to[i],
                    Some(s) if s <= 0.0 => rates[i],
                    Some(s) => floored(rates[i] + more[i] * s),
                };
            }
        }
        (rates, retry)
    }
}

/// Progressive filling: from the rates `from`, every line grows in proportion to its `more` until a resource it uses
/// fills; its lines then stop there. A line that has grown by its `most` (at most its `more`) stops too. The share of its
/// `more` each line stopped by a resource gets, None for all of its `most`. A resource that takes `fits` of it takes all, and
/// one already full (`FULL_RHO`) none: what rounding leaves on it would be a train a year.
fn grow<'a>(limits: impl Iterator<Item = &'a Limit>, from: &[f64], more: &[f64], most: &[f64], fits: f64) -> Vec<Option<f64>> {
    let limits: Vec<&Limit> = limits.collect();
    // the scale at which each line has its `most`
    let ends: Vec<f64> = more.iter().zip(most).map(|(a, m)| if m < a { m / a } else { 1.0 }).collect();
    let mut scale: Vec<Option<f64>> = vec![None; more.len()];
    loop {
        // the common scale at which each resource fills
        let at: Vec<f64> = limits.iter().map(|l| {
            let (mut used, mut grow) = (l.fixed, 0.0);
            for &(s, a) in &l.coef {
                used += from[s as usize] * a;
                match scale[s as usize] {
                    Some(x) => used += more[s as usize] * a * x,
                    None => grow += more[s as usize] * a,
                }
            }
            if grow <= 0.0 { return f64::INFINITY; }
            let share = (1.0 - used) / grow;
            if share < fits && used >= FULL_RHO { 0.0 } else { share.max(0.0) }
        }).collect();
        let first = at.iter().copied().fold(f64::INFINITY, f64::min);
        if first >= fits { return scale.iter().zip(&ends).map(|(x, end)| x.filter(|x| x < end)).collect(); }
        let end = (0..ends.len()).filter(|&s| scale[s].is_none()).map(|s| ends[s]).fold(1.0, f64::min);
        if end <= first {
            for s in (0..ends.len()).filter(|&s| ends[s] <= end) { scale[s].get_or_insert(end); }
            continue;
        }
        for (l, _) in limits.iter().zip(&at).filter(|x| *x.1 <= first) {
            for &(s, _) in &l.coef { scale[s as usize].get_or_insert(first); }
        }
    }
}
