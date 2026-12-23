use super::*;

impl Capacity {
    /// T-517: the rates `want` (line, trains an hour) at one level, cut so that no limiting
    /// resource exceeds its capacity. Progressive filling: every line's rate grows in proportion
    /// to its wanted rate until a resource it uses fills; its lines then stop there. Lines not in
    /// `want` keep their rates and only take room. A rate that fits comes back unchanged.
    /// A wanted line takes room where it cannot be held back at the rate this fill gives it.
    pub fn fill(&self, net: &Network, want: &[(u32, f64)], lev: usize) -> Vec<f64> {
        let mut slot = vec![u32::MAX; net.line_count()];
        for (i, w) in want.iter().enumerate() {
            slot[w.0 as usize] = i as u32;
        }
        let lines: Vec<u32> = want.iter().map(|w| w.0).collect();
        self.read_lines(&lines, |rs| {
            let (rates, retry) = self.fill_pass(net, want, lev, &slot, rs, None);
            if retry { self.fill_pass(net, want, lev, &slot, rs, Some(&rates)).0 } else { rates }
        })
    }

    /// One pass of `fill` over the resources `rs`.
    fn fill_pass(&self, net: &Network, want: &[(u32, f64)], lev: usize, slot: &[u32], rs: &[u32], first_rates: Option<&[f64]>) -> (Vec<f64>, bool) {
        let mut retry = false;
        // per limiting resource: utilisation from fixed lines, and per wanted line its share per train an hour
        let mut res: Vec<(f64, Vec<(u32, f64)>)> = vec![];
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
            if !coef.is_empty() { res.push((fixed, coef)); }
        }
        let mut scale: Vec<Option<f64>> = vec![None; want.len()];
        loop {
            // the common scale at which each resource fills
            let at: Vec<f64> = res.iter().map(|(fixed, coef)| {
                let (mut used, mut grow) = (*fixed, 0.0);
                for &(s, a) in coef {
                    match scale[s as usize] {
                        Some(x) => used += want[s as usize].1 * a * x,
                        None => grow += want[s as usize].1 * a,
                    }
                }
                if grow > 0.0 { ((1.0 - used) / grow).max(0.0) } else { f64::INFINITY }
            }).collect();
            let first = at.iter().copied().fold(f64::INFINITY, f64::min);
            if first >= 1.0 { break; }
            for (k, (_, coef)) in res.iter().enumerate() {
                if at[k] <= first { for &(s, _) in coef { scale[s as usize].get_or_insert(first); } }
            }
        }
        // Floor cut rates to the largest f32 <= w.1 * s so callers storing `got as f32` never round rho above 1.0.
        let rates = want.iter().zip(&scale).map(|(w, x)| match *x {
            None => w.1,
            Some(s) => {
                let (raw, f) = (w.1 * s, (w.1 * s) as f32);
                (if f > 0.0 && (f as f64) > raw * (1.0 + 1e-12) { f32::from_bits(f.to_bits() - 1) } else { f }) as f64
            }
        }).collect();
        (rates, retry)
    }
}
