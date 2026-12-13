use super::*;

impl Network {
    pub(super) fn on_leg(&self, push: Push, g: &Leg, side: usize, end: f64) -> Push {
        let same = g.fwd == (side == 1);
        let at = |x: f64| if same { g.chain(0.0) + (x - end) } else { g.chain(0.0) - (x - end) };
        let [a, b] = push.s.map(at);
        let key = self.edge_recs[g.piece as usize].recs()[g.slot].key;
        if same {
            Push { piece: g.piece, key, s: [a, b], ..push }
        } else {
            Push { piece: g.piece, key, s: [b, a], d: -push.d, l: [push.l[1], push.l[0]], v: [push.v[1], push.v[0]] }
        }
    }

}

impl Leg {
    pub(super) fn signed(&self, d: f64, fwd: bool) -> f64 {
        if self.fwd == fwd { d } else { -d }
    }
}

// A slot reached from both ends counts once, but both pushes must agree.
#[derive(Default)]
pub(super) struct Leaving(std::collections::HashMap<(u32, usize), (f64, f64)>);

impl Leaving {
    pub(super) fn record(&mut self, way: &Way, stop: Stop, d: f64, fwd: bool) {
        for g in way.legs.iter().filter(|g| g.leaves && g.at < stop.dist()) {
            let push = g.signed(d, fwd);
            let range = self.0.entry((g.piece, g.slot)).or_insert((push, push));
            *range = (range.0.min(push), range.1.max(push));
        }
    }

    pub(super) fn first_even(&self, net: &Network, way: &Way, stop: Stop, full: f64) -> Option<f64> {
        way.legs.iter().find(|g| {
            if !g.leaves || g.at >= stop.dist() || g.at >= full + SPREAD_CLEAR_M { return false; }
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            (0..net.edge_recs[g.piece as usize].recs().len()).all(|slot| {
                let Some(&(a, b)) = self.0.get(&(g.piece, slot)) else { return false };
                lo = lo.min(a);
                hi = hi.max(b);
                hi - lo < 1e-3
            })
        }).map(|g| g.at)
    }
}
