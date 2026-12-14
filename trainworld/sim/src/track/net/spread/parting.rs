use super::*;

pub(super) const EVEN_M: f64 = 1e-3;

// The range includes both approaches when a track is reached from both ends.
fn even_push(ranges: impl Iterator<Item = Option<(f64, f64)>>) -> Option<f64> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut first = None;
    for range in ranges {
        let (a, b) = range?;
        first.get_or_insert(a);
        lo = lo.min(a);
        hi = hi.max(b);
        if hi - lo >= EVEN_M { return None; }
    }
    first
}

impl Network {
    pub(super) fn leaves_bundle(&self, piece: u32, end: usize, count: usize) -> bool {
        count < self.edge_recs[piece as usize].recs().len() || self.parts_at(piece, end)
    }

    /// A loose continuation can carry one station's common shift, measured looking out of the joint.
    pub(crate) fn even_hold(&self, tracks: impl ExactSizeIterator<Item = (u32, usize, usize)>, split: Option<f64>) -> Option<f64> {
        let spreads = self.spread_all();
        let count = tracks.len();
        let mut station = None;
        even_push(tracks.map(|(e, end, slot)| {
            let len = self.edge_len[e as usize];
            let s = split.unwrap_or(if end == 0 { 0.0 } else { len });
            let key = self.edge_recs[e as usize].recs()[slot].key;
            // A branch or extension on an already held leg inherits the departure upstream.
            let (owner, push) = spreads.on(e).iter().map(|&i| &spreads.pushes[i])
                .find(|(_, p)| p.key == key && (
                    ((split.is_some() || p.s[0] < 0.0 || p.s[1] > len) && (p.s[0]..=p.s[1]).contains(&s))
                    || (split.is_none() && self.within_full_spread(p, end, s) && self.unconnected_end(e, end, slot) && self.leaves_bundle(e, end, count))
                ))?;
            if station.get_or_insert(*owner) != owner { return None; }
            let d = if end == 0 { -push.d } else { push.d };
            Some((d, d))
        }))
    }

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

    pub(super) fn first_even(&self, net: &Network, way: &Way, stop: Stop, full: f64) -> Option<usize> {
        way.legs.iter().position(|g| {
            if !g.leaves || g.at >= stop.dist() || g.at >= full + SPREAD_CLEAR_M { return false; }
            let slots = 0..net.edge_recs[g.piece as usize].recs().len();
            even_push(slots.map(|slot| self.0.get(&(g.piece, slot)).copied())).is_some()
        })
    }
}
