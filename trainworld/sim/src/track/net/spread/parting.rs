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

    pub(super) fn outward_length(&self, way: &[Leg], i: usize, side: usize, push: Push, full: f64, max: f64) -> Option<f64> {
        let part = way[i].at;
        let incoming = &way[i - 1];
        let (x, y, heading) = geom::pos_at(self.edge_pieces(incoming.piece), incoming.chain(part));
        let sign = if incoming.fwd == (side == 1) { push.d } else { -push.d }.signum();
        let (nx, ny) = (-heading.sin() * sign, heading.cos() * sign);
        let outward = |hold: f64, length: f64| {
            let mut trial = push;
            trial.s[side] += if side == 1 { hold } else { -hold };
            trial.l[side] = length;
            let reach = hold + length;
            let mut w = part;
            let mut previous = f64::NEG_INFINITY;
            for g in self.pushed_legs(way, reach, 1).skip(i - 1) {
                let p = self.on_leg(trial, g, side, push.s[side]);
                while w <= g.at + g.len {
                    let s = g.chain(w);
                    let (px, py, th) = geom::pos_at(self.edge_pieces(g.piece), s);
                    let off = self.track_laid_at(g.piece, p.key, s) + push_at(&p, s, self.edge_len[g.piece as usize]);
                    let offset = off * self.k_at(py);
                    let dist = ((px - x - offset * th.sin()) * nx + (py - y + offset * th.cos()) * ny) / self.k_at(y);
                    if dist < previous - 1e-3 { return false; }
                    if w == reach { return true; }
                    previous = dist;
                    w = (w + CLEAR_STEP_M).min(reach);
                }
            }
            true
        };
        if !outward(0.0, push.l[side]) {
            let mut length = full;
            while length <= max {
                if outward(part, length) { return Some(length); }
                length *= 1.1;
            }
        }
        None
    }
}
