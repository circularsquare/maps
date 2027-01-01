//! A crossover the game planned goes in the edit after which no line needs it (`Network::unused_planned`), but for those of
//! an offer the player took (`LineData::xo_taken`).

use super::history::Sketch;
use super::impact::LineImpact;
use super::reroute::Apply;
use super::*;
use std::collections::HashSet;

/// What `apply_checked` answers: the op that undoes the edit, what it touched and derived, and its impact rows.
pub(super) type Applied = (Op, super::net::Touch, super::net::Derived, Vec<LineImpact>);

/// Notes in `ran` the pieces that the lines `inverse` sets back ran over, and in `taken` the crossovers of the offers taken
/// for them. Whether it also changes a station for trains.
fn put_back(net: &Network, inverse: &Op, ran: &mut HashSet<u32>, taken: &mut Vec<u32>) -> bool {
    match inverse {
        Op::Batch(ops) => ops.iter().fold(false, |station, op| put_back(net, op, ran, taken) || station),
        Op::Line { data: Some(d), .. } | Op::RestoreLine { data: Some(d), .. } | Op::CarryLine { data: Some(d), .. } => {
            ran.extend(d.path.iter().chain(d.back.iter().flat_map(|b| &b.path)).map(|&p| path_edge(p)));
            taken.extend(&d.xo_taken);
            false
        }
        Op::Station { node, data: was } => {
            let trains_read = |d: &StationData| (d.platform, d.built, d.off, d.upgrades, d.one, d.at.clone());
            was.as_ref().map(trains_read) != net.station_data(*node).as_ref().map(trains_read)
        }
        _ => false,
    }
}

impl TrackWorld {
    /// Removes the game's planned crossovers that the edit `done` leaves unused, as part of it: its inverse brings them back.
    /// One the network refuses to let go stays, and the edit stands.
    pub(super) fn drop_unused_crossovers(&mut self, done: Applied, trial: bool) -> Applied {
        let (mut inv, mut t, mut der, mut rows) = done;
        if self.net.planned_by_game().next().is_none() {
            return (inv, t, der, rows);
        }
        let (mut ran, mut taken, mut changed, mut nodes) = (HashSet::new(), vec![], t.edges.iter().copied().collect::<HashSet<u32>>(), t.nodes.clone());
        if put_back(&self.net, &inv, &mut ran, &mut taken) {
            changed.extend(&der.recut_only);
            nodes.extend(&t.stations);
        }
        let mut ask = self.net.planned_to_ask(changed, &nodes, &t.lines, &ran);
        // (one of a taken offer can lie far from where its line ran, so it is asked about once no line holds it)
        ask.extend(self.net.not_taken(self.net.taken_planned(&taken).into_iter().map(|x| x.0).collect()));
        let unused = self.net.unused_planned(&ask, None);
        // (what a hover called off while it asked can't be read)
        if self.net.hover.signed() && self.net.hover.called_off() {
            return (inv, t, der, rows);
        }
        // (all in one pass, or each in its own where the network refuses them together)
        let mut tries = if unused.is_empty() { vec![] } else { vec![unused] };
        while let Some(xos) = tries.pop() {
            let ops = self.crossovers_off(&xos);
            let how = if trial { Apply::Trial { mend: false } } else { Apply::PutBack };
            if let Ok((back, t2, der2, rows2)) = self.apply_checked_once(Op::Batch(ops), how) {
                reroute::merge_derived(&mut t, &mut der, t2, der2);
                rows.extend(rows2);
                inv = Op::Batch(vec![back, inv]);
            } else if xos.len() > 1 {
                tries.extend(xos.into_iter().map(|xo| vec![xo]));
            }
        }
        (inv, t, der, rows)
    }

    /// The ops that take the crossovers `xos` off together.
    fn crossovers_off(&mut self, xos: &[u32]) -> Vec<Op> {
        let (mut sketched, mut ops) = (vec![], vec![]);
        for &xo in xos {
            self.drop_crossover_ops(xo, &mut sketched, &mut ops);
        }
        for sketch in sketched.into_iter().rev() {
            self.unsketch(sketch);
        }
        ops
    }

    /// Takes off the planned crossovers a save holds that none of its lines needs, before its services are built.
    pub(in crate::track) fn drop_loaded_crossovers(&mut self) {
        let planned = self.net.not_taken(self.net.planned_by_game().collect());
        let (mut sketched, mut ops) = (vec![], vec![]);
        for xo in self.net.unused_planned(&planned, None) {
            self.drop_crossover_ops(xo, &mut sketched, &mut ops);
        }
        self.keep(sketched);
    }

    /// Sketch removal of one crossover `xo` (clearing its links and rejoining the halves of any piece
    /// really split for it where compatible), appending ops and inverses.
    pub(in crate::track) fn drop_crossover_ops(&mut self, xo: u32, sketched: &mut Vec<Sketch>, ops_out: &mut Vec<Op>) {
        let (n1, n2, mid, linked) = {
            let net = &self.net;
            let (n1, n2) = (net.edge_a[xo as usize], net.edge_b[xo as usize]);
            let host = net.crossover(xo);
            let orphan = net.orphan_host(xo);
            let mid = host.as_ref().and_then(|r| r.only_host()).or(orphan);
            // (at a planned junction the linked end is the host itself, which was never cut)
            let linked = (host.is_none() && orphan.is_none()).then(|| {
                [n1, n2].map(|n| {
                    let xw = u32::from(n == n2);
                    let real = net.blueprint_host(n).is_none();
                    real.then(|| net.linked_ends(xo << 1 | xw, 0).first().map(|&(c, _)| (c >> 1, c & 1))).flatten()
                })
            });
            (n1, n2, mid, linked)
        };
        let mut del_ops = vec![Op::DeleteEdge { id: xo }];
        for n in [n1, n2] {
            if self.net.node_ports[n as usize].n == 1 && self.net.platform_len(n) == 0 {
                del_ops.push(Op::Node { id: n, data: None });
            }
        }
        del_ops.extend(self.unlink_ops(&[xo]));
        let Ok(inv1) = self.sketch(Op::Batch(del_ops.clone()), false) else { return };
        sketched.push(inv1);
        ops_out.extend(del_ops);
        if let Some(mid_e) = mid {
            if self.net.edge_ok(mid_e) {
                let mid_len = self.net.edge_len[mid_e as usize];
                if let Some((join_ops, _)) = self.unjoin_near(mid_e, mid_len * 0.5, mid_len * 0.5 + 0.01) {
                    if let Ok(inv2) = self.sketch(Op::Batch(join_ops.clone()), false) {
                        sketched.push(inv2);
                        ops_out.extend(join_ops);
                    }
                }
            }
        } else if let Some(linked) = linked {
            let mut join_ops = vec![];
            for (e, w) in linked.into_iter().flatten() {
                if !self.net.edge_ok(e) {
                    continue;
                }
                let s = if w == 0 { 0.0 } else { self.net.edge_len[e as usize] };
                if let Some((ops, _)) = self.unjoin_near_after(e, s, 1e-6, &join_ops) {
                    join_ops.extend(ops);
                }
            }
            if !join_ops.is_empty() {
                if let Ok(inv2) = self.sketch(Op::Batch(join_ops.clone()), false) {
                    sketched.push(inv2);
                    ops_out.extend(join_ops);
                }
            }
        }
    }

    /// T-3974: removing `gone` (a drawn crossover, `crossover_ops`) leaves a node where one of them was linked
    /// (`Join::Link`) a plain joint of two pieces of one track count whose tracks are each linked onto its own across:
    /// those links go, since the i-th onto i-th rule (`compile_node`) gives the same moves, so the two pieces can be
    /// joined into one again (`unjoin_near`). The ops setting those ends back to `Join::Auto`.
    pub(in crate::track) fn unlink_ops(&self, gone: &[u32]) -> Vec<Op> {
        let net = &self.net;
        let mut out: Vec<(u32, EdgeData)> = vec![];
        for &g in gone {
            for which in 0..2u32 {
                if !net.edge_recs[g as usize].recs().iter().any(|r| r.join[which as usize].is_link()) {
                    continue;
                }
                let p = &net.ports_at(net.end_node(g, which));
                let left: Vec<usize> = (0..p.n as usize).filter(|&j| !gone.contains(&(p.end[j] >> 1))).collect();
                let &[i, j] = &left[..] else { continue };
                let (ci, cj) = (p.end[i], p.end[j]);
                let (ri, rj) = (net.edge_recs[(ci >> 1) as usize].recs(), net.edge_recs[(cj >> 1) as usize].recs());
                if p.side[i] == p.side[j] || ci >> 1 == cj >> 1 || ri.len() != rj.len() {
                    continue;
                }
                // slot s carries on as slot s where both pieces run on the same way across, else as the mirror slot
                let along = |q: usize| (p.end[q] & 1 == 0) == (p.side[q] == 1);
                let flip = along(i) != along(j);
                let (wi, wj) = ((ci & 1) as usize, (cj & 1) as usize);
                let n = ri.len();
                let node = net.end_node(ci >> 1, wi as u32);
                let paired = |x: u32, y: u32| x != 0 && y != 0 && net.conns_at(node).contains(&(x.min(y), x.max(y)));
                if !(0..n).all(|s| {
                    let o = &rj[if flip { n - 1 - s } else { s }];
                    ri[s].join[wi].is_link() && o.join[wj].is_link() && paired(ri[s].end[wi], o.end[wj])
                }) {
                    continue;
                }
                for (e, w) in [(ci >> 1, wi), (cj >> 1, wj)] {
                    let k = match out.iter().position(|x| x.0 == e) {
                        Some(k) => k,
                        None => match net.edge_data(e) {
                            Some(d) => {
                                out.push((e, d));
                                out.len() - 1
                            }
                            None => continue,
                        },
                    };
                    for r in out[k].1.tracks.recs_mut() {
                        r.join[w] = crate::track::tracks::Join::Auto;
                    }
                }
            }
        }
        out.into_iter().map(|(id, d)| Op::Edge { id, data: Some(d) }).collect()
    }
}
