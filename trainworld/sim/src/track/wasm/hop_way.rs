//! Whether trains can get from one station to another on the ways the tracks run, and which one-way track stops them.

use super::*;
use crate::track::compile::{TrackId, WAY_AB, WAY_BA};
use crate::track::net::{path_dir, path_part, with_part};
use crate::track::stubturn::{flip, Way};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HopWay {
    None,
    Reaches,
    Against(TrackId),
}

/// The tracks `hop_way` has still to look along, those with the fewest wrong ways first.
struct HopSearch<'a> {
    net: &'a Network,
    tram: bool,
    b: u32,
    targets: Vec<TrackId>,
    best: Vec<[u32; 2]>,
    cut_best: HashMap<(TrackId, u8, u32), u32>,
    queue: VecDeque<HopAt>,
    turned: HashSet<(PathEntry, Way)>,
}

/// A track, the way along it, the node it is joined at, the steps so far that break a way, and the first such track.
type HopAt = (TrackId, u8, u32, u32, Option<TrackId>);

impl HopSearch<'_> {
    fn at_end(&self, (t, dir, from): (TrackId, u8, u32)) -> bool {
        self.net.end_node(self.net.track(t).piece, u32::from(dir == WAY_BA)) == from
    }

    /// The fewest wrong ways to `at` so far. A start in the middle reaches only what is ahead of it.
    fn best(&self, at: (TrackId, u8, u32)) -> u32 {
        let whole = self.best[at.0 .0 as usize][usize::from(at.1 == WAY_BA)];
        if self.at_end(at) { whole } else { self.cut_best.get(&at).map_or(whole, |&c| c.min(whole)) }
    }

    fn offer(&mut self, item: HopAt) {
        let (t, dir, from, cost, _) = item;
        let at = (t, dir, from);
        if cost >= self.best(at) {
            return;
        }
        if self.at_end(at) {
            self.best[t.0 as usize][usize::from(dir == WAY_BA)] = cost;
        } else {
            self.cut_best.insert(at, cost);
        }
        if self.queue.front().is_none_or(|x| cost <= x.3) {
            self.queue.push_front(item);
        } else {
            self.queue.push_back(item);
        }
    }

    /// The first part a train on track `t` running `dir` from node `from` is on.
    fn leaving(&self, (t, dir, from): (TrackId, u8, u32)) -> PathEntry {
        let (net, tr, d) = (self.net, self.net.track(t), u32::from(dir == WAY_BA));
        match net.cut_at(from) {
            Some((e, k)) if e == tr.piece => with_part(net.track_entry(t, d), k + 1 - d),
            _ => net.leaving_port(from, tr.piece << 1 | d, tr.key),
        }
    }

    /// Runs the turns on one-way track (`StubTurns`) a train arriving on `p` may start: against the arrows only by the
    /// turn's own moves and by the rule of `ways_along`, then on along the track it comes out on. Whether one gets to `b` on
    /// the way. How it came onto `p` isn't followed, so its run may stand any way there.
    fn turn(&mut self, p: PathEntry, cost: u32, first_bad: Option<TrackId>) -> bool {
        let net = self.net;
        let on = |p: PathEntry, way: Way| net.stub_from(p).filter_map(move |q| Some((q, net.ways_along(p, [q], [&[]; 2])[way as usize]?)));
        let mut legs: Vec<(PathEntry, Way)> = net.ways_on(p).flat_map(|way| on(p, way)).collect();
        while let Some((q, way)) = legs.pop() {
            let Some(t) = net.entry_track(q).filter(|_| !net.edge_barred(path_edge(q), self.tram)) else { continue };
            if !self.turned.insert((q, way)) {
                continue;
            }
            let (from, to) = net.path_nodes(q);
            if net.track_of(q).is_some() {
                self.offer((t, if path_dir(q) == 0 { WAY_AB } else { WAY_BA }, from, cost, first_bad));
            } else if to == self.b && way != Way::Owes && self.targets.contains(&t) {
                return true;
            } else {
                legs.extend(on(q, way));
            }
        }
        false
    }
}

impl TrackApi {
    pub(super) fn one_way_station_tracks(&self, node: u32, tram: bool) -> Vec<TrackId> {
        let net = &self.w.net;
        if !net.node_ok(node) {
            return vec![];
        }
        let serves = |t: TrackId| -> bool {
            let tr = net.track(t);
            if tr.piece == u32::MAX || net.edge_barred(tr.piece, tram) {
                return false;
            }
            !net.by_track(node) || net.platform_on(node, t).is_some()
        };
        if let Some((e, _)) = net.anchor_of(node) {
            net.piece_tracks(e).filter(|&t| serves(t)).collect()
        } else {
            let mut out: Vec<TrackId> = net.node_compiled(node).ends.iter().map(|x| x.track).filter(|&t| serves(t)).collect();
            out.sort_unstable();
            out.dedup();
            out
        }
    }

    /// Tracks reachable from `t` across node `u`: stored `moves`, plus `turns` when `turns` is set
    /// (at a `turn_end` in `hop_way`, plus same-track reversal on `one_way_single` with `with_ways = false`
    /// so ignoring track ways recovers the turn `compile.rs` stripped), plus joined ends across an unusable
    /// node that isn't a station (`with_ways = false`). `visit` receives `(next_track, end_w, with_ways)`.
    fn track_steps(
        &self,
        t: TrackId,
        incoming: u32,
        u: u32,
        tram: bool,
        turns: bool,
        end_xo: bool,
        mut visit: impl FnMut(TrackId, u32, bool),
    ) {
        let net = &self.w.net;
        let track_ok = |tk: TrackId| -> bool {
            let tr = net.track(tk);
            tr.piece != u32::MAX && !net.edge_barred(tr.piece, tram)
        };
        let nt = net.node_compiled(u);
        let code = |x: &crate::track::compile::TrackEnd| net.port_end(u, x.port).0;
        let mine = |x: &crate::track::compile::TrackEnd| x.track == t && code(x) & 1 == incoming;
        for &(a, b) in nt.moves.iter().chain(nt.turns.iter().filter(|_| turns)) {
            let (x, y) = (&nt.ends[a as usize], &nt.ends[b as usize]);
            let next = if mine(x) { Some(y) } else if mine(y) { Some(x) } else { None };
            if let Some(next) = next.filter(|x| track_ok(x.track)) {
                visit(next.track, code(next) & 1, true);
            }
        }
        if turns {
            if end_xo {
                for ntk in net.piece_tracks(net.track(t).piece) {
                    if ntk != t && track_ok(ntk) {
                        visit(ntk, incoming, true);
                    }
                }
            }
            if net.one_way_single(net.track(t).piece) && track_ok(t) {
                visit(t, incoming, false);
            }
        }
        if net.platform_len(u) == 0 && net.node_unusable(u) != 0 {
            let p = net.ports_at(u);
            let at: Vec<_> = nt.ends.iter().map(|x| net.end_at(u, x)).collect();
            let connect = net.connector(u, &p, &at, true);
            for (a, _) in nt.ends.iter().enumerate().filter(|(_, x)| mine(x)) {
                for (b, y) in nt.ends.iter().enumerate() {
                    if connect(a, b) && track_ok(y.track) {
                        visit(y.track, code(y) & 1, false);
                    }
                }
            }
        }
    }

    /// Directed reach from station `a` to station `b` over stored moves (R9), turns on one-way track (`StubTurns`, a train
    /// standing at `a` too) and stored turns at `turn_end` nodes (plus multi-track turnback at a `turn_end` when `end_xo`
    /// is set, matching `net/cycle.rs`'s fresh run-end turnback crossover). A step a train can take costs 0; a step only
    /// allowed ignoring ways (R12: against a track's way, `one_way_single` reversal, or an unusable node's link) costs 1.
    /// Returns `Reaches` on a cost-0 path, `Against(tk)` with the first cost-1 track on a cheapest path, or `None` when
    /// not joined.
    pub(crate) fn hop_way(&self, a: u32, b: u32, tram: bool, end_xo: bool) -> HopWay {
        self.hop_search(a, b, tram, end_xo, true)
    }

    /// `hop_way` for a train passing through `a`, which can't turn there.
    pub(super) fn hop_way_through(&self, a: u32, b: u32, tram: bool) -> HopWay {
        self.hop_search(a, b, tram, false, false)
    }

    fn hop_search(&self, a: u32, b: u32, tram: bool, end_xo: bool, turn_at_a: bool) -> HopWay {
        let net = &self.w.net;
        let targets = self.one_way_station_tracks(b, tram);
        if targets.is_empty() {
            return HopWay::None;
        }
        if a == b {
            return HopWay::Reaches;
        }
        let a_anchored = net.anchor_of(a).is_some();
        let found = |first_bad: Option<TrackId>| first_bad.map_or(HopWay::Reaches, HopWay::Against);
        let mut search = HopSearch {
            net, tram, b, targets,
            best: vec![[u32::MAX; 2]; net.track_id_count()],
            cut_best: HashMap::new(), queue: VecDeque::new(), turned: HashSet::new(),
        };
        for t in self.one_way_station_tracks(a, tram) {
            let tr = net.track(t);
            for dir in [WAY_AB, WAY_BA] {
                if a_anchored || search.at_end((t, dir, a)) {
                    if turn_at_a && search.turn(flip(search.leaving((t, dir, a))), 0, None) {
                        return HopWay::Reaches;
                    }
                    let cost = u32::from(tr.way & dir == 0);
                    search.offer((t, dir, a, cost, (cost > 0).then_some(t)));
                }
            }
        }
        while let Some((t, dir, from, cost, first_bad)) = search.queue.pop_front() {
            if cost > search.best((t, dir, from)) {
                continue;
            }
            let e = net.track(t).piece;
            let incoming = u32::from(dir == WAY_AB);
            let parts = std::iter::successors(Some(search.leaving((t, dir, from))), |&p| {
                net.at_cut(p).then(|| with_part(p, if incoming == 1 { path_part(p) + 1 } else { path_part(p) - 1 }))
            });
            for part in parts {
                if net.path_nodes(part).1 == b && search.targets.contains(&t) {
                    return found(first_bad);
                }
                for p in net.windows_ahead(part) {
                    if search.turn(p, cost, first_bad) {
                        return found(first_bad);
                    }
                }
            }
            for u in net.nodes_ahead(from, e << 1 | (1 - incoming)) {
                self.track_steps(t, incoming, u, tram, net.turn_end(u), end_xo, |ntk, w, with_ways| {
                    let ndir = if w == 0 { WAY_AB } else { WAY_BA };
                    let bad = !with_ways || net.track(ntk).way & ndir == 0;
                    search.offer((ntk, ndir, u, cost + u32::from(bad), first_bad.or(bad.then_some(ntk))));
                });
            }
        }
        HopWay::None
    }
}
