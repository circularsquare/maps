//! Join to station and Make a separate station (T-3964; notes/T-3444-design/02-station.md "The player can join and
//! split", 03-tools.md): with stations stored apart from their nodes (T-4043), a station takes another's stop nodes, or
//! one stop node gets a station of its own. A join is for the name: lines keep their stops, and upkeep and prices stay
//! per stop node, as before (each has its own platforms).

use super::*;
use crate::track::net::StationData;
use crate::track::perdir::WAY_WALK_M;

#[wasm_bindgen]
impl TrackApi {
    /// Join the station at stop node `node` (every stop node of it) to the station at `to`.
    /// The joined station keeps `to`'s name, fare and the rest a station shares, each stop node its own platforms; a
    /// pair of their stop nodes the player separated (T-4048) is let go in the same edit. Upgrades are unioned across
    /// both stations (T-5273): free and undoable when both are blueprints or already have the same upgrades, paid at
    /// once (the incremental cost of newly applied upgrades, final) when both are built and their upgrades differ.
    /// Refused (`Issue::Join*` / `OneTrackJoined`) unless a stop node of each is within the change walk (`WAY_WALK_M`),
    /// both are built or both blueprints, neither is a port or a BRT station, and a terminal is not combined with a
    /// one-track stop node. 0 done; 1 refused, or one station already.
    pub fn join_station(&mut self, node: u32, to: u32) -> u32 {
        let net = &self.w.net;
        let (Some(a), Some(b)) = (net.station_of(node), net.station_of(to)) else {
            return self.refuse(Issue::NoSuchNode { node: if net.is_station(node) { to } else { node } });
        };
        if a == b {
            self.money_short = None;
            self.issues.clear();
            return 1;
        }
        let (na, nb) = (net.station_nodes(a), net.station_nodes(b));
        let island_pairs = self.join_island_pairs(na, nb);
        let near = !island_pairs.is_empty()
            || na.iter().any(|&p| {
                nb.iter().any(|&q| {
                    let (dx, dy) = (net.node_x[p as usize] - net.node_x[q as usize], net.node_y[p as usize] - net.node_y[q as usize]);
                    dx.hypot(dy) <= WAY_WALK_M * net.k_at((net.node_y[p as usize] + net.node_y[q as usize]) / 2.0)
                })
            });
        let (ups_a, ups_b) = (net.station_upgrades(node), net.station_upgrades(to));
        let combined = ups_a | ups_b;
        let issue = if [node, to].iter().any(|&n| net.station_berth(n).is_some() || net.station_road(n).is_some()) {
            Some(Issue::JoinKind { node: to })
        } else if !near {
            Some(Issue::JoinFar { node: to })
        } else if net.station_built(node) != net.station_built(to) {
            Some(Issue::JoinBuilt { node: to })
        } else if combined & crate::track::upgrades::TERMINAL != 0 && na.iter().chain(nb.iter()).any(|&m| net.station_one(m) != 0) {
            Some(Issue::OneTrackJoined { node: to })
        } else {
            None
        };
        if let Some(i) = issue {
            return self.refuse(i);
        }
        let built = net.station_built(to);
        let Some(mut shared) = net.station_data(to) else { return self.refuse(Issue::NoSuchNode { node: to }) };
        shared.upgrades = combined;
        let mut ops = vec![];
        // Update `to`'s stop nodes first so their recorded `old` snapshot still holds `ups_b` for undo.
        for &q in nb {
            let Some(mut qd) = net.station_data(q) else { continue };
            let mut changed = qd.upgrades != combined;
            qd.upgrades = combined;
            if let Some((e, _)) = net.anchor_of(q) {
                for &(_, _, _, qb, sb, fb) in &island_pairs {
                    if qb == q {
                        changed |= across::wedge::lay_missing_face(net, &mut qd, e, sb, fb, true);
                    }
                }
            }
            if changed {
                ops.push(Op::Station { node: q, data: Some(qd) });
            }
        }
        for &m in na {
            let Some(d) = net.station_data(m) else { continue };
            let mut joined_d = StationData { id: Some(b), platform: d.platform, one: d.one, at: d.at, ..shared.clone() };
            if let Some((e, _)) = net.anchor_of(m) {
                for &(pa, sa, fa, _, _, _) in &island_pairs {
                    if pa == m {
                        across::wedge::lay_missing_face(net, &mut joined_d, e, sa, fa, true);
                    }
                }
            }
            ops.push(Op::Station { node: m, data: Some(joined_d) });
        }
        for &p in na {
            for &q in nb {
                if net.is_apart(p, q) {
                    ops.push(Op::Apart { pair: [p, q], on: false });
                }
            }
        }
        let op = Op::Batch(ops);
        if built && ups_a != ups_b { self.commit(op, EditMode::charged()) } else { self.run(op) }
    }

    /// Make a separate station: stop node `node` leaves its station for one of its own, starting with the name and
    /// the rest its station shared; one undoable edit, free, nothing refused (its lines keep their stops). 0 done; 1
    /// when it is its station's only stop node.
    pub fn separate_station(&mut self, node: u32) -> u32 {
        let net = &self.w.net;
        let (Some(s), Some(d)) = (net.station_of(node), net.station_data(node)) else { return self.refuse(Issue::NoSuchNode { node }) };
        if net.station_nodes(s).len() < 2 {
            self.money_short = None;
            self.issues.clear();
            return 1;
        }
        let id = net.next_station_id();
        self.run(Op::Station { node, data: Some(StationData { id: Some(id), ..d }) })
    }

    /// T-3964: `nodes` and every other stop node of their stations, each once, in order: an edit of a field a station
    /// shares (built, off, upgrades) goes to all of them, so it is priced and checked at each.
    pub(super) fn stop_nodes(&self, nodes: &[u32]) -> Vec<u32> {
        let net = &self.w.net;
        let mut out: Vec<u32> = Vec::with_capacity(nodes.len());
        for &n in nodes {
            let all = net.station_of(n).map(|s| net.station_nodes(s));
            for &m in all.filter(|a| !a.is_empty()).unwrap_or(std::slice::from_ref(&n)) {
                if !out.contains(&m) {
                    out.push(m);
                }
            }
        }
        out
    }

    /// T-3964: the stations with more than one stop node: each stop node after its station's first with that first,
    /// node pairs, flat. The app's complexes take them as passages (`complexes.rs` makes a station one complex).
    pub fn station_stop_joins(&self) -> Vec<u32> {
        let net = &self.w.net;
        let mut out = vec![];
        for n in 0..net.node_count() as u32 {
            let Some(s) = net.station_of(n) else { continue };
            match net.station_nodes(s).first() {
                Some(&f) if f != n => out.extend([f, n]),
                _ => {}
            }
        }
        out
    }
}
