//! What Construct owes for built track and stations it moves, and for platforms it holds back.

use super::*;

impl TrackWorld {
    /// T-4829: the held spread groups that `op` sets (a Station edit at any depth of Batches: Construct with a held
    /// way nests one, `plan_ops`), each group recorded once as its active members with each member's laid spread price
    /// now; empty unless a built station has held sides, so most edits cost nothing here.
    pub(super) fn held_spreads(&self, op: &Op) -> Vec<Vec<(u32, f64)>> {
        fn walk(net: &Network, op: &Op, out: &mut Vec<u32>) {
            match op {
                Op::Batch(v) => v.iter().for_each(|o| walk(net, o, out)),
                Op::Station { node, .. } if net.station_built(*node) && net.station_planned(*node) => {
                    let n = net.spread_node(*node);
                    if !out.contains(&n) {
                        out.push(n);
                    }
                }
                _ => {}
            }
        }
        let mut nodes = vec![];
        walk(&self.net, op, &mut nodes);
        let mut seen: Vec<u32> = vec![];
        let mut groups = vec![];
        for n in nodes {
            if seen.contains(&n) {
                continue;
            }
            let members = self.net.held_members(n, None).0;
            seen.extend(&members);
            groups.push(members.into_iter().map(|m| (m, self.net.built_spread_price(m))).collect());
        }
        groups
    }

    pub(super) fn held_refund(&self, held: &[Vec<(u32, f64)>], mp_before: Option<&MovePlanBefore>, refresh_delta: f64, mut bill: Option<&mut net::ConstructionBill>) -> f64 {
        let neighbours = if held.is_empty() { 0.0 } else { (-refresh_delta).max(0.0) };
        neighbours + held.iter().enumerate()
            .map(|(i, group)| {
                let (laid, after) = group
                    .iter()
                    .filter(|&&(n, _)| mp_before.is_none_or(|b| !b.stations.iter().any(|s| s.node == n)))
                    .fold((0.0, 0.0), |(l, a), &(n, b)| (l + b, a + self.net.built_spread_price(n)));
                let add = (laid - after).max(0.0);
                if let (Some(items), Some(&(n, _))) = (bill.as_deref_mut(), group.first()) {
                    items.held(&self.net, n as usize, add + if i == 0 { neighbours } else { 0.0 });
                }
                add
            })
            .sum::<f64>()
    }

    /// T-4864: when `op` applies items from `net.move_plan` (Construct or its quote), capture the pre-edit built
    /// costs of moved built pieces, moved built stations, crossings, passages, and junctions so `commit_with`
    /// charges Option A (full new price of moved pieces + base price of moved stations + new crossings/spreads,
    /// free upgrades, nothing refunded).
    pub(super) fn move_plan_before(&self, op: &Op) -> Option<MovePlanBefore> {
        let net = &self.net;
        if net.move_plan.is_empty() {
            return None;
        }
        fn find_plan<'a>(op: &'a Op, has_geom: &mut bool, splits: &mut Vec<(u32, u32)>) -> Option<&'a super::net::MovePlan> {
            match op {
                Op::MovePlan(p) => Some(p),
                Op::Node { .. } | Op::Edge { .. } | Op::Station { .. } => { *has_geom = true; None }
                Op::Split { edge, new_edge, .. } => { splits.push((*edge, *new_edge)); None }
                Op::Batch(v) => v.iter().fold(None, |acc, o| find_plan(o, has_geom, splits).or(acc)),
                _ => None,
            }
        }
        let (mut has_geom, mut splits) = (false, vec![]);
        let next = find_plan(op, &mut has_geom, &mut splits)?;
        if !has_geom {
            return None;
        }
        let applied_edges: Vec<u32> = net
            .move_plan
            .edges
            .keys()
            .copied()
            .filter(|e| !next.edges.contains_key(e) && net.edge_ok(*e))
            .collect();
        let applied_nodes: Vec<u32> = net
            .move_plan
            .nodes
            .keys()
            .copied()
            .filter(|n| !next.nodes.contains_key(n) && net.node_ok(*n))
            .collect();
        let applied_anchors: Vec<u32> = net
            .move_plan
            .anchors
            .keys()
            .copied()
            .filter(|m| !next.anchors.contains_key(m) && net.node_ok(*m))
            .collect();
        if applied_edges.is_empty() && applied_nodes.is_empty() && applied_anchors.is_empty() {
            return None;
        }
        let old_edges_built: f64 = applied_edges
            .iter()
            .filter(|&&e| net.edge_built[e as usize])
            .map(|&e| net.built_edge_cost(e))
            .sum();
        let mut cand_stations: Vec<u32> = vec![];
        for &n in applied_nodes.iter().chain(applied_anchors.iter()) {
            if net.platform_len(n) > 0 && net.station_built(n) {
                cand_stations.push(n);
            }
        }
        let mut scope_edges: Vec<u32> = applied_edges.clone();
        for &n in &applied_nodes {
            if net.node_ok(n) {
                scope_edges.extend(net.node_ports[n as usize].ends().iter().map(|&c| c >> 1));
            }
        }
        for m in net.anchors_touching(&scope_edges) {
            if net.station_built(m) {
                cand_stations.push(m);
            }
        }
        cand_stations.sort_unstable();
        cand_stations.dedup();
        let stations: Vec<MovedStationBefore> = cand_stations
            .into_iter()
            .map(|n| {
                let i = n as usize;
                let wet = || net.node_is_wet(i);
                MovedStationBefore {
                    node: n,
                    x: net.node_x[i],
                    y: net.node_y[i],
                    level: net.node_level[i],
                    base_built: net.station_base_built(i, wet),
                    spread_built: net.spread_split(n).1,
                    upgrades: net.upgrades_cost(i),
                }
            })
            .collect();
        let old_crossings_built = flat_crossings_built(net, &[], &[]);
        let old_passages_built = net.passages_cost(true);
        let junctions: Vec<(u32, f64)> = applied_nodes
            .iter()
            .filter(|&&n| net.priced_ends(n, |e| net.edge_built[e]) >= 3)
            .map(|&n| (n, super::cost::junction_cost(net.node_level[n as usize], net.node_flying[n as usize], net.node_is_wet(n as usize))))
            .collect();
        Some(MovePlanBefore { old_edges_built, stations, old_crossings_built, splits, old_passages_built, junctions })
    }

    /// `crossings`: what the built flat crossings of each of `before`'s pairs cost after the edit, read before its
    /// platform join (`flat_crossings_of`), which carries a piece's crossings onto the piece it joins.
    pub(super) fn move_plan_adjust(&self, before: &MovePlanBefore, crossings: &[f64]) -> f64 {
        let net = &self.net;
        let mut add = before.old_edges_built;
        for s in &before.stations {
            if !net.node_ok(s.node) {
                continue;
            }
            let i = s.node as usize;
            let moved = (net.node_x[i] - s.x).hypot(net.node_y[i] - s.y) > 0.5 || net.node_level[i] != s.level;
            // Upgrades are free on moved built stations (zero net effect even if dry/wet changed).
            let new_upgrades = net.upgrades_cost(i);
            add += s.upgrades - new_upgrades;
            // Spread never refunds if it shrank.
            let new_spread = net.spread_split(s.node).1;
            add += (s.spread_built - new_spread).max(0.0);
            if moved {
                // Full new base price of every moved built station.
                add += s.base_built;
            } else {
                let new_base = net.station_base_built(i, || net.node_is_wet(i));
                add += (s.base_built - new_base).max(0.0);
            }
        }
        for (&old_c, &new_c) in before.old_crossings_built.values().zip(crossings) {
            add += (old_c - new_c).max(0.0);
        }
        add += (before.old_passages_built - net.passages_cost(true)).max(0.0);
        for &(n, old_j) in &before.junctions {
            if net.node_ok(n) && net.priced_ends(n, |e| net.edge_built[e]) >= 3 {
                let new_j = super::cost::junction_cost(net.node_level[n as usize], net.node_flying[n as usize], net.node_is_wet(n as usize));
                add += (old_j - new_j).max(0.0);
            } else {
                add += old_j;
            }
        }
        add
    }
}

/// What the flat crossings between two built pieces cost, by piece pair (`move_plan_adjust`, `full_price`).
pub(crate) fn flat_crossings_built(net: &Network, splits: &[(u32, u32)], cuts: &[super::remap::TrackRemap]) -> std::collections::BTreeMap<(u32, u32), f64> {
    let root = super::remap::TrackRemap::cut_roots(splits, cuts);
    let mut out: std::collections::BTreeMap<(u32, u32), f64> = Default::default();
    for x in &net.crossings {
        if let super::net::CrossKind::Flat(lv) = x.kind {
            if net.edge_built[x.e1 as usize] && net.edge_built[x.e2 as usize] {
                let (a, b) = (root.get(&x.e1).copied().unwrap_or(x.e1), root.get(&x.e2).copied().unwrap_or(x.e2));
                *out.entry((a.min(b), a.max(b))).or_default() += super::cost::crossing_cost(lv, net.water_mask.is_water(x.x, x.y));
            }
        }
    }
    out
}

/// `flat_crossings_built` for each of `before`'s pairs (0 where none), none without.
pub(super) fn flat_crossings_of(net: &Network, before: Option<&MovePlanBefore>, cuts: &[super::remap::TrackRemap]) -> Vec<f64> {
    let Some(before) = before else { return vec![] };
    let now = flat_crossings_built(net, &before.splits, cuts);
    before.old_crossings_built.keys().map(|p| now.get(p).copied().unwrap_or(0.0)).collect()
}
