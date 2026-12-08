use super::*;

/// The lines an op sets, where it sets nothing but lines' trains, headways and rows; None for any
/// other op (track, stations, the game's rows or hours, a line's path).
pub(super) fn op_lines(op: &Op) -> Option<Vec<u32>> {
    match op {
        Op::TrainCounts { id, .. } | Op::AutoTrains { id, .. } | Op::Weekend { id, .. } | Op::Extra { id, .. } => Some(vec![*id]),
        Op::Nudge(v) => Some(v.iter().map(|x| x.line).collect()),
        Op::MoveTrain { line, .. } => Some(vec![*line]),
        Op::AutoSpace { id, .. } | Op::DailySchedule { id, .. } => Some(vec![*id]),
        Op::Batch(v) => v.iter().map(op_lines).collect::<Option<Vec<_>>>().map(|v| v.concat()),
        _ => None,
    }
}

/// T-4771: the data the last op in `ops` setting line `l` gives it (inside batches too; None inside where it removes the
/// line), to change in place; None where no op sets it.
pub(crate) fn last_line_mut(ops: &mut [Op], l: u32) -> Option<&mut Option<LineData>> {
    for o in ops.iter_mut().rev() {
        match o {
            Op::Line { id, data } if *id == l => return Some(data),
            Op::Batch(v) => {
                if let Some(d) = last_line_mut(v, l) {
                    return Some(d);
                }
            }
            _ => {}
        }
    }
    None
}

/// T-5418: the data the last op in `ops` setting line `l` gives it, as `last_line_mut`, to read.
pub(crate) fn last_line(ops: &[Op], l: u32) -> Option<&Option<LineData>> {
    ops.iter().rev().find_map(|o| match o {
        Op::Line { id, data } if *id == l => Some(data),
        Op::Batch(v) => last_line(v, l),
        _ => None,
    })
}

/// The kept return the last op in `ops` setting line `l`'s return gives it, as `last_line`.
pub(crate) fn last_back(ops: &[Op], l: u32) -> Option<&Option<RoutedBack>> {
    ops.iter().rev().find_map(|o| match o {
        Op::Back { id, back } if *id == l => Some(back),
        Op::Batch(v) => last_back(v, l),
        _ => None,
    })
}

/// T-5418: whether an op in `ops` (inside batches too) writes or removes piece `e`.
pub(crate) fn edge_set_in(ops: &[Op], e: u32) -> bool {
    ops.iter().any(|o| match o {
        Op::Edge { id, .. } => *id == e,
        Op::Batch(v) => edge_set_in(v, e),
        _ => false,
    })
}

/// T-4771: `ops`, an edit renaming platforms (`PlatformsAt::slots_moved`), with every line's platform picks renamed by the
/// same map `to` (`LineData::plats_moved`, `lines_renamed`).
pub(crate) fn plats_renamed(net: &Network, ops: &mut Vec<Op>, to: impl Fn(u32, u8, u8) -> (u8, u8)) {
    plats_renamed_after(net, ops, &[], to);
}

/// `plats_renamed` for `ops` applied after `prior` (`lines_renamed`).
pub(crate) fn plats_renamed_after(net: &Network, ops: &mut Vec<Op>, prior: &[Op], to: impl Fn(u32, u8, u8) -> (u8, u8)) {
    lines_renamed(
        net,
        ops,
        prior,
        |l| !net.line_plats(l).is_empty() || net.line_runs(l).iter().any(|r| r.iter().any(|s| s.side < 2 && s.place.is_some())),
        |d| d.plats_moved(&to),
    );
}

/// T-4819: `ops`, an edit joining pieces, with every line's one-way stops at the anchors `flipped` names (on a piece
/// that ran against the joined one) turned with their piece (`LineData::ones_flipped`), as `plats_renamed` does picks.
pub(crate) fn ones_flipped(net: &Network, ops: &mut Vec<Op>, flipped: impl Fn(u32) -> bool) {
    ones_flipped_after(net, ops, &[], flipped);
}

/// `ones_flipped` for `ops` applied after `prior` (`lines_renamed`).
pub(crate) fn ones_flipped_after(net: &Network, ops: &mut Vec<Op>, prior: &[Op], flipped: impl Fn(u32) -> bool) {
    lines_renamed(
        net,
        ops,
        prior,
        |l| net.line_ones(l).iter().any(|x| x.1 < 2 && flipped(x.0)) || net.line_runs(l).iter().any(|r| r.iter().any(|s| s.side < 2 && flipped(s.node))),
        |d| d.ones_flipped(&flipped),
    );
}

/// T-5591, T-5600: a station node turned round (its axis pointing the other way), as it stays on its tracks. Everything
/// stored by the axis turns: each `PlatformAt::Slot(s)`, counted from the axis's left, becomes count-1-s (`count` the
/// tracks of each piece there, equal at such a node, validate.rs), and each line's run stops there take the other side
/// and the place naming such a slot mirrored. `PlatformAt::On` keys do not depend on the axis. An edit turning one
/// sets each line it changes in its own `Op::Line` and re-pushes the kept return after it (`Op::Line` drops it), which
/// `lines_renamed` does not (`turned_ops`); a load turns them in place (`TrackWorld::turn_old_axes`).
pub(super) struct Turned {
    node: u32,
    count: u8,
    slots: Vec<u8>,
}

impl Turned {
    /// Station node `node`, which has track ends.
    pub(super) fn new(net: &Network, node: u32) -> Self {
        let count = net.edge_recs[(net.node_ports[node as usize].end[0] >> 1) as usize].n();
        let slots = net.station_data(node).map_or(vec![], |d| d.at.all().filter_map(|a| match a { PlatformAt::Slot(s) => Some(*s), _ => None }).collect());
        Turned { node, count, slots }
    }

    fn slot(&self, s: u8) -> u8 {
        if self.slots.contains(&s) && s < self.count { self.count - 1 - s } else { s }
    }

    /// The op setting its platforms on the mirrored slots; None where it has none by slot.
    pub(super) fn station(&self, net: &Network) -> Option<Op> {
        if self.slots.is_empty() {
            return None;
        }
        let mut d = net.station_data(self.node)?;
        for a in d.at.all_mut() {
            if let PlatformAt::Slot(s) = a {
                *s = self.slot(*s);
            }
        }
        Some(Op::Station { node: self.node, data: Some(d) })
    }

    /// A line's run stops at it turned. In an edit only `runs`: `ones` and `plats` are views `set_line` rebuilds from
    /// them (`sync_views`), and `LineData::ones_flipped` with `plats_moved` would leave a `plats` entry's side unturned
    /// beside its mirrored place.
    fn runs(&self, runs: &mut crate::track::runs::Runs) -> bool {
        let mut any = false;
        for s in runs.iter_mut().flatten().filter(|s| s.node == self.node && s.side < 2) {
            s.side ^= 1;
            s.place = s.place.map(|p| self.slot(p));
            any = true;
        }
        any
    }

    /// Line `l` as stored in `net` turned in place, outside any edit (a load): its runs and its views of them, `ones`
    /// and `plats`, which a save from before runs holds as its own until `migrate_runs` reads them. True where any
    /// changed.
    pub(super) fn stored_line(&self, net: &mut Network, l: usize) -> bool {
        let mut any = self.runs(&mut net.line_runs[l]);
        for x in net.line_ones[l].iter_mut().filter(|x| x.0 == self.node && x.1 < 2) {
            x.1 ^= 1;
            any = true;
        }
        for x in net.line_plats[l].iter_mut() {
            any |= self.plat(x);
        }
        any
    }

    /// A (station, side, place) platform pick turned where it is at it on a side; whether it is.
    pub(super) fn plat(&self, x: &mut (u32, u8, u8)) -> bool {
        let here = x.0 == self.node && x.1 < 2;
        if here {
            (x.1, x.2) = (x.1 ^ 1, self.slot(x.2));
        }
        here
    }
}

/// T-5655 (F2 of artifacts/trainworld/review/T-5600-fable-review.md): the ops turning everything stored by the axis of
/// each node in `turned` (`Turned`): its slots, and each line stopping there on a side in its own `Op::Line`, its kept
/// return re-pushed after it, as `via_ops` writes a line.
pub(super) fn turned_ops(net: &Network, turned: &[Turned]) -> Vec<Op> {
    let mut ops: Vec<Op> = turned.iter().filter_map(|t| t.station(net)).collect();
    let stops_at = |l: u32| net.line_runs(l).iter().flatten().any(|s| turned.iter().any(|t| t.node == s.node));
    for (l, mut d) in (0..net.line_count() as u32).filter(|&l| stops_at(l)).filter_map(|l| Some((l, net.line_data(l)?))) {
        if turned.iter().fold(false, |any, t| t.runs(&mut d.runs) | any) {
            ops.push(Op::Line { id: l, data: Some(d) });
            ops.extend(net.line_back[l as usize].clone().map(|b| Op::Back { id: l, back: Some(b) }));
        }
    }
    ops
}

/// `ops` with `rename` applied to each line `has` names: in the batch's own op for the line where it has one, so its
/// other changes stay, else in an op of its own after the rest where `rename` changed it. `ops` apply after `prior` (ops
/// of the same edit), so a line `prior` sets is renamed from what `prior` leaves it, never from the network as it was.
fn lines_renamed(net: &Network, ops: &mut Vec<Op>, prior: &[Op], has: impl Fn(u32) -> bool, rename: impl Fn(&mut LineData) -> bool) {
    for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l)) {
        let earlier = last_line(prior, l);
        if earlier.is_none() && !has(l) {
            continue;
        }
        match last_line_mut(ops, l) {
            Some(Some(d)) => {
                rename(d);
            }
            Some(None) => {}
            None => {
                let Some(mut d) = earlier.map_or_else(|| net.line_data(l), Clone::clone) else { continue };
                if rename(&mut d) {
                    ops.push(Op::Line { id: l, data: Some(d) });
                }
            }
        }
    }
}

/// T-4048: `op` sets only links and separated pairs, each already as it would set it.
pub(super) fn pairs_as_set(net: &Network, op: &Op) -> bool {
    match op {
        Op::Link { pair, on } => net.links.contains(&[pair[0].min(pair[1]), pair[0].max(pair[1])]) == *on,
        Op::Apart { pair, on } => net.is_apart(pair[0], pair[1]) == *on,
        Op::Batch(v) => !v.is_empty() && v.iter().all(|o| pairs_as_set(net, o)),
        _ => false,
    }
}

/// `next` folded into `all`: what either touched, costs from the first before and the last after.
pub(super) fn merge_results(all: &mut Option<EditResult>, next: EditResult) {
    let Some(a) = all.as_mut() else {
        *all = Some(next);
        return;
    };
    merge_dirty(&mut a.dirty, next.dirty);
    a.cost_after = next.cost_after;
    a.built_after = next.built_after;
    a.charge += next.charge;
}

/// What `n` touched put with `d`.
pub(crate) fn merge_dirty(d: &mut Dirty, n: Dirty) {
    fn join(a: &mut Vec<u32>, b: Vec<u32>) {
        a.extend(b);
        a.sort_unstable();
        a.dedup();
    }
    join(&mut d.edges, n.edges);
    join(&mut d.nodes, n.nodes);
    d.crossings.extend(n.crossings);
    join(&mut d.resources, n.resources);
    join(&mut d.lines, n.lines);
    join(&mut d.service.rebuilt, n.service.rebuilt);
    join(&mut d.service.recomputed, n.service.recomputed);
    join(&mut d.service.shared, n.service.shared);
    join(&mut d.service.demand, n.service.demand);
}

/// T-4272: whether an applied edit, by `inv` its inverse (which holds each line it set as it was), made or removed a line
/// or set one's trains, headways, rates, rows or twin: a twin made or let go with its parent's trains halved or doubled
/// (T-3333, `apply_rerouted`). What the services and the undo read ahead of an edit (`Ahead`, `line_rates_all`) is
/// read only after an answered edit applied (`settle_owed`), which is the same only where it set none of that: a line
/// moved through a new station or around a split keeps it all.
pub(super) fn sets_rates(net: &Network, inv: &Op) -> bool {
    match inv {
        Op::Batch(v) => v.iter().any(|o| sets_rates(net, o)),
        Op::Line { id, data } => {
            match (data, net.line_data(*id)) {
                (Some(was), Some(now)) => !was.same_service(&now),
                (None, None) => false,
                _ => true,
            }
        }
        _ => false,
    }
}

/// T-3646: per line whose `LineRates` moved from `before` to `after`: the line, its rates after and before.
pub(super) fn rates_moved(before: &[Option<LineRates>], after: &[Option<LineRates>]) -> Vec<(u32, Option<LineRates>, Option<LineRates>)> {
    (0..before.len().max(after.len())).filter_map(|l| {
        let (b, a) = (before.get(l).cloned().flatten(), after.get(l).cloned().flatten());
        (b != a).then_some((l as u32, a, b))
    }).collect()
}

/// A line's departure split where the table does not reach it (as a load grows it).
pub(super) const SPLIT_NONE: [f32; SLOTS] = [0.5; SLOTS];

/// `v[l] = x`, growing `v` with `none` only where `x` is not `none` (`LineRates` reads a table
/// that does not reach a line as `none`).
pub(super) fn put_at<T: Copy + PartialEq>(v: &mut Vec<T>, l: usize, x: T, none: T) {
    if v.len() <= l {
        if x == none { return; }
        v.resize(l + 1, none);
    }
    v[l] = x;
}

impl TrackWorld {
    /// T-5170: recompute and store station spreads for platform edits in `plan` (refreshing affected already-spread
    /// neighbors' S lengths on their existing pieces only, never re-spreading them against newly drawn track). Returns
    /// `NoRoomToSpread` issues only for real platform edits (and nearby stations' held-until-Construct spreads).
    pub(super) fn apply_spread_updates(
        &mut self,
        plan: SpreadPlan,
        followed_stations: &[u32],
        validate: bool,
        inv: &mut Op,
        t: &mut super::net::Touch,
        der: &mut super::net::Derived,
    ) -> Vec<Issue> {
        let mut spread_issues = vec![];
        let mut soft: Vec<u32> = followed_stations.to_vec();
        soft.extend_from_slice(&plan.surviving_nodes);
        let mut resized_refresh: Vec<u32> = vec![];
        for &e in &plan.resized_edges {
            if self.net.edge_ok(e) {
                for m in self.net.anchors_on(e) {
                    if !self.net.stored_spread(m).is_empty() {
                        resized_refresh.push(m);
                    }
                }
            }
        }
        if plan.laid_validate.is_empty()
            && soft.is_empty()
            && plan.old_partners.is_empty()
            && plan.s_refresh.is_empty()
            && resized_refresh.is_empty()
            && plan.planned_validate.is_empty()
            && plan.planned_neighbors.is_empty()
        {
            return spread_issues;
        }
        // Existing stations whose stored spread on a track is overlapped by any newly placed/edited station's platform
        // (including S + SPREAD_CLEAR_M): after storing the new station's spread, strictly refresh these neighbors' S
        // lengths on their existing pieces so their facing S can shorten (or seam) cleanly, or refuse with NoRoomToSpread.
        let hit_others: Vec<u32> = if plan.laid_validate.is_empty() {
            vec![]
        } else {
            let mut val_roots: Vec<u32> = plan
                .laid_validate
                .iter()
                .filter(|&&n| self.net.node_ok(n))
                .map(|&n| self.net.spread_node(n))
                .collect();
            val_roots.sort_unstable();
            val_roots.dedup();
            self.spread_zone_hits(&val_roots, &val_roots, false)
        };
        let mut done: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut spread_ops: Vec<Op> = vec![];
        let mut seamed_neighbors: Vec<u32> = vec![];

        let record_result = |net: &Network,
                             sn: u32,
                             cluster: Vec<u32>,
                             res: Result<Vec<super::net::Push>, Issue>,
                             seamed: Vec<u32>,
                             strict: bool,
                             done: &mut std::collections::HashSet<u32>,
                             ops: &mut Vec<Op>,
                             seamed_out: &mut Vec<u32>,
                             issues: &mut Vec<Issue>| {
            match res {
                Ok(pushes) => {
                    let leader = cluster.first().copied().unwrap_or(sn);
                    if net.stored_spread(leader) != pushes.as_slice() {
                        ops.push(Op::Spread { node: leader, pushes });
                    }
                    for &m in cluster.iter().skip(1) {
                        if !net.stored_spread(m).is_empty() {
                            ops.push(Op::Spread { node: m, pushes: vec![] });
                        }
                    }
                    for &m in &cluster {
                        done.insert(m);
                    }
                    seamed_out.extend(seamed);
                }
                Err(i) => {
                    if strict {
                        issues.push(i);
                    }
                    done.insert(sn);
                }
            }
        };

        let process_full = |net: &Network, nodes: &[u32], strict: bool, skip_clear: &[u32], done: &mut std::collections::HashSet<u32>, ops: &mut Vec<Op>, seamed_out: &mut Vec<u32>, issues: &mut Vec<Issue>| {
            let mut roots: Vec<u32> = nodes.iter().filter(|&&n| net.node_ok(n)).map(|&n| net.spread_node(n)).collect();
            roots.sort_unstable();
            roots.dedup();
            for sn in roots {
                if done.contains(&sn) || !net.node_ok(sn) {
                    continue;
                }
                if !net.station_faced(sn) {
                    if !net.stored_spread(sn).is_empty() {
                        ops.push(Op::Spread { node: sn, pushes: vec![] });
                    }
                    done.insert(sn);
                    continue;
                }
                let (cluster, res, seamed) = net.compute_station_spread_excluding(sn, false, skip_clear);
                record_result(net, sn, cluster, res, seamed, strict, done, ops, seamed_out, issues);
            }
        };

        let process_s_only = |net: &Network, nodes: &[u32], strict: bool, done: &mut std::collections::HashSet<u32>, ops: &mut Vec<Op>, seamed_out: &mut Vec<u32>, issues: &mut Vec<Issue>| {
            let mut roots: Vec<u32> = nodes.iter().filter(|&&n| net.node_ok(n)).map(|&n| net.spread_node(n)).collect();
            roots.sort_unstable();
            roots.dedup();
            for sn in roots {
                if done.contains(&sn) || !net.node_ok(sn) {
                    continue;
                }
                if !net.station_faced(sn) {
                    if !net.stored_spread(sn).is_empty() {
                        ops.push(Op::Spread { node: sn, pushes: vec![] });
                    }
                    done.insert(sn);
                    continue;
                }
                let (cluster, res, seamed) = net.refresh_stored_spread_s(sn, &[]);
                record_result(net, sn, cluster, res, seamed, strict, done, ops, seamed_out, issues);
            }
        };

        process_full(&self.net, &plan.laid_validate, validate, &hit_others, &mut done, &mut spread_ops, &mut seamed_neighbors, &mut spread_issues);
        process_full(&self.net, &soft, false, &[], &mut done, &mut spread_ops, &mut seamed_neighbors, &mut spread_issues);

        if !spread_ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(spread_ops)) {
                merge_derived(t, der, t2, der2);
                *inv = Op::Batch(vec![inv2, std::mem::replace(inv, Op::Batch(vec![]))]);
            }
        }
        // Second pass (after edited stations' spreads are stored): refresh overlapped neighbors (strict, S-only),
        // former cluster partners (restricted to old cluster pieces), shortened/seamed/resized neighbors (S-only),
        // and stations newly seamed onto (S-only). None of these pull in parallel track drawn since.
        if spread_issues.is_empty()
            && (!hit_others.is_empty()
                || !plan.old_partners.is_empty()
                || !plan.s_refresh.is_empty()
                || !resized_refresh.is_empty()
                || !seamed_neighbors.is_empty())
        {
            let mut adj_ops = vec![];
            let mut extra_seamed = vec![];
            if !hit_others.is_empty() {
                process_s_only(&self.net, &hit_others, validate, &mut done, &mut adj_ops, &mut extra_seamed, &mut spread_issues);
            }
            if spread_issues.is_empty() {
                for (m, old_pieces) in &plan.old_partners {
                    if !self.net.node_ok(*m) {
                        continue;
                    }
                    let sm = self.net.spread_node(*m);
                    if done.contains(&sm) || !self.net.station_faced(sm) {
                        continue;
                    }
                    let (cluster, res, seamed) = self.net.compute_station_spread_in(sm, old_pieces, &[]);
                    record_result(&self.net, sm, cluster, res, seamed, false, &mut done, &mut adj_ops, &mut extra_seamed, &mut spread_issues);
                }
                if !plan.s_refresh.is_empty() {
                    process_s_only(&self.net, &plan.s_refresh, false, &mut done, &mut adj_ops, &mut extra_seamed, &mut spread_issues);
                }
                if !resized_refresh.is_empty() {
                    process_s_only(&self.net, &resized_refresh, false, &mut done, &mut adj_ops, &mut extra_seamed, &mut spread_issues);
                }
                seamed_neighbors.extend(extra_seamed);
                seamed_neighbors.sort_unstable();
                seamed_neighbors.dedup();
                if !seamed_neighbors.is_empty() {
                    let mut ignored = vec![];
                    process_s_only(&self.net, &seamed_neighbors, false, &mut done, &mut adj_ops, &mut ignored, &mut spread_issues);
                }
            }
            if !adj_ops.is_empty() && spread_issues.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(adj_ops)) {
                    merge_derived(t, der, t2, der2);
                    *inv = Op::Batch(vec![inv2, std::mem::replace(inv, Op::Batch(vec![]))]);
                }
            }
        }
        // Held platform-side changes on constructed stations (`face_plan` / `FACE_BLUEPRINT`): validate both edited
        // stations' planned spreads (including laid-edited stations that still have held sides) and nearby neighbors'
        // existing held spreads so Construct isn't refused later.
        if validate && spread_issues.is_empty() && (!plan.laid_validate.is_empty() || !plan.planned_validate.is_empty() || !plan.planned_neighbors.is_empty()) {
            let mut pv_roots: Vec<u32> = plan
                .planned_validate
                .iter()
                .chain(&plan.laid_validate)
                .filter(|&&n| self.net.node_ok(n))
                .map(|&n| self.net.spread_node(n))
                .filter(|&sn| self.net.station_planned(sn))
                .collect();
            pv_roots.sort_unstable();
            pv_roots.dedup();
            let mut pn_roots: Vec<u32> = plan
                .planned_neighbors
                .iter()
                .filter(|&&n| self.net.node_ok(n))
                .map(|&n| self.net.spread_node(n))
                .filter(|sn| pv_roots.binary_search(sn).is_err())
                .collect();
            pn_roots.sort_unstable();
            pn_roots.dedup();

            let mut pv_res: Vec<(u32, Vec<u32>, Vec<u32>, Vec<super::net::Push>)> = vec![];
            for sn in pv_roots {
                let (cluster, res, seamed) = self.net.compute_station_spread_full(sn, true);
                match res {
                    Ok(pushes) => pv_res.push((sn, cluster, seamed, pushes)),
                    Err(i) => spread_issues.push(i),
                }
            }
            let mut pn_res: Vec<(u32, Vec<u32>, Vec<u32>, Vec<super::net::Push>)> = vec![];
            if spread_issues.is_empty() {
                for sn in pn_roots {
                    if self.net.node_ok(sn) && self.net.station_planned(sn) {
                        let (cluster, res, seamed) = self.net.compute_station_spread_full(sn, true);
                        match res {
                            Ok(pushes) => pn_res.push((sn, cluster, seamed, pushes)),
                            Err(i) => spread_issues.push(i),
                        }
                    }
                }
            }
            // Pairwise clearance when an edited station's held plan meets another station's held plan.
            if spread_issues.is_empty() && !pv_res.is_empty() && pv_res.len() + pn_res.len() > 1 {
                for (i, (sn, cluster, seamed, pushes)) in pv_res.iter().enumerate() {
                    if pushes.is_empty() {
                        continue;
                    }
                    let mut bad = false;
                    for (om, ocluster, oseamed, opushes) in pv_res.iter().skip(i + 1).chain(pn_res.iter()) {
                        if opushes.is_empty()
                            || cluster.contains(om)
                            || ocluster.contains(sn)
                            || seamed.contains(om)
                            || oseamed.contains(sn)
                        {
                            continue;
                        }
                        if !self.net.spread_clear_pushes(pushes, opushes) {
                            bad = true;
                            break;
                        }
                    }
                    if bad {
                        spread_issues.push(Issue::NoRoomToSpread { node: *sn });
                    }
                }
            }
            // T-5461: Construct lays held platforms and then strictly refits the S of every other station whose stored
            // spread zone they sit in (`hit_others`), so that refit must already fit now or Construct would be refused.
            if spread_issues.is_empty() {
                for (sn, cluster, seamed, _) in &pv_res {
                    let mut skip: Vec<u32> = cluster.iter().chain(seamed).copied().collect();
                    skip.sort_unstable();
                    skip.dedup();
                    for o in self.spread_zone_hits(&[*sn], &skip, true) {
                        if let Err(i) = self.net.refresh_stored_spread_s(o, &[]).1 {
                            spread_issues.push(i);
                            break;
                        }
                    }
                }
            }
        }
        spread_issues
    }

    /// Leaders of stations (not in sorted `skip`) whose stored spread, with its S and `SPREAD_CLEAR_M`, overlaps a
    /// platform of stations `roots` on the same track; `held` counts platforms still waiting for Construct too.
    fn spread_zone_hits(&self, roots: &[u32], skip: &[u32], held: bool) -> Vec<u32> {
        let mut plats: Vec<(u32, u8, f64, f64)> = vec![];
        for &sn in roots {
            let nodes: Vec<u32> = match self.net.station_of(sn) {
                Some(s) => self.net.station_nodes(s).to_vec(),
                None => vec![sn],
            };
            for m in nodes {
                let h = self.net.platform_len(m) as f64 / 2.0;
                for (_, p) in self.net.node_platforms(m) {
                    if let Some(PlatformAt::On { piece, key, mid, face }) = p.at() {
                        if self.net.edge_ok(piece) && (held || !super::net::face_blueprint(face)) {
                            plats.push((piece, key, mid - h, mid + h));
                        }
                    }
                }
            }
        }
        if plats.is_empty() {
            return vec![];
        }
        let mut out = vec![];
        for st in self.net.stations.iter().flatten() {
            if st.spread.is_empty() {
                continue;
            }
            let Some(&leader) = st.nodes.first() else { continue };
            if skip.binary_search(&leader).is_ok() {
                continue;
            }
            let hits = st.spread.iter().any(|q| {
                let qlo = q.s[0] - q.l[0] - super::params::SPREAD_CLEAR_M;
                let qhi = q.s[1] + q.l[1] + super::params::SPREAD_CLEAR_M;
                plats.iter().any(|&(pe, pk, lo, hi)| q.piece == pe && q.key == pk && hi > qlo + 1e-6 && lo < qhi - 1e-6)
            });
            if hits {
                out.push(leader);
            }
        }
        out
    }

    /// Apply without deriving or validating; returns the inverse. A failing batch is rolled back.
    pub(super) fn apply_raw(&mut self, op: Op) -> Result<Op, Issue> {
        let n = &mut self.net;
        Ok(match op {
            Op::Node { id, data } => Op::Node { id, data: n.set_node(id, data)? },
            Op::Edge { id, data } => {
                // T-5170: prune stored spread pushes referencing a deleted edge or removed track key (so reused IDs
                // never inherit stale pushes, and undo restores them cleanly).
                let pruned: Vec<(u32, Vec<super::net::Push>, Vec<super::net::Push>)> = match &data {
                    None => n
                        .stations
                        .iter()
                        .flatten()
                        .filter_map(|st| {
                            if !st.spread.iter().any(|p| p.piece == id) {
                                return None;
                            }
                            let &leader = st.nodes.first()?;
                            let next: Vec<_> = st.spread.iter().copied().filter(|p| p.piece != id).collect();
                            Some((leader, st.spread.clone(), next))
                        })
                        .collect(),
                    Some(d) => n
                        .stations
                        .iter()
                        .flatten()
                        .filter_map(|st| {
                            if !st.spread.iter().any(|p| p.piece == id && d.tracks.slot_of(p.key).is_none()) {
                                return None;
                            }
                            let &leader = st.nodes.first()?;
                            let next: Vec<_> = st
                                .spread
                                .iter()
                                .copied()
                                .filter(|p| p.piece != id || d.tracks.slot_of(p.key).is_some())
                                .collect();
                            Some((leader, st.spread.clone(), next))
                        })
                        .collect(),
                };
                let old = n.set_edge(id, data)?;
                if pruned.is_empty() {
                    Op::Edge { id, data: old }
                } else {
                    let mut back = vec![Op::Edge { id, data: old }];
                    for (leader, was, next) in pruned {
                        n.set_station_spread(leader, next);
                        back.push(Op::Spread { node: leader, pushes: was });
                    }
                    Op::Batch(back)
                }
            }
            Op::Station { node, data } => {
                let gone = data.is_none();
                // T-5170: if this op frees `node`'s station (removed, or leaving a 1-node station to join another),
                // capture its stored spread so undo restores it after recreating the station.
                let leaving_last = n.station(node).is_some_and(|st| {
                    st.nodes.len() == 1
                        && match &data {
                            None => true,
                            Some(d) => d.platform == 0 || d.id.is_some_and(|s| Some(s) != n.station_of(node)),
                        }
                });
                let was_spread = if leaving_last { n.stored_spread(node).to_vec() } else { vec![] };
                // T-4043: a node joining another station sets that station's fields, so the undo puts them back
                let joined = match &data {
                    Some(StationData { id: Some(s), .. }) if n.station_of(node) != Some(*s) => n.station_nodes(*s).first().and_then(|&m| Some((m, n.station_data(m)?))),
                    _ => None,
                };
                let inv = Op::Station { node, data: n.set_station(node, data)? };
                let inv = match joined {
                    Some((m, d)) => Op::Batch(vec![inv, Op::Station { node: m, data: Some(d) }]),
                    None => inv,
                };
                // T-4048: a station removed takes its links and separated pairs with it
                let (links, apart) = if gone { n.take_pairs(node) } else { (vec![], vec![]) };
                // T-4080, T-4083: the kept stops connected to it lose the connection, as passages, so a station later
                // made on the same node id is not connected; one left with no name and no connection that holds goes
                let cut: Vec<u32> = if gone {
                    n.keep_ids().filter(|&k| n.keep(k).unwrap().links.contains(&super::bus::keep::KeepLink::Station(node))).collect()
                } else {
                    vec![]
                };
                if links.is_empty() && apart.is_empty() && cut.is_empty() && was_spread.is_empty() {
                    inv
                } else {
                    let mut back = vec![inv];
                    if !was_spread.is_empty() {
                        back.push(Op::Spread { node, pushes: was_spread });
                    }
                    back.extend(links.into_iter().map(|pair| Op::Link { pair, on: true }));
                    back.extend(apart.into_iter().map(|pair| Op::Apart { pair, on: true }));
                    for k in cut {
                        let mut p = n.keep(k).unwrap().clone();
                        p.links.retain(|&l| l != super::bus::keep::KeepLink::Station(node));
                        let bare = p.name.trim().is_empty() && n.keep_links(k).is_empty();
                        back.push(Op::Keep { id: k, data: n.set_keep(k, (!bare).then_some(p))? });
                    }
                    Op::Batch(back)
                }
            }
            Op::Link { pair, on } => Op::Link { pair, on: n.set_pair(false, pair, on) },
            Op::Apart { pair, on } => Op::Apart { pair, on: n.set_pair(true, pair, on) },
            Op::Conns { node, conns } => {
                if !n.node_ok(node) {
                    return Err(Issue::NoSuchNode { node });
                }
                Op::Conns { node, conns: n.set_conns(node, conns) }
            }
            Op::Line { id, data } => {
                let gone = data.is_none();
                // T-3954: a return run the line kept goes back with it
                let kept = self.net.line_back.get(id as usize).cloned().flatten();
                // T-4547: a line removed takes its moved trains with it, one turned round (its first and last stops swapped)
                // keeps each in the other direction; the undo gives them back
                let was_moves = self.net.stored_moves(id as usize);
                let reversed = !gone && {
                    let new = data.as_ref().map_or(&[][..], |d| &d.stops[..]);
                    let old = if self.net.line_ok(id) { self.net.line_stops(id) } else { &[] };
                    old.len() >= 2 && old.iter().eq(new.iter().rev())
                };
                let new_moves: Option<Vec<Move>> = if was_moves.is_empty() {
                    None
                } else if gone {
                    Some(vec![])
                } else {
                    reversed.then(|| was_moves.iter().map(|m| Move { run: 1 - m.run.min(1), ..*m }).collect())
                };
                // T-5116: preserve an Exact daily timetable across deletion (undo restores it) and swap
                // directions when a two-way line's stops are reversed
                let was_daily = self.net.daily_of(id as usize).cloned();
                let swapped_daily = if reversed {
                    was_daily.as_ref().filter(|_| !data.as_ref().is_some_and(|d| d.one_way)).map(|d| {
                        let mut next = (**d).clone();
                        next.deps.swap(0, 1);
                        if let Some(w) = &mut next.weekend {
                            w.swap(0, 1);
                        }
                        std::rc::Rc::new(next)
                    })
                } else {
                    None
                };
                let old = self.net.set_line(id, data)?;
                let inv = if kept.is_some() && self.net.line_back.get(id as usize).cloned().flatten() != kept {
                    let mut v = vec![Op::Line { id, data: old.clone() }, Op::Back { id, back: kept }];
                    // T-5197: restoring `old` before `Op::Back` tidies `line_plats` without `kept.stops`; re-apply `old`
                    // once `line_back` is back so exact asymmetric lines keep return-only platform picks across undo.
                    if old.as_ref().is_some_and(|o| o.exact && o.plats.iter().any(|p| !o.stops.contains(&p.0))) {
                        v.push(Op::Line { id, data: old });
                    }
                    Op::Batch(v)
                } else {
                    Op::Line { id, data: old }
                };
                // T-3742: a line removed holds none of its rows; its undo holds them again
                let held = if gone { super::nudge::release(&mut self.net, id) } else { vec![] };
                let mut back = vec![inv];
                if !held.is_empty() {
                    back.push(Op::Nudge(held));
                }
                if let Some(list) = new_moves {
                    self.set_moves(id as usize, list);
                    back.push(Op::MoveTrain { line: id, moves: was_moves.to_vec() });
                }
                if gone {
                    if let Some(daily) = was_daily {
                        back.push(Op::DailySchedule { id, daily: Some(daily) });
                    }
                } else if let Some(next) = swapped_daily {
                    let prev = self.net.set_daily(id as usize, Some(next));
                    back.push(Op::DailySchedule { id, daily: prev });
                }
                if back.len() == 1 { back.pop().unwrap() } else { Op::Batch(back) }
            }
            Op::Nudge(set) => {
                // T-4547: the moves of the lines whose phase this sets (and their twins') go with their trains
                let shifted = self.shift_moves(&set);
                let inv = super::nudge::apply(&mut self.net, set)?;
                if shifted.is_empty() {
                    inv
                } else {
                    let mut back = vec![inv];
                    for (line, was, now) in shifted {
                        self.set_moves(line as usize, now);
                        back.push(Op::MoveTrain { line, moves: was });
                    }
                    Op::Batch(back)
                }
            }
            Op::MoveTrain { line, moves } => {
                if !self.net.line_ok(line) {
                    return Err(Issue::NoSuchLine { line });
                }
                let was = self.net.stored_moves(line as usize).to_vec();
                self.set_moves(line as usize, moves);
                Op::MoveTrain { line, moves: was }
            }
            Op::Back { id, back } => Op::Back { id, back: n.set_back(id, back)? },
            Op::AutoSpace { id, on } => {
                if !n.line_ok(id) {
                    return Err(Issue::NoSuchLine { line: id });
                }
                Op::AutoSpace { id, on: n.set_autospace(id as usize, on) }
            }
            Op::DailySchedule { id, daily } => {
                if !n.line_ok(id) {
                    return Err(Issue::NoSuchLine { line: id });
                }
                Op::DailySchedule { id, daily: n.set_daily(id as usize, daily) }
            }
            Op::MovePlan(plan) => Op::MovePlan(std::mem::replace(&mut n.move_plan, plan)),
            Op::Laid(_) => Op::Batch(vec![]),
            Op::Spread { node, pushes } => Op::Spread { node, pushes: n.set_station_spread(node, pushes) },
            Op::JoinSpread { target, parts } => {
                let mut changes: Vec<(u32, Vec<super::net::Push>, Vec<super::net::Push>)> = vec![];
                for st in n.stations.iter().flatten() {
                    if !st.spread.iter().any(|p| parts.iter().any(|x| x.0 == p.piece)) {
                        continue;
                    }
                    let Some(&leader) = st.nodes.first() else { continue };
                    let mut next: Vec<super::net::Push> = Vec::with_capacity(st.spread.len());
                    for &p in &st.spread {
                        let Some((_, flip, len_q, off, key_map)) = parts.iter().find(|x| x.0 == p.piece) else {
                            next.push(p);
                            continue;
                        };
                        let key = key_map.iter().find(|&&(ok, _)| ok == p.key).map_or(p.key, |&(_, nk)| nk);
                        let np = if !*flip {
                            super::net::Push { piece: target, key, s: [*off + p.s[0], *off + p.s[1]], d: p.d, l: p.l, v: p.v }
                        } else {
                            super::net::Push {
                                piece: target,
                                key,
                                s: [*off + (*len_q - p.s[1]), *off + (*len_q - p.s[0])],
                                d: -p.d,
                                l: [p.l[1], p.l[0]],
                                v: [p.v[1], p.v[0]],
                            }
                        };
                        let dup = next.iter().any(|q| {
                            q.piece == np.piece
                                && q.key == np.key
                                && (q.s[0] - np.s[0]).abs() < 0.5
                                && (q.s[1] - np.s[1]).abs() < 0.5
                                && (q.d - np.d).abs() < 1e-3
                                && (q.l[0] - np.l[0]).abs() < 0.5
                                && (q.l[1] - np.l[1]).abs() < 0.5
                        });
                        if !dup {
                            // Merge adjacent zero-S halves across a dissolved loose-end joint into one continuous push.
                            if let Some(q) = next.iter_mut().find(|q| {
                                q.piece == np.piece
                                    && q.key == np.key
                                    && (q.d - np.d).abs() < 1e-3
                                    && (((q.s[1] - np.s[0]).abs() < 0.5 && q.l[1] == 0.0 && np.l[0] == 0.0)
                                        || ((np.s[1] - q.s[0]).abs() < 0.5 && np.l[1] == 0.0 && q.l[0] == 0.0))
                            }) {
                                if (q.s[1] - np.s[0]).abs() < 0.5 {
                                    q.s[1] = np.s[1];
                                    q.l[1] = np.l[1];
                                    q.v[1] = np.v[1];
                                } else {
                                    q.s[0] = np.s[0];
                                    q.l[0] = np.l[0];
                                    q.v[0] = np.v[0];
                                }
                            } else {
                                next.push(np);
                            }
                        }
                    }
                    if next != st.spread {
                        changes.push((leader, st.spread.clone(), next));
                    }
                }
                let mut back = Vec::with_capacity(changes.len());
                for (leader, was, next) in changes {
                    n.set_station_spread(leader, next);
                    back.push(Op::Spread { node: leader, pushes: was });
                }
                Op::Batch(back)
            }
            Op::Keep { id, data } => Op::Keep { id, data: n.set_keep(id, data)? },
            Op::TrainCounts { id, trains, tph } => {
                let old = n.line_data(id).ok_or(Issue::NoSuchLine { line: id })?;
                n.set_tph(id, tph)?;
                n.line_trains[id as usize] = trains;
                n.line_auto[id as usize] = old.auto.filter(|_| trains.is_some());
                Op::TrainCounts { id, trains: old.trains, tph: old.tph }
            },
            Op::AutoTrains { id, auto, trains } => {
                let (old_auto, old_trains) = n.set_auto(id, auto, trains)?;
                Op::AutoTrains { id, auto: old_auto, trains: old_trains }
            },
            Op::Weekend { id, weekend } => Op::Weekend { id, weekend: n.set_weekend(id, weekend)? },
            Op::Rows { line, rows } => Op::Rows { line, rows: n.set_rows(line, rows)? },
            Op::Extra { id, x } => Op::Extra { id, x: n.set_extra(id, x)? },
            Op::Hours { line, cuts } => Op::Hours { line, cuts: n.set_hours(line, cuts)? },
            Op::Split { edge, s, node, new_edge } => {
                if n.node_ok(node) {
                    return Err(Issue::NoSuchNode { node });
                }
                if n.edge_ok(new_edge) {
                    return Err(Issue::NoSuchEdge { edge: new_edge });
                }
                let (nd, mut first, mut second) = n.split_plan(edge, s)?;
                first.b = node;
                second.a = node;
                // T-4037: the anchors on the piece by their records (a batch's ops before this one are not derived)
                let anchors = n.anchors_by_record(edge);
                let has_spread = n.stations.iter().flatten().any(|st| st.spread.iter().any(|p| p.piece == edge));
                let has_ease = !n.edge_recs[edge as usize].eases().is_empty();
                // where the split falls on the piece (its geometry does not change; lengths are derived later)
                // (from the pieces as the vertices fit them: after an earlier op of the batch on this piece, such as a join
                // or an earlier split in the same batch, the stored pieces are the old ones or empty)
                let (len1, orig_len) = if anchors.is_empty() && !has_spread && !has_ease && !n.edge_pieces(edge).is_empty() {
                    (n.project(edge, nd.x, nd.y).0, n.edge_len[edge as usize])
                } else if !n.edge_pieces(edge).is_empty() {
                    (n.project_fitted(edge, nd.x, nd.y).0, n.edge_len[edge as usize])
                } else {
                    let f = super::geom::with_ramps(n.edge_ramps(edge), || n.fit(&n.edge_vertices(edge)));
                    let nx = super::frame::near_x(nd.x, n.node_x[n.edge_a[edge as usize] as usize]);
                    (super::geom::project(&f.pieces, nx, nd.y).0, f.len)
                };
                // T-5401, T-5418b: the drawn profile and the stations' pushes sliced onto both halves, no rail moving
                let ([first_eases, second_eases], spread_ops) = n.slice_lateral(edge, [edge, new_edge], len1, orig_len, [0.0; 2]);
                first.tracks.set_eases(first_eases);
                second.tracks.set_eases(second_eases);
                let inv = self.apply_raw(Op::Batch(vec![Op::Node { id: node, data: Some(nd) }, Op::Edge { id: edge, data: Some(first) }, Op::Edge { id: new_edge, data: Some(second) }]))?;
                let n = &self.net;
                // those past where it fell (a split snaps its place) go to the second half, and a path's parts
                // follow: the c-th part, cut by the split, is the first half's last and the second's first
                let c = anchors.iter().filter(|a| a.1 < len1).count() as u32;
                let mut ops = vec![];
                for &(m, mid) in anchors.iter().filter(|a| a.1 >= len1) {
                    let Some(mut d) = n.station_data(m) else { continue };
                    for a in d.at.all_mut() {
                        if let PlatformAt::On { piece, mid: x, .. } = a {
                            (*piece, *x) = (new_edge, mid - len1);
                        }
                    }
                    ops.push(Op::Station { node: m, data: Some(d) });
                }
                // T-5170: the stored spread pushes, sliced above, after the stations
                ops.extend(spread_ops);
                // T-5197: split forward and return (`line_back`) paths together, including lines using `edge` only on
                // their return run, and restore `line_back` after `Op::Line` (which clears it).
                let split_path = |entries: &[PathEntry]| -> Vec<PathEntry> {
                    let mut path = Vec::with_capacity(entries.len() + 1);
                    for &p in entries {
                        let j = path_part(p);
                        if path_edge(p) != edge || j < c {
                            path.push(p);
                        } else if j > c {
                            path.push(with_part(with_piece(p, new_edge), j - c));
                        } else {
                            // both halves keep the piece's records, so the track keeps its key
                            let second = with_part(with_piece(p, new_edge), 0);
                            path.extend(if path_dir(p) == 0 { [p, second] } else { [second, p] });
                        }
                    }
                    path
                };
                for l in (0..n.line_count() as u32).filter(|&l| n.line_ok(l)) {
                    let fwd_uses = n.line_path(l).iter().any(|&p| path_edge(p) == edge);
                    let back = n.line_back.get(l as usize).and_then(|b| b.as_ref());
                    let back_uses = back.is_some_and(|b| b.path.iter().any(|&p| path_edge(p) == edge));
                    if !fwd_uses && !back_uses {
                        continue;
                    }
                    let mut restore_plats = None;
                    let vias_move = n.line_vias(l).iter().any(|v| v.piece == edge && v.s as f64 >= len1);
                    if fwd_uses || vias_move {
                        let mut d = n.line_data(l).unwrap();
                        if fwd_uses {
                            d.path = split_path(&d.path);
                        }
                        // T-4929 / T-5417: waypoints past where it fell go to the second half (run 0 or run 1)
                        for v in d.vias.iter_mut().filter(|v| v.piece == edge && v.s as f64 >= len1) {
                            (v.piece, v.s) = (new_edge, v.s - len1 as f32);
                        }
                        if d.exact && back.is_some() && d.plats.iter().any(|p| !d.stops.contains(&p.0)) {
                            restore_plats = Some(d.clone());
                        }
                        ops.push(Op::Line { id: l, data: Some(d) });
                    }
                    if let Some(b) = back {
                        let path = if back_uses { split_path(&b.path) } else { b.path.clone() };
                        ops.push(Op::Back { id: l, back: Some(RoutedBack { stops: b.stops.clone(), path }) });
                    }
                    if let Some(d) = restore_plats {
                        ops.push(Op::Line { id: l, data: Some(d) });
                    }
                }
                match self.apply_raw(Op::Batch(ops)) {
                    Ok(inv2) => Op::Batch(vec![inv2, inv]),
                    Err(e) => {
                        let _ = self.apply_raw(inv);
                        return Err(e);
                    }
                }
            }
            Op::DeleteEdge { id } => {
                if !n.edge_ok(id) {
                    return Err(Issue::NoSuchEdge { edge: id });
                }
                let pruned: Vec<(u32, Vec<super::net::Push>, Vec<super::net::Push>)> = n
                    .stations
                    .iter()
                    .flatten()
                    .filter_map(|st| {
                        if !st.spread.iter().any(|p| p.piece == id) {
                            return None;
                        }
                        let &leader = st.nodes.first()?;
                        let next: Vec<_> = st.spread.iter().copied().filter(|p| p.piece != id).collect();
                        Some((leader, st.spread.clone(), next))
                    })
                    .collect();
                // T-5417: DeleteEdge only deletes the piece and prunes spreads; lines are re-derived in the single pass.
                let mut inv = vec![Op::Edge { id, data: n.set_edge(id, None)? }];
                for (leader, _, next) in &pruned {
                    self.net.set_station_spread(*leader, next.clone());
                }
                for (leader, was, _) in pruned {
                    inv.push(Op::Spread { node: leader, pushes: was });
                }
                Op::Batch(inv)
            }
            Op::Batch(ops) => {
                let mut inv = Vec::with_capacity(ops.len());
                for o in ops {
                    match self.apply_raw(o) {
                        Ok(i) => inv.push(i),
                        Err(e) => {
                            for i in inv.into_iter().rev() {
                                let _ = self.apply_raw(i);
                            }
                            return Err(e);
                        }
                    }
                }
                inv.reverse();
                Op::Batch(inv)
            }
        })
    }

    /// Cost and validity of an alignment not yet built (the drawing tool's preview runs the same
    /// code): the fitted geometry, its track cost (water included) and its geometry problems.
    pub fn preview(&self, vertices: &[super::geom::Pi], tracks: u8, kind: super::params::TrackKind) -> (super::geom::Fit, f64, bool) {
        let f = self.net.fit(vertices);
        let mut wet = vec![];
        super::cost::water_spans(f.len, |s| { let (x, y, _) = super::geom::pos_at(&f.pieces, s); (x, y) }, self.net.water_mask.as_ref(), &mut wet);
        let ground = self.ground_of(&f);
        let c = super::cost::track_cost_t(f.len, &f.vert, &wet, &ground, tracks, kind);
        let ground_wet = wet.iter().any(|w| {
            let mut s = w[0];
            while s <= w[1] {
                if super::geom::low_over_water(&f.vert, s) {
                    return true;
                }
                s += WATER_STEP / 2.0;
            }
            false
        });
        let ok = f.issues.is_empty() && !ground_wet;
        (f, c, ok)
    }

    /// The terrain spans of a fitted alignment (T-1270, `cost::terrain_spans`).
    pub fn ground_of(&self, f: &super::geom::Fit) -> Vec<[f64; 3]> {
        let mut ground = vec![];
        let frame = self.net.frame();
        super::cost::terrain_spans(f.len, |s| { let (x, y, _) = super::geom::pos_at(&f.pieces, s); frame.to_lonlat(x, y) }, &self.net.terrain, &mut ground);
        ground
    }

    /// The roads a fitted alignment crosses at ground level, weighted, and their price, US$M (T-1929).
    pub fn road_charge_of(&self, f: &super::geom::Fit, kind: TrackKind) -> (f64, f64) {
        if !kind.spec().road_crossings {
            return (0.0, 0.0);
        }
        let mut cross = vec![];
        let frame = self.net.frame();
        super::roads::crossings(f.len, |s| { let (x, y, _) = super::geom::pos_at(&f.pieces, s); frame.to_lonlat(x, y) }, &self.net.roads, &mut cross);
        super::roads::charge(&f.vert, &cross)
    }

    /// Metres of a fitted alignment for the track tool's tag: in each terrain class where the class
    /// is charged (T-1270: off water, at elevation -1 and above), then over water at any level
    /// (T-1887).
    pub fn ground_metres(&self, f: &super::geom::Fit) -> [f64; 5] {
        let mut out = [0.0; 5];
        let ground = self.ground_of(f);
        let mut wet = vec![];
        super::cost::water_spans(f.len, |s| { let (x, y, _) = super::geom::pos_at(&f.pieces, s); (x, y) }, self.net.water_mask.as_ref(), &mut wet);
        if ground.is_empty() && wet.is_empty() {
            return out;
        }
        super::cost::track_cost_parts_t(f.len, &f.vert, &wet, &ground, 2, super::params::TrackKind::Regular, |level, w, _, class, m, _| {
            if w {
                out[4] += m;
            } else if level > Lv::of(TERRAIN_MIN_LEVEL - 1) {
                out[class.min(3) as usize] += m;
            }
        });
        out
    }

    /// Resources at or above 75% for a level (what T-031 marks on the map).
    pub fn busy(&self, level: usize) -> Vec<(usize, ResKind, f64, f64)> {
        let c = &self.svc.cap;
        (0..c.res.len()).filter(|&r| c.rho[r][level] >= 0.75).map(|r| (r, c.res[r].kind, c.rho[r][level], c.delay[r][level])).collect()
    }
}

/// T-5170: pre-edit classification of which stations in an `Op` had platform edits vs pure track/join-carry ops.
#[derive(Clone, Default)]
pub(super) struct SpreadPlan {
    laid_validate: Vec<u32>,
    planned_validate: Vec<u32>,
    /// Existing stations with held `face_plan` near edited stations whose pre-edit planned spread was valid;
    /// re-validated after the edit so Construct won't later fail with `NoRoomToSpread`.
    planned_neighbors: Vec<u32>,
    resized_edges: Vec<u32>,
    /// Surviving stop nodes of a multi-node station that lost a stop node (full recompute).
    surviving_nodes: Vec<u32>,
    /// Former coordinated cluster partners `(partner_spread_node, old_cluster_pieces)` when a cluster member is
    /// deleted or platform-edited (refreshed on `old_cluster_pieces` + partner's own pieces, not newly drawn lanes).
    old_partners: Vec<(u32, Vec<u32>)>,
    /// Already-spread neighboring stations whose stored S-curve was shortened, seamed, or span-extended by a
    /// deleted or platform-edited station (refreshed S-lengths only, never grabbing newly drawn lanes).
    s_refresh: Vec<u32>,
}

pub(super) fn plan_spread_edits(net: &Network, op: &Op) -> SpreadPlan {
    use super::net::{face_blueprint, face_plan, MovePlan, PlatformsAt, StationId, FACE_SIDES};
    let mut final_stations: std::collections::BTreeMap<u32, Option<StationData>> = Default::default();
    let mut new_node_pos: std::collections::HashMap<u32, (f64, f64)> = Default::default();
    let mut has_edge_delete = false;
    let mut has_geom = false;
    let mut next_mp: Option<&MovePlan> = None;
    let mut resized_edges: Vec<u32> = vec![];
    #[allow(clippy::too_many_arguments)]
    fn walk<'a>(
        net: &Network,
        op: &'a Op,
        final_stations: &mut std::collections::BTreeMap<u32, Option<StationData>>,
        new_node_pos: &mut std::collections::HashMap<u32, (f64, f64)>,
        has_edge_delete: &mut bool,
        has_geom: &mut bool,
        next_mp: &mut Option<&'a MovePlan>,
        resized_edges: &mut Vec<u32>,
    ) {
        match op {
            Op::Batch(v) => v.iter().for_each(|o| walk(net, o, final_stations, new_node_pos, has_edge_delete, has_geom, next_mp, resized_edges)),
            Op::Node { id, data } => {
                *has_geom = true;
                if let Some(d) = data {
                    new_node_pos.insert(*id, (d.x, d.y));
                }
            }
            Op::Edge { id, data } => {
                *has_geom = true;
                match data {
                    None => *has_edge_delete = true,
                    Some(d) => {
                        if net.edge_ok(*id) && d.tracks.n() != net.edge_recs[*id as usize].n() {
                            resized_edges.push(*id);
                        }
                    }
                }
            }
            Op::DeleteEdge { .. } => {
                *has_geom = true;
                *has_edge_delete = true;
            }
            Op::Station { node, data } => {
                *has_geom = true;
                final_stations.insert(*node, data.clone());
            }
            Op::MovePlan(p) => *next_mp = Some(p),
            _ => {}
        }
    }
    walk(net, op, &mut final_stations, &mut new_node_pos, &mut has_edge_delete, &mut has_geom, &mut next_mp, &mut resized_edges);
    resized_edges.sort_unstable();
    resized_edges.dedup();
    let has_move_plan_apply = has_geom && next_mp.is_some() && !net.move_plan.is_empty();

    let mut plan = SpreadPlan { resized_edges, ..Default::default() };

    if has_move_plan_apply {
        if let Some(next) = next_mp {
            for &e in net.move_plan.edges.keys() {
                if !next.edges.contains_key(&e) && net.edge_ok(e) {
                    for m in net.anchors_on(e) {
                        plan.laid_validate.push(m);
                    }
                }
            }
            for &m in net.move_plan.anchors.keys() {
                if !next.anchors.contains_key(&m) && net.node_ok(m) {
                    plan.laid_validate.push(m);
                }
            }
        }
    }

    let laid_sig = |at: &PlatformsAt| -> Vec<(u8, u32, u8, i64, u16)> {
        at.all()
            .filter_map(|p| match *p {
                PlatformAt::Slot(s) => Some((0, 0, s, 0, 0)),
                PlatformAt::On { piece, key, mid, face } if !face_blueprint(face) => {
                    Some((1, piece, key, (mid * 1000.0).round() as i64, face & FACE_SIDES))
                }
                PlatformAt::On { .. } => None,
            })
            .collect()
    };
    let planned_sig = |at: &PlatformsAt| -> Vec<(u8, u32, u8, i64, u16, bool)> {
        at.all()
            .map(|p| match *p {
                PlatformAt::Slot(s) => (0, 0, s, 0, 0, false),
                PlatformAt::On { piece, key, mid, face } => {
                    (1, piece, key, (mid * 1000.0).round() as i64, face_plan(face), face_blueprint(face))
                }
            })
            .collect()
    };
    let face_sides_only = |at: &PlatformsAt| -> Vec<(u16, u16, bool)> {
        at.all()
            .map(|p| match *p {
                PlatformAt::Slot(_) => (0, 0, false),
                PlatformAt::On { face, .. } => (face & FACE_SIDES, face_plan(face), face_blueprint(face)),
            })
            .collect()
    };
    let record_neighbors = |plan: &mut SpreadPlan, node: u32, old_sid: Option<StationId>, lost_node: bool| {
        if lost_node {
            if let Some(sid) = old_sid {
                for &m in net.station_nodes(sid) {
                    if m != node {
                        plan.surviving_nodes.push(m);
                    }
                }
            }
        }
        let sn = net.spread_node(node);
        let mut group_members: Vec<u32> = vec![sn];
        if net.station_faced(node) {
            let (owner, members) = net.stored_spread_group(sn);
            if members.len() > 1 {
                let mut old_cluster_pieces: Vec<u32> = net.live_stored_spread(owner).iter().map(|p| p.piece).collect();
                for &m in &members {
                    let nodes: Vec<u32> = match net.station_of(m) {
                        Some(s) => net.station_nodes(s).to_vec(),
                        None => vec![m],
                    };
                    for mn in nodes {
                        for (_, p) in net.node_platforms(mn) {
                            if let Some(PlatformAt::On { piece, .. }) = p.at() {
                                if net.edge_ok(piece) {
                                    old_cluster_pieces.push(piece);
                                }
                            }
                        }
                    }
                }
                old_cluster_pieces.sort_unstable();
                old_cluster_pieces.dedup();
                for &m in &members {
                    if m != sn {
                        plan.old_partners.push((m, old_cluster_pieces.clone()));
                    }
                }
                group_members = members;
            }
        }
        let mut b_plats: Vec<(u32, u8, f64, f64)> = vec![];
        let b_nodes: Vec<u32> = match net.station_of(sn) {
            Some(s) => net.station_nodes(s).to_vec(),
            None => vec![sn],
        };
        for m in b_nodes {
            let h = net.platform_len(m) as f64 / 2.0;
            for (_, p) in net.node_platforms(m) {
                if let Some(PlatformAt::On { piece, key, mid, face }) = p.at() {
                    if net.edge_ok(piece) && !face_blueprint(face) {
                        b_plats.push((piece, key, mid - h, mid + h));
                    }
                }
            }
        }
        if !b_plats.is_empty() {
            let b_pushes = net.station_spread(sn).unwrap_or_default();
            for st in net.stations.iter().flatten() {
                if st.spread.is_empty() {
                    continue;
                }
                let Some(&leader) = st.nodes.first() else { continue };
                if group_members.contains(&leader) {
                    continue;
                }
                if net.spread_affected_by(leader, &b_plats, &b_pushes) {
                    plan.s_refresh.push(leader);
                }
            }
        }
    };

    for (node, final_data) in final_stations {
        let old = net.station_data(node);
        let old_sid: Option<StationId> = net.station_of(node);
        match (old, final_data.filter(|d| d.platform > 0)) {
            (None, Some(_)) => {
                plan.laid_validate.push(node);
            }
            (Some(_), None) => {
                record_neighbors(&mut plan, node, old_sid, true);
            }
            (Some(o), Some(d)) => {
                let re_stationed = d.id.is_some() && d.id != old_sid;
                let join_carry = has_edge_delete
                    && !has_move_plan_apply
                    && o.platform == d.platform
                    && o.one == d.one
                    && !re_stationed
                    && face_sides_only(&o.at) == face_sides_only(&d.at);
                if join_carry {
                    continue;
                }
                let laid_changed = o.platform != d.platform || o.one != d.one || re_stationed || laid_sig(&o.at) != laid_sig(&d.at);
                let planned_changed = planned_sig(&o.at) != planned_sig(&d.at);
                if laid_changed {
                    plan.laid_validate.push(node);
                    record_neighbors(&mut plan, node, old_sid, re_stationed);
                }
                if planned_changed {
                    plan.planned_validate.push(node);
                }
            }
            (None, None) => {}
        }
    }

    // T-5170: record nearby stations with valid held `face_plan` spreads before `op` so station placement/edits
    // re-validate them and refuse before Construct would fail with `NoRoomToSpread`.
    if !plan.laid_validate.is_empty() || !plan.planned_validate.is_empty() {
        let mut edited_pos: Vec<(f64, f64)> = vec![];
        let mut edited_roots: Vec<u32> = vec![];
        for &n in plan.laid_validate.iter().chain(&plan.planned_validate) {
            if let Some(&pos) = new_node_pos.get(&n) {
                edited_pos.push(pos);
            } else if net.node_ok(n) {
                edited_pos.push((net.node_x[n as usize], net.node_y[n as usize]));
            }
            let root = if net.node_ok(n) { net.spread_node(n) } else { n };
            if !plan.surviving_nodes.contains(&root) {
                edited_roots.push(root);
            }
        }
        edited_roots.sort_unstable();
        edited_roots.dedup();
        if !edited_pos.is_empty() {
            for st in net.stations.iter().flatten() {
                let Some(&leader) = st.nodes.first() else { continue };
                if !net.node_ok(leader) || edited_roots.binary_search(&leader).is_ok() || !net.station_planned(leader) {
                    continue;
                }
                let (lx, ly) = (net.node_x[leader as usize], net.node_y[leader as usize]);
                let reach = 1000.0 * net.k_at(ly);
                if edited_pos.iter().any(|&(ex, ey)| super::frame::wrap_dx(lx - ex).hypot(ly - ey) <= reach)
                    && net.compute_station_spread_full(leader, true).1.is_ok()
                {
                    plan.planned_neighbors.push(leader);
                }
            }
        }
    }
    plan
}
