use super::*;
use super::net::{split_parts, StationEdit, Turns};

impl Network {
    pub(crate) fn planned_splits(&self, nodes: impl IntoIterator<Item = u32>) -> Vec<Op> {
        let at = nodes.into_iter().filter_map(|node| self.blueprint_host(node).map(|(edge, _, b)| (edge, b.chainage(), node))).collect();
        let mut spare = self.spare_edge_ids();
        Self::cuts_at(at, |_, _| spare.next().unwrap())
    }

    /// The cuts that make real the planned junctions `at` (a piece, a planned node's chainage on it, the node), each
    /// new half's id from `half(piece, node)`.
    pub(crate) fn cuts_at(mut at: Vec<(u32, f64, u32)>, mut half: impl FnMut(u32, u32) -> u32) -> Vec<Op> {
        // Later cuts leave the earlier ones on the original piece at their original chainage.
        at.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)).then(a.2.cmp(&b.2)));
        at.dedup_by_key(|c| c.2);
        at.into_iter().map(|(edge, s, node)| Op::Split { edge, s, node, new_edge: half(edge, node), ends: vec![] }).collect()
    }
}

/// The lines an op sets, where it sets nothing but lines' trains, headways and rows; None for any
/// other op (track, stations, the game's rows or hours, a line's path).
pub(super) fn op_lines(op: &Op) -> Option<Vec<u32>> {
    match op {
        Op::TrainCounts { id, .. } | Op::AutoTrains { id, .. } | Op::Weekend { id, .. } | Op::Extra { id, .. } => Some(vec![*id]),
        Op::Nudge(v) => Some(v.iter().map(|x| x.line).collect()),
        Op::MoveTrain { line, .. } => Some(vec![*line]),
        Op::AutoSpace { id, .. } | Op::DailySchedule { id, .. } | Op::StopTime { id, .. } => Some(vec![*id]),
        Op::Batch(v) => v.iter().map(op_lines).collect::<Option<Vec<_>>>().map(|v| v.concat()),
        _ => None,
    }
}

/// T-4771: the data the last op in `ops` setting line `l` gives it (inside batches too; None inside where it removes the
/// line), to change in place; None where no op sets it.
pub(crate) fn last_line_mut(ops: &mut [Op], l: u32) -> Option<&mut Option<LineData>> {
    for o in ops.iter_mut().rev() {
        match o {
            Op::Line { id, data } | Op::CarryLine { id, data } if *id == l => return Some(data),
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
        Op::Line { id, data } | Op::CarryLine { id, data } if *id == l => Some(data),
        Op::Batch(v) => last_line(v, l),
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

/// `ops` with `rename` applied to each line `has` names: in the batch's own op for the line where it has one, so its
/// other changes stay, else in an op of its own after the rest where `rename` changed it. `ops` apply after `prior` (ops
/// of the same edit), so a line `prior` sets is renamed from what `prior` leaves it, never from the network as it was.
pub(super) fn lines_renamed(net: &Network, ops: &mut Vec<Op>, prior: &[Op], has: impl Fn(u32) -> bool, rename: impl Fn(&mut LineData) -> bool) {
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
                    ops.push(Op::CarryLine { id: l, data: Some(d) });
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
    join(&mut d.lines, n.lines);
    join(&mut d.service.rebuilt, n.service.rebuilt);
    join(&mut d.service.recomputed, n.service.recomputed);
    join(&mut d.service.shared, n.service.shared);
    join(&mut d.service.demand, n.service.demand);
}

/// T-4272: whether an applied edit, by `inv` its inverse (which holds each line it set as it was), made or removed a line
/// or set one's trains, headways, rates or rows. `commit_local` answers such edits by keeping the pre-run snapshot in
/// `Owed::snap` (T-7316), while keeping their undo/redo and `take_back_local` on the whole path so `Rates`
/// restores them exactly (`Rates::local`, `step_local`, `take_back_local`). A line moved through a new station or around
/// a split keeps its service unchanged (`LineData::same_service`).
pub(super) fn line_service_changed(net: &Network, id: u32, was: &Option<LineData>) -> bool {
    match (was, net.line_data(id)) {
        (Some(w), Some(n)) => !w.same_service(&n),
        (None, None) => false,
        _ => true,
    }
}

pub(super) fn sets_rates(net: &Network, inv: &Op) -> bool {
    match inv {
        Op::Batch(v) => v.iter().any(|o| sets_rates(net, o)),
        Op::Line { id, data } | Op::RestoreLine { id, data } | Op::CarryLine { id, data } => line_service_changed(net, *id, data),
        _ => false,
    }
}

/// T-7318: for each line whose service `inv` changed, record the post-apply rates and settings (or drop it if deleted)
/// so `put_back_run` restores the edit's own instead of the pre-run ones.
pub(super) fn collect_set_rates(net: &Network, inv: &Op, out: &mut Vec<(u32, [f32; SLOTS], LineAsk)>) {
    match inv {
        Op::Batch(v) => v.iter().for_each(|o| collect_set_rates(net, o, out)),
        Op::Line { id, data } | Op::RestoreLine { id, data } | Op::CarryLine { id, data } if line_service_changed(net, *id, data) => {
            out.retain(|e| e.0 != *id);
            if net.line_ok(*id) {
                let i = *id as usize;
                out.push((*id, net.line_tph[i], net.schedule().ask_of(i)));
            }
        }
        _ => {}
    }
}

/// The `Op::Carve` an edit begins with, taken out of it.
pub(super) fn take_carve(op: &mut Op) -> Option<Vec<Op>> {
    match op {
        Op::Carve(v, _) => {
            let carve = std::mem::take(v);
            *op = Op::Batch(vec![]);
            Some(carve)
        }
        Op::Batch(v) => v.first_mut().and_then(take_carve),
        _ => None,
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

/// How a cluster's worked-out spread (`compute_station_spread`) is stored: its leader (the cluster's first node, `sn`
/// when empty) holds `pushes`, every other member that stores a spread holds none.
fn cluster_spread_ops(net: &Network, sn: u32, cluster: &[u32], pushes: Vec<super::net::Push>) -> Vec<Op> {
    let leader = cluster.first().copied().unwrap_or(sn);
    let mut ops = vec![];
    if net.stored_spread(leader) != pushes.as_slice() {
        ops.push(Op::Spread { node: leader, pushes });
    }
    ops.extend(cluster.iter().skip(1).filter(|&&m| !net.stored_spread(m).is_empty()).map(|&m| Op::Spread { node: m, pushes: vec![] }));
    ops
}

/// Collects inverses of sequential `apply_raw` steps, rolling back LIFO on error and emitting LIFO on success.
#[derive(Default)]
struct UndoLog(Vec<Op>);

impl UndoLog {
    fn apply(&mut self, world: &mut TrackWorld, op: Op) -> Result<(), Issue> {
        match world.apply_raw(op) {
            Ok(inv) => {
                self.0.push(inv);
                Ok(())
            }
            Err(e) => {
                for inv in self.0.drain(..).rev() {
                    let _ = world.apply_raw(inv);
                }
                Err(e)
            }
        }
    }

    fn into_op(mut self) -> Op {
        self.0.reverse();
        if self.0.len() == 1 { self.0.pop().unwrap() } else { Op::Batch(self.0) }
    }
}

impl TrackWorld {
    /// T-5170: recompute and store station spreads for platform edits in `plan` (refreshing affected already-spread
    /// neighbors' S lengths on their existing pieces only, never re-spreading them against newly drawn track). Returns
    /// `NoRoomToSpread` issues only for real platform edits (and nearby stations' held-until-Construct spreads).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_spread_updates(
        &mut self,
        mut plan: SpreadPlan,
        followed_stations: &[u32],
        edit_laid: Option<&crate::track::ends::LaidEnds>,
        validate: bool,
        note: bool,
        inv: &mut Op,
        t: &mut super::net::Touch,
        der: &mut super::net::Derived,
    ) -> Vec<Issue> {
        if !t.cuts.is_empty() {
            plan.follow_cuts(&t.cuts);
        }
        let mut spread_issues = vec![];
        let mut was = plan.join_targets;
        let mut planned_validate = vec![];
        let mut edited = vec![];
        for (node, edit, before) in plan.stations {
            let (laid, held) = edit.own_station_edit(&self.net, &plan.splits);
            if laid {
                edited.push(node);
                if !matches!(edit, StationEdit::Remove) {
                    plan.laid_validate.push(node);
                }
                if let Some(prev) = before {
                    was.push(prev);
                }
            }
            if held {
                planned_validate.push(node);
            }
        }
        let planned_neighbors: Vec<_> = plan.planned_neighbors.into_iter().filter_map(|(leader, near)| {
            near.iter().any(|n| plan.laid_validate.contains(n) || planned_validate.contains(n)).then_some(leader)
        }).collect();
        let net = &self.net;
        let mut held_relays = std::collections::BTreeMap::new();
        let mut beside = std::collections::BTreeSet::new();
        if !plan.added.is_empty() {
            for e in plan.added.iter().map(|&(e, _)| e).collect::<std::collections::BTreeSet<_>>() {
                let ends = [net.edge_a[e as usize], net.edge_b[e as usize]];
                let nodes = net.platforms_on(e, 0.0).into_iter().map(|p| p.node).chain(ends);
                beside.extend(nodes.filter(|&n| net.station_faced(n)).map(|n| net.spread_node(n)));
            }
            if !plan.new_bundled.is_empty() {
                beside.extend(net.stations_near(&plan.new_bundled));
            }
            // Lay the blueprint rail where Construct will need it, leaving the working platforms in service.
            for op in self.anchor_follow_ops(der, true) {
                let Op::Station { node, data: Some(d) } = op else { continue };
                if !followed_stations.contains(&node)
                    && d.at.all().any(|super::net::PlatformAt::On { piece, .. }| plan.added.iter().any(|(e, _)| e == piece))
                {
                    held_relays.insert(net.spread_node(node), (node, d.at));
                }
            }
        }
        if plan.laid_validate.is_empty()
            && plan.meetings.pieces.is_empty()
            && followed_stations.is_empty()
            && beside.is_empty()
            && held_relays.is_empty()
            && plan.surviving_nodes.is_empty()
            && was.is_empty()
            && planned_validate.is_empty()
            && planned_neighbors.is_empty()
        {
            return spread_issues;
        }
        let roots = |nodes: &[u32]| roots_of(net, nodes);
        let mut laid = roots(&plan.laid_validate);
        let mut followed = roots(followed_stations);
        followed.extend(held_relays.keys().copied());
        let surviving = roots(&plan.surviving_nodes);
        // A neighbour under the new platform can be refreshed later. It must not mask a built
        // push here. The planned check below still validates clearance against other stations.
        let mut holds = vec![];
        let mut covered = crate::track::ends::LaidEnds::default();
        for &sn in &laid {
            let nodes = net.station_of(sn).map_or(std::slice::from_ref(&sn), |s| net.station_nodes(s));
            let start = covered.moves.len();
            for &m in nodes {
                covered.moves.extend(net.covered_shift_ends(m, false).moves);
            }
            if net.station_built(sn) || !net.station_faced(sn) || net.fully_held(sn) { continue; }
            let moves_end = covered.moves[start..].iter().any(|&(c, key, _)|
                Network::built_track(&net.edge_built, &net.edge_recs, c >> 1, key));
            if !moves_end {
                let before = SpreadBefore::prior(&was, net, sn);
                let ask = super::net::SpreadAsk { before: before.as_deref(), room: super::net::Room::Own, ..Default::default() };
                let (cluster, Ok(pushes), _) = net.compute_station_spread(sn, ask) else { continue };
                let old: Vec<_> = cluster.iter().flat_map(|&m| net.stored_spread(m)).copied().collect();
                if !net.moves_built_tracks(&old, &pushes) { continue; }
            }
            covered.moves.truncate(start);
            for &node in nodes {
                let Some(mut d) = net.station_data(node) else { continue };
                let mut changed = false;
                for super::net::PlatformAt::On { face, .. } in d.at.all_mut() {
                    let sides = *face & super::net::FACE_SIDES;
                    if sides != 0 {
                        *face = super::net::with_face_plan(*face & !super::net::FACE_SIDES, sides);
                        changed = true;
                    }
                }
                if changed { holds.push(Op::Station { node, data: Some(d) }); }
            }
        }
        if let Err(err) = self.follow_up(holds, true, note, inv, t, der) {
            return err;
        }
        let net = &self.net;
        // A held edit releases no room. Re-solving its former partners would pull back
        // the shared curve even when a different station owns the stored pushes.
        let waiting = |n| net.node_ok(n) && laid.contains(&net.spread_node(n)) && net.fully_held(n);
        was.retain(|w| !w.nodes.iter().copied().any(waiting));
        laid.retain(|&n| !net.fully_held(n));
        let mut done = std::collections::BTreeSet::new();
        let mut spread_ops = vec![];
        let record_result = |net: &Network, sn, cluster: &[u32], res: Result<Vec<super::net::Push>, Issue>,
                                 strict, done: &mut std::collections::BTreeSet<u32>, ops: &mut Vec<Op>, spread_issues: &mut Vec<Issue>| {
            match res {
                Ok(pushes) => {
                    ops.extend(cluster_spread_ops(net, sn, cluster, pushes));
                    done.extend(cluster);
                }
                Err(i) => {
                    if strict {
                        spread_issues.push(i);
                    }
                    done.insert(sn);
                }
            }
        };
        let ends = self.end_ops(&covered);
        let moved = if ends.is_empty() {
            None
        } else {
            match self.apply_and_derive_with(Op::Batch(ends), true, note) {
                Ok(batch) => Some(batch),
                Err(err) => { spread_issues.extend(err); None }
            }
        };
        let net = &self.net;
        let edited = roots_of(net, &edited);
        let mut had: std::collections::BTreeMap<u32, super::net::Had> = edited.iter().map(|&n| (n, Default::default())).collect();
        for w in &was {
            for n in roots_of(net, &w.nodes) {
                let had = had.entry(n).or_default();
                had.plats.extend_from_slice(&w.plats);
                had.pushes.extend(w.spread.pushes());
            }
        }
        let was_built = |n: u32| !edited.contains(&n) || was.iter().any(|w| w.built && roots_of(net, &w.nodes).contains(&n));
        let mut order: Vec<u32> = laid.iter().copied().collect();
        order.sort_by_key(|&n| Turns::order(was_built(n), n));
        let mut turns = Turns::new(net.spread_all(), false, laid.clone(), had);
        for sn in order.into_iter().chain(followed.iter().copied()).chain(surviving) {
            if done.contains(&sn) || !net.node_ok(sn) {
                continue;
            }
            if !net.station_faced(sn) {
                if !net.stored_spread(sn).is_empty() {
                    spread_ops.push(Op::Spread { node: sn, pushes: vec![] });
                }
                turns.lay(net, vec![sn], Some(vec![]), vec![]);
                done.insert(sn);
                continue;
            }
            // Construct can relay a platform while laying a player edit that needs the original spread.
            let (before, added, relaid) = if !laid.contains(&sn) && followed.contains(&sn) {
                let before = net.spread_before(sn, net.stored_spread_group(sn).0);
                let relaid = held_relays.get(&sn).map(|(node, at)| (*node, at));
                (Some(std::borrow::Cow::Owned(before)), Some(plan.added.as_slice()), relaid)
            } else {
                (SpreadBefore::prior(&was, net, sn), None, None)
            };
            let ask = super::net::SpreadAsk { node: sn, before: before.as_deref(), added, relaid, ..Default::default() };
            let (cluster, res) = turns.solve(net, net.station_group(sn, ask), ask);
            record_result(net, sn, &cluster, res, validate && laid.contains(&sn), &mut done, &mut spread_ops, &mut spread_issues);
        }

        beside.retain(|sn| !done.contains(sn));
        if !beside.is_empty() {
            for (sn, extra) in net.added_track_pushes(beside, &plan.added) {
                let node = net.stored_spread_group(sn).0;
                let mut pushes = net.stored_spread(node).to_vec();
                pushes.extend(extra);
                spread_ops.push(Op::Spread { node, pushes });
                turns.gone(vec![], net.stored_spread(node).to_vec());
            }
        }

        for prev in &was {
            for &(m, ref covered) in &prev.partners {
                if !net.node_ok(m) {
                    continue;
                }
                let sm = net.spread_node(m);
                if done.contains(&sm) || !net.station_faced(sm) {
                    continue;
                }
                let ask = super::net::SpreadAsk { node: sm, before: Some(&prev.spread), allowed: Some(covered), ..Default::default() };
                let (cluster, res) = turns.solve(net, net.station_group(sm, ask), ask);
                record_result(net, sm, &cluster, res, false, &mut done, &mut spread_ops, &mut spread_issues);
            }
        }
        if let Some((undo, touched, derived)) = moved {
            if spread_issues.is_empty() {
                merge_derived(t, der, touched, derived);
                *inv = Op::Batch(vec![undo, std::mem::replace(inv, Op::Batch(vec![]))]);
            } else {
                let _ = self.apply_and_derive_raw(undo, note);
            }
        }
        let mut meetings = plan.meetings;
        let mut apply_batch = |world: &mut Self, ops: Vec<Op>| {
            for op in &ops {
                if let Op::Spread { node, pushes } = op {
                    world.net.meeting_pairs(world.net.stored_spread(*node).iter().chain(pushes).map(|p| p.piece), &mut meetings);
                }
            }
            let _ = world.follow_up(ops, true, note, inv, t, der);
        };
        apply_batch(self, spread_ops);
        // Freeze the neighbours before any refresh so a newly met seam cannot propagate the edit.
        if spread_issues.is_empty() && (!done.is_empty() || !was.is_empty()) {
            let net = &self.net;
            for w in &was {
                if !roots_of(net, &w.nodes).iter().any(|&n| turns.has(n)) {
                    turns.gone(w.plats.clone(), w.spread.pushes().copied().collect());
                }
            }
            turns.stored(net);
            let mut adj_ops = vec![];
            let mut refreshed = vec![];
            for (sn, under) in turns.all_meets(net) {
                let own = turns.has(sn);
                if !own && done.contains(&sn) {
                    continue;
                }
                let (cluster, res) = turns.lay_again(net, sn, None);
                let count = adj_ops.len();
                record_result(net, sn, &cluster, res, validate && under, &mut done, &mut adj_ops, &mut spread_issues);
                // (a station laid now pays for its own)
                if !own && adj_ops.len() != count {
                    refreshed.extend(cluster.into_iter().filter(|&m| net.station_built(m)));
                }
            }
            if spread_issues.is_empty() {
                // Only the change during this batch belongs to the neighbours, even in a mixed build.
                let built = |net: &Network| refreshed.iter().map(|&n| net.store_split(n).1).sum::<f64>();
                let before = built(net);
                apply_batch(self, adj_ops);
                der.refresh_delta += built(&self.net) - before;
            }
        }
        let laid = self.net.stale_ends(meetings);
        if let Err(err) = self.lay_joins(&[], &laid, edit_laid, true, note, inv, t, der) {
            spread_issues.extend(err);
        }
        // Held platform-side changes (`face_plan` / `FACE_BLUEPRINT`): validate both edited
        // stations' planned spreads (including laid-edited stations that still have held sides) and nearby neighbors'
        // existing held spreads so Construct isn't refused later.
        if validate && spread_issues.is_empty() && (!plan.laid_validate.is_empty() || !planned_validate.is_empty() || !planned_neighbors.is_empty()) {
            let mut pv_roots: Vec<u32> = planned_validate
                .iter()
                .chain(&plan.laid_validate)
                .filter(|&&n| self.net.node_ok(n))
                .map(|&n| self.net.spread_node(n))
                .filter(|&sn| self.net.station_planned(sn))
                .collect();
            pv_roots.sort_unstable();
            pv_roots.dedup();
            let mut pn_roots: Vec<u32> = planned_neighbors
                .iter()
                .filter(|&&n| self.net.node_ok(n))
                .map(|&n| self.net.spread_node(n))
                .filter(|sn| pv_roots.binary_search(sn).is_err())
                .collect();
            pn_roots.sort_unstable();
            pn_roots.dedup();

            let mut pv_res: Vec<(u32, Vec<u32>, Vec<u32>, Vec<super::net::Push>)> = vec![];
            for sn in pv_roots {
                let (cluster, res, seamed) = self.net.planned_spread(sn);
                match res {
                    Ok(pushes) => pv_res.push((sn, cluster, seamed, pushes)),
                    Err(i) => spread_issues.push(i),
                }
            }
            let mut pn_res: Vec<(u32, Vec<u32>, Vec<u32>, Vec<super::net::Push>)> = vec![];
            if spread_issues.is_empty() {
                for sn in pn_roots {
                    if self.net.node_ok(sn) && self.net.station_planned(sn) {
                        let (cluster, res, seamed) = self.net.planned_spread(sn);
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
                        spread_issues.push(Issue::NoRoomToSpread { node: *sn, split: false });
                    }
                }
            }
            // A held platform must leave room for the same strict refresh at Construct.
            if spread_issues.is_empty() {
                let net = &self.net;
                for (sn, cluster, met, pushes) in &pv_res {
                    let plats = net.platform_spans(*sn, true);
                    for (o, under) in net.edit_neighbours(&net.spread_all(), &plats, &[], pushes, &Default::default(), met) {
                        if !under || cluster.contains(&o) {
                            continue;
                        }
                        if let Err(i) = self.net.refresh_stored_spread_s(o, true).1 {
                            spread_issues.push(i);
                            break;
                        }
                    }
                }
            }
        }
        spread_issues
    }

    /// A planned junction becomes real when a piece ending at it is built, or when its own host is edited or cut
    /// elsewhere. Whole-piece records and station positions still refer to the unsplit host, so the op finishes first.
    pub(super) fn apply_host_edit(&mut self, op: Op) -> Result<Op, Issue> {
        if self.whole_hosts {
            return self.apply_raw(op);
        }
        use crate::track::net::{Network, PlatformAt, Where};
        fn visit(net: &Network, op: &Op, nodes: &mut Vec<u32>) {
            let mut include = |e: u32| {
                if net.edge_ok(e) {
                    nodes.extend(net.edge_recs[e as usize].blueprint_nodes().iter().map(|b| b.node));
                }
            };
            match op {
                Op::Batch(v) => v.iter().for_each(|o| visit(net, o, nodes)),
                Op::Edge { id, data: Some(d) } if !net.edge_ok(*id) || !net.edge_built[*id as usize] => {
                    if d.built {
                        nodes.extend([d.a, d.b]);
                    }
                }
                Op::Edge { id, data: Some(d) } if !net.edge_recs[*id as usize].blueprint_nodes().is_empty() => {
                    let old = &net.edge_recs[*id as usize];
                    if old.recs().iter().map(|r| r.key).ne(d.tracks.recs().iter().map(|r| r.key))
                        || net.edge_data(*id).and_then(EdgeData::built_view) != d.clone().built_view() {
                        include(*id);
                    }
                }
                Op::Node { id, data: Some(d) } if net.node_data(*id).is_some_and(|old| (old.x, old.y, old.level) != (d.x, d.y, d.level)) => {
                    // Only physical endpoints define a host's geometry.
                    for &c in net.node_ports[*id as usize].ends() {
                        include(c >> 1);
                    }
                }
                Op::Station { node, data } => {
                    let old = net.anchor_of(*node);
                    let new = data.as_ref().and_then(|d| match d.at.first()? {
                        PlatformAt::On { piece, along: Where::Mid(s), .. } => Some((*piece, *s)),
                        _ => None,
                    });
                    if old != new {
                        for (e, _) in old.into_iter().chain(new) {
                            include(e);
                        }
                    }
                }
                Op::Split { edge, node, .. } if net.host_at(*node, *edge).is_none() => include(*edge),
                _ => {}
            }
        }
        let mut nodes = vec![];
        visit(&self.net, &op, &mut nodes);
        let mut undo = UndoLog::default();
        undo.apply(self, op)?;
        self.net.touch.op_cuts = std::mem::take(&mut self.net.touch.cuts);
        let splits = self.net.planned_splits(nodes);
        if !splits.is_empty() {
            undo.apply(self, Op::Batch(splits))?;
        }
        Ok(undo.into_op())
    }

    /// Apply without deriving or validating; returns the inverse. A failing batch is rolled back.
    pub(super) fn apply_raw(&mut self, op: Op) -> Result<Op, Issue> {
        let n = &mut self.net;
        Ok(match op {
            Op::Node { id, data } => Op::Node { id, data: n.set_node(id, data)? },
            Op::Edge { id, data } => {
                // T-5170, T-6554: prune stored spread pushes referencing a deleted edge or removed track key, and copy
                // the nearest old track's pushes onto any newly added track; record the old list whenever the piece's set
                // of tracks changes so undo of a delete does not copy a push the track never had.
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
                    Some(d) => {
                        let old_tracks = n.edge_ok(id).then(|| &n.edge_recs[id as usize]);
                        let set_changed = old_tracks.is_some_and(|ot| {
                            d.tracks.n() != ot.n() || d.tracks.recs().iter().any(|r| ot.slot_of(r.key).is_none())
                        });
                        // A planned branch changes no track key, so no stored push can change.
                        if old_tracks.is_some() && !set_changed {
                            vec![]
                        } else {
                            n.stations.iter().flatten().filter_map(|st| {
                                if !st.spread.iter().any(|p| p.piece == id && (set_changed || d.tracks.slot_of(p.key).is_none())) {
                                    return None;
                                }
                                let &leader = st.nodes.first()?;
                                let next = super::net::Network::pushes_for_tracks(&st.spread, id, old_tracks, &d.tracks);
                                Some((leader, st.spread.clone(), next))
                            }).collect()
                        }
                    }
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
                // and the bus stops and route ends stored at it are the street's from here on, for the same reason
                let placed: Vec<u32> = if gone {
                    n.bus_lines().into_iter().filter(|&l| n.line_bus[l as usize].as_ref().is_some_and(|r| r.placed_at(node))).collect()
                } else {
                    vec![]
                };
                if links.is_empty() && apart.is_empty() && cut.is_empty() && placed.is_empty() && was_spread.is_empty() {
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
                    for l in placed {
                        let mut d = n.line_data(l).unwrap();
                        for at in d.bus.iter_mut().flat_map(|r| r.stations_mut()).filter(|at| **at == super::bus::HandAt::Station(node)) {
                            *at = super::bus::HandAt::Near;
                        }
                        let running = self.svc.lines.get(l as usize).is_some_and(|s| s.running);
                        back.push(Op::RestoreLine { id: l, data: n.put_line_with_service(l, Some(d), running)? });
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
            op @ (Op::Line { .. } | Op::RestoreLine { .. } | Op::CarryLine { .. }) => {
                let restore = matches!(op, Op::RestoreLine { .. });
                let carried = matches!(op, Op::CarryLine { .. }).then(|| {
                    (self.net.touch.route_lines.len(), self.net.touch.backs.len())
                });
                let (Op::Line { id, data } | Op::RestoreLine { id, data } | Op::CarryLine { id, data }) = op else { unreachable!() };
                let gone = data.is_none();
                // T-4547: a line removed takes its moved trains with it, one turned round (its first and last stops swapped)
                // keeps each in the other direction; the undo gives them back
                let was_moves = self.net.stored_moves(id as usize);
                let reversed = !gone && {
                    let new = data.as_ref().map_or(&[][..], |d| &d.stops[..]);
                    let old = if self.net.line_ok(id) { self.net.line_stops(id) } else { &[] };
                    old.len() >= 2 && old != new && old.iter().eq(new.iter().rev())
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
                    was_daily.as_ref().filter(|_| !data.as_ref().is_some_and(crate::track::net::line_runs_once)).map(|d| {
                        let mut next = (**d).clone();
                        next.swap_ways();
                        std::rc::Rc::new(next)
                    })
                } else {
                    None
                };
                let built = self.svc.lines.get(id as usize).is_some_and(|s| s.built);
                let old = if restore {
                    // line_data keeps every settled slot in tph and x.tph, even when one row sets several.
                    let slots = data.as_ref().map(|d| {
                        let rates = places(d.tph, d.x.tph);
                        let order = PERIOD_PLACE[ROWS_MAX - ROWS_MIN];
                        std::array::from_fn(|s| if self.net.slot_worked(s) { rates[order[s]] } else { 0.0 })
                    });
                    let old = self.net.put_line_with_service(id, data, built)?;
                    if let Some(tph) = slots {
                        self.net.line_tph[id as usize] = tph;
                    }
                    old
                } else {
                    self.net.set_line_with_service(id, data, built)?
                };
                if let Some((routes, backs)) = carried {
                    self.net.touch.route_lines.truncate(routes);
                    self.net.touch.backs.truncate(backs);
                }
                let inv = Op::RestoreLine { id, data: old };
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
            Op::AutoSpace { id, on } => {
                if !n.line_ok(id) {
                    return Err(Issue::NoSuchLine { line: id });
                }
                Op::AutoSpace { id, on: n.set_autospace(id as usize, on) }
            }
            Op::StopTime { id, run, stop, stop_s } => {
                if !n.line_ok(id) || !n.stop_times_allowed(id) || stop == 0
                    || stop_s.is_some_and(|s| s == 0 || s > crate::track::daily::MAX_STOP_S)
                    || n.line_runs(id).get(run).and_then(|way| way.get(stop)).is_none() {
                    return Err(Issue::LineSchedule { line: id });
                }
                let circuit = &mut n.line_circuit[id as usize];
                let prev = circuit.arriving(run, stop).stop_s;
                circuit.change_stop(run, stop, |s| s.stop_s = stop_s);
                n.touch.lines.push(id);
                n.touch.schedules.push(id);
                Op::StopTime { id, run, stop, stop_s: prev }
            }
            Op::DailySchedule { id, daily } => {
                if !n.line_ok(id) {
                    return Err(Issue::NoSuchLine { line: id });
                }
                let clear = daily.is_none();
                let restore = Op::DailySchedule { id, daily: n.set_daily(id as usize, daily) };
                if clear && n.line_runs(id).iter().flatten().any(|s| s.stop_s.is_some()) {
                    let mut back = vec![restore];
                    for (run, way) in n.line_runs(id).iter().enumerate() {
                        for (stop, s) in way.iter().enumerate().skip(1) {
                            if s.stop_s.is_some() {
                                back.push(Op::StopTime { id, run, stop, stop_s: s.stop_s });
                            }
                        }
                    }
                    n.line_circuit[id as usize].each_stop(|s| s.stop_s = None);
                    n.touch.lines.push(id);
                    Op::Batch(back)
                } else { restore }
            }
            Op::MovePlan(plan) => Op::MovePlan(std::mem::replace(&mut n.move_plan, plan)),
            Op::Laid(l) => {
                n.touch.laid.push(&l);
                Op::Batch(vec![])
            }
            Op::Spread { node, pushes } => Op::Spread { node, pushes: n.set_station_spread(node, pushes) },
            Op::JoinSpread { target, parts } => {
                let edges = n.touch.built_edges.len();
                let mut changes: Vec<(u32, Vec<super::net::Push>, Vec<super::net::Push>)> = vec![];
                for st in n.stations.iter().flatten() {
                    if !st.spread.iter().any(|p| parts.iter().any(|x| x.piece == p.piece)) {
                        continue;
                    }
                    let Some(&leader) = st.nodes.first() else { continue };
                    let mut next: Vec<super::net::Push> = Vec::with_capacity(st.spread.len());
                    for &p in &st.spread {
                        let Some(part) = parts.iter().find(|x| x.piece == p.piece) else {
                            next.push(p);
                            continue;
                        };
                        let key = part.key(p.key);
                        let np = if !part.flip {
                            super::net::Push { piece: target, key, s: p.s.map(|s| part.at(s)), d: p.d, l: p.l, v: p.v }
                        } else {
                            super::net::Push {
                                piece: target,
                                key,
                                s: [part.at(p.s[1]), part.at(p.s[0])],
                                d: p.d.on_copy(false),
                                l: [p.l[1], p.l[0]],
                                v: [p.v[1], p.v[0]],
                            }
                        };
                        let dup = next.iter().any(|q| {
                            q.piece == np.piece
                                && q.key == np.key
                                && (q.s[0] - np.s[0]).abs() < 0.5
                                && (q.s[1] - np.s[1]).abs() < 0.5
                                && q.d.gap(np.d).abs() < 1e-3
                                && (q.l[0] - np.l[0]).abs() < 0.5
                                && (q.l[1] - np.l[1]).abs() < 0.5
                        });
                        if !dup {
                            // Merge adjacent zero-S halves across a dissolved loose-end joint into one continuous push.
                            if let Some(q) = next.iter_mut().find(|q| {
                                q.piece == np.piece
                                    && q.key == np.key
                                    && q.d.gap(np.d).abs() < 1e-3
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
                if n.edge_built[target as usize] {
                    // A join by itself changes no track: the joined piece is changed only if one of its parts was.
                    let built = &mut n.touch.built_edges;
                    built.truncate(edges);
                    if let Some(own) = built.iter().rposition(|&e| e == target) { built.remove(own); }
                    if parts.iter().any(|p| built.contains(&p.piece)) { built.push(target); }
                }
                n.touch.joins.push(TrackRemap::Join { onto: target, parts });
                Op::Batch(back)
            }
            Op::Carve(ops, from) => {
                let inv = self.apply_raw(Op::Batch(ops))?;
                self.net.touch.carved = from;
                return Ok(inv);
            }
            Op::Marks { node, marks } => Op::Marks { node, marks: n.load_table.marks.insert(node, marks).unwrap_or_default() },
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
            Op::Split { edge, s, node, new_edge, ends: cut_ends } => {
                let (mut nd, mut first, mut second) = n.split_plan(edge, s)?;
                if first.b != if n.node_ok(node) { node } else { u32::MAX } {
                    return Err(Issue::NoSuchNode { node });
                }
                if n.edge_ok(new_edge) {
                    return Err(Issue::NoSuchEdge { edge: new_edge });
                }
                let bp = n.blueprint_host(first.b);
                first.b = node;
                second.a = node;
                // T-4037: the anchors on the piece by their records (a batch's ops before this one are not derived)
                let anchors = n.anchors_by_record(edge);
                let ends: Vec<u32> = n.homed_ends(edge).collect();
                let has_spread = n.stations.iter().flatten().any(|st| st.spread.iter().any(|p| p.piece == edge));
                let has_ease = !n.edge_recs[edge as usize].eases().is_empty();
                // where the split falls on the piece (its geometry does not change; lengths are derived later)
                // (from the pieces as the vertices fit them: after an earlier op of the batch on this piece, such as a join
                // or an earlier split in the same batch, the stored pieces are the old ones or empty)
                // (and its length from that fit too: `edge_len` is the old one's until the batch is derived, T-6179)
                let (len1, orig_len) = if bp.is_none() && anchors.is_empty() && !has_spread && !has_ease && !n.edge_pieces(edge).is_empty() {
                    (n.project(edge, nd.x, nd.y).0, n.edge_len[edge as usize])
                } else {
                    let f = n.fit_shape(&n.edge_vertices(edge));
                    let nx = super::frame::near_x(nd.x, n.node_x[n.edge_a[edge as usize] as usize]);
                    (super::geom::project(&f.pieces, nx, nd.y).0, f.len)
                };
                if bp.is_some() {
                    nd.flying = n.node_flying[node as usize];
                }
                let halves = first.tracks.recs_mut().iter_mut().zip(second.tracks.recs_mut());
                let cut_ends = if bp.is_some() {
                    halves.map(|(a, z)| (a.key, [a.end[1], z.end[0]])).collect()
                } else {
                    for (a, z) in halves {
                        if let Some(&(_, ids)) = cut_ends.iter().find(|x| x.0 == a.key) { [a.end[1], z.end[0]] = ids; }
                    }
                    cut_ends
                };
                let mut conns = n.conns_at(node).to_vec();
                conns.extend(cut_ends.iter().map(|&(_, [a, z])| (a, z)));
                let mut junction = vec![Op::Node { id: node, data: Some(nd) }, Op::Conns { node, conns }];
                let (bp, len1) = bp.map_or((0, len1), |(_, ix, b)| (ix, b.chainage()));
                // T-5401, T-5418b: the drawn profile and the stations' pushes sliced onto both halves, no rail moving
                let ([first_eases, second_eases], spread_ops) = n.slice_lateral(edge, [edge, new_edge], len1, orig_len, [0.0; 2]);
                first_eases.apply(&mut first.tracks);
                second_eases.apply(&mut second.tracks);
                junction.extend([Op::Edge { id: edge, data: Some(first) }, Op::Edge { id: new_edge, data: Some(second) }]);
                let (edges, nodes) = (n.touch.built_edges.len(), n.touch.built_nodes.len());
                let mut undo = UndoLog::default();
                undo.apply(self, Op::Batch(junction))?;
                let n = &self.net;
                // those past where it fell (a split snaps its place) go to the second half, and a path's parts
                // follow: the c-th part, cut by the split, is the first half's last and the second's first
                let c = anchors.iter().filter(|a| a.1 < len1).count() as u32;
                let before = n.edge_recs[edge as usize].blueprint_nodes().len() as u32;
                let remap = TrackRemap::Split { edge, new_edge, len1, c, before, shift: bp.max(before) };
                let mut ops = remap.station_ops(n, anchors.iter().map(|a| a.0).chain(ends));
                ops.extend(spread_ops);
                carry_lines(n, &mut ops, &[], std::slice::from_ref(&remap));
                undo.apply(self, Op::Batch(ops))?;
                // A cut by itself changes no track: the new half is changed only if the piece already was.
                let t = &mut self.net.touch;
                t.built_edges.truncate(edges);
                t.built_nodes.truncate(nodes);
                if t.built_edges.contains(&edge) { t.built_edges.push(new_edge); }
                t.laid.follow_cut(&remap);
                t.cuts.push(remap);
                undo.into_op()
            }
            Op::DeleteEdge { id } => {
                if !n.edge_ok(id) {
                    return Err(Issue::NoSuchEdge { edge: id });
                }
                let mut hands: Vec<TrackRemap> = n.homed_ends(id).map(|m| TrackRemap::hand(n, m, id)).collect();
                let ends = [n.edge_a[id as usize], n.edge_b[id as usize]];
                let mut undo = UndoLog::default();
                // T-5417: Op::Edge(None) deletes the piece and prunes spreads; lines are re-derived in the single pass.
                undo.apply(self, Op::Edge { id, data: None })?;
                for node in ends {
                    // Only real branches keep a blueprint node alive.
                    if self.net.node_ports[node as usize].n != 0 { continue; }
                    let Some((host, i, _)) = self.net.blueprint_host(node) else { continue };
                    hands.push(TrackRemap::Unplan { edge: host, i });
                    let mut data = self.net.edge_data(host).unwrap();
                    data.tracks.set_blueprint_nodes(data.tracks.blueprint_nodes().iter().filter(|b| b.node != node).cloned().collect());
                    undo.apply(self, Op::Edge { id: host, data: Some(data) })?;
                }
                if !hands.is_empty() {
                    let n = &self.net;
                    let mut ops = Vec::new();
                    for hand in &hands {
                        if let TrackRemap::Hand { node, .. } = *hand {
                            if let (Some(d), Some(at)) = (n.station_data(node), n.handed_at(node, hand)) {
                                ops.push(Op::Station { node, data: Some(StationData { at, ..d }) });
                            }
                            ops.extend(hand.marks_op(n, node));
                        }
                    }
                    carry_lines(n, &mut ops, &[], &hands);
                    undo.apply(self, Op::Batch(ops))?;
                }
                undo.into_op()
            }
            Op::Batch(ops) => {
                let mut undo = UndoLog(Vec::with_capacity(ops.len()));
                for o in ops {
                    undo.apply(self, o)?;
                }
                undo.into_op()
            }
        })
    }

    /// Cost and validity of a fitted alignment not yet built (the drawing tool's preview runs the same
    /// code): its track cost (water included) and its geometry problems.
    pub fn preview_fit(&self, f: super::geom::Fit, tracks: u8, kind: super::params::TrackKind) -> (super::geom::Fit, f64) {
        let mut wet = vec![];
        super::cost::water_spans(f.len, |s| { let (x, y, _) = super::geom::pos_at(&f.pieces, s); (x, y) }, self.net.water_mask.as_ref(), &mut wet);
        let ground = self.ground_of(&f);
        let c = super::cost::track_cost_t(f.len, &f.vert, &wet, &ground, tracks, kind);
        (f, c)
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
        if kind.spec().on_sight {
            return (0.0, 0.0);
        }
        let mut cross = vec![];
        let frame = self.net.frame();
        super::roads::crossings(f.len, |s| { let (x, y, _) = super::geom::pos_at(&f.pieces, s); frame.to_lonlat(x, y) }, &self.net.roads, &mut cross);
        super::roads::charge(&f.vert, &cross)
    }

    /// Metres of a fitted alignment for the track tool's tag: in each terrain class where the class
    /// is charged (T-1270: off water, at elevation -1 and above), then over water at any level
    /// (T-1887), and the terrain surcharge actually charged (in preview units, over `price_scale`)
    /// for the roughest charged class.
    pub fn ground_metres(&self, f: &super::geom::Fit, kind: super::params::TrackKind) -> ([f64; 5], f64) {
        let mut out = [0.0; 5];
        let mut adds = [0.0f64; 4];
        let ground = self.ground_of(f);
        let mut wet = vec![];
        super::cost::water_spans(f.len, |s| { let (x, y, _) = super::geom::pos_at(&f.pieces, s); (x, y) }, self.net.water_mask.as_ref(), &mut wet);
        if ground.is_empty() && wet.is_empty() {
            return (out, 0.0);
        }
        let spec = kind.spec();
        super::cost::track_cost_parts_t(f.len, &f.vert, &wet, &ground, 2, kind, |level, w, _, class, m, _| {
            if w {
                out[4] += m;
            } else if level > Lv::of(TERRAIN_MIN_LEVEL - 1) {
                let c = class.min(3) as usize;
                let add = level.blend(|l| super::cost::terrain_surcharge(l, class) * spec.terrain_at(l)) / spec.price_scale;
                if c == 0 || add > 0.0 {
                    out[c] += m;
                    adds[c] = adds[c].max(add);
                }
            }
        });
        let add = [3, 2, 1].into_iter().find(|&c| out[c] >= 1.0).map_or(0.0, |c| adds[c]);
        (out, add)
    }

    /// Resources at or above 75% for a level (what T-031 marks on the map).
    pub fn busy(&self, level: usize) -> Vec<(usize, ResKind, f64, f64)> {
        let c = &self.svc.cap;
        (0..c.res.len()).filter(|&r| c.rho[r][level] >= 0.75).map(|r| (r, c.res[r].kind, c.rho[r][level], c.delay[r][level])).collect()
    }
}

#[derive(Clone)]
struct SpreadBefore {
    built: bool,
    plats: Vec<(u32, u8, f64, f64)>,
    nodes: Vec<u32>,
    spread: super::net::Before,
    partners: Vec<(u32, super::net::Covered)>,
}

impl SpreadBefore {
    fn prior<'a>(was: &'a [Self], net: &Network, sn: u32) -> Option<std::borrow::Cow<'a, super::net::Before>> {
        super::net::Before::combined(was.iter()
            .filter(|w| w.nodes.iter().any(|&n| net.node_ok(n) && net.spread_node(n) == sn))
            .map(|w| &w.spread))
    }

    fn follow_cut(&mut self, cut: &TrackRemap) {
        let TrackRemap::Split { edge, new_edge, len1, .. } = *cut else { return };
        if self.plats.iter().any(|&(e, ..)| e == edge) {
            let mut next = Vec::with_capacity(self.plats.len() + 2);
            for (e, k, lo, hi) in std::mem::take(&mut self.plats) {
                if e != edge { next.push((e, k, lo, hi)); continue; }
                if lo < len1 - 1e-6 { next.push((edge, k, lo, hi.min(len1))); }
                if hi > len1 + 1e-6 { next.push((new_edge, k, (lo - len1).max(0.0), hi - len1)); }
            }
            self.plats = next;
        }
        self.spread.follow_cut(cut);
        for (_, cov) in &mut self.partners {
            cov.follow_cut(cut);
        }
    }
}

fn roots_of(net: &Network, nodes: &[u32]) -> std::collections::BTreeSet<u32> {
    nodes.iter().filter(|&&n| net.node_ok(n)).map(|&n| net.spread_node(n)).collect()
}

#[derive(Clone, Default)]
pub(super) struct SpreadPlan {
    added: Vec<(u32, u8)>,
    new_bundled: Vec<u32>,
    stations: Vec<(u32, StationEdit, Option<SpreadBefore>)>,
    join_targets: Vec<SpreadBefore>,
    splits: Vec<(u32, Vec<u32>)>,
    laid_validate: Vec<u32>,
    /// Only neighbours with valid held spreads before the edit can newly fail Construct.
    planned_neighbors: Vec<(u32, Vec<u32>)>,
    surviving_nodes: Vec<u32>,
    /// Removing a station can erase its pushes before any spread batch runs.
    meetings: crate::track::ends::MeetingPairs,
}

impl SpreadPlan {
    fn follow_cuts(&mut self, cuts: &[TrackRemap]) {
        for cut in cuts {
            if let TrackRemap::Split { edge, new_edge, .. } = *cut {
                let add: Vec<_> = self.added.iter().filter(|&&(e, _)| e == edge).map(|&(_, k)| (new_edge, k)).collect();
                self.added.extend(add);
            }
            self.meetings.follow_cut(cut);
            for (_, _, before) in &mut self.stations {
                if let Some(b) = before { b.follow_cut(cut); }
            }
            for b in &mut self.join_targets {
                b.follow_cut(cut);
            }
        }
    }
}

pub(super) fn plan_spread_edits(net: &Network, op: &Op) -> SpreadPlan {
    use super::net::MovePlan;
    let mut final_stations: std::collections::BTreeMap<u32, Option<StationData>> = Default::default();
    let mut new_node_pos: std::collections::HashMap<u32, (f64, f64)> = Default::default();
    let mut has_geom = false;
    let mut next_mp: Option<&MovePlan> = None;
    fn walk<'a>(
        op: &'a Op,
        net: &Network,
        added: &mut Vec<(u32, u8)>,
        new_bundled: &mut Vec<(u32, Vec<u8>)>,
        split_new: &mut Vec<u32>,
        deleted: &mut std::collections::HashSet<u32>,
        final_stations: &mut std::collections::BTreeMap<u32, Option<StationData>>,
        new_node_pos: &mut std::collections::HashMap<u32, (f64, f64)>,
        has_geom: &mut bool,
        next_mp: &mut Option<&'a MovePlan>,
    ) {
        match op {
            Op::Batch(v) => v.iter().for_each(|o| walk(o, net, added, new_bundled, split_new, deleted, final_stations, new_node_pos, has_geom, next_mp)),
            Op::Node { id, data } => {
                *has_geom = true;
                if let Some(d) = data {
                    new_node_pos.insert(*id, (d.x, d.y));
                }
            }
            Op::Split { new_edge, .. } => {
                *has_geom = true;
                split_new.push(*new_edge);
            }
            // (a piece that takes the number of one deleted before it is new, not that one with other tracks)
            Op::Edge { id, data: Some(d) } if net.edge_ok(*id) && !deleted.contains(id) => {
                *has_geom = true;
                let old = &net.edge_recs[*id as usize];
                for r in d.tracks.recs() {
                    if old.slot_of(r.key).is_none() {
                        added.push((*id, r.key));
                    }
                }
            }
            Op::Edge { id, data: Some(d) } if d.bundle.is_some() => {
                *has_geom = true;
                new_bundled.push((*id, d.tracks.recs().iter().map(|r| r.key).collect()));
            }
            Op::Edge { id, data: None } | Op::DeleteEdge { id } => {
                *has_geom = true;
                deleted.insert(*id);
            }
            Op::Edge { .. } => *has_geom = true,
            Op::Station { node, data } => {
                *has_geom = true;
                final_stations.insert(*node, data.clone());
            }
            Op::MovePlan(p) => *next_mp = Some(p),
            _ => {}
        }
    }
    let mut plan = SpreadPlan::default();
    let mut new_bundled = vec![];
    let mut split_new = vec![];
    walk(op, net, &mut plan.added, &mut new_bundled, &mut split_new, &mut Default::default(), &mut final_stations, &mut new_node_pos, &mut has_geom, &mut next_mp);
    for (id, keys) in new_bundled {
        if !split_new.contains(&id) {
            plan.new_bundled.push(id);
            for k in keys {
                plan.added.push((id, k));
            }
        }
    }
    let has_move_plan_apply = has_geom && next_mp.is_some() && !net.move_plan.is_empty();

    if has_move_plan_apply {
        if let Some(next) = next_mp {
            for &e in net.move_plan.edges.keys() {
                if !next.edges.contains_key(&e) && net.edge_ok(e) {
                    for m in net.stops_cut_on(e) {
                        plan.laid_validate.push(m);
                    }
                }
            }
            for &m in net.move_plan.anchors.keys() {
                if !next.anchors.contains_key(&m) && net.anchor_of(m).is_some() {
                    plan.laid_validate.push(m);
                }
            }
        }
    }

    let (splits, joins) = if final_stations.is_empty() { Default::default() } else { split_parts(op) };
    plan.splits = splits;
    let mut edited: Vec<_> = plan.laid_validate.iter().map(|&n| (n, true)).collect();
    for (node, data) in final_stations {
        let Some(edit) = StationEdit::before(net, node, data.as_ref(), &plan.splits, &joins) else { continue };
        if !matches!(edit, StationEdit::Remove) {
            edited.push((node, !matches!(edit, StationEdit::Platforms { .. })));
        }
        if matches!(edit, StationEdit::Remove | StationEdit::Reassign) {
            net.meeting_pairs(net.stored_spread(node).iter().map(|p| p.piece), &mut plan.meetings);
            if let Some(sid) = net.station_of(node) {
                plan.surviving_nodes.extend(net.station_nodes(sid).iter().copied().filter(|&m| m != node));
            }
        }
        let capture = |node| {
            let sn = net.spread_node(node);
            let (owner, members) = if net.station_faced(node) { net.stored_spread_group(sn) } else { (sn, vec![]) };
            let mut partners = vec![];
            if members.len() > 1 {
                let covered = net.covered(&net.live_stored_spread(owner), &members, &[], false);
                for m in members {
                    if m != sn {
                        partners.push((m, covered.clone()));
                    }
                }
            }
            let nodes = net.station_nodes(net.station_of(node).unwrap()).to_vec();
            SpreadBefore { built: net.station_built(node), nodes, plats: net.platform_spans(sn, false), spread: net.spread_before(sn, owner), partners }
        };
        // A join can leave every platform at the destination untouched, with no Station op for it.
        if matches!(edit, StationEdit::Place | StationEdit::Reassign) {
            if let Some(&target) = data.as_ref().and_then(|d| d.id).and_then(|id| net.station_nodes(id).first()) {
                if !plan.join_targets.iter().any(|w| w.nodes.contains(&target)) {
                    plan.join_targets.push(capture(target));
                }
            }
        }
        let before = edit.needs_old_spread().then(|| capture(node));
        plan.stations.push((node, edit, before));
    }

    let mut edited_pos = vec![];
    let mut edited_roots = std::collections::BTreeSet::new();
    for (n, definite) in edited {
        let root = if net.node_ok(n) { net.spread_node(n) } else { n };
        let surviving = plan.surviving_nodes.contains(&root);
        if definite && !surviving {
            edited_roots.insert(root);
        }
        let exclude = (!surviving).then_some(root);
        if let Some(&(x, y)) = new_node_pos.get(&n) {
            edited_pos.push((n, exclude, x, y));
        } else if net.node_ok(n) {
            edited_pos.push((n, exclude, net.node_x[n as usize], net.node_y[n as usize]));
        }
    }
    if !edited_pos.is_empty() {
        for st in net.stations.iter().flatten() {
            let Some(&leader) = st.nodes.first() else { continue };
            if !net.node_ok(leader) || edited_roots.contains(&leader) || !net.station_planned(leader) {
                continue;
            }
            let (lx, ly) = (net.node_x[leader as usize], net.node_y[leader as usize]);
            let reach = 1000.0 * net.k_at(ly);
            // A platform lost with its track can still be a neighbour of a different edit.
            let near: Vec<_> = edited_pos.iter().filter_map(|&(n, exclude, ex, ey)| {
                (exclude != Some(leader) && super::frame::wrap_dx(lx - ex).hypot(ly - ey) <= reach).then_some(n)
            }).collect();
            if !near.is_empty() && net.planned_spread(leader).1.is_ok() {
                plan.planned_neighbors.push((leader, near));
            }
        }
    }
    plan
}

#[test]
fn t6634_a_lost_platform_still_neighbours_another_edit() {
    use crate::track::wasm::test_util::{api_rich, edge_at, ends, free};
    let mut a = api_rich();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0);
    let e = edge_at(&a, 1000.0);
    let [held, other] = [1000.0, 1700.0].map(|x| {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, "S".into(), 0, 4, x, 0.0), 0, "{}", a.issue_text());
        a.last_stations()[0]
    });
    assert_eq!(a.construct_all(), 0);
    let key = a.w.net.edge_recs[e as usize].recs()[0].key;
    let platform = a.w.net.node_platforms(held).find(|(_, p)| {
        matches!(p.at(), Some(PlatformAt::On { key: k, .. }) if k == key)
    }).unwrap().0;
    assert_eq!(a.set_platform_edges(held, platform.0, 0.0, 1, 1), 0, "{}", a.issue_text());
    assert!(a.w.net.station_planned(held));
    assert_eq!(a.delete_pick(&[e], &[3], &[]), 0, "{}", a.issue_text());
    assert!(a.w.net.station_planned(held));
    let drop = Op::Station { node: held, data: a.w.net.station_data(held) };
    let mut longer = a.w.net.station_data(other).unwrap();
    longer.platform = 220;
    let op = Op::Batch(vec![drop, Op::Station { node: other, data: Some(longer) }, Op::Edge { id: e, data: a.w.net.edge_data(e) }]);
    assert_eq!(a.undo(), 0);
    let plan = plan_spread_edits(&a.w.net, &op);
    assert_eq!(plan.planned_neighbors, [(held, vec![other])]);
    assert_eq!(a.redo(), 0);
    let owners: Vec<_> = plan.stations.iter().map(|(node, edit, _)| (*node, edit.own_station_edit(&a.w.net, &plan.splits))).collect();
    assert_eq!(owners, [(held, (false, false)), (other, (true, false))]);
}
