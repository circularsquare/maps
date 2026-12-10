# T-5859 design: the plan's spreads stored on the planned view (amends notes/T-5859.md, after notes/T-5859-review.md)

**Invariant.** While `move_plan_rows` reads the planned view, each station the plan touches stores the spread Construct would store there, so `spread_all()` is the only spread index and every reader agrees (`station_slot_offs`, `linked_end_offs`, `rail_polylines_in`, `platform_way_in`, `leads_at`); the live network's stored spreads are the same before and after the call.

**Why this model.** `spread_all()` has about 15 readers in the sim. A second index (`spreads_laid`) has to be threaded into every one a move-plan reader reaches, and the review already found two it missed. Storing the planned pushes once removes that kind of bug. `Op::Spread` with its inverse is how commits, undo and edit trials already change stored spreads, so it adds no new state. Not in `try_with_planned_view` for every caller: the reshape, move and add-point callers (and their drag previews) make edits against the view. Stored planned spreads would change what those edits are checked against and add spread work to every drag frame. That is a separate question; nothing to file unless a bug shows it.

## Change by file

- **world/ops.rs**: move the `Ok` arm of `apply_spread_updates`' `record_result` into one `pub(crate)` function, `cluster_spread_ops(net, cluster, pushes) -> Vec<Op>`. The leader gets `pushes` when they differ from its stored ones, and every other member that stores a spread gets an empty one. `record_result` calls it, so one place owns how a cluster's spread is stored.
- **wasm/move_plan.rs `planned_spreads`**: keep its selection (the plan's anchors and nodes, anchors on its pieces, stations pushing its pieces via `stored.on`) and its `compute_station_spread_full(n, false)`. Return `Vec<Op>` through `cluster_spread_ops`, plus an empty `Op::Spread` for an unfaced root that still stores one (as `process_full` does). On `Err` (no room) keep the stored spread, as Construct's non-strict pass does.
- **wasm/move_plan.rs `move_plan_rows`**, inside the planned-view closure, in straight-line order:
  1. Build the ops.
  2. Collect `drawn`: the planned edges, the pieces of every push in the ops, and the pieces of the touched clusters' stored pushes. Read these before sketching, so a parting the plan takes away is drawn too.
  3. Skip steps 3 to 5 when there are no ops. Otherwise `inv = this.w.sketch(Op::Batch(ops), false)`.
  4. Build the whole row block in an inner closure that returns `Vec<f64>`: no `?`, no early return.
  5. `this.w.unsketch(inv)`, always.
  6. Return the rows.

  The rows call `platform_way_in` and `rail_polylines_in` as on master. If the sketch errs (an `Op::Spread` cannot fail), build the rows unsketched.

## Can't leak (checked on master)

- **Restore**: `set_station_spread` returns the old pushes, so the inverse puts each station back exactly. The unsketch runs on every path, because nothing between sketch and unsketch can return. It also runs before `try_with_planned_view`'s own unsketch, whose inverse has no spread ops and so must find the laid spreads. On `try_with_planned_view`'s no-ops path, `f` runs on the live network, but the inner pair still restores itself.
- **Cache**: `set_station_spread` clears `spread_index` both ways, and `derive_with`'s `drop_spread` also fires on `spread_edges`. Inside the view, `spread_all()` rebuilds once with the planned pushes. Back on the live network, the first reader rebuilds from the restored spreads.
- **Side effects**: the sketch writes no history and no notes (`apply_and_derive_trial`, `note` false). Its `touch` is taken by that derive.

## Cost per `move_plan_rows` call (each state post while a plan is pending; drag frames don't call it)

- **Spread work**: `compute_station_spread_full` per touched cluster, the same as the builder's version. Master's every-node scan and second planned view stay gone.
- **Extra derives**: two `apply_and_derive_trial` calls over a batch touching no edges or nodes, so no piece is refit.
- **Index rebuilds**: `spread_all` rebuilds once inside the view, where `spreads_laid` built the same index before. One more lazy rebuild happens on the live network, which master also paid after the view, since the moved piece carries a spread. About equal to the builder's diff.

## What goes from the diff

- **spread.rs**: all of it (`spreads_laid` and the `spread_all` split). The file goes back to master.
- **polylines.rs**: all of it (`rail_polylines_with`, `platform_way_with`, the `slot =net` nit). The file goes back to master.
- **move_plan.rs**: the `spreads_laid` call, both `_with` calls, and the `Push` import if unused.
- **T-5859.md Outcome**: the "Gap the plan missed" bullet is rewritten to this model.
- **Stays**: the app side, the row layout (a way per anchor, the rail block after), the deletion of `move_plan_spreads`, and the test's rail-gap asserts.

## The two blocking findings

Both become no change at the reader: `station_slot_offs` (finding 1) and `RailAt::new`'s `Join::Link` ends via `linked_end_offs` (finding 2) read `spread_all()`, which now holds the planned pushes. They are one fault. The test below covers 1; 2 needs no test of its own, since it reads the same index.

## Test (move_plan_tests.rs `t4864_same_track_clamping_and_move_plan_rails`, second half)

1. Before `move_plan_rows`, keep the live `stored_spread(isl)` and `station_slot_offs(isl)`.
2. In the anchor row, read the slot offsets (their count is at row offset 10, the values follow it). There should be two, with `|offs[0] - offs[1]| > TRACK_PITCH_M + 1.0`: parted at the new spot. This fails on the builder's diff, which gives plus and minus half the pitch.
3. After the call, the live `stored_spread(isl)` and `station_slot_offs(isl)` equal the kept ones, and a second `move_plan_rows` returns the same rows (restore and cache both ways).

## Estimate

About 45 min for the builder's follow-up (resume the same builder):

- reverting the two files: 5
- `cluster_spread_ops`: 5
- `move_plan_rows` and `planned_spreads`: 15
- the test: 5
- `agent_cargo.py test`, wasm and typecheck: 10
- one new move-plan screenshot: 5
