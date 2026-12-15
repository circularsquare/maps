1.
VERDICT: simplest
Folding `spread_zone_hits`, `record_neighbors`'s all-station `spread_affected_by` scan, `spread_seamed_with` + the `seamed_neighbors` wave loop, and `invariants.rs`'s `owners_on` into one `Network::edit_neighbours` function ([world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L234-L497), [net/spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L614-L673), [invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L597-L627)) is the simplest model that preserves Anita's 12-14 kept one-step neighbour rule. Deferring `own_station_edit` unification to Landing 2 keeps Landing 1 localized.

2.
edit time ok
Removes three every-station scans per station edit (`spread_zone_hits` at [world/ops.rs:234](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L234), [:444](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L444), [:480](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L480); `record_neighbors` at [world/ops.rs:1136](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L1136)) and the unbounded `seamed_neighbors` wave loop ([world/ops.rs:353-365](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L353-L365)), replacing them with local `spread_all().on(piece)` lookups.

3.
derived state: none
No new stored or cached state; `edit_neighbours` reads stored `Station::spread` pushes at the act, and `SpreadPlan::was` is ephemeral pre-edit capture within one edit call.

4.
visible: as asked
Only the edited station and at most one directly meeting neighbour's closing curve move; stations two along stay untouched (Anita 12-14). No new or changed player text.

4b.
limits: ok
Stop rules compare against master in the same run ([T-6577-plan.md:33](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6577-plan.md#L33), [:138](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6577-plan.md#L138), [:147](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6577-plan.md#L147)), with no fixed speed/memory thresholds and no penalty, rule, or test limit loosened (I3 is tightened).

5.
gaps: three localized fixes needed in `world/ops.rs` and `invariants.rs` (readers table, pricing via [net/spread.rs:1769](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1769), fixtures, and done commands all check out against master):
- **`SpreadPlan::was` gating and early return** ([world/ops.rs:183-213](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L183-L213), [:1237-1289](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L1237-L1289)): Storing `was` for every station in `final_stations` (plan lines 41-44) would include renames, `join_carry` (:1249), and track-delete `PendingTrackDrop`s where `all_gone` is true (:189), triggering Batch 2 on neighbours after a rename or track delete. Capture `was` only inside `record_neighbors` (carrying it on `PendingTrackDrop` until Landing 2), and add `&& plan.was.is_empty()` to the early-return guard (:204-213) so deleting a single-node station (where `laid_validate`, `soft`, `old_partners` are all empty) still runs Batch 2.
- **`under` strictness must check post-edit platforms only** ([world/ops.rs:223-235](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L223-L235), [:327-344](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L327-L344)): Plan lines 46-49 ask `edit_neighbours` with `was` and post-edit platforms for `under`. Checking `was` platforms for `under` would make a station delete or shorten strictly refresh (`NoRoomToSpread`) a neighbour that was under the old platform instead of non-strictly refreshing as master does (:343). Compute `under` from the edited stations' platforms *now* only; use `was` only for non-strict neighbour matching.
- **`station_owners` before/after pairing** ([invariants.rs:597-627](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L597-L627)): Calling `edit_neighbours` with before-only and after-only separately (plan lines 57-59) can miss a neighbour B whose non-seamed curve was shortened by newly placed station C (C has no platforms/pushes before, and B's shortened curve may no longer reach C's platform after). Pass the union of edited platforms/pushes (before and after) when testing B's pre-edit pushes.

6.
goal T1 still untrue: platform edits still close gaps (T-6578), linked singles follow live (T-6580), adding back/widening and followed stations still move rails (T-6610, T-6611); held by T-6578, T-6580, T-6610, T-6611.
goals: none further away

CHECK: PASS WITH FIXES
