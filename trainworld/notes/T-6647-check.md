VERDICT: simplest
Allowing `way_out` ([way.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/way.rs#L372-L378)) to step across a `holds_own_shift` joint when `over > 0` and then easing the outward end in the drawn frame after `apply_batch(self, spread_ops)` ([ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L341)) avoids reintroducing `EndFrame::Laid` (deleted by T-6625) and avoids adding any save field. Leaving it to `stale_ends` ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L125-L140)) fails because both pieces changed push and tie at `end_room == 0` ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L332-L335)).

2. edit time ok
Per edited station: one `platform_walk_from` over half the platform length, two push-free `track_laid_at` reads per track per crossed joint ([way.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/way.rs#L342-L349)), and `end_ops` on the eased ends only. No whole-world scan in a loop, no cache skipped, no whole-save work on edit, trial, or preview.

3. derived state: none
The eased ends are computed at the edit from stored `TrackRec`/`TrackEase` records (`holds_own_shift`) and the platform walk; no new cached or synced state is added.

4. visible: as asked
Lengthening (or placing) a station so its platform crosses onto track drawn off its curve is built with uniform spacing along the platform and the return curve starting past the new platform end. No new UI or player text.

4b. limits: ok
No stop rule uses a fixed speed or memory number (`edit_table_tests` compares against master in the same run), and no penalty, rule, or test limit is removed.

5. gaps: three small fixes in `covered_shift_ends` / `apply_spread_updates` (readers table, done commands, fixture, and edit pricing are all ok)
- **Multi-node stations (`laid` vs `plan.laid_validate`):** `laid` in `apply_spread_updates` ([ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L243-L245)) is `roots(&plan.laid_validate)` (`spread_node` leaders). Calling `covered_shift_ends(n)` on `laid` misses non-leader anchor nodes of a multi-node station; iterate `plan.laid_validate` (or `net.station_nodes` for each root, as `platform_spans` does at [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L801-L804)).
- **Non-platform tracks in the same bundle:** `covered_shift_ends` checks `holds_own_shift` only for `anchor_keys`. On a 4-track piece with a 2-track island or outer-only platforms, the non-platform tracks are also pushed across the joint by `way_out` and also hold end ramps on the connector; skipping them leaves them double-pushed and hands both sides to `stale_ends`. Check all joined track pairs across the hop's joint from the near piece to `hop.piece` where `holds_own_shift` is true.
- **Offset-shifted continuations (known limit to note):** if the continuation stored part of the shift in `TrackRec::off` (e.g. asymmetric spread with `cm != 0` at [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1368-L1382), or a straight-on double as in `t6414`), `end_eases` cannot clear `TrackRec::off` and inserts a `min_ramp_len` ease under the platform where `room[0] == 0.0` ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L399-L409)), violating R89. Test 2's symmetric 2- and 4-track shapes have `cm == 0`, so they pass, but this limit should be noted beside the `spread_clear` note.
- **Verified ok:** all 7 symbols in the Readers table match master (`way_out`, `holds_own_shift`, `apply_spread_updates`, `end_ops`, `stale_ends`, `meeting_pairs`, `platform_walk_from`); done commands match the "Trip figures, sim" budget; fixture uses the real player path (`t5230` step 7 at [offset_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L911-L944)); no off-by-default option is added; `end_ops` only edits `TrackEase` and does not affect edit pricing or `refresh_delta` ([ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L369-L382)).

6. goal T4 still untrue: other non-listed track/platform refusals remain; held by T-6492, T-6497
goals: none further away
In [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L759) T-6647 serves `{goal:T4}` ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L8-L12)), alongside open tasks T-6492 and T-6497 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L797-L801)). No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) becomes less true (T8 stays net 0 rules; T1 allows editing a track's own station).

CHECK: PASS WITH FIXES
