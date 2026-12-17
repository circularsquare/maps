VERDICT: simplest
Narrowing `Dirty`, `lay_joins`/`affected_lines` seeds, and `track_changes` at their sources (`derive_with`, `apply_rerouted_inner`, `rederive_ops`) from comparisons those passes already make is simpler than filtering/repairing in the worker (`stateRows.ts`), and stores/reports the changed set once.

2. edit time ok
Removes work on edits (fewer dirty edges/nodes/lines, fewer `lay_joins` seeds and `affected_lines` candidates, fewer worker reads and buffer rebuilds). No whole-world scan in a loop, no skipped cache/gate, and no whole-save work on edits/trials/previews.

3. derived state: none
Only adds a transient changed-subset field to `Derived` ([net.rs:1089](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1089)) computed per `derive_with` call; no persistent derived state is added to `Network` or `TrackWorld`.

4. visible: as asked
Purely narrows the reported changed set; nothing drawn, routed, or charged changes, and dropping an end stop shows up faster.

4b. limits: ok
Both stop rules are relative (Step 1: half of the probed 130 edges / 21 lines; builder: within 20% of live 0.4.7.4 and middle drop in the same `edit_bench` session). No penalty, rule, or test limit is removed.

5. gaps: Fix C leaks, missed `Derived.edges`/`nodes` readers (especially `lines_touched_with`/`services_begin`), `Touch` no-op assumption, `rederive_ops` second `Op::Line` push, wrong file for `merge_derived`, and missing `gates.mjs`.
- **Fix C still leaks `track_changes` in three places**: gating `derive_with` on `LineChecks::Watch` misses `set_bundle_of` ([net/store.rs:613](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L613), called during `apply_op` from [net/edit.rs:282](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L282), `:362`, `:385`), `allow_mend` trials where `watch = !trial || allow_mend` ([world/reroute.rs:88](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L88)), and real edits that fail validation and roll back after running `derive` ([world/history.rs:1246-1254](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1246-L1254)). Save/restore `track_changes` around trials/sketches/rollbacks (or feed it from committed `Dirty`), or the new sketch+unsketch test can fail on bundled pieces.
- **Missed `Derived.edges`/`nodes` readers**: the plan's readers table omits `lines_touched_with` (`back_watch(&der.edges)` at [world/history.rs:1572](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1572), `back_over` at `:1574`) and `services_begin`/`services_weekend`/`services_time` ([world/history.rs:1343](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1343), `:1347`, `:1395`, `:1415`, `:1538-1539`). If `der.edges`/`der.nodes` stay wide while only `Dirty` uses the subset, `back_watch(&der.edges)` and `update_scoped` still see the wide fan-out (Step 1 should check whether `lines_touched_with` is feeding the 21 lines). Fix A also omits `Dirty` builders at [world/history.rs:688](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L688) (`take_back_local`), `:1335` (`services_begin` early return), and `:326` (`trial_with`), and the readers table misses [world/reroute.rs:152](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L152) (`home_ops`), `:235`, `:378-379`, `:410-411`.
- **Minor code mismatches**: `merge_derived` is in [world/reroute.rs:759](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L759), not `world/history.rs`. In Fix A, `derive_with` only receives `t: &Touch` after `apply_op` has already mutated `Network` ([net/edit.rs:261](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L261), `:390`), so it cannot tell whether an op wrote identical data unless `net/edit.rs` skips no-op touches or `t.edges`/`t.nodes` are always kept in the subset. In Fix B, `rederive_ops`'s `Why::Kept` arm ([world/impact.rs:329-336](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L329-L336)) only runs when `resplit_routed` returns `Some`, while the bottom arm ([world/impact.rs:382](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L382)) also pushes `Op::Line` unconditionally.
- **Done command**: add `node trainworld/checks/gates.mjs --change fix` ([CLAUDE.md:150](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L150)). Fixture (`T-007-real-nyc.save` / scene library) is fine; no new setting or post-edit pricing step.

6. goal P2 still untrue: only closes the end-stop drop's `buffers`/dirty-set gap on NYC, leaving the +80 ms `apply` gap, station build, undo, and loading/other big saves; held by T-6806, T-6804, and other P2 edit/load tasks.
goals: none further away
Improves P1 and P2 without adding any refusal, rollback, or track/line rule regression.

CHECK: PASS WITH FIXES
