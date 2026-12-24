VERDICT: simplest

1. **Simplest model & rule**
   - Checking the limit in `pace_merges(true)` (`trainworld/sim/src/track/world/settle.rs:372, 453-474`) is the simplest model: it fixes the one place that adopts saved paces for weekdays, weekends, and `reslot` (`trainworld/sim/src/track/world/load.rs:336, 720-723`; `settle.rs:858`), adds no state or save format change, and avoids the churn of recomputing pacing on every load (`T-7652-plan.md:25-33`).
   - **In-play source check**: changing a line's trains in play already drops stale pacing via `pace_merges(false)` (`settle.rs:304, 433-444, 486, 506, 1025`). The only in-play paths that can leave a stale pace are `reslot` (`load.rs:707-725`, which copies `line_pace` in `seed_slots` at `net/service.rs:493, 496` and reloads through `pace_merges(true)` — so this plan fixes it too), cross-reload 0.5% creep (capped by this plan), and `retime_with`'s `settle_unpaced(false)` (`load.rs:649`, only when `end_k` changes).
   - rule: Count lines meeting at a merge run one headway only while each line's own headway is within 3% of the slowest (4.2% when adopted from a save, allowing slack and drift); exceptions: 0.5% drift hold in play (`PACE_HOLD`, keep: without it London's 130 merged lines re-pace on every edit, T-3388); paces shorter than a line's own headway are left alone on load (keep: `running_paced` at `net/service.rs:877` and `spare_paced` at `service/lattice.rs:510-519` already make them no-ops).

2. edit time ok
   - `pace_merges(true)` runs only on load and `reslot`, never on normal edits (`pace_merges(false)` is untouched). On load it adds one comparison per paced line in an existing loop, plus a second `settle_unpaced(false)` only when a pace is actually dropped (0 on typical, Amsterdam, North America, Belgrade, real NYC).

3. derived state: none
   - No new derived state is introduced; `line_pace`, `line_pace_rest`, `pace_in`, and `pace_in_rest` already exist. (See gap 1 below for keeping `pace_in` fresh after the second settle.)

4. visible: as asked
   - On saves with no out-of-rule pace, nothing changes. On affected saves (e.g. Arab Homeland: 10 paces on 9 lines; 2 of 11 sampled Community saves), freed lines run their full count (raising their running cost), lines sharing their track can slow down (e.g. line 89 +20.8 min — the same shift the first edit triggers today), and saved trip figures recalculate once on that first open. No new UI or text; changelog area `scheduling` exists (`trainworld/tools/changelog.py:58`).

5. limits: ok
   - No fixed speed/memory stop rule, no penalty or test limit removed, no `docs/track-rules.md` rows touched. `spacing.rs:619-626` (valid saved pace round-trip) and `scope_tests.rs:529` (`t7462_weekend_pacing_holds_after_a_load`) stay unchanged.

6. gaps: 4 fixes needed before building
   1. **Opening twice / stale `pace_in` (`load.rs:332-338`, `settle.rs:453-474`)**: `pace_merges(true)` fills `self.pace_in` *before* the second `settle_unpaced(false)` runs. On Arab Homeland that second settle moves 14-22 lines (line 89 +20.8 min), leaving `self.pace_in` with pre-settle headways on the first open (differing from a second open, and risking a cascade if any other line's round trip shortened past 4.2%). Fix: loop `pace_merges(true)` + `settle_unpaced(false)` (up to `PACE_ROUNDS`, breaking when `pace_merges(true)` returns `false`) so `pace_in` is refreshed on the final pass and opening twice is guaranteed identical.
   2. **`line_phase_rest` / `line_split_rest` desync (`load.rs:348-359, 878-882`)**: if weekday paces are dropped and `place_departures(&week_moved)` runs while `rest_solved && !line_phase_rest.is_empty()` and `stale_weekend_lines()` is empty, `place_weekend` does not run. Any line in `week_moved` that shares its weekday departures on weekends (`!runs_own_weekend`) then keeps stale `line_phase_rest` / `line_split_rest`, violating the assertion at `load.rs:878-882`. Fix: also run `place_weekend` when `week_moved` is non-empty (syncing `!own` lines via `share()`).
   3. **`note_weekend_pace` mutates weekday `settle_kept` and empty `line_pace_rest` (`settle.rs:520, 851-863`)**: once `pace_merges(true)` can drop paces, it reaches `self.net.settle_kept.retain(...)` at `settle.rs:520`. `note_weekend_pace` does not swap `settle_kept` with `settle_kept_rest` (unlike `settle_weekend_with` at `settle.rs:976, 1044`), so dropping a weekend pace would mutate weekday `settle_kept`. Also guard writing back to `self.net.line_pace_rest` on `pace_merges(true)` returning `true`, so an empty `line_pace_rest` (older save) is not materialized when nothing was dropped.
   4. **Proof #4/#5 allowlist and script (`T-7652-plan.md:116-117`, `worker_allowlist.py:137, 337-338, 385-387`, `artifacts/trainworld/scratch/t7651/paces4.mjs:16-25`)**: a worker cannot edit `scratch/t7651/count.mjs` or run `node artifacts/trainworld/scratch/t7651/paces4.mjs` (both are outside the worker's own `scratch_dir(tree)`). Also `paces4.mjs` reads `LPC1` from the input save file rather than `a.save()` after loading, and does not compare tree vs master. Fix: tell the worker to build WASM (`agent_cargo.py wasm`), copy/adapt the check into its own `artifacts/trainworld/scratch/<tree>/` folder, inspect `a.save()`'s `LPC1` after loading, and diff tree vs master snapshots.
   - Verified OK: all readers of `line_pace`/`line_pace_rest` (`net/service.rs`, `service/lattice.rs`, `world/load.rs`, `world/settle.rs`, `world/history.rs`, `save/blocks/early.rs`, `spacing.rs`, `scope_tests.rs`); `wasm/scope_tests.rs` is in `UNKEYED` (`checks/track-rules.mjs:154`); budget row matches (`CLAUDE.md:188, 217`); 2-run fallback is stated (`T-7652-plan.md:121`). Note: Proof #1 intentionally leaves the remaining partner in a 2-line set with a singleton `line_pace > 0` (`PACE_SLACK` 0.2%), which is harmless.

## Goals

- T-7652 has no goal tag in `trainworld/TASKS.md:208`.
- goals: none further away (on affected old saves, the one-time recalculation on first open is an old-save cleanup, excluded by Performance 2's "Converting an old save doesn't count" in `trainworld/GOALS.md:41`; Saves 1 stays true).

CHECK: PASS WITH FIXES
