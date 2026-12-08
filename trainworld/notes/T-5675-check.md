VERDICT: simplest
edit time ok
derived state: none
visible: the track chip and one-way station clicks offer only complex members (no 300 m neighbours), and trains stop at the stand-ins stored on their runs
gaps: run_nodes r=1 order and Option<u32> for stop_ways; T-5674 moved by_station to perdir.rs::match_run_by_station; pre-migrate keep_backs empty runs; oneleg_tests.rs:1085

**Simplest / edit time / derived state:** Reading `RunStop` (`node`, `side`, `place`) directly via `run_nodes`, `runs_places`, `picks_of` and `ones_of` replaces six `way_stops`/`way_runs` re-derivations and deletes `match_run_by_station` (which rebuilds complexes on misses). Every reader gets cheaper. No new derived state; on the edge, it relies on route writes settling `Auto` stops — the plan rightly flags `add_passing_tracks` ([overtake/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L487-L491)) to settle in the writer rather than repairing on read.

**Visible:** Matches T-5674's accepted rule (12-05); the chip and clicks drop 300 m stand-ins, and any line whose worked-out stand-in disagreed with its stored run now runs as stored (NYC figure diff at landing).

**Gaps (from master + `.tw-trees/t5674`):**
- `run_nodes(runs, stops, r)`: `runs[1]` is stored reversed relative to `stops`, so `r == 1` must match `runs[1]` in reverse (`.rev()`) before `routed_back_stops` reverses it; and `stop_ways` ([perdir.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t5674/trainworld/sim/src/track/perdir.rs#L730-L731)) needs `Option<u32>` (absent -> `u32::MAX`) so passed stops are not read as stopped-at.
- T-5674 drift: `by_station` is now `perdir.rs::match_run_by_station` ([perdir.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t5674/trainworld/sim/src/track/perdir.rs#L322-L333)), called by [validate.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t5674/trainworld/sim/src/track/net/validate.rs#L387) and `stop_ways` ([perdir.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t5674/trainworld/sim/src/track/perdir.rs#L707)). Delete `match_run_by_station`, and have `stop_ways` call `match_run` on `fwd` (not `stops`).
- Pre-migration `keep_backs`: [load.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t5674/trainworld/sim/src/track/world/load.rs#L47-L50) calls `keep_backs` (`check_route_with` at [perdir.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t5674/trainworld/sim/src/track/perdir.rs#L998-L1009)) before `migrate_runs()`, when `line_runs` is empty on pre-level-72 saves; verify old saves with stand-ins still load cleanly.
- Missed caller: [oneleg_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneleg_tests.rs#L1085) calls `back_way_stops` (planned for deletion) and must move to `run_nodes`.
- Done commands: all listed commands (including `t5531_real_saves_hold_invariants`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py).

**Depends on T-5674:** Yes — must wait for T-5674 to land (`autofill_in` storing serving node, `picks_of`, `serving_station(..., cx, prefer)`, `resplit_routed`, and its final `validate.rs`/`perdir.rs`/`load.rs` state). (`git -C ... diff` was denied by sandbox rules, so T-5674 was verified by reading `.tw-trees/t5674` files directly.)

**One landing (~90 min)?** Yes, right at ~90 min (12 sim files, mechanical reader swaps). If the overtake settle or `check_route_with` callers expand after T-5674 lands, splitting the `validate.rs` bullet into a follow-up keeps it safely inside one run.
