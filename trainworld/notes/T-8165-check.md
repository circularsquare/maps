VERDICT: simplest

1. Preserving the open line's per-run stops directly in `close_runs` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L523-L549) beside `opened_at`) instead of flattening to one stop list and re-deriving them is the simplest model; `edited_stops_in` and `every_pass` remain only for one-way loops, balloons/stems, and general list edits.
   - rule: Closing an open line into a circle keeps each direction's stops on its own lap and adds the closing stop; exceptions: (1) a ring whose first stop serves only one direction still closes One way or isn't offered — keep (both laps start and end at the first stop, so one lap can't stop there); (2) a one-way ring closes One way instead of two same-direction laps — keep (R62: otherwise lap 1 would run the same way skipping intermediate stops).

2. edit time risk: two issues in `close_offer`'s fallthrough ([T-8165-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8165-plan.md#L32-L33), [route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L57-L82)):
   - **Double `circle_data` call on fallthrough:** When `circle_data` returns `None` (without lap 0 doubling back), step 4 falls through to `set_stops_data`, which per step 3 calls `circle_data` a second time before running `edited_stops` + `close_way` + `route_existing`. `close_offer` must call the non-circle fallback directly instead of re-entering `circle_data`.
   - **Unbounded extra `route_existing` deferred to worker:** On open lines where `circle_data`'s `route_existing` fails to route (disconnected ends, one-way track without return, R123 1-hour limit), `close_offer` does one extra 2-lap search before falling through, and line 60 defers checking the count to the worker ("if one does, the search of step 4 is the place to look"). Bound this in the plan (e.g., if lap 0 itself has no route on existing track, return `false` without falling through, or measure step 4's fallthrough count on `typical`/`big` first).

3. derived state: none
   - `close_runs` is pure (`Runs -> Runs`); `circle_data` uses `route_existing` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1153-L1155)) and is shared by both preview (`close_offer`) and click (`set_stops_data`), preserving R36.

4. visible: as asked
   - controls: none new
   - No new UI, controls, or in-game strings; one changelog fix in area `track` ([changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L12)).

5. limits: ok
   - Stop rule compares against master via `edit-work.mjs` (no fixed speed/memory threshold), no rule row added/reworded, no refusal loosened, and no changed test expectations approved ([T-8165-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8165-plan.md#L56-L60)).

6. gaps:
   - **All target rule rows are already at 5/5 tests:** Plan line 52 lists the new `#[test]` `t8165_a_ring_with_one_way_stops_closes` "on whichever of D3, R62 and R24 has room for a test (at most 5 each)". On master, D3 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L126)), R62 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L130)), R24 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L120)), R44 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L117)), and R36 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L172)) all already have 5/5 tests (`MAX_TESTS = 5` and `unnamedTrackTests` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L11), [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L117), [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L163-L173)). Fix: run the new assertions as a helper called from an existing test (e.g. `t6122_loop_closed_on_one_way_track_is_set_one_way` in [loop_way_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/loop_way_tests.rs#L321)) or name two existing tests to merge.
   - **Guards in `circle_data` / `close_runs`:** Guard `circle_data` on `!cur.one_way` (matching [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L61-L63)) and `runs[0].len() >= 2 && runs[1].len() >= 2` so open lines with `one_way` set or empty `runs[1]` fall through instead of building an empty lap 1.
   - **Duplicate `circle_data` call on fallthrough** (see #2 above): split out the non-circle fallback in `set_stops_data` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L50-L72)) so `close_offer` does not call `circle_data` twice.
   - Verified master claims: `close_offer` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L85)) and `set_stops_data` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L120), [route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L68)) callers match; `routing_base` comment ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1108)), `LINE_INFO_STRIDE = 27` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L9)), `scenes::double_ring` ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L503)), `4fmscrmc-r9.save`, all named tests, budget, and worker allowlist commands ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L338)) all check out.

## Goals

- T-8165 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L416).
- goals: none further away

CHECK: PASS WITH FIXES
