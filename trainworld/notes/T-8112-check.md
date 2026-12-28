VERDICT: simplest

1. Replacing the `loop_back_at` branch in `on_route_at` with `poly.near_passes(net, x, y)` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L727-L734)) deletes a special case and unifies all route shapes.
   - **Existing Manual saves gaining stops on load:** Right as planned. `LBH1` stores only clicked places (`HandStop { p, at }`, [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L196-L199), [early.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/early.rs#L496-L511)), not per-pass flags, so opening a save like the reporter's NJTB 11 fixes the missing return stop automatically; preserving old single-direction stops would require an old-save model beside the new one. Kept stops (`bus::keep`, [keep.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus/keep.rs#L37-L57)) apply only to Auto/Spaced lines ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1047)) and stay unchanged.
   - **Station half (point 2):** Does **not** fall out of point 1, and needs its own change in `passes` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L604-L633)). Without point 2, `on_route_at` returns both passes past `loop_back_at` while `passes` (`project_passes`) returns only one pass for the station, so `HandRoute::places` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L913-L930)) makes one pass a station stop and the return pass a plain street stop. Dropping `project_passes` for Manual loop-back routes instead of taking the union would regress stations within `REPASS_M / 2` (500 m) of the closing point or before a `< 1 km` loop, where `passes_within(..., REPASS_M)` merges passes that `near_passes` (`sep = 0.0`) splits.
   - rule: A stop placed by hand on a bus line stops every pass of the route over its place, whatever the route's shape.; exceptions: on Manual lines a station's passes under 1 km apart along the road outside the loop-back way out merge into one station pass (`REPASS_M`, existing rule in [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L111)) — keep, prevents duplicate stops at one station on tight bends.

2. edit time ok
   - `on_route_at` has one caller (`HandRoute::places`, [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L914)) and now runs `near_passes` (2× O(n) over route points), identical to non-loop-back Manual lines.
   - In `passes` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L622-L626)), `passes_within` only adds results when `sep.is_finite()` (Manual lines); guard the call with `if sep.is_finite()` so Auto and Spaced lines skip it with zero extra work.

3. derived state: none
   - `on_route_at` and `passes` are pure functions called during `plan_by` / `placed_as`; no new fields, caches, or save blocks.
   - Confirmed in [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1895-L1927): `route_stop_ways` already combines both plain stops (within `NEAR_PASS_M` with opposite headings) and same-station stops (`p == q`) into one two-way stop (full dot).

4. visible: as asked
   - Clicking on a two-way road past `loop_back_at` on a Manual loop bus makes both-direction stops with a full dot; no new text or UI.

5. limits: ok
   - Stop rules ([T-8112-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8112-plan.md#L51-L54)) use no fixed speed/memory numbers; no penalty, rule, test limit, or `docs/track-rules.md` row is touched.

6. gaps: none
   - Readers checked: `on_route_at` is called only at [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L914); `passes` is private and called only at [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L832) and [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1094); `placed_as` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L943-L957)) uses `HandRoute::places`, so removing either pass in `bus_stop_edit` ([wasm/bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs#L249-L250)) removes both; `lines_touched` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L574)) still covers the full route via `project_passes`.
   - Commands and budget checked: `python trainworld/tools/agent_cargo.py test loop_tests` and `test --full` are valid ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L5-L17)), allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L42), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L140), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279), and match row "Trip figures, sim" in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120).
   - Test count: extends existing [loop_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/loop_tests.rs#L139) (`stops_by_hand_on_a_route_that_loops_back_serve_the_way_out_both_ways`) with no new test function; existing tests in [bus/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus/tests.rs#L20-L37) and [loop_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/loop_tests.rs#L139-L158) pass unchanged. Doc heading verified at [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3556).

## Goals

- No goal id in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L153) head tag for T-8112.
- goals: none further away (checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L55); no new refusal or rollback, Saves 1 holds).

CHECK: PASS
