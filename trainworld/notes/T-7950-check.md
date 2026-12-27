VERDICT: simplest

1. Fixing `hold_ramps` / `build` / `slice` in [bridge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bridge.rs#L265-L602) keeps `Pi` levels as the single source of truth for vertical geometry (`geom::vertical` in [geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L690-L725)); storing explicit ramp spans separately on `EdgeData` would add synced state across save encode/decode, reshape, move, join, and bridge tools. No old model is kept beside it.
   rule: Cutting a piece of track beside a ramp leaves the ramp where it was built; exceptions: none.

2. edit time ok
   `hold_ramps` is only called in [net/paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L814-L822) when a cut piece's vertical profile actually shifted (`!geom::same_profile`), trying a bounded list of half-spans on that single piece. No whole-world scan, no loop over stops/lines, and flat track skips it completely.

3. derived state: none
   Only updates the `Vec<Pi>` returned by `hold_ramps` / `cut_vertices`; no caches, tables, or copies added.

4. visible: as asked
   No new UI, strings, or rule changes. (The proposed new refusal in `cut_vertices` is flagged under Goals below.)

5. limits: ok
   No fixed speed or memory stop rule, no removed penalty/limit, and no new or rewritten track rule row.

6. gaps:
   - **Other side of the ramp not covered in fix/test:** `cut_vertices` calls `hold_ramps` for both `p1` (`0..s`) and `p2` (`s..f.len`) ([net/paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L814-L822)), and `slice` ([bridge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bridge.rs#L560-L562)) has the mirror failure when a ramp's *end* (`r.follow`) sits close to a cut at `b`. Bullet 2 only names cuts before a ramp and bullet 5 only tests cuts before the 619–819 m ramp; add a cut just after the ramp too.
   - **Shared callers of `build` / `slice` and `cut_vertices`:** `build` and `slice` in [bridge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bridge.rs#L494-L602) are also used by `bridge`, `ramp_over`, and `bridge_long` ([wasm/bridges.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bridges.rs#L18), [wasm/flyover.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/flyover.rs#L149)), so changes there must not shift ramp placement in `bridge_tests.rs` / `ramp_tests.rs`. `cut_vertices` is also called by `stretch_plan` ([net/paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L669-L675)) and `cut_moving` ([net/move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/move_plan.rs#L461-L462), which drops a piece's planned move on `Err`). Also note `plan_crossover` ([wasm/crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L302)) validates two cuts independently on the unsplit piece, while `Op::Split` ([world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L972)) applies them sequentially.
   - **Track test slot & rule rows:** The change enforces **R3** ([docs/track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L43)) and **R7** ([docs/track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L49), which already names `wasm/t4112_tests.rs` `t6145_a_point_on_a_ramped_curve_moves_no_rail`). Both R3 and R7 already have 5 tests, so adding a second `#[test]` in [t4112_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/t4112_tests.rs#L50-L69) would raise unnamed track tests and fail `checks/track-rules.mjs`; the plan must state that the piece-9492 case extends `t6145_a_point_on_a_ramped_curve_moves_no_rail` (or merges/deletes an existing test).
   - **Undo, load, join, and existing saves:** Undo ([world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L1016-L1030)) restores exact inverse `Op::Edge` data without calling `cut_vertices`; save load never calls `cut_vertices` or `hold_ramps`; joins already guard ramps via `heights_kept` ([world/join.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/join.rs#L123-L136)). Existing saves' height, grade, and price ([cost.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/cost.rs#L646-L710), derived from `len` and `vert`, not PI count) are unchanged on load and preserved on cut.
   - **T-7935 landing 1 conflict check:** No function-level overlap. In `.tw-trees/t7935`, [net/paths.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7935/trainworld/sim/src/track/net/paths.rs#L130-L180) only edits `track_part` and adds `pieces_of`/`stub_reach` (~500 lines above `cut_vertices` at [net/paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L682-L824)).
   - **Missing verification commands:** The plan does not name the exact commands for the typical/big save scan or the done check on Anita's save (`trainsworld-north-america-day-875.save`).

## Goals

- T-7950's head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L680) names no goal id.
- goal Track 4 further away: [T-7950-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7950-plan.md#L23) proposes making `cut_vertices` return an error when `hold_ramps` returns `None`. That adds a new refusal on drawing/branching track beside a ramp (and on constructing a blueprint node) that [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L8-L19) Track 4 does not list (Track 4 only lists "it would branch off a ramp"), even if the save scan finds 0 cases; there is no answered ask in `trainworld/notes/asks.json` approving it. Either drop the new refusal from T-7950 (e.g. keep a `debug_assert!` or test-only check) or get Anita's approval on Track 4 before launch.

CHECK: FAIL

## Fixes taken into the plan

Track lead, 12-26. The FAIL above was for the new refusal in `cut_vertices`. It is out of the plan: a ramp that can't be held behaves as today, and the scan counts how often. Also taken in: cuts past the ramp's end, `build` and `slice` unchanged for the bridge tools, two cuts of one crossover, the existing test extended, the commands, and a "Production files" block. The fix itself is now spelled out in the plan (one circle stored as several corners is joined before the search); the check above hadn't seen that part.

CHECK: PASS WITH FIXES
