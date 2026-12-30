1. No simpler model exists: the plan deletes dead code and reads already-stored `edge_pieces` instead of refitting, with no fallback or second path kept.
VERDICT: simplest
rule: no player-visible rule changes (internal cleanup: `station_spread` reads laid spreads, `planned_spread` computes Construct's spreads without a `planned` flag, and `cable_towers` reads stored `edge_pieces`); exceptions: none

2. edit time ok — deletes dead branches and removes one `fit_shape(&edge_vertices(e))` call per cable piece on every snapshot ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L288)); adds no scans, loops, or work.

3. derived state: none — removes a redundant re-derivation (`cable_towers` now reads `n.edge_pieces(e)` already populated by `derive` at [derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L143-L154) via `fit_line` -> `fit_shape` at [store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L22-L32)); adds no cache or synced state.

4. visible: as asked — zero player-visible, string, or changelog changes.

5. limits: ok — no fixed speed/memory stop rule, no penalty/rule/refusal loosened or removed, and no `docs/track-rules.md` row added or rewritten.

6. gaps: none
   - **Readers verified:** `station_spread_as` appears only at [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L632-L637), [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L499) (comment), and [spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L120); `planned_spreads` only at [move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L616), [:651](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L651), and [:784](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L784); `turns_of` only at [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L288) and [:893](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L893). None is referenced in `docs/`, `wiki/`, or `SPEC.md`.
   - **Plan vs finding ([code-health-2026-12-29-track.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-29-track.md#L68-L79)):** the **plan is right** on both differences:
     - `spread_tests.rs` test update: `lengthened` ([spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L103-L127)) runs with both `build_piece = true` and `false` (with `assert_eq!(a.w.net.station_planned(m), build_piece)` at line 115), so unconditionally calling `planned_spread(m).1` as the finding suggested would recompute on the unplanned run instead of reading `station_spread(m)`.
     - Line savings: 9 lines in [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L630-L638) (1,992 -> 1,983) + 4 lines in [move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L806-L810) (818 -> 814) = 13 production lines, not 20.
   - **Commands & tests:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` is allowed ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L588)) and matches the budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L121)). All three cited tests exist and exercise the changed paths: [fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L438) (`cable_towers` at lines 558–759), [spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L103-L127), and [move_plan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan_tests.rs#L27-L61). No new tests, game runs, or off-by-default options.

## Goals

No goal id in the task's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L469)).
goals: none further away

CHECK: PASS
