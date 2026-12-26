VERDICT: simplest
1. Extending `ferry::Boat` to `Craft` with `Cabin` avoids a separate medium field that could pair air with a boat; `Option<Berth>` (`Water([f64; 2]) | Air`) keeps the ~40 `is_some()`/`is_none()` callers unchanged and stores a cable station's position once; `LFR4` replaces `LFR3` + `LFB1` and deletes `write_lfr3` and `write_lfb1` in this landing while keeping old blocks read-only for conversion on load ([ferry.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ferry.rs#L60-L105), [save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L359-L383)).
rule: a cable car line runs 10-rider cabins straight between land stations and waypoints at up to 21.6 km/h (1.0 m/s²), slowing to 2 m/s for 30 m through each waypoint, with at most 1 km of unbroken water along the rope; exceptions: none.

2. edit time ok
Ordinary edits only compare one kind per point in `ferry::check` ([ferry.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ferry.rs#L204-L229)); the 25 m water-mask sampling runs only in `check_drawn` when drawing a cable route (bounded by route length / 25 m), never for ferries or on loads. No scan over stops, pairs, or lines is added.

3. derived state: none
Angle-station slow stretches are laid in `ferry::limits` when a line's service is built ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L709-L712)), and `Network::station_berth` returns `[node_x, node_y]` on the fly for `Berth::Air` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L240-L242)).

4. visible: as asked
No UI button, string, or changelog item is added in this stage; players cannot create a cable line until stage C3.

5. limits: ok
No fixed speed/memory stop rule, no removed or loosened penalty/rule/test limit, and no track-rule rows added or rewritten.

6. gaps: three small fixes needed before launch:
   - **Broken test omitted from readers / changed expected results:** [fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L4-L14) (`t7299_owned_fleets_replace_all_counts`) asserts exact 9-element slices against `a.fleets()`. Growing `FLEET_ROWS` from 9 to 10 ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L553-L565)) breaks lines 7, 9, and 11; add `fleet_tests.rs` to the changed expected results.
   - **Missed `Boat::cars` doc reader:** [demand-kernel.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-kernel.md#L226) cites `Boat::cars`, which this plan renames to `Craft` and replaces with `crush()`; add it alongside [ferries.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/ferries.md#L20) and [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3561-L3597).
   - **Save check and master result not named:** The plan says "and the save checks the brief lists" ([T-7883-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-plan.md#L147)) without naming the check (e.g. [held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L1-L39), which triggers on `sim/save-levels/` and `save/`) or its result on master. (Also clarify in Exports how a caller reads the node id from `add_cable_station`—whether it sets `last_port` or adds `last_cable_station`, matching [wasm/ferry.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ferry.rs#L21-L34).)
   - Other claims verified against master: `FLEET_FIELDS` propagates to `SaveHeader` and `HEADER_FIELDS` automatically ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L100-L109), [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L369-L374)) and matches [clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L210); `BLOCKS.len()` check in [save/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/tests.rs#L53-L66) matches `T-7883.level` with `blocks: LFR4`; `LFR4` before `BLD1`/`LBD1` matches `undate_planned`/`read_lbd1` ([early.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/early.rs#L405-L435)); `agent_cargo.py test --full` and `checks/held-saves.mjs` are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L42-L91) and fit the "Trip figures, sim" + save-change budget row; new tests cite new heading `docs/track-and-service.md` "6.10 Cable car lines".

## Goals

(Task is not in `TASKS.md` yet; parent [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L356) `T-4336` has no goal head tag.)

goals: none further away
Checked against [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L55): Track 4 and Track 9 govern track and track stations; the two new refusals bound trackless cable car routes and stations (and aren't player-reachable until C3). Saves 1 holds because `LFR1`–`LFR3` and `LFB1` stay read-only and convert to `LFR4` on load.

CHECK: PASS WITH FIXES
