1.
VERDICT: simplest

Replaces `BusRoute::hand` + `BusRoute::exact` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L204-L210)) with one `Vec<HandStop>` (`HandAt::{Near, Exact, Station(u32)}`), deletes `BusRoute::exact`, converts older saves once on load below the new save level, and keeps no second model beside it.

rule: A manual bus stop clicked at a station stays at that station through later edits, a plain street stop still joins a station built near it later unless Ctrl+clicked, and hovering or clicking where a stop can't be placed says why; exceptions:
- Route's two end stops are still worked out each time and can move to a nearer station built later (plan line 114): keep for now (left out for a separate follow-up task).
- Station moved past 200 m or route redrawn out of reach acts as `Near` and returns if back in reach: keep (without it, a minor move/redraw would silently drop the stop or stop at an unreachable station).
- Deleted station turns `Station(n)` into `Near` in the same edit, restored by undo: keep (without it, reused node IDs would hijack the stop).
- Clicking an unbuilt bus station stores `Station(n)` while acting as a plain stop until built: keep (without it, another station opening first would steal the stop).
- 50 m minimum gap (`HAND_GAP_M`), with two different stations exempt: keep (`ONLY_MATCH_M` is 25 m at [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L113), `KEEP_M` is 50 m at [keep.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus/keep.rs#L12), and `BUS_STOP_S` is 28 s at [streets.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/streets.rs#L26)).
- Ctrl+click (`Exact`) never joins a station: keep (existing player control).
- Clicking an end stop's disc or a loop's last middle stop still does nothing with no tag: keep for now (left out, existing behaviour).

2. edit time ok
Splitting `reach` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L561-L608)) into all passes and the merged list uses the same single node pass. Clearing `Station(n)` to `Near` in `Op::Station` ([ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L735-L760)) runs only on station deletion as an in-memory scan of bus hand stops (no geometry). `pickOnRoute` ([busStopPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStopPick.ts#L39-L84)) adds no work on hover, and old-save conversion runs once on load.

3. derived state: none
`HandAt::Station(u32)` stores the player's click once; clearing it to `Near` on station deletion is standard dangling-node-id cleanup beside `links`/`apart`/`keep.links` in [ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L735-L758).

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L376-L379): clicked station stops stay put, and blocked hovers/clicks show `"Too close to another stop"` or `<station name> / "Already a stop"`.

5. limits: ok
No fixed speed or memory stop rules, no penalty/rule/refusal removed or loosened, and no `docs/track-rules.md` rows added or rewritten.

6. gaps: 5 small fixes for the plan/brief
- **Missing master result for `held-saves.mjs`**: [T-6490-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6490-plan.md#L100) asks the worker to run `node trainworld/checks/held-saves.mjs`, but line 3 notes nothing was run, so master's result is not recorded.
- **Missing 2-run stop rule on the new scene**: [test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md#L1-L45) has no bus scene to copy, and the plan's new scene ([T-6490-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6490-plan.md#L102-L110)) omits `"if it doesn't reproduce in 2 runs, stop and report the shape you need"`.
- **Node-id remap in `util.rs`**: [util.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/util.rs#L651-L666) is listed in Production files, and besides shifting `p[0] += dx`, it must also remap `HandAt::Station(n)` by `n += n_off`.
- **Unmerged `plan.reach` for Manual lines**: [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1007) builds `plan.reach` from the 100 m-merged `kept`, which feeds `bus_reach` -> `BusStopMarkers.reachOn` ([busStops.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.ts#L154)). If `plan.reach` stays merged on `StopRule::Hand`, a player who builds both a subway station and a tram stop within 100 m first cannot click the farther station at all. Clarify that `plan.reach` uses all stoppable passes (minus the loop anchor) for `StopRule::Hand`.
- **`same_service` covers both lists**: in [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L686-L696), ensure `same_service` normalizes `HandAt::Station(_)` to `HandAt::Near` in both `r.hand` and `r.hand_kept`, since `Op::Station` deletion updates both.

Verified clean: all readers of `BusRoute::exact`/`hand`/`hand_kept`, `StopRule::Hand`, `keep_hand_stops`, `busHandStop` ([BusInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/BusInspector.tsx#L586) only sends `on: false`), and `pickOnRoute`; all master citations and line numbers; worker allowlist in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L205-L306) and testing budget; `UNKEYED` exemption for `wasm/bus_tests.rs` and `bus/tests.rs` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154) and existing doc pointers in [busStops.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.test.ts#L1); no pricing/charging mismatch.

## Goals

goal T6 still untrue: a bus route's two end stops are still worked out each time, so a nearer station built later can take an end stop ([T-6490-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6490-plan.md#L114)); held by nobody (follow-up task not yet filed)
goals: none further away

CHECK: PASS WITH FIXES
