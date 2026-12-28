**Model & T-7866:** Still the simplest model that works (one sim deciding function, `askSim.ts` reused verbatim, no simpler alternative avoids hover lag). T-7866 (`hop_time`, `stale_weekend_lines` in [T-7866.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7866.md#L5-L16)) touched nothing here.

**Corrections to [T-7748-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7748-plan.md):**
- **`askSim.ts` exists in `t7763` with no `clear()`:** [.tw-trees/t7763/.../askSim.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7763/trainworld/app/src/map/askSim.ts#L5-L14) exports `createSimStore` / `SimStore` (`get`, `ask`, `wait` only — `clear()` was removed in Opus review). Drop "drop everything with the tool" (line 45), step 1 / line 14 ("no `tw/t7763` tree"), and `toolDelete.ts` from Critical Files; `askSim.ts` is imported, not edited. In [busStops.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.ts#L259-L282) `hover`/`click`, guard `onReady` and `await store.wait(...)` with `gameStamp()` (as `t7763`'s `toolDelete.ts` does) and `this.line` still matching.
- **Worker preview table on `t7763`:** [.tw-trees/t7763/.../clockFollowUpOrder.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7763/trainworld/app/src/workers/clockFollowUpOrder.ts#L70) and [.tw-trees/t7763/.../t5495-clock-msg-table.mjs](file:///C:/Users/anita/projects/maps/.tw-trees/t7763/trainworld/checks/t5495-clock-msg-table.mjs#L127) now check `removal` and `deleteStretches`; add `busStopTry` beside them.
- **Line/heading/overlap drifts:** `HAND_GAP_M` is [bus.rs:109](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L109) (not 113, which is `ONLY_MATCH_M`); `busHandStop` is [clockEdits.ts:393](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L393) (not 390); [ui-building.md:638](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L638) heading is `Manual` (only [track-and-service.md:3426](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3426) is `Stops by hand`). `tw/t7999` is on master and `tw/stack19` is gone. Step 6's changelog edits [changelog/next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json). All other cited files, functions (`bus_stop_edit`, `hand_stops`, `HandRoute`, `render_ts`, `pickOnRoute`, `pick`/`hover`/`click`, `stops_by_hand_on_a_route_that_loops_back_serve_the_way_out_both_ways`) and lines match master.

**Production files:**
- [trainworld/sim/src/track/wasm/bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs#L207)`#bus_stop_edit#bus_stop_try`
- [trainworld/sim/src/track/bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L893)`#hand_stops#HandRoute`
- [trainworld/sim/src/app_tables.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/app_tables.rs#L17)`#render_ts`
- [trainworld/app/src/game/trackSpecs.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trackSpecs.ts)
- [trainworld/sim/src/track/wasm/loop_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/loop_tests.rs#L139)`#stops_by_hand_on_a_route_that_loops_back_serve_the_way_out_both_ways`
- [trainworld/app/src/workers/protocolEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts)
- [trainworld/app/src/workers/clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts)
- [trainworld/app/src/workers/clockFollowUpOrder.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUpOrder.ts)
- [trainworld/app/src/map/busStopPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStopPick.ts#L45)`#pickOnRoute`
- [trainworld/app/src/map/busStops.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.ts#L242)`#pick#hover#click`
- [trainworld/app/src/map/busStops.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.test.ts)
- [trainworld/checks/t5495-clock-msg-table.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t5495-clock-msg-table.mjs)
- [trainworld/docs/ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L638)
- [trainworld/docs/track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3426)
- [trainworld/changelog/next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json)

**Overlaps with active trees:**
- **`t7763`:** `protocolEdits.ts`, `clockQueries.ts`, `clockFollowUpOrder.ts`, `t5495-clock-msg-table.mjs`, `docs/ui-building.md`, `docs/track-and-service.md` (and creates `app/src/map/askSim.ts`, which T-7748 only imports).
- **`t8161`:** `docs/track-and-service.md`, `changelog/next.json`.
- **`t8002`:** `app_tables.rs`, `trackSpecs.ts`, `docs/ui-building.md` (`t8002`'s `bus.rs` is unchanged from master).

VERDICT: FIX update plan for `t7763`'s `askSim.ts` (no `clear()`, guard `busStops.ts#click` with `gameStamp()` and line check, drop step 1/`toolDelete.ts` and `askSim.ts` from edited files, refresh overlaps and line refs).
