VERDICT: simplest
Emitting `slot` directly from `edge_recs[piece].slot_of(key)` in [platpic.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L126-L129) avoids re-deriving track slots from geometry in the app, and folding `TouchArrows` into an exported `DirectionToggle` in [TrackArrows.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TrackArrows.tsx#L76-L88) reuses the one `directTracks` / `directionActs` / `DirectionsPop` path from [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L471-L511).

edit time ok
`station_picture` runs only as a panel query ([clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L36)), `slot_of` scans at most a piece's tracks per row, and `canMakeAuto` / `w.edges.find` match what [TrackPicture.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TrackPicture.tsx#L48-L85) already runs per row. The direction edit and dry run ([oneWay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oneWay.ts#L36-L86), [oneway.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L62-L84)) are unchanged.

derived state: none
`slot` is read from `edge_recs` on each query and `open` in `DirectionToggle` is local popover state.

visible: as asked
Matches her request and the orchestrator's calls (click/tap opens the existing directions box, mouse keeps hover hints and right-click / Shift-click shortcuts, passing loops unchanged, no new player text, swapping both tracks of a double stays out).

limits: ok
No fixed speed or memory stop rules, and no penalty, rule, or test limit is removed.

gaps: two small implementation details to guard during the build; readers table, done command, fixture, and pricing are otherwise complete.
- In [PlatformPicture.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/PlatformPicture.tsx#L273-L274), the existing `edge` lookup is gated by `g.station >= 0`. Look up the row's edge from `r.piece` directly (without the `g.station >= 0` gate) when building `target`, so a 1-track empty pair beside (`g.station < 0`) uses `{ single: [rowEdge] }` instead of falling into `multi`.
- In [TrackArrows.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TrackArrows.tsx#L36-L48), `mouseActions`'s `onClick` calls `r.pick?.()` on plain click. In `DirectionToggle`, plain click (`!e.shiftKey`) must toggle `open`, while Shift-click (`e.shiftKey`) runs `mouse.act("toggle")` without opening the box.
- Verified by `git grep`: all readers of `station_picture` (including [platpic_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic_tests.rs#L7-L87), [crossover_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossover_tests.rs#L1848-L1868), [exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L937-L960), [spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L610-L617), [spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L955-L968), [spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L1019-L1032), [spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L1969-L1976), unaffected `[10]` reads at [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1812) and [move_plan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan_tests.rs#L512-L513), and [reads.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L150-L154)), `TouchArrows`, `DirectionsPop`, `mouseActions`, `TrackArrows`, and `directTracks` match the plan's readers table. R82 is the next free rule id after R81 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L109).

CHECK: PASS WITH FIXES
