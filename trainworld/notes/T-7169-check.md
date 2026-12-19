VERDICT: simplest
The sim already owns the busway list (`Network::bus_busways`, [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L152-L158)). Exposing it via one WASM getter, reading it into `ClockBus.busways` in `busRow` ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L696-L736)), and feeding it into `lineEdgesOf`/`sameRunPath` ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L73-L121)) keeps one source of truth for every `TrackEdge.lines` reader without duplicating `route_busways` in TypeScript.

2. edit time ok
`bus_busways` runs only when `stateRows.ts` refreshes a dirty bus row ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L948-L960)), returns empty immediately when no point has `K_BUSWAY` ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L154-L156)), and otherwise queries the cached `Network::busways` grid. `lineEdgesOf` is memoised per row in `lineEdgeIds`, and `edgeLinesPatched` + `laidEdges` ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L125-L158), [clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L255-L268)) only touch edges whose lines moved.

3. derived state: none
`ClockBus.busways` is read directly from the sim on the existing bus-row refresh (every busway edit sets `Touch::busways` at [edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L387-L388), which marks all bus lines in `bus::lines_touched` at [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L459-L463)); `TrackEdge.lines` stays derived in `clockSnapshot.ts` where it already lives.

4. visible: as asked
Selecting a busway or one of its tracks lists the bus lines running on it, **+** appears only when none does, track hover shows their bullets, and the busway upkeep hover reuses `upkeepText` without the false rail-sharing sentence ([TrackInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrackInspector.tsx#L62-L64), [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2865)). All unasked ideas stay under "Not asked for".

4b. limits: ok
No fixed speed or memory stop rule; no penalty, rule, or test limit removed; 0 track rule rows added or rewritten.

5. gaps: `OneTrackPanel` should read `rows`, not `e.lines` alone
- Independent search over `app/src/` confirms the plan's Readers table covers every `TrackEdge.lines` reader (`TrackInspector.tsx:76,84`, `trackHover.ts:325`, `lineActions.ts:125`, `lineColour.ts:24`, `stretchMoney.ts:220`, `hoverRest.ts:178`, `clockSnapshot.ts:208,624-625`), and the fixture (`checks/t2992-bus-transfers.mjs`, `checks/lib/actions.mjs` `busway`) and done commands exist.
- **Fix for Change 7 (`OneTrackPanel`):** [TrackInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrackInspector.tsx#L120-L130) traces a clicked track across multiple pieces into `rows` and checks `tracks.some(...)` for rail lines. Reading `e.lines` alone on a busway would miss a bus line that only runs on another piece of `rows`; use `linesOn(w.save.lines, rows)` when `e.kind === 4`.
- **Minor note for Change 4:** `sameRunPath` ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L73)) will also need `bus?: ClockState["lines"][number]["bus"]` in its parameter type.

6. goals: none further away
T-7169 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L833-L835). No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true: no track rules/refusals, no renderer path changes (L1–L4), no perf regression (P1–P3), and no demand/world data changes.

CHECK: PASS WITH FIXES
