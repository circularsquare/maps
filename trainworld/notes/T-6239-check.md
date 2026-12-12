VERDICT: simplest
- The redraw op (`upgradeAllLegacyStations`, [clockEdits.ts:277-280](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L277-L280), [stations.rs:253-290](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L253-L290)) and notice handling ([ToolNotes.tsx:233-242](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L233-L242)) already exist; extracting that body into one exported `redrawLegacyStations` called by both the load prompt and [SettingsTab.tsx#GameMode](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsTab.tsx#L386-L442) keeps one copy with zero Rust/worker/save changes.
- Button visibility is read directly from `world.value.save.stations` at render, and `markLegacyAsked()` is already idempotent ([clock.worker.ts:964-969](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L964-L969)).

2. edit time ok
- No Rust or worker edit-path changes; `upgradeAllLegacyStations` runs only when the player clicks the button.
- `GameMode` ([SettingsTab.tsx:386-442](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsTab.tsx#L386-L442)) adds one `.some((s) => s.legacy)` check per render while Settings is open, which already subscribes to `world.value` ([SettingsTab.tsx:171](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsTab.tsx#L171)).

3. derived state: none
- Visibility reads `s.legacy` directly from `world.value.save.stations` on render; `legacyAsked` keeps its single existing owner in [clock.worker.ts:964-969](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L964-L969).

4. visible: as asked
- Adds only the "Redraw legacy stations" button under Settings > Game (hidden when no legacy stations exist, works in Community views since `moneyState` is populated on every `sendState` at [clockMain.ts:746,805](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L746), and automatically searchable via [SettingsSearch.tsx:66-101](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsSearch.tsx#L66-L101)).
- Uses the existing result notices (with minor em-dash/copy cleanup on `stationInspector.legacyLoadNone`, [en.json:2441](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2441)), no extra confirm or hover.

4b. limits: ok
- No fixed speed or memory thresholds in any stop rule, and no penalties, rules, or test limits removed.

5. gaps: none
- Readers verified by `git grep`: `upgradeAllLegacyStations` ([ToolNotes.tsx:234](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L234), [clockEdits.ts:277](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L277), [editTraits.ts:92](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/editTraits.ts#L92), [protocolEdits.ts:182](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L182), [buildSound.ts:62](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/buildSound.ts#L62), [invariants.test.ts:71](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/invariants.test.ts#L71)), `markLegacyAsked` ([ToolNotes.tsx:19,226](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L226), [clockClient.ts:255](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L255), [clock.worker.ts:964-969](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L964-L969)), and `legacyLoadDone/Partial/None` ([ToolNotes.tsx:238-240](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L238-L240)) all match the plan's table. (Minor implementation note for the builder: `ToolNotes.tsx:236` currently closes over `count` from line 224, so `redrawLegacyStations` should read the `before` legacy count from `world.peek()` before calling `edit`.)
- Done command, budget ("App logic"), and fixture (`T-007-real-nyc.save`, [CLAUDE.md:136,168](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L136)) match; no callers or tests break; the edit is free ([stations.rs:253-289](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L253-L289)) and adds no pricing/charging step.

CHECK: PASS
