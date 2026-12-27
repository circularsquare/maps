VERDICT: simplest

1. **Simpler model & rule**: Adding one row to `TRACK_TYPES` with `next: true` (deleted with the switch in T-7795) and reading `lowestLevel`, `joinGroup`, `real`, `vCapKmh`, and `look` from the row and `TRACK_SPECS` is the simplest model; no second model or fallback path is kept.
   - rule: Monorail is a fifth track type in the track bar (under the next rules) that builds from ground level up, joins only monorail track, and snaps to roads and beside track; exceptions: none.

2. **Edit time**: edit time ok. UI and track-bar state only; nothing runs per edit (`pickedState` in [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L445-L490) already loops over `p.edges` on selection change, so taking `Math.max` of `specOf(e).lowestLevel` adds O(1) per picked edge).

3. **Derived state**: derived state: none. Values are computed signals or read from `TRACK_TYPES` / `TRACK_SPECS` (`levelBeforeTram` renamed is existing UI memory).

4. **Visible changes**: visible: as asked. Published play is unchanged; `?channel=next` adds the Monorail button (`#2f9a8f` and `ICON["monorail"]` verified in [modes_sheet.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7581/modes_sheet.py#L97-L110)), hides levels below ground per Anita's 12-20 direction, and lists `"Monorail"` and `"monorail track"` for review.

5. **Limits**: limits: ok. No fixed speed/memory stop rule, no loosened penalty/rule/test limit, and no track-rule rows added or rewritten.

6. **Gaps**: gaps:
   - **Missed `offeredLevel` reader**: [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L552) (`levelPicked`) writes `buildLevel.value = level` directly. If Monorail is active in the track bar (`lowestLevel = 0`) and the player re-levels a picked regular blueprint piece to `-2`, `buildLevel` becomes `-2` while Monorail is selected (the effect in [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L596) only watches `levelReach` and `trackType`). Fix: `buildLevel.value = offeredLevel(level)`.
   - **Missed readers naming track kinds**:
     - [TrackInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrackInspector.tsx#L50-L60) is missing from `Production files`; lines 57 and 60 will label monorail `"Double train track"` / `"Single train track"`.
     - [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L68-L71) (`rowName`) falls through to `"blueprint.lengthLevel"` (ordinary train track) for `TRACK_SPECS.monorail`.
     - [ToolBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx#L213) (price hover) falls through to `"toolBar.priceTip"` with `hsr: false` (ordinary train track) instead of naming monorail track.
   - **Inaccurate claims about master**:
     - Step 1 says `map/networkEdges.ts` only uses `game/trackShare.ts`'s `trackLook`; it also imports `trackLook as kindLook` from `../game/trackKinds` ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L4), [L603](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L603), [L660](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L660)), passing `0` (rail) to `rampMarks` for monorail (benign, does not break).
     - Step 7 asks to update `crossingCheapest` in [trackTagRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackTagRows.ts#L191), which **already** checks `spec.lowestLevel <= -2` on master.
     - "Test and run" names `docs/interface.md` for the track bar section and test citation; [interface.md](file:///C:/Users/anita/projects/maps/trainworld/docs/interface.md#L1-L15) is only an index — the track bar section is [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L90-L125) `"The track and station bars"`.
   - **Minor**: [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L586-L594) declares `buildLevel` before `REACH`/`levelReach`/`offeredLevel`, so initializing `buildLevel` via `offeredLevel` requires moving `buildLevel` below `offeredLevel`. In [rebuild.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/rebuild.ts#L107-L116), Shift+clicking a built monorail piece onto a built regular pick that already has `rebuildLevel < 0` leaves `rebuildLevel` below `pickedState.lowest` (clamping or clearing it keeps the bar consistent).
   - **Commands & budget**: `checks/l10n.mjs`, `npm run test:ts --prefix trainworld/app src/game/trackKinds.test.ts` (note: importing `ui.ts` in Node needs `import "./bubbleTestEnv"` as in [blueprintPick.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.test.ts#L3)), typecheck, and 1 game run + screenshot are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L14-L15) and fit the `App logic` budget row.

### Specific questions
- **Published play without `nextRules()` (saves & shortcuts included)**: Yes, stays as on master. `trackTypeShown("monorail")` is `false` when `!nextRules()`, hiding it from [ToolBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx#L203); [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L286) excludes monorail by `joinGroup` under both rulesets; `saveFile.ts:646` blocks `rules: "next"` saves; `modes.ts:122` resets a browser-stored `build.type: "monorail"` back to Regular (and `setTrackType(2)` resets `designSpeed` to 160); and all four published track types have `lowestLevel: -30`, so `Shift+1..7` and `Shift+=/-` are unchanged.
- **Every reader of track type / offered level named?**: No — missed [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L552), [TrackInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrackInspector.tsx#L50-L60), [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L68-L71), [ToolBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx#L213), and [networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L4) (listed under Gaps above).
- **Collision with `notes/T-7581-landing4-plan.md` part B in `app/src/game/ui.ts`?**: No. Part B (`T-7927`) only touches `newLine` at [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L496) (plus imports at lines 15–17). `T-7979` touches lines 586–596 and 716–740 and needs no new imports.

### Goals
- No goal id in `T-7979`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L418-L421)).
- goals: none further away.

CHECK: PASS WITH FIXES
