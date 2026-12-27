# T-7979: Monorail is a track type in the track bar

Landing 10 of the new modes (notes/T-7581-plan.md), second part, first half: drawing monorail track. Stations are T-7980, monorail as a mode of its own is a later task.
It is the track half of landing B in notes/T-4486-plan.md (checked 12-21), rewritten 12-27 against today's code. Read by hand, nothing run. App only: no file of landing 4 is touched except game/ui.ts, in other items.

Under the next rules only (`nextRules()`, http://localhost:8800/trainworld/?channel=next). Published play doesn't change.

## The rule

**A track type is one row of `TRACK_TYPES`, and everything the track bar offers for it is read from that row and the simulation's row it points to.** Monorail is a fifth row. No file asks "is this monorail".

What is there today: the simulation has monorail track whole (T-4483 to T-4485: prices, levels from ground up, 80 km/h, 30 m curves, joins only its own kind); the map draws it as a beam on pillars (T-7924); snapping already goes by join group (map/trackSnap.ts 71, 105, 148). Only the bar's row is missing.

## Steps

1. **game/trackKinds.ts**: a row `monorail`: `kind: TRACK_SPECS.monorail`, `mode: "train"` until monorail is a mode of its own, name `toolBar.monorail`, icon and colour `monorail`, `look: "monorail"`, `snaps: "rail"`, `real: null`, `plain: false`. A new column **`next: boolean`**, true for this row alone: the type is offered only under the next rules. T-7795, which deletes the switch, deletes the column.
   `trackLook` then answers "monorail" for monorail pieces. Its two readers are fine with that: map/trackHover.ts:277 (the count icon, which takes `TRACK_TYPE_COLOURS`: it gains `monorail`) and map/ghostLocal.ts:137 (asks only for "hsr"). map/networkEdges.ts uses another function of the same name (game/trackShare.ts).
2. **game/modes.ts** `trackTypeShown`: also false for a `next` row when `nextRules()` is false. The effect at the bottom of the file already sends a hidden picked type back to Regular, so a browser that remembered Monorail opens on Regular in published play.
3. **game/ui.ts**, the drawing level. `offeredLevel(l, lowest = trackSettings.peek().kind.lowestLevel)` also keeps to the lowest level, and its effect follows `trackType` too. `setTrackType` puts back the level the last type was left at when the lowest level had raised it, with the one variable that does it for trams today (renamed from `levelBeforeTram`): -2, pick Monorail, 0, pick Regular, -2.
   `buildLevel`'s first value goes through the same function, for a saved type and level that don't fit.
   main.ts:839 (Shift+= on picked blueprint track) passes the picked track's own lowest level, not the bar's: `pickedState` (game/blueprintPick.ts:445) gains `lowest`, the highest `lowestLevel` among the picked pieces.
4. **ui/widgets.tsx** `LevelButtons` and `LevelStepper` take a `lowest` and leave out what is under it (hers, 12-20: levels below ground "should not be offered in the UI"). The track bar passes the type's, the Select bar `pickedState.lowest`. The Shift+number level keys do nothing for a level not offered.
5. **ui/ToolBar.tsx**: Snap to real world network shows only where the row's `real` is set. For monorail that leaves Snap to roads and Snap beside. Nothing else in the bar changes: count, ramp switch, Advanced and target speed (starts at 80) come from the row.
6. **ui/Blueprint.tsx** and **game/rebuild.ts**: the Select bar's type buttons are the types that can be retyped into each other (join group of regular track), in place of the test `o.kind !== "busway"`. So Monorail is never there, under either set of rules, and `RebuildKind` stays the three it is. A click on such a button would have made tram track.
7. **map/trackTagRows.ts**: `crossingCheapest` never names a tunnel for a kind that can't go below ground. The names of track kinds in panels, tags and hovers: search every place that names a kind by `look`, `hsr` or `tram` and give monorail its name.
8. **game/palette.ts, map/icons.tsx**: colour `#2f9a8f` and the icon, both from the sketch she accepted 12-26 (`ICON["monorail"]` in artifacts/trainworld/scratch/t7581/modes_sheet.py; the script calls both placeholders).
9. **checks/lib/actions.mjs** `TRACK_TYPES` gains `monorail: 'Monorail'`, so `play.mjs` can pick it.

## Saves and derived state

Track kind 5 is already saved and read. The bar's pick is `build.type` in the browser, read by `Object.hasOwn(TRACK_TYPES, ...)`, so an older build that reads "monorail" falls back to Regular. Derived state: none. Edit time: nothing runs per edit.

## What a player sees

Published game: nothing. Next rules: a Monorail icon in the bar over the map after Tram and before Busway, levels from ground up, prices from $45M a km at ground, curves to 30 m. Its track joins only monorail track. It crosses other track flat, or goes over with the ramp switch on, as R10 and R11 say today.

Strings for her review: "Monorail" (the button's hover), "monorail track" (where a panel or tag names the kind). In 16 languages through `checks/l10n.mjs`.

## Test and run

- `app/src/game/trackKinds.test.ts` (new, citing the track bar's heading in the docs): every row's kind is one of the simulation's, and the types offered without the next rules are exactly the four of today. `ui.ts`'s level rule: -2, Monorail, Regular gives -2, 0, -2.
- Typecheck, and one game run on `?channel=next`: draw monorail at +1 and at ground, a branch joined to it, a crossing over train track with the ramp switch on, Select it (no Monorail button, no level below ground). The same page without the query: no Monorail icon. One screenshot of the bar with a beam drawn.
- Budget row: App logic. No benchmark. Changelog: none, nobody can reach it before 0.6. Docs: docs/ui-building.md "The track and station bars" gets one line; track rules none.

## Production files

- `trainworld/app/src/game/trackKinds.ts#*`
- `trainworld/app/src/game/modes.ts#trackTypeShown`
- `trainworld/app/src/game/ui.ts#offeredLevel#setTrackType#buildLevel#levelBeforeTram`
- `trainworld/app/src/game/blueprintPick.ts#pickedState#levelPicked`
- `trainworld/app/src/game/rebuild.ts#*`
- `trainworld/app/src/game/trackKinds.test.ts` (new)
- `trainworld/app/src/game/palette.ts#MODE_ICON_COLOURS#TRACK_TYPE_COLOURS`
- `trainworld/app/src/map/icons.tsx#Icon`
- `trainworld/app/src/map/trackTagRows.ts#*`
- `trainworld/app/src/ui/ToolBar.tsx#TrackBar`
- `trainworld/app/src/ui/Blueprint.tsx#*`
- `trainworld/app/src/ui/TrackInspector.tsx#*`
- `trainworld/app/src/ui/widgets.tsx#LevelButtons#LevelStepper#trackTypeIcons`
- `trainworld/app/src/main.ts` (the level keys)
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/checks/lib/actions.mjs#TRACK_TYPES`

About 130 lines plus translations, 50 minutes. Sonnet can build it: every choice is made above.

## Beside landing 4

T-7929 is simulation code and trackSpecs.ts (generated; this task reads it, never writes it). T-7927 edits `newLine` in game/ui.ts and none of the items above. So this can run beside all three.

**Done when** monorail can be drawn, selected, moved, deleted and constructed under the next rules, and a page without them has the same four types as master.

## From its check (T-7979-check.md, 12-27; it wins over the steps above)

- **Missed `offeredLevel` reader**: [blueprintPick.ts] (`levelPicked`) writes `buildLevel.value = level` directly. If Monorail is active in the track bar (`lowestLevel = 0`) and the player re-levels a picked regular blueprint piece to `-2`, `buildLevel` becomes `-2` while Monorail is selected (the effect in [ui.ts] only watches `levelReach` and `trackType`). Fix: `buildLevel.value = offeredLevel(level)`.
   - **Missed readers naming track kinds**:
     - [TrackInspector.tsx] is missing from `Production files`; lines 57 and 60 will label monorail `"Double train track"` / `"Single train track"`.
     - [Blueprint.tsx] (`rowName`) falls through to `"blueprint.lengthLevel"` (ordinary train track) for `TRACK_SPECS.monorail`.
     - [ToolBar.tsx] (price hover) falls through to `"toolBar.priceTip"` with `hsr: false` (ordinary train track) instead of naming monorail track.
   - **Inaccurate claims about master**:
     - Step 1 says `map/networkEdges.ts` only uses `game/trackShare.ts`'s `trackLook`; it also imports `trackLook as kindLook` from `../game/trackKinds` ([networkEdges.ts], [L603], [L660]), passing `0` (rail) to `rampMarks` for monorail (benign, does not break).
     - Step 7 asks to update `crossingCheapest` in [trackTagRows.ts], which **already** checks `spec.lowestLevel <= -2` on master.
     - "Test and run" names `docs/interface.md` for the track bar section and test citation; [interface.md] is only an index — the track bar section is [ui-building.md] `"The track and station bars"`.
   - **Minor**: [ui.ts] declares `buildLevel` before `REACH`/`levelReach`/`offeredLevel`, so initializing `buildLevel` via `offeredLevel` requires moving `buildLevel` below `offeredLevel`. In [rebuild.ts], Shift+clicking a built monorail piece onto a built regular pick that already has `rebuildLevel < 0` leaves `rebuildLevel` below `pickedState.lowest` (clamping or clearing it keeps the bar consistent).
   - **Commands & budget**: `checks/l10n.mjs`, `npm run test:ts --prefix trainworld/app src/game/trackKinds.test.ts` (note: importing `ui.ts` in Node needs `import "./bubbleTestEnv"` as in [blueprintPick.test.ts]), typecheck, and 1 game run + screenshot are allowed by [worker_allowlist.py] and fit the `App logic` budget row.

### Specific questions
- **Published play without `nextRules()` (saves & shortcuts included)**: Yes, stays as on master. `trackTypeShown("monorail")` is `false` when `!nextRules()`, hiding it from [ToolBar.tsx]; [Blueprint.tsx] excludes monorail by `joinGroup` under both rulesets; `saveFile.ts:646` blocks `rules: "next"` saves; `modes.ts:122` resets a browser-stored `build.type: "monorail"` back to Regular (and `setTrackType(2)` resets `designSpeed` to 160); and all four published track types have `lowestLevel: -30`, so `Shift+1..7` and `Shift+=/-` are unchanged.
- **Every reader of track type / offered level named?**: No — missed [blueprintPick.ts], [TrackInspector.tsx], [Blueprint.tsx], [ToolBar.tsx], and [networkEdges.ts] (listed under Gaps above).
- **Collision with `notes/T-7581-landing4-plan.md` part B in `app/src/game/ui.ts`?**: No. Part B (`T-7927`) only touches `newLine` at [ui.ts] (plus imports at lines 15–17). `T-7979` touches lines 586–596 and 716–740 and needs no new imports.

#
