# T-7887: the app writes a level's height once, and a missing mode or station kind is a type error

Groundwork for landings 8, 10 and 11 of the new modes plan (notes/T-7581-plan.md). It needs nothing unmerged and touches no file
under sim/ and no text file. Nobody sees a change.

**The rule:** in the app, metres turn into levels and back through one constant, `LEVEL_M`. The kinds of line, and the kinds of
station the player can place, are each listed once, and any table by kind that lacks one doesn't compile.

Why now: in 0.6 a level becomes 6 m (Anita, 12-24). Today the app writes the 8 by hand in the places below, mostly as a bare
number. One left behind would draw a ramp mark or a level color at the wrong height, and no check would say so. Landings 10 to 12 add
kinds of line, and T-7882's builder found that a mode missing from `MODES` or `TRANSIT_MODES` is not a type error.

## What is written by hand today (master 6efe0ab98)

| Fact | Places | After |
|---|---|---|
| A level is 8 m | `LEVEL_M` (map/markData.ts:44), `SIM_LEVEL_M` (ui/inspector/LineProfile.tsx:23); a bare 8 in map/levelCode.ts:14 and :19, map/networkMarks.ts:470, map/oneWayMarks.ts:123, map/stationFree.ts:98, map/trackTagRows.ts:326, :329, :330 | `LEVEL_M` in game/types.ts, beside `LEVEL_CAP` |
| The same, in `heightOf` (map/trackDraw.ts:532, :535, :545) | T-7546's tree has changed this function | left; landing 8 takes it (see "Left alone") |
| The modes | the `TransitMode` union and `TRANSIT_MODES` (game/transitModes.ts), `MODES` (game/modes.ts) with `MODE_BY_ID` cast over it | the list `TRANSIT_MODES` makes the type; the table by mode must have every one |
| The station kinds a player places | the `StationKind` union and the list of accepted saved values (game/ui.ts:545, :548) | one list makes both |

## Steps

1. **game/types.ts**: `export const LEVEL_M = 8;`, commented "Height of one level, m: the sim's `LEVEL_H`", next to `LEVEL_CAP`, which mirrors
   the sim's `MAX_LEVEL` the same way. The comments on `Level` and `fifths` name `LEVEL_M` in place of "8 m" and drop "1.6 m".
2. **The readers** import it. markData.ts and LineProfile.tsx drop their own constant; LineProfile's `PROFILE_LEVEL_M` (5, the drawing's
   own height, Anita 2026-11-07) stays, and its comment names `LEVEL_M`. In levelCode.ts, `levelCode` divides by `LEVEL_M` and
   `levelsCode` multiplies by it, as now. The comments that say "8 m" or "z / 8" there and in oneWayMarks.ts follow.
3. **game/transitModes.ts**: `TRANSIT_MODES = ["ferry", "tram", "train", "hsr", "bus"] as const` and
   `type TransitMode = typeof TRANSIT_MODES[number]`. Its order is the bar's, so it stays as written.
4. **game/modes.ts**: `MODE_BY_ID` becomes the written table, typed `{ readonly [K in TransitMode]: ModeSpec & { id: K } }`, with today's five
   rows in today's order. `MODES` is `Object.values(MODE_BY_ID)`, typed `readonly ModeSpec[]`. That order is the Lines tab's Type sort
   (`MODE_RANK`) and must stay train, hsr, tram, bus, ferry. The cast on `MODE_BY_ID` goes. Every other table made from `MODES` stays.
5. **game/ui.ts**: `STATION_KIND_IDS = ["rail", "tram", "bus", "port"] as const`, `type StationKind = typeof STATION_KIND_IDS[number]`, and `stationChoice`
   finds the saved value in it. The list lives in ui.ts because modes.ts imports ui.ts, and ui.ts reads the list as it loads.
   `STATION_KINDS` (game/modes.ts) is already typed by `StationKind`, so a kind without a row fails there.

## Left alone, and why

- `heightOf` (map/trackDraw.ts): three more 8s. T-7546 has that function open tonight. Landing 8's row in notes/T-7581-plan.md names it.
- The sim's own `LEVEL_H` (params.rs) and writing the app's number from it: app_tables.rs `render_ts` and trackSpecs.ts belong to T-7694
  until it merges. Landing 8 moves `LEVEL_M` into the generated file, which then changes one line and not eight files.
- `StationKind` in game/bridge.ts is another thing (what a built station is, with BRT stations apart).
- Tests that write heights in metres (map/ghostLocal.test.ts:37): they are inputs, not a rule about levels.
- The docs and the wiki page that say 8 m are true until landing 8.

## Not asked for

Nothing. No player sees a change.

## What the player will see

Nothing. No string is added or changed, so there is no changelog item.

## Edit time and derived state

The same arithmetic with a named number, so no edit does more work. Derived state: none.

## Stops and waypoints

Neither is touched.

## Deletes

symbols: SIM_LEVEL_M

markData.ts's own `LEVEL_M` goes too; the name moves to game/types.ts.

## Production files
- `trainworld/app/src/game/types.ts#LEVEL_M#Level#fifths` (new: LEVEL_M)
- `trainworld/app/src/game/transitModes.ts#TransitMode#TRANSIT_MODES`
- `trainworld/app/src/game/modes.ts#MODES#MODE_BY_ID`
- `trainworld/app/src/game/ui.ts#STATION_KIND_IDS#StationKind#stationChoice` (new: STATION_KIND_IDS)
- `trainworld/app/src/map/levelCode.ts#use#levelCode#levelsCode`
- `trainworld/app/src/map/markData.ts#use#LEVEL_M`
- `trainworld/app/src/map/networkMarks.ts#use#buildMarks`
- `trainworld/app/src/map/oneWayMarks.ts#use#samplePolyline`
- `trainworld/app/src/map/stationFree.ts#use#piece`
- `trainworld/app/src/map/trackTagRows.ts#use#placedLevels`
- `trainworld/app/src/ui/inspector/LineProfile.tsx#use#PROFILE_LEVEL_M#SIM_LEVEL_M#parse#levelOf#drawnH#trackM`

## Docs

None: no rule changes.

## Checks

Typecheck, the app's unit tests, and one screenshot run on the tree's own Vite, on the typical player save: a line's elevation profile, a
ramp with its marks in the Level view, and the placing tag of a track drawn from the ground to +1. Levels and marks read as they do on
master. No new test: the compiler is what catches a missing kind. To show that, the worker takes one row out of `MODE_BY_ID` and one out of
`TRANSIT_MODES`, runs the typecheck, puts them back and quotes the two errors in the report. No benchmark.

**Done when** `heightOf` is the only place in app/src that writes a level's height as a number, and both removals fail the typecheck.

## Size

About 45 lines, 30 minutes. Sonnet: every question is answered above.
