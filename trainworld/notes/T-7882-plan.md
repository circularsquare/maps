# T-7882: each kind of track, station and line is listed once in the app

Landing 9 of the new modes plan (notes/T-7581-plan.md), first run: the part nobody can see. It needs nothing that is
unmerged: not the rules switch (T-7694), not the acceleration number (T-7692).

**The rule:** a track type is one row of `TRACK_TYPES`, a station kind one row of `STATION_KINDS`, a line's mode one row of
`MODES`. Whatever draws, orders or counts kinds reads the row. A kind missing from a list is then a type error, never a
gap a player finds.

Landing 10 (monorail in the bar) is the first user: today it would have to add monorail by hand in each place below.

## What is written twice today (master 39363dae4)

| List | Copies | After |
|---|---|---|
| Track type: name, icon, icon colour | `trackTypeIcons` (ui/widgets.tsx), four rows by hand beside `TRACK_TYPES` | made from `TRACK_TYPES` |
| Track type: its mode | `TRACK_TYPE_MODE` (game/modes.ts), two of four | `TRACK_TYPES[t].mode` |
| Station kind: name, icon, colour, mode | `allStationKinds` and `KIND_COLOUR` (ui/ToolBar.tsx), `KIND_ICON` and `KIND_COLOUR` (map/toolMarks.ts), `STATION_KIND_MODE` and `["tram", "bus", "port"]` (game/modes.ts) | `STATION_KINDS` (game/modes.ts) |
| A group's line type (T-3798) | `typeOfLines` (ui/LinesTab.tsx) and `typeOf` (ui/stationLines.ts), the same body, five zeros each | one `typeOfLines` in game/placeLineOrder.ts |
| A line's mode | `lineMode` (game/transitModes.ts), a switch over `lineKind`, beside `modeOf` (game/vehicle.ts) | `lineMode` asks `modeOf` |
| One number per mode | `[0, 0, 0, 0, 0]` at four places in game/transitModes.ts | one `noShares()` sized by `TRANSIT_MODES` |

## Steps

1. **game/trackKinds.ts**: each `TRACK_TYPES` row gains `type` (its own key, since `Object.values` loses the number 2),
   `mode: TransitMode`, `name: MessageKey`, `icon` (a key of map/icons.tsx `Icon`) and `colour` (a key of
   `MODE_ICON_COLOURS`). Icon and colour are keys, imported as types only: workers read this file and must not pull in the icons or the
   palette. Values as `trackTypeIcons` has them now: train/rail, highSpeed/hsr, tram/tram, brt/brt; modes train, hsr, tram, bus.
2. **ui/widgets.tsx `trackTypeIcons`** maps over `Object.values(TRACK_TYPES)`. Its result keeps today's shape, `kind`
   ("regular" for 2) included, so ui/Blueprint.tsx doesn't change. Order: 2, hsr, tram, busway, as now (a number key comes
   first in an object, then the rest as written).
3. **game/modes.ts**: `STATION_KINDS: Record<StationKind, { mode, name, icon, colour }>` in the order rail, tram, bus, port. `STATION_KIND_MODE` and
   `TRACK_TYPE_MODE` go. `trackTypeShown` asks `modeShown(TRACK_TYPES[t].mode)`: train and high speed have no gear row, so
   they are always shown, as now. The fallback effect asks whether any kind but rail is shown.
4. **ui/ToolBar.tsx `StationBar`** and **map/toolMarks.ts** (the placing tag) read `STATION_KINDS`. `allStationKinds`, both
   `KIND_COLOUR` and `KIND_ICON` go. "Auto" keeps having no colour. The port keeps the anchor icon and a BRT station the `brt` colour.
5. **game/placeLineOrder.ts** gains `typeOfLines(ls, lineStats)`, sized by `MODES.length`; ui/LinesTab.tsx and ui/stationLines.ts import it.
6. **game/transitModes.ts**: `noShares()`, and `lineMode` as `modeOf` of the line's stats, null for no such line.

## Left alone, and why

- `TRACK_TYPE_COLOURS`, `BuildKind`, `MODE_BIT`, `TRANSIT_COLOURS`, `NEW_HEADWAY_KINDS`: each is typed so that a new look or mode is
  a type error there already. Folding them in would save nothing.
- The rebuild kinds and their edit numbers (`RebuildKind`, `KIND_OF_OP`, `kindPicked`) and the station kinds game/ui.ts accepts from the
  browser: they sit in game/blueprintPick.ts, ui/Blueprint.tsx and game/ui.ts, which T-7881 and T-7546 hold tonight. Landing 9's second run
  takes them, with what a player sees: mode icons on the Build tab, an icon for each bus and boat size.
- The clock's list of 8 fleets (workers/clockMoney.ts): the ninth, monorail cars, has no reader in the app until landing 10, which adds both.
- Demand's five zeros (workers/demandSums.ts:129) count something else.
- The Choose modes gear stays hidden (T-6597 is Anita's to time).

## Not asked for

Nothing. No player sees a change.

## What the player will see

Nothing. No string is added or changed, so there is no changelog item.

## Edit time and derived state

No edit runs through this. `trackTypeIcons()` still makes its rows on each call, since the names change with the
language. Derived state: none.

## Stops and waypoints

Neither is touched.

## Deletes

symbols: TRACK_TYPE_MODE, STATION_KIND_MODE, allStationKinds, KIND_ICON

`KIND_COLOUR` goes too, in both files.

## Production files
- `trainworld/app/src/game/trackKinds.ts#TRACK_TYPES`
- `trainworld/app/src/game/modes.ts#STATION_KINDS#TRACK_TYPE_MODE#STATION_KIND_MODE#trackTypeShown#stationKindShown` (new: STATION_KINDS)
- `trainworld/app/src/game/placeLineOrder.ts#typeOfLines` (new)
- `trainworld/app/src/game/transitModes.ts#lineMode#sumsOf#sumTransit#tripTransit#noShares` (new: noShares)
- `trainworld/app/src/ui/widgets.tsx#trackTypeIcons`
- `trainworld/app/src/ui/ToolBar.tsx#allStationKinds#KIND_COLOUR#StationBar`
- `trainworld/app/src/ui/LinesTab.tsx#typeOfLines`
- `trainworld/app/src/ui/stationLines.ts#typeOf`
- `trainworld/app/src/map/toolMarks.ts#KIND_ICON#KIND_COLOUR`
- `trainworld/docs/ui-building.md`

T-7881 changes ToolBar.tsx in `WayPicker` and game/ui.ts; neither is touched here.

## Docs

docs/ui-building.md, where it says the bar gets its choices from `TRACK_TYPES`: the station tool's come from
`STATION_KINDS` in game/modes.ts. One sentence.

## Checks

Typecheck, and one screenshot run on the tree's own Vite: the track bar, the station bar with its kinds and the pointer over
a valid spot (so the placing tag shows), and the Lines tab sorted by Type. Names, icons, colors and order are those of the lists
this plan deletes. No benchmark, no new test: the typecheck is what catches a missing row.

**Done when** no list in the table above has a second copy, and the bars, the placing tag and the Lines tab look as before.

## Size

About 120 lines, 40 minutes. Sonnet: every question is answered above.
