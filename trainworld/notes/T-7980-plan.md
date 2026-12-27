# T-7980: Monorail stations in the station bar

Landing 10 of the new modes (notes/T-7581-plan.md), second part, second half, after T-7979 (monorail in the track bar). It is the station half of landing B in notes/T-4486-plan.md (checked 12-21), rewritten 12-27 against today's code. Read by hand, nothing run; checked 12-27 (notes/T-7980-check.md, pass with fixes), folded in. App only.

Under the next rules only (`nextRules()`). Published play doesn't change.

## The rule

**A station kind is one row of `STATION_KINDS`, which names the kind of track it stands on; its lengths come from that track's row in the simulation.** "On tram track or not", asked in about 15 places, becomes "which track".

What is there today: the simulation places, prices and refuses monorail stations already (`StationFamily`, platforms 40 to 120 m; T-4483, T-4485). The app knows two answers: `stationOnTram` (game/ui.ts:574) and `tramSpot`, with two remembered lengths and one hand-written range (`TRAM_PLATFORM`, ui.ts:518).

## Steps

1. **game/modes.ts** `STATION_KINDS`: each row gains `track` (the row of `TRACK_SPECS`: regular, tram, none for a bus station and a port) and `start` (the length a new browser begins with: 200, 40, 80 for monorail). New row `monorail`: `mode: "train"` until monorail is a mode of its own, name `toolBar.monorailStation`, icon and colour as T-7979's, and T-7979's `next` column.
   `stationKindShown` follows it as `trackTypeShown` does. `STATION_KIND_IDS` in game/ui.ts gains the id (after tram).
2. **game/ui.ts**: `stationTrack = computed(...)`, the picked or found kind's track row, regular where it has none. `stationOnTram` stays, worked out from it: most of its readers draw a tram stop's narrower box and are right as they are.
   One table of remembered lengths by station kind in place of `buildPlatform` and `buildTramPlatform`; read from the old saved fields (`build.platform`, `build.tramPlatform`), written to them still, plus `build.monorailPlatform`. `TRAM_PLATFORM` goes: the range is the track row's `platform`, the step 20 m for every kind, as in the simulation.
   ui.ts can't import modes.ts (modes.ts imports it), so `track` and `start` live in a small table beside `STATION_KIND_IDS`, which `STATION_KINDS` spreads.
3. **Readers of the range and the lengths**: map/tools.ts:451 `platFor`, the bar's effect at :223 and `altsKey` at :848 (they name both lengths); ui/ToolBar.tsx `StationBar` (:283, :307); ui/inspector/StationInspector.tsx:497; ui/inspector/LineInspector.tsx:403 (a line's longest train: the station's track row, not tram or 400 m); game/issues.ts:35 `currentSpec` (with the station tool: `stationTrack`'s row, so every refusal names monorail's own numbers), :61 and :177-179; game/stationLayout.ts:15-17 (a copied station's layout sets the kind and length); map/stationFree.ts.
   A station's own track kind is there: `StationInput.kind` (types.ts:85, sent at clockSnapshot.ts:441). No worker change.
   Nothing then reads `stepPlatform`, `PLATFORM_MIN_M` and `PLATFORM_MAX_M` (game/boarding.ts:252): they go, and one `stepPlatform(spec, length, dir)` over the row's range takes their place.
   **Four places ask "rail or tram" meaning "has platforms on track"**, and would refuse a monorail station quietly: map/tools.ts:229 (drops the open-ground station's first end), :583 (no ghost check on a move), :643 (no preview on touch), ui/ToolBar.tsx:286 (greys the length and the templates). They ask `STATION_KINDS[k].track !== undefined`.
4. **Snapping, map/trackSnap.ts:135**: the family wanted is `stationTrack`'s, in place of tram or regular. A monorail station finds only monorail track; a train station never lands on it.
5. **On open ground, map/stationFree.ts**: a monorail station lays monorail track at the drawing level, or at ground where that is lower. `track:` in its request is the row's id.
6. **Auto, map/stationAuto.ts**: the probe looks at the families whose station kind is shown (a set in place of the yes or no `autoProbe`), so without the next rules monorail track under the pointer is no kind at all, never a train station. The kind is the family's under the pointer; train track still wins where it overlaps other track, tram next.
   The snap is reused only where every candidate is of the picked kind's family.
7. **Drawn size**: a monorail station is drawn at a train station's width (only `tram` narrows it). Map labels and boxes need nothing.
8. **The template buttons** (side, island, single, outer) stay as for a train station. The simulation refuses what it can't build, as today.
9. **checks/lib/actions.mjs** `STATION_KINDS` gains `monorail: 'Monorail station'`.

Left for later: the line panel's Normal and High speed buttons on a monorail line. The simulation refuses the click today; T-7927 rewrites those buttons and landing 5 hides them there. Not touched here, so this never meets T-7927's items in LineTopSpeed.tsx.

## Saves and derived state

Nothing in the save changes. The browser's settings gain one field, ignored by an older build. Derived state: none. Edit time: none; Auto's probe asks one snap a pointer move, as now.

## What a player sees

Published game: nothing. Next rules: a Monorail station kind after Tram stop, 2 to 6 cars long, 4 at first, in the price the simulation already gives (about $48M at ground for 80 m). A line between two of them runs, and until monorail is a mode of its own it reads as a train line in lists.

String for her review: "Monorail station". In 16 languages through `checks/l10n.mjs`.

## Test and run

- `game/stationKinds.test.ts` (new; its top names docs/ui-building.md "Placing stations"), under both channels by `setChannel`: each kind's range is its track row's; a saved length outside it falls back to the kind's start; without the next rules the kinds offered are today's four.
- Typecheck, and one game run on `?channel=next`: a monorail station on its track, by Auto, and on open ground; a line between two; a train station refused on the beam. Without the query: Auto over that track places nothing. One screenshot.
- Budget row: App logic. No benchmark. Changelog: none. Docs: one line in docs/ui-building.md "Placing stations".

## Production files

- `trainworld/app/src/game/modes.ts#STATION_KINDS#stationKindShown`
- `trainworld/app/src/game/boarding.ts#stepPlatform#PLATFORM_MIN_M#PLATFORM_MAX_M`
- `trainworld/app/src/game/stationKinds.test.ts` (new)
- `trainworld/app/src/game/ui.ts#STATION_KIND_IDS#stationOnTram#buildPlatform#buildTramPlatform#TRAM_PLATFORM`
- `trainworld/app/src/game/issues.ts#*`
- `trainworld/app/src/game/stationLayout.ts#*`
- `trainworld/app/src/map/tools.ts#*`
- `trainworld/app/src/map/trackSnap.ts#snap`
- `trainworld/app/src/map/stationAuto.ts#*`
- `trainworld/app/src/map/stationFree.ts#*`
- `trainworld/app/src/map/stationTool.ts#*`
- `trainworld/app/src/ui/ToolBar.tsx#StationBar`
- `trainworld/app/src/ui/inspector/StationInspector.tsx` (the length stepper)
- `trainworld/app/src/ui/inspector/LineInspector.tsx` (the cars stepper, line 403)
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-building.md` (Placing stations)
- `trainworld/checks/lib/actions.mjs#STATION_KINDS`

About 150 lines plus translations, 55 minutes. Sonnet, or Opus if T-7927 is being built at the same time: both edit LineInspector.tsx, in other items.

**Done when** a monorail line can be built and runs under the next rules with stations placed all three ways, and grep finds no `TRAM_PLATFORM`.
