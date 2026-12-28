# T-8068 and T-8070 plan: metro and intercity apart in the Lines tab, then in statistics

Hers, 12-27: "we should be able to filter in lines view exact mode though, like metro vs intercity and stuff as well"; "would be nice to get these split for statistics too. how hard would it be?" The answer to the second: about 50 minutes, and nothing from the simulation.

## Simplest model and invariant

**A line has one line type, read from its train type in one table. Its mode is that type with metro and intercity counted as train.**

- `LineType` is `TransitMode` plus `metro` and `intercity`. Lists and statistics about lines use it.
- `TransitMode` stays as it is for whatever track and stations share: the map's Show, `MODE_BIT`, the Modes window, the car pools and achievements.
- **Why not two more rows in `TransitMode`:** metro, train and intercity share track. A piece of track or a station would have no answer, `MODE_BIT` and the shader would need two bits no track has, and the Modes window would gain two rows.
- **Why nothing simpler works:** a filter on train type alone has no answer for buses, and ferries have three boat types.
- Track rule rows: 0 added, 0 removed. No goal is made less true, and no refusal is added.

## Shared piece (built in landing 1)

- **trainTypes.ts**: `MODE_OF_TYPE` becomes `LINE_TYPE_OF`, a full record from train type to line type, so a new train type without one doesn't compile. `modeOfLineType` beside it is the only place that folds metro and intercity into train.
- **vehicle.ts**: new `lineTypeOf(st)`: bus, ferry, else the table. `modeOf` becomes `modeOfLineType(lineTypeOf(st))`, so all its other readers get today's answers.
- **modes.ts**: `LINE_TYPE_BY_ID` (id, name, icon, color) in the order metro, train, intercity, then the other rows of `MODE_BY_ID` spread in, so cable car and maglev join by themselves. `LINE_TYPES` and `LINE_TYPE_RANK` come from it. `MODE_RANK` goes.
- **trainPicks.ts**: `TRAIN_PICKS` takes its metro and intercity rows from that table, so names, icons and colors exist once.

## Landing 1, T-8068: the Lines tab

1. **placeLineOrder.ts**: `lineTypeRank` and `typeOfLines` use line types.
   - Trap: rank 0 is Train today and becomes Metro. A line without figures, and a group with no lines, must answer Train explicitly.
2. **LinesTab.tsx** (`buildFilterMeta`, `buildFiltered`) and **LinesGear.tsx**: choices, filter, icons and names come from `LINE_TYPES`. T-8067's icon color comes from the same row.
3. **linesView.ts**: what is turned off is stored under a new field, `types`.
   - An older browser entry has `modes`. It is read once: `train` (or 0.5's number 0) becomes metro, train and intercity, and the rest carry over. The next write has only `types`.
   - The new field is needed because "train" in the old list meant all three and now means one.
   - Move the reading into one exported pure function so the test can call it.
4. **StationTimetable.tsx**: `DeparturesToday` folds through `modeOfLineType(LINE_TYPE_OF[...])`. Same figures until landing 2.

Landing 2, the statistics, has its own plan: notes/T-8070-plan.md.

## Settled after the check (12-27)

- `MODES[...]` may no longer be indexed by a line's rank: `lineTypeRank` gives 0 to 8. placeLineOrder.ts:20 (`MODES.map(() => 0)`), LinesTab.tsx:266 and :302
  go by `LINE_TYPES`, or bus and ferry lines crash.
- StationTimetable.tsx:258-260 reads `LINE_TYPE_RANK` directly, with no `?? 9`.
- Landing 1 defines `LineType` in transitModes.ts; landing 2 only uses it.
- The stored filter is converted one way. A browser that goes back to an older version of the game shows all lines again, which is fine: say so in the
  report, build nothing for it.
- The comment about colors 15 apart is in transitModes.ts:24-26.

## Readers (paths under app/src/)

| Thing | Readers | Owner after |
|---|---|---|
| `MODE_OF_TYPE` | game/vehicle.ts:23, ui/inspector/StationTimetable.tsx:86 | trainTypes.ts |
| `modeOf`, unchanged | game/achievements.ts:520, game/lineVisibility.ts:121, game/modesHeld.ts:18, main.ts:572 | vehicle.ts |
| `modeOf`, to line type | landing 1: game/placeLineOrder.ts:16; landing 2: game/transitModes.ts:47, StationTimetable.tsx:251 | vehicle.ts |
| `MODE_RANK` | game/linesView.ts:29, game/placeLineOrder.ts:16, ui/LinesGear.tsx:51 | gone |
| `lineTypeRank`, `typeOfLines` | ui/LinesTab.tsx:259, 302, 358, 427, 560; game/placeLineOrder.ts:21, 35; ui/stationLines.ts:84 | placeLineOrder.ts |
| `TYPE_ICONS`, `typeName` | ui/LinesTab.tsx:58-59, ui/LinesGear.tsx:51-52 | LinesGear.tsx |
| `linesView.modes` | ui/LinesTab.tsx:517, 519; ui/LinesGear.tsx:31, 52. LinesTab.tsx:446 and stationLines.ts:41 read only the columns | linesView.ts |
| `TRAIN_PICKS` | ui/inspector/LineInspector.tsx:532, 559; game/trainPicks.test.ts:18 | trainPicks.ts |
| `TRANSIT_MODES` | game/transitModes.ts only | transitModes.ts |
| `TRANSIT_COLOURS` | ui/MoneyTab.tsx:296 by `fleetMode`, still a mode, so the pool keeps train's blue; transitModes.ts:148 | transitModes.ts |
| `transitParts` | game/splitTip.ts:36, 63; map/modeBar.ts:16; ui/widgets.tsx:301 (reads `.mode`); CityInspector.tsx:34; MarketTrip.tsx:427; TripInspector.tsx:128 | transitModes.ts |
| `transitName` | ui/widgets.tsx:428, StationTimetable.tsx:398-399 | transitModes.ts |
| `SHOW_MODES` | ui/widgets.tsx:423, StationTimetable.tsx:93, 258, 265 | widgets.tsx, private |

No script in checks/ reads any of these.

## What the player will see

**Landing 1.** The gear's Show row has a button each for Metro, Train, Intercity and High speed, for the types the game's lines have. The Type column shows the same icons and sorts in that order. Settings' "Mode, then name" follows, since its rule is the Lines tab's Type order (docs/ui-panels.md "Sort lines by"). I count both as consistency: a Metro filter over rows with Train icons would contradict itself.

- A player who had hidden Train still has all three hidden. In a game with only metro and train lines that filter did nothing before; now it empties the list until they press a button. The gear shows its dot and "N lines not listed".
- A group with 2 metro, 2 train and 3 high speed lines now shows High speed, not Train.

**Landing 2.** With "Show transit by mode" on, bars and hovers show Metro and Intercity apart from Train. A station's departures row and its timetable's filter buttons do too. The map's Show, owned cars, achievements and the schematic don't change.

## Not asked for

None in the build. One idea: should the map's Show in Settings also hide metro lines apart from train lines? Their shared track would have to stay visible. I'd leave it.

## Edit time and derived state

- **Edit time ok:** the same loops over lines and stops with a different lookup; shares hold 9 numbers instead of 7. No new scan and no cache skipped.
- **Derived state: none new.** The existing shares memo is keyed by world version, which a type switch changes.

## Strings

- Landing 1, all reused: "Metro", "Train", "Intercity", "High speed".
- Landing 2, reused: the same four in bars, hovers and filter buttons.
- Landing 2, new branches: "{station} has 12 scheduled metro trains today" (one: "1 scheduled metro train"); "{station} has 12 scheduled intercity trains today" (one: "1 scheduled intercity train").
- Changelog: none if T-7795 hasn't landed (new modes get theirs with 0.6); one item each if it has.

## Tests and done command

- **Landing 1**, linesView.test.ts: an old entry with bus, ferry and monorail reads as today; old `train` and old 0 both give metro, train and intercity; a new entry with only train stays only train; unknown ids are dropped; it is written back under `types` alone. Changed expected result: the stored field's name.
- **Landing 2**: no new unit test; the typecheck finds a type without a color or name.
- Both: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/game/linesView.test.ts`, then the same for modes.test.ts and trainPicks.test.ts; `node trainworld/checks/i18n.mjs`; `node trainworld/checks/gates.mjs --change feature`.
- **One game run each** (budget row App logic), on the typical save in `checks/player-saves.json`, at `?channel=next` unless T-7795 has landed. Switch one line to Metro and one to Intercity with the `lineType` edit.
  - Landing 1: hide Metro; only that line leaves the list, and it stays on the map.
  - Landing 2: a bar's parts add up to its Transit share; a station's counts add up to its timetable's rows; the metro hover says metro trains, not ferries; hiding Train on the map hides all three.
- No Rust, WASM or benchmark.

## Order, estimate, builder

- T-8067 first (same file). Then T-7883's stage 1, which holds `MODE_OF_TYPE`; its row moves into the renamed table.
- Not beside T-7795 or T-7999 (modes.ts, trainPicks.ts, transitModes.ts, message files). Either order works. **No second switch is built**, and nothing here reads `nextRules`.
- T-7985 is held and shares no declared file.
- Landing 1: 35-40 min. Landing 2: 50 min. T-7984 took 47 min from launch to landing, and T-8001 94 with Rust and shader work.
- Builder: Sonnet for both. This is app lists and text, not track work.

## Deletes

symbols: MODE_RANK, MODE_OF_TYPE

The old `modes` entry is converted on load and not kept.

## Production files

- `trainworld/app/src/game/trainTypes.ts#*`
- `trainworld/app/src/game/transitModes.ts#*`
- `trainworld/app/src/game/vehicle.ts#*`
- `trainworld/app/src/game/modes.ts#*`
- `trainworld/app/src/game/trainPicks.ts#*`
- `trainworld/app/src/game/placeLineOrder.ts#*`
- `trainworld/app/src/game/linesView.ts#*`
- `trainworld/app/src/game/linesView.test.ts`
- `trainworld/app/src/ui/LinesGear.tsx#*`
- `trainworld/app/src/ui/LinesTab.tsx#*`
- `trainworld/app/src/ui/inspector/StationTimetable.tsx#DeparturesToday`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/docs/ui-panels.md`

VERDICT: simplest
