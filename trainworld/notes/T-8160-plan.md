# T-8160 plan: boarding only, set in a line's panel, changes that line alone

**Call made mid-build, 12-28 10:47 (orchestrator, to t8160):** Opus's review: PASS (artifacts/trainworld/review/t8160-T-8160-code-written-opus.md). Add its two small test cases inside tests that exist: finding 1 (a click on run 0 keeps the stored setting of a run that doesn't stop now) and finding 2 (run 0 on a circle's first stop, run 1 on its closing copy, both hold), through set_stop_only. Leave finding 3. Then what's left: WASM build, typecheck, gates and the one game run with its screenshot, in one scratch script that starts its own Vite as T-8164 did (startVite in trainworld/checks/lib.mjs on a free port). The full Rust run is GitHub's. Fate: done if only that is left.

**Checked 12-28 (notes/T-8160-check.md): PASS, simplest, no gaps.** Anita was told on 12-28 that this replaces her 12-02 answer. The four questions under "Not asked for" stay out.

Written 12-28 against master 139f045b6, read only (nothing built or run). Paths under `trainworld/`. One landing, one run, builder Gemini Neon. Complete: nothing in the brief is left out.

**Reverses an earlier answer of hers.** Anita 12-02 (notes/T-5274.md): "Allow setting it anyway, applying to all lines that stop there." Her 12-28 answer replaces it: "yeah boardong only should change juts that line." The task's Context doesn't name T-5274, which is the cause.

## What each switch writes today
| Switch | Edit | Writes |
|---|---|---|
| Half circle at a stop, train or tram line's panel | `stationOnly` -> `set_station_only` (T-5274) | **the line's own setting (`LineData::only`) on this line and every other train or tram line stopping in the station's complex. This is the bug.** |
| The same half circle, bus line's panel | `stopOnly` -> `set_stop_only` (T-4013, T-4333) | that bus line only |
| Platform edge in the station panel's picture | `platformEdges` -> `set_platform_edges` (T-3977) | the edge's use, on the platform |

No line panel writes the platform edges. The stored model is already per line; only the edit copies the setting around.

## Model
**Invariant: one edit sets what riders may do at a stop, for one line in one direction, and it writes that line only.**

- Trains, trams and buses share the edit: `stopOnly` with line, station, direction and kind. `set_station_only` and `stationOnly` go.
- **Why not just point the rail panel at today's `set_stop_only`?** It takes both directions packed in one number, and the panel only knows the directions trains stop in now (`line_stop_only` masks the rest). A click would erase the stored setting of a direction that doesn't stop there now, which docs/track-and-service.md says "applies again once they do" (T-5892). Rail keeps it today; buses already lose it. Sending one direction and letting the sim read the stored other half fixes both.
- **Track rules:** rows added 0, removed 0, reworded 0. No row covers what riders do at a stop.
- **Goals:** none further away. No refusal is added.

**The station's own setting stays.** It says something a line's setting can't: what one platform is for (one side to board, the other to disembark), whichever lines use it. It is set only in the station panel, riders obey it (her 12-19: "yes riders should obey", T-7180), and it becomes the way to restrict every line at a platform. Removing it would take away something she approved, so that is a question below.

**Saves:** no format change, no new level, nothing to convert.
- Platform edges load as they are, and lines there run as before.
- Line settings are already saved per line (`LBO2`). Copies that old clicks put on other lines load as those lines' own, so trips stay the same. They can't be told from ones the player meant, so the player clears unwanted ones line by line.

**Waypoints:** not touched. They have no riders, so no such setting.

## Changes
- **sim/src/track/wasm/lines.rs**
  - `set_stop_only`: takes line, station, run, kind (0 both, 1 boarding only, 2 disembarking only). Refuses a run or kind out of range; other refusals as now. It replaces that run's half of the stored setting and keeps the other half.
  - Its present body (find the stop, compare, write, one `Op::Line`) becomes one internal function, new `edit_stop_only`, which is handed how to change the stored packed value. It goes in an impl block that isn't exported to WASM. Bus street stops keep their matching by point.
  - Delete `set_station_only` and `stop_way`.
- **sim/src/track/complexes.rs** `complex_of`: only tests call it afterwards, so make it test-only.
- **app/src/workers/protocolEdits.ts** `EditOp`: `stopOnly` gets `run`; `stationOnly` goes.
- **app/src/workers/clockEdits.ts**, the function holding `case "stopOnly"`: pass `run`; drop the `stationOnly` case.
- **app/src/workers/editTraits.ts** `TRAITS`, **app/src/map/buildSound.ts** `afterEditSound`: drop `stationOnly`. `stopOnly` already has the same trait and sound.
- **app/src/ui/inspector/stopOnly.tsx** `SplitStopDot`: `onSet` gives run and kind; the `shared` prop and its hover line go.
- **app/src/ui/inspector/LineInspector.tsx** `stopRow`: send `stopOnly`; drop `sharedOnly` and the T-5274 comment.
- **app/src/ui/inspector/BusInspector.tsx**: both `onSet` calls send run and kind.
- **app/src/game/types.ts**: delete `withOnlyFor` and `packOnly` (no caller left); fix the comment naming `packOnly`.
- **Text:** `node trainworld/checks/l10n.mjs drop lineInspector.onlyAllLines` (all languages at once, never by hand).
- **Docs:** docs/track-and-service.md "Boarding-only and disembarking-only stops" (the edit is per line and direction, and changes no other line); docs/ui-inspectors.md same heading (a click sets this line only); wiki/waiting-and-changing.md: "On rail, the setting also applies to other train and tram lines..." becomes a sentence saying it applies to that line only, then `wiki_build.py`.
- **Changelog:** `tools/changelog.py add`, area scheduling, `--fix`: "setting a stop to boarding only or disembarking only now changes only that line".
- **Leave alone:** the T-5274 CSS that lets the pointer reach the control where several lines stop.
- **For the orchestrator:** a DECISIONS.md line that 12-28 replaces 12-02.

**Strings:** removed "All lines stopping here". None added or changed.

## Deletes
```
sim/src/track/wasm/lines.rs            set_station_only, stop_way
sim/src/track/wasm/tests.rs            t5274_station_only_reaches_every_line_stopping_there (replaced)
app/src/workers/protocolEdits.ts       stationOnly op and its comment
app/src/workers/clockEdits.ts          case "stationOnly"
app/src/workers/editTraits.ts          stationOnly
app/src/map/buildSound.ts              case "stationOnly"
app/src/ui/inspector/stopOnly.tsx      SplitStopDot's shared prop
app/src/ui/inspector/LineInspector.tsx sharedOnly
app/src/game/types.ts                  withOnlyFor, packOnly
app/src/i18n                           lineInspector.onlyAllLines, every language
wiki/waiting-and-changing.md           the sentence on other lines at the station
```
Nothing old stays beside the new.

## Readers, from a search
**The edit** (owner after: `set_stop_only`)

| What | file:line |
|---|---|
| `set_station_only` | lines.rs:502; clockEdits.ts:607; tests: wasm/tests.rs:258, 263, 264; exact_tests.rs:1645 |
| `stationOnly` | protocolEdits.ts:236; clockEdits.ts:606; editTraits.ts:134; buildSound.ts:78; LineInspector.tsx:785 |
| `stop_way` | lines.rs:27, 511, 525 |
| `complex_of` | complexes.rs:224; lines.rs:512; tests: net/stations.rs:1937, wasm/demand.rs:335, perdir_tests.rs:200, stop_edit_tests.rs:605 |
| `set_stop_only` | lines.rs:453; clockEdits.ts:605; tests: bus_tests.rs:1531, 1532, 1623, 1699, 1715, 1720, 1732, 1748, 1752, 1753; edge_use_tests.rs:68; exact_tests.rs:1678; scope_tests.rs:434; stand_in_tests.rs:152 |
| `stopOnly` op | protocolEdits.ts:233; clockEdits.ts:604; editTraits.ts:133; buildSound.ts:78; editCap.ts:104; BusInspector.tsx:585, 610 |
| `withOnlyFor`, `packOnly` | types.ts:288, 292, 293; stopOnly.tsx:4, 112 |
| `shared`, `onlyAllLines` | stopOnly.tsx:85, 101; LineInspector.tsx:771, 784 |

`editCap.ts` `isQuiet`: a rail click on a line with no trains will now not hold the clock, as on buses. Right, since it touches no other line.

**The stored line setting** (owner `LineData::only`, `BusRoute::only`; no reader changes)
- Sim: net/store.rs:1008; service/build.rs:541, 660; ring.rs:214; wasm/copy.rs:372; wasm/links.rs:1542; world/load.rs:329; save/blocks/mid.rs:793; `line_stop_only` at lines.rs:563, read by touched.rs:125, edit_fuzz.rs:538, stateRowsParts.ts:707.
- App: LineInspector.tsx:765; BusInspector.tsx:579, 608; RelatedStops.tsx:137, 196; SchedulePanel.tsx:115; StationTimetable.tsx:367; TrainTable.tsx:800.

**The platform edge's use** (owner `PlatformAt::On.face`; not touched): read for riders only by `face_only` at service/build.rs:551.

## What the player will see
Clicking the half circle at a stop in a line's panel sets boarding only or disembarking only for that line in that direction. Other lines there keep what they had, their riders' rules don't change, and one undo takes it back. The hover no longer says "All lines stopping here". Buses work as before. Platform edges set in the station panel still apply to every train at that platform. In a save where earlier clicks changed several lines, those lines stay as they are until changed one by one.

## Not asked for (not built)
- Setting every line at a stop with one click goes away. The station panel's platform edges do nearly that, per platform. Is that enough? My pick: yes.
- Should an edge's hover in the station panel say it applies to every line at that platform? It reads just "Boarding only", the same words as the line's.
- Should a line's stop show when the platform itself is boarding only or disembarking only? Today the line panel shows nothing (T-7180 raised this too).
- Should the platform edge setting go altogether? My pick: no, for the reasons under Model. If yes, it is its own task: on load, each line stopping at such a platform would take the setting as its own.

## Edit time, derived state
- **Edit time ok, less work than master.** The loop over all lines and the scan of every station (`complex_of`) go. One line changes, so one line's service is rebuilt, not every line at the station.
- **Derived state: none.**

## Production files
- `trainworld/sim/src/track/wasm/lines.rs#set_stop_only`
- `trainworld/sim/src/track/wasm/lines.rs#edit_stop_only`
- `trainworld/sim/src/track/wasm/lines.rs#set_station_only`
- `trainworld/sim/src/track/wasm/lines.rs#stop_way`
- `trainworld/sim/src/track/complexes.rs#complex_of`
- `trainworld/sim/src/track/wasm/tests.rs#t5274_station_only_reaches_every_line_stopping_there`
- `trainworld/sim/src/track/wasm/tests.rs#t8160_boarding_only_changes_one_line`
- `trainworld/sim/src/track/wasm/exact_tests.rs#t7864_ends_are_where_trains_turn`
- `trainworld/sim/src/track/wasm/bus_tests.rs#bus_stop_only_per_direction_remaps_and_round_trips`
- `trainworld/sim/src/track/wasm/bus_tests.rs#bus_stop_only_survives_station_build_brt_redraw_and_copy`
- `trainworld/sim/src/track/wasm/bus_tests.rs#bus_circle_and_loopback_street_stop_only_applies_to_all_visits`
- `trainworld/sim/src/track/wasm/scope_tests.rs#a_line_set_otherwise_is_worked_out_again`
- `trainworld/sim/src/track/wasm/stand_in_tests.rs#t6669_sister_platform_moves_one_run_and_keeps_picks`
- `trainworld/sim/src/track/service/edge_use_tests.rs#t7180_riders_obey_a_platform_edge`
- `trainworld/app/src/workers/protocolEdits.ts#EditOp`
- `trainworld/app/src/workers/clockEdits.ts#applyInner`
- `trainworld/app/src/workers/editTraits.ts#TRAITS`
- `trainworld/app/src/map/buildSound.ts#afterEditSound`
- `trainworld/app/src/game/types.ts#packOnly`
- `trainworld/app/src/game/types.ts#withOnlyFor`
- `trainworld/app/src/ui/inspector/stopOnly.tsx#SplitStopDot`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#RailLineInspector`
- `trainworld/app/src/ui/inspector/BusInspector.tsx#BusInspector`

Also: the language files (by `trainworld/checks/l10n.mjs drop`), trainworld/docs/track-and-service.md, trainworld/docs/ui-inspectors.md, trainworld/wiki/waiting-and-changing.md with its read copy, trainworld/changelog/next.json.

**Overlap:** open trees t6187, t8055, t8055n, t8106, t8106b and t8135 also change lines.rs, some also clockEdits.ts, protocolEdits.ts or exact_tests.rs. None touches these functions: ordinary rebases.

## Tests and done command
- **`t8160_boarding_only_changes_one_line`** replaces the T-5274 test on its own fixture (three stations; an eastbound line, a westbound line over two of them, a line passing the middle one), so the count of unnamed track tests doesn't rise. It must show:
  - boarding only on the first line leaves the other two with no setting (on master the second line changes, so it fails there);
  - setting the first line's other direction keeps the first direction's setting;
  - a different setting on the second line leaves the first as it was;
  - the same click again is no edit, and each edit undoes in one step.
- **Existing tests keep every expected result.** Calls that set one direction use `set_stop_only`; calls that set or clear both go through `edit_stop_only`, so undo counts hold. Stop rule: any expected value that would have to change is a stop and report.
- **Saves:** save/tests.rs already covers the per-line round trip and older saves. No new test.
- **Commands** (the allowlist accepts all but `wiki_build.py` and the `play.mjs` calls below, which I didn't check; `play.mjs status` passes):
  1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  3. `npm run check --prefix trainworld/app`
  4. `node trainworld/checks/gates.mjs --change fix`
- **One game run** ("App logic" row, no benchmarks), `play.mjs` on the tree's own Vite, new NYC game: two train lines sharing two stations, trains on both. In one line's panel click a half circle at a shared stop. `lineStats[..].stopOnly` has the mark on that line only, the hover has no "All lines" line, Ctrl+Z clears it. One screenshot. Master, by its code and the T-5274 test, marks both lines. If the layout doesn't build in 2 tries, stop and report the shape needed.

## Estimate
**45-60 minutes.** About 60 lines added and 130 removed besides the language files, one WASM build, one game run. Nearest finished: T-5892, same files and larger (139 added, 43 removed), took 114 minutes from launch to landing; T-7180 (106 added, 38 removed) took 133. Those include review and queueing; the run itself should be about half.

VERDICT: simplest

### Critical Files for Implementation
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs
- C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/stopOnly.tsx
- C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx
- C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests.rs
