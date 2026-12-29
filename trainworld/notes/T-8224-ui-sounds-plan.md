# Interface sounds

**What to build (12-29, after Neon's check; where the table or "Routing" below differ, this holds).**

Anita: "most ui things should have a sound response"; "generally click sound for changing stuff in the world, pop for changing trains and how stuff runs in the world, new little tick mostly for changing settings. our existing soudns prob dont follow that perfectly, no need to conform super strictly"; "adjusting fares myabe use the tick"; "making a new line should have a pop sound. and enabling/disabling a mode of transport"; delete is the track click 4 semitones lower.

1. No listener on the document and no state for a pending sound. The sound is played where the change is already decided:
   - the shared controls in `ui/widgets.tsx` (Stepper, Segmented, Check, the pickers, toggles, SortHead, Chip) tick when the value really changed (they know `v !== p.value` and a refused step);
   - `setDisplay` in `game/ui.ts` ticks for view settings, unless the control that called it already did: one of the two owns it, never both;
   - the player's own pick on the map in `main.ts` ticks when the selection changes to another object;
   - `ui/ModesSheet.tsx` pops once for a mode or a group;
   - edits: the one table in `map/buildSound.ts` (`soundOf`, `afterEditSound`) says click, pop, tick or delete per kind of edit. A new line pops, also when `addLine` in `game/lineActions.ts` retries (once). Fares tick, also in FareGraph and AdvancedFares.
2. From the table below, not built: opening and closing panels, pause, speed, camera and follow, borrow and repay, bind and unbind, undo and redo. They stay as they are today.
3. Changing the edit table's `addTrack`, `addPoint`, `edgesKind`, `edgesLevel`, `flying`, `stationProps` and `joinStation`/`separateStation` from pop to click is part of it (one word each in the table).
4. Tools that sound at once when a piece is placed keep doing so (drawing must feel immediate); a refusal then adds its knock, as today. Construction sounds stay as today, nothing is suppressed.
5. A tick at most every 40 ms. Ticks are not written to `soundLog` (its 100 entries are read for knocks by checks/lib/reads.mjs).
6. The tick is **"Higher"** (Anita's pick, 12-29) from artifacts/trainworld/t8224-sounds/index.html, moved over as it is: Tiny tap 5 dB louder, about 4 semitones up, a third shorter.
7. Done: one unit test, "Interface sounds" in ui-map.md: every kind of edit has a sound in the table, and a control whose value didn't change is silent. `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/map/buildSound.test.ts`, gates. No game run by the builder; the look (soundLog reads and a list of what sounded) is ours. Budget row: App logic. No strings; changelog: "more buttons and settings have sounds".
8. After T-8330 (buildVoices.ts).

## The first table, for reference

| Control or action | Today | Proposed |
| --- | --- | --- |
| Target max speed, flyover speed, tracks, track spacing, platform and other build steppers | none | **tick** |
| Tool and icon pickers, track type, direction, level, template, shape, colour, flag, line and group appearance | none | **tick** |
| Build toggles, checkboxes, radio groups, dropdowns, language, units, theme, volume and other settings | none | **tick** |
| Tabs, opening or closing a panel, sort, filters, map layers, level and mode visibility | none | **tick** |
| Select a different object on the map or in a list, change selection scope | none | **tick** |
| Enable or disable a transport mode in ModesSheet, including a group | none | **pop** |
| Pause, resume, simulation speed, camera buttons, follow, view switches | none | **tick** |
| Fare graph point edits and AdvancedFares rescale | pop directly | **tick** |
| Other fares, scales, zones, station fares, transfer, border, reference, per-mode and per-line prices | none | **tick** |
| Borrow or repay | none | **tick** |
| New rail, bus or ferry line | none on creation | **pop** |
| Copy or remove a line, change group members, type, cars, one-way, exact stops or line limit | pop | pop |
| Train count, headway, row nudge, reset moves, move a train or daily train, automatic spacing | pop | pop |
| Periods, hours, weekend shares, row settings, daily mode, count, add or remove departure, match weekends | none unless folded into a sounding intent | **pop** |
| Stops and waypoints, platform, boarding, disembarking, direction, end, loop and pass changes | pop for linePlace, setStops, toggleStop, oneWayStop, platformStop, stopOnly, dropStop, endLineAt, stopPassed, turnEnd, openLoop | pop, **extend to toggleStops and stopPick** |
| Bus spacing, side, stop side, BRT and size | pop | pop |
| Ferry boat, track speed limit, attach or detach a bus stop | none | **pop** |
| Bus or ferry route drawing, point or port placement, route adjustment | tool click or pop, no generic route sound | click for placement, pop for route change |
| Place track, station, BRT station or port | click, stations down 3 semitones | click as today |
| Delete track, station, selected pieces or individual tracks | none | **click pitched down** once for the whole deletion |
| Place or reshape a building, paste pieces, commit a move or change track geometry | none for building, paste, move or edgePis | **click** |
| Remove a building, discard a move group | none, pop respectively | **click pitched down** |
| Add track or point, change track kind, level, flying junction, platform length, join or separate stations | pop | **click** |
| Track directions, stop directions, remove crossover | pop | pop |
| Construct, rebuild, paid upgrade or passage, built station tracks, ways, platform edges and legacy upgrade | construction | construction |
| Blueprint station changes, upgrades or passages, remove upgrade or passage | pop | pop |
| Bind or unbind stations, turn off a blueprint or move plan | none | **click** on physical change, **tick** for a setting |
| Successful undo or redo | none | **tick** once |
| Typing, names, search, hover, focus, pan, zoom gesture, drag previews, cancelled actions, unchanged values, disabled controls, empty undo or redo | none | none |
| Save, load, account and external navigation, background work, automatic follow-up edits | no general click, long load has a chime, automatic crossover construction can sound | none for UI feedback, keep load chime, **suppress duplicate construction** |
| Refusal | knock where reported, sometimes after a pop | **no action sound**, keep only the existing refusal sound if any |

## Routing

Use one dispatcher in map/buildSound.ts, installed by startBuildSounds. Delegate UI activation at the document boundary. Use change for checkboxes, radio buttons and selects, click for picker buttons and tabs, and one accepted step from widgets.tsx for steppers including repeats. Use input only for a new discrete slider step. Ignore label forwarding, synthetic changes and raw pointer motion.
Mark local controls by semantic action, with tick as the shared settings default. A mode group requests one pop from ModesSheet, distinct from showing or hiding a layer. For map selection use the player pick in main.ts, never a watcher on selection. Only sound a changed value. Keep typing silent.
Let the action own one pending sound through edit and its answer. A tool or edit takes precedence over a local tick. Reserve that choice before asynchronous work. Resolve fallible edits on acceptance, drop it on refusal, and retain immediate feedback for locally confirmed steps. Never infer success from elapsed time.
Route existing direct tool sounds and folded clickSound intents through that same choice. Count an addLine retry, paste, drag commit, grouped mode switch or automatic follow-up once. Replace direct fare pops. Keep both stops and waypoints on the same confirmed-change rule.
Use audioOut() for every sound so mute and master volume apply. Reuse snap.wav for deletion. Cache the picked tick per context and keep at least 40 ms between ticks. Keep arrival, train and load audio separate.

## From the plan check (12-29; wins over the text above)

- The section "Routing" is void: no listener on the whole page, no waiting sounds.
- **One sound per action.** The controls in widgets.tsx (Stepper, Segmented, Check, LevelButtons, ModeIcons) tick, unless their user passes `quiet`. Every control whose
  change is an edit of the network passes `quiet`: its sound comes from the edit table, once the edit is accepted. A refused step makes no tick, only the knock.
- **The edit table** maps every `Intent["op"]` to a sound or to null, and the typecheck holds it complete (undo, redo, borrow, repay, renaming: null; what a drawing tool
  has already sounded: null).
- **The ferry bell**: made once per pitch after the marimba sample is decoded, in an idle moment; how full the stop is and the length are done with gain and stop time when it plays,
  never by making it again. Add audioOut.ts to the files if that is where decoding ends.
- Docs: the rules go under "Life at stations" in ui-map.md, no new heading.

## Production files

- `trainworld/app/src/map/buildSound.ts`
- `trainworld/app/src/map/buildVoices.ts`
- `trainworld/app/src/ui/widgets.tsx`
- `trainworld/app/src/ui/ModesSheet.tsx`
- `trainworld/app/src/ui/FareGraph.tsx`
- `trainworld/app/src/ui/AdvancedFares.tsx`
- `trainworld/app/src/game/ui.ts`
- `trainworld/app/src/game/lineActions.ts`
- `trainworld/app/src/main.ts`

## Also here (from T-8330's game look, 12-29)

The ferry bell is worked out anew at each arrival, about 20 ms on the main thread. Work it out once per pitch, off the main thread or in idle time before the first ferry
arrives, and keep it, as the marimba recording is kept. Count: no bell worked out after the first of its pitch.
- `trainworld/app/src/map/audioOut.ts`
