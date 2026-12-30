# Interface sounds

**Call made mid-build, 12-29 20:40 (orchestrator, to t8224):** Review: trainworld/notes/T-8224-review.md in the main copy (Neon, FIX 2). Fix both. 1: dragging a settings slider or a color picker is silent and ticks once on release (onChange); the value still applies while dragging as today. Same for any other slider that calls a sound per step (fares, top speed): look and say. 2: the fares step that follows linking a station plays nothing of its own (silent), its undo unchanged. Then typecheck, buildSound.test.ts, gates. The game run stays under Left: the look agent does it after landing prep. No WASM build.

**Call made mid-build, 12-29 21:41 (orchestrator, to t8224):** The joint test run of the app fails in four files because of this tree: game/routeFaults.test.ts, map/frameTime.test.ts, map/overlay.test.ts, and game/cityBubbles.test.ts depending on how long it runs. Cause: more game modules now load the sound code; on loading, audioOut.ts (about line 74) starts a timer that fetches the sounds, and samples.ts (about line 16) builds their addresses from document.baseURI, which doesn't exist without a page, so the timer throws Invalid URL. Fix it where the timer is started: don't start it when there is no page. Don't change the four tests, and keep sounds loading early in the game. Then run those four test files, typecheck and gates.

**Call made mid-build, 12-29 22:06 (orchestrator, to t8224):** Its look on looks2 (real clicks and drags) found this; everything else passed. 1. Settings sliders tick on every step of a drag and not on release (Size, Station size, Line width, Volume, tile cache), and so do the two color inputs under 2-color ("0% transit", "100% transit"). Cause: preact/compat is imported (LinesTab, StationsTab, TrackArrows) and turns onChange on an input into oninput for the whole page. One fix in the shared control: a native change listener set through its ref, not one per slider. Check whether any other onChange on a range or color input relies on release. 2. Pressing the line color swatch already in use ticks: a control whose value doesn't change is silent. 3. The Fare row's - and + buttons are silent. Anita: "adjusting fares maybe use the tick". They tick once a press like the base fare's. Dock tabs, the Passage button and "Advanced" stay silent. The test for 1 loads preact/compat first, as the game does, and must fail on the old code. Look at the line top speed stepper too: the look didn't try it. Then the sound tests, the four test files from last time, typecheck, gates.

**Call made mid-build, 12-29 22:14 (orchestrator, answering t8224's question 1):** No build: cores are short, and you don't change Rust. If those bus stop types are the only errors, your typecheck counts as passed; list them under Left, the joint tree checks with fresh types. Go on with the sound tests and the gates. Question: "Typecheck fails only on stale generated track WASM types: put_bus_stop, remove_bus_stop missing and bus_stop_try expects 5 instead of 6. Rust source has new methods. Earlier resume says no WASM build. May I run agent_cargo.py wasm to refresh and recheck, or leave typecheck to landing? I recommend refresh to verify here."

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

## From the plan check (12-29; wins over the text above)

- The section "Routing" is void: no listener on the whole page, no waiting sounds.
- **One sound per action.** The controls in widgets.tsx (Stepper, Segmented, Check, LevelButtons, ModeIcons) tick, unless their user passes `quiet`. Every control whose
  change is an edit of the network passes `quiet`: its sound comes from the edit table, once the edit is accepted. A refused step makes no tick, only the knock.
- **The edit table** maps every `Intent["op"]` to a sound or to null, and the typecheck holds it complete (undo, redo, borrow, repay, renaming: null; what a drawing tool
  has already sounded: null).
- **The ferry bell**: made once per pitch after the marimba sample is decoded, in an idle moment; how full the stop is and the length are done with gain and stop time when it plays,
  never by making it again. Add audioOut.ts to the files if that is where decoding ends.
- Docs: the rules go under "Life at stations" in ui-map.md, no new heading.

## Also here (from T-8330's game look, 12-29)

The ferry bell is worked out anew at each arrival, about 20 ms on the main thread. Work it out once per pitch, off the main thread or in idle time before the first ferry
arrives, and keep it, as the marimba recording is kept. Count: no bell worked out after the first of its pitch.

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
- `trainworld/app/src/map/audioOut.ts`
