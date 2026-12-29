# Interface sounds

One sound for a player's completed action. **Bold** marks a change. Click means the track snap, including its existing lower station variant. Keep the distinct construction and refusal recordings.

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

## Production files
- `trainworld/app/src/map/buildSound.ts`
- `trainworld/app/src/map/buildVoices.ts`
- `trainworld/app/src/game/world.ts`
- `trainworld/app/src/game/nudge.ts`
- `trainworld/app/src/main.ts`
- `trainworld/app/src/ui/widgets.tsx`
- `trainworld/app/src/ui/ModesSheet.tsx`
- `trainworld/app/src/ui/FareGraph.tsx`
- `trainworld/app/src/ui/AdvancedFares.tsx`
- `trainworld/app/src/map/trackDraw.ts`
- `trainworld/app/src/map/stationTool.ts`
- `trainworld/app/src/map/stationFree.ts`
- `trainworld/app/src/map/stationPort.ts`
- `trainworld/app/src/map/busDraw.ts`
- `trainworld/app/src/map/ferryDraw.ts`
- `trainworld/docs/ui-map.md`
