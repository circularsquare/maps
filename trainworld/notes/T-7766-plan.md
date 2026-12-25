# T-7766 + T-7768 plan: a line's end says why it uses one platform (2026-12-24, read-only, nothing run)

**Call made mid-build, 12-24 23:05 (Anita, in chat to the orchestrator):** she wrote 'yes thats good. and maybe "Already a stop here"' about the hover on a station the line already stops at. So 'Already a stop' becomes 'Already a stop here' (stopMarkers.alreadyStop in en.json, and docs/ui-building.md), in this landing, because it already edits en.json. Written down here on 12-25.

Nothing waits for Anita before building; the one new text pair goes to her after. No track rule row added, removed or reworded; no goal made less true.

## Model
**Invariant: `end_turn` alone decides both how many platforms an end uses and the one reason it uses one; every text reads that reason.** Nothing simpler works: the app can't tell a pick, a missing crossover and a turn past the station apart from the stops.
1. `EndTurn.missing_crossover` becomes `why`, first match wins: **past the station** (`turns_back` false), **no Terminal** (only where the end has a second platform a Terminal would open), **set to one platform** (`end_platform_set`: a click, or the exact stops toggle), **missing crossover** (today's test, unchanged). No reason: both platforms used, no second platform, or a known edge below.
2. It travels two ways: per run in `line_run_rows` (a small number per run replaces flags 32/64), and per turning resource in `build_nodes`, only where the resource is one platform and its users share the reason. That adds a last column to `marker_rows` and a column to the held rows. `build_nodes` takes "turns here" from `why`, so kind 16 and "past" can't disagree.
## Texts (keys in en.json and context.json)
| Reason | Text | Turning dot | A circle, in place of "Turn back on any platform", lit too | Terminal hover, when built | Full-turn advice |
|---|---|---|---|---|---|
| no Terminal | Trains turn on one platform. Build a terminal to use both. (Anita's OK) | yes, not on trams | yes | - | as now: "A terminal lets trains turn here twice as often." |
| set to one platform | Trains turn on one platform. Click A in Edit stops to use both. (new; true for a click and for the exact stops toggle) | yes | no, the click says it | yes | this text |
| missing crossover | A crossover is missing, so trains turn back on one platform. (reused) | yes | yes | as now | this text |
| past the station | Trains turn past the station, so they use one platform. (new) | yes | yes | yes | as now: "Turn some trains at another station." |
A lit reads "Any platform", the reason, "Remove the stop". No text says what the line above it says (docs/text-style.md). Both new texts get a Neon text pass, then Anita. One changelog item.
## Steps
3. Text only: in docs/track-and-service.md (Terminal bullet), wiki/station-upgrades.md and wiki/line-capacity.md, a train reversing partway keeps one platform, terminal or not. Backed by T-4178 (Anita 2026-11-24) in the same doc, later than the bullet's 2026-11-10. Then `tools/wiki_build.py`.
## Readers (grep; paths from sim/src/track/ or app/src/)
- `missing_crossover`: net/turn_end.rs:100,405,432,449; wasm/runrows.rs:19,20,152,173; tests wasm/crossover_tests.rs:778, wasm/tests/answer_tests.rs:766,1053, wasm/tram_tests.rs:1005,1010. App: map/runRows.ts:33,82; ui/inspector/StationUpgrades.tsx:79,82,122.
- `marker_rows` (stride 7): wasm/service.rs:427,565,744; workers/clockMain.ts:310 `markerRows`; tests wasm/tests/fleet_tests.rs:196, workers/stateRowsParts.test.ts:235. Held rows: wasm/service.rs:10,502,518,532,545; workers/infoRows.ts:80; ui/inspector/LineInspector.tsx:120-155.
- `capacityKind`/`fullTip`: map/capacityMarkers.ts:68; ui/TroubleList.tsx:106,119; ui/inspector/LineInspector.tsx:136. A: map/stopMarkers.ts:1170.
## Deletes
`missing_crossover`, `MISSING_CROSSOVER_0/1`, `missingCrossover` and StationUpgrades' own lookup (one shared helper, line end at station -> reason, serves it and the A circle); the second `d_turns_back` call at run ends in `build_nodes`. No save change, no old path kept.
## Edit time, derived state
No new scan: `end_turn` runs once per run end in the timed build, as now. `why` lives in `LineSvc::ends`; the resource's copy is rebuilt with it. The app stores nothing; the dots' redraw key gains the reason.
## Production files
- trainworld/sim/src/track/net/turn_end.rs#EndTurn#end_turn, trainworld/sim/src/track/capacity.rs#turn_at#build_nodes#Tag, trainworld/sim/src/track/wasm/runrows.rs#line_run_rows, trainworld/sim/src/track/wasm/service.rs#marker_rows#line_row_held
- trainworld/app/src/map/runRows.ts#runRowsOf, trainworld/app/src/workers/clockMain.ts#markerRows, trainworld/app/src/workers/infoRows.ts#HELD_COL, trainworld/app/src/game/types.ts#WorldView, trainworld/app/src/workers/protocolState.ts#CapacityMarker, trainworld/app/src/game/capacityKinds.ts#capacityKind#fullTip, trainworld/app/src/map/capacityMarkers.ts#capacityTip#set, trainworld/app/src/map/stopMarkers.ts#clickWords, trainworld/app/src/ui/inspector/StationUpgrades.tsx#UpgradeButton, trainworld/app/src/ui/inspector/LineInspector.tsx#*, trainworld/app/src/ui/TroubleList.tsx#itemsOf, trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, plus trainworld/docs/track-and-service.md, trainworld/wiki/station-upgrades.md, trainworld/wiki/line-capacity.md, trainworld/wiki/read/
## Done
`agent_cargo.py test --full` (routes unchanged, capacity numbers equal master's; no expected result changes), wasm, typecheck, gates; one game run on a two-track end: no Terminal, Terminal, picked, one leg deleted, with a screenshot of the dot's hover and of A. One new test beside t7000 walks those four and a turn past the station (t7671's balloon scene), reading `why` and the dot's column. T-7671's kind 16 tests stay green.
## Considered, not done
Turning on "Use exact stops" could leave an unpicked Terminal end on A, keeping 30 an hour. Left as it is: DECISIONS.md 2026-12-09 (hers) says "an exact line's stops keep the side and platform the player set or they first ran at, at any cost, and the line breaks if they can't". The text gives the way back: A shows and can be clicked with exact stops on, and opens both platforms (`t6543_exact_end_uses_all_turning_room`; done by hand in the game in notes/T-6543.md).
**Known edges, no text:** crossover or second platform still in blueprint; partway reversals; a dot shared by lines with different reasons; no Terminal on trams. A plain two-track end has no A, and its dot shows only from 75% full: left, since below that one platform costs the player nothing. An end set to one platform that also lacks a crossover gets the crossover text only after A is clicked. On a normal line A shows only with "Pick platforms" on.
**Estimate:** about 75 minutes (T-7026, one flag end to end, took 44; T-7671 about 110). If it runs over, split off step 3, the docs text. Builder: Gemini Neon.
VERDICT: simplest
