# T-7911 L1 plan: a Terminal end turns on every platform it can reach

**OVERTAKEN 12-28 afternoon, not to be built:** she wants picked platforms, not "any means every one" (`notes/platforms-per-line-design.md`). The finder below is still useful. Anita, 12-28 about 12:06: "i feel like we're not really understanding what players want to do here", and she will follow up with the track lead. A helper's draft, not checked by me; no plan check was run and landing 2 wasn't written. Its reading of the code is worth keeping.

Read-only plan, 2026-12-28. [R] = read in the code, [I] = inferred. Rust paths below are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`. L2 (ends that turn past the station) is `trainworld/notes/T-7911-plan-L2.md`.

**Invariant:** an end left open at a Terminal holds one list of platforms, those a train can enter from the line's way in and leave to its way out, and capacity, marks, drawing and the panel all read that list.

The draft calls this the simplest.

Why: one list replaces "the other platform", one search replaces four pair finders, one platform number replaces own/other in the app. The notes' smaller version (keep today's finders, call them once per platform) doesn't work, see Finder.

## What is there now [R]

- The timetable never picks a platform. Capacity pools a set; the app picks one per train. Nothing about it is saved: a save holds only the pin (Any, Auto, Pinned), and `EndTurn` is worked out when a line's service is built. No save change; old saves get the new behaviour on load.
- At most one other platform (`other_platform_slot`: the partner, else the nearest).

| Reader or writer | With one other | With a list |
|---|---|---|
| `net/turn_end.rs` 417 `end_turn` (only writer, called from `service/build.rs` 585) | finds it, or says why not | every reachable one; `why` only when the list is empty |
| `net/turn_end.rs` 128 `places`, 133 `spreads` | 1 or 2 | 1 + list length; `spreads` goes |
| `capacity.rs` 441 `turn_at` | 2-bit mask | one bit per platform |
| `service.rs` 731 `end_places`; `reach_over` 1283, `hand_over` 1395 | how many trains can wait | works with any number |
| `spacing.rs` 222 `end_room` | same | works; subtracts every line ending on the piece even if platforms don't overlap, which is the careful side. Leave |
| `service/tripkey.rs` 107 | 8 bits an end | fits (at most 16 tracks) |
| `wasm/crossovers.rs` 416 `alt_ends_in` (`terminal_alt_ends` 510) | one row an end | one row per platform; the "already drawn" set shared across them |
| `wasm/platforms.rs` 1595 `line_platforms` (lit A, pin 2) | `any` over rows | works unchanged with more rows |
| `wasm/platpic.rs` 499 `station_rows` | adds the line to one more platform | works; folded into Marks below |
| `wasm/runrows.rs` 186-311 | flags + ways + walks, place 0 or 1 | place = index in the end's platform list |
| `map/terminalBays.ts` 228-621, `map/lineTails.ts`, `map/runRows.ts`, `workers/clockBays.ts` ~180, `map/trainGuard.ts` 42, 636, 887, 1132 | own/other | platform index (App below) |
| `game/endWhy.ts`, `game/capacityKinds.ts` | reason for one platform | same codes, new words |

## Design

**Finder (question 3).** Today's `throat_scissors` and `throat_branch` walk one pair of tracks. They find a platform only if one crossover pair or one shared single joins it directly to the arrival track. They miss a platform behind a fan (a double that widens to four platforms with the X on the double) and a chain of crossovers 1-2, 2-3 [R for the pair walk, I for the two shapes]. Replace both, and `alt_steps` and `build_alt_way`, with one function in `turn_end.rs` (say `end_ways`):
- Two searches per end over `linked_ends_at` (a crossover is an ordinary link there): one outward from the platforms to the arriving path, one to the departing path. Each visits a (piece, track) once.
- Bounds that exist now: `THROAT_MAX_M` 450 m, `WALK_LEGS` 16 pieces, never through another station.
- A platform counts if it is on the arrival piece, has a platform there, is built when the line runs on built track, and has BOTH a way in and a way out. Fewest crossovers first, then shortest, so a pair keeps today's drawn way.
- Join points keep today's meaning (`join_idx`, `join_off` against `stretches`).
- Like today, one-way directions are ignored inside the throat, and platforms on another piece of a joined station stay out.
- `why` is still judged on `other_platform_slot`. The order of the checks in `end_turn` stays.

**Edit time.** Runs only for lines being rebuilt, at most 2 ends each, and only at unpicked Terminal ends that turn at the station. Each search is at most 16 tracks x 16 pieces; it replaces up to four walks. No whole-network scan. Run rows grow by up to 15 x 2 ways per end, each at most 450 m sampled at 4 m.

**How a train gets its platform (question 2).** The app's `assignBays` 371: own platform if it has been free 30 s, else any free one, else the one that frees first. It starts an hour back from the timetable, so every view of the same time agrees [R]. It isn't stored; two days can differ if their trains do. Capacity doesn't know the pick. What keeps two trains off one platform: the capacity limit on average, the pick, and `trainGuard` holding a train short of a taken platform. With a list: own first, then the others in list order.

**A fault there today [R].** Places are own/other relative to each line's arrival track, but the "free since" table is shared by all lines on the piece. Two lines arriving on different tracks therefore mean different platforms by "own". Harmless-looking with one pair, wrong with three. So places must be numbered by the real platform.

**App.** The wire sends, per end, its list of platform tracks; ways and walks carry an index into it; the two SPREADS flags go. A bay code is the platform's index on its piece + 16 x (group + 1). `trainGuard` and the `clockBays` signatures compare the platform, not own/other. `lineTail`'s fixed 12 slots become a (first, count) entry per run end pointing at per-platform ways. The TypeScript and GLSL copies (`trainRowAt` and its shader twin, `wayAt`) change together.

**Capacity (question 4).** `turn_at` sets one bit per platform; `build_nodes` 549 already makes one limit per distinct set plus the whole station. With a 3 min turnaround a turn costs 240 s / platforms in the set:
- 4 platforms, A = {1,2,3}, B = {3,4}: A alone 80 s = 45/h, B alone 120 s = 30/h, station 60 s = 60/h. Right.
- 4 platforms, A = {1,2}, B = {2,3}: each 30/h and the station allows 60, but only three platforms are used, which carry 45. Over by 15. Fix: also make a limit for the union of sets that overlap, repeated until nothing new. At most a handful of sets.

**Lines that could run fewer.** A turn costs 25 s more if another line's platform track is in its set (E7). A wider set touches more tracks: A = {1,2}, B = {3,4}, a through line on 4 gives about 51 trains/h now, but 42 if both become {1,2,3,4} at 85 s. Fix: for sets of three or more, charge 25 s x (crossed platforms / platforms in the set), about 54/h here. Pairs keep the full 25 s (24.8/h, documented). E7's words still hold. A line alone never loses (240/3 + 25 = 105 s < 120 s).

**Marks (question 5).** One reader on `LineSvc`: the platforms a stop's trains stand at, which is T-8157's `Run::stands` platforms plus the end's list at the last stop and the arriving run's list at the first. Used by the `only` fold (`service/build.rs` 530) and by `station_rows`; the separate block at `platpic.rs` 499 goes. `ls.carries_on` and `ls.ends` (565-587) must move above the fold. Marks combine as T-8157 does. The lie: at an end with one boarding-only and one disembarking-only platform, riders can do both, though a given train uses one of them.

**Depends on T-8157.** `Run::stands` wasn't written when I read its tree. Start step B after it lands. If it lands without that reader, stop and report.

## Order: two steps, each right alone

- **Step A, app and wire (75 min).** Platform numbers instead of own/other, any count. The sim still sends at most two. Fixes the mix-up above.
- **Step B, sim (90 min).** Finder, list, capacity sets, 25 s share, marks, texts, docs.

In one run this is over 90 minutes; don't.

## Production files

- `trainworld/sim/src/track/net/turn_end.rs` #end_turn #EndTurn #end_ways (new)
- `trainworld/sim/src/track/capacity.rs` #turn_at #build_nodes
- `trainworld/sim/src/track/service.rs` #end_places, the stands reader (new)
- `trainworld/sim/src/track/service/build.rs` #rail_line
- `trainworld/sim/src/track/wasm/crossovers.rs` #alt_ends_in
- `trainworld/sim/src/track/wasm/platpic.rs` #station_rows
- `trainworld/sim/src/track/wasm/runrows.rs` #line_run_rows
- `trainworld/app/src/map/terminalBays.ts` #terminalEnds #assignBays #bayCode #bayGroup #trainRowAt
- `trainworld/app/src/map/lineTails.ts` #rowWays #wayAt; `trainworld/app/src/map/runRows.ts` #runRowsOf; `trainworld/app/src/map/networkLines.ts` (tail size)
- `trainworld/app/src/map/trainGuard.ts` #leftFrom; `trainworld/app/src/workers/clockBays.ts` #endLook #signatures; `trainworld/app/src/workers/clockPatchLines.ts`
- `trainworld/app/src/i18n/messages/en.json`; `trainworld/app/src/i18n/context.json` where a meaning moved
- `trainworld/docs/track-rules.md` E30; `trainworld/docs/track-and-service.md` ~1067, 1402-1440; `trainworld/docs/ui-map.md` 763; `trainworld/wiki/line-capacity.md`, `trainworld/wiki/station-upgrades.md`

## Deletes

`throat_scissors`, `throat_branch`, `alt_steps`, `build_alt_way` (only `end_turn` calls them), `EndTurn::spreads`, `EndAlt.legs` and its fixed arrays, the SPREADS flags, BAY_OWN/BAY_OTHER, the 12 fixed `lineTail` slots, `platpic.rs` 499-510. Stay, because D2's laying of the X uses them: `throat_crossover`, `arrival_start`, `turn_need`, `other_platform_slot`, `leg_has_room`.

## Texts (list for Anita, old -> new)

| Key | Old | New |
|---|---|---|
| `endWhy.noTerminal` | Trains turn on one platform. Build a terminal to use both. | Trains turn on one platform. Build a terminal to use more. |
| `endWhy.set` | Trains turn on one platform. Click A in Edit stops to use both. | Trains turn on one platform. Click A in Edit stops to use more. |
| `upgrades.terminalDoes` | Trains turning here use both platforms. Turning capacity goes from 15 trains per hour to 30. | Trains turning here use every platform they can reach. Turning capacity goes from 15 trains per hour to 30 on two platforms. |
| `capacityKinds.terminusOneHelp` (train words; an old kind no longer made) | ...so trains turn on both platforms. | ...so trains turn on every platform they can reach. |

Keep: `exactStops.anyTip` "Trains use any platform here", `stopMarkers.anyOn` "Turn back on any platform", `endWhy.past`, `endWhy.noRoom`, `upgrades.terminalMissingCrossover`, `capacityKinds.terminusHelp` ("twice as often" is right for two platforms), published update notes. One changelog item.

## Rule rows

E30 gets Anita's approved text: "Trains turn on one platform, or where a line ends unpicked at a Terminal, on every platform they can get into and out of." Code cell: `end_ways` for the pair finders. It is wholly true only once L2 lands, so release both together. D2, R28, R93 and E7 keep their words. Goals: no new refusal; Track 4 and 9 untouched.

## Tests

- Extend `wasm/crossover_tests.rs` `t6973_scissors_past_a_fan_turn_on_both_platforms`: the scene fans a double stub to a four-track trunk. Add a mirrored end whose Terminal is on the four-track side with the X on the double. Expected: 4 places, was 1 or 2 (print master's in the same run). If it can't be laid that way in 2 tries, stop and report the shape needed.
- Extend `capacity/tests.rs` `t7000_quad_end_counts_its_own_platforms` (scene `four_track`): pairs not joined, so 2 places stays 2; crossovers added between the pairs gives 4. Add the overlapping sets {1,2} and {2,3}: a 45/h limit exists.
- `map/curvedTerminus.test.ts`, `map/networkEval.test.ts`, `workers/clockBays.test.ts`: same positions, new numbering. Add to `clockBays.test.ts`: two lines arriving on different tracks never share a platform while one is free.
- Mechanical only: tests that read `.alt`, `.legs`, `alt.branch()` or SPREADS (`spacing.rs` 705, `wasm/runrows_tests.rs` 410, `wasm/tests/answer_tests.rs` 1069 and 1372, `wasm/mend_tests.rs` 923-940, `wasm/crossover_tests.rs` 275-334, 831-859). Any changed count or reason: stop and ask.

## The count (question 9), part of done-when, not a gate

A one-off script in the task's scratch folder, built on how `checks/held-saves.mjs` opens the held saves with a given WASM folder, plus the two in `checks/player-saves.json`. Master and tree in the same run. Print: open Terminal ends reaching a third platform; Terminal ends turning past the station that come back at another platform (L2 reuses it); lines whose most trains per hour rises; lines where it falls, by save, line and station. Falls must be none, or each one explained by the overlapping-sets limit.

## Done

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (budget row "Trip figures, sim")
- Typecheck and app unit tests, and 1 game run at a four-platform Terminal showing trains on all four (row "App logic")
- The count, in the report

Builder: Opus for both steps (shader twin in A, quiet capacity errors in B).

## What the player will see

At a Terminal end left on A, trains use every platform the track lets them reach. The platform picture and the lit A platforms list the line on all of them. Such an end with three or four platforms can turn 45 or 60 trains an hour if the track before it carries that. Most existing Terminals have one X and look the same, because the game lays no more than that. More trains run only on lines that were short of turning room.

## Not asked for

- Laying more crossovers; platforms on another piece of a joined station; `end_room` for lines on separate platforms.
- `capacityKinds.reversingCause` says "or 30 at a station with a terminal", but the docs say partway reversals stay at 15 (T-4178). Existing fault, worth a line of its own.

## Not verified

- Nothing was built or run. Trains/h figures are by hand.
- Whether any held save has an open Terminal end reaching a third platform. The count answers it.
- Which WASM read gives a line's most trains per hour for the script.
- A one-way track inside the throat that the player set: today's finder ignores it and so does this one.
