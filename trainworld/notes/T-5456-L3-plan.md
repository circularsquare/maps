# T-5456 L3 plan: end loops run both ways

**Settled 12-15 mid-build (orchestrator 11, T-6544):** terminalBays.ts's terminalEnds includes balloons (end loops)
only, reading the same-run arrival and departure rows and next trip as service.after does; loop joins the clockBays
cache key; circles stay excluded.

Read only, 2026-12-14, against master 694901340. No build, test or game was run; saves were read with a small script. Sim paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.
An **end loop** is a stem with a loop at its far end (`LoopKind::Balloon` in code). Two landings: this one makes both laps run and settles old saves; **L3b** (notes/T-5456-L3b-plan.md) spaces the two
laps half a headway apart on the stem and tells riders. Together they are about 185 minutes, over one run.

Her words, 12-14, on two-way end loops: "ok cool"; on saves: "yes two way end loops coming back doesnt have to restore 0.5 saves. oh well. we do def want to restore 0.4 saves."

## Goals
1. An end loop set to Both ways runs two laps, one each way around the loop, as a circle does.
2. **An end loop set to Both ways in a 0.4 save comes back both ways.** If its second lap can't be laid on the converted track, the line keeps running One way and the player is told. It never loads stopped.
3. End loops in 0.5 saves load as One way and run exactly as they did.

## Simplest model and invariant
> **A loop runs once if, and only if, it is set to One way. An end loop is a loop like any other: both ways it stores run 1 as its second lap.**

Today `line_runs_once` is "one way, or an end loop". Taking out the second half is the whole rule; the rest is the places that took it for granted. The setting is already stored (`one_way`), lap 1 already has a place
(run 1), and circles already use both. **Nothing simpler works:** one lap whose trains take turns going each way is trips in turn, which she turned down, and two lines shown as one needs the variants.

**Which platform:** each lap has its own arriving stop at the first station, as each lap of an exact circle has now (R71). Both arrive by the same side, so there is one A bubble there (L2) and a click on it sets both.

## Saves
- **Save level 41 and below (0.4.x; 0.4.7.4 writes 41):** the setting is kept. The app already calls this level `LEGACY_04_LEVEL`.
- **Levels 42 up to this landing's new level (0.5):** every end loop is set to One way as it loads, after its kind is known (`net/derive.rs` fills the kind for levels under 78) and before anything looks for a second lap. The
  flag there can say both ways without the player having chosen it, and those lines have only ever run once.
- **From the new level on:** the flag counts.
- Pasted clips follow the same rule by the level they were copied at.

**When the second lap fails on a 0.4 save.** The order is today's for circles (R76):
1. The load looks for a second lap on the track as converted. 2. If there is none, the one-time mend tries again and may lay crossovers for free. 3. If that fails, `one_way_old_rings` sets the line to One way **and keeps
the lap it was saved with**, without routing it again, so it runs as 0.5 runs it today. Only if that saved lap itself fails is it routed again One way.
4. The line is counted in the note shown after the update, "{count} loop now runs one way", which exists (`toolNotes.changesOneWay`). No new string.

So this step can't stop a line that would run without it. Today `close_way` skips end loops (`d.balloon()`); that test goes, and step 3's "keep the saved lap" is new and also better for circles.

**Real save for the test: there is one.** I read every save on this machine (about 490 files, 0.4 and 0.5). Of the level 41 saves, exactly one has an end loop set to Both ways:
`C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t6243\fetched\trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save`, line **ITX Maeum-Pyeongtaek**: from Hongseong a short stem, then a long loop
through Cheonan, Pyeongtaek and Anjung, 11 stops, 2 trains. Every piece of it is double track, so the second lap should be there. It is a large save (559 stations), so its test is run by hand, like the other real-save tests.

**Real city starts change too.** London (two Southeastern and two South Western lines), Fukuoka (3 lines) and Osaka (the Port Liner) start with end loops set to both ways. Those files carry no level, so a new game there gets
two-way loops, as it does in 0.4. That is right, and the orchestrator should expect it in a figure diff on those cities.

## What the player will see
- Click an end loop line, set Direction to **Both ways**: half the trains go around the loop each way. Each station on the loop gets trains both ways, so a rider near the end of the loop no longer rides all the way around.
  The train count moves by 2, as on a circle. Today the switch is greyed out or does nothing.
- Games from 0.4 with a two-way end loop get it back. Games from 0.5 look the same; the switch reads One way.
- A line with a loop at each end can be set to Both ways, as now.
- If the loop's track only goes around one way, Both ways shows today's message for circles, "This loop's track only goes around one way. Set the line to One way to run it."
- New end loops start Both ways, falling back to One way only when the existing track allows just one lap (her 12-15).
- Until L3b lands, both laps leave the first station together, as on 0.4.

Changelog: "lines that end in a loop can run both ways around it again"; `--note` that it supersedes T-5667's one way rule. No new strings. One goes: `lineInspector.oneWayTrack`, "Part of this loop's track runs one way".

## Changes, sim
1. **`net/cycle.rs`**: `line_runs_once` drops the end loop half. `apply_runs` keeps a return for end loops and fills lap 1's first stop too. In `route_cycle_search`, search for both laps whenever the line is set to Both ways, including when the first lap turns at the end.
2. **`net/paths.rs` `runs_once`**: the same rule for a stored line. **`net/edit.rs` `set_line`**: empties run 1 and the return only for a loop that runs once. **`net/validate.rs`** `turn_count`: both laps of an end loop.
3. **`perdir.rs` `keep_backs`**: drop the block that clears an end loop's return at load. (New: not in the design's or the check's list.)
4. **`runs.rs` `share_ends`**: each lap's closing and first stops are one stop, for lap 1 as for lap 0.
5. **`wasm/lines.rs`**: `set_line_one_way` treats end loops as circles; `close_way` no longer skips them. `line_one_way_by_track` goes.
6. **`wasm/crossovers.rs` `terminal_alt_ends`**: an end loop's second platform for each lap, not lap 0 alone. **`wasm/platforms.rs` `end_twin`, `plan_click`**, **`wasm/turns.rs`**, **`wasm/vias.rs` `via_slot`**: the one-lap case follows One way, not the kind.
7. **`world/load.rs`, `save/decode.rs`**: the load rule, by a flag set from the level as `balloons_old` is. **`wasm/mend.rs` `one_way_old_rings`**: step 3 above.
8. **`sim/save-levels/T-<id>.level`**: no new block; the end loop's One way flag and run 1 count from here.

## Changes, app
1. **`map/terminalBays.ts` `nextOf`**: on a loop a train's next trip is on the same run. Today it looks on the other one, so a loop's platform frees at the wrong moment. Take it after T-6201, which edits this file.
2. **`ui/inspector/LineInspector.tsx` `LoopDirection`**: no greyed state. `RoundTrip`'s turnaround for two laps: check it against a two-way circle's split.
3. `oneWayByTrack` goes from the line's row and everything that reads it.

## Places that take an end loop to run once, from a search
| Place | Change |
|---|---|
| net/cycle.rs:45, 61, 103, 205-228; net/paths.rs:170, 211, 219, 264-272; net/edit.rs:384; perdir.rs:658, 679, 688, 734 | follow the rule, or edit above |
| net/validate.rs:42, 438, 565, 749, 828; net/corridor.rs:459 | :828 edited; :749 reads each lap's own arrival already; others follow |
| runs.rs:263, 759, 771, 1079, 1137, 1165 | :1079 edited; the rest are right for each lap or follow |
| vias.rs:258, 281, 335; passing.rs:370; save/migrate_runs.rs:175; service/build.rs:429; world/ops.rs:636; world/load.rs:68, 313, 357 | follow |
| wasm/lines.rs:33, 935-936, 1429; wasm/mend.rs:339 (fixtures); wasm/onetrack.rs:219, 266 | edited above, or follow |
| wasm/crossovers.rs:1787-1818; wasm/platforms.rs:175, 407, 999, 1032, 1182, 1299; wasm/turns.rs:617; wasm/vias.rs:230 | edited above; platforms.rs:175 and 1299 only need both laps read |
| wasm/snapshot.rs:364, 451; wasm/polylines.rs:670; world/impact.rs:85, 270, 304, 320 | follow, or already per lap |
| wasm/route_search.rs:35, 45, 103, 140 | use close_way on the first turn and preserve direction on the second. Compare mean lap time for loop offers |
| service.rs `paired`, `live_runs`; capacity.rs; boarding.rs; spacing.rs; demand's line rows | read `one_way` only, right as on circles |
| app: terminalBays.ts:388; LineInspector.tsx:198-228; schedule.tsx:629; turnedLine.ts:15; networkLines.ts:1050 | first two edited; check the next two with two laps; the last loses `oneWayByTrack` |

Owner of the rule: `net/cycle.rs` `line_runs_once`.

## Deletes
- `TrackApi::line_one_way_by_track` (wasm/lines.rs) and its readers: wasm/touched.rs:104, bin/edit_fuzz.rs:512, loop_way_tests.rs:83, vias_tests.rs.
- `oneWayByTrack`: game/types.ts:364, map/networkLines.ts:1050, workers/clockSnapshot.ts:566, protocolState.ts:391, stateRows.ts, stateRowsParts.ts, LineInspector.tsx. One column of the line row goes.
- `lineInspector.oneWayTrack` in every language.
- The end loop block in `keep_backs`, and the end loop test in `close_way`.

## Not asked for
Nothing new to ask. Decided, to tell her: new end loops follow R62 (her 12-15); 0.4 saves get back what was set; 0.5 saves load One way.

## Edit time and derived state
A two-way end loop costs a second lap's search per edit, as on 0.4 and as circles do. No scan is added. The load rule is one pass over lines. Derived state: none.

## Tests
From `scenes::teardrop_tail` and `teardrop` with another shape.
1. `wasm/balloon_tests.rs`: `t5667_both_ways_balloon_stores_no_lap1_and_runs_once` is replaced: set Both ways, the line stores two laps, they go opposite ways around the loop, both use the stem, both turn at the first station, and I1 and I2 hold. A new end loop starts Both ways on two-way track.
2. The first station's turning room holds both laps at a full turn each (L1's second fault).
3. Loop track one way only: Both ways shows `NoLapBack` and keeps its setting (E26), and One way runs again.
4. **0.4 save, small:** test 1's line loaded at level 41 comes back with both laps, running, with its trains.
5. **0.4 save whose loop track only goes one way**, at level 41: loads One way, running on its saved lap, listed in `load_changes` as kind 3, and `load_stopped` is empty.
6. **0.5 save**, the same bytes at the level before this one: One way, the same path, trains and round trip as master. At the new level: both ways.
7. **The real one**, run by hand, in `wasm/mend_tests.rs`: the Korea save's ITX Maeum-Pyeongtaek line (found by its kind and first station) loads running, both ways, each lap serving its 11 stops, and isn't in the note. Print what it does if not.
8. A line with a loop at each end (`barbell`, `wasm/stop_pass_tests.rs`) set to Both ways runs two laps. Today no test does this.
9. Existing circle tests pass unchanged.

## Done command
`python trainworld/tools/agent_cargo.py test --full`, test 7 by its name with `--ignored`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, one game run setting an end loop to Both ways, and the save checks. The NYC diff should be
identical: no line there is a loop.

## Production files
```
trainworld/sim/src/track/net/cycle.rs#line_runs_once#apply_runs#route_cycle_search,trainworld/sim/src/track/net/paths.rs#runs_once,trainworld/sim/src/track/net/edit.rs#set_line,trainworld/sim/src/track/net/validate.rs#turn_count,trainworld/sim/src/track/perdir.rs#keep_backs,trainworld/sim/src/track/runs.rs#share_ends
trainworld/sim/src/track/wasm/lines.rs#close_way#set_line_one_way#line_one_way_by_track,trainworld/sim/src/track/wasm/mend.rs#one_way_old_rings,trainworld/sim/src/track/wasm/crossovers.rs#terminal_alt_ends,trainworld/sim/src/track/wasm/platforms.rs#end_twin#plan_click,trainworld/sim/src/track/wasm/turns.rs#*,trainworld/sim/src/track/wasm/vias.rs#via_slot,trainworld/sim/src/track/wasm/touched.rs#*
trainworld/sim/src/track/world/load.rs#reload_with,trainworld/sim/src/track/net/derive.rs#derive,trainworld/sim/src/track/save/decode.rs#decode_read_at,trainworld/sim/src/track/save.rs#*
trainworld/app/src/map/terminalBays.ts#assignBays,trainworld/app/src/ui/inspector/LineInspector.tsx#LoopDirection#RoundTrip,trainworld/app/src/map/networkLines.ts#*,trainworld/app/src/game/types.ts#LineStats,trainworld/app/src/workers/clockSnapshot.ts#statsOf,trainworld/app/src/workers/protocolState.ts#*,trainworld/app/src/workers/stateRows.ts#*,trainworld/app/src/workers/stateRowsParts.ts#*
```
Docs: `docs/track-rules.md` (E9 becomes "a loop set One way runs one lap"; R76 and E26 say loop, not ring; D3), `docs/track-and-service.md`, `docs/ui-inspectors.md` (Direction), the wiki page on loops, `docs/test-scenes.md` (the Korea row: this line), `changelog/next.json`
by its tool.

## In flight
| Task | Meets this in | Order |
|---|---|---|
| L1 | a full turn per lap | first |
| L2 | `runs.rs` `share_ends`, `wasm/platforms.rs` `plan_click` | first |
| T-6501 | `world/load.rs`, `wasm/mend.rs` | first |
| T-6515, T-6462 | `wasm/lines.rs`, `wasm/touched.rs`, `LineInspector.tsx` | first |
| T-6201 | `terminalBays.ts`, `networkLines.ts`, `protocolState.ts` | first |
| T-6537 | `terminal_alt_ends`, `balloon_tests.rs`, `clockSnapshot.ts`, `stateRowsParts.ts`, `LineInspector.tsx` `RoundTrip` | not side by side; T-6537 first, it is planned and she reported it |
| T-6486 | `runs.rs`, opening a loop | one at a time |

## Estimate and builder
**About 115 minutes, Gemini Neon:** the rule and its places 45, load and mend 25, app and deletes 15, tests, the Korea save, WASM and docs 30. Near task: T-5667, the same places the other way (297 added, 238 removed). If it runs over,
the `oneWayByTrack` delete comes out as its own 15 minutes.

**Least sure of:** that the Korea line's second lap really routes after its old passing tracks are laid: read, not run. And that no other place takes an end loop to run once. The design missed eight, the check found them, and I
found one more now (`keep_backs`).

VERDICT: simplest
