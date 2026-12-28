# T-8126 plan: a stop's station choices follow a new station nearby

**Call made mid-build, 12-28 13:46 (orchestrator, answering t8126's question 1):** Option A, by the way that works today: hand back now with Fate: left: the game look. I resume you at once, and the runner opens a fresh game on your present code, on the port it tells you. Question: "The T-8126 edits, typecheck, stateRows.test.ts, and gates are all green. For the Done game run on :6114, play.mjs reload keeps the pre-edit Vite module cache (fetch /src/workers/clockQueries.ts returns the old file without lineStopPicks), and play.mjs stop/start are disallowed. Can you restart :6114 or allow a way to pick up the app edits in the open game? Option A: you restart :6114 and I run the probe and screenshot. Option B: report done with stateRows.test.ts and skip the live screenshot. I would pick Option A so we verify the UI fix live."

**Call made mid-build, 12-28 13:47 (orchestrator, to t8126):** A fresh game on your present code should now be open, on the port this run gives you. Check first that its clockQueries.ts has lineStopPicks; if not, hand back at once and say so. Then your probe and one screenshot: a line's panel open, a station built near one of its stops, the stop's list showing it without another edit. Report with the picture's full path and Fate: done.

**The check's three fixes, which win over the text below** (notes/T-8126-check.md): (1) `lineStopPicks` goes in
`POLL_READS`, like `lineMarks`. (2) The query answers a `Float64Array`, so `stopPicksOf` converts with
`Array.from(v.subarray(k, k + n), String)`. (3) The test cites `docs/ui-inspectors.md "Stops"`, which is a heading.

Read-only plan, 2026-12-28, against master 8cf8e8382. Nothing was run. [R] = read in the code, [I] = inferred, check it first. App paths are under `trainworld/app/src/`, Rust paths under `trainworld/sim/src/track/`.

## Say first
- **The fix isn't in the stamp.** The choices leave the line's stored row, and the open line panel asks for them, as it already asks for flat junction marks (`lineMarks`). No new lines are stamped, and each edit does less work than today. No change in `sim/`.
- **Launch after t8160 is on master.** It edits lines next to these in `LineInspector.tsx` and `types.ts`. It is in the round landing now.
- No goal gets less true, no refusal is added, no track rule row is added or removed.

## Cause, from the click to the list
What goes stale is the small track picture after a stop's name in the line panel, and the list it opens ("which station does each direction stop at").
1. A line has a middle stop whose platform serves one direction only. The player builds a station close by, on track this line doesn't run on, so it joins the stop's complex and could serve the other direction.
2. The sim's answer is right at once: `Network::stop_ways` (`perdir.rs`) works the choices out from the complex every time it is asked. [R]
3. The app doesn't ask again. `StateRows.begin` (`workers/stateRows.ts`) reads a line's `readHeavy` parts again only for lines in `take_changed_lines`. That list leaves this line out, for one of two reasons [R]:
   - `lines_touched` (`world/history.rs`) names lines on touched track or stopping at a touched station. The new station is neither.
   - If a settle notes the line anyway, `line_stamp` (`wasm/touched.rs`) comes out the same and the line is dropped. The stamp holds every read in `readHeavy` but `line_stop_picks`.
4. So the row keeps its old `stopPicks` until something else in the line's row changes.

The first look (startable-1228, item 3) is right that the stamp lacks the choices. Its fix, marking lines within reach of the station, covers only part of it: see below.

**Goes stale the same way, all in this one field:** the nearby station is moved or removed; its track or platforms start or stop serving that direction; two stations are linked or separated; a station building joins them. [R for what `stop_ways` reads, I for each player action]

**Doesn't go stale [R]:**
- "+ passed stations": only stations on the line's own track count, and a station placed there recuts that piece, which names the line.
- Half dots, one-way stops, visits, run rows, waypoints: they read the line's own stops and track, and the stamp has them.
- Transfers beside a stop: from the stations' own rows, whose complex the sim lists when it moves (`take_flag_changes`).
- Related lines, junction marks, platform pictures: asked again at each world version.

## Model
**Invariant: a line's row holds only what the line's own stops, track and service decide. What the stations around it decide is asked for by the panel that shows it.** The comment on `line_stamp` ("everything the clock worker reads of its row") is then true again.

One reader exists: `LineInspector.tsx#stopRow`. So the field needs no place in every line's row.

Why nothing simpler works:
- **Choices in the stamp:** tried in T-8116, up to +327% edit work on 73 of 93 steps of the big save.
- **Marking lines near the new station:** needs the complexes before and after each edit, a pass over every line's stops, a case for each kind of edit above, and a way past the stamp, which would still drop the line.

## Work, by count
One `stop_ways` call on a line with such a stop makes one pass over every station of the save (`Network::complexes`).

| | Lines stamped because of one new station | Station passes per edit |
|---|---|---|
| Today | 0 (that is the bug) | one per line read again that has such a stop, panel open or not |
| This plan | 0 | 0; and 1 at each new world version while a rail line's panel is open |
| Choices in the stamp | 0 | one more per noted line, up to the save's 336 lines on the big save |
| Marking lines nearby | the lines stopping in that complex | one or two for the complexes, plus today's |

No whole-save work is added to an edit or a preview. How much today's reads cost on the big save isn't measured; the plan only removes them.

## Places that change
1. `workers/protocolEdits.ts`, the query list: new `lineStopPicks` with the line, beside `lineMarks`.
2. `workers/clockQueries.ts#QUERY_HANDLERS`: it answers with `line_stop_picks`.
   - Leave it out of `POLL_READS` in `clockClient.ts`. Those wait behind the panel's slower questions; this one is asked only when the network changes, and the picture should follow the click.
3. `ui/inspector/StopChip.tsx`: takes the `StopPicks` type and the unpacking function (`stopPicksOf`, now in `clockSnapshot.ts`), as it is their only user.
4. `ui/inspector/LineInspector.tsx#RailLineInspector`: asks with `useClockQuery` on the line and the world version, beside `marks`, and not for a line with Exact stops, whose list has no such picture.
   - The answer keeps the line and the stop list it was asked for. `stopRow` shows a row's picture only where that line and the station at that index are still the same. Otherwise, after a stop is added or taken out, the old answer sits on the wrong stop until the new one comes.
   - The last answer stays while the next is awaited (no `reset`), so the picture doesn't blink at each edit.
5. The stored field goes: see Deletes.
6. `docs/ui-inspectors.md`, "The track chip": it is asked for by the open panel (`lineStopPicks`), not kept in the line's row.

## Readers (grep over app/src, checks, tools, sim/src)
| What | Where | Owner after |
|---|---|---|
| `stopPicks` in the row | stateRowsParts.ts:144, :322, :709; protocolState.ts:384; clockSnapshot.ts:599; types.ts:376 | none, deleted |
| `stopPicks` shown | LineInspector.tsx:775 | the query's answer |
| `stopPicksOf` | clockSnapshot.ts:35, :599 | StopChip.tsx |
| `StopPicks` type | types.ts:296; clockSnapshot.ts:8, :35-36; StopChip.tsx:8, :16, :39, :42, :59 | StopChip.tsx |
| `line_stop_picks` in the sim | stopchip.rs:11; edit_fuzz.rs:540; runs_tests.rs:714; perdir_tests.rs:28; stand_in_tests.rs:112 | unchanged |

## Deletes
`stopPicks` in `Heavy`, in the line's row, in `ClockLine` and in `LineStats`; `stopPicksOf` and its import in `clockSnapshot.ts`; `StopPicks` in `types.ts`. No old path stays.

## What the player will see
With a line's panel open, a station built, moved or removed beside one of its stops changes the picture after that stop's name, and the choices it opens, right after the click. When a panel is first opened the picture comes a moment after the stop's name, as the flat junction marks do. No text changes. Changelog: none (rare and small).

**Not asked for:** nothing.

## Stops and waypoints
Only stops need it. A waypoint is a point on a track, with no platform and no station to choose, and its list (`line_vias`) comes from the line's own record, which the stamp has.

## With T-7911 (platforms)
- **Landing 1:** no file in common. None of its six landings lists a file of this plan.
- **Landings 3 to 6:** the fix holds. They change what a stop stores and which platforms are lit at a line's ends; these choices are for stops between the ends (`stop_ways` skips the first and last). The panel asks the sim afresh at each version, so whatever those landings change is in the next answer.
- None of them fixes T-8126 by itself: `stopPicks` would still sit in the row.
- **For whoever builds landing 3:** `wasm/stopchip.rs#set_stop_pick` writes out a whole `RunStop`, so it needs the new `lit` field. That file isn't in landing 3's list. T-8055 changes the same file.

## The test (fails today [I])
Added to `workers/stateRows.test.ts`, which already runs the real sim; its comment cites docs/ui-inspectors.md "The track chip". Copy the scene from `t3348_one_track_pair_on_double_stops_both_ways` (`wasm/perdir_tests.rs`), with one change: the second station goes on a double track of its own.
- Its own model: a double track with a station at each end and, between them, a station with a platform on one track only (`set_station_one`); a line through the three; a second double about 80 units beside the first, with no station yet. Read the rows once.
- Build a station on the second double, level with the middle stop. Read the rows again.
- It must show: the sim's `line_stop_picks` for the line changed (so the scene is the right one), and the line's kept row equals the row a new `StateRows` reads whole. Today the second part should fail: the kept row lacks the new station.
- Not beside the first station on the line's own double: that recuts the line's track, so its row may be read again anyway.

## Done
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/workers/stateRows.test.ts`, once before the change (fails) and once after
- One game run (`play.mjs`, a new game): the same scene drawn, the line's panel open, the second station built; one screenshot with the picture there and its list open.
- `node trainworld/checks/gates.mjs --change fix`
- No sim change, so no Rust tests. No standing check added, no benchmark.

**Stop rule:** stop and report if
- the new test passes on master in two tries at the scene: give the scene and which part of the line's row moved;
- the kept and whole rows still differ after the change, in a field other than `stopPicks`: name the field, that is another bug;
- the build passes 45 minutes.

## Production files
- trainworld/app/src/workers/protocolEdits.ts#ToClock
- trainworld/app/src/workers/clockQueries.ts#QUERY_HANDLERS
- trainworld/app/src/workers/clockSnapshot.ts#stopPicksOf
- trainworld/app/src/workers/protocolState.ts#ClockLine
- trainworld/app/src/workers/stateRowsParts.ts#Heavy#lineRowOf#readHeavy
- trainworld/app/src/game/types.ts#StopPicks#LineStats
- trainworld/app/src/ui/inspector/StopChip.tsx#stopPicksOf
- trainworld/app/src/ui/inspector/LineInspector.tsx#RailLineInspector
- trainworld/app/src/workers/stateRows.test.ts#*
- trainworld/docs/ui-inspectors.md

**Trees with changes in these files** (`git diff` against each tree's start, 12-28):
- t8160: `types.ts`, `LineInspector.tsx`, `protocolEdits.ts`, `ui-inspectors.md`. Next to these lines: land it first.
- t7883b: `LineInspector.tsx`, four lines elsewhere (imports, train types, the Exact stops button).
- t8055: `protocolEdits.ts`, `protocolState.ts`, elsewhere.
- t7763, t8140: `clockQueries.ts`, `protocolEdits.ts`. A new query may land on a neighbouring line: keep both.
- t8161: none.

## Estimate
30 to 35 minutes, one landing: about 40 lines moved or changed, the rest is the test scene and the game run. This is by size; `landings.jsonl` keeps no minutes to compare with. Builder: Gemini Neon, or Sonnet, since the pattern to copy (`lineMarks`) is there.

VERDICT: simplest
edit time: less than today
derived state: one stored copy fewer, none new
visible: the picture and its list follow a nearby station at once
goals: none touched
gaps: none known
