# T-8579 plan: smaller faults from the 0.6 release review

**Approved while landing B was built (orchestrator, 2026-12-31):** item 18, the Delete key on a selected lone station does nothing, in 0.5.2.1 too: `inComplexView` (app/src/game/complexView.ts) wants more than one member, and StationInspector.tsx drops its own check. The bus sentence says "near", since the new stop can be about 200 m away. Changed expected result: `one_refused_piece_does_not_leave_the_rest_ramping_at_every_node` counts 3 `tw.dry` calls, was 4, since the price step goes through `service_trial`, once per question.

**Plan check 12-31: PASS WITH FIXES (T-8579-check.md). These calls stand above the text below (orch14):**
- **Item 7 is not built** (cars bought in a hover asks the clock worker on every hover): closed for now.
- Item 5: clamp the direction to the runs on offer (`runs.includes(pick) ? pick : runs[0]`), so a line that becomes a one-way loop never shows an empty table.
- Item 14: shift by whole turns (`x + 360 * Math.round((mid - x) / 360)` in demandWorkerTravel.ts, `p.x + Math.round((x0 + x1) / 2 - p.x)` in travelTime.ts); no scene for Fiji in test-scenes.md: `?new=1`, jump to Fiji, stop after 2 runs.
- Item 12's sentence waits for Anita (a-2026-12-31-44): build it with "{line} will stop on the street at {station}." as a new key, easy to change.
- Landing A (app) and B (Rust) are for 0.6, each in its own tree.


Planned 2026-12-31 by reading master (app and sim last changed at ffc7827b7). Nothing was run. The items are numbered as in
`notes/release-review-0.6.md` "Can wait". Two landings: A is app only, B is Rust. They share no file and can go in either order.

## The model

**One invariant: a question, a price or a list is worked out by the same code, from the same stored thing, as the action it speaks for.**
Items 5, 7, 8, 11, 12 and 17a break it by keeping a second, shorter version beside the right one. Each fix drops the shorter version
and uses the one already there. Items 4 and 17c are one fault (a cancelled drag counts as a drop). Items 10, 14 and 17b are plain
slips in one expression each. There is no single change that settles more of them: they sit in separate files with no shared caller.
No new mechanism, control, setting or message.

## Decisions

| Item | Decision |
|---|---|
| 4 Schedule chart drag on a phone, and 17c a cancelled drag still moves the train | Fix, one change (A) |
| 5 One-way loop offers the other direction | Fix (A) |
| 7 Metro/Train/High speed hover counts today's trains | Fix (A) |
| 8 Rebuild price leaves out trains | Fix (B) |
| 9 Rebuilding only a planned track beside built track | Close |
| 10 Two-way loop with a waypoint | Fix (B) |
| 11 Picked Terminal platforms on a line with no route | Fix (B) |
| 12 Bus lines not named before a station goes | Fix (B) |
| 14 Travel time map across 180 degrees | Fix (A) |
| 15 Old trip figures flash on first opening | Close |
| 17a Planned cable car station's upkeep hover | Fix (A) |
| 17b "This trip" at 6% for very slow trips | Fix (A) |

**Why 9 closes.** It needs one planned track picked alone (Shift+click) beside a built one, and its type changed. The change is free.
What is lost is Undo, because every rebuild is final; keeping it would need a second history path in `rebuild_pieces` for this case
alone. The longer ramp is not a slip: the tracks of one piece share one height profile, so high speed track needs its gentler ramp
for all of them.

**Why 15 closes.** 0.5.2.1 stored the figures under a key 0.6 no longer makes, so they show once, on a save's first opening in 0.6,
until the new ones are in. No figure stays wrong. Most saves will have been opened before this lands.

## Landing A: app

1. **4 and 17c.** `MareyChart.tsx` `MareyBody`. Cause: the chart scrolls by touch (`touch-action: pan-x pan-y` on `.tt-chart`), so the
   browser takes a finger's drag as a scroll and sends pointercancel, and the canvas treats a cancel as a drop. By reading, a scroll
   that starts on a train can move that train. Change: `onDown` starts no drag for a touch pointer, as `TrainTable`'s `onDown`
   already does. A cancel ends the drag with no drop and no pick. On a phone a tap still picks a train, and the arrows above the picked
   train move it. `ui/tip.ts` stays as it is.
2. **5.** `TrainTable.tsx` `TrainTable`. The direction choice always offers both. With no other lines in the table, offer the directions
   `dailyRuns` (`schedule.tsx`) gives, which is one for a one-way loop. With one direction there is no choice to show. A group's table keeps both.
3. **7.** `LineInspector.tsx` `TrainType`. Cause: `buys` multiplies today's train count by the cars added per train. Replace it
   with the existing clock question `lineTypesCars` for the option under the pointer, which runs the same batch as the click. Ask
   only for the hovered option, through `useClockQuery`; the hover fills in when the answer lands. `ModeIcons` (`widgets.tsx`) gets an
   optional callback for the option hovered. Keep today's guards: money known, own vehicles, has stations. No price shows until the answer
   is in, and none if the question fails.
4. **14.** `demandWorkerTravel.ts` `travelArea` compares cell longitudes (-180 to 180) with a box that can run past 180. Shift each
   cell by whole turns to the box's middle before comparing, and send the shifted value. `map/travelTime.ts` `picture`: the lookup by
   point shifts the same way. `lonGap` and `lonHome` in `game/frame.ts` are the existing helpers; use one if it fits.
5. **17a.** `trackPrice.ts` `stationUpkeepLine`: for a cable car station use the sentence the station panel already shows.
6. **17b.** `EffectiveTimeSheet.tsx` `ShareCurve`: the dot stays at the chart's right edge, its height comes from the trip's own ratio
   and not from the edge's.

## Landing B: Rust

1. **8.** `wasm/rebuild.rs` `rebuild_quote`. Cause: trains are priced only when the rebuild rewrites a line, while `rebuild_pieces` always
   charges for them. Always take the `service_trial` path and always add `trains_to_buy`; the branch on lines goes. `trial_check` has other users and stays.
2. **10.** `circuit.rs` `other_lap_first`. The stored laps leave out each lap's first stop, and `Circuit::of` expects whole laps. Build
   them with `laps_with` from the runs and waypoints, swap, then `Circuit::of`, as `filter_map` does. Stops and waypoints both go through it.
3. **11.** `world/remap.rs` `TrackRemap::touches`, the Join case: a stop counts when it names a side or has picked platforms.
   `stop()` already renames both.
4. **12.** `wasm/links.rs` `removal_rows`: a bus line's stations come from its route's stops (`bus_stops` in `wasm/bus.rs` shows where), since
   `line_stops` is empty for it. Ferries and trains as now. `game/remove.ts` needs no change.

## Readers

| Thing | Owner | Read at |
|---|---|---|
| `Circuit::other_lap_first` | circuit.rs:409 | wasm/lines.rs:1379 only |
| `TrackRemap::touches` | world/remap.rs:391 | world/remap.rs:447 (`carry_lines`) only |
| `rebuild_quote` | wasm/rebuild.rs:1303 | app/src/game/rebuild.ts, through the clock; tests in rebuild_tests.rs, edit_table_tests.rs, bridge_tests.rs |
| `lineTypesCars` | app/src/workers/clockQueries.ts:92 | ui/ToolNotes.tsx:345; new: LineInspector.tsx `TrainType` |
| `stationUpkeepLine` | ui/trackPrice.ts | ui/Blueprint.tsx:217 only |
| `removal_rows` | wasm/links.rs | `pick_report` and links.rs:746, 748, 786 |

`carsAs` stays: `LineInspector.tsx` uses it in one more place.

## Deletes

- `buys` in `TrainType`.
- The branch on lines in `rebuild_quote`, with the call to `trial_check` there.

## Edit time and derived state

- No edit does more work, except 11: a join now also carries lines with picked platforms at the joined stations, which it should
  have done. `touches` already reads those stops; the test on each is one comparison.
- 8 adds one service trial to a question, the same trial the click makes. A newer question calls it off.
- 7 adds one trial per hovered option, none when the panel opens. The clock's queue is shared with edits, so it must not ask for
  all options at once.
- 12 reads one line's stops, only for the question before deleting.
- Derived state: none added.

## What the player will see

- On a phone, scrolling the schedule chart never moves a train.
- A one-way loop's Exact timetable has no direction choice.
- The Metro/Train/High speed hover shows the cars the change will really buy.
- The rebuild price includes the trains a slower line needs.
- The question before deleting a station names the bus lines that stop there.
- The travel time map covers both sides of 180 degrees (Fiji).
- A planned cable car station's upkeep hover gives the cable car price.
- A very slow trip's dot sits at the bottom of the share chart.
- Loops with waypoints and lines waiting for track keep their shape and platforms after an edit.

Controls: none new. Strings: none new or changed. Reused in a new place: `stationInspector.cableUpkeepRiders` ("Cable car stations cost
{price} per day and {rider} each time a rider boards or disembarks.") and `remove.lineEffect` ("{line} will lose its stop at
{stations}."), now for bus lines too.

## To ask Anita

- When a station goes, a bus line keeps stopping there, at a stop on the street. Is "Bus 1 will lose its stop at Central." right for
  that, or should it say "Bus 1 will stop on the street at Central."? The plan builds the first, which exists already.

## Landing A's files (tree t8579a)

Landing A:
- `trainworld/app/src/ui/inspector/MareyChart.tsx#MareyBody`
- `trainworld/app/src/ui/inspector/TrainTable.tsx#TrainTable`
- `trainworld/app/src/workers/demandWorkerTravel.ts#travelArea`
- `trainworld/app/src/map/travelTime.ts#picture`
- `trainworld/app/src/ui/trackPrice.ts#stationUpkeepLine`
- `trainworld/app/src/ui/EffectiveTimeSheet.tsx#ShareCurve`

## Production files

- `trainworld/sim/src/track/wasm/rebuild.rs#rebuild_quote`
- `trainworld/sim/src/track/circuit.rs#other_lap_first`
- `trainworld/sim/src/track/world/remap.rs#touches`
- `trainworld/sim/src/track/wasm/links.rs#removal_rows`
- `trainworld/sim/src/track/wasm/rebuild_tests.rs#t5603_a_rebuild_under_a_platform_pays_for_the_piece_rebuilt`
- `trainworld/sim/src/track/wasm/vias_tests.rs`
- `trainworld/sim/src/track/wasm/service.rs#bus_line_at_station_counted_and_listed`

Docs: none, no rule changes. Changelog: one raw item each for 4, 8 and 12.

## Checks

- **A** (app logic): typecheck and one game run in Fiji with the travel time map on, showing both sides of 180 degrees filled. In the same
  run, hover Metro on a line and compare the cars with the count bought after the click.
- **B** (sim): `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, since 10 and 11 can move routes. Each case extends an existing test:
  - 8: `t5603_a_rebuild_under_a_platform_pays_for_the_piece_rebuilt` in `rebuild_tests.rs` rebuilds high speed track as ordinary under a line and
    already buys trains. Today it takes them off what was paid before comparing with the quote. **Approved changes to its expected results:** the
    quote is the piece's own price plus `last_train_charge`, and equals the whole amount paid. The train charge is above 0 in at
    least one of its two cases; if not, set the line to a headway that needs more trains.
  - 10: the letters table in `vias_tests.rs`. Turned round twice, a loop with a waypoint is the line it was; turned once, its laps
    are swapped and the waypoint is in its own gap.
  - 11: a test beside `touches` in `world/remap.rs`, the scene copied from `a_line_laid_before_its_track_joins_has_new_ends` in `plats_tests.rs` (T-8583 holds that file: leave it alone). With platforms picked at a Terminal before the track there is
    joined, the picked platforms are the same ones after it.
  - 12: `bus_line_at_station_counted_and_listed` in `service.rs`. The removal question names the bus line.
- Stop rule: if an existing expected result changes, compare with master and report it, as CLAUDE.md says.
- Track rules: 0 rows added, 0 removed. Goals: none made less true; no new refusal.

## Estimate

A 85 minutes, B 85 minutes, 170 minutes of one agent. Builder: Sonnet for A, Gemini Neon for B.

VERDICT: simplest
