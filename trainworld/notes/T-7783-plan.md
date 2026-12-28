# T-7783 plan: one message adds, drops or moves a stop or waypoint

**Decided 12-28 09:45 (orchestrator), after the check (notes/T-7783-check.md, pass with fixes):** build it, A and B as two landings, A first. The check's fixes under "gaps" go into the plan before the build. Question 1: yes, a loop's x does what the map's click does; R35 already says so, and the one-way ring of section 6 is mended before B. Question 2 (D4 for stops with a waypoint in the gap): yes, as a task of its own, later. A builds on T-8106 landing A, T-8115 and T-8055.

Read at `e9cb87ac` (tw/stack20-2 merged into the cloud branch; both sim suites pass there: 1437 and 1773, 0 failed). Line counts are from
reading. One thing was run: a throwaway comparison of the two ways a loop's stop is taken off today (section 6).
"What the app does" below is from reading, except where it says it was run.

**In short**
- Every stop and waypoint of a line gets one number, its place in the circle. One message, `linePlace`, takes a place off, puts one in, or
  moves one. Six messages go: `dropExactStop`, `addExactStopAfter`, `lineVia`, `dropVia`, `moveVia`, and `dropStop` by index.
- Two landings: **A** the message (85 min), **B** a whole station off, and the stop removal guard (50 min). A is worth having without B.
- About 295 lines out, 165 in, tests not counted.
- Players would notice little: 4 small changes in A, 3 in B, all named in section 5. B's loop changes need a yes (question 1).

## 1. What is sent today

| Act | From | Message | Sim | Answers |
|---|---|---|---|---|
| Station on or off | map, plain click | `toggleStop` | `toggle_stop` | hover `click_path`; tag at the station |
| Several at once | worker, folds quick clicks | `toggleStops` | `toggle_stops` | none |
| One way | map, Shift click | `oneWayStop` | `one_way_stop` | no hover answer |
| Platform on, off, moved | map, platform circle | `platformStop` | `platform_stop` | hover `platform_reach_at` |
| Stop off, one visit | map, circle with several numbers; exact list's × | `dropExactStop {run, index}` | `remove_exact_stop` | hover `drop_stop_path`; "dropStop" text |
| Stop off, whole station | line panel's dot and ×, group view | `dropStop {index}` | `drop_stop` | no hover; "dropStop" text |
| Stop off a loop | line panel's × | `setStops {list}` | `set_stops` | no hover; can be refused |
| Stop after a row | the row's + | `addExactStopAfter {run, after, insert, station, side, place}` | `add_exact_stop_after` | no hover answer (T-8115: too slow) |
| Waypoint, free | map, Shift click or the touch button | `lineVia {edge, slot, at}` | `add_line_via` | hover `via_path`; tag at the track |
| Waypoint after a row | the row's waypoint button | `lineVia {.., run, after, from, to, insert}` | `add_line_via_at` | no hover answer |
| Waypoint off | map dot, both lists' × | `dropVia {index}` | `drop_line_via` | hover `drop_via_path` |
| Waypoint moved | map, drag | `moveVia {index, edge, slot, at}` | `move_line_via` | none while dragging |
| Line ends here | Shift click in the line panel and group view | `endLineAt {index}` | `end_line_at` | "dropStop" text |

**Undo is one already**: each of these is one step, and all write one line record. Refusals differ in the sender, not the sim:
`sendLineEdit` writes the reason in the notice and the tag, the panel's queue only in the notice, the group view through `edit`.

**What is wrong with it**
- The same place has four names: a waypoint's count, `(run, index)`, an index into `stops`, and a row's `(run, after, from, to, insert)`. The sim turns
  the last one back into a place with `asked_hop`, `place_shown` and `slot_of_shown`, 45 lines that exist only because the app doesn't know the place.
- **A queued click can hit the wrong place.** `dropVia`, `moveVia` and `dropExactStop` send the number the row had when it was clicked. With an earlier edit still
  out, that number may be another waypoint or stop by then. From the map `viaGone` patches the numbers by hand; from the lists nothing does.

## 2. The message

**Rule: a place's number is its position in the circle, counting run 0's list and then run 1's (`Circuit::laps`). An open line's end is one place, since T-8054
stores it once.** The sim sends the number with each row it already sends; nothing else is numbered.

```ts
/** One place of a rail line. `out`: the place taken off. `by`: the place the new one goes next to, after it unless `before`.
 *  `out` with a track spot moves a waypoint. Without `by` the sim picks where a waypoint goes. */
| { op: "linePlace"; line: number; out: number }
| { op: "linePlace"; line: number; by: number; station: NodeId; side: number; place: number }
| { op: "linePlace"; line: number; out?: number; by?: number; before?: boolean; edge: number; slot: number; at: number }
```
(the middle one takes `before` too)

- **Flat, not a nested `put`**: `sameOp` and `pointerAt` compare fields one by one. With a nested object a click would no longer be known as the one hovered, and would be
  worked out twice.
- **`by` and `before`, not "gets number n"**: they name the row that was clicked. In a list drawn the other way round, the row under a waypoint comes before it in
  running order. A bare number can't say which of two rows was clicked when a run skips the stations between them.
- **Next to a stop**: into the gap after it, among that gap's waypoints where it adds least, as today. **Next to a waypoint**: right there, as today.
- **Answer**: the usual edit answer with its click tier. Hover: `editPath` with the same message, answered by `place_path` for `out` alone and `via_path` for a free
  waypoint. With `by` there is no hover answer, as today.
- **Refusals**: the sim's own, for both kinds.

**The app finds the number again at the click's turn**, by what stands there: `PlaceRef = { n } & ({ node } | { edge, slot, at })`, and
`placeNow(st, ref)` gives the nearest place to `n` with the same station or the same spot, or null. That one function replaces `rowPosition`, `rowNow`, `viaGone`'s
renumbering and the sim's search by neighbors. It works because queued edits already wait until the world holds the ones before them.

**What stays its own message, and why**
- `toggleStop`, `toggleStops`, `platformStop`, `oneWayStop`: they name a station or platform, not a place, and the sim decides whether that is on, off or a move.
  A plain click must go without waiting for the world (T-4114), so it can't hold a number.
- `dropStop`, by station (landing B): on a simple line a stop is its station, so every visit goes. The group view needs that on exact lines too.
- `endLineAt`: takes off several.

## 3. What goes

| Landing A | Out | In |
|---|---|---|
| `workers/protocolEdits.ts`: `dropExactStop`, `addExactStopAfter`, `lineVia`, `dropVia`, `moveVia` | 14 | 8 |
| `workers/clockEdits.ts`, `clockQueries.ts`, `editTraits.ts`, `clockWord.ts`, `game/editCap.ts`: their cases | 26 | 11 |
| `map/lineTool.ts`: `rowPosition`, `RowSpot`, `stopAfter`, `rowNow`, `addVia`, `dropVia`, `moveVia`, `addExactStopAfter` become `placeOp` and `sendPlace` | 52 | 24 |
| `map/stopMarkers.ts`, `lineToolAhead.ts`: words, `spotOf`, `targetOf`, `circleOp`, `viaGone` | 16 | 12 |
| `map/buildSound.ts`: `viaBefore`, `viasSig` and their two cases | 16 | 1 |
| `game/exactRows.ts`, `game/ui.ts`: `afterRun`, `afterHop`, `afterFrom`, `afterTo`; `RailAddPosition` in two shapes | 16 | 12 |
| `ui/inspector/ExactStops.tsx`, `LineInspector.tsx` senders | 12 | 9 |
| `wasm/vias.rs`: `add_line_via_at`, `move_line_via`, `After`, `asked_hop`, `slot_of_shown`, `run_hop_cands`'s `asked` | 58 | 20 |
| `wasm/platforms.rs`: `place_shown`, the row arithmetic in `add_exact_stop_after_in` | 16 | 9 |
| `wasm/click_path.rs`, `hover.rs`: two dry runs and two `Pointed` cases become one | 11 | 6 |
| `circuit.rs`: `At`, `nth`, `number`, `gap_beside` | 0 | 26 |
| **A together** | **237** | **138** |

| Landing B | Out | In |
|---|---|---|
| `LineInspector.tsx`: `removeStop`, `stopEditAt`, `takeOut`, `dotClick`, `setStops` | 34 | 9 |
| `GroupInspector.tsx`: `editing`, `change`, `keep`, `end`, `click` | 10 | 4 |
| `stopEdits.ts`: `withoutStop` goes, `stopDot` comes | 6 | 7 |
| `wasm/lines.rs`: `drop_stop`; `runs.rs`: a loop's way back starts where its way out does | 9 | 5 |
| **B together** | **59** | **25** |

Track rules: 0 rows added, 0 removed, no wording changed. D4, R25, R35, R36 and R52 hold as they are, but D4 and R35 each have a case today that breaks them (sections 6 and 7).
No save byte changes: a number is never saved.

## 4. Readers and senders

**Numbers, where they come from**
- `TrackApi::line_vias`: the 4th of its six numbers is the waypoint's count today, and becomes its place. Read by `clockSnapshot.ts` `viasOf` into `LineVia.index`, renamed `n`.
- `TrackApi::line_visits`: the 4th of its seven numbers, `stops_here`, is always 1. It becomes the place, so the row keeps its length. Read by `exactRows` only (from
  `ExactStops`, `StopMarkers`, `lastStopAt`, `displayedStopCount`), which skips rows where it isn't 1; that test goes. Both copies of an end say the same number.
- `TrackApi::line_platform_visits` keeps `(run, index)`: it labels circles, and edits nothing.

**Senders**
- Map: `lineTool.ts` `aimAt` (row waypoint, row stop, free waypoint, dot), `lineClick`, `platformStop` with `lastStopAt`, `Tools.moveVia`, `Tools.addVia` (touch button);
  `stopMarkers.ts` `circleOp`, the drag's end.
- Line panel: `LineInspector.tsx` `afterStop`'s `drop`, `ExactStops`' `onDropVia` and `onDropStop`; `ExactStops.tsx` `useRailRows` (arms a row), `waypointRows`.
- Group view: `GroupInspector.tsx` `click` (landing B only; it has no waypoints).

**Readers of the message**: `clockEdits.ts` (applies), `clockQueries.ts` `editPath`, `stopSign.ts` `clickOf` (no change), `editTraits.ts` `TRAITS`, `clockWord.ts` `LINE_PATH_OPS`,
`editCap.ts`, `buildSound.ts` `soundOf` and `afterEditSound`, `world.ts` `CLEAR_BAD_OPS` (holds `moveVia`), `lineToolAhead.ts` `targetOf` and `pointerAt`,
`stopMarkers.ts` `spotOf`, `addWords`, `circleWords`, `hover`.
**Outside the app**: `checks/t4170-one-path.mjs` (`lineVia`), `checks/lib/edit-steps.mjs` (`via_path`, `add_line_via`: unchanged names);
for B `checks/t2793-figure-dips.mjs`, `checks/t4509-zoom-edits.mjs`, `tools/edit_bench.mjs`, `sim/src/bin/edit_fuzz.rs`.

**Sim**
- `Circuit::nth(n) -> Option<At>`, `At::Stop(run, index)` or `At::Via(k)`; `Circuit::number(At) -> usize` its reverse; `Circuit::gap_beside(n, before) -> (run, hop, Option<slot>)`,
  no slot next to a stop. An open line's last stop of a run gives the other run's first gap. T-8106 rewrites `place` in the same file: other functions, no shared line.
- `take_place(id, n)`: `At::Via(k)` goes to `drop_line_via`'s body, `At::Stop` to `remove_exact_stop`'s. Both bodies stay; only the names the app calls become one.
- `put_via(id, edge, slot, at, out, by, before)` for `add_line_via_at` and `move_line_via`. `add_line_via` stays as it is, for the free click, its hover and about 55 test lines.
- `put_stop_by(id, by, before, station, side, place)` for `add_exact_stop_after`. A simple line's new row comes from `via_gap` of the waypoint named; next to a stop on a
  simple line it is refused, as today (no button offers it).

## 5. What a player would notice

**Landing A**
1. **Quick clicks on × in a list.** With the first removal still being worked out, a second × on another row can take off the wrong waypoint or stop, or be refused. After:
   the one clicked, or nothing if it has gone.
2. **A row's + clicked while an earlier edit is still out.** Today it says the stop or waypoint couldn't be added if that edit changed the row's neighbors. After: it goes in next to that row.
3. **The waypoint's sound** comes at the click, as a stop's does, not when the answer is in. If refused, the knock follows, as for a stop. Keeping today's costs 13 lines (T-5203 wanted
   no pop for a waypoint that doesn't change).
4. A double click on the × of a station the line stops at twice takes off both. Today it takes off that stop and whichever moved into its place.

**Landing B**
5. **Group view: quick clicks all count.** Today a second click while the first is worked out does nothing (T-8031 chose this).
6. **A loop's × in the line panel does what the map's click does** (section 6). In one tried case, a one-way simple ring with a waypoint losing its first station, that breaks a line the × keeps working today.
7. **After taking a two-way loop's first station off on the map**, its way back starts at the same station as its way out (section 6).

No text is added or changed. Changelog, landing B only, raw: "Quickly clicking several stops in a line group's view now takes off all of them, not only the first."

## 6. A loop's stop, taken off two ways

The × sends the whole new list (`setStops`), the map, the group view and the panel's own dot send the station. I compared the two in a throwaway test: a ring of 3 and of 4 stations, both ways
and one way, simple and exact, with and without a waypoint, and a line turned round a loop. 59 removals: **45 the same, 14 not**:

| Cases | × today | Map today | Which is right |
|---|---|---|---|
| 8, a two-way loop's first station | way back starts at the new first station, as the way out does | way back starts at the station before it | × |
| 2, a one-way exact ring's first station, with a waypoint | the line shows broken | the same, but with other platforms at the closing stop | either: both are broken |
| 1, a one-way simple ring's first station, with a waypoint | the line still works | another route, and the line shows broken | × |
| 2, one-way ring with a waypoint, simple | refused: "One-way track runs the wrong way between these stations." | the station goes; the line shows broken | map (R35: removing always succeeds) |
| 1, the only station of its own on a turned line's loop | becomes a line between the two others | stays a loop round the track, stopping at the two others | map, I think: nothing but the station goes |

So B sends the station everywhere, and `remove_at` closes a way back on its own last stop, so both runs start at the same station: 4 lines, not built or tried yet. Without that fix, B must leave `setStops`
for a loop's first station.

**One working line would break in B:** the one-way simple ring with a waypoint, its first station taken off by ×. That fix doesn't help it: the map breaks such a ring whichever station goes (the ×
is refused or broken for the others). B's first step is to find why the map's edit loses the way there. If it can't be mended within B's time, B stops and says so.

## 7. Found on the way, not part of this

- **D4 isn't always true.** It says adding after a station "puts it right after that station". If a waypoint already lies in that gap, the stop goes on whichever side of it adds
  least. `gap_beside` giving slot 0 next to a stop would make it true, one line. But a second waypoint added from the same station's row would then go before the first, and a waypoint out of
  order is the slow search of T-8115. So I leave it, and it can be done for stops alone. Question 2.
- `refAt` has the double click of change 4 too, for a simple loop.

## 8. Edit time

- The sim does the same searches: the same hops, slots and bounds reach `via_slot` and `commit_order`. No new read, no new hover.
- A click still takes over what its hover worked out (`sameOp`, `Pointed`). `Pointed::Place { line, n }` replaces `Stop` and `Via`; `StopMemo::via` keeps its key, with `by` for `after`.
- `placeNow` walks one line's rows, once a click.
- Check: `edit-work` equal to the count on the parent commit for every row, and `t6910` for hover and click agreeing.

## 9. Tests

No new test function.
- **Sim, changed calls**: 76 lines, 41 of them in `vias_tests`, the rest in `plats_tests`, `gap_tests`, `exact_tests`, `mend_tests`, `stop_edit_tests`, `trackplat_tests`, `stubturn_tests`, `bus_tests`, `trackdraw_tests`,
  `t1071_tests`, `tram_tests`, `runs_tests`, `her_cases_tests`, `impact_tests`, `capacity/tests`. One helper in the test utilities, `place_of(&a, line, run, index)`, gives a stop's number, so a call changes and its expected result doesn't.
- `waypoint_row_insertion`: its two rows become `by` with and without `before`, on both runs and both kinds of line. It gets the new assertion: `line_visits` and `line_vias` together give each
  number from 0 up once, both copies of an end the same.
- `t6910_via_path_is_the_click`: "waypoint out" and "exact stop out" go through `place_path` and `take_place`.
- `a_stop_after_a_row_past_the_line_is_refused`: stays, by the waypoint's number.
- In the test at `vias_tests.rs` about 1332, "a row counted before the stop went in" goes: the sim no longer looks for a row's neighbors. Its case moves to the app's `exactRows.test.ts`, as `placeNow`.
- `exactRows.test.ts`: the 4th number, `n` for `afterRun` to `afterTo`, `placeNow` after an earlier removal, with the place gone, and with a station passed twice.
- **B**: `drop_stop(l, i)` becomes `take_stop(l, station)` in 17 lines; one case in `loop_way_tests.rs` `a_loop_with_a_way_back_of_its_own_runs_both_ways`: its first station off, both runs start alike.
  `stopEdits.test.ts`: `withoutStop`'s two cases go, `stopDot` gets four (end, loop's end, partway turn, three stops).
- **To break on purpose**: `gap_beside` ignoring `before`; `number` counting an end twice; `placeNow` returning `n` unchecked. Each must fail a test above.
- **In the game** (not here): add, drag and take off a waypoint and an exact stop from the map and both lists, in a list drawn the other way round; undo each; two quick × clicks; B: two quick clicks in the group view.

**Stop and report**: any expected result that changes, any `edit-work` row that moves, or a held save's line that changes in B.

## Deletes

Messages `dropExactStop`, `addExactStopAfter`, `lineVia`, `dropVia`, `moveVia`, and `dropStop`'s index. Sim: `add_line_via_at`, `move_line_via`, `add_exact_stop_after`, `remove_exact_stop`, `drop_line_via`,
`drop_via_path`, `drop_stop_path`, `drop_stop` as exports; `After`, `asked_hop`, `place_shown`, `slot_of_shown`, `Pointed::Stop`, `Pointed::Via`. App: `rowPosition`, `RowSpot`, `rowNow`, `stopAfter`, `viaBefore`, `viasSig`,
`withoutStop`, `takeOut`, `removeStop`, `stopEditAt`, the group view's `editing` flag. `own_hop`, `listed_stops` and `via_gap` stay: old saves and the list's rows read them.

## Production files

Landing A
- `trainworld/sim/src/track/circuit.rs`: `At`, `Circuit::nth`, `Circuit::number`, `Circuit::gap_beside` (new)
- `trainworld/sim/src/track/hover.rs`: `Pointed`
- `trainworld/sim/src/track/wasm/vias.rs`: `take_place`, `put_via` (new), `add_line_via_at`, `move_line_via`, `put_line_via`, `put_line_via_in`, `drop_line_via`, `line_vias`, `asked_hop`, `run_hop_cands`, `ViaAsk`, `via_slot`, `slot_of_shown`
- `trainworld/sim/src/track/wasm/platforms.rs`: `remove_exact_stop`, `put_stop_by` (was `add_exact_stop_after`), `add_exact_stop_after_in`, `place_shown`
- `trainworld/sim/src/track/wasm/click_path.rs`: `place_path` (was `drop_via_path`, `drop_stop_path`)
- `trainworld/sim/src/track/wasm/lines.rs`: `line_visits`
- `trainworld/app/src/workers/protocolEdits.ts`: `EditOp`, `HoverEdit`
- `trainworld/app/src/workers/clockEdits.ts`: the edit switch
- `trainworld/app/src/workers/clockQueries.ts`: `editPath`
- `trainworld/app/src/workers/editTraits.ts`: `TRAITS`
- `trainworld/app/src/workers/clockWord.ts`: `LINE_PATH_OPS`
- `trainworld/app/src/workers/clockSnapshot.ts`: `viasOf`
- `trainworld/app/src/workers/protocolState.ts`, `trainworld/app/src/workers/stateRowsParts.ts`: the comments on `vias` and `visits`
- `trainworld/app/src/game/types.ts`: `LineVia`
- `trainworld/app/src/game/ui.ts`: `RailAddPosition`
- `trainworld/app/src/game/exactRows.ts`: `Visit`, `exactRows`, `PlaceRef` and `placeNow` (new)
- `trainworld/app/src/game/editCap.ts`: the edit switch
- `trainworld/app/src/game/world.ts`: `CLEAR_BAD_OPS`
- `trainworld/app/src/map/lineTool.ts`: `Aim`, `aimAt`, `lineClick`, `rowPosition`, `stopAfter`, `rowNow`, `addVia`, `dropVia`, `moveVia`, `addExactStopAfter`, `lastStopAt`, `platformStop`, `placeOp` and `sendPlace` (new)
- `trainworld/app/src/map/tools.ts`: `moveVia`, `addVia`
- `trainworld/app/src/map/lineToolAhead.ts`: `targetOf`
- `trainworld/app/src/map/stopMarkers.ts`: `spotOf`, `circleOp`, `viaGone`, `addWords`, `circleWords`, `hover`, the platform read that sets `drop`, the drag's end
- `trainworld/app/src/map/stopCircleLayout.ts`: `drop`
- `trainworld/app/src/map/buildSound.ts`: `soundOf`, `afterEditSound`, `startBuildSounds`, `viaBefore`, `viasSig`
- `trainworld/app/src/ui/inspector/ExactStops.tsx`: `useRailRows`, `WaypointRow`, `ExactStops`
- `trainworld/app/src/ui/inspector/LineInspector.tsx`: `afterStop`, the `ExactStops` senders
- `trainworld/checks/t4170-one-path.mjs`: its `lineVia`
- `trainworld/docs/ui-building.md`, `trainworld/docs/track-and-service.md`: the names

Landing B
- `trainworld/sim/src/track/wasm/lines.rs`: `drop_stop`
- `trainworld/sim/src/track/runs.rs`: `remove_at`, `drop_stops_where`
- `trainworld/sim/src/bin/edit_fuzz.rs`: `dropStop`
- `trainworld/app/src/workers/protocolEdits.ts`: `dropStop`; `trainworld/app/src/workers/clockEdits.ts`: its case
- `trainworld/app/src/map/lineToolAhead.ts`: `lineGuess`
- `trainworld/app/src/ui/inspector/stopEdits.ts`: `withoutStop`, `stopDot` (new)
- `trainworld/app/src/ui/inspector/LineInspector.tsx`: `removeStop`, `stopEditAt`, `takeOut`, `dotClick`, `setStops`
- `trainworld/app/src/ui/inspector/GroupInspector.tsx`: `change`, the cell's `click` and `keep`
- `trainworld/checks/t2793-figure-dips.mjs`, `trainworld/checks/t4509-zoom-edits.mjs`, `trainworld/tools/edit_bench.mjs`: `dropStop` by station
- `trainworld/docs/ui-inspectors.md`, `trainworld/docs/track-and-service.md`: `drop_stop`
- `trainworld/changelog/next.json`

## Steps

**A, 85 min.** After T-8106's landing A and T-7805, which both edit `via_slot` or `circuit.rs`.
1. `circuit.rs` numbers, `line_vias`, `line_visits`, and the assertion that they count each place once (15 min).
2. Sim: `take_place`, `put_via`, `put_stop_by`, `place_path`; test calls; both suites (30 min).
3. App: the message and its readers, `placeNow`, `placeOp`, `sendPlace`, the two lists; its tests and type check (30 min; the type check needs the new wasm).
4. The breaks, `edit-work`, docs (10 min).

**B, 50 min.** After A.
1. `remove_at`, its case, both suites (15 min). If the held saves' lines change, stop.
2. `stopDot` and the station's edit in both panels; loops too (20 min).
3. Checks, tool, docs, changelog (15 min).

One landing would be about 135 minutes.

## Questions

1. **B, loops**: is it right that a loop's × does what the map's click does, with the differences in section 6? I say yes, once the one-way ring there is mended: one act, one result, and R35 asks for it. If no, B leaves
   `setStops`, `withoutStop` and `takeOut` for loops, 15 lines more, and `remove_at` stays.
2. **D4**: should a stop added after a station go right after it even with a waypoint in that gap, as the row says? Not needed for this task. I would do it for stops, as a task of its own.

VERDICT: simplest. A place has one name, used by both kinds and by every sender, and the sim's and app's code that turned rows back into places goes. Simpler still would be to fold `toggleStop` and `platformStop` in,
but they say "this station" and leave the rest to the sim, which is what lets plain clicks go without waiting.
