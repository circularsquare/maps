# T-8050 plan: a line is one circle of stops (landing C)

**Call made (orchestrator, 12-28), overrides lines 203 and 258 for the first stop of a loop with Exact stops on.** Both clicks below changed with T-8055 and both are meant:
- Clicking the first stop's platform for the other direction adds a stop (master refused it with "No track joins these stations in this order."). Trains going that way do stand there, and with Exact stops on a stop goes exactly where it is clicked.
- A second stop at the first stop's platform in the same direction is refused with "This line already stops at this platform", as at every other stop. Master let it through only there.
Master's answers came from the stored second copy of the first stop, which this plan removes. The two expected results that spelled out that copy, in `t6030_share_ends_…` and `an_auto_stop_stands_at_…`, change with it. T-8055 lands as a fix with changelog item t8055-1.

**Call made mid-build (orchestrator, to t8050; accepted before the second look on 12-28, written down here at 08:09):** On a line without Exact stops, a click on the platform for the other direction at the line's end moves the end there. Before, `click_visit` took that platform for the end only on an exact line, so the click added a second visit at the same station and the next edit dropped the pick. R67 says already that the click moves the stop, so the `d.exact` condition in `click_visit` goes (wasm/platforms.rs), and the change is wanted. A player sees it, so it has a changelog item, a fix (t8050-1). A station the line also passes without stopping still gets a stop instead (`passes_unstopped`). Neon's second look went through the cases (artifacts/trainworld/review/t8050-T-8050-second-look-neon.md).

12-27. Read in tree t8011 (landing A, not on master) and against `T-8017-plan.md` (landing B, not built). Second version, after `T-8050-check.md` (PASS WITH FIXES). Nothing was run: every count of lines, and every "same as today", is from reading. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`.

**Where this differs from the ask, said first**
- "An end stop is stored once" is fully met by the first landing for every line that isn't a loop. A loop has no ends, but its first stop is stored twice for another reason. That is the third landing, and it may turn out not to be worth doing.
- "No edit asks whether a stop is an end" is met for how a stop is stored. Five places still ask where trains turn, or where the player wants the line to stop (section 4). They are about trains and clicks, not storage.
- The stored form is simpler than the outline in `T-8011-plan.md` (one list with two marks): there are no marks.

## 1. The model

**Invariant: `laps` holds every stop once, where trains come to it. Lap 0 followed by lap 1 is the circle. A run starts at the last stop of the other lap.**

- B leaves `Circuit { laps: [Vec<Entry>; 2], runs: Runs }` with each end in both laps. C takes the leaving copy out of `laps`. A-B-C out and back is stored as `[B, C] [B, A]`, and its runs read `[A, B, C] [C, B, A]`, as today.
- `runs` stays what it is after B: worked out from `laps` in one function in `circuit.rs` and rewritten only by the doors. The leaving copy is `RunStop { pin: Auto, ..arriving }`, which is what `share_ends` makes now. So none of the readers in section 5 changes.
- **Why not one list and two marks:** a mark is an index that every insert and removal must move, and after B it could point at a waypoint. Where a lap ends needs no upkeep.
- **Why nothing simpler works:** a list with no split at all can't be stored. The route search needs to know where the way out stops before there is a route, and a normal line's end is the player's order of stations, not something to read off the track.
- **Three shapes read as they stand** (no stop put in front):
  1. The other lap is empty: no stops, one stop, or a way back not known yet (mid-load, and old lines with no route, which `reload_with` skips).
  2. Every stop is at one station (`[A side 0] [A side 1]`), today's special case in `cut`.
  3. A loop, until the third landing.
- **Loop or open is a stored flag in `Circuit`**, set by the doors from `exact_closed`. It can't be read off the laps: once the leaving copy is gone an open line and a loop can hold the same list.
- Rule rows: 0 added, 0 rewritten. R22 can go if Anita says so (section 9).

**What comes from where, with no "end" stored**

| Thing | Comes from | Changes |
|---|---|---|
| Turning round at the last station, its time | `service/build.rs` `rail_line`: last node of each worked-out run and the paths, `Network::end_turn` | no |
| Whether the player fixed the turning platform | `end_platform_set` reads the pin of the run's last stop | becomes a one-line read of the lap's last stop |
| Turning at a stop in the middle | the path (`path_reversals`, `own_turns`). Never stored | no |
| Dwell, spare time, trains needed, headways | `LineSvc`, `service/lattice.rs`, `timing.rs`: built from the service's runs | no |
| Timetable and moved trains by "way out" and "way back" | run number, still 0 and 1 | no |
| Loop both ways | two circles: each lap is its own | third landing only |
| One-way loop | lap 1 empty and `one_way` (`line_runs_once`) | no |
| `one_way` on an open line | only remembered for when it is closed | no |
| Exact line's ends moving to where trains turn (R110) | `turn_stops` as now; it moves the split between the laps | second landing |

## 2. Old saves

- **No block, no save level.** `LRS1` keeps writing both runs in full, so an older build reads a new save. Loading goes through the `set_runs` door.
- **The door's reader, `of_runs`, takes any two lists.** It is today's `share_ends` for open lines, moved: the pinned copy wins, an end missing from the other run is put there (Tashkent's `[B] [M,T,M]` becomes `[B,M] [M,T,M,B]`), and one stop held twice at one platform becomes one.
- **After `of_runs` every open line is joined; no line keeps two loose lists** (the outline let them, which is the old model kept beside the new one). Today `share_ends` gives up when each run's end is also elsewhere in the other run. `of_runs` drops that last condition, so it has one test fewer:
  - Where run 1 starts: if run 0 has that stop anywhere, run 0's last stop goes in front of run 1; if not, run 1's first stop goes at the end of run 0. The same at the other end.
  - `[A,B,C] [B,A,C]` becomes `[A,B,C] [C,B,A,C,A]`, stored as `[B,C] [B,A,C,A]`. Read back, run 0 is `[A,B,C]`.
  - **So an open line can't read back as a loop.** Either run 0 is untouched, and it was open; or it gets a stop at an end that it had nowhere, so its two ends still differ. Run 1 starts and ends at the same two stops the other way round. Simply laying the two lists one after the other, as the first version of this plan did, gave `[C,A,B,C]`.
  - One list the rule doesn't reach: `[A] [A,B,A]`, where the way out has only the stop both ends share. The way out then goes on to the next stop: `[A,B] [B,A]`.
  - These lines have no route now (`CycleInput::of` returns None), so no running line changes. The stops put in make the trip longer, never shorter than what was stored.
- **First step of the first landing, before any other code:** count over the held saves, on the lists as loaded: open lines `share_ends` leaves unjoined; those with one stop on the way out; and lines `share_ends` does join where `of_runs`, read back, gives something else. **The third count must be 0, and a line with a route in the first two is a stop**: report its two lists.
- `share_run_ends` runs after block `LLT1`, `set_line_runs` at `LRS1`, so lines are now joined four blocks earlier (`LBZ1`, `LBL1`, `LKU1`, `LXD1` lie between). None of the four reads a line's runs (the check looked).

## 3. The landings

C1 is this task. C2 is section 15 and C3 is section 16, each written so a task can start from it.

### C1. T-8050, "An end stop is stored once"
1. The count above.
2. `circuit.rs`: `laps` without the leaving copy, the closed flag, `of_runs`, and the one function that works out `runs`.
3. **`run_mut(run)` hands out both copies of an end** (as built in B it is `restand`, which hands out both runs and copies them back into `laps`). **It is replaced** by a door that changes one stop, named by run and index; a leaving copy's index means the stop trains arrive at. `each_stop` goes over the laps, so an end is visited once. Writers to convert: section 5.
4. `settle_auto` stops settling a leaving stop. It keeps its first-stop part for loops, and for a run whose other run is empty.
5. `share_ends` loses its open half, and its callers `CycleInput::of`, `set_line_with_service`, `sync_stops`, `migrate_runs`, `settle_lines`, `remove_at` and `drop_stops_where` lose the call where the line is open. The balloon half stays until C3.
6. `end_pin` and `departing` go where the reader wants "the stop trains arrive at": the reader asks the circuit for it. `fill_exact_blanks` and `exact_stops_has_new_dup` take plain `Runs` today and find the leaving copy through those two. Both take the circuit instead: an end is then filled and counted once. An end's side is still worked out from the stop before it in its run, as for the arriving copy now.
7. **Code that changes the runs in two steps may pass through a state where they don't join, and the door would then add an end that the second step meant to set.** Today joining waits for `sync_stops`. The clearest case is `reload_with`, which sets run 1 and then run 0; `migrate_runs` and `move_unserved_one_way` change one run too. B's rule (work on plain `Runs`, set once) has to hold in all of them: check each "one run in place" writer in section 5.

Safe place to stop: after step 5, all green, with `end_pin` and `departing` still there.

**Stops and waypoints:** both get C2's place in the circle, which is what T-7783 will send in its one message. Nothing differs between them here.

## 4. What still asks, and why

| Where | What it asks | Why it stays |
|---|---|---|
| `open_end` (the A button, R93) | do trains turn round at this stop | only there can they use any platform |
| `one_way_end` (shift-click, R49) | is this the last stop of a lap | it is what the player asked for |
| `end_line_at`, `ended_at` | none: it moves the split | the player ends the line there |
| `turn_stops`, `cut_at_turns` (R110) | where trains turn | that is the rule |
| `past_end`, `insertions` | is the click beyond the last stop | a click there extends the line |

`autofill_in` also keeps an end in both ways for a normal line. That is rule R49 on the player's order of stations, not a stored end.

## 5. Readers and writers (grep in tree t8011, tests left out; run it again after B)

**Two copies of an end, by owner**
- `share_ends`: net/cycle.rs:199, net/edit.rs:570, runs.rs:567, 623, 1379, 1493, save/blocks/late.rs:393, save/migrate_runs.rs:228, world/load.rs:518. Owner after C1: `circuit.rs` `of_runs`.
- `end_pin`: passing.rs:201, runs.rs:25, 383, 1031, wasm/lines.rs:191, 203, wasm/platforms.rs:222, 236, wasm/polylines.rs:1296. `departing`: runs.rs:373, 384, 427, 455, 467, 581, 1030, wasm/gap.rs:354, wasm/platforms.rs:301, 681. Owner: the circuit's "stop trains arrive at".
- `end_twin`: runs.rs:524, 553, wasm/platforms.rs:149, 624, 1466, 1529. `pin_with_twin`: wasm/platforms.rs:613, 617, 623, 1377, 1465. None after C2 (loops: C3).
- `end_platform_set`: runs.rs:393, service/build.rs:583.
- `drop_stops_where`, `remove_at`: ring.rs:254, 278, runs.rs:547, 578.
- `leave_copy`: runs.rs:17, 24, wasm/platforms.rs:103, 160, 234, 261, 304, 625. C3.
- `ring(`: ring.rs:30, 204, 205, 254, 262, 268, 284, 365, 422, 424, wasm/lines.rs:230, wasm/platforms.rs:538, 546, 898, 1384, wasm/stop_places.rs:239. `cut(`: ring.rs:67, 212. C2.

**Writers of a line's runs** (`update_runs`, `set_runs`, `with_runs`, `run_mut`, `each_stop`, `settle_auto` and the network's three)
- `run_mut`, all to convert in C1: net/cycle.rs:290, 294, passing.rs:202, save/migrate_runs.rs:198, wasm/lines.rs:1177, 1186, 1190, 1222, wasm/platforms.rs:122, 123, 1406, wasm/stopchip.rs:47, 70.
- Change one run in place, to check for step 7 of C1: net/cycle.rs:274, net/derive.rs:343, net/edit.rs:569, 594, ring.rs:284, runs.rs:713, 716, save/migrate_runs.rs:202, wasm/copy.rs:374, wasm/lines.rs:55, 893, 901, 1127, 1175, 1189, wasm/mend.rs:95, wasm/platforms.rs:564, 1427, 1557, wasm/route_search.rs:120, wasm/stopchip.rs:62, world/impact.rs:565, world/load.rs:206, 231, 234, 239, 241, 245, 252, 263.
- Set both runs at once, nothing to do: net/cycle.rs:226, net/edit.rs:560, 564, net/opposed.rs:20, ring.rs:213, runs.rs:1310, 1322, save/blocks/late.rs:172, 302, save/migrate_runs.rs:229, wasm/crossovers.rs:707, wasm/lines.rs:71, 238, 256, 876, 1160, 1194, 1549, 1636, wasm/mend.rs:370, wasm/onetrack.rs:239, wasm/order_table.rs:491, 501, 510, wasm/platforms.rs:574, 711, 1065, 1084, 1580, wasm/route_search.rs:117, world/impact.rs:541, 580, 582, world/load.rs:182, 264, 334, 521.
- Every stop: wasm/lines.rs:154, wasm/onetrack.rs:253, wasm/platforms.rs:1397, world/impact.rs:296, world/remap.rs:382, 515. Settle: net/cycle.rs:297, ring.rs:401, wasm/lines.rs:152, wasm/onetrack.rs:242, world/impact.rs:554, 571.

**Readers of the worked-out runs** (`line_runs`, `circuit.runs()`): about 465 lines in 43 files. All keep reading `runs`, whose only owner is `circuit.rs`. By number of lines: wasm/platforms.rs 70, wasm/lines.rs 69, world/load.rs 39, net/cycle.rs 29, runs.rs 28, world/impact.rs 25, wasm/order_table.rs 22, wasm/stop_places.rs 21, wasm/route_search.rs 15, ring.rs 14, wasm/turns.rs 14, perdir.rs 13, wasm/mend.rs 11, wasm/onetrack.rs 11, net/edit.rs 10, wasm/slot_price.rs 10, wasm/stopchip.rs 6, save/migrate_runs.rs 5, then four or fewer in each of the other 25.
- Those that read a run's first or last stop as the line's end, and stay right because both copies are still in `runs`: platgoal.rs `ends_at`, world/history.rs:1186, net/cut_off.rs:264, wasm/stations.rs:75 `trim_terminus`, invariants.rs `stop_gap`, wasm/gap.rs:970.
- App: only `line_visits` and `line_platform_visits` give stops by run and index. `app/src/game/exactRows.ts` merges the two copies into one row. It stays: the messages keep run and index until T-7783, which is where that merging can go.

## Deletes

- **C1:** `share_ends` for open lines and seven of its calls (the joining rule moves to `of_runs`), `run_mut`, `end_pin`, `departing`, the leaving-stop part of `settle_auto`. About 130 lines out, 90 in.
- **C2:** `Ring`, `RingEdit.ends`, `ring`, `cut`, `end_twin` and `pin_with_twin` for open lines, `OpenEnd.twins` and `copies`, the open halves of `drop_stops_where` and `remove_at`, the end cases in C2 step 5. About 190 out, 90 in.
- **C3, if built:** the eight things listed there. About 100 out, 30 in.
- Old saves convert when loaded. No old form, no fallback, no switch is kept. **More lines in than out in any landing: stop and say why.**

## 6. Edit time

`runs` is rebuilt in full each time a door closes: one pass over one line's stops, no track and no other line. `set_runs` compares and copies the lists already. The one risk is a trial loop: `quickest_runs` and `one_way_slot` make a circuit for every candidate through `with_runs`, and `of_runs` looks for each end in the other run, so twice a line's stops per candidate. `CycleInput::of` did the same work on a copy and stops doing it. Judge with `edit-work.mjs` only.

## 7. Worked-out state

`runs` from `laps`: one function, private fields, every door ends in it. `LineData.stops` from `runs`: `sync_stops`, as now. Nothing else is added; the closed flag is set in the same doors.

**Settled 12-27 (track lead), for the two stop lists the study of fixes found left over** (`artifacts/trainworld/review/fix-study-2026-12-27/summary-fixes.md`): both stay through C1 and C2, and T-8065 takes them after C2.

**`RoutedBack.stops`** is the way back's stops kept beside its path (`net.rs`), behind T-7902. It must equal `return_rows`. It stays in C1 and C2, with the writers it has: `settle_runs` when the line is routed again, `sync_back` when it isn't, and `keep_backs` on load. So one rule for both landings: **an edit that changes the runs and keeps both paths ends in `sync_kept`, never in `sync_stops` alone.** The new door for one stop, and C2's edits by place, are where a new one could slip in. Say in the report which edits of yours keep the paths.

**`LineData.stops`** is the merged list, and the app shows one row per stop of it. Taking it away wherever a reader means one way changes what those rows and the service are matched on, which C1 and C2 leave alone ("none of the readers changes"). Mixed in here, a wrong row would be hard to tell from a wrong end. T-8065 does both lists together, since a normal line's `return_rows` is the merged list turned round.

**Settled 12-27 (track lead): `runs` beside `laps`, and placing the waypoints again.** From T-8017's review (`artifacts/trainworld/review/t8017-T-8017-code-written-20261227191202107581-neon.md`) and its code as built, read in tree t8017; nothing run.

- **`runs` stays for good, to be read only.** About 465 lines ask which stations a way stops at, and would each have to skip waypoints. As a view it is one field and one function. **After C1 no edit writes it:** T-8017's `restand` changes `runs` and copies the stops back into `laps`, and `insert_stop` writes both. Both end up writing `laps` alone.
- **On an exact line, "new runs, then place the waypoints" goes in C2.** The edit says where in the circle it acts, so it changes the one list there and the waypoints stay where they are in it. Gone with it: `Ring.vias`, the waypoint loop in `recut` and its own use of `passed_before`, about 30 lines. Loops too: `put_in`'s insert, `drop_stops_where`, `remove_at`. Choosing a side of the new stop stays for a click that names no row.
- **On a normal line it stays through C1 and C2, and gets shorter in T-7781** (next point but one). The player changes one list of stations there, and `autofill` makes both ways from it, since which way serves a station depends on the track. The same goes for a new order, a line turned round, and a loop opened, closed or set one way. **A stop is treated the same way there:** `autofill` finds its platform choice again by its station, and `place` finds a waypoint again by the two stations it was between. One function, `place` with `Hops`, about 105 lines, called from the doors alone.
- **T-7781 takes `against`, `relaid`, `stored` and `vias_fit`** (about 22 lines): a loop may then be turned round against a one-way waypoint.
- **T-7781 also makes the rule in `place` simpler: a waypoint stays after the stop before it.** From T-8017's builder (`notes/T-8017.md`, "A waypoint carried exactly like a stop"), who puts it at about 100 of the 140 lines. Not in C1 or C2, whose test is that a player notices nothing: this moves a waypoint in some rare edits. For that plan, by reading:
  - **What saves the lines is the simpler rule. Places alone don't:** a whole new order (`set_stops`, R77's quickest order), a line turned round, a loop opened or closed, a load and a reroute after track work have no place to give, so one function that finds a waypoint's place again stays. It doesn't settle `runs` beside `laps` either: that is about the readers (first point).
  - **An edit that does know its place** changes the one list first, stops and waypoints together, and `autofill` then decides only which way serves each station. Where the order comes out the same, nothing is looked up. `add_exact_stop_after`, `end_line_at` and a removal work this way in T-8017; `stop_passed` and a stop click still hand over a list. This is what lets the common start and end go: without it, `[A v B C D E A B]` with X put after the first A would move v to the second A-B.
  - **The lookup that is left:** the hop with the same two stops, in its own run, then in the other (R52); else after the stop before it, or the nearest one before that which is still there.
  - **Stays:** which side of a new stop it goes on (`passed_before`).
  - **A loop turned round must turn its list round, waypoints too**, or a waypoint ends up on the wrong side of it. Find every edit that turns one before `turned` goes.
  - `waypoints_keep_their_place` is the list of cases: T-7781's plan gives each row whose expected value changes, old and new, in words a player would use.
- **T-7783 takes the app's row counting** (`place_shown`, `slot_of_shown`, `via_gap`), once its message names a place in the circle. Its new plan says how many lines. `via_row`, `SavedVia` and what loads old saves stay: the save's bytes count rows, and a new block would be a second format to keep.

So where it ends: a waypoint is an entry like a stop everywhere an edit or a click names a place, and one short function puts it back where the stations come as a new list.

## 8. What the player will see

Nothing. No text, no changelog item, no save that reads differently.

**Not asked for** (left alone; each is a plain question if someone wants it)
- When the ends of an exact line move, trains the player moved and a daily timetable stay with "way out" and "way back" by number (`T-8017-plan.md` noticed this too). Should they follow the stops instead? No player has reported it.
- A line whose two lists don't join has no route today. After this it is one circle and may get one when it is loaded or next edited. Is that welcome? The first step says whether any exists.

## 9. For Anita (the orchestrator asks)

Rule R22 says: "Each end of an open line is one stop shared by both runs: the arriving run holds the player's pick and the leaving run copies it." After C1 it can't be otherwise. May it come off the list of track rules? **C1 doesn't wait for the answer**: until then the row stays and only its code and test cells change.

## 10. Where the notes and the code disagree

- `T-8011-plan.md`: "any other line keeps its lists". That would be two models. Section 2 joins them all.
- `T-8011.md`: the runs come from "today's `cut`". `cut` also tidies, so normal lines would change. They must come from what `share_ends` does.
- `T-8011.md` has `remove_at` gone for open lines after its landing. In the code loops still use it, and so does `drop_visits`.
- `T-8011.md`'s goal, that no edit asks whether a stop is an end, is this task's, and isn't fully reachable (section 4).
- A's tree has two doors its plan doesn't name, `settle_auto` and `run_mut`. The second is the one C1 must replace.
- The outline's "about 200 out, 60 in" leaves out `of_runs`, which can't be deleted. My figures are above.
- The outline treats `end_platform_set` as deleted. Its question is still needed; only the search for the right run goes.

## 11. Look at again once B has landed

- `Ring` as built keeps stops and waypoints in two lists, not one as B's plan said: C2 step 1 now covers it.
- `set_runs` places waypoints by comparing runs before and after: it must compare `runs`, with the leaving copy, or every waypoint in a run's first gap loses its neighbour.
- "A waypoint past the last station comes right after the first stop of the way back": in C1's laps it is simply first in lap 1. Check `circuit.vias(r)` still counts it as hop 0.
- `insert_via` and `remove_via` count hops among a run's own stops, which start at the leaving copy.
- The three shapes that read as they stand must skip waypoints when they ask whether a lap is empty.
- `filter_map` (paste) can drop an end's stop: the laps must be joined again after it.
- `grow_stem` works on loops only: C3.
- `own_vias`' second pass, for a way back filled late: run 0 changes from "as it stands" to "starts at the other lap's end" when lap 1 is filled.
- `write_lrw` counts rows, not laps: bytes must not move.
- Which edits still set runs in steps (B's report lists them): step 7 of C1.

## 12. Production files

**C1**
- `trainworld/sim/src/track/circuit.rs#*`
- `trainworld/sim/src/track/runs.rs#exact_stop_blank#fill_exact_blanks#new_dup_refused#departing#end_pin#end_platform_set#exact_platform_counts#exact_stops_has_new_dup#remove_at#drop_stops_where#settle_auto#share_ends#sync_stops`
- `trainworld/sim/src/track/net/cycle.rs#of#settle_runs`
- `trainworld/sim/src/track/net/edit.rs#set_line_with_service`
- `trainworld/sim/src/track/passing.rs#outer_plat_ops`
- `trainworld/sim/src/track/save/blocks/late.rs#share_run_ends`
- `trainworld/sim/src/track/save/migrate_runs.rs#*`
- `trainworld/sim/src/track/world/load.rs#settle_lines#reload_with#settle_exact`
- `trainworld/sim/src/track/net.rs#LineData` (and its list of names taken from `runs.rs`)
- `trainworld/sim/src/track/world/impact.rs#*` (its one-run writer, step 7)
- `trainworld/sim/src/track/service/build.rs#rail_line`
- `trainworld/sim/src/track/wasm/lines.rs#line_visits#one_way_stop_in`
- `trainworld/sim/src/track/wasm/platforms.rs#open#movable#click_visit#slot_fits#end_past_turn#plan_click`
- `trainworld/sim/src/track/wasm/gap.rs#stop_tracks`
- `trainworld/sim/src/track/wasm/polylines.rs#stop_stands_in`
- `trainworld/sim/src/track/wasm/stopchip.rs#*`
- `trainworld/docs/track-and-service.md`, `trainworld/docs/track-rules.md`, `trainworld/docs/code-map.md`

C2's and C3's are in their sections. No new source file; one new test save outside the repo (section 13).

## 13. Done when (C1; C2 takes it over but for the two t7155 points)

- **Held saves, master's sim against the tree's in the same run:** each line's runs, route and waypoints the same after loading, and the bytes of `LRS1`, `LRW1` and `LRW2` the same after saving. Master first, `node trainworld/checks/held-saves.mjs --new C:/Users/anita/projects/maps/trainworld/app/src/wasm/track`, then the tree's own without `--new`; quote both. (A worker may not write `..` in a node command, so main's path is given in full.) Last known result: 41 saves, 1,849 lines, 0 failures, 12-27, on the hotfix and not on master itself; the landing agent has master's own run. It doesn't compare bytes: do that in a temporary probe, removed before the report.
- **Existing tests, unchanged:** `t6030_shared_end_pin_stored_once`, `t6030_share_ends_one_stop_collapses_same_plat`, `t7155_turn_stop_removal_keeps_runs_joined`, `t7155_her_tashkent_line2_loads_joined`, `t7864_a_click_changes_one_stop`, `t7864_ends_are_where_trains_turn`, `t6543_exact_end_uses_all_turning_room`, `t6128_old_one_way_mark_on_an_end_keeps_it_in_both_runs`, and the balloon tests. A test that calls a deleted function may call its replacement; a changed expected value is a stop.
- **`t7155_reload_syncs_and_routes_unjoined_line` must keep loading unjoined bytes.** It makes its save with `set_runs`, which after C1 joins the lists before they are written, so it would pass without testing anything. **Before `circuit.rs` changes**, write the bytes it encodes now to `artifacts/trainworld/saves/t7155-unjoined.save` (outside the repo: Anita wants no saves in it; the test skips where the folder is missing, like the others T-8064 names); from then on the test loads that file as the other saves there are loaded, finds its stations by name, and keeps every expected value. `t7155_her_tashkent_line2_loads_joined` loads a player's real save in this shape and stays as it is.
- **One test extended, no new one:** `t6030_share_ends_one_stop_collapses_same_plat` becomes a table on lists alone, no network. It must show that two lists go into a circuit and come back the same for: an open line, two stops, one stop, one stop with both sides, no way back yet, an end open to any platform, a one-way stop next to an end, a both-ways loop, a one-way loop. It must also show what these become, and that none reads as a loop: Tashkent's shape, `[A,B,C] [B,A,C]`, `[A] [A,B,A]`.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`, each against master in the same run, any rise explained by function; gates; typecheck.
- `grep` finds none of the names in that landing's Deletes line, but for loops until C3.

## 14. Estimate and builder

Similar tasks, from launch to landing (`launches.jsonl`, `landings.jsonl`), checks and waiting included: T-7155 133 min (+90 -70), T-6030 180 min (+110 -76), T-7993 203 min (+99 -96), T-7864 331 min (+968 -319), T-8031 23 min (+90 -148, a plain clean-up).

- **C1: 150 min.** Can't usefully be cut smaller: half of it would leave an end stored once for some writers.
- **C2: 170 min**, with a stopping place in the middle if it runs over.
- **C3: 20 min for its first step**, 90 more if built.

So neither C1 nor C2 fits "about 90 minutes" by those records. Builder: **Opus** for all three. `TASKS.md` says so, against the planner brief's usual Neon, and a mistake here would be quiet: a pick lost at one end shows only when someone looks at that platform.

## 15. C2, new task: "Edits on a line name a stop by its place in the circle"

**Starts from:** C1 on master. A line stores each stop once, in two laps that follow one another (section 1), but edits still turn the two runs into a `Ring`, change that, and cut it into runs again, and many still look for the second copy of an end.
**Goal:** an edit names one stop by its place in the circle, and no edit looks for a second copy of an end on a line that isn't a loop. A player notices nothing; without it the old code for two copies stays, working on copies that no longer exist.
**Read:** sections 1, 4 (what still asks, and why) and 5 (run the grep again: line numbers will have moved).

1. `Ring` goes as a type. The circuit gives a place for (run, index), and back, by counting; `at`, `places` and `ends` go. `with`, `insert`, `insertions`, `past_end`, `without` work on the circuit's own entries, stops and waypoints alike, so `Ring.vias` and the waypoint loop in `recut` go too (section 7).
2. `cut` goes. Its tidying (an end can't be one-way; a stop that is no longer an end can't be open to any platform) moves into the exact edits that move an end, as one function. **It must not move into the worked-out runs**: `share_ends` never did it to normal lines, and doing so would change what they store.
3. `end_twin`, `pin_with_twin` and `OpenEnd.twins` go for open lines: there is no second copy to keep equal. `move_visit` keeps its balloon branch.
4. `drop_stops_where` and `remove_at` keep only their loop half, and that half and `put_in`'s insert change the lap's entries, not its runs. A loop's first stop taken off: the lap starts at the next stop, and the waypoints that stood before that stop come last, before the closing copy. If nothing else then needs `behind` in `near`, it goes. `waypoints_keep_their_place` keeps every expected value.
5. The doubled end cases in `one_way_variants`, `one_way_slot`, `slot_fits`, `slot_price.rs`, `ring_places`, `click_visit` and `end_past_turn` go where the question was "which copy". `plan_click`'s one-stop-to-two pair goes if `insertions` gives the same two runs.
6. `recut` still says where each stop went, for pick up and drop off only stations (`only_after`).

Safe place to stop: after step 3.

**Production files**
- `trainworld/sim/src/track/circuit.rs#*`
- `trainworld/sim/src/track/ring.rs#*`
- `trainworld/sim/src/track/runs.rs#end_twin#remove_at#drop_stops_where`
- `trainworld/sim/src/track/wasm/platforms.rs#*`
- `trainworld/sim/src/track/wasm/lines.rs#one_way_stop_in#end_line_at#set_line_exact`
- `trainworld/sim/src/track/wasm/stop_places.rs#ring_places`
- `trainworld/sim/src/track/wasm/slot_price.rs#*`
- the same three docs

**Done when:** section 13, without the two t7155 points, and:
- One game run on an exact line. Take off an end, extend past an end, open an end to any platform, undo each. One picture. If it can't be played in 2 runs, stop and report the shape you need.
**Estimate:** 170 min, Opus (20 more than first written, for the waypoints in steps 1 and 4).

## 16. C3, new task: "A loop's first stop is stored once"

**Starts from:** C2 on master. A loop's lap still holds the stop it closes at twice, first and last.
**Goal:** a loop's stop is stored once too, or a written reason why not. A player notices nothing. Worth it only for the code that goes, so stopping after the first step is a good result.

**Its first step decides whether it is built.** A circle's first copy holds the side trains leave by, a balloon's equals its last. Count on held saves the loops whose first copy differs from its closing stop in any other way, and list who reads that side: `runs_places` to `line_plats`, `stop_gap` (I2), `exact_platform_counts` (counts the first, not the last), `line_visits`, `LRS1`'s bytes. If every reader can take the side from the path, build it. If one can't, stop: the copy then holds something of its own, and the task closes with that as the reason.
Goes: `leave_copy`, `reclose_exact_loop`, the rest of `share_ends`, `share_run_ends`, `remove_at`, `drop_stops_where`, `end_twin`, `move_visit`'s balloon branch.

**Look at with it:** B's `grow_stem`, which adds a balloon's stem at both ends of a lap.
**Production files:** listed when the first step says it is built.
**Done when:** the first step's counts are in the report; if built, section 13 without the two t7155 points, and the balloon tests with their expected values unchanged.
**Estimate:** 20 min for the first step, 90 more if built. Opus.

VERDICT: simplest
