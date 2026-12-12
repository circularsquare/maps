# T-6283 design: on a normal line the game picks the stop order (12-12, read-only round)

**Plan check (Neon, notes/T-6283-check2.md): PASS WITH FIXES. The builder applies all five, which override section 8 where they differ:**
1. `sort_stops` on an unchanged line returns `self.noop()`, not 1 (1 reads as a refusal in the app and swallows the next Undo); `clockEdits.ts` returns `{ r, noop: r === 0 && a.last_noop() }` for it, as for other edits.
2. Trigger the Finish sort inside `tools.ts`'s `active !== this.editingLine` effect through `queueStopEdit`, not in `exitNow`: it then waits for queued clicks, runs before `finalizeLineCrossovers` charges crossovers, and catches every way of leaving the tool.
3. Keep the starting stops as a private `editingStart` on `Tools` beside `editingLine`, not `lineDraft.start` (nine writers would have to keep it).
4. The new rule row is **R77** (R76 is T-6332's).
5. Done: `agent_cargo.py test --full`, `npm run check --prefix trainworld/app`, one game run showing Finish reordering a normal line, `node trainworld/checks/gates.mjs --change feature`.

Her 12-12 words: "i think the order in which we click sotps should actually in general not matter. in nonexact
mode. it should just take the best path, or at least something in that direction, rather than taking into account
click order". Sources: docs/track-rules.md (principle, precedence, D4, R47, R49, R50, R51, R71, R75, E9, E23),
notes/T-6283-plan.md, -check.md, -diagnosis.md, -diagnosis2.md, the t6283 tree read through git (its diff and its
untracked notes/T-6283.md), wasm/lines.rs `sort_stops`/`best_runs`/`slot_cands`, wasm/scan_tests.rs, app
map/tools.ts `exitNow`, game/lineActions.ts `toggleEditStops`, LineInspector.tsx. Nothing was run.

## For Anita

- On a normal line, the stops you click become a set, and the game puts them in the quickest order it finds. Exact lines don't change: they keep the order you give them.
- Re-sorting the whole line after every click would make each click and each hover about 15 times slower on a long line (about 3 s instead of 0.2 s on the 49-stop NYC test line). So it happens once, when you press Finish on Edit stops. While you click, each new stop still goes wherever the line is quickest, as now.
- When you finish, the list may reorder. Undo puts your order back. If you dragged the stops into an order yourself, Finish leaves it alone, and Sort stops hands the order back to the game, as now.
- The "keep the clicked order on loops" build (Astra's tree) is dropped. The parts kept are its test layout of a city loop and a fix that makes Sort stops list loop stations in the order trains reach them.
- R75, which you said yes to ("adding a stop moves no other stop to the other trip"), only made sense for the old goal, so I'd drop it.
- The players' bad routes (about 100 km past the end, going around the loop again, a station listed twice) don't happen on the test layout, before or after. They need Noyaxae's save and are best moved to their own task.
- About 100 minutes of one agent, one landing.

## 1. The model, and what "best" means in the code

**Model.** On a normal (not exact) line the player chooses which stations are stops, plus anything set by hand: a
picked platform, a shift-click one-way stop, a dragged order. The game owns the rest: the order, and which trip
(outward or return) stops at a one-way station. This is already the principle at the top of track-rules.md ("What
the player set stays; the rest is quickest", her 12-09): a plain click names no place in the order, so its place is
the game's. The old T-6283 goal (keep the clicked order on loops) was a departure from that principle, and it is
dropped.

**"Best" today**, all on the one router:
- Price: the quickest full round trip in seconds (R21). That counts running time, a dwell at each stop, turning back
  at the ends, and reversing partway at its real time. A new crossover counts only where it saves more than 20 s
  (D1). An Auto stop leans 1.5 s toward the least-used platform, and a tie keeps what the line had (0.05 s).
- Which trip stops at a one-way station: the trip that passes it on the line's route (R50). A station neither trip
  passes goes to the trip with the quicker round trip (E23).
- A click: the new station is tried in every place in the order and on every platform, and the quickest wins (D4).
  No other stop moves (R47).
- Sort stops (R51): adds the stations back one at a time, each in its quickest place, one-way stations last. It keeps
  the old order unless the new one is quicker. This is a good search, not a proof that the order is the quickest
  possible.

**Where click order still matters on master.** A click places only the new stop. Each earlier stop's place was chosen
when the line was smaller, so two click orders can end as two different lines. Sort stops is the same search run in a
fixed order, so it removes that dependence (up to its own tie rule).

**Invariant for this task:** when the player finishes editing a normal open line's stops, the order is Sort stops'
order, unless the clicked order is quicker. Clicking the same stations in a different order then gives a line at
least as quick as Sort's, and on the test layouts the same round-trip time.

## 2. Should every click apply Sort stops' order? No: once, at Finish

Measured on the real NYC save, line 1 (49 stops), natively (T-6123's close; budgets in wasm/scan_tests.rs):

| Action | Cycle routings | Whole-world scans | Wall time |
|---|---|---|---|
| Stop hover (the click's dry run) | 56 | constant, single digits | 0.16 s |
| Stop click | 58 | constant, single digits | 0.20 s |
| Sort stops | 1,319 | constant, single digits | 2.99 s |

- **Sort after every click (A).** Sort itself adds no whole-world scan per stop, so it passes the plan check's
  question 2. Its work grows with the cube of the line's stops, while a click's grows with the square. The hover
  preview must equal the click (`t5685_click_path_is_the_commit`), so it pays the same price.
- On NYC line 1 the sort would be about 93% of each click's wait (2.8 of 3.0 s), and the same of each hover's. That is
  about 15x today, and the browser's WASM is slower than this native figure.
- Stop-edit speed is the beta's top complaint and an exit condition (T-6311, "edits within 20% of 0.4.7"), so A is
  out. On short lines A would be cheap: scaling the measured figures gives about 3x a click at 10 stops and 6x at 20.
  But a rule that depends on line length is one a player can't predict.
- **Sort once when editing ends (B, recommended).** Clicks and hovers stay as fast as today. When the player leaves
  Edit stops on a line whose stops changed, the app sends one `sortStops`. That costs the same as pressing Sort
  stops: about 3 s natively on NYC line 1, an estimated 0.1-0.3 s on a 10-20 stop line. If the order changes, trips
  are calculated once more.
- **Do nothing (C).** Keep master's click rule and the Sort stops button. This costs nothing, but click order keeps
  mattering. It is the fallback if she doesn't want the list to reorder at Finish.

One honest point on B: on the reported island loop, both orders (L1 then L3, or L3 then L1) take the same time, so
Sort keeps the clicked line and nothing visible changes there. B matters where an early click traps a later one into a
slower order (branches, one-way pairs, loops in the middle). No player report shows such a trap yet. Her words ask for
the rule, not a fix of a report, which is why B is still the pick.

## 3. Exact mode

Unchanged. Clicks don't move other stops (R47, T-6019). "Add a stop after" places a stop exactly. Numbered rows stay
as R71. Exact lines have no Sort stops, and `sort_stops` already leaves them alone. Noyaxae's "Balmoral added a second
time" in exact mode is a bad-path bug (section 7). The tree's exact test passed on master once its count was
corrected, so it does not reproduce that bug.

## 4. The tree's work (.tw-trees/t6283)

| Part | Fate | Why |
|---|---|---|
| Fixture `city_loop` (two-track island loop with End on a branch; one-track one-way teardrop) and `city_lap` (each loop direction run at most once, counted on the live pieces after automatic crossovers split them) | keep | The guard for "the loop runs once" (her "AXBC goes around once"). It does **not** reproduce a bad path: on master its only failures were the click-order checks. |
| Sort stops fix: one-way stations replayed in the order the trains first reach them on the current path (lines.rs `sort_stops`, the `first` map) | keep | Master gave [F, M, L3, K, L1] for [F, M, L1, K, L3] on the teardrop, a tie listed out of travel order. Under B, Sort's result is what players get at Finish. |
| Append-only clicks on loops (`click_slot`, `loop_station`, `Slots`, `slot_orders`' `all` flag, the `append` paths in platforms.rs `plan_click`, and the `t6283_balloon_click…`, `t6283_exact_platform…` and `t6283_passing_tracks_are_not_a_ring` tests) | goes | It existed to keep click order. It also caused most of the tree's full-suite failures, including `t6073_auto_crossovers_off_keeps_existing_track_order`. |
| Kept trips (`autofill_in`'s `keep_split` parameter at every caller, the `kept` branch, the `available` stand-in check, `swap_in` dropping instead of renaming) | goes | This is R75's code. No trace showed an earlier interior stop changing trip: run 1's single-track trace and run 2's island trace both moved only former ends, as R22 requires (diagnosis 2). The stand-in patches only repaired what kept trips broke (T-3651 click orders, still-failing `t3605_side_by_side_stations_are_stops_of_their_own`). |
| `t6283_exact_loop_clicks_add_no_second_visit`, `t6283_passed_add_takes_the_passed_stations` | goes | Both pass on master and reproduce nothing. Write them again from a save that shows the bug. |
| Tree docs and changelog item t6283-1 | goes | Rewritten below. |

**R75 under re-sorting.** It no longer makes sense. It fixed each stop's trip at the click that added it, so that
later clicks couldn't reshuffle the line. Under this model the trips belong to the game. Sort at Finish decides them
again, and in between R50/E23 decide them by price, as on master. Its second half ("a former end stays on the
outward trip") was for an old-end move that run 3's trace showed doesn't happen ("L1 stayed at index 2 on both
runs"). Drop the row. She approved it 12-12 under the old goal, so it goes to her as a note, not a silent removal.

**Start the build fresh from master.** Copy two hunks from the tree with `git diff`: the fixture with `city_lap`, and
the `sort_stops` `first` map without `Slots`. Then discard t6283 through `checks/agent-tree.mjs`.

## 5. Rule rows (docs/track-rules.md)

Exact text, with a plain gloss for her under each.

- **Principle, last two sentences** (lines 32-33), old: "On a normal line a partway reversal is priced like any other
  turn and taken when it is quickest. Existing stops keep their order." New: "On a normal line a partway reversal is
  priced like any other turn and taken when it is quickest. While the player clicks, the stops already on the line
  keep their order; finishing the edit puts them in the quickest order (R76)."
  - Plain: while you click, nothing jumps around; when you finish, the game tidies the order.
- **Part A, D4 paragraph**, new: "In NIMBY Rails and Transport Fever 2 a clicked stop goes where the player puts it in
  the list; here it goes in the quickest slot, and on a normal line finishing the edit puts every stop in the quickest
  order (R76, Anita 2026-12-12)." The D4 row stays as it is.
  - Plain: a click puts the station wherever the trip is quickest, not at the end of the list.
- **R47**: text unchanged ("A stop edit keeps the order it is given; the line's other stops are reordered only by
  Sort stops."). The check column adds the new test.
  - Plain: adding or removing a stop never moves the others; only Sort stops reorders them, and Finish now runs it for
    you.
- **R51**, new: "Sort stops re-adds each station where the round trip is quickest, one-way stations last in the order
  trains reach them, and keeps the old order where that is quicker." (29 words)
  - Plain: Sort stops builds the line again one station at a time, each where the trip is quickest; stations trains
    can pass only one way go last, in the order trains get to them; if your order was already quicker, it stays.
- **R76** (new, rule), "Finishing a stop edit on a normal line runs Sort stops once, unless the player dragged the
  line's order." Code: `app/src/map/tools.ts` `exitNow`; `wasm/lines.rs` `sort_stops`. Check: `wasm/tests/route_tests.rs`
  `t6283_finish_order_does_not_depend_on_clicks`.
  - Plain: when you press Finish, the game sorts the stops once, unless you dragged them into an order yourself.
- **R75**: deleted (section 4).
- **Unchanged**, with the reason:
  - R49: a shift-click one-way stop is set, and Sort keeps it because its base runs carry `one` stops.
  - R50 and E23: they decide trips by price, as the model wants. The tree's rewording goes.
  - E9: a one-way loop or a balloon runs one lap.
  - R71: exact rows.
  - D4 row text.
- **Precedence:** R76 is level 3 (the quickest automatic choice) for the places the player didn't set. A dragged order
  and set stops are level 1 and win.
- **Elsewhere:**
  - track-and-service.md: the Sort stops and one-way-station sentences (~1594-1599); add Finish.
  - ui-building.md: the Edit stops paragraph near "Stop order by hand" (~1214); Finish sorts.
  - DECISIONS.md: the Fable v0.5 entry's "stops on a loop keep the clicked order (T-6283)" becomes "a line through a
    loop takes the quickest path (T-6283)". That is the orchestrator's edit.
  - No wiki page mentions click order or Sort stops.

## 6. What the player will see

1. Edit stops on a normal line and click stations in any order. Each station goes where the line's round trip is
   quickest, and the hover shows where, as today. The stops already on the line stay where they are while you click.
2. Press Finish (or Enter, or switch to another tool or line). If you added or removed stops, the game puts all of
   them in the quickest order it finds, the same as pressing Sort stops. The list may reorder, and which trip stops at
   a one-way station may change. If the order changed, trips are calculated again. One undo puts back the order you had.
3. If your order is already as quick, nothing changes and there is no extra undo step.
4. If you dragged stops into an order, Finish leaves it. Sort stops still shows on that line while you edit, and
   pressing it gives the order back to the game, as today.
5. The Sort stops button otherwise stays as today: it shows while you edit a line whose order you dragged, or whose
   trains reverse partway. It does at once what Finish does at the end.
6. Exact lines: no change. Stops stay in the order you place them, and there is no Sort stops.
7. Lines that close on themselves (a ring, or a line turning around a loop at its end): no change. The track already
   fixes their order, and Sort stops doesn't touch them.
8. Speed: clicks and hovers as now. Finish takes about 3 s more on the 49-stop NYC test line (measured natively; the
   browser is slower), and well under a second on a line of 10-20 stops (estimated). It only happens when the stops
   changed.
9. No new buttons or messages. One changelog item (lines): "When you finish editing a line's stops, the game puts
   them in the quickest order, as Sort stops does. A line whose stops you dragged into order keeps it."

This changes how lines route, so it gets an ack.

## 7. Not fixed here: the reported bad routes

Three player reports stay open after this change:
- Running about 100 km past the end, or going around the loop again (Noyaxae 1581238422339723305).
- A loop station added twice in exact mode (same message).
- "N stations passed" refused with "No track joins these stations in this order" (weik 1581297024035328060,
  1581301243505156271).

None of these shows on the tree's layouts on master, and nothing in this design fixes them. This change only adds a
Sort at Finish. If Noyaxae's line is a balloon (a loop at its end), Sort doesn't touch it at all. Per diagnosis 1,
the next step needs Noyaxae's beta save with the city-loop line (Balmoral, McCulloch, Seaford) plus the diagnostics
download, and weik's save. Suggest a new task for these, waiting on the saves, with the fixture from section 4 as
its starting layout. If the fault turns out to be in the router, it touches T-6299's net/cycle.rs.

## 8. Build: files, estimate, stop rules

**Production files** (for `--files`):
- `trainworld/sim/src/track/wasm/lines.rs#sort_stops` has two changes:
  - (a) The tree's `first` map: one-way stations are replayed in the order trains first reach them on the line's path.
  - (b) When the sorted runs equal the line's runs and `hand` is already false, return 1 without committing. Then
    Finish on an already-quick line adds no undo step and calculates no trips. The button gets the same, which is
    better.
- `trainworld/app/src/game/ui.ts#lineDraft` gains `start: number[]`, the line's stops when editing began.
- `trainworld/app/src/game/lineActions.ts#toggleEditStops` sets `start`, as does the new-line start if it sets
  `lineDraft` elsewhere.
- `trainworld/app/src/map/tools.ts#exitNow`: when the tool was "line" on line `d.line`, check four things: the line is
  a rail line, it is not exact, `hand` is false, and its stops now differ from `start`. Then send
  `{ op: "sortStops", line }` through the same edit queue. `sort_stops` already skips loops, buses and ferries.
- `trainworld/sim/src/track/wasm/tests/route_tests.rs#city_loop#city_lap#t6283_finish_order_does_not_depend_on_clicks#t6283_sort_lists_loop_in_travel_order`
- Docs: `trainworld/docs/track-rules.md`, `trainworld/docs/track-and-service.md`, `trainworld/docs/ui-building.md` (section 5).
- Changelog via `tools/changelog.py add` (section 6). No in-game strings added or changed.

**Tests (after the change, checking the invariant):**
- `t6283_sort_lists_loop_in_travel_order`: the tree's teardrop check. Clicks First, Mid, L1, K, L3, then
  `order_stops` [F, M, K, L1, L3], then `sort_stops`. Expect [F, M, L1, K, L3] with `city_lap` true.
- `t6283_finish_order_does_not_depend_on_clicks`: on both shapes, three click orders after First and Mid: the
  reported one, with the two loop stations swapped, and with End before the loop stations. Each is followed by
  `sort_stops`. Every order must give the same `line_cycle_cost` within 0.001 s and `city_lap` true.

**Budget:** "App logic" (typecheck, plus one game run showing Finish reordering a line), plus
`agent_cargo.py test --full`, because Sort's results in older tests may move. Not needed:
- an edit_bench run, because clicks don't change, and the scan test's "sort" phase already bounds Sort;
- a NYC figure diff, because nothing moves on load.

**Estimate:** similar finished work took 85 minutes (T-5686, Sort stops) and 109 minutes (T-6073). This change is
about +170/-10 lines, mostly the copied fixture, plus one full-suite run: **about 100 minutes of one Astra agent, one
task, one landing.** If Astra stays on sim/ only, the app part (about 15 lines in three files) is a 20-minute Sonnet
builder after it.

**Stop rules:**
1. After change (a), the teardrop Sort still lists L3 before L1, or `city_lap` is false: stop and report the trace.
   That points at the router, which is T-6299's file.
2. Two click orders give round trips more than 0.001 s apart after `sort_stops`: stop and report both orders and
   their seconds. That would mean Sort depends on the order it is given. The next step would be a fixed replay order,
   which moves older Sort tests and is her call.
3. An existing test's expected Sort result changes: stop and ask with the test name and both results (CLAUDE.md).
4. The scan test's "sort" budget is exceeded: stop.
5. No fixtures for the reported bad routes, and no extra shapes: that is section 7's task, from a save.

## Asks (for the orchestrator to put to her)

- Sort once when you press Finish (my pick), sort after every click (about 15x slower clicks on long lines), or leave
  it to the Sort stops button?
- R75 ("adding a stop moves no other stop to the other trip", her 12-12 yes) belonged to the old goal. Dropping it
  unless she wants it kept.

VERDICT: simplest affordable: on a normal line the game owns the stop order, a click goes in the quickest place, Finish runs Sort stops once; drop the tree's append mode and R75, keep its fixture and Sort fix; bad routes need a save.
