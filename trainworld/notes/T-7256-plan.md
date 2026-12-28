# T-7256: Shift-click makes a stop one way on loop lines too

**Call made mid-build, 12-28 07:55 (orchestrator, to t7256):** Good checks, and your reading is right. Two calls: (1) mend_tests.rs, t7181_weik_one_way_marks_survive_play: put master's old expectation back exactly (line_one_stops(84) is empty: line 84 is a one-way balloon loop, nothing to mark); the plan's line 54 was wrong, note it there. (2) Shift-click on a station off a one-way loop adds the stop: accepted, a one-way stop there is just a stop, and the hint says 'Click to add a stop'. Say so in notes/T-7256.md, no code. Your tree is rebased over master now. Run t7181 with --ignored once and t7256_shift_click_on_a_two_way_ring once, gates, and report. edit-work runs on the stack with the others, not here. Fate: done.

**Call made mid-build, 12-28 08:10 (orchestrator, to t7256):** Step 4's walk goes over the line's stop list (`d.stops`), not over the run the stop is served in: two neighbouring stops that are one way in different directions were put in the wrong order otherwise. Where the list leaves the stop out (`LineData::listed` drops a stop only the way back serves, on some lines), the plan's own walk over the run stays (wasm/lines.rs, the `!list.contains(&kept.serves)` line). Accepted, both; without the second the stop would go behind the line's end. Line 54 below is wrong for `t7181`: only `t6419` expects marked stops.

Read on master, 2026-12-28 (nothing run). Still true. **Touches `wasm/lines.rs`, held by T-7781: start after it lands.** The hover part
must not land alone, since it would offer a click that does nothing.

## Present state

On a loop run both ways (two laps, `runs[0]` and `runs[1]`):

- Shift-click on a stop of both laps already takes it out of one (`wasm/lines.rs#one_way_stop_in`, the `(Some, Some)` arm). It lasts
  (`t6423_a_ring_lap_made_again_keeps_its_one_way_stop`, `t7181_weik_one_way_marks_survive_play`).
- Shift-click on a stop left in lap 0 only returns 0: `if kept_r == 0 && is_loop { return 0; }`. That test was meant for one way loops,
  which have no second lap. A stop left in lap 1 only does go back.
- Shift-click on a station not on the loop adds it both ways: `wasm/platforms.rs#one_way_variants` gives nothing for a closed line.
- No hints: `stopMarkers.ts` excludes `closedLine()` twice, and `line_one_stops` is empty for closed lines.

## The rule

Shift-click does on a loop run both ways what it does on an open line. Only a loop run one way is left out: it has one lap. As on an
open line, the stop that starts and closes the list is not a middle stop: it stays both ways, with no hint.

## The change

1. `one_way_stop_in`: add `one_lap = is_loop && runs[1].is_empty()`. Use it in place of `is_loop` for `one` in the two stand-in branches
   and for the early return in the one-run arm. `is_loop` stays only where an open line's end goes to `one_way_end`.
2. Same function, `(Some, Some)`: the early return for an end holds for loops too (drop its `!is_loop`). Today that click searches and
   then puts the stop back in both laps (`autofill_in`'s `is_end`).
3. Same arm: on a loop, a lap keeps at least one stop besides the first (`exact_closed` needs 3 rows). If dropping the stop from a lap
   would break that, only the other way is a candidate; if both would, return 0.
4. The one-run arm's `pos` counts from the end of the other run, which is wrong once two neighboring stops are one way: laps
   `[a, b1, b2, d, a]` and `[a, d, a]` put b2 back between a and d. Instead: walk back from `i` in the kept run to the first stop the
   other run also serves, and insert right before that stop's last place there. Same line of code for open lines and loops.
5. `one_way_variants`: return nothing for a closed line only where `cand[1]` is empty.
6. `line_one_stops`: empty only where run 0 is closed and run 1 is empty. Fix its comment.
7. `stopMarkers.ts`: keep one flag from `LineStats` where `oneStops` is read, `oneLap = !!st?.loop && st.oneWay`.
   `canOne`: `!this.closedLine()` becomes `!this.oneLap`, a closed line needs 4 entries in `stops`, and its first stop is out.
   `shiftAdd`: `this.closedLine()` becomes `this.oneLap`. The other uses of `closedLine()` stay.
8. `docs/track-and-service.md`, "One-way stops the player sets": say "an open rail line or a loop run both ways", and that a loop's
   first stop stays both ways. `docs/track-rules.md` R49: the new test in its tests column; its words already cover this.

Deleted: the loop exceptions in 1, 5 and 6. About 25 lines. Waypoints need nothing: each is on one run already (R25).

## What the player sees

On a loop run both ways the hover now says "Shift click to stop one way only", "Shift click to stop both ways" and "Shift click to add
a one way stop", and the click does it. All three texts exist. Nothing changes on open lines, one way loops or saves.

## Checks (row "Trip figures, sim", plus typecheck and 1 game run for the hover)

- New test in `runs_tests.rs`, `t7256_shift_click_on_a_two_way_ring`, on `scenes::double_ring()`: b one way, then both ways (rows as at the
  start); b and c one way, then each back in ring order; the first stop, no change; a one way ring, no change; a station off the line
  goes in one lap. Neither lap ever drops below 3 rows.
- The same for step 4 on an open line: two neighboring stops one way, then the farther one back, in order.
- `t6419_...` and `t7181_...` assert that `line_one_stops` is empty on a loop: they now expect the marked stops. No other pinned value moves.
- `python trainworld/tools/agent_cargo.py test one_way`, then `test shift_click`, `test ring`, `test t7181`, then `test --full` (routes
  are picked for a click that did nothing before).
- `npm run typecheck`; one game run: hover, shift-click and shift-click back on a two way loop, one screenshot.

## Stop and report if

- A one way stop elsewhere on the loop changes direction when another is added or put back.
- Any test value moves other than the two named above.
- T-7781 changed how `one_way_stop_in` reads runs: reread before editing.

## Production files

- `trainworld/sim/src/track/wasm/lines.rs#one_way_stop_in`
- `trainworld/sim/src/track/wasm/lines.rs#line_one_stops`
- `trainworld/sim/src/track/wasm/platforms.rs#one_way_variants`
- `trainworld/app/src/map/stopMarkers.ts#*`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`

## From the check (12-28), part of the build

- One new test at most, and R49 keeps 5 named tests: put both checks (the two way ring, and the farther of two neighboring one way stops on an open
  line) into one test, and merge the two `t7496_*` tests in `wasm/perdir_tests.rs` for its place in the row.
- Built after T-7781: there the hover words are in `stationWords(id, op)`, not `hoverText`; keep `this.exact ||` in `shiftAdd`.
- Step 4: if walking back finds no stop the other run serves, the place is the end of that run (`runs[other_r].len()`).
- `oneLap` reads false on a broken one way loop, so the hover would offer a click that does nothing: read the line's own one way flag from the
  saved line, not from its drawn geometry, or leave the hint out while the line is broken. Say which.
- Commands: `npm run typecheck --prefix trainworld/app`, and `agent_cargo.py wasm` before the game run.
