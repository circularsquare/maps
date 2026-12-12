# T-6279 plan: every timed train on a line without end waits makes its next departure

**Mid-build call (12-12, orchestrator 11, from the Opus Code-written review artifacts/trainworld/claude-reviews/t6279.md):**
the PLAN CHANGE is accepted. `counted_locals_make_their_next_departure` keeps its late-trips assertion and replaces
"0 missing departures" with `drops(w) <= drops(w2)`, `w2` a clone with line `l`'s versions taken off
(`timing::take`). The fix must not make drops worse; it need not explain drops its versions never caused. Before
reporting, print where the 11 dropped departures fall (relative to `lat.stretch_starts(d)`, with `round_trip[lev]`,
`spare`, `line_tph[l][lev]`) and classify them as the review's section 1 says; report the class, don't fix it here (a
rate needing more than 13 trains is its own task). The save test reads the save's own day, not day 1 (review section 3).

Written 12-12 against master 6b5affd51 (T-6088 plans 4 and 5 landed), read only; nothing was run. Sim paths are under
`trainworld/sim/src/track/`. Source: notes/T-6088-cousins.md, cousin B. The shared invariant of the four cousin
landings and their order are in notes/T-6278-plan.md. T-6280's "check first" step is folded into step 1 here.

## The fault, from the code
- A timed train's trip is drawn `trip_len_var(.., var)` long (service.rs:396-411): the slot's trip, or its own run
  plus at least `TURN_MIN_S` (or the turnaround, where that is shorter), whichever is longer. Where its own version
  runs longer than that leaves room for, it is ready after the departure its train should take.
  - On a count line, `hand_over` (service.rs:952) gives it the departure after. The missed one finds no train and
    is dropped at the cap (:1035-1037), while money and riders still count it: a gap of two headways.
  - On an exact daily line or a headway loop (uncapped), the missed departure starts a train nobody bought.
- `floor` (timing.rs:568-614) is what keeps trains from this. Its two checks:
  - (a) A run's average stand (:574), which clears the slot's variants for the whole run.
  - (b) A per-train check (:590-599), but only for trains that are moved or lose stand to moves (`lost_at > 0 ||
    moved.contains`). It only runs for lines with moves (:581).
- **Gap 1:** an unmoved train whose own version runs past what the average allows is not checked.
- **Gap 2:** `floor` runs before `following` and `tail_follow` (retime, timing.rs:341-347). The versions those two
  install (a faster train slowed behind a slower one) are never floored at all.
- Headway lines on two-way runs are covered differently. `end_wait` (`own_ends`, timing.rs:415) stands them whole
  headways more, so (b) is enough there (`own_end_slot`, :381).

## Simplest model and invariant
- **Invariant: on a slot with no end wait (`!own_end_slot`: count lines, exact daily lines, loops, lines run one
  way), every trip's train is ready by its departure plus the slot's unvaried trip
  (`trip_len_var(.., var) <= trip_len_var(.., 0) + HANDOVER_TOL_S`).** Its fleet and rate are sized on that trip
  (T-6278's invariant).
- **Model: one per-train rule, `late_trains`, applied after every pass that installs versions.**
  - The rule: a timed train whose own version leaves it less than `need` at its last stop runs the slot's timetable
    alone. That is today's per-train check (b), unchanged.
  - On `!own_end_slot` slots it checks every departure. On own-end slots, it checks only moved and lost trains, as now.
  - It runs in `floor`, where (b) runs now, before `following` reads the slower trains as they run. It runs once
    more after `tail_follow`'s install, for the versions `following` and `tail_follow` added. Nothing is timed
    against those versions after that.
  - Rerunning it on the same lines changes nothing.
- The average check (a) stays as it is. It decides whether a run is timed at all, on the phase argument in its doc
  (t2233-passing-map's 30/10).
- **Why nothing simpler works:**
  - An `end_wait` for count lines would lengthen their round trip and lower their rate, moving every departure.
    timing.rs:411 rules it out.
  - Capping in `hand_over` already happens (plan 5). It is what turns the late train into a dropped departure.
  - Letting a late train push its next departure later breaks "a pure function of the pattern" (lattice.rs:390)
    that every window relies on.
- **The same choice as before:** T-4546 already sends a moved train that would be late back to the slot's timetable.
  This extends it to unmoved ones. The cost is a possible timetable pass on plain track (an express drawn through a
  local) where that train's waits were needed. Stop rule 2 watches for it.

## Steps
1. **Count first (no production code, about 10 min).** New ignored test `t6279_late_timed_trains` (wasm/mend_tests.rs,
   shape of `t6088_her_day118_one_tram_drawn`). Saves: `city_saves()` (NYC, Tallinn day 77) and `day118_tram()`
   (her Helsinki day 118). For each save print:
   - Per running rail line with no headway (`auto_of` None, count or exact daily), over one local weekday of
     `line_trips`:
     - the trips with `var > 0` whose `trip_len_var(var)` is more than `trip_len_var(0) + HANDOVER_TOL_S`, and by how
       many seconds at most;
     - for count lines, the departures `run_deps` lists that `line_trips` lacks outside one round trip after a stretch
       start. Reuse `check_drawn_fleet`'s walk (tests.rs:15), changed to return that count instead of asserting it.
       Its callers assert the count is 0.
   - **For T-6280:** the headway lines (`auto_of` Some) with `runs_own_weekend(l)` and any `end_wait > 0`, by id.
   - Print the same late count in `counted_expresses_never_run_through_locals`'s count cases (timing/tests.rs:108).
   - Paste the output into notes/T-6279.md.
   - **Stop rule 1:** if all three saves and all those count cases show 0 late trips, stop and report. Nothing a
     player meets is known; the orchestrator decides whether to close the task.
2. **Code** timing.rs: `late_trains` from `floor`'s per-train part, with the wider filter on `!own_end_slot` slots.
   - Lines without moves are checked too. `lats[l]` must be Some; `train_lost` already returns empty for them.
   - It also clears `timed` where no versions are left (floor :610-612).
   - `floor` calls it, and so does `retime` after `tail_follow`'s install for the redone lines.
3. **Tests, docs, gates** (`--change fix`), and the ignored test again: it must print 0 late trips and 0 drops on
   all three saves.

## Readers, from a search (owner in brackets)
- `floor` [timing.rs:568]: called at timing.rs:341 only.
- Versions it drops [`Run::pattern`, `Run::vars`; read through `var_at`, service.rs:115]:
  - service.rs:919 (`run_deps_with`);
  - timing.rs:477 (`end_waits`), :595 (floor);
  - tripkey.rs:84 (keys);
  - kept.rs:463 and wasm/service.rs:133 (the renderer's profile table).
  - Dropping a version is what `floor` already does to moved trains, so no reader changes.
- `timed` [install, timing.rs:622]: timing.rs:611 (floor), :360 (retime), service.rs:895 (`run_deps_with`), :462
  (end_waits).
- `own_end_slot` [timing.rs:381]: :456, :474, :574, and the new filter.
- `check_drawn_fleet` [tests.rs:15]: mend_tests.rs:1398, :1404, :1407 (they assert its new drop count is 0).

## Deletes
- `floor`'s per-train block (moves into `late_trains`), and its `built.moves` non-empty gate (:581).

## What the player will see
On a line set by train count, a train that waits at passing stations long enough to miss its turnaround no longer
loses its next departure. Today that departure doesn't run, and the line shows a gap of two headways there while
riders and costs count the train. The same holds on exact daily lines, which today start an extra train for it.
The late train now runs the line's usual timetable for that trip. Its stop times at passing stations can shift by the
waits it no longer makes. Step 1 says how many trains on her NYC, Tallinn and Helsinki saves this touches. No new
control or text, no rule change, no ack. Changelog `--area schedule --fix`: "Trains on lines set by train count no
longer miss their next departure after long waits at passing stations." Note: fixes a released bug.

## Edit time
- No whole-world scan. Per redone line in a timing cluster, one pass over its reference day's departures per run and
  slot (cached in `Built::days`), twice per retime. Lines with moves already get this pass. `retime` redoes only
  clusters whose key moved.

## Derived state
- None new. Versions are derived at every retime and never saved, as now.

## Production files
- `trainworld/sim/src/track/timing.rs#floor#late_trains#retime`
- `trainworld/sim/src/track/timing/tests.rs#counted_expresses_never_run_through_locals#counted_locals_make_their_next_departure`
- `trainworld/sim/src/track/tests.rs#check_drawn_fleet`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t6279_late_timed_trains#t6088_her_day118_one_tram_drawn`
- `trainworld/docs/track-and-service.md` "The floor" (in the T-3346 stage 2 section): every train of a line set by
  count or exact daily, checked after all the timing passes.
- `trainworld/notes/T-6279.md`: step 1's counts (and T-6280's line list).

## Tests and done command
- **`counted_locals_make_their_next_departure`** (timing/tests.rs, not ignored):
  - Fixture: `shinkansen()` with the count cases of `counted_expresses_never_run_through_locals`, passing tracks at
    B-F.
  - For local and express: no late trip as in step 1, and `check_drawn_fleet(l, 1, 1, true)` reports 0 drops.
  - Must fail on master in at least one case. If master passes them all, step 1's real-save count is the evidence:
    keep the test as the invariant's check, and say so.
- **Must stay green:** `counted_expresses_never_run_through_locals`, `every_local_waits_for_its_express`,
  `headway_locals_make_their_next_departure`, `a_moved_morning_hour_is_timed_too`, and
  `a_local_moved_later_keeps_its_runs_other_timetables`.
  - **Stop rule 2:** if any of these gets bad passes or lost trains, stop and report the case and the counts. That is
    the trade-off between a late local and an express drawn through it, and it goes to the orchestrator.
- **Any other test that fails:** stop at the first one and report it (expected, got, your read).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (budget row "Trip figures, sim").
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6279_late_timed_trains -- --ignored --nocapture`
- `node trainworld/checks/gates.mjs --change fix`
- **Stop rule 3:** the orchestrator's NYC figure diff at landing compares with master in the same run. Expect only
  the lines step 1 lists to move. A line step 1 doesn't list moving: report it.

## Estimate and builder
- Similar: T-6088 plan 5 (sim, save test plus fixture, about 70 min as estimated), T-6197 27.4 min.
- This: a 10-minute count over three save loads, about 30 lines moved and widened in timing.rs, one test, a helper
  change, docs, the full suite: **about 50 min** (about 15 if stop rule 1 ends it).
- **Builder: Claude Opus** (non-track sim code, a design trade-off near stop rule 2).

VERDICT: simplest
edit time ok
derived state: none
visible: on count and exact daily lines, a train late from passing waits keeps its next departure (no two-headway gap, no extra train)
gaps: if the floor costs a timetable pass somewhere (stop rule 2), the choice goes to the orchestrator
