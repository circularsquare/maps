# T-6279 design round after stop rule 2 (12-12, read only)

Read: plan, mid-build call, review t6279.md, the tree's diff and notes/T-6279.md (by git), master timing.rs
(`own_end_slot`, `slot_stand`, `own_ends`, `end_waits`), settle.rs `drawn_trip`, notes T-3929 "Left", T-5536,
T-6088-cousins B and D. Nothing was run.

## 1. The premise the failures disprove
The plan took a late local's own passing waits as spare, with the slot's averaged timetable a safe fallback whose only
cost is shifted stop times. In fact the local is late by exactly the waits that keep the express behind it (12/9: 32
local trips a day 114 s over; 9/6: 243 s), and the averaged timetable has bad passes (already in T-3929 "Left" and
T-5536). A count line has spare 0, so nothing absorbs those seconds: at a fixed rate a late local either keeps its
wait and drops a departure (master) or drops the wait and the express runs through it (the tree).

## 2. Simplest model that gives both
- Real timetabling and NIMBY Rails: the overtaking wait is written into the local's schedule, and the turnaround
  (recovery) time is sized so the slowest working still makes its next one. With a fixed number of units, the
  frequency gives way.
- Here that is T-3931's rule for headway lines ("each train's round trip budgeted on its own weight", her 11-21),
  extended to count lines: `end_wait` for count lines too, in seconds, the largest overrun of any timed train
  (`trip_len_var(var) - (prof + slot_stand)`, the same measure as the tree's `late_trips`). `round_trip_at` already adds
  it, and `settle_train_counts` already reads `round_trip` (`drawn_trip`), so the count's rate drops by just that much.
- Stored once (`end_wait`, already in `cluster_key`), not checked and dropped after the fact: `floor`'s per-train
  check becomes a tautology on count lines and `late_trains` is not needed.
- **Invariant (T-6278's, applied to count lines): every timed trip fits the round trip its line's rate and fleet are
  sized on: `trip_len_var(var) <= prof + slot_stand + end_wait + HANDOVER_TOL_S`, with each train keeping its own waits.**
- Cost: a rule a player reasons about (a count gives fewer trains per hour on a local that waits for expresses), so it
  needs an ack. Count lines run every edit's loop once more: rate -> headway -> passing pattern -> waits -> `end_wait`.
  For headway lines that loop is closed because whole headways move no departure; for count lines it needs
  `keep_end_wait`'s rest-when-long-enough rule to settle. Figures move only on lines with an overrun: none on NYC (0
  late trips on master), so no NYC figure shift.

## 3. The three failing tests
- `counted_expresses_never_run_through_locals` and `t4858_single_passing_station_times_express_after_it`: they check
  something a player sees (an express drawn through a stopped local). Keep.
- `a_moved_morning_hour_is_timed_too`: its first assertion (every 5-6 local has a variant, `var > 0`) checks a
  mechanism. It fired before the test's own bad-pass check ran. Under the general fix, drop that half and keep the bad
  passes and lost-train checks. On master it passes, so leave it alone if the tree is backed out.

## 4. What to do
- As stated (keep the next departure, no run-through, rate unchanged) the goal can't hold. Back out the tree's
  timing.rs change and the new `counted_locals_make_their_next_departure` test. Master keeps passing waits, so a late
  local drops a departure now and then: a two-headway gap at that terminal, still counted in costs and riders
  (cousin D). With the tree's change she'd see an express run through a waiting local on the map instead: worse,
  and more visible.
- The evidence that a player meets it at all is thin. On master, NYC day 1 had 0 late trips. Tallinn and Helsinki
  were counted on master only at day 1 (the review: possibly old era patterns), and at their own days only after the
  fix, where 0 holds by construction.
- Steps: (1) in the tree, restore master's `floor`/`retime` (keep `check_drawn_fleet`'s drop count and
  `load_with_clock`) and run `t6279_late_timed_trains` at each save's own day (about 10 min); paste it into
  notes/T-6279.md. (2) If every count is 0, close T-6279 with that table, add a DECISIONS line (count lines keep passing
  waits; the general fix is the count-line `end_wait`), and file that fix as an ack for her. (3) If any count is above
  0, that fix is a new task (not T-6279's tree): timing.rs `end_waits`/`own_ends`/`own_end_slot` (count slots sized in
  seconds), and drop the "Count lines keep theirs" sentence at timing.rs:411 and its docs line. Tests: the fixture's 6
  count cases with 0 late, 0 bad passes and 0 drops caused by versions. Opus, about 90 min (T-3931's own-waits landing:
  108 min).

## 5. Helsinki lines 7, 66, 67 and the 13/9 local: two causes, not one
- 13/9 (fixture, a fresh world, weekdays): its round trip of 8504.55 s is 29.5 s more than 13 headways (8475.02 s),
  so the rate needs 13.045 trains; likely settled on a round trip that timing then lengthened. A player sees about 11
  departures a day missing on a 13-train local (a two-headway gap every 2-3 hours), still charged.
- Helsinki at day 118 (72, 210 and 305 drops a day, the same without versions): day 117 was clean in plan 5's test, so
  118 is probably the Saturday and these are T-6281's stale saved weekend rates (cousin D: Line 61 charged at 9.84/h
  while one tram runs 4.56/h). A player sees weekend gaps on those lines while costs count the full rate, until she
  edits them. Check: rerun at day 117. If clean, T-6281 already covers it.

VERDICT: the goal can't hold at a fixed rate; back out late_trains, keep master's passing waits, and file the count-line end_wait (rate gives) as an ack.
Next: run t6279_late_timed_trains on master's timing at each save's own day; close T-6279 if every count is 0.
