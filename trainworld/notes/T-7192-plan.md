# T-7192 plan: lines set by train count overtake in both directions

Written 12-19 against master 513fcc311, on top of the state notes/T-7185-plan.md leaves. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing was run.

**Two departures from the task text, said plainly.**
- **Moved trains are left out.** The Context names them, the Goal doesn't. A moved train whose own waits don't fit
  still runs the averaged waits on its own (T-4546's per-train floor). It is under "Not asked for".
- **One rule, so it does a little more than asked.** A count line's trains stand longer at an end so that *every*
  local makes its next departure, as on headway lines. So count-line locals that today leave service at the end
  (notes/T-3931.md "Left") stop doing that, and those lines run a little less often with the same trains. That
  changes a capacity rule a player reasons about, so the orchestrator files the ack. Goals: none made less true; no
  refusal or rollback added.

## Cause (master)
`timing::floor`: on a line `own_end_slot` doesn't cover (it covers headway lines only), a run whose trains on their own
waits would on average stand under `TURN_MIN_S` at the far end loses its variants, so that whole direction runs the
slot's averaged waits. Those are timed for the plan's best phase. The late direction runs at another phase (T-3929:
the return run leaves where the round trip leaves it), so its locals leave just ahead of the express. That is the
"one direction" report (notes/T-4369.md; notes/T-5536.md 11/12). The round trip is sized on the averages, so the
late direction has no room.

## Simplest model and invariant
- **Invariant: on a line whose departures follow its own round trip or headway, no run ever runs the averaged waits;
  each end stands long enough that the latest unmoved train, on its own waits, makes its next departure.**
- That stand already exists, stored once: `LineSvc::end_wait` (`timing::own_ends`), in the round trip and so in a
  count line's rate through the settle. This only widens who gets it:
  - a headway line: whole headways, as now (its trains are bought, its departures don't move);
  - a count line not paced at a merge: seconds (rounded up to `STEP_S`). Its fleet is fixed, so the round trip grows
    and the rate falls. Its return offset (`off_at` in `Service::lattice`) adds run 0's `end_wait` so the return
    trains really get the stand. Headway lines add nothing there: whole headways move no departure.
- `floor`'s run-level drop stays only for what `own_end_slot` still leaves out: a count line paced at a merge (T-2973:
  a longer stand would need the merge's pace to slow) and a daily timetable. Both are rare at passing stations.
- Why nothing simpler: a per-train floor on count lines was tried (T-4369: every late train falls back, 10/30 got
  worse). Dropping the floor alone makes most of the late direction miss its next departure and stand a headway at the
  terminal (T-3346's 30/10 jam). Sizing count lines on the all-phase mean in `Plan::best` (T-5536's idea) doesn't make
  the late direction fit (its phase can be worse than the mean) and moves every count pair. Moving stand between the
  ends works only when both ends' slack together covers it (it didn't at T-3931's 10/30). Storing the waits the round
  trip is sized on needs them before departures are placed, the loop T-3931 avoided. `end_wait` already lives with that:
  derived, kept across rebuilds with the same ends, resting within 5% (T-4442), at most two rounds (`OWN_END_ROUNDS`).
- **Track rules: rows added 0, removed 0.** No row in docs/track-rules.md covers overtakes, round trips or end stands
  (R28's 60 s minimum is unchanged). The rule lives in docs/track-and-service.md.

## What the player will see
On a line set by number of trains that shares track with a faster line, the slow trains now wait at passing stations
in both directions and the fast trains pass them both ways. Before, one direction often ran average waits and the
fast train was drawn stuck behind the slow one. Where a slow train's waits leave it too little time at the end, that
direction's trains all stand that much longer there: the round trip grows, usually by a minute or two, and the line
runs a little less often with the same trains. The line panel's round trip and trains an hour show it, and trip
figures on those lines move a little. Slow trains that used to leave service at the end make their next departure.
Headway lines don't change. No new control or text. One changelog item, area trains, `--fix`: "On lines set by number
of trains, express trains pass local trains at passing stations in both directions."

## Not asked for
1. A moved train whose own waits don't fit still runs average waits on its own, so an express can still be drawn
   through it. Should a train's move stop where its own waits still fit?
2. A line set by number of trains that keeps in step with another at a merge, or a line with a daily timetable, can
   still run average waits one way. Should those get the longer end stand too? A merge would then run slower.
3. Should the line panel show where a line stands longer at an end for overtakes, and for how long?

## Changes
- **timing.rs**
  - `own_end_slot`: true for a running line run both ways, not a loop, whose departures follow its own round trip or
    headway: a headway line in that slot, or a count line not paced there (`line_pace_of`) and not daily (`daily_of`).
    Its doc says which lines it covers and why the other two are left out.
  - `end_waits`: a count line's stand in seconds, rounded up to `STEP_S`, not whole headways. Its departures already
    include its current `end_wait` (offset and rate), so the miss is worked out against the stand without it, or with
    it added back: a second call with nothing changed wants the same. Check `ls.timed` and that the line has variants
    **before** `svc.lattice`: real saves are all count lines, and the old order would build a lattice per line per retime.
  - `own_ends`: its doc's "Count lines keep theirs" becomes the count-line rule. `floor`: its run-level doc paragraph
    names the lines it still covers. No other code change there.
- **service.rs**: new `LineSvc::end_stand(net, l, r, lev)`, the one place that knows how a stand rounds: a headway
  line's `end_wait` snapped to whole headways at its current rate (T-4442's kept value, as `trip_len_var` snaps it
  now), a count line's as stored. `trip_len_var` reads it in place of its own snap. `LineSvc::end_wait`'s doc: seconds
  on a count line, and in its return offset.
- **service/lattice.rs `lattice`**: `off_at`'s `there` adds run 0's `end_stand` where the line has no headway in that
  slot. Headway lines' offsets must come out bit for bit as master's.
- **timing/tests.rs**
  - `counted_expresses_never_run_through_locals`: add counts (11, 12) and (10, 10) (T-5536, T-3929's floored cells)
    and delete the comment on why 11/12 is out. Same assertions.
  - New `t7192_count_pairs_wait_both_ways_at_every_phase`, the counterpart of `headway_pairs_wait_both_ways_at_every_phase`.
    Scene: `shinkansen()`, counts (11, 12), (10, 10), (12, 9) set as in the test above, `set_passing(&n[1..6])`; the
    express phase swept over 24 steps (`forget_timing`, `w.retime()`). At every phase it must show: both local runs
    keep variants in slot 0; no bad pass either way (`bad_passes`, 8:00-12:00) and at least 4 good ones; no local
    leaving 8:00-11:00 without a next departure; a second `own_ends` call changes nothing. Print the local's
    `end_wait`, round trip and trains an hour. Run it on the tree first and record which asserts fail (expected:
    variants and bad passes at 11/12 and 10/10).
- **trainworld/docs/track-and-service.md**, "Round trips on the trains' own waits" and "The floor" only: count lines not
  paced at a merge stand the seconds the latest train needs, in their return offset too, so the round trip grows and
  the rate falls (T-7192). "Count lines keep their round trips: a longer one would lower their rate and move every
  departure." goes. The floor's subject becomes "a count line paced at a merge, or a daily timetable".
- **trainworld/wiki/slower-trains.md**, "Averages in the figures" only: "On a line set by its number of trains, where the
  slow line's own waits one way add up to more than its trains have to spare at the end, that direction runs the
  average waits." becomes "On a line set by its number of trains, its trains stand that much longer at that end
  instead, so the line runs a little less often." Rebuild read/ (wiki/RULES.md).
- **trainworld/DECISIONS.md**, the 2026-11-21 (T-3346) entry: "count lines and moved trains keep the averages" becomes
  "count lines too, in seconds, so their rate falls (T-7192); moved trains, merge-paced count lines and daily
  timetables keep the averages".

## Readers, from a search (owner first)
- `LineSvc::end_wait` (owner `timing::own_ends`): service.rs:231, :518, :535; service/build.rs:719, :847, :873;
  boarding/day.rs:106, :140; gap_pass.rs:543; timing.rs:231, :573-583, :703, :736; tests overtake/tests.rs:89, :415,
  :419, timing/tests.rs:283, :409-417, :550, :565, :583, :617-635, :686.
- `LineSvc::trip_len_var` (owner service.rs): service.rs:996, :1090; service/eras.rs:231; service/lattice.rs:542
  (`daily_fleet`); service/tripkey.rs:84; wasm/kept.rs:465. All follow `end_stand` through it.
- `Lattice::off` (owner `Service::lattice` `off_at`): boarding.rs:760; gap_pass.rs:945; service/eras.rs:367, :370;
  service/lattice.rs:147, :268, :398, :696; service/tripkey.rs:36; spacing.rs:292; span.rs:312; timing.rs:217; tests
  tests.rs:1924, :2165, :2318, overtake/tests.rs:427, wasm/balloon_tests.rs:535, :596, :597, :654. Only a count line's
  value moves, and only where its `end_wait[lev][0] > 0`.
- `own_end_slot` (owner timing.rs): timing.rs:604, :622 (`end_waits`), :722 (`floor`). `own_ends`: world/load.rs:429
  (`TrackWorld::retime`'s rounds), timing/tests.rs:624, :636. `floor`: timing.rs:303.
- A count line's `line_tph` (owner `settle_counts`, through `drawn_trip`): code unchanged; it follows the longer round
  trip in the `settle_unpaced` round `TrackWorld::retime` already runs.

## Deletes
- `own_end_slot`'s `auto_at(..) > 0` condition; `trip_len_var`'s inline snap (moves into `end_stand`).
- "Count lines keep their round trips" in `own_ends`'s doc and docs/track-and-service.md; the wiki's count-line clause.
- The 11/12 exclusion comment in `counted_expresses_never_run_through_locals`.

## Edit time and derived state
- Edit time: no new scan in a loop over stops, pairs or lines, no skipped cache, no whole-save work per edit or
  preview. `own_ends` already loops over every line once per retime; the per-line check must stay cheap (variants
  before any lattice). A count line whose `end_wait` moves gets the one extra settle and retime round headway lines get
  today, scoped to `sharing_closure`. NYC has no line timed at passing stations (notes/T-3931.md), so nothing runs there.
- Derived state: `end_wait`, as today, never saved. Kept in sync by a single reading: round trip (`round_trip_at`),
  trip lengths and the count-line return offset (`end_stand`). `cluster_key` already hashes it.

## Production files
- trainworld/sim/src/track/timing.rs#own_end_slot#end_waits#own_ends#floor
- trainworld/sim/src/track/service.rs#LineSvc#trip_len_var#end_stand
- trainworld/sim/src/track/service/lattice.rs#lattice
- trainworld/sim/src/track/timing/tests.rs#counted_expresses_never_run_through_locals#t7192_count_pairs_wait_both_ways_at_every_phase
- trainworld/docs/track-and-service.md, trainworld/wiki/slower-trains.md, trainworld/DECISIONS.md

## Overlap
- **T-7185 (building):** depends on its `overtake::plan` (passing points only where the runs part) and
  `capacity::build_nodes` (passing trains' platform holds move run times a little); edits neither. Its stop rule names
  `counted_expresses_never_run_through_locals`, which this widens: launch after it lands. Shared files:
  docs/track-and-service.md (it: Passing tracks and Platform track bullets; this: the round-trip paragraph) and
  wiki/slower-trains.md (it: Passing tracks; this: Averages in the figures).
- **T-7193 (planning):** no shared function expected (it picks platforms, this times trains). Shared: the same two doc
  files, and timing/tests.rs or overtake/tests.rs if it adds a test. `shinkansen`/`set_passing` are only read here.

## Done command, tests, stop rules
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7192 -- --nocapture` and `... test counted_expresses
  -- --nocapture`, on the tree before the change, then after; then `agent_cargo.py test --full` (rates move).
- `node trainworld/checks/gates.mjs --change fix`. Sim only: no WASM build, typecheck or game run. Budget row "Trip
  figures, sim"; the orchestrator's NYC figure diff at landing should show nothing (no timed lines).
- Fixture: `shinkansen()` and `set_passing` (overtake/tests.rs). If 11/12 or 10/10 shows no bad pass on the tree before
  the change in 2 runs, stop and report the shape you need.
- **Stop and report** if any headway-line timing test moves (`every_local_waits_for_its_express`,
  `headway_pairs_wait_both_ways_at_every_phase`, `headway_locals_make_their_next_departure`,
  `own_ends_rests_across_edits_and_small_headway_drift`, `stretched_headway_at_passing_stations_stays_in_step`,
  `a_local_moved_later_keeps_its_runs_other_timetables`): headway lines must come out as master's.
- **Stop and ask** before changing any expected result (test, expected, got, your read). Most at risk, count lines at
  passing stations: overtake/tests.rs `a_rare_local_behind_a_frequent_express_settles` (`assert_work` 3,296,748 may
  grow by the extra round) and world_tests.rs `a_local_circling_at_its_passing_waits_settles_where_its_fleet_falls_short`
  (held local, at most 20 settle rounds).
- **Stop and report** if the new test's locals leave service only because `own_ends` hasn't come to rest after two
  rounds: give the phase and `end_wait` per round. Don't raise `OWN_END_ROUNDS`.

## Estimate
- About 30-40 lines of code changed, one test widened, a 50-line test, docs, wiki, one DECISIONS line.
- Similar: t5536 (+57/-33, timing.rs and these tests) 94 min launch to landing with its review (launches.jsonl:141,
  landings.jsonl:90); t7119 (+32/-7) about 100 min (launches.jsonl:1764, landings.jsonl:1260).
- **75-90 min, Gemini Neon** (sim work), with the full suite. One landing.

VERDICT: simplest
