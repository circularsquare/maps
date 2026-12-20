# T-7192 plan: lines set by train count overtake in both directions

**Call made mid-build, 12-20 14:30 (orch 12, after the Opus design round notes/T-7192-design.md), replacing the k sizing below:** on eligible count-line slots, size the round trip, return offset and mean trip length from the run profile without the line's own averaged passing waits (stored once per run and slot), so RT = base0*N/(N-k), with k from one pure upward search computed once per retime; passing_waits' station and cluster setup is shared, not copied; floor and own_ends read that one result.

**Call made mid-build, 12-20 13:40 (orchestrator, answering t7192's question 1):** (1) Yes, on one condition: end_wait for count lines is written only where round_trip_at solves k, every solve, and nothing else ever writes or edits it, so it is a solve output, not a second copy to keep in sync. Say so in a comment at that write. (2) A, but decided in one place: own_end_slot returns no own end when k0+k1 >= N, so floor is used; no per-line or per-slot flag. (3) A: count lines that share a merge with another line don't get an own end slot, so nothing oscillates (her standing preference is conservative behaviour). Record all three at the top of your notes as mid-build calls. Question: "Implementing Anita 12-20 whole-gaps call and review findings on T-7192. Three details to confirm before editing: (1) Storage: keep LineSvc::end_wait in seconds for headway lines untouched (bit-exact master, T-7202 unifies later), add end_wait_k: [[u32; 2]; SLOTS] for count lines, solve RT = base*N/(N-k) in round_trip_at and mirror k*hw into end_wait so readers (boarding/day, spacing, tests) see seconds, and revert lattice.rs off_at. OK? (2) When k0+k1 >= N on a count line: option A leave k=[0,0] and fall back to floor on that slot (e.g. via a per-line/slot flag or checking in floor); option B "

**Call made mid-build, 12-20 13:56 (orchestrator, answering t7192's question 2):** Neither. Option 1 makes k depend on edit history, so an edited line can differ from the same line after a reload. Make k a function of the layout alone: each time, search from k=[0,0] upward (both ends, smallest total first, then the order you already use) and take the first k whose own check passes (no run misses at that k's headway); never start from or compare with the current k. Then it can't cycle, and edit and reload agree. If no k below N passes, use floor as decided. If the search costs more than a few own_ends calls per slot, stop and report with the numbers instead. Question: "Whole-gaps count-line test t7192_count_pairs_wait_both_ways_at_every_phase at 11/12 phase 0/24 passed vars, good, bad, lost==0, and slot 0 settled at k=[1,1], but failed second own_ends on slot 3 (MEDIUM): end_wait_k cycled [1,0] -> [1,1] -> [1,0]. Cause: even with whole headways k, changing k on a count line changes hw = base/(N-k), which shifts local-vs-express phases; at k=[1,0] run 1 misses (want [1,1]), while at k=[1,1] run 1 happens not to miss (want [1,0]). Options: (1) On count lines in own_ends, do not shrink end_wait_k while the run still has passing-station variants (want_k = cur_k."

**Call made mid-build, 12-20 14:05 (orchestrator, to t7192):** The watch saw agent_cargo.py test t7192 fail 3 times in a row. Stop retrying. Report now with the failing test's name, what it expected and got, what you changed between the runs, whether the k search from zero is in, and your read of the cause. No further runs before that report.

**Her call, 12-20 09:55 (a-2026-12-20-1):** 'ok we can do whole gaps'. On a line set by train count, an end that needs to wait for an express waits whole gaps between trains (as headway lines do), never exact seconds; that settles at once. Plain account she read: artifacts/trainworld/review/timetables-explained-2026-12-20.md.

**Call made mid-build, 12-20 00:19 (orchestrator, to t7192):** You've run agent_cargo.py test t7192 3 times without a pass. Before the next run, write 3-5 lines in notes/T-7192.md: what the test expects, what it got, the premise your last change assumed, and what you change now. If the test itself might expect the wrong thing, stop and ask (question.py) with that read. If the next run still fails, stop and report Fate: left with that note.

**Call made mid-build, 12-20 00:21 (orchestrator, answering t7192's question 1):** Option 3: stop and report Code written with this failure and your read of the loop (on a count line end_wait changes line_tph, which moves the overtake phases, which changes the wanted end_wait, so 2 rounds don't settle). Don't loosen the test (1) or widen keep_end_wait (2): the invariant is that settled end waits are a fixed point, and both options would hide that they aren't. The code-written review will decide the model (for example whether a count line's headway should be read with end_wait held, so the loop goes away). Question: "In t7192_count_pairs_wait_both_ways_at_every_phase at 11/12 phase 0/24, vars, good >= 4, bad.is_empty(), and lost == 0 all pass, but calling own_ends(&w.net, &mut w.svc) right after w.retime() fails: moved [0] ([174.0, 178.0] -> [160.0, 140.0]). Cause: on a count line, changing end_wait in round 2 of OWN_END_ROUNDS (2) changes line_tph (headway), so round 2 gap_and_time shifts overtake phases and wants [160, 140], which is more than 5 percent below [174, 178] so keep_end_wait shrinks it on the post-retime call. Options: (1) check end_wait idempotence by asserting end_waits returns the same wan"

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
`timing::floor`: off headway lines, a run whose trains on their own waits would on average stand under `TURN_MIN_S` at
the far end loses its variants and runs the averaged waits, timed for the best phase the other direction has (T-3929),
so its locals leave just ahead of the express (notes/T-4369.md; notes/T-5536.md 11/12).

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
    headway: a headway line in that slot, or a count line (`line_trains[l].is_some()`: a frequency-only line's rate and
    `off_at` don't follow its round trip) not paced there (`line_pace_of`) and not daily (`daily_of`).
  - `end_waits`: a count line's stand in seconds, rounded up to `STEP_S`. Its departures already include its current
    `end_wait` (`cur`, 0 on a headway line), so the `partition_point` search is at `d + mean + cur - HANDOVER_TOL_S`
    and the miss is against `nd - cur` (searching without `cur` picks the departure a headway early once `cur >= hw`):
    a second call with nothing changed wants the same. Check `ls.timed` and variants **before** `svc.lattice`: real
    saves are all count lines, and the old order would build a lattice per line per retime.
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
  tests.rs:1924, :2165, :2318, overtake/tests.rs:427, wasm/balloon_tests.rs:535-654. Moves only where a count line's
  `end_wait[lev][0] > 0`.
- `own_end_slot` (owner timing.rs): timing.rs:604, :622 (`end_waits`), :722 (`floor`). `own_ends`: world/load.rs:429
  (`TrackWorld::retime`'s rounds), timing/tests.rs:624, :636. `floor`: timing.rs:303.
- A count line's `line_tph` (owner `settle_counts`, through `drawn_trip`): code unchanged; it follows the longer round
  trip in the `settle_unpaced` round `TrackWorld::retime` already runs.

## Deletes
- `own_end_slot`'s `auto_at(..) > 0` condition; `trip_len_var`'s inline snap (moves into `end_stand`); "Count lines
  keep their round trips" (`own_ends` doc, docs, wiki); the 11/12 exclusion comment in the counted test.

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
- **T-7185:** depends on its `overtake::plan` passing points and `capacity::build_nodes` holds; edits neither. Launch
  after it lands (its stop rule names the test this widens). Shared, other paragraphs: docs/track-and-service.md,
  wiki/slower-trains.md.
- **T-7193:** no shared function expected. Shared: the same two doc files, maybe timing/tests.rs or overtake/tests.rs.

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
  grow by the extra round); world_tests.rs `a_local_circling_at_its_passing_waits_settles_where_its_fleet_falls_short`
  (held local, at most 20 settle rounds) and `a_saved_line_held_on_its_circle_loads_as_it_was` (same 10/12 pair,
  bit-exact `line_tph` and `round_trip` across a load while `end_wait` is worked out again).
- **Stop and report** if the new test's locals leave service only because `own_ends` hasn't come to rest after two
  rounds: give the phase and `end_wait` per round. Don't raise `OWN_END_ROUNDS`.

## Estimate
- About 30-40 lines of code, one test widened, a 50-line test, docs, wiki, one DECISIONS line. Similar: t5536
  (+57/-33, these tests) 94 min with review (launches.jsonl:141, landings.jsonl:90); t7119 about 100 min (:1764, :1260).
- **75-90 min, Gemini Neon** (sim work), with the full suite. One landing.

VERDICT: simplest
