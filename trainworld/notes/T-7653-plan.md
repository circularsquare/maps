# T-7653 plan, landing 2: trains wait at a line's end only as long as their own next trip needs

**Agreed after the review (orchestrator, 12-27), part of this task:** the timetables are shared, `Service::timing_memo` and `Variant::prof` holding one `Arc<Profile>`, which takes back part of the memory the 255 timetables cost; and in `cluster_follow` trains with no stand or delay share one timetable (lost step 0, the latest start), with the merge check reading each train's real loss. Train counts, gaps and late trains are the same with and without them.


**Agreed while building (orchestrator, 12-27).** The added part of `t7202_headway_end_gaps_are_stored` is dropped: two shapes passed with master's rule too. The proof is New York day 511: lines that change when counted a second time 1 -> 0, the A in the rush 32 -> 27 trains, LIRR Main Line DT 17 -> 15, every other line the same; and a count over the save that no unmoved train misses its next trip. The timetable data grows 24% there (3.09 to 3.84 MB): accepted.

Refreshed 12-27 against master (5b739c4fd) by reading; nothing was run. Checked, fixes folded in (notes/T-7653-check.md). Landing 1 is on
master since 12-24 (21d6356af). The long version with the counting is this file at commit 17d66573b.
**Rule:** a line set by headway stands, at each end and in each period, the smallest number of whole gaps with which every train makes its
next trip on its own timetable.
Exceptions, all there today and kept: a train whose next trip is in another period, a train that was moved, and a line with Space trains
evenly on, which may still use the stored wait as room (her yes, a-2026-12-19-49 b).
## True today
- `timing.rs#MAX_VARS` is 16. Past 16 timetables a period, `cluster` merges two into one with the longer wait of each at every stop. The A
  in one New York save has 47, so its trains stand about 7 minutes a trip where nothing passes them, and 60 minutes at Marble Hill.
- `world/load.rs#retime_with` counts the wait (`line_end_k`), stores it and calls `gap_and_time` again. The 90 second pass reads the trips
  with the stored wait in them (`service.rs#run_deps_with`: `trip_len_var` adds `gaps_s`, also where `plain`), so it moves other trains the
  second time and the stored number no longer fits.
- Room is already made: `PROFILE_VARS` is 256 and a trip's `var` is one byte.
## The change (about 25 lines in, 10 out, tests apart)
1. `run_deps_with`: where `plain && !net.autospace(l)`, `len` is `ls.trip_len(r, lev)`, without the stored wait. `ready_len` follows it.
   The room and the pairing both come from there, so taking the wait off `room` in gap_pass.rs is not enough.
2. `gap_pass.rs#line_words`: the `gaps_s` words only for lines with `net.autospace(l)`. An edit then works the pass out again less often.
3. `MAX_VARS = 255`. `cluster` stays for a period with more.
4. `sim/save-levels/T-7653.level`, first line: "Headway lines' end waits are counted without the stored wait." `save.rs#END_GAPS_LEVEL` goes up to
   that level, so every older save counts its waits once on load, by the path that exists (`end_k_old`).
5. Comments on `gap_and_time` and `line_trips_plain`; docs/track-and-service.md where it says "at most 16 versions" and, just below line 1580, "and past 16".

**Goes away:** the merging on every line found so far, and the second count disagreeing with the first. No new state.
**On the day of the update** a player finds spare trains in the depot on such lines; no cash moves and headways stay.

## Traps
- `END_GAPS_LEVEL` is a number and the level a count of files: read the count again at the rebase, since another tree's level may land first.
  Too low, and saves from between keep their old waits.
- T-7928 (12-27) took stop and turning times from the train type after the figures below were counted. **Read master's numbers on the
  save first**, and judge the change against those.
- The other `t7202_*`, `t7192_*`, `headway_pairs_wait_both_ways_at_every_phase`, `headway_locals_make_their_next_departure`,
  `counted_expresses_never_run_through_locals` and the gap pass tests pass as they are. Another expected result changes: stop and report it.
- About 13 more pairs of trains of 13,600 stay under 90 seconds apart (none in New York). Lines whose trains share timetables today build up
  to 3 times as many: `edit-work.mjs` counts it; report the bytes too.

## Proof
- `timing/tests.rs#cluster_keeps_every_departure_under_its_variant`: 40 departures merging to 16 becomes 400 with `(i * 7) % 29` and
  `(i * 3) % 31`, merging to 255. This is the one approved change of an expected result.
- `timing/tests.rs#t7202_headway_end_gaps_are_stored`, extended in place (a new `#[test]` would raise the count of tests no rule row names): a
  headway pair whose trains the 90 second pass moves; owe both lines, `retime` again: stored gaps and every trip the same. The added part
  must fail on master. Not reproduced in 2 tries: stop and say which shape is needed.
- `artifacts/trainworld/held-saves/saves/trainsworld-new-york-boblovespi-day-511.save`, loaded once on each. Counted 12-24: the A in the rush
  from 10 and 2 gaps to 2 and 1, its trains from 37 to 28; the 1 and Cranford unchanged. A second forced count changes nothing.
- `agent_cargo.py test --full`; `edit-work.mjs <tree> --saves typical`, then `--saves big`; `held-saves.mjs --landing` (it touches loading):
  master had 0 failures on the last landings of 12-27 (T-7989 to T-8001). Compare with that, don't rerun master.
- Stop and report if an unmoved train misses its next trip away from a change of period, or edit work is worse than master.
- Player text: none. Changelog, `scheduling`: "Trains on a line passed by faster ones no longer wait at stations where nothing passes them."
## Production files
- `trainworld/sim/src/track/timing.rs#MAX_VARS#cluster`
- `trainworld/sim/src/track/service.rs#run_deps_with#line_trips_plain`
- `trainworld/sim/src/track/gap_pass.rs#line_words`
- `trainworld/sim/src/track/world/load.rs#gap_and_time`
- `trainworld/sim/src/track/save.rs#END_GAPS_LEVEL`
- `trainworld/sim/save-levels/T-7653.level` (new)
- `trainworld/sim/src/track/timing/tests.rs#cluster_keeps_every_departure_under_its_variant#t7202_headway_end_gaps_are_stored`
- `trainworld/docs/track-and-service.md`

**Size:** 35 lines and one longer test, about 60 minutes. Opus: two lines decide which trains pair up, and a wrong one fails without a sound.
