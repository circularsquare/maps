# T-6043 plan: partway reversals are counted per round trip

Written 12-10 against master d0b256561 (T-6027 landed, its step 3 reverted); revised after Neon's check
(notes/T-6043-check.md, folded in at the end). Paths under `trainworld/sim/src/track/`. Nothing here was run.
T-6043 is one landing, the count. The timing half is T-6045 (P3, after T-6043 and T-6040), sketched under "Later".

**Call made mid-build (orchestrator, 12-10):** a stop at the end of a dead-end spur, visited by both runs, is two
changes of ends per run, so four per round trip; the spur half of `t6043_a_line_turning_only_at_its_ends_counts_no_partway`
expects 4 and makes no one-way call (one there is a no-op on a one-sided dead-end node). Test only; the counting rule is
unchanged (artifacts/trainworld/review/t6043-spin-diagnosis-2026-12-10.md).

## What step 3 got wrong on T-5685's ring
On `ring_fixture()` with [0,1,2,3] built and auto crossovers off, stops [0,1,2,3,4]: run 0 runs 0-1-2-3, **reverses at
stop 3**, runs back 3-2-1-0-5 and arrives at 4 heading for 3, so run 1 (4-3-2-1-0) carries straight on; the train
changes ends at 0 (between runs) and at 3. Two changes of ends; master times three turnarounds (`line_dwell_split`
[150, 540]) and counts one partway reversal (notes/T-6027.md). Step 3 widened "the end's own turn" on the **departure**
side only (`k <= first_in` on the run leaving an end); here end 4's change of ends falls on the **approach** side, on
run 0 at another stop, so the test still failed. It also dropped the passed-stop guard, so on a stand-in stop
(`first_in = path.len()`) any later reversal became the end's free turn. The fault is the idea itself: the router
(`FRESH`, `FRESH_USED0`, the lend bits) and `end_turns_on` each work out *which* reversal belongs to a run end, by
place, and every new shape (tail, lend, ring) needs another branch in both.

## Simplest model and invariant
- **Invariant (both tasks):** a train stands the line's turnaround at every change of ends, wherever it happens, and its
  dwell at every stop where it does not change ends, run ends included. A line's partway reversals are its changes of
  ends per round trip beyond its run ends (open line 2, balloon lap 1, circle 0). No reversal "belongs" to a run end.
- **T-6043 takes the count:** a sum over the closed cycle of the stored path(s), on demand. Nothing stored or repaired.
- **Nothing simpler:** any rule for which reversal is an end's own is the derivation that failed; forbidding the ring
  shape breaks lines that route today (until T-5875 prices with the turnbacks a click lays).

## Changes
- net/validate.rs: new `Network::partway(laps, ends)`: changes of ends in the closed cycle made of the non-empty
  `laps` in order (`path_reversals` of each, plus each join from one lap's last entry to the next's first, wrapping),
  minus `ends`, floored at 0. An empty lap is skipped (a one-way loop's lap 1 adds nothing). Replaces
  `partway_reversals` (deleted).
- `runs_partway_reversals` keeps its signature (test readers) and calls `partway`: an exact closed line sums each lap
  with ends 1 (balloon) or 0 (circle); an open line counts one cycle of both runs with ends 2, and where `paths[1]` is
  empty it first takes the return from `return_path` (run 0's stops and path, nothing stored), so a missing back
  never undercounts.
- `turn_count`: an open line counts its path with the back from `return_path` (the stored back when `path` is the
  line's own, as today's `came_in` does), ends 2; a loop its lap with its kind's ends; plus 1 for a balloon.
- net/cycle.rs `CycleInput::of` (E10 `no_partway`): the handed lap's `partway` with its kind's ends.
- wasm/route_search.rs `run0_partway_reversals` becomes the round trip's count: a loop's lap 0 alone; an open line
  its path and back, the back from `return_path` as `line_cycle_cost` takes it (one helper for both).
  `close_offer` and `turn_offers` compare per round trip, also the fair comparison against a one-way lap.
- Docs: track-and-service.md "Reversals and loops": one sentence on what counts as a partway reversal; the
  turn-offer paragraph's "no more partway reversals" says per round trip.

## Readers, from a search (master d0b256561)
| Thing | Owner | Readers |
|---|---|---|
| `partway_reversals` (goes) | net/validate.rs:689 | cycle.rs:77; route_search.rs:248; validate.rs:700, :716; cycle_tests.rs:431, :447, :485, :501, :513 |
| `run0_partway_reversals` | wasm/route_search.rs:245 | route_search.rs:274, :315, :325 |
| `runs_partway_reversals` (kept) | net/validate.rs:696 | exact_tests.rs:2362, :2541, :2553; perdir_tests.rs:331; plats_tests.rs:482 |
| `turn_count` (kept) | net/validate.rs:709 | tests.rs:1832, :2469; balloon_tests.rs:227 |
| `return_path` (read) | net/paths.rs:566 | route_search.rs:240, :383; save/tests.rs:2448 |

## Deletes
symbols: partway_reversals
- `partway_reversals` and its `stops`/`came_in` arguments. `end_turns*` stay for now (the sim and `cycle_cost` read
  them); T-6045 deletes them.

## What the player will see
**Turn around loop** and **Close loop** markers judge partway reversals per round trip, and a line whose trains turn
only as often as it has ends counts none, wherever they turn. The ring line above now gets the markers it was
refused. No line moves, no timing changes, no new player text, no changelog item.

## Edit time
No whole-world scan, no loop inside a loop over stops or lines. E10's count drops `end_bounds`/`shunt_at` for a plain
reversal walk; an open line's offer count reads `return_path` once, the work `line_cycle_cost` already does.

## Derived state
None: `partway` sums on demand from the stored path(s).

## Production files
net/validate.rs, net/cycle.rs, wasm/route_search.rs; tests net/cycle_tests.rs, track/tests.rs (one expected value),
wasm/tests/route_tests.rs (new test); docs/track-and-service.md; notes/T-6043.md.
**Overlap with T-6029** (runs.rs, wasm/*.rs, save/*, exact_tests.rs, cycle_tests.rs): net/cycle_tests.rs (five call
sites only); exact_tests.rs untouched (`runs_partway_reversals` keeps its signature); wasm/route_search.rs is not in
its list. No overlap with T-6040.

## Done command, tests, fixture
- Fixture: `crate::track::tests::ring_fixture()` in `super::util::api_rich()` (auto crossovers on, as route_tests.rs
  already loads the ring): line [0,1,2,3] built, `set_auto_crossovers(false)`, `set_stops` [0,1,2,3,4]. **Premise
  first, on master code:** print the partway count and `line_dwell_split`; expect 1 and [150, 540]. Otherwise the ring
  doesn't show it: stop and report.
- New `t6043_a_line_turning_only_at_its_ends_counts_no_partway` (route_tests.rs): that ring counts 0, and the same
  line with a partway reversal added counts 2 per round trip.
- `a_line_reversing_at_a_bare_track_end_runs` (track/tests.rs): its `turn_count` expectation goes 1 -> 2 (both runs
  reverse at bare end X: four changes of ends minus two ends). The only expected rewrite.
- `agent_cargo.py test cycle_tests exact_tests perdir_tests plats_tests balloon_tests turn_tests
  a_line_reversing_at_a_bare_track_end_runs a_balloon_turns_back_at_its_first_stop`; any other count assert that
  changes stops the run with its first failing assert. Then `agent_cargo.py test --full`.
- Before edits and at the end: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
  t5531_real_saves_hold_invariants -- --ignored --nocapture`, NYC and Tallinn running/mended/stopped equal to the
  first run; then `node trainworld/checks/gates.mjs --change fix`.
- Budget: "Trip figures, sim" without a figure diff (no route or timing moves).

## Estimate
Similar: t6019 48 min (+7/-67), t6027 64 min, t6021 83 min (launches.jsonl to landings.jsonl). About +55/-40, one new
test, one expected value: **about 45 min**, Gemini Neon.

## Later: T-6045 (landings 2 and 3 of the first draft, one task; not for T-6043's worker)
- **Rule change (ack at launch):** notes/T-5424-T-5426.md Part B lets a run end's turnaround cover a reversal at a
  track end past the end platform. Under the invariant that train stands its dwell at the platform and the turnaround
  at the track end: +30 s a round trip per such end (rail). A train passing straight through a line end stands its
  dwell there, so the ring's round trip drops one turnaround.
- **Step A, refactor, no figure change (about 50 min):** service.rs `LineSvc::turns_at_end(r)` (one owner; `kind !=
  Circle` for now) and `next_run(r)`; `close_stand` takes the run; `round_trip_of`/`round_trip_at` take both stands;
  `end_places` 1 for a straight end; every `close_stand` reader passes its run; capacity.rs run-end branch and wasm.rs
  `line_dwell_split` read `turns_at_end`. `--full` passes with no test edited.
- **Step B, the model (about 90 min):** net/cycle.rs `Pass` prices a run-end stop like any stop; every bare reversal,
  shunt, lent turn and far candidate costs `change_ends(false)`; `FRESH`, `FRESH_USED0`, `LENT0`, `LENT_K0`, `SEG` and
  the close's second-turn charge go; one bit `TURNED` on `no_partway` laps gates reversals; `lends` stays a
  permission mask; candidates at stops and lent turn points; `aim` drops the turnaround. `route_lap` loses `+ dwell_s`;
  `cycle_cost`/`lap_price` price every reversal in the closed cycle, joins at `change_ends(true)`. propose.rs
  `into_cands` `change_ends(true)`. service/build.rs `Run::turn_in`, `build_run` loses `lent` and `end_turns_on`,
  every bare end stands the turnaround (`Run::ends` `own` goes); `turns_at_end` reads `runs[next_run(r)].turn_in`.
  validate.rs `end_turns`, `end_turns_on`, `open_end_turns` go. Docs, DECISIONS (replaces Part B and the 12-09
  "first reversal past a run end is free"), one `--fix` changelog item.
- **Readers (master d0b256561):** `close_stand` service.rs:421 <- boarding/hour.rs:98, :216; boarding.rs:1069;
  gap_pass.rs:558, :683; move_train.rs:107; service/build.rs:754, :850; service.rs:384, :412, :940; spacing.rs:348;
  timing.rs:226, :391, :398, :436, :465, :570; tests spacing.rs:704, overtake/tests.rs:107, timing/tests.rs:409.
  `round_trip_at`/`_of` service.rs:416/:464 <- service.rs:417; service/build.rs:757, :860; timing.rs:439;
  overtake/tests.rs:109. `end_places` service.rs:429 <- service/tripkey.rs:75; service.rs:856, :1089. Circle run end
  capacity.rs:765. `line_dwell_split` wasm.rs:693. `end_turns*` validate.rs:613/:619/:680 <- validate.rs:614, :682,
  :684, :691, :702; cycle.rs:910, :940; service/build.rs:181; balloon_tests.rs:226, :336. `Run::ends` `own`
  service.rs:75 <- service/build.rs:185, :289; capacity.rs:734; wasm.rs:704. `FRESH` etc. cycle.rs:345-354 <-
  cycle.rs:616, :639, :651, :653, :689, :694, :703-719. Run-end `terminus_s` <- cycle.rs:463, :638, :837, :906, :908,
  :942; propose.rs:184-185.
- **Tests and stops:** new ring test, turnaround 180 -> 300 s raises `cycle_cost` and the sim's `round_trip[0]` by
  240 s (master 360 s, printed first); t5695 keeps router = `cycle_cost` = sim; a pinned figure rewrites only when it
  moved by exactly one dwell per tail-turn end or one turnaround per end passed straight; anything else stops.
  t5531 counts equal; one `edit_bench` NYC run (the A* bound loosens, its state shrinks), at least twice as bad goes
  to Anita; orchestrator's NYC figure diff. Goes after T-6040 (both edit net/cycle.rs). If Step A and B exceed one
  90-minute run, Step A lands first.

VERDICT: simplest

## Neon's check, folded in
1. `turn_count` on an open line with no stored back would see one lap and undercount: right; it now takes the back
   from `return_path` (stored when present), as Changes says.
2. `a_line_reversing_at_a_bare_track_end_runs` asserts `turn_count` 1 and would read 2 per round trip: right (both
   runs reverse at X); the expectation goes to 2, and the test is in the filtered run.
3. `runs_partway_reversals` with an empty `paths[1]` on an open line would undercount to 0: right; it takes the return
   from `return_path` first, and `partway` skips empty laps so a one-way loop's empty lap 1 adds nothing.
4. `return_path` has a test caller at save/tests.rs:2448: added to the readers table (read only).
5. TASKS.md still names T-6043's old title and goal with "timed once": the orchestrator's to narrow at launch.
