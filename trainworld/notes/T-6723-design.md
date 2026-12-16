# T-6723 design round 2: the probe steps the way the line goes, and the fill counts each line once

Design round, 12-16, after the build stopped (notes/T-6723-plan.md keeps plan 1 and the mid-build calls). Read
against master 35ff93ec9 and tree t6723's diff (base 640c307c1). Paths are under `trainworld/sim/src/track/` unless
they start otherwise. Nothing was run here; every figure is the worker's, from its notes/T-6723.md in the tree.

## 1. Two faults, not one
The tree made the probe and the step share one fill (`fill_rates`). That was right. It exposed two separate faults,
and the worker's traces already tell them apart:
- **The three failing tests: probe direction.** None of them has a line a resource can't hold back (the worker
  checked). Each has a line pinned at capacity and over its fleet (`whole_line_counts...` line 0: 7.5 tph needs 3.92
  trains of 3). The +1% probe is cut back by the fill, so its rise is 0, and the step goes straight to
  `runs * 3600 / trip` (5.74). Below capacity the round trip drops steeply (Kingman's knee), so at 5.74 the line is far
  under its fleet, steps back up, the fill puts it at 7.5, and the 2-cycle is kept (T-3972). The capacity cut is a
  corner in round trip against rate: flat above (the fill gives nothing more), steep below. A one-sided slope is only
  right on its own side of a corner.
- **The World Sandbox load: the fill counts a line twice.** `Capacity::fill` counts a wanted line's use of a resource
  that can't hold it back (a train at a tram's flat crossing, T-3032: `caps` false) as fixed at
  `net.line_tph`, which in `settle_counts` is the step's wanted rate and in `reshare_full` the old rate, never the
  rate the same fill gives it. Line 4 (a held train) is counted at 60 tph on crossings 1370/1371 and cut to 5.1
  elsewhere in that fill, so tram line 24 gets 0, stays off its fleet, and keeps the level stepping. Master has the
  same fault; master's damped step keeps the want near 5.1, so it rarely bites. Plan 1's step sends held lines
  straight to their fleet's rate on purpose, so it bites every round. The documented rule is already right
  (docs/track-and-service.md, T-3032: "a tram's capacity through the crossing is what the trains leave"); the code
  breaks it.

No one rule removes both: the first is about which side a slope is read on, the second about which rate a resource
is charged. They share one idea: every quantity in a round is read at rates a line can actually run.

## 2. The simplest model, as two invariants
**Probe (T-6723): a line's rise is the slope of its round trip over rates it can run, on the side its step goes.**
- The probe moves each stepped line 1% the way its shortfall points: down where `sign` is -1 (over its fleet), up
  otherwise (short, or on its fleet in a full settle, as now). The fill then cuts the probe as it cuts the step
  (the tree's `fill_rates`). `frac = got / old - 1` is signed; `rise = (probe - trip) / frac` is the same formula as
  the tree's for both signs. One formula, with the sign the step already computes. It is not a second path.
- So a line under its fleet on full track still gets rise 0 and steps straight to its fleet's rate, and the fill
  shares the track (plan 1's goal: Embajadores 407 to 125 rounds). A line over its fleet reads the steep slope below
  capacity and takes a damped step down, which converges, as master's past-capacity probe roughly did.
- Why nothing simpler: up-only within capacity is the tree (the three tests circle). Up-only past capacity is master
  (the crawl this task removes). Down-only gives held lines the knee's slope, so they crawl again. A probe both ways
  costs a second capacity solve a round.
- Off full track the down and up slopes nearly match, so lines that step down there reach the same rest set
  within `SETTLED`. It is no longer the same to the bit, so the orchestrator's NYC figure diff should show noise only.

**Fill (its own task, lands first): every line loads every resource at the one rate the fill returns for it.**
- `Capacity::fill` runs twice only when a wanted line has a use that a resource can't hold back. Pass 1 is today's
  fill, with that use counted at the want (`rate`, not `net.line_tph`), and it gives those lines their rates. Pass 2
  counts those uses at the pass-1 rates. Both passes are the same code; only the fixed load at those uses changes.
- Never over capacity. In pass 2 every other line gets at least its pass-1 rate, so a train's pass-2 rate is at most
  its pass-1 rate, and the crossing's load at the returned rates is at most 1. The result is exact wherever those
  trains share no limiting resource with the trams they cross (every tram-over-train layout). Elsewhere it stays
  conservative, at most the pass-1 rate.
- Simpler, rejected: freezing the crossing only once its trains freeze lets the trams overfill it in the meantime.
  Progressive filling can't take a rate back.

**Order.** The fill task lands first, on master. T-6723 then rebases onto it and measures against it. T-6723's stop
rule needs a master without the double count, because the double count, not the probe, is what slows the load.
The worker's follow-up ("Allocate crossing capacity using the priority line's actual rate") is that fill task:
**its own task, not part of T-6723.** It is a master bug, and it shows wherever a tram crosses a held train, with or
without T-6723. For filing: line track-simplify; title "A tram gets the room the trains at its crossing actually
leave"; context: `Capacity::fill` charges a train at a tram's crossing its wanted rate (60 tph on World Sandbox line 4,
which runs 5.1), so tram line 24 gets none and settling loops (465 load rounds on master, 653 with T-6723's probe);
goal: trams run in the gaps the trains really leave, as docs say, and T-6723 can land without a slower load.

## 3. Landing A (new id): the fill counts a line at its own rate
- **capacity.rs `Capacity::fill`**: a wanted line's non-capping use is charged at `rate(l)` in pass 1, then at its
  pass-1 rate in pass 2, which runs only if pass 1 had such a use. Its doc comment gains one sentence: such a line
  takes room at the rate this fill gives it.
- Test **`t_new_tram_room_is_what_trains_run`** (wasm/tram_tests.rs, fixture `tram_over_train(true)`). Give the train
  line a want above its own limit (`line_limits` at that level), on a train route held below about 15 trains an hour
  each way so the tram keeps room. Store both wants in `net.line_tph` first, as `settle_counts`' step does, then call
  `fill`. It must show the crossing's load at the returned rates at most 1. Where the fill cuts the tram, the load
  must equal 1 within 1e-9, so the tram gets exactly what the train's returned rate leaves. On master the tram gets
  less. If the fixture can't hold the train under that rate, stop and report the shape.
- Temporary (`#[cfg(test)]` thread-local toggle, removed before landing): master's fill, for a same-binary
  comparison of World Sandbox day 73 load rounds and seconds, and the Embajadores removal. These figures are
  reported, not gated: this is a correctness fix toward the documented rule.
- Done: full suite (`agent_cargo.py test --full`) with no expected result changed (ask first, per CLAUDE.md), and
  `gates.mjs --change fix`. Estimate about 40 min, Astra (gpt-6.3-astra). Similar Astra sim tasks took 17-57 min
  (T-6610, T-6611, T-6617).

## 4. Landing B: T-6723 on the existing tree
**Keep the tree as the base** (`fill_rates`, the bump from `rates`, signed `frac`, the rise guard, its test, the
doc lines). Rebase onto master after A. Changes on top:
- **world/settle.rs `settle_counts`**, probe block: the bump factor is `1 + PROBE * dir`, where `dir` is -1 when
  `at[j][lev].1 == -1` and +1 otherwise. The exact-bump test (`got == bumped`) uses the same signed bump. The guard
  becomes `|frac| > 1 - FULL_RHO`. Keep the tree's reuse of that constant, and add a short why-comment: a bump the
  fill cuts to under a hundredth of 1% means the line sits on full track.
- **docs/track-and-service.md**, the probe sentences the tree wrote: "The step's 1% probe moves each line the way its
  shortfall points (up for a line on its fleet), and the same fill limits the probe and the step, so the rise is read
  over rates the line can run on the side it is going. A line short of its fleet whose probe the fill leaves at most
  0.01% of growth steps straight to its fleet's rate, and the fill shares the track."
- Temporary toggle restoring master's probe (removed before landing), for the native comparison below.

## 5. Readers, from a search
- The probe and `rise`: settle.rs:1087-1105 and :1116-1127 only. `probe_trips`: settle.rs:1101 (def
  service/build.rs:1043; doc ref capacity.rs:2043). `fill_rates` (tree): `settle_counts` only.
- `Capacity::fill` (one owner, capacity.rs:330): settle.rs:1135 (tree: `fill_rates`), settle.rs:1319
  (`reshare_full`), capacity/tests.rs:1099, tests.rs:2032-2033. `caps`: capacity.rs:153, read by fill :349,
  `bottlenecks` :206, `each_limit_at` :259. The last two read stored rates, not wants, so they don't change.
- `SETTLE_UPDATES` bounds: world_tests.rs:144, :433-435; wasm/tests/fleet_tests.rs:306-312; printed by
  bin/edit_bench.rs:82, wasm/snapshot.rs:278.
- The three tests: tests.rs:1227 `whole_line_counts_include_congestion_and_odd_fleets`, derived_tests.rs:143
  `t4032_cut_runs_as_split`, legacy_merge_tests.rs:55 `t3961_split_station_merged_as_anchor`.

## Deletes
- B: the tree's past-capacity probe comment goes with master's `*= 1.01`. No production code is deleted beyond that.
- A: none. The use of `net.line_tph` for a wanted line's non-capping use goes (it becomes `rate`).

## What the player will see
A: a tram crossing a train line that full track holds back elsewhere runs in the gaps those trains really leave,
instead of fewer trams, or none. B: an edit near busy shared track shows up faster. Lines sharing full track end at
their proportional share of the track a little sooner, and a line with more trains than full track lets it run settles
just under its fleet instead of flipping between two rates. No new text and no control. The rules a player reasons
about (full track shared by fleets, trams yielding to trains) are unchanged, so no ack is needed. Changelog: A a fix
item about trams at crossings; B the performance item "Removing a station near full shared track shows up faster",
with seconds.

## Not asked for
None.

## Edit time
A adds a second fill pass per level per round, only when a wanted line crosses a tram. The fill is one walk over
resources, small next to `update_scoped` (report the `sc.fill` lap). B adds nothing.
**B's stop rule**, one native binary on A's master, old probe (toggle) and new back to back under one core hold:
World Sandbox day 73 load; `remove_station(520)` + `settle_owed`; Korea day 1737 load; game day 324 load. The save
paths are in plan 1's mid-build calls. Print rounds, seconds, settles at the 80-round cap and probes the fill cut.
Stop and report without tuning if any of these holds:
- the new probe's load rounds or seconds exceed the old probe's on World Sandbox;
- its Embajadores rounds are not fewer than the old probe's;
- its Korea or day-324 load rounds exceed the old probe's;
- any of the three tests fails.
On a stop, list each capped settle's circling lines (period, shortfall, the resource that binds them).

## Derived state
None. Rates, counts, swings and `settle_kept` are stored as now. The probe and the fill's pass 1 are scratch.

## Production files
- A: `trainworld/sim/src/track/capacity.rs#fill`, `trainworld/sim/src/track/wasm/tram_tests.rs` (new test).
- B: `trainworld/sim/src/track/world/settle.rs#settle_counts#fill_rates`,
  `trainworld/sim/src/track/world_tests.rs#t6723_nearly_full_trunk_settles_in_few_rounds`,
  `trainworld/docs/track-and-service.md`.

## Tests and done command (B)
- The tree's `t6723_nearly_full_trunk_settles_in_few_rounds` (y_junction, built Middle stop) stays as approved
  mid-build. Under the toggle it must take more updates than without it (the worker measured 7 and 5).
- The three tests pass with their expected results unchanged.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then
  `node trainworld/checks/gates.mjs --change fix`. Budget row "Trip figures, sim". The orchestrator runs the NYC figure
  diff and asks a builder for one `perf_bench` NYC run (a speedup).
- **Estimate**: about 5 changed lines, a doc sentence, a rebase, the toggle, four paired native loads (about 20 min of
  runtime, mostly Korea), and the full suite. About 50 min, Astra (gpt-6.3-astra). The first run took 90 min
  including three stops.

## Track rules
docs/track-rules.md: no rows added, removed or changed by either landing. This is service settling and capacity
sharing, not track; the tram-crossing rule lives in docs/track-and-service.md (T-3032), and A makes the code match it.

VERDICT: simplest. The probe rule is one signed formula (the corner at capacity rules out any one-sided probe). The
fill rule charges each line once, at its own rate. They are separate faults, and the fill lands first.
