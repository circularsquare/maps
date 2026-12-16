# T-6748 plan: settling never hands a line zero rate

Planner p6748, 12-16, read-only. Written against master at f7299ca7f. Paths are under `trainworld/sim/src/track/`
unless they start otherwise. Nothing was run here.

## Finding: T-6736 already did this task
- **T-6748's Context is the worker's follow-up text from T-6723's mid-build call of 12-16 10:33** (notes/T-6723-plan.md,
  "Call made mid-build, 12-16 10:33"): "Capacity::fill counts a line as fixed at its full rate on one crossing before
  cutting it elsewhere ... (465 -> 653 rounds here, also on master)".
- **That follow-up was filed and built as T-6736** ("A tram gets the room the trains at its crossing actually leave",
  notes/T-6723-design.md section 2, "The worker's follow-up ... is that fill task"). It landed 12-16 12:04 as
  fbc695379 (ARCHIVE.md line 8, landings.jsonl t6736).
- **T-6748 was filed at 13:05** by orchestrator 12 from the handoff (739cf2768), an hour after that landing, with the
  pre-T-6736 wording "master has the fault too". On master today it does not.
- **Measured on master with T-6736** (T-6723's landing B run, notes/T-6723.md "Landing B with downward probes
  restricted to full track"): World Sandbox day 73 load 16 rounds with the old probe, 11 with T-6723's; "No settle
  reached 80 active rounds". Before T-6736 the same load took 465 (old probe) and 653 (new), with 1 and 7 capped
  settles, all of them tram line 24 given zero at crossings 1370/1371.
- So the task's goal ("never hands a line zero because another line was counted twice; fewer settle rounds at load")
  is met by T-6736 plus T-6723. **Plan: close T-6748 as done by T-6736. No build, no landing.**

## Simplest model and invariant (as it now stands on master)
- **Invariant: every line loads every resource at the one rate the fill returns for it.**
- Only one kind of use can't hold its line back: a train at a tram's flat crossing (`Capacity::caps` false only for
  non-owners of a `Tag::Crossing { yields: true }`). Trams never load a train's crossing resource
  (capacity.rs `build_crossings`, T-3032).
- `Capacity::fill` (capacity/fill.rs) runs `fill_pass` once. If a wanted line used such a crossing, it runs once more,
  charging that use, and deciding whether the crossing is active (`sides`), at the line's pass-1 rate. Nothing is
  stored or repaired: both passes are scratch inside one call.
- **Why nothing simpler works:** progressive filling cannot take a rate back, so a single pass must charge the
  train before it knows the train's rate. Freezing the crossing only when its trains freeze lets trams overfill it
  meanwhile (T-6723-design.md, "Simpler, rejected").
- **Where it is exact:** a train's rate depends only on resources that can hold it back, and pass 2 changes only the
  fixed load at tram crossings, so wherever trams and those trains share no limiting resource the train's pass-2 rate
  equals its pass-1 rate and the crossing is charged exactly.
- **Where it is not, and why that is no fault of this task:** a tram line may run onto rail track
  (tram_tests.rs `a_tram_line_runs_onto_rail_track_and_a_train_line_keeps_off_tram_track`). Then a tram shares a
  section with a train, and pass 2 is one step toward a fixed point, not the fixed point. Either outcome is stable:
  a crossing over by a little reads full, so the tram is held (`on_full_track`), not asked again. A tram at zero
  there is the trains' real rate filling the crossing, the documented rule, not a double count. No loop follows, so
  nothing here needs building; if a save ever shows one, it is a new task with that save.
- docs/track-rules.md: untouched (0 rows added, 0 removed). The rule lives in docs/track-and-service.md (T-3032,
  "a tram's capacity through the crossing is what the trains leave"), which the code now matches.

## Places that change
None. For reference, the code that holds the invariant: `trainworld/sim/src/track/capacity/fill.rs#fill#fill_pass`.

## Readers, from a search (each with its one owner)
- **`Capacity::fill`** (owner: capacity/fill.rs `fill`):
  - world/settle.rs:958 (`fill_rates`, probe and step in `settle_counts`)
  - world/settle.rs:1338 (`reshare_full`)
  - capacity/tests.rs:1099; tests.rs:2032-2033; wasm/tram_tests.rs:314 (`fill_tram_crossing`)
- **`Capacity::caps`** (owner: capacity.rs `caps`, the one place that says which use can't hold its line back):
  - capacity/fill.rs:28, :38 (the fill)
  - capacity.rs:206 (`bottlenecks`), :259 (`each_limit_at`): read stored rates, so already exact
  - wasm/service.rs:757 (held flag); world/settle.rs:1286-1287 (`reshare_full`'s group): read `rho`, which the solve
    computes at stored rates
- **`SETTLE_UPDATES`** (owner: world/settle.rs): world_tests.rs:24-27, :180, :469-471; wasm/tests/fleet_tests.rs:306-312;
  bin/edit_bench.rs:82; wasm/snapshot.rs:278.

## Deletes
- None.

## What the player will see
Nothing new from T-6748. What it asked for is already in master and in the changelog through T-6736 (trams at a
crossing run in the gaps the trains really leave) and T-6723 (fewer settle rounds near full shared track). A save
with a tram crossing a busy train line that full track holds back elsewhere loads in fewer settle rounds than it
did on 12-15: World Sandbox day 73's load went from 465 rounds to 11. Rider figures moved with those two landings,
not with this one; the NYC figure diff the handoff already owes covers T-6723 (and should list T-6736 beside it).
The shape that shows a shift worst: a tram line crossing a train line flat, where the train line is held below its
fleet by full track somewhere else.

## Not asked for
- None.

## Edit time
- Nothing added. For the record, T-6736's second pass runs per level per fill call only when a wanted line uses a
  tram crossing. It is one more walk over resources, no whole-world scan inside a loop over stops, pairs or lines,
  no cache skipped, no whole-save work per edit or preview.

## Derived state
- None. Rates are stored once in `net.line_tph`; the pass-1 rates are scratch inside one `fill` call.

## Production files
- None.

## Tests
- None new. The invariant is already pinned by T-6736's tests in `trainworld/sim/src/track/wasm/tram_tests.rs`:
  `t_new_tram_room_is_what_trains_run` (crossing load at the returned rates at most 1, and exactly 1 where the tram is
  cut), `t6736_tram_gets_room_after_train_rate_rounds_down`, `t6736_train_cut_to_zero_leaves_crossing_inactive`.
- Fixture, if a later task needs one: `held_crossing_train` in that file (built on `tram_over_train(true)`).

## Done command and the load check
- No worker run. `tasks.py done T-6748 --outcome "done by T-6736 (fbc695379): ..."`.
- Load check for the orchestrator, optional since T-6723's paired run already measured master with T-6736: World
  Sandbox day 73 load's settle rounds on current master. Compare with 11 (T-6723 landing B, new probe) and with 465
  (master before T-6736). Close holds if it is near 11 and no settle reaches the 80-round cap.

## Estimate and builder
- 0 minutes of a worker. T-6736 itself took 11.2 min (Astra, agent-tokens.jsonl), +85/-67 lines.
- If the orchestrator wants the optional load figure: one Sonnet builder, about 10 min (a native load of one save,
  as T-6723's paired runs did in about 3 s each plus a build).

VERDICT: simpler exists: close T-6748 as done by T-6736 (fbc695379); nothing to build.
