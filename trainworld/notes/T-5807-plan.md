# T-5807 plan: Auto stops stand at a complex station serving their way (stage 84-1b)

Read-only session. Write is turned off, so nothing was saved: this text goes to `trainworld/notes/T-5807-plan.md`. Line numbers are from master at e428c1eeb. On master, T-5672 has landed (`Stand`, `stand_at` and `RunStop::stand` are in runs.rs) and T-5543 is landing now. I read T-5814 from its tree's diff only. I ran `git diff` there and nothing else. Paths are under `trainworld/sim/src/track/`.

## 1. Simplest model and invariant

**The simplest model is T-5674's writer, and T-5807 should close into it.** There are two ways to get "an Auto stop stands at a complex station serving the way its run arrives":
- **(a) T-5807 as designed** (notes/T-5672-design-r2.md). The router works out a list of the complex's other stations for each stop (`auto_alts`) on every `CycleInput`, and carries it on `CycleInput` and `CycleRuns`. It widens `stand_at`, the `Pass::new` layers, `stop_nodes`, the estimate (`aim`, `rest`) and `is_mid_stop`. `settle_auto` then works the same list out a second time.
- **(b) T-5674** (notes/T-5674-plan.md step 4, written after the design note). `autofill` stores the serving station once, as `RunStop { node: m, serves: st }`, when it writes the run, and keeps it while it serves (step 2). The router already stands at `node` or `serves` (`runs.rs:46`), so it needs no change.

Why (b):
- (b) stores the answer once, in the field every reader already reads.
- (a) works it out again on every search and once more in settle. It also needs a complex table passed into about 25 production route callers.
- Once T-5674 lands, (a) would only matter when the router arrives at a stop from the other way than the writer's path assumed. It can't:
  - `stand_at` accepts only a serving platform of `node` or `serves`, so the router never builds such a path.
  - T-5674's resplit after routing (`world/impact.rs:291`, Neon note 2: route again if the list changed) catches a changed list.
- The rule precedence agrees: "existing routes staying put" (the kept stand-in) beats "the cheapest automatic choice" (the router picking a cheaper sibling).

**So T-5807 adds no production code.** Its two leftovers move into T-5674's brief:
- R23 reworded (section 3).
- One router-side claim in T-5674's new test (section 7).

**Invariant after T-5674:**
- Every Auto mid stop of a routed line stands at its listed `node` or `serves`.
- Where `serves`'s own platforms don't serve the way its run arrives, `node` is the nearest station of `serves`'s complex that does, written by `autofill` through `serving_station`.
- `resplit(stored runs)` is None after every edit and every reload.
- I2 (`invariants.rs:215`, `:228`) stays strict on node-or-serves and is unchanged.

**Order with T-5674: T-5674 first, and it closes T-5807.**
- Building T-5807 first would put the router alternates in. T-5674's writer would then leave them as dead code, with two owners of "which complex station a run stands at".
- If T-5674's step 4 is ever dropped, design-r2 sections 1 and 3 stand, with a `&ComplexesOnce` on `CycleRuns` made once per outer pass.

## 2. What the player will see

On a line through a station that serves one way only (a one-track station, or one on a one-way leg), trains running the other way stop at the station beside it in the same complex. They no longer reverse through it, and the line no longer breaks. This already happens for lines drawn with today's tools (stand-ins). With T-5674 it also happens on the next edit or reload after a one-way flip, a platform change, or a sister station built later. No new control and no new text.

## 3. Files and size

**Production:** none for T-5807.

**Docs:** the `docs/track-rules.md` R23 row, in T-5674's landing. T-5674 already edits that file for E11, and `docs/track-and-service.md:1540-1547`, which covers the design note's line-1554 qualifier.
- New R23: "An Auto stop may move to another platform of its station when the track there changes, and stands at another station of its complex that serves the way its run arrives where its own station does not."
- Code column: `runs.rs` `autofill`, `perdir.rs` `serving_station`. Drop `(target: T-5484)`.
- Check column: `runs_tests.rs`, `wasm/stop_edit_tests.rs`.

**Tests:** one claim block added to T-5674's new `runs_tests.rs` test (section 7).

**Size:** about 10 minutes added to T-5674, taking it from 105 to about 115. That is one Opus worker and one landing, under 150.
- I took the minutes of finished tasks from T-5674's plan (launch to landing): T-5672 planned 45 and took 32; T-5800 took 103.
- `agent_tokens.jsonl` holds only the planners' minutes for these tasks (T-5672 9.4, T-5803 26.4). I didn't run `agent_tokens.py stats`.
- T-5807 itself closes at T-5674's landing: `tasks.py done T-5807 --outcome "folded into T-5674: the writer stores the serving station"`.

## 4. Edit time

**Edit time ok.**
- There is no router change, so there is no complex lookup in `Pass`, `cycle_cost`, `lap_price` or `settle_auto`.
- The only complex reads are T-5674's `serving_station` calls, through one `ComplexesOnce` per autofill pass (T-5674 plan, "After T-5814"; `complexes_in` in T-5814's `complexes.rs`).

For the record, the rejected (a) was an edit-time risk:
- `CycleInput::of`, `filled` and `line` run inside loops over lines at `world/impact.rs:52`, `world/load.rs:71` and `:632`, and `wasm/saves.rs:74`.
- They also run once per turnback candidate at `wasm/route_search.rs:236`.
- Each of those would build a whole-world table per line unless a `ComplexesOnce` were passed through all of them.

## 5. Derived state

**None new.**
- The stand-in station is stored in `RunStop.node` and saved (`save/encode.rs:1199-1206`).
- It is refreshed by T-5674's `resplit`, which T-5674 owns:
  - in the edit pass: `world/impact.rs:207`; `:260` and `:278` as one check before routing; `:291` after routing;
  - in the reload pass: `platgoal.rs:535`, `world/load.rs:64`.

## 6. Readers of what is shared: the stored stand-in (`RunStop` with `node != serves`)

**Owner:** `runs::autofill`, which after T-5674 is the only writer (through `perdir.rs` `serving_station`).
- `settle_auto` only moves `node` between `node` and `serves` (`runs.rs:548-561`).
- Player writes are Pinned (`wasm/lines.rs:475-477`, `wasm/standin.rs:82-84`, `wasm/stopchip.rs`) or clear a stand-in (`wasm/platforms.rs:692-693`).

**Production readers** (search for `\.serves\b`, tests left out):
- **Router and settle:**
  - `runs.rs:46` (`stand_at`), `runs.rs:74` (`stand`);
  - `net/cycle.rs:465-478` (`Pass::new` layers), `:483` (closing layer), `:515` (`stop_nodes`);
  - `:255-262` (`is_mid_stop`, read by `cycle_cost` at `:1082` and `lap_price` at `:1114`), `:145` (balloon rotation);
  - `runs.rs:537`, `:548-561` (`settle_auto`).
- **Check:** `invariants.rs:215`, `:228` (I2).
- **Views and lists:**
  - `runs.rs:112-113` (`all_nodes`), `:579-581` (`ones_of`), `:592-596`, `:608`, `:621-623`, `:638`;
  - `:672-705` (`sync_views`, picks);
  - `:316-336`, `:354-391`, `:484` (autofill's own reads of the old runs).
- **Saves and copy:** `save/encode.rs:1199-1206`, `save/migrate_runs.rs:97-101`, `wasm/copy.rs:360`.
- **Panels and drawing:**
  - `wasm/lines.rs:184-198`, `:409`, `:421`, `:464-477`, `:549-551`, `:847`, `:919`, `:1084`, `:1293`;
  - `wasm/stopchip.rs:50`, `:63`; `wasm/standin.rs:82-84`; `wasm/polylines.rs:348`;
  - `wasm/platforms.rs:416`, `:532`, `:692-698`, `:778`, `:799`;
  - `wasm/links.rs:1281`, `:1294`; `wasm/onetrack.rs:217`; `wasm/mend.rs:153`; `net/edit.rs:362`.

All of these read `node` and `serves` as stored. None works out a sibling, so none changes.

**Complex table** (T-5814):
- Owner: `complexes.rs` (`complexes`, `ComplexesOnce`, `complexes_in`).
- Readers after T-5814: `way_group` (`perdir.rs`), `part_back` (`net/paths.rs`), `complex_of` (`wasm/lines.rs` `set_station_only`, and tests), and demand's snapshot.

**On the edge, for T-5674's worker (not a new step):** some callers route stored runs without asking `resplit`:
- `wasm/crossovers.rs:2370`, `:2439`, `:2471`; `wasm/turns.rs:292`, `:331`; `wasm/detour.rs:93`;
- `wasm/platforms.rs:448`, `:972`, `:995`; `wasm/vias.rs:247`; `wasm/mend.rs:157`; `passing.rs:466`.

They act on lines the last edit pass already resplit, so a stale stand-in there would mean an edit skipped `affected_lines`. The worker should say in the report if one does.

## 7. Tests and landing checks

**What breaks:** nothing from T-5807, since it has no production change. T-5674's own list stands, with 3-10 failures expected: oneleg, perdir t4715, tracksel t3662, exact t5122, stand_in, stop_pass, impact, legacy_merge and the save tests.

**Fixture:** `double_line()` from docs/test-scenes.md, the only rail scene, set up as the design note says:
- one-track station E on the south track near x 900, and W on the north track near x 1050, linked into one complex;
- or t4715's builder, which T-5674 already uses.

If the premise doesn't reproduce in 2 runs, stop and report the shape needed.

**Claims**, added to T-5674's new test, named `an_auto_stop_stands_at_the_complex_station_serving_its_way`:
- Premise, asserted first:
  - `way_limited(E)` holds;
  - `members(E)` is exactly {E, W};
  - westbound trains are served at W and not at E, with both running hands.
- With the line West, E, East autofilled:
  - run 1 lists `node W, serves E`;
  - `CycleInput::on_track` routes on existing track;
  - `cycle_cost` equals `cost_s`;
  - I2 is clean;
  - with E Pinned in run 1, `settle_auto` never writes W.

**Done command:**
1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the full suite, because routes move; her 12-08).
2. `node trainworld/checks/gates.mjs --change fix` (T-5674's kind).

Check both with `tools/worker_allowlist.py` at launch.

**At landing** (the orchestrator, through a board worker under `bench_hold`):
- the NYC figure diff: total rail trips and the lines that move most; no line over 20%, average under 3%;
- one NYC `edit_bench` default run;
- the Tallinn realsave check that T-5674 already plans.

These are T-5674's landing runs. T-5807 adds none.

**Money:** no new priced step. A stop moved to a sibling station can change the crossovers and trains bought through the routed cycle, the same way it does today (`apply_paid`, `trains_to_buy`).

**For the orchestrator** (not for Anita):
- Fold T-5807 into T-5674 and close it at T-5674's landing? My pick: yes.
- Add the R23 rewording and the test claim block above to T-5674's brief.

VERDICT: FAIL - redo simpler: no router alternates; T-5674's writer stores the serving station once in `RunStop.node` (its step 4) and the router keeps node-or-serves. Close T-5807 into T-5674 (R23 rewording and one test claim, about 10 minutes added), T-5674 first.

For the folded version:
- VERDICT: simplest
- edit time ok
- derived state: none (refreshing the stored stand-in is T-5674's resplit)
- visible: as asked
