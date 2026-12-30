# T-8210 — Count the passing plans a crossover really changes

**Call made mid-build, 12-30 03:45 (orchestrator, to t8210):** Very good count. Stopping was right, and your table shows two better places. Measure both in the same tree with the same driver and rows (227/62, 227/63, 35/88, 35/89 and the controls), at most an hour, 2 cores; nothing is built for landing yet. (A) Evicted rates on plans that did not change, 7.5 to 8.0 G a slow click: MEMO = 16 in overtake.rs is smaller than the 22 to 24 updates of one settling. Count with room for 32, 64 and 128 answers: G saved, entries really used per plan at the end, bytes on player-big in all, cost of the lookup (it scans?), and whether dropping the oldest used rather than the oldest put in does the same with fewer. (B) Times that differ by under a billionth of a second, 7.4 to 8.7 G on three slow clicks: where the drift comes from (which sum is built up in another order after the edit), and what happens if a plan takes its times in whole steps of 2^-20 s once, where it is built (plans_of or its caller), so equal stretches compare equal: G saved, whether two neighbouring values still fall on different sides of a step, and how far holds, delays and trip times move on player-big, player-typical and shinkansen (largest and count over 0.001 s). Exact equality of the inputs stays; no tolerance in the comparison. For both together: the click's total. Write it into notes/T-8210.md under 'Two better places', with the smallest change for each in words, lines and risk. Remove the probes, report 'Code written' with no production change.

**Call made mid-build, 12-30 04:49 (orchestrator, to t8210):** Very good measuring, and the call is yours: make the change, MEMO = 64 in track/overtake.rs, nothing else (no last-use order, no rounding). Its comment says in one line what the number buys and what it costs. Then the tests that touch overtake, agent_cargo.py check, clean WASM, and edit-work.mjs t8210 --saves typical, then big, with the verdict. notes/T-8210.md keeps the rounding result in about ten lines, so nobody tries it again. A changelog item only if a player would notice: 15% off the four slowest clicks on a big save is one line, 'some edits on big networks with passing trains are faster'; leave it out if edit-work shows less than 5%. If edit-work can't start in your sandbox, stop and report the command and exit code; the landing agent runs it then.

## Now [read]
- The four slow clicks totalled 204 G under the old rule. Individual figures were 54.4, 51.3, 47.6 and 50.6 G (`trainworld/notes/T-8125.md:92–107`). These were a switched build, not an independent master run.
- The attribution of 15–17 G to `sweep_held` and about 1.5 G to `fill_pass` is in **`trainworld/notes/T-8125-plan-2.md:91–94`**. I found no count of changed passing plans.
- Edits call `update_scoped` with touched resources (`trainworld/sim/src/track/world/history.rs:1738`). Its incremental branch adds rebuilt lines' paths and calls `Capacity::update` (`trainworld/sim/src/track/service/build.rs:972–992`).
- `trainworld/sim/src/track/capacity.rs:1595–1640,1678–1713` already saves old plans, reconstructs affected stretches and reuses equal plans, including weekday donors.
- `trainworld/sim/src/track/overtake.rs:349–369,382–396` already shares outcomes and memoises 16 rate combinations. A miss calls `best`, which sweeps each phase (`:401–425`).
- `same_as` compares all `Point` fields. `sweep_held` and `sweep` read start times, spacing, the ordered arrival/departure times, passing flags and next passing indices (`overtake.rs:476–490,504–604`). Node numbers and physical offsets also serve other readers (`:338–347`).

## The rule
**Keep the newly built plan's actual locations. Reuse an existing outcome only when every input to its calculation is unchanged, including the rates and headway cap.**

## Steps
1. **Count first.** Copy `artifacts/trainworld/scratch/t8125/count.mjs` into this tree's scratch directory. Change `TREE` at line 8. Remove the old experiment's calls at lines 21, 33 and 43–64, keeping the instruction totals, answers, hashes and trips.
2. Replay its `rows` sequence unchanged (`count.mjs:90–117`), including Undo and settle. Count 227 rows 60–63 and 35 rows 86–89. The first two of each are controls. Count click and subsequent settling separately.
3. At `Capacity::update`, count old, newly constructed, reused, donor and unmatched plans by fast/slow line and run. Count each shared `Arc` once per update. Record full builds separately (`service/build.rs:972–980`).
4. At `Plan::outcome`, count hits, misses, requested rate keys, prior eviction and previously unseen rates. At `best` count actual sweeps and their G. Separate weekdays and weekends. Use temporary counters only.
5. For each unmatched plan compare all old plans of the same run pair. Classify exact equality, location-only differences, changed sweep inputs, and genuinely new stretches. Report each class's misses and G. Include the first differing field and magnitude. No approximate equality.
6. **Decision.** If most costly misses are new rates, genuinely changed timings or new stretches, stop with the table. Reusing those answers would be wrong. If they are equal plans lost through global rebuilding, fix that call's scope separately. Do not add a second cache.
7. Only if location-only differences account for the costly misses, separate outcome equivalence from `same_as`. Compare exactly the sweep inputs above, retaining the run pair. Keep full equality for sharing the entire `Arc<Plan>`.
8. At the existing old/donor selection (`capacity.rs:1683–1705`), let a rebuilt plan absorb an outcome-equivalent old plan's memo when full equality fails. Retain its own points and offsets. Keep the existing rate lookup and eviction policy. No saved state, spatial matching or repair pass.
9. Remove counters and compare clean builds. If the avoided sweeps do not materially reduce the slow clicks, withdraw the production change and retain the measurements.

## Tests and changed expectations
- In `an_edit_beside_passing_tracks_changes_nothing` (`trainworld/sim/src/track/overtake/tests.rs:235–242`), add the measured crossover case reduced to the existing `shinkansen` scene. Warm the rates before the edit. Require unchanged sweep inputs, changed location metadata, and reuse of the warmed `Arc<Outcome>`. Master must miss this reuse before step 7.
- In `plan_best_averages_only_the_days_drift` (`overtake/tests.rs:357–389`), vary one sweep input at a time and then rates. Require a fresh calculation matching uncached `best`. Include changed passing flags, next index, start, spacing and point times.
- Keep `same_as_global` (`overtake/tests.rs:97–107`) and weekday/weekend full-plan sharing (`trainworld/sim/src/track/world_tests.rs:453–470`). No change to capacity, holds, delays, phases, route hashes, trip times or accepted edits.
- Only the count of redundant sweeps and instruction totals should fall. The advertised 15–17 G is an upper bound on the opportunity, not an expected saving.

## Done when
With the adapted driver, `node artifacts/trainworld/scratch/t8210/count.mjs old rows` against master and `node artifacts/trainworld/scratch/t8210/count.mjs new rows` against the tree, selecting the corresponding build in the driver. Repeat with `own`.
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test overtake`, then `test --full` and `wasm` with the same runner. `node trainworld/checks/edit-work.mjs t8210 --saves typical,big`. `node trainworld/checks/gates.mjs --change fix`.
Publish the before/after table, including the controls and unchanged answers. The count alone is a useful result if step 6 stops the work.

## After the check (this wins over the steps)
From T-8210-check.md (simplest, pass with fixes):
- **Count first (steps 1 to 6), at most an hour, 2 cores.** Reset and read `counts()` round `settle()` too, so the click and what follows it are counted apart; line 63's print stays. Call count.mjs by its full path. Line numbers: the check gives today's.
- **Build steps 7 and 8 only if** plans that differ in place alone, and whose rate was already in the old plan's memo, make up at least 5 G of a slow click (a tenth of click and settling together). Anything else, new rates, changed times, new stretches or whole rebuilds: stop, write the table into notes/T-8210.md, report what the costly misses are and what would help them.
- Step 8 records an absorbed plan in `kept`, so stations sharing it don't scan again.
- Without a change in production code: no edit-work, no full tests.

## Production files
- `trainworld/sim/src/track/capacity.rs#update`
- `trainworld/sim/src/track/overtake.rs#*`
- `trainworld/sim/src/track/overtake/tests.rs#*`

VERDICT: on the edge — the measurement is worth doing. Master already reuses equal plans. I cannot establish that a second equality comparison earns its cost until the misses are classified.
