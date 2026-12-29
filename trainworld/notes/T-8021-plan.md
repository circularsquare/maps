# T-8021 — One wrong-way price for a piece

## Now [read]
- `trainworld/sim/src/track/stubturn.rs:105–114,334–394` computes the slow window on each entry, then also totals seconds for the whole walk and puts them on a switch move.
- The threshold is **450 m**, `trainworld/sim/src/track/throat.rs:82`. The 440 m in the diagnosis is the shunt limit, not the slowdown threshold.
- `trainworld/sim/src/track/net/steps.rs:77–105`, `trainworld/sim/src/track/net/cycle.rs:981–989` charge ordinary stub moves but price a shunt as one uncapped walk.
- `trainworld/sim/src/track/net/cycle.rs:1901–1907`, `trainworld/sim/src/track/stubturn.rs:610–617` add the switch charges back to the stored run, excluding just the qualifying entrance and exit.
- `trainworld/sim/src/track/service/build.rs:163–190` exempts the entire shunt. The timetable already has the simpler rule.
- The mechanism is credible. Its occurrence on the two reported lines is unproved (`trainworld/notes/T-8021.md:36–39`). Boston has a documented master failure too (`trainworld/notes/T-7935.md:42–52`).

## The rule
**Each directed entry has one capped window. Running it outside a shunt pays for that window once. Running it inside a shunt pays nothing extra.** A switch has no running-time charge of its own.

## Steps
1. Before changing prices, instrument the test-only comparison at `trainworld/sim/src/track/net/cycle.rs:1625–1629`. Print both runs, entry indices, switch charges, recognised shunt spans and the two prices.
2. Replay São Paulo day 925 line 17 and Warsaw line 5. Fixture loaders are in `trainworld/sim/src/track/wasm/oneway_tests.rs:945–953` and `trainworld/sim/src/track/wasm/mend_tests.rs:1421–1426,1566–1569`. I cannot establish which Warsaw day the report used. Try both.
3. Confirm by repricing without interior charges, including the recalculation of `Leg::stand`. If the discrepancy survives, compare the search's actual shunt walk with `shunt_span` at `trainworld/sim/src/track/shunt.rs:394–416`. Stop if it is a different fault.
4. Keep the existing per-entry window and its longest-window merge (`stubturn.rs:258–260`). Compute its extra cruise seconds from the same limits and overlap used at `stubturn.rs:370–378`. Share the window exemption with `build_run`, which still needs a speed profile.
5. Remove `wrong_cost`, `StubW::slow_s`, its cost-based ordering and the extra cost carried by `StepKind::Stub`. Keep the switch identity required by `stubs_use_single` (`stubturn.rs:523–542`). Preserve reversal and unbuilt-track information.
6. Use the entry price for ordinary search entries, including starts, candidate exits and closing-entry subtraction (`net/cycle.rs:1208,1300,1351–1355`, `net/propose.rs:292,322`). Keep the shunt walk's own full and partial legs uncapped.
7. In `run_price`, use `each_shunt`'s full spans with the existing partial-length calculation (`shunt.rs:437–447,501–509`). Avoid changing the plain running-time comparison in `net/detour.rs:97–99`. Check the ranking estimate's `stub_steps` consumer (`wasm/order_table.rs:181–208`).
8. Remove probes. No save change, switch exception list or relaxed price tolerance.

## Tests and changed expectations
- Extend `t6348_router_price_is_the_stored_price` (`trainworld/sim/src/track/wasm/cycle_price_tests.rs:25–47`) with the reproduced failing path, under `Bound::Check` and `Bound::Off`. Require the master failure before fixing. Reduce it to a local scene retaining the charged interior move.
- Extend `t6124_shunt_through_plain_joint_not_capped` (`trainworld/sim/src/track/wasm/wrongway_tests.rs:96–135`) with that condition and price comparison. Its existing first-leg window alone does **not** establish a master failure.
- Retain the 0/0/13.5/23.6/50.6/91.1 s cases and crossover choices (`wrongway_tests.rs:30–67`). Measure the actual walk instead of looking up a switch total. Replace the zero-charge checks in `mend_tests.rs:208` and `turns_tests.rs:767` likewise.
- Expected change is the excess stored price disappearing. Timetable caps stay as before. Count changed routes and crossover choices on held saves, especially forks. Explain every changed winner. Keep `assert_price` unchanged (`net/cycle.rs:653–657`).

## Done when
From the builder's tree, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6348 --nocapture`, then `test t6124`, `test --full` and `wasm` with the same runner.
From master, `node trainworld/checks/edit-work.mjs t8021 --saves typical,big` and `node trainworld/checks/gates.mjs --change fix` in the builder's tree for gates. Record the two prices before and after and the held-save differences.

## Production files
- `trainworld/sim/src/track/stubturn.rs#*`
- `trainworld/sim/src/track/shunt.rs#*`
- `trainworld/sim/src/track/net/steps.rs#*`
- `trainworld/sim/src/track/net/cycle.rs#*`
- `trainworld/sim/src/track/net/propose.rs#*`
- `trainworld/sim/src/track/service/build.rs#build_run`
- `trainworld/sim/src/track/wasm/order_table.rs#*`
- `trainworld/sim/src/track/wasm/cycle_price_tests.rs#t6348_router_price_is_the_stored_price`
- `trainworld/sim/src/track/wasm/wrongway_tests.rs#*`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t6299_old_save_end_without_room_runs`
- `trainworld/sim/src/track/wasm/turns_tests.rs#check_junction_turn`

VERDICT: simplest

**After the check (T-8021-check.md):** keep each entry's extra seconds on `st.slow` when it is derived, never `edge_limits` inside the search. R73's code column names `wrong_cost`: change it. Step 7 also covers the start entry at `order_table.rs` line 156. `edit-work.mjs` runs from the tree.
