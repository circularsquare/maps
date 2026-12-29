# T-8216: A circle's platform list has only where trains stop

**After the check (T-8216-check.md):** The four-track case is covered by the Rust tests, no browser run. Also mend the old `(leaving)` comment in runs.rs. The docs lines are 1909 and 1933 of track-and-service.md. If something doesn't reproduce in 2 runs, stop and report the shape you need.

Read-only plan, 12-28. Same master and predecessor states as T-8147. Line numbers below are T-7783 A unless marked otherwise. No tests run.

## Simplest model

**Use the arrival platforms already on the circuit. Delete the reconstruction of departure platforms.** T-8055 makes this possible. Filtering reconstructed platforms against real stops would keep the cause of the problem.

## Now [R]

- `trainworld/TASKS.md:370-372` gives the goal. `artifacts/trainworld/review/t8055-cloud2-opus.md:5-13` describes the four-track failure. `.tw-trees/t8055b/trainworld/notes/T-8055.md:25-27` records the known uncertainty.
- Master `trainworld/sim/src/track/runs.rs:970-993,1134-1142,1573` fills the starting stand and takes the first platform per station and direction.
- T-8055 `trainworld/sim/src/track/circuit.rs:126-134`, `runs_of`, already gives a closed lap's first row its closing stop's arrival. The stored stop is sufficient.
- `trainworld/sim/src/track/runs.rs:1491-1510`, `line_uses`, `stored_paths` and `leaving`, clone the runs and replace that first arrival with a hypothetical starting stand. `runs_places` at 1091-1100 keeps the first choice per station and side.
- Both `LineData::run_rules` and `Network::line_places` use the reconstruction (`runs.rs:1426-1432,1487-1495`). `plat_uses` then reads `line_plats` and `aimed_platform` ranks other lines' occupancy (`trainworld/sim/src/track/platgoal.rs:224-243,285-304`).
- **T-7783 A does none of this fix.** It retains the reconstruction and the test requiring two platforms on a one-way circle (`trainworld/sim/src/track/wasm/exact_tests.rs:1316-1345`).

## The rule

A circle contributes each actual stopping platform to the existing platform lists. Its first stop contributes its arrival. A genuine train passing through still counts as passing through, under the existing rule (`trainworld/docs/track-and-service.md:1907`).

## Steps

1. In `run_rules` use `net.runs_plats(self.circuit.runs(), true)`. In `line_places` use `self.runs_plats(self.line_runs(i as u32), mid_batch)`. Keep the existing platform eligibility filter at `runs.rs:1474-1485`.
2. In `trainworld/sim/src/track/wasm/platforms.rs:365-432`, `line_platform_users`, call `runs_places(net.line_runs(other))`. Keep its separate path walk for actual through traffic.
3. In `trainworld/sim/src/track/platgoal.rs:187-212`, `through_places`, borrow `self.line_runs(l)` for the stopping test. Keep its arrival walk.
4. In `trainworld/sim/src/track/passing.rs:170-180`, `outer_plat_ops`, delete the map of cloned runs at line 173. Read `net.line_runs(l)` directly at 178. Keep the ranking and Auto-only moves at 182-205.
5. Delete `line_uses`, `stored_paths` and `leaving` from `runs.rs:1491-1510`. Remove the `Network::leaving` explanation from `trainworld/docs/track-and-service.md:1931`. No new save field, migration, platform repair or departure calculation.
6. Keep `runs_places`' existing first-per-direction rule. Counting several genuine stops on different platforms in the same direction is a wider question for the track lead, outside this first-stop defect.

## Tests and changed results

- Extend `t7198_duplicate_platform_names_its_reason` and rename its existing helper (`trainworld/sim/src/track/wasm/exact_tests.rs:1275-1345`). Keep `ring_of_tracks(4)`, built at `trainworld/sim/src/track/wasm/tests/scenes.rs:502-519`.
- One-way A-B-C-A. Read the expected `(side,place)` from run 0's **last** stop. At A require exactly that pair in `line_plats`, `run_rules(...).plats` and the ring's rows of `line_platform_users(other)`. Replace `[0,1]` at 1335 and the subset check at 1337.
- Keep the pre-`derive` kind-change check at 1339-1343. Expected count changes from Circle 2, Balloon 1 to 1 for both.
- Add a two-way exact four-track circle. Move the return arrival at A to the other available platform on its side. Require the two actual closing arrivals in the lists. Check the empty alternative wins `aimed_platform` for another line with equal through traffic. Undo restores the old choices.
- The one-way assertion contradicts the predecessor test directly. For master use the same four-track construction inside `t7198` (`wasm/exact_tests.rs:1274`), adapting the fixture from A. I haven't verified the two-way move succeeds on this geometry.
- **On the edge:** the hint also walks outgoing path entries (`wasm/platforms.rs:416-429`). If the empty platform survives there, trace the actual track entry before changing that walk. Removing genuine through users would conflict with the documented hint. Refer that distinction to the track lead if the fixture exposes it.

## Done when

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`  
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`  
`npm run check --prefix trainworld/app`  
`npm run test:ts --prefix trainworld/app src/game/exactRows.test.ts`  
`node trainworld/checks/gates.mjs --change fix`

Verify the four-track case in Edit stops and another line's automatic choice. Report any unrelated platform, route or held-save changes to the track lead.

## Production files

- `trainworld/sim/src/track/runs.rs#*`
- `trainworld/sim/src/track/wasm/platforms.rs#line_platform_users`
- `trainworld/sim/src/track/platgoal.rs#through_places`
- `trainworld/sim/src/track/passing.rs#outer_plat_ops`
- `trainworld/sim/src/track/wasm/exact_tests.rs#*`
- `trainworld/docs/track-and-service.md#*`

VERDICT: simplest
