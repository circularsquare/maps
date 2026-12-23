# T-7481 plan: points use the running cost that profit uses

**Settled (orchestrator, 12-23):** landing B (the sim's old sums go, nothing visible) builds now. Anita said yes to landing A on 12-23 ("should align with profit. these probably shouldnt be allowed to diverge"), so A and B are built together; old leaderboard scores stay. In `old-save-survey.mjs` divide `line_run_rates` by 1e6; `frontier.rs` drops its `* 1e6`.

**Read first**
- **The brief is missing a second difference.** Points read `line_demand_tph`, the rate riders wait by. The charge uses the trains actually run. The two differ wherever a line's or the game's hours change partway through a period, so some 24-hour lines move too (section 2).
- **One change would fail silently.** The worker never receives `runCost`. `clockWorked.ts:116` casts `FedLine` to `DemandView`, so forgetting to add it passes the typecheck and quietly uses the line's current cost.
- **Goals:** none in GOALS.md gets less true. Edits do slightly less work (P1).

## 1. Simplest model

**Invariant: `TrackApi::line_run_rates` is the only place that prices a line's trains. A weekday's cost is its five weekday rates x hours x the line's country factor. The charge, profit and points all read it.**

| Where running cost is computed | After |
|---|---|
| `wasm/money.rs:127` `line_run_rates` | **The only owner** |
| `clockMoney.ts:131` `regionLines` (the charge) | Stays, reads the owner |
| `profitEstimate.ts:38` `lineRunningADay` | Stays, calls the shared sum |
| `pointsRules.ts:176` `coverLine` with `runPerKm` | Its own formula goes, calls the shared sum |
| `money.rs:94` `running_cost`, `:119` `running_cost_period`, `:256` `running_cost_with` | Deleted |
| `kept.rs:1082`, the kept `running` sums | Deleted |
| `bin/frontier.rs:405`, `tools/old-save-survey.mjs:99` | Read the owner |

- **Shared sum:** `weekdayCost(rates, factor)` in `runningCost.ts`, about 2 lines. `profitEstimate.ts` can't be imported by the worker because it reads page signals.
- **Derived state:** nothing new. `LineDemand.runCost` already records what a result was solved with. One stored set of sums goes away.

## 2. How much points change

A line's points are multiplied by fares / running cost, at most 1. **A line whose fares still cover the new cost doesn't change.** The figures below are for lines that don't cover it.

**Service ends at midnight, default hours.** The evening gains half a one-way run, capped at 2 hours. The rise in cost is (evening trains x half run) / train-hours in the day.

| One-way run | Points, same trains 6:00-24:00 | Points, half the trains in the evening |
|---|---|---|
| 30 min | -1.4% | -0.8% |
| 1 hour | -2.7% | -1.5% |
| 2 hours | -5.3% | -3.0% |
| 4 hours or more | -10% | -5.9% |

- **Worst case:** -33%, for a line that runs only in separate 4-hour periods with runs of 4 hours or more.
- **Real save:** in the day-114 Helsinki save the network's running cost rose 8% (US$162.0M to 175.2M), nearly all of it on two ferries.

**24-hour line**
- **Default hours: 0%.** No period is followed by a gap.
- **Changed hours: a few percent either way.** Example: the morning starts at 5:00 with 12 trains an hour after 3 at night. Points used about 3.4 trains an hour for the night, and the charge uses 4.5. That is about -3% for a typical day.

**Service ends partway through a period.** Points can go up. With the same trains from 6:00 to 1:00, points were charged for 24 hours and the line runs 19, so they rise up to 26%.

**Stored scores and the server**
- **Server:** it only checks that points are in range and that a city isn't above its game's total (`trainworld.go:640`, `:665`). No server change.
- **Leaderboards:** each game keeps the score it last sent. A game nobody reopens keeps its old score and is ranked against new ones. A reopened game sends its new score once its trips are calculated, if the player is signed in.
- **In the game:** the score shows a dash after loading, then the new figure. Points already in the hour and day ledgers stay. They show only when no trips have been calculated.
- **Stars, goals and achievements:** none read points.

**What a player sees:** a slightly lower score on loss-making lines that stop at night, clearest on long ferries and intercity lines. No new text or controls.

## 3. Landings and what is deleted

Two landings, in either order. They share only docs. Line counts are from reading, within about 10.

### Landing A: points use the shared cost (visible, `--change fix`)
About 40 lines out, 15 in.
- **`FedLine`, `fedLine`:** add `runCost`; drop `tph` and `cars`, which only `coverLine` read.
- **`coverLine`:** `run = weekdayCost(dm?.runCost ?? l.runCost, runFactorOf(runShares, zoneCountry))`. Both sides are US$. The fallback stays because a cached result has no `runCost`.
- **`CoverLine`, `coverFor`:** lose `r` and `st`. Keep comparing `l`, since the fallback reads it.
- **`coverFor`'s `pair` map goes.** Its key is the line id, so every group holds one line.
- **Also deleted:** `runPricesOf`, `runPerKm`, `RunPrices`, `busRunKm`, `BusRates`, `keptRun`, `runNow`, and run prices in the `workedInputs` key. `boatRunKm` stays for the Money tab.

### Landing B: the sim's old sums go (nothing visible, `--change refactor`)
About 95 lines out, 25 in.
- **`money.rs`:** `running_cost`, `running_cost_period`, `running_cost_with`, `set_line_run_factors`, `line_run_factor`, and the "running" pair in `kept_check`.
- **`kept.rs`:** `running`, `note_lines`, the `lines` list, `LineMoney.run_factor`, and the `run_factor` argument throughout. `fleets_and_running` becomes the fleet alone.
- **Keep `lap_m` and `round_trip` in `LineMoney`.** They still catch a changed run that nothing named, which the profile tables need.
- **`wasm.rs`, `saves.rs`, `touched.rs`:** the `run_factor` field and its uses.
- **`edit_fuzz.rs`:** calls `line_run_rates` in place of `line_run_factor`.
- **`reach-known.json`:** the two `running_cost_with` rows go.
- **`old-save-survey.mjs`:** T-7506 still needs it, and it opens 0.4 builds too. Use `line_run_rates` where the build has it, else `running_cost_period`. Add a comment that the 0.4 figure leaves out late trains, so "costs more a day" can list a save for that alone.

## Deletes
symbols: runPricesOf, runPerKm, RunPrices, busRunKm, BusRates, keptRun, runNow, running_cost_with, set_line_run_factors, line_run_factor, fleets_and_running

`running_cost_period` also goes from the sim and the app, but its name stays in the survey tool until T-7506 deletes that. `running_cost` is left off because it is part of other names.

## 4. Tests

**No expected running cost changes.** The Rust tests read periods where the next period also runs, so both functions give the same number. Add one test helper, `run_hour(a, period)`, in `wasm/tests/util.rs`: the lines' `line_run_rates` for that period added up, in US$M. Old levels 0, 1, 2 become periods 0, 3, 4; levels 3, 4, 5 become 5, 8, 9.

| Test | Old | New |
|---|---|---|
| `runningCost.test.ts:41-43` | `runPerKm` gives 20,29,6,8,20,40 | Deleted with the function; Rust tests cover these prices except Small boats |
| `moneyRules.test.ts` | None | New: through `fedLine`, a line's cover is fares / `weekdayCost` of the solved rates, not the line's current ones |
| `blueprint_tests.rs:283-289` | Factor 0.39 gives 0.39x, then clears | Deleted: the sim holds no factor |
| `kept_tests.rs:91-92` | Kept money matches after a factor change | Deleted, same reason |
| `ferry_tests.rs:71` | `running_cost(0)` = the hour's cost | Deleted; line 74 checks the same number |
| `balloon`, `bus` (3 tests), `ferry:283`, `t1071` (2 tests), `blueprint:282`, `fleet` (2 tests), `ground` | `running_cost...` | Same numbers through the helper |

**Stop rule:** if any number in the last row changes, stop and report it.

**Landing A commands**
1. `npm run check --prefix trainworld/app`
2. `npm run test:ts --prefix trainworld/app src/game/runningCost.test.ts`, then the same for `src/game/moneyRules.test.ts`
3. One before-and-after game run on `artifacts/trainworld/scratch/t6215/fetched/trainsworld-helsinki-day-114.save`, on master and on the tree. List each line's fares / `lineRunningADay` and each region's points. Lines that cover their cost must not move. The others must fall by the ratio of the two costs.
4. `node trainworld/checks/gates.mjs --change fix`

**Landing B commands**
1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no `--full`: routes and capacity don't change)
2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then the typecheck
3. `node trainworld/checks/edit-work.mjs <tree>` once
4. `node trainworld/checks/gates.mjs --change refactor`

## 5. Docs
- **`track-and-service.md`:** "Running cost" adds points to the readers. "Points" replaces `lineCover` and says the cost is the one profit uses. Line 2119 names `line_run_rates`.
- **`architecture.md:387-395`:** drop running cost and the price factor from the kept money.
- **`track-rules.md` R96:** the code cell names `line_run_rates`. The rule's text doesn't change.
- **`code-map.md:272`:** drop "per km".
- **SPEC.md and the wiki's points page:** still true, no edit.

## Production files

Landing A only; landing B has its own list below.
- `trainworld/app/src/game/pointsRules.ts#runPricesOf#coverFor#CoverLine#coverLine`
- `trainworld/app/src/game/runningCost.ts#RunPrices#runPerKm#weekdayCost`
- `trainworld/app/src/game/profitEstimate.ts#lineRunningADay`
- `trainworld/app/src/game/buses.ts#BusRates#busRunKm`
- `trainworld/app/src/game/demandFeed.ts#fedLine`
- `trainworld/app/src/workers/protocolWorked.ts#FedLine#WorkedFigures`
- `trainworld/app/src/workers/clockWorked.ts#keptRun#runNow#workedInputs#work`
- Tests: `trainworld/app/src/game/runningCost.test.ts`, `trainworld/app/src/game/moneyRules.test.ts`
- Docs: `trainworld/docs/track-and-service.md`, `trainworld/docs/code-map.md`

## Files of landing B, for its own launch
- `trainworld/sim/src/track/wasm/money.rs#running_cost#set_line_run_factors#line_run_factor#running_cost_period#kept_check#running_cost_with`
- `trainworld/sim/src/track/wasm/kept.rs#LineMoney#Kept#default#line_money#note_lines#everything#refresh#from_whole#whole#money_moved#lines_moved#fleets_and_running#running`
- `trainworld/sim/src/track/wasm.rs#TrackApi`
- `trainworld/sim/src/track/wasm/saves.rs#load`
- `trainworld/sim/src/track/wasm/touched.rs#kept_with`
- `trainworld/sim/src/bin/frontier.rs`, `trainworld/sim/src/bin/edit_fuzz.rs`
- `trainworld/tools/old-save-survey.mjs#extract`
- `trainworld/checks/reach-known.json`
- Tests: `trainworld/sim/src/track/wasm/balloon_tests.rs`, `trainworld/sim/src/track/wasm/bus_tests.rs`, `trainworld/sim/src/track/wasm/ferry_tests.rs`, `trainworld/sim/src/track/wasm/kept_tests.rs`, `trainworld/sim/src/track/wasm/t1071_tests.rs`, `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs`, `trainworld/sim/src/track/wasm/tests/fleet_tests.rs`, `trainworld/sim/src/track/wasm/tests/ground_tests.rs`, `trainworld/sim/src/track/wasm/tests/util.rs`
- Docs: `trainworld/docs/track-and-service.md`, `trainworld/docs/architecture.md`, `trainworld/docs/track-rules.md`

## 6. Minutes and builder
- **A: 25-30 minutes. B: 40-45 minutes.** T-7466 took 39 and T-7464 took 40, both Opus.
- **Sonnet can do both.** The choices are settled here and the numbers are easy to check.

## 7. Changelog and the question
**Changelog** (`--area fares --fix`, from landing A): "Points now count the running cost of trains finishing their trips after service ends." Add `--note "same cost as c1002"`, the unpublished profit item, so the two can be folded.

**Ask Anita:** A line's points go down when its fares don't pay its running cost. Points currently leave out the cost of trains that finish their last trip after service ends, but your cash and profit include it. Should points count it too? Loss-making lines that stop at night would usually score 1-3% lower, and up to about 10% lower on very long ferries. Lines that pay for themselves stay the same. A few lines with changed service hours would move a little more, up or down. On the leaderboards, a game nobody reopens keeps its old score, so it could rank slightly higher than it should. I'd say yes, and leave the old scores alone: the difference is small, and points and profit would then agree.

Landing A waits for her answer. Landing B doesn't.

VERDICT: PASS - simplest: one priced rate per line, read by the charge, profit and points
