1. Does a simpler model exist?
VERDICT: simplest
Evidence: Calculating each line's fares and rides once per hour in [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L348-L395) mirrors T-7463's `costs`, lets `localGroups`, `CountryPart`, `cs.incomePerHour`, `cs.ridesPerHour`, and the per-held-line adjustment loop in [clockWorked.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWorked.ts#L226-L266) be deleted, and collapses the single-fleet getters/needed methods in [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L32-L118) onto `fleets()`, `fleet_needed()`, and the free `cars_needed(&a.w)`. No old path or save fallback is kept.

2. Edit time
edit time ok
Evidence: `settle()` drops `localGroups` and the duplicate `fareHour`/`rideHour` calls in [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L156-L157), [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L358-L365), and [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L393); `pay()` drops copying/patching `perHour` and `rides` ([clockWorked.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWorked.ts#L226-L255)); `moneyState()` replaces 8 WASM calls with one `fleets()` copy ([clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L249-L263)). No new scan or skipped cache.

3. Derived state
derived state: none
Evidence: Two stored network-wide totals (`cs.incomePerHour`, `cs.ridesPerHour` in [clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L359-L361)) that had to be kept in sync in `pay()` and `forgetWorked()` are removed; nothing derived is added.

4. Player-visible changes
visible: as asked
Evidence: No UI, text, or changelog changes. In a multi-timezone game, a just-stopped line now matches single-timezone behaviour by keeping its last fares until `work()` runs again.

5. Limits and track rules
limits: ok
Evidence: No fixed speed/memory stop rule, no penalty/refusal/test limit removed or loosened, and 0 track rule rows added, rewritten, or removed (`R96` in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L142) cites `running_cost_with`, which keeps its name).

6. Gaps
gaps: none
Evidence:
- Independent `git grep` of all 20 deleted symbols plus `cars_needed`, `fleet_fast`, `fleet_tram`, `fleet()`, `holidayData`, `lineCountries`, `NO_MONEY`, `running_cost_with`, `regionLines`, and `regionHour` matches the plan's Readers table ([T-7465-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7465-plan.md#L62-L84)) across `app/`, `sim/`, `checks/`, `tools/`, and `pipeline/`.
- Two small reminders for the worker (both files/functions are already in `Production files`): reword the doc comment `TrackApi::running_cost_at` on `running_cost_with` at [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L314) so [deletes.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/deletes.mjs#L3) (`comments included`) passes, and optionally update the stale `fleet_tram` / `fleet_bus_art` / `fleet_ferry*` names in [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L506) (also lines 3322, 3527).
- All master paths exist, including `artifacts/trainworld/scratch/t6215/fetched/trainsworld-helsinki-day-114.save` and [run.js](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7463/run.js). All done commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L307) (`agent_cargo.py test|wasm`, `npm run check --prefix trainworld/app`, `gates.mjs`, `play.mjs`) and fit the budget row (plus 1 app-logic game run with the 2-run stop rule at [T-7465-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7465-plan.md#L138)).

## Goals
No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L782).
goals: none further away

CHECK: PASS
