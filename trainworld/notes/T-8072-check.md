VERDICT: simplest
1. Deleting `TRAM_CARS` ([network.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/demand/network.rs#L29)) and `demandCars` ([boarding.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/app/src/game/boarding.ts#L240)), sending `accountCars` from [clockDemand.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/app/src/workers/clockDemand.ts#L555), and recognising buses via `BUS_SIZE_CARS` leaves `TRAM.riders_scale` ([params.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/track/params.rs#L843)) as the single owner of `0.75` with no fallback path.
   rule: each vehicle's capacity in the trip model is its `riders_scale`-scaled car count from its type row, and a bus line is one whose vehicle holds no more than the largest bus (`0.5` cars, 120 at crush) or stops at a bus-only stop; exceptions: none.

2. edit time ok
   No new loops, scans or per-edit work; `Service::build` ([service.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/demand/api/service.rs#L418)) becomes a plain copy and `bus_line` ([network.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/demand/network.rs#L174-L177)) stays an O(1) float comparison.

3. derived state: none
   Removes a duplicated constant (`TRAM_CARS`) and wrapper (`demandCars`).

4. visible: as asked
   Nothing visible changes. For every line running today, `svc.cars` is bit-identical (`0.75` and `0.5` are exact in f32). Saved trip counts include `l.cars` in the key ([demandCache.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/app/src/workers/demandCache.ts#L160), [demandClusters.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/app/src/workers/demandClusters.ts#L499-L534)), so a save with trams recalculates once on first open to the same figures; landing before 0.6 alongside T-7795 avoids a second invalidation.

5. limits: ok
   No fixed speed/memory stop rule and no track rule rows touched. The conditional drop of the final riders-difference assert in `everyday_trips_see_the_tram_lines_as_commutes_do` ([tram_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/demand/api/tram_tests.rs#L150)) and `longer_trips_see_the_tram_lines_as_commutes_do` ([intercity/tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/demand/intercity/tests.rs#L2959)) names what it was holding up (tram car scaling was part of that diff; the `st_tram` / `TRAM_SLOTS` asserts above still test the flag).

6. gaps: three small fixes needed before launch:
   - **Stale comment in `params.rs`:** [params.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/track/params.rs#L781) (master `:845`) still says `/// Share of an ordinary car's capacity at boarding. Demand applies TRAM_CARS independently.` Add `trainworld/sim/src/track/params.rs#TrainSpec` to `Changes`, `Readers`, and `Production files` to update it.
   - **Stale `NetIn::tram` comment in plan:** Plan line 21 says `NetIn::tram` "now means no boarding penalty, and tram-only stops." In [service.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/demand/api/service.rs#L372-L405), `NetIn::tram` only computes `st_tram` (`tram_stops`); boarding penalty is controlled by `NetIn::street` (`stop_street`, T-4041). Drop "boarding with no penalty" from [service.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/demand/api/service.rs#L289-L290).
   - **Worker allowlist for TS tests:** Plan line 53 writes `npm run test:ts`, which [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210) refuses without a `src/<path>.test.ts` argument. Specify `node trainworld/checks/ts-test.mjs` (full TS suite) or `npm run test:ts --prefix trainworld/app src/game/buses.test.ts`.
   - **Verified focus checks (no gaps):**
     - *Figures today:* unchanged for every running mode (all rail/tram/bus/boat `svc.cars` values match before and after).
     - *Bus classification (`c <= max(BUS_SIZE_CARS) * CRUSH_PER_CAR`, i.e. `<= 120.0`):* Standard bus `70.0` (bus), Articulated `120.0` (bus, exact in f32); 1-section tram `180.0`, 1-car HighSpeed/Intercity `210.0`, 1-car Train `225.0`, 1-car Metro/Monorail/RubberTyred/SmallBoat `240.0` (all non-bus); future 1-car Maglev `150.0` (fixed from bus to non-bus); Cabin `10.0` stays `<= 120.0` as before (left to T-7883 stage 5).
     - *All car paths & tools:* `clockDemand.ts` -> `demandPack.ts` -> `demandClusters.ts` -> `set_network` covered; [frontier.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/bin/frontier.rs#L282) covered; `pack_save_net` ([network.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/demand/network.rs#L542), used by [demand_mem.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/bin/demand_mem.rs#L175)) and [realsave.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/bin/realsave.rs#L743) (used by [calib.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7795/trainworld/sim/src/bin/calib.rs#L113)) never set `NetIn::tram`, so neither changes here (`pack_save_net` is properly deferred under "Not here").

## Goals
- T-8072 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L274-L276).
- goals: none further away

CHECK: PASS WITH FIXES
