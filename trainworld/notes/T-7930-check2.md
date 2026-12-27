VERDICT: simplest

1. Moving boats into `TRAIN_TYPES` with `pull: [f64; 3]` on `TrainSpec`/`Motion` and deleting `ferry::profile`, `LineSvc.boat`, the `Boat` spec methods, and the separate boat constants is the simplest model: one type table, one run calculator, no old path kept beside it, and no train/boat branch in [profile.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7928/trainworld/sim/src/track/profile.rs#L49-L61).
   rule: A boat is a row of the train type table and its run is worked out by the same run calculator as a train's; exceptions: a ferry route keeps its own per-point water speeds on the 45 km/h `BOAT_TOP` scale (keep: water clearance and bends vary along the route, not by track kind) and buses stay outside the table (keep: road-pace model with no acceleration profile).

2. edit time ok
   `build_ferry` ([build.rs:698-745](file:///C:/Users/anita/projects/maps/.tw-trees/t7928/trainworld/sim/src/track/service/build.rs#L698-L745)) still builds one profile per direction per changed ferry line via `profile::run` (reusing thread-local `Scratch`), and `line_type` reads `line_ferry[l]` in O(1); no new pass, whole-world scan, or skipped gate.

3. derived state: none
   Removes `LineSvc.boat` ([service.rs:254](file:///C:/Users/anita/projects/maps/.tw-trees/t7928/trainworld/sim/src/track/service.rs#L254)); `Run.motion` is already populated at build time.

4. visible: as asked
   Published play is unchanged. Under `?channel=next`, `NEXT_TRAIN_TYPES` raises Small boat accel/brake to 0.25 m/s² and Medium to 0.20 m/s² (Large stays 0.15 m/s²). Braking follows acceleration as one rate does both today; Anita's ask named acceleration only, and the plan flags that for the report.

5. limits: ok
   No fixed speed/memory stop rule, no penalty/rule/test limit removed or loosened (`boat_sizes_carry_buy_run_and_undo` tightens its small-boat tolerance from 0.5 s to 1e-6 s), and no `track-rules.md` row changed.

6. gaps: three fixes needed against `.tw-trees/t7928`:
   - **`net/edit.rs` shape mismatch (Step 3):** There is no `line_stands` in `.tw-trees/t7928`. T-7928 has `stands` (:178), `line_stand_s` (:183), `stands_on` (:189), and `stands_of` (:193) in [net/edit.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7928/trainworld/sim/src/track/net/edit.rs#L166-L205). Because `stands` takes an unstored `d: &LineData`, `stands_of` cannot call `self.line_type(id)` — replace `Some(boat) => boat.dwell_turn()` (:202) with reading `boat.kind().spec()` (`(s.dwell_s, s.turnaround_s)`). `line_type` (:166) still gets the `self.line_ferry[l as usize]` check so `fleet_kind` and `run_costs` drop their ferry branches.
   - **`app/src/game/fleets.ts` missing from Production files (breaks `tsc`):** In [fleets.ts:18](file:///C:/Users/anita/projects/maps/.tw-trees/t7928/trainworld/app/src/game/fleets.ts#L18), `RAIL_FLEETS: Record<(typeof TRAIN_TYPES)[TrainType]["fleet"], Fleet>` will fail typecheck once `TRAIN_TYPES` gains boats' fleets `3`, `5`, `6`. Add `fleets.ts` to Production files and include `3: "mediumBoats", 5: "smallBoats", 6: "largeBoats"` in that map (or narrow its key type).
   - **Minor stale names in the plan:** [boarding.ts:236](file:///C:/Users/anita/projects/maps/.tw-trees/t7928/trainworld/app/src/game/boarding.ts#L236) is `accountCars` (not `vehicleCarCapacity` as listed on plan line 89; also drop `BOAT_CARS` from the comment on :245). [wasm/money.rs:309-324](file:///C:/Users/anita/projects/maps/.tw-trees/t7928/trainworld/sim/src/track/wasm/money.rs#L309-L324) `line_type` and `set_line_type` already return `255` and refuse boat codes for ferries on `.tw-trees/t7928`, so they need no edits.
   - **Verified ok:** All Run commands (`agent_cargo.py test/wasm`, `tsc --noEmit`, `npm run test:ts`, `wiki_build.py`) match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py) and the "Trip figures, sim" budget row; full Rust suite runs once with `--next`; no new `#[test]` added.

## Extra checks requested

- **Published play figures (to the bit?):**
  - Speeds, stop/turnaround times, prices, running costs, and crush capacities are **bit-for-bit identical** (`Boat::v` returns `v` untouched at 45 km/h and uses `65.0 / 3.6 == SMALL_TOP` for Small; `car_crush = CRUSH_PER_CAR * riders_scale` with `cars = 1`; `run_train_km + 1 * 0.0`).
  - **Run times** are **not strictly bit-for-bit** on short triangular hops (`profile::cross` vs `ferry::segment`) or Small-boat climbs past 60 km/h (split at `ACCEL_SWITCH_V` with equal `0.15` rate): they match to `~1e-12 s`. Against `AUTO_SLACK = 1.005`, held saves' boat lines keep identical fleet counts and schedules. Trains stay bit-for-bit identical.
- **Second copies of boat numbers:**
  - App: `BOATS` reads `TRAIN_TYPES`, `BOAT_CARS` is deleted, and `ferry/route.ts` `ACCEL`/`runSeconds` move out of app into `checks/t2192-ferry-routes.mjs` (a check-local estimate). `V_OPEN = 45 / 3.6` and `V_CHANNEL = 10 / 3.6` in [ferry/route.ts:49-50](file:///C:/Users/anita/projects/maps/.tw-trees/t7928/trainworld/app/src/ferry/route.ts#L49-L50) remain as the route-search scale (matching `ferry.rs`).
  - Wiki: [wiki/ferries.md:7-9](file:///C:/Users/anita/projects/maps/.tw-trees/t7928/trainworld/wiki/ferries.md#L7-L9) moves speeds and running costs to `*_BOAT.*`, but still hardcodes `2*RATED_PER_CAR` and `8*RATED_PER_CAR` — consider switching those to `MEDIUM_BOAT.riders_scale*RATED_PER_CAR` / `LARGE_BOAT.riders_scale*RATED_PER_CAR` so capacity has no second copy either.
- **File overlaps:**
  - `.tw-trees/t7790` (`en.json`, `context.json`, `regionRules.ts`, `moneyRules.ts`): **none**.
  - `T-7984` ([notes/T-7984-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7984-plan.md)): overlaps `sim/src/track/service/build.rs` (different functions: `build_ferry`/`same_build` vs `rail_line`) and `sim/src/track/wasm/tests/fleet_tests.rs` (both edit `t7691_type_rows_hold_todays_values`). Also note for T-7984: its plan (line 32) expects every key of `TRAIN_TYPES` except `train` to have a summary option in `en.json`, which will need to exclude the three boat keys once T-7930 lands.
  - `T-7991` ([notes/T-7991-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7991-plan.md)): overlaps `app/src/game/boats.ts` (`BOATS` vs `boatStock`) and `app/src/game/fleets.ts` (`RAIL_FLEETS` vs full rewrite).

## Goals

No goal id in T-7930's head tag ([TASKS.md:407](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L407)).
goals: none further away (Saves 1 holds: save bytes, loaded speeds, and fleet counts are unchanged).

CHECK: PASS WITH FIXES
