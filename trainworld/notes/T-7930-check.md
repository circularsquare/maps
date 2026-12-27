VERDICT: simplest

1. Replacing `ferry::profile`, `LineSvc.boat`, the `Boat` spec methods, and the separate boat constants with three rows in `TRAIN_TYPES` and `pull: [f64; 3]` on `TrainSpec`/`Motion` is the simplest model: one table, one run calculator, no old path kept beside it, and no train/boat branch in [profile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs).
   rule: A boat is a row of the train type table and its run is worked out by the same run calculator as a train's; exceptions: a ferry route keeps its own per-point water speeds on the 45 km/h `BOAT_TOP` scale (keep: water clearance and bends vary along the route, not by track kind) and buses stay outside the table (keep: road-pace model with no acceleration profile).

2. edit time ok
   `build_ferry` ([build.rs:697-743](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L697-L743)) still builds one profile per direction per changed ferry line via `profile::run` (which reuses thread-local `SCRATCH`), and `line_type` reads `line_ferry[l]` in O(1); no new pass, whole-world scan, or skipped gate.

3. derived state: none
   Removes `LineSvc.boat` ([service.rs:252](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L252)); `Run.motion` is already stored on `Run` when a line is built.

4. visible: as asked
   Published play is unchanged; under `?channel=next`, small and medium boat acceleration rises to 0.25 and 0.2 m/s² (and braking follows it, as one rate does both today, which the plan notes for the report).

5. limits: ok
   No fixed speed/memory stop rule, no penalty/rule/test limit removed or loosened (`boat_sizes_carry_buy_run_and_undo` tightens its small-boat tolerance from 0.5 s to 1e-6 s), and no `track-rules.md` row changed.

6. gaps: three small fixes needed before launch:
   - **`ACCEL_LOW`/`ACCEL_HIGH`/`ACCEL_TOP` readers missed:** Step 1 replaces those three constants ([params.rs:158-160](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L158-L160)) with one const array, but [wiki/train-speed.md:24](file:///C:/Users/anita/projects/maps/trainworld/wiki/train-speed.md#L24) lists all three in its `In the code:` line — `wiki_build.py` (`check_refs`, [wiki_build.py:286-302](file:///C:/Users/anita/projects/maps/trainworld/tools/wiki_build.py#L286-L302)) will fail unless `wiki/train-speed.md` is updated too (add to Production files). [profile.rs:1022](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L1022) also asserts against `ACCEL_TOP` and needs updating.
   - **Missed `BOAT_A` / `--next` test sites:** [wasm/ferry_tests.rs:211](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ferry_tests.rs#L211) (`removing_ports_shortens_or_drops_the_line`) also reads `BOAT_A` and must read `TrainType::MediumBoat.spec().accel`. In [ferry/tests.rs:38-39](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ferry/tests.rs#L38-L39), `assert!((t - 46.3).abs() < 0.05 && (d - 160.7).abs() < 0.1)` will fail under `agent_cargo.py test --full --next` (where medium accel is 0.20 m/s² → 34.7 s / 120.5 m) unless that check runs under `live_rules_for_test()` or a fixed 0.15 `Motion`.
   - **Minor reader/location notes:** `BANDS` ([profile.rs:49](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L49)) is read not only by `band` (:53-54) and `Motion::rate` (:59), but also by `acc_dist` (:78), `acc_v2` (:94), `accel` (:156, :159), and `cross` (:234, :240) for speed cutoffs/length (all in `profile.rs`, just need `.0` dropped when `BANDS` becomes `[f64; 3]`). `same_build` is in [service/build.rs:752](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L752) (not `service.rs`) and destructures `boat: _` (:756).
   - Verified ok: all callers of `ferry::profile` ([build.rs:713](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L713), [wasm/ferry.rs:139](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ferry.rs#L139), [ferry/tests.rs:34,54,65](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ferry/tests.rs#L34)), `BOATS`/`BOAT_CARS`, `ferry/route.ts` `ACCEL`/`runSeconds`, `BOAT_CRUSH`, `*RUN_COST_BOAT_KM`, `SMALL_TOP`, and `Boat::*` are accounted for; all Run commands (`agent_cargo.py test/wasm`, `tsc --noEmit`, `npm run test:ts`, `wiki_build.py`) are allowlisted in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py); full suite runs once with `--next`; no new `#[test]` added.

## Main question

- **Train times:** Bit-for-bit identical. `Motion::rate` changes from `BANDS[k].1 * self.accel` ([profile.rs:59](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L59)) to `self.accel * self.pull[k]` with `[1.0, 0.5, 0.3]`; IEEE-754 multiplication is commutative and the `BANDS` speed cutoffs are unchanged.
- **Boat times (Small, Medium, Large):** Identical to floating-point rounding (`~1e-12 s`). With `pull: [1.0, 1.0, 1.0]` and `accel = brake = 0.15`, `rate(k)` is `0.15` in all bands:
  - Medium/Large (45 km/h ≤ 60 km/h): `Boat::v` returns `v` untouched; `acc_dist` and `brake` run the exact same formulas as [ferry.rs:324-358](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ferry.rs#L324-L358); `acc_v2` can cross band cutoffs on long stretches before `.min(v2)`, matching `u2 + 2*a*d` to ~1-2 ULPs.
  - Small (65 km/h > 60 km/h): `Boat::v` rescales to `65.0 / 3.6 == SMALL_TOP`; `acc_dist`/`accel` split at 60 km/h with the same `0.15` rate in both bands (matching total time to `~1e-14 s`), and `push` ([profile.rs:98-105](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L98-L105)) merges the two equal-`a` phases into one.
  - Short hops (`s_fv > s_bv`): [profile.rs:233](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L233) solves `(rhs - c) / (2 * (a + brake))`, algebraically equal to [ferry.rs:372](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ferry.rs#L372) when `a == brake == 0.15`, differing by `~1e-12 s`.
  - Omitting the final standing phase is safe: `state_at` ([profile.rs:939-950](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L939-L950)) and `phaseArriveS` ([profiles.ts:31-34](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/profiles.ts#L31-L34)) already clamp a final braking phase. Passing dwell `0.0` at port 0 in `ferry_quote` fixes the one behavioral difference ([wasm/ferry.rs:138](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ferry.rs#L138)).
- **Old saves needing another boat or train:** No. Train times are bit-for-bit unchanged; boat times move by at most `~1e-12 s` against `AUTO_SLACK = 1.005` ([world/settle.rs:219](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L219)).

## Goals

No goal id in T-7930's head tag ([TASKS.md:414](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L414)).
goals: none further away (Saves 1 holds: save bytes, loaded speeds, and fleet counts are unchanged).

CHECK: PASS WITH FIXES
