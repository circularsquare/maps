1. Does a simpler model exist?

VERDICT: simplest

- Putting `accel` and `brake` on `TrainSpec` as one `Motion { accel, brake }` value and deleting `TRAM_BRAKE`, `Run.tram`, and `Run::brake()` in this landing removes the `if tram` braking split in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L277-L279) and [net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L668) without keeping an old path beside it.
- rule: Each train type accelerates and brakes at the rates in its `TrainSpec` row (`accel` scaling the three speed bands, `brake` in m/s²), with all four types at `1.0` and `0.9` m/s² today; exceptions: none.

2. edit time ok

- `Motion` is read once per line before routing or profiling ([service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L74), [net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L191-L207), [net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1509-L1520), [net/aims.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs#L331-L334)), never inside search loops; [profile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L49-L234) only adds one float multiply per band.

3. derived state: none

- `Run.motion` is rebuilt with `Run` in `build_run` ([service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L74)), replacing `Run.tram`; `Built::prof` in [timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L103-L117) already keys kept profiles by `run.free.duration`, `run.len`, and `run.free.phases.len()`, so a changed `Motion` never reuses a stale profile.

4. visible: as asked

- All four `TrainSpec` rows keep `accel: 1.0` and `brake: BRAKE` (`0.9` m/s²), so run times, UI, strings, and changelog are unchanged.

5. limits: ok

- No fixed speed or memory stop rule (`edit-work.mjs <tree> --saves typical` compares against master in the same run). No penalty, rule, refusal, or test limit is removed or loosened, and no track rule row is added or rewritten.

6. gaps: three fixes needed before launch

- **Missing callers in Readers and Production files**:
  - `CycleRuns { ... }` struct literals also exist in [wasm/tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L670), [wasm/tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L1641), [wasm/tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L1689) (Production files only names `#a_tram_line_runs_onto_rail_track_and_a_train_line_keeps_off_tram_track`) and [wasm/turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L260), [wasm/turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L1417) (omitted entirely).
  - Changing `profile::run` to take `Motion` also breaks [wasm/limits_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/limits_tests.rs#L61) (omitted from Readers and Production files) and [wasm/cycle_price_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/cycle_price_tests.rs#L78) (file is listed for `#CycleRuns`, not `profile::run`).
- **New test in `wasm/cycle_price_tests.rs` will fail `gates.mjs`**: [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L183-L190) runs `unnamedNewTests` on every `sim/src/track/**/*.rs` file not matching `UNKEYED` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L147). `wasm/cycle_price_tests.rs` is not in `UNKEYED`, and `pointerFile` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L183)) only applies outside `sim/src/track/`, so a comment citing `docs/track-and-service.md "Trains and lines"` will not satisfy `gates.mjs` (and R21 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L105) already has the maximum 5 tests). Fix: fold the slower-`motion` check into the existing `t6348_reversal_at_own_stop_out_of_order` in [wasm/cycle_price_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/cycle_price_tests.rs#L51) or place the new test in an `UNKEYED` file such as `wasm/tests/fleet_tests.rs`.
- **`reading.mjs` hardcodes `.tw-trees/t7691`**: [reading.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7691/reading.mjs#L19) hardcodes `join(maps, '.tw-trees/t7691/trainworld/app/src/wasm/track')`. The plan should tell the worker to point line 19 at its own tree after copying the script into its scratch folder.
- **Verified ok**: all Done commands (`agent_cargo.py wasm`, `agent_cargo.py test --full`, `node trainworld/checks/edit-work.mjs <tree> --saves typical`, `wiki_build.py`, `node trainworld/checks/gates.mjs`, and `node <full-scratch-path>/reading.mjs ...`) match the allowlist rules in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L274-L340) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L653-L700) (checked by reading the script; not executed under read-only rules), `wiki_build.py` supports `TRAM.brake` ([wiki_build.py](file:///C:/Users/anita/projects/maps/trainworld/tools/wiki_build.py#L94-L112)), and the budget row matches [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119).

## Goals

- goal T6 still untrue: [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L387) tags T-7692 with T6 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L21): "Anything you pick (a platform, a track, a station's size and side, a waypoint) stays as you picked it through later edits."), which this no-behaviour-change refactor does not complete; held by T-7678 (and T-7694).
- goals: none further away

CHECK: PASS WITH FIXES
