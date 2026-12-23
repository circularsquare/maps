VERDICT: simplest

1. Single helper `cut_to_capacity` in [settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs) called at the start of `settle_unpaced` (:545) and `settle_weekend_with` (:911), plus an over-limit check in `stale_weekend_lines` (:872) so bad saves convert on load with no old-model fallback. Cutting inside `settle_counts` is too late because `auto_counts` (:660) runs first and divides the overloaded round trip.
   rule: A line never runs, or buys, more trains than its track can carry; exceptions: switching between count and headway keeps the trains (keep — otherwise switching buys or sells trains), exact daily timetables aren't cut (keep — otherwise player-typed departures are dropped).

2. edit time ok
   `bottlenecks_of` ([limits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/limits.rs#L237-L253)) scans only resources of the lines in scope (`read_lines`), and `settle_counts` (:1092) and `trim_auto` (:697) already call it; `fill_rates` and `update_scoped` run only when a line is over `2.0 - FULL_RHO` ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L691)). `stale_weekend_lines` runs only on load ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L285)), never on edits, and calls `weekend_limits(true)` once.

3. derived state: none
   Reuses existing `settle_reshare`, `fill_rates`, `bottlenecks_of`, and `weekend_limits` with no new cache or table.

4. visible: as asked
   Constructed lines buy only the trains that fit and show the existing real-headway line; bad saves drop to what fits on load with extra cars kept as spares (T-631 / T-7203). No new text, control, or refusal.

5. limits: ok
   No fixed speed or memory stop rules, no removed penalties/refusals/test limits, and no edits to `docs/track-rules.md`.

6. gaps: missing WASM build before `held-saves.mjs`, missing master result for `held-saves.mjs`, and `cut_to_capacity` return value in `settle_unpaced`.
   - **WASM build & master result for `held-saves.mjs`**: [held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L448-L450) loads `trainworld/app/src/wasm/track/sim_bg.wasm`, which `agent_cargo.py test` does not rebuild. The plan's Commands ([T-7499-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7499-plan.md#L119-L122)) omit `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` before `node trainworld/checks/held-saves.mjs` (and omit master's result for `held-saves.mjs`). Fix: record master's `held-saves.mjs` result (or have the worker run `held-saves.mjs` before `agent_cargo.py wasm`), then run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` before re-running `node trainworld/checks/held-saves.mjs`.
   - **`affected` in `settle_unpaced`**: `settle_counts` takes `before = self.rates_of(&ids)` ([settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L1048)) after `cut_to_capacity` runs; have `cut_to_capacity` return its `update_scoped` recomputed/moved line ids so `settle_unpaced` extends `affected` with them.
   - **Verified claims**: all cited files/lines/helpers exist (`long_line` :497, `run_every` :532, `station_midway` :545 in [t1071_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/t1071_tests.rs); `construct_all` in [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L540); `last_train_charge` in [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L429); docs quote at [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2180); changelog area `scheduling` in [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)). `t1071_tests.rs` is exempt under `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)). All commands (including `agent_cargo.py wasm`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py) and match the "Trip figures, sim" + loading budget row. Pricing/quoting (`construct_quote` -> `batch_quote` -> `trial_with_bill`, [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L548-L564)) runs the same settle. Stop instruction for master reproduction is present ([T-7499-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7499-plan.md#L117)).

## Goals
T-7499 carries no goal tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L757)).
goals: none further away

CHECK: PASS WITH FIXES
