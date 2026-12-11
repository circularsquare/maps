VERDICT: simplest
Deleting T-622's obsolete 0.05% radius-shrinking loop in [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L659-L673) (and its twin in [bridge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bridge.rs#L613-L622)) is a pure deletion; since T-1895, `fit_capped` in [geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L341-L363) already narrows any clamped set radius by exactly the room it lacks without error, keeping split rails within 1 mm on the existing 1 mm save grid.

2. edit time ok
Removes up to 10 `fit` calls per split half (20 per split) in [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L663-L673) and up to 10 per candidate in [bridge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bridge.rs#L613-L622); adds no scans, no preview work, and no per-line/stop loops.

3. derived state: none
Radii remain stored once on `Pi::radius`; clamping stays derived inside `fit_capped` ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L358-L363)).

4. visible: as asked
Removes the 1–3 cm curve shift and 8800 I3 banner when splitting a curve; no new player text or visible rule change.

4b. limits: ok
No fixed speed or memory numbers in stop rules (steps 1 and 3 compare against master first). Removes T-622's 10-round shrink loop and names what it held up (pre-T-1895 `ArcDoesNotFit`, now handled by `fit_capped` narrowing in [geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L341-L363)).

5. gaps: three small fixes needed
- **Include `bridge.rs::settle`'s identical loop in this landing (see judgement below):** [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L678-L686) calls `bridge::hold_ramps` -> `build` -> `settle` ([bridge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bridge.rs#L611-L622)), which runs the exact same 10-round `0.9995` loop.
- **Step 3 radius assertion ([T-6145-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6145-plan.md#L55)):** `keep_radii` ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L502-L509)) leaves unchanged auto corners at `0.0` and quantises written radii to 1 mm (`quant(want[j])`, up to 0.5 mm below `want[j]`). Assert `pi.radius == 0.0 || pi.radius >= want - QUANT` (or check the fitted radius), not a bare `pi.radius >= want`.
- **R7 wording length ([T-6145-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6145-plan.md#L58-L60)):** the proposed R7 is 44 words, over [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L54)'s 30-word row limit (current R7 at [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L67) is 21 words). Trim to ≤ 30 words.
- **Readers / done command / fixture / pricing:** All production readers of `split_plan`, `split_plan_in`, `keep_radii`, and `Fit::clamped` match the plan's table (minor non-prod omissions: self-call [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L588), test diagnostic [stroke_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/stroke_tests.rs#L128), and `geom.rs` unit tests). Fixture save `artifacts/trainworld/scratch/t6145/fetched/trainsworld-helsinki-day-107.save` exists. Done commands and `t5531_real_saves_hold_invariants` ([mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L392)) are sound. No post-edit pricing step added.

**Judgement on `bridge.rs::settle`:** Yes, include deleting the `0.9995` shrink loop in [bridge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bridge.rs#L613-L622) in this same landing (making `nv: &[Pi]`). It is the exact same T-622 fault, directly reachable from `split_plan_in` via `bridge::hold_ramps` ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L681)), and no caller of `bridge::bridge`, `bridge_long`, `ramp_over`, or `hold_ramps` reads `Fit::clamped` on its output (removing the loop only keeps `g` closer to `f`). The `0.25` m check at [bridge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bridge.rs#L638) can stay for `along = true` Mercator chainage drift.

CHECK: PASS WITH FIXES
