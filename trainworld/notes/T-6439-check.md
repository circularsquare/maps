VERDICT: simplest
Checking the point's own `(piece, key)` first in [invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L286-L300) and falling back to an unbounded search over `near` (folding [offset_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L1263-L1286) `assert_rails_kept` into the same helper) removes the 30 m guess without adding derived state or extra files.

2. edit time ok
Release builds skip I3 (`!on()` at [invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L429)). On 8800 and in tests, checking the point's own track first avoids projecting onto every piece and track in `near` on clean edits, so per-edit and per-preview work is lower than today.

3. derived state: none
`Network::rail_gap` reads the stored rails on demand (`net.project` and `net.track_pos_at` at [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L383-L385)); nothing new is cached or synced.

4. visible: as asked
Published builds have I3 off ([invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L1-L2)). On 8800, removing the false `"rail moved inf cm"` banner beside wide bundles and reporting `"not finite"` for NaN directly matches T-6439 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L751-L753)). The unasked banner detail is properly parked in "Not asked for".

4b. limits: ok
No fixed speed or memory stop rules. No penalty, rule, or test limit is removed (`RAIL_KEPT_M` at [invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L22) and all `assert_rails_kept` `max_mm` tolerances stay intact; only the 30 m search cutoff goes).

5. gaps: `assert_rails_kept` NaN handling and unit conversion
- Readers verified by `git grep`: `rail_gap` ([invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L286), [invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L520)), the 30 m cutoff ([invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L291), [offset_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L1271)), all 29 callers of `assert_rails_kept`, and `RAIL_KEPT_M` ([invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L521), [t4112_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/t4112_tests.rs#L69)) all match the plan's table. `spread_clear` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1327)) is accurately noted as an ack.
- Save (`artifacts/trainworld/scratch/orchestrator/fetched/niigata-day-26.save`) and fixture helper `scenes::straight` ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L413-L453)) both exist as described; done commands and budget match [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L166-L173).
- Fix for step 4 ([offset_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L1279-L1285)): `assert_rails_kept` takes `max_mm` in mm (so pass `max_mm / 1000.0` ground m to `rail_gap`), and its `if mm > worst_mm` check silently drops `NaN` (`NaN > 0.0` is `false`), which would let a `NaN` gap pass `assert!(worst_mm <= max_mm)`. Update `assert_rails_kept` to fail on `!mm.is_finite()` just as `rails_kept` does.

CHECK: PASS WITH FIXES
