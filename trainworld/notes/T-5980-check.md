VERDICT: simplest

Cutting commutes once at city open via `Gravity::drop_short` (reading `LenKernel::kept`) is the simplest correct place. Cutting inside Furness balancing ([gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/gravity.rs#L1185-L1273)) would rescale `row`/`col` and redistribute short commutes to farther zones instead of dropping them, and would require rebuilding every pack. Multiplying `ftab` once in `DemandApi::new` ([setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/setup.rs#L22-L60)) feeds every commute reader (`t`, `no_rail_by_zone`, `no_rail_by_slot`, `len_base_raw`, `flows.rs`, `mode.rs`), and lowering `home_k`/`work_k` by each zone's `lost / weight` keeps per-zone and city totals in agreement (`info`, `summary`, `trip_lengths_day`, `commute_lengths`, `cell_modes_day`, `purpose_timing_in`, `selection`, `refresh_walk`). `Zones::near` with `r = ceil(MIN_TRIP_KM / side)` visits every pair with `kept < 1.0`, and `half_offset` matches `(hx(j)-hx(i), hy(j)-hy(i), side(i), side(j))` for 2x2 blocks too ([gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/gravity.rs#L356-L366)). Outings all flow through `Sampler::draw` ([everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L331-L373)), where T-5984's normaliser already drops excluded draws without replacement.

2. edit time ok
Nothing runs per edit or per solve; `drop_short` runs once in `DemandApi::new` over ~9 near zones per zone plus one pass over `ftab`, and `everyday.rs` keeps fewer samples.

3. derived state: none
`ftab`, `gr.total`, `home_k`, `work_k`, `walk_all`, and `unr_all` are computed once at city open from `LenKernel::kept` (and `refresh_walk` in [readers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/readers.rs#L177-L192) clones the already-cut `gr`); edits never mutate them.

4. visible: as asked
Drops commutes and outings under 500 m straight line, raising transit share slightly and emptying the `< 0.5 km` trip-length bins; no new controls or UI strings, one changelog item.

4b. limits: ok
No fixed speed/memory stop rule; replaces `everyday::MIN_DISTANCE_M` (150 m) with `lengths::MIN_TRIP_KM` (0.5 km) and updates the own-pair `0.5214` spread assert, both named in the plan.

5. gaps: four concrete fixes before/during implementation
- **`set_walk_fine` 1-cell / sub-500 m zone fallback ([gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/gravity.rs#L416-L449)):** Skipping cell pairs with `cell_walk_m(city, a, b) < 500 m` identically to cross-part pairs leaves `cnt == 0` for any zone whose cells are all within 500 m of each other (1-cell rural zones, small towns, synthetic tests), pushing `(ju, NO_WALK, 0.0)` and turning its ~84% kept own-zone commutes from walkers into 100% drivers. Fix: track same-part pairs separately; push `(ju, NO_WALK, 0.0)` only when zero pairs share a land part, and when same-part pairs exist but all are `< 500 m`, omit the `row` entry so `fine_at` returns `None` and falls back to zone-centre `walk_c(k)`.
- **Broken test omitted from plan ([everyday/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday/tests.rs#L81-L100)):** `cutoff_removes_all_modes_without_replacement_and_keeps_boundary` hardcodes `fixture(149.0)` / `fixture(150.0)` and asserts `distance >= 150.0`; update to `499.0` / `500.0` (and add `everyday/tests.rs` to the plan's test list).
- **`home_k` / `work_k` subtraction guard ([setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/setup.rs#L60)):** Guard `z.pop[i] > 0.0` / `z.jobs[i] > 0.0` and clamp `.max(0.0)` when subtracting `lost / weight` so 0-mass zones never divide by zero and pull-capped / rounded columns never go negative.
- **Minor omitted readers/docs:**
  - `commute_walk_bands` ([readers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/readers.rs#L197-L230), used by [calib.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/calib.rs#L311)) spreads cut `gr.t(z, i, j)` evenly across all `ns * ns` cell pairs including `< 0.5 km`; skip `< MIN_TRIP_KM` pairs there too so `calib`'s walk bands agree.
  - [docs/demand.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand.md#L10) still mentions `"trips below 150 m"` (missing from Deletes/Docs).
  - [bench.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/bench.rs#L285) calls `city_gravity` directly without `drop_short` (kernel perf bench only; fine to leave uncut, worth noting).

CHECK: PASS WITH FIXES
