1.
VERDICT: simplest

Storing `zone_high` and `zone_mountain` (u8, omitted when both zero) once in the pack and keeping `HIGH_HILLS_X = 1.5` and `MOUNTAINS_X = 2.5` in [sim/src/shared/mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/shared/mod.rs#L168-L170) is the simplest model that lets Anita retune multipliers without re-running the world data pipeline, while unifying the duplicated `density().map(place_min_per_km)` copies in demand and keeping no old model beside it (packs without the arrays are flat; old saves convert nothing).

rule: Main roads and highways take 1.5× as long in high hills and 2.5× as long in mountains, by the map terrain round each end, unless town density already slows main roads more; exceptions: first and last 2 km local streets unchanged (keep — already town-speed), constructed busways unchanged (keep — own separated road, not a main road/highway), long-distance `routed_car` trips unchanged (keep — already have their own slope rule in `market_drives.py`), `road_speeds` drawing-tool heuristic stays flat in town (keep — single constant before any grid is known).

2. edit time ok

In [sim/src/demand/kernel/mode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L460), `dd[q][2]` already holds `[free, 0.0, 0.0, 0.0]` with three spare slots, so storing the far-end highway figure there adds one add and one mul per 8-trip SIMD block at [mode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L1002-L1006) (and main-road speed is already in `dd[q][0][3]`). In [sim/src/track/bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1575-L1580), `Pace::new` already samples `net.car_kmh_at(x, y)` once per step, so returning `(street_kmh, hill)` from the same [StreetGrid](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/streets.rs#L112-L183) lookup adds no scan, cache, or per-edit work.

3. derived state: `zone_high` and `zone_mountain` in city and market packs are derived offline from `data/terrain-world-v2` and refreshed by re-running the `hills` stage when terrain blocks are rebuilt (documented in `docs/world-run.md`).

At runtime, `StreetGrid` stores `hill` beside `q` once in [StreetGrid::from_zones](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/streets.rs#L129-L158) (immutable after load, no refresh on edits). Both demand and bus read `HIGH_HILLS_X` and `MOUNTAINS_X` from [sim/src/shared/mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/shared/mod.rs#L168-L170), and one zone-speed function in [kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L610-L632) owns the demand calculation.

4. visible: as asked
controls: none new

Matches Anita's 01-01 words (map classes at full strength, buses included, old saves included, shipping with the bus update after 0.6). No new UI controls.

5. limits: ok

No fixed speed or memory numbers in stop rules (`edit-work.mjs` compares against master in the same run; the "within 2 minutes" in Done when is trip-explorer drive-time tolerance against `artifacts/trainworld/scratch/t7723d/final.txt`). No penalty, rule, test limit, or refusal is removed or loosened. Track rule rows: 0 added, 0 removed. New demand rule row after M76 ([T-7723-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7723-plan.md#L24)) is 29 words (plan says 28), within the 30-word limit.

6. gaps: three small fixes needed before launch:
   - **Track test count (`checks/track-rules.mjs`):** [sim/src/track/streets/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/streets/tests.rs#L41-L51) is under `sim/src/track/`, so adding a new unnamed `#[test]` would raise the unnamed track-test count ([checks/track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L1)). Specify that the bus-half test **extends** existing `the_car_speed_is_demands` (and/or `main_roads_follow_the_local_streets_density` / `a_trunk_road_lifts_each_line_to_its_share_over_its_own_street_speed`), citing `docs/track-and-service.md` "Run" ([L3692](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3692)).
   - **Running the `#[cfg(feature = "demand")]` bus test:** `the_car_speed_is_demands` ([streets/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/streets/tests.rs#L41-L51)) is gated on `feature = "demand"`, which `agent_cargo.py test --full` skips if only `sim/src/track/` changes. Add `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand streets` to the bus half's Done when (allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279)).
   - **Omitted test callers of `place_min_per_km` / `drive_min_f`:** updating signatures to 3-tuples also affects [sim/src/demand/intercity/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/tests.rs#L3047-L3058) and [sim/src/demand/kernel/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/tests.rs#L3140-L3153) (plus [kernel/effective_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/effective_table.rs#L66) alongside line 59). All other callers, files (`zone_terrain.py`, `routes.py`, `market_zones.py`, `pack_gate.py`, `docs/`, `wiki/driving.md`, `scratch/t7723d/final.txt`), `pack.rs` ignoring unknown arrays ([pack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/pack.rs#L294-L296)), `edit-work.mjs` allowlist ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L305)), and the "Trip figures, sim" budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L121)) are verified.

## Goals

T-7723 has no `{goal:...}` head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L23-L26).
goals: none further away

CHECK: PASS WITH FIXES
