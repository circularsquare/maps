1.
VERDICT: simplest

Storing `zone_high` and `zone_mountain` (`u8`, share × 255) once in city and market packs, keeping `HIGH_HILLS_X = 1.5`, `MOUNTAINS_X = 2.5` and `hill_x` in [sim/src/shared/mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/shared/mod.rs), and adding `hill` to T-8776's `DriveEnd` in [sim/src/demand/kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L610-L632) lets Anita retune multipliers with no data run, keeps no old model beside the new one (packs without the arrays are flat), and needs no save conversion.
rule: Main roads and highways take 1.5× as long in high hills and 2.5× as long in mountains by the map's terrain classes round each end, unless town density already slows main roads more; exceptions: first and last 2 km local streets unchanged (keep — already town speed), long intercity trips (`drive_min`, `routed_car` in [sim/src/demand/intercity/costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/costs.rs#L85-L105) and airport drives in [sim/src/demand/intercity/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs#L368)) unchanged (keep — already have their own slope rule in `market_drives.py`), flat ends with hills between unchanged (keep — measured 15M vs 237M commutes in `T-7723-evidence.md`, would require a per-pair table).

2. edit time ok

No new scan, cache, or per-edit work. Two bytes per zone in `Zones` / `PackGravity` / `ZoneIn`. In the SIMD twin ([sim/src/demand/kernel/mode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L468), [L1009-L1014](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L1009-L1014)), main roads already carry the rule in `dd[q][0][3]` and `hill` fits in a spare slot of `dd[q][2]` (note `dd[q][2]` is currently transposed only inside `if paying` at [mode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L1029), so `hill` is read before `paying` — 1 add + 1 mul per 8-trip block).

3. derived state: `zone_high` and `zone_mountain` in city and market packs are derived offline from `terrain-world-v2` (refreshed by the pipeline `hills` stage when terrain blocks rebuild); `everyday_walk` in market packs ([sim/src/demand/intercity/setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/setup.rs#L226-L229)) is pre-solved from pre-hills cars and stays at its pack value until `cross.rs` is next run (`walk_for_no_rail` recovers walk cost against the new car cost without breaking).

At runtime, `DriveEnd` is computed by one owner ([kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L610-L632)) and `NoRail` / `Streets` / `EverydayApi::wplace` are built once on pack load (immutable across edits). Old browser demand caches invalidate automatically via `DEMAND_KEY` and pack SHA-256 in [app/src/workers/demandCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandCache.ts#L34-L53) and stand in until the fresh solve finishes.

4. visible: as asked
controls: none new

Matches Anita's 01-01 approval (map classes at 1.5 and 2.5, in the bus update, old saves included). No new UI controls or in-game strings; one line in [wiki/driving.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/driving.md), changelog item is in landing 7.

5. limits: ok

No fixed speed or memory stop rules (the 2-minute tolerance in Tests and done is for the 8 trip-explorer drive checks). No penalty, rule, test limit, or refusal removed or loosened. Track rule rows: 0. New demand rule row after M76 ([docs/demand-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-rules.md#L193-L194)) is 29 words (≤ 30).

6. gaps: fixes needed before launch:
   - **Missed `place_min_per_km` callers (compile breaks):**
     - [sim/src/track/streets/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/streets/tests.rs#L43-L48) (`#[cfg(feature = "demand")]` `the_car_speed_is_demands`) calls `p.place_min_per_km(d)` and is omitted from the plan; it must pass `1.0`.
     - [sim/src/demand/kernel/subzones.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/subzones.rs#L246) calls `p.place_min_per_km(0.0)` for a station on empty land (`None`); add it to Production files and fix the table at [T-8778-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8778-plan.md#L25) (which says `no change`, contradicting [L10](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8778-plan.md#L10)). Also remove unused `demand/trip.rs#*` from [L41](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8778-plan.md#L41) (table [L25](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8778-plan.md#L25) correctly says `no change`).
   - **`PackGravity::with_gravity`, struct literals, and memory accounting:**
     - [sim/src/demand/pack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/pack.rs#L456) (`with_gravity` `gravity_array` and writer at [L486-L498](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/pack.rs#L486-L498)) must strip and rewrite `"zone_high"` and `"zone_mountain"` when present, or `pack::write` drops them in tests and `pack_gravity --coarse` leaves stale-length arrays that fail `parse`.
     - Update all `Zones` / `PackGravity` literals: [kernel/gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/gravity.rs#L196) (`build_zones`, `coarsen` [L249](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/gravity.rs#L249), `zones_from_pack` [L935](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/gravity.rs#L935), `to_pack_gravity` [L1002](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/gravity.rs#L1002)), [pack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/pack.rs#L669), [kernel/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/tests.rs#L1258) & [L1307](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/tests.rs#L1307), and [routes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/routes.rs#L1046) (test literal only, not where shares come in).
     - Add the two `Vec<u8>` fields to memory reports in [sim/src/demand/mem.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/mem.rs#L64-L70) and [sim/src/demand/intercity/mem.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/mem.rs#L125-L126).
   - **Market pack validation:** specify in [sim/src/demand/intercity/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs) that `ZoneIn`'s `zone_high`/`zone_mountain` enforce the same rule as city packs (both empty = flat; one missing or length ≠ `nz` = error).
   - **Minor check details:**
     - [wiki/driving.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/driving.md) must use code markers `{{sim/src/shared/mod.rs:HIGH_HILLS_X}}` and `{{sim/src/shared/mod.rs:MOUNTAINS_X}}` per [wiki/RULES.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/RULES.md#L12), not `{1.5}` / `{2.5}`.
     - [artifacts/trainworld/scratch/t7723d/final.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7723d/final.txt#L40-L41) has Shimla–Solan `72` and Cusco–Pisac `50` (plan [L47](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8778-plan.md#L47) says `70` and `49`; within the 2-minute tolerance, align for clarity).
   - Verified ok: all other drive paths (travel time map [travel_time.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/travel_time.rs#L129-L145), local attractions via `everyday.rs` `wplace`, regional tourists via `routed_car` + `access_options(&g.kz)` at [intercity/setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/setup.rs#L426-L427), cross-zone `LineTrip` / `local_drive`, `t1056_ceiling.rs`), all worker commands in [tools/worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L305), and the "Trip figures, sim" budget in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L121).

## Goals

T-8778 has no `{goal:...}` head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L402-L403).
goals: none further away

CHECK: PASS WITH FIXES
