# Code health review: demand (2026-12-27)

Area (`AREAS` in [code_health.py](file:///C:/Users/anita/projects/maps/trainworld/tools/code_health.py#L34)): `sim/src/demand/`, `app/src/workers/demand*`, `app/src/workers/clockDemand*`.
Metrics since 2026-12-13 ([health-metrics.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/orch15/health-metrics.txt#L21-L91)): 116 files, 68,369 lines; 119 commits (+12,719 / -9,525), 18 fix commits; 65 functions >= 100 lines; 2 `perfOff` uses (`focus`, `keepSlack`). Judged with today's long-trips landing (`b9808a32b`) and `t7840` in place.

## Status of 2026-11-28 findings ([code-health-2026-11-28-demand.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-demand.md))

- **Closed (5):**
  - **#1** (`DemandClient` 6,273-line class): split into 10+ modules (`demandClient.ts` is now 815 lines), though the split kept one shared mutable `this.h` bag (see Finding 1).
  - **#3** (`demand.worker.ts` 1,061-line `run()`): split into `demandWorkerPlan`, `Solve`, `Tools`, `State`, `Packs`, `Net`, `Market`, `Query`.
  - **#4** (36 `perfOff` switches): swept down to 2 (`focus`, `keepSlack` — see Finding 7).
  - **#5** (6 dead switches in `docs/demand-runtime.md` + stray comment): the 6 dead doc switches are gone; only the orphaned `set_stairs` doc comment remains at [service.rs:327-328](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L327-L328) (folded into Finding 2).
  - **#9** (paused `?split=1` paths): landed as default; the remaining old `?split=0` / `?split=all` layouts are already tracked by **T-7720** in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L89-L92).
- **Still open (5, all waited 29 days):**
  - **#2** (network field crosses ~12 files) → Finding 2.
  - **#6** (very long Rust kernel files/functions) → Finding 4.
  - **#7** (three populations repeat bookkeeping): `Loads::msa` ([assign.rs:46](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/assign.rs#L46)) fixed field-by-field MSA; the duplicated population methods remain → Finding 5.
  - **#8** (hand-kept trip-explorer layouts) → Finding 6.
  - **#10** (ignored probes, task-named test files, `ST_BY_ZONE_OFF`): ignored tests dropped from 30 to 15 (NY ones covered by **T-7592** / **T-7424**), but task-named files grew from 5 to 7 and `ST_BY_ZONE_OFF` is still an `AtomicBool` → Finding 8.

*(Already covered by open tasks in `TASKS.md`, not re-filed: **T-7521** old market drives layout, **T-7720** `?split=0`/`?split=all`, **T-7592**/**T-7424** NY `#[ignore]` tests, **T-7920** stale-numbering figures, **T-7795** `?channel=next` and `TRAM_CARS`.)*

---

## Findings

### 1. The split `DemandClient` modules still share one mutable `this.h` state bag, driving the area's highest fix churn
- **Where:** [demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts) (722 lines, 175 `this.h.` reaches, `receive()` 309 lines at L413), [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts) (796 lines, 103 `this.h.`), [demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts) (146 `this.h.`), [demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts) (1,441 lines, 108 `this.h.`), [demandQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts) (1,398 lines, 68 `this.h.`), [demandAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts) (56 `this.h.`), [demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts) (43 `this.h.`), [demandProgress.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts) (42 `this.h.`), [demandLodState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandLodState.ts) (9 `this.h.`) — 750 `this.h.` cross-module accesses total.
- **What it costs:** Breaking up `DemandClient` cut file sizes, but every sub-controller still mutates sibling fields through `this.h` (e.g. `demandClientSolve.ts:355` writes `this.h.memCtrl.refreshing = false`, `:224` clears `this.h.pub.pushed`, `:408` sets `this.h.asides.retireTimer`). That is why this cluster still dominates fix commits since 12-13: `demandClientPublish.ts` (33 commits, 10 fixes), `demandClientSolve.ts` (17 commits, 8 fixes), `demandClient.ts` (24 commits, 6 fixes), `demandClientCores.ts` (18 commits, 6 fixes) — including T-7606 (`c27e5e623`, `9091bb594`), T-7621 (`0099dfe16`), `9e1bd751a`, and `6fb653f56`. Unit-testing scheduling rules in [demandKept.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandKept.test.ts) requires mocking a partial `DemandClient` bag.
- **Fix:** Extract the pure scheduling/keep rules in `demandClientSolve.ts:140-204` (`covers`, `onlyCoarser`, `firm`, `wholeRuns`, `restarts`, `quickHold`) into a pure module (like `demandPlan.ts`) with direct Node tests; split `receive()` (309 lines) into per-message-group handlers; replace direct sibling field writes (`this.h.pub.*`, `this.h.memCtrl.*`, `this.h.asides.*`) with explicit methods on narrow interfaces.
- **Open task:** None.
- **Size / Priority / Lines removed:** 60–90 min (2 landings), **P2**, ~40–80 net lines removed (main win is real module boundaries and direct tests).

### 2. One network field still crosses ~12 files and 11 ordered setters *(open since 2026-11-28 #2)*
- **Where:** `Service` / `serviceFromSnapshot` ([demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts)), `DemandNetwork` ([demandProtocol.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProtocol.ts)), `clusterView` ([demandClusters.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClusters.ts)), hand-listed `Svc` and `canonical()` ([demandCache.ts:119-160](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandCache.ts#L119-L160)), `setUpPops` 11 ordered `set_*` calls ([demandWorkerTools.ts:66-176](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerTools.ts#L66-L176)), and three Rust copies: [api.rs:257-279](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api.rs#L257-L279) + [api/setup.rs:128-265](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/setup.rs#L128-L265), [everyday.rs:1878-1906](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L1878-L1906), [intercity/exports.rs:26-71](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L26-L71) + [intercity/setup.rs:618](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/setup.rs#L618), plus `SvcInputs` ([api/service.rs:327-345](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L327-L345), which also still carries the orphaned `set_stairs` doc comment on L327-328).
- **What it costs:** Adding `set_runs_on` (T-6632) repeated the same 11-file plumbing that T-4543 (18 files), T-4048 (22 files), and T-3926 (missed cache-key fields) hit. Nothing still checks that every `DemandNetwork` field reaches `canonical()`, so a missed field silently serves stale cached figures.
- **Fix:** Store one `NetIn` struct on `DemandApi` and `IntercityApi` (read directly by `Service::build`), expose one `set_inputs` per population, add a check tying `DemandNetwork` fields to `canonical()`, and delete the stray comment at `api/service.rs:327-328`.
- **Open task:** None.
- **Size / Priority / Lines removed:** 90–120 min (bit-identical), **P2**, ~180–220 lines removed.

### 3. `intercity/selection.rs` keeps a 234-line test-only third copy of selection logic plus 11 dead corridor/selection WASM exports
- **Where:** [intercity/selection.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/selection.rs) (1,716 lines; `impl IntercityApi` 1,233 lines): `selection()` (L384–617, 234 lines), `selection_flows_day()` (L275), and `station_flows_dense()` (L279) are called only by Rust tests, while the live app calls `selection_all()` (L656–843) + `selection_rail()` (L844–1131). Also 9 corridor exports superseded by `table_summary`/`place_rows`/`rows_at` (T-2136) are called only by tests: `corridor_summary`, `corridor_pairs`, `commute_base` ([selection.rs:239-270](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/selection.rs#L239-L270)) and `corridor_modes`, `corridor_rows`, `corridor_rows_pairs`, `corridor_rows_trips`, `corridor_rows_commutes`, `corridor_rows_modes`, `corridor_trips` ([intercity/exports.rs:538-589,739](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L538-L589)).
- **What it costs:** Every change to long-trip or holiday selection has to be written three times. Today's `b9808a32b` (T-7842 holiday share) had to update `selection()`, `selection_all()`, and `selection_rail()`, and `t7840` (landing next) had to edit `selection.rs` in all three places as well. Meanwhile the 9 dead `#[wasm_bindgen]` corridor exports stay in the WASM binary and TS bindings.
- **Fix:** Delete `selection()` and `selection_flows_day()` and have the few tests calling them sum `selection_all_day` + `selection_rail_day` (testing the real live path). Remove or move the 9 test-only corridor exports to `#[cfg(test)]` helpers. Then split `selection.rs` into `selection.rs` (selection + station) and `zone_legs.rs` (`zone_legs`, `airport_legs`, `everyday_*_legs`).
- **Open task:** None.
- **Size / Priority / Lines removed:** 60–75 min (bit-identical), **P2**, ~340–390 lines removed.

### 4. Oversized Rust kernel and solver files/functions *(open since 2026-11-28 #6)*
- **Where:**
  - [kernel/search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs) (3,740 lines; `impl Search<'_>` 1,422 lines) → split by its sections into `graph.rs`, `columns.rs`, `search.rs`, `pool_cost.rs`, `skim_cache.rs`.
  - [kernel/mode.rs:303-1393](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L303-L1393) (`mode_choice_with` 1,091 lines) → extract `DestTable` builder and `PairScratch` struct; keep the origin loop as one function (needs `perf_bench`).
  - [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs) (2,633 lines; `EverydayApi` 955 lines, `beside_with` 299 lines at L1552) → split into `everyday/setup.rs`, `everyday/pass.rs`, `everyday/exports.rs` (like `api/` and `intercity/`).
  - [joint_solve.rs:38-899](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L38) (`solve` 862 lines) → split into load, balance, and write stages; also [intercity/pass.rs:81](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L81) (`pass_window` 736 lines) and [intercity/build.rs:94](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs#L94) (`build_for` 576 lines).
- **What it costs:** Every change to walking rules, fans, or long-trip builds (e.g. T-3888, T-3892, `b9808a32b`, `t7840`) lands inside 300–1,000-line functions where setup, scratch buffers, and core rules can't be read apart.
- **Fix:** Mechanical moves-only splits in stages (`search.rs`, `everyday.rs`, `joint_solve.rs` first; `mode.rs` with `perf_bench`).
- **Open task:** None.
- **Size / Priority / Lines removed:** 40–90 min per stage, **P3**, ~0–30 lines removed (cuts max file from 3,740 to ~900 and max function from 1,091 to ~750).

### 5. The three Rust populations still duplicate per-period bookkeeping with no shared trait *(partially open since 2026-11-28 #7)*
- **Where:** [api/solve.rs:109-332](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/solve.rs#L109-L332), [everyday.rs:2143-2475](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L2143-L2475), [intercity/exports.rs:359-810](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L359-L810) and [intercity/selection.rs:1693](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/selection.rs#L1693) (`forget_period`, `crowd_with_external`, `cap_with_external`, `summary`, `seg`, `board`, `alight`, `fare_extra`, `base_extra`, `transfers_in`, `transfers_day`, `load_of_crush`, `solved_mask`).
- **What it costs:** `Loads::msa` fixed the per-field MSA risk, but the 13 period-bookkeeping and reader methods are still hand-duplicated across all three populations. Changes to crowding/refusal handling (e.g. T-7173, T-3892) must be audited in three files, and `IntercityApi::load_of_crush` drifted into `selection.rs:1693` away from its peers in `exports.rs`.
- **Fix:** Introduce a `Population` trait / shared period-reader helper that the three `#[wasm_bindgen]` impls forward to.
- **Open task:** None.
- **Size / Priority / Lines removed:** 45–60 min (bit-identical), **P3**, ~150–200 lines removed.

### 6. Hand-kept trip-explorer binary layouts and magic slot indices drift silently across Rust and TS *(open since 2026-11-28 #8)*
- **Where:** `TRIP_LAYOUT` (48/20/16) and `MARKET_TRIP_LAYOUT` (30/7) in [demandProtocol.ts:9-11](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProtocol.ts#L9-L11) mirror `trip.rs` and [market_trip.rs:17](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/market_trip.rs#L17) (`market_trip_w` 369 lines at L217), read by raw indices in [game/trip.ts:219,339-356](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trip.ts#L339-L356) and written by raw indices in [demandWorkerQuery.ts:131-132,377](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerQuery.ts#L377) (`best[6] = best[7] = best[24] = best[25] = best[26] = best[29] = -1`).
- **What it costs:** Today's holiday/long-trips landing (`b9808a32b` / T-7842) expanded `MARKET_TRIP_LAYOUT.HEAD` from 25 to 30, requiring synchronized hand-edits across 4 files; any off-by-one shift compiles cleanly and silently scrambles the trip explorer.
- **Fix:** Export the layout sizes and named head-slot indices from WASM (like `demand_periods()`), or add a Node check asserting Rust's exported layout matches `demandProtocol.ts`, and replace raw numeric slot indices in `demandWorkerQuery.ts` and `game/trip.ts` with named constants.
- **Open task:** None (T-7990 only changes holiday wording).
- **Size / Priority / Lines removed:** 30–40 min, **P3**, ~15–25 lines removed.

### 7. Dead `LegacyPack` / `single_pack` builder path and two unreferenced `perfOff` switches (`focus`, `keepSlack`)
- **Where:**
  - `LegacyPack` ([intercity.rs:192](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L192)) and `single_pack` / `Built.closed` / `Built.legacy_commutes` ([intercity/build.rs:11-77,817](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs#L18-L77)): unused by app or pipeline, kept alive only by `{"sites": ...}` fixtures in `intercity/tests.rs`.
  - `perfOff("focus")` ([demandAside.ts:131](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L131), [docs/demand-runtime.md:721](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L721)) and `perfOff("keepSlack")` ([demandClientMemory.ts:481](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L481), [perfFlags.ts:25](file:///C:/Users/anita/projects/maps/trainworld/app/src/perfFlags.ts#L25)): neither is named by any live check or tool (`git grep perfOff trainworld/checks/ trainworld/tools/`).
- **What it costs:** Every change to `Built` / `build_for` (including `b9808a32b` and `t7840`) must carry the `closed` / `legacy_commutes` branches for a retired pack format; the two orphan `perfOff` flags keep untested fallback branches alive in `demandAside.ts` and `demandClientMemory.ts`.
- **Fix:** Delete `perfOff("focus")` and `perfOff("keepSlack")` (plus the doc mention and `perfFlags.ts` entries). Convert the `{"sites": ...}` fixtures in `intercity/tests.rs` to `composition(...)` and delete `LegacyPack`/`single_pack`/`legacy_commutes`/`closed` (or gate `single_pack` under `#[cfg(test)]`).
- **Open task:** None.
- **Size / Priority / Lines removed:** 15 min (`perfOff`) + 45 min (`LegacyPack`), **P3**, ~110–140 lines removed.

### 8. Task-named intercity test files grew to 7, and `ST_BY_ZONE_OFF` is still a process-wide `AtomicBool` *(open since 2026-11-28 #10)*
- **Where:** `sim/src/demand/intercity/{t2216,t4199,t4632,t4720,t7789,t7842}.rs` and `sim/src/demand/t720.rs` (grew by 3 since 11-28: `t4720.rs`, `t7789.rs`, `t7842.rs`); `ST_BY_ZONE_OFF` at [intercity/pass.rs:4](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L4) (mutated by [intercity/tests.rs:1752-1754](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/tests.rs#L1752-L1754) while parallel tests run); 15 `#[ignore]` tests remain across `sim/src/demand/`.
- **What it costs:** Agents keep copying the `t####.rs` pattern (`t7789.rs`, `t7842.rs` this week), hiding holiday and abroad tests under task IDs instead of subjects; `ST_BY_ZONE_OFF` is a global race across parallel test threads (unlike `ISLANDS_OFF`, which is `thread_local!`).
- **Fix:** Rename the 7 `t####.rs` files by subject (or fold 60-line `t4720.rs`), make `ST_BY_ZONE_OFF` `thread_local!`, and prune any closed-task `#[ignore]` probes outside **T-7592** / **T-7424**.
- **Open task:** **T-7592** and **T-7424** cover the real-NY `#[ignore]` tests; renames and `ST_BY_ZONE_OFF` are uncovered.
- **Size / Priority / Lines removed:** 30–40 min (tests only), **P3**, ~5–20 lines removed.

---

## Three worth doing first
1. **Finding 3** (`intercity/selection.rs` dead 3rd copy + 9 dead corridor exports) — highest lines removed (~340–390) in ~60–75 min, right after `t7840` lands while intercity selection is fresh.
2. **Finding 1** (`DemandClientSolve`/`Publish` pure scheduling extraction + `receive` split) — directly attacks the area's highest fix-churn hot spot (18 fix commits in `Publish`+`Solve` alone).
3. **Finding 2** (`NetIn` + `set_inputs` + `canonical()` check) — eliminates the 12-file fan-out and silent cache-key drift risk that has waited since 11-28.

## Next review
Add a `this.h.` / cross-file state-reach count (or method fan-in) to `code_health.py` for split TS classes, and flag `#[wasm_bindgen]` exports with zero callers in `app/src/` so dead WASM surface shows up in the metrics table automatically.
