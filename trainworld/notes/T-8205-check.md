VERDICT: simplest

1. **Simplest model:** Keeping `SnapshotStation.bus` (`stBus` / `NetIn.st_bus`) instead of inventing a new 4-way `st_kind` enum, giving `SnapshotLine` / `Service.lines` one required `kind: LineKind`, and deleting both `set_ferry` methods is the simplest model (BRT and street-tram flags already exist separately, and ports are just stations on `LineKind::Ferry` lines).
   rule: a stop is a street bus stop when placed as one and a line keeps the mode it was built as (internal refactor; no player-visible rule change); exceptions: none.
   **Audit check (`notes/mode-inferred-audit.md`):** No riders'-side item is missed — all four are covered: Place 3 ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L193-L214) `demand_catches` -> Steps 2, 4–6), Place 10 ([demandPack.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandPack.ts#L32-L37) `lineKind` -> Steps 1–3), Copy 1 ([api.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api.rs#L257-L258) / [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L586-L587) `set_ferry` -> Steps 7–8), and Copy 6 ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L547-L558) / [demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L173) overlapping flags -> Steps 1–2).

2. **edit time ok**
   - `buildSnapshot` ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L475-L479)) already reads `is_ferry`, `is_bus`, and `line_type`; `Service::build` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L383-L406)) replaces a stop-level `demand_catches` scan with an O(stations) reduction of `st_bus`; deleting `set_ferry` removes an extra WASM call per population ([demandWorkerTools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerTools.ts#L142)).

3. **derived state: none**
   - Removes derived `st_bus` (from `catch_n >= 2` in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L204-L212)), derived `LineKind.Bus` (from `l.catches` in [demandPack.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandPack.ts#L34)), and duplicated `ferry: Vec<bool>` ([api.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api.rs#L258), [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L587)). `Service::st_bus` is reduced once inside `Service::build` and replaced wholesale with `Service`.

4. **visible: as asked**
   - Pure internal refactor with no UI, string, or player-visible behavior changes.

5. **limits: ok**
   - No fixed speed/memory stop rule, no removed penalty/limit, and no track rule rows touched. `NetIn::check` adds only internal input validation on `st_bus` length and binary values.

6. **gaps: 3 fixes needed before launch**
   - **Old IndexedDB `ahead.snapshot` cache (`demandCache.ts`, `demandClientCache.ts`):** [demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L420) calls `serviceFromSnapshot(stored.ahead.snapshot)` on snapshots persisted by pre-T-8205 builds (which lack `SnapshotLine.kind`). Without bumping `CACHE_FORMAT` ([demandCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandCache.ts#L37), currently `14`) and guarding `stored.format !== CACHE_FORMAT` before `serviceFromSnapshot` at [demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L413), old cached ahead snapshots pass `noStandIn` with `kind: undefined`. Add `demandClientCache.ts` to Production files and bump `CACHE_FORMAT` to `15`.
   - **Stale docs ([demand-kernel.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-kernel.md#L209-L216)):** Line 209 names `SnapshotLine.ferry` and line 216 names `EverydayApi.set_ferry` and `DemandApi.set_ferry`, all deleted by this plan. Add `trainworld/docs/demand-kernel.md` to the plan and Production files.
   - **Additional existing test call sites to update:**
     - [api/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/tests.rs#L1452-L1610) also calls `set_ferry` at lines 1452, 1545, 1589, 1610 and passes `&[bool]` to `CommuteFans::new` / `FanCosts::new` at lines 1465, 1565, 1566, 1598 (beyond lines 1394–1430 listed in Tests).
     - [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/bus_tests.rs#L70-L85) passes `bus_n` without `st_bus` and asserts `net.bus_only(...)` at lines 81 and 85; its existing `NetIn` setup must also set `st_bus`.
     - [api/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/tests.rs#L1366) (`every_network_input_reaches_its_field`) constructs `NetIn` with every field explicitly and must add and assert `st_bus`.
   - *(Allowlist & budget verified: all 6 `Done when` commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210-L305), flags `--demand` and `--change refactor` exist in [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1324) and [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L17), and no game checks or benchmarks are added. Note that "Regenerate old benchmark inputs lacking bus flags where necessary" is out-of-tree for a worker since `GameNet::from_json` at [network.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/network.rs#L518-L519) defaults absent keys to `vec![]`.)*

## Goals
- Task head tag (`trainworld/TASKS.md:242`): no goal id listed.
- goals: none further away

CHECK: PASS WITH FIXES
