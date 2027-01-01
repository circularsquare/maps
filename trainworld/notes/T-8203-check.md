## Plan 1: [T-8203-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8203-plan.md)

VERDICT: simplest

1. Simplest model: renames `LineSvc::bus` -> `plan` and `LineSvc::is_bus` -> `off_track`, adds `LineSvc::is_bus` (`plan.is_some() && train.is_none()`), deletes `LineSvc::ferry`, replaces the three private rail-line helpers with `Network::rail_line`, and drops three unused WASM exports. No second model, fallback, or new `Mode` enum is added.
   rule: No player-facing rule changes (each line keeps its stored mode); exceptions: none.
2. edit time ok
   No scan, search, or cache is added; `Network::rail_line` does the same O(1) indexed checks as the three helpers it replaces ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1655-L1657), [save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L871-L876), [impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L184-L186)).
3. derived state: none
   Deletes one derived field (`LineSvc::ferry`); `share_key` ([hour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/hour.rs#L102)) and `line_money` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L264-L265)) keep a 1-to-1 bijection on the three reachable `(off_track, is_bus)` states in session-only keys.
4. visible: as asked
   controls: none new
   No UI, string, wiki, or changelog changes.
5. limits: ok
   No fixed speed/memory numbers (`edit-work.mjs` compares against master in the same run); no penalties, refusals, or track rule rows changed.
6. gaps: one missed reader in table and Production files
   - **Neutrality**: Verified across all 5 states (rail, bus >=2 stops, bus <2 stops, ferry >=2 stops, ferry <2 stops). In [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L740-L805), `build_bus` leaves `train: None` and `build_ferry` sets `train: Some(ty)`, so `off_track()` equals old `is_bus()`, new `is_bus()` equals old `is_bus() && !ferry`, and `!is_bus()` with `plan` in hand equals old `ferry`. `same_build` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L814-L831)) already compares `a.train == b.train` and `a.ok == b.ok`.
   - **Missed reader / Production files**: [wasm/bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs#L533-L536) (`bus_stop_marks`) reads `l.bus.as_ref()` and is missing from both the readers table (`T-8203-plan.md:37`) and Production files (`T-8203-plan.md:93`, add `#bus_stop_marks`).
   - **Deletions**: Zero remaining callers in `app/`, `checks/`, or `tools/` for `stop_departures`, `full_track`, and `markers` (`markers` is called in [real_finish.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/real_finish.rs#L268) and tests; `stop_departures` and `full_track` only in tests). Minor stale doc mention: [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L349) still writes `TrackApi.full_track` (already replaced by `full_track_in`).
   - **Order & commands**: Waiting on T-8438 (which moves `rail_lines` from [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L241) to `net/planned_xo.rs`), T-8694, T-8165, and T-8713 matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L189). All Done-when commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L479-L601); 2-run stop instruction is present.

### Goals (T-8203)
No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L189).
goals: none further away

CHECK: PASS WITH FIXES (add `wasm/bus.rs:536` `bus_stop_marks` to the readers table and `#bus_stop_marks` to Production files)

---

## Plan 2: [T-8205-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8205-plan.md)

VERDICT: simplest

1. Simplest model: replaces the 3 line-mode booleans (`ferry`, `tram`, `cable`) and `catches`-based bus inference with one required `kind: LineKind` on `SnapshotLine` and `Service.lines`, and replaces `SnapshotStation.bus` + stretch-based `st_bus` inference with a `BUS_STOP = 64` flag in station `upgrades` (matching `BRT_STATION = 32` at [shared/mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/shared/mod.rs#L150) and [upgrades.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/upgrades.ts#L24)). Old cached snapshots are rejected via `CACHE_FORMAT` bump + check in `netAhead` rather than kept beside the new format.
   rule: No player-facing rule changes (each line and street bus stop carries its stored mode to demand); exceptions: none.
2. edit time ok
   Same per-snapshot reads; `st_bus` switches from scanning `catch_n` to scanning `stops`/`ups` (same or less work).
3. derived state: none
   `Service::st_bus` is already computed once per `Service::build` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L408-L412)), now from `ups & BUS_STOP` instead of `catch_n`. Every other `ups` reader in `sim/src/demand/` masks its own bit (`IN_BUILDING` at [search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L133-L136), `PARK_RIDE`/`WAITING_ROOM`/`BRT_STATION` at [subzones.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/subzones.rs#L113-L119), [network.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/network.rs#L257), [trip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/trip.rs#L871), [busmerge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/busmerge.rs#L152), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L615)).
4. visible: as asked
   controls: none new
   Only the one-time cold load from raising `CACHE_FORMAT` ([demandCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandCache.ts#L37)); no UI, string, wiki, or changelog changes.
5. limits: ok
   No fixed speed/memory numbers; no rules, penalties, or refusals removed or loosened.
6. gaps: two minor plan fixes
   - **Neutrality & `busmerge` gate**: Neutral for every line and save (`busSnapshot` at [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L794-L809) sets `BUS_STOP` on exactly the street bus stops that `bus_catches` gives `>= 2`-point stretches to; merged station+bus-stop places stay non-bus-only under the `bus && !other` rule). However, [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L385) still gates `busmerge` on `merge.1 > 0.0 && !bus_n.is_empty()` — step 5 should explicitly replace `!bus_n.is_empty()` with a check on `BUS_STOP` in `ups` so flagged stops without stretches still enter `busmerge`.
   - **Deletions & Production files**: Every reader of `SnapshotLine.{ferry,tram,cable}`, `Service.lines[i].{ferry,tram,cable}`, `demandPack.ts::lineKind`, `SnapshotStation.bus`, and `demand_catches`'s second return value matches the plan; Production files block is complete (`every_network_input_reaches_its_field` in [demand/api/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/tests.rs#L1383-L1420) does not assert `st_bus`, so it is unaffected).
   - **New tests' doc headings**: The two new non-track tests (`demand/api/bus_tests.rs`, `workers/demandKept.test.ts` at `T-8205-plan.md:50-51`) do not yet name the `docs/` heading their comments will cite.
   - **Order & commands**: Waiting on T-8687, T-8680, and T-8684 matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L192); no file overlap with T-8203. All Done-when commands (`agent_cargo.py`, `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`, `t3903-view-fields.mjs`, `gates.mjs --change refactor`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L479-L853); 2-run stop instruction is present.

### Goals (T-8205)
No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L192).
goals: none further away

CHECK: PASS WITH FIXES (in step 5 note dropping `!bus_n.is_empty()` at `demand/api/service.rs:385` in favour of `BUS_STOP` in `ups`; name the `docs/` heading each of the two new tests will cite)
