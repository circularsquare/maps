# T-8205: Riders' side reads stored modes for stops and lines

**After the check (T-8205-check.md):** Stored `ahead.snapshot`s from older builds have no `SnapshotLine.kind`: raise `CACHE_FORMAT` by one and refuse other formats before `serviceFromSnapshot` in `demandClientCache.ts`. `docs/demand-kernel.md` lines 209 and 216 name what this deletes: rewrite them. More test callers: `api/tests.rs` 1452, 1465, 1545, 1565, 1566, 1589, 1598, 1610 and `every_network_input_reaches_its_field`; `bus_tests.rs` 81 and 85 set `st_bus`. Regenerating old benchmark inputs is not part of this. If something doesn't reproduce in 2 runs, stop and report the shape you need.

Read-only review of master, 12-28. No builds or tests run. After T-8203 and the Europe run (`trainworld/TASKS.md:242-244`, `trainworld/notes/T-8203-plan.md:98-100`). I haven't confirmed the Europe run has finished.

## The simplest model
Keep the street bus stop flag the game already supplies. Give each demand line its existing `LineKind` once. Let ferry fans read that same kind. No new station taxonomy or ferry list. Worth doing for Anita's rule, with no confirmed player failure.

## Now
- `busSnapshot` marks standalone bus stops `bus: true` (`trainworld/app/src/workers/clockDemand.ts:791-799`). `SnapshotStation` carries it (`trainworld/app/src/workers/protocolDemand.ts:48-52`). `serviceFromSnapshot` drops it (`trainworld/app/src/workers/demandClientCores.ts:414-424`).
- `buildSnapshot` knows bus, ferry and train type but sends overlapping flags (`trainworld/app/src/workers/clockDemand.ts:475-479,547-558`). `lineKind` infers Bus from `catches` (`trainworld/app/src/workers/demandPack.ts:32-36`).
- `demand_catches` makes a stop bus-only from two or more points. `Service::build` uses it before and after merging (`trainworld/sim/src/demand/api/service.rs:193-214,383-410`). This affects walking, changes and merging (`trainworld/sim/src/demand/network.rs:157-173`, `trainworld/sim/src/demand/busmerge.rs:140-149`).
- `set_ferry` sends the same line classification again (`trainworld/app/src/workers/demandWorkerTools.ts:140-142`). Commutes and outings keep separate lists (`trainworld/sim/src/demand/api.rs:257-258`, `trainworld/sim/src/demand/everyday.rs:586-587,1618-1625`).

## Rule and steps
1. Give `SnapshotLine` and `Service.lines` one required `kind` using `LineKind` (`trainworld/app/src/workers/demandProtocol.ts:16-17`). In `buildSnapshot` read T-8203's mode through `is_ferry`, `is_bus`, `line_type`. Send Ferry, Bus, Tram, Cable or Train. Remove `ferry`, `tram`, `cable` flags. Keep boat size, BRT and rail fare as fare attributes.
2. Copy `kind` and station `bus` through `serviceFromSnapshot`. Include both in `canonical`, including its `allNamed` destructuring (`trainworld/app/src/workers/demandCache.ts:134-160`). Preserve existing street-tram grade and BRT upgrade semantics (`trainworld/app/src/workers/clockDemand.ts:442-453`).
3. `packService` copies kinds after filtering and splitting asymmetric lines (`trainworld/app/src/workers/demandPack.ts:40-50,98-122`). Both halves inherit the kind. Keep all-train omission. Fare multipliers read kind at line 140. Only Bus supplies corridor points at lines 204-215.
4. Pack optional `stBus: Uint8Array` in station order, omitted when all clear. Add it to `SLICED` as station and `optParts` (`trainworld/app/src/workers/demandClusters.ts:398-404,475-479`), `netIn` (`trainworld/app/src/workers/demandWorkerTools.ts:71-82`) and `GameNet::from_json` (`trainworld/sim/src/demand/network.rs:511,546-549`).
5. Add `NetIn.st_bus`, empty or one byte per input station. Check length and binary values. In `frontier.rs:229-241,329` flag the standalone stops when adding them. Regenerate old benchmark inputs lacking bus flags where necessary. Never recover flags from points or IDs.
6. Separate geometry from classification. `demand_catches` returns valid polylines only. Reduce the stored station flags through each existing station map. A merged place is bus-only exactly when every contributing station is a standalone bus stop. Use the flags for merge eligibility even without `bus_n`. Preserve `places_ok` exclusions and `tram_stops`' service rule (`trainworld/sim/src/demand/api/service.rs:607-624`).
7. Delete both `set_ferry` methods, fields, initialization and callers. Pass the service's `&[LineKind]` to `places`, `with_ports`, `FanCosts` and `CommuteFans`. Test `LineKind::Ferry` by line and `contains` for the no-ferry shortcut. Outings use their engine's service. Trip queries use the relevant service's kinds and retain their own searched stations.
8. Keep `same_layout` comparisons for kinds and bus flags (`trainworld/sim/src/demand/api/service.rs:487-493`). No separate ferry invalidation. Remove the extra list in `trainworld/sim/src/bin/demand_mem.rs:159-162,177-182`.

## Tests and changed results
- Extend `trainworld/app/src/workers/demandKept.test.ts:100-112` with `packService` and `canonical` cases. Bus without catches remains Bus, station-only BRT remains Bus with no street bus flags, changing just kind or station bus status changes the key. Master loses those distinctions.
- Extend `trainworld/checks/t3903-view-fields.mjs:25-28,51-66,91` to check station flags survive both views. Extend `trainworld/sim/src/demand/network.rs:582-598` for JSON round-trip.
- Extend `trainworld/sim/src/demand/api/bus_tests.rs:31-81` with zero, one and two points at an explicitly marked stop. All stay bus-only, only two yield a corridor. Mixed rail/bus place stays non-bus-only. Add bad flag lengths to `trainworld/sim/src/demand/api/tests.rs:1331-1380`.
- In `trainworld/sim/src/demand/api/tests.rs:1394-1430` and `trainworld/sim/src/demand/everyday/tests.rs:1146-1169,1190-1205`, set Ferry through `NetIn.kind` alone. Fans must ride without the second call, which fails on master. Make controls Train, replace setter-length assertions with kind-length assertions and retain port, crowd and trip checks. I haven't verified numerical expectations after changing those controls.

## Done when
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` and `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm --demand`
`npm run check --prefix trainworld/app` and `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`
`node trainworld/checks/t3903-view-fields.mjs` and `node trainworld/checks/gates.mjs --change refactor`

## Production files
- `trainworld/app/src/workers/protocolDemand.ts#*`
- `trainworld/app/src/workers/clockDemand.ts#buildSnapshot`
- `trainworld/app/src/workers/demandClientCores.ts#*`
- `trainworld/app/src/workers/demandCache.ts#canonical`
- `trainworld/app/src/workers/demandPack.ts#*`
- `trainworld/app/src/workers/demandProtocol.ts#*`
- `trainworld/app/src/workers/demandClusters.ts#*`
- `trainworld/app/src/workers/demandWorkerTools.ts#*`
- `trainworld/sim/src/demand/api/service.rs#*`
- `trainworld/sim/src/demand/network.rs#*`
- `trainworld/sim/src/demand/busmerge.rs#places_ok`
- `trainworld/sim/src/demand/api.rs#*`
- `trainworld/sim/src/demand/api/setup.rs#*`
- `trainworld/sim/src/demand/api/readers.rs#with_weights`
- `trainworld/sim/src/demand/api/pass.rs#*`
- `trainworld/sim/src/demand/everyday.rs#*`
- `trainworld/sim/src/demand/kernel/fans.rs#*`
- `trainworld/sim/src/demand/trip.rs#*`
- `trainworld/sim/src/bin/demand_mem.rs#*`
- `trainworld/sim/src/bin/frontier.rs#*`
- `trainworld/app/src/workers/demandKept.test.ts#*`
- `trainworld/checks/t3903-view-fields.mjs#*`
- `trainworld/sim/src/demand/api/bus_tests.rs#*`
- `trainworld/sim/src/demand/api/tests.rs#*`
- `trainworld/sim/src/demand/everyday/tests.rs#*`
- `trainworld/sim/src/demand/kernel/tests.rs#*`
- `trainworld/sim/src/demand/trip/tests.rs#*`
- `trainworld/app/src/workers/demandClientCache.ts#*`
- `trainworld/docs/demand-kernel.md`

VERDICT: simplest
