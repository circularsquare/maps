# T-8034 plan: a network goes to the sim in one call

**Agreed (orchestrator, 12-27), with the check's fixes (T-8034-check.md, simplest, PASS WITH FIXES); these win over the text below.** 1. `netIn` in the app is the only caller of `NetIn::new`. The Rust test calls `NetIn::new(...)` itself, and one Node check through the built WASM sends a different value in each of the 14 fields through `netIn` and reads each back where the solver uses it, so a swapped pair fails (span and gaps, passages and apart, tram and ferry, back and bus_n, ups and street). 2. The Rust test's comment names its heading in docs/demand-kernel.md. 3. The typical-save comparison runs in the builder's own tree before the first edit and after the last, same worker count; no page on 8800. The three standing checks named in the plan get master's result beside them, or are left to the landing. 4. The tram stop flag in the saved result's key: a save with a tram stop on the street calculates its trips afresh once after the update; accepted, 0.6 changes the key anyway. One landing, no split. Starts after T-8035 and after T-7916 (the loading card goes first; rebase the plan's line numbers then).


Read 12-27 on master (b81c6e19f). Nothing was run. App paths without a folder are in `trainworld/app/src/workers/`, Rust ones in `trainworld/sim/src/demand/`.
**Go, as a tidy-up (P3).** About 200 production lines fewer and a little less memory. It fixes no fault a player has now: the one that came
from this seam was closed on 11-21. "Ordered" is wrong: the setters have no order among themselves.

## Rule
`set_network` takes everything a network holds and the sim keeps none of it afterwards, so nothing can be missed or left over from the last network.
Nothing simpler: one `set_inputs` before `set_network` (the review's fix) would still keep a stored copy and one call that can be forgotten.
No track rule rows, no goal touched.

## What is there today
`setUpPops` (demandWorkerTools.ts) makes **12** calls per population before `set_network`, not 11: complexes, upgrades, tram_lines, stairs (two arrays),
passages, apart, span, gaps, islands, back_stops, runs_on, and bus (`set_bus_ll` for the market). Each only stores a copy; `set_network` reads them all.

| Case | What happens |
|---|---|
| Called in another order | Nothing: each writes its own field |
| One missed | The last network's array stays. Another length: `NetInputs::check` refuses the network. Same length (an edit to trains only), or passages, apart and bus points, which have no length check: old values, silently |
| One after `set_network` | Used one network late, silently |
| Fares and `set_ferry` before `set_network` | They read the new network's size, so they must come after. `set_fare_weight` must come before (T-3512). All of these stay as they are |

**Real faults, from git log and the task notes:**
- A population without the call: T-3909 (everyday trips) and T-3919 (longer trips), both the tram flag, both 11-21. Since then `setUpPops` calls every
  setter on every population, so the typecheck catches a population that lacks one.
- A view that dropped a field: T-3903 (tram; the stairs flags had it too). Closed by `SLICED`, the length check and `t3903-view-fields.mjs`.
- The saved result's key: T-3926 found four fields missing, mostly hidden until then by the build stamp.
- From order or lateness: none found. Five fields came later (T-3978, T-4041, T-4048, T-4543, T-6632); I found no such fault from them.

**Still unchecked:** a field of `DemandNetwork` that nobody passes on, one missing from `optParts` (the workers' "is this the same network" signature),
and one missing from `canonical` (the saved result's key). `canonical` misses one today: a station's `street` flag (a tram stop on the street, T-4041).
A player would need two networks alike in all else, run times included, so it is very unlikely to show.

**The landing's figure diff is blind here.** `demand_mem` passes only bus stretches and gaps (gaps not to the market). Two swapped fields would pass it.

## Where one field is copied

| Place | After |
|---|---|
| `NetworkSnapshot` (protocolDemand.ts, filled in clockDemand.ts), `Service` and `serviceFromSnapshot` (demandClientCores.ts) | Stay: ids and optional fields, another form |
| `Svc` in demandCache.ts, a hand copy of `Service`'s type | **Goes**: `canonical` takes `Service` |
| `canonical`'s field list | Stays (it leaves fields out where unset, to keep old keys); a missing field becomes a type error |
| `packService` (demandPack.ts), `DemandNetwork` (demandProtocol.ts), the worker message | Stay: the arrays are made here, once |
| The views (demandClusters.ts `subNetwork`, `reachView`, `SLICED`) | Stay: each cuts and renumbers; `t3903-view-fields.mjs` guards them |
| `optParts` | Stays; a missing field becomes a type error |
| `viewDiff` (demandView.ts) | Stays: walks every key by itself |
| The 12 calls in `setUpPops` | **Become one** `NetIn` |
| Setters on `DemandApi`, `EverydayApi`, `IntercityApi` (36) and the `*_in` fields on two of them (24; everyday trips use the commutes' engine) | **Go** |
| `NetInputs` and `SvcInputs` (api/service.rs) | **Go**: both are `NetIn` |
| `Service` | Stays: the merged network the solve reads |

## Change
1. **`NetIn`** in api/service.rs: exported to the app, crate-visible owned arrays, one per input (stairs as `ferry` and `street`; bus as counts and points),
   `Default` for none. Its constructor takes every array in the struct's order; `none()` gives an empty one. The units and "empty means" text from the setters
   goes on its fields. `NetInputs::check` becomes its method, with the same messages.
2. **`Service::build`** takes `&NetIn` and the bus points in its own frame, and takes the struct apart naming every field with no `..`, so an unread field
   doesn't compile. The tram flags become booleans inside it (`pier_lines` does that).
3. **`set_network`**, `set_network_ll`, `set_network_ll_beside` and the `_in` functions take a `NetIn` by value as their last argument and drop it at the
   end. `EverydayApi` hands it to its engine.
4. **Bus points are 64-bit in `NetIn`.** The market's are longitude and latitude, and 32 bits would move them by up to about a metre. Each population turns
   them into its own 32-bit points as `set_bus_ll` does today; the cities' values round once, as now, so they are the same to the bit.
5. **App**: one function `netIn(m, busPoints)` in demandWorkerTools.ts takes `DemandNetwork` apart by name. The leftover must be an empty type, so a new
   field that isn't named fails the typecheck. Fields read elsewhere in `setUpPops` are named there too. `solveBare` (demandWorkerPacks.ts) passes `NetIn.none()`.
6. **`optParts`**: its list must hold every key of `DemandNetwork` but those named as handled elsewhere (the required arrays, fare, span, gaps, borders).
7. **`canonical`**: takes `Service`, with the same leftover test for the service, a station and a line. Fields left out on purpose (`alone`, `standInZone`,
   `runCost`, and those handled apart) are named. `street` joins the key only where set, so other networks' text stays the same.
8. Other callers: `warm_up` (api/solve.rs), bare_split.rs, bins calib, frontier and demand_mem, `checks/t1148-market-rule.mjs`. Tests: about 140 calls get a last
   argument (`NetIn::default()`), and the 37 setter lines become fields of it.
9. Comments and docs that name a deleted setter (demandProtocol.ts, demandPack.ts, demand-kernel.md, track-and-service.md) name the `NetIn` field. The stray
   `set_stairs` comment goes with `SvcInputs`.

## Traps
- A test that calls `set_network` twice relied on the first call's inputs staying. Pass them again; no expected figure may change.
- Neither type nor length catches a swap of span and gaps, passages and apart, tram and ferry, or back stops and bus counts. Keep one order in the struct,
  the constructor and the call, and check these four pairs by eye.
- `set_ferry` stays: tests set fans without the stairs flag, and it clears periods on its own rule.
- Taking the struct apart in `Service::build` must not clone arrays it only reads.
- Passing a `NetIn` by value empties the app's handle: make one per call, never keep it.

## Readers (grep, one owner each)
- `*_in` fields: api/setup.rs:256-258, intercity/setup.rs:617-619, api.rs:321 (memory report). Set empty at api/setup.rs:106, api/readers.rs:292-303, intercity/pass.rs:28-39.
  Nothing reads them after `set_network`. Owner: `NetIn`.
- Setters from the app: demandWorkerTools.ts:75-86, 111, 132. From bins: calib.rs:112-114, demand_mem.rs:175-198, frontier.rs:328-335.
- `set_network` from the app: demandWorkerTools.ts:112, 133; demandWorkerPacks.ts:189-190; checks/t1148-market-rule.mjs:35.
- `canonical`: demandClientCache.ts:150, 284, 340, 446; checks/t5453-standin.mjs:29. `optParts`: demandClusters.ts:486, 529.

## Deletes
The 36 setters, the 24 `*_in` fields and their empty starts, `NetInputs`, `SvcInputs`, `Svc`, the stray comment. No old path stays.

## Memory and work
- **Today** each array is copied into the sim's memory, copied again into its field and the first freed. The second copy then stays through the solve.
  **After**: one copy, freed when `set_network` returns. One copy fewer, and nothing kept at the solve's peak.
- **Size, worked out from the types, not measured**: up to 97 bytes a stop (span 40, gaps 40, islands 8, back 4, bus counts 4, street 1), 5 a station and 8 a bus
  point. That is about 1 MB per 10,000 stops for each population holding them. The big save has 5,884 stations; I found no stop count for it.
  Expect a few MB a worker at most, less where span or gaps are all 1 and left out.
- While `set_network` runs, bus points take 8 more bytes each than now. Freed with the rest.
- The solve reads the same `Service`, so its work is the same. Nothing is added per edit. Derived state: none.

## What the player will see
Nothing. The demand code changes, so kept results are worked out again once after the release, as after any demand change. No strings, no changelog item.

## Proof
1. `agent_cargo.py check`, then `agent_cargo.py test --full`: every expected figure unchanged. One new Rust test: a network with every `NetIn` field set to its own
   values shows each in its `Service` field. Passages and separated pairs have no test through `set_network` today.
2. `agent_cargo.py wasm --demand`, then the typecheck. Add a made-up field to `DemandNetwork` and one to `Service` and see it fail in `netIn`, `optParts` and
   `canonical`; add one to `NetIn` and see Rust fail. Take them out again.
3. `t3903-view-fields.mjs`, `t1148-market-rule.mjs`, `t5453-standin.mjs`.
4. One game run on the typical save in the tree and one on master, same worker count: the final's riders per line and trips a day are equal. Needed because the figure diff
   can't see most fields. No benchmarks: the bytes follow from the types.

## Production files
trainworld/sim/src/demand/api.rs#DemandApi
trainworld/sim/src/demand/api/setup.rs#DemandApi
trainworld/sim/src/demand/api/readers.rs#DemandApi
trainworld/sim/src/demand/api/service.rs#NetInputs#SvcInputs#NetIn#Service
trainworld/sim/src/demand/api/solve.rs#DemandApi
trainworld/sim/src/demand/everyday.rs#EverydayApi
trainworld/sim/src/demand/bare_split.rs
trainworld/sim/src/demand/intercity/api.rs#IntercityApi
trainworld/sim/src/demand/intercity/exports.rs#IntercityApi
trainworld/sim/src/demand/intercity/pass.rs#IntercityApi
trainworld/sim/src/demand/intercity/setup.rs#IntercityApi
trainworld/sim/src/bin/calib.rs
trainworld/sim/src/bin/demand_mem.rs
trainworld/sim/src/bin/frontier.rs
trainworld/app/src/workers/demandWorkerTools.ts#use#netIn#setUpPops
trainworld/app/src/workers/demandWorkerPacks.ts#use#solveBare
trainworld/app/src/workers/demandClusters.ts#optParts
trainworld/app/src/workers/demandCache.ts#use#Svc#canonical#withCounts
trainworld/app/src/workers/demandProtocol.ts#DemandNetwork
trainworld/app/src/workers/demandPack.ts#packService
trainworld/docs/demand-kernel.md
trainworld/docs/track-and-service.md

## Test files
trainworld/sim/src/demand/api/tests.rs
trainworld/sim/src/demand/api/bus_tests.rs
trainworld/sim/src/demand/api/tram_tests.rs
trainworld/sim/src/demand/api/islands_tests.rs
trainworld/sim/src/demand/everyday/tests.rs
trainworld/sim/src/demand/everyday/lod_tests.rs
trainworld/sim/src/demand/trip/tests.rs
trainworld/sim/src/demand/t720.rs
trainworld/sim/src/demand/intercity/tests.rs
trainworld/sim/src/demand/intercity/t2216.rs
trainworld/sim/src/demand/intercity/t4720.rs
trainworld/sim/src/demand/intercity/t7842.rs
trainworld/checks/t1148-market-rule.mjs

## Size and order
Production, counted from the lines that go: about 300 out, 80 to 100 in, so about **200 fewer**. Tests about even, with some 140 small edits.
**Sonnet, about 80 minutes** (a guess from the number of edits): the choices are made above. An Opus read of the four pairs that can be swapped.

- **Waits for T-8035 with T-8032**: they have `exports.rs`, `api.rs` and `setup.rs` in intercity, its tests and demandProtocol.ts open.
- **T-7916**: not at the same time. Both change api/solve.rs, everyday.rs, intercity/exports.rs, demandProtocol.ts and tests. This one first if T-7916 is still
  waiting; otherwise after it.
- **T-7985, T-8024**: their plans name no demand file. Free.
- **Can be split**: items 6 and 7 (`optParts`, `canonical`) touch only demandClusters.ts and demandCache.ts, which none of these have. About 25 minutes, Sonnet, startable now.
  I'd keep one landing: the first part removes almost nothing and closes no fault anyone met. Split only if T-8035 stalls.

## Found on the way
`demand_mem` leaves out ten of the twelve inputs, so the landing's figure diff can't see a change to trams, stairs, passages, spans, islands or carry-on runs.
Worth its own look: have it read them from the save. Not part of this.

VERDICT: simplest
