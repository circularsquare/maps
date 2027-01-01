# T-8205: riders' side reads stored modes for stops and lines

**After the check (01-01, in T-8203-check.md: pass with fixes):** step 5 also drops `!bus_n.is_empty()` in `demand/api/service.rs` in favour of `BUS_STOP` in `ups`; each of the two new tests cites the docs heading of the rule it holds.

2027-01-01, by reading master at 58aec6d9e. No build, test or game run. Replaces the plan of 12-28, whose check (`T-8205-check.md`) is worked in where it still applies. Rust paths are under `trainworld/sim/src/`, app paths under `trainworld/app/src/`.

## What changed since 12-28
- **The second ferry list is gone** (76b84a7f1, T-8411): both `set_ferry` methods and their fields went, and every fan reads `LineKind::Ferry` from `NetIn.kind`. Old steps 7 and 8 are done. `docs/demand-kernel.md` is gone too; `docs/demand-rules.md` and `docs/demand-runtime.md` name nothing this plan deletes.
- **Each line's mode is stored** (5f01fce53), so `is_ferry`, `is_bus` and `line_type` are right. T-8204 is done. **This needs nothing more of T-8203**, and the two share no file.
- **A station's flags already carry "BRT station"** to the trip calculation: one bit in the station's upgrades, set by the clock worker, never saved (`BRT_STATION`, 32). A street bus stop can travel the same way. That replaces the old plan's new array, its length check, its slicing and its JSON field.

## What a player meets today
Nothing wrong, found by reading. A stop counts as a street bus stop when its stretch of route has two points or more, and every bus stop that is no station gets a stretch (`track/bus.rs`, `cover`) with at least its two ends (`bus_catches`). A bus line is known by carrying those stretches, and every bus line carries the list. So both guesses are right now; they would go wrong quietly if a stretch could be empty. This is tidying: five overlapping marks become one kind, and one scan goes.

## The rule
**The snapshot says each line's kind and marks each street bus stop; the trip calculation never works either out from the stretches of route.**

Nothing simpler: the two facts are known in `buildSnapshot` and dropped on the way. Track rules: none added, none removed. Stops and waypoints: no waypoint reaches the trip calculation.

## Steps
**Lines**
1. `SnapshotLine` and `Service.lines` get one required `kind`, a code of `LineKind` (`workers/lineKind.ts`). `buildSnapshot` sets it: ferry, bus, tram, cable car, else train. `ferry`, `tram` and `cable` go. `boat`, `brt` and `railFare` stay: they are what a fare depends on, not the mode. `catches` stays as the stretches only.
2. `serviceFromSnapshot` copies `kind`; `canonical` (`demandCache.ts`) names it in the key in place of the three marks, only where it isn't a train, so an all-train network keeps its key.
3. `packService` takes `kind` from the line, both halves of a line that runs differently each way included. Its `lineKind` function goes. The stretches are packed for lines of kind Bus.

**Stops**
4. A flag `BUS_STOP` (64, free today) beside `BRT_STATION` in `shared/mod.rs` and `game/upgrades.ts`: set in the snapshot alone, never bought or saved. `busSnapshot` puts it in the stop's `upgrades`; `SnapshotStation.bus` goes, and its four readers in `clockDemand.ts` ask the flag. From there it travels with the upgrades: `serviceFromSnapshot`, the key, `packService`, the split by cluster and `NetIn.ups` need no change.
5. `demand_catches` returns the stretches only. A new small function beside `tram_stops` answers which places are bus stops only, from the flags: every stop a line makes there is a flagged one (today's rule, so a place shared with a station stays a station). `Service::build` uses it both times, before and after merging. Merged places add their flags together, so nothing may read `BUS_STOP` from the merged upgrades: `Service::st_bus` stays the answer, as `st_tram` is.
6. Every other reader of the upgrades tests its own bit (`PARK_RIDE`, `WAITING_ROOM`, `IN_BUILDING`, `BRT_STATION`), so the new one changes none of them.

**Results kept from before**
7. A kept snapshot of an older build has no `kind`. Raise `CACHE_FORMAT` by one and refuse another format in `netAhead` (`demandClientCache.ts`) before `serviceFromSnapshot`. Cost: the first load after the update shows no earlier trip figures while trips calculate, once per save. If T-8680 raises the format too, put both in one release so it happens once.
8. `bin/frontier.rs` sets the flag for the stops it adds. Stored benchmark inputs (`GameNet::from_json`) lack it: their bus stops would count as stations, so the orchestrator makes the inputs with buses anew before comparing figures. Never guess the flag from the stretches there.

## Readers
From a search on 58aec6d9e.
- **Line marks** (owner `buildSnapshot`, `workers/clockDemand.ts:560-571`): `workers/demandClientCores.ts:166`, `:413`; `workers/demandCache.ts:158`, `:160`; `workers/demandPack.ts:33-37`, `:99`, `:141`, `:205`, `:211`
- **`SnapshotStation.bus`** (owner `busSnapshot`, `clockDemand.ts:798`): `clockDemand.ts:605`, `:611`, `:624`, `:631`
- **`demand_catches`** (`demand/api/service.rs:194`): `:387`, `:408`
- **`st_bus`**, unchanged: `demand/api/pass.rs:48`; `demand/api/service.rs:412`, `:492`; `demand/network.rs:245`; `demand/trip.rs:578`; `demand/busmerge.rs:148` (as `bus`)

## Deletes
`SnapshotLine.ferry`, `.tram`, `.cable` and the same three on `Service.lines`; `lineKind` in `demandPack.ts`; `SnapshotStation.bus`; the second answer of `demand_catches`. No old form is read beside the new one.

## What the player will see
Nothing, but for the one load in step 7. No strings, changelog or wiki. **Not asked for:** nothing.

Edit time: the same reads per snapshot; a scan over the stretches becomes one over the stops. Derived state: `st_bus` stays worked out once per network, from flags. Goals: none gets less true.

## Tests
No expected figure changes. Setups with bus stretches must flag their stops, or those stops become stations: `demand/api/bus_tests.rs` (70), `demand/intercity/tests.rs` (1009), `demand/travel_time/tests.rs` (123).
- `demand/api/bus_tests.rs`: a flagged stop with a stretch of 0, 1 and 2 points is a bus stop each time and only 2 gives a stretch; a place shared with a station isn't one. Fails on master for 0 and 1.
- `workers/demandKept.test.ts`: a bus line without stretches is packed as Bus; changing only the kind, or only a stop's flag, changes the key.

## Order
Shares `demandClientCores.ts`, `demandCache.ts`, `demandPack.ts`, `protocolDemand.ts`, `clockDemand.ts` and `demand/api/service.rs` with **T-8680**, and `demand/api/service.rs` with **T-8687** (tree wayback). Both change what players get, so this goes after them, and after T-8684 if that is already planned on the same files. Nothing of T-8203 or T-8204 blocks it. No country run is affected: no pack changes.

## Done when
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` and `agent_cargo.py wasm --demand`
- `npm run check --prefix trainworld/app` and `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`
- `node trainworld/checks/t3903-view-fields.mjs` and `node trainworld/checks/gates.mjs --change refactor`
- The landing's figure diff shows nothing, on a save with buses, a ferry and a tram.
- If it doesn't work in 2 runs, stop and report the shape you need.

## Production files
- `trainworld/app/src/workers/protocolDemand.ts#*`
- `trainworld/app/src/workers/clockDemand.ts#buildSnapshot#busSnapshot#joinConnected#busStopFares`
- `trainworld/app/src/workers/demandClientCores.ts#Service#serviceFromSnapshot`
- `trainworld/app/src/workers/demandCache.ts#CACHE_FORMAT#canonical`
- `trainworld/app/src/workers/demandClientCache.ts#netAhead`
- `trainworld/app/src/workers/demandPack.ts#lineKind#packService`
- `trainworld/app/src/game/upgrades.ts#BUS_STOP` (new)
- `trainworld/app/src/workers/demandKept.test.ts#*`
- `trainworld/sim/src/shared/mod.rs#BUS_STOP` (new)
- `trainworld/sim/src/demand/api/service.rs#demand_catches#build`
- `trainworld/sim/src/bin/frontier.rs#*`
- `trainworld/sim/src/demand/api/bus_tests.rs#*`
- `trainworld/sim/src/demand/intercity/tests.rs#*`
- `trainworld/sim/src/demand/travel_time/tests.rs#*`

## Estimate
50 minutes, a guess; the old plan was about twice the files. Builder: Sonnet. It differs enough from the checked plan (a flag in place of an array) to want a short new check.

VERDICT: simplest
