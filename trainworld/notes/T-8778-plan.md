# T-7723, the car half: driving is slower in high hills and mountains

Planned 2027-01-01 against master a9fe873df and the code `T-8776-plan.md` makes, by reading; nothing built. Landing 8 of `bus-update-plan.md`. The rule, its strength and its evidence are `T-7723-plan.md`'s (checked; Anita's yes 01-01); this is that plan's "Demand" half, made smaller by T-8776.
Needs T-8776 on master. `HIGH_HILLS_X`, `MOUNTAINS_X` and `hill_x` in `shared/mod.rs` come with whichever half lands first (`T-8777-plan.md` has their shape). The data can come before or after.

## Model
**Invariant: every zone holds how much of its ground is high hills and how much is mountains, and a car's minutes at an end come from its density and those two shares, in one function.**

- `hill` = `hill_x(high, mountain)`: 1 on flat ground, 2.5 where all is mountain.
- `DriveEnd` gets a third field, `hill`. `place_min_per_km(dens, hill)` gives main roads the larger of today's minutes and `60 / road_far_kmh x hill`. Local streets: as today. `drive_end` and `drive_ends` pass the zone's; every caller with a plain density passes 1 (a station on empty land, the effective time table, tests).
- The highway in the middle of a drive: today's minutes times `(a.hill + b.hill) / 2`.
- The fast path in `mode_choice_with` takes that mean per pair, one addition and one multiplication for 8 trips, from a spare slot of `dd[q][2]`. Its main-road figures carry the rule already.
- **Two flat ends with hills between get nothing, and stay so.** Measured (`T-7723-evidence.md`): 15M people's worth of such commutes against 237M where the rule acts, and the drives there aren't clearly wrong (Dali - Eryuan is 76 minutes in the game and 80 in life; a rule by the line between gives 97). It would also need a figure for every pair of zones.
- Long trips between places (`drive_min`, `routed_car`) have their own slope rule and don't change.
- Demand rows: one new after M76, 29 words: "Main roads and highways take 1.5 times as long in high hills and 2.5 times in mountains, by the ground round each end, unless the town is slower still." Track rule rows: 0.

## What changes

| Thing | Where |
|---|---|
| The shares come in | demand/pack.rs `parse`, demand/routes.rs, and `Zones` in kernel/gravity.rs: `zone_high`, `zone_mountain`, u8, share x 255. Both missing is two empty lists, flat. Only one, or a length that isn't one a zone, is an error as for the pack's other arrays |
| The rule | demand/kernel.rs `DriveEnd`, `drive_end`, `drive_ends`, `place_min_per_km`, `drive_min_f` |
| The fast path | demand/kernel/mode.rs `mode_choice_with` |
| Across zone lines | demand/intercity.rs `ZoneRaw`, `ZoneIn`: the same two lists, one a 6 km market zone, `serde(default)`. demand/intercity/build.rs:386 passes each site's market zone's shares to `ride_zones` (intercity/api.rs:147), which gives each 2 km zone the mean over its sites, weighed by people and jobs as its middle is. `zone_streets` (build.rs:691) sums one more field per end; its `open` has `hill` 1. intercity/costs.rs `local_drive` takes `DriveEnd` already |
| By reading `DriveEnd` | trip.rs, travel_time.rs, everyday.rs, cross.rs, kernel/subzones.rs: no change, which is what T-8776 is for. Stop and report if one needs more than that |
| Ceiling script | checks/ceiling/t1056_ceiling.rs: no change for the same reason |

## Deletes
None: T-8776 removed the copies.

## What the player will see
Longer drives in the trip explorer in high hills and mountains, and more riders on trains, trams, cable cars and ferries there. Commutes of 5-60 km: Nepal about +39%, Peru +20, Switzerland +13, Austria +12, Italy +9, China +6, Japan +3, US +2. Hong Kong +2, La Paz +5, Medellin +7.
Known misses, told to Anita: mountain highways with tunnels become too slow (around Hiroshima, Innsbruck, Trento); the steepest long drives stay too fast.
`wiki/driving.md`, one line: "In high hills main roads and highways take {1.5} times as long, and in mountains {2.5} times." The changelog item is landing 7's. **Not asked for:** nothing.

## Edit time and derived state
No new scan. Two bytes a zone. The shares are made with the packs (world data's `hills` stage). Old saves keep their last figures until their first solve. Goals: none further away.

## Production files
- `trainworld/sim/src/shared/mod.rs#HIGH_HILLS_X#MOUNTAINS_X#hill_x` (new), `trainworld/sim/src/demand/kernel.rs#DriveEnd#drive_end#drive_ends#place_min_per_km#drive_min_f`, `trainworld/sim/src/demand/kernel/mode.rs#mode_choice_with`, `trainworld/sim/src/demand/kernel/gravity.rs#Zones`, `trainworld/sim/src/demand/kernel/effective_table.rs#*`
- `trainworld/sim/src/demand/pack.rs#parse`, `trainworld/sim/src/demand/routes.rs#*`, `trainworld/sim/src/demand/intercity.rs#ZoneRaw#ZoneIn`, `trainworld/sim/src/demand/intercity/api.rs#ride_zones`, `trainworld/sim/src/demand/intercity/build.rs#*`, `trainworld/sim/src/demand/intercity/costs.rs#local_drive`, `trainworld/sim/src/demand/trip.rs#*`
- `trainworld/docs/demand-rules.md`, `trainworld/docs/country-data.md`, `trainworld/wiki/driving.md`
- Tests: `trainworld/sim/src/demand/kernel/tests.rs`, `trainworld/sim/src/demand/intercity/tests.rs`

## Tests and done
Tests cite demand-rules.md M75, M76 and the new row: no shares give today's minutes to the bit; mountains slow main roads and the highway and not the first 2 km; a dense mountain town keeps its main-road speed; the fast path and `drive_min_f` agree; a drive across a zone line uses it. No changed expected result.
- In the game with the new packs, by car, within 2 minutes (`scratch/t7723d/final.txt`): Shimla - Solan 70, Darjeeling - Kurseong 61, Cusco - Pisac 49, Kobe - Arima 37, Rio - Petropolis 87; as today: Hong Kong Central - Sha Tin 43, Kathmandu - Bhaktapur 25, Innsbruck - Hall 16. If the packs aren't there yet, the landing says so and this is done when they are.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand drive` while working, `test --full` once at the end, `check`, `wasm`; `node trainworld/checks/gates.mjs --change feature`
- Figure diff: empty with the packs of today; with the new ones only places with high hills or mountains move. Stop if a drive on flat ground or in low hills changes.

## Estimate
60 minutes, Astra, with Neon's review: a wrong figure here looks plausible, so the eight drives above are the proof. In one update with landing 7.

VERDICT: simplest
