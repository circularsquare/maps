# T-7723, the bus half: buses are slower in high hills and mountains

Planned 2027-01-01 against master a9fe873df and the speed function `T-8317-plan.md` landing 6 makes, by reading; nothing built. Landing 7 of `bus-update-plan.md`. It replaces the "Buses" half of `T-7723-plan.md`, which edits functions landing 6 deletes.
Needs landing 6 on master. The data (`zone_high`, `zone_mountain` in the packs) can come before or after: without it every place is flat.

**Differs from T-7723-plan.md, which Anita's yes was on:**
- Streets slow too, not only main roads. Since landing 6 a bus has no "first 2 km", and leaving streets out would put a bus at 50 where a car does 35. In open mountains a bus street goes from 50 to 25, a highway from 70 to 44.
- BRT's faster floor counts in town only. On flat ground that changes nothing: out of town a plain bus is faster than BRT's floor already. In hills it keeps BRT from being a free 40% speed gain on roads that have no lanes.

## Model
**Invariant: a road's bus speed is its flat speed over the ground's factor, then held between the floor and the bus's top speed.**

- The factor is T-7723's: `1 + (HIGH_HILLS_X - 1) x high + (MOUNTAINS_X - 1) x mountains`, with `HIGH_HILLS_X = 1.5` and `MOUNTAINS_X = 2.5`. Both numbers and the one function, `hill_x(high: u8, mountain: u8) -> f32` (shares x 255), live in `sim/src/shared/mod.rs`; landing 8's cars use the same.
- `bus_speed_kmh` gets the factor as its last argument and divides the street's `50 x openness` and the highway's `110 x openness` by it, before the floors. A busway ignores it, as its own road.
- BRT's floors (35, 49) apply where `brt_in_town` says so, which goes by homes and jobs and not by hills. Elsewhere a BRT bus has the plain floors. So no line pays for more lanes because of hills.
- `StreetGrid` holds the factor beside the car's street speed: one more byte a square, hundredths over 1. Where two zones share a square the larger counts, as the slower speed does today. `at` and `Network::car_kmh_at` return both as a pair, and `Pace` samples both at the same steps into a `hill` list, left empty where every step is flat so that flat lines compare equal. `Pace::reversed` turns it round with the others.
- `from_zones` and `add_pack_streets` get the two u8 lists after `cells9`. Both empty is flat; any other length than one a zone makes no grid, as for the other lists. **The packs leave both arrays out where a zone file is flat**, so `clockGround.ts` sends empty lists then and must not count the two among the arrays it needs. A zone's two shares can add up to 256 by rounding: `hill_x` adds them as numbers wider than a byte and assumes no top.
- Nothing simpler: the stored quarter km/h can't carry the factor, because BRT's town and lanes read that same number.
- Track rule rows: 0 added, 0 removed.

## Readers (grep on master a9fe873df)

| Thing | Where |
|---|---|
| The grid | track/streets.rs:112-185 (`from_zones`, `at`); track/net/store.rs:693 `car_kmh_at`; track/wasm/world_data.rs:177 |
| Who fills it | workers/clockGround.ts:420-462 (reads the two pack arrays when there, else empty lists); bin/frontier.rs:116 (empty) |
| Calls in tests, two empty lists more | track/bus/tests.rs (1), track/streets/tests.rs (4), track/wasm/bus_tests.rs (7), track/wasm/streets_rework_tests.rs (3), track/wasm/tests/util.rs (1) |
| Who samples it | track/bus.rs `Pace::along_with`; track/world/load.rs:1055-1066 compares paces, so a line is timed again only where its own ground or streets changed |
| Call `bus_speed_kmh` for a flat place: pass 1, same figures | track/bus.rs `road_speeds` (the route tool weighs roads as in a flat town); app_tables.rs `bus_figures`; demand/kernel/effective_table.rs `render_ts` |
| No change | bus/lanes.rs (reads the first of the pair); `busway_kmh` |

## Deletes
None in the code: the speed function is landing 6's. In `wiki/brt.md`, "and never moves slower than that anywhere on its route", which stops being true in hills.

## What the player will see
Bus lines outside towns in high hills and mountains take longer and need more buses for the same frequency. Lines in towns hardly move: they run at 25 already. **Not known:** how many lines of the 12 saves are on such ground. If every km of those 632 lines were mountain: +4% in all, +83% on the worst (`bus-update-plan.md` section 3).
`wiki/buses.md`, one sentence after the speeds (braces are code markers to `shared/mod.rs`, as `wiki/RULES.md` wants): "In high hills the road takes {1.5} times as long, and in mountains {2.5} times, but never slower than in town."
Changelog, one item for both halves, added here: "driving is slower in high hills and mountains, for cars and buses". **Not asked for:** nothing.

## Edit time and derived state
One more byte read at each step of a line's pace, in the same lookup. A pack's street fetch reads two more arrays of one byte a zone. Derived state: none beyond the packs' two arrays. Old saves: nothing to convert. Goals: none further away.

## Production files
- `trainworld/sim/src/shared/mod.rs#HIGH_HILLS_X#MOUNTAINS_X#hill_x` (new), `trainworld/sim/src/track/streets.rs#*`, `trainworld/sim/src/track/bus.rs#Pace#road_speeds`, `trainworld/sim/src/app_tables.rs#bus_figures`, `trainworld/sim/src/demand/kernel/effective_table.rs#render_ts`, `trainworld/sim/src/track/net/store.rs#car_kmh_at`, `trainworld/sim/src/track/wasm/world_data.rs#add_pack_streets`, `trainworld/sim/src/bin/frontier.rs#*`
- `trainworld/app/src/workers/clockGround.ts#*`
- `trainworld/docs/track-and-service.md` (6.7 Run), `trainworld/wiki/buses.md`, `trainworld/wiki/brt.md`, `trainworld/changelog/next.json` (through `tools/changelog.py`)
- Tests: `trainworld/sim/src/track/streets/tests.rs`, `trainworld/sim/src/track/bus/tests.rs`, `trainworld/sim/src/track/wasm/bus_tests.rs`, `trainworld/sim/src/track/wasm/streets_rework_tests.rs`, `trainworld/sim/src/track/wasm/tests/util.rs`

## Tests and done
No new track test function and no changed expected result: every test passes two empty lists and gets landing 6's figures to the bit. `bus/tests.rs:324` reads the first of `car_kmh_at`'s pair; `trackSpecs.ts` and `effectiveTable.ts` come out the same. New cases:
- `streets/tests.rs` `a_grid_gives_each_square_its_zones_street_speed`: a zone that is all mountain gives 2.5 and its street speed as before; two zones in a square give the larger.
- `bus/tests.rs`, in landing 6's test of the speed table: a route half flat and half mountain takes the same time reversed. A Standard bus: open country all mountain, street 25, highway 44, busway as flat; all high hills, 33.3 and 70; a dense mountain town, 25, and 35 with BRT; open mountains with BRT, as the plain bus.

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test bus`, `test --demand streets`, `test --full` once at the end, `wasm`, typecheck; `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `big`, no worse than master in the same run; `node trainworld/checks/gates.mjs --change feature`.
Until the packs with the two arrays are published the figure diff is empty. With them, only lines on high hills or mountains move; stop if another does.

## Estimate
45 minutes, Astra: every call is settled above, and the street speed beside it is the pattern. In one update with landing 8: alone, a bus would be slower than a car on the same mountain road.

VERDICT: simplest
