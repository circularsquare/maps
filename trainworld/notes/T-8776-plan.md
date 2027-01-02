# T-7723 prep: one place for how fast a car drives at each end of a trip

Planned 2027-01-02 against master a98e3818c, by reading; nothing built or run. Landing 5 of `bus-update-plan.md`. **No figure changes, to the bit.** The hills themselves come in a later landing, which then adds one field and edits one function.

## Model
**Invariant: how fast a car drives at one end of a trip is worked out by one function, from the zones, and carried as one named value.**

- New `DriveEnd { local, main }` in `demand/kernel.rs`: minutes a km on local streets and on main roads at one end. It replaces the bare pair of numbers that seven files pass round.
- `Params::drive_end(z, i)` gives it for zone `i`, `Params::drive_ends(z)` for every zone. Both go through `place_min_per_km`, which keeps the formula and returns a `DriveEnd`. Outside every zone (a station on empty land) and for a plain density (the examples table, two tests) callers use `place_min_per_km` itself, as today.
- `drive_min_f`, `drive_min` and `local_drive` take two `DriveEnd`s.
- **Why a named value and not only a function:** the hills landing needs a third figure per end, for the highway in the middle. With a pair, that changes every signature and every `.0` and `.1` again. With a name it is one more field: `hill`, 1 on flat ground, multiplying the middle. The middle stays `(main - 2k) * 60 / road_open_kmh` here, so nothing rounds differently now, and times exactly 1 won't later either.
- The fast path in `kernel/mode.rs` writes the same formula for 8 trips at once. It stays a twin: it reads the two fields where it read the pair, and its comment already names `drive_min_f`.
- Simpler: leaving the copies and adding the hills to each. That is eleven places to get right in a landing that also changes every rider figure.
- Track rule rows: 0 added, 0 removed. Demand rows: none changed; M75 and M76 name `drive_min_f` and `place_min_per_km`, which stay.

## Readers (grep on master a98e3818c; owner `demand/kernel.rs`)

| What they do today | Where | After |
|---|---|---|
| The formula and the drive | kernel.rs:610, 620, 626 | owner |
| Every zone's pair from `density()` | kernel.rs:909 (`NoRail`), cross.rs:219, everyday.rs:1419 | `drive_ends` |
| One zone's, from `zone_density` | trip.rs:212, 730 (two each); travel_time.rs:135, 142 | `drive_end` |
| One zone's, from a density list at hand | everyday.rs:987 (two); kernel/mode.rs:362; kernel/subzones.rs:246 | `drive_ends` once before the loop, read by zone |
| A group's zone, averaged over sites | intercity/build.rs:697, 708 (`zone_streets`) | `drive_ends` of the group; the mean per field |
| A plain density | kernel/effective_table.rs:79, 92; intercity/tests.rs:3047; kernel/tests.rs:3140, 3153 | `place_min_per_km` |
| Calls with the pair | kernel.rs:938; cross.rs:301; everyday.rs:719; intercity/costs.rs:114, 122; kernel/mode.rs:470, 1009-1014; kernel/subzones.rs:289; intercity/tests.rs:3058 | `DriveEnd` |
| Fields that hold it | kernel.rs `NoRail::place`, cross.rs `place`, everyday.rs `wplace`, intercity.rs:986 `Streets` | `DriveEnd` |
| A script outside the crate | checks/ceiling/t1056_ceiling.rs:143, 162, 173, 187 | `drive_ends`, by reading: no build compiles it |

Not touched: `intercity/costs.rs:85` `drive_min` and `routed_car` (long trips, their own rule); `track/streets.rs` (the bus side, landings 6 and 7).

## Deletes
- The four `density().iter().map(place_min_per_km)` copies and the per-zone ones in the table above.
- `trip.rs` `zone_density`, a second copy of `Zones::density`'s formula. It becomes `Zones::density_at` beside `density`, which maps over it; `drive_end` is its reader.

## What the player will see
Nothing. No string, no changelog item, no doc rule. **Not asked for:** nothing.

## Edit time and derived state
No new scan. `everyday.rs`'s pair loop works each end's figures out per pair today and will read them from a list made once, so it does slightly less. Memory: the lists keep their size (two `f32` a zone). Derived state: none new. Goals: none further away.

## Production files
- `trainworld/sim/src/track/streets/tests.rs#the_car_speed_is_demands` (reads `.0` today, becomes `.local`; found by the plan check). `Zones::density()` goes too if no caller is left.
- `trainworld/sim/src/demand/kernel.rs#DriveEnd#drive_end#drive_ends#place_min_per_km#drive_min#drive_min_f#NoRail` (the first three new), `trainworld/sim/src/demand/kernel/mode.rs#mode_choice_with`, `trainworld/sim/src/demand/kernel/subzones.rs#access_options`, `trainworld/sim/src/demand/kernel/effective_table.rs#render_ts`
- `trainworld/sim/src/demand/kernel/gravity.rs#density#density_at` (`density_at` new), `trainworld/sim/src/demand/trip.rs#*`, `trainworld/sim/src/demand/travel_time.rs#travel_drives`, `trainworld/sim/src/demand/everyday.rs#EverydayApi`, `trainworld/sim/src/demand/cross.rs#*`
- `trainworld/sim/src/demand/intercity.rs#Streets`, `trainworld/sim/src/demand/intercity/build.rs#zone_streets`, `trainworld/sim/src/demand/intercity/costs.rs#local_drive`, `trainworld/checks/ceiling/t1056_ceiling.rs#*`
- Tests: `trainworld/sim/src/demand/kernel/tests.rs`, `trainworld/sim/src/demand/intercity/tests.rs`

**Open tree:** `next185`, tonight's landing round, splits `everyday.rs`. There `wplace` and the line that fills it are in the new `trainworld/sim/src/demand/everyday/opening.rs` (`EverydayPack`), and two lines move in `everyday.rs`. Whichever lands second edits those four lines again. T-8607 and T-8769 share no file with this.

## Tests and done
No new test and **no changed expected result**. The tests that show it: `long_drive_slow_only_near_its_ends`, `access_and_drive_costs`, the effective time table (`effectiveTable.ts` must come out the same, unwritten), and every demand test. Stop and report if one fails that passes on master in the same run.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand drive` while working, `test --full` once at the end
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check` (all three builds)
- `node trainworld/checks/gates.mjs --change refactor`

The landing's figure diff must be empty, riders and money, on both players' saves.

## Estimate
50 minutes, Claude Sonnet: a listed rename with a clear pass or fail.

VERDICT: simplest
