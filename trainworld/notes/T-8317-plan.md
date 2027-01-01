# T-8317 plan: a bus goes as fast as its road

Planned 2026-12-31, 20:00, by reading and by a copy of the speed formulas; nothing built or played. Scripts and output:
`artifacts/trainworld/scratch/plan-bus/` (`places.py`, `variants.py`, `live.py`, each with its `.txt`). The design is
`artifacts/trainworld/scratch/busdesign/index.html`, rule A, Anita's yes 12-31.

**Two landings.** Landing 1 (small, for 0.6) takes the 94 km/h off ordinary streets. Landing 2 is the whole rule, after 0.6,
in the same release as coaches (T-8319). Landing 1 needs its own task id, so T-8317 stays open for landing 2.

**Differs from an earlier call.** On 12-26 (T-7866) she kept the 94 in hops over 20 km. Landing 1 ends it on ordinary
streets, which is what she called buggy on 12-31, and keeps it on motorways.

## Her question: can a bus do 94 on a normal street in a town?
**Yes, even in Manhattan.** `Pace::hop_time` gives every meter over 10 km from both of a hop's stops the open highway's
speed (85% of 110 = 93.5), and looks at neither the road nor the place. It needs two stops over 20 km apart. Lines on
automatic stops never get it. Under 10 km the place does count. Moving speed today, km/h, plain bus:

| Place (homes and jobs per km2) | Street: near a stop | 2 and 5 km | over 10 km | Motorway: near | 2 and 5 km | over 10 km |
|---|---|---|---|---|---|---|
| Midtown Manhattan (122,000) | 25 | 25 | **94** | 35 | 35 | **94** |
| Paris, Chatelet (64,000) | 25 | 25 | **94** | 35 | 35 | **94** |
| South Philadelphia (16,000) | 25 | 28 | **94** | 35 | 35 | **94** |
| Bayside, Queens (9,600) | 25 | 35 | **94** | 35 | 35 | **94** |
| Levittown, Long Island (4,300) | 27 | 47 | **94** | 50 | 50 | **94** |
| Southampton, Long Island (1,200) | 33 | 63 | **94** | 76 | 76 | **94** |
| Open country | 37 | 75 | **94** | 94 | 94 | 94 |

"Near" is within 500 m of a stop, or 2 km of the line's first or last. At exactly 10 km the speed is still the 2 and 5 km one.

**Real lines: 1 of 632.** 493N in the Belgrade game (59 km, 20 stops) runs 13.5 km at 94 on roads not marked as motorway,
in suburbs and open country. No scanned line does it in a dense town. 101 lines pass 50 km/h somewhere on a street, up to
75, all where there are under about 3,500 homes and jobs per km2. Four big saves were too slow to read and aren't counted.

# Landing 1: the place sets the speed on a street, however far the stops (0.6)

## 1. Model
**Invariant: over 10 km from both stops, a street runs at the same speed as it does 2 km from one. Only a marked motorway or
trunk road gives the open highway's 93.5.**
- One closure in `hop_time` changes: the middle stretch asks whether the step is a trunk road, and if not uses
  `main_bus_kmh_at`. Streets then top out at 25 in a dense center and 75 in open country.
- Simpler still is deleting the highway middle for every road. That slows marked motorways too: 45 km through New Jersey
  suburbs goes from 32.9 to 37.4 minutes. Her own New York to Philadelphia buses are that kind of line, and coaches aren't
  there yet to take them. So not before landing 2, which deletes the whole split.
- A 70 km/h top for all city buses isn't landing 1 either. It changes 43 of 632 lines, leaves a street at 70 in Manhattan,
  and slows motorway buses with no coach to switch to.
- Track rule rows: none added, removed or reworded.

## 2. What changes
- `sim/src/track/bus.rs`, `Pace::hop_time`: the middle stretch, and the doc comment above it.
- `docs/track-and-service.md`, 6.7 "Run": "road over 10 km from both of a hop's stops is on open highway at 110" becomes
  that only for a trunk road or motorway; on other roads it stays a main road.
- `wiki/buses.md` stays: it never mentions the far speed. No string changes, so nothing for the 15 languages but the changelog.
- Changelog, area `other`, fix, draft: "fixed buses reaching 94 km/h on ordinary streets when their stops are over 20 km apart".

## 3. Readers
| Thing | Readers on master | Effect |
|---|---|---|
| `hop_time` | `bus.rs:1789` (`run_profile`); tests `bus/tests.rs:101, 107, 116, 145, 167, 170, 185, 349` | same arguments |
| `run_profile` through `profile_cut` | `service/build.rs:721`; tests `bus/tests.rs:378-379` | new times on far hops |
| `CAR_OPEN_KMH` | `streets.rs` `bus_open_road_kmh`, `bus.rs` `hop_time`, `demand/kernel.rs:350`, `bus/tests.rs:344` | same value |

Not touched: `auto_time`, `speed_runs` (tags while drawing), `road_speeds` (the route tool), the Modes window, the demand car.

## Deletes
The open highway's speed on roads that aren't marked. The rest of the split goes in landing 2.

## 4. What the player will see
A line with stops over 20 km apart on ordinary streets takes longer. Nothing else moves. Trip minutes, two stops:

| | Dense center | Suburb (Southampton) | Open country |
|---|---|---|---|
| 30 km street | 55 to 73 | 30 to 33 | 26 to 28 |
| 45 km street | 65 to 109 | 40 to 48 | 36 to 40 |
| Marked motorway, any length | same | same | same |

Of the 632 lines one changes: 493N, 87 to 90 minutes. A line drawn before motorways were marked counts as street until redrawn.
Times are worked out at load, so there is nothing to convert. A slower line may need another bus at its next edit.

**Not asked for:** nothing.

## 5. Edit time, derived state, goals
No new work: the same five stretches per hop. Derived state: none. No goal names buses; Saves 1 (old lines keep running) holds.

## 6. Production files
- `trainworld/sim/src/track/bus.rs#hop_time`
- `trainworld/docs/track-and-service.md`
- `trainworld/changelog/next.json` (through `tools/changelog.py`)

Tests: `trainworld/sim/src/track/bus/tests.rs`.

## 7. Tests and done
No new test function. In `a_hop_is_the_cars_time_at_its_share_plus_the_stop`:
- **Changed result, approved by this plan:** 40 km of open country with no motorway, 73.7 to 67.1 km/h.
- Added: 40 km of dense street runs at the 25 floor all the way, and 40 km of marked motorway in open country keeps 93.5.

Every other expected result stays. Stop and report if another test fails that passes on master in the same run.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test bus` while working, `test --full` once at the end
- `node trainworld/checks/gates.mjs --change fix`

The orchestrator: held saves and riders in the same round as the other sim trees. Only far-stop bus lines may move.

## 8. Size
About 20 minutes to build and 10 to review (my guess; one closure and one test), plus its share of a landing round. Any builder.
If that round can't take it by about noon on January 1, leave it for after 0.6: one line in 632 isn't worth a late sim change.

# Landing 2: rule A whole (after 0.6, with coaches)

**Invariant: a bus's moving speed comes from the road, the place and its own top speed. Stops only add their seconds.**

| Road | Plain | BRT |
|---|---|---|
| Street | the larger of 25 and 50 x openness | 35 and 50 x openness |
| Motorway or trunk road | the larger of 35 and 110 x openness | 49 and 110 x openness |
| Busway | 60, or 93.5 x openness if higher, as today | same |

Every row stops at the bus's top speed: 70 for both sizes there are. Openness is `streets::openness`, 0 in a dense center and 1
in open country. So that other kinds fit: the top speed is one figure on `bus::BusSize`, which `Pace` is given as it is given BRT.

**Changes:** `streets.rs` (one speed function for the three roads), `bus.rs` (`Pace`, `hop_time` becomes the drive plus the
stop, `speed_runs`, `road_speeds`), `service/build.rs` and `wasm/bus.rs` (pass the size), `app_tables.rs` `bus_figures`, `effective_table.rs`.

**Deletes:** `BUS_SHARE`, `bus_kmh`, `bus_kmh_at`, `bus_fast_kmh`, `bus_trunk_kmh`, `bus_open_road_kmh` (its busway use moves to
`busway_kmh`), `car_main_kmh`, `main_bus_kmh_at`, `CAR_LOCAL_M`, `CAR_END_M`, `BUS_STOP_LOCAL_M`, `CAR_TRUNK_KMH`, and `hop_time`'s line ends.

**What follows from it, each to be settled in that landing's own plan:**
- **BRT's town gets smaller.** `brt_in_town` is where a plain bus is slower than BRT's 35. That moves from car streets under 41
  km/h to under 36, so lanes, their price, upkeep and the outline in the bus tool cover less (360 to 353 km on the 29 BRT lines scanned).
- **The route tool** weighs roads by `road_speeds`. Use the town figures (25, 35, 60): motorways keep their 1.4, busways pull
  harder (2.4, now 1.6), so a redrawn route can choose a busway it didn't before.
- **Speeds while drawing** become the true ones (`speed_runs` and the trip then share one function). The Speed view doesn't:
  `busLayer.ts` `runSpeed` colors each hop by its own average. The design's "same colors" is separate work.
- **Modes window:** bus 25 to 70, BRT 35 to 70, busway 60 to 70 (now 25 to 52, 35 to 52, 60). The hover "Bus speeds are for
  towns. Buses go faster in the countryside." is then wrong and goes, from 15 languages too. No new text for it.
- **Track panel:** a busway's range is 60 to 70 (now 60 to 94). **Wiki:** buses, brt. **Docs:** 6.7 Run, Busways, Money.
- **Expected results:** the speed tests in `bus/tests.rs`, `streets/tests.rs` and `wasm/bus_tests.rs` (548, 797, 812, 1223, 1291), and
  `trackSpecs.ts` written again. `effectiveTable.ts` should come out the same (its home street is at the 25 floor).

**Existing games**, 632 lines, door to door:

| | over 5% slower | over 5% faster | worst |
|---|---|---|---|
| Rule A against master | 19 (17 in Belgrade) | 55 | 83 to 103 min |
| Rule A against the released 0.5.2.1 | 3 | 75 | 13% |
| Streets up to 60 out of town, against master | 3 | 210 | 12% |

- Most of the loss is speed that 0.6 itself adds (T-7866, 500 m of local streets round a stop in place of 2 km). The worst line,
  581N, is 100 minutes in the released game, 83 in 0.6 and 103 under rule A.
- **No fix on load for Belgrade's motorways.** The marks come from the map tiles along the route, and a load doesn't fetch them.
  Redrawing marks them. Keeping the old speeds for unmarked lines would be a second model beside the new one.
- Streets up to 60 would spare all but 3 lines but speeds up 210. I'd keep her 50.

**Size:** 90 to 120 minutes to build (my guess; T-5565, the last bus speed change, was 340 lines with articulated buses in it), then
riders and money on the Belgrade and Sao Paulo saves. Opus: BRT's money and the route tool need judgement.

VERDICT: simplest
