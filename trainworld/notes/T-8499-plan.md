# T-8499 plan: boarding a cable car costs 1 minute, getting off 1

**Call made mid-build, 12-30 20:39 (orchestrator, to t8499):** Good. Finish the verification now, no waiting for a review: a_cabin_every_twelve_seconds, a_train_trip_pays_its_way_in_and_out and the other kernel and trip filters in one call, on the final code (your last build began before the final cleanup), then typecheck and gates. No full suite, the landing runs it. Don't change code unless one of these fails for a reason of yours; a reviewer reads the tree meanwhile. Report with Fate done if all pass.

Written 2026-12-30 by reading master 646992f25. Nothing was built or run. Paths are from `trainworld/`.
[R] = read in the code, [C] = counted, [H] = worked out by hand, [G] = guessed, check it first.

Settled by Anita, 12-30: getting on a cable car costs riders 1 minute and getting off 1 (today 0 and 0). A trip's first boarding and last getting off, as for trains (2 and 2).
Street tram stops, buses and ferries stay at 0.

## Rule
**What a trip pays at its two ends goes by the mode boarded first and the mode left last, read from one function: train and tram 2 and 2, cable car 1 and 1, bus and ferry 0. A tram stop on the street is 0.**

## Today
- The figures are `Params.train_in_min` and `train_out_min`, 2.0 each (`sim/src/demand/kernel.rs`, the defaults). [R]
- `service_graph` (`kernel/search.rs`) decides who pays: `stairs_line(l) && pays_ends(k)`, so a train or tram line, but not at a street stop. It writes the minutes per route node into
  `Graph::rn_in` and `rn_out`. Both stay empty where nobody pays. [R]
- `trip_ends` averages them over the departures riders take, and `DestSearch::run_by` adds them to each station pair's cost after the route search. So they change whether people ride and which
  stations they use. They don't change the pick between two lines from one station, for trains today as well. [R]
- `board_cost`, `planned_board_cost` and `change_f` hold only the wait and the change. They stay as they are. [R]
- The app keeps no copy of the 2 minutes. It gets them in each trip leg (`Leg.ends` -> `endsPerceived` in `app/src/game/trip.ts`). [R]
- The network sent to the workers already says which lines are cable cars (`LineKind::Cable`, code 4). Nothing new is sent. [R]

## Change
1. `sim/src/demand/kernel.rs`: `Params` gets `cable_in_min: 1.0` and `cable_out_min: 1.0` beside the train's two (plain fields, so the wiki markers can read them), and both names in `set_extra`. New
   `Params::ends_min(kind: LineKind) -> (f32, f32)`, a `match` with every mode named and no `_`, so a new mode doesn't compile until someone gives it a figure. This function is the one owner.
2. `sim/src/demand/network.rs`: `Network::kind(l)` (the stored kind, Train where the list is empty), used by `bus_line` too. `pays_ends` and `stairs_line` go.
3. `sim/src/demand/kernel/search.rs`:
   - `service_graph` fills `rn_in` and `rn_out` from `if net.street_stop(k) { (0.0, 0.0) } else { p.ends_min(net.kind(l)) }`, and leaves both empty when every value is 0.
   - `even_classes`, the only other reader of `stairs_line`, asks for Train or Tram itself. Its answer doesn't change.
4. Comments that say only trains and trams pay: `Params`, `Graph::rn_in`, `Leg.ends` (`sim/src/demand/trip.rs`), `endsPerceived` (`app/src/game/trip.ts`).

## Cases settled
**Changes: keep the 2 minutes.** The fixed part, outside a station building; the walk and wait come on top, and are not affected:

| Change | Costs today and after | Getting off and on again would cost | |
|---|---|---|---|
| train to train | 2 | 2 + 2 = 4 | as now |
| cable car to train, or back | 2 | 1 + 2 = 3 | 1 cheaper |
| cable car to cable car | 2 | 1 + 1 = 2 | the same |

So a cable car to train change does come out cheaper than getting off and on again, by 1 minute. I keep it: a train to train change is already 2 cheaper, and raising only this one to 3 would make it worse than changing
between two trains. No change costs more than getting off and on. In a station building the fixed part is halved and across an island platform it is 0, as for every mode. [R]
A whole trip by train then cable car goes from 2 + 2 + 0 = 4 to 2 + 2 + 1 = 5 fixed minutes.

- **Planned trips between cities**: same graph code, same table, so they pay it too. The planned wait never matters at a cable car: half of 12 s is far under its 5 minute floor. [R]
- **Commutes, everyday trips and the market** all build their graph through `service_graph`. No second place to change. [R]
- **Ferry fans** ride boats only and pay nothing at the ends, as now. [R]
- **Travel time tool**: no change. It shows real minutes (`station_minutes`: waits, rides, walks) and leaves out a train's 2 + 2 today as well. The rule that drops trips slower than walking reads the same real minutes. [R]
- **Trip details**: Effective time picks it up by itself, as the "boarding" term in its hover (2 for a cable car trip, 3 for cable car plus train). Real minutes there don't change. [R]
- **Help, "Boarding/disembarking train: 2 minutes each"**: stays. It is under "Train trip effective time" and still true; street trams and buses aren't listed there either. [R]
- **Caches**: nothing to do. The kept result's key holds a hash of the demand code with its WASM (`DEMAND_KEY`), so the new build solves again and shows the old result only as a stand-in meanwhile. `CACHE_FORMAT` stays 14, as the layout is the same.
  In memory, `SkimKey` already compares `rn_in` and `rn_out`, and `Service::same_layout` the line kinds. Saves don't hold the figure. [R]
- **A game without cable cars stays equal to the last digit**: each route node gets the same 2.0 or 0.0 through the same code after it, and the tables are empty in the same cases. No sum is reordered. [R]
- **Speed**: a network whose only paying lines are cable cars now fills two small tables and runs `trip_ends`, as every train network does. [R]
- **Stops and waypoints**: nobody boards at a waypoint, so nothing there.

## Size of the effect [H]
A 2 km hop at 21.6 km/h (6 m/s, 1 m/s2 up and down): 339 s, 5.7 minutes. A stop on the way adds 36 s. US fares, 5 minutes' walk at each end.

| Part | Perceived minutes |
|---|---|
| walks, 10 min x 1.5 | 15 |
| wait, half of 12 s | 0.1 |
| ride | 5.7 |
| fare, US$2.90 x 4.4 | 12.8 |
| **today** | **33.5** |
| **after** | **35.5 (+6%)** |

Against a car trip of 27 minutes (dense streets, free parking) the cable car's share of the two goes from 34% to 31%, 11% fewer riders. Against 42 minutes (paid parking) it goes from 66% to 62%, 6% fewer.
Walking the 2 km costs 39, and against that alone it is about 7% fewer. **So expect about 6-11% fewer riders on a short cable line**, and about 4-8% on a 6 km one, where 2 minutes are 4% of the trip.
Trips that also use a train lose less, since they gain only 1 minute.

## Tests
All in `sim/src/demand/kernel/tests.rs`. Budget row "Trip figures, sim": Rust tests only, no game run. The landing's figure comparison must show no difference at all: its saves are from before cable cars. [G]
- `common_test_params`: the cable's two set to 0 beside the train's, so other tests keep their figures.
- `a_train_trip_pays_its_way_in_and_out`, with cable 1.0 in and 1.5 out so a swap shows: cable alone +2.5; cable then train +1 +3; train then cable +2 +1.5; the real minutes the same; the legs still add up to the pair's cost.
  And on the all-train network, `rn_in`, `rn_out` and every cost are the same bits with the cable's figures at 0 and at 1.
- **Changed expected result, approved here**: `a_cabin_every_twelve_seconds` says a cabin trip costs the same as with no boarding cost. New: 2.0 more. Its ride, wait and crowding lines stay.
- No new standing check.

## Docs, wiki, strings, changelog
- `docs/demand-rules.md` M117: "First boarding and final disembarking each cost 2 minutes on trains and trams at all levels except street tram stops, 1 minute on cable cars, and zero on other modes." Source: Anita T-4041, T-8499.
  Code: `kernel.rs` `ends_min`. Check: both tests above. `docs/demand-runtime.md` only points to M117 and stays.
- `wiki/waiting-and-changing.md`, **Boarding**: "...trams included, at any level. A [[cable-cars|cable car]] costs {{sim/src/demand/kernel.rs:Params.cable_in_min|0}} and {{sim/src/demand/kernel.rs:Params.cable_out_min|0}}. A tram stop on the
  street costs nothing, and neither do buses and ferries. A change pays its own bother instead." Add `sim/src/demand/kernel.rs` `ends_min` to its code line.
- `wiki/cable-cars.md`, **Riders**: "Boarding and disembarking cost no extra minutes, unlike a train" becomes "Boarding costs {{sim/src/demand/kernel.rs:Params.cable_in_min|0}} minute and disembarking {{sim/src/demand/kernel.rs:Params.cable_out_min|0}}, less than a
  train", the link kept. Add `ends_min` to its code line too. Then `tools/wiki_build.py` for `read/`.
- In-game strings: none added or changed. The translators' note for `trip.stairs` ("boarding") in `app/src/i18n/context.json` gets "a train, tram or cable car"; translations keep.
- Changelog: none. Cable cars are in `changelog/next.json` only, and in none of the released version files. [C]

## Overlaps
T-8205 (riders' side reads stored modes; open, waiting on two others) names `network.rs`, `demand/trip.rs` and `kernel/tests.rs` whole, so the two shouldn't be built at once. No other T-82xx to T-84xx plan of an open task names these sim files. [C]

## Size
One small landing: about 30 lines of Rust, two tests, one doc row, two wiki pages. A Sonnet builder can do it.

## Production files
- `trainworld/sim/src/demand/kernel.rs#Params`
- `trainworld/sim/src/demand/kernel.rs#ends_min`
- `trainworld/sim/src/demand/kernel.rs#set_extra`
- `trainworld/sim/src/demand/network.rs#kind`
- `trainworld/sim/src/demand/network.rs#bus_line`
- `trainworld/sim/src/demand/network.rs#stairs_line`
- `trainworld/sim/src/demand/network.rs#pays_ends`
- `trainworld/sim/src/demand/kernel/search.rs#Graph`
- `trainworld/sim/src/demand/kernel/search.rs#service_graph`
- `trainworld/sim/src/demand/kernel/search.rs#even_classes`
- `trainworld/sim/src/demand/trip.rs#Leg`
- `trainworld/app/src/game/trip.ts#TripLeg`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/demand-rules.md`
- `trainworld/wiki/waiting-and-changing.md`
- `trainworld/wiki/cable-cars.md`
