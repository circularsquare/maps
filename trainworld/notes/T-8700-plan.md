# T-8700 plan: trips home look at trains going home
Plan, 2027-01-01, by reading only, corrected after Neon's check (`T-8700-check1.md`). [R] = read in the code, [E] = estimate. For after 0.6, after T-8687 and T-8684. **Two landings: trips inside a city, then trips between zones.** No goal is made less true.
## Rule
**In each period, commuters choose transit by the trip most of them make then: the trip home from 10 to 24, the trip to work at other hours.**
Row M41b in `docs/demand-rules.md`, in those words, beside T-8687's M41 and M41a; the first landing adds "inside a zone", the second takes it out and adds outings between zones, by their own purpose's shares.
## What is wrong today [R]
- In every period `mode_choice` weighs transit on the way from home to work, and the trips home are that answer turned round (`api/pass.rs` `pass`). In the evening peak 58% of trips home start and 6% of trips to work, all chosen on trains toward work. So **crowding on trains home puts nobody off choosing them**; only the last step, which turns away riders who can't fit, holds them back. Exact lines with evening trains one way only are the same fault at its extreme.
- 50% of commute trips are chosen on the wrong direction. With the rule, 15%: to work 12 + 6 + 4%, home 2 + 6%.
## First landing: inside a city
One choice, in the busier direction. Choosing both ways would be exact and would double the longest step.
1. `purpose.rs`: `homeward(purpose, q)`, true where the period's share home is over its share out.
2. **`mode_choice`**: in a homeward period its three reads of `Skims` take the cost from the work station to the home station straight from the same table, **no copy**: `ExpRows::ensure`, the walking rule's row, and `walk_max`, which needs its twin by destination (`walk_max_to`, 2 bytes a station, filled beside it in `search.rs`). The home stations are already searched to (`egress_stations`). `ensure` then reads down a column, which is slower per number; if the gate shows it, read each station's column once for all its distance bands, still no copy.
3. **Turning back**: in `pass`, after the bubbles' table is taken (`compact_od`, home by work), a homeward period's trips and boat trips are turned round and the two shares swapped, so assignment, `route_all` and `both_ways` run unchanged. **Boats**: `CommuteFans::of` and `via` stay as they are, since `route_all` needs them; `mode_choice` gets a second list by the other end, and reads `via`, `cost` and `col` (for `row`) turned. `cap_in` needs nothing.
4. **Trip panel**, after the gate: `trip.rs` gives the choice its two ends swapped, so `in_zone_choice`, `cheapest` and `quickest_min` need no change, and searches to the home's stations, drives included. Pairs stay home first in the answer, with one new number, homeward. Swapping routes alone would hang the home's walk or drive on the work station, so one helper in `trip.ts` says which end comes first, and `TripInspector.tsx` and the map's dashed lines (`tripView.ts`) use it: the walk from work first, the walk or drive home last.
## Gate, after steps 1-3
Before and after on **both** saves, `agent_cargo.py figures --player typical` and `big` with `--app-order` (the order that turns riders away), plus a new `--periods FILE` in `demand_mem.rs`, since `--lines` has only day totals: per period and line riders, crowding, riders turned away, fares. Also the peak heap and solve time it prints already. Send all of it, then:
- **Go on** if the loss is the crowding of the trains people ride home on: those lines lose, lines with room stay within 1%. Over 1% of evening riders on a crowded line is fine.
- **Stop, numbers to the orchestrator first**: over 3% of evening riders on any line, over 1% of a save's fares, peak heap up over 1%, or solve time up over 3%. Morning and night must not move at all.
## Second landing: between zones (about 2.5 hours [E])
- `intercity/pass.rs` already chooses from work to home for a work zone outside the window, in every period (`c_swapped`, `e_swapped`). A homeward period does so whenever the home zone is in the window. With both in it, trips to work must then go on their own trains, so `touched` adds the work end's stations (`access_cw`, `access_ew`). Proof: in homeward periods a pair has the same trips inside and outside the window.
- `intercity/market_trip.rs` searches and spreads only from home to far; homeward pairs need the home's stations in `want` and their columns, by purpose. The same gate with `--market`, which runs only without `--app-order`, so turned-away riders are then read from one game run. Start it with `--files`: those two, `intercity/tests.rs`, `MarketTrip.tsx`, `demand-rules.md`, `next.json`.
## What changes, and what stays wrong
Crowded trains home lose some riders to cars. Evening trains outbound only carry people home; inbound only carry none. Trips to work in homeward periods (40% of midday's commutes, 9% of the evening peak's, 20% of the evening's) are the ones counted without a train if only trains home run.
**Shared with T-8687**: `pass`, `ExpRows::ensure`, `CommuteFans::new` and the Trip panel's choice. Its test of two stations is the same both ways round. T-8684 changes `pass.rs`, `search.rs`, `trip.rs`.
## Strings
New, above a commute's routes from 10 to 24: `tripInspector.wayHome` "Trip home". Two gain a drive: `tripInspector.walkFrom` "Walk from {station}" -> "{ride, select, true {Drive from {station}} other {Walk from {station}}}"; `tripView.egress` "Walk {distance} from {name}, {time}" -> the same with "Drive {distance} from {name}, {time}". Changelog: "from 10:00 to midnight, commuters choose transit by the trains that take them home". Wiki: one sentence under Commutes.
## Proof and time
`api/tests.rs`: evening trains outbound only carry the trips home, inbound only none; equal costs both ways give the same figures within rounding; crowding the trains home lowers evening trips, crowding the others doesn't; a boat; a drive to the station. Changed expected results listed, old and new. `test --full`, typecheck, one game run with the Trip panel, `edit-work.mjs` typical then big.
First landing about 5.5 hours [E]: steps 1-3 with tests 120 minutes, gate 60, Trip panel 100, docs and game run 50.
## Production files
trainworld/sim/src/demand/purpose.rs
trainworld/sim/src/demand/api.rs
trainworld/sim/src/demand/api/pass.rs
trainworld/sim/src/demand/api/tests.rs
trainworld/sim/src/demand/kernel/search.rs
trainworld/sim/src/demand/kernel/mode.rs
trainworld/sim/src/demand/kernel/fans.rs
trainworld/sim/src/demand/trip.rs
trainworld/sim/src/bin/demand_mem.rs
trainworld/app/src/game/trip.ts
trainworld/app/src/workers/demandProtocol.ts
trainworld/app/src/map/tripView.ts
trainworld/app/src/ui/inspector/TripInspector.tsx
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/en.json
trainworld/docs/demand-rules.md
trainworld/docs/demand-runtime.md
trainworld/docs/demand-views.md
trainworld/wiki/who-travels.md
trainworld/wiki/read/who-travels.md
trainworld/changelog/next.json
