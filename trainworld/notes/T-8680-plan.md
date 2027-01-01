# T-8680 plan: riders who board don't pay a stop's extra time

Plan, 2027-01-01, against master 376676587. [M] = counted today with a script, [R] = read in the code, [E] = estimate. Builds before T-8684. Revised after T-8680-check.md.
**Worth building:** it ends a real double count (notes/T-8676.md), reuses a mechanism the search already has, and moves ordinary saves by almost nothing.
## Rule
**The time a train stands at a stop beyond its type's normal stop is paid only by the riders who stay aboard.**
New row M211 in `docs/demand-rules.md`, after M118. The normal stop stays in everyone's ride, as today.
## Who pays what
| Rider | Today | After |
|---|---|---|
| Stays aboard | the whole stop | the same |
| Boards there, a first boarding or a change | wait + the whole stop | wait + the normal stop (25 to 90 s by rail type) |
| Gets off there | nothing (the ride ends on arrival) | the same |
| Changes to the same line's other direction | wait + the whole stop | as any boarding: wait + the normal stop |
| First and last stop of a run; a circle's stand (`onS`) | nothing (`clockDemand.ts` sends 0); riding through only | the same |
- Extra = stop time minus the type's `dwellS` (app/src/game/trackSpecs.ts), never below 0; per stop, direction and demand period. It covers stop times set in Exact and waits for a faster train at a station.
- **The normal stop stays in the figures** because demand was fitted with it in. Taking it out too would cut 25 to 90 s from every rail boarding in the world.
- **Crowding**: the extra counts at the crowded rate for riders aboard, as today; boarders don't pay that either. Riders aboard per stretch, left behind and train size are unchanged.
- **Account**: fares go by distance and running costs by trains, so money moves only with riders. Rider-minutes (`pax_min`) drop the boarders' extra.
- **Trip panel**: the ride minutes of a leg start from the normal stop where it boards. Same words.
- **Travel time map**: the same ride, through `walk_column_in`. **Buses, boats, cable cars**: no extra is sent, so unchanged; stop times are set on rail and tram lines only.
## How much existing saves move [M]
`artifacts/trainworld/scratch/plan-timed/count.mjs`, rail and tram lines, one weekday. Measured against each run's own shortest stop, not the type's, so slightly high or low per line.

| | Lines | Stops (x direction x period) with extra time | Over 1 min | Mean extra a stop, by trains |
|---|---|---|---|---|
| Typical save | 49 | 710 of 5,418 | 16 | 0.9 s |
| Big save | 326 | 6,762 of 55,242 | 827 | 3.2 s |

Neither has a line on Exact, so all of it is waiting for other trains. Trips move about +0.02% (typical) and +0.1% (big) [E]: two boardings save 2 to 6 s, and 10 counted minutes cost 8% of trips in T-8676.
Well under 1%. The landing's figure diff is the real measure. Single stations with a 3 minute wait (177 on the big save) gain a few percent of their boarders.
## What changes
1. `clockDemand.ts` sends one number per rail or tram line, its type's normal stop. `packService` already has every stop's time (`dwellS`, both directions and one-way pairs), so it works out the extra where it adds up `times`,
   into one optional array per period and route node (a line's stop in one direction), laid out as `gaps` (T-4514), absent when all 0. `times` stay the trains' real ones: capacity and delays read them.
2. It follows `gaps` everywhere: protocol, clusters, worker net, cache key, `period_net`, the same-period test, `SkimKey`, `mem.rs`. Miss one and a kept table is reused wrongly.
   **Empty means 0 here, but 1 for `gaps` and `span`**: `rows_same` (service.rs), `perPeriodNode` (demandClusters.ts) and `viewDiff` (demandView.ts) all fill in 1, so each takes the fill value. `demandCache.ts` hashes the line's normal stop (`allNamed` insists).
3. Search: `set_crowding` and `service_graph` leave the extra out of the ride edge and keep it per route node in counted minutes; `Search::new` adds it to `RnStep.stay`, which stop charges use (staying aboard costs more than boarding).
   `board_order` runs when any stay is above 0, not only for `per_stop > 0`. Check the index: the stop charge in `stay` belongs to the previous route node (`call_charge(x.prev)`), the extra to the one being ridden from.
4. Not through a negative `rn_left`: past half the gap it would settle stations out of order.
5. Real minutes: `walk_column_in`, `pax_min` in the two `assign.rs`, and `trip.rs`, which adds up a ride twice: its real minutes drop the extra on the first stretch only,
   and its counted minutes, read from the ride edge that no longer holds the extra, add it back on every stretch after the first. One helper gives both, so the panel's two figures can't part.
6. `even_classes` (M122) keeps comparing physical rides, so which lines pool doesn't change.

**Cost** [E]: one more queue entry for each route node with an extra: 12% of them on the big save, so up to about 2% more search work there, and nothing on a save without waits. 4 bytes a route node and period: 0.25 MB on the big save.
If the count is over 2%, send 0 for an extra under 15 s (4,354 of the big save's 6,762).
## What a player sees
- **Before:** the Express at Beverley Road stopping 11:10 to wait for the Local: changers wait 10.4 and then ride 14.3. 63,250 trips a day fall to 58,057.
- **After:** they wait 10.4 and ride about 3.7. Riders already on the Express still pay the 10.6 extra minutes, so some of the loss stays. T-8684 then cuts the 10.4.
- No strings. Changelog: "Riders who board at a long stop no longer have the stop's extra time added to their trip."
- Wiki, `waiting-and-changing.md`, one sentence: "When a train stops for longer than usual, only the people staying on it lose that time."
## What could go wrong
- **A kept table ignoring the extra** (item 2): the test changes only a stop time and expects new figures.
- **Stop charges and extra time together**: both sit in `stay`; test with a positive and a negative stop charge.
- **Long stops become cheap** for a line where nearly everyone boards at that stop. That is right: those riders don't lose the time.
## Tests
- New, `kernel/tests.rs`: one line A-B-C-D, 10 minutes extra at B. A to D is 10 minutes longer, B to D and A to B unchanged; the same against a brute force over all routes, with a second line to change from at B and with stop charges.
- Extend `api/tests.rs` beside the `gaps` one: wrong length refused, all 0 the same to the bit as absent, only the changed period solved again.
- Trip explorer: A to D through B shows 10 minutes more in real and counted minutes, B to D in neither.
- App: `packService` with a 60 s type and a 70 s stop sends 10, in both directions and for a one-way pair.
- No expected result changes foreseen; any that moves is listed. `agent_cargo.py test --full`, one game run of T-8676's network, `edit-work.mjs` typical then big.
## Old saves
No save change and no level. Trips are worked out again on load as after any update.
## Done when
T-8676's case gives a ride of 3.6 to 3.8 after the change with the 11:10 stop, the typical save's trips move under 1%, and the big save's search work is at most 2% up.

**Estimate:** 150 minutes, a third of it tests.

## Production files
trainworld/app/src/workers/clockDemand.ts
trainworld/app/src/workers/demandPack.ts
trainworld/app/src/workers/demandProtocol.ts
trainworld/app/src/workers/demandClusters.ts
trainworld/app/src/workers/demandWorkerNet.ts
trainworld/app/src/workers/demandWorkerTools.ts
trainworld/app/src/workers/demandCache.ts
trainworld/app/src/workers/demandView.ts
trainworld/app/src/workers/demandClientCores.ts
trainworld/app/src/workers/protocolDemand.ts
trainworld/sim/src/demand/api/service.rs
trainworld/sim/src/demand/api/pass.rs
trainworld/sim/src/demand/network.rs
trainworld/sim/src/demand/mem.rs
trainworld/sim/src/demand/trip.rs
trainworld/sim/src/demand/kernel/search.rs
trainworld/sim/src/demand/kernel/stop_fares.rs
trainworld/sim/src/demand/kernel/assign.rs
trainworld/sim/src/demand/everyday/assign.rs
trainworld/docs/demand-rules.md
trainworld/docs/demand-runtime.md
trainworld/wiki/waiting-and-changing.md
trainworld/changelog/next.json
