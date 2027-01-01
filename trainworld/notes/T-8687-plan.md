# T-8687 plan: a commuter needs a way home

Plan, 2027-01-01, on master cac4eb52f. [M] = counted today, [R] = read in the code, [E] = estimate. From `notes/T-8677.md`; checked by Neon twice (`T-8687-check1.md`, `T-8687-check.md`) and corrected. **Two landings**, about 60 and 110 minutes (Steps). No goal is made less true.
## Rule
**Commuters take transit only between stations they can ride between in both directions at some time of the day.**
Row M41 in `docs/demand-rules.md`, new wording (28 words): "Commuters, and people on outings to another zone, take transit only between stations they can ride between both ways that day, and go home between the same two." Its second half today ("on other outings the way out and the way home are chosen separately") is true only inside a zone; that moves to its own row, M41a.
**This is the smaller rule.** It asks for a way back at any time of day. The strict one, a way back at the hour people go home, would change ordinary networks a lot (below).
## How it works today [R]
- Each period is calculated alone. In it, every pair of home and work station gets its commuters for both halves at once: the period's share to work plus its share home (`api/pass.rs` `pass`). Transit's share is chosen once, on the route from home to work in that period (`kernel/mode.rs`).
- The trips home are that table turned round and put on the trains going back. If no route goes back, nobody rides, but they are already counted as transit trips. That is the 30,178 of 159,628.
- Commutes and outings between zones do the same (`intercity/pass.rs`).
- Errands, school and other outings inside a zone choose each way by itself (`everyday.rs`, the loop over `direction`), so none is counted without a ride. Longer trips choose each way as a trip of its own.
- So morning and evening are never joined. A line with no evening trains loses only the evening's trips, as it should.
## What counts as "can't ride home"
**No way at all**, over the whole day: no train, bus, boat or walk between stops joins the work station back to the home station in any period. A much worse way home still counts: the trip home is not priced today, and pricing it would move every line with uneven times.
## Which trips
Commutes, inside a zone and between zones, and outings between zones, because these take the way home for granted. Outings inside a zone stay as they are.
## What those riders do instead
What anyone without that station pair does: use another station near home or work that works both ways, else drive or walk. Nobody stays home who didn't before.
In the test, commuters who rode to Downtown in the morning go too, not only the trips home: line riders 129,450 to about 99,000, transit trips 159,628 to about the same [E]. Two other rows lose only trips that had no ride: 50,953 to about 50,251, and 186,284 to about 179,638 [E].
## How: one number per station
If A reaches B, then B reaches A exactly when both are in the same group of stations that can all reach each other. Such groups come from one pass over the network (strongly connected components), with no search per pair.
1. **Groups** (`demand/way_back.rs`, new): one graph for the whole day, from the same stations, lines and walks as a calculation, but with its own joins, since `service_graph`'s would count rides nobody can take. A stop on a line stands for "arrived here by train":
   - **Boarding** joins a station to the line's *next* stop, only in a period when the line has trains and the share of riders there is over 0 (`rn_tph > 0`). So nobody boards and leaves at one stop.
   - **A walk before the first train** (M111) joins a station to that same next stop, for each station within a walk.
   - **Leaving**, where the stop allows it, joins the arrival to its station and to those within a walk. There is no join from station to station, so a walk alone is never a ride.
   - Trains that carry on join the last stop to the next line's first. Walks (150 m at bus stops, separated stations, complexes) come from `service_graph`'s own list, moved to a function both use.

   **Merged stations**: `way_back` calls `Service::build` with the calculation's own two distances (`station_merge_m`, `bus_merge_m`), so it works on the same merged stations, and hands each station of the save the number of the one it was merged into. Each calculation's own `Service::build` turns the list back by `st_map`, as `demand_ups` does; where a city's part merges stations with different numbers, the smallest number wins, so a doubt never takes riders away.

   The numbers are 0 for the largest group of each connected part, then 1, 2 and so on. Where all are 0, the list is empty and nothing below runs.
2. **Made once for the whole network**, in the demand worker, before `splitClusters`: a function on the network (`wayBack`), kept with it, called by `prepareJob` and by `setupAuxCity`, which cuts its own view for the Trip panel. It calls a new WASM function that takes longitude and latitude as `set_network_ll` does. The list joins `SLICED` and `optParts` in `demandClusters.ts`, so each city's part gets its piece and the three keys (`sig`, `psig`, `shape`) include it. **A piece with one number throughout is left out**, whatever the number (`slicedOf` leaves out only all 0 today), so it equals having none. Beside `clusterView` would be too late: the keys are made in `splitClusters`, and `reachView` cuts from the whole network. On a city's own part it would be wrong: a one way loop that leaves the 30 km reach looks there like a line with no way back.
3. **Choice**: a pair in two groups weighs nothing. One function, called in `ExpRows::ensure`, `CommuteFans::new` (boats), the shared logsum for commutes and outings between zones, and, for the Trip panel, `in_zone_choice`, `cheapest` and `quickest_min` (answers below). `in_zone_choice` also serves outings inside a zone, so `ChoiceIn` takes the list as an option that `everyday.rs` leaves empty.
4. **What is kept between edits**: the list is part of `same_layout`, so a changed list calculates all five periods again. `viewDiff` compares it as it does `complex`, by who is grouped with whom, so an edit elsewhere that only renumbers groups changes nothing.
## Cost
- **Ordinary network** [R]: one more graph of the whole network per worker and network, where a calculation already builds five per population, and one walk over it. On the big save that is 12,396 rail route nodes, a few hundredths of a second [E] against a calculation of minutes. Figures stay the same to the bit.
- **With two groups or more**: one comparison per station pair where the code already takes an exponent, under 1% [E]; 4 bytes a station.
- **Edits**: the groups are worked out again for each changed network. The result is usually the empty list again, so the quick local calculation stays.
## Ordinary networks that would lose riders
Counted [M] with a script that follows the rule above, walks and boarding only included (`artifacts/trainworld/scratch/plan8687/groups.py`; no trips calculated; right on seven tiny networks with known answers, `tiny.py`). Stations within 100 m are one, as in a calculation.

| Save | Lines | Stations | Line stops with a limit, per direction | No way back all day | No way back within some period | Lines with no trains 20-24 / 0-6 |
|---|---|---|---|---|---|---|
| Typical save | 50 | 574 | 0 | 0 | 0 | 1 / 32 |
| Big save | 331 | 4,888 | 0 | 0 | 0 | not counted |
| Boston day 1287 | 279 | 2,819 | 80 | 0 | 4 and 8 | 29 / 160 |
| game-day-9 | 90 | 964 | 54 | 0 | 0 | 0 / 28 |
| Pearl River | 96 | 924 | 2 | 0 | 0 | 1 / 17 |
| Sao Paulo, two saves | 30, 36 | 329, 365 | 2, 19 | 0 | 0 | 4 / 30 and 34 |
| what-even-is-this | 53 | 952 | 1 | 0 | 0 | 0 / 0 |
| Community 27yqntiu | 633 | 10,467 | 0 | 0 | 0 | 24 / 45 |
| Community 3bjem7hj | 30 | 603 | 0 | 0 | 0 | 0 / 0 |

**All ten saves change by 0%, the typical and the big one included**, also where players limited stops.
- **One way loops**: none lost. You ride on round to get home.
- **No evening service, or a last train too early**: none lost, since a train back at any other hour counts.
- **Trains in one direction only all day** (Exact): all its commuters, unless another line brings them back. That is the goal.
- **A stop served one way only**: none lost where the stop for the other way is within a walk (300 m, 150 m for buses) or connected. A lone one loses its own commuters to the next stop. This is the only ordinary case.
- **Inbound trains in the morning, outbound in the evening**: kept.

**Why not the strict rule**: 6% of trips home start between 0 and 6, and 16% between 20 and 24. Asking for a train at that hour would take about 6% of the morning commuters from any line with no night trains (32 of 50 in the typical save), and 22% with no evening trains either [E]. It would also have to carry results from one period to another, which are calculated apart.
## What the player will see
**How the Trip panel tells them apart** (`pair_choice` in `trip.rs`), first that fits:
1. a station pair with a way back that passes the walking rule: transit is offered, as today;
2. a pair with a way back, but walking is quicker for all of them: `WALK_FURTHER`, as today;
3. no pair with a way back, but a route there in this period: `NO_WAY_BACK`, new, number 6;
4. no route: `NO_ROUTE`, as today.

Only 3 needs a new look, at the same pairs without the list, and only where nothing is offered. Outings inside a zone never give 3. Between zones the panel's `MARKET_WHY` stays as it is: it is about longer trips, which choose each way alone. `market_trip.rs` changes only to share commutes and outings over the same station pairs as the calculation.

In the Trip panel, on a commute with no way back: "No transit route back at any time of day." That is a new arm, `noWayBack`, of `tripInspector.noRail`, beside "No transit route runs between the stations near the two ends in this period." No other text.
Changelog, a fix: "commuters no longer count as transit trips when they can't ride home". Wiki `who-travels.md`, one sentence under Commutes: "They only ride if your network can also bring them back at some time of the day."
## What stays wrong
- The day counts as a whole: if A reaches B only in the morning and B reaches C only in the evening, A counts as reaching C, though nobody can ride that. The same goes for a chain that needs two walks in a row. Both err toward today's figures.
- A stop limited in one direction only can look like it has a way back, by riding past it to the end and coming back on the same line, which riders never do (M114). Those trips are still counted. The 1% in "Done when" measures them: a row over it stops the landing and goes in the report.
- With inbound trains only in the morning, the 2% of trips home in those hours are still counted without a ride. And **evening trips home are chosen on the evening's trains to work**, so a line with only outbound trains in the evening gets no one going home. That is a fault of its own and worth a task, since Exact makes such lines easy.
## Tests
- `way_back.rs`: line both ways (empty list); one way loop (empty); a stop only to leave at, and only to board at; board only with a share of 0; a line with no trains; one way pair of stops 150 m apart (empty), 2 km apart, and separated by the player; two lines joined only by a walk before the first train (empty); trains one way all day; one way in the morning and the other in the evening (empty); carry on at an end.
- `kernel/tests.rs`: on random small networks, two stations share a group exactly when a plain search finds a way both ways.
- `api/tests.rs`: with a stop limited both ways, commute transit trips equal the trips that ride, and nearby stations take some; with no limits, all figures are the same to the bit; an outing inside a zone still takes a stop with no way back; the Trip panel offers a commute what the calculation did, and gives each of its four answers once. `intercity/tests.rs`: the same for a commute between zones, its swapped pair, and an outing. App tests: a city whose one way loop leaves its reach loses nobody; a piece of the list with one number throughout is the same view as none; a list that changes changes all five `psig`; `setupAuxCity`'s view has the list.
- `agent_cargo.py test --full`; typecheck; one game run on T-8677's Boston line with a picture of the Trip panel. No changed expected result foreseen.
## Done when
In T-8677's table, the city's transit trips are within 1% of the line's riders in every row that has both, and the typical save's figures are the same to the bit. No save change, no level.
## Steps
**Landing 1, about 60 minutes: the groups, which nothing reads yet.** `way_back.rs` with its WASM function, the walk list shared with `service_graph`, the tests of `way_back.rs` and the random networks. Then the Rust groups on the typical save, Boston and the big save, packed by `figure-net.mjs` and read by `GameNet::from_json`, against the table above. The script doesn't merge bus stops as a calculation does, so Rust has the last word. **Any station without a way back all day: stop and report which.** Figures can't change, so no changelog.
**Landing 2, about 110 minutes: riders use them.** The list in the worker, its keys and `Service` (35; `GameNet` makes the list too, or the landing's figure comparison would run without the rule), the choice inside and between zones (35), Trip panel, docs, wiki, changelog and the game run (40). "Done when" is this landing's.
T-8684 changes some of the same files; whichever is second rebases.

Landing 1 takes the first four files below, landing 2 the rest and `way_back.rs`.

## Production files
trainworld/sim/src/demand/way_back.rs (new)
trainworld/sim/src/demand/mod.rs
trainworld/sim/src/demand/kernel/search.rs
trainworld/sim/src/demand/kernel/tests.rs
trainworld/sim/src/demand/network.rs
trainworld/sim/src/demand/everyday.rs
trainworld/sim/src/demand/kernel/choice.rs
trainworld/sim/src/demand/api/service.rs
trainworld/sim/src/demand/api/pass.rs
trainworld/sim/src/demand/kernel/mode.rs
trainworld/sim/src/demand/kernel/fans.rs
trainworld/sim/src/demand/api/tests.rs
trainworld/sim/src/demand/intercity/logsum.rs
trainworld/sim/src/demand/intercity/pass.rs
trainworld/sim/src/demand/intercity/market_trip.rs
trainworld/sim/src/demand/intercity/tests.rs
trainworld/sim/src/demand/trip.rs
trainworld/app/src/workers/demandWorkerPlan.ts
trainworld/app/src/workers/demandWorkerTools.ts
trainworld/app/src/workers/demandClusters.ts
trainworld/app/src/workers/demandProtocol.ts
trainworld/app/src/workers/demandView.ts
trainworld/app/src/game/trip.ts
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/en.json
trainworld/docs/demand-rules.md
trainworld/docs/demand-runtime.md
trainworld/wiki/who-travels.md
trainworld/wiki/read/who-travels.md
trainworld/changelog/next.json
