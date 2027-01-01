# T-8687 plan: a commuter needs a way home

Plan, 2027-01-01, on master cac4eb52f. [M] = counted today, [R] = read in the code, [E] = estimate. From `notes/T-8677.md`. No goal is made less true.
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
1. **Groups** (`demand/way_back.rs`, new): join the five periods' graphs (`kernel/search.rs` `service_graph`: boarding, riding, leaving, walks, stops passed or limited, trains that carry on), and give each station its group's number, 0 for the largest group of each connected part. Where all are 0, return an empty list and nothing below runs.
2. **Made on the whole cluster** in `demandWorkerPlan.ts`, beside `clusterView`, then cut with each city's part as `ups` is (the `SLICED` list in `demandClusters.ts`). It can't be made on a city's own part: a one way loop that leaves the 30 km reach is cut there and would look like a line with no way back.
3. **Choice**: a pair in two groups weighs nothing. One test each in `ExpRows::ensure`, `CommuteFans::new` (boats), the shared logsum for commutes and outings between zones, and for commutes the Trip panel's `cheapest` and `quickest_min`, all through one function.
4. **What is kept between edits**: the list is part of `same_layout`, so a changed list calculates all five periods again, and of the saved results' key and `viewDiff`.
## Cost
- **Ordinary network** [R]: one more graph per cluster, where a calculation already builds five per population, and one walk over it. On the big save that is 12,396 rail route nodes, a few hundredths of a second at most [E] against a calculation of minutes. Figures stay the same to the bit.
- **With two groups or more**: one comparison per station pair where the code already takes an exponent, under 1% [E]; 4 bytes a station.
- **Edits**: the groups are worked out again only when lines, stops, limits or trains change. The result is usually the empty list again, so the quick local calculation stays.
## Ordinary networks that would lose riders
Counted [M] with a script that follows the rule on packed networks (`artifacts/trainworld/scratch/plan8687/groups.py`, no trips calculated):

| Save | Lines | Stations | No way back all day | No way back within some period | Lines with no trains 20-24 / 0-6 |
|---|---|---|---|---|---|
| Typical save | 50 | 663 | 0 | 0 | 1 / 32 |
| Boston day 1287 | 279 | 3,046 | 0 | 4 and 8 | 29 / 160 |
| game-day-9 | 90 | 1,160 | 0 | 0 | 0 / 28 |
| Pearl River | 96 | 1,050 | 0 | 0 | 1 / 17 |
| Sao Paulo, two saves | 30, 36 | 348, 385 | 0 | 0 | 4 / 30 and 34 |
| what-even-is-this | 53 | 1,144 | 0 | 0 | 0 / 0 |
| Community 27yqntiu | 633 | 11,905 | 0 | 0 | 24 / 45 |
| Community 3bjem7hj | 30 | 709 | 0 | 0 | 0 / 0 |

**The typical save changes by 0%, and so do the others here.** Our big save wasn't counted (opening it is heavy); the builder does it first.
- **One way loops**: none lost. You ride on round to get home.
- **No evening service, or a last train too early**: none lost, since a train back at any other hour counts.
- **Trains in one direction only all day** (Exact): all its commuters, unless another line brings them back. That is the goal.
- **A stop served one way only**: none lost where the stop for the other way is within a walk (300 m, 150 m for buses) or connected. A lone one loses its own commuters to the next stop. This is the only ordinary case.
- **Inbound trains in the morning, outbound in the evening**: kept.

**Why not the strict rule**: 6% of trips home start between 0 and 6, and 16% between 20 and 24. Asking for a train at that hour would take about 6% of the morning commuters from any line with no night trains (32 of 50 in the typical save), and 22% with no evening trains either [E]. It would also have to carry results from one period to another, which are calculated apart.
## What the player will see
In the Trip panel, on a commute with no way back: "No transit route back at any time of day." That is a new arm, `noWayBack`, of `tripInspector.noRail`, beside "No transit route runs between the stations near the two ends in this period." No other text.
Changelog, a fix: "commuters no longer count as transit trips when they can't ride home". Wiki `who-travels.md`, one sentence under Commutes: "They only ride if your network can also bring them back at some time of the day."
## What stays wrong
- A stop limited in one direction only can look like it has a way back, by riding past it to the end and coming back on the same line, which riders never do (M114). Those trips are still counted. The builder counts them in the test below; if over 1% of the test's trips, report it.
- With inbound trains only in the morning, the 2% of trips home in those hours are still counted without a ride. And **evening trips home are chosen on the evening's trains to work**, so a line with only outbound trains in the evening gets no one going home. That is a fault of its own and worth a task, since Exact makes such lines easy.
## Tests
- `way_back.rs`: line both ways (empty list); one way loop (empty); a stop only to leave at, and only to board at; one way pair of stops 100 m apart (empty) and 2 km apart; trains one way all day; one way in the morning and the other in the evening (empty); carry on at an end.
- `kernel/tests.rs`: on random small networks, two stations share a group exactly when a plain search finds a way both ways.
- `api/tests.rs`: with a stop limited both ways, commute transit trips equal the trips that ride, and nearby stations take some; with no limits, all figures are the same to the bit. `intercity/tests.rs`: the same for a commute between zones, its swapped pair, and an outing. A city whose one way loop leaves its reach loses nobody.
- `agent_cargo.py test --full`; typecheck; one game run on T-8677's Boston line with a picture of the Trip panel. No changed expected result foreseen.
## Done when
In T-8677's table, the city's transit trips are within 1% of the line's riders in every row that has both, and the typical save's figures are the same to the bit. No save change, no level.
## Steps (about 140 minutes)
1. Groups, their tests, and the count on the big save: 50 minutes. **Over 0.5% of its stations without a way back: stop and report which.**
2. The choice, clusters and keys: 55 minutes.
3. Trip panel, docs, wiki, game run: 35 minutes.
T-8684 changes some of the same files; whichever is second rebases.

## Production files
trainworld/sim/src/demand/way_back.rs (new)
trainworld/sim/src/demand/mod.rs
trainworld/sim/src/demand/api/service.rs
trainworld/sim/src/demand/api/pass.rs
trainworld/sim/src/demand/kernel/mode.rs
trainworld/sim/src/demand/kernel/fans.rs
trainworld/sim/src/demand/kernel/tests.rs
trainworld/sim/src/demand/api/tests.rs
trainworld/sim/src/demand/intercity/logsum.rs
trainworld/sim/src/demand/intercity/pass.rs
trainworld/sim/src/demand/intercity/market_trip.rs
trainworld/sim/src/demand/intercity/tests.rs
trainworld/sim/src/demand/trip.rs
trainworld/app/src/workers/demandWorkerPlan.ts
trainworld/app/src/workers/demandClusters.ts
trainworld/app/src/workers/demandProtocol.ts
trainworld/app/src/workers/demandWorkerNet.ts
trainworld/app/src/workers/demandCache.ts
trainworld/app/src/workers/demandView.ts
trainworld/app/src/game/trip.ts
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/en.json
trainworld/docs/demand-rules.md
trainworld/docs/demand-runtime.md
trainworld/wiki/who-travels.md
trainworld/changelog/next.json
