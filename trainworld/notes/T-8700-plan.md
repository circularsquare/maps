# T-8700 plan: trips home look at trains going home
Plan, 2027-01-01, by reading only. [R] = read in the code, [E] = estimate. For after 0.6, after T-8687 and T-8684. **Worth building, but bigger than its task line: it moves evening figures on ordinary crowded lines.** No goal is made less true.
## Rule
**In each period, commuters choose transit by the trip most of them make then: the trip home from 10 to 24, the trip to work at other hours.**
Row M41b in `docs/demand-rules.md`, in those words, beside T-8687's M41 and M41a. Outings between zones follow it with their own purpose's shares.
## What is wrong today [R]
- In every period `mode_choice` weighs transit on the way from home to work, and the trips home are that answer turned round (`api/pass.rs` `pass`). In the evening peak 58% of trips home start and 6% of trips to work. All of them are chosen on trains toward work, which are the emptier ones. So **crowding on trains home puts nobody off choosing them**; only the last step, which turns away riders who can't fit, holds them back. The task's case (Exact, evening trains one way only) is the same fault at its extreme.
- Of a commuter's two trips, the one home is always chosen on the wrong direction: 50% of commute trips. With the rule, 15%: to work 12 + 6 + 4%, home 2 + 6%.
## The smallest change
One choice, made in the busier direction, costs about nothing. Choosing both ways would be exact and would double the longest step.
1. `purpose.rs`: `homeward(purpose, q)`, true where the period's share home is over its share out. One function, for every place below.
2. **Inside a zone**: `mode_choice` and `in_zone_choice` read station costs and walking minutes through one view of `Skims`, which in a homeward period gives the cost from the work station to the home station. The table is turned in blocks once per pass and dropped after: a second copy of those two tables for that time, about 54 MB at 3,000 stations [E]. Access, car, fares and zones stay as they are.
3. **Turning back**: in `pass`, after the bubbles' table is taken (`compact_od`, still home by work), a homeward period's trips are turned round and the two shares swapped. Assignment and boats (`route_all`, `both_ways`) then run unchanged; `CommuteFans` also lists its boats by the other end for the choice. `cap_in` needs nothing.
4. **Between zones**: `intercity/pass.rs` can already choose from work to home (`c_swapped`, `e_swapped`, for a work zone outside the window). A homeward period prefers that whenever the home zone is in the window. A swapped pair's other direction must then go on its own trains where both zones are in the window, as an unswapped pair's does now.
5. **Trip panel** (`trip.rs`, `market_trip.rs`): in a homeward period a commute's routes, minutes and share are those of the trip home, and the panel says so.
**Shared with T-8687**: the same functions: `pass`, `ExpRows::ensure`, `CommuteFans::new`, `in_zone_choice`, `cheapest`, `quickest_min`, and the logsum of both kinds of pair between zones. Its test (two stations in different groups) is the same both ways round, so it stays as it is. With both, a commuter needs a way home at some hour, and the evening's trains decide the evening. T-8684 changes `pass.rs`, `search.rs` and `trip.rs`.
## What changes for a player
- Crowded evening trains home lose some riders to cars; empty trains toward work stop mattering in the evening. Even service with room: close to 0 [E]. Crowded lines: likely over 1% of evening riders [E], so the orchestrator decides after steps 1-3.
- Evening trains outbound only now carry people home; inbound only carry none. On a one way loop, evening riders weigh the way round that takes them home. The evening's few trips to work (20% of its commutes) are then the ones counted without a train, as the morning's 2% home are.
## Strings
`tripInspector.wayHome`, Trip panel, above a commute's routes from 10 to 24: none -> "Trip home". A plain label; the routes run from the second place to the first.
Changelog: "from 10:00 to midnight, commuters choose transit by the trains that take them home". Wiki `who-travels.md`, one sentence under Commutes.
## How it is proven
- `api/tests.rs`: evening trains outbound only carry the trips home; inbound only carry none; with the same costs both ways, figures are the same within rounding; crowding the trains home lowers evening trips and crowding the others doesn't. `intercity/tests.rs`: the same pair gives the same trips inside and outside the window. One boat case. Tests that fix evening figures will change: list each, old and new.
- `agent_cargo.py test --full`, typecheck, one game run with the Trip panel, `edit-work.mjs` typical then big (the work should be the same).
- Done when those tests pass and the two players' saves' shift is reported per period. Mornings and nights must not move.
**Time**: about 5 hours [E]: steps 1-3 with tests 120 minutes, **then stop and give the typical save's shift**; between zones 75, Trip panel 60, docs and game run 45.
## Production files
trainworld/sim/src/demand/purpose.rs
trainworld/sim/src/demand/api.rs
trainworld/sim/src/demand/api/pass.rs
trainworld/sim/src/demand/api/tests.rs
trainworld/sim/src/demand/kernel/search.rs
trainworld/sim/src/demand/kernel/mode.rs
trainworld/sim/src/demand/kernel/choice.rs
trainworld/sim/src/demand/kernel/fans.rs
trainworld/sim/src/demand/intercity/pass.rs
trainworld/sim/src/demand/intercity/market_trip.rs
trainworld/sim/src/demand/intercity/tests.rs
trainworld/sim/src/demand/trip.rs
trainworld/app/src/game/trip.ts
trainworld/app/src/ui/inspector/TripInspector.tsx
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/en.json
trainworld/docs/demand-rules.md
trainworld/docs/demand-runtime.md
trainworld/docs/demand-views.md
trainworld/wiki/who-travels.md
trainworld/wiki/read/who-travels.md
trainworld/changelog/next.json
