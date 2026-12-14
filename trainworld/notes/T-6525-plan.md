# T-6525 plan: riders weigh the fare they pay, and a limit on it

**Build it with the fixes in item 5 of notes/T-6525-check.md (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins.**
**Settled after the code review (orchestrator 13, 12-14; artifacts/trainworld/claude-reviews/t6525-code.md). These win over everything below:**
- **A trip costs the same in both directions.** Each stretch is charged at the mean of its two stops' multiples, and the base at the mean of the first and last stops' multiples, in the choice and in income alike. This replaces "the stop it leaves". Where every stop has the same fares nothing changes. Ack filed for Anita.
- **A network is solved again when city boundaries arrive or recover**: one hook on the zones-in event sends the last network again, unless a game is loading; an unchanged key does nothing. A result worked out on stand-in cities is never kept in the saved cache.
- **Ferry fans weigh the starting port's base**: it is added for the starting port and taken off the onward part.
- A stop outside every zone uses the city nearest the stop, everywhere: LineMoney and clockFares follow the same one function.
- A network waiting on boundaries checks `gameLoadArmed()` like the two paths beside it.

**Settled 12-14 (orchestrator 12):**
- Landing 1 keeps one-place games the same to the bit on a new game (the check's factor formula). On an old save whose own multiple isn't 1, a last-digit f32 shift is fine and is not a stop.
- Landing 1 stays one landing. If it runs long, step 1 (each stop's place in the service) lands first alone.
- **The limit is $500 plus $5 per km (Anita 12-14: "maybe the 40 dollars plus 2 per km is a bit restrictive. maybe like $500 plus 5 per km? this is just a sanity check not somethign that people should ever really hit. i think some poeple will want a 500 dollar base fare").** It replaces $2 a point everywhere below. It is two plain numbers of its own, no longer worked out from the points rule, so `FARE_LIMIT_PER_POINT` goes; keep them in one place. The note reads "Riders pay at most $500 plus $5 per km".
- With this limit the arithmetic under "Is $1.19 trillion still possible?" no longer holds: landing 1 is the real fix, the limit only a sanity check.
- Landing 3's limit is on the whole trip: a rider pays min(base + per km part, $500 + $5 per km). When the limit is lower, the base and the per km part are both scaled by limit / fare, so neither and no line's share goes below zero. The base's cut goes in `base_x`, the per km part's in `fare_x`. This replaces "the base is held first". Transfer fares stay outside.
- Her "okay yy" 12-14 to the plan and its recommendations: no line for the limit on the fare graph; a stop outside every city zone charges the fares of its line's nearest city in place of India's. Do that in landing 1, after counting such stops on the saves.

Planned 2026-12-14 against master 2a98b3ade, from reading only: nothing was run. **Three landings**, in order:
- **T-6525**: riders choose by the stops' fares, the ones income already charges. About 90 min.
- **New task B**: the base fares in income come from where trips start. About 35 min.
- **New task C**: no rider pays more than $2 a point. About 65 min.

## Where a fare is worked out today

| Place | Whose multiple | Code |
|---|---|---|
| City riders' choice (train, bus, ferry alike) | the rider's home city's or country's, on the whole trip | `setUpPops` demandWorkerTools.ts:106-132 |
| Longer trips' choice | the place the trip starts in, on the whole trip | `marketFareFactors`, `fareFactors`; `zone_fx` |
| Income, the part per km | the stop each stretch leaves | `scalesOf`, `stopFareScales` (moneyRules.ts) |
| Income, the base | **every** boarding's stop, changes of train included, times trips over boardings | `baseTrips`, `basePart` |
| Income, curve extra and line multiples | worked out at the rider's, converted to the stop's | `sumAll` demandWorkerTools.ts:144 |
| Transfer fare | chosen at the rider's, charged at the stop's | `set_transfer_fare`, `sumAll` |
| City trip panel | the rider's own, so not what income charges | trip.rs, trip.ts `routeTerms` |
| Longer trip panel | the starting place's on the whole trip, same fault | MarketTrip.tsx:412, :463 (`sc`) |
| Fare drag preview, profit note | estimates: the line's stops for income, the rider's for trips lost | fareEstimate.ts, profitEstimate.ts |
| Planes | their own fare; the player sets none | `WorldIn::fare_w` |

High speed, bus, BRT, ferry and line multiples and fare zones agree: one path (`lineFareMul`, `ZoneWork`).

**"Fares by city" is not the only way.** Choice and charge also differ:
1. By country with untouched fares, on any line crossing a border: US 11.6, Canada 9.1, Mexico 4.6, so up to 2.5 times there. A country multiple the player sets (to 19.9x) opens the same gap as a city's.
2. On the base, for anyone who **changes** in a dearer place: income counts that boarding at the dearer base, though the trip pays one base where it starts. T-6523 did not name this one. Task B.
3. At a stop outside every zone: it charges India's multiple (`incomeScale(undefined)`), 2.0 to the US's 11.6.

## Which rule

| Rule | Riders | Income | For a player |
|---|---|---|---|
| The rider's own, everywhere | unchanged | needs each rider's home in income | raising Tokyo's fares does nothing to visitors in Tokyo. Odd |
| One place for the trip, where it starts | route search runs from the destination, so it can't know the start | needs the start on every stretch | out and back cost differently; players already asked to drop this (T-5218) |
| **The stops' own (pick)** | weigh each km at the fare of the city it is ridden in | unchanged | "a km costs what that city charges", and what the wiki says now |

**Invariant: a trip has one fare, base x the multiple where it boards, plus each km x the multiple of the stop it leaves, and route cost, mode choice, income and the trip panels all read that one.** It is the player's base plus per km.

This is the simplest because income and the wiki don't move, and the sim already takes a multiple per stop (`set_fare_mul`). Only the base needs something new. It removes the conversion T-3753 added. It also does T-5218 (cross-border fares shared by both countries): close it with this landing.

## Landing 1, T-6525: changes
1. **Each stop's place is settled once.** `packService` reads stops' zones from the page's world, which can change as zone boundaries load, and the demand cache key leaves them out. That was harmless while only sums read them. Now a solve does: put each station's zone in the demand `Service` (its stations are listed in clockDemand.ts), wait for the boundaries around its stations, and add it to the cache key (`canonical`, demandCache.ts), only where the stops' multiples are not all the same.
2. **Networks.** `fareWOf` (demandClusters.ts) also carries `fareS` and `baseS` into each population's network and its signature (`opt` in the cluster network, and the view at :329).
3. **`setUpPops`.** Every population, the longer trips too, has its own multiple (`popScales`). Route nodes get line multiple x stop multiple / own multiple, exactly 1 where equal (compared as f32), so a one-country game sends what it sends now.
   - City: own = its city's, as now.
   - Longer trips: own = the place with the most stops in that part of the network (ties by id). Fares are set at it and the weight is `marketFareWeight` over it. A country's factor becomes its minutes a dollar over that weight, so no trip carries its starting place's multiple.
4. **The base where a trip boards** (Rust). `set_base_at(per route node)` beside `set_base_mul`, kept per station on `Graph`. A trip's base is base x the start station's multiple x its lines' largest own multiple, in `DestSearch::run`, `fare_col` and the trip panel's `routes`. `base_x` still reports only what line multiples add, times the start station's multiple. With no line multiple, no extra pass.
5. **`sumAll`**: extras come back as dollars charged, so its `fare` argument goes. The transfer fare stays at the rider's own multiple in choice **and** income (it is in every boarding's search cost; it is never above the base).
6. **Readers that take one multiple for a whole line**, now wrong: a trip panel leg's (trip.rs, both the curve and the zone branch: use the leg's weighted km), and `fareOf` (demandWorkerNet.ts:58).
7. **MarketTrip.tsx**: `sc` goes, since the sim's fare over its minutes a dollar is now dollars charged.
8. Docs: track-and-service "Fares and the ledgers", demand-mode.md where it says riders weigh their own country's, wiki fares.md (one sentence: riders weigh the same fare), DECISIONS (replaces T-3753).

Approximations to write in DECISIONS: route search for longer trips uses one minutes-a-dollar per network, so in a network over several countries path choice in the smaller one is a little off (mode choice and the charge are exact); a merged run of bus stops across a city line uses its first stop's; the drag preview keeps its estimate.

## Landing 2, task B: changes
- `LineDemand` gets the boardings per stop that start a trip (board less transfers in, both already per route node in demandSums.ts). `baseTrips`' pool becomes trips x base x the mean multiple of those, plus `baseX`. How the pool is shared between lines doesn't change. Lines without the new field use boardings, as now.

## Landing 3, task C: the limit

**A point** (`game/pointsRules.ts`): 20 a trip plus 1 a passenger-km, then times the line's cover (fares over running cost, at most 1). So a limit per point is itself a base plus per km: **$X a point is $20X plus $X per km**.

What riders pay a point, in fare dollars (the economy's 100x aside):

| | $ a point |
|---|---|
| US starting fares ($2.50 + $0.20 a km): 0 km / 10 km / very long | 0.125 / 0.15 / 0.20 |
| Tokyo and New York test saves ($3.99 and $3.06 a trip), at most | 0.20 and 0.15 |
| Profit boards, 2,767 rows: median / highest (Nagano), profit only | 0.05 / 0.56 |
| Short island ferry with no bridge, the most anyone accepts (Singapore-Batam $57, T-2216) | about 1.3 |
| The $1.19T game | at least 22.6 |

| Limit | As a fare | Verdict |
|---|---|---|
| $1 | $20 + $1 per km | too close: Nagano's costs come on top of its 0.56, and island ferries pass it |
| **$2 (pick)** | **$40 + $2 per km** | 16 times the US base, 10 times its rate. A US line at the highest 10x multiple is still under it |
| $5 | $100 + $5 per km | never touched, but allows 2.5 times as much |

**The rule: a rider pays the fare or $40 plus $2 per km, whichever is less.** Choice and income both use the lower one. It is US dollars everywhere. Transfer fares are outside it, and each is at most the base.

- `FARE_LIMIT_PER_POINT` sits beside `POINTS_PER_TRIP` and `POINTS_PER_KM`, which make the limit's two numbers.
- Rust: `set_fare_limit(at, per_km)`, and one function on `Graph` that gives a trip's fare held to it. The base is held first, then the part per km, so no line's fares go below zero. Every place that prices or spreads a trip's extra calls it, fare zones included. What it takes off goes in `fare_x`.
- **`put_fares` first works out whether any fare on this network can pass the limit** (highest multiples against the curve's points and last slope). If none can, nothing runs and figures are the same to the bit.
- `FARE_MAX` ($1,000) stays only as the guard against a typed 90 billion.
- The note below: MoneyTab, AdvancedFares, LineMoney, read from one function in fareCurve.ts.

**How the builder checks ordinary games are untouched:** print that flag on New York, Vienna, Amsterdam, Hong Kong and the Asia save. It must be off on all. If it is on for one, stop and report the fare that passed it.

## Is $1.19 trillion still possible?
- $1.19T a day is $11.9B of fares. At $2 a point that needs **5.95 billion points** before cover. The game was not in Tokyo's first 50, so had under 528M there: at most $106B, **11 times short**, before any costs.
- Cover can hide points (lines whose fares don't pay their trains), but it would have to hide over 90% of them.
- Landing 1 alone nearly does it: longer trips favour the cheaper way by the 8th power of cost, so at $451 almost nobody rides. But where there is no car or plane, riders accept up to 4 times an imagined drive, and a long sea crossing could still earn a lot. The limit closes that.
- **Left over:** a page or request edited to send any number (the server takes it on trust). A save edited by hand can't: its fares meet the same limit. Transfer fares add at most $40 a change. No overflow or negative running cost found.

## What the player will see
- **Landing 1:** on lines between cities or countries with different fares, riders move towards the cheaper side's stretches, and fewer visitors ride into a city priced far above theirs. The trip panel's fare matches what is charged. Nothing changes where all stops share one multiple.
- **Landing 2:** a line's share of base fares shifts a little where people change in a dearer or cheaper city.
- **Landing 3:** nothing until a fare passes the limit. Then the trip panel shows the limited fare, raising fares further earns nothing more, and a note appears under the fares in the Money tab, Advanced fares and the line's panel: "Riders pay at most $40 plus $2 per km" (the player's currency and units; new string, 16 languages).
- Changelog: one item each for landings 1 and 3.

**Her real New York save (guess):** no change from landing 1 or 2 beyond rounding, under 0.01% of riders and income. T-3753's conversion left all 109 lines' income the same to the bit, so its stops all share one multiple. Landing 3: none. The Asia save crosses countries and will move: measure it too.

## Not asked for
- Draw the limit as a line on the fare graph?
- Should a stop outside every zone charge its line's nearest city's fares instead of India's? It looks like an old slip. Builder 1 counts such stops on the saves first.

## Readers (grep 2026-12-14)
- `fareS`, `baseS`: demandPack.ts:136-148 (owner); demandWorkerTools.ts:233; demandProtocol.ts:102-103; checks/t3903-view-fields.mjs:30, :65 (marked never sent to a solve: change that).
- `stopFareScales` / `cityFareScales` / `countryFareScales`: moneyRules.ts:340, :352 (owner fareDefault.ts:44, :71); demandPack.ts:139; demandWorkerTools.ts:109; AdvancedFares.tsx:194.
- `popScales`: demandWorkerState.ts:325; demandWorkerTools.ts:109, :131, :149; demandWorkerAside.ts:66, :91; demandShown.ts:76.
- `marketFareFactors`, `set_fare_factors(_by)`: demandWorkerTools.ts:89-90; fareDefault.ts:83; intercity/exports.rs:369-374; intercity/tests.rs:2077-2136.
- `fareW`, `baseW`: demandPack.ts:129-132; demandClusters.ts:329, :362-369, :472-476; demandWorkerNet.ts:58; demandWorkerTools.ts:126-127.
- `rn_fare_mul`, `rn_kmw`: api/fares.rs:81-82; search.rs:97, :1130, :1484-1492, :3711; assign.rs:319; everyday.rs:665; intercity/setup.rs:67-85; trip.rs:467, :481.
- `rn_base_mul`, `trip_base_mul`, `base_extra`, `board_base`: api/fares.rs:85; search.rs:1010-1150, :1495-1521, :3712; assign.rs:312-330; everyday.rs:625, :672-673; intercity/setup.rs:90-93; trip.rs:486-490.
- `in_first` (a merged bus run's first stop): api/setup.rs:305, :320; intercity/exports.rs:312, :323; busmerge.rs:777.
- `baseX`: moneyRules.ts `basePart`; demandSums.ts (sum, day scaling, per line, codec :837-914); demandSteps.ts:58-67; demandFeed.ts:18; protocolWorked.ts:9; demandWorkerAside.ts:58. Task B's new field follows the same list.

## Deletes
- L1: `sumAll`'s `fare` argument; `marketFareFactors`' by-zone part, `set_fare_factors_by` and its test cases; `scales` on `SnapPop` and in `snapPops`/`standIn` (only `sumAll` read it); `sc` in MarketTrip.tsx.
- B: the pool's use of every boarding's multiple in `baseTrips`.
- C: none.

## Edit time and derived state
- No scan inside a loop, no skipped cache. A network whose stops have different multiples costs one more pass per destination, the same as having one high-speed or bus line. One-multiple networks cost nothing more.
- A fare edit for one city now re-solves every city whose lines stop there. Today it already re-solves all (the signature holds every multiple).
- Derived state: none stored. Multiples are worked out per solve from the fares and each stop's zone.

## Files
**L1:** sim/src/demand/api/fares.rs#put_fares, api/setup.rs#set_base_at, api.rs#DemandApi, api/solve.rs#put_fares callers, kernel/search.rs#Graph#trip_base_mul#base_extra#board_base#DestSearch::run#SkimKey, kernel/assign.rs#walk, trip.rs#routes#walk#Leg, everyday.rs#set_base_at, intercity/api.rs#IntercityApi, intercity/exports.rs#set_base_at#set_fare_factors, intercity/setup.rs#fare_col, intercity/pass.rs#new, mem.rs; app/src/workers/demandPack.ts#packService, clockDemand.ts (service stations), demandCache.ts#canonical, demandClusters.ts#fareWOf, demandWorkerNet.ts#fareOf, demandWorkerTools.ts#setUpPops#sumAll#figures, demandWorkerAside.ts#snapPops#standIn, demandShown.ts#SnapPop, demandProtocol.ts#DemandNetwork, app/src/game/fareDefault.ts#marketFareFactors, income.ts#fareFactors#marketFareWeight, ui/inspector/MarketTrip.tsx; checks/t3903-view-fields.mjs; docs/track-and-service.md, docs/demand-mode.md, wiki/fares.md, DECISIONS.md.
**B:** app/src/game/moneyRules.ts#baseTrips#basePart, demand.ts#LineDemand, demandFeed.ts#fedLine; workers/demandSums.ts, demandSteps.ts, protocolWorked.ts#FedLine.
**C:** pointsRules.ts#FARE_LIMIT_PER_POINT, fareCurve.ts#fareLimit, demandWorkerTools.ts#setUpPops, the Rust files of L1 plus kernel/fare_zones.rs#run_in#route_fares, MoneyTab.tsx, AdvancedFares.tsx, inspector/LineMoney.tsx, app/src/i18n (en, context, 16 locales), docs, wiki/fares.md, DECISIONS.md.

## Tests and done command
- **L1, Rust** (extend the two multiplier tests in api/tests.rs and kernel/tests.rs, and `fare_factors_weigh_trips_by_their_origin`): on one line with two halves at different multiples, the fare in the route cost equals the fare income adds up to; at equal multiples every figure is the same to the bit; a change in a dearer half adds no base.
- **L1, game, 1 run:** T-3753's Detroit-Windsor line (36.95 km): total income equals the trip panel's fare times riders. Then Windsor at 19.9x: riders from Detroit fall.
- **B:** same scene with a change in Windsor: base fares equal the sum over trips' starts.
- **C, Rust:** at 100x fares every trip pays exactly the limit, with line multiples, fare zones and a stepped curve; under it, same to the bit.
- All: `agent_cargo.py test --full`, `npm run check --prefix trainworld/app`, `agent_cargo.py wasm`, t3903-view-fields, t3578-line-base (L1, C), t3303-local-fares, `gates.mjs --change fix` (feature for C). The orchestrator runs the NYC figure diff at landing, and the Asia save's for L1.
- **Stop and report** if a one-multiple network's figures move in a test, or the limit's flag is on for a real save.

## Estimate and builder
- From finished fare tasks: T-3758 82 min, T-3784 45, T-3766 45, T-3753 19, T-3740 65. L1 about 90, B 35, C 65.
- Gemini Neon for all three. If L1 runs long, step 1 (each stop's place in the service) can land first alone.
- This changes a rule players reason about, so it also needs an ack filed for Anita.

VERDICT: simplest
