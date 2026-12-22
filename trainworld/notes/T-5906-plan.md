**Settled after the review and the game run, 12-22 (orchestrator; wins over the text below).** One value, `routeRidden` (ridden.ts), decides every note about the drawn route: a route is **ridden** when transit has at least 0.5% of the trips the headline counts, before rounding, all shown purposes together, and the route has riders in the shown period. Between cities any one of the three headline bars at 0.5% counts.
- The headline's own percent is whole trips, as on master, and doesn't read the value.
- Ridden: today's notes (`LiftedNote` for a lifted route).
- Not ridden: the reason ("walking is quicker" and so on) or "Nobody takes this route at this time of day.", one of them, and no percent, "every transit user" or `busiestTip`.
- While a route is drawn, no note says that none was found.

# T-5906 plan: the best transit route always shows, and people who don't go are "Not traveling"

Written against master 30650a615, from reading only. No tests, builds or game runs were done, and nothing was changed. There is no Write tool here, so this reply is the plan (for `notes/T-5906-plan.md`).

## Where this differs from what she asked or was told
- **The new name goes everywhere.** Ask a-2026-12-22-13 told her the bubble hovers and city panel would keep "No route". It also replaces her 11-03 pick of "No route" (T-2207). Reason under "The name".
- **"Best" is the route riders would favor most** (time, waits, changes and fare together), so sometimes not the fastest.
- **"Why not driving 100%":** no road joins the two places, so nobody can drive. By car keeps "No road between these two places".

## Context
Between two places no road joins, the trip panel says "Transit 0%, No route 100%" beside a route it draws. That "No route" means "people who don't go". Between cities the route is hidden once transit costs 4 times an imagined drive. She wants the best route and its time shown even if no one takes it.

## Simplest model and invariant
- **A trip panel shows the best transit route whenever a path exists. How many people take it, possibly 0, is a separate number. Everyone no mode carries is one part with one name.**
- "No route" is then said only of a route, where no path exists.
- A route share of 0 is the only signal for "nobody takes it". No new flag.
- **Why nothing simpler works:**
  - Renaming alone leaves the between-cities route hidden.
  - Dropping the cutoff would change ridership.
- **Track rules:** 0 rows added, 0 removed.

## Is the route still held when the market cuts it off?
- **No.** The solved network is held. Opening the panel already searches it and costs the trip, then throws the route away because nobody rides.
- **Cost of showing it:** one more gather and route pick when a panel opens, only where nobody rides. Edits cost nothing more.

## The name: everywhere
- A panel-only name contradicts itself: a bubble's hover would say "No route" for the trips whose route the panel draws.
- It would also need two names for one figure. One name needs one key, `tripText.modeNone`, read through `modeName("none")`.

## What changes
**Sim, local: `demand/trip.rs` `explain`**
- The route is already sent when nobody rides. If both the points' own rail share and the group's are 0, send only the best route, with share 0 and cut 0.
- Test the points' share as it was before the walk limits were lifted.

**Sim, between cities: `demand/intercity/market_trip.rs` `market_trip_w`**
- If anyone rides, change nothing.
- If nobody rides, gather once more with each station pair that has a path weighted by its trips (longer trips, commutes, outings). The wanted-station marks include those trips. Send the best route with share 0 and why 0.
- Trip, rail, air and car totals stay as they are.
- Add two head numbers: commutes and outings with no way to go, from the existing `everyday_apart`. Today the panel calls them Car. For longer trips it is trips minus rail, air and car.

**App, data**
- `workers/demandProtocol.ts` `MARKET_TRIP_LAYOUT`: the longer head.
- `workers/demandWorkerQuery.ts` `icTrip`: fill the new numbers in the stand-in head. On a tie at 0 riders, prefer the part that has a route.
- `game/trip.ts`:
  - `readMarketPeriod`, `mergeMarketPeriods`: carry the new numbers. `why` is empty when any route exists.
  - `marketKinds`: also returns `none`.
  - `mergeRoutes`: keep ridden routes if there are any, else the first route of the heaviest source at share 0. Callers pass sources heaviest first.
  - `averageTrips`: use lifted routes when no pair is offered.
- `game/marketRule.ts` `rowsAnswer` and `game/corridorFigures.ts` `rowKinds`: fill the new fields with 0, since the map's rows don't carry them.

**App, panels and map**
- `TripInspector.tsx`: always show a lifted route. If train trips are counted, keep today's note. Otherwise the existing reason ("walking is quicker" and so on) goes above the route.
- `MarketTrip.tsx`:
  - Commute and outing bars get a Not traveling part.
  - Longer-trip shares are over all trips. Today 40% transit between islands reads as 100%.
  - The route shows whenever there is one.
- Both panels, at share 0: the "Every transit user" sentence gives way to the new note, and Other routes is hidden. Where there is no car or plane, `marketTrip.cutOff` is used instead of the note.
- `tripView.ts`:
  - `rebuild` draws any route the answer has.
  - `build`'s hover uses the new note at share 0.
  - `riderTrip` divides by all trips.
- `intercityView.ts` `pairTag`: the hover's bar uses `marketKinds`' `none`, so it stops calling those people drivers.
- `splitTip.ts`, `TripGraph.tsx`, `CityInspector.tsx`, `CommutersInspector.tsx`: read `modeName("none")`.

**Docs and wiki:** `docs/ui-demand-views.md`, `docs/ui-inspectors.md`, `docs/ui-panels.md`, `docs/demand-plain.md`, `docs/regional.md`, `wiki/between-cities.md` (it quotes "No route"). Remake its `wiki/read` copy as `wiki/RULES.md` says. Old changelog lines stay.

## Readers and owners, from grep
| Thing | Owner | Readers |
|---|---|---|
| `market_trip`, `market_trip_between` | market_trip.rs | demandWorkerQuery.ts:365; demandQueries.ts:1121-1139; demandClient.ts:241, :795; t2216.rs:171-197, :317-324; t4720.rs:25; intercity/tests.rs:1216-1232, :2210; t1148-market-rule.mjs:69; t3239-hsr-market-route.mjs:89 |
| Code 8, `cutOff` | market_trip.rs:36 | trip.ts:286-287; MarketTrip.tsx:335; t2216.rs:176; regional.md:147; en.json:1607; context.json:1595 |
| `everyday_apart` | market.rs:114 | build.rs:625; selection.rs:1241, :1280, :1550, :1563; new: market_trip.rs |
| `lifted`, `countsTrain` | trip.rs `explain`; trip.ts | trip.ts:143, :243, :665, :701; TripInspector.tsx:441, :456, :468; tripView.ts:292, :302 |
| `pick_routes` | trip.rs | trip.rs:787; market_trip.rs:527; both files' tests |
| `marketKinds`, `rowKinds` | trip.ts:363; corridorFigures.ts:117 | intercityView.ts:309, :383; tripView.ts:495, :507; MarketTrip.tsx:348; marketRule.ts:642 |
| `mergeMarketPeriods`, `averageTrips` | trip.ts | tripView.ts:504; tripView.ts:420 |
| `askMarketTrip` | trip.ts:391 | tripView.ts:488, :560; intercityView.ts:307 |
| `riderTrip` | tripView.ts | OneRider.tsx:63 |
| The name | `tripText.modeNone`, tripText.ts:58 | splitTip.ts:26-27, :54; TripGraph.tsx:34; CityInspector.tsx:121, :144; CommutersInspector.tsx:34; TripInspector.tsx:359, :449 |

## Deletes
- `CUT_OFF` (code 8) in the sim, and `"cutOff"` in `MarketNoRail` and `MARKET_WHY`. The sentence stays, now under the route.
- The rule that hides lifted routes nobody takes (`tripView.ts`, `TripInspector.tsx`).
- Keys `cityInspector.noRoute`, `commutersInspector.noRoute`, `splitTip.noRoute`, `tripGraph.noRoute`, each with `node trainworld/checks/l10n.mjs drop <key>`.
- No old model is kept beside the new one.

## What the player will see
Click two places with any transit path between them and the best route is drawn with its times and fare, even at 0%, between cities too. The panel says when nobody takes it. People who don't go are called "Not traveling" in every bar, hover and table. Between islands, the panel's bars stop counting those people as drivers. Ridership does not change.

## Strings for her review
| Where | Old | New |
|---|---|---|
| City panel, selection panel, split table, trip graph, trip panel | No route | Not traveling |
| Split hovers (`splitTip.ridesNone`, `sharesNone`) | ..., No route {none} | ..., Not traveling {none} |
| Trip panel hovers (`groupNote`, `periodTip`) | no route {none} | not traveling {none} |
| Under a route nobody takes, and its map hover | (new) | Nobody takes this route at this time of day |
| Under that route where there is no road or flight | shown in place of the route | Reused: "No road or flight connects these two places, and transit costs over 4 times what driving across would, so nobody takes it." |
| Hover on the grey part | (reused) | No road joins these two places |

Unchanged, because there really is no route: "No route.", "No transit route found.", "No transit route between these two points", "No transit route at this time of day".

## Not asked for
Out of the build until she says yes:
- Should the panel also show the imagined drive time that transit is compared with, where no road exists?

## Edit time and derived state
- **Edit time ok:** nothing runs on an edit.
- **Derived state: none.** The route is worked out on each ask and not stored.

## Production files
- `trainworld/sim/src/demand/trip.rs#explain`
- `trainworld/sim/src/demand/intercity/market_trip.rs#market_trip_w`
- `trainworld/app/src/workers/demandProtocol.ts#MARKET_TRIP_LAYOUT`
- `trainworld/app/src/workers/demandWorkerQuery.ts#icTrip`
- `trainworld/app/src/game/trip.ts#readMarketPeriod#marketKinds#mergeRoutes#mergeMarketPeriods#averageTrips`
- `trainworld/app/src/game/marketRule.ts#rowsAnswer`
- `trainworld/app/src/game/corridorFigures.ts#rowKinds`
- `trainworld/app/src/game/splitTip.ts#splitTip#splitTable`
- `trainworld/app/src/map/tripView.ts#rebuild#build#riderTrip#exploreMarket`
- `trainworld/app/src/map/intercityView.ts#renderCities`
- `trainworld/app/src/ui/inspector/TripInspector.tsx`
- `trainworld/app/src/ui/inspector/MarketTrip.tsx`
- `trainworld/app/src/ui/inspector/TripGraph.tsx`
- `trainworld/app/src/ui/inspector/CityInspector.tsx`
- `trainworld/app/src/ui/inspector/CommutersInspector.tsx`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`

## Tests and done command
**Rust tests, each showing one thing**
- `intercity/t2216.rs`, from `island_packs()` with the 72,000 s line: nobody rides, one route comes back with share 0, and the totals equal the same run's trips.
- **Expected result this plan changes:** that test's `h[14] == 8` when nobody rides becomes code 0 with one route.
- Same file, `zone_island_packs()`: commutes and outings with no way are counted as such, not as car. With no network it still says no train (code 2).
- `api/islands_tests.rs`, the two-part city in `t2256_far_end_parts` with a far slower crossing: one local route with share 0.
- If a shape doesn't reproduce in 2 runs, stop and report the shape you need.

**Commands**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs`
- `node trainworld/checks/t2215-no-route.mjs <url>`: the one game run, about 7 minutes on 3 cores. Its panel text reads change to the new name, and step 4 also looks for a drawn route with the ferry.
- `node trainworld/checks/t1148-market-rule.mjs`
- `node trainworld/checks/gates.mjs --change feature`

- **On master:** I don't know how the two game checks do there. If one fails, run it on master before calling it yours.
- **Allowed commands:** the worker list takes `agent_cargo.py` and scripts directly in `checks/`. I did not check each full command against it.
- **Budget rows:** "Trip figures, sim" without `--full` (no route or capacity moves), and "App logic".
- **Stop rule:** any rider total that differs from master in the same test is a fault. Stop and report it.
- **Changelog:** one item, area demand.

## Goals and gaps
- No goal in `GOALS.md` gets less true. T-5906's Goal line still holds.
- **Gap left:** the hover for all of a zone's trips to other cities (`interBar` in `intercityView.ts`) still counts people who don't go as driving, since its totals don't carry them. The same goes for a pair's hover when the workers have no answer. Worth a small follow-up: players on islands can see it.

## Estimate and builder
- **80-90 minutes, one landing.** Similar runs: T-4720 took 50 min (sim) and 16 min (app), T-3987 30, T-4742 40, and T-2216's six runs 22 to 120.
- **If it runs long,** stop after the name and the local route, which can land alone. Land with `finish --left` for the between-cities half.
- **Builder:** Opus, as the handoff sets until 12-25. This is not track work.

VERDICT: simplest
