# T-7983: under the next rules upkeep follows a country's prices

Landing 14 of the new modes (notes/T-7581-plan.md, "Upkeep by use"), first of three. Hers, 12-24: "yes upkeep per rider and per train should fllow country prices", with France as the country whose prices today's upkeep is. The other two (stations by riders, track by trains) build on it. Written 12-27 by reading, nothing run. App only.

Under the next rules only. Published play charges what it does today.

## The rule

**What a thing costs to keep is its world price times its country's factor: the country's running-cost factor over France's.** France pays today's upkeep, the US about a third more (1.35), China about half (0.53), India about a quarter (0.23). No country, factor 1.

What is there today: the simulation gives one total for the network at world prices (`api.upkeep()[0]`). The clock worker charges it evenly through the day (clockMoney.ts `upkeepPerHour`, `settle`) and splits it between regions by `cs.upkeep`, shares worked out in game/regionRules.ts `upkeepSharesFor` by going over every built piece, station and bus route with its region. The country is known exactly there and nowhere in the simulation, which has no countries.

## The model

- game/income.ts: `upkeepScale(country)`: 1 under today's rules or with no country, else `runScale(country) / runScale("FR")`. One copy of the rule.
- `upkeepSharesFor` counts each place's upkeep times `upkeepScale` of its region's country, and returns the shares **and the factor**: the scaled sum over the unscaled one. The same single pass as today.
- The clock worker keeps `cs.upkeepFactor` beside `cs.upkeep`, set and reset at the same three places (clockWorked.ts:73, :155, :174). `upkeepPerHour()` is the total times the factor. Everything that charges or shows a day's upkeep already goes through it, or through `moneyState().upkeep.total`, which is sent times the factor.

Dropped as worse: giving the simulation a factor per place (a second copy of the regions, and work on every edit); a factor per region in the ledger (each reader would multiply again).

## Steps

1. The three pieces of the model above.
2. **At a load**: `inactiveAtLoad` (clockWorked.ts:168) fills the shares before the first trip figures arrive, but only for games with an inactive city. Under the next rules it does so for every game, or a network in a poorer country would pay several times too much until its trips are in. One pass over the network at a load, the one that runs at the first feed anyway.
3. **After an edit** the total changes at once and the factor with the next working-out, as the shares do today. Bounded: the factor moves only by what one edit moves the mix of countries.
4. **What a panel shows for one thing** is its own country's: `edgeUpkeepHere` and `nodeUpkeepHere` (regionRules.ts:210) multiply by `upkeepScale` of the place's region, which gives the track, station, blueprint and Select bar figures. A bus route's in the blueprint and `busUpkeepDay`'s readers: by the route's km in each region, as `upkeepSharesFor` does.
   Bought upgrades' upkeep (`upgradeUpkeep`) at the station's country.
   A line's upkeep (`st.upkeep`, the simulation's split of the total, read through game/today.ts:226 `upkeepToday`) takes the factor of the regions the line runs in, as its running cost does (`lineRunFactor`), so a line across a border shows a slightly approximate figure; what is charged is right. The profit estimate (game/profitEstimate.ts:51, :69) takes the scaled total and shares. The rates in hovers ("$35k a km") are the ones for this place, with the "0.53x here" line running costs have (`runCostLineFactor`, LineInspector.tsx:409; reuse its string).
5. **What asks for upkeep and is not a charge**: loan limits, points, achievements and the start's budget. Read each; whatever compares money with money takes the scaled total.

## Saves and derived state

The ledger holds money paid, in the save today; nothing new is saved. Derived state: `cs.upkeepFactor`, worked out with `cs.upkeep` in the same call and never apart from it.

Edit time: no new pass. The factor is two sums in a loop that runs already.

## What a player sees

Published game: nothing. Next rules: upkeep about half in China, a quarter in India, a third more in the US, everywhere it is shown, with the "x here" line in the rate hovers. Agreed 12-24; no new text if the running cost's line can be reused.

Goals: none further away. Prices stay a simple rule with one factor a country, the one running costs have.

## Test and run

- moneyRules.test.ts (its upkeep cases, line 145): a network half in France and half in India under the next rules has a factor halfway by upkeep and shares by scaled cost; under today's rules shares and factor are exactly master's (factor 1).
- Typecheck; one game run on `?channel=next` with a small network in India: the station panel, the track panel, the day's total and what an hour takes out of the cash agree. The same save without the query gives master's figures.
- Budget row: App logic, but it is money: Opus. No benchmark. Changelog: none now, part of 0.6's text. Docs: the paragraph on upkeep (grep `upkeep_shares` in docs/) says both rules until T-7795.

## Production files

- `trainworld/app/src/game/income.ts#upkeepScale`
- `trainworld/app/src/game/regionRules.ts#upkeepSharesFor#edgeUpkeepHere#nodeUpkeepHere`
- `trainworld/app/src/game/regionMoney.ts#upkeepShares`
- `trainworld/app/src/game/moneyRules.ts#busUpkeepDay`
- `trainworld/app/src/game/moneyRules.test.ts#*`
- `trainworld/app/src/game/profitEstimate.ts#*`
- `trainworld/app/src/game/today.ts#upkeepToday`
- `trainworld/app/src/game/upgrades.ts#upgradeUpkeep`
- `trainworld/app/src/workers/clockWorked.ts#*`
- `trainworld/app/src/workers/clockMoney.ts#upkeepPerHour#moneyState`
- `trainworld/app/src/workers/clockState.ts#cs`
- `trainworld/app/src/ui/trackPrice.ts#*`
- `trainworld/app/src/ui/Blueprint.tsx`, `trainworld/app/src/ui/inspector/TrackInspector.tsx`, `trainworld/app/src/ui/inspector/StationInspector.tsx`, `trainworld/app/src/ui/inspector/StationUpgrades.tsx` (the upkeep rows and hovers)

About 120 lines, 50 minutes.

## Beside landing 4

T-7929 touches none of these. T-7927 edits regionRules.ts, moneyRules.ts and money.ts where they read `fast`: other items, but the same files, so it goes in before T-7927 starts or after it lands, not during.

**Done when** the cash taken in a day equals the day's total shown, and that equals the sum of the track and station panels, for a network in two countries.
