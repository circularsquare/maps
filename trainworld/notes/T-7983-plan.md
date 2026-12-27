# T-7983: under the next rules upkeep follows a country's prices

Landing 14 of the new modes (notes/T-7581-plan.md, "Upkeep by use"), first of three. Hers, 12-24: "yes upkeep per rider and per train should fllow country prices", with France as the country whose prices today's upkeep is. The other two (stations by riders, track by trains) build on it. App only. Written 12-27 by reading, nothing run; checked 12-27 (notes/T-7983-check.md, pass with fixes), rewritten with every finding looked up in the code.

Under the next rules only. Published play charges and shows what it does today.

## The rule

**What a thing costs to keep is its world price times its country's factor: the country's running-cost factor over France's.** France pays today's upkeep, the US 1.35, China 0.53, India 0.23. Outside every country, or in one without an income figure, the factor is 1.

What is there today: the simulation gives one total for the network at world prices (`api.upkeep()[0]`). The clock worker charges it evenly through the day (clockMoney.ts `upkeepPerHour`, `settle`) and splits it between regions by `cs.upkeep`, shares worked out in game/regionRules.ts `upkeepSharesFor` by going over every built piece, station and bus route with its region. The country is known exactly there and nowhere in the simulation, which has no countries.

**What a hover shows, one way everywhere:** a price list keeps the world price and gets a line under it, "Upkeep in India: 0.23x", as Running trains has "Running costs in India: 0.17x". An amount for one thing (a station's day, a pick's total, an upgrade you are about to buy) is what will be charged, already scaled.

## The model

- **game/income.ts** `upkeepScale(country)`: 1 under today's rules and where `GDP[country]` is missing (not only where there is no country: `runScale` answers 1 for an unknown one, which over France's would be 1.35), else `runScale(country) / runScale("FR")`. The one copy of the rule. `runFactorOf` takes the scale as an argument (default `runScale`), so a line's upkeep factor is the same function.
- **game/regionRules.ts** `upkeepSharesFor` adds each place's upkeep times `upkeepScale` of its region's country and returns `{ shares, factor }`: `factor` is the scaled sum over the unscaled one, both taken after the inactive cities are out, 1 with nothing built. The same single pass.
  `upkeepScaleAt(zone)` is the scale of a region. `edgeUpkeepHere` and `nodeUpkeepHere` multiply by it, bought upgrades included. New `busUpkeepHere(w, line, m, plan?)`: a route's upkeep over the regions its road is in (`busKmByRegion`), inactive ones as `paidShare` has them; the three places that write out `busUpkeepDay(...) * economy * paidShare` use it.
- **The clock worker** keeps `cs.upkeepFactor` beside `cs.upkeep`. `upkeepPerHour()` and `moneyState().upkeep.total` are the simulation's total times it.

Dropped as worse: a factor per place in the simulation (a second copy of the regions, and work on every edit); a factor per region in the ledger (each reader would multiply again).

## Steps

1. The model above. game/regionMoney.ts `upkeepShares` takes `.shares`.
2. **One setter in clockWorked.ts**, `setUpkeep({ shares, factor })`: writes both and calls `sendMoney()` when the factor changed. `work()` (:155) and `inactiveAtLoad` (:174) use it, `forgetWorked` (:73) sets `[]` and 1. The page's total would otherwise stay stale after a load, an edit or outlines arriving: nothing else posts the money then.
3. **At a load.** `inactiveAtLoad` (called right after `sendState()`, clockMain.ts:894) goes on today only for a game with an inactive city. Under the next rules it works the shares and factor out for every game, or a network in India would pay four times too much until its first trips are in, which on a big save is minutes. The money `sendState()` has just posted has factor 1; the setter posts the right one in the same step. Dropping an emptied inactive city stays as it is.
   **Before that**, clockSaveOpen.ts:414 `unsettleAfter` asks `upkeepPerHour()`: set `cs.upkeepFactor = 1` beside `cs.lineShares = new Map()` (:413), or it would use the last game's. That gives back the few minutes a pulled-back clock settled at the world price, off by less than an hour's upkeep; running costs are given back at the world price there today for the same reason.
4. **After an edit** the total moves at once and the factor with the next working-out, as the shares do today. The error is what one edit moves the mix of countries.
5. **A line's share.** game/today.ts `upkeepToday` is `st.upkeep` (the simulation's split) times the line's factor over the regions it runs in (`lineUpkeepFactor`, game/regionMoney.ts, beside `lineRunFactor`). game/editNote.ts:123 reads `st.upkeep` by hand and goes through `upkeepToday`. A line across a border shows a slightly approximate share; what is charged is right.
6. **Amounts for one thing**, by the three `...Here` functions:
   - game/stretchMoney.ts:138, a bus route in the map's profit view (its track and stations already go through them), and ui/Blueprint.tsx:189.
   - Upgrades: `upgradeUpkeep` (game/upgrades.ts:51) takes the scale as a third argument. Its callers give the station's: `priceLines(price, scale)` and the passage range in ui/inspector/StationUpgrades.tsx (:28, :221), and "Build all" in ui/inspector/CrowdingUpgrades.tsx:84, which adds up station by station in place of multiplying the summed price. StationInspector.tsx:520's "Upgrades add" amount too.
7. **Price lists get the line**: one helper in game/format.ts, `upkeepHereLines(countries)`: a line for each different country whose factor isn't 1, none in published play. Used by
   - the Money tab's Upkeep row (ui/MoneyTab.tsx:412, the `country` Running trains uses at :407);
   - the station panel's Upkeep hover (StationInspector.tsx:514 to :520), the station building's rate a m² (StationUpgrades.tsx:155) and the busway-lanes hover (BusInspector.tsx:421, the route's countries);
   - the track panel, blueprint total and Select bar (ui/trackPrice.ts `trackUpkeepLines` takes the countries of the pieces it lists; TrackInspector.tsx:52, Blueprint.tsx:192 pass them, the blueprint's stations included).
   The elevation buttons' "1.0x upkeep" compares levels and doesn't change.
8. **Looked at, nothing to do**: the loan (reads the ledger), points (no upkeep), achievements, station lists and the Lines tab (through `upkeepToday`), the day's history, Cities and the top bar (the ledger), the map's profit hover (stretchMoney's figures).

## Saves and derived state

The ledger holds money paid, in the save today; nothing new is saved. Derived state: `cs.upkeepFactor`, written only by `setUpkeep` with `cs.upkeep`, and by the two resets named above. Edit time: no new pass; two sums in a loop that runs already.

## What a player sees

Published game: nothing. Next rules: upkeep about half in China, a quarter in India, a third more in the US, everywhere it is shown. Agreed 12-24.

String for her review, new: `format.upkeepHere` "Upkeep in {name}: {factor}". In 16 languages through `checks/l10n.mjs`.

Goals: none further away. Prices stay a simple rule with one factor a country, the one running costs have.

## Test and run

- moneyRules.test.ts, its upkeep cases (:145), under both channels (`setChannel`, as buses.test.ts does): live gives factor 1 and exactly today's shares; next, half the upkeep in France and half in India, gives 0.615 and shares of 0.81 and 0.19; an unknown country gives 1. `npm run test:ts --prefix trainworld/app src/game/moneyRules.test.ts`.
- Typecheck, and one game run: build a small network in India without the query and note its figures (they are master's), then load a copy of that save on `?channel=next` (a next save doesn't open in published play). There the station panel, track panel, day's total and what an hour takes out of the cash agree, from the first second after the load. One screenshot of the station panel's hover.
- Budget row: App logic, but it is money: Opus. No benchmark. Changelog: none now, part of 0.6's text.

## Production files

- `trainworld/app/src/game/income.ts#runFactorOf#upkeepScale`
- `trainworld/app/src/game/regionRules.ts#upkeepSharesFor#edgeUpkeepHere#nodeUpkeepHere#busUpkeepHere#upkeepScaleAt`
- `trainworld/app/src/game/regionMoney.ts#upkeepShares#lineUpkeepFactor`
- `trainworld/app/src/game/today.ts#upkeepToday`
- `trainworld/app/src/game/editNote.ts#*`
- `trainworld/app/src/game/stretchMoney.ts#*`
- `trainworld/app/src/game/upgrades.ts#upgradeUpkeep`
- `trainworld/app/src/game/format.ts#upkeepHereLines`
- `trainworld/app/src/game/moneyRules.test.ts#*`
- `trainworld/app/src/workers/clockWorked.ts#*`
- `trainworld/app/src/workers/clockMoney.ts#upkeepPerHour#moneyState`
- `trainworld/app/src/workers/clockSaveOpen.ts#*`
- `trainworld/app/src/workers/clockState.ts#cs`
- `trainworld/app/src/ui/trackPrice.ts#trackUpkeepLines`
- `trainworld/app/src/ui/MoneyTab.tsx#*`
- `trainworld/app/src/ui/Blueprint.tsx#*`
- `trainworld/app/src/ui/inspector/TrackInspector.tsx#*`
- `trainworld/app/src/ui/inspector/StationInspector.tsx#*`
- `trainworld/app/src/ui/inspector/StationUpgrades.tsx#*`
- `trainworld/app/src/ui/inspector/CrowdingUpgrades.tsx#*`
- `trainworld/app/src/ui/inspector/BusInspector.tsx#*`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/track-and-service.md` (the Upkeep paragraph, line 2742: both rules until T-7795)

About 160 lines, 60 minutes.

## Beside other work

T-7929 touches none of these. T-7927 edits regionRules.ts, stretchMoney.ts, format.ts and MoneyTab.tsx where they read `fast`: other items in the same files, so this goes in before T-7927 starts or after it lands. The Modes tasks (T-7979 to T-7981) meet it only in Blueprint.tsx and StationInspector.tsx, in other items.

**Done when** the cash taken in a day equals the day's total shown, and that equals the sum of the track and station panels, for a network in two countries, and grep finds no `st.upkeep` outside game/today.ts.
