# T-7996: under the next rules a station's upkeep follows its riders

New modes, landing 14 (notes/T-7581-plan.md, "Upkeep by use"), second of three, after T-7983 (upkeep by country, on master). Written 12-27 by reading master f22d937a1, nothing run, not checked yet.

Hers, 12-24: station upkeep by riders is in ("ok sure"); its figures "seem ok"; the rider part follows a country's prices. Under the next rules only; published play charges and shows what it does today.

## The rule

**A station costs a small flat amount a day, and each time a rider gets on or off a train there the line pays a little more, at the country's prices.** Riders changing trains count. In game money:

| Station | Flat a day | Each rider on or off | Flat today |
|---|---|---|---|
| Train, monorail | $10k | $10 | $50k |
| the same, underground | $40k | $10 | $200k |
| Port | $2k | $10 | $10k |
| Tram stop | $2k | $5 | $5k |
| Bus station | $1k | $2 | $5k |
| Street bus stop | free | free | free |

A bus's riders at a train station pay nothing there, as its line pays no share of that station today. A stop in a city that isn't active is free. Upgrades keep their upkeep. A station with one platform keeps its 0.6 on the flat part only (mine: the riders are real either way).

## The model: the rider part is a second figure beside a line's fares

Fares already are, for each line, an amount an hour in each demand period and kind of day, worked out from the line's figures, held as last earned while an edit is being solved, and paid hour by hour (`incomeFor`, `pay`, `settle`). The rider part comes from the same figures, so it takes the same way: one more field, no sum of its own to keep in step. It is paid in the hours its riders travel, not evenly through the day as the flat part is.

1. **Rates in one place**, params.rs: `UpkeepRates { station, station_under, port, stop, bus_station, rider, rider_stop, rider_bus }` in two rows, today's (500, 2000, 100, 50, 50, 0, 0, 0) and the next rules' (100, 400, 20, 20, 10, 0.10, 0.05, 0.02), real US$, read through one function that asks the rules set as `TrainType::spec` does. The five constants stay as the values of today's row, since the wiki reads them. `station_upkeep` (cost.rs:636, wasm/money.rs:644), `port_upkeep()` and the bus station's read it. Tram track's `station_upkeep: Some(..)` says only that it is a stop, so it becomes a flag or goes. `money_params` sends all eight; the page's `TRAM_STOP_UPKEEP` constant (app_tables.rs:71 writes it) goes; its readers are regionRules.ts:182 and StationInspector.tsx:520.
2. **moneyRules.ts**: `LineMoney` gets `use: number[]`, US$M an hour in each period, beside `perHour`. `incomeLine` works it out from `dm.board` and `dm.alight` (one period, one stop: `atStop`, both runs): the sum over the stops of riders on and off times `riderRate(station, line)` times `upkeepScale` (game/income.ts) of the country of the stop's `stationZone`, 0 in an inactive city, times the economy. (`upkeepScaleAt` is in regionRules.ts, which imports this file.) `riderRate` is the table's last column by the station's kind; a bus line pays only at bus stations. Where a cached result has no `alight`, boardings count twice (over a day as many get off as on). A line that keeps its last income (`old`) keeps its `use` with it; `ownMoney` carries it through. `Income` gets the sum, `use`. Its kept lines must be redone when the list of inactive cities changes: `kept.start`'s key is the fares and the zone outlines today, so the list joins it.
3. **The clock**: `pay` fills `cs.lineUse` beside `cs.lineIncome`; `settle` adds each line's hour to `upkeep` in the day, the hour and the cash, by the same share of the hour as fares (`df`); its split by region is the line's `ride` shares, which are by where its riders board. No new kind of share.
4. **`unsettleAfter`** (a load whose clock is behind its ledgers) works the upkeep out again as if it drained evenly, which it no longer does. It gives back what the later entries hold, as it does for fares, and the replay goes. That also ends the small slip T-7983 left there (those minutes given back at world prices).
5. **What the page shows.** Everything reads step 2's figure:
   - `upkeepToday` (today.ts:227): the flat share as now plus the line's `use` over the shown day's kind. The line panel, the Lines tab, station lines, the edit note and achievements all call it.
   - `dayProfit` and `dayProfitByRegion` (profitEstimate.ts): minus `Income.use`. The leaderboard's profit is this figure.
   - The profit view (stretchMoney.ts, "each built station between the running lines"): the flat part is shared as now; a line's rider part at a stop goes to that line whole.
   - The station panel (StationInspector.tsx:510): the flat amount plus what the lines' riders pay there.
   - Not the quick guess shown while an edit is being solved (`estimateChange`): it counts fares by minutes saved, and this is at most a few percent of them.

Derived state: one field on a table that exists, `cs.lineUse`. Nothing new saved. Edit time: a few sums a stop on lines whose figures changed, where the fares are worked out already.

## What it does to an old game

Lines keep running and nothing is charged at the load: a game made before 0.6 takes the new rates from its next hour on. In published play that day is 0.6's. Whether a station gets cheaper goes by its riders on and off a day, everywhere alike, since the country's factor is on both parts:

| Station | Cheaper than now under |
|---|---|
| Train, monorail | 4,000 |
| the same, underground | 16,000 |
| Port | 800 |
| Tram stop | 600 |
| Bus station | 2,000 |

What that adds up to on the typical and the big player save, a day and by line, is T-7995's table (its step 5), worked out before this lands. It holds nothing up: the figures are hers, and what may still change is settled at landing 19.

## Strings for Anita's review (next rules only; published keeps its own)

- Station panel hover: "Stations cost $10k per day and $10 each time a rider gets on or off. Underground stations cost $40k per day." (tram stop, bus station and port the same way: "Tram stops cost $2k per day and $5 each time a rider gets on or off.")
- Price lists while building (`trackInspector.upkeepStation`, `upkeepStationUnder`): "Station: $10k per day, $10 per rider on or off", "Underground station: $40k per day, $10 per rider on or off"
- Money tab, Upkeep hover (`format.upkeepLines`): the station line reads the same.

Changelog: none, it is 0.6's text. The wiki's upkeep page changes with 0.6, when the switch goes.

## Test and run

- One table test beside moneyRules' own: a line with a train station, an underground one, a tram stop, a port, a bus station and a bus at a train station, and one stop in an inactive city: `use` as the table says, times the country's factor; 0 everywhere under today's rules.
- In the clock's settle test: over one whole day, what the ledger's upkeep grew by is the flat total plus the lines' `use`, and `unsettleAfter` gives back exactly what was charged.
- Rust: today's and the next row through `upkeep()`; suite plain and with `--next`; typecheck.
- One game run on `?channel=next` with the typical save: the station panel, the line panel and the profit view add up to the same; the day's ledger against `dayProfit`. Then published play on the same save: every figure as on master. One screenshot of a station panel's hover.
- Budget row: App logic, plus Rust tests. No benchmark.

## Production files

- `trainworld/sim/src/track/params.rs#*`, `trainworld/sim/src/track/cost.rs#station_upkeep`, `trainworld/sim/src/app_tables.rs#*`
- `trainworld/sim/src/track/wasm/money.rs#money_params#station_upkeep#port_upkeep`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*`
- `trainworld/app/src/game/trackSpecs.ts`, `trainworld/app/src/game/trackKinds.ts`
- `trainworld/app/src/workers/protocolState.ts#*`, `trainworld/app/src/workers/clockState.ts#*`
- `trainworld/app/src/workers/clockWorked.ts#pay`, `trainworld/app/src/workers/clockMoney.ts#settle#unsettleAfter#regionLines`
- `trainworld/app/src/game/moneyRules.ts#*`, `trainworld/app/src/game/regionRules.ts#*`
- `trainworld/app/src/game/profitEstimate.ts#*`, `trainworld/app/src/game/today.ts#upkeepToday`, `trainworld/app/src/game/stretchMoney.ts#*`
- `trainworld/app/src/ui/inspector/StationInspector.tsx#*`, `trainworld/app/src/ui/trackPrice.ts#stationUpkeepLine`, `trainworld/app/src/game/format.ts#*`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`

About 250 lines, 75 minutes, Opus (money that is charged and shown in seven places). Not beside T-7997.

**Done when** under the next rules what is charged for a day equals what the panels say, a quiet station costs $10k and a busy one more, and published play charges to the cent what it does on master.
