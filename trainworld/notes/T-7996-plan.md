# T-7996: under the next rules a station's upkeep follows its riders

**Agreed while building (orchestrator, 12-27).** The rider part of a stop without a stretch of its own (a bus's way back, a stop just removed) is spread over the whole line in the profit view, as its fares are. The words are "boards or disembarks" and "boarding or disembarking" (docs/text-style.md), not "gets on or off"; the blueprint hover's second line stays "Underground station:" ("Underground:" didn't fit on one line either). The doc part has its own heading, "Station upkeep by riders". The guess after an edit expects too few new riders, as on master: not part of this task.


New modes, landing 14 (notes/T-7581-plan.md, "Upkeep by use"), second of three, after T-7983 (upkeep by country, on master). Written 12-27 by reading master f22d937a1, nothing run. Checked 12-27 (notes/T-7996-check.md): the simplest model; its fixes are folded in. After T-7930, on master.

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

1. **Rates in one place**, params.rs: `UpkeepRates { station, station_under, port, stop, bus_station, rider, rider_stop, rider_bus }` in two rows, today's (500, 2000, 100, 50, 50, 0, 0, 0) and the next rules' (100, 400, 20, 20, 10, 0.10, 0.05, 0.02), real US$, read through one function that asks the rules set as `TrainType::spec` does. The five constants stay as the values of today's row, since the wiki reads them. `station_upkeep` (cost.rs:636, wasm/money.rs:644), `port_upkeep()` and the bus station's read it. `TrackSpec::station_upkeep: Some(50)` stands on tram track and on the busway alike, which the next rules price apart (20 and 10): the row names which of the rates it takes (station, tram stop, bus station), not a yes or no. `money_params` sends all eight; the page's `TRAM_STOP_UPKEEP` constant (app_tables.rs:71 writes it) goes; its readers are regionRules.ts:182 and StationInspector.tsx:520, through trackKinds.ts:7. The new fields join `MoneyTerms` and `termsOf` (moneyRules.ts:51).
2. **moneyRules.ts**: `LineMoney` gets `use: number[]`, US$M an hour in each period, beside `perHour`. `incomeLine` works it out from `dm.board` and `dm.alight` (one period, one stop: `atStop`, both runs): the sum over the stops of riders on and off times `riderRate(station, line)` times `upkeepScale` (game/income.ts) of the country of the stop's `stationZone`, 0 in an inactive city, times the economy. (`upkeepScaleAt` is in regionRules.ts, which imports this file.) `riderRate` is the table's last column by the station's kind; a bus line pays only at bus stations. Where a cached result has no `alight`, boardings count twice (over a day as many get off as on). A line that keeps its last income (`old`) keeps its `use` with it; `ownMoney` carries it through. `Income` gets the sum, `use`. No memo needs the list of inactive cities in its key (the check asks for it in three): the list changes only while a game opens (inactiveCities.ts), and an opened game has a new world and new demand views, which every one of them is keyed on. The sum over one line's stops is one function by stop, since the station panel and the profit view read single stops.
3. **The clock**: `pay` fills `cs.lineUse` beside `cs.lineIncome`; `settle` adds each line's hour to `upkeep` in the day, the hour and the cash, by the same share of the hour as fares (`df`); its split by region is the line's `ride` shares, which are by where its riders board. No new kind of share.
4. **`unsettleAfter`** (a load whose clock is behind its ledgers) works the upkeep out again as if it drained evenly, which the rider part doesn't. **Published play keeps that way, unchanged, until the switch goes** (the orchestrator, 12-27), so it stays to the cent in every case. Under the next rules alone it gives back what the later entries hold, as it does for fares; that also ends the small slip T-7983 left there (those minutes given back at world prices). On such a load the next rules charge the rest of the clock's own hour a second time, as its fares are paid a second time today, and don't give back an entry older than the 48 hours kept. T-7795, which removes the switch, takes the old way out.
5. **What the page shows.** Everything reads step 2's figure:
   - `upkeepToday` (today.ts:227) takes the line's `use` a day as an argument and adds it to the flat share. **Each caller takes `use` from where it takes its fares**, so the two are always of one day:
     - the line panel (schedule.tsx:700), the Lines tab (LinesTab.tsx:231) and station lines (stationLines.ts:20) pair it with `d.dayFares`, the line's own day today. The clock's answer behind that figure (`today`, read at today.ts:292) gets `dayUse` beside `dayFares`, from `cs.lineUse`;
     - the edit note (editNote.ts:124) has its `inc`; achievements (achievements.ts:646) takes `incomeByDay[0]`, the weekday, as its running cost is.
   - `dayProfit` and `dayProfitByRegion` (profitEstimate.ts): minus `Income.use`; by region each line's by its `ride` shares, as `settle` splits it, or the rest at the end puts it all outside every region. The leaderboard's profit is this figure.
   - The profit view (stretchMoney.ts, "each built station between the running lines"): the flat part is shared as now; a line's rider part at a stop goes to that line whole. The loop skips bus lines (stretchMoney.ts:243), which now pay at bus stations: they join `busFigs` there.
   - The station panel (StationInspector.tsx:510): the flat amount plus what the lines' riders pay there, on the shown day's kind (an average day reads the weekday, as editNote.ts:159 does), 0 in an inactive city.
   - **The quick guess while an edit is being solved** ("Estimated +$X profit/day", after a trains, headway or cars edit) counts it too. Changed 12-27: this plan left it out as a few percent of fares, and T-7995 measured 7.5% on the typical save and 12.1% on the big one. The riders are there already: `estimateChange` works out each line's change in boardings from the last settled ones, for the fares. So:
     - `estimateBase` keeps one more number a line: its `use` a day over its boardings a day (US$ a boarding, 0 with no boardings), from the same `inc` and `board` it reads now.
     - `estimateChange` multiplies each line's change in boardings by it, into a new field `ProfitEstimate.upkeep`. Per line, not a network mean as fares have: a line's own stations and countries set it.
     - The guess is fares minus running costs minus upkeep (editNote.ts `estimate`), and it compares `upkeep` too when it asks whether the guess changed. The hover gets a line of its own for it.
     - No new calculation and nothing asked of the simulation. T-7997 adds the trains' part to the same field.
     What still jumps when the trips are final is what jumps today: the guess knows only the edited lines' waiting times, not riders who change lines or crowding. The rider part follows that same guess of riders, so it adds no jump of its own beyond its share of theirs. Left out, every guess that gains riders would have been too high by about 7.5% to 12% of the fares it adds. Under today's rules `use` is 0, so the guess is what it was.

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

New keys beside the old ones, chosen by whether the rider rate is above 0: the old are translated and stay as they are. The station panel has no line for tram stops today (they read the station's); it gets one.

- Station panel hover: "Stations cost $10k per day and $10 each time a rider gets on or off. Underground stations cost $40k per day." (tram stop, bus station and port the same way: "Tram stops cost $2k per day and $5 each time a rider gets on or off.")
- Price lists while building (`trackInspector.upkeepStation`, `upkeepStationUnder`): "Station: $10k per day, $10 per rider on or off", "Underground station: $40k per day, $10 per rider on or off"
- Edit note's hover while estimating (new), after "Fares about +$12k per weekday": "Upkeep about {change} {day}"; left out under $500, as the other two are
- Money tab, Upkeep hover (`format.upkeepLines`): the station line reads the same.

Changelog: none, it is 0.6's text. The wiki's upkeep page changes with 0.6, when the switch goes.

## Test and run

- One table test beside moneyRules' own: a line with a train station, an underground one, a tram stop, a port, a bus station and a bus at a train station, and one stop in an inactive city: `use` as the table says, times the country's factor; 0 everywhere under today's rules.
- A new clockMoney.test.ts, as no test reads that file yet: over one whole day, what the ledger's upkeep grew by is the flat total plus the lines' `use`, and under the next rules `unsettleAfter` gives back exactly what was charged. Under today's rules it gives back what it does on master.
- Both new tests' comments cite docs/track-and-service.md "Blueprint, trains and running costs".
- Rust: today's and the next row through `upkeep()`; suite plain and with `--next`; typecheck. Four tests hold today's figures and fail with `--next`: ground_tests.rs:293 and :325, inactive_tests.rs:289, bus_tests.rs:1075. They assert both rows; no expected result under today's rules changes.
- One game run on `?channel=next` with the typical save: the station panel, the line panel and the profit view add up to the same; the day's ledger against `dayProfit`. Then published play on the same save: every figure as on master. One screenshot of a station panel's hover.
- In that game, one more headway edit on a busy line: the guess's three parts in the hover add up to it, and the report gives the guess and the settled figure side by side.
- Budget row: App logic, plus Rust tests. No benchmark.

## Production files

- `trainworld/sim/src/track/params.rs#*`, `trainworld/sim/src/track/cost.rs#station_upkeep`, `trainworld/sim/src/app_tables.rs#*`
- `trainworld/sim/src/track/wasm/money.rs#money_params#station_upkeep#port_upkeep`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs`
- `trainworld/sim/src/track/wasm/tests/ground_tests.rs`
- `trainworld/sim/src/track/service/inactive_tests.rs`
- `trainworld/sim/src/track/wasm/bus_tests.rs`
- `trainworld/app/src/game/trackSpecs.ts`, `trainworld/app/src/game/trackKinds.ts`
- `trainworld/app/src/workers/protocolState.ts#*`, `trainworld/app/src/workers/clockState.ts#*`
- `trainworld/app/src/workers/clockWorked.ts#pay`, `trainworld/app/src/workers/clockMoney.ts#settle#unsettleAfter#regionLines`, `trainworld/app/src/workers/clockQueries.ts` (the `today` answer), `trainworld/app/src/workers/clockMoney.test.ts` (new)
- `trainworld/app/src/game/moneyRules.ts#*`, `trainworld/app/src/game/regionRules.ts#*`
- `trainworld/app/src/game/profitEstimate.ts#*`, `trainworld/app/src/game/today.ts#*`, `trainworld/app/src/game/stretchMoney.ts#*`, `trainworld/app/src/game/editNote.ts#*`, `trainworld/app/src/ui/EditNote.tsx#estimateTip`, `trainworld/app/src/game/achievements.ts`, `trainworld/app/src/ui/stationLines.ts`, `trainworld/app/src/ui/LinesTab.tsx`, `trainworld/app/src/ui/inspector/schedule.tsx`
- `trainworld/app/src/ui/inspector/StationInspector.tsx#*`, `trainworld/app/src/ui/trackPrice.ts#stationUpkeepLine`, `trainworld/app/src/game/format.ts#*`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, `trainworld/docs/ui-map.md` ("Estimating")

About 300 lines, 95 minutes, Opus (money that is charged and shown in eight places). Not beside T-7997.

**Done when** under the next rules what is charged for a day equals what the panels say, a quiet station costs $10k and a busy one more, and published play charges to the cent what it does on master, a load whose clock is behind its ledger included.
