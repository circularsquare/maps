# T-7997: under the next rules track upkeep follows the trains that run on it

New modes, landing 14 (notes/T-7581-plan.md, "Upkeep by use"), last of three, right after T-7996, whose way of charging a line it uses. Written 12-27 by reading master f22d937a1, nothing run, not checked yet; read it again once T-7996 is in.

Hers, 12-24: figures and rule in the plan's "Upkeep by use"; the train part follows a country's prices and is shown as upkeep. Under the next rules only.

## The rule

**Track costs less a day than it did, and each train pays a little for every km it runs.** In game money: $20k off a km of double track at every level ($10k off for tram track and tram on streets, nothing off busways), and $50 a train-km ($25 a tram). Buses, boats: nothing. So a stretch under 400 trains a day, both ways together, gets cheaper to keep and a busier one dearer.

| Double track, a km a day | Today | Next rules |
|---|---|---|
| Ground | $35k | $15k |
| Viaduct | $50k | $30k |
| Cut and cover | $100k | $80k |
| Bored tunnel | $130k | $110k |
| High speed, ground | $52.5k | $32.5k |
| Tram track, ground | $35k | $25k |
| Tram on streets | $21k | $11k |

The cut comes after a kind's own factor and before the share for single track.

## The model

1. **The cut is a column**, `TrackSpec::upkeep_cut`, real US$ a km: 0 in today's rows; 200, 200, 100, 100, 0, 200 in the next rules'. It has two readers: the simulation's one function for a piece's upkeep (`edge_upkeep`) and the page's `edgeUpkeepAt` (regionRules.ts:174), both (rate times the kind's factor minus the cut) times the track share. In the simulation the factor and the share come as one number (`share_factor`, cost.rs:676, which also gives the page `upkeepSingle` and `upkeepHsr`), so the factor comes out of it for upkeep. Nothing else multiplies a rate by `spec.upkeep` for an amount; the price lists do (trackPrice.ts, `upkeepLines` in format.ts) and take the cut too. The hover's "High speed rail 1.5x" is no longer true at every level (2.2x at ground), so under the next rules high speed gets its own price.
2. **The train part is a share of the line's running cost**, which already is trains times km, hour by hour, at each demand level. A column `TrainSpec::wear_train_km` (0 in today's rows; 0.5, a tram 0.25), and one function `wearOf(line)` on the page and in the clock: running cost at world prices times `wear / (run_train_km + cars x run_car_km)`. No new read of the simulation and no train-km counted a second time.
   It is priced by `upkeepFactorOver` the line's `run` shares (upkeep's factor, not running costs').
3. **The clock**: `regionLines().costs` entries get that share; `settle` adds it to `upkeep` as it adds the running cost to `running`, split by the same `run` shares.
4. **What the page shows**: `upkeepToday`, `dayProfit`, `dayProfitByRegion` add it as T-7996 adds riders. In the profit view a line's train part lies along its own path by length, as its running cost does; the flat part is shared by trains as now.
   The estimate while an edit is being solved (`estimateChange`) counts running cost at once, so it counts this too.

Derived state: none. Nothing saved. Edit time: none; a train-count edit marks no track as changed, since the train part is never in the kept sums of a piece (wasm/kept.rs).

## What it does to an old game

As in T-7996: nothing at the load, the new rates from the next hour. Double track gets cheaper to keep under 400 trains a day, both ways together, at every level and for trams too; single track under 400 times its share of double track's upkeep. The most a km can save is the cut, and there is no limit to what a busy km can add: at 1,000 trains a day it is $30k more than now. The day's sum on the two player saves, and the lines hit most, are in T-7995's table (its step 5).

## Strings for Anita's review (next rules only)

- Track panel and price lists: the rates change by themselves; one new line under them: "$50 per km each train runs" ("$25 per km each tram runs" on tram track; in miles where the game shows miles)
- Money tab, Upkeep hover: the same line, and high speed's own prices in place of "High speed rail 1.5x"

## Test and run

- A table test: every kind at every level, double and single, under both rules sets, in the simulation; the page's `edgeUpkeepAt` against the same table.
- A line of known length and trains: its train part a day is train-km times $50 times the country's factor, and 0 for a bus.
- Settle over a day: the ledger's upkeep is the flat total plus both parts.
- Rust suite plain and with `--next`; typecheck; one game run as in T-7996, reading a quiet line and a busy one before and after.
- Budget row: App logic, plus Rust tests. No benchmark.

## Production files

- `trainworld/sim/src/track/params.rs#*`, `trainworld/sim/src/track/cost.rs#share_factor#track_factor`, `trainworld/sim/src/track/wasm/money.rs#edge_upkeep#money_params`, `trainworld/sim/src/app_tables.rs#*`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*`
- `trainworld/app/src/game/trackSpecs.ts`
- `trainworld/app/src/workers/clockMoney.ts#regionLines#settle`
- `trainworld/app/src/game/regionRules.ts#*`, `trainworld/app/src/game/profitEstimate.ts#*`, `trainworld/app/src/game/today.ts#upkeepToday`, `trainworld/app/src/game/stretchMoney.ts#*`
- `trainworld/app/src/game/format.ts#*`, `trainworld/app/src/ui/trackPrice.ts#*`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`

About 160 lines, 60 minutes, Opus.

**Done when** the track panel, the line panel, the profit view and the day's ledger agree under the next rules, and published play charges to the cent what it does on master.
