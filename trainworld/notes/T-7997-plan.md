# T-7997: under the next rules track upkeep follows the trains that run on it

**Second check, 12-27 (notes/T-7997-check2.md: simplest, PASS WITH FIXES). These win over the text below:**
1. **Tram stops, today's rules equal to the bit.** Don't store 2/75 as a share: `(2/75) * 90` isn't `2 * 90 / 75` in the last digit. `station_flat` is `Option<(f64, Option<f64>)>`: without the second number, today's exact `flat * at(level) / at(GROUND)`; with it (both tram kinds under the next rules, 4 and 0.2), the ground price at ground and that share of a train station's price at every other level, blended between.
2. **T-7996 is ahead of this** (station upkeep by riders) and has already split texts and tests: change `format.upkeepLinesRiders` (keep its {rider} line; viaduct $30k, 0.5x/2.7x/3.7x, high speed $55k, wear per shown distance unit) and leave `format.upkeepLines` alone.
3. In ground_tests.rs its branches exist: under --next also update `xo`, `turn`, `unrun`, `xo2`, the array `[1.44, 1.07, 0.37, 0.74, 0.7]` and the track loop of `upkeep_is_cheaper_for_track_that_stays_on_the_ground` for the $20k cut.
4. In clockMoney.ts train wear drains evenly over the day (`* dc`, like costs), not by fares like the rider part, and stays out of `lineDayEntry[2]` (running cost only). In `regionLines()` read `carsFit` first, then `cars`, and the line's type (255 for bus and ferry).
5. stretchMoney.ts: the memo's key takes `lineUpkeepFactor(l.num)` beside `lineRunFactor(l.num)`.
6. T-7930 is on master; run single app tests by file name (`src/...test.ts`), never the whole suite.

New modes, landing 14 (notes/T-7581-plan.md, "Upkeep by use"), last of three, right after T-7996, whose way of charging a line it uses. Written 12-27 by reading master f22d937a1, nothing run. Checked 12-27 (notes/T-7997-check.md): the simplest model; its six fixes are folded in. **After T-7930 and T-7996**; read it again once T-7996 is in.

Hers, 12-24: figures and rule in the plan's "Upkeep by use"; the train part follows a country's prices and is shown as upkeep. Under the next rules only.

**Added 12-27: the tram stop's price** (below, "Tram stops cost more to construct"). It is here because this landing adds a column to the same table of track kinds. The check hasn't seen that part.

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

1. **The cut is a column**, `TrackSpec::upkeep_cut`, real US$ a km: 0 in today's rows; 200, 200, 100, 100, 0, 200 in the next rules'. It has two readers: the simulation's one function for a piece's upkeep (`edge_upkeep`) and the page's `edgeUpkeepAt` (regionRules.ts:174), both (rate times the kind's factor minus the cut) times the track share. In the simulation the factor and the share come as one number (`share_factor`, cost.rs:676, which also gives the page `upkeepSingle` and `upkeepHsr`), so the factor comes out of it for upkeep. Nothing else multiplies a rate by `spec.upkeep` for an amount. The price lists do, step 5.
2. **The train part is a share of the line's running cost**, which already is trains times km, hour by hour, at each demand level. A column `TrainSpec::wear_train_km` (0 in today's rows and for the three boats in both; 0.5, a tram 0.25; a rubber-tyred train 0.5, and 0 for a cable car's cabin if T-7883 is in, with `upkeep_cut` 0 on the cable's track), and one function `wearOf(line)` on the page and in the clock: running cost at world prices times `wear / (run_train_km + cars x run_car_km)`. No new read of the simulation and no train-km counted a second time.
   The cars are `LineStats.cars`, what the line runs, never `LineInput.cars`, what was asked (0 where the game picks); the running cost is `l.runCost` now, not `todayService`'s, so both are of one service.
   It is priced by `upkeepFactorOver` the line's `run` shares (upkeep's factor, not running costs'), **once**: in the clock from `line_run_rates`, before `runFactorOf`; on the page added beside `st.upkeep` times `lineUpkeepFactor`, never inside it.
3. **The clock**: `regionLines().costs` entries get that share; `settle` adds it to `upkeep` as it adds the running cost to `running`, split by the same `run` shares.
4. **What the page shows**: `upkeepToday`, `dayProfit`, `dayProfitByRegion` add it as T-7996 adds riders. In the profit view a line's train part lies along its own path by length, as its running cost does; the flat part is shared by trains as now.
   The estimate while an edit is being solved (`estimateChange`) counts running cost at once, so it counts this too, in `ProfitEstimate.upkeep`, which T-7996 adds for the riders' part, with the trains' part a day then in `EstimateBase`. The edit note's hover has a line for it since T-7996, so nothing called running cost is partly upkeep.
5. **The hovers' prices add up.** Today they give a level's base rate and what a kind multiplies it by ("Ground: $35k per km per day", "High-speed track: 1.5x"). After a cut no kind is a multiple of another at every level.
   - `trackUpkeepLines` (trackPrice.ts): under the next rules one line for each kind and level present, at its own rate: (rate times the kind's factor minus the cut). The multiple for single track or 4 tracks stays: it comes after the cut and is still true.
   - `upkeepLines` (format.ts, the Money tab): the viaduct's rate and the levels' multiples after regular track's cut ($30k; 0.5x, 2.7x, 3.7x), and high speed at its own price.
   - The level buttons' "0.7x upkeep" (`upkeepMult`) reads `edgeUpkeep` and follows by itself.
   - The track panel's Upkeep is the flat part. Its hover says that lines pay for their trains on top (strings below).

## Tram stops cost more to construct (next rules only)

Hers, 12-24: "i do feel like tram station construction costs are bit too cheap. i think we could maybe double them. idk." And later that day: "should we juts raise elevated and underground tram station construction cost to be like 20% of train station elevated and underground cost? they still feel a bit too low to me." So $4M at ground ($2M now), $18M on a viaduct one level up ($2.4M now), $25M one level down ($3.3M now).

`TrackSpec::station_flat` holds two numbers in place of one: the price at ground, and the share of a train station's price (50 plus `STATION_LEVEL_200`) at every other level, blended between levels as today. Today's rows and the busway's in both: 2 and 2/75, which is today's price at every level. Both tram kinds in the next rules: 4 and 0.2. `station_cost_k` (cost.rs) is its one reader. A test holds the price at levels -2 to 2 for a tram stop under both rules and for a BRT station, which doesn't change.
A running game pays nothing for the stops it has. docs/track-and-service.md "A stop is a station with a 20 to 80 m platform" gets the next rules' prices. No new text.

Derived state: none. Nothing saved. Edit time: none; a train-count edit marks no track as changed, since the train part is never in the kept sums of a piece (wasm/kept.rs).

## What it does to an old game

As in T-7996: nothing at the load, the new rates from the next hour. Double track gets cheaper to keep under 400 trains a day, both ways together, at every level and for trams too; single track under 400 times its share of double track's upkeep. The most a km can save is the cut, and there is no limit to what a busy km can add: at 1,000 trains a day it is $30k more than now. The day's sum on the two player saves, and the lines hit most, are in T-7995's table (its step 5).

## Strings for Anita's review (next rules only)

- Track panel and price lists, regular track (the words of today, new figures): "Ground: $15k per km per day"
- The same, other kinds (new): "High-speed track, ground: $32.5k per km per day", and so for "Tram track", "Tram track on streets", "Monorail track", "Busway"; the levels are "ground", "viaduct", "cut and cover", "bored tunnel". It takes the place of "High-speed track: 1.5x"
- Track panel, after "The lines here share it by their trains per day." (new): "Lines also pay $50 per km each train runs." On tram track "Lines also pay $25 per km each tram runs." In miles where the game shows miles
- Money tab, Upkeep hover: "High speed rail 1.5x" becomes "High speed rail $55k per km of viaduct per day"; and last, "$50 per km each train runs, $25 per km each tram runs"
- Edit note's hover (reused, T-7996's): "Upkeep about {change} {day}"

## Test and run

- A table test: every kind at every level, double and single, under both rules sets, in the simulation; the page's `edgeUpkeepAt` against the same table.
- A line of known length and trains: its train part a day is train-km times $50 times the country's factor, and 0 for a bus.
- Settle over a day: the ledger's upkeep is the flat total plus both parts.
- `ground_tests.rs` holds today's figures (`upkeep_is_cheaper_for_track_that_stays_on_the_ground`, `upkeep_of_a_ten_km_line_and_its_shares`) and fails with `--next`: both assert both rule sets. No expected result under today's rules changes.
- **Published play to the cent**, shown twice: a test that every cut and every wear is 0 in today's rows, and one run without `?channel=next` on the typical save beside the same on master: `m.upkeep`, `dayProfit` and a whole day's ledger, equal.
- Commands: `agent_cargo.py test write_track_specs --ignored`, `test --full`, `test --full --next`, `wasm`; `npm run check` and `npm run test:ts` with `--prefix trainworld/app`. New tests cite docs/track-and-service.md "Blueprint, trains and running costs".
- One game run under the next rules as in T-7996, reading a quiet line and a busy one before and after.
- Budget row: App logic, plus Rust tests. No benchmark.

## Production files

- `trainworld/sim/src/track/params.rs#*`, `trainworld/sim/src/track/cost.rs#share_factor#track_factor#station_cost_k`, `trainworld/sim/src/track/wasm/money.rs#edge_upkeep#money_params`, `trainworld/sim/src/app_tables.rs#*`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*`, `trainworld/sim/src/track/wasm/tests/ground_tests.rs#*`
- `trainworld/app/src/game/trackSpecs.ts`
- `trainworld/app/src/workers/clockMoney.ts#regionLines#settle`
- `trainworld/app/src/game/regionRules.ts#*`, `trainworld/app/src/game/profitEstimate.ts#*`, `trainworld/app/src/game/today.ts#upkeepToday`, `trainworld/app/src/game/stretchMoney.ts#*`
- `trainworld/app/src/game/format.ts#*`, `trainworld/app/src/ui/trackPrice.ts#*`, `trainworld/app/src/ui/inspector/TrackInspector.tsx` (the hover)
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/track-and-service.md`

About 225 lines, 80 minutes, Opus. A landing of its own, after T-7996's: together they would be about 480 lines in one review.

**Done when** the track panel, the line panel, the profit view and the day's ledger agree under the next rules, and published play charges to the cent what it does on master.
