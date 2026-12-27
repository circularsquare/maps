# T-7600, step 3c of the switch: richer places draw more faraway trips

Rich places already make more faraway trips (step 2). Now they also draw more, inside their own country. Hers, 12-26: "yeah i think we can just do A." A is described, with what it gives and costs, in the last section of `T-7600-pairs.md`.
Every place goes on making exactly as many faraway trips as before; only where they go changes. Trips under 250 km, trips abroad and the holiday places' extra visitors don't change.

Right after 3b (`T-7600-h3b.md`) and **its rows**, in tree t7790, by the same kind of builder. 3b's rows run needn't wait for this step: this step's own run only rewrites two numbers a row (step 2's took 48 s), and 3b's rows are what it is proved against. Copy them first (`rows/3-holidays`).

## The rule

A new row field **`th`**: what the place's faraway draw `ta` is multiplied by for trips from its own country. It is to `fh` what `tx` is to `fx` for trips abroad (T-6730 F). Python writes it beside `fh`:

- d = income ^ `eps` (0.7), income from the `income` column of `pipeline/place_income.csv`: the place's income against its country's, already held to 0.5 to 2.2. A place with no line takes its nearest listed neighbour's; a country with none, 1. That is `income_factors(places, "income", table)`, already there.
- m = the country's mean of d, weighted by `ta` x (1 - `hh`), the residents' part of the draw
- `th` = (1 - `hh`) x d / m + `hh`. Holiday extras are visitor counts, so income doesn't move them, and a country's sum of `ta` x `th` is its sum of `ta`.
- `fh` = 3b's `fh` x S0 / S1, with S0 = sum over the country's places of `ta` x `far_curve(km between centres)` and S1 the same with `ta` x `th`. That is what keeps each place's number of trips. Where S1 is 0, `fh` stays.

A pair's faraway trips inside a country are then people x `fh` x curve x `ta` x `th` of the destination.

**Not the same job as step 2's `makes`.** `makes` says how many faraway trips a place's own people make; `th` says how many of everyone's come to it. Both start from the same income and the same power, and both stay: `makes` alone leaves Beijing - Shanghai at a third of real, `th` alone would undo step 2. Neither touches the other: `makes` is a factor in `fh`, and S0 / S1 leaves each place's number of trips where `makes` put it. The table gets no new column.

**Why not in `ta`**: `ta` is shared with trips abroad, which this must not move, and the sim's row builder makes it from the zones. **Why not on the zones**: `th` is one number a place, and the pair rule is already worked out place to place, so every zone pair gets it with no zone changed.

## The build

| File | Change |
|---|---|
| `sim/src/demand/intercity.rs` | `Row`: `th`, 1 when absent, left out when 1. `Place`: `th`, which must start at 1: `Place` derives `Default`, which gives 0, and with no rows at all (`world_rows_for`) every place would keep that. `domestic_factors(fh, th, km)`: the far factor times `th`; its two callers pass the leaving place's `fh` and the arriving place's `th` (`p.fh`, `q.th`); `t7789.rs` calls it too, in its tests |
| `intercity/build.rs` | makes its places with `th` 1 (`vec![Place { th: 1., ..Place::default() }; np]`), then reads and writes `th` where `fh` is. Not finite or not above 0: 1, as a place with no row |
| `intercity/corridor_file.rs` | `TripPrep::factors` passes `q.th` |
| `app/src/game/marketRule.ts` | `MarketRow.th?`; `pairFactors` multiplies the far factor by `q.th ?? 1` |
| `pipeline/market_zones.py` | `domestic_rates`: the rule above, after every row has its `fh`. It drops an old `th` first, so a second run on its own rows gives the same rows. `g7` on both numbers. A row without `ta` or `hh` counts as 0 there (the tests have such rows), and a country whose residents' draw sums to 0 gets `th` 1. Rows are whole countries on every run, which the mean and the sums need |
| `pipeline/longtrip_fit.py` | the far part inside a country times the arriving place's `th`, 1 when absent (the file's `col` helper gives 0) |
| `checks/market_check.py` | a missing `th` is 1; fails on one not above 0, and on a country whose sum of `ta` x `th` is over 1e-5 off its sum of `ta`. The sums run over all rows of the country even with `--only`, and a country with no `ta` is passed over |
| `docs/regional.md` "Sites, pairs and what is solved", `docs/demand-market.md` "The world market" | the rule, in place of "Density and resorts change where people go" and wherever the pair's formula is written |
| `wiki/between-cities.md` "Who goes" | "bigger and denser places get more" becomes "bigger, denser and richer places get more"; then the wiki build. 3b's new sentence there, on richer places making more, stays as it is |

- **Changelog: nothing changes again.** Step 2's item is hidden by 3b, the item on Beijing and Shanghai getting fewer stays true (37 to 24 on the average day), and the holiday item is looked at once more on these rows. No new item: against the live game most big city pairs still fall, so a line about richer cities getting more would be false.
- `hh` stays the extras' part of `ta`, and it stays the holiday share T-7842 uses, not divided by `th` (why: its plan). Nothing in the switch reads that share.
- Anything else that sums a country's faraway draw from `ta` and is found on the way gets `th`, and the report names it. `tools/gtmdview_plan.py` works from the field, for trips abroad, and stays.

### Tests

| Test | |
|---|---|
| `every_view_of_a_pair_counts_the_same_trips` (`t7789.rs`) | its `home_rows` also gives places 0 and 4 a `th` each, 1.5 and 0.6: every way of counting still agrees |
| new, beside it | with `th` 1.5 on one of two faraway places in one country: trips to it x1.5, trips from it the same; its pairs under 250 km and abroad the same to the digit. Its doc comment names `docs/regional.md` "Sites, pairs and what is solved", as its neighbour's does |
| `test_market_zones.py`, new | two places of unequal income and one with holiday extras: each place's faraway trips in all are the same with and without the table's incomes (1e-6); the country's sum of `ta` x `th` is its sum of `ta`; equal incomes give `th` 1; a second run changes nothing |
| `test_income_scales_only_the_far_rate`, `test_unlisted_places_use_the_nearest_listed_neighbour_at_home` | their little tables gain an `income`; the first also expects `th` |

Those two are the only expected results that change. Anything else that fails is a question, with the test named.

### What the builder runs, and what waits for the rows

Everything stays uncommitted. Allowed: `agent_cargo.py test --demand`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `venv/Scripts/python.exe -m pytest` on `test_market_zones.py` and `test_longtrip_fit.py`, the full pipeline test discovery once, `wiki_build.py`, `node trainworld/checks/gates.mjs --change feature`. The orchestrator's: `market_zones.py --rows`, and "Done when".

## Done when (on the new rows)

1. `python artifacts/trainworld/scratch/t7600/s2/inventory/draws_rows.py <3b's rows> <these rows> <the tree's trainworld folder>` says 0 differences, in about 10 s. It works out every `th` and `fh` again by its own code and fails on any over 0.001% off, on any other field changed, and on any place making more or fewer faraway trips. No other field changed is also the proof that trips abroad are the same to the digit: they read `g`, `t`, `a`, `ta` and the near totals. Tried on all 4,944 trial rows: 0 differences on the right set; two sets broken on purpose (five single faults; `th` in without its `fh`) fail.
2. `market_check.py`, `t1148-market-rule.mjs` (the app's copy against the sim's), `longtrip_fit.py --check`.
3. The pairs below, within a few percent. They come from the same trial, before the holiday list's sizes are solved again.

Thousands of trips both ways. Weekday is faraway trips only; the average day has nearby ones too, and is the one to hold against real:

| Pair | Weekday, before | Weekday, with this | Average day, with this | Real |
|---|---|---|---|---|
| Beijing - Shanghai | 11.2 | 16.8 | 24.2 | 23.6 by air alone, about 50 in all |
| Shanghai - Guangzhou | 9.3 | 13.6 | 18.3 | about 27 |
| Shanghai - Wuhan | 9.0 | 11.6 | 14.8 | about 21 |
| Hanoi - Ho Chi Minh City | 12.5 | 13.5 | 16.5 | 24.4 by air alone |
| Madrid - Barcelona | 14.7 | 15.5 | 27.0 | 38.3 |
| Tokyo - Osaka | 49.3 | 50.8 | 124.3 | 138.5 |
| New York - Chicago | 19.6 | 21.4 | 27.8 | 27.3 |
| New York - Los Angeles | 10.9 | 11.8 | 15.7 | 13.8 |
| San Francisco - Los Angeles | 32.4 | 38.2 | 54.2 | 40.9 |
| Moscow - St Petersburg | 39.5 | 44.3 | 63.4 | 38.2 by train and air |

`th` runs from 0.51 to 1.48 (San Francisco 1.48, Shanghai 1.44, Beijing 1.39, New York 1.13, Los Angeles 1.00, Osaka 0.91, Seville 0.82, Recife 0.72, Fortaleza 0.65).

**After it**: the T-7600 session solves the holiday list's sizes again, on these rows and not on 3b's.

## Risks

- **It rests mostly on China**: one sourced pair and two estimates. The US and Japan counts fit equally well with and without it. She knows, and chose it.
- **It pushes three pairs further over real** (average day, before and after): San Francisco - Los Angeles 1.14 to 1.32, Moscow - St Petersburg 1.48 to 1.66 (cars and buses aren't in its count, so really less), New York - Los Angeles 1.05 to 1.14. Anita was shown the first and the last, and told of Moscow in short.
- **Poorer cities people do go to on holiday lose faraway visitors from their own country**: Fortaleza 32%, Recife 26%, Salvador 27%. **The holiday list gives none of it back**: they aren't on it, and the solve only resizes places that are (in Brazil: Natal, Maceio, Porto Seguro, Florianopolis, Foz do Iguacu), whose sizes do go up to meet their own counts. The mend, if it looks wrong, is to add the three with a sourced count, which is Anita's list and her yes. She has been told; it isn't part of this step.
- **Inside a place**, `th` moves hotel zones and homes alike, though only the homes' part depends on income. The place's total is right.

## Production files

- trainworld/sim/src/demand/intercity.rs#Row#Place#domestic_factors#pair_trip_rule
- trainworld/sim/src/demand/intercity/build.rs#build_for#world_rows_for
- trainworld/sim/src/demand/intercity/corridor_file.rs#TripPrep
- trainworld/sim/src/demand/intercity/t7789.rs
- trainworld/sim/src/demand/intercity/tests.rs
- trainworld/app/src/game/marketRule.ts#MarketRow#pairFactors
- trainworld/pipeline/market_zones.py#domestic_rates#income_factors
- trainworld/pipeline/test_market_zones.py
- trainworld/pipeline/longtrip_fit.py#Market
- trainworld/pipeline/test_longtrip_fit.py
- trainworld/checks/market_check.py#check
- trainworld/docs/regional.md
- trainworld/docs/demand-market.md
- trainworld/wiki/between-cities.md
- trainworld/wiki/read/between-cities.md
