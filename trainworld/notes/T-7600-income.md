# T-7600, step 2 of the switch: income by region

People in the richer places of a country make more of its faraway trips, people in the poorer ones fewer. A country's total stays. Hers:
"ok with 0.7 and 0.75" (12-24), abroad too: "yes i think so, consistent" (12-24). Tests of the idea: `T-7600-model.md` "For income by region".

## The rule

- A place's faraway rate (`fh`) is multiplied by one number, `makes` = (its residents' income / its country's average) ^ 0.7, divided by the country's
  mean of that, weighted by the faraway domestic trips each place makes. The income ratio is held between 0.5 and 2.2.
- `makes` is worked out once and stored. So a new place moves no other place's rate, as in landing C.
- Only what a place **makes**. What a place draws, nearby trips and the country's income level (`inc`) stay as they are.
- Trips abroad (landing F, step 4) take `makes_abroad`: the same income to the same power, but its mean over a country is weighted by people. `makes` would
  raise some countries' trips abroad, because the places that make most domestic trips are often the rich ones (Honduras +20%, Hungary +13%, Nigeria +10%).
  Nothing abroad moves in this step, and this step's code reads only `makes`.

## The build (one run, on top of C's two; Python and docs, no Rust, no TypeScript)

| File | Change |
|---|---|
| `pipeline/place_income.csv` (new) | copied as it is from `artifacts/trainworld/scratch/t7600/s3/place_income.csv`: `id, income, makes, makes_abroad, source, year`, 4,944 lines |
| `pipeline/market_zones.py` | read it once; `far_rate` gets one more argument, `makes=1.0`, that multiplies the result, for `fh` now and, with `makes_abroad`, `fx` in F; `domestic_rates` passes the row's |
| `pipeline/test_market_zones.py` | the three tests below |
| `docs/regional.md` "Faraway trips at home", `docs/demand-market.md` if it repeats the formula | `P = W x s x F x makes`, and where the number comes from |
| `docs/data-register.md`, `docs/code-map.md`, `tools/opensource/files/NOTICE.md` | the sources below |
| `wiki/between-cities.md` "Who goes" | one or two sentences: inside a country, people in richer places make more faraway trips and people in poorer ones fewer, and the country's total stays |
| changelog | one raw item, or C's item reworded if it already covers it; C's says pairs like Beijing and Shanghai get fewer: check it still holds against master |

- **A place with no line** (added after the table was made) takes the `makes` of the nearest listed place in its country, and the run prints its name. A country
  with no line at all: 1. No lookup of regions and no new check. Tried on every listed place: half are within 0.1% of their nearest neighbour, one in seven is over
  10% off. A big new place can get its own line later.
- **One lookup for both columns**: a function that takes a place's id, country and centre and the column's name (`makes`, `makes_abroad`), which `border_fit.py` can call
  too, so landing F adds no second one.
- `domestic_rates` already runs for every row on every run, so this needs no new row pass and no zone file.
- `registry.json`, the rule and its hash don't change. The table is no input of the Rust packer: it must not enter the build key or the per-row
  inputs record, or a one-line fix would rebuild every row.

### Tests

1. A row's `fh` is exactly `makes` times what it is without the table (to its 7 digits).
2. A place with no line takes the nearest listed place of its own country, never a nearer one across a border; a country with none gets 1.
3. The table: ids once each, `income` within 0.5 to 2.2, `makes` above 0; a country whose lines all have income 1 has `makes` 1.

### Can it start before C's rows exist

The code, tests and docs: yes, once C's run 2 is settled (same functions in `market_zones.py`). The check below needs C's rows, kept as a copy from before
this step. Order: C's rows, keep a copy, this step's rows (`market_zones.py --rows` with nothing else changed, under a minute), the comparison.

## Done when

`python artifacts/trainworld/scratch/t7600/s2/inventory/cmp_rows.py <registry> <C's rows> <registry> <this step's rows> income` says 0 differences. It fails if
anything but `fh` differs in any row, if the rule differs, or if a country's faraway domestic trips move by over 1%.

Tried in scratch (12-26) on all 4,944 rows, with `fh` from landing C's own code on the rows that go to master before C's: 0 differences, every country within 0.01%.
Seven sets broken on purpose fail in the modes where they should. Some pairs, faraway trips a weekday both ways, in thousands (these two places only):

| Pair | After C | With this step |
|---|---|---|
| Beijing - Shanghai | 6.2 | 10.6 |
| Shanghai - Guangzhou | 5.7 | 9.3 |
| Shanghai - Wuhan | 6.0 | 9.1 |
| Moscow - St Petersburg | 33.2 | 41.6 |
| Tokyo - Osaka | 50.3 | 56.5 |
| New York - Chicago | 21.5 | 24.5 |
| Madrid - Barcelona | 14.4 | 16.0 |

## Where the numbers come from

| Country | Source | Year | Terms |
|---|---|---|---|
| most of the world | World Bank, Subnational Poverty and Inequality Database, mean income or spending a person by region | latest survey each | CC BY 4.0 |
| EU | Eurostat, household disposable income a resident, NUTS 2 (`nama_10r_2hhinc`) | 2022 | reuse with credit |
| UK | Office for National Statistics, gross disposable household income, ITL 3 | 2024 | Open Government Licence 3.0 |
| US | Bureau of Economic Analysis, personal income a resident by county (`CAINC1`) | 2025 | US government work |
| Japan | Ministry of Internal Affairs and Communications, municipal tax survey (table J51-25-b) | 2025 | Public Data License 1.0: name the source, say it was processed |
| China | provinces 2023; cities from their own yearly bulletins; the rest of a province is what is left | 2023, 2024 | single published figures, typed in |
| Korea | Statistics Korea, seven provinces from the news, the other ten share what is left | 2024 | single published figures |

A place's income is the people-weighted mean of the regions its own people live in. 51 countries have no regional figures and get 1 (Algeria, Saudi Arabia,
Taiwan, Norway, New Zealand among them). Scripts that made the table: `s2/income2/` (`regions.py`, `place.py`, `out.py`) and `s3/mk_income.py` in scratch t7600.

**Chinese cities:** 48 have their own published figure (it was 12). 30 of the 36 looked up on 12-26 are 2024 all-residents figures; 12 of them were seen on two pages, the
rest on one, several only in a search summary. Chengdu's is from 2022. Guiyang, Lanzhou, Nanchang, Harbin and Urumqi publish only urban and rural figures, joined by the urban
share; for Nanchang (78%), Harbin (71%) and Urumqi (96%) that share is from memory, unchecked: 5 points off would move their trips by about 2%.
Each figure with its page: `s3/cn-city-income.csv`.

## Known weak spots

- Surveys miss the rich, so the World Bank's figures run low for some big cities: Delhi 1.40 against 1.69 published, Moscow 1.59 against 2.23.
- A province's average hides its big city where only provinces are published (Mumbai, Bangalore, Surabaya).
- Tested against 79 counted pairs: American pairs get better, the rest past 500 km slightly worse (typical miss 1.59 to 1.69 on ten pairs).
