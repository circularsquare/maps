# T-7600, step 2 of the switch: income by region

**Call made mid-build, 12-26 16:59 (orchestrator, to t7790):** T-7933's review found no fault in the code; what is missing is what you had not got to. Finish it: (1) the wiki sentences in between-cities.md 'Who goes' as the plan says, then the wiki build; (2) the changelog as the plan says; (3) read artifacts/trainworld/review/t7790-T-7933-20261226165456942633-helium-leftovers.md in the main tree, which names one leftover, and fix it if it holds; (4) ruff, the full pipeline test discovery and gates. Skip the Rust suite: this task changes no Rust, and T-7790's 11 demand tests wait for the new registry. Leave everything uncommitted. Report Fate: left: the check on new rows.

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
| `pipeline/place_income.csv` (new) | copied as it is from `artifacts/trainworld/scratch/t7600/s3/place_income.csv`: `id, income, makes, makes_abroad, source, year`, 4,944 rows and a header |
| `pipeline/market_zones.py` | read it once; `far_rate` gets one more argument, `makes=1.0`, that multiplies the result, for `fh` now and, with `makes_abroad`, `fx` in F; `domestic_rates(F, rows, table=None)` makes a list of `rows` first (it gets a one-shot generator), looks every row's number up and passes it |
| `pipeline/test_market_zones.py` | the three tests below |
| `docs/regional.md` "Sites, pairs and what is solved" (its "Faraway trips at home" item), `docs/demand-market.md` if it repeats the formula | `P = W x s x F x makes`, and where the number comes from |
| `docs/data-register.md`, `docs/code-map.md`, `tools/opensource/files/NOTICE.md` | the sources below |
| `wiki/between-cities.md` "Who goes" | one or two sentences: inside a country, people in richer places make more faraway trips and people in poorer ones fewer, and the country's total stays |
| changelog | one raw item, or C's item reworded if it already covers it; C's says pairs like Beijing and Shanghai get fewer, which is checked on the rows, not by the builder |

- **A place with no line** (added after the table was made) takes the `makes` of the nearest listed place in its country, and the run prints its name. A country
  with no line at all: 1. No lookup of regions and no new check. Tried on every listed place: half are within 0.1% of their nearest neighbour, one in seven is over
  10% off. A big new place can get its own line later.
- **One lookup for both columns**: `income_factors(places, column, table=None)`, `places` being (id, country, lon, lat) of every place in the run and `column`
  `makes` or `makes_abroad`; it gives back one number a place. `table` is the file when left out, and a test passes its own. The file has no positions, so the
  neighbours are the listed ones among `places`: every run passes all rows. `border_fit.py` can call it, so landing F adds no second one.
- **A row without `zone`** (the made-up rows in `test_market_zones.py`) counts as not listed: with no listed place of its country in the run it gets 1, so those
  tests stay as they are. Real rows all have `zone`.
- `domestic_rates` already runs for every row on every run, so this needs no new row pass and no zone file.
- `registry.json`, the rule and its hash don't change. The table is no input of the Rust packer: it must not enter the build key or the per-row
  inputs record, or a one-line fix would rebuild every row.

### Tests

1. A row's `fh` is exactly `makes` times what it is without the table (to its 7 digits).
2. A place with no line takes the nearest listed place of its own country, never a nearer one across a border; a country with none gets 1.
3. The table: ids once each, `income` within 0.5 to 2.2, `makes` above 0; a country whose lines all have income 1 has `makes` 1.

### What the builder runs, and what waits for the rows

Same tree as C (`t7790`), on top of its uncommitted code as it is after C's last review fixes. The builder runs, in the tree:

- `venv/Scripts/python.exe trainworld/tools/worker_copy.py C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7600/s3/place_income.csv trainworld/pipeline/place_income.csv`
  (the full path: the tree has a scratch folder of its own)
- `venv/Scripts/python.exe -m pytest trainworld/pipeline/test_market_zones.py trainworld/pipeline/test_border_fit.py`
- `venv/Scripts/python.exe trainworld/tools/wiki_build.py`
- `node trainworld/checks/gates.mjs --change feature`. C's demand tests that wait for the new registry still wait; list them, don't mend them.

That proves the rule in code: the three tests above. **Not the builder's**, and only once C's rows exist (the orchestrator's or world data's run): C's rows, a copy kept, this step's
rows (`market_zones.py --rows` with nothing else changed, under a minute), the comparison under "Done when", and the changelog's words on Beijing and Shanghai against
master. The builder says in its report what those words claim.

## Production files

- trainworld/pipeline/place_income.csv
- trainworld/pipeline/market_zones.py#far_rate#domestic_rates#income_factors
- trainworld/pipeline/test_market_zones.py
- trainworld/docs/regional.md
- trainworld/docs/demand-market.md
- trainworld/docs/data-register.md
- trainworld/docs/code-map.md
- trainworld/tools/opensource/files/NOTICE.md
- trainworld/wiki/between-cities.md
- trainworld/wiki/read/between-cities.md
- trainworld/changelog/next.json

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
