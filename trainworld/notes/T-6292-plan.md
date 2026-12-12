# T-6292 plan: the commute fit board

Her 12-12: one number (or a few) per country, model and real, on scatter plots against country traits, so obviously
bad fits don't ship, and clear enough that she can follow it. Her answers of 12-12 (a-2026-12-12-30, -31): "yes, these
three numbers are good, with over 100km added when we can"; "only held if one of the numbers lands more than 40% off"
(the option she picked was "newly misses"). Revised 12-12 after the plan check (notes/T-6292-check.md, PASS WITH FIXES).

Mockup: `artifacts/trainworld/scratch/t6292/board/index.html` (served now as `twfit`), data from
`artifacts/trainworld/scratch/t6292/measure.py`; screenshot `artifacts/trainworld/scratch/t6292/twfit-now-gdp.png`.

## The simplest model

**Invariant: every figure on the board is computed by one script from stored inputs (survey rows, raw census pairs, the
live packs) into one file, and each input is stored once with nothing derived baked in.** The census side stores raw
pairs and whether the census counts people at home that day at their workplace (`counts_home_workers`); the reader
takes the work pack's share off. A country's hold is not stored either: it is worked out from two stored measures.

Why not simpler: copying figures from notes by hand is what the board replaces; a target with the share baked in
goes stale whenever work_from_home.json changes (it already left England's nine metros 27% low on the census side);
a stored hold flag would need clearing in step with the numbers.

## The numbers

| number | real figure | comparable how |
|---|---|---|
| **Trips a person makes a day** (all distances, average day) | the survey rows that tile every distance | NL, England, Germany, France all ages, all modes; Japan ages 5+ scaled to all; Italy leaves out walks under 5 minutes and ages outside 14-80 (game 1.27x) |
| **Share of trips over 10 km** | the same rows from 10 km up | 10 km straight (13 km route) is a class edge in every survey; France 10-100 and Italy 10+ are wide classes |
| **Commuters to another zone, per 100 people** | the census's raw pairs between the area's packs, less the work pack's share where the census counts home workers | Germany a lower bound (ten largest flows per town); England and Italy 2011, year shown beside the number; NL counts jobs |
| Trips over 100 km (later) | the 100 km rows | added as a fourth entry in fit_board's number list once trips abroad are counted apart (notes/T-5548.md section J); not in these landings |

**Off** means the game's figure more than 40% from the real one (game/real under 0.6 or over 1.4); for Germany's lower
bound only under 0.6 counts. Left out on purpose: mean or median trip length (open top class, France's and Italy's
0-10 km band), a per-band worst miss (depends on how many bands a survey has).

## Census targets: raw pairs and a flag (check finding 1)

`pipeline/census_targets/<cc>.json`, one per census: source, year, `counts_home_workers`, `area` (the unit prefixes
it covers), the packs it was mapped on, and `pairs` {"home>work": raw census count}. Written by
`pipeline/census_targets/write.py <cc>` (m0_targets.py moved, Japan's writer from border-plan/t5548_stage_a.py
`jp_target` folded in); read by `census_targets.between(cc, packs)` only.

| census | flag | why (its source) |
|---|---|---|
| Japan 2020 table 4 | true | teleworkers count at their usual workplace; people whose workplace is their home are a "home" row the writer already drops |
| France MOBPRO 2022 | true | commune of the usual workplace; teleworkers count there |
| Germany Pendleratlas 2024 | true | registers by place of work (the employer's site) |
| Netherlands CBS 85481NED 2024 | true | employee jobs at the workplace |
| Italy 2011 matrix | false | counts only people who travel to work daily |
| England and Wales 2011 WU01EW | false | "mainly at or from home" is its own workplace code, never a pair (england.py `wu01ew`) |

**The share the reader takes off** (`census_targets.away_share(id)`, one function): the work pack's share as its
commuters were solved, so the board compares like with like before and after T-6307's step: the pack header's
`commute.region_share`, which T-6307's step sets to `work_from_home.share(cfg)`; for a config with `at_home` (Japan) its
`telework` (0.15 Tokyo, 0.098 Osaka, 0.078 Nagoya, 0.067 the rest), since its census already leaves out people who work
where they live. Config by id: `build_city.CITIES`, as work_from_home.scale_pack reads it.

**GB's baked-in factor is undone by writing GB again from its download**, raw: nothing is divided back out. Check:
each country's raw between-pack total over the old file's own packs equals the old file's `between_packs_raw` (GB
3,115,672, which the old file stored as 2,743,287 after its 0.27 metros; JP 835,185; FR 2,113,181; DE 3,431,993;
IT 1,138,512; NL 1,928,300).

**No scratch paths**: downloads move from `scratch/t5548-m0/dl/` to `data/raw/census/<cc>/` (GB's WU01EW zip and
Japan's flows are already in data/raw/tier0); the members come from the registry's `country`, not units_check.json;
the paths are module constants under the tree root, and the maps root comes from the tree as in survey_targets.py.
The reader refuses a target whose pack set differs from the country's registered packs ("write.py <cc> again").

## The survey side (check finding 5)

- **Japan's row**: `jp-pt-10-up`, band [10, None], within, straight 10+ km = route 13+ km, MLIT 2015 by the jp-pt
  rows' method (0.4 of the 10-15 km class, 15-20, 20+; unknown spread by share; 246 weekdays, 119 other days; x0.961 for
  ages 5+), its value and steps written once in the row.
- **Tiling**: `survey_targets.tiling(rows)`: from 0, at each edge the `within` row starting there, else a floor; it must
  reach the open top with no gap or overlap, or it refuses. JP: 0-2, 2-5, 5-10, 10-up (jp-pt-10-20, jp-ir-100-300 and
  jp-ir-300-up drop out); FR: 0-10, 10-100, 100-up; GB the seven NTS rows; IT 0-10, 10-up. The prototype's 300+ filter
  goes.
- **test_survey_targets.py**: the Compare test's fixed counts move with the new row (24 lines to 28, jp-ir-100-300 from
  line 16 to 20, jp-ir-300-up from 20 to 24) and it checks the jp-pt-10-up line.
- **England's packs**: there is no region field (the registry has country GB, realm uk-ie). The NTS source card gets
  `area` ITL3 prefixes TLC-TLK; the board's England packs are the GB packs whose units all start with one. Units by
  `census_targets.pack_units(id, iso)`: the plan row's `units`, else the pack's `data/raw/tier0/<id>_itl3.geojson`
  (as m0_targets.gb). WU01EW's `area` is TLC-TLL (England and Wales); commuters are counted between England packs only.

## When it is measured, and the hold (check findings 2, 3)

**Where**: at the start of `freeze.freeze()` (pipeline/freeze.py), the one place every publishable state passes. The
world run reaches it through `Run.freeze` after its market step on all four paths (`run_rows` after `join`,
`join_only`, `market_only`, `reseam_only`), and skips it when the market step failed; the queue's own packs jobs reach
it through rebuildq `finish_data`. So the board is measured once, after the market and before the freeze, on the live
packs (solve has already swapped them in). Not after the freeze, and not on a stage (there is none after the market).

**What**: `fit_board.measure_stale()`: each country on the board whose packs changed since its record (their files'
size and modified time, the shape the freeze manifest already keeps, or a pack added or gone) is measured again:
trip_bands on its packs (built as simbin builds a sim bin; the run's frozen sim when under a run), the census pairs, its
market rows. About 1-3 min a country; a Europe re-solve adds about 15 min to its 12-15 h; an unchanged country nothing.

**The hold, worked out, never stored**: each record keeps `live` (this measure) and `accepted` (the last measure that
passed or that she said yes to). A country is held while a number is off in `live` and was not off in `accepted`. A
measure with nothing newly off makes `accepted` = `live`. A number already off stays as it is and holds nothing (Italy's
commuters at 1.66x, then about 1.9x). A country's first record is made by hand when it joins the board, never held. A
measure that fails holds its country with the error as the reason (a gate that passes on an error is worse).

**What a hold does**:
- The freeze still happens (so 8800, commits and later runs keep moving, as carried zones do). Its manifest records
  `fit_held` {country: the numbers off}, and `freeze.publishable` refuses it, naming them: "Italy held by the fit board
  (http://localhost:8800/twfit/): commuters to another zone 1.9x". A later freeze while she hasn't answered is refused
  the same way, because the hold is still worked out from fit.json.
- The run: `freeze` returns `fit_held`; `Run.freeze` puts it in the report; `Run.end` exits **4** (held by the fit board)
  when nothing worse happened (2 fault, 3 or 1 not done take precedence). The report line names the yes command.
- The queue: rebuildq maps exit 4, and a `finish_data` freeze result with `fit_held`, to a new finished status
  **`fit held`** (in FINISHED; no STOP; the backup kept, since only a clean end prunes it; no `again` needed). `job_status`
  reads fit.json: once no country it held is held any more, the job counts as done, so its `after` jobs start. Nothing
  else to keep in step: fit.json is the one owner.
- Her yes: `venv\Scripts\python.exe trainworld/pipeline/fit_board.py yes <cc>` sets `accepted` = `live` and freezes
  (or the next run's freeze does it, when a run is live). Her no: the orchestrator undoes from the job's backup (a
  `--rebuild` prints its undo); the next measure finds nothing newly off and the hold is gone.

**Candidate states** ("Next" on the board): `fit_board.py measure <cc> --root <stage or scratch root> --label "..."`
writes a candidate record, shown and never judged.

## Storage

`trainworld/tools/fitboard/fit.json` (checked in, added to run_commit's tracked outputs so a run's measure is
committed with its game json) and `index.html` (the mockup page, reading fit.json; the 40% bar read from fit.json's
`bar`, written by fit_board.py, its one copy). `serve.py add twfit` points at this folder. One record per country and
state: {country, state live|candidate, label, measured, packs {id: [size, mtime]}, live, accepted, traits}; each
number {real, model, source, year, lower_bound}. Traits: GDP per person (World Bank, data/raw/t562/), people in dense
areas (share of residents in 2 km zones of 1,500+ a km², from the packs), cars per 1,000 (Eurostat 2019, Europe only).

## Landings (each one task, finding 6)

Estimates from similar builds, launch to landing (launches.jsonl, landings.jsonl): T-5976 survey reader 45 min, T-5975
trip_bands scopes 62, T-5736 world_run exit codes 27, T-5705 freeze stages 18-25, T-5883 world_run gating 68.

1. **Census targets stored raw** (new task, line borders, after T-6307 lands; Opus: source flags and joins, ~70 min).
   - `pipeline/census_targets/write.py#jp#fr#nl#it#de#gb#write` (moved and raw), `pipeline/census_targets/__init__.py#between#away_share#pack_units#load`,
     `pipeline/census_targets/{jp,fr,nl,it,de,gb}.json`, `pipeline/test_census_targets.py` (flag on takes the work pack's
     share off, off takes nothing; Japan's at_home pack takes telework only; a stale pack set is refused; the six raw
     totals equal the old files' `between_packs_raw` above), docs/data-register.md (the six census cells),
     docs/code-map.md (pipeline list).
   - Done: `venv\Scripts\python.exe -m unittest pipeline.test_census_targets` (from trainworld), then
     `node trainworld/checks/gates.mjs --change tooling`.
2. **The board** (T-6292 itself, after landing 1; Sonnet, the mockup is the pattern, ~90 min).
   - `pipeline/fit_board.py#measure#measure_stale#records#off#held#yes#main`, `pipeline/survey_targets.py#tiling`,
     `pipeline/survey_targets.json` (jp-pt-10-up; NTS card `area`), `pipeline/test_survey_targets.py` (Compare counts;
     tiling of the four shapes above and a gap refused), `pipeline/test_fit_board.py` (off at 0.6/1.4; lower bound below
     only; held when newly off; not held when already off; a clean measure moves accepted), `tools/fitboard/index.html`,
     `tools/fitboard/fit.json` (six countries, live from shipped packs; Next from T-6263's roots as candidates),
     `served.json` via `serve.py add twfit`, docs/world-run.md (what the board is, the yes command), docs/code-map.md.
   - Done: unittest on test_fit_board, test_survey_targets, test_census_targets; one screenshot of 8800/twfit/; gates
     `--change tooling`.
3. **The hold** (new task, after landing 2; Opus: run and queue states, ~75 min).
   - `pipeline/freeze.py#freeze#publishable` (measure_stale first, manifest `fit_held`), `pipeline/world_run.py#Run.freeze#Run.end`,
     `pipeline/run_commit.py` (fit.json tracked), `tools/rebuildq.py#exec#job_status#finish_data` (`fit held`, its
     docstring), tests in `pipeline/test_freeze_carry.py` (a manifest with `fit_held` is not publishable),
     `pipeline/test_run_done.py` (exit 4 only when nothing worse), `tools/test_rebuildq.py` (exit 4 gives `fit held`; it
     counts done once fit.json holds nothing), docs/world-run.md (exit codes, the hold).
   - Done: those three test files and test_fit_board, then `node trainworld/checks/gates.mjs --change tooling`.

Total about 235 min; landing 3 must be in before Europe's re-solve ships for that ship to be judged by it.

## Deletes

The prototype's hand lists (NOT_ENGLAND, the per-country file table, the 300+ filter, survey_jp), the scratch targets'
`telework_by_work_pack`, `between_packs_less_telework` and `top_pairs_less_telework`, the mockup's 20% band (0.8/1.2 in
index.html, becomes fit.json's `bar` 0.4), and the old plan's second measure after the freeze. Scratch copies
(t5548-m0/targets, dl/, border-plan/jp_target.json) go once landing 1 is in.

## Edit time and derived state

Offline pipeline and tooling only; nothing in app/ or sim/ changes, no edit or preview path. Derived state: fit.json is
derived from the packs and targets, its staleness told by the packs' sizes and times and the reader's pack-set check;
the hold is worked out from `live` and `accepted`, never stored.

## What the player will see

Nothing in the game: no control, panel or text. The board is an internal page for Anita at
http://localhost:8800/twfit/, and a rebuild that newly misses her 40% bar waits for her yes before it can be published.

## Page text (mockup, for her review)

Title "Commute fit board"; line "Each country's survey or census figure beside the game's, one number per plot";
switches "Game: Now, Next rebuild" and "Across: Income, Dense areas, Cars"; key "survey or census", "game", "within
40%", "more than 40% off"; plots "Trips a person makes a day", "Trips over 10 km" (share of all trips), "Commuters to
another zone" (a day per 100 people, between zones of the same country); axis labels "GDP per person (PPP, thousand
$)", "people in dense areas (1,500+ a km²)", "cars per 1,000 people"; table "game / real", "Game, next rebuild",
"pending", "game pending", "or more" (Germany's lower bound); new: "held, waiting for a yes" beside a held country;
seven source notes under the table.

## The check's findings, settled

1 raw pairs and the flag: above, GB rewritten from its download. 2 one measure at the start of freeze, exit 4 and
`fit held` in the queue. 3 her 40% newly-off rule replaces "40% or 0.1 further". 4 her three numbers, the fourth later.
5 jp-pt-10-up and its test counts, the tiling reader, England by ITL3 prefixes, no scratch paths, done commands.
6 three landings, each under 150 min. 7 kept.

VERDICT: simplest
