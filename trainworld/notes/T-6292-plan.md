# T-6292 plan: the commute fit board

Her 12-12: one number (or a few) per country, model and real, on scatter plots against country traits, so obviously
bad fits don't ship, and clear enough that she can follow it.

Mockup (12-12, agent t6292): `artifacts/trainworld/scratch/t6292/board/index.html` (to be served as `twfit`), data
from `artifacts/trainworld/scratch/t6292/measure.py` into `board/data.js`; screenshot
`artifacts/trainworld/scratch/t6292/twfit-now-gdp.png`. The prototype script is the shape of the durable one below.

## The simplest model

Every figure on the board is computed by one measuring script from stored inputs and written into one data file;
the page only draws that file. Nothing is copied by hand from notes into the board.

- **Real** figures come only from `pipeline/survey_targets.json` (through `survey_targets.py`) and the census target
  files. **Model** figures come only from `trip_bands --json` and the joint solve's report (or, for shipped packs
  with no stored report, their market rows).
- Each record carries what it measured (the game state, the packs' built dates, when), so a record older than the
  packs it describes shows as stale instead of quietly wrong.
- A new country is data, not code: survey rows plus (optionally) a census target file, then one measure run.

## The numbers (three)

All are one figure per country, model and real, plain enough to read without the method.

| number | real figure from | comparable how |
|---|---|---|
| **Trips a person a day** (all distances, average day) | the survey rows tiling every distance | NL, England, Germany, France: all ages, all modes. Japan counts ages 5+ (scaled to all ages). Italy leaves out walks under 5 minutes and ages outside 14-80, so its real figure is low (game 1.27x) |
| **Trips over 10 km**, share of all trips | the same rows, those from 10 km up | 10 km straight (13 km route at the 1.3 factor) is a class edge or a linear split in every survey: Japan 10-15 km class, NL 7.5-15, Germany 10-20, England 5-10 miles, France 10-100 (split at 13, wide class), Italy 10-50 (same) |
| **Commuters to another zone**, a day per 100 people | the census target's pairs between the country's own packs | same packs on both sides, so the ratio is fair. Across countries the level depends on pack size (Japan's packs are about 3M people, Europe's about 1.1M). Germany is a lower bound (each town's ten largest flows), England and Italy are 2011, NL counts jobs |

Left out on purpose:
- **Mean or median trip length**: surveys have an open top class, and France's and Italy's rows give 0-10 km as one
  band, so a median would be interpolated inside one wide band: not comparable.
- **Trips over 100 km**: floors in three countries only (Japan, France, England), and the game's side still includes
  trips abroad until a domestic split is stored (notes/T-5548.md section J). A fourth plot once that lands.
- **A per-band "worst miss"**: it depends on how many bands a survey has (Italy's two bands would look best by
  construction).

## The x axes (country traits)

| trait | source | covers |
|---|---|---|
| Income, GDP per person (PPP) | World Bank NY.GDP.PCAP.PP.KD, cached at `data/raw/t562/` (nocar.py's fetch) | every country |
| People in dense areas (1,500+ a km²) | the game's own packs: share of residents in gravity zones (2 km squares) at or over 1,500 a km² | every built country, no fetch |
| Cars per 1,000 people | Eurostat road_eqs_carhab (cached at `data/raw/t562/`), 2019 | Europe only; Japan and the US need a national register figure (AIRIA, FHWA) added to one cars table |

Her 12-12 rule is one commute reach per country, about 10 km where a country has no figures (notes/no-cut-plan.md):
the board compares the countries' reaches and shows whether the misses line up with a trait (if trips over 10 km run
short in poorer or denser countries, a reach that grows with income would be the simple default).

## Mockup figures (12-12, game / real)

| | trips a day, now | next | over 10 km, now | next | commuters to another zone, now | next |
|---|---|---|---|---|---|---|
| Japan | 0.91 | same (rebuilt 12-12) | 0.89 | same | 1.72 | same |
| Netherlands | 1.11 | 1.11 | 0.72 | 0.87 (no cut) | 0.50 | 0.99 (no cut) |
| England | 1.08 | 1.11 | 0.84 | 0.94 | 0.92 | pending |
| Germany | 0.92 | 0.94 | 0.94 | 1.06 | 1.23 (lower bound) | pending |
| France | 1.05 | 1.06 | 0.69 | 0.76 | 0.76 | pending |
| Italy | 1.27 | 1.29 | 0.86 | 0.97 | 1.66 | 3.15 (no cut) |

"Now" is the shipped packs (Europe's commuters from their market rows; Japan's from the 12-12 joint report).
"Next" is the candidate as measured so far: Europe at pow 1.0, 16 km, no flat end; trips from t5548eu's packs-alone
runs except NL (joint, no cut); commuters from t5548eu's no-cut solves (NL, Italy). England, Germany and France's
no-cut solves (t5548nc) were still running: their commuters are pending, and their trips are packs alone.

What the board shows at a glance: trips over 10 km run short in every country now (0.69-0.94) and the candidate
lifts all of them, France least (0.76 packs alone); the census check is where the countries split (NL 0.50 to 0.99,
Italy 1.66 to 3.15, her open Italy ask).

## The durable version

### Storage, once

- `trainworld/tools/fitboard/measure.py` (the prototype's successor) is the one writer of
  `trainworld/tools/fitboard/fit.json`, which is checked in, so git shows how each rebuild moved the fit. The page
  `tools/fitboard/index.html` reads only that file; `serve.py` serves the folder as `twfit`.
- One record per country and state: `{country, state: "shipped" | "candidate", how, measured, packs: {id: built},
  numbers: {trips, far, between: {real, model, source}}, traits}`. A candidate record names its scratch root.
- **Census targets move out of scratch**: `artifacts/trainworld/scratch/t5548-m0/targets/<cc>_target.json` and their
  writer `m0_targets.py` go to `pipeline/census_targets/` (read through one function, as survey_targets is), so a
  scratch cleanup can't break the board.
- **Japan gets one survey row**: `jp-pt-10-up` (straight 10+ km = route 13+ km, MLIT 2015 by the jp-pt rows'
  method: 0.4 of the 10-15 km class, 15-20 and 20+). With the three rows below 10 km it tiles every distance; the
  prototype computes it from the MLIT copy, which is the hand step this removes.
- **England's packs**: the prototype's hand list of the 15 Welsh, Scottish and Northern Irish packs (copied from
  t5548eu/lists.py) becomes a rule: a survey source card names its area (England), and the packs are the country's
  packs whose region lies in it.

### Adding a country (no code change)

1. Its survey rows in `survey_targets.json` (T-6293: US NHTS, India, one more), and a census target file if one
   exists. A country with only some figures gets only those points; the page skips the others.
2. `measure.py <cc>`: packs from the registry's country, scope from the rows it has, trip_bands on them, the census
   pairs, the traits. About 1-3 min of one core per country.

A census figure of commuters by distance to work (India's B-28, the US LODES) is a different kind of number; if two
or more countries bring one, it becomes a fourth plot ("commutes over 10 km").

### When it is read: before a re-solve or rebuild ships

The bar (her 12-12, notes/no-cut-plan.md): a country ships with no cut only after its no-cut solve is looked at, each
number within 40% of its survey; when exactly the board holds a job is her open ask (a-2026-12-12-30, -31). The
mechanism below is the proposal.

- A re-solve or rebuild that changes demand for a country with fit rows (a reach change, its switch to no cut, a new
  survey) measures its candidate on the staged packs, after the solve and market, before the freeze: `measure.py <cc>
  --candidate <stage root>` writes the candidate record.
- The step exits non-zero, and the job ends held, when a number falls outside 40% of real, or any ratio moves more
  than 0.1 further from 1. A held job waits for her look at `twfit` and her yes; a clean one goes on, and the board
  still shows it.
- After the freeze, the candidate record becomes the shipped one (measure again on the shipped packs, so the board
  never shows a candidate as shipped).
- Where exactly the step sits in `world_run.py join` is to be read from its join and freeze stages at the first
  landing; this plan does not assume a hook that isn't there.

### Landings

1. Tooling (one landing): `tools/fitboard/` (measure.py, index.html, fit.json for the six countries), census targets
   into `pipeline/census_targets/`, the `jp-pt-10-up` row, `serve.py add twfit`.
2. The gate (one landing): the candidate measure and its hold in the rebuild path.

## Page text (mockup, for her review)

Title "Commute fit board"; line "Each country's survey or census figure beside the game's, one number per plot";
switches "Game: Now, Next rebuild" and "Across: Income, Dense areas, Cars"; key "survey or census", "game",
"within 40%", "more than 40% off" (her 12-12 bar; the mockup still shows 20%); plots "Trips a person a day", "Trips over 10 km" (share of all trips),
"Commuters to another zone" (a day per 100 people, between zones of the same country); axis labels "GDP per person
(PPP, thousand $)", "people in dense areas (1,500+ a km²)", "cars per 1,000 people"; table "game / real",
"Game, next rebuild", "pending", "game pending", "or more" (Germany's lower bound); seven source notes under the table.