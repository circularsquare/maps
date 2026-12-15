# T-6651 + T-6652 plan: survey figures of every kind on the fit board, and measuring packs at any reach

**Call made mid-build, 12-15 15:52 (orchestrator, answering t6651's question 3):** Yes: edit only the Commute fit board section of docs/world-run.md. Docs never count for overlap, and T-6646 touches other sections; a rebase merges disjoint sections. (orch 15) Question: "docs/world-run.md Commute fit board describes only a chosen reach and lower bound and needs updating. T-6646 lists that file. May I edit only the Commute fit board section for the new model? I recommend yes if disjoint, otherwise I will put suggested wording in notes."

**Call made mid-build, 12-15 15:48 (orchestrator, answering t6651's question 2):** Answers from world data orch 11. (1) Age factor: don't chase it now. 1.04 shows that check mixes household and person weights, so drop it; keep T-6652's current 5+ factor and 3.13, and write in notes/T-6652.md that the factor is unverified (to check later against Census PEP 2016 age shares). (2) Connecticut: no download in this landing. Keep T-6652's crosswalk as is, mark it unverified in notes/T-6652.md with the two source names (Census CT town crosswalk, 2020 P1 by town); Connecticut is about 1% of US commuters, so it can't move the 3.31 much. (3) Yes, run pipeline/census_targets/write.py us in your tree to write census_targets/us.json: it is in your launch files. Carry on with the rest of the plan. Question: "The existing t6652/us_nhts.json reveals the planned check gives 301599169 / 290114394 = 1.03959, an impossible age fraction (different household vs person weights). I recommend verifying the 2016 PEP age share via Census data and using that instead, or using same-weight counts from household ages if available. Which do you prefer? I verified both China populations from city statistical bulletins via web."

One landing, tooling only. Figures: notes/T-6652.md "Figures"; sources: research/travel-evidence-world.md.

## Simplest model

Every figure the board shows is one record `{real, kind, source, year}`. `kind` is `national` (two-sided, ±40% as
today), `at least` or `at most` (one-sided). It replaces the `lower_bound` boolean, which can't say "at most", and
a second boolean would have to stay in sync with it. A number's own figure (`live[key]`) is always national in scope, so
it alone sets the country's interval and can hold it. City figures are the same record with `place` in place of `kind`,
in a list `live[key].cities`. They are plotted and never hold. Invariant: **only a figure covering the whole measured
area can hold a country; a city figure never does; a number with no own figure keeps its range (fit_ranges.json).**

Where each figure is stored stays as it is today, one store per number (no new file):
- trips and far: survey_targets.json. US NHTS 2017 is band rows like GB's (0-100 km `within`, 100+ `floor`), scope `domestic`
  (as notes/T-6652.md says; `both` would break test_survey_targets' test_refused_until_t5960). South
  Africa is one row, band [0, open], `floor`, value 0.975 (3+ trips taken as 3). City surveys are rows with `region`
  (rows() already supports it, and the national path already skips region rows). Kind is read from the bounds: **at
  least when every band of the tiling is a floor** (ZA), else national (GB's and JP's floor tails stay targets as today).
  far exists only for a national tiling with a 10 km edge (ZA gets none, and keeps the default range).
- between: census_targets/<cc>.json. us.json is written by write.py from the ACS table (pairs, `counts_home_workers`
  false). id.json is a hand-written total-only file: `{source, year, kind: "at most", per_100: 2.70, steps}` with no
  pairs or packs. The `kind` field defaults to national, so the existing six files are unchanged.
- Rejected: a separate board-only list of scalar figures. It would be a second store of survey figures beside
  survey_targets.json ("one copy per rule"), and the band tables couldn't move into it.
- Kept as today: real figures are copied into a row when it is measured. So the new figures need one measure of US,
  ZA, ID and PH (see Landing). Reading them at save time would avoid that, but it would mean moving census.between's
  pack reads into save() under the registry lock. That isn't worth it for figures that change a few times a year.

**Reach (folded item).** A row records the reach its packs were solved at, read from their headers: `packs_reach`,
None for the cut. measure() stops refusing a candidate. `reach_of(headers)` is the one reader: joined curves (or all
curves if none joined, as today) with power 1, no flat near end and border factor 1 that share one decay_km give that
km, else None. uses_reach(headers, reach) becomes `reach is not None and reach_of(headers) == reach`, so
**fit_board.py#main and #measure_stale are not touched**: its relabel branch keeps calling uses_reach. With `--bands`,
the headers are the live packs' headers (maybe still on the cut), so `packs_reach = reach if bands else
reach_of(headers)`, matching today's `chosen or bool(bands)`. update() keys a live row by (country, "live") as today,
so a reach change replaces it, and a candidate by (country, "candidate", packs_reach). Measuring an older freeze then
never replaces the candidate at the chosen reach.
The page picks a candidate with `row.reach != null && r.packs_reach === row.reach`.

## What the board shows, step by step

0. geography(): load census_targets/<cc>.json only when it exists (drop `starts or`: ZA is the first country with a
   national survey and no census file, and would raise FileNotFoundError). Read `target.get("area")` and
   `target.get("pairs", ())`, since a total-only id.json has neither.
1. measure() → numbers(): one helper tiles a set of survey rows and gives (trips, far, kind). It runs for the national
   rows and for each region of `survey.regions(cc)`, each region at its own rows' scope. between takes `per_100` when the
   file has no pairs. Each number carries `kind` (None when `real` is None) and trips carries `cities`.
2. interval(): national → (real, real); at least → (real, inf); at most → (0, real). ratio() compares with the nearer
   end for every kind (`min(high, max(low, model))`, which is `real` for national); at most with model 0 gives None.
   drift() stops only when trips has `real is not None and kind == "national"`, so ZA's floor doesn't switch its
   drift check off and the tests' fixtures with `real = None` keep working.
3. Plot: national figures as today. at least is a dark ▲ at the figure, with the band from figure x 0.6 to the top
   (today's lower-bound band). at most is a dark ▼, with the band from 0 to figure x 1.4. The line to the game dot is
   drawn as today. A city is a lighter dot (new `--city` colour, r 3.5), with no band and no line, and counts in the
   y scale. Several cities in one country stack at its x position. Every mark carries `data-tip`, and the CSS rule and
   the mousemove handler match `[data-tip]` instead of `circle[data-tip]`, so the ▲ and ▼ get tooltips too.
4. Table: the real cell is "1.0 or more" or "2.7 or less". "game / real" is "In range" inside a one-sided figure, else
   the ratio to its end. cell() shows "Unavailable" only when `v.real == null && !v.range`; today's `!low` would show
   it for every at-most figure (low 0). Cities aren't in the table. Legend and notes: see Wording.
5. Which countries show what after landing. US: three national figures. ZA: trips at least 0.975, and far and between
   from the default range. ID: between at most 2.70 and a Jakarta dot. PH: a Manila dot. PK and CN: their city dots
   appear once a run first measures them (no measure here).

## Checks the worker does before writing figures

- **US 5+ factor (0.9388, from memory).** From the NHTS files on disk (data/raw/nhts2017/csv.zip), with no download:
  the person file's least R_AGE is 5; sum WTPERFIN (people aged 5+) / sum(WTHHFIN x HHSIZE) (household members of all
  ages) is the factor, on the same weights and in the same universe. If it differs from 0.9388 by more than 0.002, use
  it and redo the 3.13 and the band rows. Write the arithmetic into the rows' steps and into notes/T-6652.md.
- **Connecticut (from memory).** Census Bureau's CT crosswalk (ct_cou_to_cousub_crosswalk: town → old county and
  planning region; one small file, put in data/raw/acsflows/), with 2020 Census town populations (Census API,
  dec/pl P1_001N, county subdivisions of state 09). Each region goes to the old county holding most of its residents.
  Compare that with the 9 in us_between.py's CT map, fix any that differ, and record the Naugatuck Valley and Western
  splits in the notes. If either fetch is blocked, hand the URLs to the orchestrator and don't guess.
- City figures go into the board's unit as the IT row does: x 5+ share where the survey counts 5+, x 3.1 / 3.42 (MiD's
  average day against its Monday-Friday mean) for a weekday-only survey. Check Shanghai's and Guangzhou's populations
  (also from memory) against the cities' statistical bulletins. Each card is filled per card-fields.md.

### Production files
- trainworld/pipeline/survey_targets.json (cards nhts_2017, za_nhts_2020 and five city cards; their rows)
- trainworld/pipeline/survey_targets.py#regions (new)
- trainworld/pipeline/census_targets/write.py#us (new), #SOURCES
- trainworld/pipeline/census_targets/__init__.py#load (pack check only for a file with pairs)
- trainworld/pipeline/census_targets/us.json (written by `write.py us`), trainworld/pipeline/census_targets/id.json
- trainworld/pipeline/fit_board.py#numbers, #interval, #ratio, #drift, #geography, #measure, #uses_reach (+ new
  #reach_of), #update
- trainworld/tools/fitboard/index.html (plot marks, `[data-tip]` CSS rule and mousemove handler, cell(), legend, notes)
- trainworld/pipeline/test_fit_board.py, trainworld/pipeline/test_census_targets.py
- trainworld/docs/data-register.md (US, ZA, ID, PH, PK, CN cells), trainworld/notes/T-6652.md (check results)

## Tests (tooling budget: unit tests in existing files, 1 screenshot, no measure in the tree)

- test_fit_board: test_lower_bound becomes one table test of interval for the three kinds (at least 5 off and 15 not;
  at most 15 off and 13 not; national as test_inclusive_edges). One test that a row with only city figures is judged
  on its range. One test that reach_of reads a joined power-1 header as its km and a factor-0.5 header as None, and
  that a candidate at another reach is stored beside the chosen-reach candidate without replacing it.
- test_census_targets test_downloads: add US 10,850,074 (not counts_home_workers). test_survey_targets'
  full-card test already covers the new cards.
- Page: 1 screenshot from the worker's tree, of a scratch copy of fit.json hand-edited to hold one row of each kind.
- Run test_fit_board.py, test_census_targets.py and test_survey_targets.py, then
  `node trainworld/checks/gates.mjs --change tooling`.

## Landing (orchestrator)

1. A one-off from the worker's scratch folder, run once under the registry lock. It sets `lower_bound: false` → `kind:
   "national"` (or `kind: None` where `real` is None) in every number in fit.json (live, accepted, before). It also
   sets `packs_reach = reach` on the five candidate rows, which is true since they were refused unless their packs
   used it. Nothing then reads lower_bound.
2. `fit_board.py measure US ZA ID PH` on the live packs, detached, with a core claim (the US's 237 packs are the
   longest part). A new US or ZA figure can hold its country. A hold goes to Anita with the numbers, like any first
   measurement.

## Wording for Anita (board page; drafts)

- Legend, new: "city survey" (lighter dot), "at least" (▲), "at most" (▼)
- Real cell: "2.7 or less" (new); "1.0 or more" (" or more" reused)
- Tooltips: "Jakarta 1.55" (city), "South Africa 0.98 or more" (at least), "Indonesia 2.7 or less" (at most)
- Note 2, end changed: "... France EMP 2019, Italy Audimob 2019, the US NHTS 2017 and South Africa NHTS 2020."
- Note, new: "South Africa's survey missed most trips home, so its figure is an at-least limit. Indonesia's Sakernas
  counts commuters between districts smaller than our zones, so its figure is an at-most limit."
- Note, new: "City surveys for Jakarta 2000, Manila 2014, Karachi 2010, Shanghai 2024 and Guangzhou 2023 appear as
  lighter dots and never hold a country."
- Note 5, added: "The US counts workers aged 16 and over, from ACS 2016-2020 county flows."
