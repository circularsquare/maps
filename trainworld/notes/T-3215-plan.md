# T-3215 plan: Canada's zones take their jobs from the 2016 census, by dissemination area

Planned 2027-01-01 by agent t3215-plan. This replaces the morning's version, which used the 2021 census. Nothing was built or downloaded. Scripts:
`C:\Users\anita\projects\maps\artifacts\trainworld\scratch\canada\` (`bases.py` the comparison, `da.py` the areas, `rest.py` the totals, `proto.py` and `dt.py` the 2021 forecast by place).
Track rules, edit time, game controls and saves: don't apply (no app or sim code).
**The 2016 table has not been opened.** What is known of it comes from its catalog entry. Step 1 opens it and has stop rules.

## Findings
1. **The 2021 census can't give a downtown, in any city.** It was taken in the May 2021 lockdown. Toronto's rule puts at-home workers back by income, and every downtown still gets 54-66% of the share of its
   metro's jobs that it had in 2016. Even the best case of a put-back by industry (every at-home job goes to office industries where they still work) closes less than half of the gap.
2. **A 2016 table exists** by dissemination area (DA, 400-700 residents) of work, for all provinces, with an open license. It was made on request, so it is not among the numbered census tables.
3. **Australia is the precedent**: its jobs are planned on the 2016 census, skipping the lockdown one of 2021 (T-1876, approved, not built yet; `docs/data-register.md`).
4. With DAs the census reaches every zone, so nothing depends on tracts any more: one rule for all 48 planned zones, where the tract version served 35.

### Downtown's share of its metro's jobs
| Downtown | Published, 2016 | 2016 share | 2021, Toronto's rule | 2021, by industry, at most | Area I summed (published) |
|---|---|---|---|---|---|
| Toronto | 503,575 | 18.1% | 11.9% (354,800) | 13.9% | 22.9 km2 (16.6) |
| Montreal | 299,245 | 17.6% | 11.1% (237,600) | 13.0% | 15.3 km2 (13.2) |
| Calgary | 137,030 | 23.5% | 12.6% (88,900) | 15.3% | 5.3 km2 (6.0) |
| Edmonton | 92,735 | 16.7% | 10.1% (66,500) | 11.3% | 9.2 km2 (not found) |
| Vancouver | 156,530 | 15.8% | 10.2% (137,000) | 11.4% | 7.3 km2 (not found) |

- Published: Statistics Canada, "Defining Canada's Downtown Neighbourhoods: 2016 Boundaries" (2016 census, the densest job areas), read as quoted on Wikipedia, since the agency's site refuses us.
  Vancouver is the city's own factsheets (2016 census, usual place of work, Downtown West 141,425 + Downtown East 15,105).
- The 2016 share is over the metro's workers at a usual place; Toronto's 18.1% is published. Shares are compared because our counts also hold workers with no fixed place, which published ones leave out.
- Other counts disagree, by boundary and method. Calgary: the city says about 156,000 in its Greater Downtown (2016). Edmonton: the city's business counts say about 80,000 (2018), 89,016 (2019-20), 62,614 (2023) and
  69,353 (2024). Toronto: the city's survey says 564,990 (2022) and 601,010 (2023). So Edmonton's 92,735 is the high end.

### The three bases
| | 2021, Toronto's rule | 2021, by industry | **2016, by DA** |
|---|---|---|---|
| Downtowns | 54-66% of the 2016 share | 65-77% at most | the source of the published counts |
| UBC's two tracts | 14,567 | not worked out | unknown until opened |
| Tables | three, all on disk | 194 MB more | two small files |
| Reaches | 35 zones, and an estimate outside tracts | the same | all 48 |
| Misses | offices | offices, partly | what was built since 2016 |

**2016 by DA is the pick**: closest to the published downtowns, and the simplest.
**What it misses**: growth since 2016, mainly Surrey Centre, Brentwood and Metrotown in Burnaby, and the warehouses by Calgary's airport. They keep their 2016 share. I have no published count of the gap.
**Toronto** would gain too: its downtown holds about 355,000 jobs by its rule, and its 2016 share of the same total is about 538,000. Toronto stays as it is here; a task for it is at the end.

## Model and invariant
**An area's jobs are its 2016 census jobs times one number, the same for all of Canada.**
- **The number** = Canada's census people of 2021 x tier 0's jobs a resident (World Bank, 0.511) / the table's total. About 1.25 if the table counts people at home, 1.36 if not. It fills in workers with no fixed
  place and growth since 2016, and keeps Canada at the jobs a resident every estimated country has. No table of metro totals is needed.
- It lands close to today's zone totals (metro's 2016 workers x 1.25, against the zone now): Vancouver 1,364,000 (1,375,000), Calgary 791,000 (787,000), Edmonton 739,000 (741,000), Montreal 2,291,000 (2,278,000).
- **Inside an area** jobs go to cells by tier 0's own weight, with `england.spread_totals`, as England's do.
- **2016 areas on 2021 outlines**: Statistics Canada publishes which 2021 area came from which 2016 area. Areas linked to each other form one group; the group's 2016 jobs go over the union of its 2021 outlines. Most
  are one to one (the guide has 54,185 such cases, 93.5%). So no 2016 outlines are needed, and the 2021 ones are those the people rule already fetches.
- **Which areas**: those the people rule takes (representative point in the outline), through one shared helper. In Vancouver 3 of 3,654 areas are mostly inside but fail that test; in Calgary and Edmonton none.
- **Cells in no such area** keep the estimate (the zone's people x 0.511 x the weight), as they keep GHSL's people. Cells: 283 of 19,718 in Vancouver, 27 of 40,446 in Calgary, 1,966 of 61,346 in Edmonton.
- **People who commute, and where workers live**: unchanged. Canada's at-home share is 0 in `work_from_home.json`.
- Why nothing simpler: keeping the estimate leaves UBC at about 6,300 jobs in the next build.

## Files needed from Anita (Statistics Canada's site refuses scripts, so by browser)
| File | From | Size | License |
|---|---|---|---|
| `2016_Place of Work DA for_All_Provinces.xlsx` | https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP2/NTZFMT (and its readme, 614 bytes) | 4,075,110 bytes | "Statistics Canada Open Data License" |
| `2021_92-156-X_DA_AD.csv`, the 2021 correspondence file for dissemination areas (may come as a zip; take the one without land area) | https://www12.statcan.gc.ca/census-recensement/2021/geo/aip-pia/correspondence-correspondance/index-eng.cfm | not found; the 2006 one was 2.2 MB zipped | Open Government Licence Canada on the 2016 edition; confirm on the page |

World data puts both in `trainworld/data/raw/ca/`, names unchanged. A worker can't write under `data/`.

## Steps
**The builder**
1. **Open the table before writing code** (a script in the scratch folder, `openpyxl` read-only, 5 minutes). Print the readme, sheets, columns, the count of DA rows, and their sum against the provinces' rows and
   against 13.9 million (usual place) or 15.2 million (with people at home). Print the sums for the places under "Proof". **Stop and report if**: DA rows hold under 95% of the provinces' total; over 2% of their
   jobs are in DAs the correspondence file lacks; or downtown Calgary or Edmonton is more than 15% from its published count.
2. `da_jobs()` in `canada.py`, cached in memory: {group of 2021 areas: jobs} and {2021 area: group}, times the one number. It reads the xlsx, or `2016_pow_da.csv` beside it when that is there.
   **It never writes under `trainworld/data`** (the worker guard refuses it). Only if loading the xlsx takes over 20 s: the builder writes that csv (area, jobs) in its scratch folder and says so in its report, and world data
   copies it in.
3. `_das(city, boundary)`: the outlines and the point test, out of `plan_population`, used by it and by the hook.
4. `plan_jobs(city, boundary, sig, weight)`, added to `plan_hooks` as `jobs`, with `jobs_url`. Join outlines with `geom.unite`. The source text must not start with "tier 0 proxy" (`job_density.proxy_source` and the
   pack gate read that); it names the 2016 census and the number.
5. `plan_ct_sectors` returns {} when no tract with a row lies in the zone. Today it would divide 0 by 0 there and hand every cell a NaN; with {} tier 0 falls back to shops and residents.
   Check it in `proof.py`: one call with `arcgis.features` replaced by a function returning [].
6. `ZONE_RULES["CAN"]` gets `"module": "canada"`, so a replan keeps it.

**World data, before batch 8's launch**
- Put the two files in place. Set `"module": "canada"` on the 44 Canadian rows without one, under the `plan` lock.
- Full builds for all 48. 18 were already in batch 8's list when I read it. Added: `edm`; 16 zones with tracts (abf gat gnp gup kgo kte ldo mef ota qeb rdd rgn sth tde wir woo); and 13 without (sre cpb ris crb lly rou
  pkl mmc crw bfa msj grw kcf). That is 30 x 95 s = 48 core-minutes, about 12 minutes at 4 cores. The 13 need no proof
  of their own: same code, and step 5's case is checked once with an empty tract list. If one fails the gate, leave its row without the module; the 13 hold 2.3 million people and lose nothing by waiting.
- The builds fetch outline pages, about 150-250 MB, judged from the 67 MB on disk.
- **The module also changes those 44 zones' people** from GHSL to the census by area. That is better data, but it meets the gate there for the first time.

## Proof, without a build
`proof.py` in the builder's scratch folder, run by its full C:/ path with the venv's python (allowed for a worker). It loads `data/work/<id>.tier0_signals.npz` and `.outline.geojson` for `van cag edm`, calls
`canada.plan_jobs` with `tier0.jobs_from(sig, 1.0, plan_config.job_blend("CA"))`, and sums places. Set `sig["pop"]` to `sig["pop_ghsl"]`. Areas are in `bases.py` and `da.py`. Montreal's signals are gone: check its
downtown from the table only.

| Place | Now | Must come to |
|---|---|---|
| Downtown Calgary | 166,500 (with the Beltline) | the table: 137,030 within 15%. In the game: that x the number, about 171,000 |
| Downtown Edmonton | 69,800 | the table: 92,735 within 15%. In the game: about 115,500 |
| Downtown Montreal | not read | the table: 299,245 within 15% |
| Downtown Vancouver | 128,000 | the table: 156,530 within 15%. In the game: about 195,000 (see below) |
| UBC, tracts 9330069.02 and .03 | 7,238 (peninsula) | at least 12,500 in the game. Under that, stop and report |
| SFU's tract 9330243.02 | 14,650 | its areas' census jobs x the number, within 1% |
| SFU, the mountain (area 59153695) | 3,616 | the same, within 1%; printed for the report |
| Airport (Sea Island) | 44,527 | printed, beside the 2021 rule's 40,350 |
| Surrey Centre, Brentwood, Metrotown | 16,490; 52,598; 45,398 | printed, beside 2021's 24,737; 39,357; 17,930 |
| All jobs in `van`, `cag`, `edm` | 1,375,000; 787,000; 741,000 | within 5% |

**Why 195,000 when 156,530 is published: not a fault.** Every area is multiplied by the one number for all of Canada, about 1.25 (156,530 x 1.25), which adds workers with no fixed place and growth since 2016. It applies
to every downtown alike, so compare the table with the published count and the game with the count x the number.

**New Goal for SFU**, in place of "about 10,000 (3,400 now)": "SFU's tract, which also holds the Lake City business park, has its census jobs, and the mountain has those of its own area." The 2021 rule gives the tract
about 12,700, and only 1,365 of its 7,485 usual-place workers were in education. SFU has about 7,000 staff over three campuses, so 10,000 on the mountain was never right.

After the builds world data reads the same places from the packs. Gate limits to watch: jobs a resident 0.25-0.7; the biggest cell (warns at 3% of a zone's jobs, fails over 80,000); the top 2 km zone (warns at 25%; Calgary's
whole downtown is about 22%). **Fort McMurray (`woo`)** was evacuated by wildfire when the 2016 census was taken, and its oil sites draw workers from far away: look at its total first. If it fails, leave that row without the module.

## What the player will see
In Vancouver, more people travel downtown and to UBC. Jobs on Burnaby Mountain and in Lake City follow the census. In Calgary downtown stays about as busy as today. Edmonton's downtown gets
busier, by about two thirds. Lines and stations stay where they are. Nothing changes before batch 8 ships.
Still a guess after this: where jobs sit inside an area, where workers live, and growth since 2016.

## Production files
- `trainworld/pipeline/canada.py` (`da_jobs`, `_das`, `plan_population`, `plan_jobs`, `plan_ct_sectors`, `plan_hooks`)
- `trainworld/pipeline/country_rules.py` (`ZONE_RULES["CAN"]`)
- `trainworld/pipeline/world_plan.json` (44 rows; data, on master under the lock)
- `trainworld/docs/country-data.md` ("Jobs": Canada beside England and New Zealand; "Canada": the "Plan rows" line)
- `trainworld/docs/world-run.md` (the `canada` row of the country-module table: also people and 2016 jobs by dissemination area)
- `trainworld/tools/opensource/files/NOTICE.md` (Statistics Canada's line: add the 2016 Census, since its open license asks for the source to be named; use the wording in the table's readme if it gives one)
- `trainworld/docs/data-register.md` (Canada's rows: jobs of planned zones from the 2016 table, and why not 2021; people by area in all zones; the module in the coverage row)

## Readers
- `plan_hooks["jobs"]`: `tier0.host_jobs`, and `tier0.signal_cells` line 727 (no cap on single places where a zone has a jobs hook, as in England).
- The jobs source text: `job_density.proxy_source` (`tier0.update_jobs`, `checks/pack_gate.py`): these zones stop counting as estimates, so T-791's density rule no longer applies to them. That is right: real counts replace it.
- `_ct_sectors`: also Toronto, through `ct_sectors`; untouched. Toronto's `jobs_and_commuters`, `pow_by_ct` and `commuters_by_ct`: untouched, so no proof for Toronto is needed.
- `host_jobs` adds airport staff only to estimates. The census has them already.

## Deletes
Nothing in code. Scratch: `98100480_ct_commuters.csv`, no longer needed.

## Done
Step 1 passes, the proof matches, and these pass as on master (run 01-01): `pipeline/test_university_sources.py` (12), `test_guests.py` (12), `test_row_caches.py` (3), `test_job_density.py`. No new test: the proof covers
a rule that runs once per rebuild. No changelog item at landing; world data adds one when the zones ship. No goal in GOALS.md is touched.
Estimate: 60 minutes, one landing. Budget: tooling, no game run.

## Possible task after this
**Toronto's downtown from 2016 too.** Context: Toronto's jobs come from the lockdown census, and its downtown holds 12% of the metro's jobs where 2016 had 18%. Goal: downtown Toronto at about 540,000 jobs, up from about 355,000.
A player would see much fuller trains into Union. Worth doing, but Toronto is fitted to real rider counts, so it needs a new fit.

VERDICT: simplest
