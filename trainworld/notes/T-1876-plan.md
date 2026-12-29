# T-1876 — Australian census jobs

**Recommendation: approve a 45 MB comparison first. Hold the Australian rebuild.** The census is promising, but the repository overstates the geographic detail available from the proposed source.

## Simplest model

**Invariant:** Each Australian pack keeps its existing total number of jobs. The census determines each workplace area's share, and the existing tier 0 weights distribute that share within the area.

This preserves the existing population and employment assumptions. It needs no new demand model, runtime cache, player setting or repair after edits.

There is already a close precedent in `trainworld/pipeline/district_jobs.py:50–70`, used for Hong Kong and Singapore. The existing distribution function is `trainworld/pipeline/england.py:168–184`.

## Downloads requiring Anita's approval

| File as listed by ABS | Source page | Licence | ZIP size |
|---|---|---|---:|
| 2016 Working Population Profile, Statistical Area 2, Australia, short headers | [ABS Census DataPacks](https://www.abs.gov.au/census/find-census-data/datapacks) | CC BY 4.0 | 23 MB |
| 2016 Statistical Area 2 geography boundary, ESRI Shapefile | [ABS Census DataPacks](https://www.abs.gov.au/census/find-census-data/datapacks) | CC BY 4.0 | 22 MB |
| **Total** | | | **45 MB** |

The [ABS licensing terms](https://www.abs.gov.au/website-privacy-copyright-and-disclaimer) require attribution. The repository records the 2016 boundary filename as `1270055001_sa2_2016_aust_shape.zip` in `religiondots/sources/au_geo.md:67–68`. I could verify the DataPack's published title and size, but not its exact ZIP filename or internal column names.

Neither archive appeared in the local data directories I searched. Existing Australian geography in `religiondots` is from 2021.

**Ask Anita:** May we download these two ABS files, approximately 45 MB combined, to compare workplace locations with the existing Australian packs?

## Source correction

`trainworld/TASKS.md:189–192`, `trainworld/notes/T-1857.md:20–22` and `trainworld/docs/data-register.md:233` point towards the 2016 Working Population Profile.

The register and earlier notes assume destination-zone counts are available in that DataPack. The [ABS release description](https://www.abs.gov.au/ausstats/abs%40.nsf/Latestproducts/2069.0.30.006Main%20Features12016) lists SA2 as its finest available geography.

The [2016 destination-zone download](https://www.abs.gov.au/statistics/people/population/census-population-and-housing-destination-zones/latest-release) provides boundaries and geographic correspondence files. Its 59.06 MB shapefile does not supply the missing workplace counts. **Do not download it for this task.**

Matching geography matters. An earlier investigation found that joining 2021 Australian data against 2016 boundaries silently lost coverage of 15.2% of the population (`religiondots/sources/au_geo.md:67–76`).

## Is it worth rebuilding Australia?

**On the edge.** Real workplace shares could improve commuter destinations considerably, particularly suburban employment centres. The available SA2 geography and the age of the census limit how confidently I can predict the gain.

The current packs already have a meaningful jobs model.

| Existing input | Sydney | Melbourne |
|---|---:|---:|
| Jobs | 2,777,009 | 2,654,419 |
| Non-residential buildings | 30% | 30% |
| OSM workplaces | 50% | 50% |
| Population | 20% | 20% |

Sources are `trainworld/data/built/res9/syd.json:288–300` and `trainworld/data/built/res9/mel.json:288–300`. Melbourne also has 16,290 jobs moved onto airports for their staff.

There is evidence that census shares can help elsewhere. Hong Kong's Central and Western district went from 5.8% to 10.4% of jobs, and Singapore's Downtown Core from 5.2% to 14.5% (`trainworld/ARCHIVE.md:544`). These results do not establish Australia's improvement.

The original Australian build took 132 minutes and its join another 66 minutes on nine cores (`trainworld/notes/T-1857.md:103–106`). Today's runner differs, so those are historical costs. Master now contains **29 shipped Australian rows**, including Whyalla at `trainworld/pipeline/world_plan.json:444464–444484`, while `trainworld/docs/data-register.md:45` still describes 28.

I would wait for measured Australian results before spending that rebuild time.

## Proposed landing

One Gemini Neon worker, approximately 45–75 minutes after download approval. The closest precedent is T-7689 (`trainworld/notes/landings.jsonl:1728`, `trainworld/notes/T-7689-plan.md:182–184`). The estimate is mine.

1. Read the national workplace totals and matching 2016 SA2 polygons. Verify unique codes, unmatched counts and geographic coverage.
2. Compare the existing Sydney, Melbourne, Brisbane, Perth and Adelaide packs with the census shares using their existing cells.
3. Report the job shares of major employment centres, the proportion of jobs changing location, the busiest 2 km squares and airport employment.
4. Stop if the comparison cannot demonstrate a meaningful correction to where commuters travel, or if boundary and airport handling makes the replacement unreliable.
5. Only after a favourable comparison, connect the Australian jobs hook and schedule the country rebuild separately through the queue.

The comparison should follow `trainworld/pipeline/brazil.py:535–561` and `trainworld/pipeline/district_jobs.py:77–99`. Both provide existing approaches for comparing job distributions without rebuilding packs.

### Readers and ownership

| Reader | Owner |
|---|---|
| `trainworld/pipeline/plan_config.py:118–135,195` | Australian `plan_hooks` supplies country settings |
| `trainworld/pipeline/plan_sources.py:368–377` | Country module discovery |
| `trainworld/pipeline/tier0.py:1087–1112` | Employment totals, distribution and airport handling |
| `trainworld/pipeline/tier0.py:1123–1138,1150` | Commuter inputs and source attribution |
| `trainworld/pipeline/england.py:168–184` | Distribution within workplace areas |

The whole-city implementation in `district_jobs.py` assumes one city's complete district table. Australia spans multiple packs. Reusing that assumption directly could assign national jobs repeatedly. The Australian hook must select the applicable workplace areas once.

### Production files

Conditional on the comparison succeeding:

- `trainworld/pipeline/australia.py` — `plan_hooks`, new workplace reader and `plan_jobs`.
- `trainworld/pipeline/test_australia.py` — new tests for workplace totals, matching geography and adjacent packs.
- `trainworld/docs/data-register.md` — correct the source and geography.
- `trainworld/docs/world-run.md` — update the Australian module description.
- `trainworld/notes/T-1876.md` — comparison results and decision.

## Deletes

Remove the Australian module's assertion that jobs always use tier 0 (`trainworld/pipeline/australia.py:59–63`) when the replacement lands. Remove the inaccurate destination-zone DataPack claim. Keep the shared tier 0 implementation for countries that use it.

## What the player will see

Commuters should travel more often to actual employment centres. Existing lines serving those centres may attract different passenger numbers. Population, controls and track behaviour stay unchanged.

**Edit time and derived state:** All additional work happens during pack construction. No additional work per player edit or preview. No new state requiring synchronization. Track-rule rows added or removed: zero.

**Verification:** Compare against master's packs, test conservation of jobs and geographic ownership, then use the existing queue's build and solve gates (`trainworld/docs/world-run.md:14–37`, `trainworld/docs/adding-a-country.md:151–165`). The worker command allowlist check could not complete because the read-only environment had no writable temporary directory. No downloads, builds or game checks ran. No files changed.

The comparison is worth doing. The nationwide rebuild remains unproven.

VERDICT: simplest
