# T-7689 plan: Hong Kong and Singapore jobs in the right districts

Written 2026-12-25 against master c576cd2a6. I only read files and ran nothing. This is one landing, then a small plan edit and one queue job of about 1 h 45.

**Differs from the task's words**
- The task says "match both censuses". For Hong Kong I use the Planning Department's 2021 jobs table (TPEDM), not census table C125.
- C125 gives the New Territories by new town, with 163,786 workers in "other areas". It would need TPEDM to split it into districts anyway.
- TPEDM has all 18 districts in one table and agrees with the census by area:

| Area | TPEDM | Census |
|---|---|---|
| Hong Kong Island | 29.4% | 30.2% |
| Kowloon | 35.7% | 35.1% |
| New Territories | 34.9% | 34.7% |

**Goals**: none further away. The plan adds no refusal or rollback a player could meet.

## 1. Simplest model
- **Invariant: in a city with a published jobs table, each district's share of the pack's jobs is its share of that table.**
- The total stays as now: people x the World Bank's jobs per resident. Inside a district, jobs spread as now, by buildings, places and people.
- It uses tier 0's existing `jobs` hook and `england.spread_totals`, as Shanghai's `china.census_jobs` does. The new parts are one small table and one short module.
- **Why not New Zealand's `admin_totals` jobs table:**
  - Its hook also rescales people to the census. T-4656 decided against that for both cities, and Singapore's census leaves out about 1.8M non-residents.
  - It spreads the jobs the table lacks by today's guess, so part of the error would stay.
  - Avoiding both needs special cases in `plan_hooks`, `units`, `jobs_hook` and `plan_sources.census_isos`.
- **Why not the commute reach:** at any reach from 10 km up, about 20% of commuters still go to the wrong area (notes/T-7689.md).
- **Track rules:** 0 rows added, 0 removed.

## 2. Tables

| City | Table | On disk |
|---|---|---|
| Hong Kong | Planning Department, "2021-based Territorial Population and Employment Data Matrix", employment 2021 by District Council district (3,758,900 jobs) | yes: `artifacts/trainworld/scratch/hksg-commute/fetched/tpedm21.pdf`, readable as `tpedm-1.png` beside it |
| Singapore | SingStat Census 2020, employed residents by planning area of workplace, data.gov.sg `d_5b38192e9c6f8d2c5f38c70939c76e71` | yes: `fetched/sg_wpa_mode_region.json`, totals in `sg_pub.log` |
| Hong Kong outlines | `religiondots/data/geo/hk/hk_districts.gpkg`, field `district`, 18 units | yes |
| Singapore outlines | `religiondots/data/geo/sg/sg_subzones.gpkg`, 332 subzones joined by `planning_area` | yes |

- **Nothing to fetch.** The queue job downloads its own map extracts, as every rebuild does.
- The figures go into a tracked CSV, so the scratch folder can be deleted later.
- **Singapore rows:** 44 named planning areas, plus one row "Other planning areas" with 22,721. That row covers the 11 areas the census doesn't name (River Valley and Mandai among them) and includes a few people working abroad.
- Leave out "No fixed location" (174,780) and "Works from home" (68,974).

## 3. Changes
- **`pipeline/district_jobs.csv` (new):** iso2, unit, jobs, with source and url on each country's first line, as `guests.csv` does.
- **`pipeline/district_jobs.py` (new):**
  - `table`: reads the CSV.
  - `units`: district polygons, joined by name. An outline name with no row goes to "Other planning areas" in Singapore and stops the build in Hong Kong. A row with no outline always stops the build. Match names without regard to case. Find the religiondots files through `admin_totals.MAPS`, so it works in an agent tree.
  - `jobs`: the hook.
    1. Total = people x `tier0.worldbank`.
    2. Put airport staff on the incoming weight with `enrich_airports.airport_staff`.
    3. Spread each district's share with `england.spread_totals`.
    4. Print each district's share before and after, as `census_jobs` does.
  - `plan_hooks`: returns `jobs` and `jobs_url` only, never `admin_totals`.
  - `check <ids>`: read-only, modelled on `brazil.check`. For a built pack, using its own jobs as the weight, it prints each district's share now and after, the densest cell and the largest 2 km zone. Read the res-9 copy if there is one, else the live pack (`hon` has no copy).
- **Why airport staff goes in the weight:** tier 0 calls `airport_staff` only when a pack has no `jobs` hook. Without this step Hong Kong airport would lose its published 60,000 staff figure. Applied before the spread, it leaves the district shares exact.
- **`pipeline/country_rules.py`, `ARCHETYPE`:** add HKG and SGP as `("C", "district_jobs")`, so a later replan keeps the module.
- **`notes/T-7689/HKG.json` and `SGP.json` (new):** plan edits setting `module` and `archetype` on `hon` and `sin`, in the shape of `notes/T-4656/plan_edit_KWT.json`.
- **Docs:**
  - `data-register.md`: both cities' archetype and jobs cells. Hong Kong has no row in "Countries and their procedure" or "Jobs", so add them. Take Singapore out of the shared Jobs row.
  - `world-run.md` "A planned city": one row in the module table.
  - `code-map.md`: one line.

## 4. Readers (from a search)

| What | Readers | Owner |
|---|---|---|
| a config's `jobs` hook | tier0.py:716 (place cap off), :1268-1270 | `tier0.host_people_and_jobs` |
| `jobs_url` | tier0.py:1324 | same |
| jobs source text | pack_gate.py:553, then :790 and :812: a table's pack skips the two guess-only limits | same |
| `ARCHETYPE` | plan_sources.py:368, plan_zones.py:1775 and :2016, world_plan.py:671 | `country_rules.py` |
| a row's `module` | plan_config.py:43-48, :120-126 | the plan row |
| `airport_staff` | tier0.py:1281, now also `district_jobs.jobs` | `enrich_airports.py` |

`census_isos` (plan_sources.py:361) skips both countries because neither has an `ADMIN_TOTALS_CONFIGS` entry. No plan people change.

## Deletes
- Nothing in code. The jobs guess stays as the rule for places with no table, and as the spread inside each district.
- These two rows stop using it for district totals, with no fallback. A missing outline or name stops the build.
- Old saves need no conversion, because jobs come from the pack.

## 5. What the player will see
Hong Kong's offices and commuters move from the New Territories to Hong Kong Island and Kowloon. In Singapore, far more people commute to the Downtown Core and fewer to the west. Lines into the two centers get busier and some suburban lines get quieter, in existing saves too. Total jobs stay about the same.

**Not asked for** (out of the build)
- Both cities have nobody working at home; the censuses say 10.2% in Hong Kong (live-in helpers included) and 3.2% in Singapore. Add those shares later?

## 6. Edit time
No effect. Only the pack build changes.

## 7. Derived state
None. The CSV is the one copy, read at build time.

## 8. Expected shares

Commute model at today's 20 km reach, with the game's jobs and then the census's (`tables.md`):

| | Now | After | Census |
|---|---|---|---|
| Singapore commuters to the wrong area | 21.7% | about 8% | |
| Hong Kong commuters to the wrong area | 19.7% | about 8% | |
| New Territories residents working there | 75.6% | about 54% | 50.9% |

**Hong Kong.** Now, by area: Island 19.7%, Kowloon 27.7%, New Territories 52.5%. Today's split by district isn't on disk; `check` prints it. After:

| District | After | District | After | District | After |
|---|---|---|---|---|---|
| Central and Western | 10.4% | Kowloon City | 5.3% | Yuen Long | 4.1% |
| Wan Chai | 8.0% | Wong Tai Sin | 2.8% | North | 2.2% |
| Eastern | 7.9% | Kwun Tong | 10.5% | Tai Po | 2.6% |
| Southern | 3.1% | Kwai Tsing | 6.0% | Sha Tin | 5.9% |
| Yau Tsim Mong | 11.0% | Tsuen Wan | 4.5% | Sai Kung | 3.0% |
| Sham Shui Po | 6.1% | Tuen Mun | 3.5% | Islands | 3.1% |

**Singapore.** "Now" is added up by hand from `model.json`, so read it as within a few tenths. The biggest areas and biggest moves; `check` prints all 45.

| Area | Now | After | Area | Now | After |
|---|---|---|---|---|---|
| Downtown Core | 5.2% | 14.5% | Jurong West | 3.5% | 2.3% |
| Queenstown | 5.7% | 6.7% | Western Islands | 3.4% | 0.7% |
| Geylang | 4.6% | 6.0% | Hougang | 3.3% | 2.2% |
| Bukit Merah | 5.2% | 5.3% | Rochor | 3.1% | 1.6% |
| Tampines | 4.2% | 4.3% | Sengkang | 2.8% | 0.9% |
| Changi | 2.0% | 3.3% | Bukit Batok | 2.2% | 1.7% |
| Kallang | 2.4% | 3.2% | Marine Parade | 1.7% | 0.7% |
| Bedok | 4.4% | 3.1% | Bukit Panjang | 1.4% | 0.5% |

**Known gap:** Singapore's table counts residents only. Foreign workers' jobs follow the same pattern, so building sites and shipyards come out a little low and offices a little high.

## 9. Production files
- `trainworld/pipeline/district_jobs.py` (new)
- `trainworld/pipeline/district_jobs.csv` (new)
- `trainworld/pipeline/test_district_jobs.py` (new)
- `trainworld/pipeline/country_rules.py` (`ARCHETYPE`)
- `trainworld/notes/T-7689/HKG.json` (new)
- `trainworld/notes/T-7689/SGP.json` (new)
- `trainworld/docs/data-register.md`
- `trainworld/docs/world-run.md`
- `trainworld/docs/code-map.md`

No `.rs` or `.ts` files. Add one changelog item, area `demand`.

## 10. Tests and running it
**Worker** (no game run, no benchmark):
- `venv/Scripts/python.exe -m unittest` on `test_district_jobs.py`, run from `trainworld/pipeline`. Copy the made-up signals and mocks from `test_guests.py`. It must show:
  - each district's share of the jobs equals its share of the table, and the total is people x rate;
  - an airport raises its own district's cells without moving any district's share;
  - every CSV name matches an outline, and the hooks hold no `admin_totals`.
- `node trainworld/checks/gates.mjs --change feature`

**Orchestrator, after landing** (no queue job may be running while it lands):
1. Run `district_jobs.py check hon sin`.
   - **Stop if the densest cell passes the pack gate's `top_cell_jobs` limit.** This is a real risk. Singapore's densest cell held about 0.84% of 3.53M jobs, some 29,600 (T-3376). If it is in the Downtown Core, it grows about 2.8 times, to roughly 83,000 against the limit of 80,000.
   - Don't relax the limit without asking Anita; she set it on 12-15.
2. Dry-run both specs with `notes/T-3688/kit/plan_edit.py`, then `--go`. T-4364's copy refuses `--go`.
3. Queue `world_run.py rebuild T-7689 hon,sin --jobs {cores}` with writes packs and registry, locks own, backup true, `est_min` 105.

**What the job does:**
- Rebuilds two zones, `hon` and `sin`.
- Solves two groups, `hon-hk` and `sin-sg`. Neighbors such as Shenzhen, Macau and Johor Bahru stay fixed. Then the market update and a freeze.
- **Time:** the same two groups' solve took 73 min on 12-24, and builds, map reads and gates add about 30. So about 1 h 45 at 4 cores.

**Done when:**
- The build log's "after" shares equal the CSV's.
- Both packs pass the gate; both passed the joint gate on master on 12-24.
- The Hong Kong - Shenzhen and Singapore - Johor Bahru crossings are reported beside the 12-24 freeze. Report any change; tune nothing here.

## 11. Estimate and builder
- 30-40 min for the worker. T-7721's settings and census script took 8 min from launch to landing; T-7495's guest countries, a bigger change, took 69.
- **Builder:** Claude Sonnet or Gemini Neon. There is no track work, and the plan settles the source choices.

VERDICT: simplest
