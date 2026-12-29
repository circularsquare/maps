# T-315 plan — University students on the right campuses

**Call made mid-build, 12-29 07:22 (orchestrator, to t315):** Neon's review: one finding. campus_locator in pipeline/tier0.py builds its STRtree from cached outlines without shapely.make_valid, while site_inside in the same file wraps the same column in it. Check it and, if right, wrap it the same way (share one helper if both then read the same outlines). Then rebase onto master with agent-tree.mjs, rerun the university, campus pool and education source tests and the gates, and report ready to land in 8 lines with the landing sentence and your --left context and goal. Review: artifacts/trainworld/review/t315-T-315-final-20261229071738234634-neon.md

**Worth doing in the US.** Of 1,631 campuses I could compare individually, **954 (58%) change by more than a third**, across 216 of the 228 planned US zones.

| City | Campuses changing by more than a third |
|---|---:|
| Los Angeles | 31 |
| San Francisco | 21 |
| Chicago | 20 |
| Atlanta | 14 |
| Seattle | 12 |
| Minneapolis–Saint Paul | 10 |
| Kansas City | 10 |
| San Diego | 9 |
| Pittsburgh | 9 |
| Phoenix | 8 |
| Denver | 6 |
| Charlotte | 4 |

Some differences are large enough to change where a player would build a line.

| Campus | Current estimate | IPEDS |
|---|---:|---:|
| Southern New Hampshire University | 50,512 | 4,235 |
| Davidson College | 44,818 | 1,901 |
| Colorado School of Mines | 43,152 | 7,338 |
| University of Southern California | 5,746 | 41,087 |
| University of Florida | 13,151 | 46,397 |
| Florida State University | 8,577 | 37,516 |

**Measurement limits.** These are reconstructed campus estimates using master's sizing functions, cached education outlines and pack totals. I required matching names, one IPEDS point inside the campus outline and a unique matched reporting site. I excluded ambiguous matches and Bay County, whose cached site counts disagreed. These are student counts, not measured changes in rail riders.

The 12 planned zones without a demonstrated change are McAllen, Albuquerque, Ventura, Larimer, Bay, Summit, Harrison, Atlantic, Cameron, Hawaii, Kauai and Nantucket. That does not establish that their figures are right.

**France and Germany remain unmeasured.** I found no local national institution enrolment files for either. I cannot yet say whether those two changes are worth doing.

## Scope and evidence

Master `7969aeef2`, checked against the relevant files read at `a1b2adf5e`. Paths below are relative to `trainworld/`.

- `TASKS.md:538-541` asks for official US enrolment and institution counts in France and Germany.
- `notes/T-315.md:5-9` describes the earlier name-matching problem. Master already matches names and shares counts across campuses.
- `ARCHIVE.md:3024,241` folds T-1019 and T-505 into this task.
- `notes/T-505.md:5` names the French ministry and German GENESIS leads. Neither was evaluated there.
- `docs/country-data.md:111-156` describes the existing worldwide estimates.
- `docs/demand-rules.md:6-14,62,65,67` supplies the demand principles and rules M20, M23 and M25.

**Split by landing.** The three-country request is bigger than one 90-minute run. This plan builds the US part only. France and Germany each need their own source assessment and subsequent landing if worthwhile. A separate world-data run rebuilds the US packs.

**Difference from the present look.** US students will be concentrated at official directory locations, as in the nine hand-built US packs. This loses the existing spread across mapped campus outlines. Anita should know that before building.

## Simplest model and invariant

**Each eligible US reporting institution contributes its official in-person enrolment once, at its reported site or the merger sites already recognised by the IPEDS reader.**

The official file supplies both the number and the location. Matching that number back onto OSM names, dividing it by estimated areas and repairing overlaps would recreate a problem the source already solves.

Master's `pipeline/enrich_universities.py:38-120` already handles eligibility, distance learning, absorbed institutions and boundary selection. Reuse it.

The current worldwide method is insufficient because `pipeline/tier0.py:1632-1644` scales even counted campuses to the zone's population-based total. An official count used only as a weight would still give the wrong result.

**On the edge.** Keeping the campus outlines would give better placement around very large campuses. I cannot establish that the extra matching and splitting machinery earns its cost. Start with the existing US directory model.

Track rules added **0**, removed **0**, rewritten **0**. No track, stop or waypoint behaviour changes. No new refusal, rollback or goal conflict.

## What the player will see

After the US packs are rebuilt, university trips will go to places with more students and away from campuses that currently attract too many. A station near Davidson College should serve fewer university trips. A station near the University of Southern California should serve more. Some destinations will move within a campus to its official address. Existing lines and stations stay where the player put them.

## Not asked for

Should we keep students spread across the grounds of large universities when the official address represents the whole campus?

Leave that out pending Anita's answer. No new controls, labels or shortcuts.

## Sources and downloads

**US landing needs no downloads.** All three inputs used by `pipeline/enrich_universities.py:24-35,146,196-197` are already in `trainworld/data/raw/`.

| Local file | Bytes | Source |
|---|---:|---|
| `hd2023.zip` | 1,110,720 | [NCES IPEDS Data Center](https://nces.ed.gov/ipeds/datacenter/) |
| `ef2023a_dist.zip` | 221,386 | Same, 2023 distance enrolment |
| `ef2022a_dist.zip` | 444,720 | Same, prior-year merger shares |

These are existing NCES public-use inputs. I did not independently verify the licence terms for redistribution.

France and Germany have local boundaries, population and commuting inputs under `data/raw/tier0/france/` and `data/raw/tier0/germany/`, alongside the worldwide Wikidata caches. I found no corresponding institution enrolment files.

**No French or German download proposed for approval yet.** Exact filenames, download pages, licences, sizes and coverage remain unverified. Their source-assessment landings must establish those before requesting approval. No downloads were made.

## Changes

- `pipeline/enrich_universities.py` — extract the existing directory reading and cell allocation from `main` into `university_inputs`. Both US build paths call it. Return the allocation, source metadata and audit information together.
- Keep `eligible`, `merged_sites` and `institutions` as the sole authority for eligible counts and merger shares.
- Keep the existing cell placement and coverage check. Distinguish an empty eligible directory selection from a positive source total that failed to place.
- `pipeline/usa.py` — `plan_hooks` supplies the university input only for US units, alongside the existing US-only jobs and everyday hooks. Puerto Rico takes the existing path.
- `pipeline/tier0.py` — `education_osm` selects the country input before university estimation, as it already does for schools. Keep planned adult origins and school processing unchanged.
- Separate the existing worldwide university calculation into `estimated_universities`. Both sources return the inputs needed by the existing pack writer, audit and report.
- Record the actual source and totals in the university header. Keep the hand-built packs' ACS origin description separate from the planned packs' adult weights.
- Update the two source descriptions. No application, Rust, trip-rate or pack-format change.

## Readers, from grep

| Thing | Existing readers or callers | One owner |
|---|---|---|
| Directory source selection | `pipeline/enrich_universities.py:146,196-197` | `enrich_universities.university_inputs` |
| Eligible totals and mergers | `pipeline/enrich_universities.py:66,85-86` | `enrich_universities.eligible`, `merged_sites` respectively |
| Institution selection | `pipeline/enrich_universities.py:146`, `pipeline/test_university_sources.py:19,26,29,36,39,52,56` | `enrich_universities.institutions` |
| Hand-built university entry | `pipeline/build_city.py:1099`, `pipeline/enrich_all.py:34`, `pipeline/enrich_universities.py:208` | `enrich_universities.main` |
| Country hook dispatch | `pipeline/plan_config.py:126,135-136` | `usa.plan_hooks` |
| Planned education entry | `pipeline/tier0.py:1185,1830` | `tier0.education_osm` |
| Worldwide university sizing | `pipeline/tier0.py:1624`, `pipeline/test_campus_pools.py:46,172,175,184,192` | `tier0.university_sizes` |
| Worldwide campus inventory | `pipeline/campus_pools.py:61-72`, `pipeline/wikidata_prefill.py:57-58` | `campus_pools.world_sites` |
| University header and totals | `pipeline/read_pack.py:458-462`, `checks/pack_gate.py:583,739-743,852` | Existing pack writer for each build path |
| University destination array | `pipeline/merge_cells.py:95`, `pipeline/read_pack.py:460`, `checks/pack_gate.py:583,852`, `sim/src/demand/cross.rs:183`, `sim/src/demand/everyday.rs:1263-1265` | Existing pack writer |
| Loaded destination weights | `sim/src/demand/everyday.rs:853,1179,1355,1491` | `everyday.rs` |
| Existing array fixtures | `sim/src/demand/everyday/tests.rs:320,388,425`, `checks/test_pack_gate_sample.py:76` | Existing respective test suites |

The audit writers are `pipeline/enrich_universities.py:199-202`, `pipeline/tier0.py:1699-1703` and `pipeline/canada.py:863`. I found no production Python reader of those audit files. Canada stays unchanged.

## Deletes

- Remove the directory-selection and placement block from `enrich_universities.main` when the shared function takes ownership.
- Remove the inline worldwide university calculation from `education_osm` when extracted.
- Remove the planned US use of the worldwide university estimate, national scaling, campus caps and near-home remainder.
- Keep the worldwide method for countries it still serves. An IPEDS read or placement failure must never silently select it.
- Remove the obsolete university reference to T-1019 in `docs/data-register.md`.
- No save conversion. `SPEC.md:402-404` establishes that destination inputs come from versioned packs.

## Edit time and derived state

No whole-world scan inside a stop, pair or line loop. No save work, preview work or new simulation cache. The national directory is read during pack construction using the existing source cache.

The pack array, header totals and audit must come from the same allocation. Existing pack rebuild, merge and cross-zone solve regenerate downstream figures. No new persistent lookup table.

## Production files

- `trainworld/pipeline/enrich_universities.py#main#university_inputs` — `university_inputs` new
- `trainworld/pipeline/usa.py#plan_hooks`
- `trainworld/pipeline/tier0.py#education_osm#estimated_universities` — `estimated_universities` new
- `trainworld/pipeline/test_university_sources.py#UniversitySources` — new test methods
- `trainworld/docs/country-data.md`
- `trainworld/docs/data-register.md`

## Done command, fixtures and budget

Builder **Gemini Neon**, Tooling budget, no game runs or benchmarks (`tools/brief.py:63-67`).

- `venv/Scripts/python.exe trainworld/pipeline/test_university_sources.py`
- `venv/Scripts/python.exe trainworld/pipeline/test_campus_pools.py`

Master's university source suite passed all four tests in this review. The campus suite needs temporary files (`pipeline/test_campus_pools.py:63-68`), so I did not run it in this read-only workspace.

Both command forms appear in `tools/worker_allowlist.py:275-284`. The actual allowlist verdict remains unverified because its permission setup requires a writable temporary directory (`tools/gemini_agent.py:136`). No existing game check is requested.

Copy the fixtures in `pipeline/test_university_sources.py:12-29,43-57`. New test comments cite `docs/country-data.md` **Universities**.

- Show that the same selected institutions and cells give identical official destination weights through both US paths.
- Show that the planned path preserves its adult origins and schools, even when the national estimate differs.
- Show that a merger crossing a boundary contributes only its eligible local share.
- Show that no eligible institutions produce an empty purpose, while failed placement of positive enrolment retains the existing coverage check.
- Show that Puerto Rico and the worldwide estimate still use their existing source.

**Stop** on a new failure in either named suite, a mismatch against the hand-built allocation on the same fixture, or a failure of the existing coverage check. Do not change expected results or loosen `checks/pack_gate.py:70,739-743`.

## Estimate and remaining landings

**65–80 minutes**, including extraction, integration, tests and documentation. Comparable country-data changes landed in `notes/landings.jsonl:669,1728` (T-6307 and T-7689). Those records give changed lines and landing times, not worker duration. The estimate is my judgement, with extra time for sharing two existing build paths.

Separate landings remain for the US rebuild and pack-gate comparison, French institution counts, and German institution counts. Keep T-315 open until the outstanding country decisions are recorded.

**Review qualification.** The US model is ready to build once the worker command permissions are verified. The European source assessments and their player-visible benefit remain unresolved. No repository files were changed.

VERDICT: simplest

## After the check (orchestrator, 12-29)

Neon's check (`T-315-check.md`): PASS WITH FIXES. All three go into the build:
- Spread each site's official count over the OSM campus outline that holds its address, with the existing `campus_spread`; the largest outline wins, and a site in no outline stays at its point.
- `docs/adding-a-city-by-hand.md` still says universities come from tier 0 until T-1019: correct it.
- `location_match_share` with no eligible institutions in a zone must not divide by zero.
