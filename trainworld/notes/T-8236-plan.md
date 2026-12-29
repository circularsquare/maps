# T-8236 plan — Airport and school steps use the zone’s shipped outline

**Call made mid-build, 12-29 05:54 (orchestrator, answering t8236's question 1):** Right as you recommend: file and source, 'size unknown' offline, stop with the command that prepares it, no prompt and no download in the two flags. Question: "The decision asks for name, source, size and waiting for yes. Offline a missing file has no known size in general (dynamic Wikidata, Geofabrik needs network HEAD). I recommend reporting the cache file and source, size unknown offline, and stopping with instructions to await explicit yes before separate preparation. No interactive prompt or download in the flags per plan. Is that right or should I use another size source or approval mechanism?"

One landing, one worker. Read against master `6129f1c4c`, with T-8110’s merged-pack change landed. Paths below are under `trainworld/` unless stated otherwise. Nothing was changed or run against world data.

## Simplest model and invariant

**A step that updates an existing pack reads its shipped boundary and already available inputs. Only a build creates a boundary or acquires missing inputs.**

The boundary is already stored once, in `data/packs/<id>.boundary.geojson`. `tier0.pack_outline` already reads it and joins its features. Use that reader once for either or both steps.

Keeping the work outline, restoring it, copying it back, comparing two outlines or locking the download would all preserve an unnecessary dependency. The pack itself answers which land belongs to the zone.

There is one complication. Changing the boundary reader alone meets the outline half of the Goal. Several independent input readers can still download. The Goal explicitly says “download nothing” (`TASKS.md:462-464`), so this landing must cover those too.

**Track rules:** 0 added, 0 removed, 0 rewritten. No track rule applies (`docs/track-rules.md:1-7,33-186`). No player refusal, rollback or save change. Goals unchanged, including Demand and world data 5 (`GOALS.md:52-58`).

## What happened tonight

- The 12-29 pass fetched eight Geofabrik files, replaced nine shipped boundaries and failed three zones sharing download temporary files. The boundaries were restored by hand. The largest reported difference was 0.8% of Salalah (`notes/T-8110.md:54-59`).
- Both standalone flags enter `tier0.build_boundary`. It calls the planned boundary supplier, which builds a missing work outline. Building reads inland water, which can download a country extract through a shared `.part` name (`pipeline/tier0.py:1826-1832`, `pipeline/plan_config.py:163`, `pipeline/osm_units.py:1060-1063,389-412`, `pipeline/osm_water.py:64-76,184,229-236,266-268`).
- Even **with** the work file, the builder writes the live boundary. It returns the merged source geometry, while the shipped geometry can be simplified, rounded or separately drawn (`pipeline/tier0.py:518-548`). The two shapes need not agree.
- A work outline is disposable. It belongs to the row caches cleared before rebuilding (`pipeline/row_caches.py:29-30,50-59`, `pipeline/world_run.py:1050,1092-1104`). The December wipe is documented (`ARCHIVE.md:2122`, `docs/world-run.md:74-77`). Ordinary shipping deletes cells and walking hand-offs only (`pipeline/world_run.py:1112-1114,1402`).
- **Unsure:** I cannot establish which cleanup removed each of the nine work outlines. Nothing about being shipped requires one to survive.
- T-8110’s earlier scratch proof disabled socket connections and substituted a cached boarding reader (`../artifacts/trainworld/scratch/t8110b/proof_merged.py:27-31,47-60`). It did not establish that the production CLI was offline.

## Changes

1. **`pipeline/tier0.py`, standalone dispatch.** Extract the two-flag branch into `update_pack`. Read `pack_outline` once, before either requested update. Pass the same geometry to education and airports, preserving their order. Missing shipped geometry raises the existing missing-outline error. Never consult the work boundary.
2. **`pipeline/netget.py`, `request`, new `cached_only` and `require_download`.** One scoped policy for this invocation. At a genuine download, stop immediately with the zone and missing input identified, before retries, temporary files or network activity. Restore ordinary build behaviour on exit. Do not add a user option.
3. **Direct downloaders.** Consult that same policy immediately before the direct request in `enrich_airports.wikidata_rows`, `routes.download`, `england._get` and `japan._get`. Japan uses curl. A socket-only guard would miss it. Keep their existing cache lookups and build behaviour.
4. Keep existing local computation, including terminal extraction from already available local sources. Preserve the distinction between an absent input and a cached answer saying there is no figure or no GHSL tile. Never substitute zero trips or discard a school source to finish offline.
5. Leave `main`, `finish`, `--everyday`, explicit boundary builds, cache preparation, merge eligibility and the light-pass sequence alone. The prefill stage already has its own job (`docs/world-run.md:582-600`).
6. **`docs/world-run.md`, “The light pass (T-3244)”.** State the source of the boundary, the offline requirement and how to prepare missing inputs before retrying. Explain that these steps still update their pack and audit.

## Readers, from a search

The proposed shared policy has one owner, `netget`. The shipped geometry has one reader for this purpose, `tier0.pack_outline`.

| Thing and owner | Readers and callers on master |
|---|---|
| Standalone dispatch — `tier0` | `pipeline/tier0.py:1820-1834`, `pipeline/light_pass.py:174-176`, `pipeline/merge_cells.py:585-588,601-628`, `pipeline/test_light_pass_airports.py:328-333` |
| Script dispatch — `run_redirect.run_main` | `pipeline/world_run.py:148-165`, `pipeline/run_redirect.py:22-36`. Preserve the normal main block and redirected paths. |
| Shipped boundary — `tier0.pack_outline` | `pipeline/tier0.py:1197-1202`, `pipeline/build_city.py:1158`, `pipeline/campus_pools.py:68`. Underlying reader `pipeline/outlines.py:9-22`, fixture `pipeline/test_campus_pools.py:90-93`. |
| Build boundary — `tier0.build_boundary` | `pipeline/tier0.py:1120,1184,1828`, `pipeline/build_city.py:719`, `pipeline/japan_zones.py:162`, `pipeline/test_guests.py:160`. Remove only the standalone call. |
| Education and airports — `tier0` | `pipeline/tier0.py:1185-1186,1570,1715,1830-1832`. Full builds still supply an education extract. |
| Shared network request — `netget.request` | `pipeline/netget.py:68`, `pipeline/arcgis.py:31`, `pipeline/build_city.py:562`, `pipeline/fit_board.py:45`, `pipeline/tier0.py:211,1275,1317,1343`, `tools/country/nz_employees.py:30`, `checks/runner_fixes.py:261-267`, `pipeline/test_netget.py:36,61`, `pipeline/district_jobs.py:93-95`. |
| Boarding query — `enrich_airports.wikidata_rows` | `pipeline/enrich_airports.py:220`, `pipeline/district_jobs.py:93-95`. Both batch and individual boarding lookups go through the existing fill routine (`pipeline/enrich_airports.py:212-244,283`). |
| Extract download — `routes.download` | `pipeline/routes.py:178`, `pipeline/china.py:272`, `pipeline/india.py:78`, `pipeline/korea.py:103`, `pipeline/nigeria.py:47`, `pipeline/parts_run.py:107`, `pipeline/osm_units.py:107`, `pipeline/osm_features.py:349,406`. |
| English download — `england._get` | `pipeline/england.py:127,144,248,274,276`, `pipeline/germany.py:42,78,122,137`, `pipeline/france.py:97`. |
| Japanese download — `japan._get` | `pipeline/japan.py:185,438,557,624,833`, `pipeline/japan_zones.py:71`. |

## Other writes and downloads

- Airports can fetch OurAirports, terminal extracts, Wikidata and GHSL (`pipeline/enrich_airports.py:145,605`, `pipeline/osm_elements.py:71-77`, `pipeline/osm_features.py:340-349,383-385`, `pipeline/tier0.py:200-219,1719-1728`). Neighbour ownership already reads shipped boundaries (`pipeline/enrich_airports.py:583-618`).
- Education can fetch World Bank figures, Wikidata students and parents, English school records and Japanese school records (`pipeline/tier0.py:452-471,501,1261-1299,1303-1327,1606-1608,1620-1636`, `pipeline/england.py:108-115,144`, `pipeline/japan.py:96-109,624`). Missing OSM education data already stops a standalone update (`pipeline/tier0.py:1205-1211,1573-1575`).
- Intended live writes remain the pack binary, header and corresponding audit (`pipeline/tier0.py:1698-1702,1788-1790`, `pipeline/canada.py:640-641`, `pipeline/packio.py:24-30`). Existing terminal cache creation is separate (`pipeline/osm_elements.py:66-77`).
- A combined invocation can finish education before airports fails. The existing through runner can also leave a failed zone at res-9 (`pipeline/merge_cells.py:622-628,657-659`). No new transaction or recovery system in this task.
- Other boundary-building entry points remain outside T-8236: `pipeline/build_city.py:991,1123-1131`, `pipeline/enrich_airports.py:627`, `pipeline/enrich_schools.py:39`, `pipeline/enrich_universities.py:145`, `pipeline/enrich_everyday.py:24`, `pipeline/enrich_medical.py:226`, `pipeline/enrich_parks.py:138`, `pipeline/canada.py:525,789,840`. These deserve separate consideration before anyone treats them as harmless refreshes.

## Deletes

- Delete the standalone call to `build_boundary` and its dependency on boundary-building configuration.
- Delete the ability of these two standalone steps to acquire missing inputs implicitly. Keep acquisition available to builds and explicit preparation.
- No work-outline fallback, copied outline, restoration step, new boundary cache or second geometry model. No save conversion or deferred deletion.

## What the player will see

No new control or message. Refreshing airports or schools leaves the zone’s displayed border where it was. Sites near an edge are assessed against that shipped border. Trip figures can consequently differ from a refresh using a rebuilt shape. Existing airport ownership and cross-zone trip rules remain in force.

## Not asked for

None. No additional player-visible change is proposed.

## Edit time and derived state

**Edit time ok.** Pipeline work only. One boundary read per invocation, shared by both steps. No world scan added, no cache bypass and no work on player edits, previews, stops, waypoints, pairs, lines or saves.

**Derived state: none.** The scoped download permission lasts only for the invocation. No data needs refreshing after an edit.

## Production files

- `trainworld/pipeline/tier0.py#update_pack#__main__` — `update_pack` new
- `trainworld/pipeline/netget.py#cached_only#require_download#request` — first two new
- `trainworld/pipeline/enrich_airports.py#wikidata_rows`
- `trainworld/pipeline/routes.py#download`
- `trainworld/pipeline/england.py#_get`
- `trainworld/pipeline/japan.py#_get`
- `trainworld/pipeline/test_light_pass_airports.py#PackUpdateTests` — new class
- `trainworld/docs/world-run.md`

## Done command, fixture, budget

**Fixtures.** Copy the temporary pack setup and `_make_pack` from `pipeline/test_light_pass_airports.py:24-46,152-178`, and the adjacent boundary and school-site example from `pipeline/test_campus_pools.py:84-95`. Write every fixture under the test’s temporary root. Redirect all pack, work, raw and outline paths. No live data.

New tests cite `docs/world-run.md` “The light pass (T-3244)”.

- Each flag alone and both together read the shipped geometry once. Missing and deliberately different work outlines have no effect. The builder is never called. Neither outline is created or changed.
- Missing shipped geometry stops before either update. A multi-feature shipped boundary contributes every feature.
- Warm inputs reach the intended updates. A missing required input at each network gateway stops before HTTP or curl, with no retry or invented data. Cached negative answers remain valid.
- After success and failure, ordinary builds can still acquire inputs, demonstrated with mocked transports.
- Preserve existing merged-pack eligibility, res-9 refusal and unrelated arrays. The existing tests cover these (`pipeline/test_light_pass_airports.py:49-118,316-347`).

**Stop** if the boundary-source test can reach the builder, any offline test reaches a transport, or the existing merged-pack tests regress. If the fixture does not reproduce in two runs, stop and report the shape needed.

**Commands**, from the maps root, once each:

```text
venv/Scripts/python.exe trainworld/pipeline/test_light_pass_airports.py
venv/Scripts/python.exe -m ruff check trainworld/pipeline/tier0.py trainworld/pipeline/netget.py trainworld/pipeline/enrich_airports.py trainworld/pipeline/routes.py trainworld/pipeline/england.py trainworld/pipeline/japan.py trainworld/pipeline/test_light_pass_airports.py
node trainworld/checks/gates.mjs --change fix
```

All three returned allowed for Gemini and Claude using `worker_allowlist.verdict` for `t8236` (`trainworld/tools/worker_allowlist.py:911-929`). The read-only environment required supplying the existing temporary-directory path in memory because Python’s usual temporary-directory probe requires writing.

**Budget:** pipeline fix. Zero game runs, benchmarks, builds, solves, live refreshes or freezes. No existing game check requires a master result. I did not run the Python tests or gates, so their current master result is unverified. No changelog item until a pack ships.

## Estimate and builder

**Gemini Neon, 70–85 minutes**, one landing. T-7837’s small education-cache change took about 14 minutes from launch to landing (`notes/launches.jsonl:2477`, `notes/landings.jsonl:1826`). T-6921’s much larger education-source replacement took about 226 minutes (`notes/launches.jsonl:2386`, `notes/landings.jsonl:1757`). These are elapsed times including landing work. T-8236 keeps both existing data readers and source formats.

**On the edge:** the four direct download gateways make this larger than the boundary fix alone. They are necessary for the literal offline Goal. A general network framework, a new preparation stage or an atomic multi-step update would exceed this landing’s scope.

VERDICT: simplest

## After the check (orchestrator, 12-29)

PASS WITH FIXES (`T-8236-check.md`); all three go in:
- `japan.py#mesh_table` downloads directly: the guard goes after its cache check too; add the file to Production files and a row to the test.
- In `routes.download` the guard stands right after the "path exists" return, before `geofabrik.url`.
- `pipeline/test_netget.py` is one of the done commands.
