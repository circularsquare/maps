# T-6920 plan: builds read terminals, medical places, hospital buildings, parks and places from the extract

**Call made mid-build, 12-17 18:26 (orchestrator, to t6920):** Wekepeke: accepted. The relation r64647 is the park's real outline, both are valid, and assembling relations better is part of this plan. Stuck-browser runner check: find out whether it fails on master too (T-6885 landed today at e842562e3: one 600 s open deadline, no retry after an opening timeout, progress each minute), by running only that check in a clean state against master's code. If it fails on master, it is not yours: say so with its output and stop. If only your tree fails it, fix the cause. Report.

Written 12-17 against master bf5d8e167. Paths are under `trainworld/pipeline/` unless they say otherwise. Read-only
probes in `artifacts/trainworld/scratch/t6920p/` (compare_wor.py; logs wor.log, nhv.log, nhv2.log, why.log).

**Plan check (Neon, 12-17, notes/T-6920-check.md): VERDICT: simplest, PASS WITH FIXES.** Part of the plan:
(1) test_enrich_medical.py: also drop `test_queries_use_out_geom_for_relation_members` (calls the deleted query
builders) and update the assertion on `seen_q` from `overpass.fetch`; (2) build_city.py: set `"extract"` for the nine
US metros and `tor` from the one `world_plan.json` load the module already does, not a load per metro, and let
`water_source` read `CITIES[cid]["extract"]`; (3) `enrich_osm(city)` is called in `canada.py#finish` (not `#main`);
also drop tier0.py's unused `import canada` and the stale `overpass.fetch` mention in campus_outlines.py's docstring.

## Worth doing? Yes: small, one landing, about 45 min
- **Most of it exists.** Canada (T-277) and every tier 0 row already write these caches from the extract:
  `canada.osm_caches` reads `osm_features` (T-363 made its .areas/.points files a superset for exactly these reads)
  and writes the same Overpass-shaped JSON the readers take. tier0.finish calls it; `places.from_extract` serves
  every config with an `extract`.
- **So the premise is half right.** Syria, Lebanon, Jordan and every other tier 0 row make no Overpass call in a
  build today. Only the nine US hand configs (bal bos nhv nyc phl pvd spf wdc wor) and Toronto still do: their
  configs have no `"extract"` key, so `enrich_airports.terminals`, `enrich_medical.facilities`/`floor_area`,
  `enrich_parks.fetch_tiles` and `places.fetch` post to Overpass. That is what failed on 12-17: nyc's
  `build:build` (osm_medical_nyc) and bos's `build:places` (world_plan.json run.failed).
- **Nothing found that makes it too complex:**
  - Relation multipolygons: GDAL assembles them and `osm_features.read` already mimics GDAL's hiding of member
    ways (member_of, T-363). It does better than `overpass.polygon`: the terminals query's `out geom tags` has no
    relation members, so a terminal relation never counted (nhv: Tweed's "Departures", r17949422, 1,727 m2), and
    wor's parks lost four relations Overpass's members could not ring (Becker Field, Porter Land).
  - Bounding boxes across extract edges: the plan row's `extracts` list covers the pack's states, and
    `osm_features.read` takes the list and keeps an object in two extracts once (T-431). Everything but terminals is
    then cut to the boundary.
  - Hashes: packs record `sha256(overpass.cache_bytes(...))` only as a label in the header's `sources` line
    (enrich_medical.py:321, enrich_parks.py:307); nothing compares it. Cache names and format stay.

## Simplest model and invariant
- **Invariant: a build's OSM terminals, medical places, hospital buildings, parks and places come from its config's
  `extract`, through one module; no build step posts to Overpass.**
- One module, **osm_elements.py** (the T-277 code moved out of canada.py), with one function per cache:
  `terminals(city, boundary)`, `medical(city, boundary)`, `hospital_buildings(city, sites)`, `parks(city, boundary)`.
  Each returns the cache's elements, reading the existing per-row cache when it is on disk (names from row_caches,
  unchanged) and otherwise writing it from `osm_features.read(b.CITIES[city]["extract"], ...)` first.
- The readers call these instead of `overpass.fetch`, so order stops mattering: build_city's US path reads terminals
  early (`airport_jobs.move_to_terminals`, before enrich), which an up-front `osm_caches` call would have to know.
- The two monkeypatches of `enrich_parks.fetch_all` (tier0.medical_parks, canada.enrich_osm) go: parks always come
  from `osm_elements.parks`.
- `hospital_buildings` masks by the reader's kept hospital sites (buffer 0.0005, as canada's mask) instead of every
  hospital in the bbox. Same counted buildings, since `floor_area` keeps only those inside a kept site.
- Every config has `"extract"`: the nine US configs and tor get their plan row's `extracts`, set where
  `_us_metro_keys` already reads the row (build_city.py:501-511; the row owns the list, and `plan_config.planned()`
  already loads the plan at import).
- Nothing simpler: falling back to the extract only when Overpass fails would keep two sources and two code paths
  for the same cache. Track rules: none touched, 0 rows added, 0 removed.

## Changes
- **osm_elements.py (new):** `_hstore`, `_ring`, `_elements`, `_write` from canada.py; the four functions above, with
  the same OGR filters as `canada.osm_caches` (terminals: `aeroway = 'terminal'`; medical points and areas; buildings
  `building IS NOT NULL` under the sites' mask; parks areas and park points), bbox = boundary bounds + 0.05 degrees.
  The cache's `"source"` names the extracts (osm_features.label).
- **enrich_airports.py#terminals:** elements from `osm_elements.terminals`; the query string and `bbox_of` go.
- **enrich_medical.py#facilities#floor_area#main:** `osm_elements.medical` (boundary None: the cache must exist, as
  hospital_beds.py:48 needs) and `osm_elements.hospital_buildings(city, site polygons)`. `facilities_query`,
  `buildings_query` go. `main`'s source line names the cache's `"source"` instead of "Overpass".
- **enrich_parks.py#places#main:** `osm_elements.parks`; `query`, `fetch_all`, `fetch_tiles`, `TILE_DEG` go; `main`'s
  source line as medical's.
- **places.py#build:** always `from_extract(cfg["extract"], bbox)`; `fetch`, `query`, `OVERPASS`, the
  `osm_places_<id>.json` branch and `main`'s 5 s sleep go; docstring updated.
- **tier0.py#finish#medical_parks:** drop the `canada.osm_caches` call and the monkeypatch; `medical_parks` becomes
  two plain `main` calls (or is inlined).
- **canada.py:** `osm_caches` and its helpers go; `enrich_osm` goes, `main` calls the three enrich mains.
- **enrich_all.py#main:** the Canadian branch keeps its everyday, schools and universities, then the shared three.
- **build_city.py#_us_metro_keys:** adds `"extract"` from the row; tor gets the same (it has a plan row, ontario).
- **overpass.py:** `fetch` and `bbox_of` go (no reader left); docstring: the cache helpers plus `query`/`post_query`
  for campus_outlines.py and market_drives.py's ferry ways.
- **row_caches.py:** `PARKS`, `PARK_RELATIONS`, `PLACES` go (nothing writes them).
- **Tests:** test_enrich_medical.py patches the two `osm_elements` functions instead of `overpass.fetch`; its
  query-shape asserts (:96-98) go. test_overpass.py drops the `overpass.fetch` and `places.fetch` subtests (campus
  and `query` stay). checks/runner_fixes.py#overpass_cache_check uses `read_cache` where it used `fetch`.
- **Docs:** docs/adding-a-city-by-hand.md (:105-106, :110-111, the :336 table row, :479), docs/world-run.md:213
  (`osm_places_<id>.json` no longer a row cache), docs/code-map.md:586 (overpass.py's role, the new module).

## Readers, from a search
- `overpass.fetch`: enrich_airports.py:374; enrich_medical.py:92, :149; enrich_parks.py:127, :139;
  checks/runner_fixes.py:122; test_overpass.py:27; test_enrich_medical.py:80 (patch). Owner after: osm_elements.
- `canada.osm_caches`: tier0.py:1331; canada.py:1029. `enrich_parks.fetch_all` patched: tier0.py:2003-2008,
  canada.py:1032-1037. `canada.enrich_osm`: canada.py:603; enrich_all.py:31.
- `enrich_airports.terminals`: airport_jobs.py:33 (US build, before enrich); enrich_airports.py:521; tier0.py:1848.
- `enrich_medical.facilities`: enrich_medical.py:251; hospital_beds.py:48 (keep=, no boundary);
  test_enrich_medical.py:81, :149, :168, :191.
- `enrich_parks.places`: enrich_parks.py:216.
- `places.fetch`: places.py:219; test_overpass.py:27.
- Config `"extract"`: places.py:212; tier0.py:691, :1331, :1703; plan_hand_cities.py:24 (skips rows that have
  extracts); china.py:264; india.py:91; korea.py:101; nigeria.py:45; japan_zones.py:183. Only places.py runs for
  the US and tor configs, which is the point. Owner: the plan row (planned and US/tor configs), else the hand config.
- Row cache names: row_caches.py:38-40; enrich_parks.py:125; places.py:72, :211, :347; tools/aws/wavepack.py:46
  (globs `osm_places_<id>.json`, "should not exist": delete the line).
- Still Overpass after this, none in a row build: campus_outlines.py (world band tool), market_drives.py:248 (extra
  ferry ways, one cached file, refetched only when EXTRA_WAYS changes), realnet.py:1508 (test sets).

## Deletes
- canada.py `osm_caches`, `_hstore`, `_ring`, `_elements`, `_write` (moved), `enrich_osm`.
- enrich_parks.py `query`, `fetch_all`, `fetch_tiles`, `TILE_DEG`; enrich_medical.py `facilities_query`,
  `buildings_query`; enrich_airports.py's terminal query; overpass.py `fetch`, `bbox_of`; places.py `fetch`, `query`,
  `OVERPASS`; row_caches.py `PARKS`, `PARK_RELATIONS`, `PLACES`; tier0.py's monkeypatch; wavepack.py:46.
- **Data, for the orchestrator after the check below** (Overpass answers nothing reads any more; tile names never
  matched ROW_CACHES, so world_run never cleared them): `data/raw/t196/osm_parks_<id>_*` and
  `osm_parkrels_<id>_*` for the nine US ids (about 170 files), `data/raw/osm_places_wor.json`, `osm_places_nhv.json`.
  Single-name `t142b/osm_*_<us id>` files are row caches world_run clears before each build anyway.

## Checking against Overpass on one built country
- **What can differ:** data date (Geofabrik's extract day against the day Overpass was asked), and assembly (GDAL
  builds relations Overpass's member rings could not; GDAL hides a member way inside a kept relation).
- **Probe results already (planner, read-only, canada.osm_caches with its writes in memory):**
  - nhv, Overpass caches from 12-17 15:39-15:53, extract downloaded 12-17: medical identical, 179 = 179 kept with the
    same ids, hospital floor 243,818 m2 both; terminals the same 3 elements, plus r17949422 now with an area.
  - wor, Overpass caches 11-05 (six weeks older): parks 1,523 vs 1,520 kept (1,501 ids in both; park ha 3,647 vs
    3,499, recreation grounds 3,265 vs 3,167, reserves 102,284 vs 102,626); medical 225 vs 229 (4 ids only in the
    extract, three of them nodes near the top of OSM's id range, so likely mapped since); terminals 4 = 4.
- **The worker's check** (after the change, same run): point compare_wor.py's extract half at the new module with
  `overpass.RAW` patched to a temp folder (nothing written under data/raw), run `wor` and `nhv --no-parks`, and run
  `places.build("wor", out_dir=<scratch>)` against data/packs/wor.places.json (10-13).
- **Acceptable:** medical and terminals on nhv match the planner's figures above exactly; every other differing id
  is newer data or an Overpass ring failure (why.py shows how to tell). Any other cause stops the landing and is
  reported with its ids. No threshold on park hectares: the six-week data gap explains wor's.

## What the player will see
Nothing at landing. When the nine US metros and Toronto are next rebuilt, their parks, medical places and terminals
come from the same extract as their roads, as every other pack's already do: a few places more or fewer (wor: 3 park places
fewer of 1,523, 4 medical places more of 225), terminal buildings mapped as relations counted, and their search place lists made
the tier 0 way. No new player text, no changelog item.

## Not asked for
- market_drives.py's extra ferry ways and campus_outlines.py still ask Overpass, outside row builds. Move the ferry
  ways to QLever or the extracts too, so no world step needs Overpass at all?

## Edit time and derived state
- No game code; nothing per edit or preview. Build time: an extract read of under 10 s a row (wor 7 s, nhv 8 s)
  replaces up to 30 Overpass tiles.
- Derived state: the per-row caches, as now; world_run clears them before each build.

## Production files
- pipeline/osm_elements.py#* (new); pipeline/enrich_airports.py#terminals; pipeline/enrich_medical.py#facilities
  #floor_area#main#facilities_query#buildings_query; pipeline/enrich_parks.py#places#main#query#fetch_all#fetch_tiles;
  pipeline/places.py#build#fetch#query#main; pipeline/tier0.py#finish#medical_parks; pipeline/canada.py#osm_caches
  #enrich_osm#main; pipeline/enrich_all.py#main; pipeline/build_city.py#_us_metro_keys; pipeline/overpass.py#fetch
  #bbox_of; pipeline/row_caches.py#*; pipeline/test_enrich_medical.py; pipeline/test_overpass.py;
  checks/runner_fixes.py#overpass_cache_check; tools/aws/wavepack.py (one line); docs/adding-a-city-by-hand.md;
  docs/world-run.md; docs/code-map.md.

## Done command and tests
- `venv/Scripts/python.exe -I trainworld/pipeline/test_enrich_medical.py`, `... test_overpass.py`
- `venv/Scripts/python.exe trainworld/checks/runner_fixes.py` (about a minute)
- The comparison above (1 core, a few minutes, no claim needed), output in its own scratch folder.
- `node trainworld/checks/gates.mjs --change refactor`. Budget: no benchmarks, no game run; no world build.
- Fixture: test_enrich_medical.py's own made-up elements (campus relation, courtyard building).

## Estimate and builder
About 45 min: about 120 lines moved, 150 deleted, 40 written, plus the comparison. Similar world-tooling landings
with Astra took 5-15 min for one-function fixes (T-6887 14.6 min, notes/agent-tokens.jsonl); this one touches 15
files. Builder: Astra or Sonnet (known files, a pattern to copy, an easy check). It lands only between US runs
(pipeline/ can't land mid-run).

VERDICT: simplest
