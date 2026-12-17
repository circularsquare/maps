VERDICT: simplest
Every tier 0 row and Canada already read terminals, medical places, hospital buildings, and parks from `osm_features` ([canada.py:970-1020](file:///C:/Users/anita/projects/maps/trainworld/pipeline/canada.py#L970-L1020), [tier0.py:1331](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1331)) and places via `places.from_extract` ([places.py:119-136](file:///C:/Users/anita/projects/maps/trainworld/pipeline/places.py#L119-L136)). Moving the four extract readers into `osm_elements.py` and giving the 9 US hand configs + `tor` their plan row's `extracts` removes both `enrich_parks.fetch_all` monkeypatches ([tier0.py:2003-2008](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L2003-L2008), [canada.py:1032-1037](file:///C:/Users/anita/projects/maps/trainworld/pipeline/canada.py#L1032-L1037)), removes `overpass.fetch`, `places.fetch`, and tiled park queries, and lets `airport_jobs.move_to_terminals` ([airport_jobs.py:33](file:///C:/Users/anita/projects/maps/trainworld/pipeline/airport_jobs.py#L33)) pull terminals without order coupling.

2. edit time ok
No `app/` or `sim/` code is touched; all changes are in offline `pipeline/`, `checks/`, `tools/`, and `docs/`.

3. derived state: none
The four per-row caches (`TERMINALS`, `MEDICAL`, `HOSPITAL_BUILDINGS`, `PARKS_EXTRACT`) already exist in [row_caches.py:39-40](file:///C:/Users/anita/projects/maps/trainworld/pipeline/row_caches.py#L39-L40) and are cleared by `world_run` before each build; three obsolete Overpass cache entries (`PARKS`, `PARK_RELATIONS`, `PLACES`) are deleted.

4. visible: as asked
Nothing changes at landing; future rebuilds of the 9 US metros and `tor` read these features from the Geofabrik extract as every other pack already does, matching Anita's 12-17 approval in [TASKS.md:94-96](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L94-L96). No player text or changelog item.

4b. limits: ok
No fixed speed or memory stop rules. The only removed checks are the Overpass query-shape assertions in [test_enrich_medical.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_enrich_medical.py) and the `overpass.fetch`/`places.fetch` subtests in [test_overpass.py:27](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_overpass.py#L27), which test deleted functions (`campus_outlines.get` and `overpass.query` subtests stay).

5. gaps: three small fixes needed in the plan
- [test_enrich_medical.py:27-37](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_enrich_medical.py#L27-L37) (`test_queries_use_out_geom_for_relation_members`) calls the deleted `med.facilities_query` and `med.buildings_query` directly, and [test_enrich_medical.py:198](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_enrich_medical.py#L198) asserts on `seen_q` from `overpass.fetch`; the plan only mentions dropping `:96-98` and should drop `:27-37` and update `:198` too.
- [build_city.py:501-511](file:///C:/Users/anita/projects/maps/trainworld/pipeline/build_city.py#L501-L511) and [:549-551](file:///C:/Users/anita/projects/maps/trainworld/pipeline/build_city.py#L549-L551): `_us_metro_keys` currently calls `plan_config.load()` lazily inside `water_source`. Setting `"extract"` eagerly for the 9 US metros + `tor` should reuse the single `world_plan.json` load at `:550` rather than parsing the 509k-line JSON 10 times on every `import build_city` (and `water_source` can then read `CITIES[cid]["extract"]`).
- [canada.py:603](file:///C:/Users/anita/projects/maps/trainworld/pipeline/canada.py#L603): `enrich_osm(city)` is called in `canada.py#finish`, not `canada.py#main` as listed in Changes/Production files (also drop the now-unused `import canada` at [tier0.py:1326](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1326) and the stale `overpass.fetch` docstring mention at [campus_outlines.py:63](file:///C:/Users/anita/projects/maps/trainworld/pipeline/campus_outlines.py#L63)).
- All other readers, the done command, and the fixture check out; no new mode/option or edit pricing is involved.

6. goals: none further away
[TASKS.md:94](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L94) carries no goal head tag. No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true (and removing Overpass from row builds helps D1 stay unblocked).

CHECK: PASS WITH FIXES
