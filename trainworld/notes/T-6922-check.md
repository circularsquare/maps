VERDICT: simplest
- Lowering the floor only for the 8 `TICKETED` kinds in [attractions_json.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py#L55-L67) is one set constant and one integer; a general 5-sitelink floor would let churches, statues, monuments and fortifications pass the class-blind `MIN_VISITORS` budget ([attractions_json.py:488-511](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py#L488-L511)).
- Moving the gate from `PATTERN` ([attractions_json.py:167-172](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py#L167-L172)) into `build()` ([attractions_json.py:598-624](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py#L598-L624)) keeps `kinds` complete, avoids a second QLever fetch for same-run master comparison, and filters `by` before `osm_rows` ([attractions_json.py:695](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py#L695)).
- Moving `PV_DIR` and `attractions_osm.PLACES` into `data/built/attractions/` via [built_dirs.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/built_dirs.py#L1-L52), refusing missing OSM places files ([attractions_osm.py:331-333](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_osm.py#L331-L333)), and keying `wikidata.json` on `PATTERN` fix real cache-loss and silent-stale-build traps at the root; [nightly_backup.py:73](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/nightly_backup.py#L73) already backs up all of `data/built` minus `/solve/**`.

2. edit time ok
- Pipeline-only change; `attractions.json` is fetched once at load ([attractions.ts:37](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/attractions.ts#L37)) and grows ~0.2-0.4 MB on 1.98 MB, with no edit-path or sim loop touched.

3. derived state: none
- No game-side derived state added. In the pipeline, storing `PATTERN` in `wikidata.json` self-invalidates stale query caches instead of requiring manual sync.

4. visible: as asked
- Matches [TASKS.md:100-102](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L100-L102): adds ~3,000-5,000 missing ticketed attractions worldwide (marks, attraction trips, minor `set_tourism` nudges), with no new UI or player text and both unasked-for changes (100 m merge, closed-place P576 filter) explicitly left out.

4b. limits: ok
- No fixed speed or memory stop rule; every `check()`, `osm_report`, and city-box stop rule compares against master in the same run.
- Only relaxes `MIN_SITELINKS` (10 -> 5) for `TICKETED` kinds, explicitly naming what the 10-sitelink gate held up (minor churches/monuments/statues and pool thinning) and guarding both with the `TICKETED` restriction, `check()`, and city-box flood checks.

5. gaps: four minor plan fixes to fold into the brief
- **Deprecated `P1174` figures in `build()` gate**: SPARQL `wdt:P1174` ignores deprecated statements, while `raw["figures"]` fetches `p:P1174` (all ranks) and `figure()` drops `DeprecatedRank` at [attractions_json.py:378](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py#L378). The `build()` candidate gate should check `figure(it["figs"])[0] is not None`, not `bool(it["figs"])`, so a deprecated visitor figure does not bypass the sitelink floor.
- **`built_dirs.py` guard**: [built_dirs.py:31-52](file:///C:/Users/anita/projects/maps/trainworld/pipeline/built_dirs.py#L31-L52) runs `_guard(root)` on `res9()`/`pairs()`. Keep the new attractions location a plain constant (`ATTRACTIONS = "data/built/attractions"`, or a helper without `_guard`) so it does not trip the temporary T-5933 `data/work/res9` guard; also run `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_built_dirs.py` since `built_dirs.py` changes.
- **`report()` box tuple order**: [attractions_json.py:773-779](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py#L773-L779) expects `(lat0, lat1, lon0, lon1)` — so Leeds must be `(53.70, 53.90, -1.70, -1.40)`, opposite to `osm_report`'s `(w, s, e, n)` at [attractions_json.py:734](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py#L734).
- **Readers table completeness** (format unchanged, nothing breaks): plan cites `sim/src/demand/intercity/build.rs:691`, but the file is [intercity.rs:682](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L682) (parsed in [pack.rs:504](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/pack.rs#L504)), and omits non-game readers [longtrip_fit.py:212](file:///C:/Users/anita/projects/maps/trainworld/pipeline/longtrip_fit.py#L212), [purpose_fit.py:185](file:///C:/Users/anita/projects/maps/trainworld/pipeline/purpose_fit.py#L185), [calib.rs:89](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/calib.rs#L89), [demand_mem.rs:94](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/demand_mem.rs#L94), [trip_bands.rs:463](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/trip_bands.rs#L463); [T-2667.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-2667.md#L8-L25) also references `data/work/t2667/` at lines 8, 14, 25 in addition to line 41.

6. goal D3: still untrue only for out-of-scope parts (no `{goal:...}` tag on [TASKS.md:100](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L100) yet; plan proposes `--serves D3`; this plan closes the 5-9 sitelink gap for ticketed attractions, while beaches and other attraction types are outside T-6922's scope, held by nobody)
goals: none further away
- Track 1-9, Lines 1-4, Performance 1-3, and Demand 1-5 are all unaffected or improved (0.2-0.4 MB JSON loaded once is well below Performance 2's 20% threshold).

CHECK: PASS WITH FIXES
