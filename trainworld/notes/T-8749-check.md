VERDICT: simplest
1. One shared `netget.wikidata(query, **kw)` with `netget.WIKIDATA = "https://qlever.dev/api/wikidata"` and the standard prefixes replaces all four pipeline SPARQL callers ([tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1344-L1437), [enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L129-L156)), deletes both duplicate `WIKIDATA` constants ([tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L115), [enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L70)) and the duplicate retry loop ([enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L146-L153)), and keeps no old model beside the new one. [attractions_json.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py#L52) and [world_field_build.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_field_build.py#L35) already use QLever, and `t8722` is currently editing `attractions_json.py` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L33-L34)).
   rule: none (internal pipeline data fetch; players see no rule change); exceptions: none.

2. edit time ok
   Pipeline-only Python changes ([netget.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/netget.py), [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py), [enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py)); no app or sim code is touched.

3. derived state: none
   The existing cache files (`wikidata_students.json`, `wikidata_parents.json`, `wikidata_labels.json`, `wikidata_boardings.v3.json`) keep their paths, keys, and formats.

4. visible: as asked
   controls: none new
   No UI, player-facing strings, or changelog items are added or changed.

5. limits: ok
   No speed or memory stop rules, no penalties/limits removed, and no track rules touched. Step 6's 2% threshold is a data-parity check against saved answers.

6. gaps: none
   - Readers of deleted `tier0.WIKIDATA` ([tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1358-L1428), [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1729), [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1937), [test_light_pass_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_light_pass_airports.py#L188-L189)) and `enrich_airports.WIKIDATA` ([enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L138-L147), [enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L701-L711), [test_light_pass_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_light_pass_airports.py#L191)) are all covered. [district_jobs.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/district_jobs.py#L94) patches `air.wikidata_rows`, which stays intact. Note: removing `requests.post` in [enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L147) leaves `import requests` ([enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L34)) unused, which ruff will flag to drop.
   - Master claims verified: 403s in `world_plan.json` (lines 11487, 15318); QLever + `netget.UA` in [attractions_json.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py#L45-L52) and [world_field_build.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_field_build.py#L35-L75); `artifacts/trainworld/scratch/batch5/wdq.py` exists; [place_names_rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/place_names_rules.mjs#L87) is outside builds; [data-register.md](file:///C:/Users/anita/projects/maps/trainworld/docs/data-register.md#L497-L506) mentions Wikidata patronage and QLever for attractions.
   - Worker commands verified by inspection of [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py): `-m unittest` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L67), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L278)), `ruff check` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L195-L199)), `node trainworld/checks/gates.mjs` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L295-L305)), and a read-only `.py` in the worker's scratch folder ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L288)) are all allowed. No new tests, game checks, or benchmarks.

## Goals
No goal tag on T-8749 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L37)).
goals: none further away

CHECK: PASS
