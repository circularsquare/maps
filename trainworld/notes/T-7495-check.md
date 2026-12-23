VERDICT: simplest

1. One table (`pipeline/guests.csv`) + small helper (`pipeline/guests.py`), guest units in the host row's `units`, and host-then-guest computation in `tier0.py` is the simplest model that covers both module hosts (`france`) and non-module hosts while setting published people and jobs. Nothing is replaced or kept beside an old model.

2. edit time ok
   Pipeline-only Python change; no `app/` or `sim/` runtime code is touched.

3. derived state: none
   Build-time pack generation only; the joined module+guest outline sits under `row_caches.ROW_CACHES` (`data/work/{0}.outline.geojson` already exists in [row_caches.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/row_caches.py#L23-L38)).

4. visible: as asked
   Matches Anita's 12-22 request in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L68-L70) (the five places merged into Nice, St. Gallen, Cádiz, Ravenna, Lleida). The unasked `zone-names.json` search aliases are already parked in "Not asked for" ([T-7495-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7495-plan.md#L209-L212)).

5. limits: ok
   No fixed speed/memory stop rules, no penalties or test limits removed, and no track rule rows touched.

6. gaps: 3 fixes before coding + 3 minor clarifications
   - **Duplicate `AT->stg` key in `net_commuting.json` breaks tests and `joint_solve`.** The plan adds a second Austria-to-`stg` row "beside the existing 7,985" ([T-7495-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7495-plan.md#L62-L64)), but [net_commuting.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/net_commuting.json#L176-L184) already has `AT->stg`. Both [test_border_slice.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_border_slice.py#L103-L105) and [border_slice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/border_slice.rs#L83-L87) ([L842](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/border_slice.rs#L842)) reject duplicate `row_key` (`AT->stg`). Fix: sum into the existing `AT->stg` row (7,985 + ~8,600) instead of adding a second row. (Also note [net_commuting.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/net_commuting.json#L221) has an `IT->FR` `pairs` target; decide whether adding `IT->nic` drops or keeps that `pairs` line per `pairs_note`.)
   - **`tier0.airport_staff` must skip guest airports, not only guest cells.** `STAFF_RADIUS_M` is 3,000 m ([enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L316)), and Gibraltar's airport (LXGB) sits ~100 m from La Línea in Spain. Because `airports_in` returns LXGB once Gibraltar is in Cádiz's outline ([enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L494)), skipping only guest cells in [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1973-L1994) would still allocate LXGB's staff onto Spanish host cells and scale down the rest of Cádiz. Fix: skip any airport inside guest land as well as excluding guest cells from `near` and `rest`.
   - **Host-cell isolation in `tier0.py` (`signals`, `main`, `france` hooks).**
     - In [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1253-L1260), both `jobs_from(sig, 1.0, job_blend)` (for `france.insee_jobs`) and `jobs_from(sig, J, job_blend, capped=True)` divide by `nres.sum()` and `osm.sum()` over all cells in `sig` ([L842-L844](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L842-L844), [L862-L863](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L862-L863)). Pass a host-masked `sig` (not just zeroed `pop`) to host `population`/`jobs` hooks and `jobs_from`, so guest `nres`/`osm` cannot shift host job shares and IGN-vs-geoBoundaries border overlap (~10–30 m along Beausoleil/Monaco) cannot drop Beausoleil people if zeroed after `france.commune_population` ([france.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/france.py#L82-L89), [england.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/england.py#L168-L197)).
     - Recompute `P`, `J`, and `jpr` after step 4 adds guest people/jobs, before `home_c`, `errand`, `leisure`, `totals`, and logging ([tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1246-L1290)).
     - Note [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L706-L708) (`out["pop"] *= out["pop_ghs"].sum() / have`) scales across all cells in `signals`; tiny (<0.1%), but worth keeping in mind for the cell-by-cell test.
   - **Minor clarifications (checked against master):**
     - `gb_file_units` is in [plan_sources.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_sources.py#L739) (not re-exported in `world_plan.py`). Also [world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L882) skips `--admin` for `MODULE_OUTLINES` (`france` / `nic`), so `osm_units.guest_outline` should use geoBoundaries polygons + coastline + `cut_packs` directly without needing `.admin.fgb`.
     - [plan_config.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_config.py#L127-L137) (`with_country_keys`) pops `"plan_row"` and does not receive `sources`; keep guest config (e.g. `cfg["guests"]`) on `cfg` for `tier0` and pass/load `sources` for `guest_outline`.
     - **Verified OK:** `foreign_land` and `reclaimed` need no change ([osm_units.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_units.py#L490-L494), [L638-L651](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_units.py#L638-L651)) because `set(row["units"])` includes the guest ISO3; `tier0.border_factors` ([L1937-L1941](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1937-L1941)) treats all cells inside `boundary` as home (`1.0`); `enrich_airports.airports_in` ([L494](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L494)) takes any airport covered by `boundary`; `other_units`/`row_gb_units`/`france.plan_hooks`/`geofabrik.url` readers match the plan. `python -m unittest ...` is allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L66) ([L276](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L276), [L329](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L329)); run with `discover -s trainworld/pipeline` or `cd trainworld/pipeline` from the tree root.

## Goals

T-7495 carries no `{goal:...}` head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L68).
goals: none further away

CHECK: PASS WITH FIXES
