VERDICT: simplest

1. Simplest model:
   - T-8246 stores the pre-scale constant (`1.210`) in [routes.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/routes.py#L79) for no-path / same-point fallbacks ([routes.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/routes.py#L802), [routes.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/routes.py#L849-L852), [routes.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/routes.py#L920), [routes.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/routes.py#L941), [routes.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/routes.py#L949)) so multiplying by `road_routed_scale = 1.3 / 1.210` in [kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L412) and [kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L636-L640) yields `1.3` with no sim change or second model.
   - T-8228 applies one width filter in [pack_gate.py](file:///C:/Users/anita/projects/maps/trainworld/checks/pack_gate.py#L310-L334) after both point-loading branches using `header["water"]["min_width_m"]` (written by [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L553), [osm_water.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_water.py#L362), [canada.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/canada.py#L191)), requiring no rewrite of existing `water_points.json` files.
   - rule: A pair with no road path drives at 1.3 times the straight line; exceptions: packs not yet rebuilt keep 1.40 until their next route build (keep — on disk quantized `1.30` cannot be distinguished from a real routed `1.30`, [T-7723-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7723-plan.md#L126-L127), and it affects 0.1% of near and 1.1% of far pairs). (T-8228 is a gate check only, not player-facing.)

2. edit time ok
   - Only [routes.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/routes.py) and [pack_gate.py](file:///C:/Users/anita/projects/maps/trainworld/checks/pack_gate.py) change; neither `sim/` nor `app/` is touched.

3. derived state: none
   - `water_points` reads `min_width_m` directly from the pack header (`(header.get("water") or {}).get("min_width_m")`), and `1.210` is a static build-time constant matching `road_routed_scale` in [kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L412).

4. visible: as asked; controls: none new
   - No UI or text changes; after a zone is rebuilt, roadless drives match M74 (`1.3x` instead of `1.40x`).

5. limits: ok
   - No fixed speed or memory stop rules, and no track rule rows.
   - T-8228 loosens `water_points_in_water` only for polygons narrower than the mask's own `min_width_m`, names what it was holding up (Kapit's 80 m river stretches in T-8162), requires auditing every verdict change across `water_points.json` on disk (stopping if any real failure would pass), and tests both sides of the boundary (90 m skipped, 110 m checked in a 50 m / 100 m mask).

6. gaps: three small plan fixes needed before launch:
   - **Missed doc file:** The plan's grep list (`demand-rules.md`, `country-data.md`, `world-run.md`, `zones.md`) omits [demand-runtime.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L176-L177), which is the exact place stating the old rule ("A missing path or no joinable network within the 20 km margin gives a raw table factor of 1.3, still encoded and scaled under M74"). Add `docs/demand-runtime.md` to "Done when".
   - **Inaccurate caller claim:** The plan states "`drive_factors` has callers besides the packs", but `git grep` shows zero code callers in master (only [routes.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/routes.py#L926) and [demand-runtime.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L138)).
   - **Docs headings for new tests:** Name the docs headings the two new non-track tests' comments will cite — e.g. [demand-runtime.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L133) ("Routed walking and driving") / [demand-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-rules.md#L190) (M74) for T-8246, and [adding-a-city-by-hand.md](file:///C:/Users/anita/projects/maps/trainworld/docs/adding-a-city-by-hand.md#L141) ("5. Check each pack") for T-8228.
   - Verified OK: all `ROAD_DETOUR` sites in [routes.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/routes.py) match the plan's lines; `water_points` callers ([pack_gate.py](file:///C:/Users/anita/projects/maps/trainworld/checks/pack_gate.py#L635), [test_parked_keeps_pack.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_parked_keeps_pack.py#L302-L318)) stay compatible when `min_width_m` is absent; [gate_record.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/gate_record.py#L29-L43) `needs_build` and [pack_gate.py](file:///C:/Users/anita/projects/maps/trainworld/checks/pack_gate.py#L1391-L1417) `pack_hashes` read only pack files and plan rows; all worker commands (`unittest`, `ruff check`, `node trainworld/checks/gates.mjs`, and a scratch script reading `data/work/*.water_points.json`) are permitted by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L67-L386).

## Goals
- Neither T-8246 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L560-L562)) nor T-8228 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L567-L569)) has a goal tag in its head tag.
- goals: none further away

CHECK: PASS WITH FIXES
