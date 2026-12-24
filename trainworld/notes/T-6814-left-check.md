VERDICT: simplest

1. Deleting `US_DECAY_KM`, `US_DECAY_POW`, `FLAT_NEAR_KM`, `flat_near_km` ([gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/gravity.rs#L747-L765)) and the dead `--flat-km`/no-reach branch in [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L92-L95) removes the last country-specific curve code without keeping a second model beside it. Keeping `Curve::flat_km` / `PackGravity::flat_km` only reads headers already shipped in older packs, and keeping `30.0`/`0.8` in [kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L324-L325) avoids churning test-only fixtures.
   rule: No player-facing rule changes (each pack's commute curve comes from its header or country reach, with no US-only curve); exceptions: none.

2. edit time ok
   Nothing in the runtime edit or demand path changes; [setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/setup.rs#L49-L55) still reads the pack header, and `flat_near_km` is only called in offline binaries (`pack_gravity`, `joint_solve`) and unit tests.

3. derived state: none

4. visible: as asked
   No player-visible figure, UI string, or pack changes.

5. limits: ok
   No fixed speed/memory stop rule, no track rule rows, and no refusal loosened. The only test assertions removed are the four direct calls to the deleted `flat_near_km` in [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/tests.rs#L2768-L2772); the `Curve::flat_km` and `city_gravity` behavior assertions remain.

6. gaps: two minor omissions in files the plan already edits
   - [kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L59) still names `flat_near_km` in the doc comment on `Params::decay_flat_km`; update it alongside lines 50–55 so the plan's own done-count search for `flat_near_km` passes.
   - [pack_gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/pack_gravity.rs#L93) parses `hv` only for `hv["country"]` at line 114; drop `hv` when removing the `flat_near_km` call to avoid an unused-variable warning.
   - Verified everything else: all other code readers match ([pack_gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/pack_gravity.rs#L9), [pack_gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/pack_gravity.rs#L114), [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L93), [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/tests.rs#L2768-L2773)); both pipeline callers always pass `--decay-flat-km` ([build_city.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/build_city.py#L952), [coarse_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/coarse_zones.py#L45)); all master claims, stale doc/comment lines, and [borders.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/borders.json#L3-L4) match; all three done commands (`agent_cargo.py test --demand`, `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_crossunit_borders.py trainworld/pipeline/test_osm_water.py`, `node trainworld/checks/gates.mjs --change delete`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L69) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L296) and fit the `Trip figures, sim` budget row.

## Goals
No goal head tag on T-6814 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L963-L966).
goals: none further away

CHECK: PASS WITH FIXES
