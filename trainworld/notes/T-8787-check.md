VERDICT: simplest

1. One shared file and country list (`country_rules.OSM_BORDERS`) read by `osm_units.osm_borders`/`beyond` replaces per-border `LINES` entries for mutually-neighbouring countries without cutting zones to their own broken OSM outlines ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L22-L30)). Keeping `country_rules.LINES` ([country_rules.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/country_rules.py#L54-L55)) is justified because Israel/Palestine uses COD-AB (not OSM) with `"in"`, and Stage 2 is named to move India/Nepal/Bhutan/Bangladesh over.
rule: Between countries on the OSM border list, each zone ends at OpenStreetMap's national border; exceptions: Israel/Palestine stay on COD-AB's Green Line (keep: OSM puts East Jerusalem in Israel's relation) and unlisted borders keep Natural Earth (keep: Stage 2 rolls out the rest of the world).

2. edit time ok
Pipeline and data files only ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L114-L123)); no `app/` or `sim/` code is touched.

3. derived state: `trainworld/data/raw/worldplan/osm_borders.geojson` (built from OSM `.admin.fgb` extracts and Natural Earth by `tools/country/osm_borders.py`; refreshed only when a listed country's OSM extract is updated or Stage 2 adds countries to `country_rules.OSM_BORDERS`).
Storing it once avoids reading all neighbour country extracts on every zone build and matches the existing `LINES`/`NE_REPLACE` file pattern ([country_rules.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/country_rules.py#L54-L55), [L476](file:///C:/Users/anita/projects/maps/trainworld/pipeline/country_rules.py#L476)). Both `zone_borders.own_side` (via `osm_units.foreign_land`) and `osm_units.line_cut` (via `beyond`) read the single owner `country_rules.OSM_BORDERS`. Process-lifetime `@cache` on `osm_borders()` and per-call `@cache` on `at_home(i, p)` in `settle` ([zb_try.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/wline/zb_try.py#L174-L176)) cache pure reads of static masks and immutable `countries`/`side`.

4. visible: as asked
controls: none new
Matches the task goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L611-L614)); no UI or game controls are added.

5. limits: ok
No fixed speed or memory stop rules, no removed penalties/limits, and no track rule rows touched.

6. gaps: two fixes needed before/at build:
   - **`foreign_land` contradicts the listed-vs-unlisted invariant:** [T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L28) states that between a listed and an unlisted country (Russia, China, Afghanistan, Iran), Natural Earth still decides in settling. However, [T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L56) and [draw.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/wline/draw.py#L19-L22) subtract all listed OSM outlines (`ALLB`) from the entire Natural Earth foreign union (`f`), which includes unlisted neighbours ([osm_units.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_units.py#L575)). Wherever a listed country's OSM outline overlaps an unlisted neighbour's Natural Earth polygon, `foreign_land` for the listed country drops that Natural Earth land. Fix: subtract `ALLB` only from listed countries' Natural Earth polygons (leave unlisted countries' Natural Earth polygons untouched), then union with `beyond(own, bounds)`.
   - **Stray placeholder in plan:** remove `SETTLECOST` at the end of [T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L136).
   - Verified OK: readers of `foreign_land` ([zone_borders.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/zone_borders.py#L54), [test_zone_borders.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_zone_borders.py#L200)) and `line_cut` ([osm_units.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_units.py#L505)) match the plan; `trainworld/data/raw/worldplan/osm_borders.geojson` is already copied in place; `venv/Scripts/python.exe -m unittest ...` is allowed for workers ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L67), [L278](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L278)); `tools/country/osm_borders.py` and `exact.py` are assigned to world data, not the worker; [test_zone_borders.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_zone_borders.py#L1) already cites `docs/world-run.md, A planned city`; T-8745 is still open ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L595)) and master's `zone_borders.settle` ([zone_borders.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/zone_borders.py#L224-L233)) lacks T-8745's `owner`/`waiting_gaps` block, matching the plan's explicit gate to start the builder only after T-8745 lands ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L59), [L63](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L63)).

## Goals

No goal tag in `T-8787`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L611)).
goals: none further away ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58)).

CHECK: PASS WITH FIXES
