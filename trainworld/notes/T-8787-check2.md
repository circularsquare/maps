VERDICT: simplest

1. Stage 2 replaces T-7722's `osm_npl_btn.geojson` / `himalaya_units.py line` and T-8756's planned `LINES` extension with the single `OSM_BORDERS` file and list, leaving `LINES` only for Israel/Palestine's non-OSM COD-AB Green Line ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L205-L218)).
rule: Between countries on the OSM border list, each zone ends at OpenStreetMap's national border, and an inland border gap goes only to a touching zone on its own side; exceptions:
- Israel and Palestine stay on COD-AB's Green Line (`LINES`): keep (OSM's Jerusalem District puts East Jerusalem in Israel, against Anita's 2026-11-10 choice).
- Disputed pairs (`{AZE, ARM}`, `{CHN, IND}`, `{CHN, BTN}`) and excluded relations (Kashmir, Jabrayil) stay on Natural Earth: keep (disputed borders wait for Anita; Jabrayil has 9,345 phantom GHSL people on ruins vs. 420 census).
- Unlisted countries stay on Natural Earth: keep (remaining pairs are under 11,000 people and not worth rebuilding shipped zones).
- Gaps where no OSM outline covers the land (broken relations or overlapping level-4 relations) fall back to Natural Earth: keep (avoids dropping people).

2. edit time ok
Pipeline and data files only ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L263-L269)); no `app/` or `sim/` code is touched. Pipeline settling on long river borders (Paraguay: 515 s vs. 383 s on master, [T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L233)) and `waiting()`'s `row_extents` check (1.4 s on batch 5's twelve, [T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L216)) are measured.

3. derived state: `trainworld/data/raw/worldplan/osm_borders.fgb` (28 MB, 3,287 1-degree cells for all 21 countries, rebuilt by `tools/country/osm_borders.py` only when a listed country's OSM `.admin.fgb` cache is read anew or a country/exclusion changes). Storing it once avoids reading 21 countries' `.admin.fgb` caches or a 44 MB / 6.4 s JSON file on every build ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L38-L40), [L271](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L271)). `country_rules.OSM_BORDERS` remains the single owner of the file path, active list and apart-pairs.

4. visible: as asked
controls: none new
Border towns belong to their own country's zone ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L260-L261)), matching the task goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L582-L585)); no UI or game controls are added.

5. limits: ok
No fixed speed or memory stop rules, no removed penalties/limits/refusals, and no track rules touched.

6. gaps: three fixes needed before launching the builder
   - **`osm_units.osm_borders` unpacks a 2-tuple**: [.tw-trees/rowsfollow/trainworld/pipeline/osm_units.py](file:///C:/Users/anita/projects/maps/.tw-trees/rowsfollow/trainworld/pipeline/osm_units.py#L579) has `path, listed = country_rules.OSM_BORDERS`. Adding the third part (pairs left alone, [T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L208)) will raise `ValueError` unless `osm_borders` unpacks three elements; add `osm_borders` to `osm_units.py`'s edit list ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L265)).
   - **Staged `OSM_BORDERS[1]` vs. building all 21 countries and running the new tests**:
     - [.tw-trees/rowsfollow/trainworld/tools/country/osm_borders.py](file:///C:/Users/anita/projects/maps/.tw-trees/rowsfollow/trainworld/tools/country/osm_borders.py#L102) reads `country_rules.OSM_BORDERS[1]`. If `OSM_BORDERS[1]` only switches on one job's countries at a time ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L220-L227)), the tool needs a `--countries` flag or its own 21-country list to build the full 21-country file ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L271)).
     - For the same reason, the two new geographic tests ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L274): `AZE`/`ARM` at 46.497, 39.115 and Azad Kashmir for `IND`/`PAK`) will just hit the unlisted-country fast path unless they patch `country_rules.OSM_BORDERS` (and call `osm_units.osm_borders.cache_clear()`) or those countries are already in `OSM_BORDERS[1]`.
     - When `IND` and `PAK` enter `OSM_BORDERS[1]`, `test_unlisted_pair_stays_on_natural_earth` ([test_zone_borders.py](file:///C:/Users/anita/projects/maps/.tw-trees/rowsfollow/trainworld/pipeline/test_zone_borders.py#L271-L272), which uses `PAK`/`IND` at 74.35, 31.55) will no longer test an unlisted pair; switch it to a genuinely unlisted pair.
   - **Removing `IND`/`BTN` from `LINES` and deleting `osm_npl_btn.geojson`**:
     - If `IND` and `BTN` leave `LINES` in stage 2 ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L215)) before the India job switches `IND NPL BTN BGD PAK` on in `OSM_BORDERS` ([T-8787-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8787-plan.md#L226)), any Indian or Bhutanese build in between has neither rule; either keep them in `LINES` until the India job or state that no Indian/Bhutanese zone is built in that window.
     - Assign deleting `trainworld/data/raw/worldplan/osm_npl_btn.geojson` explicitly to world data / the orchestrator (workers cannot write or delete under `trainworld/data`, [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L135)).
   - Verified clean: no other callers of `himalaya_units.py line` or `osm_npl_btn.geojson` exist; `zone_borders.waiting()` callers ([split_zones.py](file:///C:/Users/anita/projects/maps/trainworld/checks/split_zones.py#L135), [world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L702)) and existing test ([test_zone_borders.py](file:///C:/Users/anita/projects/maps/.tw-trees/rowsfollow/trainworld/pipeline/test_zone_borders.py#L324-L339)) stay compatible (handle rows missing from `world_plan.json` via `raw.get(i)`); `test_zone_borders.py` already cites `docs/world-run.md, A planned city` ([test_zone_borders.py](file:///C:/Users/anita/projects/maps/.tw-trees/rowsfollow/trainworld/pipeline/test_zone_borders.py#L1)); `scratch/wline/osm_borders2c.fgb` (28,066,872 bytes) exists on disk; worker `unittest discover` commands are allowed ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L67), [L278](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L278)) and `tools/country/osm_borders.py` execution is properly assigned to world data.

## Goals

No goal tag in `T-8787`'s head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L582)).
goals: none further away ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58)).

CHECK: PASS WITH FIXES
