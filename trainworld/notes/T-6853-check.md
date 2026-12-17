VERDICT: simplest
- Uses the standing `docs/adding-a-country.md` world-plan procedure with zero `sim/` or `app/` code changes, adding only data/config entries (`country_rules.py`, `borders.json`, `realms.json`, `zone-names.json`) and one 26-row CSV builder (`tools/country/lebanon_lrp.py`) matching [cambodia_census.py](file:///C:/Users/anita/projects/maps/trainworld/tools/country/cambodia_census.py#L1-L12).
- Lebanon's `admin_totals` config is justified by [lb.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6853p/lb.txt#L3-L19) (GHSL is 0.45x in Akkar and 3.08x in Marjaayoun, past the 3x hold threshold in [adding-a-country.md](file:///C:/Users/anita/projects/maps/trainworld/docs/adding-a-country.md#L129-L137)), and both source files are already on disk in `religiondots/data/raw/lb/`.

2. edit time ok
- World-data build only; touches no `sim/` or `app/` code.

3. derived state: none
- Populates only existing pipeline outputs (`world_plan.json`, `data/packs/`, `registry.json`, `realms.geojson`, `start-difficulty.json`, and `shonei-server` tables via [country_table.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/country_table.mjs#L1-L64)).

4. visible: as asked
- Adds Syria, Lebanon, and Jordan (start cities Damascus, Aleppo, Amman, Beirut; realm `syria` and `LB`/`JO` in `levant`; closed `IL|SY` and `IL|LB` borders), matching her 12-17 ask in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L106-L108), with the two judgement calls (`JO|PS` factor, Syria pre-war pattern + north/north-east) queued in "For Anita".

4b. limits: ok
- No fixed speed/memory stop rules; pre-relaxing `jobs_per_resident` for SY (0.228) and JO (0.233) follows [adding-a-country.md](file:///C:/Users/anita/projects/maps/trainworld/docs/adding-a-country.md#L275), and `min_density` 0 for desert units follows [adding-a-country.md](file:///C:/Users/anita/projects/maps/trainworld/docs/adding-a-country.md#L89).

5. gaps: two minor omissions in the run/cleanup steps
- **Explicit `ARCHETYPE["LBN"]` before zoning**: [plan_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_zones.py#L1834) and [plan_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_zones.py#L2075) index `ARCHETYPE[iso][0]` directly whenever `ZONE_RULES[iso]` sets `"module"`. Add `"LBN": ("C", "admin_totals")` to `ARCHETYPE` in [country_rules.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/country_rules.py#L420-L433) alongside `ZONE_RULES["LBN"]` in the `desk` step before Dry 2 / live zones, or `world_plan zones` will raise `KeyError: 'LBN'`.
- **Sim-copy junction cleanup**: add `setup_sim.py <kit> remove` to the cleanup line ([T-6853-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6853-plan.md#L94)), per [adding-a-country.md](file:///C:/Users/anita/projects/maps/trainworld/docs/adding-a-country.md#L337-L338), so the kit's `data`/`app` junctions are removed safely.
- Verified readers: `SY`, `LB`, `JO` are already in [continents.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/continents.json#L11); [realms.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/realms.ts#L23-L45), [realms.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realms.py#L75-L92), and [country_table.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/country_table.mjs#L23-L64) read `realms.json` dynamically; [world_plan.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_plan.json#L1060-L1068) already has `SYR` on ADM3 (272 units, matching `daa` and `alp`), which `plan_units` preserves; [setbuilt.py](file:///C:/Users/anita/projects/maps/trainworld/tools/country/setbuilt.py#L63-L67) works on `planned` rows as the plan intends.

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L106) carries no `{goal:...}` tag on T-6853 (it advances D1, "Every country has a low-fidelity build", which stays open under T-3764). No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L43) is made less true.

CHECK: PASS WITH FIXES
