1.
VERDICT: simplest
The 6-file one-way split (`realconfig`, `reallabels`, `realstops`, `realside`, `realextract`, `realauto`) deletes the dead TWT4-6 [realside.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realside.py) and `cmd_tracklines` ([realauto.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realauto.py#L1436-L1468)) and keeps no old path beside the new one; Landing 2 applies `leave_out` and `own_lines` once in `cut` and removes the stale-extract `need` skip in `cmd_build` ([realauto.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realauto.py#L1827-L1829)).
rule: A real network leaves out hand-listed broken OSM routes and splits a ref-less route master whose routes belong to two or more other lines; exceptions: 4+ digit numbers are train numbers, not line refs (keep: prevents splitting numbered suburban/regional services).

2. edit time ok
Pipeline-only Python and doc changes; no `app/` or `sim/` game code is touched.

3. derived state: none
No new cache, table, or copy kept in sync after edits (`realconfig.configuration` keeps the existing `@cache` on `realauto.json`).

4. visible: as asked
Nothing changes for players at either landing; after the next rebuild Fukuoka shows JA and JB instead of JR Nagasaki Main Line and hand-dropped routes stay out, matching T-8395's Goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L307-L309)).

5. limits: ok
No fixed speed or memory stop rules, no penalties/rules/test limits removed, and no track rule rows touched.

6. gaps: `own_lines` can split a real line in another country, `masters` is left stale in `cut` after `own_lines`, and two minor text references are missed.
- **Code readers**: every code importer/caller of `realauto.py` across the repo (`realcountry.py:8`, `realcolour.py:23`, `realtracks.py:36,631,637,656`, `realcorridors.py:57,595,602`, `realnet.py:310-315,1561-1580`, `real_names.py` (14 sites), `tools/release/riders_check.py:36-37`, `test_realauto_places.py`, `test_realauto_rates.py`, and `tools/worker_allowlist.py:55` staying) is accounted for in the plan. No code reader is missed. (Line-number nits in the plan: [realtracks.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realtracks.py#L631-L656) is 631, 637, 656 rather than 631, 645; [code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md#L603-L604) is 603–604 rather than 602–603.)
- **Missed text/comment references**: [realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L5) cites `pipeline/realauto.py`'s `side` (moving to `realside.py`; like `realStations.ts:13,73`, note it for the trainworld orchestrator if `sim/` isn't world data's to edit); [realauto.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realauto.json#L2) cites `realauto.running_side` on the same line where the plan removes `tracklines` (update to `realside.running_side`).
- **`own_lines` splits a real line in another country**: in [new2/realextract.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8395plan/new2/realextract.py#L189-L203), `lines = {(rels[rid][0]["route"], ref) ...}` is a whole-network set with no locality, operator, or shared-stop check. The trial's own scan ([masters_raw.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8395plan/masters_raw.txt#L53)) shows this splits `in 8037671` (**Delhi Metro Blue Line**, main line `ref='3'` + Vaishali branch `ref='4'`, [masters.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8395plan/masters.txt#L6)) in a whole-country India build because *other Indian cities* have subway lines `'3'` and `'4'`. [masters_raw.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8395plan/masters_raw.txt#L7) also hits `au 20228687` (`V/Line: North Eastern Victoria`, `{'V410', 'V402'}`) and line 54 hits `in 12824988` (`Chennai Metro Phase II (u/c)`, `{'5', '3'}`), neither of which [T-8395-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8395-plan.md#L77) mentions. Fix: require the matching other line of `(kind, ref)` to be local to the route (e.g., sharing at least one stop or same operator/network) so cross-city ref collisions cannot split a real line in country builds.
- **Stale `masters` / `routes` after `own_lines`**: [new2/realextract.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8395plan/new2/realextract.py#L306) updates `master[rid]` to `-min(ids)`, but `masters` (plural, used at lines 337, 341, 343, 357, 361 for `SKIPS_STOPS`, `track_stops`, `add_ends`, and opposite-direction stop-sharing `gave[m]`) still maps `rid` to the old catch-all master, and `routes` (line 299, used by `place_names` at line 308) was already keyed by the old `route_key(rid)`. Update `masters[rid]` (and populate `routes` after `own_lines`, or update it too) so split routes don't share `gave[m]` stops across the old master.
- **Master claims, worker commands, and tests**: verified `realauto.py` is 1,944 lines on master, 55 tests exist (`test_realauto_places.py`: 41, `test_realauto_rates.py`: 14), new tests cite [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L1127) "Real networks", and both worker commands (`worker_copy.py` and `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_real*.py"`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L67) (lines 67, 137, 278–279, 332, 658).

## Goals
No goal id in T-8395's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L307)).
goals: none further away

CHECK: PASS WITH FIXES
