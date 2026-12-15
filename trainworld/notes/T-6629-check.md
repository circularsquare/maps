Check of notes/T-6654-plan.md, the one plan for T-6654, T-6629 (landings L2, L4) and T-6646; copied from notes/T-6654-check.md (Neon, 12-15).

VERDICT: simplest
Three kinds (`build`, `solve`, `rebuild`) plus `stop` and `status` taking `<task> <places>` (resolved once) replace 8 typed modes, 19 flags, `chain.py`, `seam_stale`, 5 scratch scripts, and 7 written rules; each failure mode is fixed at its owner rather than with a repair pass, and the 5-landing split is dictated by the live queue and T-6640's second landing.

2. edit time ok
Tooling only (`pipeline/`, `tools/`, `docs/`); no `app/` or `sim/` edit-path code is touched, and scoping [fit_board.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/fit_board.py#L356-L360) `settle` to the job's countries cuts post-job settle time from hours to minutes.

3. derived state: none
Job-scoped stage metadata in [solve_stage.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/solve_stage.py#L84-L92) is transient and dropped on done; the frozen code copy in L3 is content-keyed and leased like `freeze_sim`; the fields added to the 63 hand-built rows in [world_plan.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_plan.json#L44462-L44466) are static plan inputs matching the other rows.

4. visible: as asked
Internal run tooling only; no player-visible UI, text, or demand/routing rule changes (merged solve was already approved in T-6177 with identical figures).

4b. limits: ok
No fixed speed or memory stop rules; each removed flag, mode, and written rule is accounted for by its structural replacement.

5. gaps:
- **L4 hand-built cities (`world_plan.json` fields and `r.get("units")` filters):** The plan says the 63 hand-built rows get `country, extracts, order` ([T-6654-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6654-plan.md#L22-L24)), but plan rows use `"iso2"` (read by [world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L989), [osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_sweep.py#L69), [rebuild.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/rebuild.py#L77)), and [world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L1260) reads `r["people"] > BIG_PEOPLE` unconditionally (hand-built rows lack `"people"`, so `r.get("people", 0)` or adding `"people"` is needed). Three other places filter `if r.get("units")` directly instead of calling `rows()`: [world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L369) (`set_row`), [world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L657) (`claim`), and [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L1048) (`problems()`'s `plan_rows()`).
- **L4 split-country realms in `places()`:** Several realms in [realms.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/realms.json#L20-L50) (e.g. `cn-north`, `java`, `borneo`) use ADM1 `"units"` rather than whole `"countries"`. Registered packs carry `"realm"` ([realms.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realms.py#L12)), so `solve` can resolve any realm id, but unshipped `world_plan.json` rows have only `iso2`; L4 should state how `places()` handles split-country realm ids for `build`/`rebuild` (e.g. resolve from `registry.json` for shipped rows, refuse for unshipped rows).
- **L2 / L5 unlisted callers and tests:**
  - [handoff.py](file:///C:/Users/anita/projects/maps/trainworld/tools/handoff.py#L417-L425) parses `world_run.py status` specifically for `STOP file` (`"(present"` in `keep[0]`); keep that line format or update `handoff.py` in L2.
  - [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L77) lists `"chain.py"` â€” remove when L5 deletes `chain.py` ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L117)).
  - [runner_fixes.py](file:///C:/Users/anita/projects/maps/trainworld/checks/runner_fixes.py#L167-L179) (`port_check` using `--port` and `run.go()`) and [runner_fixes.py](file:///C:/Users/anita/projects/maps/trainworld/checks/runner_fixes.py#L301) (`no_join: True`), plus [test_run_no_park.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_run_no_park.py#L196-L204) (`select()` with `rows`/`countries`/`limit`) are not in L5's file list and will break when old modes/flags are deleted.
  - [wave.sh](file:///C:/Users/anita/projects/maps/trainworld/tools/aws/userdata/wave.sh#L45) calls `world_run.py run --rows ... --build-only --coarse 1000 --workers ... --keep-downloads` (note as retired/out-of-use or update in L5; also stale flag/mode strings in [freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L454), [gate_record.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/gate_record.py#L4), [zone_new_origins.py](file:///C:/Users/anita/projects/maps/trainworld/checks/zone_new_origins.py#L4), [setbuilt.py](file:///C:/Users/anita/projects/maps/trainworld/tools/country/setbuilt.py#L13)).
- **Done command:** Each landing lists its unit tests and `rebuildq.py check` where relevant, but omits `node trainworld/checks/gates.mjs --change tooling` ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L145)).

6. goals: none further away
None of T-6654, T-6629, or T-6646 carries a `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L65-L79), and this tooling plan makes no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L33) less true than today.

CHECK: PASS WITH FIXES
