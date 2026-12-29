1.
VERDICT: simplest
rule: On weekends and holidays, longer trips rise with the touristiness of the two zones each trip starts and ends in (attractions assigned once to the nearest site across the open places, plus zone holiday visits), not the whole city's average; exceptions: none (distant pairs algebraically collapse to four trip-weighted zone means per place—`g`, `pop`, `a`, `ta`—matching [intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L665), [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs#L210-L299), and [market.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/market.rs#L159-L240); nearby pairs under `near_km` reuse [border_fit.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/border_fit.py#L204-L245) at each zone pair's own distance and `min_trips`). The old scalar API (`place_tour`, `_tours`, `Market.tour`, `average_day`) is deleted in named follow-up Landing 2 ([T-7968-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7968-plan.md#L73)).

2. edit time ok
Offline Python tooling only (`pipeline/` and `tools/`); no changes to `sim/`, `app/`, edits, previews, or save loading. The overlapping-catchment note ([T-7968-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7968-plan.md#L85)) affects only offline bulk tools (`demandview/helper.py`, `gtmdview_plan.py`), and only place pairs with overlapping expanded site boxes (`(TOUR_REACH + 1) * 600 m`) can share an attraction.

3. derived state: none
No persistent cache, packed field, or cross-edit state is added; zone weights and candidate attractions live only in memory for one `Market` process. The game decides this in Rust ([market.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/market.rs#L159-L240)); offline Python sweeps over ~4,944 places cannot call WASM directly and mirror the formula reading the sim's own constants (`day_factors`, `tour_constants`, `registry.json`).

4. visible: as asked
Tooling only ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L160-L163)); no changes to riders, UI, panels, fares, saves, player text, or changelog.

5. limits: ok
No fixed speed or memory numbers in stop rules; master's `longtrip_fit.py --check` already has only registry-drift and `b > 0` checks ([longtrip_fit.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/longtrip_fit.py#L235-L247)), which are kept; `SURVEY_FLOORS` stays `False` ([border_fit.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/border_fit.py#L77)); 0 track rule rows added or rewritten.

6. gaps: none
- **Readers:** `git grep` confirms all readers of `place_tour`, `_tours`, `.tour(`, `average_day`, `average_pair`, `zone_sides`, `near_trips`, `pair_legs`, and `survey_trips` match the plan's table ([T-7968-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7968-plan.md#L57-L66)). [test_market_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_market_zones.py#L15) imports only `shared_cell_field` from `test_border_fit.py`.
- **Master claims & allowlist:** All cited files, line numbers, fixtures ([real_avg.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7600/s3/ten/real_avg.py#L8-L35)), and doc heading ([demand-market.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-market.md#L88-L111)) match master. All three done commands are allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L59) (`unittest` at lines 67, 278, 332; `longtrip_fit.py --check` at lines 59, 284-285; `gates.mjs --change tooling` at lines 295, 305 and [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L17)). Budget is tooling only (no game run, WASM, or benchmark).
- **Worker notes (already implied by plan invariants, worth keeping in mind):** default missing `cell_pop` to `0.0` in `zone_sides` (matching [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs#L216)) so [test_border_fit.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_border_fit.py#L160-L163) stays clean; in [gtmdview_plan.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gtmdview_plan.py#L86-L90) apply weights before combining `legs[0] + unassigned` with `legs[1]` (not only before `P += P.T`), and route near pairs through the shared nearby zone calculation in both bulk tools so Done-when #4 holds for near pairs as well as distant ones.

## Goals

No `{goal:...}` tag on `T-7968` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L160-L163).

goals: none further away

CHECK: PASS
