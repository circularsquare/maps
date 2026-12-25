1.
VERDICT: simplest
Pure deletion of the dead Python commute-curve code, configs, and fitters, with no fallback kept beside the single rule. Splitting the near-line fade into Follow-up B is justified because touching [borders.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/borders.json#L6-L7) invalidates staged solve hashes and triggers market rework, and together the two would exceed 90 minutes.
rule: every newly built or re-solved city uses its country's commute reach from `borders.json` (power 1, flat 0, factor 1), while already-built packs keep the curve stored in their own header; exceptions: none (the 69 older packs use the same header-reading path).

2.
edit time ok
No app or sim code is touched; only Python pipeline scripts, tests, and docs change.

3.
derived state: none
Removes [fitted_curves.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/fitted_curves.json) and the 34 `curve_fit` records in [japan_zones.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/japan_zones.json) without adding any derived state.

4.
visible: as asked
No pack, figure, string, or saved game changes; no changelog item.

5.
limits: ok
No fixed speed or memory stop rules, no penalty/rule/test limit or refusal removed, and 0 track rule rows added, rewritten, or removed.

6.
gaps: none (one minor leftover noted)
- **Readers verified by `git grep`:** every deleted symbol, file, and config key matches section 3 of [T-7709-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7709-plan.md#L42-L63):
  - `choose_curve`: [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L993), [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1317), [test_crossunit_borders.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_crossunit_borders.py#L286-L294), [test_guests.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_guests.py#L164).
  - `borrowed_curve`, `FITTED_CURVES`, `fitted_curves.json`, `fit_curve`, `fit_curve_bands`, `zones_of`/`zone_distances`/`trip_stats`/`gravity`/`DEFAULT_CURVE_POW`/`ZONE_M`/`INTRAZONAL_KM` in `tier0.py`, `fit_decay.py`, `msoa11_points`/`MSOA11_PWC`: read only by `tier0.py` and the 7 deleted scripts in `pipeline/curves/` (confirmed 7 files via `git ls-files`). Same-name helpers (`market_zones.zones_of`, `pair_counts.py` local `zones_of`, `realnet_n02._wmedian`, `checks/market_check.py` `ZONE_M`) are separate and untouched.
  - Config keys `curve`, `decay_pow`, `decay_km`, `border_factor`: set only in [build_city.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/build_city.py#L252-L397), [plan_config.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_config.py#L168), and [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1318-L1354); never read by [write_cells](file:///C:/Users/anita/projects/maps/trainworld/pipeline/build_city.py#L863-L913) or [add_gravity](file:///C:/Users/anita/projects/maps/trainworld/pipeline/build_city.py#L930-L950).
  - `b28_bands`/`B28*` ([india.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/india.py#L61-L86)), `survey_bands`/`BAND_EDGES_KM`/`_wmedian`/survey distance fields ([brazil.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/brazil.py#L49-L543)), `curve_fit` ([japan_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/japan_zones.py#L156-L157), 34 entries in [japan_zones.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/japan_zones.json)): no other callers.
  - Minor leftover (not a blocker): [row_caches.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/row_caches.py#L14) still lists `MSOA_POINTS` in `ROW_CACHES` (line 45) after `england.msoa11_points` goes; harmless because `ROW_CACHES` only matches existing on-disk caches for cleanup.
- **The 34 (actually 69) old-curve places and proof coverage:** the proof in [T-7709-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7709-plan.md#L110-L115) covers them. All header readers—[read_pack.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/read_pack.py#L55-L67), [coarse_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/coarse_zones.py#L41-L46), [fit_board.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/fit_board.py#L341-L347), and in `sim/src/` `demand/pack.rs`, `demand/kernel/gravity.rs`, `demand/joint_solve.rs`, `bin/pack_gravity.rs`—read `decay`, `decay_pow`, `decay_km`, `decay_flat_km`, and `border_factor` from each pack's own header and are untouched (step 4). For builds, [borders.commute_reach](file:///C:/Users/anita/projects/maps/trainworld/pipeline/borders.py#L42-L48) always falls back to `commute_reach_default_km` (10), so `choose_curve` was already a no-op; iterating `build_city.CITIES` (which includes hand configs, Japan zones, and all plan rows via [plan_config.add_to](file:///C:/Users/anita/projects/maps/trainworld/pipeline/build_city.py#L548)) in steps 1–2 proves identical `pack_gravity` args and configs before/after, and step 3 verifies `japan_zones.json`.
- **Master claims & allowlist:** continuous-city list is already gone; `zones.md` and `world-run.md` only retain the `domestic_taper_km` text (Follow-up B); all 4 unit test files exist. Every done command in section 9 is allowed for a Sonnet/Claude worker per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L69) (`-m unittest`, `scratch_run_dirs`, `gates.mjs --change delete`) and [claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L90-L95) (`git rm`, `ruff check`). No new tests added (two existing tests updated in place), no game checks or benchmarks needed.

## Goals

T-7709 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L67-L70).
goals: none further away

CHECK: PASS
