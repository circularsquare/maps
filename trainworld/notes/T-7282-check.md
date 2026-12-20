VERDICT: simplest
- Refilling `state.pkl` once via `world_plan.py refill` (reusing `fill_gaps` in [plan_sources.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_sources.py#L830-L868)) and stamping `st["gb_cache"] = GB_CACHE` stores the fix once instead of patching at read time or risking a full `--fresh` rebuild.

2. edit time ok
- Pipeline-only change; no game, sim, or app edit path is touched. `load_state` adds one dict key comparison.

3. derived state: none
- No new derived store is added; `state.pkl` already exists, and the `gb_cache` stamp guards it against silently lagging `GB_CACHE` ([plan_sources.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_sources.py#L94)).

4. visible: as asked
- No UI, text, or changelog changes. Shipped zones change only at their next build or replan under T-6853's existing rule.

4b. limits: ok
- No fixed speed or memory stop rules, no penalties/rules/test limits removed, and no track rule rows added or rewritten.

5. gaps: three small fixes needed before/during build:
- **`test_atomic_writes.py` breaks if `gb_cache` is set in `main()` (:976-981) instead of `build()` (:539):** [test_atomic_writes.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_atomic_writes.py#L365-L382) mocks `WP.build` and asserts exact dict equality on the pickled output of `WP.main(["--fresh"])`. Put `"gb_cache": GB_CACHE` in `build()`'s return dict ([world_plan.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_plan.py#L539)) rather than mutating `st` at [world_plan.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_plan.py#L976-L981), and add `test_atomic_writes` to step 4's `unittest` command.
- **`m["units_near"]` goes stale when `u.share` is recomputed:** The plan recomputes `u.share`/`u.pshare` via `world_plan.shares` ([T-7282-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7282-plan.md#L52-L53)), but omits rebuilding `m["units_near"]` on `st["ms"]` as `build()` does ([world_plan.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_plan.py#L533-L538)), which `assign()` reads ([world_plan.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_plan.py#L411)). Rebuild `m["units_near"]` right after `shares()`.
- **Outer `"plan"` lock held for the full ~15 min `refill`:** [world_plan.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_plan.py#L1012-L1016) only exempts `["zones"]` and `["airports"]` from `shared_lock.held("plan", ...)`. Since `refill` does not touch `world_plan.json` and writes `state.pkl` via `shared_lock.write_atomic`, add `["refill"]` to line 1012 so unrelated queue runners are not blocked for 15 minutes.
- Readers check: grep of `load_state`, `state.pkl`, `units_of_state`, and `state_units` matches the plan's readers table (plus `test_osm_units_cut_packs.py` lines 102 and 147, whose 0-arg `load_state` mocks stay compatible with `load_state(check=True)`).

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1260-L1263) carries no goal tag for T-7282, and none of the goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L45) are made less true.

CHECK: PASS WITH FIXES
