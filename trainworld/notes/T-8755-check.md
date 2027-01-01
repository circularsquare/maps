1.
VERDICT: simplest
Updating the two rows in [world_plan.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_plan.json) inside `world_run.record_moves` before the first build (using the outlines and moved pieces `zone_borders.prepare` already has) avoids any gate exception, new plan field, or post-run repair script; no old system is kept alongside it.
rule: When border settlement moves 90% or more of a plan unit's covered land to a neighbor, that unit moves to the neighbor's plan row too; exceptions: a unit holding its row's own origin stays (keep — otherwise a zone would lose its own center).

2. edit time ok
Pipeline-only change ([zone_borders.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/zone_borders.py), [world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py), tests, docs); nothing in `app/` or `sim/` is touched. Once-per-run cost is already measured on batch 5's 533 rows (27 s via [try.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/follow/try.py)).

3. derived state: none
`hand_over` updates the existing plan-row fields (`units`, `source.unit_names`, `people`, `bbox`) in the same locked write as `run.moves` ([world_run.py:872-888](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L872-L888)), and `prepare` refreshes its in-memory row dicts from that write so `build_row`'s `gate_record.built_record` ([world_run.py:1125](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L1125)) stamps `built_on` from the updated row. Plan units are read via `plan_sources.drawn_units` ([plan_sources.py:750](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_sources.py#L750)), the same function [pack_gate.py:453](file:///C:/Users/anita/projects/maps/trainworld/checks/pack_gate.py#L453) calls.

4. visible: as asked; controls: none new
Pipeline-only; zones come out identically without falsely parking at the gate, so no player-visible change and no changelog entry.

5. limits: ok
No fixed speed/memory stop rules, no track rules touched, and no gate check or refusal loosened (`pack_gate.py` is unchanged; land held by another zone for any other reason still fails the gate and is logged as `NOT COVERED`).

6. gaps: two small fixes for the worker
- **Prepare & defensive lookups in `follow`/`hand_over`:** [try.py:61](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/follow/try.py#L61) calls `shapely.prepare(z)` in `__main__` rather than inside `follow()`, so `zone_borders.follow` must call `shapely.prepare` on `zones` itself to keep the 27 s timing; also use `r.get("units") or {}` and guard `b.get("bbox")` (e.g. `make_row` in [test_parked_keeps_pack.py:61-66](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_parked_keeps_pack.py#L61-L66) has no `bbox`).
- **Docs heading on the new test in `test_parked_keeps_pack.py`:** [test_zone_borders.py:1](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_zone_borders.py#L1) already cites `docs/world-run.md, A planned city. Settlement at the border of two zones.`, whereas [test_parked_keeps_pack.py:1](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_parked_keeps_pack.py#L1) cites only T-5931 — have the new test's docstring cite `docs/world-run.md "Settlement"`.
- **Verified ok:** Readers match the plan (`zone_borders.prepare` only at [world_run.py:167](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L167); `record_moves` only at [world_run.py:869](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L869) and [world_run.py:1556](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L1556); `@borders` test mocks only at [test_parked_keeps_pack.py:88](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_parked_keeps_pack.py#L88) and [L139](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_parked_keeps_pack.py#L139), both returning `[]`). Anchor sentences exist in [zones.md:46-47](file:///C:/Users/anita/projects/maps/trainworld/docs/zones.md#L46-L47) and [world-run.md:805](file:///C:/Users/anita/projects/maps/trainworld/docs/world-run.md#L805). Batch 5 proof files exist (`scratch/follow/try.py`, `scratch/bgdparked/world_plan.before.json`, `world_run/20270101-134046/borders.{json,log}`). All worker commands (`worker_copy.py`, running `try.py` from the worker's scratch folder, and `venv/Scripts/python.exe -m unittest discover ...`) are permitted on both Gemini and Claude by [worker_allowlist.py:67,137,278-288,332,658](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L278-L288) and [agy_session.py:35](file:///C:/Users/anita/projects/maps/trainworld/tools/agy_session.py#L35).

## Goals
No goal tag in [TASKS.md:582](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L582).
goals: none further away

CHECK: PASS WITH FIXES
