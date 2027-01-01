VERDICT: simplest

1. Simplest model: unifying `osm_sweep.deletable` and `osm_sweep.finished` on `gate_record.needs_build(row, packs)` ([gate_record.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/gate_record.py#L29-L42)), dropping the `packs=None` branch ([osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_sweep.py#L132-L142)), iterating `on_disk`'s stems, and deleting T-5933's temporary guard and `notes/T-5933/move.py` ([built_dirs.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/built_dirs.py#L29-L55)) removes duplication and dead paths without keeping any old model beside the new one.
   rule: none (internal pipeline tooling; players never meet it); exceptions: none.

2. edit time ok — touches only Python pipeline scripts and docs (`pipeline/`, `docs/world-run.md`), nothing in `app/` or `sim/`.

3. derived state: none — calls `gate_record.needs_build(r, packs)` (already the single owner used by `world_run.py:1053-1054` and `osm_sweep._done_building`) and reads `on_disk(osm)` directly.

4. visible: as asked — nothing player-visible.
   controls: none new.

5. limits: ok — no fixed speed/memory numbers, no game or track rules touched; the plan explicitly approves updating existing `test_osm_sweep.py` expectations for gated/held rows and removing the guard tests in `test_built_dirs.py` with the deleted guard.

6. gaps:
   - **Broken test caller (`test_rebuild_rows.py:279-281`):** removing the `packs=None` branch in `_done_building` / requiring `packs` in `finished` will break [test_rebuild_rows.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_rebuild_rows.py#L274-L282), which calls `osm_sweep.finished(..., None)` without `packs`. Update those three calls to pass a `packs` path.
   - **Worker allowlist refuses `osm_sweep.py --dry-run`:** [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L49-L60) (`PIPELINE_READS`) does not include `osm_sweep.py`, so the worker cannot run the plan's `--dry-run` verification step on the live folder. Either add `"osm_sweep.py": ("--dry-run",)` to `PIPELINE_READS` (with its test) or move the live `--dry-run` check to the orchestrator at landing.
   - **Wiring details to name in the plan:** `sweep` and `run` ([osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_sweep.py#L170-L186), [osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_sweep.py#L203-L216), called at [world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L661) and [test_osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_osm_sweep.py#L64-L66)) also need `packs` plumbed to `deletable`; `deletable` must key `by_ex` by `e.replace("/", "_")` to match `on_disk` stems; and both `test_guard_refuses_unmoved_data_work` and `test_move_script_dry_go_rerun_and_backups` in [test_built_dirs.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_built_dirs.py#L77-L162) must be removed when `notes/T-5933/move.py` is deleted (and the dead guard-trigger call `built_dirs.res9(self.root)` at [world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L240) can be dropped).
   - **Docs heading for new tests:** [docs/world-run.md](file:///C:/Users/anita/projects/maps/trainworld/docs/world-run.md#L503-L524) ("Clean up" / "The 15 GB cap") is the heading `test_osm_sweep.py` should cite; update both sentences (`finished` on line 506 and `osm_sweep.py` on line 520).
   - **Unverified master claims:** none (`plan_sources.SUBSTITUTE` at [plan_sources.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_sources.py#L1378), `KEEP_MAX = 15e9` at [osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_sweep.py#L24), `gate_record.needs_build` at [gate_record.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/gate_record.py#L29-L42), and `parts_run.py:87-127` reading `data/raw/osm` without an extract lock all match master).

## Goals

No `{goal:...}` tag on T-6436 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L21-L23)).
goals: none further away

CHECK: PASS WITH FIXES
