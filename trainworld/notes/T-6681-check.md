VERDICT: simplest
Pure deletion of the legacy `world_run.py` modes, 19 flags, `chain.py` / chain parsing, and stale doc rules, leaving the 5 commands (`build`, `solve`, `rebuild`, `stop`, `status`) and 5 flags (`--dry`, `--jobs`, `--root`, `--why`, `stop --now`).

2. edit time ok
Pipeline and queue tooling only; no changes to `sim/` or `app/`.

3. derived state: none
Deletion only; no new state or cache is introduced.

4. visible: as asked
Internal world-data tooling only; matches Anita's 12-15 direction to simplify world runs with no player-facing change.

4b. limits: ok
No fixed speed or memory stop rule; no game penalty or test limit is removed (`rebuildq check` tightens to refuse legacy `world_run` forms).

5. gaps:
- **Already gone on master (drop from T-6681's checklist):**
  - Queue conversion (`notes/rebuildq.json`): all `world_run.py` jobs already use `rebuild` (no `run`, `join`, `--reseam`, `--market-only`, `--origins`, or `chain.py` in `cmd` arrays).
  - `seam_stale` and join's `seams` call: already deleted by T-6656 (`git grep seam_stale` has zero code hits).
  - `--merged-solve`: already deleted in L1.
- **Still needed by an unfinished queued job:**
  - Held job `t4562-ankara` ([rebuildq.json](file:///C:/Users/anita/projects/maps/trainworld/notes/rebuildq.json#L1021-L1035)) runs [ankara.ps1](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4562/kit/ankara.ps1#L119-L131), which still invokes `world_run.py run --rows ... --port ... --no-join --keep-downloads` (:119) and `world_run.py join --countries TR ... --port ...` (:131) (plus deleted `seams.py` at :129). Update `ankara.ps1` to `build`/`solve` (or convert `t4562-ankara`) so lifting it does not fail.
- **`osm_sweep.py` has no standalone CLI:**
  - L5 says "the sweep-osm alias (`osm_sweep.py` keeps its own)" ([T-6654-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6654-plan.md#L245)), but [osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_sweep.py#L1-L208) has no `if __name__ == "__main__":` entry point (only `run()` called from [world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L699) and [:1979](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L1979)). Add a CLI block to `osm_sweep.py` and update its `sweep-osm` / `--rows` strings ([osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_sweep.py#L3), [:58-59](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_sweep.py#L58-L59)).
- **Three test files omitted from L5's file list will break:**
  - [test_freeze_app.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_freeze_app.py#L124-L127): calls `world_run.parse(["--root", tmp, "--dry"])` and `run.dry()`.
  - [test_gate_chunks.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_gate_chunks.py#L113-L134) & [:212](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_gate_chunks.py#L212): builds `Run` with `countries`/`limit`/`no_join` and calls `r2.select()`.
  - [test_run_no_park.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_run_no_park.py#L135): calls `r.join(["t9a"], ...)`.
- **Missed callers/references for `chain.py` and `rebuildq.py`:**
  - [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L733-L749) (`code_command`, not in L5's function list) uses `chain.command()` and `chain.steps()`; `chain.command()` is also called in `job_entries` (:243) and `job_rows` (:1081, :1086, :1094) — move `command()` into `rebuildq.py` before deleting `chain.py`.
  - [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L81) still lists `"chain.py"` in `REFUSED_SCRIPTS` (remove with `chain.py`, per [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L117)); [code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md#L538) also lists `chain.py`.
  - Clarify `rebuildq check`'s refusal of non-kind `world_run.py` forms ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L1053-L1120)): keep `world_run.py step ...` allowed if used (see [test_rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_rebuildq.py#L516)) while refusing `plan`/`run`/`join`/`mark-gated`/`sweep-osm`/`stop`/`status`; also clean up legacy `--rows`/`plan_rows` in [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L251), [:1165-1173](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L1165-L1173), [:1250-1285](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L1250-L1285).
- **Other stale callers/hints left behind:**
  - [gate_record.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/gate_record.py#L76-L124) (`marks`/`mark`): `world_run.mark_gated` (:439) is its only production caller (only tested by [test_parked_keeps_pack.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_parked_keeps_pack.py#L290-L297)); decide whether to drop it too.
  - Stale error/doc hints: [freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L455) (`world_run.py join --market-only`), [world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L733) (`world_run.py join`), [zone_new_origins.py](file:///C:/Users/anita/projects/maps/trainworld/checks/zone_new_origins.py#L4) (`--origins`), [setbuilt.py](file:///C:/Users/anita/projects/maps/trainworld/tools/country/setbuilt.py#L13), [code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md#L600), [:628](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md#L628), [adding-a-city-by-hand.md](file:///C:/Users/anita/projects/maps/trainworld/docs/adding-a-city-by-hand.md#L172), [zones.md](file:///C:/Users/anita/projects/maps/trainworld/docs/zones.md#L354), and [wave.sh](file:///C:/Users/anita/projects/maps/trainworld/tools/aws/userdata/wave.sh#L45) / [land.py](file:///C:/Users/anita/projects/maps/trainworld/tools/aws/land.py#L14) (AWS scripts, out of active use).
- **Outside-repo scratch scripts:** `drop_first_step.py` and `add_relax_jobs.py` live outside the repo; the orchestrator deletes them and updates `notes/handoff-world.md` at landing ([T-6654-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6654-plan.md#L96-L97)).
- **Done command:** L5 specifies only `rebuildq.py check`. Add the full affected Python unit-test set (`test_run_done.py`, `test_rebuild_rows.py`, `test_osm_sweep.py`, `test_rebuildq.py`, `test_freeze_app.py`, `test_gate_chunks.py`, `test_run_no_park.py`, `test_parked_keeps_pack.py`, `test_worker_allowlist.py`) and `node trainworld/checks/gates.mjs --change delete`; pause and restart the live runner across landing since `rebuildq.py` changes.

6. Goals:
T-6681 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L68).
goals: none further away

CHECK: PASS WITH FIXES
