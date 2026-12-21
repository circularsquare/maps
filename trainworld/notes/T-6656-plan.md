# T-6656 plan: the seamless list, seams.py and seam_record deleted

**Call made mid-build, 12-20 19:26 (orchestrator, to t6694):** Review PASS (Opus, artifacts/trainworld/review/t6694-review.md): nothing to fix. Run agent_cargo.py test --demand (both suites), gates.mjs --change delete with your notes' ## Deletes block in the checker's format (symbols: / files: / net lines:, see the top of checks/deletes.mjs), write your notes, and report Fate: done.

Written 12-15 against master dc7d1fe4e by a read-only planner. Nothing was run. The task's Context cites
notes/world-tooling-survey-2026-12-15.md "item 5"; the seamless item is **item 7** (item 5 is the queue runner's STOP).

## Simplest model and invariant
- **Invariant: borders.json holds only values people set, and no program writes it. Inside one country every pack pair
  takes the line factor the borders say (1 for every country since T-6640 L-B), so a solve has no per-pair list to
  read, record in the pack header or check later.**
- Checked before planning: every one of the 365 `seamless` pairs in committed borders.json is at factor 1.0 (none
  below 1), and `cross::line_factor` returns 1.0 for every country (every country has a reach once
  `commute_reach_default_km` exists; no production caller passes `--admin1`). In joint_gravity's per-pair choice the
  seamless branch sits after the hand pairs and the in-pack factor and before the line factor, so taking it away gives
  the same factor for every pair. Nothing moves.
- With the list gone, seam_record has nothing to compare, the bare `join --reseam` has nothing to find, and borders.json
  is never dirty after a run, so runs stop committing it.
- seam_record also checked two other things: `taper_km` (dead: 0 since T-6640, and it acts only below factor 1) and
  `net_commuting` rows (live: Luxembourg, the Swiss cantons). Its one caller that matters for these is solve_stage's
  `_seams_hold`, which keeps a resumed job from taking up a stage solved on other inputs. **Replacement, stored once:**
  the stage records the sha256 of the hand inputs the solve reads (pipeline/borders.json, border_pairs.json,
  net_commuting.json) when it is made; `done` and `kept` take it up only while they are unchanged. This is a few lines,
  reads 3 small files instead of every member's header, and also covers a reach change or a hand pair, which seam_record
  never did (a reach set on the fit board while a job is faulted would otherwise be skipped at its resume).
- Why nothing simpler: deleting `_seams_hold` with no replacement leaves a resumed job blind to a net_commuting.json or
  reach edit made between its fault and its rerun (stages are scoped to one job, so the window is small but real on 12-15's
  per-country reach edits). Keeping seam_record for net rows alone keeps a whole-header scan for one file's change.
- Track rules: none touched. Rows added 0, removed 0.

## What T-6656 does to world_run.py, and what it leaves for T-6681
world_run imports seam_record at the top and runs seams.py as a step, so the deletion must take out those calls or
world_run stops loading. T-6656 removes only what calls the deleted files; the modes themselves stay for T-6681.
- **T-6656 deletes:** the `seam_record` import; `seams()`; `seam_stale()`; `pair_ids()` (only the seam code uses it);
  in `join`, the `moved = self.seams(L)` line, the "seamless factors moved ... outside this join's solves" problem and
  the `seam_stale()` call; in `reseam_only`, both `seams()` calls, the `moved` printing and the "no seamless factor
  moved" line (with no `--ids` it now names nothing and solves nothing); `reseam_ids` keeps only its `--ids` check
  (signature `reseam_ids(want)`). Docstrings of `resolve`, `reseam_only` and `solve` lose "seamless".
- **Left for T-6681:** the `join` mode and `join --market-only`; `--reseam` (the flag, `reseam_only`, `resolve`,
  `reseam_ids`); the `"--reseam"` parse entry; test_run_done.py's reseam tests (`test_reseam_ids_not_registered_is_a_problem`,
  the `join --reseam --dry` test); world-run.md's running section (:92 and the "Done means shipped" list) and
  orchestrator-world.md's "`join --reseam` takes `--ids`" clause. T-6654-plan L5's list ("`seam_stale` and the join's
  seams call") is then already done; the orchestrator trims T-6681's Context at landing.

## Changes
- **pipeline/borders.json:** the `seamless` list goes; the note's `seamless:` sentence goes. Every other key stays (all
  hand set: reaches, national factors, `domestic_taper_*`, closed borders).
- **pipeline/seams.py, pipeline/seam_record.py, pipeline/test_seams.py:** deleted.
- **pipeline/borders.py `line_factor`:** deleted (its only production reader was seams.py; it still reads
  `admin1_default`/`pack_line_default`, gone since L-B). Module docstring drops it from the cross.rs mirror list.
- **sim/src/demand/joint_solve.rs `solve`:** the seamless block (`load_seamless`, `--no-seamless`, `seam_read`), the
  seamless arm of the per-pair factor, and the header's `gravity.joint.seamless` map. `load_seamless` and
  `region_index` deleted (only callers), with tests `seamless_accepts_pack_and_region_keys` and
  `seamless_preserves_f64_precision`. `bin/joint_gravity.rs` module doc lines 8 and 35. Unknown flags are ignored, so old scratch scripts
  passing `--no-seamless` (7 under artifacts/trainworld/scratch) still run.
- **pipeline/solve_stage.py:** `_seams_hold` goes; a `SOLVE_INPUTS` tuple of the three hand files and a helper hashing
  them (a missing file hashes as None); `make` records them in stage.json; `done` and `kept` require them equal to the
  live files now. Module and function docstrings say "its hand inputs" for "seamless factors".
- **pipeline/run_commit.py:** borders.json leaves `PIPELINE_OUTPUTS` (runs no longer commit or back it up; it lands like
  any hand edit). It stays in `OUTPUTS` (one extra entry there, comment rewritten: "the files a job reads and writes in
  its run root, not its code copy"), so Python in a frozen code copy keeps reading the run root's borders.json, the same
  copy joint_gravity reads, and code_on stamps stay as they are. Docstring line 12 unchanged in meaning.
- **pipeline/run_report.py:** the `seamless_stale` line goes.
- **tools/worker_allowlist.py `PIPELINE_READS`:** `seams.py` and `seam_record.py` entries go.
- **Tests whose setup or examples change, same expectations** (no question needed): test_worker_allowlist.py swaps its
  `seams.py --dry` / bare `seams.py` examples for `zone_successors.py --dry` / bare `zone_successors.py`, and its
  `test_seams.py` examples for `test_solve_stage.py`; test_run_done.py:54 and test_run_no_park.py:132, :160 drop the
  `seams` mock; test_run_done.py's `reseam_ids` call drops its second argument; test_rebuild_rows.py
  `test_stage_belongs_to_one_job_until_done` drops the `_seams_hold` patch; the borders.json fixtures in
  test_gate_chunks.py, test_parked_keeps_pack.py, test_run_no_park.py, test_solve_stage.py write `{}`;
  test_crossunit_borders.py `test_commute_reach_and_line_factor` drops its `line_factor` asserts;
  test_border_slice.py drops `test_seam_record_net_commuting_staleness` and the import (its other tests stay).
- **Expected value changed by design:** test_nightly_backup.py `test_first_run_scope_and_empty_old` no longer expects
  `pipeline/borders.json` in the backup (it is tracked in git). Any other expected value moving: stop and report.
- **New tests** in test_solve_stage.py, copied from `test_a_solved_stage_is_kept_while_its_inputs_hold`: a solved stage
  is not kept after net_commuting.json changes; a swapped unit is not `done` after borders.json changes, and is again
  when the file is put back.
- **Docs:** world-run.md :38 ("skip seams"), :394-398 (a kept stage holds while its packs and hand inputs are unchanged),
  :402-421 (both seamless bullets go; the shape_cache sentence moves to realms or goes), :449-451 (PIPELINE_OUTPUTS list),
  :627, :683 (the two seams.py mentions); zones.md :394-406 (the continuous-city paragraph goes; the taper sentence loses
  "so `seam_record.py` flags ..."); demand-worldwide.md :1420; code-map.md :589, :602, :630; orchestrator-world.md
  :104-105 (step 4, "note which seamless factors moved", goes). DECISIONS.md: no seamless entry found by grep; none added.

## Readers, from a search
| Thing | Readers | Owner |
|---|---|---|
| borders.json `seamless` | joint_gravity.rs:223-231, :266, :961-965, :1973-1989; seam_record.py:57; seams.py:209-225; fixtures test_border_slice.py:74, test_gate_chunks.py:64, test_parked_keeps_pack.py:48, test_run_no_park.py:45, test_solve_stage.py:44, test_seams.py, joint_gravity.rs:1530-1590 | seams.py (writer) |
| seams.py | world_run.py:1443 (step "seams", from :1519, :1716, :1734); worker_allowlist.py:57; test_worker_allowlist.py:55, :57, :84, :286 | pipeline |
| seam_record | world_run.py:47, :1465, :1617-1625; solve_stage.py:79-81 (from :90, :107); test_border_slice.py:10, :95-135; test_seams.py:15; worker_allowlist.py:59 | pipeline |
| header `gravity.joint.seamless` | written joint_gravity.rs:961; read seam_record.py:37 only | joint_gravity |
| report `seamless_stale` | world_run.py:1621; run_report.py:246-247 | world_run |
| `_seams_hold` | solve_stage.py:90, :107; test_rebuild_rows.py:83 | solve_stage |
| borders.py `line_factor` | seams.py:34, :173; test_crossunit_borders.py:280-283 | borders.py |
| `PIPELINE_OUTPUTS` | run_commit.py:40, :42, :381; nightly_backup.py:68; test_nightly_backup.py:112 | run_commit |
| `OUTPUTS` | run_redirect.py:12, :50; simbin.py:320-327, :529; test_freeze_app.py:66-103 | run_commit |
| seam_pixels.pkl | seams.py:41; fixture test_nightly_backup.py:79 | seams.py |

## Deletes
- pipeline/seams.py, pipeline/seam_record.py, pipeline/test_seams.py
- borders.json `seamless` (365 pairs) and its note sentence; borders.py `line_factor`
- joint_solve.rs `load_seamless`, `region_index`, `--no-seamless`, the header's `seamless` map, two tests
- solve_stage.py `_seams_hold`; run_report.py's `seamless_stale` line; world_run.py `seams`, `seam_stale`, `pair_ids`
  and the seam lines in `join`, `reseam_only`, `reseam_ids`
- worker_allowlist.py's two entries; test_border_slice.py's seam_record test
- Data, by the orchestrator after landing: data/work/shape_cache/seam_pixels.pkl (realm_land.pkl stays)

## What the player will see
Nothing. Every pair on the list was already at 1, the same factor its country's line gives, so no solve changes. Joins
and reseams get a few minutes shorter (no seams.py step: about 1 minute with few changes, 9 from scratch), and borders.json
stops showing up as dirty after runs.

## Not asked for
- None visible. One idea for later, not in this build: border_pairs.json and net_commuting.json are read by Python from a
  job's code copy but by joint_gravity from its run root, so a hand edit mid-job reaches the two differently. Route all
  three hand files the same way (as borders.json is)? Worth a small task only if a mid-job edit ever bites.

## Edit time
No game edit work. Pipeline: one solve unit's resume check reads 3 small files instead of every member's header.

## Derived state
None new. The stage's input hashes are stored once at `make` and compared, never recomputed into anything.

## Production files
trainworld/pipeline/borders.json, trainworld/pipeline/borders.py, trainworld/pipeline/seams.py,
trainworld/pipeline/seam_record.py, trainworld/pipeline/test_seams.py, trainworld/pipeline/solve_stage.py,
trainworld/pipeline/world_run.py, trainworld/pipeline/run_report.py, trainworld/pipeline/run_commit.py,
trainworld/sim/src/demand/joint_solve.rs#solve#load_seamless#region_index#seamless_accepts_pack_and_region_keys#seamless_preserves_f64_precision,
trainworld/sim/src/bin/joint_gravity.rs,
trainworld/tools/worker_allowlist.py, trainworld/tools/test_worker_allowlist.py, trainworld/tools/test_nightly_backup.py,
trainworld/pipeline/test_solve_stage.py, trainworld/pipeline/test_rebuild_rows.py, trainworld/pipeline/test_run_done.py,
trainworld/pipeline/test_run_no_park.py, trainworld/pipeline/test_gate_chunks.py, trainworld/pipeline/test_parked_keeps_pack.py,
trainworld/pipeline/test_border_slice.py, trainworld/pipeline/test_crossunit_borders.py,
trainworld/docs/world-run.md, trainworld/docs/zones.md, trainworld/docs/demand-worldwide.md, trainworld/docs/code-map.md,
trainworld/docs/orchestrator-world.md

## Done command, tests, fixtures
- Before editing: borders.json's `seamless` has no factor below 1.0 (stop and report if one appears: deleting it would
  move a solve).
- `venv/Scripts/python.exe -I -m unittest trainworld/pipeline/test_solve_stage.py trainworld/pipeline/test_rebuild_rows.py trainworld/pipeline/test_run_done.py trainworld/pipeline/test_run_no_park.py trainworld/pipeline/test_gate_chunks.py trainworld/pipeline/test_parked_keeps_pack.py trainworld/pipeline/test_border_slice.py trainworld/pipeline/test_crossunit_borders.py trainworld/pipeline/test_freeze_app.py trainworld/tools/test_worker_allowlist.py trainworld/tools/test_nightly_backup.py`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand` (its compile check builds the bins, so a
  broken joint_gravity.rs fails here); joint_gravity's own tests (`listed_commute_reach_sets_pair_and_written_curves`
  must pass unchanged) through `agent_cargo.py cargo test --features demand --bin joint_gravity`.
- `grep -rn "seamless\|seam_record\|seams\.py" trainworld/pipeline trainworld/sim/src trainworld/tools trainworld/docs`
  finds only T-6681's `--reseam` lines and docs/changelog-style.md's unrelated word.
- `node trainworld/checks/gates.mjs --change delete`. Budget: "Trip figures, sim" without `--full`; no NYC figure diff
  (nothing is solved).
- Orchestrator after landing: the handoff's "borders.json uncommitted on purpose" lines go; T-6646 items 2 and 5 and
  TASKS's no-cut parent line ("the continuous-city list ... and the seams step deleted") are done; the near-line fade,
  `line_factor`'s Rust fallback and the curve-fit leftovers (T-6640 plan "Dead after L-B") still have no task.

## Estimate
t6640a (pipeline Python, 83 added / 38 removed): 57 min launch to landing; t6640b (Rust + Python + docs, 80 / 23): 49
min. This is about 120 added and 1,100 removed over 26 files, mostly whole-file and block deletes: **55-65 min**,
one landing. Builder: Astra (pipeline and tooling, as T-6640); Neon would do as well.

VERDICT: simplest
