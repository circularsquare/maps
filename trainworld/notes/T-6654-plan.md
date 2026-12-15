# World run tooling: three kinds of run (T-6654, T-6646, T-6629)

Planner, 12-15, after her direction: "i'd really like this to simplify our process rather than complicate it ... we don't
have that many types of runs we want to do." Evidence scripts and counts: scratchpad 412430257301/wtplan/ (kinds.py,
kinds.txt, qsum.txt). Read-only; nothing run.

**Her calls 12-15**: no whole-world option ("thats kinda insane"). A job's places are at most one country or one realm
(app/src/game/realms.json), resolved and counted when the job is queued (`rebuildq.py check` prints the count); anything
bigger is split into several jobs (~14:30: she meant zones at once, not runs at once). Seoul and the US metros rebuild
like any other row ("i dont see any reason for seoul and us metros to differ"). L4 owns both. Neon's plan check
(artifacts/trainworld/gemini/world-tooling-plan-check.md, PASS WITH FIXES) is folded in below.

A solve unit that spans countries (Europe's CH/LU groups) is already split by intercity.solve_units into one unit per
country, the other countries' packs within the cut held fixed. So the rule reads per country: a CH job solves CH's unit,
reads its fixed neighbours and rewrites their market packs (as today), and solves nothing of LU's. A realm that holds
several countries solves each country's unit in turn inside one job.

**For her, one item**: the 63 hand-built cities (nyc, seo, lon, par, tyo, the US metros: the CITIES table at
pipeline/build_city.py:134) have world plan entries with only id, name and status. world_run reads only rows with
`units` (pipeline/world_run.py:359) and plans downloads and regions from a row's `extracts` (world_run.py:508, 700), so
today it can't rebuild them, which is why t1933-us and t4876-seo are chain.py jobs. Nothing else differs (build_city
already builds them by id). L4 fixes it: those entries get the fields world_run reads (country, extracts, order) in one
plan edit, and `rows()` takes a row that has a build_city config instead of requiring `units`. Then both jobs are plain
`rebuild` jobs and chain.py has no job left.

## Before and after

| | Now | After |
|---|---|---|
| world_run commands people type | 8: plan, run, join, join --reseam, join --market-only, mark-gated, sweep-osm, status | 5: build, solve, rebuild, stop, status |
| world_run flags | 23 (9 switches, 14 with values) | 5: --dry, --jobs, --root, --why, and `stop --now`; plus the task id and the places |
| places in one job | anything, the whole world included | one country or one realm, counted at queue time |
| ways a rebuild is written | world_run run, hand chain.py chains (9 jobs) | `rebuild` |
| world-tools scratch scripts | 20 | 15 (widen_rows, stop_at_groups, stop_after_step1, drop_first_step, add_relax_jobs gone) |
| written rules steering flags or stops | 7 (below) | 0 |
| ways to stop a run | STOP file (read at some points only), ctrl-c, a PID kill by hand, 2 scratch scripts | 1: `world_run.py stop <batch or job>` |
| job end states | done, failed, faulted, not frozen, fit held | the same plus stopped |

The 7 written rules: orchestrator-world.md "Before a region's run" (1) (merged-solve, flags a mode ignores, reseam takes
--ids) and its T-6629 sentence (stop_at_groups); handoff-world.md "A STOP file does not stop a join", "join --reseam
ignores --countries", Next 2's stop_at_groups line, Next 5 (add --merged-solve instead of widening), and "Only a person
knows" on start_hidden.ps1 and STOP. world-run.md's "trial switch off by default" line goes too.

## What we actually run

All 209 queue jobs (done ones included) and the 375 world_run batch folders since 11-15:

- **Build rows, then solve their units**: 100 queue jobs (`run --rows`, 85 with --rebuild, 15 new rows), 9 hand chains
  of build steps (jp-b1..8, t1933-us, t4876-seo), 202 batches. 26 jobs used --no-join, to build in waves and solve once.
- **Solve units again without a build**: 4 `join --reseam --ids` jobs (jp-join, eu-rest, eu-chlu, t6245-jp-join), 8
  `join --countries` jobs (the solve after --no-join waves), 6 reseam batches.
- **The market step alone**: 2 jobs, 4 batches, each after a failed join's market step.
- **Plan and row edits** (not runs): 69 jobs (plan_edit copies 41, setbuilt relaxes 12, replan 5, retire 3, others 8).
  95 batch folders hold only a market heal, which a plan edit's unregister leaves. Out of scope here.
- **Data-wide passes** (light_pass, market_drives, market_check, market_zones --air): 12 jobs. Out of scope.
- **The whole-world sweep** (bare `join --reseam`): 0 jobs, 1 batch, the 12-15 Indonesia accident.

Flags no queue job used: --workers, --no-browser, --build-only, --keep-downloads, --coarse, --limit, run's --countries,
--root, --dry, --dry-run, --batch (mark-gated). Used once to five times: --from-log 1, --market-only 2, --merged-solve 7,
--origins 3, --retry-unchanged 3. --port is on 100 jobs, each a hand-picked number. Direct batches don't record their
flags, so they only show the kind.

## The model

A run is one **kind**, one **task id** and one list of **places**: `world_run.py rebuild T-5548 chg,uru,CN-sichuan...`.
Places are ids, a country code (all of that country's) or a realm id, at most one country or one realm, resolved once
(when queued, by `rebuildq.py check`, which prints the count, and again at the start), printed, and kept in the batch
record. For build and rebuild they are plan rows, hand-built cities included; for solve they are registered packs
(registry.json). Every step reads that list and nothing else. The kinds and their fixed steps:

- **build** `<task> <places>`: each row brought to gated (planned or shipped rows built from scratch with a backup,
  built rows gated, gated rows left, a parked row whose pack is intact gated again as today). For waves that solve once.
- **solve** `<task> <places>`: every solve unit holding a place; gated places join, shipped ones solve again. Then the
  market step, the fit board on the places' countries, the freeze. A unit holding a place that didn't reach gated (it
  parked or failed) is left unsolved and named. Run again with the same job, it takes up where it stopped: passed units
  stay live and are skipped, so a failed market step is just `solve` again. This needs `solve_stage.done()` scoped to the
  job and checked also when a unit has no new member (today it is checked only when `new` is non-empty).
- **rebuild** `<task> <places>`: build, then solve. Three quarters of all jobs.

Invariants, one per landing (stated in full in each brief):

1. Every joint solve is merged; no flag says so.
2. A run stops at its next safe point (a region, a gate chunk, a solve unit, a fit country) when asked, ends "stopped",
   and a stopped job never blocks or fails the jobs after it.
3. A job's code is fixed when it starts: its long-lived processes import everything at start, and every process they
   start later runs from one copy of pipeline/ and checks/ made then.
4. No run solves or measures outside its places: the solve refuses a unit with no member in them (fixed neighbours'
   market packs still change, as now), the fit settle measures only their countries, and the places are at most one
   country or one realm.
5. The only world_run commands are the five above; the queue holds no other world_run form.

## Landings, smallest first

Each is one worker run (about 300 changed lines, 120 min at most). Tests: the parser and the --dry path, plus a unit test
only where named. No data run, no world run. Every landing touching rebuildq.py restarts the runner between jobs after it
lands (pause it, wait for the running job, land, `rebuildq.py run`): the runner process keeps old code. Until L2 lands
the pause is `rebuildq.py stop`; from L2 on it is `rebuildq.py pause`. The scratch scripts named below are outside the
repo: the orchestrator deletes them at landing, and edits notes/handoff-world.md itself.

### L1 production files
- trainworld/pipeline/world_run.py#solve_staged
- trainworld/pipeline/world_run.py#parse
- trainworld/pipeline/test_solve_stage.py
- trainworld/docs/world-run.md
- trainworld/docs/orchestrator-world.md

**L1. Merged solve always on** (closes T-6654; about 40 lines). world_run.py `solve_staged` (always solve a member with no
res-9 copy on its merged pack), `parse` and the docstring drop --merged-solve; test_solve_stage.py follows. Docs:
world-run.md:298, orchestrator-world.md (1)'s merged-solve clause; the orchestrator drops handoff Next 5 and widen_rows.py.
The worker lists each T-5725 hold's real reason (China's 21 keep "China's switch (T-5548)"; the non-China ones have no
other reason and are liftable; t4065-pull's light_pass gap is not fixed by merging and is filed or dropped on its own);
the orchestrator applies them in main with set_hold.py and runs `rebuildq.py check`. All 7 jobs that carried
--merged-solve are done, so no unfinished job breaks.

### L2 production files
- trainworld/pipeline/world_run.py#stop_asked
- trainworld/pipeline/world_run.py#may_start
- trainworld/pipeline/world_run.py#end
- trainworld/pipeline/world_run.py#run_regions
- trainworld/pipeline/world_run.py#join
- trainworld/pipeline/world_run.py#resolve
- trainworld/pipeline/world_run.py#__main__
- trainworld/pipeline/fit_board.py#measure_stale
- trainworld/pipeline/run_report.py
- trainworld/tools/rebuildq.py#exec_job
- trainworld/tools/rebuildq.py#run_logged
- trainworld/tools/rebuildq.py#run
- trainworld/tools/rebuildq.py#job_status
- trainworld/tools/rebuildq.py#main
- trainworld/tools/stalled.py
- trainworld/pipeline/test_run_done.py
- trainworld/tools/test_rebuildq.py
- trainworld/docs/world-run.md
- trainworld/docs/orchestrator-world.md
- trainworld/docs/adding-a-country.md

**L2. One stop** (closes T-6629's stop half; about 250 lines). world_run.py: `stop_asked` reads a stop request for its
batch or its queue job, checked between regions, gate chunks and solve units (`join`, `resolve`); fit_board.py
`measure_stale` checks it between countries. A stopped run exits with its own code (Run.end gets STOPPED beside 0-3).
New `world_run.py stop <batch or job>`: writes the request; `--now` kills the tree from the top pid the run recorded (the
batch lock for a run, state.json for a job), after checking that pid is still python running world_run or rebuildq.
rebuildq.py: exit STOPPED records "stopped by <who>", no STOP written, `after` jobs wait instead of failing;
`run` over a live runner clears STOP and says the live one carries on; `stop` (the runner pause) is renamed `pause`.
A STOP met at start (`may_start`) ends "stopped", not failed; run_report says "stopped by <who>" and stalled.py shows
the new status. Deletes orchestrator-world.md's T-6629 sentence (the orchestrator drops stop_at_groups.ps1, stop_after_step1.py and the handoff STOP lines). Unit tests: stop
between units with fake units; exit code to job status. The orchestrator asks the
settings changer for one allowlist line for `world_run.py stop`. Landing order matters: pause with `rebuildq.py stop`
before landing, and restart the runner on L2's code before any job can be stopped, since the old runner's `job_status`
doesn't know "stopped" and would start the job again.

### L3 production files
- trainworld/pipeline/simbin.py#freeze_sim
- trainworld/pipeline/simbin.py#_stage_sim
- trainworld/pipeline/simbin.py#_prune_sim_cache
- trainworld/pipeline/run_redirect.py#Redirect
- trainworld/pipeline/world_run.py#step
- trainworld/pipeline/world_run.py#step_main
- trainworld/pipeline/world_run.py#packs_window
- trainworld/pipeline/world_run.py#freeze
- trainworld/pipeline/fit_board.py#main
- trainworld/tools/rebuildq.py#exec_job
- trainworld/tools/rebuildq.py#finish_data
- trainworld/pipeline/test_freeze_app.py
- trainworld/tools/test_rebuildq.py
- trainworld/docs/world-run.md

**L3. One copy of the code per job** (closes T-6646 item 7; about 200 lines). simbin.py: `freeze_sim`'s stage, lease and
prune generalised to a second entry, pipeline/ and checks/ (content-keyed, no compile, sim's cargo cache untouched).
world_run.py itself always starts from the real tree, so REAL, MAPS and `scratch` keep meaning what they do today (logs
in artifacts, browser check, `tell`, `commit_outputs`, the OSM sweep). It imports its modules at the top (no import
inside a function in the parent's code), so the parent is fixed at its start. The copy's path goes down in TW_CODE_DIR,
and `step` then spawns `<copy>/pipeline/world_run.py step ...` with TW_RUN_ROOT at the real tree, so
run_redirect.Redirect points every data path back; Redirect takes its file list from run_commit.OUTPUTS (adds
zones_shipped.json and fit.json, one list). The worker greps every other reader of TW_RUN_ROOT, which today also means
"scratch tree". `packs_window`'s fit stamps become a step (a fit_board subcommand). rebuildq.py `exec_job` makes the copy
with the sim one, passes TW_CODE_DIR, runs the settle from it, and rewrites a job command's other
`trainworld/pipeline|checks/<x>.py` into the copy's `world_run.py step <x>`; world_run.py in a job command is left as
written. Without TW_CODE_DIR (a hand run of a step, or a job started before L3), behaviour is today's. tools/ scripts
are not copied; say so in world-run.md. Unit test, the invariant: from a copy with Redirect, every OUTPUTS path and the
plan land in the real tree.

### L4 production files
- trainworld/pipeline/world_run.py#places
- trainworld/pipeline/world_run.py#rows
- trainworld/pipeline/world_run.py#build
- trainworld/pipeline/world_run.py#solve
- trainworld/pipeline/world_run.py#rebuild
- trainworld/pipeline/world_run.py#Run
- trainworld/pipeline/world_run.py#check_port
- trainworld/pipeline/world_run.py#__main__
- trainworld/pipeline/solve_stage.py#done
- trainworld/pipeline/solve_stage.py#drop
- trainworld/pipeline/rebuild.py
- trainworld/pipeline/fit_board.py#settle
- trainworld/pipeline/run_report.py
- trainworld/pipeline/osm_sweep.py
- trainworld/tools/rebuildq.py#job_rows
- trainworld/tools/rebuildq.py#job_entries
- trainworld/tools/rebuildq.py#problems
- trainworld/pipeline/test_rebuild_rows.py
- trainworld/pipeline/test_gate_chunks.py
- trainworld/pipeline/test_osm_sweep.py
- trainworld/tools/test_rebuildq.py
- trainworld/docs/world-run.md

**L4. The three kinds, beside the old modes** (closes T-6629's parked-row half; about 300 lines). world_run.py: `places()`
(once: plan rows for build and rebuild, registered packs for solve, ids or codes), `build`, `solve`, `rebuild`, each with
--dry (prints the places, regions and solve units). `solve` replaces `join` and `resolve` with one function: units
holding a place, gated ones new; it refuses a unit with no place (the single write site), leaves a parked place's unit
unsolved, runs no seams step, and keeps its stages until the job ends done: solve_stage `done()` scoped to the job and
checked for units with no new member too (resume by the same job only; `_seams_hold` left for T-6656). `build` keeps
gating intact parked rows. Fit settle gets the places' countries. The Vite port is picked free (no --port); rebuild.py
takes the task id as its tag (no --rebuild); --retry-unchanged becomes --why. rebuildq.py `job_rows` and `job_entries`
(the `ran_on` stamp) read the places of all three kinds, and osm_sweep.py's reading of queued jobs' rows learns them too.
The size rule lives in `places()` alone: places spanning more than one country or realm (realms.json) are refused with
the split to make; rebuildq `problems` calls it for every queued kind and prints each job's count, so a too-big job is
refused when queued. Hand-built cities: `rows()` takes a plan entry that has a build_city config in place of `units`, and
the worker writes the plan edit giving the 63 entries their country, extracts and order (queued as a plan edit job,
since world_plan.json is written under the plan lock; build_city.py is T-6640's and is not touched). Old modes
untouched. Unit tests: places from mixed rows, codes and a realm, refused across two countries; registry packs for
solve; a hand-built city's row read; the unit refusal; a parked place's unit skipped; a resumed solve skipping its
passed units. Lands after T-6640's second landing and one seams.py on main, since `solve` no longer runs seams. If it
outgrows 300 lines, the size rule and hand-built cities split off as L4b.

### L5 production files
- trainworld/pipeline/world_run.py
- trainworld/pipeline/rebuild.py
- trainworld/pipeline/osm_sweep.py
- trainworld/tools/rebuildq.py#check_command
- trainworld/tools/rebuildq.py#job_rows
- trainworld/tools/rebuildq.py#job_entries
- trainworld/tools/rebuildq.py#problems
- trainworld/tools/chain.py
- trainworld/pipeline/test_run_done.py
- trainworld/pipeline/test_rebuild_rows.py
- trainworld/pipeline/test_osm_sweep.py
- trainworld/tools/test_rebuildq.py
- trainworld/docs/world-run.md
- trainworld/docs/adding-a-country.md
- trainworld/docs/orchestrator-world.md

**L5. Switch over and delete** (closes T-6646; mostly deletion, may split in two). The worker writes the conversion of
every unfinished queue job (run → rebuild or build, join → solve, t4876-seo and t1933-us → `rebuild` on their rows),
splitting any job whose places span more than one country or realm. The orchestrator applies it at landing with the
runner paused and no job running. With no chain job left, rebuildq's chain reading goes, and chain.py too if nothing
else calls it. Deletes from world_run.py:
plan, run, join and its --reseam and --market-only, mark-gated, the sweep-osm alias (osm_sweep.py keeps its own), the 19
flags, `seam_stale` and the join's seams call (seams.py itself is T-6656's). rebuildq `check` refuses any other world_run
form. Deletes drop_first_step.py and add_relax_jobs.py (a relax is now setbuilt, then `rebuild <row>`), the rest of the
written rules, and rewrites world-run.md's running section and adding-a-country.md:219 to the kinds. `--origins` (3 uses)
moves to the plan edit before a rebuild, as the 41 plan edits already work. Test: the converted queue passes `check`.

Order of work: L1, L2, L3 can go now; L4 waits on T-6640's second landing; China's rebuild is written as `rebuild` jobs
after L4 and runs after L5.

## What she would see

- Commands read as what they do: `rebuild T-5548 CN-region rows`, `solve T-6263 SE,NO,FI,EE`. A rebuild queue line is one
  kind, a task and places; no hand-picked ports or flags.
- Any run or job stops with one command, at its next safe point, and its stop isn't a failure. A stopped or failed solve,
  run again, picks up where it was instead of solving every unit again.
- A row that parks leaves its group unsolved, so a group never ships with a hole and then solves twice.
- The fit board after a job measures only that job's countries: minutes, not 3-5 hours.
- Code landing mid-run no longer changes a running job.
- A country code means all its rows; today `run --countries X` quietly took 10. A job is at most one country or realm,
  and the queue check says how many zones it holds when it is added. The disk cap still refuses one too big.
- Seoul and the US metros rebuild like any other row; no more hand chains.
- No player-facing rule changes. Figures are the same: merged solve gave identical trips in the Morocco trial (T-6177).

Her calls are at the top. Mine, agreed by Neon: `--origins` moves to plan edits; t4065-pull's light_pass hold is filed
or dropped on its own. One for the orchestrator: eu-rest-sized solves (many countries) become one job per country or realm.

## Risks while the queue runs

- L1: a chained job whose later step passes --merged-solve would fail its parse. None unfinished; grep the queue at landing.
- L2 and every rebuildq.py landing: the live runner is old code and would treat a "stopped" record as unknown. Restart it
  between jobs right after landing (pause, wait, land, run).
- L3: a job started before L3 calls the new step without a copy; the step must behave as today then (test it). A Redirect
  gap writes a pipeline file into the copy and loses it: the OUTPUTS test is the guard, and it reads run_commit's list.
- L4: additive; old modes and the queue are untouched, except that `check` now refuses an unfinished job spanning more
  than one country or realm: before landing, run the new `check` from the tree against main's queue (read only) and
  split any such job in the same sitting, or `check` writes STOP. `solve` without seams is wrong only before T-6640's second landing,
  hence the wait.
- L5: the new parser refuses old forms, so `check` would write STOP and halt the queue: land only with the runner paused
  and no job running, apply the converted queue in the same sitting, `check`, then `run`.
- T-6640's files (borders.json, borders.py, build_city.py, tier0.py, cross.rs, joint_gravity.rs) are not touched. T-6655
  (one queue writer) and T-6656 (seams deletion) stay separate; L5's conversion is the last hand edit of the queue before
  T-6655.
