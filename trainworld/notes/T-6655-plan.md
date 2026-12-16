# T-6655 plan: the rebuild queue has one writer

**Call made mid-build, 12-15 20:20 (orchestrator, to t6655):** Orchestrator: Neon review PASS WITH FIXES (artifacts/trainworld/review/t6655-review.md item 2). In notes/T-6655-convert.py: refuse (exit with the job ids) any hold that names no wait id, instead of falling back to the job's own task. For t4876-ank-tr, whose hold says it rides t4562-ankara and which already has folded_into, the converter drops its hold (folded_into carries it) and says so. Run the converter in check mode against a copy of the live queue if your permissions allow, else on your fixture, and report its output. Nothing else changes.

Planner p6655, 12-15, against master ac188ae42 (T-6681 landed: chain.py gone, world_run kinds parsed in rebuildq.named_job).
Nothing here was run except a read-only survey of the live queue (scratchpad p6655/qsurvey.py): 64 jobs, 48 held,
13 unstarted, 2 failed, 1 stopped, no done jobs left in the file (T-6646's converter pruned them by hand), 165 records
in state.json (162 of jobs no longer in the file). 17 holds name T-6646 and 3 name T-4722/T-4065, all closed. 26
unfinished jobs belong to closed tasks (21 of T-4876). Every world_run job carries the same locks/backup/writes.

## Simplest model and invariant
- **Invariant: rebuildq.py is the only code that writes notes/rebuildq.json, under the same lock as state.json, and it
  never writes a queue that has a problem `check` would report that the queue before the write did not have.**
- **A hold stores what it waits for, never whether it still waits.** Either `{"until": [ids], "why": text}`, where the
  ids use the `{after:}` tag vocabulary (an open task, an open ask, a future release), or `{"her": {"on", "words"}}`,
  the same shape as `asked`. Whether an `until` hold still holds is read from TASKS.md and asks.json at each status,
  never written back. A job whose own task is closed waits too, also derived.
- **A job leaves the file when it ends done.** Its done record in state.json is what `after`, `again_after` and
  `folded_into` read once it is gone, so done jobs never pile up again and no one prunes by hand.
- **A task with an unfinished queue job cannot be closed** (`tasks.py done` and `close` refuse, naming the jobs and
  the fix: drop them or move them to an open task). This is the root of "26 jobs of closed tasks wait": the task was
  archived and nothing owned its jobs.
- **A failed world_run job's reason is the run's own end line**: world_run prints its end summary (the text
  run_report.end_body already makes for the inbox) as one `RESULT` line in every run, and log_reason reads the last
  one before falling back to its current tests.
- Why nothing simpler: a lock alone keeps free-text holds that go stale and done jobs that pile up; a check alone
  (status lists stale holds) still leaves eight scripts writing with no gate. Auto-lifting a hold when its task closes
  is simpler still but starts region runs unattended, against her 12-15 "Before a region's run" check
  (orchestrator-world.md), so a closed hold shows as "hold over: lift or hold again" and starts nothing.
- Track rules: none touched. Rows added 0, removed 0.

## Commands (all in tools/rebuildq.py, each one change under the lock, gated)
- `add <file.json> [--before <id>]`: one job or a list; refused for an id already in the file or with any state
  record, or a task that is not open.
- `set <id> <field> <json>`: any queue field except id and hold; `null` removes it. Covers after rewires, cmd and
  task changes, folded_into, note, asked.
- `hold <id..> --until <T-x,a-y,...> [--why "text"]` or `hold <id..> --her "words" [--on YYYY-MM-DD]`; `lift <id..>`.
- `drop <id..>`: refused for a running job, or one another unfinished job names in after, again_after or folded_into
  unless that job is dropped in the same call.
- `cores <n>`: world_cores (the gate already refuses outside 1..POOLS["world"]).
- `again <id>` is refused for an id not in the file (a done job that left is added again under a new id).

## Places that change
- tools/rebuildq.py
  - `change` (new): one lock (`rebuildq`) over both files; reads queue and state, applies a function, writes each
    file that changed with shared_lock.write_atomic, queue as indent 2, UTF-8, trailing newline (today's format).
    `change_state` becomes a thin call of it. The CLI commands run the gate inside it: problems() of the result
    minus problems() of the file before; any new one refuses the whole write and prints it.
  - `problems`, `snapshot`: take the queue data as an argument (default: read the file), so the gate checks the
    data it is about to write. A reference (after, again_after, folded_into, after_chain) to an id not in the file
    is fine when its state record is done. New format rules: hold is one of the two shapes; `until` ids are task,
    ask or release ids (not phrases); her words are non-empty with a date. No check refuses a closed task or a
    hold that is over (that would STOP the runner through tick).
  - `taken_tasks` becomes one read of the task and ask view (`tasks.ends_of(root, queue_rows=[])` plus the taking
    marks) that snapshot passes to job_status.
  - `job_status`: after FINISHED, a job whose own task is not open waits ("its task T-x is closed: drop it or set
    its task"); an `until` hold with any pending id waits ("until T-x: why"); one with none pending waits ("hold
    over, T-x closed: lift or hold again: why"); a her hold waits ("her MM-DD: words").
  - `exec_job` `end` and `release_fits`: a job (and its folded jobs) ending done is removed from the queue file in
    the same change. "fit held" and "not frozen" stay.
  - `retry`: refuses an id not in the file.
  - `log_reason`: the last `RESULT` end line first; the `": PARKED: "` and `": FAILED ("` tests go.
  - `main`: the six commands; docstring: format block shows the two hold shapes, "edited by hand" becomes the commands.
- tools/tasks.py
  - `wait_item` (new, from `wait_items`): one item's (kind, pending), so rebuildq and `{after:}` tags share one
    rule for "still waits". `wait_items` calls it.
  - `open_work`: adds a reason per task with unfinished jobs (from `unfinished_jobs`), naming the ids and the fix
    (`rebuildq.py drop` or `rebuildq.py set <id> task`). Applies to `done`; `finish` runs it for `close` too.
- pipeline/world_run.py
  - `run_cli`: in its finally, prints the end line (run_report) in every run, then tell_end as now.
  - `tell_end`: takes the body run_cli made instead of building it again.
  - `short_row`: docstring loses "word for word for rebuildq.log_reason".
- pipeline/run_report.py `end_line` (new, beside `fit_line`): the RESULT line holding end_body's text.
- docs/orchestrator-world.md "Choosing world work" (world_cores sentence) and "Runs" (the "add it to
  notes/rebuildq.json" sentence and "The queue file is edited by hand"): name the commands instead.

## Readers (grep, master ac188ae42); owner of each: tools/rebuildq.py unless noted
| Thing | Reader |
|---|---|
| notes/rebuildq.json, read | rebuildq.py:153-165 load_queue_data, load_queue, load_world_cores |
| | pipeline/osm_sweep.py:124-129 queue() (raw json, skips done at :77; done jobs leaving changes nothing) |
| | tools/stalled.py:117 items (snapshot) |
| | tools/tasks.py:237-253 unfinished_jobs (snapshot, rebuildq.FINISHED) |
| | board/build.py:232-234 (rebuildq.py status --json) |
| | tools/handoff.py:541-542 sweep_dead |
| notes/rebuildq.json, written today | world-tools set_hold.py, drop_jobs.py, swap_after.py, widen_rows.py, eu_queue.py, world_cores.py (below) |
| hold field | rebuildq.py:374-375 job_status; tools/test_task_waits.py:100 |
| after must be in the file | rebuildq.py:1126-1129 problems, :1134-1142 after_chain, :1196-1224 folded_into/again_after |
| failed reason | rebuildq.py:286-299 log_reason; readers :442-448 event_reason, stalled.py:86, :110 |
| row lines it greps | world_run.py:1122-1125 short_row; end text run_report.py:123 end_body (owner run_report) |
| open tasks and asks | tasks.py:217 open_heads, :256-281 ends_of, wait_items (owner tasks.py); rebuildq.py:346-353 taken_tasks |
| close refusal | tasks.py:1147 open_work, :1174 done_refusal, :1190 finish (owner tasks.py) |

## Deletes
```
artifacts/trainworld/scratch/orchestrator/world-tools/set_hold.py     -> rebuildq.py hold / lift
artifacts/trainworld/scratch/orchestrator/world-tools/drop_jobs.py    -> rebuildq.py drop
artifacts/trainworld/scratch/orchestrator/world-tools/swap_after.py   -> rebuildq.py drop + set <id> after
artifacts/trainworld/scratch/orchestrator/world-tools/widen_rows.py   -> dead since T-6681 (it edits a `run` command); set <id> cmd
artifacts/trainworld/scratch/orchestrator/world-tools/eu_queue.py     -> one-off for T-6263, applied; add
world_cores.py: its rebuildq.json write -> rebuildq.py cores <n>; it keeps the cores.py POOLS edit until survey item 8's pool command
rebuildq.log_reason's PARKED and FAILED tests
orchestrator-world.md "The queue file is edited by hand ..."
handoff-world.md "Edit rebuildq.json only as UTF-8 without BOM" and "A failed queue job's one-line reason can be an old parked row's error" (orchestrator, at landing)
```
Not queue writers, untouched: water_at, market_gaps, measure26.cmd, osm_why, drop_osm, geofabrik_up.ps1, pool_run,
moved_preview, sizes, drop_backups. drop_first_step.py and add_relax_jobs.py, which handoff-world.md still names,
are already gone from the folder.

## Landing steps (orchestrator)
1. Before landing: `rebuildq.py check` on master, saved.
2. `rebuildq.py pause`; land once the running job ends (the live runner holds the old module).
3. Convert the 48 string holds with the worker's one-off converter (in its scratch folder, deleted after): `until` =
   the T-ids the text names, else the job's own task; `why` = the old text. No judgement in it; the 20 holds that come
   out "hold over" and the 26 closed-task jobs are the orchestrator's review list (lift, re-hold, set task, or drop).
4. `rebuildq.py check`: no problem master's step-1 check lacked. Then `rebuildq.py run`.

## What the player will see
Nothing. This is world-data tooling; no game file, string or changelog item.

## Not asked for
- Should a hook refuse Edit and Write on notes/rebuildq.json, so even a hand edit can't happen? It is a permissions
  change, so hers; without it the invariant rests on the doc line and the gate.
- Should a hold over a task that closed lift itself, the way `after` does? Simpler, but it would start region runs
  with nobody reading the job first (her 12-15 rule), so the plan leaves it off.
- Left for a later task: `add` could fill locks/backup/writes for world_run commands (all 50 carry the same three,
  survey item 8).

## Edit time
None: tooling only. Each write runs problems() twice (resolves every unfinished world_run job's places from
world_plan.json), a second or two per command, never in the runner's loop.

## Derived state
None stored. "Hold over" and "task closed" are read from TASKS.md and asks.json at each status; done records stay
only in state.json, which already holds them.

## Production files
- trainworld/tools/rebuildq.py#change#change_state#problems#snapshot#taken_tasks#job_status#exec_job#release_fits#retry#log_reason#main
- trainworld/tools/tasks.py#wait_item#wait_items#open_work#finish
- trainworld/pipeline/world_run.py#run_cli#Run.tell_end#Run.short_row
- trainworld/pipeline/run_report.py#end_line
- trainworld/docs/orchestrator-world.md
- trainworld/tools/test_rebuildq.py, trainworld/tools/test_task_waits.py, trainworld/pipeline/test_run_done.py

## Tests (fixtures: tools/testroot.py roots as test_rebuildq.py uses them; test_task_waits.py's root with TASKS.md and a queue)
- A write that adds a problem (after naming an unknown id, a bad hold shape) is refused and the file is unchanged;
  a write onto a queue that already has an unrelated problem goes through.
- Two `hold` calls racing from two processes both land (the lock).
- A job ending done leaves the file; a job `after` it is ready and `check` passes.
- `until` hold: waits while its task is open, reads "hold over" once TASKS.md drops it, and does not start.
- A job whose task is closed waits; `tasks.py done` on a task with an unfinished job is refused naming it.
- log_reason returns a run's own end line when the log also lists an old parked row.
- Done command, each file on its own: `venv\Scripts\python.exe -m unittest` on test_rebuildq.py, test_task_waits.py,
  test_stalled.py, pipeline/test_run_done.py; then `node trainworld/checks/gates.mjs --change tooling`.

## Estimate and builder
About 75 min: t6629 (208 lines, rebuildq and run_report) took 72, t6681 60, t6600 (tasks.py waits) 15; this is
about 250 lines across the same files. Builder: Astra (GPT-6.3 via codex), as the last world-tooling landings.

VERDICT: simplest
