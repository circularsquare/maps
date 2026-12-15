# T-6679 plan: the watch names only what can start or land now

**Call made mid-build, 12-15 16:53 (orchestrator, answering t6679's question 1):** Yes. Your reading is right: a filed ask without an after tag doesn't hold a landing. Fix only the test setup so tree 8's ask really stays unfiled (mock file_asks for it), keep every expectation and watch guard as they are, rerun the seven planned files and report. Question: "T-6679 tree 8 is actually filed. reports.Box.add calls Box.write which calls file_asks at reports.py:127 before saving. watch.py:277 already calls unfiled_refusal on that report, just like done, so rejecting this filed question would change the settled rule. May I fix only the test setup by mocking file_asks for tree 8 so it genuinely remains unfiled, keeping every expectation and watch guard intact? I recommend that over changing watch.py to block filed asks without an after tag."

Written 12-15 against master bd8e316ac, read-only. Revised after Neon's check (notes/T-6679-check.md, pass with fixes): every
caller found by search is listed, `idle_line` / `upnext_line` keep their `str | None` type, the `files or []` and LandTest
fixture details are in, and the commit-then-launch hint is added (the orchestrator's call). Folds in her 12-15 addition (via the orchestrator): "i want the watch to relax on
redundant useless alerts but i do want orchestrators to be nagged a decent amount ... you can really handle a lot more."

## What went wrong, from the code
- `board/watch.py#land_lines` calls a tree ready when its latest runner run (claude/gemini/codex agents only) is `done` with an
  unread report. It never asks what `agent-tree.mjs finish` asks: a builder (b6675's bench) or a readonly run is invisible to it,
  a resumed run drops the tree only while it runs, and a `Fate: left` report (t6672) or a task waiting on her counts as ready.
- It keeps `told` as the last line only and clears it whenever fewer than 2 trees are ready. Each time a tree drops out
  (resumed, benched, landing) and comes back, the same round is sent again. `with_work` keeps every tree when overlap.mjs can't run,
  so a failed check also changes the line.
- `next_launch` names the top of Up next without asking launch; launch then refuses it on overlap (`tasks.py#overlap_refusal`).
- `last_idle` compares the whole idle text, which carries "N of M cores free", so the line goes out again whenever cores move.

## Simplest model and invariant
**Invariant: every watch line is built from the verdicts of the command it names, and is sent again only when the set of things
it names changes (or, for the idle nag, on the hour).** No second copy of any check; the watch calls the same functions.

- **Ready to land** (a tree in `land together`): all of
  1. no live worker or builder in it: `run_history.busy_trees(root)`, the function `finish`'s `busyRefusal` reads through
     `tools/ops/live_trees.py`;
  2. its latest runner run is `done` with an unread report that is not "Code written" (as today);
  3. each of its tasks passes the `done --dry-run` guards `finish` runs first: `tasks.open_work(r, tid, tree=dir)` is empty
     (Fate line, not-done headings) and `reports.unfiled_refusal(root, [rec])` is empty;
  4. none of its tasks waits: `tasks.blocker(tid, tail, tasks.ends_of(r, []))` is None. That is the `{waits:Anita}` /
     `{after: task, ask or release}` rule Up next and launch already read, and docs/orchestrator/agents.md already calls `{after:}`
     a landing gate. To hold a tree for her answer, the orchestrator tags the task `{after:a-...}` as it would any wait;
  5. `overlap.mjs work` says it holds work. When the check can't run, the look sends nothing and `told` is left alone.
  No landing.lock (kept as today).
- **Told, land:** a set of `tree:report-id` pairs. A round is sent when 2+ trees are ready and at least one pair is not in `told`;
  then `told` = pairs of trees whose folder still exists, plus the round's. A tree leaving and coming back with the same report
  is not news; a new report is.
- **Startable** (the idle nag's `start`): the first task in chain_first order (Up next, then planned leads, as today) for which
  the new `tasks.launch_refusal(r, [tid], tree, files)` is empty, with `files` from `brief.production_files` (the same block the
  launch line is built from; it returns None with no "Production files" heading, so pass `files or []`). Refused tasks are not
  named, with one exception (the orchestrator's call, 12-15; Anita not yet asked): when the only refusal is the uncommitted plan,
  the nag says "commit <plan paths>, then: tasks.py launch ..." for that task.
- **Plannable**: the existing `refill_line` "plan needed" list (`plan_problem` set, ready or next behind a running stage). A planner
  is never blocked by overlap or a waiting tree, so these are always startable work.
- **Idle nag** (fewer than TARGET_AGENTS): names start, plannable, Up next adds and (landing 2) owed jobs. If it names nothing,
  it is not sent. Its dedupe key is the named ids, not the text (cores free stays in the text). Hourly repeat stays (her addition:
  "nagged a decent amount"), plus at once when the key changes. `idle_line()` and `upnext_line()` keep returning `str | None`
  (readers: `main`, test_watch.py, test_upnext_short.py, test_running_now.py); `tick` takes the key from the line itself with one
  helper, `named(line)`: the sorted task ids and commit hashes in it. No return type changes.
- **Up next line:** sent only when it names a task to add or plan; the bare "Up next has N startable (keep 3)" goes. Hourly as today.
- Why nothing simpler works: dedupe alone (no readiness) would still name t6672 and b6675's tree once per change, and the
  orchestrator learns to skip the line; readiness alone keeps the repeat on every flap.

Track rules: none touched; 0 rows added, 0 removed.

## Landings (split by size)
1. **T-6679**: everything above. About 70 min.
2. **New task, after T-6679 (to file): owed orchestrator jobs in the idle nag.** No ledger says a figure diff is owed today, so it
   stores two facts once, each by its one writer: `agent-tree.mjs#finishRound` adds `sim: true` to the landing row when the tree
   changed sim/ (it already computes `s.sim`); `agent_cargo.py figures`, run in the main tree outside a worker run, appends
   `{t, commit}` to notes/figure-diffs.jsonl on success. Owed = landing rows with `sim` newer than the newest figure-diffs row
   (old rows have no `sim`, so no backlog). `watch.owed_jobs` reads both and the nag adds "owed: NYC figure diff for <commits>
   (landing.md)". About 30 min. If her other owed jobs get a ledger later, they join the same function.

## Changes, landing 1
- **tools/tasks.py**
  - New `launch_refusal(r, ids, tree, files, readonly=None, trivial=None)`: the refusal half of `cmd_launch` that depends on the
    world, not on arguments: `wait_problems`, `plan_problem`, `uncommitted_plan_error`, `overlap_refusal`, under the same
    conditions as today (plan and commit only for a writing launch with a tree and no --trivial; overlap only with a tree and not
    readonly). Returns a list of (check, message) in that order, check one of "wait", "plan", "commit", "overlap"; [] passes.
    `cmd_launch` prints the first message (same text as today) and returns 2. The retry gate and MAX_AGENTS stay in `cmd_launch`
    (an argument answers the first; the idle nag only runs below the target). One order change: the retry gate now runs after
    the overlap check, so a launch failing both prints the overlap refusal first; no test found expects the other order.
  - The watch reads the list: [] is startable; exactly [("commit", ...)] is "commit the plan, then launch".
- **board/watch.py**
  - `land_lines`: readiness 1-5 above; per-pair `told`; drops the clear on fewer than 2.
  - `with_work`: returns None when overlap.mjs can't run; `land_lines` then returns [] and leaves `told`.
  - `next_launch`: walks the pool, returns the first task `launch_refusal` passes (or whose only refusal is "commit"); None
    when none does (no "Up next is empty").
  - `idle_line`: None when it names nothing (no start, plan, add or owed); `upnext_line`: None unless it names an add or a plan.
    Both still return `str | None`.
  - `refill_line`: signature unchanged; it returns "" instead of the bare "Up next has N startable (keep N)" when it names no task.
  - New `named(line)`; `tick` stores `named(l)` in `last_idle` / `last_upnext` and compares that; hourly re-arm unchanged.
  - `main`: unchanged (the `idle` and `upnext` commands still print a string or "busy"/"ok").
  - Module docstring: the land, idle and upnext rows.
- **tests**, each showing one claim:
  - test_watch.py `test_finished_unread_trees_...` rewritten: a builder state in the tree (claude/builders) keeps it out; a report
    ending `Fate: left: x` keeps it out; a task tagged `{after:a-...}` with that ask open keeps it out; the same pairs after a tree
    drops and returns send nothing; a new report id for one tree sends the round again; overlap unable to run sends nothing.
    Fixture: the rewritten test writes TASKS.md with an open head for each `T-<tree>` (for `tasks.ends_of` -> `open_heads`) and
    passes `task=f"T-{tree}"` to `box.add(...)` (for `tasks.newest_report`), besides the state's `task`.
  - IdleTest: with `tasks.overlap_refusal` mocked to refuse T-5875, the start names the next task; with every candidate refused
    and nothing to plan, `idle_line()` is None; with `uncommitted_plan_error` mocked to name the plan, the line says to commit it,
    then launch. The idle tests in test_watch.py IdleTest and test_upnext_short.py `test_watch_idle_below_target_only` mock
    `tasks.overlap_refusal` to "" (as test_brief.py:261) and `brief.production_files` to `(None, [])`, so no node runs.
    test_running_now.py `test_display_only_watch_count_and_overlap_unchanged` (:179) keeps the real calls (it builds a git repo
    and already runs overlap.mjs); its claim, the same idle answer with and without display-only rows, must still hold, and its
    expected text changes only if the new rule names different work.
  - A tick test beside `test_dropped_idle_send_...` (:284): an idle line whose cores figure changes but names the same tasks is
    not resent within the hour; one naming a new task is sent at once; the hourly repeat still fires. The existing tick tests
    mock lines with no task ids (`named` gives an empty key), so their send-once and hourly expectations stay as they are.
  - The cmd_launch tests in test_overlap.py, test_run_history.py, test_task_waits.py, test_upnext_short.py, test_brief.py pass
    unchanged (they prove the extract kept the messages).
- **docs**: docs/orchestrator.md "Board inbox" (what a watch line now promises, one sentence); docs/orchestrator/landing.md
  "The watch's land together line names ..." -> trees finish would take now, each round once per new report.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `tick` (runs every look) | serve.py:721 (runs `watch.py tick` every minute); watch.py:531; test_watch.py:255, :277, :295, :302, :325, :330, :335, :339, :345, :348 | watch.py |
| `land_lines` | watch.py:491 (tick); test_watch.py:100, :105, :109, :113, :115; mocked at test_watch.py:249, :271, :289, :317 | watch.py |
| `with_work` | watch.py:254; test_watch.py:108, :117 | watch.py |
| `next_launch` | watch.py:95 | watch.py |
| `refill_line` (return text for no names) | watch.py:96, :105; test_upnext_short.py:78, :87, :90 | watch.py |
| `refill_candidates`, `after_running` (unchanged) | watch.py:94, :136, :139 | watch.py |
| `idle_line` (still `str \| None`) | watch.py:503, :533; test_watch.py:142, :153, :178, :199; mocked at :253, :275, :293, :321; test_running_now.py:206; test_upnext_short.py:59, :66 | watch.py |
| `upnext_line` (still `str \| None`) | watch.py:504, :535; test_watch.py:200, :204; mocked at :254, :276, :294, :322 | watch.py |
| watch-state.json `told.land`, `last_idle`, `last_upnext` | watch.py:491-514; test_watch.py:262-264, :297-298, :304-305, :326; handoff.py:486 reads only `at` | watch.py |
| `cmd_launch` (refusals move to `launch_refusal`) | tasks.py:1654; test_running_now.py:261, :292; test_brief.py:262; test_overlap.py:89, :259; test_run_history.py:258, :270, :308, :326, :328, :338, :350, :405, :474, :482, :570, :591; test_task_waits.py:122; test_upnext_short.py:142 | tasks.py |
| `overlap_refusal` (called by `launch_refusal`; mocked) | tasks.py:793; test_brief.py:261; test_run_history.py:307; test_upnext_short.py:141 | tasks.py |
| reused unchanged | `run_history.busy_trees` run_history.py:284 (live_trees.py:24); `tasks.open_work` tasks.py:1136 (:1172); `reports.unfiled_refusal` reports.py:343 (tasks.py:1188, reports.py:690); `tasks.blocker` tasks.py:299 (:392); `brief.production_files` brief.py:441 (:469) | their files |
| landing 2: landings.jsonl rows (new `sim` key, additive) | agent-tree.mjs:1599 writer; run_history.py:378, :400; landings.mjs:14; test_run_history.py; test_upnext_short.py:96 | agent-tree.mjs |

## Deletes
- watch.py `land_lines`: `told.clear()` on a shrinking set, and the one-line `told` of whole round texts.
- watch.py `with_work`: the keep-everything fallback when overlap.mjs can't run.
- watch.py `next_launch`: the "Up next is empty" line; `refill_line`'s bare "Up next has N startable (keep N)" with no names.
- watch.py `tick`: whole-text comparison of the idle and Up next lines (replaced by the key).
- tasks.py `cmd_launch`: its inline refusal sequence (moved, not copied, into `launch_refusal`).
- test_watch.py: the assertion that `told` is emptied when a tree runs again (:115).

## What the player will see
Nothing. Orchestrators get fewer, truer watch lines: a land round once per new report, a start only launch accepts, and an
hourly nag while agents are below target that always names something to start, plan or (landing 2) run.

## Not asked for
- None left. The "commit the plan, then launch" hint was a question here; the orchestrator decided it in (12-15), and Anita can
  still say no.

## Edit time and derived state
- No game code; no edit-time cost. The idle look now spawns overlap.mjs `declare` and `launch` per candidate until one passes
  (Up next plus planned leads, a handful, every 5 minutes under the target): seconds of node per look, off the game's path.
- Derived state: `told.land` pairs and the idle/upnext keys in watch-state.json, all rebuilt from files each look; a lost file
  means one repeat at most. Landing 2 stores two facts once (landing row `sim`, figure-diffs row); owed is derived from them.

## Production files (for --files)
```
trainworld/board/watch.py#land_lines#with_work#next_launch#idle_line#upnext_line#refill_line#named#tick
trainworld/tools/tasks.py#cmd_launch#launch_refusal
trainworld/board/test_watch.py#*
trainworld/tools/test_upnext_short.py#*
trainworld/board/test_running_now.py#*
trainworld/docs/orchestrator.md
trainworld/docs/orchestrator/landing.md
```
Landing 2 (its own task): `trainworld/checks/agent-tree.mjs#finishRound`, `trainworld/tools/agent_cargo.py#main#record_figures`,
`trainworld/board/watch.py#owed_jobs#idle_line`, `trainworld/board/test_watch.py#*`, `trainworld/tools/test_agent_cargo.py#*`,
`trainworld/docs/orchestrator/landing.md`.

## Done command and tests
- `venv/Scripts/python.exe -m pytest trainworld/board/test_watch.py trainworld/board/test_running_now.py trainworld/tools/test_overlap.py trainworld/tools/test_run_history.py trainworld/tools/test_task_waits.py trainworld/tools/test_upnext_short.py trainworld/tools/test_brief.py`
- `node trainworld/checks/gates.mjs --change tooling`
- Fixtures: `testroot.make` and the `run(...)` state writer in test_watch.py `test_finished_unread_trees_...`; a builder state as
  test_run_history.py :635-682 writes one; the overlap mock as test_brief.py:261. Never runs the watch, serve.py or a real tick.
- Landing 2 adds `node --test trainworld/checks/landings.test.mjs` and test_agent_cargo.py.
- Budget: tooling, no game runs, no benchmarks.

## Estimate and builder
- Similar finished work: T-5841 (land line `with_work`), T-6109 (upnext line and its tick tests), T-6086 (launch refusal and the
  watch's files) were single short tooling runs. Landing 1 is about 120 changed lines over watch.py, tasks.py and test_watch.py:
  **about 70 min**. Landing 2: **about 30 min**.
- Builder: Astra (`codex_agent.py`, tooling). Check overlap.mjs for open trees on watch.py and tasks.py at launch.

VERDICT: simplest
