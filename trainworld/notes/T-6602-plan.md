# T-6602 plan: goals close only with her yes; checks quote her words

Read-only plan against master 97da66d2a, revised after Neon's check (notes/T-6602-check.md) and her review of the goals
file. Her words 12-14 23:15: "its very important that they dont get closed again when they're not actually done. need
to explicitly confirm with me before closing any of these." Her OK the same night (a-2026-12-14-78): plan and close
checks get her original words and say what is still untrue. Orchestrator's calls: one yes per goal, asked at its last
open task; no board chip; `check` lists open track tasks with no goal tag.

## Plan check findings (Neon, PASS WITH FIXES; each checked against master)
1. Real: board/build.py:100-107 `parse_tasks` puts every tag that isn't L or waits into `after`, so a `{goal:}` tag
   would show the task as waiting. The `else` becomes an explicit `after` branch.
2. Real: GOALS.md also goes in twpaths.py:40 `BOOKKEEPING_FILES` (the worker runners read it) and git_rm_guard.py:20
   `PROTECTED_NAMES`, besides tree_guard.py.
3. Real: an Astra worker can't edit TASKS.md, CLAUDE.md (twpaths.py:40) or artifacts/trainworld/ (worker_allowlist.py
   JUNCTIONS), or run tasks.py (`REFUSED_SCRIPTS`). Those edits and `tasks.py check` move to "After landing". The tests
   run by file path, since tools/ has no `__init__.py`.
4. Real: test_reports_asks.py:96 and :158, recurring.py:106 and test_done_guard.py build their args without the new
   fields, so the new code reads them with `getattr` defaults. The goals reader returns nothing when GOALS.md is
   missing (temp-root tests).
5. Real: `finish --task T-1,T-2` dry-runs each task while the other is still open (agent-tree.mjs:1464-1475). If both
   are a goal's last holders, both dry runs pass and the second `done` fails after landing. Fix: `--closing`, below.
6. Settled: "track tasks" are open P1-P3 tasks on lines under `{area:track}` in LINES.md. The list is printed but
   doesn't fail `check`, because trams, buses and terrain tasks may serve no goal, and a forced tag would be a fake one.

## GOALS.md stays hers and light
The file is her text: four sections (Track, Lines and trains on the map, Performance, Demand and world data), each a
numbered list of one-sentence goals. No ids, task numbers, notes or quotes, and no tool ever writes it.
- **Id, derived:** the section heading's first letter plus the list number (T5, L2, P1, D3). If two headings start
  with the same letter, the reader raises an error and `check` reports it.
- **Her words, for the checks:** the goal's sentence (her own reviewed wording) plus the Context of each open task
  that holds it, which is where her quotes live.
- **Her yes and a goal's done state:** only in notes/asks-log.jsonl.
  - `asks.py answer <ask> --note "<her words>" --yes T5[,L2]` records `goals_true: [{id, sentence}]` on the answer.
  - It refuses an id that isn't in GOALS.md, and a goal the ask's title or text doesn't name.
  - A goal is done when some answer's `goals_true` has its id with today's sentence. If she rewords or renumbers the
    goals, the old yes no longer matches and a new yes is needed. That errs toward keeping a goal open.

## Simplest model and invariant
- **Store once:**
  - Goals: GOALS.md.
  - Which tasks hold a goal: the head-line tag `{goal:T5}` (a comma list allowed).
  - Her yes: the asks log.
  - Holders are read from the tags on each call. Nothing is copied.
- **Invariant:** a goal not done always has an open task tagged with it.
- **Gate:** `tasks.py done` and `close` refuse a tagged task that is a not-done goal's last open holder.
  - No flag can pass it: tasks.py finds the yes in the log itself.
  - The archive line quotes the ask id and her note.
  - So agent-tree.mjs needs no new option, only `--closing` in its dry run.
- **Why per goal:** a gate on every tagged task would leave finished partial tasks (T-6481 to T-6483 under T-6476)
  open with nothing in them, or ask her once per task. Closing a holder that isn't the last can't close the goal.
  Leaving a goal held by nothing, the 12-09 T-5401 pattern, is now refused, and `check` reports any unheld goal.
- **Can't be typed up:** the gate reads no free text (unlike launch's `--anita-ok`), only an answered ask put to her
  that names the goal. An orchestrator could still record a yes she never gave, but only as a logged act with her
  quoted words.

## Changes
- **tools/goals.py** (new, the one reader):
  - `read_goals(tw)` gives the id, sentence and section, or {} when the file is missing.
  - `goal_ids(rest)` reads the tag.
  - `holders(lines, gid, but)` lists the open tasks tagged with a goal, except those in `but`.
  - `done_by(tw, gid)` gives (ask id, note) or None.
- **tools/tasks.py**
  - `plain_title`, `TAG_RUN`, `build_task`'s tag test and `cmd_check`'s findall: add `goal` beside L/waits/after.
    `rewrite_open` then keeps the tag through `left`.
  - `build_task`/`cmd_add`: `--serves`, read with `getattr`. It refuses an unknown or done goal.
  - New `goal_refusal(r, a, lines)`, called in `finish` for done and close after the unfiled-ask refusal and before the
    dry-run return.
    - For each tagged id that isn't done and has no holders outside `a.id` and `--closing`, it refuses.
    - The message gives the goal's sentence and the `asks.py add` line to put it to her.
  - `finish`: the archive entry keeps `{goal:}` and adds `Her yes: <ask>, "<note>".` for a goal it closes.
  - `cmd_check`: a problem for a tag naming an unknown goal, an unheld goal that isn't done, and a heading-letter
    clash. A printed list, outside the exit status, of open P1-P3 tasks on `{area:track}` lines with no tag.
  - `main`: `--closing T-1,T-2` on done and close (other tasks closing in the same finish). Docstring updated.
- **tools/asks.py** `cmd_answer`/`main`: `--yes <goal ids>`, as above, read with `getattr`.
- **checks/agent-tree.mjs** `doneArgs`: in the dry run (tree given), pass `--closing` with all of the finish's `o.tasks`.
- **tools/close_check.py** `task_lines` and `write_brief`:
  - Add the task's Context to its lines.
  - For each goal id: its sentence, and the other open holders with their Context and Goal.
  - Then: "What of this goal is still untrue after this change, and does an open task listed here hold it? If part is
    untrue and none holds it, answer `not done: <that part>`." The answer format is unchanged.
- **tools/brief.py** `purpose_lines`: "Serves goal T5: <sentence> Your report says what of T5 is still untrue after
  your change."
- **board/build.py** `TAG_RE` and `parse_tasks` (finding 1); **board/board.js** `stripTags`: add `goal`. No chip.
- **tools/ops/tree_guard.py** `DOCS`/`TREE`, **tools/twpaths.py** `BOOKKEEPING_FILES`, **tools/git_rm_guard.py**
  `PROTECTED_NAMES`: add GOALS.md.
- **docs/orchestrator/agents.md**: plan check question 6, as below.

## After landing (orchestrator, main tree)
- artifacts/trainworld/gemini/plan-check-generic.md, question 6: "If the task's head line has `{goal:<id>}`, the id is
  the section's first letter plus the number in trainworld/GOALS.md. Read that sentence and the task's Context.
  Answer 'goal <id>: true after this plan' or 'goal <id> still untrue: <what>; held by <T-x or nobody>'."
- Tag the open tasks with the goals they serve (TASKS.md head lines, after `{L:}`). Then run `tasks.py check`.
- trainworld/CLAUDE.md Tasks: one sentence ("a task names its goal with --serves; the last holder closes only after her
  `asks.py answer --yes`"). Cut notes/handoff.md's "until it lands, every orchestrator holds it by hand".

## Readers, from a search
- Tag regexes: tasks.py:111 `plain_title`, :798 `TAG_RUN`, :873 and :883 `build_task`, :1043 `finish`, :1324
  `cmd_check`. board/build.py:61 and :100-107, board/board.js:946. brief.py:83 strips every `{...}`; board/history.py:67
  reads ids only.
- done/close: agent-tree.mjs:1390 `doneArgs` (dry run :1469, to-do line :1645). The orchestrator also runs them directly.
- `tasks.cmd_add` callers: recurring.py:106. `asks.cmd_answer`: test_reports_asks.py:96 and :158.
- Asks log readers: asks.py:87 `asked_before` and board/actions.py:83, both `add` events only, so not affected.
- ARCHIVE.md is written only by tasks.py `finish` (guarded by tree_guard.py:28 and the worker prompts). A manual edit
  bypasses the gate, but `check` then shows the goal unheld.

## Deletes
- The old GOALS.md text (its preamble and closing note) goes when the orchestrator puts in her new file, before launch.
- notes/handoff.md's hold-it-by-hand line (orchestrator, after landing).

## What the player will see
Nothing. Anita gets one kind of ask, "is goal T5 now true?", with the sentence, once per goal, when its last open task
is ready to close. GOALS.md stays as she wrote it.

## Not asked for
1. Renumbering: inserting a goal mid-section shifts the ids after it, so tags point at the wrong goal until retagged.
   The old yes stops matching (safe), but tags don't. Should new goals go at the end of their section? I'd say yes.

## Edit time / derived state
No game code. Derived state: none. Ids and holders are read each time, and done state is a lookup in the asks log.

## Tests (temp roots as in test_done_guard.py's fixtures; run by file path)
- test_done_guard.py:
  - The last T5 holder's done and close are refused (dry run too), and the message has the asks.py line.
  - With a second holder it passes.
  - `--closing` with both last holders is refused.
  - With an answer `--yes T5` it passes, and the archive line quotes the note and keeps the tag.
  - Still refused when the yes names another goal, or the sentence changed since.
  - `left` keeps the tag. `check` flags an unknown id, an unheld open goal and a letter clash, and lists untagged
    track tasks without failing.
- test_reports_asks.py: `--yes` refuses an unknown goal, or one the ask doesn't name, and records the sentence.
- test_close_check.py: the brief has the sentence, the holders' Context and the still-untrue question.
- test_brief.py: a tagged task's brief has the goal line.
- Done command: `venv\Scripts\python.exe -m unittest trainworld/tools/test_done_guard.py trainworld/tools/test_reports_asks.py
  trainworld/tools/test_close_check.py trainworld/tools/test_brief.py`, then `node trainworld/checks/gates.mjs --change tooling`.

## Production files
- trainworld/tools/goals.py#*
- trainworld/tools/tasks.py#plain_title#TAG_RUN#build_task#cmd_add#goal_refusal#finish#cmd_check#main
- trainworld/tools/asks.py#cmd_answer#main
- trainworld/checks/agent-tree.mjs#doneArgs
- trainworld/tools/close_check.py#task_lines#write_brief
- trainworld/tools/brief.py#purpose_lines
- trainworld/board/build.py#TAG_RE#parse_tasks
- trainworld/board/board.js#stripTags
- trainworld/tools/ops/tree_guard.py#DOCS#TREE
- trainworld/tools/twpaths.py#BOOKKEEPING_FILES
- trainworld/tools/git_rm_guard.py#PROTECTED_NAMES
- trainworld/tools/test_done_guard.py, trainworld/tools/test_reports_asks.py, trainworld/tools/test_close_check.py, trainworld/tools/test_brief.py
- trainworld/docs/orchestrator/agents.md

## Estimate and builder
About 70 min, Astra. Like T-6586 (tooling across Python modules and a runner, about 80 min launch to landing) and
T-5851 (close_check.py plus finish). Python and mjs only, no game runs.

VERDICT: simplest
