# T-6602 plan: goals are marked achieved only with her yes; checks quote her words

Read-only plan against master 96bb5f960 (GOALS.md committed). Revised for her correction (12-14): "im saying that
closing *the goal* should only be done with my approval. closing meaning like marking it as achieved or something. and
like if a goal is open and there are no open tasks that help contribute to that goal we should be aware of that." Also
her OK (a-2026-12-14-78): plan and close checks get her original words and say what is still untrue. Orchestrator's
calls: no board chip; untagged open track tasks are listed.

## Plan check findings (Neon, notes/T-6602-check.md, PASS WITH FIXES; each checked against master)
1. Real, kept: board/build.py:100-107 `parse_tasks` puts any tag that isn't L or waits into `after`, so a `{goal:}`
   tag would show the task as waiting. The `else` becomes an explicit `after` branch.
2. Real, kept: GOALS.md joins twpaths.py:40 `BOOKKEEPING_FILES`, git_rm_guard.py:20 `PROTECTED_NAMES` and tree_guard.py.
3. Real, kept: Astra can't edit TASKS.md, CLAUDE.md or artifacts/trainworld/, or run tasks.py. Those steps are under
   "After landing". Tests run by file path.
4. Real, kept where it still applies: test_reports_asks.py:96 and :158 and recurring.py:106 build args without the new
   fields, so the code reads them with `getattr`. The goals reader returns {} when GOALS.md is missing.
5. Gone: the two-task finish dry run. Nothing refuses a task now.
6. Settled: "track tasks" are open P1-P3 tasks on `{area:track}` lines in LINES.md. They are listed, not failed.

## Simplest model and invariant
- **What closes is the goal, not tasks.** Tasks close as today. tasks.py done/close and agent-tree.mjs finish don't
  change.
- **Store once:**
  - Goals: trainworld/GOALS.md, her text, which no tool writes.
  - Which tasks serve a goal: the head-line tag `{goal:T5}` (a comma list allowed).
  - Which goals are achieved: the answer events in notes/asks-log.jsonl. Nothing else records it.
- **Ids are derived:** the section heading's first letter plus the list number (T5, L2, P1, D3). If two headings share
  a letter, the reader raises an error.
- **Invariant:** a goal is achieved only when an answer to an ask that names it says so:
  - `asks.py answer <ask> --note "<her words>" --yes T5` stores `goals_true: [{id, sentence}]`.
  - It refuses an id not in GOALS.md, and a goal the ask's title or text doesn't name.
  - A goal counts as achieved only while its sentence still matches. If she rewords or renumbers, the goal shows open
    again, which errs on the open side.
- **She is told when nothing serves a goal:** `tasks.py check` and `goals.py list` show every open goal that no open
  task serves.
- **Can't be typed up:** no flag or free text marks a goal. Only an answered ask that was put to her and names the
  goal does. An orchestrator could still record a yes she never gave, but only as a logged act with her quoted words.
- Nothing simpler fits: the tag is the only link from tasks to goals, and the asks log already holds her answers.

## Changes
- **tools/goals.py** (new, the one reader; it reads only, so workers may run it):
  - `read_goals(tw)` gives the id, section and sentence, or {} without the file.
  - `goal_ids(rest)` reads the tag.
  - `achieved(tw)` gives the id with its ask and note, from the asks log, sentence matched.
  - `serving(tw)` maps each goal id to its open tasks, from TASKS.md.
  - `main list` prints each goal: id, sentence, then "achieved (<ask>)" or its serving tasks or "served by no open task".
- **tools/tasks.py**
  - `plain_title`, `TAG_RUN`, `build_task`'s tag test and `cmd_check`'s findall: add `goal` beside L/waits/after.
    `left` then keeps the tag, and the archive line keeps it, since `finish` strips only waits and after.
  - `build_task`/`cmd_add`: `--serves T5[,L2]`, read with `getattr`. It refuses an unknown id.
  - `cmd_check`:
    - Problems (exit 1): a tag naming an unknown goal; a heading-letter clash.
    - Printed outside the exit status: open goals served by no open task; open P1-P3 tasks on `{area:track}` lines
      with no tag.
- **tools/asks.py** `cmd_answer`/`main`: `--yes <goal ids>`, as above, read with `getattr`.
- **tools/close_check.py**
  - `task_lines` adds the task's Context, where her quotes live.
  - `write_brief`, for each tagged goal: its sentence and the other open tasks serving it, with their Context and Goal.
  - Then one more line before the answer: "goal <id>: true" or "goal <id> still untrue: <what>; held by <T-x or
    nobody>".
  - `check` appends that line to the archive sentence it returns. It never refuses on it: the done or not-done line
    still judges only the task.
- **tools/brief.py** `purpose_lines`: "Serves goal T5: <sentence> Your report says what of T5 is still untrue after
  your change."
- **board/build.py** `TAG_RE` and `parse_tasks` (finding 1); **board/board.js** `stripTags`: add `goal`. No chip.
- **tools/ops/tree_guard.py** `DOCS`/`TREE`, **tools/twpaths.py** `BOOKKEEPING_FILES`, **tools/git_rm_guard.py**
  `PROTECTED_NAMES`: add GOALS.md.
- **docs/orchestrator/agents.md**: plan check question 6, as below.

## After landing (orchestrator, main tree)
- artifacts/trainworld/gemini/plan-check-generic.md, question 6:
  - "If the task's head line has `{goal:<id>}` (the section's first letter plus the number in trainworld/GOALS.md),
    read that sentence and the task's Context."
  - "Answer 'goal <id>: true after this plan' or 'goal <id> still untrue: <what>; held by <T-x or nobody>'."
- Tag the open tasks with the goals they serve, then run `tasks.py check`. The unserved goals it prints go to her.
- trainworld/CLAUDE.md, Tasks: "A task names the goals it serves (`--serves`). A goal is achieved only by her answer
  (`asks.py answer --yes <id>`)."
- notes/handoff.md: replace the "T-6602 makes tasks.py enforce it ..." line with that rule.

## Readers, from a search
- Tag regexes: tasks.py:111 `plain_title`, :798 `TAG_RUN`, :873 and :883 `build_task`, :1043 `finish` (unchanged),
  :1324 `cmd_check`. board/build.py:61 and :100-107, board/board.js:946. brief.py:83 strips every `{...}`.
  board/history.py:67 reads ids only.
- `tasks.cmd_add` callers: recurring.py:106. `asks.cmd_answer`: test_reports_asks.py:96 and :158.
- Asks log readers: asks.py:87 `asked_before` and board/actions.py:83, both `add` events only, so not affected.
- close_check's sentence: agent-tree.mjs:1473 keeps its last line for `done --close-check`, so the goal line must be
  part of that one returned line.
- The board watch's hourly look (board/watch.py `tick`) could print unserved goals, but that is a new due block and
  function, not one line. Left out: `check` runs at the end of every round.

## Deletes
- notes/handoff.md's hold-it-by-hand line (orchestrator).

## What the player will see
Nothing. Anita gets "is goal T5 now achieved?" asks with the sentence when an orchestrator thinks one is, and a list of
goals nothing serves. GOALS.md stays as she wrote it.

## Not asked for
1. Inserting a goal mid-section renumbers the ones after it, so tags point at the wrong goal until retagged. An old yes
   stops matching, which is safe. Should new goals go at the end of their section? I'd say yes.

## Edit time / derived state
No game code. Derived state: none. Ids, serving tasks and achieved goals are read each time.

## Tests (temp roots as in test_done_guard.py's fixtures; run by file path)
- test_goals.py (new):
  - Ids come from the sections; a letter clash raises.
  - `--yes` makes a goal achieved, and a changed sentence makes it open again.
  - `serving` finds tagged open tasks.
  - `list` shows an unserved goal.
- test_reports_asks.py: `--yes` refuses an unknown goal, or one the ask doesn't name, and stores the sentence.
- test_done_guard.py:
  - `left` and done keep the tag.
  - `check` fails on an unknown id.
  - `check` prints unserved goals and untagged track tasks with exit 0.
- test_close_check.py:
  - The brief has the sentence, the serving tasks' Context and the goal question.
  - A "still untrue ... held by nobody" line ends up in the returned sentence with exit 0.
- test_brief.py: a tagged task's brief has the goal line.
- Done command: `venv\Scripts\python.exe -m unittest trainworld/tools/test_goals.py trainworld/tools/test_reports_asks.py
  trainworld/tools/test_done_guard.py trainworld/tools/test_close_check.py trainworld/tools/test_brief.py`, then
  `node trainworld/checks/gates.mjs --change tooling`.

## Production files
- trainworld/tools/goals.py#*
- trainworld/tools/tasks.py#plain_title#TAG_RUN#build_task#cmd_add#cmd_check#main
- trainworld/tools/asks.py#cmd_answer#main
- trainworld/tools/close_check.py#task_lines#write_brief#check
- trainworld/tools/brief.py#purpose_lines
- trainworld/board/build.py#TAG_RE#parse_tasks
- trainworld/board/board.js#stripTags
- trainworld/tools/ops/tree_guard.py#DOCS#TREE
- trainworld/tools/twpaths.py#BOOKKEEPING_FILES
- trainworld/tools/git_rm_guard.py#PROTECTED_NAMES
- trainworld/tools/test_goals.py, trainworld/tools/test_reports_asks.py, trainworld/tools/test_done_guard.py, trainworld/tools/test_close_check.py, trainworld/tools/test_brief.py
- trainworld/docs/orchestrator/agents.md

## Estimate and builder
About 50 min, Astra: smaller than T-5851 (close_check.py and the finish options) now that nothing refuses a task.
Python and one line of JS, no game runs.

VERDICT: simplest
