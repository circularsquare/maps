# T-6643 plan: answers to a worker's question land on its plan

Written 12-15 against master a94a60e42 by p6643 (Opus planner). Nothing here was run.

## Simplest model and invariant
- **Invariant: every answer the orchestrator gives to a waiting worker question is at the top of that task's plan on master, committed, the moment `say` returns.**
- There is exactly one place an answer passes: `worker_messages.say_cmd`, shared by `gemini_agent.py say`, `codex_agent.py say`
  and `claude_agent.py say` (gemini_agent.py:1020, codex_agent.py:547, claude_agent.py:641). It already knows the run
  (`state.json`: `task`, `questions`) and whether a question is waiting (`_waiting_question`, worker_messages.py:181). So the say
  writes the line itself, in the orchestrator's own process, on master. No hook, no second copy, no reconciliation at landing.
- The plan path the close check reads (`notes/<id>-plan.md`, close_check.py:150-156) gets one owner, `tasks.plan_path`, which
  both the writer and the close check call, so the writer can never put the line where the reader does not look.
- Nothing simpler works: the close check must read master (a tree is not rebased mid-build), and the only process that sees both
  the answer and master is the say.

## What changes for the orchestrator and workers
- **Orchestrator:** answering a `[question, automatic]` with `say` now also prints `plan: committed <hash> notes/T-x-plan.md`
  (or why not). No more hand edits of the plan for answers. Calls made from reviews or close checks still go on the plan by hand.
- **Workers:** nothing changes. `question.py` and the reply they get are the same.

## Changes
- **tools/tasks.py**
  - New `plan_path(r, tid)`: `<root>/notes/<tid>-plan.md`, the file the close check reads.
  - New `add_plan_call(r, tid, line)`: inserts `line` and a blank line under the plan's first line when that is a `#` heading
    (after the blank line that follows it), else at the very top; creates the file with a `# <tid> plan` heading when missing
    (a `--trivial` launch has none). Newest call first, as the hand-written ones are (T-5877-plan.md, T-6121-plan.md).
    Then commits only that file in the main repo: `git add` when untracked, then `git commit -m "<tid>: mid-build call from
    <worker>'s question <n>." -- <that path>` (pathspec commit: other staged or dirty files stay as they are), with the same
    6-try wait on `index.lock` as run_commit.py `_commit_pipeline`. Not on master (`rev-parse --abbrev-ref HEAD`): write, don't
    commit, and say so. Returns one line for the say to print. Never raises; a failed commit leaves the line written and says
    `commit it by hand`.
- **tools/close_check.py `write_brief`**: `plan_names` starts from `tasks.plan_path` instead of its own f-string.
- **tools/worker_messages.py `say_cmd`**: in the `_waiting_question(r)` branch, after the message is appended, for each id in
  `r["task"]` (comma list; none: print `no task on this run: the answer is on no plan`), call `tasks.add_plan_call` with
  `**Call made mid-build, <MM-DD HH:MM> (orchestrator, answering <name>'s question <n>):** <answer> Question: "<question text,
  first question.TEXT_MAX characters>"`. The question text comes from `<run dir>/question.json`; `n` from `r["questions"][-1]`.
  The wording matches the phrase the close check's brief uses ("Calls made mid-build", close_check.py:205, :213), which is
  what the brief's "Settled <date> mid-build" line asks for in the form the plans already use.
- **docs/orchestrator/agents.md**: "A call made mid-build" (line 27): an answer to a worker's question gets there by itself
  (`say`); other calls go there by hand. "A worker's question" (line 90): one clause, the answer lands on the plan.
- **tools/question.py** docstring: one clause, the answer is also put at the top of the task's plan on master.

## Readers, from a search
- **The plan path:** close_check.py:150 `plan_names`, :154-156 `plan_files`, :205 and :213 (the brief's wording); tasks.py:401
  `PLAN_NAMES`, :413 `plan_files`, :426 `plan_problem`, :435 `uncommitted_plan_error` (launch refuses an uncommitted plan, so
  the commit matters), :501 `plan_texts`; brief.py:264-270 `plan_lines`. Owner after: `tasks.plan_path` (the close check and
  the writer); `plan_files` keeps the wider set (-check.md, -design*, "Plan:") for launch and brief, unchanged.
- **say:** worker_messages.py:290 `say_cmd`; callers gemini_agent.py:1020, codex_agent.py:547-548, claude_agent.py:641-642.
  Tests: test_worker_messages.py:43-77, test_gemini_agent.py:312-353, :559-572, test_claude_agent.py:328-354. Their run states
  carry no `task`, so they take the "no task" branch and touch no repo.
- **The waiting question:** worker_messages.py:181 `_waiting_question`, :207 `pump_question` (writes reply.json from
  messages.jsonl; unchanged).

## Deletes
- The by-hand step for answers in docs/orchestrator/agents.md line 27 (folded into the say).
- close_check.py's own copy of the plan file name (now `tasks.plan_path`).

## What the player will see
Nothing. This is orchestrator tooling.

## Not asked for
- Idea: an answer given after the worker gave up waiting (`resume <name> --note "..."` on a run whose question timed out) could
  land on the plan the same way. Want that too?

## Edit time and derived state
- Edit time: not game code; no effect.
- Derived state: none. The plan file on master is the one record; the say writes it once.

## Production files (for --files)
- trainworld/tools/worker_messages.py
- trainworld/tools/tasks.py
- trainworld/tools/close_check.py
- trainworld/tools/test_worker_messages.py
- trainworld/tools/question.py
- trainworld/docs/orchestrator/agents.md

(.py files are plain paths: overlap.mjs reads `#fn` only on .rs/.ts/.tsx/.mjs/.js. Functions: worker_messages.py `say_cmd`;
tasks.py new `plan_path`, `add_plan_call`; close_check.py `write_brief`.)

## Done command and tests
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_worker_messages.py trainworld/tools/test_close_check.py trainworld/tools/test_gemini_agent.py trainworld/tools/test_claude_agent.py trainworld/tools/test_brief.py`
- `node trainworld/checks/gates.mjs --change tooling`
- One new test in test_worker_messages.py, on a root from `testroot.make(self)` with `git init` and a committed
  `trainworld/notes/T-1-plan.md` ("# Plan\n\nbody\n") plus one other dirty file (fixture shape: test_close_check.py:55-75,
  which inits a repo the same way). State has `task: "T-1"`, a waiting question. It must show: after `say`, the plan's third
  line is the call with the answer and the question text; HEAD's commit changed only the plan; the other file is still dirty.
  Second case: no plan file: it is created with the heading and committed. A say with no waiting question writes nothing.
- All allowed for an Astra worker (`python -m unittest`, gates.mjs).

## Estimate and builder
- About 60 lines plus one test. Similar: Astra tooling runs on the checks line took 8-15 min (agent-tokens.jsonl, T-6262
  7.6 min, T-6470 12.1 min, T-6466 6.9 + 14.8 min). **About 20 minutes, Astra.**

VERDICT: simplest

**Settled 12-15 (orchestrator 11):** answers given through `resume --note` land on the plan too, through the same function.
