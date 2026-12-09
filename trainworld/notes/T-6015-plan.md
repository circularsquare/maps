# T-6015 plan: builders bound by the design, not the steps (her 12-09)

Source: the "fable freedom review" session (her sidebar tab "Investigating trainworld planning"), which read the rules, brief.py and ~30 tasks from 12-07 to 12-09. Her approval, relayed verbatim: "yeah, i agree with all of these. lets do it." (12-09, to the five changes below). Tooling freeze: her ask lifts it.

## Simplest model

No new tool or state: rewrite a few lines of `tools/brief.py` (the brief every builder gets), the planner brief, and one sentence of `docs/orchestrator.md`. What a builder is bound by moves from "the plan's steps" to "the plan's settled parts" (model, invariant, readers/owners, Deletes, what the player will see); the strict rule on named tests stays.

## What the player will see

Nothing. The orchestrator and Anita see briefs that open with what the task is for, and reports with one "Simpler than the plan" line.

## Changes (reword freely, keep the sense)

1. **Only the design is binding.** `tools/brief.py` `plan_lines()`, the approved-plan line, becomes:
   "Plan: trainworld/notes/T-x-plan.md is approved and newer than the task text. Its model and invariant, its readers and owners, its Deletes list and what the player will see are settled. Its steps and line numbers were written without a compiler: where the code disagrees with them, take the route that keeps the settled parts and say in your report what you changed and why. Stop and report when a settled part can't hold, or a test the plan names fails. Fix every gap its check lists (trainworld/notes/T-x-check.md)."
   `docs/orchestrator.md` "Diagnosis before rerun": "a worker's stop on an uncovered plan gap becomes a design round" reads as a stop on a settled part.
   Also find and soften the "build as written ... stop rather than build a fix of your own" wording that came with commit 71a552847 (grep brief.py and docs) so it agrees with this line.
2. **Unchanged, on purpose:** brief.py's "A test your plan names keeps the expected results the plan gives it", the Code written review and the close check. Don't loosen these.
3. **Smaller planner instructions** (`artifacts/trainworld/scratch/orchestrator/planner-brief.md`, and wherever else a planner is briefed: grep tools/ and docs/ for planner briefs). Item 2 "Steps, each naming the file and function" becomes: "The places that change, by file and function name. No literal code, no test bodies (say what each test must show), no line numbers as instructions (the readers table keeps file:line, since it is pasted from a search)." Add: "A stop rule names a test or compares with master's figure in the same run; no invented thresholds." Add: "under about 150 lines."
4. **The brief opens with purpose.** In `brief.py` `build()`, right after the Task line, 3-5 lines: the task's Context and Goal from TASKS.md (`task_block()` already reads the entry; the docstring's "pastes no task block" goes), what larger piece it is a step of (its line and what waits on it, e.g. tasks whose {after:} names it), and her words on the task itself. `her_word_lines()` today matches any line under "Her words" that names the id, which pulls in process chatter: keep only her quoted words (text inside quotation marks on those lines), or add a flag to pass them by hand.
5. **One more report line** in brief.py: "One line in your report: 'Simpler than the plan: no', or the simpler way you see (a different model, fewer files). Build the plan either way unless a settled part can't hold."

## Readers

- `tools/brief.py` is run by the orchestrators (both) and read by every builder brief; `tasks.py launch` prints nothing from it. Grep `brief.py` across trainworld/ and .claude/ for other callers and for tests of its output (e.g. a check that asserts brief lines) and update those.
- `docs/orchestrator.md` and `docs/orchestrator-ref.md` mention the plan line and planner brief: keep them in step (one copy per rule).

## Done

`venv\Scripts\python.exe trainworld/tools/brief.py T-5684 --kind sim --model gemini-4-neon-medium --tree x --port 6100 --ids none` prints a brief that opens with T-5684's Context and Goal and its place in the chain, has the new plan line and the new report line, and under ~45 lines. `node trainworld/checks/gates.mjs --change tooling`. About 40 min, Neon.
