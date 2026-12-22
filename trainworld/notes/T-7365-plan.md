# T-7365 plan: one command reviews a finished tree

**Call made mid-build, 12-21 14:08 (orchestrator, to t7365):** One addition from the handoff, settled 12-21: sim work is refused its closing full suite until it has had its Code written review, because the third run of t7227 skipped that. Put it in the same place that already knows whether a review is due, not in a second check. Also bring .agents/skills/orchestrate-trainworld/SKILL.md lines 26 to 33 in line with the one command. Until now I used artifacts/trainworld/scratch/orchestrator/review.sh, which runs the diff, both Helium reads and the main review in one go: your command replaces it.

**Call made mid-build, 12-21 14:10 (orchestrator, answering t7365's question 1):** Agreed on both. SKILL text in notes/T-7365.md, I apply it on master. For the suite: gate only an explicit test --full, only in a tree with sim changes whose task is due a Code written review by the one rule the review command already uses, so a task that needs no review is never refused. Any finished verdict since that launch opens it, FIX included. Trees already running when this lands must not be caught: no review on record for a launch older than the landing means allowed. The refusal says in one line what to do: report Code written and stop. Master and filtered tests stay as they are. Question: "The .agents skill is absent from the sparse worktree and .agents is read-only. I propose putting the exact SKILL replacement in notes/T-7365.md for you to apply on master, leaving the hook unchanged per plan. For sim full suite I propose gating explicit test --full on changed sim trees with builder launches, accepting a completed code-written verdict since launch including FIX for the closing run, leaving master and filtered tests alone. Agree or different scope/evidence?"

**Call made mid-build, 12-21 14:14 (orchestrator, answering t7365's question 2):** Neither: no second record and no worker access to the ledger. The runner already sits outside the worker, on the main tree, where it can read the launches and the verdict files. So let it answer the question once, at start and at each resume, and hand the worker the answer in its environment (one variable, set only when a review is due and none is on record for this launch). agent_cargo.py test --full refuses only when that variable is set. A worker stops at Code written and comes back through resume, so the answer is never stale. Runs already going have no variable and are never refused, which covers the old ones without a marker. If the Claude builder path cannot carry a variable, leave it ungated and say so in your report. If you see something this breaks, tell me before building it. Question: "twpaths.main() refuses worker processes, and notes/launches.jsonl lives there. To support grandfathering without worker access to master notes I propose publishing a small per-tree launch record under artifacts/trainworld/review at record_launch for task builders only (tree, task ids, launch time), in place of a new flag on launches.jsonl. The review command and suite use that record plus actual verdict files. Alternatively allow a narrow read-only shared launch ledger accessor in twpaths.py and a marker on new builder launch rows. Which do you prefer?"

**Call made mid-build, 12-21 14:19 (orchestrator, answering t7365's question 3):** Yes to all three. The variable means a review is still pending if sim changed, and --full looks at the changed files. Any finished review since the launch opens the suite, whatever its verdict or stage: PASS, FIX, PLAN CHANGE that I settle by hand, or a final review. A review that did not finish (no verdict line) does not. The gate only stops the suite being spent before anyone has read the code, so it needs nothing finer. If a similar detail comes up, pick the more permissive reading and name it in your report. Question: "All four paths share worker_env. A fresh launch can acquire sim edits later, so the variable means review pending if sim changes, and explicit --full checks changed files. For a PLAN CHANGE that you settle by hand, the answer may end VERDICT: FIX 1 PLAN CHANGE: ... which cannot auto-send. Should that count as finished for the suite on manual resume? I would count a PLAN CHANGE with a terminal PASS or numbered FIX for the suite only, so you can settle it and resume. Also count a valid final review since launch for the suite if a worker skipped Code written, or require Code written specifically?"

**Smaller than the task's title.** It covers the report up to "ready to land". Landing stays `agent-tree.mjs finish`, which is already one command (close check, tests, landing, reports marked read, archive). Folding it in would save one short line and cost three things: the sentence, outcome and change kind still have to be written by someone who read the report; a pass would land before the screenshot and text reviews; and simulation trees are held to land in groups until 12-24 (T-7324). The task's Goal, one command per stage, still holds: this one, then `finish`.

No track rules, no player-visible change, no goal touched.

## The command
`venv\Scripts\python.exe trainworld/tools/close_check.py T-7348 --review`, run in the background; it ends when there is something to act on.

It goes in `close_check.py`, which already saves a tree's diff against where it branched, knows who built it, runs the three reviewers and finds the "Code written" review later. A new file would copy all four.

**Invariant:** one diff is saved for a review, under the name the close check looks for, and everything sent to the worker comes from that review's file.

Two faults this removes, both on master now:
- Diffs saved by hand are named `t7334-code.patch`, `t7341.diff`, `t7348-code.diff`. `code_written_info` looks for `diff-<tree>-*.patch` or `<tree>-diff*.patch`, so when the worker made no commit the close check doesn't know what the review read.
- `claude_audit.py --tree` saves `git diff HEAD`, which leaves out whatever the tree has already committed (a rebase commits the worker's changes).

## What it does, in order
1. **Refuses before spending anything**, with the one thing to fix: no such tree, its worker is running (`run_history.busy_trees`), no builder's report, an Ask Anita line not filed (`reports.unfiled_refusal`), or a final report whose task isn't done by `tasks.open_work` (with `--hold` it is reviewed anyway, for a landing with `--left`).
2. **Says when no review is due**, exit 0: nothing changed under `sim/`, `app/` or `pipeline/`, new uncommitted files included, or the task already had its "Code written" review and this is the final report. `--ask` forces one.
3. **Saves the diff** to `artifacts/trainworld/gemini/diff-<tree>-<time>.patch`. It leaves out only the game files copied in unedited (`claude_audit.copied_unedited_game_json`), so a deliberate edit to one is reviewed. New files are listed by name, as the close check does.
4. **Simulation changes on a "Code written" report: the two Helium reads**, at once. The main reviewer gets both files and judges each finding (settled 12-21; the docs had the builder fix them first, a worker run more). A failed read is one line in the output; the review goes on.
5. **The review**, by `worker_models.checker(<builder's model>)`: Opus on Neon and Helium builds, Neon on the rest. The brief is fixed text: the task, plan and notes paths, the plan's readers list, the paragraph now quoted in landing.md, and the last line `VERDICT: PASS` or `VERDICT: FIX <numbers>`. `--ask "<question>"` adds the task's own questions. The answer goes to a new file each time, so an old review is never read as this one's.
6. **Acts on the verdict**:

| Verdict | Report | What happens |
|---|---|---|
| any `PLAN CHANGE:` in the text, markdown aside, unless "none" follows | either | nothing sent; prints those findings and the path |
| FIX | either | resumes the worker with the path: check each, fix the real ones, name the others |
| PASS | Code written | resumes the worker to finish: full tests, notes, changelog |
| PASS | final | nothing sent; "passed, ready for finish" |
| the last line is neither of the two forms (a `FAIL - redo simpler` too), or the reviewer failed | either | nothing sent; prints why |

The resume is the worker's own `resume <name> --note`, which already adds the closing steps and records the note on the plan. After a resume that worked, the "Code written" or sent-back report is marked read through `reports.py read`. A passed final report stays unread, because the watch's `land together:` line and `finish` need it so.

**Whose report:** the newest one on the task from a worker, or from an Agent-tool builder (`agent_type` `tw-builder`; planners' and helpers' reports carry the task id too), skipping runs launched `--bench-only`: a Helium bench run reports on the same task and tree. A record without a model goes by its kind. An Agent-tool builder can't be resumed from a script: the message to send is printed and its report stays unread.

`--hold` reviews and sends nothing. `--reviewer opus|neon|astra` picks another reviewer after one failed; it never switches by itself.

## What it prints
```
T-7348: Opus says PASS (Neon's build, Code written; Helium reads 0 and 1)
sent: t7348 resumed to finish
review: C:\...\review\t7348-opus-review-1221-1130.md
```
On FIX, the numbered findings' first lines come before the path. On a refusal, `Not reviewed: ` and the fix, exit 2. It never lands, never sends past a PLAN CHANGE, and never runs a failed step a second way.

## Stays with the orchestrator
- Settling a PLAN CHANGE in the plan, then resuming the worker by hand.
- A report or notes that say something isn't done, and anything for Anita.
- `--hold` when the worker has run about 2 hours and a fresh one should take over.
- The screenshot review and the player-text review, which need the right images and strings picked.
- Whether a fix touching saves or money needs a second look (`--ask`), and `finish`.

## Changes, by function
- `close_check.py`: `main` gets `--review`, `--ask`, `--hold`, `--reviewer`, and `--tree` defaults to `t<id>` for a review; a new `review` function does the steps; `write_patch` takes the paths to leave out; `neon`, `opus`, `astra` take a time limit (10 minutes is too short for a review); the builder is found as above.
- `claude_audit.py`: `--tree` and its diff go. `--diff` reads the patch as given: `filter_patch_file` goes too, because without a tree it strips four game files even when they were edited on purpose, and both callers now leave out the copies themselves.
- Docs: landing.md "Code reviews" steps 0-3 become the command and the table above in two lines; agents.md "Reports" names it.
- After landing, by the orchestrator (outside trainworld/): `.agents/skills/orchestrate-trainworld/SKILL.md` line 33, to a saved diff and `claude_audit.py --diff`. A Gemini orchestrator can't run `close_check.py --review`: its hook's list of unsandboxed commands grows only on Anita's word.

## Readers
| Thing | Read at |
|---|---|
| `write_patch` | close_check.py:297, 307 |
| `code_written_info` | close_check.py:300, test_close_check.py:353 |
| `neon`, `opus`, `astra` | close_check.py:268-269 |
| `claude_audit --tree`, `dump_tree_diff` | claude_audit.py:4, 334, landing.md:23, SKILL.md:33 |
| `filter_patch_file` | claude_audit.py:338 |
| `copied_unedited_game_json` (stays) | claude_audit.py:171, 338, claude_agent.py:339, run_history.py:80 |

The board shows `close_check.py` runs as reviews already (`build.py _review_items`). Its label says "close check"; a `--review` run should say "code review". Workers are refused `close_check.py`.

## Deletes
- `claude_audit.py --tree`, `dump_tree_diff`, `filter_patch_file`
- hand steps in landing.md: saving the diff, picking the model, the quoted brief paragraph, sending findings with `--closing`

## Tests (test_close_check.py, with stubbed reviewers and a stubbed resume)
Each must show: every row of the verdict table, a bold numbered PLAN CHANGE included; each refusal starts no reviewer; the reviewer for Neon, Helium, Astra and Opus builds, with a later bench or planner report on the same task; reads only for a "Code written" report with `sim/` changes; the diff holds committed and uncommitted work and an edited game file, not a copied one; `code_written_info` finds that diff afterwards; a failed resume leaves the report unread.
`test_codex_agent.py` fails on master today: it still expects Opus then Neon to close Neon's builds, and since 12-21 it is Astra then Opus. Correct that expected line here.
Done: that file, `test_codex_agent.py`, `test_running_now.py`, ruff and gates pass, and `--review --hold` on one real finished tree gives a verdict (the orchestrator runs that one).

## Production files
- trainworld/tools/close_check.py#main#write_patch#neon#opus#astra#run_tool#code_written_info
- trainworld/tools/claude_audit.py#main#dump_tree_diff#filter_patch_file
- trainworld/tools/test_codex_agent.py
- trainworld/board/build.py#_review_items
- trainworld/docs/orchestrator/landing.md, trainworld/docs/orchestrator/agents.md

Edit time: none. Derived state: none.

## Estimate
About 60 minutes, Astra (50 before the plan check's fixes; the task said 75, with landing). T-6558 took 43, T-7324 30. It shares only docs with T-7364, so either can go first.

VERDICT: simplest
