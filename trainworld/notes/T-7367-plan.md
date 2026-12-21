# T-7367 plan: builders ask fewer questions

**Call made mid-build, 12-21 13:27 (orchestrator, answering t7367's question 1):** Yes. Update that assertion to name all four commands: the plan asks for exactly this refusal text. The same goes for any other test whose expected text only lists the worker commands. Question: "landings.test.mjs:285 expects /a worker runs only rebase, continue or restore/ but the approved plan calls for a refusal naming delete too. May I update that expected string to /a worker runs only rebase, continue, restore or delete/? I recommend that exact assertion over keeping the old wording because it verifies all four commands."

**Differs from what Anita said yes to.** On 12-21 she agreed to "routine question can have neon or astra answer". This plan doesn't build that: after the fixes below, about 5 to 7 of the 60 surveyed questions could still be answered from the plan, and a model would have to read all 40 left to find them (section "Another model answering"). She should be told before launch. Nothing here blocks building it later.

No track rules added or removed, no player-visible change, no goal touched, no edit-time work, no derived state.

## Invariant
A worker stops only for a choice its plan, the rules and its command list leave open. Each fix removes one place where that is false today:
- **The plan check reads an old copy of its own questions.** `docs/orchestrator/agents.md` has the six questions, but the check is sent `artifacts/trainworld/gemini/plan-check-generic.md`, an untracked hand copy. The copy lacks "whether this worker may run it", which agents.md asks, and still says T-6017 "is being built and lands first".
- **Workers aren't told how to delete.** `git rm trainworld/<file>` has been allowed for Gemini and Claude workers since T-5503 (`git_rm_guard.py`), and t7307 and t7308 used it. No worker prompt says so, and `worker_allowlist.py`'s header says "no rm", so t7291 read that and asked. The one real gap is a file the worker added that git doesn't track yet: `git rm` can't remove it.
- **A run limit is read as covering a worker's own typo.**

Nothing simpler works: the prompt line alone leaves the untracked file (#30), and adding questions to agents.md alone never reaches the check.

## Part A: one copy of the plan check, with three gaps closed
New tracked file `docs/orchestrator/plan-check.md`: the six questions from agents.md, the exact answer lines from the untracked copy (the bare `VERDICT: simplest` line, the `CHECK:` closing line, the 30-word limit, the goals wording), and nothing about T-6017 or who wrote the plan. The edit-time question keeps its wording, since `brief.py` reads it. agents.md keeps two lines: who checks, and the command with `--brief trainworld/docs/orchestrator/plan-check.md`. `brief.py` `PLAN_CHECK_DOC` points at the new file.

Question 6 ("gaps") gains three items:
1. Every file, script, changelog area and command the plan names exists on master, this worker may run it, and any game run or measurement fits the task's budget row. (#22, #53, #58)
2. Each new track test names where it goes: a rule row with fewer than 5 tests, a file `track-rules.mjs` `UNKEYED` exempts, or the docs heading its comment will point to. (#18, #31, #60)
3. Each existing game check the plan has the worker run: its result on master is in the plan. (#16, #17, #19)

For item 3, agents.md "Plan before launch" gets one line: the orchestrator runs those checks once on master with `standing.mjs run --only <names> --state <folder> --no-file` and writes the failures at the top of the plan. A plan with no existing game checks skips it. The check is read-only and can't run them itself, and the nightly record holds only the last run, so there is nothing to look up. T-7346 repairs six checks already known to fail.

## Part B: deleting
**The new command:** `node trainworld/checks/agent-tree.mjs delete <own tree> trainworld/<file> ...`

It allows only this: a file under `trainworld/` in the worker's own tree that git lists as untracked and not ignored (`git ls-files --others --exclude-standard`). No commit holds it, so master can't have it at that commit.

It still refuses, checking every name before deleting any:
- a file in any commit or in the index. For one master has, the message names `git rm trainworld/<file>`; for a rebase conflict, `continue --take-deleted`. A conflicted file is never "untracked", so this can't skip the text `--take-deleted` prints.
- an ignored file (the built WASM, `sim/target`)
- a game json file `new` copied in from the main tree (the `copiedFile` record), since the worker didn't add it
- anything through a link (`data`, `node_modules`, `artifacts`, `venv`), a folder, a wildcard, `..`, or an absolute path (`checkTreePaths`, as `restore` does)
- another tree, in a worker run (`workerRefusal`)

One limit to know: git can't say which run added an untracked file, so a second worker on the same tree can delete what the first one added there. It gives no new power: a worker can already empty such a file with its edit tool.

**The prompt:** one sentence shared by the Gemini and Claude prompts (so tw-builder too): `git rm` for a file that is committed, `agent-tree.mjs delete` for one you added that isn't. Not Astra's: its patch tool deletes inside its tree and it asked none of these.

`git rm` stays as it is. Folding it into the new command would remove about 170 lines (`git_rm_guard.py` and its test), but that hook also guards `git rm` in every other session in this folder, and the new command would then delete files the worker did not add.

agents.md asks for another model's review of a new permission before it goes in: the plan check reviews this section, and the landing's code review reads the function.

## Part C: a run limit doesn't count your own slip
trainworld/CLAUDE.md "A failing test" gains (the orchestrator edits it, workers can't):

> A try or run limit, in the budget, a plan or a note, doesn't count a run that stopped on your own typo, setup or scratch probe: fix it and run it once more. A check that fails the same way on master isn't yours: say so in the report and go on.

`brief.py` `closing_lines` and `agent_cargo.py`'s rerun refusal each repeat when to ask. Both become `Follow trainworld/CLAUDE.md "A failing test".`, so the rule has one copy. "Add no measuring beyond it" stays in the brief: the budget table is Anita's, and this only says what counts as a run. (#9, #15, #20, #29, #32, #36)

**Her open ask a-2026-12-21-28, not built:** on a yes, its clause goes into that same CLAUDE.md sentence and plan-check.md asks for each changed result as old -> new; about 3 more (#10, #56, the test half of #54).

## What it would have prevented, of 60
| Part | Questions | Count |
|---|---|---|
| A, plan check | #16 #17 #18 #19 #22 #31 #53 #58 #60 | 9 (3 need the run on master) |
| B, deleting | #30 #57 | 2 |
| C, run limits | #9 #15 #20 #29 #32 #36 | 6 |
| Already fixed by T-7328 (landed 12-21) | #42 #43 #44 | 3 |
| Total | | 20, a third |

These are readings of each question and its answer, not a replay.

## Another model answering: not now
- Left over: 40. Answerable from the plan: #7, #14, #52 by the survey's count, plus #10 and #56 until her yes, and perhaps #21 and #54. So 5 to 7, or 3 to 5 after a yes.
- The other 33 to 35 are edge cases nobody settled, plans that disagree with themselves or with newer landings, tasks with no plan, and tool faults. The orchestrator answers those either way.
- A first reader would add a model call and a wait to all 40, inside the worker's 15 minutes. Its bad case is a confident wrong answer to an open choice, which nobody sees until review.
- **Look again:** repeat the survey on the first 60 questions asked after this lands (a read-only helper, as before). Build it if the share answerable from the plan has not gone down from the survey's 15 of 60.

`question.py` doesn't change.

## Changes, by function
- `checks/lib/tree-files.mjs`: new `deleteAdded(dir, rels, copied)` beside `checkoutFiles`; prints each file it deleted.
- `checks/agent-tree.mjs`: `workerRefusal` takes `delete` as it takes `restore`; `main` calls `deleteAdded` with the `copiedFile` record; the header's `restore` line covers both. **The file is 2 lines under its 2,000-line limit**, so the logic lives in tree-files.mjs and this file must not grow past it.
- `tools/worker_allowlist.py`: `agy_tree_allow` allows `delete` with `restore`'s path form; the header names both ways to delete.
- `tools/gemini_agent.py`, `tools/claude_agent.py`: the shared sentence in `PROMPT`.
- `tools/brief.py`: `PLAN_CHECK_DOC`, `closing_lines`. `tools/agent_cargo.py`: the rerun refusal's text.

## Readers
| Thing | Read at |
|---|---|
| `checkTreePaths` (owner tree-files.mjs) | tree-files.mjs:14, 32, 101 |
| `workerRefusal` (owner agent-tree.mjs) | agent-tree.mjs:1817, 1828; chain.test.mjs:606-615; landings.test.mjs:196-209 |
| `copiedFile` (owner overlap.mjs) | overlap.mjs:37, 39, 357; agent-tree.mjs:361, 366, 375, 382 |
| `agy_tree_allow` | worker_allowlist.py:308; gemini_agent.py:158 |
| `TREE_RESTORE` | worker_allowlist.py:38, 316, 506, 606 (506 is Astra's, unchanged) |
| worker `PROMPT`s | gemini_agent.py:189; claude_agent.py:181 (tw-builder through `worker_prompt`); codex_agent.py:58, unchanged |
| plan-check questions | agents.md:27-38; brief.py:38-40, 342-349; test_brief.py:281; plan-check-generic.md (named at agents.md:24) |
| when to ask | trainworld/CLAUDE.md:138; brief.py:371; agent_cargo.py:1292 |

## Deletes
- the six questions in `docs/orchestrator/agents.md`, moved
- `artifacts/trainworld/gemini/plan-check-generic.md`, 14 lines, untracked (the orchestrator, after landing)
- the second and third copies of when to ask, in `brief.py` and `agent_cargo.py`

Net: about +45 tracked lines, 25 of them tests, and 14 untracked lines gone. No rule is added outside the CLAUDE.md sentence and the lines above.

## Tests
- `remove.test.mjs`, on its existing `fake` tree: an added untracked file goes; refused with nothing deleted, even when listed after a good name: a committed file, a staged one, an ignored one, a copied game json that is untracked, a path through the junction, a folder, a wildcard, `..`, an absolute path.
- `chain.test.mjs`: during a stopped rebase, a file master deleted is refused.
- `landings.test.mjs`: a worker may run `delete` with at least one file on its own tree only; the refusal text names it.
- `test_worker_allowlist.py`: Gemini and Claude may run `delete` on their own tree; Gemini is refused another tree, no file, `..` and an absolute path. The Gemini and Claude prompts both name the two ways to delete.
- `test_brief.py`: the edit-time line still comes out, from the new file.

Done: those five files and the `agent_cargo.py` tests pass, then `node trainworld/checks/gates.mjs --change tooling` and ruff. The worker may run all of them. No game run, no measuring.

## Order with other tasks
- **T-7366 first** (running now): it holds `agent-tree.mjs#notesOnly#treeLanding`, `landings.test.mjs` and `chain.test.mjs`, and frees lines in agent-tree.mjs. Start this once it lands.
- **T-7365 (review command): this one first**, being smaller. The only shared file is `docs/orchestrator/agents.md`, in different sections (that one "Reports", this one "Plan before launch"). If T-7365 is already running, no need to wait; whoever lands second rebases.

## Production files
- trainworld/checks/lib/tree-files.mjs#deleteAdded (new function)
- trainworld/checks/agent-tree.mjs#workerRefusal#main
- trainworld/checks/remove.test.mjs
- trainworld/checks/chain.test.mjs
- trainworld/checks/landings.test.mjs
- trainworld/tools/worker_allowlist.py#agy_tree_allow
- trainworld/tools/gemini_agent.py#PROMPT
- trainworld/tools/claude_agent.py#PROMPT
- trainworld/tools/brief.py#PLAN_CHECK_DOC#closing_lines
- trainworld/tools/agent_cargo.py
- trainworld/tools/test_worker_allowlist.py
- trainworld/tools/test_brief.py
- trainworld/docs/orchestrator/plan-check.md (new)
- trainworld/docs/orchestrator/agents.md

## The orchestrator's own edits at landing (a worker can't make them)
The CLAUDE.md sentence (Part C); deleting plan-check-generic.md; one line in `artifacts/trainworld/scratch/orchestrator/planner-brief.md` item 9, pointing planners at plan-check.md question 6.

## What the player will see
Nothing.

## Estimate
About 30 minutes, Astra. T-7364 (tooling, +205/-105 lines) took 19; T-7328 (the last `agent-tree.mjs` worker command, +122/-38) took Helium 63 in two runs.

VERDICT: simplest
