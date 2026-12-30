# T-8448 plan: work trees get a real review twice a day

**Call made mid-build, 12-30 10:31 (orchestrator, to t8448):** Good and well under the old size. (1) test_jobs_pass_tasks_add: see whether it fails the same way on master's recurring.json; if the fixture only lacks the region-redraws line, add it to the fixture: that is a setup, not an expectation. (2) The one failing Node test: run that file alone with its output to a file in your scratch, read it and fix the cause; if it fails on master too, say so and leave it. An Opus review runs now, looking for ways remove could lose work: change nothing in tree-save.mjs or agent-tree.mjs before its points reach you. Then report.

**Call made mid-build, 12-30 10:32 (orchestrator, to t8448):** The Opus review is in (C:/Users/anita/projects/maps/trainworld/notes/T-8448-review.md): the model is right, three mends, all in remove: (1) a folder without .git or already gone: save master..tw/<name> from the main repo first, then today's cleanup, which refuses a folder that isn't empty. (2) Work written between the save and the deletion: after stopping processes and before unlinking, compare HEAD, branch tip, index and dirty or untracked contents with what was saved, and refuse on any difference; a process that has just started is a reason to refuse, not to stop it. (3) --temp only for names its callers make (standing, bench-*), refused for any other. Point 4: write the ignored names down also when nothing else was saved, if that is a line. A test for each of 1 to 3. Then your two failing tests, and report.

**Call made mid-build, 12-30 10:54 (orchestrator, to t8448):** Last mend, from trainworld/notes/T-8448-review-2.md points 1 to 3, all one case: a tree whose folder or .git is gone but which git still has registered. Prune whenever .git is absent; hide the branch -D error only when the branch doesn't exist, otherwise say what is left and exit non-zero. If git's entry still holds a detached HEAD not on the branch, a staged index or parked changelog items, save them too or refuse. A test through the remove command itself: a registered tree whose folder was deleted, and an empty one: branch and entry gone, 'new' with that name works. Then rerun remove's tests and the gates, and report Fate: done.

**Call made mid-build, 12-30 10:56 (orchestrator, answering t8448's question 1):** Yes, targeted: only the named entry, after its admin directory is checked. No global prune. Question: "git worktree prune removes every missing registration, including other trees with staged or detached work. I would prune just the named missing entry via git worktree remove after checking its admin directory and clearing an empty folder, covered by the new command test. Alternative is global prune with a refusal if any unrelated missing entry risks loss. Is targeted pruning OK?"

**Why 92 piled up.** Four rules each left the trees to another: the hourly `park`, the landing agent (its own stacks), the watch's 12-hour `trees:` line, the handoff's keep list. A landing is squashed, so a landed tree still "differs from master", and `park` and `remove` refused nearly all of them.

**Rule.** A tree stays only while one line says what the folder itself is needed for, and until which task. Any other goes, its work saved first.

## The review
- **It comes up by itself**: job `tree-review` in `recurring.py`, `every` 0.5, P1, line `workflow`. `filed` holds the time of day too when `every` is under 1: with the date alone, a second one that day is due again the moment the first closes. Other jobs keep the plain date.
- **`notes/tree-review.md`** is the brief (at most 15 lines) and under it the only table:
  1. Note the count. Start from the table, lines whose task has closed first.
  2. A live worker, a process, or a file changed in the last hour: in use, no judgment.
  3. For the rest: what would somebody open this folder for? Uncommitted work a task goes on with, commits a plan takes by hash, a build or data that can't be made again, pictures Anita is due to see. "Differs from master" is no reason: the patch holds that. Before calling work lost, read its task's plan.
  4. A reason: a line. None: `agent-tree.mjs remove <name>`. Finished work that never landed: a line, and tell the orchestrator.
  5. The ten shared build folders (`.tw-trees/_build`, 86 GB, 80 of it rustc's saved work): who owns each (`last`), when it last built (`lock`), and whether `disk.py` removed anything there (`disk-prune.log`; nothing by 12-30). It can't trim them while trees build: the same 51 names are in all ten folders, and a name goes only when every copy is 3 days old. The first review files a task for that: empty a folder by its own age, once its owner has closed.
  6. Rewrite the table, count before and after on top; the report gives the orchestrator both counts, the lines and the build folders.
- **A builder waiting for its landing or for Anita's look** has work in one place only and an open task: step 4 keeps it. Between reviews only `finish` removes a tree.

| Tree | Kept for | Until |
|---|---|---|
| t4248 | plan 4 takes its commits by hash; they are on no origin branch | T-4248 |
| stack104, stack105 | before and after builds of T-7193's comparison | T-7193 |
| targets | T-8430's finished work, waits for world data's run | T-8430 |
| r0522 | the 0.5.2.2 release's commits, on no origin branch | T-8270 |
| t5900 | the only 0.4.7.4 build with matching data | always |
| round-bench | `finish` tests rounds in it | always |
| t8000, t8016, t7336, t8328 | "never remove" or "keep" in the notes, **no reason written**. t8000: 3 commits not on master, T-8000 closed. t8016: no such folder. t7336, t8328: hold no files | the orchestrator says why, or they go |

## `agent-tree.mjs remove` saves first
Only the command changes. `finish` keeps its own path as it is: `removeRefusal`, the quick reading of live workers, `stopTreeProcesses`, no saving. So nothing here can stop a landing.
- **It refuses**, each with its reason: a worker, process or core claim in the tree (`live_trees.py --park`, renamed `--processes`); a landing that still runs or whose Rust tests failed (`landingHold`); a tree in the middle of a rebase or merge; an untracked file over 20 MB, named. If the full reading is slow or fails, it uses the quick one it has today (`liveTreeNames(STARTED)`) and says so; `liveTreeNames` then returns null for both, never `fail()`.
- **Then it saves** to `artifacts/trainworld/tree-patches/<date>/<name>-<HHMM>/`: a bundle and patch of the commits not on master, from HEAD and from `tw/<name>` where they differ; uncommitted changes; untracked files; changelog items still in its git folder; the names of files git ignores. It checks the bundle. If any of it fails, the tree stays. With nothing unlanded (the game json copies don't count, `copiedAsMain`), it makes no folder. Pattern for the new `checks/lib/tree-save.mjs`: `scratch/treeclean/save.py`, from the first sweep.
- **`--force` goes.** `standing.mjs` and `perf_bench.mjs` remove temporary trees they made themselves: they pass `--temp`, today's `--force` under an honest name. `gemini_agent.py`'s message drops `--force`.

## What goes
- **The hourly `park`**, whole: the command, `park_check` and `trees_check` in `watch.py`, `parkTrees`, `parkVerdict`, `targetUse`, `closedTrees`. The trees' own build folders held 27 MB together on 12-30. The landing mark and its reader move from `park.mjs` to `checks/lib/landing-mark.mjs`.
- `worktrees.py`: `parse_trees_kept`, `kept_trees`, the stale half of `scan`; the STALE row in `check_resources.py`, `[STALE]` in `handoff.py`. Its lists of trees, board agents and dead entries stay.
- `landing.md`: the "Joint trees" point and the sentence on parking. `handover.md`: "Worker trees are cleaned up every 12 hours" points to the brief. The queue's "Never remove" and the handoff's keep lines move into the table.
- **Not the builder's, outside `trainworld/`: `.claude/skills/handoff/SKILL.md`** (Anita's settings changer session). "Clean up worker trees" becomes: `- **Worker trees**: run the review in trainworld/notes/tree-review.md once (her 12-15), the one exception to "start no new work"; the kept trees are in its table, not in the handoff.`

**Check.** New tests in `remove.test.mjs`, citing `docs/orchestrator/handover.md` "Handing over": a removed tree's bundle, patch and files bring its work back; each refusal; a failed save keeps the tree; a clean tree leaves no folder. In `test_recurring.py`: a second review on one day is filed at the half day, not before (its `LINES_MD` needs `workflow`). Run every test file below. After the landing the orchestrator does one real review: a worker may not remove trees.
## Production files
`trainworld/checks/agent-tree.mjs`
`trainworld/checks/park.mjs`
`trainworld/checks/lib/landing-mark.mjs`
`trainworld/checks/lib/tree-save.mjs`
`trainworld/checks/standing.mjs`
`trainworld/tools/perf_bench.mjs`
`trainworld/tools/gemini_agent.py`
`trainworld/tools/recurring.py`
`trainworld/tools/handoff.py`
`trainworld/tools/run_history.py`
`trainworld/tools/ops/live_trees.py`
`trainworld/tools/ops/worktrees.py`
`trainworld/tools/ops/check_resources.py`
`trainworld/board/watch.py`
`trainworld/docs/orchestrator/landing.md`
`trainworld/docs/orchestrator/handover.md`
`trainworld/docs/ops-checks.md`
`trainworld/notes/tree-review.md`
Tests: `trainworld/checks/remove.test.mjs`, `trainworld/checks/park.test.mjs`, `trainworld/checks/chain.test.mjs`, `trainworld/checks/landings.test.mjs`, `trainworld/checks/INDEX.md`, `trainworld/board/test_watch.py`, `trainworld/board/test_live_trees.py`, `trainworld/tools/test_worktrees.py`, `trainworld/tools/test_recurring.py`, `trainworld/tools/test_run_history.py`, `trainworld/tools/test_worker_allowlist.py`
