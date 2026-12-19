**Plan check: T-7031 (Neon plan, `trainworld/notes/T-7031-plan.md`). CHECK: FAIL.** The plan fixes a cause that isn't what made T-6574's landing fail. A much smaller fix in one file covers the real cause.

**What actually failed.** The finish log is `artifacts/trainworld/finish-t6574-20261218T233733.log`.
- Lines 462-466: master moved, by notes only. `landTree` already copes with that. It printed "master moved from a210d0c82 to ce94bd64b: only notes or docs, keeping checks", rebased, and went again without counting an attempt (`trainworld/checks/agent-tree.mjs:1034`, `:1045`, `:1008-1011`).
- Lines 473-480: the second `git merge --ff-only` failed with `Unable to create '.../.git/index.lock': File exists`. Some other git process held the main tree's index lock at that moment.
- Master had not moved at that point. So `agent-tree.mjs:1075` took the not-moved branch, found no blockers, and failed at `:1084` with "git refused for another reason; land again".
- The fault is a merge that is not retried when the main index is briefly locked. Master moving was not the problem; the existing notes-only retry handled it.

**Problems with the plan as written:**
- **It doesn't cover the real cause.** Any git process that writes the main tree's index takes `index.lock` and can still break the merge. That includes the orchestrator's `git add`, `checks/keep_hunks.py` staging (which the plan runs outside the lock: plan line 27, `docs/orchestrator/landing.md:44`), `git stash` and a Gemini orchestrator's raw `git commit`. The plan wraps only commits, and only those that go through the new command.
- **It blocks commits during merge windows** (plan lines 26-27).
  - `commitOnMaster` calls `holdLanding([])`. `takeLock` then fails at once on a window (`agent-tree.mjs:1163`), and a window lasts up to 120 minutes (`:20`).
  - Today an orchestrator commit during a window is harmless: notes-only moves are re-used without redoing the checks.
  - Under the plan, the orchestrator can't commit plans for up to two hours.
  - `add_plan_call` refuses too, so a mid-build call never reaches the task's plan on master, where the close check reads it (`docs/orchestrator/agents.md:39`).
- **It blocks the orchestrator for a long time.**
  - `landing.lock` stays held through the quick checks, the held-saves check, sometimes full Rust tests, and across the remaining trees of a multi-tree round (`agent-tree.mjs:1051-1057`, `:1174-1176`). That can run 10-30 minutes.
  - `say` and `resume` would block for up to 30 minutes (plan line 17).
  - The new `agent-tree.mjs commit` would outlast the 2-minute default tool timeout. If the tool kills it, the `process.on('exit')` release never runs and the lock is left behind until the dead-pid check clears it.
- **It is bigger than the problem.** It touches 8 files: a new CLI subcommand, moving `landing_lock` into `shared_lock.py`, rewiring `tasks.py`, a new commit rule in `landing.md`, and three test files. The real failure needs a bounded retry in one function.

**Verdicts, one per question:**
1. simpler exists: in `landTree` (`trainworld/checks/agent-tree.mjs:1074-1084`), when the ff merge fails, master is unchanged and git's error names `index.lock`, wait a few seconds and retry the merge a bounded number of times. If the other process was a commit, master has moved by the next try, and the existing notes-only re-use rebases without redoing the checks. That is one file and one test, and it covers every writer to the main index. No new commit command, no lock in `tasks.py`, and no merge-window regression.
2. edit time ok: tooling only.
3. derived state: none.
4. visible: as asked (nothing a player sees).
5. limits: ok. No speed or memory numbers, and nothing removed. The plan's new 30-minute wait in `say` and `resume` is a new blocking limit on the orchestrator, covered under gaps.
6. gaps:
   - The cause is wrong (the log lines above).
   - Merge windows now refuse orchestrator commits and plan-call commits.
   - Long blocking in `say`, `resume` and the new commit command, plus the Bash timeout leaving a held lock.
   - `keep_hunks.py`, `git add` and raw Gemini commits are not covered.
   - The plan never says whether the worker may run its own done commands (`tools/worker_allowlist.py` is not checked).
   - The readers list is otherwise complete against my search: `run_commit.py` and `tasks.add_plan_call` are the only automated commit paths on master.
   - Goals: the task has no goal tag, so none apply.

VERDICT: FAIL - redo simpler: retry `git merge --ff-only` in `landTree` when it fails on a transient `.git/index.lock` while master is unchanged (bounded, a few seconds apart), and lean on the existing notes-only re-use for any commit that lands meanwhile.

simpler exists: a bounded index.lock retry of the ff merge in `trainworld/checks/agent-tree.mjs` landTree (one file, one test), in place of routing every commit through `landing.lock`.

CHECK: FAIL
