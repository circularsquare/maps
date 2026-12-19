**Plan check of T-7031** (the revised plan is `trainworld/notes/T-7031-plan.md`)

The earlier check (`HEAD:trainworld/notes/T-7031-check.md`) failed the first plan and asked for a bounded retry on `.git/index.lock` in `landTree`. The revised plan does exactly that: it changes one function in `trainworld/checks/agent-tree.mjs` and adds one test file. Checked against the code on master:

- **Cause.** The only merge into the main tree is `agent-tree.mjs:1074`. When that merge fails and master hasn't moved, the code falls through to `:1084` ("git refused for another reason"). The plan's `ffMerge` replaces exactly that `try`/`catch`.
- **Master moving.** On `moved` the plan keeps `previous = base; continue` (`:1075-1077`). That reaches the existing notes-only re-use (`:1034`, `:1045`, `notesOnlyMove` at `:1008-1011`) without spending an attempt.
- **Earlier gaps.** All five are closed:
  - The cause is now the right one.
  - No commit waits on `landing.lock`, so merge windows no longer block orchestrator or `add_plan_call` commits.
  - Nothing blocks `say` or `resume`.
  - Every writer to the main index is covered (`git add`, `keep_hunks.py`, `git stash`, raw Gemini commits), because the merge itself retries.
  - The worker may run both done commands: `node_test_form` at `tools/worker_allowlist.py:208-210` matches `node --test trainworld/checks/landings.test.mjs`.

**Answers:**

1.
VERDICT: simplest
The plan is the bounded retry the earlier check named. A git merge that fast-forwards takes the index lock before it updates anything, so a lock failure leaves nothing half-done and retrying is safe. Deleting the lock file is correctly left out.

2. edit time ok
Tooling only. The worst case is about 5 × 2-3 s of waiting while `landing.lock` is held, and only when the index is locked.

3. derived state: none

4. visible: as asked
Players see nothing.

4b. limits: ok
No speed or memory numbers, nothing removed, no track rule rows.

5. gaps: 4 small fixes, listed below.
   - **The task text no longer matches.** T-7031's title and Goal (`trainworld/TASKS.md:1167-1169`) still say "Commits on master wait while a landing holds its lock" and "...wait for landing.lock". The orchestrator should rewrite both to the new invariant, something like "A landing's merge waits out a brief index lock instead of failing". Otherwise the close check judges the task against a design that was dropped.
   - **Test setup.**
     - The ff-merge tests need a branch called `master`, since `ffMerge` reads `rev-parse master`. The current tests create repos with a bare `git init -q` (`landings.test.mjs:30`, `:65`), which names the branch after the machine's default. Use `git init -q -b master` in the new tests.
     - Tests 1, 2 and 4 make commits, so they need `-c user.name=t -c user.email=t@t` or local config. The existing tests never commit, so there is nothing to copy for this.
     - Test 2 should move master from the `onRetry` or `sleep` hook the plan already provides.
   - **Error output in `land` mode.** When `LOG` is unset, `gitLoud` runs git with `stdio: 'inherit'` (`agent-tree.mjs:97`), so the caught error carries no stderr. `ffMerge` must capture stderr to see the `index.lock` text, and must then print it itself, or a `land` failure loses git's message. The plan covers this for `LOG`; the builder should also echo the output when `LOG` is unset.
   - **Same rule, third copy.** The same index.lock retry already exists twice in Python: `pipeline/run_commit.py:157-161` and `:399-401` (6 tries, 2 s apart), and `tools/tasks.py:440-447`. The new JS copy is fine, since the languages differ. It should use the same 6 tries and 2 s, and the builder's report should name the copies so the code health review can file a fold (trainworld/CLAUDE.md "One copy per rule").
   - **Readers.** These match my search: `landTree` is defined at `:1023` and its single merge is at `:1074`. Nothing else in `checks/` imports or copies that merge. No doc quotes the "refused for another reason" message, so nothing else needs changing.
   - **Other items.** No new mode, option or setting, so the run-the-whole-suite-with-it-on step doesn't apply. No edit pricing is involved. The plan doesn't touch anything T-6017 changes.

6. goals: none further away
T-7031 has no goal tag. This change adds no refusal or rollback a player could meet; it removes a landing failure, so Track 4 and Track 9 are unaffected.

**Fixes for the builder's brief:**
1. The orchestrator rewrites T-7031's title and Goal to the index-lock retry.
2. The new tests use `git init -q -b master` and set a commit identity.
3. `ffMerge` prints git's captured error in `land` mode as well as writing it to `LOG`.
4. Use 6 tries 2 s apart to match `run_commit.py` and `tasks.py`, and name those copies in the report.

The tools I had here couldn't write files (Write is disabled), so this check is only in this reply. Whoever saves it as `trainworld/notes/T-7031-check.md` should copy it from here.

CHECK: PASS WITH FIXES
