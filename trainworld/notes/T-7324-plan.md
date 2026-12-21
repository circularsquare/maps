# T-7324 plan: simulation trees are tested and landed as one chain, a three-day trial

**Call made mid-build, 12-21 01:59 (orchestrator, answering t7324's question 1):** Approved: on a second failure no tree is set aside or blamed, no simulation tree lands and master doesn't move, so your new test expects zero set-asides. Don't lose the finding though: the output and log still name the first suspect with the row and commit it failed on, and say the retest without it failed too (with that row), so whoever reads it knows where to start. Assert that line in the same test. When the retry passes, the suspect is set aside and named as failed, as step 4 says. Question: "T-7324 step 4 says set the identified tree aside then retry once, test 4 says no tree blamed on a second failure. My new test currently expects one set-aside and master unmoved on the second failure, matching step 4. I would defer naming the first suspect until the retry passes and change my new assertion to zero on a second failure, to satisfy both. Approve that or keep the first set-aside reported?"

**Call made mid-build, 12-21 02:02 (orchestrator, answering t7324's question 2):** Agreed: production stays fail-closed when the process listing fails, and the fixtures get a synthetic list, with tests for both a failed listing and an orphan refusal. Prefer passing the lister in as a parameter over mocking Node's module, if that is no more code. The empty listing is your sandbox's limit, not the real machine's, so say in your report that the real listing was never exercised: I will run the bench check for real from the main tree before the first group lands. Print the reason in the refusal (listing failed, or which process holds it). Question: "T-7324 new temporary finish fixtures stop at bench still in use (could not list processes), because Windows CIM listing has no usable output here. All 24 chain tests outside the three CLI fixtures passed. I propose to keep production fail-closed, supply a synthetic Windows process list to the isolated fixture via a Node mock and test both failed listing and orphan refusal there. No expected result changes. Agree or prefer another approach?"

**Call made mid-build, 12-21 02:16 (orchestrator, to t7324):** Review findings: artifacts/trainworld/review/t7324-opus-review.md (VERDICT: FAIL). Check each against the code and fix the real ones. The model stays; its faults share one cause, a reused bench that is never put back to a known state. So: (1) takeBench, once nothing holds the bench, clears a stale index.lock and resets it fully, untracked files included, without git clean near the junctions; that replaces clearRebase there. (2) Build WASM in the bench with --all, so no tree's demand bindings outlive it. (3) The bench lock records its owner's start time or expires, as landing.lock does. (4) Every failed row, not only Rust, is run once more on the top before any tree is blamed. (5) Any error while building one tree into the chain sets that tree aside and names it. (6) After a rebuild of the chain, every source tip must be the one that was tested, not only sim/. (7) A failed ledger write is a warning again for a landed tree. (8) Delete stop and prepare in runLandingRound if they have no caller left. Each of 1 to 7 gets a test on a throwaway repository that fails on your tree as it is now. The real process listing works here: about 1 s, it found the Rust build in a busy tree and [] for the bench. agent-tree.mjs is at 1,990 of 2,000 lines, so put new code in lib/chain.mjs. Landings are running from the main tree: never touch real trees or landing.lock.

**Call made mid-build, 12-21 02:17 (orchestrator, answering t7324's question 1):** Yes to all five. The old 'one conflict stops everything' expectation is obsolete by the plan (a failed tree is set aside and the rest go on), so replace it as you describe, and say in the report which old expectation went and what covers it now. The removal check before finish removes a tree: yes, with the regression test. It must not refuse a normal landing (the branch was squashed and rebased, so compare content with what landed, not commit ids), and when it does refuse, the landing itself still counts as done: keep the tree, archive the task, and name the unlanded files. Question: "T-7324 review: only tests still use prepare and stop. May I replace the obsolete landings.test.mjs conflict-stops-all expectation with dry-run and lock coverage plus CLI assertions that all preparation finishes before publication, remove stop returns in t5149-locks-settle.mjs, update held-save probe expectations to include the new top retry, and simulate interruption outside the per-tree build catch? Also fix the review note about post-WASM edits by checking removeRefusal before finish removal, with a regression test? I recommend all of these to preserve coverage and avoid losing edits."

**Calls (orchestrator 23, 12-20 23:43):** yes to both open points, for the three-day trial. A ready simulation tree waits up to 30 minutes for others, app trees never wait, and a fix Anita is waiting on lands at once. A tree that fails its own checks is set aside and the rest of the call goes on, with the failed one named last and a non-zero exit.

**Calls (orchestrator 1, 12-21 01:50, after the Neon check, notes/T-7324-check.md):** all five of its fixes are part of this plan, and each gets a test on a throwaway repository: (1) keep each tree's own commit when the chain is built and check every one before publishing, so an edit made to a tree during the test is never dropped; (2) no early test of the first tree when a call has two or more simulation trees; (3) `holders` always answers with a text line on Windows, so look only at real processes; (4) rebuild the WASM when the search for the bad tree steps back to an earlier commit, let the lock go when no tree is left, and go on with the other trees when removing or archiving one fails; (5) its corrected line numbers.

Second of two landings, after T-7322. The model, the invariant and why nothing simpler works are in notes/T-7322-plan.md, "Model and invariant"; `testCommit`, `recordStands` and `publish` are its functions in `checks/lib/landing.mjs`. Line numbers here are from before T-7322: grep again. Paths are under `trainworld/`.
Track rules: 0 rows added, 0 removed. Player text: none. Goals: none made less true.

## Why the trial needs the 30-minute wait
- 12-16 to 12-20: 207 sim trees landed with 244 full runs, **1.18 per tree**. One became ready about every 34 minutes.
- Replaying those times: landing whatever is ready gives 0.9 runs per tree. Waiting up to 30 minutes gives 0.53 (mean wait 21 min). The goal is under 0.6, and failed or repeated runs come on top.
- Full runs that failed on a test inside a landing: 4 logs, about 2%. Splitting is rare, so it is kept small.

## What changes
A call lands its app trees one by one, as after T-7322. All its simulation trees form **one chain**: a finished commit per tree, each on the one before. The chain is built in `.tw-trees/round-bench`, a detached checkout with no branch, so no worker's branch holds another tree's work. Its top is what `testCommit` tests and `publish` moves master to. A call that names one simulation tree uses that tree's own folder and warm build. The choice is made once, from the call: a chain that shrinks to one tree stays in the bench, where its stamp and WASM are.

**1. Each tree by itself, no lock.** With two or more simulation trees named, each also rebases onto master in its own folder and runs gates with its own `--deletes`, and the compile check (`agent_cargo.py check`, no cores claimed). These name a bad tree in about a minute.
- A tree that fails its own checks is **set aside** and the others go on, app trees included. This is the tree's own state, apart from `failed`: later loops skip it instead of breaking at it. Its close check is waited for before the call ends.
- A simulation tree with `--skip-checks` can't share a call with another one: refused at the start.

**2. Take the bench and build** (`buildChain`), at the chain's turn: inside `onTree`, after the app trees have landed and before the lock.
- Wait while another call has it. Touch its build folder, so the hourly `park` leaves it. Refuse if `holders` shows a process from a killed round. Commands in it name `agent_cargo.py` by full path, so `holders` can see them.
- For each tree: check out its tip detached, `rebaseOnto` the top so far, rebuild the wiki, squash to one commit. A conflict is aborted in the bench and sets only that tree aside ("conflicts with t1 in net.rs; finish it again once t1 is in").
- The bench is let go in `finishRound`'s outer `finally`, after `payWasm`, because `rebuildWasm` copies the WASM built there.

**3. Test the top once**: every applicable row against the base, held saves with all the trees' approvals together. `--deletes` files are not asked again on the top: their line targets are for one tree, a leftover use of deleted code fails to compile there, and today's rounds don't ask either.

**4. If a row fails:**
- Find the first commit in the chain where that row fails, by halves, checking out commits already made: 1 run for 2 trees, at most 2 for 3 or 4. A row that doesn't apply at a commit passes there. Held saves use the approvals of the trees up to that commit.
- Rust: run only the failing tests, with `--demand` and `--force`. Their names come from a row added to the bench's `agent-cargo-runs.jsonl` since the run began. First rerun them on the top: if they pass now, blame no tree and name the tests.
- Rust with no names: run `agent_cargo.py check` on the top. If it fails, search with `check`. If it passes (killed, disk, cores), blame no tree.
- Set the found tree aside, build again from the rest, test the top. If that fails too, or no tree is to blame, no simulation tree lands.

**5. Publish.** T-7322's step 4, with `jobRefusal`, `stageLanding` and the worker check over every tree in the chain. Two additions:
- A conflict while rebuilding under the lock: abort it, set that tree aside, let the lock go, back to steps 2-4 with the rest, within `LAND_ATTEMPTS`.
- Master's `sim/` moved: the same, lock let go. It is always safe here, since no simulation commit of this call is on master yet. So the full suite never runs under the lock.
- The log line is `publishing <top>: t1=<commit> t2=<commit>`.

**6. After the fast-forward**, T-7322's list for each tree, and:

| Work | When | Killed before it: what is left to redo |
|---|---|---|
| Held-save approvals, one write for the chain | first, under the lock | the next load change reports those lines; approve again |
| `landings.jsonl` rows, with each tree's own commit | next, all rows together | add from the `publishing` line |
| Each tree's branch moved to its own commit (`checkout -B`), so a kept tree is as after a lone landing | next | `finish` on that tree may stop on a conflict; it can't land twice |
| Changelog items, track-rules notice | still under the lock | parked in the tree's git folder |
| WASM marker, rebuild, tree removed, tasks | as today | `agent-tree.mjs wasm`; `remove`; the task commands |

- A failure in one tree's row is that tree's, listed at the end. The others' rows still run. Exit 1 if any tree was set aside, named last.
- It is today's list for up to four trees instead of one. None of it can put untested simulation code on master.

**Killed before the fast-forward:** master untouched, each branch holds only its own work. `finish` again; the next round clears a bench left mid-rebase by a dead owner. If the suite had passed and the same trees come back in the same order on the same `sim/`, the bench's stamp answers and no run is needed.

## Changes, by file
- **New `checks/lib/chain.mjs`**: `buildChain`, `firstBad`, `takeBench`, `freeBench`. Git, rebase and checks are passed in.
- **`checks/lib/landing.mjs`**: `testCommit` and `publish` take a chain.
- **`checks/agent-tree.mjs`**: `landTree`, `finishRound` (the chain, set aside, step 6), `parseFinish`, `runSteps` (its error names the failed row), `heldSaves`, header. If the file nears 2,000 lines, move `ruffOwn` to landing-checks.mjs (27 lines).
- **`checks/landing-checks.mjs`**: the compile check as a row for step 1 only; workers' rows don't change.
- **`docs/orchestrator/landing.md`**: chains, set aside, the 30-minute wait and its exception, at most four simulation trees, all marked "trial until <date>, T-7324".
- The bench's build folder is about 6 GB (60 GB free on 12-20). `park` clears it after an idle hour, so a later run compiles cold (395 s against 57 s, T-6687).

## Readers beyond T-7322's (grep, 12-20; agent-tree.mjs unless named)
| Thing | Read at |
|---|---|
| `failed` / `failAt` | :1633, :1635, :1671, :1673, :1704, :1720, :1721, :1725, :1758, :1761, :1767 |
| `treeBuilds` (which folder's WASM is reused) | :873, :878, :1302 |
| `landingChecks` | landing-checks.mjs:28; :986, :1092, :1646, :1871; brief.py:353 and test_worker_allowlist.py:621 (must not show the compile row) |
| Folders in `.tw-trees` | `list`, park.mjs, ops/worktrees.py:194, handoff.py:236, :265: they show the bench, harmless |

## Counting the trial (three days from landing)
A scratch script, `artifacts/trainworld/scratch/t7324/count.py`, from `scratch/fast-agents/timeline.py`. Nothing ships.
- **Full runs per landed simulation tree**: `quick check rust tests` lines over 30 s in `finish-*.log`, over `landings.jsonl` rows whose commit touches `sim/`. Before 1.18; pass under 0.6. T-7322 lowers it a little by itself, so also count the days between the two landings. Short search runs are logged as `chain search` and listed beside it.
- **Lane busy**: finish logs' start to last write, overlaps merged. Before 49%; pass under 35%. **Calls that landed nothing**: no `master is now`. Before 18%; pass at no more.
- Also the wait from report to landing.

**Stop during the trial:** land simulation trees one per call. **It fails:** revert this one commit and `agent-tree.mjs remove round-bench --force`; T-7322 stays.
**It passes:** delete the count script and the "trial" wording, and in one small follow-up the code no call reaches any more: `simOwed`, the full suite under a held lock, and keeping the lock across a round's later trees (agent-tree.mjs, lib/landing.mjs, and those cases in t5149-locks-settle.mjs). It waits for the verdict because a revert would need that code back.

## Deletes
No symbol goes in this landing, so the builder's note carries no `## Deletes` heading (the gate refuses an empty one). The follow-up's block is `symbols: simOwed`.

## Tests: `checks/chain.test.mjs`
Set-up from T-7322's `landing-commit.test.mjs`. Each must show:
1. **The builder's case.** A alone fails, A+B passes. (a) B fails before publishing: B is set aside, A is tested alone and fails, master is still at its first commit. (b) Killed after A's commit is made: same, and neither branch holds the other's work. (c) Both pass: master has both commits, one per tree with its own sentence, and the `sim/` hash that passed.
2. A conflict in the middle sets aside only that tree, and the bench is clean. The same under the lock: the lock is let go and the rest is tested again.
3. The bad tree in each place, for 2, 3 and 4 trees: found within the bound, two full runs, the rest land in one fast-forward, also when one is left. Two trees that fail only together: the later is set aside.
4. An unsteady test, a run that adds no row while an old failing row is there, and a second failure: no tree blamed, master unmoved.
5. Master's `sim/` moving while the chain waits for the lock: tested again with the lock free.
6. Killed right after the fast-forward: the log names every tree's commit, and `finish` on a landed tree lands nothing twice.
7. The bench: left mid-rebase is reused, a live owner is waited for, an orphan process is refused, `targetUse` calls its build folder recent, and it is still held while the WASM is copied.
8. A tree set aside first, in the middle or last: the others land, are removed and archived, and the exit code is 1.

**Done:** these and T-7322's tests pass, with `landings.test.mjs`, `landing-checks.test.mjs` and `t5149-locks-settle.mjs`, and `gates.mjs --change tooling`. The first real chain is two trees, and its log is read against T-7322's list: one full run, one `master is now`, a row and a commit per tree.

## Production files
- trainworld/checks/lib/chain.mjs#* (new)
- trainworld/checks/chain.test.mjs#* (new)
- trainworld/checks/lib/landing.mjs#testCommit#publish
- trainworld/checks/agent-tree.mjs#landTree#finishRound#parseFinish#runSteps#heldSaves#ruffOwn#use (and the header comment; `ruffOwn` only if it moves)
- trainworld/checks/landing-checks.mjs#landingChecks#ruffOwn#use
- trainworld/checks/landing-checks.test.mjs#*
- trainworld/docs/orchestrator/landing.md
- trainworld/docs/code-map.md

**What the player will see:** nothing. **Not asked for:** nothing. **Edit time:** none. **Derived state:** none kept between calls.
**Estimate:** 55-75 minutes with the fix round. Builder Astra (the one who did T-7322), one Opus review.

VERDICT: simplest. It adds one checkout and one search to T-7322's path, and no second way onto master.
