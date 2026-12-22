# T-7322 plan: a landing tests its finished commit before the lock

**Call made mid-build, 12-21 00:22 (orchestrator, to t7322):** Opus review: C:/Users/anita/projects/maps/artifacts/trainworld/review/t7322-opus-review.md. Fix all three findings. Finding 1 matters most: a tracked file edited during the WASM wait makes git refuse the rebase, continueRebase returns as if it had worked, and the next finish can land a commit that reverts everyone else's landed work. Wait for the WASM before stage(), and make a refused rebase an error wherever continueRebase is called, --skip-checks included. Add the test it describes, and one for a rebase that stops on a real conflict. Finding 2: refresh the lock before a later simulation tree's suite. Finding 3: a WASM wait doesn't count as an attempt. Leave its leftovers (question 6) for T-7324 and say so in your notes. Then your closing steps and report.

**Call made mid-build, 12-21 00:29 (orchestrator, to t7322):** The review findings are fixed and nothing more needs building. finish refuses the tree only because your report's first line is 'Code written', which marks a report before the review, so it reads your first run's 'Fate: left' instead. Rebase the tree onto master (agent-tree.mjs rebase t7322; docs/orchestrator/landing.md gained a step 0 in 'Code reviews', keep both), rerun the node tests and the landing gates, and send your closing report: first line what the change does, last line Fate: done if everything passes. Don't start the report with 'Code written'.

First of two landings, split 12-21. T-7324 (notes/T-7324-plan.md) adds testing several simulation trees together, and the trial. The shared reasoning is here. This one must be safe to use alone for as long as it takes.
Read against agent-tree.mjs at 87689b37a (1,983 of 2,000 lines); nothing was run. notes/T-7322-check2.md is folded in. Paths are under `trainworld/`.
Track rules: 0 rows added, 0 removed. Player text: none. Goals: none made less true.

## Model and invariant (both landings)
**Every way a landing can end leaves master unchanged, or at a `sim/` hash the full Rust suite passed on.** The hash is git's id for the `sim/` folder.
- **A landing makes its finished commit first, tests exactly that commit, then moves master to it in one fast-forward.** Testing leaves a record in memory: the commit, the master commit under it (its base), and the `sim/` hash.
- **The record stands** when the branch is still at that commit with nothing uncommitted, and master is at the base or has moved only by notes and docs (today's `notesOnlyMove`), none of them files this tree changes. Then nothing runs again under the lock. Otherwise the rows run again.
- Right before the fast-forward, a commit that changes `sim/` must have the hash the suite passed on, or the landing stops.
- **T-7324 only swaps "the finished commit" for a chain of finished commits, one per tree.** The top is tested, and master moves to it in one step: all of it or none. A alone, untested, can then never be on master (the builder's case: A breaks a test, B fixes it, B fails or the process dies). In this landing each tree is still tested by itself, so that case can't arise.

Why nothing simpler: testing the top while landing trees one by one needs a repair step after the damage, which a killed process skips. Building a chain on workers' branches lets a killed round land A's work under B's sentence.

**Known exception:** `--skip-checks` lands untested, as today, because the orchestrator said so. The hash comparison is left out for it.

## A landing, step by step
**1. Prepare** every tree in the call, as today: changelog parked, `preflight`, overlap warnings, close check joined. The first tree to land is tested (step 2) while the close checks are still running, so a lone tree waits no longer than now.

**2. Build and test** (`testCommit`, replacing `testBeforeLock`), in the tree's own folder:
- `stageLanding`; for a tree that typechecks on the main tree's WASM, `waitWasm` first, so `refreshWasm` never copies an old build. Neither holds the lock.
- Rebase onto master, rebuild the wiki, squash to one commit with its sentence and trailers. This is `landTree`'s own code, moved ahead of the checks.
- Run every row of `landingChecks` that applies, with the tree's `gate.deletes`, then held saves. Today only Rust and held saves run before the lock.
- On a failure the work is put back uncommitted on the new base, as today.

**3. Its turn.** App trees first. Each other tree in a round is tested right before its own turn (inside `onTree`, before the lock is taken), not all up front, so the trees landed before it are already under it. `runLandingRound` doesn't change.

**4. Under the lock** (`landTree`), at most `LAND_ATTEMPTS` times:
- `stageLanding` and `jobRefusal` again, as today.
- **The record stands:** rebuild the commit if notes moved, else use it as it is. No check runs. With held-save approvals, ask that one row again (its answer is cached, about 2 s): its reference file isn't in git, so master can't show that it changed.
- **It doesn't stand, and the rebuilt commit has another `sim/` hash than the tested one, in a tree that changes `sim/`:** let the lock go, back to step 2, take the lock again.
- **Anything else** (app files moved, the tree was edited): the rows run again under the lock, as today, after today's wait for the main WASM when the tree needs it. Rust answers from its stamp.
- **One case keeps the full suite under the lock:** the second and later simulation trees of one `--and` round. The round must keep the lock from its first simulation landing until the WASM marker is written, so it can't let go. It is today's behaviour, and T-7324 ends it.
- Worker check, hash comparison, a log line, `ffMerge`. If master moved at that moment, go round again, as today.

**5. After the fast-forward:** unchanged, in this order: held-save approvals, the `landings.jsonl` row, changelog items, lock let go with the WASM marker, WASM rebuild, tree removed, tasks archived.

## The same as today, and what changes
| Same | Changed |
|---|---|
| The command, its options and refusals, dry runs, `land`, `hold`, `continue` | Gates, typecheck, ruff, pipeline tests and the wiki build run before the lock. The lock is held for seconds when only notes moved |
| Which rows a tree gets, and what each one runs | A lone simulation tree never runs the full suite under the lock. When master's `sim/` moved, it lets the lock go and tests again |
| One commit per tree, its text, trailers and wiki pages | The commit exists before the tests. A tree whose landing was killed holds one finished commit instead of work in progress; `finish` again takes it as it is |
| A round lands tree by tree, app trees first, one WASM rebuild at the end, and stops at the first failure | In a round, trees after the first are tested at their turn. A failing test in a later tree now comes after the earlier ones have landed; today it could stop the call before anything did |
| What is done after the merge and what a crash there leaves | Each later simulation tree in a round runs the suite once, not up to twice |
| Conflicts and their settling | Two landings at once test side by side. If code moved meanwhile, the second runs its rows again under the lock, about a minute for an app tree |

**Killed before the fast-forward:** master untouched, the changelog still parked, at most a dead `landing.lock`, which the next landing takes over. **Killed after it:** as today: read `master is now` in the log; `finish` on that tree answers that its work has landed.

## The first real landings: what to read
Land one lone simulation tree first, then one app tree, then a round. In the simulation tree's log:
1. Every applicable `quick check` line (gates, rust tests, typecheck, held saves) comes **before** `landing.lock held`.
2. One line `tested <commit>: sim <hash> on <base>`.
3. After `landing.lock held`: `checks stand: ...` with the reason, and then **no** `quick check` line except held saves with approvals. If it says they don't stand, the reason must match what master did (`git log <base>..`).
4. `publishing <commit>, sim <hash>`: the same hash as line 2. Then `master is now`, once.
5. `git rev-parse master:trainworld/sim` gives that hash, and `git show --stat master` has only this tree's files and wiki pages, with the right sentence.
6. Changelog ids, the `landings.jsonl` row, one WASM rebuild, tree removed, task archived. No `landing.lock` and no marker left in `data/work`.
- The app tree: any wait for the main WASM comes before the lock. The round: each tree's checks come after the `master is now` of the one before.
- The first time master's `sim/` moves under a landing: `landing.lock let go`, a second `tested` line, a second `landing.lock held`.
- **Anything off:** revert the one commit. Nothing is kept between calls, so the old landing works at once, also on trees the new one left half way.

## Changes, by file
- **New `checks/lib/landing.mjs`**: `testCommit`, `recordStands`, `publish` (step 4's loop). The main tree's path, the checks, the lock, WASM and `ffMerge` are passed in, so tests use real git repositories and stand-in checks. This also takes lines out of agent-tree.mjs.
- **`checks/agent-tree.mjs`**: `landTree` (hands over to `publish`), `testBeforeLock` (goes), `quickChecks`, `heldSaves`, `finishRound` (test at each tree's turn), `main` (`land`), the header. `runLandingRound`, `ffMerge`, `holdLanding`, `endLanding`, `payWasm`, `stageLanding`, `preflight` and `landingChecks` don't change.
- **Docs**: `docs/orchestrator/landing.md` (tested before the lock; what a later failure in a round means), `docs/code-map.md` one line.

## Readers (grep, 12-20; agent-tree.mjs unless named)
| Thing | Read at |
|---|---|
| `testBeforeLock` | :978 (def), :1660, :1890 |
| `landTree` | :1063 (def), :1681, :1893 |
| `quickChecks` / `runSteps` / `heldSaves` | :692, :1095, :1646, :1871 / :700, :687, :697, :990 / :679, :992, :1096 |
| `rebuildWiki`, `notesOnlyMove`, `ffMerge` | :769, :1099 / :1048, :1074 / :1012, :1118, landings.test.mjs:253-309 |
| `wantsMainWasm` / `refreshWasm` / `waitWasm` | :885, :1067, :1659, :1892 / :886, :1087 / :1368, :1081, :1278 |
| `jobRefusal` | :1052, :1071, :1664, :1877 |
| `runLandingRound`, `simOwed` | :1264, :1276, :1674, :1676, :1888; landings.test.mjs:64; t5149-locks-settle.mjs:310-332, :385-390 |

## Deletes
symbols: testBeforeLock

## Tests: `checks/landing-commit.test.mjs`
Temporary git repositories (`ffRepo` in landings.test.mjs), stand-in checks that log their calls. Each must show:
1. A lone tree: checks run on the finished commit before the lock, none after it, and master is at that commit.
2. A failing check, and a kill after the commit is made: master is at its first commit, the work is all in the tree, and a second try lands it.
3. Master moves before the lock: by notes, no check runs again; by a note this tree also changes, or an app file, the rows run again under the lock; by `sim/` for a simulation tree, the lock is free while the suite runs again.
4. The tree is edited after its test: the record doesn't stand, and the edit is tested before it lands.
5. Master moves at the merge itself: goes round again, and stops after the bound with master as others left it.
6. A finished commit whose `sim/` hash isn't the tested one is refused; with `--skip-checks` it lands.
7. A round of two simulation trees, the second failing: master is at the first tree's commit, whose hash passed. The lock was held between them.
8. Approvals: the held-saves row is asked again under the lock.
9. An app tree waits for the main WASM without holding the lock.

**Done:** these, `landings.test.mjs`, `landing-checks.test.mjs` and `t5149-locks-settle.mjs` pass with no changed expectation, and `gates.mjs --change tooling`. Then the log reading above.

## Production files
- trainworld/checks/lib/landing.mjs#* (new)
- trainworld/checks/landing-commit.test.mjs#* (new)
- trainworld/checks/agent-tree.mjs#testBeforeLock#landTree#quickChecks#heldSaves#finishRound#main#use (and the header comment)
- trainworld/docs/orchestrator/landing.md
- trainworld/docs/code-map.md

**What the player will see:** nothing. **Not asked for:** nothing. **Edit time:** none. **Derived state:** the record, in memory for one call.
**Same limit as today:** a few Rust tests read files outside `sim/` (`pipeline/borders.json`), which the stamp ignores.
**Estimate:** 50-65 minutes with the fix round (first builds of similar tools: T-7272 18 min, T-7085 20 min). Builder Astra, one Opus review, because every landing goes through this.

VERDICT: simplest. The rule holds because of the order things happen in, not because of a repair.
