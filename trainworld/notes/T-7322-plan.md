# T-7322 plan: one Rust test run per landing round, a three-day trial

**Calls (orchestrator 23, 12-20 23:43):** yes to both open points, for the three-day trial. A ready simulation tree waits up to 30 minutes for others, app trees never wait, and a fix Anita is waiting on lands at once. A tree that fails its own checks is set aside and the rest of the call goes on, with the failed one named last and a non-zero exit.

Written 12-20 against master cd1ad14ad; the gaps in notes/T-7322-check.md are folded into the steps. Nothing was run except a read-only count over past landings. Paths are under `trainworld/`.
Track rules: 0 rows added, 0 removed. Player text: none. Goals: none made less true.

## Read first: the tool alone won't reach the goal
- Counted over 12-16 to 12-20: 207 sim trees landed with 244 full runs, **1.18 per tree**. A sim tree became ready about every 34 minutes (middle gap 23).
- Replaying those ready times: landing whatever is ready when the lane is free gives rounds of 1.1 trees, **0.9 runs per tree**. The goal is under 0.6.
- Holding a ready sim tree for company gets there: 30 min -> 0.53 (mean wait 21 min), 45 min -> 0.43 (30 min), 60 min -> 0.38 (36 min). Failed and repeated runs come on top.
- So the trial needs a landing habit too: **a ready sim tree waits up to 30 minutes from its report for a second; app trees never wait.** A fix Anita is waiting on lands at once. This trades some of the shorter wait the evidence file promised for fewer runs.
- Full runs that failed on a test inside a landing: 4 logs in that period, about 2%. Splitting is rare, so it is kept small.

## Model and invariant
**When a round lets go, master's `sim/` is a state the full suite passed on.** Coverage is a comparison of `sim/` tree hashes (git's id for the folder), never "this tree was in the round".
- The ready sim trees are stacked in one separate checkout, `.tw-trees/round-bench`: a detached HEAD with no branch. The suite runs there once, on the top.
- For each tree the stack records the `sim/` hash after it. At landing, `landTree` rebases the tree as it does now. If its `sim/` hash equals the recorded one, the Rust row is covered. If not, the row runs as today.
- Trees still land one by one through `landTree`, a commit each. There is no second path that writes master.

Why nothing simpler:
- Rebasing each worker's branch onto the one before puts tree 1's commits in tree 2's branch. After a crash or a split, tree 2 would land tree 1's work under its own sentence.
- Detaching the last tree's own folder keeps its warm build, but a killed run leaves a worker's folder on other trees' code.
- Writing the "tests passed" stamp into the middle trees needs less code, but the stamp outlives the round and would let a middle tree land alone untested.

## The round, step by step
**0. Before anything changes** (`parseFinish`, `finishRound`): as today, plus one refusal: a sim tree with `--skip-checks` can't share a round with other sim trees.

**1. Each tree alone, no lock.** Park the changelog, commit its work, rebase onto the recorded base, as today. With two or more sim trees in the call, `testBeforeLock` runs, instead of the full suite: gates (with the tree's `gate.deletes`, as `landTree` passes it, or a missed delete only shows under the lock), the compile check (`agent_cargo.py check`, no cores claimed), and held saves when loading changed. Then its close check is joined.
- A tree that fails here is **set aside** and the others go on. Today it stops the whole call. This covers app trees too, so there is one rule. Being set aside is the tree's own state, apart from `failed`, which still means "the call stopped here". Every later loop skips a set-aside tree instead of breaking at it, so trees after it are still landed, removed and archived. Its close check may still be running: wait for it to exit before the call ends.
- One sim tree named in the call: exactly today's path, in its own folder with its warm build. Two or more named: every survivor goes through the bench, also when only one is left here or after a split. The choice is made once, from the call.

**2. Stack.** Take the bench; wait if another round has it, since that round's landing would move `sim/` anyway. Taking it also touches its build folder's modified time, so the hourly `park` sees it as in use and doesn't delete it while the round stacks. For each sim tree in order: check out its branch tip detached in the bench, then `rebaseOnto(bench, <top so far>)`, which settles the same conflicts a landing settles. No branch ref moves.
- A conflict: note the files, abort the rebase in the bench, set that tree aside ("conflicts with t1 in net.rs; finish it again once t1 is in"), and stack the next on the last good top. The tree itself is left rebased on master with its work committed, as any refused landing leaves it.

**3. One full run on the top**, by `landingChecks`' own Rust row with the bench as `dir`. Every bench run names `agent_cargo.py` by its full path: `holders` finds processes by the folder in their command line, and the row's relative path would hide an orphan.

**4. If it fails.** Count the rows of the bench's `agent-cargo-runs.jsonl` before the full run; only a row added since can name failing tests (a failed compile check, a kill or a refused core claim writes none, and the last row would be an older round's).
- Test names: rerun only those on the unchanged top (already compiled, so about the tests' own time). If they pass now, the test is unsteady: blame no tree, land no sim tree, name the tests.
- If they fail again, search the prefixes of the stack by halves for the first one where they fail, running only those tests (one run for 2 trees, at most 2 for 3 or 4). Every short run takes `--demand`, so a failure in the second suite can't be missed, and `--force`, so the limit on repeated failing runs can't refuse it. A test that doesn't exist yet at a prefix counts as passing there: the tree that added it is the one.
- No test names: run `agent_cargo.py check` on the top. If it fails, the trees don't compile together: the same search, with `check`. If it passes (killed, disk full, no cores), it is not a tree's fault: no sim tree lands; say so.
- Set the found tree aside, restack the rest, run the full suite once more. Cost for a normal failure: 2 full runs and 1-2 short ones, and the good trees land.
- If that second full run also fails, stop: no sim tree lands, and the message gives both sets of tests. The same tests twice means master itself fails, or the wrong tree was blamed.

**5. Land, under the lock.** App trees first, then the sim trees in stack order. In `onTree`, right after a sim tree takes `landing.lock` and while no sim tree of this round is in yet, compare master's `sim/` hash with the stack's base:
- Same: land them all. Commits that don't touch `sim/` (mid-build calls, notes, app landings) never force a run. They cost what they cost today: gates and typecheck again unless notes only.
- Different: let the lock go, repeat steps 2-4 there, take the lock again. `runLandingRound` is never started again, so an app tree already in can't be landed twice. At most `LAND_ATTEMPTS` times, then "land again". The long run never happens under the lock, whose 45-minute stale limit a split could pass.
- Still per tree under the lock: gates, typecheck (with its WASM build when stale), held saves when loading changed. Moving typecheck to the top as well is not in this task.

**6. If a tree fails under the lock**, the round stops there, as today. Master then holds a prefix never tested by itself, so once the lock is free and the WASM is paid, the full suite runs in the bench on master, with `--demand`: checked out at master the bench has no changes of its own, so `agent_cargo.py` would skip the demand suite. A pass is one line. A failure is printed first in the closing message with the trees that landed. Skipped when master's `sim/` hash is one the suite passed on, or another landing has moved it since.

**7. End.** Exit 1 if any tree was set aside, with its reason and its state line. Landed trees are removed and archived as today.

## Crashes and halfway stops
| Killed during | What is left | What repairs it |
|---|---|---|
| Steps 1-4 | Master untouched, no lock. Trees rebased, work committed, changelog parked | `finish` again. The next round finds a dead owner on the bench, aborts any rebase and checks out its own base |
| Same, with the test run still alive as an orphan | A cargo run writing in the bench | Before reuse, `holders(bench)` must list no `pid` line; else refuse and name it. Nothing is killed |
| Step 5, between trees | Some trees on master, a dead `landing.lock`, step 6 not run | The next landing takes the lock over, as now. A tree already in answers "landed already". The next sim landing's full run is on top of that prefix, so it tests it |
| Step 5, before the WASM handoff | Main WASM older than master's `sim/`, no marker | As today: `built.json` no longer matches, `new` warns, `agent-tree.mjs wasm` rebuilds it |

What landed is read from two places written per tree right after its merge: the log's `master is now` line and its `notes/landings.jsonl` row. New log lines: the stack (tree, hash), `round tests passed on <hash>, covers ...`, each `set aside <tree>: <why>`, each split run as `round split`. The full run keeps the label `quick check rust tests`, so old and new counts match.

## Changes, by file
- **New `checks/lib/sim-round.mjs`** (agent-tree.mjs is at 1,983 of 2,000 lines, so it may gain at most 17; if that isn't enough, move `ruffOwn` to landing-checks.mjs, which frees about 27): `buildStack`, `firstBad` (the search), `testRound` (steps 2-4), and taking and freeing the bench (owner file with a pid, build folder touched, orphan check). Git, rebase and suite runs are passed in, so tests need no Rust.
- **`checks/agent-tree.mjs`**: `testBeforeLock` (step 1's row choice), `finishRound` (set-aside per tree, stack, base comparison in `onTree`, step 6, closing message), `quickChecks` and `landTree` (drop the Rust row when covered), `parseFinish`, header. `addWorktree` and `linkTree` make the bench. `runLandingRound` and `ffMerge` stay as they are.
- **`checks/landing-checks.mjs`**: `landingChecks` gains the compile check as a row used only in a round, so the command lives with the others. Workers' rows don't change.
- **Docs**: `docs/orchestrator/landing.md` (the round, set aside, the 30-minute habit, at most four sim trees, all marked "trial until <date>, T-7322"); `docs/code-map.md`, one line.
- **The bench's build folder** is about 6 GB, like one open tree (60 GB free now). `park` clears it after an idle hour between rounds under its existing rule, so the next run is a cold compile (395 s against 57 s warm, measured in T-6687; T-6698 would fix that). No change to `park`.

## Readers (grep, 12-20)
| Thing | Read at | Owner |
|---|---|---|
| `testBeforeLock` | agent-tree.mjs:978 (def), :1660, :1890 (`land`, one tree, unchanged) | agent-tree.mjs |
| `quickChecks` | agent-tree.mjs:692 (def), :1095, :1646 and :1871 (dry runs, unchanged) | agent-tree.mjs |
| `failed` / `failAt` | agent-tree.mjs:1633, :1635, :1671, :1673, :1704, :1720, :1721, :1725, :1758, :1761, :1767 | `finishRound` |
| `landingChecks` rows | agent-tree.mjs:986, :1092, :1646, :1871; brief.py:353 and test_worker_allowlist.py:621 (the script's JSON: must not show the compile row); landing-checks.test.mjs | landing-checks.mjs |
| `ruffOwn` (only if moved) | agent-tree.mjs:652 (def), :705 | landing-checks.mjs |
| `runLandingRound` | agent-tree.mjs:1264 (def), :1674, :1888; landings.test.mjs:64; t5149-locks-settle.mjs:310, :332, :385 | agent-tree.mjs, not changed |
| `landTree` | agent-tree.mjs:1063 (def), :1681, :1893 | agent-tree.mjs |
| Folders in `.tw-trees` | agent-tree.mjs `list`, park.mjs, ops/worktrees.py:194, handoff.py:236 and :265: they show the bench, harmless. overlap.mjs:313 reads board trees only | - |

## Counting the trial (three days from landing)
A scratch script, `artifacts/trainworld/scratch/t7322/count.py`, started from `scratch/fast-agents/timeline.py`. Nothing ships.
- **Full runs per landed sim tree**: `quick check rust tests` lines over 30 s in `finish-*.log` (shorter ones are stamp hits), over `landings.jsonl` rows whose commit touches `trainworld/sim`. Before 1.18; pass under 0.6. Split runs and their minutes are listed beside it.
- **Lane busy**: finish logs' start to last write, overlaps merged, over the clock. Before 49%; pass under 35%. Leave release holds out.
- **Calls that landed nothing**: real finish logs with no `master is now`. Before 18%; pass at no more than that.
- Also report sim trees' wait from report to landing (the price of holding) and any failure from step 6.

**Stop during the trial:** land sim trees one per call. That is today's path, with no switch in the code.
**It fails:** revert the one commit (`sim-round.mjs`, its test, the round branches, the doc lines), then `agent-tree.mjs remove round-bench --force`. The one-tree path is what remains.
**It passes:** delete the count script, the "trial" wording and the "stop" sentence. Either way there is one landing path, `landTree`; a lone sim tree is a round of one that uses its own folder.

## Deletes
In this landing: a round testing each sim tree by itself, then again under the lock for every tree after the first. No symbol goes, so the builder's note carries no `## Deletes` heading (the gate refuses an empty one).

## Tests: `checks/sim-round.test.mjs`, temporary git repositories, a stand-in for the suite
Copy `ffRepo` and the `TW_TEST_ROOT` set-up from `landings.test.mjs`. Each must show:
1. Three trees stack in order; the recorded hashes equal the `sim/` hashes `landTree`'s rebase and squash give on the fixture master; no branch ref and no tree folder moved.
2. A conflict in the middle sets aside only that tree, names the files, leaves no rebase in the bench or the tree, and the third tree still stacks.
3. For each place the bad tree can be in rounds of 2, 3 and 4: the right one is found, short runs stay within the bound, exactly 2 full runs, the rest are covered, also when one tree is left.
4. Two trees that fail only together: the later one is set aside.
5. Unsteady test, a run that adds no row while an older failing row is there, and a second failure: nothing covered, no tree blamed. A stack that doesn't compile: the right tree found.
6. Master moving outside `sim/` keeps coverage; moving inside `sim/` drops it for every tree, and the restack lands no app tree twice.
7. A bench left mid-rebase by a dead owner is reused; one with a live owner is waited for; one with an orphan process is refused (a stand-in started the way the round starts it, so the full path is what's tested). Taking the bench makes `targetUse` call its build folder recent.
8. A later tree failing under the lock asks for the run on master, with `--demand`; a round that lands whole does not.
9. A tree set aside first, in the middle or last: every other tree is landed, removed and archived, its close check has exited, and the exit code is 1.

`landing-checks.test.mjs`: the compile row appears only for a round. The existing tests in `landings.test.mjs` and `t5149-locks-settle.mjs` pass unchanged.
**Done:** `node --test` on those three test files, `node trainworld/checks/t5149-locks-settle.mjs`, `gates.mjs --change tooling`, and a `finish --dry-run` of two sim trees by the orchestrator. The first real round is watched and its log read.

## The rest of the brief's list
- **What the player will see:** nothing. **Not asked for:** nothing visible to a player. **Edit time:** none.
- **Derived state:** the recorded hashes, in memory for one call only, compared before use.
- **Same limit as today:** a few Rust tests read files outside `sim/` (`pipeline/borders.json`); the existing stamp ignores that too.
- **Estimate:** one landing, 55-70 minutes with the fix round (45-60 before the check; its fixes are small and add no second mechanism). Similar tools' first builds: T-7272 18 min, T-7085 20 min. Builder Astra. Tooling is normally exempt from review, but this decides what reaches master untested, so give it one Opus review.

## Production files
- trainworld/checks/lib/sim-round.mjs#* (new)
- trainworld/checks/sim-round.test.mjs#* (new)
- trainworld/checks/agent-tree.mjs#testBeforeLock#quickChecks#landTree#parseFinish#finishRound#ruffOwn#runSteps#use (and the header comment; `ruffOwn` and `runSteps` only if `ruffOwn` moves)
- trainworld/checks/landing-checks.mjs#landingChecks#ruffOwn#use
- trainworld/checks/landing-checks.test.mjs#*
- trainworld/docs/orchestrator/landing.md
- trainworld/docs/code-map.md

VERDICT: simplest that keeps workers' trees untouched. Simpler still is no code and only the 30-minute hold, but every tree would still run the suite.
