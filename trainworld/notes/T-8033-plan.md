# T-8033 plan: the DemandClient fixes had no common cause

**Agreed (orchestrator, 12-27):** the refactor is dropped, landing 1 (four test cases) goes ahead after T-7916 is on master. The task's old goal is replaced in TASKS.md.


Read 12-27 on master (7dadb92b6). Nothing was built or played; `demandKept.test.ts` was run once and passes (12 s).
Paths without a folder are in `trainworld/app/src/workers/`.

**No-go on the refactor.** The fixes don't share a cause that one owner or one pure function would have removed.
**One small landing of tests is worth doing (about 35 minutes), then the task closes.** Without it, close now: nothing is broken.

## Diagnosis
Commits since 12-13 that count as fixes (landing log, else the word "fix" in the subject): **23 on demandClientPublish.ts, 11 on
demandClientSolve.ts, 25 different ones in all**. The task says 24 and 12; I could not find the one more on each.
24 are landed fixes and one (9e1bd751a) is a review fix on the 0.5.1.1 release branch. The branch's copies of T-7606 and T-7628 are not counted.
Sorted by reading the diffs of these two files and the task notes. Some could sit in two rows; each is counted once, where its fault was.

| What went wrong | Fixes | Which | Example |
|---|---|---|---|
| The rule for when to calculate, spread over files | 7 | T-7065, T-7621, T-6594, T-7080, T-7305, T-7336, T-7944 | T-7305: opening a save calculated the city in view twice, once in the focus pool and once in the load |
| Two places must agree on one fact | 4 | T-6641, T-7466, T-7606, 9e1bd751a | T-7606: the worker's record said a city's figures were kept, the sim had dropped them |
| An answer used for a question it wasn't for | 1 | T-7252 | Times of a part calculation were saved as a whole one's costs |
| Memory and downloads held or repeated | 3 | T-7423, a0009ab22, T-7187 | T-7423: a replaced calculation kept its whole network |
| Speed of showing or sharing out work | 4 | T-6963 (two), T-7009, T-7561 | T-7009: figures unpacked one kind of day per task |
| Other areas or new behaviour, passing through | 6 | T-6879, T-6956, T-7419, T-7173, T-7628, 0ed1c9348 | T-7419: the points rule changed elsewhere, so a call here lost one argument |

- **13 of 25 are the last three rows**: no state shared between the modules is behind them.
- **9 of 25 changed four lines or fewer** of these two files (added plus removed). The fault was elsewhere, such as fares, phone graphics or bubbles.
- `demandClientPublish.ts` ranks high because every figure on screen passes through it, not because it breaks most.
- I found no fix whose cause was one module writing another's field. That is finding 1's explanation, and the diffs don't support it.

## The seven "when to calculate" fixes are three separate questions

| Question | Fixes | Its owner today |
|---|---|---|
| Does the city in view need its own calculation? | T-6594, then T-7080 (a case it left out) and T-7305 (a side effect of it) | `focusTarget` (demandAside.ts), asking `unsettledZone` with `ownFigures` and `canEstimateZone`; the main pool's `roughSoon` asks the last two |
| How far is this game's load? | T-7336, T-7944 | `netOnItsWay` (demandClientPacks.ts) and `gameSolved` (demandClient.ts) |
| Is the quiet recalculation owed, and from when? | T-7065, T-7621 | `refreshOwed`, `refreshSoon`, `refreshNow` (demandClientPublish.ts) |

**The first question caused the most: three fixes, two of them following from the first.** The second is next with two.
Each fix already gave its question the owner in the last column. What a refactor would add now was added between 12-18 and 12-26.

**What the three had in common is that nothing tested them.** T-6594, T-7080, T-7305, T-7336 and T-7065 landed with no test.
T-7606, T-7621 and T-7944 brought `demandKept.test.ts`, which runs the real Solve, Publish, Memory and Cache modules. It covers the second question's
`gameSolved` half and the third. No later fix to those rules has been needed, but that is only three days, so it proves little.

## Why not the fixes the review proposed
- **Pull `covers`, `onlyCoarser`, `firm`, `wholeRuns`, `restarts`, `quickHold` into a pure module**: two fixes changed these (T-7621, T-7944). Both changed
  the rule itself; no two copies disagreed. `demandKept.test.ts` already tests them through real calls. It would be moved code.
- **Split `receive()`**: several fixes touched it, none because of its length.
- **Methods in place of writes to a sibling's fields**: no fix it would have prevented.
- **One function "this solve still runs"** for the tests on `rough`, `dead`, `refused` and `published`: the copies differ on purpose (a solve that lost a worker
  holds no edit back, yet still counts as running for the memory check). It would need a switch per caller.
- **One ending shared by `publish` and `keepLast`**: would have prevented one, 9e1bd751a, fixed the same day. The two differ in order and conditions.

## Landing 1, the only one: tests for the untested question
**Rule tested: a city in view gets its own calculation only when no load's card is up and it has no finished figures of its own.** The second
half of "how far is this game's load" (T-7336) goes in the same block. No production code changes.

Why it earns its place under "unit tests only when they save more time than they cost": the fault T-7305 mended reached players in 0.5.0.4. Mending it took Belgrade's peak
memory from 5,174 to 4,256 MB and its CPU down 37%. Only a benchmark showed it. T-7241 plans to change this same rule.

One block in `demandKept.test.ts`, on its `page()` helper, with the real `DemandAside` and the real `canEstimateZone` and `netOnItsWay` taken from
their classes, as the T-7944 block takes `holdDone`. `startFocus` is replaced by a counter, as the block above it does. Each case must show:
1. With a load's card up and no kept figures, the city in view starts no focus pool.
2. With the card gone, a reached city with no figures starts one. So does one with only an estimate (T-7080).
3. With finished figures of its own it starts none.
4. While stations have come ahead of a load's network and `gameLoadArmed` is still off, `flush` sends nothing, neither the waiting network nor the one in hand again. It sends once the network is in.

**Proof that the tests test something**: the builder puts each old condition back in turn (`canEstimateZone` always true; `ownFigures` true for an estimate;
`flush` asking `gameLoadArmed` alone), sees the matching case fail, and takes it out again. The report quotes the three failures.

**Stop rule**: if a case fails on master's code, stop and report it. Don't change the rule or the expectation.

## What the player will see
Nothing. No production file changes, so no figure, order of answers or memory peak can change. The build proves it by `git diff` naming the test file
alone. No figure comparison, game run or benchmark is needed. No strings, no changelog item.

## Readers
Nothing is moved or shared. The functions under test, by grep:
- `focusTarget`: demandAside.ts:184, 211, 258. Owner: DemandAside.
- `canEstimateZone`: demandAside.ts:248, demandClientSolve.ts:123. Owner: DemandClient.
- `unsettledZone`: demandAside.ts:213, 248; demandClient.ts:443; demandClientPublish.ts:572; demandProgress.ts:118; demandQueries.ts:368. Owner: DemandClientPublish.
- `ownFigures`: demandClientPublish.ts:562, demandClientSolve.ts:219. Owner: DemandClientPublish.
- `netOnItsWay`: demandClientSolve.ts:114, demandClientPublish.ts:484, demandClientPacks.ts:324, 553, demandQueries.ts:903. Owner: DemandClientPacks.

## Deletes
None.

## Edit time, derived state, goals, track rules
Nothing added, none, none made less true, 0 rows added and 0 removed.

## Production files
trainworld/app/src/workers/demandKept.test.ts

## Test files
trainworld/app/src/workers/demandKept.test.ts

## Size and order
The test file stands under both headings because `brief.py` starts from the first, and no production file changes.

About 50 test lines, 0 production lines. **Sonnet, about 35 minutes** (a guess: one block on an existing helper). Done when
`npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts` and the typecheck pass.

- **Waits for T-7916**: it changes `demandKept.test.ts` too.
- **T-8034**: shares no file with this. Free either way.
- **T-8042, T-8006**: they change `clockClient.ts`, which this doesn't touch. Free.
- **T-7241** changes the tested rule: this goes first, and that task then changes the expectation it means to change.

## Open call
The task's goal ("direct writes, the long `receive()` and the bag-mocked tests are gone") is not met by this and I would drop it. The orchestrator decides.

## Found on the way, not worth a task
`refreshNow` asks `gameLoadArmed()` where `flush` asks `netOnItsWay()`. From the code, a quiet recalculation whose timer ran out just as the account's newer
copy opened in place could calculate the old copy once more. It needs a timer ending in the short time between that copy's stations and its load message. Not seen anywhere.

VERDICT: simplest
