# T-7407 plan: money jumps after an intercity edit

**After the plan check, 12-21 (notes/T-7407-check.md, pass with fixes):** T-7407 is in TASKS.md, so "file it first" below is done. When you copy checks/t3303-local-fares.mjs to your scratch folder, its `./lib.mjs` import must point at this tree's `trainworld/checks/lib.mjs`. Change 9c (weekday extras drop with the riders who left until the whole solve lands) is approved.

## Context
Three players reported huge jumps in cash, debt or fare income. Neon's diagnosis (notes/T-7407-diagnosis.md) blames `dayResult`. I checked that path in master 77351ffe7 and it holds.

After an intercity edit, the quick local result removes riders from the old line but leaves their fare extras. The weekend figures then divide by the few riders left. The goal is that an edit can never make a line's fares explode on any kind of day.

## Read first
- **TASKS.md has no T-7407 entry.** File it before `brief.py` or `tasks.py start`.
- **One thing changes beyond the bug (9c).** Until the whole solve lands, weekday fare extra and crush load also drop with the riders who left. Master keeps charging the old line's full extra. Weekday riders don't change.
- **One claim in the diagnosis is wrong.** It says `endLocal` makes these figures final. A solve that ends locally opens no window (`demandWorkerSolve.ts:430`). The bad figures last from the local result to the whole final: 8 s plus the whole solve. The 4x clock cap can lift in that time (`lineFigures.ts:57-69`).
- **The link to the reports is likely, not proven.** By the diagnosis, the -300B report came 408 s after a final. That fits only if the player was reading money already booked. The debt report may be ordinary losses.
- **Goals:** none further away.

## Simplest model
**Invariant:** whatever is counted on riders (fare extra, base extra, crush load, day lean) keeps the share of those riders that a window leaves. On another kind of day it scales by the mean factor of the same purpose parts that make up that day's riders.

Nothing simpler works:
- **A cap or floor** hides a wrong figure and needs an invented limit.
- **Only changing the divisor** leaves the old lean on an emptied line: ghost weekend riders, and the lean can still explode.
- **Only patching the extras** leaves `dayResult` dividing by a total clamped separately from its parts.
- **Sending fare and lean blocks from Rust** still divides one leftover by another.

Track rule rows: 0 added, 0 removed.

## Changes
1. **`app/src/workers/marketWindow.ts` (new), `applyWindow`.** A pure function with no WASM. It takes over the two inline delta blocks in `figures`, with the same clamps and rounding, and adds:
   - **Share left:** the market's own riders after the window over before, per route node, held between 0 and 1. Added riders bring no extra until the whole solve, as on master.
   - The market's own fare extra, base extra and crush load are multiplied by that share. Other populations' extras are untouched.
   - `parts.lean` (all six blocks) is multiplied by the longer-trips part's share, for seg, board and alight separately.
   - Results stay in whole steps at each figure's own scale (`exactSum.ts`), so split workers still add up exactly.
2. **`demandWorkerTools.ts`, `figures`.** Calls `applyWindow` when there is a delta. It gets the market's own figures from `sumAll`, picking only the market population.
3. **`demandSums.ts`, `dayResult`.** Crush load, fare extra and base extra divide by the weekday sum of `parts.seg`. `arrive` divides by the sum of `parts.board`. A sum of 0 behaves as master does at 0.
4. **`docs/demand-runtime.md`**, window paragraph: one sentence with the invariant.

## Ratios of this shape
| Ratio | Can it blow up? |
|---|---|
| `fareX` in `dayResult` | Yes, and it is paid as cash. Fixed |
| `baseX` | Yes, but the money is capped at one base per boarding (`moneyRules.ts:258`). Fixed |
| `loadOfCrush` | Yes, shows as fullness. Fixed |
| `arrive` | Yes, feeds queues, not money. Fixed |
| `parts.lean` over the longer part | Yes, once the divisor alone changes. Fixed |
| `localStep`, `lv.now / lv.was` | Yes, if a line had almost no riders in the solved period. Lasts until the local result. Left alone, see Follow-up |
| `by`, `ratio`, `summaryOnDay`, `xferDays`, `stretchMoney`, `ownMoney` share | No: top and bottom come from the same source |

## Readers, each with one owner
**Owner `applyWindow`** (the delta and what it patches):
- `demandWorkerSolve.ts:484` (main local solve)
- `demandWorkerAside.ts:258` (side job, through `windowOn`)
- The other `figures` calls pass no delta: `demandWorkerSolve.ts:297, 618, 633, 646, 666, 694, 710, 752, 778, 859`

**Owner `dayResult`** (figures on another kind of day), called only by `dayViews` (`demandSums.ts:784`):
- **Fare extra:** `demandSums.ts:459, 688, 853, 895`; `demandSteps.ts:74, 79`; `demandFeed.ts:19`; `moneyRules.ts:151, 160`; `regionRules.ts:118`; `stretchMoney.ts:183`
- **Base extra:** `demandSums.ts:689`; `demandSteps.ts:74, 79`; `demandFeed.ts:19`; `moneyRules.ts:306`
- **Crush load:** `demandSums.ts:728`, then `bridge.ts:139, 632`
- **Arrive:** `demandSums.ts:726`; `demandSteps.ts:65`; `boarding.ts:54-66`

No reader needs an edit.

## Where the wrong money goes
- **Charged by** `clockMoney.ts` `settle` (:343), from `clockWorked.ts` `incomeNow` (:194).
- **Reached:** cash, the hour, day and region ledgers, and line profit lists.
- **Achievements:** line-profit ones can unlock wrongly, since they read today's fares (`achievements.ts:643, 649`).
- **Loans:** one bad day can allow or refuse a loan for a week (`loan.ts:57`).
- **Not reached:** points never read fare extra. Leaderboard profit uses the weekday (`account.ts:482`).
- **Old games:** wrong money can't be told apart, because ledgers keep totals with no cause. No repair.

## Deletes
- The three divisions by `r.seg[j]` and the one by `r.board[j]` in `dayResult`.
- Both inline delta blocks in `figures`.
- No switch, fallback or old path stays.

## What the player will see
Cash and fare income no longer leap up or down on weekends and holidays after a change to an intercity line. While trips are still being calculated, a line that lost riders also stops earning their extra fare straight away. No new text or controls.

## Not asked for
Nothing.

- **The diagnosis's logged warning is left out.** It needs invented limits, and the new ratio is a mean of bounded factors.

## Edit time and derived state
- **Edit time ok:** a few more passes over the market's route nodes, only when a window opened. No scan inside a loop, no skipped cache.
- **Derived state:** none.

## Production files
- `trainworld/app/src/workers/marketWindow.ts#applyWindow` (new file)
- `trainworld/app/src/workers/demandWorkerTools.ts#figures`
- `trainworld/app/src/workers/demandSums.ts#dayResult`
- `trainworld/app/src/workers/marketWindow.test.ts#*` (new test)
- `trainworld/docs/demand-runtime.md`

Check for open trees touching these before launch.

## Tests
**`marketWindow.test.ts`** copies the style of `demandWorkerQuery.test.ts` (plain throws, dynamic import) and runs `applyWindow`, then `dayViews`. Write the first case against master's `dayViews` before the fix and report the exploded figure.
1. A window takes nearly all of a segment's market riders. On every kind of day, each node's fare extra per rider is no larger than before the edit. On master the weekend explodes.
2. The same with a non-zero lean: no ghost weekend riders beyond the share left.
3. Commuters share the segment: their own extra is unchanged.
4. No delta: weekday equal to the bit, weekends equal to master's formula within Float32 rounding.
5. A window that adds riders: no extra is scaled up.
6. Two split parts added together equal the undivided result.

**One game script, run before and after the fix**
- **Save:** `artifacts/trainworld/perfbench/saves/asianita-day568-converted.save`. An earlier save of this game opened a window when lines were switched (notes/T-3600.md). I haven't confirmed that line 201 Taiwan is still in this one: use the longest running line if not.
- **Fare curve:** read it first. Bend it with a `fares` edit only if it is straight.
- **Script:** a scratch copy of `checks/t3303-local-fares.mjs` for sampling income, with `copyLine` from `checks/t1965-follow.mjs`. I don't know either check's current result on master.
- **Edit A:** copy the line and give the copy twice the trains. Wait for the whole final.
- **Edit B:** set the original's low-level trains to 0. This empties its night period while the line keeps running.
- **Record per line:** income on weekday, Saturday and Sunday before the edit, from local result to whole final, and at the final.
- **Stop and report** if, on the tree, a line's weekend income passes both its before and final figures while its weekday income doesn't.
- **Nothing else moved:** before any edit, weekday income equals the first run's, and weekends match within rounding.
- If master doesn't explode in 2 runs, stop and report the shape needed. The unit test still proves the fault.

## Done command
- `npm run test:ts --prefix trainworld/app src/workers/marketWindow.test.ts`
- `npm run check --prefix trainworld/app`
- `node <scratch>/t7407-weekend.mjs`
- `node trainworld/checks/gates.mjs --change fix`

**Budget row:** App logic. The "before" run is the reproduction and the "after" run is the one game run. The orchestrator runs the NYC figure diff at landing and should expect no change.

**Changelog:** area `fares`, `--fix`, through Neon first. Draft: "Fixed money jumping by huge amounts on weekends and holidays after changing an intercity line".

## Follow-up for the orchestrator
`localStep` can briefly inflate riders on an edited line. Its fares are held meanwhile, but its points may not be. I suggest a separate P3 task.

## Estimate
**75-90 min, one landing, for 0.5.1. Builder: Opus.** About 60 lines plus the test. T-5630 (47 lines added) took 54 min from launch to landing and T-5958 (239 lines) took 59. The two runs on the large save add the rest.

VERDICT: simplest
