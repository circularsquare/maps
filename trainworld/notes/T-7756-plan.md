# T-7756 plan: close

Counted again 12-28 on master b11793f8c, by reading. Nothing was run.

**Proposal: close.** The fault behind it is mended (T-6879, T-6956, T-6957, all 12-18) and what is left is small:
1. The review counted some 30 places. **Eight still ask which layout a line has**, and the rest go through helpers in game/lineRuns.ts (`figuresFit`, `runsOf`, `runStops`) that would stay either way, because they ask whether the figures are for the line's present stops.
2. Loads, boardings per period, alightings and arrivals already have one layout (one direction, then the other). Only two figures are added together: `boardings` (the day's) and `tripStarts`.
3. The change goes through the money, the points, the region split, the saved trip counts and the achievements. A place missed would put riders at the wrong stop with nothing failing.
4. Saved trip counts hold the added-up figure without its two halves for the purposes, so every player's game would calculate its trips again once.
5. A player would notice nothing else, and by the review's own guess 60-100 lines go and 30-50 come.

## The eight
```
game/moneyRules.ts:93-96    useByStop           asks dm.backCount
game/moneyRules.ts:217      lineBaseScale       asks its caller, moneyRules.ts:337 (st.backRun)
game/pointsRules.ts:124     pointsLine          asks st.backRun, after figuresFit
workers/demandSteps.ts:93   the early figures   asks now.backCount
workers/demandSums.ts:446   rowCounts           the layout itself
workers/demandSums.ts:455   foldReturns         the layout itself
ui/inspector/ComplexMap.tsx:43  ridersAt        asks whether the line has its own way back
game/carryLoads.ts:86       lineLoadsFor        leaves such a line's figures alone
```
The two that ask the line (`st.backRun`) and not the figures (`dm.backCount`) are both guarded: alightings of another length are passed over, and points are given only after `figuresFit`. No wrong answer found.

## When to open it again
If a second fault comes from this, do the small half first: `atStop` takes the line's figures and reads their own `backCount`, so no caller passes a yes or no. About 15 lines, 20 minutes, Sonnet, no saved figures touched. It isn't worth a landing alone; give it to the next task that edits moneyRules.ts and pointsRules.ts.
