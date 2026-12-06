**Re-review of `C:\Users\anita\projects\maps\trainworld\notes\T-5494-design-v2.md`**

E1-E9 are all applied as drafted, and they fix what the second review named. Two holes remain in the revised text, one in the stand-in rule and one in the score gate. Both are one-line additions to the note, but the first one can pay a held line on a half-done answer. Nothing was edited or run; this is from reading the code. No plan file was written, since this session has no write tool.

## What I checked

- **Text applied.** E1 (line 32), E2 (61-68), E3 (46-52), E4 (74), E5 (79-94), E6 (106), E7 (111), E8 (127-128) and E9 (146-154) are all in the note. The stray agent text is gone.
- **Citations.** Every one I opened matches the working tree:
  - `lineFigures.ts:27,35,36,105,111`
  - `clockFeeds.ts:66-71,205`
  - `clockClient.ts:948,952,966,1171,1173`
  - `clock.worker.ts:939-952,992,1046`
  - `regionMoney.ts:308`, `money.ts:213`, `points.ts:392-395`
  - `clockSnapshot.ts:497,610`, `worldDiff.ts:233`, `zones.ts:88-100`
  - `clockFollowUpOrder.ts:18,25`, `clockMain.ts:532,729-748,792`
  - `editNote.ts:220`, `fareEstimate.ts:104`
- **Version numbers compare.** The page's `world` only ever holds a state's whole-number version. The fractional patch versions (`clockClient.ts:792`) go to the tools' world only. So `first` and the worker's stamps are on the same scale.

## Finding 1, stand-in: FAIL (narrow)

- **The feed carries no page world version.** The prune rule at line 65 says "when a feed shows a line not pending at world version W". The list of what `demandFeed` carries (lines 21-32) has no world version.
  - `demandFeed` waits behind a follow-up, so a feed posted while the page was on version V0 reaches the worker after it has built V1 for an edit to line L.
  - If the worker takes W as its own version, it drops L's pre-edit entry. The next feed says L is pending with `first = V1`, there is no entry below V1, and L is paid its current entry. That is the T-2773 bug again.
  - Fix: `demandFeed` carries the page's `world` version, and the prune rule uses that as W.
- **Smaller: figures that land just before the edit are lost to the stand-in.** A feed posted at page version V0 with new figures is worked out on worker version V1 and stamped V1, so it can't be the stand-in.
  - The page would have paid L on those figures (`clockFeeds.ts:70-71`). The worker pays one result older for the length of the solve.
  - Fix: stamp an entry made for a feed with the lower of the worker's version and the feed's W.
  - Without this, the "cash matches across the whole solve" run can miss 1e-5 by timing.

## Finding 2, score gate: PASS, with two lines to add

- **Say that `workedFigures` goes out after every new worker world.** The gate needs `workedFigures.world` to reach `moneyWorld`'s version. The `inputs` list (line 80) names fares, run prices and outlines, not the world.
  - A new line is pending as "build", which is not in `pending` (line 32), so constructing it posts no feed. Track moved under a line with no solve posts none either.
  - If the worker replies only to feeds and `inputs` bumps, the score, the fare estimate and the edit note stay unsettled after such an edit.
  - Add one run to section 7: an edit that posts no feed.
- **Count only feeds posted under the current game stamp.** A feed posted between the worker's `restart()` and the page setting `gameStamp` is dropped with no reply, so its `seq` is never answered.
  - On "rebuilt" the resend covers this. On a real load nothing does until new figures arrive.
- **Trains split.** `heldCharges` (`clockState.ts:175`) holds no line number, so the worker must store the line when it books the charge (`clockDemand.ts:294`). This is small and fits the design.

## Rebuilt resend order: PASS

The code order is as the note says (`:1171` before `:1173`), and line 106 moves the resend after the stamp. `forgetSent` runs before both, so the resend is a whole feed.

## Findings 5 and 7: PASS

- **Finding 5.** Line zones also set the fare scale and run factor, which are cash. During the outline window the worker and the page's what-if readers can differ for a moment. The stage 2 comparison should wait until both sides have the same outlines, or it will report false mismatches.
- **Finding 7.** The worker will hold a second whole `WorldView` (edges, nodes, stations). Section 4 measures only the figures copy. Add the world copy to the stage 2 memory numbers.

## Verdicts

- VERDICT (E1-E9 applied, citations): PASS
- VERDICT (finding 1, stand-in): FAIL — the prune rule needs the page's world version and the feed doesn't carry it; with the worker's own version a held line loses its pre-edit entry
- VERDICT (finding 2, score gate): PASS, with the two additions above
- VERDICT (rebuilt resend order): PASS
- VERDICT (findings 5, 7): PASS
- VERDICT: FAIL — add the page's world version to `demandFeed` and state the reply after each worker world; no change of direction

**For Anita** (via the orchestrator)

These four are already in the note and still wait for her. I have no new ones.

Questions
- T-5494, region ledgers: while zone outlines load at different moments in the page and the clock worker, a new track's build cost (and a new line's trains cost) can sit in a neighbouring region for a moment. Cash doesn't change. OK? I'd say yes.
- T-5494, score timing: may the score on screen and on the boards update a moment after the trip figures, after an edit? I'd say yes.
- T-5494, edit timing: a changed line can be paid on its old figures moved onto its new stops until the page reports it pending. OK? I'd say yes; stage 2 measures the wait.
- T-5494, achievements: do they stay on the page? I'd say yes.
