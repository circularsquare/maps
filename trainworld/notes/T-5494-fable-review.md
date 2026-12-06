# Review of `trainworld/notes/T-5494-design.md` (money, points, shares and stars worked out in the clock worker)

The design's direction is right and its code citations check out, but it is not ready to build. It has eight gaps that would change saved money, region ledgers, stars or the score sent to the boards. Nothing was edited or run; this is from reading the code.

## What holds

- **Citations.** Every file and line reference I checked matches the working tree: `clockFeeds.ts` effects, `money.ts:159/195-451`, `clock.worker.ts:920-1014`, `clockMoney.ts:421`, `lineFigures.ts:97/115`, `goalRules.ts:14`, `protocolEdits.ts:486-512`, `clockFollowUpOrder.ts:18/25`, `zones.ts:88`, `clockState.ts:65`. I did not open `main.ts:1098`.
- **Scope calls.** Keeping the `mainDays` merge in `demandClient` and leaving achievements on the page are sound. `dayFigures` waiting behind a follow-up, as `riders` does, is right.
- **Run factors.** `buildState` already calls `applyRunFactors()` (`clockMain.ts:592`), so shares worked out in the worker remove today's wait of up to 2 s on the idle callback.

## Findings, most serious first

1. **The stand-in release rule is not the page's rule.**
   - The page releases a held line per line: only the lines of the cluster that landed (`demandClientPublish.ts:654`, `demandAside.ts:318`, through `linesSettled(ids, at)` at `lineFigures.ts:31`).
   - The design releases every stamped line on the first main-pool `dayFigures` whose `world` is at or past the stamp. `mainDays` is a merge of clusters solved at different networks, so one `world` per message cannot say which lines are solved.
   - A line across two clusters would be paid on a half-done answer when the first cluster lands, which is the bug T-2773 fixed.
   - Fix: `demandClient` passes the same `(ids, at)` it gives `linesSettled`. That also avoids a second copy of the signature rule (`lineFigures.ts:97` stays on the page for the label and the clock cap).
   - Not mapped at all: `finalWorld` moving with no new figures (`demandClient.ts:864`, `:868`), `demandStopped` (`lineFigures.ts:124`), and the load reset (`:105`). `figuresCurrent` must not go out on the early returns at `demandClient.ts:837` and `:842`.

2. **The score sent to the boards can be the pre-edit one, marked as settled.**
   - `scoreSettled` (`points.ts:375-389`) reads page demand signals. `pointsPerDay` and `incomeByDay` would now arrive a round trip later.
   - When a final lands, `figures()` (`account.ts:467-489`) and the `lastFinal` latch (`points.ts:392-395`) would pair "solved" with the old points and profit.
   - Fix: worker-sent figures carry the demand version they came from, and `scoreSettled` waits for it.
   - The same lag affects `editNote.ts:172,205` and `fareEstimate.ts:104`, which compare a page what-if with the worker's base.

3. **Stars can be missed.**
   - Today's effect re-runs when `marketComing`, `demandUpdating` or `figuresStopped` change (`demand.ts:383-386`). The design checks only when figures arrive.
   - If local finals land while a market is coming and the market then fails (`demandClient.ts:765`) or the solve ends without one, no new figures arrive and the star is never given.
   - The flag is also misnamed: the gate is `marketWaiting(AVERAGE_DAY)`. `marketDue` (`demand.ts:400`) is a different signal.
   - Fix: the page sends the gate when it changes.

4. **`cities` mixes two different figures.**
   - Points need each zone's raw `railTripsPerDay` (`points.ts:64`).
   - Stars need the `zoneView` split, which adds trips within the place from `book.own`, `book.apart` and the scales (`demand.ts:345-376`). None of those are in the listed fields.
   - Sending the `zoneView` trips would double count within-place rail in points (`points.ts:75`). The design must say the page sends the raw trips plus the finished split.

5. **A station-to-zone table does not cover upkeep by region.**
   - `upkeepShares` places every built edge's midpoint (`regionMoney.ts:209-216, 230`) and every 200 m piece of a bus route (`:161-180`) with the fine outlines.
   - With stations only, region upkeep ledgers drift. Cash does not.
   - There is also an ordering gap: a new station's zone arrives after the worker has its row. Until then its fare scale and run factor fall to "outside every zone", and the run factor drains cash. The design needs a rule for that window (wait, or use `cityWithin`).

6. **Whole-table messages undo T-4284 and defeat the worker's caches.**
   - `set days` fires on every merge during a solve. The page keeps its arrays, so each `dayFigures` is a structured clone of every line's loads, board, alight and arrive, for each kind of day.
   - The per-line caches go by object identity (`kept.kept(l.id, dm)`, `money.ts:208-210`; `coverFor`, `points.ts:217`). After a clone every line is new, so the worker that answers edits redoes every line on every publish.
   - It needs per-line deltas, as `income` and `points` have now (`order`). So "about 50 lines left" in `clockFeeds.ts` is optimistic, and the worker holds a second copy of all figures (memory on the Asia save).

7. **"Pure functions" hides an adapter.**
   - The rules take a `WorldView` with string ids, `lineStats`, `worldDiff` and module caches. The worker has `ClockLine` rows with numeric ids.
   - Either the page's state-to-world conversion moves somewhere both sides can use, or the rules are retyped. Neither is sized.
   - `baseTrips` snaps to the last value given (`BASE_SNAP`, `money.ts:358-366`), so results depend on call history. The parity target of 1e-9 cannot hold; 1e-5 (`SNAP_CHECK`) is the honest one. The verification section contradicts stage 2 on this.

8. **Superholiday days decided twice.**
   - The page decides which kinds are solved (`days.ts:90-110`). The worker would decide which are paid, and its holiday data loads late (`clockState.ts:76-80`).
   - If the worker says "near" and the page has no view, `incomeFor` pays that kind zero (`money.ts:167`).
   - Fix: `dayFigures` says whether the kind was made, as the empty `riders` message does now.

Smaller points:
- **Game stamp.** `dayFigures` needs the stamp the clock message has. The worker keeps figures and line numbers repeat between games (`clockMain.ts:743-748`).
- **Rebuilt game.** A resend is still needed after "rebuilt" (`clockClient.ts:1171`, `clock.worker.ts:1046`).
- **Cover.** `lineCover` must read the worked-out weekday income, not the held stand-in.
- **What comes back.** The design names only `MoneyState.lineMoney`. Shares, upkeep shares, points and cover must come back too, and putting them through `moneyPost`'s diff on every hour needs a size check (T-3803 was 2 MB).
- **Stray line.** Line 1 of the note is an agent's leftover message.

## Verification gaps

Add these cases:
- Edit a long line and compare cash across the solve.
- A game spanning two countries or time zones, which takes the per-line path at `clockMoney.ts:402-414`.
- A second game loaded in the same page.
- A side flip.
- A market that fails mid-load.
- Zone outlines arriving after figures.

The 3-day cash comparison needs the clock paused until finals, or it is not repeatable.

## Verdicts

VERDICT (citations and grounding in code): PASS
VERDICT (direction and scope): PASS
VERDICT (correctness of the stand-in, stars and score timing): FAIL — per-line release, the market gate and the board score each change saved or sent figures.
VERDICT (completeness: zones, message size, worker inputs, holidays): FAIL
VERDICT (verification plan): FAIL — the 1e-9 target cannot hold and the edit, multi-country and load cases are missing.
VERDICT: FAIL — revise the design for findings 1-8 before building; none needs a different direction.

**For Anita** (via the orchestrator)

Questions
- Zone placement: move the fine outlines into the clock worker, or send a table from the page? I'd move the outlines, because a table must also cover edge midpoints and bus route pieces, and leaves a window where a new station has no zone.
- May the score on screen and on the boards update a moment later than the trip figures after an edit? I'd say yes, as long as it never shows the old score as final.
- While an edit is being answered, an hour can be paid on the new network a few game seconds earlier than now. OK? I'd say yes.
- Should achievements stay on the page in T-5494? I'd say yes.
