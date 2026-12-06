# Re-review of `trainworld/notes/T-5494-design-v2.md`

The v2 design cleanly fixes findings 3, 4, 6 and 8, but findings 1 and 2 are not cleanly fixed, and the rebuilt-game resend would be dropped. The fixes for findings 5 and 7 hold, with one new coupling from 5 and unsized stage-1 work in 7. Nothing was edited or run; this is from reading the code. No plan file was written, since this session is read-only.

Every citation in v2 that I opened matches the working tree. I did not open `main.ts:1098`. One citation is ambiguous: "the `lastFinal` latch (`:392-395`)" reads as `account.ts` but is `points.ts:392-395`.

## Findings 1-8

**1. Per-line release: not clean. FAIL**

The release paths are all covered now, because the page's `pending` list carries them. The rule that picks the stand-in is wrong in two ways.

- **`since` is the last change, not the first.** `lineFigures.ts:111` overwrites `since` on every change. The page freezes `settledIncome` from the moment a line is first held (`clockFeeds.ts:66-71`) and keeps it through later edits.
  - v2 pays "the newest entry made before its `since`".
  - Edit a line at version V1, let partial results land, then edit it again at V2. The newest entry before V2 was made between V1 and V2 from a half-done answer. That is the T-2773 bug again.
- **"Last 3 entries" can drop the settled one.** Entries are remade whenever a line's part of the base fares moves (`money.ts:213`), and the world version rises with every edit to any line.
  - Three more edits or publishes while a line is held, or before the page's `pending` arrives, push the pre-edit entry out. The page keeps it for as long as the line is held.
  - `demandFeed` waits behind a follow-up (`clockFollowUpOrder.ts:25`), so that arrival can be late.
- **Fix:** the page sends the version the line first became pending at. The worker keeps, per line, the newest entry from before that version, and drops older entries only once the page's feed has passed them with the line not pending. No fixed count.

**2. Board score: not clean. FAIL**

- **No acknowledgement when nothing changes.** `moneyCaughtUp` needs `workedFigures.seq` to equal the last posted `seq`, but section 3 says `workedFigures` is sent "only when a result changes".
  - A feed that changes only `pending`, `starsWait` or `made`, or brings equal figures, gets no reply.
  - Then `scoreSettled` stays null, the board is never sent, `fareEstimate` returns null and the edit note never settles.
  - The worker must always reply with the stamps, even with no lines.
- **The stamp misses inputs the worker changes by itself.** These are fares and other money terms, run prices, and zone outlines arriving in the worker.
  - With the same `seq` and `world`, `moneyCaughtUp` is true while the figures are from before the change.
  - One counter covers all of them. The worker bumps it whenever any input of the sums changes, sends it in the money state, and stamps `workedFigures` with it.
- **A reader that changes saved figures is not gated.** `chargeShares` splits a train purchase by `lineShares.peek()` (`regionMoney.ts:308`), called as the state arrives (`clockClient.ts:966`).
  - Today the page works the shares out from the new world on the spot. With worker-sent shares, a line constructed in that edit has none yet.
  - Its trains charge then falls to the build split or stays outside every region. Region ledgers drift; cash does not.
  - The worker already holds the charge (`clock.worker.ts:992`) and its own run shares, so it should do the trains split.
- **Other readers lag by a round trip.** These are display only: `profitEstimate.ts:59,68,84`, `stretchMoney.ts:69`, `today.ts:242` and `LineInspector.tsx:405`. The design should say whether each waits or accepts the lag.

**3. Market gate: resolved. PASS**

`starsWait` is `marketWaiting(AVERAGE_DAY)` and is sent on change. The worker checks its own `cs.stars`, as the handler at `clock.worker.ts:939-952` does.

**4. `cities` mixing two figures: resolved. PASS**

`regionRail` is `railTripsByRegion` (`points.ts:55`) and `starViews` is the `zoneViews` split. `goalsDue` needs only `final` and `split.train` (`goalRules.ts:14`).

**5. Zones: resolved, with one new coupling. PASS**

- Edge midpoints and bus route pieces are placed in the worker, and the `cityWithin` fallback covers the loading window.
- New: the page and the worker each load outlines at their own moment. For a while the page's `chargeShares` and the worker's upkeep shares can place the same track in different regions.
- Stage 1's worker-load check names only `clockSnapshot.ts`'s imports. The outline loader also brings `game/boundaries.ts`, with `dataUrl` and `patientFetch`, into the clock worker. Add it to the check and to the NYC timing.

**6. Message size: resolved in design. PASS**

Per-line deltas go by object identity both ways, and the worker keeps line objects so its caches hit. Byte counts wait for stage 2, as stated.

**7. Adapter and tolerance: resolved, with unsized stage-1 work. PASS**

- `toWorld` in the worker and 1e-5 throughout are right. `WorldView.version` is the worker's own (`clockSnapshot.ts:610`), so stamps compare.
- `stopsById` lives in `game/world.ts`, which imports i18n and page modules. `points.ts` imports i18n and `loading`. The rules need a module split before a worker can load them.
- `worldDiff` gets its changed ids from the page's `noteStep` (`clockClient.ts:952`). Without them it walks every node on each state (`worldDiff.ts:233`). Time this with `toWorld` on NYC.

**8. Holidays: resolved. PASS**

The worker uses the page's `made[k]` with `PLAIN_KIND`, so a kind is never paid zero.

## Smaller points

- **Rebuilt resend is dropped. FAIL**
  - `clockClient.ts:1171` calls `resendFigures()` before `gameStamp.value = msg.game` at `:1173`.
  - The effects run at once, so the whole feed carries the old stamp and the worker drops it. `restart()` has just cleared the worker's figures.
  - After a side flip or a rebuilt model with no new solve, income and points stay zero. Today's `income` message has no stamp, so this is new.
  - Fix: resend after the stamp is set.
- **Stray text: not resolved.**
  - `T-5494-design-v2.md` lines 1-9 and 143-151 are the agent's message around the design.
  - `T-5494-design.md` is still the v1 text.
- **Cover, what comes back, game stamp on the message itself:** resolved.

## Verdicts

- VERDICT (citations): PASS
- VERDICT (findings 3, 4, 6, 8): PASS
- VERDICT (findings 5, 7): PASS, with the additions listed
- VERDICT (finding 1, stand-in): FAIL — picked by the last `since` and kept in a 3-entry ring, so a twice-edited or long-held line is paid on a half-done answer
- VERDICT (finding 2, score gate): FAIL — no reply when nothing changes leaves the score stuck, and the trains charge split reads lagging shares
- VERDICT (rebuilt resend): FAIL — the feed is posted with the old game stamp
- VERDICT: FAIL — revise for findings 1 and 2 and the resend order; none needs a different direction

**For Anita** (via the orchestrator)

Questions
- Zone outlines for region money (T-5494): move them into the clock worker, or have the page send a table? I'd move them; a table can't place track midpoints or bus route pieces.
- May the score on screen and on the boards update a moment after the trip figures, after an edit? I'd say yes.
- After an edit, a changed line can be paid briefly on its old figures moved onto its new stops, until the page reports it pending. OK? I'd say yes; the length of that wait is not measured yet.
- Do achievements stay on the page in T-5494? I'd say yes.
