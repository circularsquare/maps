I read the code and ran nothing. Three things need fixing. Each breaks something the plan says stays as it is today. Paths are under `.tw-trees/t8350/trainworld/app/src/workers/`.

## Fixes

**1. After a whole solve, the trips bar can end and start again by itself up to 30 seconds later. Certain from the code; it needs a big save.**
- **Cause:** `refreshComes()` (`demandClientPublish.ts:154-156`) trusts `localEdits > 0` while a whole solve is about to set it to 0.
- **Timing:** workers send the bubble sums of off-screen cities after their results and before `done` (`demandWorkerSolve.ts:689-711`, `839`). The comment there says this took seconds on a big save, so the final can show first.
- **Player's path:**
  1. They make a city edit that ends locally, so `localEdits` is 1.
  2. Before the quiet solve runs, they make an edit that needs a whole solve (an intercity line, say) and touches a coarse city out of view.
  3. The final shows, the edit note settles, and `lodCheck` finds the city "waiting", so the bar ends (`demandProgress.ts:152-153`).
  4. `done` arrives and `solveDone` sets `localEdits` to 0 (`demandClientPublish.ts:561`), but nothing asks for a new check.
  5. The 30 s tick reopens the city and an ordinary solve starts with a new bar.
- **Today:** the check at the final reopens the city at once and the bar carries on. The plan promises this case stays "at once, as today".
- **Fix:** while `done` messages are missing, only `endLocal` should count: `doneBy.size < computeN ? !!cur?.endLocal : localEdits > 0`. This is also simpler. Calling only `lodSoon()` from `solveDone` would still leave a gap in the bar.
- **Test gap:** the new late-`done` test (`demandKept.test.ts:412-418`) calls `lodCheck` by hand, which hides the delay. Add a case with a local edit, then a whole solve whose final comes before `done`.

**2. A player who pans to the waiting city once the quiet refresh has begun sees coarse figures until that whole solve ends. Certain from the code; how long it lasts is not measured.**
- **Player's path:** edit Line 5 while looking at Toronto, wait 2 minutes, then pan to Cairo just after the refresh starts.
- **Cause:**
  - Cairo is already posted fine, so `lodApply` does nothing.
  - `refineAside` refuses because the running solve covers it fine (`demandAside.ts:87`, `coarseIn`). It isn't even called, because `relevel` calls it only when something changed (`demandLodState.ts:276`).
  - `refiningZone` is set, so the view says it is calculating throughout.
- **Today:** Cairo was normally refined before the refresh began (146 s in the measured scene). The quiet solve covers its whole group of 96 cities.
- **While the packs are still opening:** `flush` accepts the city as part of the refresh even if the player now looks at it (`demandClientSolve.ts:131`). If they also pause with "Recalculate trips while paused" off, `refreshNow` puts it off in 2-minute steps, so nothing is sent for the city in view. The comment at `demandLodState.ts:53` promises an ordinary solve for a selection here.
- **Fix, two parts:**
  - In `flush`, accept a `refreshFine` city only if it is not looked at now. Otherwise send the ordinary solve.
  - During a quiet solve, let `refineAside` also run when the city in view is still shown coarse (`roughZones`), and call it from `relevel` even with no change. `asideOver` is already false there, so the quiet final replaces the side result.
- **Tests:** pan or select after `refreshNow()`, both before the pack opens and after dispatch.

**3. Switching "Calculate trips in less detail" off can appear to do nothing for 2 minutes, or for as long as the player keeps editing. Certain.**
- **Cause:** `forRefresh` (`demandLodState.ts:81-84`) never checks that the city was edited. It holds back every coarse city wanted fine.
- **Player's path:** with less detail on, make a city edit, then switch the setting off within 2 minutes. `lodSwitched` wants many cities fine, but `lodApply` skips all of them except the one in view or selected. Each new edit restarts the 2 minutes.
- **Today:** they all reopen at the next check. The plan says this setting works "as today".
- **Fix:** add `this.edited.has(id)` to `forRefresh`, and clear `edited` in `lodSwitched` after `initFine`, which uses it for its order. Line 227 must also keep a city's `edited` entry while it waits. Otherwise a long pause passes 15 minutes and starts an ordinary solve only because time passed.

## Your six questions

1. **Coarse for good, or feeding money and scores**
   - **For good:** I found no path. Every postponed refresh sets its timer again. After a refresh refused twice, the city is already open fine.
   - **Editing every minute:** an edited city out of view stays coarse until 2 minutes after the last edit, and its coarse finals feed money, stars and goals meanwhile. Today it would be fine after the first edit. This is certain, but the plan accepts it ("the 2 minutes start again"), and the docs already count coarse cities like any other.
   - **Save and close:** safe. The cache key marks the city coarse and the save's list has it fine. The next load shows the kept figures as a stand-in, solves the city fine and writes over them.
   - **Pausing:** safe, except for the case in fix 2.
   - **Memory budget:** correct. `over` uses `openLevel`, so a waiting city pushes no other city out.
2. **City in view or selected first:** right before the refresh begins and after it ends. Wrong while it opens packs or runs (fix 2). Phones are fine: a waiting city is already in `fine`, so the phone rule still counts it as looked at.
3. **The set `leave()` remembers:** I found no stale entry. It is filled only when `leave()` returns true, which sets `refreshFor` straight after. Dispatch, `refreshNow` going ahead and `lodReset` all clear it, and a second `leave()` keeps it. The only wrong match is the looked-at city in fix 2.
4. **Trips bar:** it ends correctly after a local edit. It can start again by itself in fix 1.
5. **Test fixture:** right. Seeding `touched` matches `initFine`, and the diff removes or changes no old expectation. `initFine` also sets `madeFine`, which these cases don't need. I did not run the tests.
6. **Simpler forms:** the model is about as simple as it can be: one computed rule and one short-lived set. Fix 1 makes it simpler still. The set is on the edge: "gone fine and not looked at" could replace it, but an existing T-7621 test expects an ordinary solve for a city that is neither, so I would keep it.

VERDICT: FIX 3
