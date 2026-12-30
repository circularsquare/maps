I read the code and ran nothing. The three earlier faults are fixed where the first review said, but two gaps remain, both around looking at a waiting city during the refresh. Paths are under `.tw-trees/t8350/trainworld/app/src/workers/`.

## Fixes

**1. The side calculation can overwrite the quiet solve's finished figures for a city. The code allows it; how often it happens depends on timing.**
- **Cause:**
  - A quiet solve has no barrier, so every cluster it re-solves except the last sends its final early (`demandWorkerPlan.ts:488`, `demandWorkerSolve.ts:675-681`).
  - `publishCluster` ends the side calculation only if that has already shown a round (`demandClientPublish.ts:831-835`, the `fshown.has(id)` test).
  - `publishRefine` steps aside only for a main solve newer than itself (`demandAside.ts:385`, `w.version > s.version`). The quiet solve is always older.
- **Why it is new:** until now a side calculation ran only when the main solve covered the city coarse or was for an older network. In both cases the side result should win. This is the first case where the main solve is fine and for the same network.
- **Player's path:**
  1. They edit cities in two separate clusters, both out of view.
  2. The quiet solve starts, and they pan to one of those cities.
  3. The side calculation starts downloading and opening the city's pack.
  4. The quiet solve's final for that cluster shows, fine and finished.
  5. The side calculation's round 0 then replaces the city's figures and marks it unsettled again. Its later rounds follow, until the whole quiet final lands.
- **Fix:** in `publishRefine`, also end when `w.svc === s.svc`, `w` covers the city fine (`!this.coarseIn(w, id)`), and the city's cluster final is in (`cityVersion.get(id) === w.version`) or `w` is over. Don't just move the `endFocus` call out of the `fshown` test: that would also end the side calculation of a held edit whose pack is still downloading.
- **Test:** start the side calculation in a quiet solve, publish the city's cluster final, then deliver side round 0. The finished figures must stay.

**2. A city can stay coarse and "calculating" for as long as the game is paused. Certain from the code, but the window is narrow.**
- **Cause:** the view-or-selection check is in `flush` (`demandClientSolve.ts:132-134`), but a settled view only runs `lodCheck` (`demandClient.ts:281-287`), which never calls `flush`. The city is already posted fine, so `lodApply` does nothing. No solve is running, so `refineAside` returns at `demandAside.ts:85`.
- **Player's path** ("Recalculate trips while paused" is off):
  1. The refresh begins opening the city.
  2. They pause within those seconds.
  3. The pack opens, and `refreshNow` puts the solve off.
  4. They pan to the city. The pan's own `flush` comes before the view has settled, so it still counts as not looked at.
  5. Nothing asks again until another pan or selection, or a 2-minute retry that finds the game running.
- **Selecting the city works,** because the selection effect calls `ensure`, which flushes.
- **Test gap:** the "paused" case (`demandKept.test.ts:420-448`) looks at the city before the pack opens, so it misses this order.
- **Fix:** have the level check end with a `flush`. Add a case where the pack opens while paused and the view settles afterwards.

## Your six questions

1. **The three fixes**
   - **Trips bar:** fixed for the cause (`demandClientPublish.ts:154-156`). Its test fails without the fix, because the earlier local edit leaves `localEdits` at 1.
   - **Looking at the city during the refresh:** fixed before the pack opens and while the solve runs, apart from the two gaps above. The tests cover those stages and would fail without it.
   - **Switching less detail off:** fixed. Its test would fail without it, since nothing would reopen.
   - **Misleading test name:** the "running, select=true" case also moves the view to the city. A city that is only selected still waits for the quiet final, because side calculations serve only the city in view. The first review asked for no more than that.
2. **The side calculation in a quiet solve**
   - **Against the whole quiet final:** it can't win. `asideOver` is false, so `withFocus` leaves it out and `endFocus` follows. It can win against a cluster's final (fix 1).
   - **Two at once:** no. There is one pool, and `endFocus` runs before each start.
   - **Memory:** not double. It holds the one city in the small side pool, as in an ordinary solve, and is off on small devices and after running out of memory.
   - **Minor:** `relevel` now calls it at every check. A side pool that fails for a reason other than memory can restart every 30 seconds until the solve ends.
3. **Entries in `edited`**
   - **Never cleared:** I found none. An entry outlives 15 minutes only while the city waits, and the first check after the refresh starts drops it.
   - **Cleared too early:** nothing that matters. If an entry goes early, the city reopens with an ordinary solve, as today.
4. **Trips bar**
   - **Missing end:** none found. The quiet solve starts no bar, and the side calculation's city is left out of the loading bars.
   - **Second start:** one rare case is left. If an edit changes nothing the solve can see (more trains on a line already at its maximum), `done` can report no local figures after the bar has ended. The next check then starts a new bar. The test at `demandKept.test.ts:473-479` accepts this. I would leave it.
5. **Old expectations:** unchanged. The diff changes only the fixture: the seeded `touched` times, and `done` split out of `solved`.
6. **Simpler forms:** no simpler model would remove these gaps. Both fixes are a condition or a call in existing code, with no new state. `refreshFine` is still on the edge, and I would keep it for the reason in the first review.

VERDICT: FIX 2
