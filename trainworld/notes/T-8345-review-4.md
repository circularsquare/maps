I read the code only. I ran no tests, typecheck or game. The faults from reviews 2 and 3 are gone, and two small faults remain in `game/lineFigures.ts`. Paths are under `trainworld/app/src` in the tree.

## To fix

**1. The 8 s fallback can release a changed line before its network was sent, so an achievement can be judged on mixed figures** (`game/lineFigures.ts:173-178`)
- **Cause:** the clock worker sends the network only after 500 ms without an edit, with no follow-up or owed service work left (`workers/clockDemand.ts:858-863`, `workers/clockPanic.ts:143-145`). Until then it re-arms. The page's check takes "no network after 8 s and nothing updating" to mean none is coming, and settles the line.
- **Player's path:**
  1. With trips final, cut the trains on a long line that loses money.
  2. Straight away draw track or blueprints for over 8 s, without a pause long enough to send the network. Those edits mark no running line.
  3. At 8 s line 176 settles the line. `figuresCurrent` turns true with the old final still in `settledDemand`.
  4. `achievements.ts:673-703` works out profit from the old riders' fares minus the new, lower running cost. The long-line profit step (`pearl`) or Money train can be awarded wrongly. Raising service a lot does the same for Money pit.
- **Certainty:** the early release is certain from the code. How often a player edits that steadily is a guess, so I'd call it narrow. The timer is older than this change, but awards now rely on it.
- **Fix:** store the wall time of the last world state in `world.subscribe`, and make line 175 also retry while that is under `NO_SOLVE_MS` ago. Still compare `networkWorld` with the line's own `version`, so a later rename can't release a line whose network is held for borders. On a very slow follow-up with no new state for 8 s, this narrows the gap but doesn't close it.

**2. Weekend service is in the line signature, but demand never reads it** (`game/lineFigures.ts:139`, `st?.restTph` and the weekend half of `st?.daily`)
- **Cause:**
  - The network's trains per hour are weekday only (`sim/src/track/service/lattice.rs:525-529`).
  - A weekend-only edit goes into `recomputed`, not `demand` (`sim/src/track/world/settle.rs:325-328`).
  - `weekendShare`, `weekendShareAll`, `rowWeekend` and `setDailyWeekendSame` ask for no snapshot (`workers/editTraits.ts:144-161`).
- **Player's path:** change a running line's weekend percent. No new riders are coming, yet the line says calculating, its pay is held as changed, and score and achievements wait. That lasts 8 s when idle, or until a running solve ends plus up to 8 s. With trips held while paused, it lasts until the game runs. If a solve is running, the line can also count towards the clock cap.
- **Certainty:** certain from the code. It ends late; I found no case where it hangs for good.
- **Fix:** drop `st?.restTph` and use `st?.daily?.[0]`. This goes against the plan's "on weekends" (line 184), but the field protects nothing: achievement profit uses weekday running cost only (`lineRunningADay`).

## Your questions

1. **Order of messages:** apart from fault 1, I found no order that awards on mixed figures or loses an award for good. I followed:
   - delete just before an old final, delete with the check queued, delete then undo, and deleting the last line
   - rename, recolor and blueprint
   - pause with held trips, and a save opened with final trips
   - late attractions and drawings, and borders or zones loading
   - a refused solve
2. **Other new signature fields:** `tphP`, `stopRuns`, `stopOnly`, `backRun` and the weekday half of `daily` all reach demand and settle by its final. An exact timetable move that leaves demand unchanged may show the same 8 s wait, which is minor.
3. **`networkWorld` on arrival and the microtasks:** I found no older network settling a newer world. Retries keep the first stamp, and all three microtasks check `lastSnap === s`. A failed zone boundary load can't strand a line, because `loadFootprints` catches the error (`workers/cityReach.ts:72`).
4. **Work per edit:** fine. The signature is rebuilt only for lines whose row or stats changed, and `figuresCurrent` is a constant-time check.
5. **Tests:** they look real. The only existing line changed in `demandKept.test.ts` adds `client` to a helper's return value, and no old expectation changed. `achievements.test.ts` is new in this task. Its earlier cases are still there, but I did not compare them line by line. Neither fault above has a test.
6. **Simpler forms:** no redo needed. One owner in `lineFigures.ts` is the simple model, and fix 2 makes it smaller.

**On the edge:** if a line shows as not running for one state while its service work is owed, then returns unchanged, `lineGoneAt` could hold awards until the next edit that changes demand. I found no player path to it, so I don't count it.

VERDICT: FIX 2
