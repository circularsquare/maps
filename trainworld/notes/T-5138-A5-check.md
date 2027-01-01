# Check of T-5138-A5-plan.md, second reading
2027-01-01, by reading only: master `26b69b04e`, `tw-shared-maps` `06d075e`. "Plan N" is a line of the plan as rewritten. This replaces the first check; what isn't named here is settled.

**Landing 1 can be built as written, with one line added to its brief.** An edit let go at hand-over must leave nothing running. (a) Put the race inside what `parkedOn` is given: `parkedOn(Promise.race([download, letGo]))`. Raced outside, `parked` stays above 0 until the download ends, and meanwhile a new hour and `leave` skip the queue (`clock.worker.ts:147, 151`) while other messages run. (b) The abandoned `withMasks` must stop, as a ghost's does by `seq` (`clockGround.ts:735`): else it runs its preview again later, between other messages, and sets `masksComplete` for someone else's ghost.

## To settle before landing 2
1. **One order still loses an edit: the unsent change is in the slot, not in the memory.** Tab 1 closes with a change unsent, a friend builds, tab 2 presses Ask and gets the lock. Unsent counts the slot (plan 13), not same, so row 1 comes before row 3. If the own copy is made of tab 2's memory, tab 1's change isn't in it, and the old record is then settled. Row 1 must copy the side that holds the change: the slot's bytes when its write id isn't the memory's. Plan 44's "3 loads its bytes" holds only when the version is the same.
2. **`asked` must become `if free` once the turn comes (row 4).** Nothing says so. Else a page that once asked, then lost the turn asleep, wakes to `taken` and asks again every 5 s by row 6 with nobody pressing; if it is the owner's, it takes the turn back after 40 s.
3. Small: one save at a time in row 2 (every check during a slow last save would start another); `marked` (46) lacks `done`, and nobody checks for that map afterwards; when a load ends without a connection, row 8 must use "same" as it is now, not as the last answer had it, or the gate stays shut.

## The earlier orders through the new rows
- 1, killed with a change unsent: friend gone, row 1; friend building, row 1; woken and someone else first, 5 then 1; line drops while opening, 8 builds. One answer each.
- 3, menu: last save with `done`, else the start menu by row 2. `stay` with that save still on its way: 4, then the turn goes, then 5 or 1. Nothing lost.
- 7, edits only on screen: written first (44, 46, 61). If storage refuses, the gate stays shut and Download works. 8, own copy in the queue (58): no edit falls between.
- 2, 4, 5, 6, 9 to 12: answered, 6 but for point 1 above. Nobody is left stuck, and nobody writes over another's version.

## The two server gaps
Not one line, but about five, and better than both page-side rules: **let the page choose the turn id.** `want` carries a fresh random id in `turn`, stored beside the slot first; `turnStep` keeps it in `twTurnWant` and grants with it (lines 121, 137, 155) in place of `noriRandom`, checked by `twDeviceRe`. A lost answer then needs nothing: the next check with that id says `yours` (`holds`, 115). `done` with that id works whether the request still waits or was just granted. Today a `done` after a grant whose answer was lost is ignored, and the turn sits up to 3 minutes with a page that doesn't want it. Account and device must match as now, so a chosen id opens nothing. Don't hand the id to a plain check without one: two tabs share a device.

## `done` alone, not on the newest version, nothing unsent
Safe. All it can drop is clock time on an older version, which could never be saved. It needs "unsent" to count the slot (it does), and the worker to decide it in the queue, after the edits before it.

## Clock-only saves
- Needed beside hand-over: closing the page sends nothing reliably. While hidden the clock stands still unless "Run in background" is on (`game/clock.ts:104`), so a save on hiding is complete.
- **Every 10 minutes is enough, not 2**; edits keep today's 2. Also on hiding if the last save is over 2 minutes old, and always at hand-over and on leaving. A close then costs at most 10 minutes of clock, no edit, and only if someone else builds before that player is back: their slot still has it.
- The sizes: 1 MB is the big save (1,036,521 bytes; the typical one is 113,626), and 6 MiB is the server's limit, so no save is 20 to 30 times that. Every 2 minutes is 3.4 MB an hour typical, 31 big, 180 at the limit. At the limit 2 GB is gone in about 11 hours, and then real edits are refused too (`daily`). Every 10 minutes: 0.7, 6 and 36 MB.

VERDICT: simplest
