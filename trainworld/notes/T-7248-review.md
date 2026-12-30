Read-only review by hand trace; nothing was run. Paths are under `.tw-trees/t7248/trainworld/app/src/map/`.

**Faults**
1. **The ghost blanks when a spot turns out to be ordinary track while the pointer is moving** (`realSnap.ts:397-401`, with `:368-373`).
   - `finish(s, "off")` now calls `advance()` before `show(null)`. If a move is waiting in `next`, the new spot is already in search, so `real.active` is true again.
   - `show(null)` (`tools.ts:290-296`) then clears the ghost but skips `requestPreview`, so no ordinary ghost or stand-in replaces it.
   - The player sees the ghost and its figures vanish and flicker while sweeping where the router answers "off": drawn track missing from the graph (depot yards), a graph that failed to load, or a router error. Master kept the old ghost until rest.
   - Fix: set `s.phase = "off"`, call `show(null)`, then `finish`. `requestPreview` then draws its stand-in at the pointer before the next search starts.
2. **An older spot's route is priced to wherever the pointer is now** (`realSnap.ts:446`, `trackDraw.ts:322-325`).
   - `realReq` takes its end from `tk.hover` when the fit answers. On master a move dropped the spot, so the two always matched. Now spot A's fit can finish after the pointer has reached the player's own track.
   - The request then has A's corners but ends on that other node or piece. The player sees a kink or doubling back near the end, or a red ghost, with the wrong length and cost, until the next answer. On a long route that can take a second or more.
   - A click still lays the right track: `segmentClick` passes its own snap, and the key check rejects that price.
   - Fix: keep the hover snap on the point when `move` records it, and price with that. `streetReq` (`trackDraw.ts:314-317`) has the same older fault, so fix both together.

**Orders walked**
- **Move during search or fit:** the old ghost stays and the newest point waits. It goes when the fit ends or after 120 ms at rest. Correct except for fault 1.
- **Move during a price:** the next search starts at once, and the old price may still show. Correct except for fault 2.
- **Click during search, fit or price, same spot (under 4 px):** `next` and the timer are cleared, so nothing can drop the awaited spot. It lays that spot's route.
- **Click elsewhere, or straight after a move:** the old search is dropped and the click's own spot is searched. An older price may show meanwhile but is never what gets laid.
- **Leaving real track and coming back:** the spot, timer and price are dropped, and `droppedThrough` blocks late answers. The ordinary ghost shows, then a new search starts at once.
- **Tool switch, Escape, undo, network change:** `reset` or `begin` drops everything and settles any waiting click as null. Late router answers fail the `seq` test and late prices fail `acceptPrice`.
- **Answer after a newer one:** rejected by `shown.seq`. A temporary line keeps the older age, so a price on its way can still replace it.
- **Refused after priced:** the route and its figures clear, and red (or the plain line after a failed fit) stays. An older price can't cover it, and a click there is refused.
- **Street and real both on:** the toolbar and `streetSwitch` keep them apart for both rail and tram, so neither replaces the other's waiting price.
- **Promises:** I found no path that leaves a click waiting. The current spot's price can't be rejected as old, and every drop settles its waiters.

**Street ghost:** one small change. After a refusal and then a new temporary line, a price older than the refusal no longer shows. That is the right rule, and the rest is the same.
**Shared helper:** simpler than two copies. It is 29 lines holding only age and cancellation, and it removes the special case for "line". The state machine itself is not over-built.

VERDICT: FIX 2
