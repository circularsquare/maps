I found two faults, and neither corrupts a save. Both come from the page treating "no answer" or "an edit is waiting" as if nothing were wrong. I only read the code and ran nothing.

## FIX 1: the colours or the pin vanish while the game quietly recalculates

**Where**
- `app/src/map/travelTime.ts:101-107` and `:125-134`
- `app/src/workers/demandWorkerQuery.ts:220,251`

**What the player does and sees**
1. The player makes an edit that ends at its local result, waits for the trips, and opens the travel map.
2. After 2 idle minutes (`REFRESH_IDLE_MS`) the whole network is quietly solved again. On a big save this can take a while.
3. If they pan or zoom during that time, the cities being solved lose their colours and hover. The key shows no "Updating travel times", so it looks finished.
4. If they click a new spot, the pin appears and then disappears. The key says "Click a spot on the map", as if the click had missed.
5. It corrects itself only when that solve finishes.

**Why**
- The quiet refresh leaves `demandUpdating` false (`demandClientSolve.ts:296`), so `available` keeps the old version and the page keeps asking about it.
- In the worker, `setUpPops` drops `held` for each population (`demandWorkerTools.ts:107-109`) and `state.current` moves on. `sameNet` and `kept` are then both false, and the answer is null.
- The selection questions have a fallback for this (`finalSource`). `travel` isn't one of them.
- The page then filters null answers out, draws what is left and sets the status to null. For a pin, it removes the marker.

**Same cause, two smaller cases**
- A zone being reopened at another level of detail fails `pool.travelOpen` (`:115`) and is skipped without a word.
- If the pin's question fails after an edit, `:103-107` removes the pin but leaves the old picture and its hover up.

**Fix**
- Treat null from an open city as "not now". Keep the last picture and the pin, and show "Updating travel times" (or "Calculating travel times" for a first picture).
- Ask again on the next `available` or `demandAskTurn`, which the effect already watches.
- Clear the pin only when the worker says there is no cell there. That needs a different answer from null.

## FIX 2: edits made while paused leave old times up as if current

**Where:** `app/src/map/travelTime.ts:168-169`

**What the player does and sees**
1. "Recalculate trips while paused" is off and the game is paused, with the travel map open.
2. The player deletes a line or flips its direction. The old colours and hovers stay, with no "Updating travel times".
3. A new click also gives times on the network from before the edit, shown as finished. This lasts until the game runs.

**Why**
- `pauseHolds` returns before `networkWorld` is set (`demandClient.ts:607,628`), so `networkWorld === finalWorld` still holds and `demandUpdating` is false.
- Only `demandHeld` says an edit is waiting, and `available` doesn't read it. `points.ts:113`, `achievements.ts:428` and `lineFigures.ts:29` all do.

**Fix:** add `!demandHeld.value` to `available`.

## Checked, no fault found

- **Direction: PASS.** Each search runs toward the pin's station, and each origin reads its own wait, ride and changes. One-way loops therefore count the right way round. Buses and ferries come from the cluster's current network. No flights or car legs are included.
- **Late answers: PASS.** `job !== current` and `turn !== wanted` are checked after every wait. The worker's clear message is always posted after the old questions and before the new ones, so an old spot's times can't be reused.
- **New game, load, tool change, trips off: PASS.** Each one closes the mode. A theme change doesn't reload the map style, so the picture stays.
- **Memory: PASS.** The workers' stored times are dropped on a new pin, a new network and closing. The picture, its source and its hover go on closing.
- **Page and clock worker: PASS.**
  - Nothing is sent to the clock worker.
  - A pointer move costs one array read and one water lookup.
  - The picture is rebuilt only when the camera stops or an answer comes.
- **Removed Rust export: PASS.** Nothing calls `IntercityApi.travel_walkable`. The standalone `travel_walkable` is still there and is the one used.
- **Demand bubbles: PASS.** The mode hides the canvas and never writes the display settings, so every way of closing brings them back.
- **Terrain wash: PASS.** It has the same pixels, place in the layers, opacity and redraw times as before. The installed MapLibre accepts `ImageData` and an image source with no URL. The water layer turns on with the mode when Terrain is off.
- **Simplicity: PASS.** One pin, one network version and one place that clears are about as simple as this can be. Both fixes are small changes to existing checks.

VERDICT: FIX 2
