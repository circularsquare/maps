# T-7248 plan: the real-route ghost follows the pointer while it moves

**The task as filed is already fixed.** It says street and real-route ghosts rest up to a quarter second while trips calculate. That came from
notes/T-6479-plan.md line 123, "no caller passes `ghostWaits`". Both did, two days before: T-6772 (c4213ddc2, 12-18) passes it as a bare `true` at the end of
`client.preview(...)` in `streetSnap.ts` and `realSnap.ts`, and `ClockClient.ask` then waits 16 ms, not the rest of 50 to 250 ms. T-7248 can be closed on that.
What is below is the part of its goal ("Ghosts keep up with the pointer") still untrue.
**What a player sees now.** With "Snap to real world network" on, the ghost stands still while the pointer moves, trips calculating or not, and jumps once it has rested
0.12 s. `realSnap.ts#move` drops the spot at every move of 4 px and starts the wait again (`REST_MS` 120), so a moving pointer never asks. `drop` also throws
away a price on its way. The street ghost had the same fault until T-3263 and T-6772.
**Rule.** The ghost shows the newest route found, and a move never throws away one that is nearly done. A pointer at rest is never kept waiting by an older
spot.
**Change, in realSnap.ts.**
1. `move` asks at once when nothing is being searched or fitted. During a search or fit it keeps only the newest point (`next`) and starts the 120 ms timer:
   when that runs out the old search is dropped and the kept point asked. A real search can take up to 2 s, a street one a few ms, so without this a resting
   pointer could wait longer than today.
2. When a spot leaves the fit (price asked, or refused), `next` goes at once.
3. A price still on its way when the next spot starts may show, unless something newer already has, and never after the segment is placed or dropped. These are
   StreetSnap's `shown.seq` and `droppedThrough`. Put that bookkeeping in one small helper both snaps use rather than copying it; if that touches more of
   `streetSnap.ts` than `display`, `drop` and the answer's test, stop and ask.
4. A pointer off real track drops everything at once, as now. `click` skips the queue as in StreetSnap (`now`).
**Stays the same.** Which route is found, its price, the red ghost and its text, the spinner after 0.3 s, a click's result.
**Cost.** More searches in the router worker while the pointer moves, one at a time. One price at a time on the clock worker, as for streets (T-6772 "Edit
time"). No edit work.
**Proof.** Typecheck and one `play.mjs` run on a `?new=1` New York game with the real network shown: first click on a line, then move along it for 3 s in 8 px
steps without resting. Count ghost changes (`overlay.renderer.setPreview`), here and on master: by reading, master has about none until the end. Then a click
mid-move gives the same track as on master. Budget row: App logic.
**Docs, strings, changelog.** docs/ui-building.md "The route" ("the pointer resting 120 ms near real track") says the new rule; so does the comment at the top
of `realSnap.ts`. No strings. Changelog, track: "the ghost follows the pointer while you draw along the real network".

## After the check (this wins over the steps)
- Every move during a search or fit starts the 120 ms timer again, so a long search isn't cut off every 120 ms while the pointer moves. `click()` and a move within `SAME_PX` clear `next` and the timer, so the timer can't drop the clicked spot while it is awaited.
- `drop` also gives up a price on its way (`client.dropPreview()`) when the spot has already moved on to the next search: track the price by its `previewSeq`, as streetSnap.ts does, not by the spot's phase.
- An answer "off" and a failed fit count as shown answers with their own seq, so an older price that comes late never covers them. The failed fit's ghost here is "line", not "red": the shared helper must not take the kind for the age.
- Write the states and what moves between them as a short comment at the top of realSnap.ts, before the code.

## Production files
- `trainworld/app/src/map/realSnap.ts`
- `trainworld/app/src/map/streetSnap.ts`
- `trainworld/docs/ui-building.md`
