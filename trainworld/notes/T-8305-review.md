1. **A refused ferry save leaves its new ports behind, and trying again adds more.** The fault was there before this diff, but the diff now tells the player "Not enough money", which invites the retry.
   - **Steps:** open a constructed ferry line's route, place a new port on the shore, and save with less cash than the port costs. The notice is right, but the port stays in the game as a blueprint port. The page isn't told, so it only shows after the next successful edit. Earn the money and save again: a second port goes in at the same spot, and the first stays as a stray that Construct all would charge for.
   - **Cause:** `addPorts` takes ports back only when a port itself is refused (`app/src/workers/clockDemand.ts:742-746`). `ferryRoute` then returns the money refusal with its ports still in (`clockEdits.ts:411-415`, charged at `sim/src/track/wasm/ferry.rs:86-91`). The refusal answer sends no map state (`clock.worker.ts:781-784`). The draft port keeps `node: null`, so a retry sends it as new (`ferryDraw.ts:1092-1096`). `addFerryLine` has the same gap if the line is refused after its ports went in (`clockEdits.ts:402-409`).
   - **Fix:** use one rollback for both edits. On any refusal, port or line, read the reason first, then take back every port added. Use `take_back()`, not `undo()`: `undo()` at `clockDemand.ts:744` leaves the ports on the redo list, so Redo would bring them back.

No faults found in the other areas, from reading the code only (nothing was run):
- **Price, charge and refund: PASS.** The quote and the edit use the same filtered stations, and removing an upgrade still refunds nothing.
- **Buttons: PASS.** Old parking at a bus station can still be removed. A complex of only bus stations loses a Waiting room button that did nothing, as planned.
- **Route refusals: PASS.** All five save paths read the reason, and it is captured before anything can overwrite it.
- **Size: PASS.** Nothing is bigger than it needs to be.

VERDICT: FIX 1
