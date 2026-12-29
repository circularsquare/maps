# T-8352 plan: undo still works after leaving Edit stops builds a crossover

By the track lead, 12-29, on master c64892148. Checked (`T-8352-check.md`, pass with fixes, worked in). Read, nothing run. Sim paths under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`. Rule rows: none added, removed or changed. The money comes back: Anita 12-29, "sure, the ctrl z can have the crossover go away and its full price come back."

## The answer
**Ctrl+Z takes back the player's last edit, whatever the game built because of it. A crossover the game built is taken back with the edit that needed it, and its price comes back. One that is still needed stays built.**

- Remove an end stop, Stop editing, crossover built for $40.1M. Ctrl+Z: the stop is back, the crossover is gone, the $40.1M is back. Redo: the stop is gone again, the crossover is built again and paid again; refused when the cash is short, as a redo that needs trains is today.
- Everything on the undo list from before stays there.
- Two stop edits in one go, the first needed the crossover: Ctrl+Z takes back the second one only, and the crossover stays built. The next Ctrl+Z takes both back.
- Construct, or any purchase the player makes themselves, still empties the list.
- A later Construct makes the crossover final too, since it empties the list.

## Cause
`finalize_line_crossovers` (`wasm/crossovers.rs`) builds with `EditMode::charged()`, and that is `EditHistory::Final`: undo and redo are cleared. The rule behind it (`docs/track-and-service.md`, "Removing constructed track refunds nothing"): a paid edit is final, "so undo never builds anything for free". With the price going back and forth with the step, that still holds.

## Change
The history already has edits the game makes after the player's (`HistoryMode::Off { with_edit: true }`, `Back.again`). An undo takes them back exactly first, then the player's edit, then makes them again where they still apply. The build becomes one of those.
1. **`wasm/crossovers.rs#finalize_line_crossovers`**: the build, and the cleanup of unused planned crossovers before it, are committed off the history with the edit. The build keeps its price (`EditPrice::Replacement(0)`); only the history changes. One mode for it beside `charged` in `wasm/edits.rs`.
2. **`world/history.rs`**: a `Back` made this way carries the exact price it was charged (one number). In `step`:
   - What is made again after an undo is decided today by the lines an edit sets, and track is never made again. Add, before that test: a build of a crossover is made again when that crossover still stands, planned, after the undo. Decided one crossover at a time.
   - "The same crossover" is its id, both end nodes and the start of its track (`edge_a`, `edge_b`, `end[0]`, as `is_auto_turnback` tells them): ids are used again. The build is made from the crossover as it is then, never from the copy kept at the first build.
   - The price of what is made again is worked out then, for all of it together (`partial_cost` before and after, on those crossovers and their end nodes). Not per crossover: two that share a junction would each leave it out. The step's charge is what was made minus what was taken back.
   - **Redo:** a build made after the undo is thrown away by a redo today. It is made again by the same test. Case: edit 1 lays a planned crossover, edit 2, Ctrl+Z, Stop editing builds it, redo.
   - `step_paid` returns the charge with the trains and refuses over the cash as now. Trains stay as they are: bought, never sold.
3. **Money below zero.** An undo's charge can be below zero. It goes to the cash and to the construction of the day of the undo. These expect a charge above zero (found by the check) and each has to take one below:
   - `workers/clock.worker.ts`: `bookCharge`'s condition (book when the charge or the trains aren't zero, since the two can cancel out), and the one that makes a save due.
   - `workers/clockWord.ts` (`Math.max(0, charge)`), `clockShares.ts` and `regionMoney.ts` (else the city goes on showing money it got back), and the money history's hover and bars (`MoneyHistory.tsx`).
4. With both lists empty nothing is kept, as today: there is nothing to undo.

**Stop and report** if an undo or redo leaves a crossover that is built but unpaid, or paid but not there, in any order of steps, or if step 2 needs more than about 60 lines (`history.rs` is 78 lines under the file limit).

## Why nothing simpler
- A build as its own undo step: the first Ctrl+Z would leave the line needing a crossover that is only planned, so it would stop running.
- Keeping the crossover and only putting the stops back: the undo is exact and the crossover cut the track it stands on, so the old line would have to be worked out again on other pieces.
- Leaving the crossover planned until Construct: the line would wait for it after every such stop edit.

## Tests
- Rust, extend `t6340_built_automatic_crossover_moves_charged_as_new` (`reach_tests.rs`): end stop removed, finalized, undo, redo: same save bytes and cash as before and after, and an earlier blueprint edit still undoes after it. Then two stop edits, the second not needing it: one undo keeps it built and paid. Then redo with too little cash: refused, nothing changed. Then the redo case of step 2, and two crossovers at one junction: the cash is the same to the cent after undo and redo three times over.
- Game, one run by real clicks on the scene library's built double line with stations: Edit stops, remove the end stop, Stop editing, Ctrl+Z, with a picture and the cash at each step, and the money panel at the end. If it doesn't reproduce in 2 runs, stop and report the shape you need.

## Readers
| What | Read by |
|---|---|
| `finalize_line_crossovers` | `workers/clockEdits.ts` (leaving Edit stops; `game/world.ts` after a stop or waypoint edit outside it), `clock.worker.ts#finalizeBeforeSave` |
| `Back.again` | `world/history.rs` (`can_undo`, `step_is_service`, `step`, `step_local`, `drop_done_steps`, `make_again`), `world/put_back.rs` |
| `HistoryMode::Off` | `wasm/schedule.rs`, `wasm/stations.rs`, `wasm/upgrades.rs`: unchanged |
| `can_undo` | `workers/clockWord.ts` (`noUndo`), so the page's button follows by itself |

## Edit time and derived state
Leaving Edit stops costs the same. An undo after it takes back and lays again only the crossovers built since the last edit. No derived state: the price sits on the undo step and goes with it.

## Deletes
Nothing. Docs: the "Removing constructed track refunds nothing" item in `docs/track-and-service.md` gets the exception. Changelog: one item, area track, `--fix`: "Undo works after stop editing builds a crossover, and gives its price back."

## Production files
- trainworld/sim/src/track/wasm/crossovers.rs#finalize_line_crossovers
- trainworld/sim/src/track/wasm/edits.rs#EditMode
- trainworld/sim/src/track/world/history.rs#Back#commit_edit#step_paid#step#make_again
- trainworld/sim/src/track/wasm/tests/reach_tests.rs
- trainworld/app/src/workers/clock.worker.ts
- trainworld/app/src/workers/clockWord.ts
- trainworld/app/src/workers/clockShares.ts
- trainworld/app/src/game/regionMoney.ts
- trainworld/app/src/ui/MoneyHistory.tsx

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6340`, then `test --full`; `agent_cargo.py wasm`; typecheck. About 90 minutes. Budget row "App logic", plus the Rust tests. Best after T-7911's last landing, which changes the same finalizer's crossovers.

VERDICT: simplest
