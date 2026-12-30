Read only: nothing was run, and the branch's test counts are its own. I found no order in which a crossover ends up built but unpaid, paid but missing, or refunded twice.

**1. The rule in every order: PASS**
- **Two edits, one undo:** the build comes off, the edit is undone, and the build is redone if the same crossover still stands planned (`world/again.rs:69-87`). Two undos and two redos also balance, because each redo entry keeps its own stack length.
- **Build between an undo and a redo:** the redo pops and refunds the build, then builds and charges it again (`history.rs`, `after.chain(built)`). A crossover on both lists is built once, as `build_again` skips built ones.
- **New edit after an undo:** clears redo as before. The rebuilt crossover stays under the new edit and is undone in order.
- **Shared crossover, later line, later free track or station:** these edits sit above the build, so they come off first.
- **Planned crossover built by hand:** Construct is still final and empties both lists.

**2. Price: PASS**
- The refund is the stored amount, whatever the day or city. A redo pays the price at that moment.
- Cash short on redo: the step is reversed and no cash moves. Sandbox never refuses, and still pays and refunds.
- **Nit A, `again.rs:80-83`:** the first build is charged the whole built-value rise, including re-pricing the track it cuts. `build_again` prices only the crossovers and their end nodes. If the two differ, an undo that keeps the crossover books that small difference as construction. Each entry refunds what it charged, so nothing accumulates. `wasm/edits.rs:180` puts such re-pricing at $0.001 to $220 on Anita's Asia save.

**3. Trains: PASS**
Undo never sells trains elsewhere: `settle_with` only raises the fleet. Keeping them is consistent, and a redo doesn't buy them twice.

**4. Saves and money: PASS**
- Nothing new is stored. Undo history isn't saved and a load clears it, so old saves are unaffected.
- Cash shown, the ledger, city shares, ledger folding, the Money tab and the bars all accept a charge below zero.
- The swapped worlds refund the same places the purchase was booked to.
- **Nit B, `ui/Cities.tsx:69`:** it tests `if (d.build)`, while the money history now ignores rounding dust. A build and refund on one day could leave a "Construction $0" line in a city's hover.
- **Already on master, `game/regionMoney.ts:82`:** building a crossover cuts its host track, and the new half counts as newly built. Near a city's edge, with a long piece beyond, much of the price can be booked to the neighbouring zone. The refund mirrors it, so undo is even. Worth its own task.

**5. History size and edit cost: PASS, not measured**
- Each build adds one inverse, a short list and one number. The list now survives Stop editing, so it grows until the next final edit.
- Leaving Edit stops does the same work as before. An undo just after it makes up to four full commits (build, cleanup, edit, rebuild) and can't take the fast local path. Before, there was nothing to undo there. One `edit-work.mjs` count on the big save would put a number on it.

**6. Shorter**
- The model is the simplest that works: one stored price on the existing follow-up mechanism. The identity check is needed because ids are reused.
- About 30 test lines could go. The "second undone before the crossover is built" and "terminal" blocks in `reach_tests.rs` are worth keeping. `a_shared_crossover_goes_with_the_line_that_needed_it` could run one `finish` value, and "both again / both undone" repeats what it covers.
- `Again::is_build` has one caller and could be a `matches!` there.

**7. Leftovers**
- **Unused planned crossover showing again:** a player can meet it, but rarely, since stop edits already clean up after themselves. It is a planned crossover no line uses, gone at the next close of Edit stops.
- **Its one cost:** `construct_all_ops` (`wasm/links.rs:399`) builds every planned piece, so Construct all in that window would build and charge for it. Master has the same gap, as its cleanup was an undo step of its own. Not a blocker.
- **Nit C, `history.rs:115` (`step_is_service`):** it looks only at the player's edit. If that was a train count and a cleanup sits above it, the undo brings the planned crossover back but counts as service only, so no new network is sent. The map would miss it until the next track edit. Fix: return false when a cleanup sits above the step.
- **No bar for a day with more refunded than spent:** acceptable, the hover shows it.
- **Still to do before landing:** the plan's game run with real clicks, pictures and cash at each step. The typecheck error also needs clearing with freshly built WASM.

VERDICT: PASS
