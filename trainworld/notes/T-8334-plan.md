# T-8333 A: the blueprint's price never holds up the next click

**Call made mid-build, 12-29 16:11 (orchestrator, to t8334):** Opus reviewed it: one real fault, trainworld/notes/T-8334-review.md in the main checkout. A price stopped right after the trial edit (history.rs:1443) goes back by roll_back alone, and writing a line twice flattens its hourly rates (line_tph): a running bus route with planned BRT lanes loses its midday rate, in the save too. The rule: every stop goes back by one way, the one that puts the recorded rates back as well (restore). Use that for the early stop too; if it can't be used before the services, keep line_tph beside line_broken and put both back in the one function. Look for anything else that writing a line and its inverse doesn't bring back (write_line_with_service and its callers) and name it. Tests: (1) the cut test on the scene of the review (a running 3-row bus route with planned BRT lanes, a second line on 5 rows), cut at every point, comparing the whole save, train timetables, the weekend service and undo; (2) the same cut with automatic crossovers on and a running rail line. Neon's review is still out: its points come by message if it finds any. Then the full Rust run, WASM, typecheck, app tests, gates. The computer is full: claim with --min 2. The count on the clicks is ours. Fate line as before.

**Call made mid-build, 12-29 16:11 (orchestrator, to t8334):** Neon's review adds one point (artifacts/trainworld/review/t8334-T-8334-code-written-20261229160508843621-neon.md, main checkout): priceRetry.answered runs on every 'edited' message, also for an accepted edit whose new state is still coming, so a price is asked at once for the old network, in front of the next click, and asked again a moment later. Ask again only when the edit left the version as it was (refused, nothing changed); a new version asks by itself and clears the retry. Check it against the code, mend it, and add the case to stopSign.test.ts.

**Call made mid-build, 12-29 16:46 (orchestrator, to t8334):** Second reviews (trainworld/notes/T-8334-review-2.md in the main checkout; Neon: artifacts/trainworld/review/t8334-T-8334-code-written-20261229163936541975-neon.md). The early retry is mended. The rates are not: both found the same loss on other ways back. (a) A refused trial (apply_checked_core takes the edit back with apply_raw(inv), history.rs:1561, and the ? at 1442 skips your branch), also when the sign stops route_cycle inside it. (b) construct_batch's sketch and unsketch (links.rs:289-352, turns.rs:457), which run before the snapshot, so the snapshot already holds flattened rates. Both are on master too: a blueprint's price alone can change a running bus route's midday rate there. So mend it once, where it starts: the inverse of writing a line brings back exactly what it overwrote. Opus's way: Op::RestoreLine carries the line's old line_tph slots and apply_raw writes them after put_line_with_service; then roll_back, unsketch, plans taken back and refusals are all covered, and the line at history.rs:1448 goes. Check first who else makes or reads that inverse (the undo list, the save if it holds undo, line edits by the player whose undo must still give the old rates back, mend.rs:116 which saves line_tph by hand and can then go) and say it in the report. If undo is written into saves and its form would change, stop and ask. Tests: both scenes in one network (3-row bus route with its own midday rate and planned BRT lanes, a line on 5 rows, a planned station that reaches a built crossover), cut at every point and also run to the end; a refused price; Construct all refused. Compare the whole save with an unquoted twin. Set the rates so that undo is really tested (Opus's last lines). See each fail on today's code first. Then the full Rust run: the review is done, so agent_cargo should allow it; if it refuses for lack of a review, say so in the report and stop there. WASM, typecheck, app tests, gates. Claim with --min 2. Fate line as before.

**Call made mid-build, 12-29 16:51 (orchestrator, answering t8334's question 1):** Yes to both: no second copy of the slots, RestoreLine reads all five through PERIOD_PLACE, and mend.rs keeps its own protection. Two conditions: line_data must fill x.tph from line_tph at the moment the inverse is made, never from a stored x.tph that may be older (Opus noted line_x.tph can differ after a rollback); and only RestoreLine does this: a player's own edit that writes a line with rows still spreads the rows over the slots as today. One test row where the two copies differ before the trial. Question: "The inverse already holds all five exact slots: Network::line_data stores slots 0,3,4 in tph and slots 1,2 in x.tph, even for three rows. May I read these via the existing five-row PERIOD_PLACE mapping on RestoreLine instead of adding a second copy of the slots to every Op? I prefer this because it keeps the inverse shape and size. The alternative is an explicit tph field. mend.rs writes directly with set_line and never runs an inverse, so I would keep its rate protection."

**Call made mid-build, 12-29 17:59 (orchestrator, to t8334):** The computer is full and will stay so for hours. If all your code is written and you are only waiting for cores: leave the queue and report now, with 'Left:' naming each check that hasn't run and its exact command. The landing agent runs the full Rust run, WASM and edit-work once for the round, our look agent does the game looks. If a small check has already begun, let it finish first.

**Call made mid-build, 12-29 18:22 (orchestrator, to t8334):** Third review, by Neon (pass) and Opus: trainworld/notes/T-8334-review-3.md in the main checkout, "Fault 1". One small fix is left. RestoreLine writes all five rate slots whatever the game uses now, so an undo after the last 5-row line is gone can put rates into slots that must stay 0, and the line then counts as having a weekend of its own. Fix in world/ops.rs: write a slot only if slot_worked(s), otherwise 0. One test with the review's five steps, failing first, that checks the unused slots are 0 after the undo. Run that test, the two you added last time and agent_cargo.py check, then report. The full Rust run, WASM, typecheck, held saves and edit-work stay with the landing.

Found by reading code and by counting in Anita's recording (play2-2026-12-29.json). No build or game run was made.

## What happens now

With the Build panel open, each edit asks the clock worker what the whole blueprint costs (`blueprintQuote`, game/quotes.ts,
250 ms after the edit). The answer is a trial of Construct all: apply, check, services, two whole tallies, then everything put
back with the services again (`trial_with_bill`, world/history.rs:505). A click that lands meanwhile waits for the end of it.

- 129 slow prices, 89 s of the worker. 39 of 164 clicks landed inside one and waited 16.7 s together, half of all waiting (33.4 s).
- `constructCost` (one selection's price, the same path) held clicks another 1.5 s.
- A longer pause before asking does not fix it. Replayed on her clicks: 16.7 s held now, 18.6 s with a pause of 1 s,
  12.9 s with 2 s, 8.1 s with 3 s. Her clicks are 2 s apart at the median.

## Rule

A price is a question the page can call off, as the hover over a stop is. The mechanism exists: `StopSign`
(workers/stopSign.ts), `callOffFor` before a posted edit, `underSign` in the worker (clockQueries.ts:151,177, which already
takes any question with a sign), `Hover::called_off` in the sim.

## Steps

1. **Measure the parts first** (about 20 min). In a Rust test on the scene of `blueprint_tests.rs`, print the `scans` laps of one
   `blueprint_quote`: `tw.reads`, `tw.apply_check`, `tw.services_begin`, `tw.costs_after`, and the same for the restore.
   `node trainworld/checks/edit-work.mjs master --saves typical` has the step `blueprint-quote` with instructions per function.
   Write the shares in the report. They decide where step 3 looks, and whether step 5 is worth doing.
2. **Page.** stopSign.ts: a `priceSign`; `signFor` gives it for `blueprintQuote` and `constructCost`; `callOffFor` calls it off for
   every kind in `GOES_FIRST`. Both questions can be out at once and share the sign: that is right, both are stale after an edit.
3. **Sim.** `trial_with_bill` looks at the sign between its stages: before the apply, after `apply_checked`, after
   `services_after`. Called off after the apply and before services: take it back with `roll_back` as `trial_light` does (no
   services either way). Later than that: the normal `restore`. `construct_batch` can place crossovers of its own, so
   `blueprint_quote` and `construct_quote` must release them as on their other early returns.
   **The restore must never see a sign that is down.** The settle (`world/settle.rs`, the round loop) stops early when
   `called_off()` is true, which would leave the lines wrongly timed. So read the sign into a local, end the question for the
   sim before the restore starts, and report "called off" to the caller from the local. The same holds for the settle inside the
   trial: if it stopped early the numbers are no price, and the answer must be thrown away.
4. **Asked again.** A called off price comes back empty. After an accepted edit the new world version asks by itself. After a
   refused edit the version stays, so quotes.ts must ask again once the edit is answered (`quoteTick`), and the same for
   `useConstructQuote`. Otherwise the old price stays for good. The price on screen stays meanwhile, as it does today.
5. **Only if step 1 shows services at over a third:** where the ops touch no line (`Begun::idle` already knows after
   `services_begin`), skip the services on the way back too. Same number, same refusals. Leave it out otherwise.

## Count that it worked

- Rust test: a sign that goes down at each look in turn (as `call_off` in world_tests.rs:785 does). After each, the network, rates,
  spans, phases, undo stack and money equal those before the question, and the next edit gives the same result as without it.
- Rust test: called off before services means 0 services rebuilt, counted with `scans`.
- Page test (stopSign.test.ts): an edit posted takes down the price's sign; a pointer move does not; a refused edit asks once more.
- edit-work: no step gets more work. `blueprint-quote` unchanged, or lower with step 5.
- On her next recording: "behind:question blueprintQuote" in `edited`. Expected from her clicks: 16.7 s falls to about 7-9 s when the
  sim notices within 200-300 ms, and lower if the first look comes sooner. (`LOOK_MS` starts at 200 ms because a look can wait for a
  busy page in some browsers. Don't shorten it for the hover questions.)

## Risks

- The restore under a sign that is down (step 3). This is the one that corrupts a game quietly; the first test is for it.
- `pay_owed` runs before the trial and is real work, not part of the question: finish it, never throw it away.
- During a fast run of clicks no price finishes, so the shown price can be several clicks old. That is already so today,
  since a newer world drops the answer. Construct itself is charged what the worker works out then.
- The quote must still equal the charge (T-5441, T-6788): those tests stay as they are.

## Corrections from the plan check (they win over the steps above)

- **Put the sign aside, don't end the question.** `underSign` ends the question itself and skips the answer only when that says the sign was
  down. If the sim ended it first, a called off price would arrive as a real one ($0 or empty). So: one small helper in the sim that sets the
  sign aside, runs a piece of work, and puts it back (down stays down). Use it round the restore.
- **`pay_owed` under a sign** can loop for ever or lose the sign. The four price questions that call it (`blueprint_quote`, `construct_cost`,
  `line_costs`, `move_plan_group_cost`) run it with the sign aside, then look at the sign once.
- **`blueprint_quote`** takes no answer from `construct_quote` for a refusal and prices the blueprint a second way. Called off: return at once.
- **The price on screen stays.** `useConstructQuote` clears it on an empty answer; a skipped question (`SKIPPED_QUERY`) must not.
- **Asked again on every skip.** Saving calls a price off too, and changes no version. So ask again when the answer is `SKIPPED_QUERY`, whatever
  caused it, in place of step 4's "after a refused edit". Not in a loop: once the message that called it off has been answered.
- **Tests:** extend existing tests in the two Rust files, or name the row of docs/track-rules.md (gate `checks/track-rules.mjs`).
  `stopSign.test.ts` cites docs/architecture.md "Workers".
- Before `edit-work.mjs`: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; before the report once more with `--saves big`.

## Production files

- `trainworld/app/src/workers/stopSign.ts`
- `trainworld/app/src/game/quotes.ts`
- `trainworld/sim/src/track/world/history.rs`
- `trainworld/sim/src/track/wasm/money.rs`
- `trainworld/sim/src/track/hover.rs`
- `trainworld/app/src/workers/clockClient.ts`

Tests: `app/src/workers/stopSign.test.ts` (new), `sim/src/track/wasm/tests/blueprint_tests.rs`, `sim/src/track/world_tests.rs`.
Docs: one sentence in docs/architecture.md "Workers" (T-8310 holds that file now: add it after that lands).
No builder's tree changes these four files (checked 12-29). T-8326's tree changes the file beside history.rs: rebase on it if it lands first.

## Commands

- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/workers/stopSign.test.ts`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test blueprint_quote`, then `... test --full`
- `node trainworld/checks/edit-work.mjs <tree> --saves typical`

About 3 hours. Astra builds, an Opus agent reviews: a wrong restore survives quietly.
