# T-7899 plan: a crossover's price counts its junctions wherever it's shown

Written by reading only, on the code of tree `.tw-trees/t7892` (T-7892, uncommitted, in review). Build it after T-7892 lands. If the review changes `lay_used`, `lay_specs` or `sketch_pending`, check that `Laid.ops` still holds only the crossovers' own ops when the planner returns. This plan rests on that.

## 1. The diagnosis against this code

It holds: three places add up `edge_cost` (`plan_crossovers_for_edit_inner`, `check_detour_offer`, `finalize_line_crossovers`), and the money is taken by `commit_edit`, which counts the junctions. Four points differ from it or are missing:

- **`total_cost` before and after is the wrong tool.** It walks every edge, node and crossing. The two whole sums an edit used to make took 412 ms a click on Anita's North America save (notes/T-6562-plan.md). `TrackWorld::trial` gives the same difference from the parts touched, and is what the manual crossover's preview already shows.
- **`before` can't be taken around `lay_input` any more.** `lay_used` can lay, take off and lay again, with the line sketched inside. The price has to be taken after it.
- **The "Built" notice counts trains twice.** Constructing a crossover can make a line need more trains (the test `t6340` does). `finalize_line_crossovers` answers with all the cash that went, trains included, and the game also says "bought trains" in its own notice, because `finalizeLineCrossovers` has no `constructionNotice`.
- **An edit refused for another reason than money is called too little money.** Any refusal of the commit answers as unpaid. The diagnosis's fix would then say "($0)".

## 2. The model

**Invariant: a crossover's price is what the player pays for its new blueprint: the network's cost rise minus the constructed track's (which can fall where it is cut, and is not paid back). One rule works it out, the edit's own, and nothing adds up `edge_cost` for it.**

- An offer asks a trial of the crossovers alone.
- Finalizing asks the edit that pays.

## 3. Changes

**`price_laid(&mut self, laid: &mut Laid, verified: bool) -> f64`**, new, in `wasm/crossovers.rs` beside `sketch_pending`:

1. `unsketch_laid(laid)`: the line and the crossovers come off. Anything the caller sketched first (`pre_ops`) stays on.
2. Where `shown`, `self.w.trial(Op::Batch(laid.ops.clone()))` and `cost_after - cost_before`, else 0. The ids are still held, so the ops can be laid again as they are.
3. `release(&laid.nodes, &laid.edges)`.

`shown`, worked out inside, is `verified && !self.auto_crossovers && self.dry.is_none()`. With automatic crossovers on, the offer is laid without asking, and a dry run (a hover) only asks whether there is an offer. Nobody sees either price, so neither pays for one.

If the trial is refused, the price is 0. The app already words an offer with no price (`crossovers.offerPrompt`, `crossovers.detourPrompt`), and accepting it gives the edit's own refusal, as today.

**`plan_crossovers_for_edit_inner` and `check_detour_offer`**: the `edge_cost` sum, `unsketch_laid` and `release` become one call to `price_laid`. In `check_detour_offer` it stays after `after` is worked out, which reads the sketch.

**`finalize_line_crossovers`**:

- The `edge_cost` sum and the cash test before the commit go. `commit(op, EditMode::charged())` already refuses with nothing changed when the money is short, and sets `money_short`.
- Refused with `money_short` set: answer `[0, 0, count, need, stay_bp, cleaned]`, `need` being `money_short`'s.
- Refused for anything else: the crossovers are still in the blueprint, so they count there: `[0, 0, 0, 0, stay_bp + count, cleaned]`. No false note about money.
- Done: `built_cost` is the edit's construction charge (`self.last`'s `charge`), without trains. `cash_before` goes. The trains keep their own notice.
- The comment above it says what `unpaid_cost` is: all the edit needs, trains included.

**Deletes:** three `edge_cost` sums, the second cash test, `cash_before`.

## 4. The three things to watch

- **Not mixed with trains or other blueprints.** The trial holds only the crossovers' ops. The line's sketch is off by then, `pre_ops` are on both before and after, and a trial builds no services, so no trains are bought in it.
- **No walk over the whole map.** `trial` uses `partial_cost`: the pieces and nodes touched, plus one pass over the flat crossings on each side. The ops are splits, pieces, links and nodes, all of which take that path. It falls back to the whole sums only if a touched node is a station, which a crossover's end isn't. The work is one hover of the manual crossover tool: 2 to 9 ms at the median for track previews on the New York save (notes/T-5278.md; not measured on the big save). It happens once per offer shown, never on a hover or with automatic crossovers on. Finalizing adds nothing: its commit already reads the kept costs.
- **Short money.** The figure is `money_short.need`, the same number the refusal compared with the cash, so it is always more than the player has. When the crossover also makes the line need trains, it includes them. The note then names more than the crossover alone, because that is what the player must have.

## 5. What the player sees

- The offer, with automatic crossovers off: about $20.1M where it said $1.3M (the diagnosis's figures). The Build tab and Construct ask the same.
- Leaving Edit stops with too little money: the full price, never one the player has.
- "Built 1 crossover for ...": the crossover alone. Trains stay in their own notice.
- One case stays apart: a new crossover ending on a junction that is still blueprint for another crossover. The offer leaves that junction out, since it is already in the blueprint's price. Whichever is constructed first pays for it.

**Strings: none change.** Same keys, other figures: `crossovers.offerPromptPrice`, `crossovers.detourPromptPrice`, `crossovers.notEnoughMoney`, `crossovers.built`.

Changelog, one raw item: `--area track --fix`, "fixed crossover prices leaving out the junctions at each end".

**Stops and waypoints:** both go through the same two planners, so both get it.

## 6. Readers, saves, undo

- `CrossoverOffer.price` is read by `crossover_offer_info` only, then `clock.worker.ts` `readOffer` and `crossoverOffer.ts`. No app change.
- `finalize_line_crossovers`' six numbers are read by `clockEdits.ts` only (`built`, `cost`, `unpaid`, `unpaidCost`), then `world.ts`. The order stays. A refusal for another reason now answers as no edit there, or as the clean-up alone.
- `last_charge()` still holds construction plus trains, so the ledger and the sound don't change.
- Saves and undo: nothing stored. A refused commit restores the network, and a trial rolls back.

## 7. Production files

- `trainworld/sim/src/track/wasm/crossovers.rs#price_laid#plan_crossovers_for_edit_inner#finalize_line_crossovers`
- `trainworld/sim/src/track/wasm/detour.rs#check_detour_offer`
- `trainworld/sim/src/track/wasm/detour_tests.rs#t5055_detour_1_5x_length_offer_accept_and_decline#t5420_offer_with_two_crossovers_on_one_piece`
- `trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6340_built_automatic_crossover_moves_charged_as_new`
- `trainworld/docs/track-and-service.md`

## 8. Tests and done

Extend existing tests only:

1. `t5055_...`: on a copy with `auto_off` (so accepting lays nothing beyond the offer), `total_cost()` rises by the offer's price when it is accepted, to 1e-6, and the price is more than the crossovers' `edge_cost`. Reading the offer makes no whole cost sum (`Scan::TotalCost`).
2. `t5420_...`: the same equality for two crossovers on one piece, also with `auto_off`.
3. `t6340_...`: **one expected result changes, approved here:** `finalized[1]` was the crossovers plus `last_trains` and is now the crossovers alone. Then, on a fresh copy, set the cash between the crossovers' `edge_cost` and the real price. Finalizing builds nothing, takes nothing, and `unpaid_cost` is more than the cash. With enough cash, the same call takes exactly that figure.
4. One game run, automatic crossovers off: take an offer on constructed track, note its price, build it, and compare with the Build tab's rise. Then with them on and the cash set between the two prices, leave Edit stops and read the note. One screenshot of the offer.

Docs, `track-and-service.md` "Crossover offers": add that the price shown is what the network's cost rises by, junctions included, and that the note about too little money names all the edit needs.

```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
npm run check --prefix trainworld/app
node trainworld/checks/gates.mjs
```

Nothing was run for this plan. Rule rows: none. Goals: none made less true.

## 9. Size, builder, time

- Production lines: about 15 out, about 25 in. Tests: about 30 in.
- Builder: Sonnet. The pattern is there to copy and the tests compare two figures.
- About 35 minutes (an estimate, not from a ledger time).
- Waits for T-7892 to land.

VERDICT: simplest
