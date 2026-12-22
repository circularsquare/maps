# T-7344 plan: the station panel shows the price beside Construct

**After the plan check, 12-21 (orchestrator):** the price turns red when it can't be afforded, like the Build tab's total (`.bad` in Blueprint.tsx).

Written 12-21 by a read-only planner, from master 75a773dc3 and tree t7329 (efe68f0e2, not on master yet). Nothing was run. Sim paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.

**At the top:** no goal less true, nothing new refused, nothing saved. Track rules: 0 rows added, removed or reworded. It does what she asked ("price beside construct: sure").

## Invariant
**The price beside Construct is the charge from a trial of the very edit the button sends, with the same arguments.**
- The button sends `construct` with this station alone. `construct_cost(edges, stations)` already builds that edit (`construct_ops`, then `construct_batch`) and prices it, cars included.
- So a crossover is in the price with no code of its own: one a running line waits for comes from `construct_ops` (master), a built one laid again comes from `construct_batch` (T-7329).
- Not simpler: picking the station's row out of the Build tab's quote. That quote is for Construct all, and with two blueprint stations sharing a crossover the row isn't what this click charges.

## Changes
- **wasm/money.rs `construct_cost`:** becomes the one export, edges and stations, and answers "none" when Construct would be refused (today 0, which would show as "$0"). Its `buses` argument goes: every caller passes none. `piece_construct_cost` goes. It pairs with `selection_ground(edges, stations)`.
- **workers/protocolEdits.ts `constructCost`:** target gains "station".
- **workers/clockQueries.ts `constructCost`:** piece and station share one path, `selection_ground` for the "~" and `construct_cost` for the price. Refused gives an empty answer, which `useConstructQuote` already reads as "no price".
- **ui/inspector/StationInspector.tsx:** new small component `StationConstruct`, the button with its price to the right. It replaces both Construct buttons (blueprint station or port; built station with platform changes held until Construct). The quote hook sits inside it, so it only runs while the button shows. The buttons for moved track (`MovePlanActions`) already have a price and stay.
- **game/pieceAhead.ts `pieceGuess`:** a lone station's Construct uses the quoted price for what is shown at the click, as a lone piece's already does.
- **docs/ui-inspectors.md** (Construct station, two places; Construct port), **docs/ui-building.md** (the sentence on when quotes are asked).

## When the quote is asked
- Only while the panel shows that button: one station opened on its own, not a complex, not a built station with nothing held.
- 250 ms after the last edit, once per world version per station, cached. This is `useConstructQuote`, the line panel's own path. A run of quick edits asks once.
- An edit with the panel closed, or open on a built station, asks nothing. No scan is added to an edit. A trial was measured at 10-100 ms for a planned line (T-1171); a lone station's isn't measured.
- After an edit the old price goes at once and the new one appears when it is known.

## Readers (grep, master unless named)
| Thing | Readers |
|---|---|
| `construct_cost` (owner money.rs:585) | money.rs:428; tests/blueprint_tests.rs:73; tram_tests.rs:1210; t7329's tests/reach_tests.rs:811, :860, :975 |
| `piece_construct_cost` (goes) | workers/clockQueries.ts:110; passloop_tests.rs:192 |
| `constructCost` query | game/quotes.ts:21, :120; workers/clockClient.ts:122; workers/clockQueries.ts:107; protocolEdits.ts:636 |
| `constructTotalNow` | game/pieceAhead.ts:93, :100 |
| `constructStation`, `constructPort` strings | StationInspector.tsx:355, :357 |

## Deletes
symbols: piece_construct_cost
## What the player will see
Right of Construct station (or Construct port), the price of that click, crossover included. No price until it is known, or if Construct would be refused; the button works either way.

| Where | Text | Status |
|---|---|---|
| Button | "Construct station", "Construct port" | unchanged |
| Beside it | "$42M"; "~$42M" while the ground loads (`quote.estimate`) | reused from the Build tab |
| Hover on the price | "Total construction cost" (`blueprint.totalTip`) | reused |
| Second hover line, only with "~" | "Estimate until roads and terrain finish loading" (`quote.estimateTip`) | reused |

No new string, nothing to translate. Changelog, one track item: "The station panel shows the price beside Construct station".

## Not asked for
- Should the price turn red when you can't afford it, as the Build tab's total does? I'd say yes. Left out until she answers.

## Fit with T-7329 and T-7342
- **T-7329:** land after it. It rewrites `construct_cost`'s body and gives the built crossover's price. Without it the price misses that case.
- **T-7342:** either order, no shared function. It changes Construct all's quote (`blueprint_quote`, `useBlueprintQuote`, `OffCost`); this changes the lone pick's. Both edit money.rs, clockQueries.ts (neighbouring entries) and protocolEdits.ts, so run them one after the other or expect a small rebase.
- T-7341 edits other lines of protocolEdits.ts and pieceAhead.ts. T-7339 changes what `construct_batch` brings, and this price follows with no edit.

## Tests and done command (derived state: none)
- **Rust:** the station quotes in tram_tests (waited crossover) and T-7329's reach_tests (built one) already compare quote with charge; they move to the new signature and keep their expected results. Add to one of them: once the station is built, with nothing left to construct, it answers none. Too little cash is not such a refusal: the trial doesn't look at cash, so the price still shows.
- **Stop rule:** quote and charge differ in any scene: report the scene and both numbers.
- **Done:** `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `gates.mjs --change feature`. One game run on T-7329's scene (blueprint station lengthened over a built crossover): price beside the button, screenshot, click, and the notice "{name} constructed for {price}." says the same. No benchmark.

## Production files
sim/src/track/wasm/money.rs#construct_cost#piece_construct_cost, app/src/workers/protocolEdits.ts (query type), app/src/workers/clockQueries.ts#constructCost, app/src/game/pieceAhead.ts#pieceGuess, app/src/ui/inspector/StationInspector.tsx#StationInspector#StationConstruct, the four Rust test files above, docs/ui-inspectors.md, docs/ui-building.md

## Estimate
**About 40 minutes, Astra** (sim and app). T-7333 took it 37 minutes for +38/-31.

VERDICT: simplest
