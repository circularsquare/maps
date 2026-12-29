# T-8362 (T-8333 package F): a price question reads kept station prices

12-29, from reading master (f9a3e75a5), the saved edit-work counts and Anita's recording (play2-2026-12-29.json). No new run. Build after T-8334, which holds history.rs, money.rs and move_plan.rs.

## What exists
A trial that must say what it costs adds up the whole network twice, before and after (`tally`, net/costs.rs:355). The sum itself is cheap. Pricing a station is not: `station_price` looks for the pieces, anchors and platforms round it, and every station is priced each time.

edit-work, save `big`, stack83's run (`artifacts/trainworld/edit-work/cache/big.json`), instructions:

| Step | Total | Of it |
|---|---|---|
| `station-hover` (`preview_station_as`) | 3,297M | nearly all the two sums: `tally` alone 9M, `pieces_near_within` 673M, `anchor_keys_with` 414M, `platforms_on` 352M |
| `blueprint-quote` | 3,956M | the same functions with the same counts, so about four fifths |
| `open-hover` (track, priced by what it touches) | 24M | |

In her recording: 129 slow `blueprintQuote` 89.3 s, 12 `addTrack` 8.0 s, 5 `constructCost` 2.7 s, of 982 s of the clock worker. Edits waited 16.8, 1.6 and 1.5 s behind them. `addTrack` runs `trial` one or more times; that its time is these sums is inferred from the code. The 1.0 s that edits waited behind previews was all in front of track edits, not stations.
What to use: `Kept` (wasm/kept.rs) holds each station's and piece's price between edits. Real edits already charge from it (`commit_edit` with `PriceReader`, T-7738), and so does a trial (`trial_cost`, history.rs, called in crossovers.rs `price_laid`).

## Rule
A question about a price reads the kept price of every station its edit doesn't touch. The sum, its order and the bill's rows stay as they are.

## What is kept, and what drops it
Nothing new is kept between edits. Hidden levels and theme don't reach a price. `NodeK` gets the six parts `node_cost_parts` gives (station, upgrades, junction; to the total and the built cost), beside their two sums.

| Must drop it | How it is seen |
|---|---|
| An edit, undo, redo, side flip or Construct | `Dirty` noted, as today; `spread_readers`, `anchors_touching` and `beside_nodes` name the neighbors |
| The trial itself | noted after it is applied, noted again when it is taken back, on every way out, T-8334's stop included |
| Ground, roads, water; load, new game | `priced`; a new mask, a load and a new game build all whole, as today |
| A sketch standing on the network (planned moves, `try_with_planned_view`) | nothing notes it, so no kept price is read: the whole sum, as now |

## Steps
1. **costs.rs.** `tally(item, known)`: with `known`, a node's parts come from it, else from `node_cost_parts` (the same formulas `tally` writes out today, which then go). Same order of adding, so the same bits. `Scan::TotalCost` is noted only without `known`.
2. **kept.rs.** `NodeK` keeps the parts. `CostReader` gets `node_parts(n)`.
3. **history.rs.** `trial_light` and `trial_with_bill` take an optional reader: `before` ahead of the trial, `after`'s note and sync once applied, `rollback` once taken back, then `before` again, as `trial_cost` does. The two sums ask the reader for the node parts. `partial_cost` stays for track.
4. **A sketch counter** on `TrackWorld`, up in `sketch*`, down in `unsketch`. The helper that makes the reader for a trial gives none while it is above 0. If a path is missed, the answer is slow, never wrong.
5. **Callers.** stations.rs (`attempt_with`, 1803), money.rs `batch_quote`, crossings.rs, upgrades.rs, edits.rs:1373, move_plan.rs 567 and 591 pass the reader. onetrack.rs 35 and 39, move_plan.rs 263 and 332 and draw.rs 307 read only whether it is allowed: `trial_check`. It applies and checks through the same `apply_checked`.
Left out: the two whole sums in links.rs 324 and 342, made on a sketched network when a Construct moves crossovers at a station; row 22 (ground blocks; net/edit.rs is changed in stack86 and stack87) and row 23 (only with the breakdown open). None has a measured cost.

## How it is shown to hold
- In the test build every sum made with `known` is made again without, and the two must be equal to the bit, with the same bill rows (`commit_with` does this for edits already).
- `?patch=check` runs `kept_check` at each state: after a hover, a price or a refused trial it must stay silent.

## What could break, as a player would see it
- **Construct charges something other than the button said.** The quote equal to the charge (T-5441, T-6788): those tests stay as they are.
- **A wrong price after a called off question**, if a way out forgets `rollback`. Test each of T-8334's stops.
- **A wrong price for a passing loop or a widened platform**, whose price depends on what is beside it.

## Tests
kept_tests.rs, beside `t7738_kept_pricing_and_money_refusal`, each with `TotalCost` 0 and `kept_check` empty after: a station preview at a joint and on empty land; one refused; one beside a passing loop; add-track priced and refused; the quote with a planned move, a held platform side and a crossover; the quote called off at each look; the same question twice gives the same bits; then Construct charges the quote.

## Done when
edit-work, `big` and `typical`: `station-hover`, `beside-hover` and `blueprint-quote` ask `pieces_near_within` only for stations near the edit (now 673M instructions a step for all of them), and no other step does more. A line in edit-work fails a hover step that calls `station_price` more often than it has stations near.
Docs: architecture.md, the paragraph "Player edits charge from these kept sums": questions do too. Commands: the Rust tests by name, `agent_cargo.py wasm`, `node trainworld/checks/edit-work.mjs <tree>`, `npm run check --prefix trainworld/app`. Opus, 3-4 h.

## Production files
- `trainworld/sim/src/track/net/costs.rs`
- `trainworld/sim/src/track/world/history.rs`
- `trainworld/sim/src/track/world.rs`
- `trainworld/sim/src/track/wasm/kept.rs`
- `trainworld/sim/src/track/wasm/kept_tests.rs`
- `trainworld/sim/src/track/wasm/stations.rs`
- `trainworld/sim/src/track/wasm/money.rs`
- `trainworld/sim/src/track/wasm/crossings.rs`
- `trainworld/sim/src/track/wasm/upgrades.rs`
- `trainworld/sim/src/track/wasm/edits.rs`
- `trainworld/sim/src/track/wasm/move_plan.rs`
- `trainworld/sim/src/track/wasm/onetrack.rs`
- `trainworld/sim/src/track/wasm/draw.rs`
- `trainworld/checks/edit-work.mjs`
