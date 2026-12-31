# T-8536: an old save converts from the save alone

Landing B of `T-8534-plan.md`, split off 2026-12-31. The reasoning, the run's figures and the way not taken are there, under "The run" and "Landing B". Its plan check covers this part (`T-8534-check.md`, CHECK: PASS WITH FIXES); the fixes are in below. Sim only, about 40 minutes (guess).

**Rule: no download can change how an old save converts.** Exceptions: none. Track rule rows: 0 added, 0 changed.

## Steps
1. Take the price test out of the merge of old stations: `Unmerged::Price` and its check in `station_merge_within` (`legacy.rs`), and `price_of_fit` (`net/edit.rs`), whose only caller it is. `ground_along` stays, `derive.rs` uses it.
2. The merge's other tests (length, upkeep, platforms, lines) read only the save and stay as they are. A merge that breaks a running line is still taken back (`merge_old_stations`).
3. Test: extend one that exists in `wasm/tests/ground_tests.rs`, since a new track test needs a rule row. One old save with station nodes, loaded with water and rough ground under a joint and without: the same anchors both times. See it fail on master first.
4. Docs: the paragraph on an old save's station nodes in `docs/track-and-service.md`.

## Done
- `agent_cargo.py test --full` passes.
- The typical save counts the same old stations with every file, without water, and without water and ground heights (536 expected; 464, 491 and 536 before). Build the tree's WASM with `agent_cargo.py wasm` and run a copy of `artifacts/trainworld/scratch/t8534/run.mjs` in the tree's own scratch folder; the original has the published build's path written in.
- Report the built value and the running lines of the typical save and of New York's old save, master against tree. A line that runs on master and not in the tree stops the landing. How far the value may move is the orchestrator's call.

## Added after the review (the orchestrator, 12-31)
- `open_save` in `wasm/saves.rs` settles lines saved by frequency again after they get their trains, with or without water: the `&& water` condition goes. It is the same rule as the rest of this plan, that what a save becomes doesn't depend on which files had loaded. Neon passed the tree before this edit; the full Rust run was made with it in. It has no test of its own.
- `price_at` in `net/edit.rs` is folded into `edge_price`, its last caller.

## Production files
- `trainworld/sim/src/track/legacy.rs#Unmerged#station_merge_within`
- `trainworld/sim/src/track/net/edit.rs#price_of_fit#price_at#edge_price`
- `trainworld/sim/src/track/wasm/saves.rs#open_save`
- `trainworld/docs/track-and-service.md`

VERDICT: simplest
