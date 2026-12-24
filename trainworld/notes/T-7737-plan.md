# T-7737 plan: arriving terrain only prices the ground it covers

Read from master c9b8e3fe7. Nothing was run. One landing.

## What a batch of terrain sets off today
`ensureBlocks` (clockGround.ts) runs per batch: on every view move, after every worker message (`pumpBlocks`), at load, on a retry, and while Construct waits.

| Step | Work today | After |
|---|---|---|
| `blueprint_cost` before and after | every edge, station, junction and crossing, twice, even when no price moves | the kept price: only records whose price moved |
| `add_terrain` -> `rework_ground` | a box test on every edge; terrain spans and price only on the block's edges | same (already right) |
| `trimBlocks` -> `drop_terrain` | past 300 blocks in memory, each block not in view is tried again every batch, each try over the edges until one stands on it | a refused block is not tried again |
| `patchOutside` | gives up ("every line noted") once a price moved | sends the few repriced edges, as roads do |
| `sendStateOutside`, only when the blueprint's price moved | **every line's stamp, drawn rows and phase tables, every edge and node row, and a network built with no change list** | the repriced edges' rows |
| trips with that state; the open Build tab asks its quote again (250 ms rest) | once per state | same |

- **The task names the two price walks; the state behind them covers far more, and is the main fault by reading.** `rework_ground` sets `Network::repriced`, and `take_changed_lines` then answers "all lines", which makes `StateRows.begin` walk everything. How the player's 16 s splits between the two is not known.
- `repriced` outlives the batch. If only built track was repriced, no state goes out, and the player's next edit pays for the whole read.
- Slopes and levels don't change: terrain only prices track (`Network::add_terrain`). No message goes to the demand workers.
- notes/T-4113.md:58 saw this and left it: "Line rows hold no price, so lines could be spared."
- Roads already work the right way (T-2230, T-4299): `add_roads` names the edges in `priced` and leaves `repriced` alone.

## The rule
**Ground that lands names the edges whose price it moved, and nothing else is priced or read again. The kept money (`wasm/kept.rs`) is the one owner of the running price.**
- Every piece exists: `Network::priced`, `drain_priced`, `Kept::refresh`, `TrackApi::costs()`. The state already posts its price from `costs()`.
- Waiting for the last batch is not simpler: it needs a notion of "last", and the shown price would lag. Comparing with the last posted price is wrong: an edit waiting for its state would count as a price move and force that state early.
- Prices are the same to the cent: no price formula changes, and the posted price, the quote and the charge keep their code. Only the test for "did it move" changes source.

## First count, before coding
None of the notes or saved `edit-work` runs has this path: no step lands terrain, and saved results keep only functions that differ. Take this one first: add the `ground` step below to `checks/lib/edit-steps.mjs` and, on master's WASM and the big player save, print the instructions of (a) one `blueprint_cost()`, (b) `add_terrain`, (c) the state read after it.
- If (c) is not larger than two of (a), report that; the plan stays the same.
- In the same run print `terrain_blocks_under().length`. Under 300 on both saves means the `trimBlocks` fault needs a wider network than ours: keep the fix, and say so.

## Changes
1. **`net/edit.rs` `rework_ground`**: only `Ground::Water` sets `repriced`. Terrain names its edges in `priced`, as now. Water keeps the whole read, because a line's row holds its longest water stretch (`line_water_m`). Correct the comments on `repriced` (net.rs) and `take_changed_lines` (snapshot.rs).
2. **`clockGround.ts`**: one helper, the unbuilt cost from `a.costs()`, used by `ensureBlocks` and by the road burst (`roadsBefore` and its landed callback). Same 1e-9 test, same `sendStateOutside`.
   - No price test while a load runs (`cs.midLoad`) or the model is rebuilt after a crash (`saves.rebuilding`). `sendState` sends nothing during a load, and reading the kept price before all of a save's blocks land would build it whole and then refresh nearly every record.
3. **`clockGround.ts` `trimBlocks`**: a set of blocks `drop_terrain` refused, skipped from then on, cleared with `blocksIn` (clockPanic.ts, new model). If that track is later deleted, its block (230 KB) stays until the next game opens.
4. **`wasm/money.rs`**: `blueprint_cost` leaves the WASM interface and becomes a test-only function. The Rust tests keep it as the independent whole sum.
5. **`stateRows.ts`**: comments that say "water or terrain" now say water.

## What the player will see
The same prices, with shorter freezes when new ground loads around planned track on a big network. The cost still moves when the terrain lands.
Changelog draft: `fixed freezes on big networks when terrain loads around blueprints`

## Readers, from a search
- `blueprint_cost` in the app: clockGround.ts:247, :270, :628, :635. No check or tool. About 130 calls in Rust tests, all kept.
- `repriced` / `take_repriced`: wasm/snapshot.rs:34, :43, :66, :70, :82; tests/ground_tests.rs:135, :139. Owner: `rework_ground`.
- `priced` / `take_priced`: wasm/touched.rs `drain_priced`, which feeds the edge rows and the kept money.
- `costs()`: clockMain.ts:731; checks/incremental-state-rows.mjs:359.
- `drop_terrain`: clockGround.ts:277.

## Tests
- **wasm/tests/ground_tests.rs**, new: two blueprint routes in two blocks (fixture `terrain_blocks_under_and_drop_keep_what_edges_stand_on`) and lines (`changed_tests::two_lines`). One block lands. Show: only its edges changed price, the others are the same to the bit; the changed-lines list is not "all"; the touched list has exactly the repriced edges; reading `costs()` before and after does no whole sum (`Scan::TotalCost` is 0); `costs()` equals the whole sum and `kept_check` is empty; both blocks in either order give the same price.
- Same file: `terrain_reprices_blueprints_and_spares_bored_tunnels` also asserts `repriced()` is false. Water that moves a price still answers "all lines".
- **checks/incremental-state-rows.mjs**: a new random step lands a terrain block under a random edge in both models. Its field-for-field comparison proves the short read equals the whole one.
- **checks/lib/edit-steps.mjs**: step `ground`: one blueprint piece, a block lands on it, then the state read. Judged against master in the same `edit-work.mjs` run. Terrain stays loaded in the model, so put the step last or later steps change.
- **Game run (one)**: `?patch=check`, a blueprint drawn over ground not loaded yet. The price moves when the block lands, and no T-4214, T-4291 or T-4299 error shows. T-4506 never ran the terrain path in the game, and this change turns its patch check on for terrain.
- **Commands**: `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/incremental-state-rows.mjs`, `node trainworld/checks/edit-work.mjs t7737`, `node trainworld/checks/gates.mjs --change fix`. Take master's result of `incremental-state-rows.mjs` first; it was not run here.

## Deletes
- `blueprint_cost` from the WASM interface, and terrain's share of `repriced`. No old path stays. Track rule rows: 0 added, 0 removed.

## How it relates to T-7738 (small edits on a huge save)
**Yes, the same whole-network sum sits behind all three of its edits, but this task doesn't remove it there.** Platform sides (`run_station_platform_edit`), a line's color (`set_line_look`) and blueprint level (`run_plan`) all go through `commit` to `commit_with` (world/history.rs), which calls `total_and_built_cost` before and after. notes/T-4131.md measured one sum at 4 to 90 ms on an older build and the Asia save, so it is probably not most of their 2 to 5 s.
- T-7738 should first add those three edits to `edit-steps.mjs` (none is there) and count them. A lead: `trial_light` already prices only what an edit touched (`trial_cost_scope`, `partial_cost`).
- This landing helps those edits only when terrain has just repriced track: the next edit no longer reads everything.

## Edit time and derived state
Edit time: nothing added; one cause of a whole read after an edit goes. Derived state: the set of refused blocks, cleared with `blocksIn`; a stale entry only holds memory.
Left out: a zone's water mask still rebuilds the kept money and can force a whole read. It lands once per zone. Naming the water's edges, nodes and lines would be its own task; count it first.

## Production files
- trainworld/sim/src/track/net/edit.rs#rework_ground
- trainworld/sim/src/track/net.rs#Network (comment)
- trainworld/sim/src/track/wasm/snapshot.rs#take_changed_lines (comment)
- trainworld/sim/src/track/wasm/money.rs#blueprint_cost
- trainworld/sim/src/track/wasm/tests/ground_tests.rs#terrain_reprices_blueprints_and_spares_bored_tunnels#a_terrain_block_reprices_only_its_own_track (second one new)
- trainworld/app/src/workers/clockGround.ts#ensureBlocks#trimBlocks#roadFeed#unbuiltCost (last one new)
- trainworld/app/src/workers/clockPanic.ts#newModel
- trainworld/app/src/workers/stateRows.ts#begin (comments)
- trainworld/checks/incremental-state-rows.mjs
- trainworld/checks/lib/edit-steps.mjs
- trainworld/docs/architecture.md (a repricing for terrain no longer looks at every record)

Estimate: 60 to 80 minutes, a guess from the size (about 25 lines of code, the rest tests). Builder: Claude Opus or Neon; no track shapes change.

VERDICT: simplest
