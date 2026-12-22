# T-7342 plan: the switched-off price comes from Construct's own quote

**Call made mid-build, 12-21 14:33 (orchestrator, to t7342):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t7342-T-7342-code-written-20261221142922897403-neon.md). Finish the tests, notes and changelog.

**Call after the plan check, 12-21 (orchestrator; notes/T-7342-check.md point 2):** where no trial runs (nothing to construct, or a refused trial), take the unbuilt cost from the cached totals the network already keeps (`kept.costs`), not from `blueprint_cost()`, which walks the whole network and would run on every edit while the Build tab is open. Check first that the cache is current at that point.

Written 12-21 by a read-only planner against master (d4bece875 and later) and tree t7329's commit 36fe74e40, which isn't on master yet. Nothing was built or run; minutes are estimates.
Sim paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.

**At the top**
- No goal gets less true, nothing new is refused, nothing is saved. **Track rules: 0 rows added, removed or reworded.**
- **Land it alone, any time after T-7329.** It shares no function with T-7334 or T-7339 and is right whichever of them has landed (section 8).
- It does what the task asks. It also corrects the same figure in a few other cases (section 1), with no code of their own.

## 1. What is wrong today
Two calculations exist:
- **The quote** (`blueprint_cost_items`, wasm/money.rs) tries Construct all and reads the prices off the result.
- **The page** (`OffCost`, ui/Blueprint.tsx) works out the switched-off price itself: everything unbuilt before Construct, minus the quote's rows, with cars and track moves filtered out.

They are separate because the page's sum (T-1296) dates from when Construct only turned blueprint into built, so "unbuilt now minus what Construct charges" was what stays. That fails whenever Construct charges for something that wasn't in the blueprint:
- a crossover laid again under a blueprint station (T-7329): the figure is too low by its price, or hidden when that takes it under $0.5M;
- a held platform change that gets no refund (`held_refund`, T-4829), which adds to the charge the same way;
- a Construct whose credits are limited because the game never pays cash back (`ConstructionBill::finish`).

The last two are from reading, not seen in a game.
The page also mixes two moments: `blueprintCost` is the current world's, the quote's rows can be the previous one's until the new quote arrives. So the figure can jump for a moment after drawing.

## 2. Simplest model and invariant
**I: the switched-off price is what is still unbuilt after Construct all, read from the same trial that prices Construct.**

The trial already has both numbers: `EditResult.cost_after` (everything standing) and `built_after` (what of it is built). Their difference is the figure. Nothing new is computed, and there is nothing to leave out: a replacement crossover is built in the trial, so it is in both.
- **No trial** (everything is switched off, or Construct all is refused): the unbuilt value minus the rows being shown, as today. With no rows that is the whole blueprint. Nothing is laid again in either case, so today's sum is right there.

Why nothing simpler works:
- **Send the replacement's price and add it back on the page** (the idea in T-7329's notes): a field that patches one of the cases above and keeps two calculations.
- **Add up the switched-off rows of `blueprint_piece_costs` on the page:** no sim change, but wrong for a waiting crossover whose own row is off. Construct still builds that one with its station (`construct_ops_with_plan`), so it would be in the total and in the figure. It also asks a second whole-network question after every edit while anything is off.

## 3. Changes
- **wasm/money.rs `blueprint_quote`**: today's `blueprint_cost_items`, renamed, with the switched-off price (US$M) as its first number and the rows after it. It always returns that first number, also when there is nothing to construct. In the refused branch the figure is taken before the track moves' row is added, since that price isn't in the unbuilt value.
- **wasm/money.rs `blueprint_cost_items`**: becomes a test-only helper that returns the rows alone, so the 27 test lines that read rows stay as they are. The game has one export, not two.
- **workers/clockQueries.ts `blueprintQuote`**: passes it on: ground flag, switched-off price, rows.
- **game/quotes.ts**: `BlueprintQuote` gets the figure in US$; `blueprintQuote` reads it and starts the rows one place later; `useBlueprintQuote`'s empty answer has it as 0.
- **ui/Blueprint.tsx `OffCost`**: takes the figure from `BlueprintControls` instead of the rows. The $0.5M limit, hover and double click stay.
- **Comments and docs:** the quote's shape in workers/protocolEdits.ts; docs/ui-building.md, the sentence "the clock's `blueprintCost` ... less the quote's rows other than new cars", now what the quote says stays unbuilt after Construct all.
- **Readers of the raw answer** (easy to miss, they are plain JS):
  - checks/t1270-terrain.mjs: its loop over rows starts one place later.
  - checks/t3196-download-stall.mjs: two tests that the answer has more than one number, meaning "has rows", now need more than two.
  - checks/incremental-state-rows.mjs and sim/src/bin/edit_fuzz.rs: call `blueprint_quote`. The first compares two models number by number, so it now covers the figure too.

## 4. Readers, from a search (master)
**`TrackApi::blueprint_cost_items`** (owner wasm/money.rs:544)
| Reader | Change |
|---|---|
| app/src/workers/clockQueries.ts:104; checks/incremental-state-rows.mjs:362; sim/src/bin/edit_fuzz.rs:504 | call `blueprint_quote` |
| wasm/bus_tests.rs:1130; ferry_tests.rs:33; passloop_tests.rs:209, :232; spread_tests.rs:51, :205; station_join_tests.rs:173; tram_tests.rs:1383; tests/blueprint_tests.rs:45, :91, :95, :114, :237, :243, :345, :350, :356, :367, :371, :389; tests/fleet_tests.rs:352; tests/ground_tests.rs:40, :155, :201, :206; tests/line_tests.rs:176, :177; T-7329's tests/reach_tests.rs `assert_prices_agree` | none, the test helper |
| `Network::blueprint_cost_items` (net/costs.rs:176): wasm/money.rs:559, bus_tests.rs | another function, the refused branch's own prices; stays |

**The `blueprintQuote` answer:** game/quotes.ts:65; checks/t1270-terrain.mjs:105; checks/t3196-download-stall.mjs:57, :98. (t3196:144 and t4170-one-path.mjs:376 go through quotes.ts.)
**`useBlueprintQuote`:** ui/Blueprint.tsx:152 only. **`OffCost`:** ui/Blueprint.tsx:175 only.
**`blueprintCost`** (clock state): ui/Blueprint.tsx:201 goes. ui/Blueprint.tsx:425 (is there any blueprint), checks/t1270-terrain.mjs:107, :124 and checks/t2613-terrain-net.mjs:135 stay.
**`EditResult.cost_after`, `built_after`:** already public, only read.

## Deletes
- `OffCost`'s own sum: the reduce over the rows, its list of kinds to leave out, and its use of `blueprintCost`.
- The game export `blueprint_cost_items` (its name lives on as the test helper).
- No old way of working it out is kept beside the new one.

## What the player will see
With part of a blueprint switched off, the small "$X disabled" figure beside the Build tab's total is the price of what Construct leaves in blueprint. Today it is about $20M too low for each crossover Construct has to lay again, or missing. The total, the charge and the rows don't change. No text is added or changed.
Changelog: one fix item (track, `--fix`): "The price of disabled blueprints is no longer too low when Construct has to move a crossover".

## Not asked for
Nothing.

## 5. Edit time and derived state
- **Edits:** no scan, trial or question added. The figure is one subtraction of two numbers the trial already returns. In the two cases without a trial it is one pass over prices, only when the Build tab asks. The page loses a loop.
- **Derived state: none.** The figure travels in the same answer as the total it stands beside, so the two can't be from different moments.

## 6. Tests
**The oracle is Construct itself:** the figure quoted before equals `blueprint_cost()` (everything still unbuilt) after `construct_all`. It doesn't repeat the formula, and it stays true whatever T-7339 changes.
- **T-7329's `assert_prices_agree`** (wasm/tests/reach_tests.rs): add that comparison. All its scenes (joined, passage, scissors, two stations) then check it for free. Nothing is off there, so both sides are 0, and the old sum would be negative.
- **New test beside it**, on `t7329_scene_at` with "Mid" lengthened to 340 m, plus a separate route drawn far away and switched off (`set_blueprint_off`, as tests/blueprint_tests.rs does). It must show:
  - the figure equals the unbuilt value after Construct all, and equals the switched-off route's own price;
  - today's sum (unbuilt value minus the rows) is lower than that by the replacement, so the scene really has the fault.
- **Same test, the scene with a waited crossover** (T-7329's "with_waited"): that crossover switched off too. The comparison holds whether or not Construct brings it along.
- **Same test, everything switched off:** no rows, and the figure is the whole blueprint.
- **tests/blueprint_tests.rs**, the switch-off test: the comparison once where it already constructs with a route off. Passes before and after: the ordinary case doesn't move.
- **Refused Construct all:** no scene is known for it. If an existing test reaches that branch, add that the figure is the unbuilt value minus the rows; otherwise say in the report that it isn't covered.

**Stop rule:** no existing test's expected result may change. If the quoted figure and the unbuilt value after Construct differ in any scene, report the scene and both numbers; don't widen the tolerance.

## 7. Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no routes move, so not `--full`), `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/incremental-state-rows.mjs` (about 30 s, no browser; it calls the renamed export), `node trainworld/checks/gates.mjs --change fix`. The two browser checks this edits (t1270, t3196) are changed by reading and not run in the tree, by the testing budget (no standing checks); the report says so.
One game run: a blueprint station lengthened over a built crossover, a separate piece switched off, a screenshot of the Build tab's total and figure, then Construct: what is left in the Build tab should cost what the figure said. No benchmark, no held saves (nothing the load calls changes).

## 8. Order and overlaps
| Task | Shared | What to do |
|---|---|---|
| **T-7329** | wasm/money.rs, but not this function: its tree leaves `blueprint_cost_items` as on master. The tests use its scene and `assert_prices_agree` | **Land after it.** Could still move: those two test helpers, and the names around `construct_batch`. The plan needs only that the replacement is part of the op Construct tries, which its third review passed |
| **T-7334** | nothing: routes only, no price, app file or shared doc paragraph | any order, can run at the same time |
| **T-7339** | nothing: it edits wasm/links.rs `construct_batch`, turns.rs, stations.rs. This edits money.rs, which only reads that batch's result | **Either order. Don't wait for it, and don't fold it in** |
| T-7341 (running) | ui/Blueprint.tsx (track kinds in `rowName`, `rowTip`), workers/protocolEdits.ts, docs/ui-building.md: other functions | rebase only |
| T-7299 (tree open) | wasm/money.rs (fleet setters), checks/incremental-state-rows.mjs: other lines | rebase only |

**Why not folded into T-7339:** that landing is about 75 minutes in the simulation only. This would add the app, the worker's answer and three checks to it, about 110 minutes against the 90 limit, and hold back a finished fix. Folding saves one test suite run and no code.

## 9. Production files
- trainworld/sim/src/track/wasm/money.rs#blueprint_quote#blueprint_cost_items
- trainworld/sim/src/bin/edit_fuzz.rs (one call)
- trainworld/app/src/workers/clockQueries.ts#blueprintQuote
- trainworld/app/src/workers/protocolEdits.ts (comment)
- trainworld/app/src/game/quotes.ts#BlueprintQuote#blueprintQuote#useBlueprintQuote
- trainworld/app/src/ui/Blueprint.tsx#OffCost#BlueprintControls
- trainworld/sim/src/track/wasm/tests/reach_tests.rs, trainworld/sim/src/track/wasm/tests/blueprint_tests.rs
- trainworld/checks/incremental-state-rows.mjs, trainworld/checks/t1270-terrain.mjs, trainworld/checks/t3196-download-stall.mjs
- trainworld/docs/ui-building.md

## 10. Estimate
**About 40 minutes, Gemini Neon** (35-50): code 10, tests 15, suite and wasm 10, game run 5. The task said 35; the three checks that read the raw answer are the difference. About +55/-30 lines. Nearest, launch to landing: T-7333 43 min (+38/-31), T-7080 59 min (+20/-18), T-6926 13 min (+2/-2).

## 11. Follow-up, not in this task
From reading only: a waiting crossover that is switched off but that Construct brings along anyway is in the total, while the Build tab's rows by part show it greyed and uncounted. So the parts add up to less than the total. T-7339 makes this rarer but doesn't end it. It is rare and only a row's display, so I'm not sure it is worth a task; if filed, it goes after T-7339, which decides what Construct brings.

VERDICT: simplest
