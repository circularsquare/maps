# T-8166 plan: a level or type change may make a flat crossing

**Call made mid-build, 12-28 14:00 (orchestrator, to t8166):** Review findings in C:\Users\anita\projects\maps\artifacts\trainworld\review\t8166-T-8166-code-written-20261228135957423998-opus.md. Check each finding against the code, fix the real ones and name the others.

**Checked 12-28 (notes/T-8161-check.md, simplest, pass with fixes), part of the plan:** in `wet_run` the crossing tunnel is 3 km long, so its ramp may miss the run at -1: shorten it, or put its ramp across
the run, so the test really meets `Crossing`. The new row in `near_a_junction`: if it doesn't reproduce in 2 runs, stop and report the shape you need.

Landing B of notes/T-8161-plan.md, split off on 12-28; the readers' table and "Not checked" are there. Anita, 12-28: "yes allow flat crossings when change level, unelss its really hard. not
that high value." After T-8161.

**Invariant:** a level or type change is checked by the same rules as drawing, and by nothing else. No track rule row changes (R10, R11, R42 and R116 already say it). Derived state: none.
Not asked for, so not built: words in the Rebuild question about the new crossing.

## What changes
1. `wasm/rebuild.rs` `plan_edges`: `flat_key`, `flat`, `before`, `new_flats` and the check half of `try_check` go. The three `keep_trial` calls pass no check.
2. `world/history.rs` `keep_trial`: its check argument goes; the two callers in `wasm/crossings.rs` `try_segment_kept` pass an empty one today.
3. **Price.** Rebuilding built track pays for track and stations only, so a new crossing would be free. `full_price` adds each pair of built pieces whose flat-crossing cost isn't what it was before the edit, at its new cost, nothing back ("full new price", hers, 11-10). It reuses `flat_crossings_built` (world/history.rs), made visible to the crate. `rebuild_quote` and `rebuild_pieces` both read "before" first, so quote and charge agree.
4. What follows by itself, read in the code:
   - **Blueprint:** a level change stays free; the crossing appears in the blueprint's bill (`net/costs.rs` reads `net.crossings`), and one undo takes both back.
   - **Upkeep:** I found none for crossings, drawn or not.
   - **Rebuild:** no undo, as now. The outline preview doesn't mark the crossing; the price includes it.
   - **Trains:** they wait at it as at any flat crossing.
5. Still refused, as in drawing: within 1 m of a platform, under a full level apart, and any cable.
6. `flatCrossing` is then raised only for cables (`crossing_issue`): "This would make a new flat crossing. Put one of the tracks on another level." -> "Cable cars can't cross other track on the same level." (approved), 15 languages, with a new note.
7. Docs: `docs/ui-building.md` "Level" ("or that would make a flat crossing not there before") and its price sentence; `docs/track-and-service.md` "Rebuilding constructed track" (a crossing between levels; the price); the comments on `set_edges_level` and `Issue::FlatCrossing`.


**Deletes:** `new_flats`, `flat_key`, `keep_trial`'s check argument.

**What the player will see:** picked track can change to a level where it crosses other track. Before, that piece was refused and the rest ramped to it. Built track pays for the crossing in the
Rebuild price.

## Tests
- **B**, `wasm/rebuild_tests.rs`:
  - `one_refused_piece_does_not_leave_the_rest_ramping_at_every_node`: **its refusal goes**, because its tunnel crosses flat at -1. Give `wet_run`'s tunnel ends at -1 and -2, so the run at -1 meets its ramp. It must still refuse only that piece, now as `Crossing`, with the same trial count.
  - `a_run_at_ground_and_on_bridges_goes_down_whole`: also with the old flat tunnel. Nothing refused, one flat crossing, a quote dearer than without the tunnel by exactly `crossing_cost`, and the cash taken equal to the quote.
  - The refusal's table row (plan-check question 5): an `Edit` step for a level in `near_a_junction`'s table. A planned double goes to -1 across a built tunnel, laid; undo gives back what was there.
- **Stop rule:** stop and report if any other existing test's expected result changes, or if a test that passes on master in the same run fails.
- **Budget row (both):** App logic, plus Rust tests. One game run each:
  - A: a crossover drawn on a ramp, screenshot of the words.
  - B: built track rebuilt onto a crossing level, screenshot of the price and the crossing.
- **Commands** (I asked the allowlist about the agent_cargo, l10n, i18n and gates ones, for a Gemini worker on tree t8161: allowed): `agent_cargo.py test edit_table_tests` or `test rebuild_tests`, `agent_cargo.py test --full` once, `agent_cargo.py wasm`, `npx --prefix trainworld/app tsc --noEmit`, `node trainworld/checks/i18n.mjs --no-scan`.
- **Done:** `node trainworld/checks/gates.mjs --change fix`. Its result on master wasn't run.
- **Changelog:** one item each, area track.

## Production files
- `trainworld/sim/src/track/wasm/rebuild.rs#plan_edges`
- `trainworld/sim/src/track/wasm/rebuild.rs#full_price`
- `trainworld/sim/src/track/wasm/rebuild.rs#rebuild_quote`
- `trainworld/sim/src/track/wasm/rebuild.rs#rebuild_pieces`
- `trainworld/sim/src/track/world/history.rs#keep_trial`
- `trainworld/sim/src/track/world/history.rs#flat_crossings_built`
- `trainworld/sim/src/track/wasm/crossings.rs#try_segment_kept`
- `trainworld/sim/src/track/wasm/links.rs#set_edges_level`
- `trainworld/sim/src/track/net.rs#Issue`
- `trainworld/sim/src/track/wasm/rebuild_tests.rs#wet_run`
- `trainworld/sim/src/track/wasm/rebuild_tests.rs#one_refused_piece_does_not_leave_the_rest_ramping_at_every_node`
- `trainworld/sim/src/track/wasm/rebuild_tests.rs#a_run_at_ground_and_on_bridges_goes_down_whole`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#Edit`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#near_a_junction`
- `trainworld/app/src/game/issues.ts#TEXT`

Also:
- `trainworld/app/src/game/issues.ts#TEXT` (comment), the same i18n files, `trainworld/docs/ui-building.md`, `trainworld/docs/track-and-service.md`

Estimate: 45 to 55 minutes, Gemini Neon.

VERDICT: simplest
