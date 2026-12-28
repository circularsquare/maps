# T-7249 plan (12-28, from reading the code)

**Call made mid-build, 12-28 10:49 (orchestrator, to t7249):** Opus reviewed it: artifacts/trainworld/review/t7249-T-7249-code-written-opus.md. The model is right. All four findings are accepted; check 1 and 2 against the code first and say if one is wrong. (1) Take the comparison out of moves_built_tracks (sorted, 1 mm) into one shared function and use it for the held rows, stored against planned, in place of ops.is_empty(). (2) Work the rows out from the members that are switched on, the same way held_price does, through one shared choice of members. (3) Keep the 2-track setup too, asserting empty rows, and use > 1.0 for the shift. (4) The changelog item. Each of 1 and 2 gets its case inside a test that exists; run them once without your fix to see them fail. Then agent_cargo.py check, typecheck, gates, edit-work.mjs typical after the tree's WASM build, and the plan's screenshots in one scratch script that starts its own Vite (startVite in trainworld/checks/lib.mjs on a free port). The full Rust run is GitHub's. Fate: done if only that is left.

**Checked 12-28:** The check (notes/T-7249-check.md) passes the plan; its section 6 is part of the plan: one assertion in `t6566_island_on_built_double_holds_until_construct` compares edge states without the held bits, and the held bits on their own. Approved.

**Her yes:** a-2026-12-20-14, "yeah this would be nice. we probably should continue to draw the existing structure too since that is what is real."; and -15, "sure."

**What exists today:** each half works for one kind of station only.

| | New curve in blueprint blue over real track | Mark in the station picture ("Changes when constructed") |
|---|---|---|
| Unbuilt station | yes (T-7230, T-6566) | no |
| Built station | no, only its platform box in blue | yes |

**Rule:** a station with changes held until Construct shows them the same way, built or not.

**Changes**
1. `move_plan.rs#held_rails_rows`: both filters become `station_planned(sn)` alone. `planned_spreads` already works for built stations. Give no rows where the planned spread equals the stored one, or a change that moves nothing would draw blue over the built rails.
2. `platpic.rs#station_rows`: drop `station_built(n) &&` from `held`. For an unbuilt station with a plan and no laid sides, "laid" is none. The edges shown stay the planned ones, and `edge_price` stays for built stations only.

**The app needs no change.** Readers checked: `clockMain.ts` and `clockSnapshot.ts` (`heldRails`, kept per station), `movePlan.ts` (`parseHeldRails`, `buildMovePlanDraw`, which already draws over the built rails as she asked), `PlatformPicture.tsx` (`pictureHeld`, `isHeld`), and `StationInspector.tsx` (guarded by `built`).

## Deletes
Three `station_built` conditions, and "unbuilt" in the comments on `held_rails_rows` and in `protocolState.ts`.

**Player sees:** after adding a side or platform to a built station, the curve the track will take shows in blueprint blue and the real track stays drawn. On an unbuilt station, the changed edges in the station picture get the mark built stations have.

**Strings:** none new. "Changes when constructed" is reused; the ask described it as "held until Construct". One changelog item. Docs: `docs/ui-inspectors.md` "Held changes", `docs/track-and-service.md` "Held until Construct". No track rule row. Not asked for: none.

**Edit time:** only held stations on or near the edited pieces are worked out, as now. Derived state: the page's existing per-station cache.

**Tests**
- Extend `t7230_held_rails_rows_are_constructs_rails` (`wasm/move_plan_tests.rs`) with a built station: add a side, add a platform. The rows equal the rails after Construct (1 mm), and the live rails don't move. A change that moves nothing gives no rows. Undo and Construct each drop the row. Look at its `by_unheld` case first: it may assert the old filter.
- Extend the T-6566 test in `wasm/spread_tests.rs` with the picture's held mark on an unbuilt station.
- One screenshot of each. `edit-work.mjs --saves typical` once, since an edit now works out more stations.

**Stop rule:** the blue curve differs from the rails after Construct, or `edit-work` shows more work on edits near no held station.

**Estimate:** 50 min, Neon. `platpic.rs` is free. T-8055's tree also changes `move_plan.rs`.

VERDICT: simplest

## Production files
- `trainworld/sim/src/track/wasm/move_plan.rs#held_rails_rows`
- `trainworld/sim/src/track/wasm/platpic.rs#station_rows`
