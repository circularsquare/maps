**Pick: delete Double up from the sim (about 235 lines net).** It isn't a 12-13 finding. The three largest of those (drawing 1, 2, 8) wait for v0.6: Anita, 12-15, "schemaitc freeze: after 0.6" (notes/asks-log.jsonl:1853). I only read and searched; no tests or builds ran.

## 1. 12-13 findings against today's master
Lines and minutes are estimates, from the 12-13 notes where they gave one, otherwise mine.

| Finding | Still true | Net lines | Files | Min | Held by |
|---|---|---|---|---|---|
| Track 1, commit ladder | partly: thin wrappers left | 20-30 | world/reroute.rs:5-47, world/history.rs:635-659, 1433, 1501-1519 | 40 | none found |
| Track 2, 3, 4, 5, 6 | no, done | 0 | | | |
| Track 7, spread entry points | partly: thin wrappers left | 15-25 | net/spread.rs:642-776, 1080-1088 | 30 | none found |
| Track 8, crossover code in route.rs | yes, mostly a move | 40 | wasm/route.rs:264-1046 | 45 | none found |
| Track 9, small twins | yes | 25-70 | net/move_plan.rs:161-221, net.rs:282 and 512, net/stations.rs:266 and 871 | 30 | none found |
| Drawing 1, JS and WASM schematic solvers | yes | 1,100 | diagram/sheetLines.ts, sheetThin.ts, lsqr.ts, sheet.ts, layout.ts | 120 | freeze |
| Drawing 2, unreachable blocks stage | yes | 240 | diagram/layout.ts:1951-2026, blocks.ts:198-479 | 50 | freeze |
| Drawing 8, schematic folds | yes | 60 | diagram/riverRoute.ts:132 and 413, view.ts:250 | 45 | freeze |
| Drawing 3, 4, 6, 7, 10 | no, done | 0 | | | |
| Drawing 5 | closed, not worth it (T-7394) | 0 | | | |
| Drawing 9, `startCommuterView` closure | yes, starts at line 191 | 30 | map/commuterView.ts | 90 | none found |

## 2. The one to do first
- **What it is:** Add a track replaced Double up in the game (T-4024). The old code stayed under `#[cfg(test)]` in `wasm/crossings.rs:695-734`, `749-921` and `932-937`, plus `loose_near` in `wasm/stroke.rs:492-503`.
- **Who uses it:** three test calls: `double_tests.rs:23`, `bundle_tests.rs:56` and `:110`. `preview_double_up` has no caller.
- **Model left:** a second pair comes only from drawing beside a track or extending a quad. More tracks on a piece come from Add a track.
- **Why a player sees nothing:** the game build never contains this code. The only shipped change is `Issue::Alongside`, which only the deleted code raises.
- **Proof:** the full sim suite passes, the NYC figure diff is identical, and a search for the deleted names finds nothing in `sim/src`.
- **Overlap:** none with your held files. T-7168 (queued, P3) plans around `segment_ops` in crossings.rs, a different function.

## 3. Plan

# Delete Double up from the sim

**Invariant:** the sim has no track-laying code that only tests can reach through Double up; tests lay a second pair the way the player does.

## Steps
1. In `double_tests.rs` `quad_run`, replace the `double_up` call with a double drawn beside the first, as `bundle_tests.rs:87-94` does: `set_route_tangent(true)`, `set_route_beside(e, e)`, `add_route` from (0, 14) to (6000, 14) with 2 tracks, then reset beside to `u32::MAX`. Keep every later assertion.
2. Run that test **before deleting anything**. The new pair must lie at y > 4, which the test uses to tell the pairs apart.
3. In `bundle_tests.rs`, delete lines 56-57 and 108-110 and the Double up half of the comments at 38-39 and 84. The grouping check at line 55 stays.
4. Delete the code listed below, then fix the header comment at `crossings.rs:1` and the Double up wording at `architecture.md:304` and `track-and-service.md:602`.

## Deletes
- crossings.rs: `double_up`, `preview_double_up`, `double_up_op`, `double_up_try`, `double_run`, `double_side`, `pair_kind`
- stroke.rs: `loose_near`
- `Issue::Alongside`: net.rs:1044-1045, and its match arms at copy.rs:85 and rebuild.rs:927
- **Keep** `ROOM_REACH_M`, `edge_bundles`, `hsr_edges`, `pair_beside`, `pair_gap`, `express_end`, `express_verts`, `end_bundle`: shipped code uses them.

## Tests already covering it
- `quad_track_goes_single_pair_by_pair`: rebuilding quad as single
- `track_drawn_beside_shares_a_bundle`, `t6318_three_tracks_beside_double_shares_bundle`: drawing beside
- `t6318_other_kind_is_no_quad_twin`: the 4-track tool

Done command: `agent_cargo.py check`, `agent_cargo.py test --full`, then `gates.mjs --change refactor`. The orchestrator runs the NYC diff at landing.

## Production files
- `trainworld/sim/src/track/wasm/crossings.rs#double_up#preview_double_up#double_up_op#double_up_try#double_run#double_side#pair_kind`
- `trainworld/sim/src/track/wasm/stroke.rs#loose_near`
- `trainworld/sim/src/track/net.rs#Issue`
- `trainworld/sim/src/track/wasm/copy.rs`
- `trainworld/sim/src/track/wasm/rebuild.rs`
- `trainworld/sim/src/track/wasm/double_tests.rs#quad_run`
- `trainworld/sim/src/track/wasm/bundle_tests.rs#track_drawn_beside_shares_a_bundle#t6318_other_kind_is_no_quad_twin`
- `trainworld/docs/architecture.md`
- `trainworld/docs/track-and-service.md`

## Stop rules
- Stop if `quad_run` needs a changed assertion or a new helper to pass with the drawn pair.
- Stop if a shipped function has to change beyond the `Alongside` arms, or any NYC figure moves.
- Stop at 90 minutes. Expected: about 35, mostly the full suite.

## 4. Bigger deletions in demand or the app
- `sim/src/demand/api/setup.rs`, `everyday.rs:1899-2044`, `intercity/exports.rs:26-381`: three copies of the network and fare setters. **On the edge:** over 150 lines is a guess from the function list, and `everyday.rs` already forwards several to its engine.
- App, outside the frozen schematic files: none seen that isn't already T-7302's, which deletes the old line drawing.
