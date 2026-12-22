# T-7454 plan: delete Double up from the sim

**After the plan (orchestrator, 12-22):** `Network::pair_price` (net/costs.rs) goes too, with its mention in net/derive.rs: only Double up called it. Neon review 12-22: nothing to fix.

From notes/T-6455-findings-1222.md, where the pick is explained.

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

