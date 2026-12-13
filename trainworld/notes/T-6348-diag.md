# T-6348 L1 diagnosis (read-only, 12-13, tree t6348 diff and its target/agent-test.log; nothing run)

**Premise the failed run assumed:** with the router's fresh test and shunt walk on each run's own stop nodes (terms
2, 3, 6), anything left would be lends or lap kind, and a totals-only assertion would show which.

**Observation that tests it:** the assertion prints totals only (the plan said it prints the term), so "term 8" is a
guess. All 19 below-stored failures share one shape: a stop served at a platform node other than its listed node
(split legs, leg and side-by-side stations, side platforms; list in the log). t3961's fixture (`split_legs`,
derived_route_tests.rs:470) has track-end termini and no one-way end, so nothing is `turnless` and nothing lends.

1. **Corridor pick (slot 0 over slot 3): not a price term.** No price assertion fired, though Check mode asserts every
   routed slot, so slot 0 won on consistent prices. Slot 3 either doesn't route (diag3 term 11) or costs no less and
   loses the tie on index. L1's own test, expectation from the plan: L1 settles it now from a slot table.
2. **Router 177-180 s below stored (19): stand-in stop sets, terms 3/6, not 8.** The router's fresh test and
   `shunt_walk` read `c.stop_nodes(r)` (listed plus `serves`; cycle.rs :732, :927, :934); `end_turns_on` reads listed
   nodes only (fresh, `shunt_at`, and `end_bounds`, which a south-leg run never matches: first_in = len,
   last_out = 0). L1's new doc line on `end_turns_on` ("As in the router...") is false for these stops. The reversal
   carrying the 180 is unpinned; the fresh mismatch alone would put the router above, not below.
3. **Router 180 s above stored (one-way loop terminus, [[0,3],[3,0]]): likely term 8.** The only shape with a
   `turnless` terminus; stored lends by `end_bounds`, the router by layer stretch and `SEG`. T-6393 owns it.

**Land as one: yes, for the assertion.** Groups 2 and 3 both come from `end_turns_on`'s walk reading stops unlike the
router. Fixing group 2 in L1 means feeding it stand-in nodes, which breaks `end_bounds`' by-position lookup; moving
that walk to stop indices is T-6393 steps 1-3 and 7. Scoping the assertion by shape is a special case and a
one-sided check widens the tolerance; the plan forbids both.

**Next (no identical rerun):** (a) test-only ledger in `assert_price`'s failure path: per run, each reversal's index,
node, `end_turns_on` verdict and `partway_price` charge beside the router's per-step turn price from the label chain;
run only t3961_split_legs_as_anchors_as_split, a_terminus_past_a_one_way_loop_goes_as_its_stop_would and
t6348_router_price_is_the_stored_price (that one also printing each slot: routed or None, and cost). (b) T-6393's
builder then continues in tree t6348 on L1's diff as one landing, L1's assertion as its test, allowance kept until
the full suite is green; the corridor expectation changes only if the slot table supports it.
