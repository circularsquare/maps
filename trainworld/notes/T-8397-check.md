I read the code only and ran no tests. T-7193 isn't on master yet, so I checked the plan against `.tw-trees/t7193`. Paths are under `trainworld/sim/src/track/` in that tree unless noted.

**1. Simpler model and rule**

simpler exists: split tied lines only at stations a built line has just left, and use one trigger for every way of leaving.
- **The trigger is too narrow.** It fires only when the line is gone (`!net.line_ok(id)`). An express that is shortened or rerouted away leaves the same two locals stacked, because `passing.rs:173-180` reads only the changed line's new path.
- **The old path is already there.** Every line edit's inverse is `RestoreLine` with the old data (`world/ops.rs:832`). One arm can cover both cases: the line is gone, or its id is in `route_lines`/`backs` and its old route covered stations the new one doesn't. Renames stay out.
- **The tie split is too wide.** Putting it in `outer_plat_ops` for every caller causes the t7403 conflict, the load change and most of the edit cost below. Pass it only the stations a line left.

rule: when a line leaves a passing station and the lines left there are equally fast and all on one track, half of them move to the other track.

Exceptions:
- Picked platforms, platform lists and waypoints stay: keep.
- Blueprint lines don't count: keep.
- Nothing moves if both tracks are already used: keep. Without it, lines would shuffle on later edits.
- Stations where every line ends are skipped: keep.
- "Also on any edit that touches the station": drop, or ask her (question 4).

**2. Edit time**

edit time risk: the plan gives no bound and no counts, only "shows no regression".
- **Deletion:** T-7193's notes say a deletion does no platform ranking. This plan adds one scan of all stored returns, a walk of every line at each passing station on the deleted route, and up to two route searches per moved line.
- **Worst case by reading:** on T-7193's own example (500 lines, ten passing stations), `k / 2` allows about 250 lines to move in one edit.
- **Every other edit:** any edit touching a tied stack would also start moving lines, on previews too.
- **Needed:** count tied stacks per deleted line on the big save first, and say what is built instead if it is too many. `edit-work.mjs` has a `delete-line` step (`checks/lib/edit-steps.mjs:368`), but the plan doesn't check that its line passes such a station.

**3. Derived state**

derived state: none. The platform is stored in the stop's `place`, and `outer_plat_ops` stays the only owner.

**4. What the player sees**

visible: two like lines that never had an express also change platform, when passing tracks are built or on any later edit there. That part waits for her yes.
- The task's Goal covers only "when the express goes". Its Context mentions like lines, but no words of hers ask for this.
- She said okay to R117's text on 12-29, and the T-7193 plan with it says "All equal: nothing moves".

**5. Limits**

limits: no fixed speed or memory number, and no refusal is loosened, but the rule row is missing.
- R117 says lines "use them, except the fastest of several". Moving tied lines onto the inner track isn't covered by that.
- The plan names no change to `docs/track-rules.md`. It needs a reworded R117 or a new row, at most 30 words, shown to her.

**6. Gaps**

gaps:
- **An existing test contradicts the plan.** `t7403_locals_use_passing_tracks_built_later` (`wasm/passloop_tests.rs:1308-1326`) stacks three tied lines on the inner track and asserts they "stay where all three stop". The plan would move `3 / 2 = 1` of them, the lowest id, which is one of the two asserted. The plan lists `t7403_*` as passing and doesn't mention this.
- **The new test can't land as written.** R117 already names five tests, the maximum (`checks/track-rules.mjs:11`), and unnamed track tests may not increase. Make it a subcase of `t7193_which_stops_move_at_passing_stations`, or merge a test.
- **The `misplaced` swap probably breaks both tests it is meant to fix.** `misplaced` calls `net.set_line` directly, which leaves the line in `touch.route_lines` (`net/edit.rs:709`). The next edit takes that touch (`world/reroute.rs:46`) and sorts the express outward. Today's callers save and reload afterwards, so they don't hit it. Clear it with `a.w.derive_pending()`.
- **Loading changes, and the plan doesn't say so.** `wasm/saves.rs:141` calls `outer_plat_ops` for every passing station in saves below level 132, so tied lines there would move on load. Saves at 132 would not.
- **A waypoint can block the split.** The plan picks movers by `Pin::Auto && lit == 0`, but waypoint-fixed stops are only dropped later, in `move_stops` (`passing.rs:292-306`). If the lowest-id line has one, nothing moves although another line could. Filter before picking.
- **Two doc sentences become false.** `docs/track-and-service.md:1157` says "Deleting a line leaves the others in place", and `:1162` says "Equal lines keep their platforms if all tie". Name both for rewriting.
- **Changelog:** a player would notice this, and the plan has no item (area `track`).
- **Done commands:** it omits `agent_cargo.py wasm`, which `edit-work.mjs` needs, and the `--saves big` run. The tree must also be rebased on master after T-7193 lands. I didn't run the allowlist tool.
- **No fixture fallback:** it lacks "if it doesn't reproduce in 2 runs, stop and report the shape you need". The scene to copy is `straight_on(api_rich_side(rh), 2, 8000.0, …)`.

The plan's other line references and its description of T-7193's behavior are correct.

**Goals**

The task has no goal tag. Its own Goal line, "When the express goes, the lines left use both tracks again", is still untrue after this plan in two cases, held by nobody:
- the express is rerouted or shortened instead of deleted
- the lowest-id local has a waypoint there

goals: none further away. Track 6 holds, since picks and waypoints stay. Track 8 holds only if the new behavior gets its row.

**To pass**
1. Limit the split to stations a built line left, by deletion or reroute. This leaves t7403 and loading alone.
2. Count the moves on the big save as step 1, with a fallback.
3. Fix the rule row, the test's place, the `misplaced` setup, the waypoint filter, the two doc sentences and the changelog.
4. Ask Anita separately whether like lines with no express should also split.

CHECK: FAIL
