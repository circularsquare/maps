# T-6487 plan: reversing a track never moves what it joins

**Call made mid-build, 12-16 10:53 (orchestrator, to t6487):** Review findings: artifacts/trainworld/gemini/t6487-review.md (Neon). Its verdict is your plan's step 2: strip the Bundles loop from way_conns, drop its four non-laying callers in links.rs, platforms.rs and rebuild.rs, update the way_conns and set_way docs, and remove the stale way_conns and join_for_end clauses in docs/track-and-service.md. Check each against the code first, then do step 2, the remaining named tests and the full Rust suite. General rule: fix your own code and carry on; stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule.

**Call made mid-build, 12-16 10:59 (orchestrator, answering t6487's question 1):** Yes. Moving the join to the south track on One way is exactly what T-6487 removes (her R12 yes: reversing or one way changes direction and nothing else). Keep every earlier assert, replace the last with: the mate stays on slot 0 (north) and moves is empty, and fix the stale doc. If a line ran over that join, also check it is reported as broken the way your regression checks it. Name this in your report as an expected result changed by the plan. Question: "T-6487 conns_tests::t4913_a_single_from_a_doubles_end_joins_the_picked_track at conns_tests.rs:339 expects [((0,1),(1,0))] onto the south track after One way, got [] after picking only the north track. Its add_route setup is real. May I keep all earlier asserts and replace the last with assertions that the mate stays slot 0 and moves is empty, updating its stale doc? I recommend this over restoring the old jump because R12 and T-4914 part 1 require exactly this result."

**Call made mid-build, 12-16 11:12 (orchestrator, answering t6487's question 2):** Yes. The old crossing came from the join jumping to the far track on a direction change, which T-6487 removes, so assert [false,false] and the fixed pair there, and keep the explicit far-link crossing check as it is. Fixing one-way legs by picking the direction when the track is laid, the way the game does, is a setup change you may make. List every changed expected result in your report. Question: "Full suite T-6487: flyover_tests::t3103_badge_only_where_moves_cross line 70 expects one crossing after setting a near-track branch in each direction. Got [false,false] because the branch stays on the near track. May I update only that part to assert [false,false] and a fixed pair, keeping the existing explicit far-link crossing check? I prefer this over a different fixture as the old crossing requires a jump. Other failures are mostly one-way legs needing the direction picked at laying, which I will fix in setup."

Read only, written against master 00c998f00. Paths are under `trainworld/sim/src/track/` unless they start with `docs/`.
Nothing here was run. Source: notes/picks-as-hints-2026-12-14.md row 3; history in notes/T-4914.md, notes/T-6146.md,
notes/T-6146-design2.md.

## Simplest model and invariant
- **Invariant:** an edit that changes only directions (Reverse, One way, a track's way; also Construct of a held track
  and an exact stop opening a direction) writes only `TrackRec::way` / `opened`. Every track end's join
  (`TrackRec::join`, end ids) and every node's stored pairs (`conns_at`) are the same before and after.
- **Why this is store-once:** which track a single meets is already stored, as node pairs, at laying (T-6551
  `store_joins`; `convert_node` pairs "ways ignored", conns.rs doc at `convert_node`). Whether trains can use a pair is
  derived on every compile (moves by way, R58 badge, line impact). Today a way change also re-derives the join
  (`set_way`'s side-join rewrite, `way_conns`' Singles loop) and repairs the pairs to match: the move the survey found.
  Deleting the repair leaves one store and no repair step. `world/load.rs` `flip_right_hand` already changes ways this way.
- **Why T-4914 / T-6146 added it, and why it can go:** T-4914 moved a single's pair with its side join so pair and join
  agreed after One way. T-6146 found that moving either draws a hidden switch where the piece carries on, and stopped it
  there (`beside_through`), keeping it for linked singles because E16 draws a linked end where its pair is. That
  exemption is exactly row 3's jump: the drawn end and link cross to the other track. With no move at all, join, pair
  and drawn end always agree, so neither guard is needed on this path.
- **Bundles part of `way_conns` (T-4949):** it adds the pairs `Auto` makes for a 2+ track whose way changed. Pairs are
  stored ways aside, T-6551 skips 2+ to 2+, and a drawn single is `Join::Link` (Auto adds nothing to it), so on track
  laid by the game it adds nothing. Where it does add (unlinked singles in pre-join saves) it adds a hidden switch.
  It goes too.
- **Nothing simpler:** the alternative, keeping the move and redrawing the end, is the derive-and-repair this removes.
  The fuller end state (side joins folded into pairs, lay-time track choice in the draw pick) is T-3137 stage c:
  several landings, and not needed for this goal.

## Track rules (docs/track-rules.md): 0 added, 0 removed, 1 changed
- **R12** new Rule: "Setting a track's direction changes its direction only: no track is re-laid, and every track end
  stays joined to the tracks it joined." Code: `wasm/oneway.rs` `oneway_plan`, `set_tracks_way`. Check:
  `wasm/lanes_tests.rs` `t6487_setting_a_way_keeps_the_link`.
- R13 and R58 are unchanged: R13 still lists `beside_through` (cutting a double to one track still asks it), and R58's
  badge is what now shows where the joined track can't feed the new way.

## Changes, in two steps in one landing
**Step 1, the goal (wasm/oneway.rs):**
- `oneway_plan`: a single's way is set with `Tracks::set_way` alone, never the free fn `set_way`. The edge ops are
  batched as they are, with no `way_conns`.
- `way_op`: deleted. `crossings.rs` `add_track_plan` batches its ops directly (its pieces change track count, which
  `way_conns` skips anyway).
- Doc of `set_edge_oneway`, `set_edges_oneway`, `set_tracks_way`: drop "lines are moved" wording only where it implies
  joins move; lines still move or show broken.

**Step 2, the same fault on the other way changes, and dead code:**
- `way_conns`: delete the Bundles part (the `changed` list and its Auto-pair loop with the T-6551 skip). What is left,
  the Singles loop, is lay time only. Rewrite its doc to say so: "a single laid with a picked direction joins the
  track carrying it" (T-6080 finding 3).
- Drop the `way_conns` call from `links.rs` `construct_batch` (held tracks), `links.rs` `post_split_removal_ops`,
  `platforms.rs` `flex_way_ops_for`, `rebuild.rs` `plan_edges`. Its only caller is then `draw.rs` `finish_single_way`.
- `set_way` (free fn) keeps its two callers, `draw.rs` `finish_single_way` (laying) and `links.rs`
  `post_split_removal_ops` (a double cut to one track). Doc: "at laying, or when a piece is cut to one track".

**Docs:** docs/track-and-service.md: the clause "it also moves the piece's joins that count to the double track ...
(T-6146)" becomes "a track's joins and pairs stay as laid; where the joined track can't feed the set way the junction
shows the no-train badge and lines move or show broken". The sentence "A track of a bundle whose way is changed later
(Reverse, an A A station) is paired at the junctions ..." goes. R12 as above.

**Stop rule:** step 1, then the named tests, then step 2, then `--full`. If step 2 alone causes a failure outside the
expected list, put step 2 back as on master, land step 1, and report the test, what it expected and got; the orchestrator
files step 2.

## Expected test changes (the goal itself; the builder makes these without asking)
- `wasm/lanes_tests.rs` `t3137_setting_a_way_moves_the_join` becomes `t6487_setting_a_way_keeps_the_link`. Same scene.
  It must show, for both running sides: after Reverse, pinned both ways, automatic, and back, the link stays on
  `slot_was`; the helper below holds at each step; after Reverse `node_unusable(j) != 0`; automatic gives `was` back;
  undo restores the save bytes. Add a line through the single (`stations_at_ends`, then `set_line_with_trains`): the
  dry run (`oneway_effects`) names it, and the committed impact equals the dry run's (as trackflip_tests.rs
  t4038 does). Then `set_tracks_way` on the double's track the single is linked to: the helper holds.
- Helper in lanes_tests.rs, `joins_kept(before, after)`: every live piece's joins and end ids, and every node's
  `conns_at`, equal. It checks the invariant, nothing more.
- `wasm/conns_tests.rs` `t4914_oneway_moves_single_pair_at_converted_junction`, renamed `..._keeps_single_pair...`:
  part 1 expects `d0` kept and no move between `s` and `d` at `n`; part 3 expects `q3` kept. Part 2 is unchanged.
- `wasm/trackflip_tests.rs` `t4039_legacy_joined_single_follows_doubles_own_ways`, part 3: the join stays `Left` on
  both running sides. Parts 1 and 2 are unchanged.
- `wasm/vias_tests.rs` `single_bypass_line()`: fixture only, every assert kept. Its 4 waypoint tests flip one
  bypass both ways, which a single linked to one track of a double can no longer serve. Make `a - ja` and `jb - b`
  single track (`single_edge`, the passing-loop shape T-6146 rerun 6 used) and drop the `convert` and `Join::Link`
  lines, so the bypass meets single track at both junctions. If an assert then fails, stop and report.
- `wasm/bundle_ways_tests.rs` `t6080_picked_one_way_single_joins_matching_double_track` must pass unchanged (laying
  keeps its behaviour). If it fails, stop.
- Any other failure: stop at the first; report test, expected, got. Don't edit its expectation.

## Readers, from a search (owner of all four: wasm/oneway.rs)
- `way_conns`: oneway.rs:466 (`way_op`); crossings.rs:143 (via `way_op`); draw.rs:565; links.rs:221, :1400;
  platforms.rs:1394; rebuild.rs:1201. Comments only: bundle_ways_tests.rs:392, :432, :437; conns_tests.rs:1920, :1940,
  :1947; trackflip_tests.rs:317; net/conns.rs:355.
- `way_op`: oneway.rs:461 (`oneway_plan`); crossings.rs:143.
- free fn `set_way`: oneway.rs:455 (`oneway_plan`); draw.rs:560; links.rs:1292.
- `oneway_plan`: oneway.rs:63 (`set_edges_oneway`), :74 (`set_tracks_way`). The effects queries (`oneway_effects_many`
  :238, `track_way_effects` :80) dry-run the same edit, so the confirm follows with no change.
- App: clockEdits.ts:257, :259, :267 and clockQueries.ts:41, :43 call these by name; no app change. `join_edges`
  (stateRowsParts.ts:367) now shows the join as laid.

## Deletes
- `TrackApi::way_op` (wasm/oneway.rs).
- `way_conns`' Bundles part and its doc bullet; its T-4914/T-6146 Singles doc reworded to lay time.
- The `way_conns` calls in `construct_batch`, `post_split_removal_ops`, `flex_way_ops_for`, `plan_edges`.
- `oneway_plan`'s call of free fn `set_way`.
- `t3137_setting_a_way_moves_the_join` (replaced), the move expectations in t4914 parts 1 and 3 and t4039 part 3, and
  `single_bypass_line`'s `convert` + `Join::Link` lines.
- The two docs/track-and-service.md passages above.

## What the player will see
Reversing a single track, or setting it one way, where it branches off one track of a double or quad, leaves it joined
to that track and drawn where it was. If that track can't feed the new direction, the junction shows the "no train can
use this" badge, and the question before the change names any line that would move or break, as for any one-way change.
Today the single quietly jumps its link and drawn end to the other track. To use the other track, draw the single from
it or add a crossover. Reversing a track of a double, constructing a held track and an exact stop opening a direction
leave joins alone too. Laying a one-way single with the direction arrows is unchanged. No new text, no new control.
Changelog: one item, track, `--fix`. This changes a rule a player reasons about, so the orchestrator files the ack.

## Not asked for
- Drawing a one-way single with the direction arrows still moves it onto the track that carries its way (T-6080).
  Should the track under the pointer win there too, with the badge if it can't be used? I'd leave it for now.
- Idea: the same move survives in one more place, cutting a double to one track (`links.rs` `post_split_removal_ops`
  writes a side join). Folding side joins into pairs (T-3137 stage c) would remove it and `beside_through`.

## Edit time
Removes work: no `node_ends` and `connector` pass per changed node on a way change. No new scans, no cache skipped, no
whole-save work per edit or preview.

## Derived state
None added. One store goes away (the pairs `way_conns` repaired). Usability stays derived per compile.

## Production files
- trainworld/sim/src/track/wasm/oneway.rs#oneway_plan#way_op#way_conns#set_way#set_edge_oneway#set_edges_oneway#set_tracks_way
- trainworld/sim/src/track/wasm/crossings.rs#add_track_plan
- trainworld/sim/src/track/wasm/links.rs#construct_batch#post_split_removal_ops
- trainworld/sim/src/track/wasm/platforms.rs#flex_way_ops_for
- trainworld/sim/src/track/wasm/rebuild.rs#plan_edges
- trainworld/sim/src/track/wasm/lanes_tests.rs#t3137_setting_a_way_moves_the_join#joins_kept
- trainworld/sim/src/track/wasm/conns_tests.rs#t4914_oneway_moves_single_pair_at_converted_junction
- trainworld/sim/src/track/wasm/trackflip_tests.rs#t4039_legacy_joined_single_follows_doubles_own_ways
- trainworld/sim/src/track/wasm/vias_tests.rs#single_bypass_line
- trainworld/docs/track-rules.md (R12), trainworld/docs/track-and-service.md (two passages)

**Overlap with running work:** none of the held files. `draw.rs` (T-6564) is not edited, so `way_conns` keeps its name;
rename it to `lay_single_pairs` with its one draw.rs call once T-6564 lands (code health). `net/conns.rs` (T-6564) is
not edited; its `beside_through` doc ("a way change leaves ...") goes stale and is fixed in the same rename.

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6487`, then `... test conns_tests`, `t4039`,
  `vias_tests`, `t6080`, `t6111`, `t6146`, `t6119`, `t3164`; then one `... test --full`.
- `node trainworld/checks/gates.mjs --change fix`. No app change, so no typecheck or WASM build.
- Fixture: lanes_tests.rs t3137's scene (`api`, `add_route`, `on_edge`, `singles`, `junctions`, `stations_at_ends`),
  laid the game's way.
- Budget: "Trip figures, sim" with `--full` (lines route differently after an edit). Loading and solving are untouched,
  so no NYC figure diff and no held-saves run.

## Estimate
- Similar: T-6111c (+46/-23, track joins, Opus) 37 min launch to landing; T-6146 (+232/-89) 190 min over 10 runs,
  mostly fixture reruns; T-6150 (+237/-181) 141 min.
- This: about -70 production lines, about 100 test lines changed, 4 expected test edits and 1 fixture: **about 75 min**.
- Builder: **Astra** (gpt-6.3-astra), track work.

VERDICT: simplest
