# T-7805: a waypoint pointed at track not joined to the line is answered at once

**Call made mid-build, 12-28 11:15 (orchestrator, to t7805):** Your base is old: master now has T-8106 landing A, T-8115 and T-7302, and t8115's commits in your tree are on master in their final form. Bring only your own uncommitted diff (7 files) onto today's master, the way notes/landing-queue.md in the main tree describes; next.json conflicts settle by themselves in agent-tree.mjs rebase. Then build the WASM again and run edit-work.mjs typical and then big, both refused before because of the old base. Run the tests nearest your change once after the rebase. If a step in your tree is refused, report which. Report the edit-work verdicts, and say plainly whether the original case (piece 4075, tram track, refused before joined_any runs) still needs this change, and what a player sees that is better.

**Call made mid-build, 12-28 11:19 (orchestrator, answering t7805's question 1):** A is done: your branch now stands on master 6e419ac5d with only your five sim files and notes/T-7805.md uncommitted; the eight old commits are gone from it. Your changelog item was left out of the move: add it again with tools/changelog.py add, area performance, not a fix, reworded for what a player really meets (the old text was: pointing a waypoint at track that isn't joined to the line no longer freezes the hover on huge saves). First compile and read your own diff against the new code, then the WASM, edit-work typical, then big, and report. Question: "To bring only our 7 uncommitted files onto master 45010b819 without the 8 old t8115 WIP commits (e66983095..2ae3ae08f), worker rules refuse agent-tree.mjs new, git apply, git reset, and git checkout. Only agent-tree.mjs rebase t7805 is allowed, and it commits our 7 files then replays all 8 old t8115 commits, which differ from master 61a7d3818 in docs/track-and-service.md, platforms.rs, slot_price.rs, and vias_tests.rs (risking conflicts or silent reverts of T-8106 A / T-8115 fixes, and restore only restores to HEAD). Options: (A) you move only the 7 uncommitted files onto master (per notes/lan"

Written 2026-12-28 by the track lead; this is the third version. The third check (`T-7805-check3.md`) found three ways the walk in the second one (46052b1f1) could refuse a waypoint a player can place, so the walk is gone. Read in T-8115's tree; nothing run. One landing, Claude Sonnet, about 35 min. **Start when T-8115 is on master.** Paths are under `trainworld/sim/src/track/`.

## From the check (notes/T-7805-check4.md), part of the plan

- One flood for all stops, never one per stop: `joined_any(a, targets, tram)` in net/paths.rs, stopping at the first target reached; `joined_by(a, b, tram)` calls it.
- The tram flag as CycleInput::of and cut_off take it: `net.stops_tram(&stops) || net.path_tram(&d.path)`, not line_tram.
- Under the test check, both price(&places) and price(&opposite) must be empty when the answer is no.

## What is slow

On the big save, pointing a waypoint for line 35 at piece 4075 gave no answer in an hour. The piece is one of 22 that no track joins to the line. `price_vias` still prices every place, and each search runs to its memory limit.

## Why not `cut_off`

`cut_off` follows trains step by step from a stop. From a waypoint's track it would need the search's own rules on top: a waypoint met on any leg of a shunt, a way out of a planned junction that only a shunting train has, legs the wrong way on one-way track. Each one left out refuses a good waypoint, and each new rule in the search would have to be copied.

The slow spot needs none of that. `Network::joined_by` (`net/paths.rs`) already says whether any track joins two nodes, "whatever way a train would have to turn on it". It walks whole pieces, planned junctions included, so it is true wherever a train could get. A new crossover joins tracks of one piece, or tracks that meet at a node, so it never joins what this calls apart.

## The rule

**A waypoint on track that no track joins to the line's stops has no route, and no place is priced for it.** The answer doesn't change: no search can find one there.

## The change

In `wasm/vias.rs` `via_slot`, after the `Full` test and before `price`: if no stop of the line is joined to the waypoint's piece (`joined_by` from one of the piece's end nodes, with the line's `tram`), go straight to the place it picks for `Unrouted` today.

- The stops: every `node` and `serves` of the line's runs and `d.stops`, and the other stations of their complexes (`stand_nodes`), as `cut_off` lists them. One joined stop is enough to price as today, so on a normal line the first one ends it.
- The other run isn't priced for `WrongWay` either: no run gets there.
- With `left_out` it isn't asked, and the answer is None as now.

About 12 lines. No new function that walks track.

**Dropped from the second version:** `cut_off` from a waypoint, and asking it before the searches without a limit. What that leaves: track that is joined to the line, but that no train can reach even over new crossovers, still searches to the end. Nobody has met it, and T-8125 makes the estimate see more of those cases.

## What the player will see

Pointing a waypoint at track that isn't joined to the line gives its answer at once on every save. The answer, the tag and what a click does are the same.

**Not asked for:** nothing. **Strings, track rules, goals:** none change. **Derived state:** none.
**Stops and waypoints:** stops keep `cut_off`, which says no in more cases. A waypoint gets the simpler question, because it is passed on the way and a stop is stood at.
**Edit time:** one flood over pieces from the waypoint to the first stop for each waypoint hover, no routing.

## Production files

- trainworld/sim/src/track/net/paths.rs#joined_by
- trainworld/sim/src/track/wasm/vias.rs#via_slot
- trainworld/sim/src/track/wasm/vias_tests.rs#t7618_a_waypoint_click_builds_what_its_hover_showed
- trainworld/changelog/next.json

## Done and tests

- Under `Bound::Check`, where the new question says no, every place is priced anyway and none may work.
- `t7618_a_waypoint_click_builds_what_its_hover_showed` gains a waypoint on track joined to nothing: hover and click agree, and the waypoint goes in with the line broken, as today.
- `agent_cargo.py test --full`, `agent_cargo.py wasm`.
- A copy of `artifacts/trainworld/scratch/t7777/hover2.mjs` in your own scratch folder, its `T` changed to your tree (the one it names is gone): the middle of lines 35, 227, 89 and 226, tree against master, same answer, place and way both ways. 35 on 4075 in the tree only, hover and then click, with a hard stop of 2 minutes; never on master.
- **Done:** the hover of 35 on 4075 does no more work than the tree's own hover in the middle of line 35, same run. The click's work goes in the report. If the click is slow, say where; it isn't fixed here.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step does more work than the tool allows.
- Changelog, one item, area performance: "pointing a waypoint at track that isn't joined to the line no longer freezes the hover on huge saves".

**For T-8125, in the same tree, with a counter taken out before the landing:** for line 227 on 5248 and for its row 48, the states settled in the hop with the waypoint against all others, and for the winning place its estimate (`cycle_floor`) against its real time. Into this task's note.

**Stop and tell the track lead** if an answer changes, or if 35 on 4075 misses its limit.

VERDICT: simplest

## Approved after the build (orchestrator, 12-28)

`cut_off` in `wasm/cut_off.rs` changes too, against the plan: its own rule is that it only errs towards false, and on a broken tram line in a shared station it said wrongly that reachable track was cut off. The reason is in notes/T-7805.md.
