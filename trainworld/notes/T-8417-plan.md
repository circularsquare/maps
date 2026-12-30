# T-8417 plan: a cut of moved track keeps the move

**Call made mid-build, 12-30 11:57 (orchestrator, to t8417):** Good stop; this one is mine to settle, not Anita's. Yes: the planned cuts use the existing exact planned-junction mode, so the crossover keeps its length, with the plan's clearance and ramp checks. If an exact cut would leave a part shorter than that mode allows for planned junctions today, both cuts slide together to the nearest spot where it doesn't, between the marks either side; never each by itself. The laid cut keeps snapping as now. If the planned shape and the laid shape then have a different number of corners on a part, that's fine as long as the ends and joints match. Note the choice in one line of notes/T-8417.md, build the rest as planned, then 'Code written'.

**Call made mid-build, 12-30 12:24 (orchestrator, to t8417):** The test is right: after Discard, or after deleting the moved track, no move may be left (a.has_move_plan() false). So it is your code: find why an entry survives. Likely the remap now runs before pruning and carries an entry over to pieces that are gone or are back at their built place; the general rule is 'an entry lives only as long as its piece exists and still differs from what is built', kept in one place, not a special case for discard. Fix that, then finish the plan's checks: your move_plan tests, the crossover tests by filter, gates, WASM and the plan's game run. No full suite (its guard stays). In the report say in plain words what was left behind and why, and what a player would have seen. Known on master, not yours: t7118_her_warsaw_joints_heal_on_load fails (T-8370).

**Call made mid-build, 12-30 14:55 (orchestrator, answering t8417's question 1):** Keep the reviewed implementation on both points. 1: the edit-only stub flag stays, the geometry test is not restored, since review 2 showed a 6 m tail fools it. 2: keep the reset of a platform slide where a removal's cut has no room, on retained track too. A deletion the player asks for must go through, so no new refusal: the platform going back to its laid place is the smaller loss, and it still shows on the map before Construct. These two calls now stand at the top of the plan, where the close check reads them. Say both in the report as chosen differences from the plan, and rewrite the plan's sentences in docs only if one states the opposite. No code change for either. Carry on with what is left: the NYC run with the stop clicked off, then edit-work typical. Question: "T-8417 close check flags two differences. Review 2 specifically requires recording platform-only remnants because a 6 m tail fools the plan geometry test. I recommend keeping the edit-only stub flag instead of restoring that test. Review 3 requires whole deletion to succeed and partial deletion to stay buildable. Current cut_whole retries any no-room removal by resetting both neighboring platform slides, even on retained track. Should I keep this reviewed implementation, restrict resetting to a slide on a wholly deleted track and refuse a partial deletion if the slide cannot fit (would change "

**Call made mid-build, 12-30 15:03 (orchestrator, to t8417):** Neon's last review: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8417-T-8417-code-written-20261230145731009755-neon.md, both points in Whole::target (net/move_plan.rs). Check each against the code first. Point 1: the early return for a piece that stays ignores lo.2 and hi.2, so a cut can end within 5 m of a joint the player dragged, and Construct is refused. If you confirm it, mend it as the review says and add the case to an existing dragged-joint test, one that fails without the fix. Point 2 (0/0 when two platforms are exactly twice the clearance apart) is very rare: a one-line guard if that is all it takes, no test. Change nothing else; the settled decisions at the top of the plan stay. The tree is rebased onto 348b22dbf and its gates pass: don't rebase. Then run the move_plan tests, the Rust compile check and gates, no WASM, no game run and no full suite: the landing runs those. Report ready to land, with Fate.

**Fault.** A stop click can lay a crossover on built track that waits to move. Its two cuts end that stretch's move: the
stretch goes back to its old place with a kink, its neighbours' blueprints stay, and Construct is refused ("Track alignment
error"). Why a cut ended a move: T-4864 (bb14271ec) dropped a cut piece's plan so a reused id couldn't inherit a stale move,
and T-7546 kept that. No shape that can't be split and no double charge was behind it.

**Rule.** A cut never moves track. Each part of a cut piece, built or planned, keeps its share of a waiting move, and a
crossover the game lays on it moves with it. Construct builds it all in the new place.
**Who cuts.** Automatic crossovers, and deleting a part of a piece (what is left keeps its move). Drawn track is not one of
them: `add_route` plans in the moved view, finds its spot there and writes the plan itself (`has_mp`), past 15 planned joints
too. A new station on a moved piece stays refused (DECISIONS 2026-12-26).

**Steps** (under `sim/src/track/`)
1. `net/move_plan.rs` `moving`: note every piece the plan reshapes, or whose end or joint it moves, not only planned track
   (`waits_to_move`). `PlannedWhole.stops` becomes marks: stations, and joints (`joints_on`) with half length 0. Splitting a
   piece makes its joints real (`apply_host_edit`), so a joint can end up as an end.
2. `cut_moving` follows parts: a second cut names a part of the first (5 to 8, then 8 to 9), and today only cuts of the first
   id are followed, for planned track too. Each new end gets its planned place in `plan.nodes`, each mark its place on its part.
3. A crossover's two cuts are one mark, middle and half length, so it is as long in the new place.
4. `world/reroute.rs` `apply_rerouted_inner`, the order: `cut_moving` first. Then `anchor_pieces` only for pieces it didn't cut.
   Then `edge_ends`, where `follows` loses its `move_plan.edges` test, so a branch whose joint is now on another part, or is a
   real junction, stays. Pieces deleted, merged or replaced lose their plan as now, so a reused id inherits nothing.
5. The crossover's own shape, for each new crossover piece with a moved end, cut or no cut:
   - Same two nodes as a part of the track: that part's planned corners and ramps. This is what it stores today at the laid
     place, and it covers `plan_crossover` and `lay_alongside`, which cuts nothing. `crossover_s_along` only draws previews.
   - Between two singles (`plan_crossover_across`): its lead-in code, from `dir_a` to `tighten_leads`, becomes one `Network`
     function of two points and headings, called for the laid place and again for the planned one.
6. Where the moved line can't be cut (`cut_line`: 5 m from an end or junction, a ramp, beside a corner), the planned cut goes to
   the nearest spot that can, as in T-6660. A crossover's two cuts slide together, between the marks either side. The laid cut stays.

**Is a refusal new?** Not for drawn track (goal Track 4). A stop click is refused only if the whole stretch between two marks has
no spot, such as all ramp after a level change: `NoRoomForCrossovers`, today's text. Today that click goes through and
Construct is refused, so it only comes earlier.
**After the cut.** Undo and redo: the plan is in the same edit. Saves: no new field. The parts and the crossover meet at moved
nodes, so they are one group, and dropping the move sends all of it back (`MoveKeepsTrack` if planned track doesn't fit there).
Price: per piece, so two parts cost what the whole did. Done is unchanged. Waypoints: T-8366's `by` takes the same map.
**With T-8183.** Its look at waiting moves leaves hosts whole and never gets here. This is for real edits. Land T-8183 first.

**Tests**, in `wasm/move_plan_tests.rs`, no new test function:
- `t7546_a_branch_follows_its_moved_track`, cut at 900 m. Old: the piece and its branch lose their planned shapes, the joint its
  place. New: both parts and the branch lie within 1 cm of before, the joint in `nodes`.
- `t7546_an_edit_that_ends_a_move_is_a_discard`, cuts at 700 and 885.35 m. Old: `MoveKeepsTrack`. New: the cut goes through and
  the move stays. Its other refusals (drop the group, drop all, delete) stay.
- A helper called from the first: a stop click lays a crossover on dragged track, then one alongside, then one between singles.
  The rest is drawn as before, undo, redo, Construct accepted. Again with a drop of the move.
- Run `agent_cargo.py check`, `test`, `wasm`, then `artifacts/trainworld/scratch/t8183c/9-after.js` in the game.
**Docs.** `track-and-service.md` l.143: drop "or cutting", add "Split, each part keeps its share of the move." R7, for Anita (26 words), in
player words: "Splitting a track or joining two never changes where it lies or its height, and moved track keeps its move until you
construct or discard it."

## After the review
Read in tree t8417, nothing run. All four faults hold. Fault 1 is wider than reported: `target` spreads a cut between the marks, so
beside a slid station a crossover can be planned tens of metres from where it is laid, on track that doesn't move.

**Rule.** After any edit, a piece has a planned shape exactly when its rails or an end of it will lie elsewhere than they are laid.
Where it will lie comes from the old pieces it covers: their planned lines, cut and put end to end as the edit cut and joined the
laid ones. A new crossover is planned from where its two ends will lie. What is removed takes its move with it.
**Where.** `cut_moving` becomes one pass, `carry_moves`, called once in `apply_rerouted_inner`. `moving` notes the edit's `Op::Split`
and `Op::JoinSpread` in order; the splits of `apply_host_edit` (`t.cuts`) follow. Each piece left is a list of stretches of old pieces
(piece, from, to, turned round or not): a split divides the list, a join puts lists together, and two stretches that meet again become
one. Then each piece's planned line is built from its list, once. `edge_ends` and `anchor_pieces` stay for pieces neither cut nor joined.

1. **Slid station** (about 15 lines). On a piece whose own line and ends stay, a cut goes at its laid place and slides only where a
   moved platform will stand. A cut that stays gets no entry in `plan.nodes`; a part whose ends and corners are within 5 cm and whose
   ramps are the same gets none in `plan.edges`. They are never written, so nothing has to clean them up.
2. **Rejoin: in this task** (about 45 lines). The rule covers it; without it R7 would need "until a crossover on it goes", which makes no
   sense to a player. `Beside::new` and `Beside::joined` (`world/join.rs`) already put lines end to end: give them the planned lines, and
   the laid one for a part that stays. `JoinPart` gets the sideways step `aside`, which it lacks. Marks go through `JoinPart::at`.
3. **The marker goes** (`Op::RemovedWhole`, `Moving.removed`: about 10 lines out, 15 in). A stub under a platform takes its share like
   any part, so it still meets the track on the station's other side. Then: a part with a cut end that joins nothing, all of it within
   `station_box_reach` of its stations, is only the platform's own track. It keeps its share only if its station has an entry in
   `plan.nodes`, or other track there has one in `plan.edges`. Else its entries go, with those of its cut ends and anchors.
   - The 12:24 test: each stub holds a station partway along the deleted piece and nothing else there moves, so no move is left.
   - Fault 3: a station at a piece's end has its own move, so its stub keeps its share, straight, from the moved platform.
   - A slid station partway along goes back when its whole track is deleted: its move was a place on that track. Say so in the report.
4. **Crossover beside another: in this task** (about 12 lines). Ask `planned_at` for both ends, which knows joints; today's test reads only
   `plan.nodes`. With both ends joints on one piece, its line is that piece's planned line between their planned places, turned if need be.

**What Construct charges.** `world/history.rs` stays: it charges the built pieces in `plan.edges`, now only those that move. A slid station
charges no track, cut or not. Left: a slid platform that lands on a crossover pushes it along, so the pieces either side get a new end
and are charged whole though their rails stay. Rare, and the price shows it.

**Tests**, in `wasm/move_plan_tests.rs`, no new test function; each must fail before its fix.
- 1, `waiting_line_to_sliding_station`: East slid, the piece cut between the stations. `plan.edges` and `plan.nodes` stay empty,
  `move_plan_cost` and East's planned place are as before the cut.
- 2, `t8417_stop_crossovers_follow_a_move`: the stop clicked off again. The crossover is gone, every piece lies 140 m over, Construct works.
- 3, beside `t7546_track_drawn_on_from_an_end_station_of_a_move`: that station moved sideways, its piece deleted. The move stays, the
  stub is straight and meets the platform, Construct works. The 12:24 assertion is untouched.
- 4, `t7546_a_crossover_lies_along_its_track_in_both_places`: the other leg laid by `lay_alongside`; `lies` is true twice for it.
- Then crossover, reroute and join tests by filter, and the NYC run once more with the stop clicked off at the end.

**Words:** R7 and `track-and-service.md` stay, both become true. **Size:** about 90 lines in, 40 out, 60 of tests. **Files** added:
`world/join.rs`, `world/remap.rs`. `world.rs`, `world/ops.rs` and `wasm/links.rs` go back to master.
**Opus should build it.** The calls are made, but the first build failed by adding a case per kind of edit, and a wrong stretch here
shows up as a wrong price or a kink, never as an error.

First step: put `world.rs`, `world/ops.rs` and `wasm/links.rs` back to HEAD in the tree (the marker goes); the task changes nothing in them.

## Production files
- `trainworld/sim/src/track/net/move_plan.rs`
- `trainworld/sim/src/track/wasm/crossovers.rs`
- `trainworld/sim/src/track/wasm/move_plan_tests.rs`
- `trainworld/sim/src/track/world/reroute.rs`
- `trainworld/sim/src/track/world/join.rs`
- `trainworld/sim/src/track/world/remap.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`
