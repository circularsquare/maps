# T-8417 plan: a cut of moved track keeps the move

**Call made mid-build, 12-30 11:57 (orchestrator, to t8417):** Good stop; this one is mine to settle, not Anita's. Yes: the planned cuts use the existing exact planned-junction mode, so the crossover keeps its length, with the plan's clearance and ramp checks. If an exact cut would leave a part shorter than that mode allows for planned junctions today, both cuts slide together to the nearest spot where it doesn't, between the marks either side; never each by itself. The laid cut keeps snapping as now. If the planned shape and the laid shape then have a different number of corners on a part, that's fine as long as the ends and joints match. Note the choice in one line of notes/T-8417.md, build the rest as planned, then 'Code written'.

**Call made mid-build, 12-30 12:24 (orchestrator, to t8417):** The test is right: after Discard, or after deleting the moved track, no move may be left (a.has_move_plan() false). So it is your code: find why an entry survives. Likely the remap now runs before pruning and carries an entry over to pieces that are gone or are back at their built place; the general rule is 'an entry lives only as long as its piece exists and still differs from what is built', kept in one place, not a special case for discard. Fix that, then finish the plan's checks: your move_plan tests, the crossover tests by filter, gates, WASM and the plan's game run. No full suite (its guard stays). In the report say in plain words what was left behind and why, and what a player would have seen. Known on master, not yours: t7118_her_warsaw_joints_heal_on_load fails (T-8370).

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
