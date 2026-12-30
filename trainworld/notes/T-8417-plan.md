# T-8417 plan: a cut of moved track keeps the move

**Fault.** A stop click can lay a crossover on built track that waits to move. Its two cuts end that stretch's move: the
stretch goes back to its old place with a kink, blueprints of its neighbours stay, and Construct is refused ("Track
alignment error"). Why a cut ended a move: T-4864 (bb14271ec) dropped a cut piece's plan so a reused id couldn't inherit a
stale move, and T-7546 kept that. No shape that can't be split and no double charge was behind it.

**Rule.** A cut never moves track. Built or planned, each part of a cut piece keeps its share of a waiting move, and what the
cut was made for goes with it. Construct builds it all in the new place.
**Steps**
1. `net/move_plan.rs` `moving`, `cut_moving`: take every piece the plan reshapes or whose end or joint it moves, not only
   planned track (`waits_to_move`). `reroute.rs` `apply_rerouted_inner`: the `edge_ends` test keeps those parts. Pieces
   deleted, merged or replaced still lose their plan, so a reused id inherits nothing.
2. The target line is cut where the laid cut goes on it (`PlannedWhole::planned`). Platforms keep their length there. A
   crossover does too: put its middle and half length among those marks. Each cut's node gets a planned place.
3. A second cut names a part of the first (5 to 8, then 8 to 9). Today only cuts of the first id are followed. Follow the
   part, as `after_cuts` does. This is a fault for planned track today too.
4. The crossover itself: its curve is worked out again on the target line between the two planned cuts, from the same
   offsets (`crossover_s_along`, moved from `wasm/crossovers.rs` to the network so `cut_moving` can call it), and saved as
   its planned shape.
5. Joints of branches on the piece (`joints_on`), stations and stops go to their part with their planned place, as
   `w.stops` does for stations. Waypoints: the same map, in T-8366's `by`, whichever lands second.
6. A target line that can't be cut there (`cut_line` refuses: too near a corner or a ramp): the edit is refused, never half
   a move. For an automatic crossover that is "no room here", so the placer tries its next spot.

**Who cuts.** An automatic crossover, or drawn track past a piece's 15 planned joints. Both go through `Op::Split`, so one place
covers them. Other drawn track cuts nothing until built. A new station on a moved piece stays refused (DECISIONS 2026-12-26).
**After the cut**
- Undo and redo: the plan is in the same edit, as now. Saves: no new field (`LMP1` holds nodes and pieces).
- The parts and the crossover meet at moved nodes, so they are one group. Dropping the move sends all of it back to the
  laid place, where the crossover also has a shape. If planned track doesn't fit there: `MoveKeepsTrack`, as now.
- Price: a moved piece costs its new price in full, added up per piece, so two parts cost what the whole did. A crossover
  built at Done is paid then and again with the move. Proposed: at Done, a crossover on track that waits to move stays
  planned if its line waits anyway (`finalize_line_crossovers`). A running line's is built at once and pays twice, as any
  built track that moves does.

**With T-8183's fix.** The look at a waiting move leaves hosts whole, so it never gets here. This plan is for real edits, where
the page learns the new ids. Land T-8183 first.
**Tests** (`wasm/move_plan_tests.rs`), expected results that change:
- `t7546_a_branch_follows_its_moved_track`, cut at 900 m. Old: the piece and its branch lose their planned shapes, and the
  branch's joint its place. New: both parts and the branch keep them, within 1 cm of the whole.
- `t7546_an_edit_that_ends_a_move_is_a_discard`, cuts at 700 and 885.35 m. Old: `MoveKeepsTrack`. New: the cut goes through and
  the move stays. Its three other refusals (drop the group, drop all, delete) stay.
- New: a stop click that lays a crossover on a dragged piece: the rest is drawn as before, Construct is accepted, undo and redo,
  a second crossover, drop the move.

**Docs.** `track-and-service.md` l.143: "or deleting or cutting the moved constructed track" becomes "or deleting the moved
constructed track", and after it "Cut, each part keeps its share of the move." No row of `track-rules.md` says a cut ends a
move. R7 is nearest. Old: "...while joins put profiles end to end." New, for Anita: "...while joins put profiles end to end;
both parts of a split keep a waiting move."
