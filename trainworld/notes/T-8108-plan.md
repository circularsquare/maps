# T-8108: a dragged branch ends at the level of the track it joins

Read on 2026-12-28 on `origin/claude/busy-meitner-43a701` (37791fe62: T-8057, not on master yet). Build it after that branch has
landed, since both change `move_plan.rs`. By reading and by T-8057's test; nobody has looked at it in the game.

## What happens

Dragging a blueprint branch's joint along constructed track goes `edits.rs#move_node` -> `move_plan.rs#merge_op_into_plan` ->
`joints_follow`. That finds the joint's new chainage `s` on its host, moves and turns the branch, and writes the branch's
corners and ramps into the move plan. `relaid` keeps the ramps over the same ground (R114) and nothing asks for the level.

The plan's own view does: `net/move_plan.rs#planned_at` gives the joint the host's height at `s`. So on a host that climbs, the
node is at the new level and the branch's ramps still end at the old one (I7: "it ends at another level than its node"), in the
planned view and after Construct. The same happens where the joint stays put and the host is reshaped so that a ramp moves
under it.

## The rule

A joint is at its host's height where it stands, and a branch's ramps run between the levels of its two ends.

## The change, all in `joints_follow`

1. After `s`: `level = cost::level_of(geom::height_at(net.edge_vert(e), s))`, the same words as `planned_at`, and
   `old = net.node_level[j]`.
2. `still` also needs `level == old`. The first `continue` (nothing moved at all) then stays right as it is.
3. After `moved_by_inner`, where `level != old`: for each branch piece at `j`, read its new line from the `Moved` list that
   `moved_by_inner` already returns (it is dropped today with `.0`; it is filled for a move of 0 too), and set
   `d.ramps = heights::between(old level of the a end, &d.ramps, [levels of both ends now], new length, Ramps::of(d.ramp, d.kind))`.
   Only the end at `j` has a new level. With a move of 0 the returned batch is empty, so the piece's data comes from `edge_data`.
4. Put `level` on `j`'s `Op::Node` in the same batch (added if the batch has none), so that the sketch has it when the
   branch's other end is a joint too and its turn comes next.
5. The rest stays: `next.shape` and the sketch take the changed batch. A crossover is written after this by
   `crossover_on_host`, whose ramps already follow the track.

Nothing new is stored: the plan holds no level for a joint, `planned_at` still works it out. Nothing is deleted. About 15 lines.
A branch too short for its ramp is refused by the check every planned edit already goes through. The work is one ramp list per
branch piece at a joint whose level changed.

## Checks (row "Trip figures, sim"; no routes or capacity move on track that trains use, so no `--full`)

- Extend `t7546_a_branch_follows_its_moved_track` in `wasm/move_plan_tests.rs`, no new test function: a constructed host that
  climbs one level, a branch planned on its low part, the joint dragged to the high part. In the planned view and after
  Construct, `heights::broken` finds nothing on the branch and its node is at the host's height. Undo and Discard give the
  save from before. Then the joint kept in place while the host's ramp moves under it.
- Undo step 3 once to see the test fail.
- `python trainworld/tools/agent_cargo.py test move_plan`, then `test t8057`.

## What the player sees

Before: a step in the blueprint branch where it meets the climbing track. After: the branch climbs to the track. No text.

## Stop and report if

- `joints_follow` on master no longer looks like this (T-8057 landed with another shape).
- An expected result of an existing test changes.
- It needs a level stored in `MovePlan`, or a change in `wasm.rs`, `lines.rs`, `vias.rs` or `lineTool.ts` (T-7781 has those).

## Production files

- `trainworld/sim/src/track/wasm/move_plan.rs#joints_follow`
