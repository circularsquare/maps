# T-7228 plan: a merge onto a running line's tail makes a blueprint node

Section 10d of the edit-speed design in notes/, taken out by the orchestrator on 12-21 as its own plan; that design passed its check. Written before T-7227, T-7334
and T-7222 landed: read `drawn_tail_merge` as it is on master first and say in the report where it differs. If the merge already makes a blueprint
node, the task is only its tests: say so and stop there.

## Simplest model

**Invariant: drawing on a running line's track cuts nothing that is built. The cut waits as a blueprint node until Construct.** T-7227 did this for drawn
crossovers; the merge of a drawn single onto a built single tail is the last draw that still splits the built piece at once.

## Changes

- `drawn_tail_merge`: `TailTarget::Split` on a built tail goes through `cut_at` and reads `split_plan_at` (no sketch); `ensure_id` at the merge node reads
  `end_id_at`. A `Join::Loose` end at the bundle node still flips to Auto: a built change, as today.
- Flyover off a running double: no code. One test shows it owes no train work.

## Deletes

The click's own split of a built tail and the planner's sketch for it.

## What the player will see

Drawing a merge onto a busy line no longer makes the game rework that line's trains, so the edit is quicker. Nothing else changes, and Construct gives the same track.

## Edit time and derived state

Less work per edit, none added. Derived state: none.

## Production files

- `trainworld/sim/src/track/wasm/route.rs#drawn_tail_merge`
- `trainworld/sim/src/track/wasm/tests/answer_tests.rs#*`
- `trainworld/docs/track-rules.md`

## Tests

In answer_tests.rs: a merge onto a running line's built tail owes nothing, and Construct equals the twin drawn on a blueprint; a flyover drawn off
`line_and_blueprint`'s running double with the ramp switch on owes nothing. R13 names them; a row names at most five tests, so fold the new ones into one or leave
out the weakest and say which. Budget row "Edit speed": the full suite is the landing's, one `edit-work.mjs` count against master.

About 50 minutes, builder Opus.

VERDICT: simplest
