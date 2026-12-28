# T-7779: no false "rail moved" alarm after a delete

Read on master, 2026-12-28. Still true by reading; T-7762's builder raised it in a Rust test (notes/T-7762.md, "A false I3 alarm").

## Cause

A delete of part of a piece is one batch: split piece 0 into 0 and 4, delete 4. The commit then cuts 0 at the planned branch and
`alloc_edge` hands out the lowest free id, which is 4 again. `EditProbe::rails_kept` (`sim/src/track/invariants.rs`) skips a point
that lay on a deleted part only if one of the piece's parts is not alive. Part 4 is alive again (it is another stretch), so a
point of the deleted stretch is measured against the track that stays: "moved 62.5 m". The height check below it asks the same
question the same way.

## The rule

Which parts an edit took away is read from the edit, never from whether their number is in use afterwards.

## The change

1. `EditProbe::before` notes the pieces the op deletes: a walk of the op like `op_names`, `DeleteEdge` and `Edge` with no data
   put an id in, a later `Edge` with data takes it out. One new field, `gone`.
2. `rails_kept`, before it adds the commit's own cuts: take `gone` out of each split's parts, and remember the pieces that lost
   one (`lost`, local). The cuts are added after, so a number used again counts once, as the new stretch.
3. The point check ("a point past that part's end") and the height check ("a part the edit dropped") also skip where the piece
   is in `lost`. Do the height check's test first: a piece with every part deleted now has an empty list.

About 15 lines. Nothing is deleted. The commit keeps using freed numbers.

## Checks (row "Trip figures, sim"; a check for dev builds, no routes move, so no `--full`)

- The T-7762 test in `wasm/pick_removal_tests.rs` (the scene with the branch planned at 200 m): on a two platform scene, also
  `delete_parts(&[e], &[k], &[])`. Tests assert the rule checks after each edit, so it fails before the change.
- The same delete of the first part (k = 0), where the piece's own number is the one freed.
- `i3_on_split_then_delete_or_downgrade` (`invariants_tests.rs`) already asserts that a rail that really moves is still
  reported. It must pass unchanged.
- `python trainworld/tools/agent_cargo.py test pick_removal`, then `test i3_on`.

## What the player sees

Nothing. The red banner is only in dev builds and on 8800.

## Stop and report if

- The delete still raises I3 with the numbers told apart: then the cause is another one.
- An arm of `i3_on_split_then_delete_or_downgrade` changes.

## Production files

- `trainworld/sim/src/track/invariants.rs#before`
- `trainworld/sim/src/track/invariants.rs#rails_kept`
