# T-7958 plan: the placed-track check also watches height

**Agreed (orchestrator, 12-27), with the check's fixes (T-7958-check.md, simplest, PASS WITH FIXES); these win over the text below.** 1. In the op walk a piece's heights also count as changed on purpose when the op holds an `Op::Node` whose level differs from `net.node_level` at either end of the piece: whole flat pieces raised or lowered send no `Op::Edge`. 2. No new test function: the five ramp cases go into `i3_catches_moved_rails`, plus two rows that must stay quiet, a flat piece raised whole and a dead end lifted to a bridge. 3. If an existing test starts noting an I3, stop and report it with the test's name; no exception, no wider tolerance.


Track lead, 2026-12-27, read against master of that afternoon (T-7959 and T-7964 are in). One landing, Sonnet, about 1.5 h. Goal Track 1. No player text, no
changelog item, no rule row: R3 and R7 already name I3. Nobody but 8800 and dev builds runs the check.

## What is wrong

I3 (`invariants.rs`) samples rails before an edit and looks for them after it. Two gaps:

1. It compares x and y only. A cut that slid a ramp 32 m along its piece passed (Edinburgh line 8, 12-26).
2. It takes a piece whose heights changed as reshaped on purpose, and skips it. `piece_shape` is the two ends plus `edge_vert`, and `edge_vert`
   is the height profile (chainage, height), not the corners its comment says. So a ramp that moves by mistake also turns off the sideways check there.

## The rule to hold

**An edit that hands a piece no new ramps leaves its ramps where they are.** What the op says decides it, never a guess from the result: raising part of a
piece next to its own ramp gives the same levels in the same order as a ramp that slid, so the two can't be told apart afterwards.

- A piece's ramps are changed on purpose when the op holds an `Op::Edge` for it whose `ramps` differ from the stored ones (`!heights::same`), or an
  `Op::Edge` with data for a part it was cut into. Rebuild, a planned move, a reshape (`keep_on_ground`) and a bridge all come this way.
- For every other piece in the probe that is still `kept`: the ramps before are the ramps after, with a cut piece's parts put end to end.

## What to change

All in `invariants.rs`, apart from the order fix in `split_parts`.

1. **`EditProbe` keeps heights**: per piece, the level at its a end (`node_level`) and its `laid_ramps`, or nothing when the op changes them on purpose.
   Work that out in one small function over the op (`Op::Batch` walked as `op_names` does), given the pieces and `splits`.
2. **`piece_shape` becomes the two ends and `edge_len`**, with its comment put right. A piece raised on purpose now has its rails checked sideways too, which
   R3 asks for. The split branch reads `v[0]` and the last point as today; keep those two readable (a small struct is better than positions in a list).
3. **After the edit**, in `rails_kept`, for each piece in `kept` with heights: put the parts' ramps end to end with `heights::concat` (one part when it wasn't cut)
   and compare with before. The level at the a end, the number of ramps and each `to` must be equal, and each `s0` and `s1` within `RAMP_KEPT_M`. A
   piece with a part that is gone is skipped.
4. **`RAMP_KEPT_M = 0.5`**. Why not 1 cm: on curves over 20 km a cut moves stored chainages by up to 32 cm (T-7959's close check). Say that in its comment.
5. **`split_parts` keeps parts in order along the piece.** It pushes each new half at the end, so a piece cut at 900 m and then at 400 m is listed out of order. The far
   part is `new_edge`, so insert it right after the part it was cut from, as `rails_kept` does for the commit's own cuts. Use one helper for both. Its other
   readers (`net/spread.rs` `StationEdit::before`, `own_station_edit`) only ask which parts belong to which piece, so the order changes nothing for them.
6. **The note** is an "I3" as today, so nothing in the app changes: "piece 12 ramp moved 3.2 m along it" or "piece 12 changed level", with " (preview)" as now.
   One note per edit is enough, sideways first.
7. The I3 lines at the top of `invariants.rs` and in `docs/test-scenes.md` say it covers ramps too.

## What stays unseen, on purpose

- A tool that hands over wrong ramps in its own `Op::Edge`: the check can't know what was meant. Since T-7959 no tool does that for a piece it only cuts.
- Pieces joined into one. `heights::concat` is whole numbers and has its own test in `lateral.rs`.
- A piece with a part deleted in the same edit. Its cut is the same code as every other cut.

## Tests

One new test in `invariants_tests.rs`, `i3_catches_a_ramp_that_moved`, built like `i3_catches_moved_rails` (probe on one world, `after` on another laid alike):

| Case | Noted |
|---|---|
| same ramp in both worlds | no |
| the ramp 2 m further along | yes, "ramp moved" |
| one level higher after its ramp | yes, "changed level" |
| the ramp 2 m further along, and the op hands over those ramps | no |
| a piece with a ramp cut twice, the far cut first, by a real `Op::Split` batch | no |

The scenes already run with I3 on, so the full Rust suite (`agent_cargo.py test --full`) is the real test that it stays quiet. **If an existing test
starts to note an I3, stop and report it** with the test and the note. It is either a real slide, which comes to the track lead, or a purposeful change this
plan missed. Don't widen the tolerance or add an exception for it.

No game run and no work count: players' builds don't run the check, and it adds one short comparison per piece the edit names.

## Production files

- `trainworld/sim/src/track/invariants.rs#piece_shape#op_names#before#rails_kept`
- `trainworld/sim/src/track/net/spread.rs#split_parts`
- `trainworld/docs/test-scenes.md#*`

## Stops and waypoints

Not touched.
