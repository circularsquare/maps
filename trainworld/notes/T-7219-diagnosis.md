# T-7219 diagnosis: siding on a merged leg (t7219d, 12-20)

**Next: a code fix within the plan, in `ways.rs` `crossover_across`. No design round; the mid-build call holds.**

- **Premise the failed runs assumed:** leg A's east half (`a_e`, siding node to merge node) is read as plain track, so
  the fault is in the merge walk, the links at the double, or leg B being taken for a crossover (rerun 5).
- **Observation:** `a_e` itself is taken for a crossover; leg B is not, and both links at the double survived the split.
  - `a_e e=5 xo_across=true stub_xo=true is_xo_single=false linked=[(3, 0)] / [(4, 0)] run=([(5, true)], false)`
  - `leg_b e=3 xo_across=false stub_xo=false`
  - `node 4 ends(c,side,marked,far)=[(3, 0, false, Some((1, true))), (8, 1, true, None), (10, 1, false, None)] through=None`
  - `node 3 ends(c,side,marked,far)=[(4, 1, false, None), (7, 0, true, Some((1, false))), (11, 0, false, None)] through=None merged_at=false`
- **Why:** `stub_crossover` holds for any single with one partner at each end where both partners also fork: here
  a_w to {a_e, siding} and stem to {a_e, leg B}. `crossover_across` then walks from the siding, meets its bare end,
  never reaches the merge and answers "crossover". Rerun 5 changed how that walk passes later nodes, so it could not help.
- **What follows:** at node 4 both the siding (marked) and `a_e` count as branches, so leg A's west half stops there and
  votes both ways. `leg_far_link(a_e)` returns None on its crossover check, so `merged_at(3)` is false and leg B votes
  both ways at the merge.
- **The test is right.** Its layout is the review's (merge drawn manually, second leg marked, siding on a leg). Under R55
  leg A stays eastbound, leg B westbound, the stem two-way, and the siding takes leg A's way. Keep the expected ways.
- **Fix to build:** in `crossover_across`, after the `stub_crossover` check, return false when at either end, at an
  all-single node, `s` is unmarked and another end on its side is marked: the mark says `s` is the through track there.
  Real crossovers are marked at both ends (`t7128_old_save_marks_branch_and_crossover_not_main`). Nodes with no marks
  keep the shape test. Either end is enough, so a siding on the marked leg B is covered too: add that case to the test.
- **Keep rerun 5's walk:** a passing loop with a siding on one leg still needs it for the other, marked leg.
- **Traced by hand, not run:** with that change node 4 gives a through pair, `leg_far_link(a_e)` gives `(1, true)` against
  leg B's `(1, false)`, the merge holds, and all five ways come out as the test expects.
- **Related gap, from reading only:** `ends.rs` `mark_old_branches` (landed in T-7128) skips `crossover_across` legs before
  any mark exists. On an old save with this shape it would skip `a_e`, take the siding as the through leg and store the
  mark on `a_e`. The fix above can't undo a wrong stored mark. Settle it in this task: test the shape saved at body level 16.
