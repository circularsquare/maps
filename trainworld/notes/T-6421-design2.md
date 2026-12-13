# T-6421 design 2: "run together" from drawn rails crossing, not from a sampled order

**Mid-build call (orchestrator 13, 12-13 15:50, PLAN CHANGE from artifacts/trainworld/claude-reviews/t6421-review.md, settled yes):** an end that shares its place with no other keeps master's position (stored offsets, extents taken from them); drawn offsets apply only to ends that do share a place. Moving every end to its drawn offset eased a lone new quad onto two other tracks' drawn ±2 m (T-6081, and likely T-5186, T-6111, T-5578). Every node the design clears is a grouped one, so the save results should hold; rerun the three-save test to confirm.

Read only, 12-13. Inputs: notes/T-6421-plan.md (its top calls stand: unpushed rails, no `spread_all` on trials,
`linked_target`/`linked_onto` return a `TrackId`), notes/T-6421-check.md, the tree diff on tw/t6421, its
notes/T-6421.md, and both builds' output of artifacts/trainworld/scratch/t6421/tallinn.mjs (rerun here, same numbers).

## Why the plan's test fails
The plan asks "same left-to-right order at one point d along each track". Two continuous rails swap order only by
crossing, so a single point is a proxy for "did they cross", and a poor one: at Tallinn 623 piece 529 bends 127.5
degrees by d = 141.87 m, so any normal taken there measures across the bend, not across the tracks (530 reads -5.36 m
from 529's centre). A closest-point offset or a shorter fixed d moves the same proxy around; a short d (one pitch,
or "first sample where separation changes by half a pitch") would also miss 433's crossing at 17.87 m if it is
placed under it, and every distance is a new tolerance. Asking the drawn rails directly needs none.

## The rule
**Invariant (I-6421, unchanged):** two moves through a node cross only if their tracks' drawn order swaps across it.
**How order is read:** two piece ends on one side run together when no track of one meets a track of the other at
the node (drawn end offsets less than `TRACK_PITCH_M / 2` apart, as the plan has it) and no drawn rail of one
intersects a drawn rail of the other within `RANK_D` of the node (chainage from the node end on each piece, capped by
its length). Everything else in the plan stays: groups in rank order by extents, `pos` = group place + drawn offset,
onto ends take their target track's `pos`, `edge_pieces` empty means not together.

Why this is the order: within the stretch both pieces cover, two rails keep their node order exactly when they don't
intersect. So no sample point, no normal, no heading orientation; a swap-and-swap-back now splits too (it falls back
to rank blocks, master's answer), which removes half of the plan's DECISIONS lie.

**Shared with T-6416:** `find_crossings` already confirms flat crossings with drawn-rail hits (`rail_hits` ->
`chords` -> `cross::same_copy` + `cross::intersect_alignments`). Both now call one helper, "hits between two sets of
rail chords", so "do these drawn rails cross" has one implementation. find_crossings keeps its own eligibility
(beyond `SHARED_NODE_CLEAR` of a shared node, level, centre-line candidate); the junction counts any hit. Far hits
(25-200 m) can therefore show both a flat-crossing mark and a junction mark, as on master whenever rank order
reverses; I keep that rather than add a split rule, since a split at 25 m loses shallow crossings whose centre lines
cross inside 25 m but rails beyond it (neither place would mark them).

## Each node
| Node | Rails meeting at node / hits within 200 m | Grouping | Moves | Result |
|---|---|---|---|---|
| Tallinn 623 side 1 | none (offsets +6 532, +2 530, -2/-6 529, 4 m apart); no hits | one group | pair 1:1 with quad 534 in the same order | **no mark** (right) |
| Tallinn 433 side 0 | 317 meets 313.1 at the node (both -2.0 unpushed; E16 link); 317 x 313.0 at 17.87 m | [313], [317] by rank (317 left: 0.82 vs -1.34) | 315.1->317 at +6, 315.0->313.0 at +2: swap | **mark** (right) |
| Tallinn 560 side 0 | none (473 +6, 469 +/-2, 471 -6); no hits within 469's 20 m (473 gets to 1.19 m of 469.1 but never crosses) | one group | 1:1 with quad 482 | **no mark** (right) |
| Tallinn 561 side 1 | 467 x 461.1 at 21.84 m, x 461.0 at 30.80 m | 461 with 465; 467 apart | 495s3->467 lands left of 461 | **mark** (right) |
| Niigata 407, 408 | e331 (+6,-6) and e332 (+2,-2): 4 m apart; `rail_hits` empty (T-6416 test asserts it) | one group | 1:1 with quad e329 | **no mark** (right) |
| Niigata 400 | island e327/e328: `rail_hits` empty | one group | as drawn | no mark, as master |

A gap test ("rails stay at least half a pitch apart within d") would be no simpler and gets 560 wrong (1.19 m at
20 m). At 561, if 467 ties ahead of 465 in rank, 467 also groups with 465 and only its real conflicts with 461
remain; either tie order keeps the mark.

## 433 in the tree is a second fault, not the order test
With the meet test as written, 317 (-2) and 313.1 (-2) are apart by 0 m, never together, so 433 should keep its mark
under the plan's rule too (worked through above, same frames as master). The tree lost it, which means 317 joined
313's group: its node offset must have come out about 0, exactly 2.0 m from both 313 tracks (passes the strict `<`),
i.e. `node_rail` did not pick up 317's E16 end. Likely causes: `linked_rail_source` / `linked_ends` reads state
not yet built when `compile_node` runs at load (master's renderer asks later), or a stale tree WASM. **Step 1 of the
rework:** print at 433 each end's node offset; expect 317 = 313.1 = -2.0. Fix the cause in `node_rail` if not. The
rail test does not hide this fault: an unlinked 317 rail at 0 may well not cross 313.0 within 200 m.

## What changes in compile.rs (and drawn.rs)
- `compile_node`'s `together`: keep the `edge_pieces` and meet checks; replace the sample/normal block with "any hit
  between the chords of `tracks(a)` and `tracks(b)`", each rail's chords over [0, min(len, RANK_D)] from its node
  end. Chords are built once per track end, only on sides with 2+ non-onto ends (in the `rails` vec beside `off`).
- drawn.rs: `chords` takes a chainage range; one `chord_hits(left, right, same)` helper holds the `same_copy` +
  `intersect_alignments` loop; `rail_hits` calls it with full-length pushed rails, `compile_node` with `node_rail`.
  `node_rail` never touches `spread_all` (pushes empty), so trials and rollbacks stay as the plan's call (1) wants.
- Doc comment on `compile_node`: the I-6421 sentence plus "order swaps where drawn rails meet or cross".
- Heights are ignored: a node's ends start level, and flying nodes already have no mark.

## Tests
- mend_tests.rs `t6416_her_niigata_parallel_tracks_cross_nothing` (ignored, real saves): Niigata 407 and 408 false,
  400 false; Tallinn 623 false, 560 false, 433 true, 561 true; print 433's end offsets (317 = 313.1). Keep the node
  lists for all three saves; stop rule as the plan (a gained node in any save stops the work). Expected Tallinn list:
  master's minus 560, plus nothing; any other loss is listed with its grouped ends and must have no rail hits.
- connect_tests.rs: the tree's `junction_crosses` asserts at both quad nodes stay.
- The plan's stay-green list unchanged (T-3969 both ways, flyover, lanes). No new unit test: the real save covers
  433-type branches, and conns_tests already guards double Ys crossing just past the node.

## Edit time
Per compiled node, for multi-end sides only: chords of each track over at most 200 m and pairwise segment tests
(tens of segments per rail). No whole-world scan, no `spread_all`. NYC load time compared with master in the same
run, as the plan's step 1.

## What the player will see
As the plan: no Y where tracks carry on side by side (Niigata's quad gap, Tallinn 560), no junction delay there;
real branches and crossings near a node keep their mark and delay (Tallinn 433, 561). DECISIONS lie shrinks to:
tracks that cross more than 200 m from the node read as side by side there (find_crossings' or nobody's, as today).
Changelog item as the plan.

VERDICT: simplest
