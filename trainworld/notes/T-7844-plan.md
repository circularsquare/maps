# T-7844: tracks that cross without joining are marked where they cross

**Call made mid-build, 12-25 16:32 (orchestrator, to t7844):** Review: artifacts/trainworld/review/t7844-T-7844-code-written-20261225163007611300-opus.md. All three findings stand. Fix 1 and 2 with one rule instead of the step loop (projecting back and forth closes too slowly at shallow angles, so don't do it the reviewer's way): for the picked pair, look once for crossings between those two pieces, nearest along the track first, with no 1 m condition; take a crossing only when the two tracks keep getting closer all the way from the pair to it, measured at a quarter, half and three quarters of the track between (each distance no larger than the one before, starting from the pair's own). If none qualifies, the picked pair keeps its mark and distance exactly as on master, so the 2 m tightenings go too. Fix 3: make the far crossing really cross and assert it with intersect_alignments; add the looped ramp from finding 1 (keeps its 60 m mark) and single tracks crossing at 5 degrees (one ring, 0 m). Then the test, check, WASM, step 1's comparison on the two saves again (now only real crossings may differ: list each), docs and gates, and report. The landing agent does the full run.

**Call made mid-build, 12-25 16:33 (orchestrator, to t7844):** One more condition on the crossing rule, from the track lead: a crossing also counts only when its score (gap plus half the extra way, as already worked out there) is at most twice the picked pair's score. Otherwise the mark stays exactly as on master. The case: two tracks start 100 m apart, get closer all the way and cross 20 km later, with both stops near the start; the mark must stay between the ends at 100 m. Add that as a test row next to the looped ramp. The 30 degree crossing with the stops on its narrow side must still pass (652 against 589). For the 5 degree single-track row, put the stops on opposite sides of the crossing, so the crossing wins; with both stops on the narrow side of a very shallow crossing, master's mark is right and stays. In notes/T-7844.md list as left alone: a joint between the loose end and the crossing, where the picked two pieces don't cross and the mark stays as on master. If your measured scores contradict any of this, say so in the report and don't change the limit yourself.

**Call made mid-build, 12-25 16:35 (orchestrator, answering t7844's question 1):** (A), as you describe it: one nearest_on from the picked pair's other point back onto the loose end's side gives the piece and place to test from. Measure the quarter, half and three quarter distances from that projected place, and compare the crossing's score with twice the picked pair's score, not the projected one's. When no crossing qualifies, return the picked pair untouched, never the projected place. The looped ramp (its loose end is the nearest own track, 60 m) and the far crossing at 20 km must both keep master's mark. If a stop's joint also lies between the projected place and the crossing, the mark stays as on master: that is the case to list as left alone. Question: "In Row 1 (90 deg tour, stops at -880 on 2 km tracks) and Row 2 (30 deg, narrow and wide sides), station A at -880 splits Track A into a 120 m stub e_A1 (-1000..-880) and main piece e_A2 (-880..+1000). pair_gap picks the loose end (-1000,0) on e_A1 paired with other on e_B2, so the picked pair pieces (e_A1, e_B2) do not cross. Options: (A) Do one nearest_on from the picked other point back onto the loose end side (no 1 m cap) to get own_edge and own_s, then run the exact crossing check (monotonic 1/4, 1/2, 3/4 distances + score <= 2*picked) on (own_edge, other_edge), keeping master mark if none"

**Anita, 12-25**, on the gap marks: "it seems liek gap UI is a bit confusing / people arehaving trouble understanding it." Example: `artifacts/trainworld/review/detour-tour/gaps.txt` stop 3, picture `gap-3-crossing.png`. For 0.5.2, on master by the evening of 12-27.

## Cause (read and replayed on the 15:14 WASM, `artifacts/trainworld/scratch/gaps1/cross.mjs`)

- `pair_gap` (`sim/src/track/wasm/gap.rs`) finds the place where two stops' tracks come nearest, starting only from loose track ends. A crossing is not an end, so it pairs one piece's far end with the crossing: 998 m in the replay.
- The app picks the words by length: over 50 m "No track here for", else "These tracks don't connect" (`routeMarks.ts`). So a crossing gets the wrong one, and red dots run down track that is there.

## The change

`pair_gap` picks its place as it does today. Then the place **slides** to where the two sides come closest from there:

1. From the point on the other side's track, take the nearest point of the loose end's own side (`nearest_on`), then the nearest back on the other side, and so on, while each step is at least 1 m on the ground (`1.0 * k0`) shorter than the one before, at most 8 steps.
2. `nearest_on` also returns the piece it hit. When the two pieces of a step cross (`cross::intersect_alignments`, after `cross::same_copy`), the place is that crossing, gap 0; of several, the one nearest to the step's point, then the lower chainage on the first stop's piece, then on the second's.
3. A crossing found so is taken. A slid place that is not a crossing is taken only when its score (gap plus half the extra way, today's) is lower than the picked one's; else the picked one stays. (The score alone would turn down a crossing sharper than about 37 degrees with both stops on its
   narrow side: 652 against 589.)

A real hole stays: from the far side of a hole the nearest own track is the loose end itself, so the first step moves nothing. Crossings elsewhere are never looked for, so none can win over a hole from afar; that is why this replaced a search over all crossings
(`notes/T-7844-check1.md`, failed). Level plays no part: under a flyover the tracks don't connect either. The app needs nothing: 0 m draws one mark and says "These tracks don't connect".

Left alone: a sharp crossing with a joint between it and the picked place, where 8 steps can end short of it (the mark then sits near it, with the shorter length); tracks side by side that never cross; a hole whose own track also passes over the other side close by.

## Work

Nothing in an edit. In the worker's `routeFaults` query, at most 8 more `nearest_on` calls and 8 crossings of two pieces for each line with a gap, beside one call for each loose end today. Count `nearest_on` calls on the big save with one line broken by a removed piece, on master and in the tree: at most 8 more.

## Test rows, all inside `gap_tests.rs` `broken_line_marks_the_removed_piece`

| Shape | Mark |
|---|---|
| Two 2 km doubles crossing at right angles, stops near the ends | the crossing, 0 m |
| The crossing at 30 degrees, with the stops on its wide side and on its narrow side; and one track a level up | the crossing, 0 m |
| A real hole of 500 m between two ends in line | as on master, 500 m |
| A crossing with a loose end 38 m past it | the crossing, 0 m |
| The 500 m hole, with other track of the same two sides crossing 1 km away | the hole, as on master |

## Done

- **Step 1, on the change alone:** a script of the builder's own (it may copy `cross.mjs`) opens `player-typical.save` and `player-big.save` with master's WASM and its own (`agent_cargo.py wasm`), takes out one piece at a time under a line, 100 pieces each, and lists every line whose mark differs. Each one that differs must be nearer to the removed
  piece or sit on a real crossing; if not, a crossing too needs the
  lower score (point 3), sharp crossings stay as they are today, and it is run once more; if that isn't enough either, stop and report the list.
- The rows above, `agent_cargo.py test gap_tests`, then the full Rust run the landing asks for.
- `docs/ui-building.md` "The gap", one sentence. Changelog, area `track`, `--fix`: "a line's red mark now sits where two tracks cross without joining".
- No game run: the app is unchanged. T-7845's run has a picture of this example.

## Production files

- trainworld/sim/src/track/wasm/gap.rs#pair_gap, #nearest_on
- trainworld/sim/src/track/wasm/gap_tests.rs#broken_line_marks_the_removed_piece
- trainworld/docs/ui-building.md, trainworld/changelog/next.json

No string, no rule row, no stops or waypoints. Budget row: Trip figures, sim. About 60 minutes. Second check `notes/T-7844-check.md`: simplest, pass with fixes, all in.
