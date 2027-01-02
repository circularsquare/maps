# T-8788: after a stop click, runs and strokes agree on which pieces have a line stroke

From Neon's diagnosis by reading, notes/T-8788.md (2027-01-02). Nothing was run.

**Invariant: whether a stretch of a line's spine is drawn is decided once. A stretch too short to draw neither hides the turn stroke of a run there nor is named as the stroke a run rides on.**

Today `line_polylines_by` leaves out a run's turn stroke wherever the line's spine covers the piece, and only then drops spine stretches that are too short to draw. Right after a stop click the spine is the new plan's and the run is the old service's, so a piece can lose both: the run points at a stroke that was never made, and a train there stands off its band until the network is settled (moments on a small save, up to seconds on a big one).

1. **See it first.** A read-only script in your scratch folder (`C:/Users/anita/projects/maps/artifacts/trainworld/scratch/<tree>/see.mjs`, run with node) opens `artifacts/trainworld/scratch/stray-lines/saves/rateast.save` as `t4153-net.mjs` does, makes the same stop click and prints, before anything settles: `line_run_rows(0)` and `line_polylines_of([0])` for piece 33 (expected: the run names a spine entry whose window is too short to draw, with no row of its own), and for piece 1499 the row that run 0 points at (`q.piece` 1499 with its stroke drawn by piece 4024: the crossover folded onto its host, and the check is wrong; `q.piece` 4024: the game is wrong). Write both answers in notes/T-8788.md. If piece 33 shows something else, or run 0 is the second case, stop and report.
2. **The mend in sim:** `line_spines` stores with each entry whether it is drawn (its window passes `drawable_window`), once. Its three readers use that: `line_polylines_by` (leaving out a turn stroke only where the spine is drawn), `drawing` in `runrows.rs` (pointing a run only at a drawn entry), and `stands_by` (a stop's standing place). In a settled network nothing else may change: a turn row that is itself too short to draw is still left out, without using up a branch number.
3. **The check:** `runOwedStopClick` in `t4153-net.mjs` takes the host pair's piece as right only for a row on that very piece that is drawn as part of its host's stroke. Line, fade and distance stay checked.

## What the player will see
Nothing on most lines. On a line whose end moves with a stop click, trains at that end stay on their stroke while the change is settled.

## Edit time
The same lists are walked once, with one comparison more per entry. `edit-work.mjs --saves typical` must stay within 3%.

## Derived state
None.

## Deletes
The order dependence in `line_polylines_by`. T-6974's remaining parts stay: an unsettled network still pairs the new path with old trips.

## Production files
- trainworld/sim/src/track/wasm/polylines.rs#line_spines#line_polylines_by#stands_by#DrawnSpine
- trainworld/sim/src/track/wasm/runrows.rs#drawing
- trainworld/checks/t4153-net.mjs#runOwedStopClick
- trainworld/sim/src/track/wasm/runrows_tests.rs#*

## Done when
- A case in the existing Rust test `t7749_first_stop_removed` (no new test function), with the shape step 1 sees on piece 33 of rateast.save: every piece of both runs names a stroke that exists. Seen to fail first. If two tries don't give the shape, stop and report what is needed.
- After `agent_cargo.py wasm`: `node trainworld/checks/t4153-net.mjs 2 12 artifacts/trainworld/scratch/stray-lines/saves/rateast.save` passes (on master it fails in 39 s with three faults on line 0), and `node trainworld/checks/t4153-net.mjs 2 12 nyc` still passes (57 to 69 s on master).
- `edit-work.mjs --saves typical`, `agent_cargo.py check`, gates.
