Read only: I ran no tests and changed nothing. The game code passes. One new test will probably fail as written. Paths are under `.tw-trees/t7193/trainworld/sim/src/track/`.

**1. The three fixes: all in, each with its test, and each matches the review**
- Renumbered line: a cut now takes the line back out of both the route list and the return list (`world/ops.rs:790-792`, `:828-831`). Test: `world_tests.rs:233-245`, using a two-way line.
- Forced cuts and planned track: pieces listed only because a blueprint joint cut them are dropped (`world/ops.rs:645-657`), and stations are compared on built state and laid platforms only (`passing.rs:151-164`). Tests: `wasm/passloop_tests.rs:234-260` and `:710-711`.
- Change of train type: the route list is used directly. Test: `wasm/passloop_tests.rs:638-643`, covering both platforms and undo.

**2. New faults: none that block landing**
- Forced cuts: the cut halves are still refitted, so timetables still rebuild. Several cuts of one piece carry over correctly.
- Undo and redo replay the stored inverse and never sort again. Previews run the same sorting code as the edit.
- Old saves: Terminal platforms are restored before the one sort (`wasm/saves.rs:388-394`), and stops with a restored platform list are not moved.
- Small gap, worth filing: only forced cuts are filtered, not joins. Once a planned crossover's cut has become real, deleting that crossover rejoins the piece (`wasm/turns.rs:1655-1712`, `world/join.rs:158-260`), so it counts as changed track (`passing.rs:148`).
  - A lone express can then move to the passing track, though the docs say planning never sorts. That is the platform the rule wants anyway, and undo restores it.

**3. The leftover after deleting a line: leave it**
- Master does nothing on deletion either, and the plan accepts this (`T-7193-plan.md:98`).
- It is slightly worse than master in one case. Master spread lines drawn after the passing tracks over the least used platforms. Now both slower lines sit on the passing track, so deleting the express leaves the inner track empty.
- "Until another edit" in the note is not always true. If the two lines are the same type and within 10% on stops per km, `passing.rs:252-254` skips them, so later edits won't separate them. It takes a platform pick by the player, or a change that makes one clearly faster. Correct the note.
- Sorting on deletion is a small change, but it would not help tied lines and it contradicts the new test at `wasm/passloop_tests.rs:704-705`. File it separately.

**4. Test expectations**
- **Probably wrong (the one fix):** `wasm/passloop_tests.rs:227-231` compares the line's whole data from the preview with the data after the real edit.
  - That data includes trains per hour (`net/store.rs:647`). The real edit recalculates it from the new round trip (`world/settle.rs:1168-1172`), but the light preview runs no timetables (`world/history.rs:341-377`).
  - The stop changes track, so the two values will probably differ. Compare only the stops, route and return path.
- Least certain of the rest: the four-track case at `:234-260`. Its crossover position and passing state look plausible, but only a run can prove them.
- The others read right: Fast trains, waypoint, fast here and slow there, the 10% band, all lines turning, old Terminal save, one-way legs, renumbered line.

**Before landing:** run the full Rust tests and the edit-work counts, and check that save level 132 is still free.

VERDICT: FIX 1
