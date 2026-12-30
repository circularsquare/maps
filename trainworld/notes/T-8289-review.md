I found no faults. This is by reading only, with nothing run. The surrounding code came from the master checkout, and its lines match the diff's context.

1. **Same walk: yes.** The old loop looked at entries i+2 to i+7. `past_passing` looks at the same six, with the same turn-back test, end-of-run test and circle wrap. The new `continue` skips nothing, because the join is the last thing in that loop.
2. **One rule for load and edit: yes.** Both call `build_sections` with the same walk, and `hot_passing_ends` uses that walk too. Its shortcut reads entries i to i+7, which covers the furthest end the walk can return.
3. **Stale sections: I found no case that leaves one.**
   - **Way back:** `cand` also reads the resources that exist before the drop. A new or rerouted line has its whole old and new paths marked by `service/build.rs:942-999`.
   - **Loop:** the wrapped end is handled (`after + ns`), including `after == i` and circles shorter than 7 entries.
   - **End of line, or passing tracks on one side only:** the walk returns None for that run, as on load. The other direction is walked as its own run.
   - **More than 6 steps:** neither load nor edit joins. Splitting or merging pieces to cross that limit rebuilds the lines over them, so their whole paths are marked.
4. **Spread, including two passing stations in a row: one pass is enough.** For A, passing, B, passing, C, marking B drops B's whole section, which already includes C if they were joined. If they weren't, B's and C's users haven't changed, so they still don't join. A newly marked end beside single track reads its neighbour through `kept_directed`.
5. **`cand` moved up: safe.** It holds only its own `mark`, and `net` and `lines` don't change in between. Kept resources are passed in at each call, so later calls see the list after the drop. The new `mark.get` guard covers old users with a line number past the end.
6. **Big network without passing tracks:** nothing extra is marked or rebuilt. The added cost is one more `cand` over the marked pieces, plus up to 8 lookups per entry of the lines on them. Edits that only change rates mark no pieces, so they skip it. `edit-work` counts may not show this scan, and the note's 11 us is from a network of two or three lines. The `--saves big` run is still owed at landing.

Not blocking:
- `capacity/places.rs` `hot_passing_ends` indexes `he[piece(j)]` directly, where `update` uses the tolerant `flag`. A run on removed track gives piece `u32::MAX` and would crash the game. `world/history.rs:1784` asserts that can't happen, but only in debug builds. `he.get(..)` would be safer.
- It marks both ends even when their users differ and can't join, so some following losses beside passing tracks are rebuilt for nothing. Figures stay right.

Simplicity: this is not on the edge. Sections are derived on load too, and sharing one walk is the small fix.

VERDICT: PASS
