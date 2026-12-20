**T-7194 review (tree t7194): the picker, its guard, the load step, and the test**

Simplicity: this is the simplest model that works. Routes are stored once, and this rewrites them once, at load, for saves below level 104. Nothing derived is kept in sync afterwards. Re-routing every line would move lines for unrelated reasons, and splicing paths by hand would duplicate what `on_track` already does. **PASS**

**1. Guard: is track choice the only change?** Mostly yes.
- `reroute_off_passing_sides` (`trainworld/sim/src/track/wasm/saves.rs:118-145`) compares the (piece, direction) sequence of the new path and of the new return, with repeats folded. A missing return against a new one counts as different, which errs on the safe side.
- No-op moves are skipped (`saves.rs:135`), as the check's Fix 2 asked.
- Three changes pass the guard beyond the passing-stretch track. None is a bug:
  - **Other tracks.** It allows a track change on any piece of the line, not only at the passing stretch. An unpinned Auto stop elsewhere can move platforms through `settle_auto` (`trainworld/sim/src/track/net/cycle.rs:216`). The plan check already accepted this, and pinned stops are protected by `undo_worse`.
  - **Loop kind.** For a loop line saved with `loop_kind == None`, `apply_runs` sets `loop_kind` to `lap_kind(..)` without moving any piece (`cycle.rs:184-201`). It records the kind the lap already has, so the line behaves the same.
  - **Stop at a piece end.** The "stops on that piece" skip (`saves.rs:96`) only sees anchored stations. A stop at an unmerged node station at the end of the passing piece is not seen. This is the optional point the check raised, and it is unlikely after `merge_old_stations`.

  Verdict for the guard: **PASS**

**2. Is the picker outside `relay_load_lines`?** Yes.
- It runs at `saves.rs:334-344`. That is after `relay_load_lines` (`saves.rs:317`), `settle_old_joins`, `meet_old_joins` and `pair_met_ends`, and right before `rebuild_service`.
- It has its own `moved` list and never touches `changed` or `routed`, so no `lay_line`, crossover or scissors laying can reach these lines.
- It also runs after `stop_every_pass`, so loop stops added by that repair count as stops.

  Verdict for the relay question: **PASS**

**3. Can `undo_worse` or `settle_net` leave a line half-changed?** `undo_worse` cannot: it restores the whole stored line data in one `set_line` (`trainworld/sim/src/track/wasm/mend.rs:278-289`). `settle_net` has one gap, listed under Findings.

**4. Is the test still a real test after the mid-test change?** Yes.
- `old` loads at `MET_PAIRS_LEVEL` (103) and `cur` at `LEVEL` (104), from the same bytes. The only load gate between 103 and 104 is the new one (grep: `MET_PAIRS_LEVEL` uses `<`, and no other gate sits at 103 or 104).
- So "the local's paths in `old` equal those in `cur`" isolates exactly the new step. It is a cleaner control than comparing against pre-save paths, whose track keys change slot order on save.
- The express checks (stops, piece-direction sequence) still compare against pre-save values, and they ignore track keys, so they are unaffected by the slot-order change.
- The `cur` half proves the forced side-track shape survives a load, so the `old` half shows a real move.
- Two gaps, both minor: no case where the guard refuses (`on_track` changing pieces), and no `undo_worse` case. The plan didn't ask for either.

  Verdict for the test: **PASS**

## Findings

1. **`settle_net` runs after the guard and is never checked against it.** PLAUSIBLE. `trainworld/sim/src/track/wasm/saves.rs:338-342`
   - The guard is checked before `settle_net`. `settle_net` then runs `settle_lines` over **every** line (`trainworld/sim/src/track/world/load.rs:256-355`).
   - For open lines, `resplit_routed` can re-route through `on_track` (`load.rs:290-307`), and so can the `stops_off_path` branch (`load.rs:340-352`). Either can change a moved line's pieces after the guard passed it. `undo_worse` only checks broken lines and pinned stops, so such a change would stay.
   - Unmoved lines are also affected. Before this change, nothing settled lines after `meet_old_joins` and `pair_met_ends` (both change joins at `saves.rs:328-333`; `pair_met_ends` derives but does not settle). Now, any save below 103 that also has one moved line gets a full settle over joins that changed. Unmoved lines can then be re-split or re-routed, outside the guard and outside `undo_worse`.
   - Failure case: a save below 103 where `pair_met_ends` pairs ends near line X, and some express Y is moved. Line X now gets re-split or re-routed on this load, and would not have been without Y.
   - Fix (a mechanism change only; the plan's rule stays the same): after `set_line`, only derive the pending touches. That refreshes `line_broken` for `undo_worse`, and `on_track`'s `apply_runs` has already settled the moved line's runs. Or keep `settle_net` and re-check `piece_dir_seq` against `was` for the moved lines inside the undo. The held-saves run will show whether this happens on her saves.

2. **Two older tests now also run the new step.** Note, not a bug. `trainworld/sim/src/track/wasm/mend_tests.rs:1443` and `:1474`
   - These tests load at `MET_PAIRS_LEVEL` to mean "the pairing repair skipped". That load now also runs the T-7194 re-route. The "healed" load runs it too, so the "line paths unchanged" comparisons still compare like with like.
   - Failure case: on the Warsaw fixtures, `pair_met_ends` changes which tracks are joined, so the express re-route could move a line in one load and not the other. The test would then fail and look like a pairing problem.
   - Worth knowing when the full suite runs. No change is needed unless it fails.

VERDICT: PASS (one should-fix: in `saves.rs:338-342`, either check the guard again after `settle_net` or derive instead of settling, so lines can't change outside the guard)
