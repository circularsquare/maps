# Track rest batch: families, best first

Read from the code on master, 2026-12-24. Nothing was run. All line counts are guesses.

## 1. what-is-a-crossover: a piece is a crossover because it was laid as one

- Fixes: T-7112, T-7631 here. Outside the batch: T-7117, T-7128, T-7176, T-7219, T-7253, T-6611.
- Now: "is this piece a crossover?" has five answers.
  1. the stored mark, `Tracks::is_crossover` (set when laid, saved since T-6611; old saves get it at load)
  2. `is_crossover_single` (compile.rs): a shape test that needs a wider track beside it
  3. `laid_crossover` (compile.rs): 2, else 1
  4. `stub_crossover` (stubturn.rs): linked to track that carries on at both ends, or 2
  5. `crossover_across` (ways.rs, about 80 lines): 4, plus branch marks and a walk to rule out a passing loop's leg
- "Where does the line go on past a crossover?" is also walked five ways, using four of those answers:
  `track_on_past_crossover` (2), `line_ports` (3), `way_step` (5), the tie-break at ends.rs:411 (5), `segment_step` (1).
- Rule: the mark decides. The shape test (5) runs once when track is laid or an old save loads, and writes the mark.
  Every walk goes through `line_ports`. The host lookup in `is_crossover_single` stays for code that needs that track.
- Lives in: `net/corridor.rs` (`line_ports`), `tracks.rs` (the mark), `save/frame.rs` (old saves).
- Out: ~80 to 100 (3, 4 and the separate walks). In: ~50. Net 30 to 50 fewer, since the 80 line test stays to write the
  mark. The real gain is that the walks agree.
- Player notices: probably nothing. By reading only, `track_on_past_crossover` stops at a crossover between two
  separate single tracks, so a turnback search could end early there. T-7388 (double click carries on past a
  crossover) would become a small change.
- Breaks a naive merge: (a) an old save where the track beside a crossover was narrowed to one, so shape can't tell the
  two apart; (b) a plain single the player drew between two singles: it counts as a crossover today and may carry only
  branch marks; (c) a passing loop's leg, which is no crossover, and a piece that becomes one when track is added later;
  (d) a tail merge, or a crossover that is the only way on, which `line_ports` must keep.
- Held today by: b: `t7128_old_save_marks_branch_and_crossover_not_main` (its case B). c: `t7112_passing_loop_keeps_its_ways`,
  `t7112_bypass_keeps_its_ways`. d: `t7631_a_tail_merge_counts_as_a_track`. Also `t7117_*`, `t7176_*`, `t7219_*`, `t7253_*`.
  I found no test for a, or for a piece that turns into a loop leg later.
- Risk: medium. Size: medium. First step: count, on the player saves, the pieces where the five answers differ. If few
  do, only move the walks onto `line_ports`. Do it after T-7667.

## 2. gone-crossovers: one list of crossovers that blueprint stations will remove

**Closed 12-28 (T-7761):** no index. `crossovers_in_way` is the one owner and nothing stores its answer; a shared list would be wrong, since a built station, a price with some stations off and a hover each need a different one. In passing only: the three `track_on` functions share one opening check.

- Fixes: T-7329.
- Now: the fact is passed two ways. The platform walks take a flag and collect `passed_xos`; the spread code works out
  `gone_crossovers` in six places and hands the list down through about ten functions to `SkipXo::Only`.
- Rule: the network keeps one index of crossovers any blueprint station will remove, built when first asked for.
- Lives in: `net/stations.rs`, beside `crossovers_in_way`.
- Out: ~90 to 120, mostly parameters. In: ~35.
- Player notices: nothing.
- Breaks a naive merge: skipping every crossover would push the tracks beside a built station. The index must also be
  fresh after a trial edit and after the blueprint is deleted or undone.
- Held by: `t7329_blueprint_lengthen_leaves_built_crossover_until_construct`,
  `t7329_beside_station_lengthened_past_neighbor_crossover`, `t7329_reload_two_way_and_twice_and_between_ends`.
- Risk: medium (a stale index is a quiet fault). Size: small to medium.

## 3. empty-edit: an edit that changes nothing is dropped in one place

- Fixes: T-5749.
- Now: `edits.rs` tests for an empty batch in three move functions, `move_plan.rs` in two plus two previews, and the
  worker (`clockEdits.ts`) reads `last_noop` in three cases.
- Rule: `run` treats an empty batch as no edit, and the worker reads `last_noop` once after any edit.
- Out: ~25. In: ~8. The two previews keep their own test.
- Player notices: nothing, or one less undo step that does nothing.
- Breaks a naive merge: a planned move is never an empty batch, so it must be compared with the plan already there.
  An edit whose only effect is outside the track must not be dropped.
- Held by: I found no test that names `last_noop` or T-5749. Write one first.
- Risk: low. Size: small. Do it only when someone is in those files anyway.

## Already filed

- single-meets-double (T-7747): T-7147, and the `drawn.rs` part of T-7156. The 7 m rule itself stays.
- one-spot (T-7751): what is left of T-6932 (`name_short`, `any_room`).

## Looked at, not families

- Pairing drawn rows (T-7021, T-7008, T-7156): three real shapes, and the new drawing reads the result.
- How a push ends (T-6443, T-6433, T-6570): three mechanisms for three real shapes. No deletion shown.
- Holding trains (T-5801, T-7106): the app's guard reads the sim's platform spans. Only the 200 m clear-out figure is
  written twice (`capacity/sections.rs`, `terminalBays.ts`).
- Which side of a platform riders stand on (T-6957): the same sum in `platformCrowds.ts` and `stationLife.ts`, ~8 lines.
- Which station holds a shared push (`stored_spread_group` and helpers in `spread.rs`, ~200 lines): a guess. Storing the
  members would need a save change, and old saves would still need the guess at load.

## Trees in flight

None changes a verdict. T-7667 edits the callers of `line_ports`, so family 1 waits for it. T-7661 may shrink the load half
of T-5674. T-7447 works near T-7002 and T-6932.
