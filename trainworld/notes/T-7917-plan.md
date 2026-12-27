# T-7917: drawing track with a move open

Read on master 5b5ee1218 and t7964's diff, 12-27; nothing was run. Counts are other tasks' `edit-work.mjs` results, none
with a move open. Rust paths are under `trainworld/sim/src/track/`.

**Recommendation: close it, too small to matter.** The fault is still there, smaller than the review says. The
double cost sum is about 1 ms a hover on the big save. The second trial is real, but it can't be left out safely with a
small change. Section 4 is a five-word clean-up that can go along with the next sim task in these files; it isn't worth a landing.

**The rule, if it is ever built:** a check that only asks whether an edit is refused never prices it (`trial_check`, not `trial`).

## 1. What runs per hover today (read in the code)

No move open: `preview_route` (`wasm/draw.rs`) plans the route and runs one trial (`trial_light`), priced from what it
touched (`partial_cost`). A route off a dead-end station (`Op::Spread`) sums the whole network twice, move or no move.

A move open, every hover, wherever it is:
1. The planned shapes are put on the network and taken off again (`try_with_planned_view`).
2. Between the two: the route is planned and tried as above. This gives the ghost, the price and most refusals.
3. `laid_drawing` (`wasm/move_draw.rs`) turns it into the edit for the network trains run on.
4. `self.w.trial(op)` on that edit, only to learn whether it is refused. The result is dropped.

What 3 and 4 cost depends on whether the drawing names a piece that moves:
- **It doesn't:** 3 compares a few pieces and gives the edit back unchanged. 4 is a second trial, priced by `partial_cost`.
  **No whole sum: the review is wrong here** ("anywhere else on the map"). The edit has no `Op::MovePlan`, so
  `has_other_cost_op` is false.
- **It does:** 3 applies and takes back four or more sketches (`laid_ops`, `bent_back`, `apply_plan`). 4 carries
  `Op::MovePlan`, so `has_other_cost_op` is true and `total_and_built_cost` runs twice. Here the review is right.

Nothing landed since changed this. T-7964 changes `preview_drawn` below it, not `preview_route` or `laid_drawing`.

## 2. How big it is

M = million WASM instructions. T-7778's plan pairs counts with times (220 G about 20 s), so 10 M is about 1 ms.

| Hover, no move open (measured, t7977's run of 12-27) | big save | typical save |
|---|---|---|
| new track on open ground | 21 M, 2-3 ms | 5 M |
| branch off a busy line | 125 M, 12-16 ms | 127 M |
| a new station, to compare | 3,255 M, 0.3-0.4 s | 621 M |
| two whole cost sums (`Network::tally`, t7546's run, in the station hover) | 8.8 M, 1 ms | 2.4 M |

**Guesses for a move open, big save, never counted:** open ground 45-65 M (5-8 ms); a branch onto the moved track
250-450 M (25-55 ms), of which the cost sums are 2-4%.

- The preview runs in the worker, one at a time, newest first (`clockClient.ts` `ask`), so the map doesn't stutter. The
  ghost's answer comes later by the times above.
- It needs a planned move of built track, which is rare. Anita, 12-26: "it is fine for moves to be a bit buggy and clunky".
- The station hover costs about ten times more on the same save, with no move at all.

**What would change this:** a count over 1,000 M (about 0.1 s) for the `branch` hover of `checks/lib/edit-steps.mjs` on the
big save, after `set_edge_pis` on its built busy piece. I would not run it only for this.

## 3. Why the second trial stays
- The first trial has the moved track at its new place only. Built track is still at its old place until Construct, and
  trains run on it. Track drawn through a platform there is refused by the second trial alone.
- `laid_drawing` giving the edit back unchanged doesn't show the drawing is clear of the move: it compares the pieces the
  drawing names, not those it crosses or runs beside. **Skipping the trial on that, as the review suggests, would show a
  ghost the click then refuses, or a wrong ghost for a click that lays it (R36).**
- A safe skip has to ask where things are: plan the route on the network as it is, and where the box round everything it
  touches is clear of both places of every moved piece, by more than platforms and lanes reach, try it there alone, as
  with no move open. Otherwise go on as today. `add_route` must take the same branch, or ghost and click differ.
  About 70 lines and 90 minutes, a margin that has to be right, and 3-15 ms saved on far hovers. A hover onto the move
  itself, the slow one, gains nothing. Not worth it.

## 4. The clean-up, to go along with another task

`trial` -> `trial_check(.., |_| ())` where only the refusal is read. Both run `apply_checked` with
`Apply::Trial { mend: false }` and the same rollback, so what is refused and the issues given are the same by construction.

1. `preview_route`: the second trial.
2. `set_edge_pis_plan` and `move_nodes_plan` in `wasm/move_plan.rs`: a dropped reshape or move of built track.
3. `set_station_tracks` in `wasm/onetrack.rs`: both `.is_ok()` tries.

- **Goes away:** the two whole sums in 1. No function is left without a caller.
- **Leave alone:** every other `.trial(` reads the price (`crossings.rs`, `edits.rs`, `stations.rs` `platform_cost`,
  `upgrades.rs`, the quotes in `move_plan.rs`), and so do the previews that use `trial_drawn`.
- **Test:** in `t7546_track_drawn_onto_a_move_joins_the_planned_place`, `scans::take()` before the first `preview_route`
  and `Scan::TotalCost` 0 after it. By reading, it is 2 on master. Its asserts on ghost and click stay as they are.
- **Traps:** `preview_drawn`'s own trial must keep its price (the ghost shows it). `edit-work.mjs` has no step with a
  move open, so it will show no change.
- **Size:** 5 lines and 2 test lines, 10 minutes on top of the task it goes with (Sonnet).
- **After:** T-7964, which has `draw.rs` and `move_plan.rs` open. No string, changelog, doc or rule row changes.

## Production files

- `trainworld/sim/src/track/wasm/draw.rs#preview_route`
- `trainworld/sim/src/track/wasm/move_plan.rs#set_edge_pis_plan#move_nodes_plan`
- `trainworld/sim/src/track/wasm/onetrack.rs#set_station_tracks`
- `trainworld/sim/src/track/wasm/move_plan_tests.rs`
