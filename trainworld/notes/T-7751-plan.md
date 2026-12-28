# T-7751 landing 1: a broken line runs again once its missing track is built

**Call made mid-build, 12-28 08:45 (orchestrator, accepting t8115's last report):** The rule that lands: a trip found under a time limit that waits on something unbuilt may hide a slower built one (`may_hide`), so the search runs once more without the near limit; the built-only test I had approved is not built, since it leaves waypoints out. Accepted with it: where every trip waits, an edit costs 1.65 to 1.7 times master's work (1 to 2 s on the typical save), over the 10% I had set, and a running line with a near waiting trip gets no speedup. The waypoint on or behind blueprint track that freezes the big save is on master too and is its own task.

**Built and on master (6e1aa9084, 12-25). Nothing here is left to launch.** Its last check is `T-7751-check.md`, pass with fixes; `check1` and `check2` (FAIL) read the two earlier versions.

Written 2026-12-25 by the track lead from the code and replays on master's build (af9cf1bb1). Third version. The first laid the crossover together with the track, before the track's joins exist (`T-7751-check1.md`). The second set the line's stops again after the drawing; that path can take the drawing back when the line still can't run, and refills runs the player picked (`T-7751-check2.md`). This one keeps the second's order (the drawing first, the repair after, one undo) and repairs with `relay_broken`, which station edits already use and which leaves nothing behind when it fails. Its check passed with three small fixes, taken in (`T-7751-check.md`).
One landing, about 60 min, Claude Opus. **It can start now**: its only code file is `wasm/draw.rs` (and a test file), which no plan or tree of T-7727, T-7764, T-7847, T-7852 or T-7806 has (12-25). It calls `relay_broken` in `wasm/turns.rs`, which T-7727 landing 1 is editing: whichever lands second rebases. The rest of T-7751 stays in `T-7751.md`. Paths are under `sim/src/track/` unless they start with `app/` or `docs/`.

## What is wrong

A line is broken because a piece of track is missing. The player draws the piece and constructs it. The line stays broken until they take a stop off and put it back.

Replayed (`artifacts/trainworld/scratch/livevsnew/gapfix.mjs`, `gapfix2.mjs`), Anita's gap example, stops A, B and C, automatic crossovers on:

| Step | Line |
|---|---|
| 70 m missing between B and C | broken, "70 m of track missing" |
| missing track drawn | broken, "Trains can't turn back near C" |
| constructed | the same |
| the same stops set again | runs, one crossover added |

Why: after a track edit `rederive_ops` (`world/impact.rs`) searches again for a way for each broken line near the edit, over existing track only. C never got its crossover, because no train could reach it when it was added. 

**Rule (D1 unchanged)**: drawing track that connects a broken line's stops again does for that line what taking a stop off and putting it back does. Anita, 12-25: "maybe we could just like do whatever removing and ading back the nearby stop would do?" and 12-23: "if we need to add an auto crossover for the line to run, yeah of course we should add an auto crossover."

## The change

All in `add_route` (`wasm/draw.rs`). No worker or page change.

1. **Before the drawing: which lines are cut off.** With automatic crossovers on and not in a dry run: the broken rail and tram lines whose stops and waypoints are not all in one part of the track (`Network::track_part` from the line's first stop; lines in the same part share one walk). Stops of both runs (`line_run_stops`), so an exact line with a cut-off stop only on the way back counts. For a waypoint, look up an end node of its piece: `track_part` returns its nodes sorted, its pieces not. None: `add_route` is as today.
   Asked before, not after with the new pieces left out: an added track, a quad's express pair and a flyover don't list their pieces the same way in `route_pieces`.
2. **After the drawing went in** (`run_answered` gave 0, and `route_ways` is read): of those lines, the ones still broken whose stops and waypoints are now all in the drawn track's part (one walk, from `route_end` and, for a quad of two pairs, `route_express_first` too: the express pair can lie in another part).
3. **Repair them**: `relay_broken` with `Relay { built: false, running: false }`, on the network as it now is, so the new track's joins are there. One call per line on the same `Laid`: a line that still doesn't run after its call (`runs_join`) goes back to its mark (`unlay_to`), because `relay_broken` ends by clearing crossovers the line no longer needs, and a line that stays broken keeps its own. Then `unsketch_laid`, as `relay_station_ops` does. It lays only what a line needs to run (`MidRun::UntilClosed`), keeps the line's runs, waypoints, platforms and exact stops, and lays nothing for a line that still can't run.
   If it laid something: commit those ops with `self.join` on (put back after, as `copy_round` in `wasm/copy.rs` does) and `EditMode::free(false)`, so one undo takes back the drawing and the repair. Then `note_placed_turnbacks`. If that commit is refused: release the laid ids, and the drawing stays.
   Never `commit_line_edit` or `commit_turnback_op` here: they may call `take_back`, which would undo the drawing.
4. **The answer stays the drawing's**: `issues`, `money_short` and `crossover_offer` as the drawing left them, `impact` the drawing's rows and then the repair's, and the drawing's `last.dirty` pieces added to the repair's `last` (the second commit overwrites it when the drawing didn't go through `commit_local`). `add_route` returns 0 whether or not the repair went in.

**First step for the builder**: 1 to 3 with test row 1 only, before anything else. What is replayed so far (`scratch/livevsnew/joined.mjs`) is the order and the single undo, with the stops set again as the repair; `relay_broken` after a drawing has not been run. If row 1 doesn't run the line with one crossover, stop and report what `relay_broken` laid.

## The three open points, answered

- **Price.** The track tool's price stays the price of the track. The crossover appears as blueprint, and Construct's quote has it. No new text: Anita, 12-25, "crossover cost is small. i dont really care about communicating it strictly."
- **Time.** Nothing without a broken line; the typical and the big save have none, so `edit-work.mjs` must show no change on either. 24 of the 41 held saves have one, at most 4 lines. There a drawing walks at most one part of the track per cut-off line, and one more after; `affected_lines` already makes that walk once for every drawing. No route is searched unless the drawing connected a line. The repair then costs about what setting that line's stops again costs, once.
- **A crossover deleted as track.** Nothing to store: its line's stops stay connected, so it is never on the list in step 1, and drawing track nearby doesn't bring it back (R63 stays true).

**Not covered, stays in `T-7751.md`**: a broken line whose stops were connected all along (one-way track turned, a missing second track, more track behind the last stop, trams' track made rail). The panel says what to build there (T-7845). Deleting the drawn track again leaves the crossover as blueprint, as it does today for one a stop edit added.

## Rule row

R33, approved by Anita 12-25 ("yyes thanks"). Goes into `docs/track-rules.md` exactly as written here.
- Old: "A touched line is routed again; a new station or platform lays the crossovers lines then need, but a built line keeps its route until they are constructed."
- New: "A touched line is routed again; a new station, platform or track lays the crossovers lines then need, but a built line keeps its route until they are constructed."
  Only "or platform" becomes ", platform or track". Her 12-25, on a version that reworded the rest too: "can u please not touch the wording of anything in a way that doesn't change the meaning?"

## Production files

- trainworld/sim/src/track/wasm/draw.rs, trainworld/sim/src/track/wasm/gap_tests.rs
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md, trainworld/changelog/next.json

## Tests

More rows in `t7736_the_joint_that_stops_a_line_is_marked` (`wasm/gap_tests.rs`), no new test (R33 has its five):
1. gap filled by drawing: the line runs with one blueprint crossover more; one undo takes back both, redo brings back both, Construct builds both;
2. automatic crossovers off: the track goes in, nothing else;
3. two gaps, one filled: the track goes in and stays, no crossover comes or goes, the line still broken;
4. the end crossover deleted as track, then track drawn nearby, and a track added beside: no crossover comes back;
5. two lines broken by the same gap: both run;
6. row 1 with exact stops and with an end stop on one platform only: both picks as they were.
Then `agent_cargo.py test --full`, typecheck, `edit-work.mjs` typical and big, and one game run on an empty map: 1,000 m of double track, a 70 m gap, 1,000 m more, stops A and B before the gap and C after it, a line A-B with C added across the gap (it goes in and shows as broken), Construct. Draw the missing 70 m: the line runs. One undo, redo, Construct; a screenshot. If it doesn't show the fault on master's steps in 2 runs, stop and report the shape you need. No string changes.
R33's Code cell gets `wasm/draw.rs` `add_route`.
Changelog, one item: "A broken line runs again once you build its missing track". Docs: "Crossover offers" in `docs/track-and-service.md`. Rule rows: 0 added, 1 reworded.
Goals: Track gets truer (a fixed network runs without a stop taken off and on); none less true.
