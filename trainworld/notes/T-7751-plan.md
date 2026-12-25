# T-7751 landing 1: a broken line runs again once its missing track is built

Written 2026-12-25 by the track lead from the code and replays on master's build (af9cf1bb1). Second version: the first laid the crossover together with the track, before the track's joins exist, so it could not have found one (`T-7751-check1.md`, failed; reads `T-7751-read-*.md`). This one repairs the line after the drawing, and the replay of it works.
One landing, about 60 min, Claude Opus. **It can start before T-7727 landing 1 is in**: it shares no code file with that landing, T-7764, T-7847 or T-7852 (by their file lists and trees, 12-25). T-7727 landing 2 also edits `clockEdits.ts` (waypoint edits, another part of the file), so whichever lands second rebases. The rest of T-7751 stays in `T-7751.md`. Paths are under `sim/src/track/` unless they start with `app/` or `docs/`.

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

1. **After a drawing, repair the lines it connected** (`app/src/workers/clockEdits.ts`, case `"route"`). When `add_route` answered 0, ask the sim which lines it connected, and for each: `join_edit(true)`, then the repair. The worker already makes several edits one undo this way (`stepPastedNames`, `withAutoFast`); `apply` turns it off again. Charges are added up as `withAutoFast` does. A repair that is refused changes nothing, and the drawing stays.
   Replayed (`scratch/livevsnew/joined.mjs`): track drawn, stops set again joined to it, the line runs with one blueprint crossover; one undo takes back both, redo brings back both, Construct builds both.
2. **Which lines** (`wasm/draw.rs`, new, `lines_connected() -> Vec<u32>`, read after `add_route`). Rail and tram lines that are still broken, whose stops are all in one part of the track now, and were not without the pieces just drawn (`route_pieces`). `Network::track_part` (`net/paths.rs`) gets a list of pieces to leave out. Automatic crossovers off: none.
   No route search is needed to pick them, and nothing is kept from before the edit.
3. **The repair** (`wasm/draw.rs`, new, `mend_line(id)`): the line's own runs and stops filled again on the track as it is (`autofill` with `PathHint::Search`, as `set_stops_data` does) and committed through `commit_line_edit`, the path every stop edit takes. Not `set_stops` itself: it may put the stops in another order. Waypoints, picked platforms, one-way stops and exact stops stay as the player set them.
4. Check that the answer to the page covers a line that got a new route and a new crossover in a `route` edit (`editTraits.ts` `route`, the changed lines and pieces it sends); a drawing already mends lines on existing track, so it should.

## The three open points, answered

- **Price.** The track tool's price stays the price of the track. The crossover appears as blueprint, and Construct's quote has it. No new text: Anita, 12-25, "crossover cost is small. i dont really care about communicating it strictly."
- **Time.** Nothing without a broken line (24 of the 41 held saves have any, at most 4). With one, a drawing walks its part of the track at most twice per broken line, the walk `affected_lines` already does once for every drawing. The repair runs only when the drawing connects a line. Its cost, by setting a line's stops again on master's build, two runs at once:

  | Save | Line | Finding its fault | Setting its stops again |
  |---|---|---|---|
  | Shanghai | 3 to 37 stops, 5 lines | 1 to 102 ms | 41 to 137 ms, one 1,262 ms |
  | Sao Paulo | 32 stops | 71 ms | 676 ms |
  | World Sandbox | 33 stops | 13 ms | 244 ms |
  | Helsinki | 2 stops | 7 ms | 22 ms |

  The second column is paid at a drawing click that touches the line's part of the track, the third only when the edit connects the line. An end stop at 166 stops takes 8 to 9 s today, and a line that long would cost the same once. If a drawing click that connects nothing gets over 100 ms slower on one of these four saves, stop and send the figures.

  An end stop at 166 stops takes 8 to 9 s today; repairing a line that long would cost the same, once.
  Count, before the rest is built: a drawing that connects nothing on Sao Paulo and Shanghai, in instructions, the tree against master in the same run. Over 5% more: one walk per part of the track, shared by its lines, in place of one per line.
- **A crossover deleted as track.** Nothing to store: its line's stops stay connected, so drawing track nearby never brings it back (R63 stays true).

**Not covered, stays in `T-7751.md`**: a broken line whose stops were connected all along (one-way track turned, a missing second track, more track behind the last stop, trams' track made rail). The panel says what to build there (T-7845). Deleting the drawn track again leaves the crossover as blueprint, as it does today for one a stop edit added.

## Rule row

R33, for Anita's yes before landing (asked 12-25 by the track lead). The build can start without it.
- Old: "A touched line is routed again; a new station or platform lays the crossovers lines then need, but a built line keeps its route until they are constructed."
- New: "Lines an edit touches are routed again; a new station or platform, or track reconnecting a broken line, adds crossovers they need, but running lines keep their route until Construct."

## Production files

- trainworld/sim/src/track/wasm/draw.rs, trainworld/sim/src/track/net/paths.rs, trainworld/sim/src/track/wasm/gap_tests.rs
- trainworld/app/src/workers/clockEdits.ts
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md, trainworld/changelog/next.json

## Tests

More rows in `t7736_the_joint_that_stops_a_line_is_marked` (`wasm/gap_tests.rs`), no new test (R33 has its five):
1. gap filled by drawing: `lines_connected` names the line, `mend_line` runs it with one blueprint crossover more, one undo takes back both;
2. automatic crossovers off: none named;
3. two gaps, one filled: none named;
4. the end crossover deleted as track, then track drawn from the same network: none named;
5. two lines broken by the same gap: both run.
Then `agent_cargo.py test --full`, typecheck, `edit-work.mjs` typical and big, and one game run of gap example 1 (`artifacts/trainworld/review/detour-tour/gaps.txt`): draw the missing track, the line runs, one undo, redo, Construct; a screenshot. No string changes.
Changelog, one item: "A broken line runs again once you build its missing track". Docs: "Crossover offers" in `docs/track-and-service.md`. Rule rows: 0 added, 1 reworded.
Goals: Track gets truer (a fixed network runs without a stop taken off and on); none less true.
