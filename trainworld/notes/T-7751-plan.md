# T-7751 landing 1: a broken line runs again once its missing track is built

Written 2026-12-25 by the track lead from the code and replays on master's build (af9cf1bb1); the change itself is not tried. Starts after T-7727 landing 1. Landing 1 touches two code files, `wasm/draw.rs` and `wasm/turns.rs`, so it can run beside T-7764 and T-7727 landing 2, not beside T-7847 landing 2 (`wasm/turns.rs`). The rest of T-7751 (one answer for where a crossover goes) stays in `T-7751.md`. Paths are under `sim/src/track/`. Landing 1 about 60 min, landing 2 about 40, Claude Opus.

## What is wrong

A line is broken because a piece of track is missing. The player draws the piece and constructs it. The line stays broken until they take a stop off and put it back.

Replayed (`artifacts/trainworld/scratch/livevsnew/gapfix.mjs`, `gapfix2.mjs`), Anita's gap example, stops A, B and C, automatic crossovers on:

| Step | Line |
|---|---|
| 70 m missing between B and C | broken, "70 m of track missing" |
| missing track drawn | broken, "Trains can't turn back near C" |
| constructed | the same |
| the same stops set again | runs, one crossover added |

Why: after a track edit `rederive_ops` (`world/impact.rs`) searches again for a way for each broken line near the edit, over existing track only. C never got its crossover, because no train could reach it when it was added. The station tool already lays crossovers in this case (`relay_station_ops`, `wasm/turns.rs`, through `commit_station_relay`, `wasm/stations.rs`), but only for lines that ran before the edit.

**Rule (D1 unchanged)**: a track edit that connects a broken line's stops again gives it the crossovers it needs to run, as adding the stop would. Anita, 12-25: "maybe we could just like do whatever removing and ading back the nearby stop would do?" and 12-23: "if we need to add an auto crossover for the line to run, yeah of course we should add an auto crossover."

## The change

1. **One path for stations and track.** `relay_station_ops` takes broken lines too. It keeps its name until landing 2, since the callers are in files other tasks hold. `commit_station_relay` stays the one place that sketches the edit, lays, commits both as one undo step, and falls back to the edit alone if the two together are refused.
   A broken line goes to `relay_broken` as `Relay { built: false, running: false }`, which lays with `MidRun::UntilClosed` (only what it needs) and leaves nothing behind if the line still can't run.
2. **Which broken lines.** A rail or tram line that is still broken with the edit sketched, where both hold:
   - all its stops are in one connected part of the track (`Network::track_part` from its first stop). `stops_in_part` asks for any stop, so it doesn't answer this;
   - the edit changed where the line fails: `CycleInput::reach` before and after differ. A line that already lacked only its crossover before the edit is left alone.
   With no broken line, or automatic crossovers off, none of this runs and the edit takes the path it takes today.
3. **Which edits: drawing track only** (`add_route`, `wasm/draw.rs`), in this landing. With a candidate it goes through `commit_station_relay`, whose signature stays, with `run_answered` as the commit, as stop edits do with their crossovers. `run_answered` never refuses for money, so a line that needs trains again can't turn the drawing into a money refusal.
   With no candidate `add_route` is as today.
   Construct changes no connection that drawing hadn't, so it isn't in the list. The builder confirms that with the replay: line broken and built, track drawn as blueprint, crossover blueprint too, both paid by Construct.

## Landing 2: the other edits that connect track (after landing 1)

Adding a track (`add_track`, `wasm/crossings.rs`) and changing direction (`run_way_plan`, `wasm/oneway.rs`), by the same call. Until then such a line says "Trains can't turn back" and what to build, as today.
- Changing direction asks first which lines are affected (`track_way_effects`, `oneway_effects_many`). A line the change mends comes out of `effect_rows` as moved, so the dialog would warn "takes another way" about a line that is being fixed. `effect_rows` leaves out `Impact::Mended`.
- Not in it: deleting track. A delete connects nothing; it only clears crossovers left over (`run_and_clean`). `wasm/joins.rs` merges stations, not track.

## The three open points, answered

- **Price.** The track tool's price stays the price of the track. The crossover appears as blueprint, and Construct's quote has it. No new text: Anita, 12-25, "crossover cost is small. i dont really care about communicating it strictly."
- **Time.** Nothing for a network without a broken line. Of the 41 held saves 24 files have any, at most 4 lines. Measured on master's build, two runs at once:

  | Save | Line | Finding its fault | Setting its stops again |
  |---|---|---|---|
  | Shanghai | 3 to 37 stops, 5 lines | 1 to 102 ms | 41 to 137 ms, one 1,262 ms |
  | Sao Paulo | 32 stops | 71 ms | 676 ms |
  | World Sandbox | 33 stops | 13 ms | 244 ms |
  | Helsinki | 2 stops | 7 ms | 22 ms |

  The second column is paid at a drawing click that touches the line's part of the track, the third only when the edit connects the line. An end stop at 166 stops takes 8 to 9 s today, and a line that long would cost the same once. If a drawing click that connects nothing gets over 100 ms slower on one of these four saves, stop and send the figures.
- **A crossover deleted as track.** Nothing to store. Deleting it breaks a running line, and later drawing nearby doesn't change where that line fails, so rule 2 leaves it alone (R63 stays true). The cost: a line that can't turn back, where the player draws more track behind the station, still needs its stop taken off and on. The panel says what to build there (T-7845). That case belongs to T-7769's part of `T-7751.md`.

## Rule row

R33, for Anita's yes before landing (asked 12-25 by the track lead). The build can start without it.
- Old: "A touched line is routed again; a new station or platform lays the crossovers lines then need, but a built line keeps its route until they are constructed."
- New: "When an edit touches a line, the game works out its route again. If the line then needs a crossover to run, the game adds it, both after a new station or platform and after a track edit that connects a broken line's stops again. A running line keeps its route until those crossovers are constructed."

## Production files

- trainworld/sim/src/track/wasm/turns.rs, trainworld/sim/src/track/wasm/draw.rs, trainworld/sim/src/track/wasm/gap_tests.rs
- landing 2: trainworld/sim/src/track/wasm/crossings.rs, trainworld/sim/src/track/wasm/oneway.rs
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md, trainworld/changelog/next.json

## Tests

One new test beside `t7736_the_joint_that_stops_a_line_is_marked` (`wasm/gap_tests.rs`), a table of rows on its `apart` and `tracks` scenes:
1. gap filled by drawing: runs, one blueprint crossover more, one undo takes both away and the line is broken as before;
2. the same with automatic crossovers off: nothing laid, still broken;
3. two gaps, one filled: nothing laid;
4. the end crossover deleted as track, then track drawn elsewhere on the same network: nothing laid;
5. two lines broken by the same gap: both run; and with $0 cash the drawing still goes in;
6. the drawn track deleted again: no crossover the game added is left over.
Then `agent_cargo.py test --full`, `gapfix.mjs` again on the tree's build, and one game run of gap example 1 (`artifacts/trainworld/review/detour-tour/gaps.txt`) with a screenshot. No string changes.
Changelog, one item: "A broken line runs again once you build its missing track". Docs: "Crossover offers" in `docs/track-and-service.md`. Rule rows: 0 added, 1 reworded.
Goals: Track gets truer (a fixed network runs without a stop taken off and on); none less true.
