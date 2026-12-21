# T-7345 plan: Add a track leaves crossovers alone

**After the plan check and reads, 12-21 (orchestrator):** the four gaps in notes/T-7345-check.md and the findings in T-7345-read-readers.md and T-7345-read-saves.md are part of this plan: check each against the code, do the real ones, name the others in the report. A crossover picked alone is refused with the existing text.

Written 12-21 by a read-only planner against master 75a773dc3. Nothing was run. Sim paths are under `trainworld/sim/src/track/`.

**At the top**
- **A crossover picked alone can no longer take a track.** The + is grey and its hover gives the reason. The task's goal requires this ("never widens"), and Rebuild already refuses it with the same words. Goal Track 4 lists refusals for track you draw, not for Add a track, so I read it as no goal made less true. The orchestrator can overrule.
- Track rules: 0 rows added, removed or reworded. `segments_of`'s own comment already says crossovers are left out.

## Neon's note against the code
- **Cause: right.** `segments_of` (wasm/crossings.rs) only drops dead pieces, and `can_add_track` (addtrack.rs) doesn't look for crossovers. t3166's log shows the crossovers going 1, 2, 3 tracks, being charged, and scene A's line going from planned to broken at the second add.
- **Why the second add breaks the line** (loose, then paired) fits the code by reading. It doesn't matter once crossovers are never widened.
- **Suggested test: half of it is enough.** Neon checks the stored mark and the shape. Use the mark alone (`Tracks::is_crossover`): every place that lays a crossover makes it with `crossover_single_data`, which sets the mark, and older saves get it on load (`mark_laid_crossovers`). Rebuild's refusal reads the same mark.
- **How a player reaches it: not by box selection.** `pickStretch` (app/src/game/blueprintPick.ts) gives no + once three picked pieces meet at a node, as they do at a crossover. The ways in are clicking the crossover itself, or Shift+clicking it between two pieces of track.

## Invariant
**A piece marked as a crossover never takes a track.** One owner, `can_add_track`, which both adding to a segment and adding along a platform already ask. Nothing simpler: skipping them only in the pick would leave the platform path open.

## Changes
- **addtrack.rs `can_add_track`:** refuses a marked crossover with the existing reason `AddTrack` "Crossover".
- **wasm/crossings.rs `segments_of`:** leaves marked crossovers out, so they aren't counted, tried or named as skipped.
- **wasm/crossings.rs `add_track_plan`:** a pick of nothing but crossovers gives `can_add_track`'s reason, not "NoFit". And the side: it is given along the first picked piece. If that piece is a crossover, turn it to the first remaining segment's direction with `same_way`, or the track could land on the other side from the + clicked.
- **docs/track-and-service.md, "Add a track":** a few words: crossovers in the pick stay as they are.
- **checks/t3166-quad.mjs:** below.

## Readers (grep)
| Thing | Readers |
|---|---|
| `can_add_track` (owner addtrack.rs:510) | addtrack.rs:580 (`platform_windows`), wasm/crossings.rs:451 (`segment_ops`) |
| `segments_of` (owner crossings.rs:154) | crossings.rs:69, :170 |
| `is_crossover` mark (owner tracks.rs:339) | drawn.rs:290, ends.rs:301, net/edit.rs:15, save/encode.rs:332, wasm/polylines.rs:445, wasm/rebuild.rs:484: read only, unchanged |
| "Crossover" reason | wasm/rebuild.rs:484, app/src/game/issues.ts:78 |

## t3166-quad.mjs
Keep passing the crossovers in the pick: that is the case being guarded. Split the rows into main pieces (2 tracks before the add) and crossovers (1 track).
- Segments offered: all taken, as many as there are main pieces (every cut in these scenes is at a crossover), nothing skipped. By the log that is 5, 5, 3, 5, 5 for A, A again, C, E, E again.
- Prices 0.4, 1.4 and 1.8 times: over the main pieces.
- Track counts, blueprint tracks, undo and Construct: main pieces go up and come back; crossovers stay at 1 track with nothing planned and the same cost.
- "No new pieces": compare with the count just before the add, not before the stations.
- Undo itself is right (Neon, and the log agrees); only its assertion changes.
- "The preview asks for tram and quad" is fixed by T-7341, as are the three `route` calls. Leave those lines.

## Deletes
None. No second system is involved.

## What the player will see
Adding a track beside a crossover leaves the crossover alone, uncharged, and the line keeps running. With only the crossover picked, the + is grey and its hover says "Add a track" and "A crossover stays single track." (both already in the game). Strings added or changed: none. Changelog, one track fix: "Add a track no longer widens crossovers".

## Not asked for
- Box selecting a stretch of double track with a crossover in it offers no + at all. Should the + show there and skip the crossovers? I'd say yes, as its own small task.

## Edit time and derived state
Fewer pieces are tried, no scan added, no state kept.

## Tests and done command
- **Rust, as helpers of `t4024_side_and_refusals`** (wasm/addtrack_tests.rs), so no rule row changes. Fixture `scenes::straight` with two stations, `draw_xo` twice and a line, as T-7329's `t7329_scene_at`, once built and once still blueprint. They must show, with the crossovers in the pick:
  - after each of two adds, each crossover's record and cost are the same, the preview's price equals what the main pieces rose by, and the line's status is unchanged;
  - picked alone, it is refused with "Crossover" and nothing changes;
  - picked first, the new track lies on the side asked for.
- **Stop rule:** if the line still changes status with the crossovers untouched, that is another fault: report it, don't patch round it. No other test's expected result may change.
- **Done:** `agent_cargo.py test --full` (track adds move routes), `agent_cargo.py wasm`, `node trainworld/checks/t3166-quad.mjs <own Vite>` passing (this is the one game run), `gates.mjs --change fix`. No benchmark.

## Production files
sim/src/track/addtrack.rs#can_add_track, sim/src/track/wasm/crossings.rs#segments_of#add_track_plan, sim/src/track/wasm/addtrack_tests.rs#t4024_side_and_refusals, checks/t3166-quad.mjs, docs/track-and-service.md

## Order and estimate
After T-7341, which edits t3166 (scene A's and C's `route`, scene B's preview line). T-7346 leaves t3166 to this task.
**About 45 minutes, Gemini Neon:** code 5, Rust tests 15, the check 15, suites and wasm 10.

VERDICT: simplest
