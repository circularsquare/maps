# T-8161 plan: refused track says why in one short sentence

**Call made mid-build, 12-28 11:15 (orchestrator, to t8161):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t8161-T-8161-code-written-20261228111318790513-opus.md). Finish the tests, notes and changelog.

**Call made mid-build, 12-28 11:27 (orchestrator, to t8161):** Only your report was refused, for length: 6,131 characters, the limit is 6,000. Change no code and run nothing again that passed on this exact code. Put the detail in notes/T-8161.md and send the report again in 10 to 30 short lines without file links: the rule, what changed, every check with its result, every string old -> new, anything left, Fate.

**Decided 12-28 (orchestrator), these count over the text below:**
- Two landings. This task is A; B is T-8166 (notes/T-8166-plan.md).
- Add point says "A point needs 5 m of track on each side." and "Can't place a point on a ramp.": what is placed is named, as she asked. So `what` has five: station, junction, branch,
  crossover, point. A place nobody names says junction.
- Placing a station on a ramp shows her approved "Can't place a station on a ramp.": `describeIssues` (app/src/game/issues.ts) turns `PlatformNotLevel` into `SplitRamp:Station` when its `station`
  is true, beside where `Geom:RadiusTooSmall` becomes `StationCurveTight`. Every caller that places a station passes true. A change under a standing station keeps "The platform would be on a ramp."
- **Checked (notes/T-8161-check.md, simplest, pass with fixes):** wherever the text below says Add point is a junction, it is `Point`: `add_point` in wasm/edits.rs (both places), `add_point_move_plan`
  in wasm/move_plan.rs, the strings (five variants), the test row (`SplitPoint:Point`). `FlatCrossing` is also matched in reroute.rs, no change there.
- `pointOnCrossover`'s new words go in and are listed for Anita.

Written 12-28 10:30 from reading master 7897aab1c. Nothing was run. Paths in the text are under `trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `checks/`.

## At the top
- **Split it in two landings.** Together they are over 90 minutes, and they share only a few lines.
  - **A (T-8161): the reasons and the texts.** 75-90 min.
  - **B (new task, {after:T-8161}): "A level or type change may make a flat crossing".** 45-55 min.
- **Flat crossings are not hard.** B deletes a check and adds one price term. T-5439 didn't decide the refusal: it only gave one already there its own reason (before, it showed the ramp-clearance text). I found no decision behind it in DECISIONS.md or notes/T-5439.md.
- **Different from what she approved, to tell her:**
  - The "station" wording will almost never show. Placing a station no longer cuts track (T-4037), so near an end or on a ramp she gets the platform refusals that exist ("The platform would be on a ramp."). The one station edit I found that cuts track is adding passing tracks to a station.
  - "Too close to the end of the track" also shows when the spot is under 5 m from a junction. Her text is used as approved.
- **Goals:** none further away. No new refusal; B removes one. Track 4 and Track 9 lists are untouched.
- **Track rule rows:** 0 added, 0 removed, 0 reworded. R10 (flat crossings), R11 (under a full level apart), R42 (platforms) and R116 (cables) already say all of it. Nothing in the table says a level change may not make a flat crossing.

## Simplest model and invariant
- **Invariant (A):** a refused cut carries its reason and what was being placed, set where the cut is refused; the app only words it.
  - Near an end or junction: `SplitPoint`. On a ramp: `SplitRamp`, which exists. No cut on a ramp says `SplitPoint` any more.
  - Both gain `what`: junction, branch, crossover or station. `net/paths.rs` `joint` fills in **junction**, which is always true (a cut makes one). The few callers that place something more exact name it through one small method, `Issue::placing`.
- **Invariant (B):** a level or type change is checked by the same rules as drawing, and by nothing else.
- **Why nothing simpler works:**
  - The app can't tell a branch from a crossover: only the sim decides that (`drawn_crossover`).
  - A "what am I placing" field on `TrackApi` would be a second state every tool must set and clear.
  - Passing `what` into every cut function touches about 15 callers that throw the reason away.

## Every place that raises SplitPoint, and what it becomes
| Place | True reason | Becomes |
|---|---|---|
| net/paths.rs:42 `joint` | under 5 m from an end | SplitPoint, junction unless named |
| net/paths.rs:54 `joint` | on a ramp | **SplitRamp** |
| net/paths.rs:785 `stretch_plan` | stretch outside the piece | SplitPoint, named by `lay_along` |
| net/xo_room.rs:664, :721 | dead piece, room or ramp | NoSuchEdge, SplitPoint or SplitRamp, crossover (automatic crossovers only; every caller drops it) |
| wasm/draw.rs:123 `cut_at` | under 5 m from a planned junction | SplitPoint, named by the caller |
| wasm/draw.rs:182 `resolve` | **the track clicked is itself a crossover or merge** | `PointOnCrossover` (exists) |
| wasm/edits.rs:481 `add_point` | not a number | SplitPoint, junction (no player meets it) |
| wasm/manual_crossover.rs:242, :246 | nothing picked, dead piece | NoSuchEdge |
| the same, :298, :302 | under 5 m from an end | SplitPoint, crossover |
| the same, :332, :354, :359 | the two ends differ in level, or a ramp between | **SplitRamp**, crossover |
| the same, :510 | the trial cut failed | the trial's own reason |
| the same, :527 | piece gone | NoSuchEdge |
| wasm/move_draw.rs:272, :273 | a dead-end station can't move back | SplitPoint, branch |
| wasm/move_plan.rs:377 `add_point_move_plan` | under 5 m from an end | SplitPoint, junction |

Against the ramp refusals already there:
- `issues.splitRamp` is raised only for branches (wasm/draw.rs:1670 `on_ramp_end`, wasm/route.rs:713 `drawn_tail_merge`). It becomes the one ramp text for all four.
- `issues.platformNotLevel` stays as it is. It also fires when track under a standing station changes, where "Can't place a station" would be false.

## Landing A: what changes
1. **First, prove stations don't cut.** Put a temporary panic in the block of `wasm/stations.rs` that turns `SplitPoint` into `PlatformNotLevel` (T-1964), and run the full Rust tests. From the code it can't be reached: `anchor_plan` cuts nothing, and `with_loops` drops a passing loop whose cuts fail.
   - Not hit: delete the block and the panic.
   - Hit: keep no block; name `station` there and report the case.
2. `net.rs`: `what` on the two issues, its enum, `Issue::placing`. Drop `ramp` from `Issue::Crossing`: only the old text read it.
3. `net/paths.rs`, `net/xo_room.rs`, `wasm/manual_crossover.rs`, `wasm/draw.rs`, `wasm/edits.rs`, `wasm/move_draw.rs`, `wasm/move_plan.rs`: as the table above.
4. Naming, one line each:
   - `resolve` (the end on track), `merge_ops`, `on_ramp_end`, `drawn_tail_merge`: branch.
   - `plan_manual_crossover`: crossover.
   - `lay_along`, round its whole result: branch for a merge, else crossover.
   - `wasm/upgrades.rs` `passing_plan`: station.
5. `net/validate.rs` `crossing_issue`: the ramp-length half goes.
6. `wasm.rs` `issue_kind`: `SplitPoint:<what>` and `SplitRamp:<what>`, as `AddTrack` does; `Crossing` without a figure.
7. `app/src/game/issues.ts`: `describeIssue` reads `what` from the kind; `Crossing` moves into `TEXT`; `PlatformCrossing` loses `tram`.
8. `app/src/map/stationTool.ts` `checkGhost`: `byNode` goes (it told a ramp from a node for the same dead case). If step 1 was hit, keep it and match the kind's name before the colon.
9. **Strings**, English then all 15 languages in this landing. `checks/i18n.mjs` fails when a translation's placeholders differ from the English, and the game then shows English. Use `trainworld/checks/l10n.mjs batch <lang> --keys <the six keys> --out <own scratch, full path>`, then `merge`; never by hand. Rewrite the six notes in `context.json`.
10. `docs/track-and-service.md`: the crossover sentence naming `SplitPoint`, and "a split on a ramp is refused as the platform's ramp".

### Strings (old -> new)
- `crossing`: "One track is still on its ramp where they cross, so they are less than a level apart. Cross past the end of the ramp. Each level needs at least {ramp} of ramp." -> "One track is still on its ramp where they cross." (hers)
- `splitPoint`: "Too close to the end of a piece of track, or on a ramp. Stations, junctions and branches need 5 m of track on each side." -> "Too close to the end of the track. A station needs 5 m of track on each side." (approved; also junction, branch, crossover, each a whole sentence in the select)
- `splitRamp`: "Can't branch off a ramp. Use a flat stretch of track." -> "Can't place a station on a ramp." (approved; the same four)
- `platformCrossing`: both versions -> "Another track crosses the platform here." (approved)
- `waterTooLong`: "... of open water. Use a bored tunnel." -> "... of open water. Use a bored tunnel (-2)." (approved; the game writes levels with "−", so use that sign)
- `pointOnCrossover`: "A crossover can't have a point added to it." -> "A crossover can't have a point or a branch added to it." (**draft, for her review**: a branch drawn from a crossover said "too close to the end")
- `rampTooShort`: no change (hers).

## Landing B: what changes
1. `wasm/rebuild.rs` `plan_edges`: `flat_key`, `flat`, `before`, `new_flats` and the check half of `try_check` go. The three `keep_trial` calls pass no check.
2. `world/history.rs` `keep_trial`: its check argument goes; the two callers in `wasm/crossings.rs` `try_segment_kept` pass an empty one today.
3. **Price.** Rebuilding built track pays for track and stations only, so a new crossing would be free. `full_price` adds each pair of built pieces whose flat-crossing cost isn't what it was before the edit, at its new cost, nothing back ("full new price", hers, 11-10). It reuses `flat_crossings_built` (world/history.rs), made visible to the crate. `rebuild_quote` and `rebuild_pieces` both read "before" first, so quote and charge agree.
4. What follows by itself, read in the code:
   - **Blueprint:** a level change stays free; the crossing appears in the blueprint's bill (`net/costs.rs` reads `net.crossings`), and one undo takes both back.
   - **Upkeep:** I found none for crossings, drawn or not.
   - **Rebuild:** no undo, as now. The outline preview doesn't mark the crossing; the price includes it.
   - **Trains:** they wait at it as at any flat crossing.
5. Still refused, as in drawing: within 1 m of a platform, under a full level apart, and any cable.
6. `flatCrossing` is then raised only for cables (`crossing_issue`): "This would make a new flat crossing. Put one of the tracks on another level." -> "Cable cars can't cross other track on the same level." (approved), 15 languages, with a new note.
7. Docs: `docs/ui-building.md` "Level" ("or that would make a flat crossing not there before") and its price sentence; `docs/track-and-service.md` "Rebuilding constructed track" (a crossing between levels; the price); the comments on `set_edges_level` and `Issue::FlatCrossing`.

## Readers (grep, 12-28)
| Thing | Readers | Owner after |
|---|---|---|
| `SplitPoint` | wasm/copy.rs:85, wasm/rebuild.rs:631, wasm/stations.rs:933 and :937 (deleted), app/src/game/issues.ts:83, app/src/map/stationTool.ts:956-957 (deleted), docs/track-and-service.md:661 | `joint` for the reason, the caller for `what` |
| `SplitRamp` | wasm/copy.rs:85, wasm/rebuild.rs:634, app/src/game/issues.ts:86 | the same |
| `Crossing.ramp` | set: net/validate.rs:153, wasm/manual_crossover.rs:273, wasm/route.rs:436, :626, :788; read: wasm.rs:625, app/src/game/issues.ts:208 | gone |
| `FlatCrossing` | net/validate.rs:138, net/move_plan.rs:391, wasm/copy.rs:87, wasm/rebuild.rs:622 and :833, world/history.rs:542, wasm/edit_table_tests.rs:627, app/src/game/issues.ts:51 | `crossing_issue` |
| `keep_trial` | wasm/crossings.rs:425, :429; wasm/rebuild.rs:871, :893, :915 | world/history.rs |
| `full_price` | wasm/rebuild.rs:1087, :1136 | itself |
| `flat_crossings_built` | world/history.rs:1394, :1950 | itself |
| `rebuild_plan` | wasm/rebuild.rs:1082, :1123; wasm/world_data.rs:166; wasm/rebuild_tests.rs:197, :532 | unchanged |

No test names `SplitPoint` or `SplitRamp`.

**Shared with T-8158 and T-8159** (land A first or rebase; no logic overlaps): `issue_kind`, `Issue` in net.rs, `TEXT` and `describeIssue` in issues.ts, `en.json`. In route.rs, A edits `drawn_crossover`, `drawn_tail_merge` and `merge_ops`; they would edit `route_op` and `route_op_ramped`. T-8159 also edits draw.rs `branch_end`, which A leaves alone.

## Deletes
- A: the T-1964 block in `wasm/stations.rs`; `byNode` in `checkGhost`; `Issue::Crossing`'s `ramp` and the code working it out; the placeholders `{ramp}` (`crossing`) and `{tram}` (`platformCrossing`).
- B: symbols: `new_flats`, `flat_key`; `keep_trial`'s check argument.
- No old model stays, and saves aren't involved: refusals are never saved.

## What the player will see
A: a refused branch, crossover or point says whether it is too close to an end or on a ramp, and names what is being placed. Tracks that meet on a ramp, a platform with track across it and long water crossings each get their shorter text.
B: picked track can change to a level where it crosses other track. Before, that piece was refused and the rest ramped to it. Built track pays for the crossing in the Rebuild price.

## Not asked for (out of the build until she says yes)
1. Add point says "A junction needs 5 m of track on each side", since her four words have none for a point. Should it say "A point needs ..."?
2. Placing a station on a ramp says "The platform would be on a ramp." Should it say "Can't place a station on a ramp." there too?
3. Should the Rebuild question say when it makes a flat crossing ("This makes 1 flat crossing.")? Lines on both tracks can carry fewer trains.

## Edit time and derived state
- A adds nothing per edit. B does less: master lists every crossing before the plan and again on each trial that passes; B reads them once before and once after, only for a built quote or rebuild.
- **Derived state: none.**

## Tests (no new `#[test]`, so the count of track tests no row names stays)
- **A**, `wasm/edit_table_tests.rs` `near_a_junction` (run by `branch_off_a_station`). Copy its `host` fixture; add an `Edit` step for a point. Rows expecting a refusal, rails unmoved:
  - a branch, a crossover and a point on a ramp: `SplitRamp:` with each name;
  - a point 3 m from the piece's end: `SplitPoint:Junction`;
  - a crossover with an end between built junctions 9 m apart: `SplitPoint:Crossover`;
  - a branch from a crossover (fixture `over_a_crossover`): `PointOnCrossover`.
  - If a row doesn't reproduce in 2 runs, stop and report the shape you need. The passing-tracks case has no small fixture (notes/T-7667.md: one station on the big save), so it is checked by reading.
- **B**, `wasm/rebuild_tests.rs`:
  - `one_refused_piece_does_not_leave_the_rest_ramping_at_every_node`: **its refusal goes**, because its tunnel crosses flat at -1. Give `wet_run`'s tunnel ends at -1 and -2, so the run at -1 meets its ramp. It must still refuse only that piece, now as `Crossing`, with the same trial count.
  - `a_run_at_ground_and_on_bridges_goes_down_whole`: also with the old flat tunnel. Nothing refused, one flat crossing, a quote dearer than without the tunnel by exactly `crossing_cost`, and the cash taken equal to the quote.
  - The refusal's table row (plan-check question 5): an `Edit` step for a level in `near_a_junction`'s table. A planned double goes to -1 across a built tunnel, laid; undo gives back what was there.
- **Stop rule:** stop and report if any other existing test's expected result changes, or if a test that passes on master in the same run fails.
- **Budget row (both):** App logic, plus Rust tests. One game run each:
  - A: a crossover drawn on a ramp, screenshot of the words.
  - B: built track rebuilt onto a crossing level, screenshot of the price and the crossing.
- **Commands** (I asked the allowlist about the agent_cargo, l10n, i18n and gates ones, for a Gemini worker on tree t8161: allowed): `agent_cargo.py test edit_table_tests` or `test rebuild_tests`, `agent_cargo.py test --full` once, `agent_cargo.py wasm`, `npx --prefix trainworld/app tsc --noEmit`, `node trainworld/checks/i18n.mjs --no-scan`.
- **Done:** `node trainworld/checks/gates.mjs --change fix`. Its result on master wasn't run.
- **Changelog:** one item each, area track.

## Production files
- `trainworld/sim/src/track/net.rs#Issue`
- `trainworld/sim/src/track/net/paths.rs#joint`
- `trainworld/sim/src/track/net/paths.rs#stretch_plan`
- `trainworld/sim/src/track/net/xo_room.rs#split_point_ok`
- `trainworld/sim/src/track/net/xo_room.rs#crossover_span`
- `trainworld/sim/src/track/net/validate.rs#crossing_issue`
- `trainworld/sim/src/track/wasm.rs#issue_kind`
- `trainworld/sim/src/track/wasm/draw.rs#cut_at`
- `trainworld/sim/src/track/wasm/draw.rs#resolve`
- `trainworld/sim/src/track/wasm/draw.rs#on_ramp_end`
- `trainworld/sim/src/track/wasm/route.rs#drawn_crossover`
- `trainworld/sim/src/track/wasm/route.rs#drawn_tail_merge`
- `trainworld/sim/src/track/wasm/route.rs#merge_ops`
- `trainworld/sim/src/track/wasm/manual_crossover.rs#plan_manual_crossover`
- `trainworld/sim/src/track/wasm/manual_crossover.rs#lay_along`
- `trainworld/sim/src/track/wasm/manual_crossover.rs#join_crossover`
- `trainworld/sim/src/track/wasm/edits.rs#add_point`
- `trainworld/sim/src/track/wasm/move_draw.rs#laid_ops`
- `trainworld/sim/src/track/wasm/move_plan.rs#add_point_move_plan`
- `trainworld/sim/src/track/wasm/upgrades.rs#passing_plan`
- `trainworld/sim/src/track/wasm/stations.rs#station_ops_with`
- `trainworld/sim/src/track/wasm/copy.rs#named`
- `trainworld/sim/src/track/wasm/rebuild.rs#culprits`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#Edit`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#near_a_junction`
- `trainworld/app/src/game/issues.ts#TEXT`
- `trainworld/app/src/game/issues.ts#describeIssue`
- `trainworld/app/src/game/issues.ts#describeIssues`
- `trainworld/app/src/map/stationTool.ts#checkGhost`

Also:
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, and the 15 languages' files beside it (through `trainworld/checks/l10n.mjs merge`)
- `trainworld/docs/track-and-service.md`

## Estimate
- landings.jsonl has no minutes, so these come from older plans' lists: T-7411 93 min (+96/-67), T-7222 95 (+36/-42), T-7232 44 (mostly deleting).
- **A: 75-90 min, Gemini Neon.** About 10-15 of it is the 15 languages. If A runs long, that step is the one to hand to a translator on the same tree before landing.
- **B: 45-55 min, Gemini Neon.**

## Seen on the way, not in either landing
A picked run that would cross another line's **platform** at the new level is refused without naming the piece to blame (`culprits` looks only at the platform's own track). So each piece is then tried alone and ramps at its joints. Master does this today, from reading only.

## Not checked
- Nothing was run, so step 1 of A and all expected results are from the code.
- I didn't open the 15 languages' texts beyond a few, or her scratch file of words; I used notes/T-8161.md.

### Critical files
- C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/manual_crossover.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs
- C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts

VERDICT: simplest
