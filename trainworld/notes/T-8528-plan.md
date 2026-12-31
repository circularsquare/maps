# T-8528 plan: switching the running side moves picked platforms too

Plan, 2026-12-31. Written against T-8498's version of the track code (tree `t8498`, not on master yet), which changes how a last stop's platform is stored. `load.rs`, `vias.rs` and `flip.rs` are the same there as on master after T-8405 (dd18ede13). Start from master once T-8498 has landed.
Everything here is by reading; nothing was built or run. [R] = read in the code, [I] = inferred, check it in step 1. Rust paths are under `trainworld/sim/src/track/`.

**Does the line stop today? Yes, by reading [R].** `reload_turned` puts each path entry and waypoint on the track that now runs its way, and leaves stops alone. A picked stop is served only where trains come in on its side and its platform (`stand_on`). After the switch, trains from that side come in on the other track, so the stop isn't served, no route can serve it, and `flip_right_hand` lists the line as broken.

**Differs from the task's words in one case:** a last stop whose mirrored platform has no way to turn stays on the platform it had (see "At a last stop"). The line runs, which is the goal.

## Invariant

**A switch of side moves every picked platform to the track that now runs the way its own track ran, exactly as it moves a waypoint. Where a line's end can't be reached that way, it keeps the platform it had.**

Why nothing simpler works:
- *Clear the picks and let the router choose:* loses what the player picked (goal Track 6), and on four tracks can move a local onto the express pair.
- *Keep the platform and flip the stop's side:* trains would have to come in from the other direction, which is another route.
- *Swap to the partner track's key with no look at platforms:* side platforms on a quad sit on the outer tracks, so the partner may have none.

Rule rows: 0 added, 0 removed, 0 reworded. This is R25 and R48 read together ("like an exact stop"). Stops and waypoints use one function afterwards; the one difference is that a stop needs a platform and a waypoint doesn't.

## What is the mirrored platform

| Case | After the switch |
|---|---|
| Double track | The other platform |
| Three or more tracks | The platform of the track's partner, so a line keeps to its pair. Where the partner has no platform, the nearest one whose track now runs that way |
| No platform runs that way any more | The pick stays; the line is listed as broken, as today |
| Two-way track | Stays, as a waypoint on two-way track does |
| A Terminal's list of platforms | Stays as it is. Trains may come in on any platform in the list from either side [R: `lit_stand`] |
| A last stop with one picked platform | Mirrored; if the line then has no route, the platform it had |
| A last stop turned round (T-8498: its track runs against the trains coming in) | Mirrored like any other. The function reads the track's way, not the stop's stored side, so it stays turned round |
| A stop on an ordinary line that isn't picked | Untouched; it follows the route, as today |

A stop's `side` never changes: trains still come from the same direction.

**At a last stop.** With a single crossover before the station, trains can turn at only one of the two platforms. The switch reverses both tracks, so the turn that worked still works at the same platform, run backwards, and the mirrored platform has none. So: mirrored first, and only if the line has no route, one more search with each picked end allowed either platform. The end is then pinned to the one its trains came in on. Mirrored first, because two lines that share out a Terminal's platforms then stay on different ones.

**Undo.** Nothing to give back: the switch already drops the undo history [R]. Switching back gives the same picks on double track.

**Real networks.** The step that turns whole groups round (`turn_pieces`, called from `real_finish.rs`) goes through the same `reload_turned`, so it uses the same function, for the groups it turns only. It does not get the second search at ends. `real_finish.rs` itself sets no picks [R]; whether any real network's lines hold picks was not checked. If they do, this fixes them too.

## Changes

1. **First, the failing test** (see Tests, double track). If the line does not stop on master in that test, stop and report: there is nothing to build.
2. `vias.rs` `rekeyed_via`: its body becomes a function of a piece and a track key, `switched_key` (new). `rekeyed_via` goes; `reload_turned` calls the new one for waypoints.
3. `platgoal.rs` `switched_place` (new, beside `turned_round`): the new platform for a picked stop. The station's home piece and the stop's platform go to `switched_key`; if that track has a platform there, that is the answer; else the nearest (`place_slot`) of the platforms whose track runs the old way; else the platform it had. By-axis stations, whose platforms name no track, return what they had.
4. `world/load.rs` `reload_turned`: beside `each_spot`, `each_stop` does the same for every stop that is `picked()` with a platform, under the same "was this piece turned" test on the home piece. Going through `each_stop` changes an end once, not in both copies.
5. `world/load.rs` `flip_right_hand`: for a newly broken line, after `resplit_on_track` and `CycleInput::on_track` both fail, one more `on_track` with each picked end holding a list of both platforms (`light`), then each such end pinned to the platform its route came in on (`pin_to`). Ends of open lines and balloons only: a circle has none. A line rescued this way counts as moved.
6. Docs: `docs/world.md` "Switching a game's side", one sentence: picked platforms move with the waypoints, and an end that can't be reached keeps its platform.
7. Changelog: one fix, area track, through `tools/changelog.py add`. Draft: "fixed lines with exact stops stopping when you switch the side trains run on".

To check while building [I]:
- The first `reload` in `reload_turned` runs before the stops are moved. It must leave a picked stop's platform alone. `settle_auto` does [R]; the other load steps were not all read.
- `resplit_on_track` on an exact line must not drop or swap picks.
- In step 5 the list has to be gone before the line is stored. A list left on an end at a station without a Terminal is a fault.

**If T-8371 lands first:** there a Terminal's single pick becomes a list of one. Such an end then counts as a list and stays where it is, which is fine by the table. Step 5 is still needed at stations without a Terminal.

## Readers

From grep on master (T-8498's line numbers in `platgoal.rs` and `wasm/platforms.rs` differ).

| Thing | Read at | Owner after |
|---|---|---|
| `rekeyed_via` | world/load.rs:1211 (only one) | `switched_key` in vias.rs |
| `rekeyed_on` | compile.rs:629, vias.rs:252, world/reroute.rs:430 | unchanged, compile.rs |
| `rekeyed` | world/load.rs:1207, 1218 | unchanged, compile.rs |
| `reload_turned` | world/load.rs:1144, 1194 | world/load.rs |
| `turn_pieces` | real_finish.rs:75, wasm/flip_tests.rs:497 | world/load.rs |
| `flip_right_hand` (game) | wasm/flip.rs:24, 30; app `clock.worker.ts`:1125 | world/load.rs |
| `flip_right_hand` (tests) | runs_tests.rs:918, 959, 1251, 1282, 1405; wasm/: balloon_tests.rs:746, conns_tests.rs:1546, flip_tests.rs:509, 536, 551, onetrack_tests.rs:143, real_start_tests.rs:77, stop_edit_tests.rs:289, stroke_direct_tests.rs:602, tram_tests.rs:2169, 2213, vias_tests.rs:1734 | |

The tests I opened switch the side while setting up, before any stop is picked, so their results should not move. Not all were opened. One that does move is a question for the orchestrator, not an edit.

## Deletes

- `rekeyed_via` as a waypoint-only function, replaced by `switched_key`.
- Nothing else: no old model is replaced, and saves don't change.

## What the player will see

You switch the side trains run on in Settings. Lines with exact stops keep running, with each stop on the platform its trains now use. They are no longer in the list of lines to fix. On four tracks a local stays on the local pair. At a last station where only one platform lets trains turn, the line keeps that platform. A Terminal's chosen platforms stay as you chose them. Ordinary lines with a platform you picked are fixed the same way.

Still listed as broken, as now:
- an exact stop where no platform serves that direction any more (a station with one platform, or on one-way single track the switch turned round)
- an ordinary line's picked stop partway along where trains turn back, with only one crossover there
- on four tracks, a waypoint moved to a track that no crossover joins to its stop's track

## Not asked for

Nothing.

## Goals

- Track 6 (what you pick stays as you picked it through later edits): on a double, the platform and the direction can't both stay after a switch. Waypoints already move with the direction, and today the line stops instead. Not further away.
- No refusal, rollback or undone edit is added. No other goal is touched.

## Edit time and derived state

- No edit or preview changes. The switch does one pass over each line's stops in a loop that already runs, and at most one more route search per line it broke.
- Derived state: none.

## Tests

No new `#[test]`: a landing can't raise the number of track tests no rule row names. One helper, `t8528_picks_move_with_the_side`, called from `t6488_a_side_switch_keeps_each_waypoint_on_its_run` in `wasm/vias_tests.rs` (R25 names it). Networks from `scenes`. It must show:
1. `double_line()` made exact, then switched: not broken, not reported broken, trains run, Mid's two picks have swapped platforms, sides and order unchanged. Switched back: the same stops as at the start.
2. The same with a waypoint: the stop and the waypoint on one run end on the same track.
3. A last stop with one drawn crossover before it (`draw_xo`): the line runs and that end keeps its platform.
4. A last stop turned round (T-8498's own test setup): the line still runs.
5. `four_track()`, Local exact: still on its own pair.
6. A quad with side platforms only (`straight`): the stop takes the platform running its way, not a track without one.
7. A Terminal's list of two: unchanged.
8. An ordinary line with one picked platform partway: runs, pick moved.
9. A pick on two-way track: unchanged.
10. `turn_pieces` on one of two separate networks: picks move there and nowhere else.

If 3 or 6 can't be set up as described in 2 runs, stop and report the shape needed.
Expected results changed in existing tests: none.

**Budget row:** "Trip figures, sim". No game run, no benchmark.
**Done command:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then the same with `--full` before the report, because routes move.

## Production files

- `trainworld/sim/src/track/vias.rs#rekeyed_via#switched_key` (`switched_key` new, `rekeyed_via` deleted)
- `trainworld/sim/src/track/platgoal.rs#switched_place` (new)
- `trainworld/sim/src/track/world/load.rs#flip_right_hand#reload_turned`
- `trainworld/sim/src/track/wasm/vias_tests.rs#t6488_a_side_switch_keeps_each_waypoint_on_its_run#t8528_picks_move_with_the_side` (helper new)
- `trainworld/docs/world.md`
- `trainworld/changelog/next.json` (one raw item)

## Estimate

45-60 minutes, one landing, about 40 lines of code and 120 of tests. This is a guess from the size: `landings.jsonl` has line counts, not minutes.
Builder: Claude (tw-builder), Sonnet. The choices are settled and each has a test. Move it to Opus if test 3 doesn't come out as described, since that means the reasoning about turns at ends is wrong.

VERDICT: simplest

## From the check (12-31, notes/T-8528-check.md, PASS)
Step 5: record each picked end's platform before `reload_turned`, so the end may choose between the old and the mirrored platform only, never all of the station's. Builder: Sonnet, after T-8498 is on master.

## Decided after the review (12-31 08:50), overrides step 5
The second search opens as little as it can: the first end alone may keep its old platform, then the last end alone, then both. The mirrored platform is taken wherever it works, and no stop comes out with another side than it had. It runs for every line that ran before the switch and has no built route after it. Such a line that still has none goes into the list of broken lines, so the player is told.
