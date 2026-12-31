# T-8406 plan: a line that ends at a station doesn't count as running through it

**Call made mid-build, 12-30 19:02 (orchestrator, to t8406):** No full Rust suite in your tree, whatever the plan's budget row says: the landing runs it. Only the filter with your new test line (failing without the fix, passing with it), then gates and the report. The cores are full: batch what you can into one build.

Read 12-30 against T-7193 as staged in `.tw-trees/stack119` (index on e60e6803c; not on master yet). By reading, plus platform lists the track lead's scripts had already saved from player-big. Nothing was run.

**The fix is one line in `plat_uses`, one test line and one doc sentence.** The claim is right. But T-7193 already hides it at Banha, so a player sees less of a change than the task says (below).

## Is the claim right? Yes
- `platgoal.rs#passes` (T-7193; on master the same loop is inside `through_places`) skips an arrival only where the line stops at that node **from that side**. A train that ends at n, runs on, turns and comes back arrives from the other side, so it is listed as running through. `overtake/tests.rs#t7658_…` asserts exactly that.
- `platgoal.rs#plat_uses` copies that list into `PlatUses::through`. `aimed_platform` then answers `Aim::RunThrough`, and `net/cycle.rs#stops` adds `UNAIMED_S` (1.5 s), also for a stop that already has a platform. Staying put is worth only `AUTO_MOVE_TIE_S` (0.05 s).
- A platform pick searches the whole round trip again, so every other Auto stop of the line on such a track moves off it.
- On player-big (`term1229/p2_old.log`, `p2_new.log`): line 44 (T1C) ends at Banha on platform 3 and runs back over track 1, where HSR5 stops on side 1. Line 99 (T2G) ends at Shibin El-Kawm and runs back over track 2, where HSR5 stops on side 0. Those two stops move, 1 to 0 and 2 to 3.
- T-7658's plan left this lean alone on purpose (its step 4: "changing it moves routes"). This task takes that exception away.

## What T-7193 already does
Its sort runs after the search in every forward edit (`world/reroute.rs#apply_rerouted_inner`). At a built passing station it puts the fastest line back on the inner track and holds its other stops. HSR5 is the fastest at both stations, so by reading its two stops are put back in the same edit. Still wrong without this fix:
- stations with several platforms each way but no passing tracks (`station_passing_state` not 2), such as four tracks all along: nothing is sorted there;
- lines still waiting for Construct, which the sort leaves out;
- the search moves stops out and the sort searches again to put them back, in hovers too.

## Rule
`track-rules.md`, the price list at the top (it has no R number): "An Auto stop leans 1.5 s toward the platform fewest lines pass through without stopping, then the one fewest other lines use (Anita, 2026-12-21)." A line that ends there does stop there. **The words stay, so nothing waits for Anita.** Same meaning as T-7658: a line never passes the station where it ends.
The task's title says more than the rule: where another line really runs through, a pick can still move the line's other Auto stops off that track. That is her rule and it stays (`t7404_…` tests it).

## Steps
1. `platgoal.rs#plat_uses`: where `uses.through` is filled, leave out lines with `self.ends_at(l, *n)`. `ends_at` is on master already. Say it in the function's comment: a line that ends here isn't running through, wherever it turns.
2. `docs/track-and-service.md`, "Platform picks", after "by 1.5 s off one that more other lines run through than another": add "(a line that ends at the station doesn't count, wherever it turns back)".
3. The test below. No new state, no new branch. No player text; no changelog item (hard to notice after T-7193).

## Other readers of the same list
| Reader | Change? |
|---|---|
| `aimed_platform`, through `net/aims.rs#plats_of` and `net/cycle.rs#stops` | yes, by step 1; the only user of `plat_uses` outside tests |
| `platgoal.rs#place_users` (free platforms for a new end) | no: it asks which platforms trains use at all, and these trains do use that track. So the filter can't go in `passes` or `through_places` |
| `passing.rs#outer_plat_ops`, `#uses_of` | no: they already rank by `ends_at`, and need the line in the list |
| `overtake.rs` | no: asks `ends_at` itself |

**Waypoints:** no change. They have no platform and no lean, and a line's end is always a stop. A line with a waypoint on a platform track and no stop there still counts as running through.
**Accepted:** a line that really runs through a station and later ends at it isn't counted there either (as in T-7658). A new Auto stop may now take a track that ending trains run back over, if that is the running side.

## What a player sees
- **Banha:** before T-7193, picking the other platform on side 0 for HSR5 also moves its side 1 stop there and one at Shibin El-Kawm. With T-7193, by reading, only the picked stop ends up moved; with this fix they never move at all.
- **Four tracks all along, or a planned line:** today the pick moves such stops too; after this only the picked one.
- **Once:** a stop pushed out earlier may go back in at that line's next edit, where the inner track is 0.05 to 1.5 s quicker.

## Saves
**No format change and no new level.** A save at T-7193's level opens with its stored routes, so by reading 0 lines change platform, unless a repair routes a broken line. Older saves go through load steps that search (`move_off_through_tracks`, `relay_detours`, `reroute_off_passing_sides`), so a few lines may differ. The number isn't known. The landing counts it, T-7193's build against this one, with `WASM=<build>`, scripts in `artifacts/trainworld/scratch/t7193-krakow/`:
1. `fleet.mjs <tag> 0 1` on each build, then `moved.py` with those tags: lines whose platforms differ on opening. Look at each one; more than about 10 goes to the track lead.
2. player-big on each build: `platform_stop(76, 1253, 0, 3)`, then `line_platforms(76)` before and after. Expected on both: only Banha side 0 changes. If T-7193's build moves more, my reading of its sort is wrong and this fix matters more than said here.
3. `held-saves.mjs --landing`: 0 failures.

## Tests
- `wasm/passloop_tests.rs#a_turnback_at_the_next_station_does_not_move_an_unaimed_stop` (run by `t7193_which_stops_move_at_passing_stations`): its scene is laid with the station tool, the passing upgrade, a drawn crossover and Construct, and already asserts that the turning line comes back over the inner track at C. Add at the end: `misplaced(&mut a, express, &[(b, false)])`, which holds B at the inner platform and routes the line with no sort after it. Expect `passing_slots(&a, express, c) == inside`. Run it once without step 1: it should fail there (C, side 1, goes to the outer track). If it passes, stop and report.
- Unchanged and must hold: `t7404_locals_keep_off_the_express_track` (a real through line still pushes stops off), `t7658_a_line_turning_back_beyond_its_last_station_passes_nothing_there`, the `place_users` case in `wasm/stop_edit_tests.rs`, all `t7193`.

**Budget row:** Trip figures, sim: `agent_cargo.py test --full` once (routes can move), no figure diff, no timed run. Start after T-7193 is on master, since the test is in its code. Sonnet can build it.

## Production files
- `trainworld/sim/src/track/platgoal.rs#plat_uses`
- `trainworld/sim/src/track/wasm/passloop_tests.rs#a_turnback_at_the_next_station_does_not_move_an_unaimed_stop`
- `trainworld/docs/track-and-service.md`
