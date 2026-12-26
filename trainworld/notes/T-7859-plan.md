# T-7859 plan: a stop put back gives the line back what it had

Written 2026-12-25 for master with T-7852 in (95df2d375). Production code unchanged. Figures are WASM replays in node of the three saves, on builds from either side of the 12-24 commits and on throwaway prototypes. Rust paths are under `trainworld/sim/src/track/`. Scripts and logs: `artifacts/trainworld/scratch/t7859/`.

## Cause
**The fault is T-7517's (12-23), and it is in live too. Two correct 12-24 commits made it show on these saves.**

1. `FirstCome::new` (world/settle.rs) gives a line whose stops or route an edit changed no place on full track: it starts from 0.
2. In the first edit (stop off), the other lines there that wait for room take what the line leaves (`Capacity::fill`, the `more` part). Mostly their counts stay and they run a few percent more often.
3. In the second (stop on), what they now run is their place. The line gets what is left, and its box is set to that (`snap_once`), so it no longer even asks for its old trains.

T-7517-plan.md says a line edited in place gets its own room back "because nobody else can take it first". That is wrong: they take it in the same settle.

**The 100% case**, game-day-324, line 33 (Monbetsu to Obihiro express), stop 630, T-7852's build:

| Step | 33: trains, an hour | Its limit at a track its trains hold both ways |
|---|---|---|
| Opened | 2, 0.500 | 7,195 s, room for 2 |
| Stop off | 2, 0.606 | none, it doesn't use that place |
| Stop back | 0, 0 | full |
| Undo twice | 2, 0.500 | as opened |

- In the first edit 14 other lines speed up 2 to 3%. The line really is refused, and the count is right.
- **It stops for good.** Taking a train off another line gives it none, and setting its trains to 2 by hand is refused. Undo brings it back exactly.
- **The stop goes back on another route**: other tracks, and crossovers laid afresh. On this save that is so for 17 of the 20 pairs tried, over all three saves for 22 of 47. So giving the line its old rates is not enough: the old route has to come back too.

## Which commit
| Save | Changes with | Shown by |
|---|---|---|
| sandbox-day-73, lines 2 and 18 | **867e699e1 (T-7654)** | its parent's build loads like the 11:50 build on all 16 lines; its own loads like the 17:59 build on all 16, and 13 differ between them |
| 7dtde7br-r1, line 361 | **867e699e1 (T-7654)** | parent: no loss. Its own: 41% |
| 7dtde7br-r1, line 31 | before T-7654 | the parent already gives 4.17 to 3.91 an hour. It came in between the T-7506 build and T-7558's last one; not taken further |
| game-day-324, lines 33 and 48 | **8409dc2c1 (T-7618)** | the commit before it (3c5ac64e5): 0.522 an hour, no loss, room for 3 trains. Its own build: 0.500, 100% lost, room for 2 |

The other seven lines of game-day-324 were not run on the builds in between.

- **T-7654 is right and stays.** On live six lines of the sandbox save are held to one stale saved headway (1.902 an hour at night, all six). It lets them run what their trains give, so the track fills. Live "loses none" there only by the rate: line 2's trains already fell from 20, 21, 22 to 12, 14, 12 on the build before T-7654.
- **T-7618 is right and stays too.** It lets a route search look at more before it gives up, so loading this 0.4 save lays other routes and crossovers. Line 16 loses a detour (105 to 50 km) and runs 1.48 trains an hour, not 0.77; the Obihiro crossover five lines share lands 25 m away (notes/T-7618.md). The place lines 33 and 48 turn at is then full. Which of those fills it was not worked out.
- **Is a loss meant?** The limits are real: the track is full. Losing trains by putting the same stop back is not meant.

## How common
160 stop pairs on 90 lines of 11 saves (T-7852's replays, chosen near full places): **13 lines lose more than 1% here and not on live.** All share a full place with a line that waits for room. Not only junctions (platforms and turning track too), and not only lines set by count: 361 is set by headways. More lines lose on both builds, some 100% (260, 26 to 29).

## The fix
**Rule: clicking a stop off and on again, or on and off again, takes the line back to how it was, by the first click's own inverse.** Route, platforms, crossovers and every line's rates come back as an undo brings them, but as a new step on the undo history. Two clicks sent together already cancel (`toggle_stops`).

It is an undo, so its result is known: **stop off, then the inverse, puts every line back exactly in 47 of 47 pairs** on the three saves (`inv.mjs`), with the same route. That covers all 13 lines, and those that lose on live too. The new step itself has not been built.

1. **`world/history.rs`, new `back_to_row(id, stations)`**, about 50 lines.
   - Walk the undo history from the newest entry while each is an edit of line `id`'s stops (a mark, below; `again` entries pass). Stop at the first whose inverse gives a line with the same stops as now but for the clicked `stations`, and the same service, speed limit, dwell, turnaround and one-way setting. Read the line from the **last** `Op::RestoreLine` in the batch: the first is a step in between.
   - Take them back newest first through `restore`, which puts the rates back. If one is refused, put back those done and return None: the click then goes on as today.
   - Push one `Back`: the inverses as one batch, with `rates_moved` over the whole. Clear redo.
   - The mark: `line_edit: Option<u32>` in `Rates`, set for edits that come through `commit_turnback_op`, kept where `owed_worked` writes `Rates` afresh. Without it the walk could take back a track edit the player made in between.
2. **`wasm/edits.rs`, new `row_back(id, stations) -> bool`**, beside `step`: the dry case first (`dry_commit` with the inverses as one batch, so the hover shows the same route; not where the trial has already tried something), then `pay_owed` as an undo does, `edit_start`, `back_to_row`, `settle`. Money goes as in an undo.
3. **`wasm/lines.rs`**: `add_stop_in`, `take_stop` and `toggle_stops` call it first. Not for buses, ferries or exact lines.
4. **`wasm/vias.rs#drop_line_via`**: the same for a waypoint just added and taken out again. A waypoint clicked back in is a new point, so it stays as today.

**What a player notices**
- The stop comes back on the platform it had. To make the game choose again they pick a platform, or edit something else first.
- Other lines go back to what they ran before the first click. They give up only what that click gave them. In the cases followed that is speed, seldom a train (line 9 of the sandbox save: none).
- Time: that of an undo, with no settle. If the first click's train work is still owed, it is finished first, as before an undo.

**Tried and dropped** (prototypes, `proto.patch`): giving back only the rates when the route is the same misses game-day-324's 100% cases, whose route differs. Counting room as before the first click, without the old route, still loses 48% on line 48 and 50% on line 55.
Matching the old route by position where crossovers were laid afresh doesn't help: on 33 and 48 the tracks themselves differ.

## Not covered
- **Another edit in between** (another line, track, a train count), a load or construction: settles as today.
- **Taking a stop off and leaving it off** can still cost the line trains: line 361 loses 41% from that alone. The prototype has a fix: others keep their place, then the edited line gets up to what it ran, then those that wait. Loss after stop off: 361 41% to 0, sandbox line 0 44% to 0, line 31 6% to 0, line 2 24% to 18%; line 16 stays at 50% (not looked into). About 60 minutes, `Capacity::fill` and `FirstCome` only. It changes who gets room, so it needs its own task and counts.
- Stops moved by dragging or in the line's list, and one-way clicks.

## Tests
- Extend `t7517_a_line_rerouted_onto_full_track_takes_nothing` (wasm/t1071_tests.rs) with a third line that waits for room: stop off and on gives every line's rates, trains and route to the bit; undo and redo of that step too. Then two stops off and on in reverse order. Then a train count set in between: settles as today.
- In the same test, a case that lays a crossover, and the dry route equal to the click's.
- Replay `inv.mjs` and `pairs2.mjs` (copy them) on the three saves: after "on", 0 lines differ in all 47 pairs. Then T-7852's other eight saves: no line loses.
- `edit-work` typical, then big: no step above master's. A stop put back should be far below a stop added.
- T-7654's own cases (a train added and taken out) don't reach this code; its table should not move.

**Figures expected to change:** the 13 lines above, and the pairs that lose on live too. No load, save or single edit changes. No save format change.

## Overlap
- **T-7738 landing 2**: also in `world/history.rs`, other functions (`services_begin`, `services_after`, `settle_owed_step_at`). Either order.
- **T-7546 landing 1**: also `wasm/edits.rs`; here one new function. Either order.
- **T-7764 and T-7727** change `wasm/lines.rs`, T-7727 also `wasm/vias.rs`: land one at a time and rebase.

**Docs:** the first come paragraph of docs/track-and-service.md, one sentence. **Changelog:** "Taking a stop off a line and putting it back no longer costs the line trains."
**Goals:** none further away. No new refusal. The walk ends at the first entry that isn't this line's.
**Time:** 75 to 90 minutes, Claude Opus, plus review.

## Production files
- trainworld/sim/src/track/world.rs#Rates
- trainworld/sim/src/track/world/history.rs#back_to_row (new)#owed_worked
- trainworld/sim/src/track/wasm/edits.rs#row_back (new)
- trainworld/sim/src/track/wasm/crossovers.rs#commit_turnback_op
- trainworld/sim/src/track/wasm/lines.rs#add_stop_in#take_stop#toggle_stops
- trainworld/sim/src/track/wasm/vias.rs#drop_line_via
- trainworld/sim/src/track/wasm/t1071_tests.rs#t7517_a_line_rerouted_onto_full_track_takes_nothing
- trainworld/docs/track-and-service.md (one sentence)
