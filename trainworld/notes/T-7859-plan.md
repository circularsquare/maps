# T-7859 plan: a stop put back gives the line back what it had

**After the second check (notes/T-7859-check.md, PASS WITH FIXES); these win over the text below:**
- The match has a direction: `take_stop` matches only when the station is a stop now and is not one in the inverse, `add_stop_in` the other way round, `toggle_stops` the exact flips, `drop_line_via` exactly the vias without that one.
- Owed work: match only `OwedFrom::Click { first }` or `OwedFrom::Redo { first, .. }` with `later == 0` and `first + 1 == self.undo.len()`, so an owed undo never matches.
- The put-back step is checked but never mends (`allow_mend = false`), like the hover and an undo: a line that is broken now and was running before the first click comes back by the inverse alone, never routed afresh (notes/T-7859-read-undo.md). Hover, click and undo of the click then agree.
- `lines.rs#stop_passed` (the passed station button in the line and group panels) calls `row_back` too: a stop taken off in the panel and put back there is the same player act.
- Two checks click the same stop twice and would now measure the put-back: `next-stop-rows` in edit-steps.mjs and the `leftReads.click` branch of incremental-state-rows.mjs. Make one harmless edit in between, or use another stop, so they measure what they did; edit-work then compares like with like on master and tree.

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
Revised 2026-12-25 after notes/T-7859-check1.md, for the code of tree t7764. By reading; nothing new was run.

**Rule: a stop clicked off and then on again, or on and then off again, with nothing in between, takes the line back to how it was, by the first click's own inverse.** Route, platforms, crossovers and every line's rates come back as an undo brings them, as a new step on the undo history. Two clicks sent together already cancel (`toggle_stops`).

Stop off, then undo, puts every line back exactly, with its route, in 47 of 47 pairs on the three saves (`inv.mjs`). That covers all 13 lines, and those that lose on live too. **Not shown yet:** the new step is checked as an edit (point 3), an undo isn't. The builder's first replay shows whether that changes a route.

1. **Match: `world/history.rs`, new `click_undone(id, change) -> Option<Op>`**, reads only. It looks at the newest undo entry and gives its inverse where all of these hold:
   - It is no `again` entry. Passing one is not safe: `step` takes those back first and makes them again after, and other lines' edits can be among them.
   - Its rates are known, or the entry is the only click of the owed run (`later` 0), whose rates `pay_owed` writes. A later click of a run settles as today: only the run's first entry gets them.
   - Its inverse sets line `id`, and the line it gives (the **last** record of `id` in the batch) isn't broken. Against the line now, either the same stops but for exactly the clicked stations, or the same stops and waypoints but for the one taken out. Any other line in it keeps its stops.
   - It makes or removes no station, and no piece that isn't a crossover (halves of a split come with one). So track the player drew is never taken back with a stop.
2. **Click: `wasm/edits.rs`, new `row_back(id, change) -> bool`**. No match: false, having paid nothing and changed nothing, so a normal click rejoins the owed run as today. On a match, `crossover_offer = None`, then:
   - **hover** (`dry`): `dry_commit(inverse)`, only where the trial has tried nothing yet. If refused, set `tried` back to false so what follows runs as it would in the click.
   - **several edits of one action** (`join`): no match, as those become `again` entries.
   - **click**: `pay_owed`, then `unrefused(|a| a.commit(inverse, mode))`, as `run_answered` commits an edit that goes the whole way: trains bought whatever the cash, never refused for money. `mode` is `EditMode::free(false)` with a new history kind, `PutBack`.
3. **Commit: `HistoryMode::PutBack`** in `commit_edit`: as `Recorded`, but `commit_recorded` gets the newest entry's rates as `back`. Today `commit_recorded` skips the checks whenever it has a `back`. That becomes an argument of its own: checked here, not in `restore`. **Hover and click then pass the same check (`apply_checked`, checked)**, and where one is refused both go on as an ordinary click. `row_back` returns false, with its issues cleared.
4. **Where it is called:**
   - `add_stop_in` (wasm/lines.rs): after the guard `!d.exact && tapped_stop(..).is_none()`, before the first `move_target`. A stop moved to its sister platform changes two stops and falls through. In t7764 a shift-click on a one-way station comes through here too, and should.
   - `take_stop`: after the bus and ferry guard, not for exact lines.
   - `toggle_stops`: after its guards, with the deduplicated `flips`, never the raw `stations`. A single station goes to `toggle_stop`.
   - `drop_line_via` (wasm/vias.rs): a waypoint just added and taken out again. A waypoint clicked back in is a new point, so it stays as today.

No new state is kept: no walk, no mark in `Rates`.

**What a player notices**
- The stop comes back on the platform it had. To make the game choose again they edit something else first.
- Other lines go back to what they ran before the first click: they give up only what that click gave them. In the cases followed that is speed, seldom a train.
- Time: about an undo's. If the first click's train work is still owed it is finished first, only on a match.

**Tried and dropped** (prototypes, `proto.patch`): giving back only the rates when the route is the same misses game-day-324's 100% cases, whose route differs. Counting room as before the first click, without the old route, still loses 48% on line 48 and 50% on line 55.

## Not covered
- **Two stops off, then both put back**: the first one back settles as today, and so does the second.
- **Any edit in between**, a load or construction: settles as today.
- **The second of several quick clicks** worked out together, taken back at once: settles as today.
- **Taking a stop off and leaving it off**: T-7877.
- Stops moved by dragging or in the line's list; shift-clicks on two-way stations.

## Tests
- **Extend `t7517_a_line_rerouted_onto_full_track_takes_nothing`** (wasm/t1071_tests.rs) with a third line that waits for room:
  1. Stop off and on: every line's rates, trains, route and platforms to the bit, one undo step more. Undo and redo of it.
  2. The same where the first click takes out a crossover; the hover's route equals the click's.
  3. **A platform pick made in between stays, and so does a waypoint added in between.** The stop goes back in as today.
  4. A station placed and stopped at in one action, then clicked off: the station stays.
  5. No cash: the click is not refused.
- **`t6972_accepted_click_after_hover_replays_its_op`** (wasm/stop_edit_tests.rs 544-593) tests that a click replays its hover's search, and does it by taking D off and clicking it on. That now restores D with no search, so three expectations would fail (outcome `Accepted`, a placed turnback recorded, fewer states than without the hover). **No expected result changes:** add one edit that touches no line after each of the two `take_stop` calls (`set_station_props(d, 400, "D1")`, the same on the twin), so D goes in by a search again.
- By a text search, three other tests click the same thing twice in a row (`t7163_stop_click_reports_new_reversal_tier`, `t7352_adding_removing_and_moving_a_stop_stay_on_built_track`, `t7352_waypoint_and_one_way_stop_keep_a_running_line_on_built_track`). By reading they still pass. Any other that changes: stop and ask.
- **Replay** copies of `pairs2.mjs` (without its `a.t7859?.(m)` calls) and `inv.mjs` on the three saves: after "on", 0 lines differ in all 47 pairs. Then T-7852's other eight saves: no line loses.
- `edit-work` typical, then big: no step above master's; a normal stop click the same.

**Figures expected to change:** the 13 lines above, and the pairs that lose on live too. No load, save or single edit changes. No save format change.

## Overlap
- **T-7764** (landing first) changes `wasm/lines.rs`: this is written for its code.
- **T-7738 landing 2**: also in `world/history.rs`, other functions (`services_begin`, `services_after`, `settle_owed_step_at`). Either order.
- **T-7546 landing 1**: also `wasm/edits.rs`; here one new function and one history kind. Either order.
- **T-7727** changes `wasm/lines.rs` and `wasm/vias.rs`: land one at a time and rebase.

**Docs:** the first come paragraph of docs/track-and-service.md, one sentence. **Changelog:** "Taking a stop off a line and putting it back no longer costs the line trains."
**Goals:** none further away; Track 6 holds, since nothing the player did in between is taken back. No new refusal.
**Time:** 60 to 75 minutes, Claude Opus, plus review.

**Added after the review (12-26, on master with a1fb7c35c):** a click never puts back an edit made before Auto-build crossovers was switched on or off; it goes in as an ordinary edit. t7618's test caught it.

## Production files
- trainworld/sim/src/track/world/history.rs#HistoryMode#commit_edit#commit_recorded#restore#click_undone (new)
- trainworld/sim/src/track/wasm/edits.rs#EditHistory#commit#row_back (new)
- trainworld/sim/src/track/wasm/lines.rs#add_stop_in#take_stop#toggle_stops#stop_passed
- trainworld/sim/src/track/wasm/vias.rs#drop_line_via
- trainworld/sim/src/track/wasm/t1071_tests.rs#t7517_a_line_rerouted_onto_full_track_takes_nothing
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6972_accepted_click_after_hover_replays_its_op
- trainworld/checks/lib/edit-steps.mjs#*
- trainworld/checks/incremental-state-rows.mjs#*
- trainworld/docs/track-and-service.md (one sentence)
