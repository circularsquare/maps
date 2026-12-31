# T-8498: a stop added past the last one extends the line

**Track lead, 12-30 night: no objection to the cause, the measure or the three searches. One thing is missing, one is settled, and the rows are worded below. Where the text further down says otherwise, this counts.**
Run on her save with master's WASM, from the planner's own start (`artifacts/trainworld/scratch/track-lead/t8498/` `end.mjs`, `after.mjs`), Exact stops, automatic crossovers on.

**1. Missing: once trains go on past such an end, its arrow counts again.** An end made by the arrow to town is stored as "trains arrive on their way out, on the other track". Add the next station and master keeps that, so the stop is on the way out, on the wrong track, and trains don't stop there on the way back:

| Clicks | Fulin is served | Round trip |
|---|---|---|
| Fulin's arrow to town, then Faculty | on the way out, over the other track | 2,550 s |
| what those arrows say: Fulin on the way back | on the way back | 2,373 s |
| both Fulin arrows, then Faculty | twice on the way out, never on the way back | 2,595 s |
| what those arrows say: one each way | once each way | 2,419 s |

Clicking both arrows of each station while building outwards is the natural way to do it, so without this the plan makes a new kind of the order she calls silly, and quietly, as the line runs.
**So: in every place that puts the new stop past an end whose platform's track runs against arriving trains (`against_places`), that end becomes the stop of its track's own direction, same platform.** Both its places next to the new stop are then
measured or priced like any other, and the way back wins by itself. The platform the player picked doesn't change (R48), and the arrow is the one they clicked. It also covers an end that got there from a normal line with Exact switched on later.

**2. The same when the last stop is taken off.** What is left at the end may be a stop with its arrow to town (row 21: both Fulin stops, line stopped). It is the same question, so it gets the same one extra search: that stop with trains arriving on their way out. Both Fulin
arrows as the last stop do run on master where a crossover is before the station (`after.mjs` D). One place behind all stop edits, not one for adding and one for taking off. If taking off needs more than about 20 lines of its own, leave it out and say so.

**3. Settled: step 1. Store a plain picked stop: arriving side, clicked platform, no list.** That end runs today with Exact stops (run). A list of one can't be stored on master: `RunStop::pick` ends in `drop_list_of_one`. The refusal in the planner's try is `plan_click`'s `wrong_way` check on the click,
not the route. The sign then shows on the clicked platform by itself. **T-8371 L1**, which comes after, turns this one place into its sign (a list of one), so trains keep turning there when track is laid further on.

**4. An arrow keeps its meaning where trains can do what it says.** Track past the station with a place to turn: trains run past, turn, and stop on the way back. That route is found first, so the second try never comes up. Right as planned, and it is what T-8371 L2 builds on.

**5. One row, not two.** The table is over its 120 (GOALS Track 8; 123 now, 118 once T-6334's are out), so this adds one and no more. In place of the two in section 6, kind "rule", new text, to Anita before landing:
- "With no route, a new stop goes where it adds the least track in its platform's direction; past the last stop, trains turn on its platform."

**6. Tests**, more rows in the new scene: D's arrow to town and then E past it: D is on the way back, once. Both arrows of D and then E: D once each way. E off again: the line runs as before E. Each with its stop order written out, and the hover's answer the same as the click's.

**7. Neon's check (`T-8498-check.md`, fail), answered:**
- **Step 1's way out goes** ("use the platform on the arriving side"): it would swap the platform the player clicked. If the clicked one can't route turned round either, the stop stays as clicked and the line is stopped, as today.
- **Three searches is the count for the whole click, the commit included.** On a stopped line `plan_click` doesn't fall from `stop_pick` into `best_or_nearest`, and an order known to have no route goes straight to `commit_unrouted`, as `add_stop_with` does. `unpassed_one_way_places` isn't tried on a stopped line: its places are among the measured ones.
- **The turned-round stop is asked `cut_off_step` first**, so a station that is cut off still costs no search. The two `(0, 0)` counts in `stop_edit_tests.rs` stay as they are, about line 444 too: no loosening.
- **Walks:** a pair of stops is walked only if joined, else straight metres; the walk stops when it has reached its stops. A stopped line on the big save goes into `edit-work.mjs`'s report by hand: how many pieces one hover walks.
- **Not `StopPlaces::cut_off`** for "no search yet": it means something else and trips `Bound::Check`. A flag of its own.
- **Balloons:** the stem's end is an end and may be turned round. A stopped Exact loop on two laps keeps the places it has today.
- **Approved:** `click_out_of_reach`, the bypass the other way (`way = 1`), from `["A P B", "B A"]` to `["A B", "B P A"]`: the stop is now on the way its arrow points. Any other changed order is still a stop and a question.
- The new tests are listed under the new row.

Order as planned: T-8460, T-8497, this, then T-8371 L1.

2026-12-30. Nothing built, no game, no test run. Marks: **[R]** read in code, **[C]** counted or replayed on her save, **[G]** guess.
Evidence: `trainsworld-macau-2-day-2.save`, `trainsworld-diagnostics (76).json`, both pictures. The save was opened once in memory with master's own WASM (7795b2793), nothing written.
I set Line 2 (id 3) back to its order of 1015 s and made her 23 platform clicks again through `platform_stop`, with her two crossover edits. **The stop list matches her log before every click, and the end order is the
save's, stop for stop [C].** So the cause is certain. One difference: the replay starts with the crossover at Faculty 2nd Lane already there, hers was laid later.

Hers, 12-30: "it assumes i want to keep stop 11 as the terminus of the line. which is a bit silly. and it breaks the line cuz theres no way to reach the new stop". And: "theres a lot of very silly orderings going on here".

## 1. Cause

**The line was on Exact stops, and it was stopped. When no place in the list gives a route, the game takes the place that adds the least STRAIGHT-LINE distance. It doesn't look at the track, nor at which way the clicked platform faces.**

- `sim/src/track/wasm/platforms.rs:1175` `nearest_runs`: sum of `passage_m` (straight metres) over both runs. Every stop click with no route ends there [R]: station (`stop_places.rs:443`), platform (`platforms.rs:1624`, through
  `best_or_nearest` and `nearest_cut_off`), shift-click (`lines.rs:1129`), Add a stop after on Exact (`platforms.rs:602`).
- A running line is different: every place is priced as a full round trip and the quickest wins (`slot_price.rs` `choose_slots`). Clicks 14 to 18 below, on the running line, all went in the right place [C].

**Two faults follow each other:**
1. **The line first stops because of the arrow she clicked.** At Faculty 2nd Lane she clicked the platform whose arrow points back to town. Exact stores platform and direction, so trains must arrive facing town. The track ends 47 m
   past the station, so none can. The stop did become the last one, but the line stopped. The other arrow runs at once [C].
2. **On the stopped line every next click is placed by straight line.** Both directions of one station are the same point, so the second lands beside the first (adds 0 m) even when that is the wrong way. That builds the zigzag.

**Her picture (the 9 before 10 and 11), click 10.** Clicked: Faculty 2nd Lane, arrow away from town. Straight line, South Taipa > Faculty > Fulin adds about 2,020 m, past Fulin about 2,190 to 2,300 m, because the track bends at Fulin.
Along the track all of these add the same. It isn't a tie, nor a turn at Fulin Rd. The double visit matters only because clicks 4 to 8 had already put both South Taipa stops before both Fulin stops.

### Each click [C]
Down = away from town, up = towards town. Order shown from North Taipa outwards; "|" is the last stop, after it the way back.

| # | s | Click | Went | Should be | Why |
|---|---|---|---|---|---|
| 1, 3 | 1015, 1018 | Faculty up | new last stop, line stops | new last stop, trains turn on that platform | fault 1 |
| 2 | 1016 | Faculty up, off | as before, runs | same | |
| 4 | 1020 | Fulin up | before Fulin down, way out | first stop on the way back | fault 2 (0 m against 280 m) |
| 5, 6 | 1026 | South Taipa up, off and on | before South Taipa down, way out | on the way back, as it was | fault 2 |
| 7, 8 | 1028 | South Taipa down, off and on | before South Taipa up | right for itself | |
| 9 | 1031 | Faculty up, off | Fulin is last, stopped | same | order from 4 to 6 |
| 10 | 1031 | Faculty down | between South Taipa up and Fulin up (**picture 1**) | past Fulin, new last stop | fault 2 |
| 11, 12 | 1100 | Fulin down, off and on | South Taipa down, Fulin down, South Taipa up, Faculty down | Fulin next to Faculty | only place that ran in that order; line runs, with a zigzag |
| 13, 14 | 1107 | Faculty down, off and on | as before | same | |
| 15 to 18 | 1110 | Fulin up and South Taipa up, off and on | the way back, right | same | running line: order is now perfect |
| 21 | 1126 | Faculty down, off | stops: both Fulin stops at the end | same | nothing for trains to turn at between them |
| 22, 23 | 1127 | Fulin down, Fulin up, off | South Taipa down and up left | same | |
| 24 | 1128 | Fulin up | between North Taipa and South Taipa down, as the last stop | past South Taipa, new last stop | fault 2, then 1 |
| 25 | 1129 | Fulin down | before Fulin up (**picture 2**: 7, 8, then South Taipa 9, 10) | with Fulin up | follows from 24 |

19 and 20 are the crossover edits on leaving Edit stops. The track gap sign in picture 2 is not a gap: the track is joined all the way from town to Faculty [C]. It marks a hop no train can make in that order (`route_faults` reason 6).

A normal line: a click on the station extends past Fulin and runs [C]. The same platform click sent to a normal line goes in before Fulin and stops it [C]; the game doesn't offer that button there [R], but shares the code.

## 2. The rule

**A new stop goes where the round trip is quickest; where none is known, where it adds the least track with trains passing it the way it faces; and past the last stop it is the new last stop, whichever arrow was clicked.**

So, in one function in place of `nearest_runs`' straight line:
- **Least track.** Each place is measured as (hops the wrong way, metres of track). A hop is the wrong way when its shortest track arrives at the stop's other side, or leaves a stop that isn't an end back the way the train came.
  Two stops with no track between them count straight metres, as today. Level: the ends farthest apart, then the ends as they are (today's rule for Exact, now for every line).
- **At a new last stop, either arrow means "trains turn here".** If the best place makes the stop an end and no route is found, the same place is tried with trains arriving by the side the track comes in, on the clicked platform.
  Stored as an end with a list of that one platform (`RunStop::pick`), as a Terminal's sign does.

Checked with a small script using rounded track lengths (section 5), not in the game: 1, 4, 6, 10 and 24 get the place in the "should" column; 8 stays as it went. Click 10 is level with the place it got today, and the third test (ends farthest apart) decides it.

### How many places are searched
A failed search on her stopped line costs 46 to 147 ms (notes/diag-slow-stop-clicks-2026-12-30.md). Track metres come first, a full route only for the winners.

| Line, for one hover, and the same for one click | Today | With the rule |
|---|---|---|
| Runs, and some place runs | every place not ruled out by its floor | **the same, no extra work** |
| Runs, station cut off (`cut_off`: her click 1) | 0 | at most 1: the other arrival side |
| Runs, no place runs | every place | every place, then at most 1 |
| **Stopped** | every place: up to 21 on her line with 17 stops, each with a crossover plan too, 104 or more at 53 stops [R, from `Ring::insertions`] | **at most 3**, in this order: the least-track place, one level with it, the first with the other arrival side |

The commit's own route and crossover plan come on top, as today. A click after its finished hover reuses the answer where it does today (station clicks, `StopMemo.pick`). Metres: one walk over joined track from the new station to
the line's stops, and one short walk per hop, done once per click. No walk where a place runs.

**What a stopped line loses:** a place further down the list that would run is no longer found (click 12 is one: it ran only with a zigzag). The same trade as T-8460, where she said "put it between the nearest two stops".
On a running line nothing is lost: a click never stops it if any place runs.

## 3. Cases

- **Both ends:** same measure, no preferred end. **Track past the end:** the end always wins, since going there and back between two stops is as long and faces wrong.
- **No track to the station yet:** straight metres, as today. In her layout that already extends the line.
- **Loops:** no end to pass; a lap's places are measured the same way. **End loops:** `grow_stem` is one of the places already.
- **One-way stops:** a normal line's end is counted on both runs and a middle one-way stop on one, so today the middle looks half as long. Wrong-way hops come first, which settles it.
- **Last stop on two platforms (Exact):** up and down at Fulin are two stops, and the new one goes past the one trains turn at.
- **Already stopped line:** the order it has is never re-sorted (R48). Her line in this save stays as it is until she takes stops off.
- **Both arrows at a last stop** with nothing to turn at between them still stops the line. Signs for that are T-8371's.
- **Hover:** hover and click share `plan_click` and `best_runs`, so both change together. No app change.
- **Waypoints: no change here.** A waypoint can't be a last stop, so it has no "past the end". On a running line it is priced; on a stopped one T-8460 picks the nearest two stops, in her words. The bound here follows T-8460's: nearest first,
  then one level with it. Left different: T-8460 measures straight. It could only matter where track doubles back. I would leave it until someone hits it.

## 4. Steps

1. **Prove the end first.** Test: her click 1. An end with a list of the one platform whose track runs against arriving trains must route on an Exact line (R24 says it takes either side) [G: read, not tried; a plain pinned stop there is refused today, r=1 `OneWayReach` [C]].
   If it can't route, use the platform on the arriving side, and say so in the report.
2. `net/aims.rs`: `least_hop_m` gets a form that walks once from one station to many, and gives the side each path leaves and arrives by (`order_table.rs` `heading` has that reading). Ask `joined_any` first, so an unjoined station floods nothing.
3. `wasm/platforms.rs` `nearest_runs` becomes the measure, each pair of stops once. Remove its `if line.exact` branch.
4. The other arrival side, in one place behind `best_or_nearest`, `nearest_cut_off` and `stop_pick`.
5. Stopped lines (`net.line_broken[id]`, as T-8460): measure, then search at most the first and one level with it. Station clicks fill their places in without a search first (`StopPlaces::fill` with `cut_off` set does this), then fill the picked ones with one.
6. Docs, tests, changelog.

About 120 lines of Rust and 100 of tests [G]. Budget row: **Edit speed** (`edit-work.mjs` typical, then big: running lines' edits must do the same work). No save change, no new string.
Builder: Opus. The end stop's stored form and the wrong-way count are easy to get quietly wrong.

## Production files
- `trainworld/sim/src/track/wasm/platforms.rs#nearest_runs`
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click`
- `trainworld/sim/src/track/wasm/stop_places.rs#best_or_nearest`
- `trainworld/sim/src/track/wasm/stop_places.rs#nearest_cut_off`
- `trainworld/sim/src/track/wasm/stop_places.rs#stop_pick`
- `trainworld/sim/src/track/wasm/lines.rs#one_way_stop`
- `trainworld/sim/src/track/net/aims.rs#least_hop_m`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`
- `trainworld/changelog/next.json`

## 5. Tests

Track laid as the game does (`add_route`, `add_station_as`, `construct_all`, Auto-build crossovers on). One new scene in `exact_tests.rs`, her corner: double tram track with four stations A, B, C, D; C round a bend from B, D round another bend from C, so D is
nearer to B in a straight line than along the track; track ends 50 m past D. Line A, B, C on Exact stops.
1. **Her click 1:** D's arrow towards town. The line runs, D is the last stop, on the clicked platform. Off again: as before.
2. **Her picture:** the line stopped with both B stops before both C stops. D's arrow away from town: D is past C, not between.
3. **Clicks 4 and 6:** stopped line, last stop D. C up goes right after D; B up between C up and A.
4. **Counts** (`take_search_counts`): each hover and click on the stopped line at most 3 searches and 3 crossover plans before the commit. The same click on the running line: same counts as master.
5. **Hover = click** for 1 to 3 (`platform_reach_at`, then `platform_stop`).
6. Other end (A's side), an Exact loop on two laps, an end loop, a one-way stop by shift-click, a station with no track, one click each: into tests that exist where they have the scene.

Keep as they are: `t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way`, `t7165_opposite_side_of_chosen_end_adds` with `broken_line_adds_beside_interior_pick`, `t7864_a_click_changes_one_stop`, `t7618_*`, `t7198_*`.
**May change, stop and ask with old and new:** the orders `click_out_of_reach` expects in `stop_edit_tests.rs`, picked by straight line today, and its "no route searched" (0 becomes at most 1 for the other side).

By hand after the build: her save, Line 2, all four Fulin and South Taipa stops off, then Fulin and Faculty clicked in any arrow. Scripts of this diagnosis: `probe.mjs`, `p4.mjs` to `p9.mjs` in `artifacts/trainworld/scratch/t8498/` (p6 replays her clicks, p9 the measure). Delete the folder when this lands.

## 6. Docs, wiki, changelog

- `track-rules.md`: D4 keeps its words. It owns this and says nothing about a line with no route. Two new rows beside it, next free numbers, both kind "rule":
  - "Where no place lets the line run, a new stop goes where it adds the least track, on the way it faces."
  - "A platform clicked past a line's last stop becomes the new last stop, whichever way its arrow points."
- `track-and-service.md`: "Platform stops" (about line 1998, "neither reaching it, the stop is added and the line is broken") and "Exact stops" (about 2041 to 2046): the measure, the other side, the bound on stopped lines. `ui-building.md` "Platforms at a line's end": one sentence for the second row.
- Wiki: none. No page says where a clicked stop goes (grepped).
- Changelog, area track, a fix: "with exact stops, clicking a platform past the last stop makes it the new last stop, whichever arrow you click"; "a stop added to a line that isn't running goes where the track passes it, not to the nearest station in a straight line".

## 7. Decisions checked, and order

DECISIONS.md has nothing against this. T-7618 and T-7726 stand: a click is never refused for having no route. R48 and R67 stand: one click, one stop; a picked stop stays. R113 (off and straight back on) doesn't cover stopped lines or single
platforms on Exact today (`put_back.rs`, `then.path.is_empty()`) [R]; with this rule clicks 5 and 6 come back right by themselves, so it is left alone.

- **T-8460: first.** No shared code; same rule for a stopped line, and its docs paragraphs are next to these.
- **T-8497: first**, same file (`platforms.rs`). Its signs on Exact show the new last stop.
- **T-8371: after this.** Its L1 makes a last stop's sign a list of its own platform; step 1 stores the same form. Tell its builder.
- **T-8495: any order.** App only; shares docs and changelog.
- The slow clicks have their own diagnosis. Step 5 takes the stopped line's searches, its second and smaller part.
