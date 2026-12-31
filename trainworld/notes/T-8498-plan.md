# T-8498: a stop added past the last one extends the line

**The words of the two rules (Anita, 12-30 22:35):** D4 as in section 6: yes. R48 worded clearer, yes too (22:4x): "Running an exact line pins all stops, and every click changes just one stop; past the last stop, trains turn at the platform you click, until you add another." It wins over the text in section 6; landing 2 brings it.

**Settled after the second check (12-30, T-8498-check2.md: PASS WITH FIXES):** no new unnamed test: the new cases extend tests R48 and D4 already list (`t7864_a_click_changes_one_stop`, `t5685_click_path_is_the_commit`; a balloon case goes in the listed balloon test), as helpers called from them. Two stops of one station next to each other: 0 m at a line's end, a wrong-way hop anywhere else. `only_clicked_changed` counting a stop turned round on the same one-way platform as unchanged is approved. The words of D4 are with Anita; **R48's gained five words after that (section 6)**.

**Settled mid-build (12-31, 01:30), landing 1:** (1) Part A's measure is (wrong-way hops, turned hops, metres of track). A turned hop is one into a new end that arrives at the stop's other side, where `turned_round` gives a stop: trains can turn there, so it ranks after every true wrong-way hop and before metres. This makes row 7 lengthen the stem, and click 8 stays where the table has it. All the "should" clicks of section 1 are replayed with it. (2) `t7618_a_bound_drops_no_winner`, "one-way legs": the new order stands only if the line runs in it and doesn't run on master in the old one, or if it runs in neither and the new one has fewer wrong-way hops. If the old order ran, this is a fault to mend, not an expected result to change. (3) A stop is turned round only if its route can be laid: otherwise it stays as clicked and the line is stopped, as section 2 B says. (4) 01:58: the one-way bypass, way 1, side 1 becomes `["A B P", "P B A"]` where the plan had `["A B", "B P A"]`: stopped in every order, fewer wrong-way hops wins, the walk keeps following the way tracks run. (5) On an end loop the two visits of the clicked station at the lap's ends are one stop for the one-stop check. (8) 03:45, two scenes in `gap_tests.rs`: `t6139_one_way_single_refusal_marks_track` and `t7736_the_joint_that_stops_a_line_is_marked` (row "healthy junction, stops on two tracks") now run, since the last stop is turned round and trains reach it against their track's way, which R73 allows. That is right. Each scene gets a station on the double that the line doesn't stop at, so that it still stops; the asserts on the mark stay.
(6) A place whose click would be refused never beats one that would be accepted: the first place in the key's order that isn't refused, or the first of all if every one is. (7) A station no track joins keeps the straight distance on a normal line; bypass way 2, side 0, goes as way 1 does.

**Settled after the third check (12-30, T-8498-check3.md: PASS WITH FIXES), all for landing 2:** (1) `turn_data` (route_search.rs) calls `settle_edit` before `close_way`, so `turn_offers` gets a settled line. (2) `left_out` and the duplicate-slot check compare settled runs. (3) The dead-end exception holds only where both neighbors of the old end leave it on the same side, so a through station on the way back is never taken for one. (4) Cases 7a-7c extend R67's listed test `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it`. D4's words land with landing 1; R48 stays as it is on master until landing 2, which brings its final 30 words.

**Widened, 12-30 late.** Hers: "we should generally like try to avoid having terminal stops in the middle of lines, which currently seem to be like, it's possible to enter this sort of state in many ways". That is point C, now one step for every stop edit and a landing of its own (landing 2). **Landings 1 and 2 go into the same release.**

Plan, third text, 2026-12-30. Neon's check (`T-8498-check.md`) and the track lead's answers are worked in, and this text replaces both. Three landings: **the first fixes her case alone.** No code changed, nothing built, no test or game run.
Marks: **[R]** read in code, **[C]** counted or replayed on her save, in memory with master's WASM (7795b2793), **[G]** guess.

Hers, 12-30: "it assumes i want to keep stop 11 as the terminus of the line. which is a bit silly. and it breaks the line cuz theres no way to reach the new stop". And: "theres a lot of very silly orderings going on here".

Evidence: `trainsworld-macau-2-day-2.save`, `trainsworld-diagnostics (76).json`, both pictures. Line 2 (id 3) set back to its order of 1015 s, then her 23 platform clicks and two crossover edits made again. **The stop list matches her log before every click and
the end order is the save's, stop for stop [C]**, so the cause is certain. One difference: the replay starts with the crossover at Faculty 2nd Lane already there, hers was laid later.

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

**A new stop goes where the round trip is quickest; where no route is found, where it adds the least track with trains passing it the way it faces; and past the last stop trains turn at the platform clicked, whichever way its arrow points.**

Three parts, each in one place:

**A. Least track, in place of straight metres (`nearest_runs`).** Each place is measured as (hops the wrong way, metres of track). A hop is the wrong way when its shortest track arrives at the stop's other side, leaves a stop that isn't an end back the way the train came, or isn't
found. A stop with no picked side (Auto) is never faced the wrong way. Level: the ends farthest apart, then the ends as they are (today's rule for Exact, now for every line).
With a rough script [C], clicks 1, 4, 6, 10 and 24 get the place in the "should" column and 8 stays. Click 10 is level with the place it got, and "ends farthest apart" decides it.

**B. The new last stop, turned round.** If the best place makes the stop an end, no route is found, and the clicked platform's track runs against arriving trains (`against_places`), the same place is tried with `RunStop::pinned(station, 1 - side, place)`: same platform, trains
arriving the way the track comes in. Such an end runs today with Exact stops, at Fulin Rd and at Faculty 2nd Lane [C, `end.mjs`]. No list: `RunStop::pick` and `put` both end in `drop_list_of_one` [R]. The refusal I met earlier was `plan_click`'s `wrong_way` check on the click, which this comes after.
**If that has no route either, the stop stays exactly as clicked and the line is stopped, as today. No other platform is ever taken** (R48, R67, goal Track 6).
An arrow keeps its meaning where trains can do what it says: with track and a place to turn past the station, that route is found first and B isn't asked.

**C. Only a line's two ends turn trains.** When an edit leaves a turning stop in the middle, it becomes an ordinary one:

- **What counts:** a picked stop on a platform whose track runs against arriving trains (`against_places`), at a station that was one of the line's ends before the edit and isn't now, or whose line is now a loop.
- **What it becomes:** the same platform, `1 - side`, on the line's other way. That is the way its arrow points. On a normal line its old place gets an automatic stop, so trains stop once each way. An automatic stop of the same station already there, as `past_end` adds, takes that place with Exact too.
- **Different from the brief, for a normal line:** the picked platform stays picked for the way its track runs, and only the other way is automatic. Goal Track 6 says "Anything you pick (a platform, ...) stays as you picked it through later edits". On a double the result is the same as all automatic; on four tracks her pick survives.
- **Left alone: lines the track itself makes turn in the middle** (12 of 1,520 in the lead's count, all normal lines). Those stops weren't ends before the edit. And if the shortest track from the old end to the stop now next to it leaves back the way trains came in (a station on a spur), the old end keeps turning
  trains: one short walk says so. No walk found: it is turned. No count exists for Exact lines or the way back.

| On her save [C, `after.mjs`, `ways.mjs`, `power.mjs`] | Master | With C |
|---|---|---|
| Normal, end on the other platform, then Faculty | one platform both ways, 2,597 s | one stop each way, 2,419 s |
| Exact, Fulin's arrow to town, then Faculty (platform or station click) | way out, over the other track, 2,550 s | way back, 2,373 s |
| Exact, both Fulin arrows, then Faculty; also with Exact switched off after | twice on the way out, 2,595 s | once each way, 2,419 s |

The times under "With C" are of the same stops clicked in the good order, not of code.

**Where: `settle_edit`, as the track lead says; it fits, with four repairs [R].** It already compares the edit with the line as stored (`unset_moved_kind`), and every pricing (`Placed::new`), every commit (`commit_order_with`) and `finish_line_edit` calls it. But:
1. `commit_line_in` asks `quickest_runs` first, and its hop table reads the old end's picked side. So `settle_edit` goes before it.
2. `nearest_runs` measures the places as they are and settles only for the duplicate check. It settles first, then measures.
3. `set_stops_data` calls `close_way`, which looks for a route both ways round before the edit is settled, and could make a new loop one-way for nothing. So it settles first.
4. `stop_pick` hands back the place unsettled, while its price and route are of the settled line. It hands back the settled one (`RouteMemo::data`), or the commit would search once more.

`autofill_in` (`keep_role`) already has this rule for automatic stops on normal lines: a stop that goes from end to middle forgets its platform. It leaves picked stops alone, which is the fault. That part stays.

### Every edit, and whether it passes C

| Edit | Can leave a turning stop in the middle | Passes |
|---|---|---|
| Station click, platform click, several stops at once | yes, seen | yes |
| Shift-click | yes, past an end (`one_way_slot` has end forms with Exact) | yes |
| Add a stop after | yes, after the last row | yes |
| Moving a stop in the list, or any new list (`set_stops`) | yes | yes |
| The game's own reorder (R77) | yes | yes, after repair 1 |
| Closing a loop, from its list or round the loop at the end (`turn_end`) | yes: a loop has no ends | yes, after repair 3 |
| Opening a loop | no: its stops weren't ends, and an end loop's stem end stays the end | yes |
| Taking a stop off, ending the line at a stop | no: ends only move inwards | yes |
| Waypoints | no: the stops stay | no, not needed |
| Removing a station | no: the next stop becomes the end | no, not needed |
| Removing or laying track, removing a platform | not by the edit. The stops stay; with Exact, the ends may be cut again where trains now turn (R110), and those are turns the track makes | no, left alone |
| Exact on or off | no: same stops, same ends. It keeps a bad order made before, so with C there is none to keep | no, not needed |
| Undo, redo, and a stop clicked off and straight back on (R113) | gives back exactly what was stored, turning ends too | no, right as it is |
| Loading an old save | gives back what was stored: `settle_auto` there fills in platforms and changes no picked side. A bad order from before stays until that stop is taken off or the station is an end again (R48) | no, right as it is |

**T-8476's leftover isn't one of these [R].** There a route runs 17 km against its track because no turn is nearer; no stop is stored as turning in the middle. C doesn't change it. T-8476 and T-8487 own it.

`turned_round` is one function on a stop (None unless picked on a platform whose track runs one way), used by B and C.

### Walks over track

Counted by reading, for the big save's line 29 (53 stops; with Exact stops a ring of 104 stops and 104 gaps):

| | Walks for one click or hover |
|---|---|
| Every pair of neighbouring stops, and the new station to every stop | 52 + 53 = 105, growing with the line |
| **As planned** | **at most 26, on a line of any length** |

- First `joined_any(station, stops)`, one walk, over at the first stop it reaches. Not joined: straight metres exactly as today, no further walk.
- Joined: only the **8 pairs of neighbouring stops nearest in a straight line** (today's measure) and the ends can win. That is at most 8 walks between neighbours and 18 from the station (16 stops and 2 ends). Every other hop is the same in all places, so it cancels out.
- Each walk is `least_hop_m` as it is, with **limit = 2 x straight + 2 km** [G; the 2 km is `HOP_EXTRA_M`]. It never looks at track outside that, so a gap in the line can't make it flood the network. Not found within it: straight metres, and one wrong-way hop.
- The path it returns gives both sides (`order_table.rs` `heading`). So `aims.rs` doesn't change.
- Pieces per walk are not counted. The builder counts them once on line 29, stopped in memory as T-8460 did, and puts the number in the report.
- What it can miss: a line so roundabout that the right gap isn't among the 8 nearest in a straight line. Then the stop goes to the best of those 8.

### Searches

A search is one route over existing track and the crossover plan that goes with it: 46 to 147 ms failed on her stopped line (`diag-slow-stop-clicks-2026-12-30.md`).

| Line, one hover or one click | Master | Landings 1 and 2 | Landing 3 |
|---|---|---|---|
| Runs, and some place runs | every place its floor doesn't rule out | same | same |
| Runs, station cut off (her click 1) | 0 | at most 1 (B) | same |
| Runs, no place runs | every place | and at most 1 (B) | same |
| **Stopped** | every place: up to 21 on her line, 104 or more at 53 stops [R] | and at most 1 (B) | **at most 3**: the least-track place, one level with it, then B |

**C adds no search**, on the 53-stop line or any other: it changes what a place is, not how many there are. It costs at most 2 short walks per old end (the two stops it can be next to), only in an edit that moves an end trains turn at that way. All other edits: two comparisons.
Before and after an old end that is turned back are then the same place, so one of the two is dropped.

The commit: with a route it is the ordinary one, as on any running line (the same call as T-8460's of 14:44), and a click after its finished hover reuses that. **Without a route it does no search in landing 3**; today it searches once more [R].

The paths that could break the 3 on a stopped line, each checked [R]:
- **`plan_click`, normal line.** It asks `stop_pick`, then `best_or_nearest` over `everywhere`: two rounds. On a stopped line it goes straight to one round over `everywhere`.
- **Filling places in** (`StopPlaces::fill`) is a search too. On a stopped line it fills with `search = false`, by a **flag of its own**. `StopPlaces::cut_off` stays for lines that are cut off, or `Bound::Check` trips. The picked place is priced as filled, not filled again. If a stop then goes missing on one way, stop and ask: don't add a search.
- **`put_stop` with no route.** `more: bool` means both "not priced yet" (a moved stop, a stand-in) and "no route". It becomes three cases, and "no route" goes to `finish_line_edit(.., Err(NoRoute))`, as `add_stop_with` already does. That keeps its refusals and ends in `commit_unrouted`.
- **`unpassed_one_way_places`.** With no stored route it returns nothing and searches nothing (`order_table.rs:692`), so Neon's point doesn't cost anything today. On a stopped line it is skipped by name, so it stays so.
- **B behind `cut_off_step`.** The turned stop is asked `cut_off_step` first. Cut off too: no search.

**What a stopped line loses in landing 3:** a place further down the list that would run isn't found (click 12 was one: it ran only with a zigzag). Same trade as T-8460, "put it between the nearest two stops". A running line loses nothing.

## 3. Cases

- **Both ends:** same measure, no preferred end. **No track to the station yet:** straight metres, as today.
- **End loop (balloon), the stem's end:** `grow_stem` puts the new stop at the start and end of the lap. That is an end: it may be left either way (A), turned round (B, both copies), and the old stem end is turned back (C).
- **Loop, Exact, stopped:** no end, so no B or C. A platform click has every gap of each lap among its places, so it is measured right. A click on the whole station has only one pairing of the two laps' gaps (`StopPlaces::all`) and keeps that: the stop can be off by a hop in one lap. Left so; nobody has hit it.
- **Station click past an end (`past_end`):** it also stops at the old end on the way back, at any platform. If C turns the old end, that is the way back's stop and the free one goes on the way out.
- **A loop closed at a turning end, Exact:** the stop goes to the lap that runs its arrow's way. If it is the lap's first stop, which both laps need, the other lap gets a stop at any platform there.
- **One-way stops:** a normal line's end is counted on both runs and a middle one-way stop on one, so today the middle looks half as long. Wrong-way hops come first, which settles it.
- **Taking the last stop off** can leave an end with its arrow to town (row 21). Same question, so B once, in landing 3. If it needs more than about 20 lines of its own, leave it out and say so.
- **Already stopped line:** its order is never re-sorted (R48). Her line in this save stays as it is until she takes stops off.
- **Both arrows at a last stop** with nothing to turn at between them still stops the line. Signs for that are T-8371's.
- **Hover** shares `plan_click` and `best_runs`, so both change together. No app change.
- **T-8497:** with Exact stops every last stop has turn back signs, so her click shows as a sign on the platform she clicked. Without Exact stops or a Terminal it is a plain dot; the game offers no single platform at a station the line doesn't stop at, so B doesn't come up there.
- **Waypoints: no change.** One can't be a last stop. On a stopped line T-8460 puts it between the nearest two stops, in her words, by straight metres. Left different until someone hits it.

## 4. Steps

**Landing 1: her case.** About 90 lines of Rust, 70 of tests [G].
1. Test first: her click 1 (section 5, 1). `turned_round`, and B behind `best_or_nearest` and `nearest_cut_off`, after the best place is known. `cut_off_step` before the search.
2. A in `nearest_runs`: its callers don't change. Remove its `if line.exact` branch.
3. Docs, changelog, D4 and R48.

It should give the "should be" column of section 1 (checked by script for 1, 4, 6, 8, 10 and 24, not in a build). A click on a stopped line is as slow as today, plus at most one search.
**It makes ends of the kind C is about more common**, so until landing 2 a stop past such an end gives the 2,550 s line. It runs, but quietly wrong: that is why both go into one release.

**Landing 2: no turning stop in the middle (C).** Right after, about 75 lines of Rust, 70 of tests [G]. With C inside it landing 1 would be about 165, not 110.
4. C in `settle_edit`, and the four repairs. The ring's part (the stop moves to the line's other way) is a `RingEdit`, so waypoints and pick up settings follow.
5. `only_clicked_changed` counts a stop turned round on the same platform as unchanged (approved).

**Landing 3: a stopped line answers quickly.** About 85 lines of Rust, 50 of tests [G].
6. The cap on a stopped line (`net.line_broken[id]`, as T-8460) and the paths listed under "Searches".
7. B after taking the last stop off.

Whole: about 250 lines of Rust. Builder: Opus for all three. The wrong-way count and C are easy to get quietly wrong.
Checks: `agent_cargo.py test --full`, `agent_cargo.py wasm`, `edit-work.mjs <tree> --saves typical`, then `--saves big` (running lines must do the same work), `gates.mjs`. No save change, no new string in the game.

## Production files
- `trainworld/sim/src/track/runs.rs#pinned`
- `trainworld/sim/src/track/ring.rs#RingEdit`
- `trainworld/sim/src/track/wasm/platforms.rs#settle_edit`
- `trainworld/sim/src/track/wasm/platforms.rs#commit_line_in`
- `trainworld/sim/src/track/wasm/lines.rs#set_stops_data`
- `trainworld/sim/src/track/wasm/platforms.rs#nearest_runs`
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click`
- `trainworld/sim/src/track/wasm/platforms.rs#platform_stop_in`
- `trainworld/sim/src/track/wasm/platforms.rs#commit_order_with`
- `trainworld/sim/src/track/wasm/stop_places.rs#best_or_nearest`
- `trainworld/sim/src/track/wasm/stop_places.rs#nearest_cut_off`
- `trainworld/sim/src/track/wasm/stop_places.rs#fill`
- `trainworld/sim/src/track/wasm/stop_places.rs#stop_pick`
- `trainworld/sim/src/track/wasm/stop_places.rs#put_stop`
- `trainworld/sim/src/track/wasm/stop_places.rs#add_stop_with`
- `trainworld/sim/src/track/wasm/exact_tests.rs`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`
- `trainworld/changelog/next.json`

## 5. Tests

Track laid as the game does (`add_route`, `add_station_as`, `construct_all`, Auto-build crossovers on). One new scene in `exact_tests.rs`, her corner: double tram track with stations A, B, C, D and E; C round a bend from B, D round another bend from C, so D is nearer to B in a straight line than along the
track; the track first ends 50 m past D. Line A, B, C on Exact stops. Each row has its stop order written out, and the hover's answer equal to the click's.

| | Landing | Click | Expected | Listed under |
|---|---|---|---|---|
| 1 | 1 | **Her click 1:** D's arrow to town | runs, D last, on the clicked platform; off again: as before | R48 |
| 2 | 1 | **Her picture:** stopped, both B stops before both C stops; D's arrow away from town | D past C, not between | D4 |
| 3 | 1 | **Clicks 4 and 6:** stopped, D last; C to town, then B to town | right after D; between C and A on the way back | D4 |
| 4 | 2 | D to town, then track and E past it, by platform and by station click | D once, on the way back | R48 |
| 5 | 2 | both arrows of D, then E, then Exact off | D once each way, both before and after | R48 |
| 6 | 1 | D where neither side has a route | stopped, D as clicked, platform and side | R48 |
| 7 | 1 | An end loop's stem lengthened by the arrow to town | runs, on the clicked platform (in the balloon test already listed) | R48 |
| 7a | 2 | Normal line, D's end moved to the other platform, then E | D once each way, the picked platform on the way back | R67 |
| 7b | 2 | The same, E put past D by the list (`set_stops`); then undo | as 7a; undo gives the turning end back | R67 |
| 7c | 2 | The same end, then the line closed into a circle | runs both ways round | R67 |
| 7d | 2 | An end at a station on a spur, a double that ends there, then a stop back on the main line | it keeps turning trains, and the line runs | R48 |
| 8 | 3 | Every click of 2 and 3, Exact and normal, by `take_search_counts` | at most 3 searches and 3 crossover plans; no more for the commit where none runs | D4 |
| 9 | 3 | E off again after 4 | the line runs as before E | R48 |

**Stay as they are:** both `(0, 0)` counts in `stop_edit_tests.rs`, in `click_out_of_reach` and at **`:444`**. There the whole station is cut off, so the turned stop is too, and those clicks name no platform (255), so B isn't asked [R]. Also `t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way`,
`t7165_opposite_side_of_chosen_end_adds` with `broken_line_adds_beside_interior_pick`, `t7618_*`, `t7198_*`, and the order `["A B", "B P A"]` of a station that isn't joined.

**Expected result changed, approved:** `click_out_of_reach` on the bypass with `way = 1`: `["A P B", "B A"]` becomes `["A B", "B P A"]`. The stop is on the way the clicked arrow points. `way = 2` stays.

**Approved:** the test helper `only_clicked_changed` (`exact_tests.rs:1539`) counts a stop as unchanged when it is `turned_round` of the old one. It allows only the same platform on a one-way track.

Any other changed order is a stop and a question.

By hand after landing 2: her save, Line 2, all four Fulin and South Taipa stops off, then Fulin and Faculty clicked in any arrow. The scripts are in `artifacts/trainworld/scratch/t8498/` and `artifacts/trainworld/scratch/track-lead/t8498/`; delete both when landing 3 is in.

## 6. Docs, wiki, changelog

- **`track-rules.md`: no new row**, the table is over its 120 (goal Track 8). Two rows that own this get longer. Rule text, so to Anita before landing:
  - **D4**, old: "Clicking a station adds it where the round trip is quickest; adding one after a station or waypoint puts it right after that station or waypoint."
    New (29 words): "Clicking a station adds it where the round trip is quickest (with no route, where it adds least track); adding one after a station or waypoint puts it next."
  - **R48**, old: "Running an exact line pins all stops, and every click changes just one stop."
    New (30 words, the limit): "Running an exact line pins all stops, and every click changes just one stop; past the last stop, trains turn at the platform you click until the line goes on."
    The text already with Anita lacks "until the line goes on". With C it would be untrue: once a stop is added past it, trains no longer turn there, and the old last stop changes though she clicked another. The five words say both. One sentence, one condition.
  - **D4 stays true as sent**: C doesn't change where the clicked stop goes.
  - Normal lines need no words for C: R24 and R67 hold as they are.
  - The facing part of A needs no words: R24 already says a train stops only at a platform serving the direction it arrives on. R67 and R93 stay word for word. T-6334's proposal rewords D4 too: whichever lands second takes the other's words in.
- `track-and-service.md`: "Platform stops" (about 1998, "neither reaching it, the stop is added and the line is broken") and "Exact stops" (about 2041 to 2046): A and B, C with landing 2, the cap with landing 3. `ui-building.md` "Platforms at a line's end": one sentence for B.
- Wiki: none. No page says where a clicked stop goes (grepped).
- Changelog, area track, fixes. Landing 1: "with exact stops, clicking a platform past the last stop makes it the new last stop, whichever arrow you click"; "a stop added to a line that isn't running goes where the track passes it, not to the nearest station in a straight line". Landing 2: "when you add a stop past a line's last stop, trains no longer keep to the turnback platform at the old one". Landing 3: "adding a stop to a line that isn't running is faster".

## 7. Order

DECISIONS.md has nothing against this. T-7618 and T-7726 stand: a click is never refused for having no route. R113 (off and straight back on) doesn't cover stopped lines [R]; with A, clicks 5 and 6 come back right by themselves.

- **T-8460, then T-8497, then landings 1 and 2, then T-8371 L1.** T-8371 L1 turns the stop B stores into its sign (a list of one), and drops it by C once a stop is past it: `T-8371-plan.md` already says so.
- **Landing 3** any time after landing 2; before or after T-8371 L1 makes no difference to either.
- **T-8495: any order.** App only; shares docs and changelog.
- The slow clicks have their own diagnosis. Landing 3 takes the stopped line's searches, its second and smaller part.

## Settled mid-build (9), 12-31 04:25: the pressed circle is the lit one
Found by the builder in the game on her save: Faculty's arrow to town pressed, the line runs, but the 9 lights on the gray circle (the way against the track), and a second press adds a second stop and stops the line. Landing 1 is
held and goes in together with landing 2 (one landing from tree t8498).

**Rule:** a line's stop is shown on the circle the player can press for that platform, and pressing a lit circle takes that stop off. On track that runs one way a platform has one arrow to press, the track's own; a last stop trains turn
at there shows on that arrow, though it is stored as arriving against it. This is choice (b), with (a) following from it.
- One function turns a stored stop into the circle it shows on; the map's circles, the click, the hover and the "takes one off" check all ask it. No stored field, no save change, nothing remembered about which circle was pressed.
- For every line, not only Exact, and for ends stored so before this change. Where Terminal signs show, nothing changes (T-8371).
- Both arrows at one platform are offered only where the track there runs both ways; there each arrow is a stop of its own, as today. On one-way track the other circle stays gray and refuses, as today, also while the end is lit beside it.
- The stop list's number, the red mark for a last stop and the circle agree.
**Tests, by the click the player makes:** row 1 again with the same circle pressed twice (the stop is gone, the line as before); the circle that lights is the one pressed; the same with Exact off if a normal line can store such an end.
Every row of section 7 that says "off again" presses the same circle.
**In the game:** her clicks once more, a picture after the first press and after the second.
**Answered after the builder's question (9b):** today a circle against one-way track is also pressable where trains could turn into the platform (`reachable_places`, T-6827). That goes: one-way track always has one pressable circle, its own
arrow. Anita's decision of 12-17 (DECISIONS.md, T-6827) is "stop circles follow each track's way, plus turning platforms where a line ends", and at an end the turning platform now shows on its own arrow.
- **Changed expected result, approved:** `t6018_platform_edit_keeps_stub_turn_pinned_stop` looks for E on the track's own arrow and presses it there; the stop, the route and the round trip after it stay as the test has them.
- docs/track-and-service.md (T-5140, T-6827) loses "plus any far-flavour stub-turn platform trains can turn into, whether or not the line stops or ends there", and says where a turned end shows.
- **Lost, accepted:** picking, in the middle of an exact line, a platform against its track where trains turn partway. No exact line in the 1,520 counted has one (section 2, C: all 12 are normal lines). Stops stored so keep working and can be
  taken off. At a line's end every platform trains can turn at stays pickable, also to move the end there (R67, R93), each on its one circle.

## Settled mid-build (10), 12-31 04:45: Neon's three points on landing 2
- Point 3 (closing onto a one-way loop drops the end): refuted by a test; the end stays as an automatic stop. The test stays, no code.
- Point 2 (a two-way loop closed at a turning end loses its closing stop): true, one-line fix, a case in `t7864_a_click_changes_one_stop`.
- Point 1 (the spur test walks backwards on one-way track): no scene reached it in four tries, so no code and no case; a line in notes/T-8498.md.

## Settled mid-build (11), 12-31 04:55: at a new last stop on one-way track, the quicker way in wins
Found by t6018 with one circle per platform: E taken off and pressed again was reached by running past it, over a crossover not built yet, in place of the short turn it had. Part B asked for the turned end only where the normal way has no route.
**Now:** a new last stop on a platform of one-way track is priced both ways, trains coming in the track's way and against it, and the quicker one is taken, crossovers counted as today. Why: with one circle there the press says which platform, not which
way trains come in; what a player hasn't set goes by round-trip time (top of track-rules.md), and R48 as Anita approved it says trains turn at the platform clicked. "An arrow keeps its meaning where trains can do what it says" (section 2)
now holds only where the platform's track runs both ways. No new wording in R48.
- **Only the new last stop,** in both kinds of line; every other place is priced as before. A tie keeps the track's way.
- **Searches:** at most the 3 of the plan for a click; edit-work: no step over 1% more on typical and big. Over either: stop and report.
- **Expected results:** t6018 stays as it is on master but for the circle pressed. Any other test whose expected order or route changes: list old and new, change none, and report.

## Settled mid-build (12), 12-31 05:05: (11) only where the shortest track in comes against the platform's arrow
Where trains come in along the platform's own way, a turned end means running past, turning and coming back in: two turns more, so it doesn't win in a normal shape, and it cost a search on every ordinary extension. Both ways are priced only where the
shortest track in comes against the arrow (landing 1's condition). Missed, and accepted: a turned end that would be quicker although trains come in the arrow's way.
Found on the way, a task of its own: the route search's price and the stored route's price differ by 11.3 s for such an end (t7163's scene, 1500.0 s against 1488.7 s; at most 9.36 s of it can be ties). The test builds' check stays as strict as it is.

## Settled mid-build (13), 12-31 05:20: a turned end is a step of its own again (replaces (11) and (12))
Pricing the turned end among all places moved three things landing 1 had right: a refused place, t7163's prices, and both arrows of D (the second press put D twice on the way back, and the order stayed wrong after E).
**Now, as in landing 1:** the place is picked as for any stop, without turned ends: the quickest that has a route, else the nearest. Only if that place is the new last stop and trains come in against its arrow, it is compared with the same end turned round, and the
quicker is taken. At most one more line priced per click. Where the turned end can't be laid no other place is tried: the stop stays as clicked and the line stops.
**Accepted:** both arrows of a last stop, away first and then to town, stop the line at the second press; going on past it gives each platform its own way.

## Settled mid-build (14), 12-31 05:55: how a new last stop on one-way track ends, one order (replaces "the quicker is taken" in (13))
The full run showed that taking the quicker end drops a one-way loop the player's platform asks for (t7863, and t7864's first main case). Of the two ways to end at the pressed platform, as pressed and turned round, the first that holds wins:
1. one with a route before one without; 2. one on track that is there before one that needs new crossovers; 3. as pressed.
Time plays no part. t7863 gets its loop (both need new crossovers), t6018 turns at the platform as on master (the turned end is on track that is there, the other isn't), her Faculty click turns there (no route as pressed).
