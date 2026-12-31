# T-8498: a stop added past the last one extends the line

**Settled after the second check (12-30, T-8498-check2.md: PASS WITH FIXES):** no new unnamed test: the new cases extend tests R48 and D4 already list (`t7864_a_click_changes_one_stop`, `t5685_click_path_is_the_commit`; a balloon case goes in the listed balloon test), as helpers called from them. Two stops of one station next to each other: 0 m at a line's end, a wrong-way hop anywhere else. `only_clicked_changed` counting a stop turned round on the same one-way platform as unchanged is approved. The words of D4 and R48 are with Anita (asks.json).

Plan, second text, 2026-12-30. Neon's check (`T-8498-check.md`) and the track lead's answers are worked in, and this text replaces both. Two landings: **the first fixes her case alone.** No code changed, nothing built, no test or game run.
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

**C. The old last stop, turned back.** Once a stop goes in past an end made by B, trains go on there, so its own arrow counts again: same platform, `1 - side`. Without this her natural way of building (both arrows of each station, outwards) makes a new silly order, quietly, as the line runs [C, `after.mjs`]:

| Clicks | Fulin is served | Round trip |
|---|---|---|
| Fulin's arrow to town, then Faculty | on the way out, over the other track | 2,550 s |
| what those arrows say | on the way back | 2,373 s |
| both Fulin arrows, then Faculty | twice on the way out, never on the way back | 2,595 s |
| what those arrows say | once each way | 2,419 s |

B and C are one function on a stop, `turned_round` (None unless a pinned place whose track runs against, one way or the other).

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

| Line, one hover or one click | Master | Landing 1 | Landing 2 |
|---|---|---|---|
| Runs, and some place runs | every place its floor doesn't rule out | same | same |
| Runs, station cut off (her click 1) | 0 | at most 1 (B) | same |
| Runs, no place runs | every place | and at most 1 (B) | same |
| **Stopped** | every place: up to 21 on her line, 104 or more at 53 stops [R] | and at most 1 (B) | **at most 3**: the least-track place, one level with it, then B |

The commit: with a route it is the ordinary one, as on any running line (the same call as T-8460's of 14:44), and a click after its finished hover reuses that. **Without a route it does no search in landing 2**; today it searches once more [R].

The paths that could break the 3 on a stopped line, each checked [R]:
- **`plan_click`, normal line.** It asks `stop_pick`, then `best_or_nearest` over `everywhere`: two rounds. On a stopped line it goes straight to one round over `everywhere`.
- **Filling places in** (`StopPlaces::fill`) is a search too. On a stopped line it fills with `search = false`, by a **flag of its own**. `StopPlaces::cut_off` stays for lines that are cut off, or `Bound::Check` trips. The picked place is priced as filled, not filled again. If a stop then goes missing on one way, stop and ask: don't add a search.
- **`put_stop` with no route.** `more: bool` means both "not priced yet" (a moved stop, a stand-in) and "no route". It becomes three cases, and "no route" goes to `finish_line_edit(.., Err(NoRoute))`, as `add_stop_with` already does. That keeps its refusals and ends in `commit_unrouted`.
- **`unpassed_one_way_places`.** With no stored route it returns nothing and searches nothing (`order_table.rs:692`), so Neon's point doesn't cost anything today. On a stopped line it is skipped by name, so it stays so.
- **B behind `cut_off_step`.** The turned stop is asked `cut_off_step` first. Cut off too: no search.

**What a stopped line loses in landing 2:** a place further down the list that would run isn't found (click 12 was one: it ran only with a zigzag). Same trade as T-8460, "put it between the nearest two stops". A running line loses nothing.

## 3. Cases

- **Both ends:** same measure, no preferred end. **No track to the station yet:** straight metres, as today.
- **End loop (balloon), the stem's end:** `grow_stem` puts the new stop at the start and end of the lap. That is an end: it may be left either way (A), turned round (B, both copies), and the old stem end is turned back (C).
- **Loop, Exact, stopped:** no end, so no B or C. A platform click has every gap of each lap among its places, so it is measured right. A click on the whole station has only one pairing of the two laps' gaps (`StopPlaces::all`) and keeps that: the stop can be off by a hop in one lap. Left so; nobody has hit it.
- **Station click past an end (`past_end`):** it also stops at the old end on the way back, at any platform. If the old end is turned back (C), it is the way back's stop and the free one goes on the way out.
- **One-way stops:** a normal line's end is counted on both runs and a middle one-way stop on one, so today the middle looks half as long. Wrong-way hops come first, which settles it.
- **Taking the last stop off** can leave an end with its arrow to town (row 21). Same question, so B once, in landing 2. If it needs more than about 20 lines of its own, leave it out and say so.
- **Already stopped line:** its order is never re-sorted (R48). Her line in this save stays as it is until she takes stops off.
- **Both arrows at a last stop** with nothing to turn at between them still stops the line. Signs for that are T-8371's.
- **Hover** shares `plan_click` and `best_runs`, so both change together. No app change.
- **T-8497:** with Exact stops every last stop has turn back signs, so her click shows as a sign on the platform she clicked. Without Exact stops or a Terminal it is a plain dot; the game offers no single platform at a station the line doesn't stop at, so B doesn't come up there.
- **Waypoints: no change.** One can't be a last stop. On a stopped line T-8460 puts it between the nearest two stops, in her words, by straight metres. Left different until someone hits it.

## 4. Steps

**Landing 1: her case.** About 110 lines of Rust, 90 of tests [G].
1. Test first: her click 1 (section 5, 1). `turned_round`, and B behind `best_or_nearest` and `nearest_cut_off`, after the best place is known. `cut_off_step` before the search.
2. C, where a new stop becomes an end: the ring branch of `plan_click`, `ring_places` with `past_end`, and `grow_stem`.
3. A in `nearest_runs`: its callers don't change. Remove its `if line.exact` branch.
4. Docs, changelog, and the two rows' words once she has said yes.

It should give the "should be" column of section 1 (checked by script for 1, 4, 6, 8, 10 and 24, and by replay for 1, not in a build). A click on a stopped line is as slow as today, plus at most one search.

**Landing 2: a stopped line answers quickly.** About 85 lines of Rust, 50 of tests [G].
5. The cap on a stopped line (`net.line_broken[id]`, as T-8460) and the paths listed under "Searches".
6. B after taking the last stop off.

Whole: about 195 lines of Rust, against the 120 I said first. Builder: Opus for both. The wrong-way count and C are easy to get quietly wrong.
Checks: `agent_cargo.py test --full`, `agent_cargo.py wasm`, `edit-work.mjs <tree> --saves typical`, then `--saves big` (running lines must do the same work), `gates.mjs`. No save change, no new string in the game.

## Production files
- `trainworld/sim/src/track/runs.rs#pinned`
- `trainworld/sim/src/track/ring.rs#past_end`
- `trainworld/sim/src/track/circuit.rs#grow_stem`
- `trainworld/sim/src/track/wasm/platforms.rs#nearest_runs`
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click`
- `trainworld/sim/src/track/wasm/platforms.rs#platform_stop_in`
- `trainworld/sim/src/track/wasm/platforms.rs#commit_order_with`
- `trainworld/sim/src/track/wasm/stop_places.rs#best_or_nearest`
- `trainworld/sim/src/track/wasm/stop_places.rs#nearest_cut_off`
- `trainworld/sim/src/track/wasm/stop_places.rs#ring_places`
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
| 4 | 1 | D to town, then track and E past it | D once, on the way back | R48 |
| 5 | 1 | both arrows of D, then E | D once each way | R48 |
| 6 | 1 | D where neither side has a route | stopped, D as clicked, platform and side | R48 |
| 7 | 1 | An end loop's stem lengthened by the arrow to town | runs, on the clicked platform (in `balloon_tests.rs` if it has the scene) | R48 |
| 8 | 2 | Every click of 2 and 3, Exact and normal, by `take_search_counts` | at most 3 searches and 3 crossover plans; no more for the commit where none runs | D4 |
| 9 | 2 | E off again after 4 | the line runs as before E | R48 |

**Stay as they are:** both `(0, 0)` counts in `stop_edit_tests.rs`, in `click_out_of_reach` and at **`:444`**. There the whole station is cut off, so the turned stop is too, and those clicks name no platform (255), so B isn't asked [R]. Also `t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way`,
`t7165_opposite_side_of_chosen_end_adds` with `broken_line_adds_beside_interior_pick`, `t7618_*`, `t7198_*`, and the order `["A B", "B P A"]` of a station that isn't joined.

**Expected result changed, approved:** `click_out_of_reach` on the bypass with `way = 1`: `["A P B", "B A"]` becomes `["A B", "B P A"]`. The stop is on the way the clicked arrow points. `way = 2` stays.

**Needs the orchestrator's yes, found now:** the test helper `only_clicked_changed` (`exact_tests.rs:1539`), run after every Exact click, fails on C: it compares each stop's arrival side, and the old end's side turns when the new stop goes in [R]. Proposed: a stop at the same platform counts as unchanged when one is
`turned_round` of the other. The player sees the same platform and the arrow they clicked, so R48 holds.

Any other changed order is a stop and a question.

By hand after landing 1: her save, Line 2, all four Fulin and South Taipa stops off, then Fulin and Faculty clicked in any arrow. The scripts are in `artifacts/trainworld/scratch/t8498/` and `artifacts/trainworld/scratch/track-lead/t8498/`; delete both when landing 2 is in.

## 6. Docs, wiki, changelog

- **`track-rules.md`: no new row**, the table is over its 120 (goal Track 8). Two rows that own this get longer. Rule text, so to Anita before landing:
  - **D4**, old: "Clicking a station adds it where the round trip is quickest; adding one after a station or waypoint puts it right after that station or waypoint."
    New (29 words): "Clicking a station adds it where the round trip is quickest (with no route, where it adds least track); adding one after a station or waypoint puts it next."
  - **R48**, old: "Running an exact line pins all stops, and every click changes just one stop."
    New (25 words): "Running an exact line pins all stops, and every click changes just one stop; past the last stop, trains turn at the platform you click."
  - The facing part of A needs no words: R24 already says a train stops only at a platform serving the direction it arrives on. R67 and R93 stay word for word. T-6334's proposal rewords D4 too: whichever lands second takes the other's words in.
- `track-and-service.md`: "Platform stops" (about 1998, "neither reaching it, the stop is added and the line is broken") and "Exact stops" (about 2041 to 2046): A, B and C; the cap with landing 2. `ui-building.md` "Platforms at a line's end": one sentence for B.
- Wiki: none. No page says where a clicked stop goes (grepped).
- Changelog, area track, fixes. Landing 1: "with exact stops, clicking a platform past the last stop makes it the new last stop, whichever arrow you click"; "a stop added to a line that isn't running goes where the track passes it, not to the nearest station in a straight line". Landing 2: "adding a stop to a line that isn't running is faster".

## 7. Order

DECISIONS.md has nothing against this. T-7618 and T-7726 stand: a click is never refused for having no route. R113 (off and straight back on) doesn't cover stopped lines [R]; with A, clicks 5 and 6 come back right by themselves.

- **T-8460, then T-8497, then landing 1, then T-8371 L1.** T-8371 L1 turns the stop B stores into its sign (a list of one), and drops it by C once a stop is past it: `T-8371-plan.md` already says so.
- **Landing 2** any time after landing 1; before or after T-8371 L1 makes no difference to either.
- **T-8495: any order.** App only; shares docs and changelog.
- The slow clicks have their own diagnosis. Landing 2 takes the stopped line's searches, its second and smaller part.
