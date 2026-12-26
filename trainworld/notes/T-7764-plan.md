# T-7764 plan: a click adds only the station clicked

**Read "What is left, for the builder" and nothing else.** "Rules as built" explains the code already in the tree: look up one part when a conflict or a failing test needs it. "Old rounds" is the record.

## What is left, for the builder
Written 12-25 19:20. The code is done in tree t7764 (uncommitted, on 5332e5a19) and its module tests pass: 117 of 117. What is left is bringing it up to master, the checks and the review. A copy of the tree's work is in `artifacts/trainworld/scratch/t7764/parked-2026-12-25-evening.patch`.
**Start when T-7727's landing 1 is on master.** If T-7852 is in too, take both at once.

**What the player gets.** Clicking a one-way station adds that station, one way. Clicking the station on the other track adds that one too. On a loop each station goes in the lap that passes it. Lines in saves stay as they are until the player changes that stop.

**Settled by Anita, don't reopen**
- R44, D4, R67: the wording is in the tree's docs/track-rules.md. Her words for `--rules-ok` are at the top of "Rules as built".
- E25, shown to her in ask a-2026-12-25-23: "Pointing at a station shows the line a click would make, except at some one-way stations trains don't pass yet; nothing else on the map changes until you click." Her answer, 12-25 18:37, for `--rules-ok`: "pointing at one way stations: yes i dont really care that much about hover catching all cases in general". The row is in the tree. What the old row said about stop order and R77 is in docs/track-and-service.md, "Per-direction stops".
- The tag "One way stop" above "Click to add a stop": yes.
- **Hover rule from her second half:** where a hover case is costly or needs code of its own, leave it out and let the click tell. Don't add hover code to make a test pass.

### Steps
Minutes are a judgement; one builder session, about 95 minutes, code review included.

1. **Bring the tree up to master** (25). Use the table below. Keep both items in `changelog/next.json`, and make ours again with `changelog.py`.
2. **Check the ranking against T-7727's** (5). Done in the tree: `unpassed_one_way_places` ranks by unbuilt track last, then extra time with a new crossover's price in it. That is T-7727's rule with Auto-build on; with it off no place needs a new crossover. Read `Price::ahead` once it is on master and confirm.
3. **Module tests** (12, the first build is about 8). `python trainworld/tools/agent_cargo.py --tree t7764 test --force`.
4. **WASM** (5), then the counts, master and tree in the same run (10):
   - `node artifacts/trainworld/scratch/t7764/loop-vs-master.mjs artifacts/trainworld/scratch/t7764 <master wasm> <tree wasm>`: expect the loop table below for the tree.
   - `hover-count.mjs` in the same folder, on the four hovers, and with `--click` on Boston.
5. **Held saves** (10): `node trainworld/checks/held-saves.mjs --landing`.
6. **Edit work** (6): `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`.
7. **App** (7): `npm run check --prefix trainworld/app`, and one look at the tag in the running game. The tag's code (`stopMarkers.ts`) is back in the tree; T-7832 is on master and the two merge cleanly.
8. **Full tests and code review** (15): `agent_cargo.py --tree t7764 test --full`, `node trainworld/checks/gates.mjs --change fix`, then the report.

### Conflicts to expect
From trial merges of every changed file, 12-25 19:15: against master, T-7727's working tree (still being written, so look again) and T-7852's.

| Where | Against | Which text wins |
|---|---|---|
| `wasm/order_table.rs` `quickest_runs`, 5 places: its `price` closure, `current_best`, the first limit, `solve.limit`, the last comparison | T-7727 | T-7727's `Price` and its comparison (`ahead`). Carry ours on top: the function returns the winner with its route, and the route priced for the clicked runs (`clicked_route`), also on the early returns. |
| `wasm/order_table.rs`, all that follows it (`run_seg_times`, `OneWayPlace`, `unpassed_one_way_places`) | T-7727 | Ours. |
| `wasm/platforms.rs` `commit_order_with`, the known route | T-7727 | Ours (`known` first, then the stored pick). The pick's route is no longer optional there: `map` where we had `and_then`. |
| `wasm/platforms.rs` `plan_click`, the place found by `choose` | T-7727 | T-7727's text (`auto_xo`, the list `at`), without the `false` argument to `slot_cand`: `no_pick` is gone. Our two branches, the stand-in promotion and the unpassed one-way station, stay before it. |
| `world.rs` `StopMemo` | T-7727 | Both: our shorter key for `pick` (three parts), and T-7727's new `via` field. |
| `docs/track-rules.md`, R36 and E25 side by side | master | R36 from master, E25 from the tree. |
| `changelog/next.json` | all three | Both items. |

**Merges without a conflict but may not compile or may mean something else:**
- T-7727 drops the `mid` argument from `commit_order_body`, `run_line_turnbacks_kind` and `lay_edit`. Drop it from our calls. We drop `no_pick` from `slot_cand`, `slot_cands`, `StopPlaces::new`, `best_runs` and `add_stop_with`. Drop it from new calls in T-7727's code.
- `StopPick.price` is a `Price`. Ours reads it only through `quickest_runs`.
- Master (068232711) can store a way back whose path is empty. Read "has a way back" as "has a path that isn't empty", as `loop_lap_insert`, `unpassed_one_way_places` and `load.rs` do now.
- T-7852 touches `world.rs`, `world/load.rs` and the docs in other places than we do. Nothing to decide.

### What must come out
| Check | Pass | On the tree now |
|---|---|---|
| Module tests | none fails | 117 pass |
| Held saves | 11 of 11 saves, 0 failures | passed before the loop changes; not run since |
| Boston 50:4991, click | under 38 G | 36.6 G, master 22.6 G |
| Boston 50:4991, hover | not over master's | 0.07 G, master 8.3 G |
| Hong Kong 61:1527, hover | not over master's | 1.6 G, master 2.2 G |
| St Petersburg 60:3581 and 62:3828, hover | not over master's | 1.0 and 0.8 G, master 1.6 and 2.3 G |
| `edit-work.mjs`, typical and big | no more work than master | not run on this version |

Boston's click costs more than master's because it finds a better place: between 72nd Street and 59th Street, a round trip of 11,136 s, where master puts it past the line's end, 16,157 s (`boston-detail.mjs`, same folder). The St Petersburg and Hong Kong counts are from before the ranking changed; trains pass those stations, so it doesn't apply there.

Saves: Boston is `artifacts/trainworld/feedback/discord/bug-reports/1585459668912832625-1-trainsworld-boston-day-1287.save`; Hong Kong is `artifacts/trainworld/scratch/t7363/community/5j8mn3wn-r4.save`; St Petersburg is `artifacts/trainworld/feedback/discord/general/1583212045837279283-1-trainsworld-saint-petersburg-day-5592.save` (allow 5 minutes).

**The loop A B C D with one-way stations RE and RM on its two tracks** (`loop-vs-master.mjs`; first lap / second lap):
| After | Master | Tree |
|---|---|---|
| clicking RE, then RM | A RE A D C B RM B C D A / the reverse: trains turn back twice | A RE B C D A / A D C B RM A |
| tracks joined beside RE and RM, then Construct | the same | the same |
| taking RE off | the lap repeated 4 times or more | A B C D A / A D C B RM A |
| cutting the south side, or one of its two tracks | broken, stops kept | broken, stops kept; undo mends it |

So the open loop question is answered: a track edit beside the loop leaves RE and RM each in its own lap, and `resplit` needs no change.

### Stop rules
- **A test fails:** print what the line holds, on master in the same run, before changing any code. If it passes on master and the cause isn't a merge slip, stop and report the print.
- **Production code only for a rule a player would see broken**, and name that rule in the report. No fourth try on a scene: simplify it.
- **A count is over its limit, or held saves shows any failure:** stop and report both numbers. Don't tune.
- **A conflict that isn't in the table:** T-7727's text wins on price, ours on which stops a run makes. If it is about neither, ask.
- **A rule row's wording would have to change:** stop and ask. The four rows are Anita's.

### Hover work that is out (Anita's hover rule)
- The hover's own loop over places in `add_stop_with`, with its `skip_unpassed_hover` and store of filled ends. Hover and click share one loop; the hover stops where the place is between two stops.
- The special case for a platform button in `reach_row`. A button now shows what its click does, like every other: Boston 4.8 G against master's 11.1 G for all its buttons.
- Not to be added: drawing the line for a one-way station between two stops, or any test of what such a hover draws beyond `t5685_click_path_is_the_commit`.

### Files of the landing 2867ce9a0
- `sim/src/track/runs.rs`, `sim/src/track/perdir.rs`
- `sim/src/track/wasm/stop_places.rs`, `sim/src/track/wasm/order_table.rs`, `sim/src/track/wasm/lines.rs`, `sim/src/track/wasm/platforms.rs`, `sim/src/track/wasm/mend.rs#cycle_line`, `sim/src/track/wasm/onetrack.rs`
- `sim/src/track/world.rs`, `sim/src/track/world/impact.rs`, `sim/src/track/world/load.rs`, `sim/src/track/save/migrate_runs.rs`
- `app/src/map/stopMarkers.ts`
- `docs/track-rules.md`, `docs/track-and-service.md`, `docs/ui-building.md`, `changelog/next.json`
- Tests: `sim/src/track/runs_tests.rs`, `sim/src/track/wasm/perdir_tests.rs`, `sim/src/track/wasm/stop_edit_tests.rs`, `sim/src/track/wasm/station_join_tests.rs`, `sim/src/track/wasm/stand_in_tests.rs`, `sim/src/track/wasm/balloon_tests.rs`, `sim/src/track/wasm/tests/util.rs`

## Rules as built (Round 4; look up a part only when needed)
**Changed since this was written:** the hover of a platform button is an ordinary dry run, without a case of its own; places are ranked by unbuilt track, then time with the price of new crossovers in it, so a place that needs a crossover no longer goes behind all others; a loop's click and removal touch only that stop (last section of the old rounds); E25's wording is the one in "Settled by Anita"; tests, files, order and time are in "What is left".

**Rule wording, approved by Anita 12-25 14:05 (replaces every R44, D4 and R67 wording below).** Her words: "1. i feel like the second clause is redundant / we could drop it but otherwise fine"; "2. ... clicking a station adds it where roudn trip is quickest, adding one after a station or waypoint puts it right after that station or waypoint"; "3. fine".
- R44: "A line stops at a station only in the directions that station's own platforms serve."
- D4: "Clicking a station adds it where the round trip is quickest; adding one after a station or waypoint puts it right after that station or waypoint."
- R67: "Clicking another platform of a station moves the line's stop there; with Exact stops, a platform you picked stays and the click adds another stop."
What the rows leave out (kept pairs in old saves, the hover's estimate for a one-way station no train passes, a second pass through the same platform, later waypoints following the new stop) goes in docs/track-and-service.md.
**Anita, 12-25 13:35, on the three questions:** one click per station also where the line passes both ("yes i said this"); saved lines with a detour: "leave them"; the hover over a one-way station says "One way stop" before the click: "yes". So this round is what gets built; round 3 is not finished on its own.
Anita, 12-25 13:10: "clicking it should probably just add that one way stop at one way station ... you have to click again if u want it to use some othe runrelated one way station."

**Rule: clicking a station adds that station, for the directions its own platforms serve.** No other station of the complex is taken unless the player clicks or picks it.
- A one-way station is one where no platform of the station itself serves the other way: a station on one-way track, or one platform on one track of a pair. A four-track station with its two ways on
  different tracks is one station and still gets both (`station_nodes`, `t4909_tap_on_the_other_nodes_moves_the_forward_run`).
- Exceptions: a line's end (both runs stop there, trains turn, as today), and stand-ins already stored.
- R44 becomes (22 words): "An Auto stop serves the directions its own station has platforms for; a neighbor serves the other only as a stored stand-in." R67 drops "or its R44 partner". Rules: 0 added.
- **This reverses an earlier decision of hers, 11-21** (T-3960 "decision 3", in the comment of `t3348_split_legs_stop_each_way_on_its_own_leg`: one click makes a two-way stop with the other
  track's station). It goes back to her words of 11-17 (notes/T-3565.md: separate one-way stations, each stopped at once per round trip). She confirmed it 12-25 13:35, so t3348's expected result changes.

### What goes
- Rounds 1 to 3 in the tree, but for what the last section keeps.
- `autofill_in`: the search for a neighbor (`serving_members`, `listed`, nearest first). A run gets its own station, else its stored stand-in, else another node of the same station, else passes.
- `new_ways`' partner; `no_pick` everywhere (a plain click now does what a shift-click on a one-way station does today); `serving_station`; `served_both_ways` for a neighbor; `way_group`'s `legs`
  switch and its use in `stand_nodes`.
- A line no longer changes because a station is built or linked beside its stop (today it takes the new one, `t3348_one_track_pair_on_double_stops_both_ways`).
- What stays: `serving_members` for the stop list's track chip, where the player picks a neighbor for one direction (`stop_ways`, `set_stop_pick`), and the stand-in as stored state. `settle_auto` is unchanged.
- **Simpler than rounds 1 to 3: yes.** Two things are added: placing a one-way stop directly (hover, below) and keeping what lines have (saves, below).

### The second click
Clicking the neighbor adds a second stop, served the other way. That is today's behavior for two listed stations (T-3605).
- **List:** two rows, each with a half dot, "Trains stop here one way only."
- **Timetable, riders:** each run stops at its own station and passes the other: no wait, riders or departures there (`Run::away`). Riders board and leave at each station for its own direction. The complex still joins them.
- **The track chip** still offers the neighbor on the first row, which gives one row served both ways.
- **A click on a station that stands in for another** (from a save or the track chip). One function, `stand_in_to_stop(runs, station)`: the run's stop there becomes a stop of its own, in the same place in that run;
  the station it stood in for keeps its other run. No search, no pricing.
  - `best_runs` calls it first, when the clicked station is a one-way station. The hover, `add_stop` and the batched `toggle_stops` all get their runs from `best_runs`, so neither goes around it.
  - The platform button of a one-way station (`plan_click`) calls it too, before it pins the platform. Without that the station counts as on the line (`on_line`) and gets a second visit.
  - A station with platforms both ways is added as usual, for both runs, and the stand-in drops as it is now listed (`autofill_in` does that today). Another node of the same station is still the same stop: `tapped_stop` takes it out (`t4909`).
  - `one_way_stop_in` calls the same function for a shift-click, and keeps setting `one` where the station could serve both ways. Its own copy of the code goes.

### Shift-click
**One rule: a shift-click switches a stop between both ways and one way. A one-way station can't be switched to both ways.** For a one-way station:
| The station is | Shift-click | Tag |
|---|---|---|
| not on the line | adds it by `add_stop_in`, as a click does (today only stations on one-way track) | "One way stop", "Click to add a stop"; no shift line |
| on the line, one run | refused: "Trains stop here only going the other way." (`OneTrackStop`) | no shift line (`oneRun` has it, as today) |
| on the line in both runs, by a stand-in or a kept detour | becomes one way: a stand-in drops; at its own node, the quicker of the two runs keeps it (today's code) | "Shift click to stop one way only", which is true |
| standing in for another station | becomes its own stop (above) | as a station not on the line |
| an end of the line | as today (`one_way_end`) | as today |
- The early return for a station that is neither `can_one_stop` nor `leg_stop` goes, so one platform on double track follows the same table. `one` is set only where `can_one_stop` holds.
- Loops and exact lines: as today. The game offers no shift-click on a loop's stops, and on an exact line it is a waypoint. Stations with platforms both ways: as today.

### Cases
| Case | Today | After |
|---|---|---|
| Line passes both stations of a pair, one each way | one click, both ways | one click, one way; second click, the other |
| One-way station past the line's end | end moves there | same |
| Station with platforms both ways | both ways | same |
| Whole list set, new line, line dragged onto a station | same fill | same rule, since all go through `autofill_in` or `best_runs` |
| Two-way loop past a pair | each lap its own, one click | two clicks |
| Shift-click on a one-way station | adds it one way; on the line, toggles the neighbor | the table above |

- **How common:** the station tool lays platforms for both ways on double track. One-way stations come from tracks laid apart, each one way, or from the Single platform button. I found nothing in the game that lays
  whole lines: a new line from a track starts at that track's own stations. How many such stops saves hold is not counted.
- **"Add every station the selected line passes" (G)** reads only the way out (`passed_stations`, `stopped_at` use `d.path`). Today the return's stations come along as stand-ins; after this they'd be missed.
  So both also read the way back for one-way stations. Without this, G gives one direction on tracks laid apart.
- **Loops:** `autofill_in` sends lap 0 through every stop, so a station only lap 1 passes could pull lap 0 off its way. Where a stored lap passes the clicked one-way station, it is put into that lap directly. Test both clicks.

### Lines in saves and lines already built
- A stand-in is stored on the run's stop (`RunStop.node` differs from `serves`), in saves too. It goes only when the player takes the stop off, picks another, or clicks the neighbor, or when the
  neighbor is removed, leaves the complex or stops serving that way (then the run passes).
- **Both runs listed at the same one-way station** (the detour lines, and shift-clicks to both ways): `autofill_in` keeps both where the old runs have both. Before that, `resplit` takes out a run's copy where the
  run's stored path still runs but no longer stands there (`path_stands`): track just made one way. It never looks for a neighbor. (Changed 12-25 15:40, step 1 of that section.)
- **Old saves. Rule: a line keeps every stop its stored route makes.** One function, `stops_on_route(net, runs, path of the run, stops that run should make)`: for each such stop between the ends, on an open simple
  line, that the path doesn't stand at, take the nearest station of the complex that serves that way and that the path does stand at, unless it is listed or taken, and store it as the stand-in. It only adds or moves, never drops.
  - **Where, once:** at load only, in the loop over lines in `reload_with` right after `migrate_runs`, before `keep_backs`, the fills and `settle_lines`. So before any `autofill_in`.
  - **Which stops a run should make**, with no save level asked:
    - The save holds runs: the stops that run lists. A stop it doesn't list is one it passes, and stays so. That matters: in a new save a run may pass a neighbor the player never clicked, and the path alone can't tell
      passing from stopping. `t5674_reload_resplits_and_routes_predating_line` is this case (both runs list N, the way back stands at S) and keeps its result.
    - The save holds no runs, so `migrate_runs` made them: every listed stop, for both runs, but those marked one way (`ones`) and, in a 0.4 save, stations on one-way track (0.4 served them once, `keep_leg_stops`).
      `migrate_runs` returns those lines with their saved picks, instead of a yes or no. This covers a stored return whose stop `derive_run_exact_stops` skipped.
  - **Which path:** the way out as stored, the way back as stored. **Never the other tracks of the way out** (changed 12-25 14:20): stand-ins put into an empty run 1 made it look filled in.
  - **No stored way back** (every 0.4 save): run 1 stays empty in this block, so the fill in `reload_with` gives it all its stops and `keep_leg_stops` runs. The way back it routes is read by `stops_on_route`, and the line is
    routed again only if a stand-in came out of it. Those stand-ins stay in the line's runs even where the routed line isn't accepted (today they are dropped with it).
  - A pick saved in such a file is used where the path stands at it; else the nearest, as today.
  - **`resplit` reads the way back too** (changed 12-25 14:20): `PathHint::Run0` carries the stored way back again where it runs, as master's `BackHint::Path` did. Without it a one-way stop only the way back stands at counts as
    reached by neither run, both runs get it, and run 0 leaves its way for it. `autofill_in` uses it for that one question, never to look for a neighbor. All callers that have a way back give it: `resplit`, `impact.rs`, `onetrack.rs`.
  - A second load changes nothing: the runs are stored by then. Work: a walk along each path of an open line that lists a one-way station, at load only.
- **So saved detours are not put right on opening**, as Anita decided ("leave them", 13:35). Hong Kong 610 and the five trams keep theirs until the player takes the stop off and adds it again.

### The hover
- **Stations the line's trains pass:** the tree's floor there is the one this rule needs (the other run may pass), and its counts are all under master's, `autofill_in` and `rcs`: Hong Kong 61:1527 8 and 28
  to 1 and 6; St Petersburg 60:3581 14 and 45 to 2 and 9; 62:3828 23 and 75 to 2 and 9. Instructions 27 to 56% down.
- **Stations no train of the line passes (Boston 50:4991): pricing every place that could win can't be made cheap.** 23 places have a floor under the answer's price, 108.8 G against 8.3 G. The floor can't
  be tightened: it lets trains turn anywhere, since a new crossover could go there (`cycle_floor`'s promise).
- **For a one-way station on an open line, a place between two stops is two candidates:** the line's stored runs with the stop put into run 0, or into run 1. No `autofill_in`, no `search_cycle`. Built, stays.
- **Counted, 12-25 (instructions against master):** where a train passes, 24 to 56% down: kept as built. Boston 8.3 G: at most 4 places priced 47.7 G (`rcs` 19), one place 43.3 G (`rcs` 13). Both out.
- **Where the 43 G goes (from the counts and the code; not split by a run).** Mostly not in pricing. The first form did 6 more searches than the second for 4.4 G, about 0.7 G each; the first tree did 112 more for
  65 G, 0.6 G each. At that rate 13 searches are about 9 G, so some 35 G is in both forms alike, outside the pricing. What is there:
  - The dry run of the click lays crossovers for the place picked (`lay_input`): up to 32 rounds, each routing the line again and proposing again with no price limit (`propose_cycle`), without the shared `HopBounds`.
  - A place that is refused starts over with the next, up to 8 (`STOP_PLACES_MAX`). The floor lets trains turn anywhere, so the least floor can be a place with no real route. `autofill_in` 2 fits this: here
    only a line's end is filled that way, so ends were tried after the first pick.
  - Pricing has one search without a limit too: `propose_cycle_under` first searches built track alone, whatever its limit.
  - So a price limit on the pricing would not be enough, and `lay_input` serves every line edit: limiting it is another task.
- **Third form, for a one-way station neither stored path passes, on an open line. One function finds the place, for the click and the hover:**
  1. **Two searches from the station**, one forward and one backward, on existing track, with `HopTable::search` (R77's hop times). Limit: the line's present round trip (`cycle_rank`, `search_limit`), as R77 has it. No floors.
  2. Each place's extra time is arithmetic: stop before to the station, station to the stop after, turns by `HopTable::turn`, minus the stored path's time between the two. The same for the two ends, there and back.
     Least first; places that need no new crossover and no unbuilt track go first. The table is its own, not the one kept for R77.
  3. **The click** puts the stop in the first place, with no pricing before it. If that is refused, the second; then the line's ends as on master. Not 8. R77 then compares orders, as on every click.
  4. **The hover:** where the place is a line's end, the dry run as today (master prices an end there too). Where it is between two stops, or nothing is found within the limit, no dry run: `click_path` answers
     -1 with no rows, which the app already takes as "keep the marker's tier, draw nothing". If an end is refused and the next place is between stops, the same.
  - **The click does nothing twice** (12-25 14:20): a line end's runs are filled only when that end is tried, and once. `quickest_runs` hands back the route it priced for the runs it returns, or for the clicked runs where no
    order wins, and `commit_line_in` gives it to `commit_order` as the known route, under the same `fresh` test as the pick's. Nothing is priced earlier than today: many clicks need no price at all.
  - `plan_click` and `platform_reach_at` (the platform button) take the place from the same function and leave out the dry run in the same case.
  - No stored round trip (new or broken line): as in the tree, with the two ends only. Loops and exact lines: as today.
- **What the player sees:** pointing at such a station past the line's end: the new line drawn, as today. Between stops: "One way stop", "Click to add a stop", and no line drawn; a refusal is told on the click. The
  click does the whole route once, so on a big network it can take seconds (step 1b counts it), and then the line is there.
- **Why not the limited search for the hover too:** the player would see the new line before clicking, but most of the wait seems to be in the dry run after the pricing, whose searches have no limit to give. Both counted forms were over 5 times master's.
- **Step 1b, the count that settles it:** `hover-count.mjs` on the four stops, and on Boston also the click itself (`toggle_stop`, no hover before it), master and tree in the same run. Boston's hover must be
  under master's, with `rcs` 0 if its place is between stops. If the click is over master's click, stop and report both; the hover stands either way.
- **What is lost:** the place is the quickest by hop times, not by a full pricing, and the hover doesn't draw it. **Boston:** expected place 11 or beside it, by the way back only (+2,077 s). Master: the line's end, +7,107 s.

### What the player sees
- After the click: the half dot and "Trains stop here one way only." are there already.
- **Before the click (Anita: yes):** the tag shows the name, "One way stop" (`stopMarkers.oneWay`), then "Click to add a stop". The line "Shift click to add a one way stop" goes there, as it is the same as a click.
  - **Signal:** the third number of each `marker_tiers` row. It is always -1 today and the app skips it. It becomes 1 for a one-way station, by `one_way_station(n)`: the node is `way_limited` and no other node of its
    station serves the other way. The click, the hover's places and the tag all ask that one function.
  - `tiersFrom` also returns those stations, and `stopMarkers.ts` keeps them with the tiers from the same answer. No new query, nothing stored in the game.
  - `stop_tiers` and `loop_tiers` write rows with the same small helper, so `stop_tiers` stays equal to the other two together. In their comments "in-use stand-in" becomes "another node of the same station in use", and "stand-in pick or swap" goes.
  - Shown where the station can be added; not on refused stations or on stops of the line, which have the half dot.
- Changelog, `--area track --task T-7764`, raw: "Clicking a one-way station adds only that station. Click the station on the other track to stop there too." The tree's round 3 line goes.

### Tests (none added by name)
- Change with Anita's yes: `t3348_split_legs_stop_each_way_on_its_own_leg` (one click one way, second click the other), `t3348_one_track_pair_on_double_stops_both_ways`, R44's test, the `kerbside_complex` tests in
  `runs_tests.rs`, `t7618_a_bound_drops_no_winner` (one-way legs: the place comes from the hop times, the same with bounds on and off). Any other test that changes: stop and report old and new.
- **Tests that only need a stand-in to exist** write it into the line's runs as a save would hold it (an Auto `RunStop` with `node` the neighbor), through one helper. `t5066_blueprint_platform_keeps_one_way_partner_pick_until_construct`
  is one: all its assertions stay. Its last one wants both runs at M1 after Construct, so M2 can't come from `set_stop_pick`: that pins it, and a picked platform stays (goal Track 6).
- Must hold: `t4909`, `t6392_migration_keeps_partner_when_neither_run_serves_a_stop`, `t5674_reload_resplits_and_routes_predating_line`, `t7526_a_04_stop_on_one_way_track_stays_one_way`, the `t7661` tests, `same_pick` in `t7618`, and `t5685_click_path_is_the_commit` (an end; add to it: between stops the hover answers -1 with no rows and the click still adds the stop).
- Add to R44's test: a stored stand-in and a both-ways stop each survive another stop added, a track edit elsewhere on the line, and save and load; track made one way under a stop drops the run that can't serve it; a loop, both clicks; a click on a stored stand-in, alone and in a batch of two
  clicks, and on its platform button, for one-way track and for one platform on double track; each row of the shift-click table.
- Add to the `t5674` reload test: the same line saved without runs, with a stored return and without one (one platform on each track of a pair); a run that passes a neighbor it never listed still passes it after a load; a 0.4 line whose one-way stop only the way back stands at keeps both ways as the file's way out has them.
- `proof.mjs` C22 and S35: as loaded, unchanged from the save. After taking the stop off and on: one way, no detour. `edit-work.mjs` typical and big: no more work than master.

## Old rounds (the record; replaced by what stands above)

**Call made mid-build, 12-25 11:19 (orchestrator, to t7764):** The review found two holes in the plan, not in your work; both are settled in notes/T-7764-plan.md, section 'Round 2' (read it in the main tree's copy, it is on master). Build exactly that: loops pass their stored return path along, a both-ways shift-click is stored as a pick, the repair also covers lines with such a pick, and the two texts get the new wording. Review for reference: artifacts/trainworld/review/t7764-T-7764-code-written-20261225110654763607-opus.md. Extend the R44 test with the loop case and the pick case, no new test unless Round 2 names one. The loop stop rule is there too: a hover with the neighbor linked runs no more searches than unlinked. Changed expected results only where the plan approves them. Then rebase onto master, agent_cargo.py test --full, wasm, typecheck, the Boston hover count the plan asks for, gates, and report ready to land. Name in the report what a save opened from before this change looks like for a line with a both-ways stop.

**Call made mid-build, 12-25 12:04 (orchestrator, to t7764):** About t3348's Round 2 B scene: your three failures are its setup, not the fix, so stop tuning numbers in it. Let the running rerun finish. If it fails again: undo turnaround_s = 30, and make the later edit one that can't reorder the line (add a stop past bq at the end of the line, or change its train count, whichever goes through the same refill), so the test says only what it is for: a both-ways choice stays after another edit and after save and load. Before that run, write the order and the ways you expect after each step in your notes, and check them against a print of the line. If that run fails too, take the B part out, keep the rest, and report 'Code written' with what it showed. The existing asserts of t3348 stay untouched.

**Call made mid-build, 12-25 12:48 (orchestrator, answering t7764's question 1):** A for now: not C (a hover 13 times as heavy is out, Anita's own condition), and not B as written: a partner required for every place can drop a real winner at a place where the other run doesn't pass it. The floor has to know this per place, and the plan's author is writing that down now. Meanwhile: leave the code as it is, undo nothing, and write in notes/T-7764.md (1) for Boston 50:4991 which place and platforms master picks and which your tree picks, with the added time of each, and whether the new rule explains the difference, (2) the same for the failing case of t7618_a_bound_drops_no_winner: the winner and why 2, 3 and 4 are filled in. Then report 'Code written'; I resume you with the new floor. Question: "Hit both stop rules from the plan for new_ways looser floor: (1) Boston 50:4991 hover-count.mjs: master 8.324 G instructions (autofill_in=1, plain=0, rcs=5, floor=90) vs tree t7764 108.756 G (+1206.5%, autofill_in=23, plain=60, rcs=125, floor=90), DIFFERENT ANSWER. (2) agent_cargo.py test --full: 1425 passed, 1 failed: t7618_a_bound_drops_no_winner (one-way legs, right hand true: won 0, filled in [0, 2, 3, 4] instead of ends only). Both come from new_ways dropping the partner from [[at, partner], [partner, at]] to [[at, None], [None, at]]. Note: C22 and S35 proof.mjs both passed cleanly (all 6"

**Call made mid-build, 12-25 12:56 (orchestrator, to t7764):** Build Round 3 in notes/T-7764-plan.md (read the copy on master; it replaces step 5, and rounds 1 and 2 stay otherwise). Order matters: FIRST only the floor and the one function both new_ways and pick_alt call, then WASM and the hover counts on Boston 50:4991 and the three other stops the plan names (St Petersburg 60:3581 and 62:3828, Hong Kong 61:1527), against master in the same run. Any count over master's: stop there and report both numbers, before writing tests or docs. If all four are fine: the loop part, the two scenes in t7618, R44's two cases, the R44 wording, docs, then test --full, typecheck, gates, C22 and S35 proof, edit-work typical then big. One part of the rule is still with Anita (a stop neither run passes is filled both ways, as today); build it so, and say in the report that R44 waits for her word.

**Call made mid-build, 12-25 13:07 (orchestrator, to t7764):** Hold after the floor and the hover counts: Anita has just answered, and the rule changes (a clicked one-way station adds only that station's direction; no neighbor is taken on its own). Finish the count you are running, write the numbers in notes/T-7764.md, change nothing more, and report 'Code written'. A new part of the plan comes.

**Call made mid-build, 12-25 13:31 (orchestrator, to t7764):** Round 4 of notes/T-7764-plan.md is approved by Anita (12-25 13:35) and replaces rounds 1 to 3; read master's copy. Build ONLY its step 1 now: the hover piece alone (a one-way station on an open line: the stored runs with the stop put into run 0 or run 1, at most 4 places priced where no train passes the station), WASM, and the counts on the four stops (Boston 50:4991, Hong Kong 61:1527, St Petersburg 60:3581 and 62:3828) against master in the same run. If any count or the instructions are over master's, build the plan's second form and count again. Then stop and report the numbers and which form; the plan's check is running meanwhile and may change later steps. Keep round 3's code that the plan's last section keeps; don't clean up the rest yet.

**Call made mid-build, 12-25 13:42 (orchestrator, to t7764):** Clean stop, thank you. The hover of a one-way station no train passes (Boston 50:4991) is with the planner; leave form 2 in the tree and don't work on it. Go on now with step 2 (the rule, the deletes, shift-click) and step 3 (saves) of Round 4 in master's copy of notes/T-7764-plan.md: it was updated at 13:55 with the check's findings (one function for a click on a stored stand-in, the shift-click table, the old saves rule right after migrate_runs without a level gate, t5066's setup), so read Round 4 again first. In step 2 way_limited in StopPlaces::new and new_ways becomes one_way_station(n). Saves is the riskiest part: run the held saves check on it and compare each line's stops in both directions before and after loading. track-rules.md rows R44, D4, R67 wait for Anita's OK: write them in your notes, not in the file. cycle_line in mend.rs is t7785's too and lands first: keep your change there small. Stop after step 3 and report the counts on the three passed stops again and anything a held save loses.

**Call made mid-build, 12-25 13:48 (orchestrator, to t7764):** The hover of an unpassed one-way station is settled: master's notes/T-7764-plan.md, Round 4, 'The hover', third form. Order now: step 2, then step 1b (third form in place of form 2, with its count run: the four stops plus Boston's click with no hover before it, master and tree together), then step 3 (saves). Boston's hover must be under master's, and the click not over master's click: if either misses, stop and report before step 3. Showing only the tag there waits for Anita's OK, so keep it in one place that is easy to change.

**Call made mid-build, 12-25 13:54 (orchestrator, to t7764):** Anita approved the wording of R44, D4 and R67 (master's notes/T-7764-plan.md, top of Round 4, with her words for --rules-ok). Put exactly those three texts in docs/track-rules.md with your step 2, and what they leave out in docs/track-and-service.md. E25 still waits for her.

**Call made mid-build, 12-25 14:10 (orchestrator, to t7764):** Both causes were read out: master's notes/T-7764-plan.md, Round 4, the bullets marked 12-25 14:20. Saves first: (a) in the load block after migrate_runs do run 1 only where the save stores a way back, partner_path goes, partner_back as on master; (b) resplit gets the stored way back again through Run0, only to ask which stops that way stands at, never to look for a neighbor (resplit, impact.rs, onetrack.rs); (c) stand-ins found on the routed way back are written to d.runs too. Then held-saves --landing: 11 saves, 0 failures. If L1 or L4 of the day-73 save still moves, print its two runs and paths after each load step once, as the plan says, and fix the first step that differs. Then the click: fill a line's end only when it is tried and once; quickest_runs hands its priced route on to commit_order under the same fresh test. Then the plan's count that settles the click: master's click at the nearest station with platforms both ways that line 50 doesn't pass and that lands between two stops with crossovers laid, against the tree at 4991. At or under it: go on with steps 4 to 6 of Round 4. Over: finish the saves, stop and report both. After that rebase onto master (T-7739, T-7802 and soon T-7785 are in; T-7785 owns cycle_line in mend.rs) and one full Rust run. The hover that shows only the tag still waits for Anita.

**Call made mid-build, 12-25 14:53 (orchestrator, to t7764):** Saves accepted. The click: go ahead with the cost check before autofill_in in quickest_runs, provided that check reads nothing autofill_in writes (say in notes/T-7764.md what it reads). Show it only skips work: the picked order and runs are the same on the four counted stops and in every order test. New bar for tree 50:4991 is 38 G (it should come to about 36.6 against 34.5 on master for a two-way stop); if it is over, stop and report. Then steps 4, 5 and 6 of Round 4. Don't wait for T-7830 or T-7832: they rebase onto you in stopMarkers.ts and the styles. Do the rebase last and once: when steps 4 to 6 are done, check whether T-7681 is on master (git log master --grep T-7681); if it is not, report 'Code written' with Fate: left: rebase, full run, and I review meanwhile. Row E25's new wording is still waiting for Anita; build it as planned and say so in the report.

**Call made mid-build, 12-25 15:28 (orchestrator, to t7764):** Stop here, please: the same four tests have failed four times, and each round adds production code (load.rs passes, resplit, onetrack.rs, plan_click) to satisfy one of them. Leave the tree as it is, add to notes/T-7764.md a list of every production change made since 'Before rerun 7' with the test it was for, and report 'Code written'. The planner reads the four and decides what is code and what is an outdated expectation; I resume you with that.

**Call made mid-build, 12-25 15:34 (orchestrator, to t7764):** The planner has settled the four tests: follow the six steps in notes/T-7764-plan.md, Round 4, section '12-25 15:40', in order. The t7618 expectation change (old [T B C D, D S C B T], new [T B C S D, D C B T]) is approved: the mirrored trip has the same track, stops and round trip. List it in the report. Remove the changes the section says go. If one of the four still fails afterwards, report its printed values and add no production code for it. When the code is written and check passes, stop and report 'Code written': your test cap is used up, so I run the changed tests for you with --force. After they pass: held saves (11 of 11, 0 failures) and the Boston 50:4991 click count (under 38 G) again, then rebase.

**Call made mid-build, 12-25 15:49 (orchestrator, to t7764):** I ran the changed tests: 114 passed, 3 failed (t6972 passes). The planner has settled the three in notes/T-7764-plan.md, Round 4, section '12-25 15:50: the last three failures': they are scenes and expectations, so no production code changes. The changed expectations written there are approved: (1) the kerbside scene checks that every run listing N arrives the way N serves (R44), and the count of 1 moves to the new scene; print the values it lists; (2) t5674's control without the empty construct_all; (3) t7618's pairs, old [P2 for P, B, D, P2 for P], new [P, B, D, P2, P], with the old shape kept in a second copy of the scene. As the section says, give the blocks that never ran their own test functions, so one run answers all. When check passes, stop and report 'Code written'; I run the tests with --force. If the printed values show a run arriving the way N doesn't serve, that is a real fault: it gets reported, not fixed.

**Call made mid-build, 12-25 16:35 (orchestrator, to t7764):** A planner ran the five failures and settled them: read notes/T-7764-plan.md, section '12-25 late afternoon: the five failures, run and settled'. It replaces what 15:40 and 15:50 said, and the planner left three small loop changes in your tree (wasm/platforms.rs, wasm/stop_places.rs, wasm/lines.rs) that you keep. Do its steps 1, 2 and 3 now, with the stop rule there, and then the test parts of step 5: the changed tests, the module tests, t6966_ghost_rows_are_the_clicks_rows. The changed scenes named in step 1 are approved; list each one old to new. T-7764 goes into the update after 0.5.2, so don't rebase onto master (step 4) and don't apply stopMarkers.patch yet, and leave the held saves and Boston for after the rebase. Other builders are finishing 0.5.2 on the same computer, so run one test command at a time. Report with 'Code written' when that is done, or stop and print as the stop rule says.

**Anita's calls, 12-25 about 10:13, in chat:** "yeah that makes sense. lets do the change. in a way that doesnt introduce any weird heavy checks as usual. / for fix on open: i guess so? is that a quick / harmless change?" So: (1) R44's new meaning and wording are yes. (2) Lines that already have the detour are put right on load, as step 3 has it: one extra route search for each such line and nothing for any other; if it turns out to cost more than that, stop and report. (3) No heavy checks: the new test walks only the path the line already has in hand. If the hover count on one-way track goes up, stop and report instead of adding a second way to skip places.

Read on master b538aca99, 12-25, and stop_places.rs in tree t7744, which lands first. One landing. The game runs behind it are in `artifacts/trainworld/scratch/t7764/` (`proof-*.txt`, `cause.mjs`,
`mates-*.txt`, `reload.mjs`: r1.txt, r2.txt, r1f.txt, r2f.txt), on master's built WASM.

### At the top (rounds 1 to 3; round 4 replaces it: saved detours are left as they are)
- **No line on the two player saves changes** (typical: 44 open two-way lines, 533 middle stops; big: 320 lines, 5,404 middle stops).
- **Other saves with the detour do change when loaded, with no edit by the player**, saves from current builds included: loading already
  re-splits lines whose stops serve one way (`settle_lines`, R44). On two shared networks that is 7 stops on 6 lines: Hong Kong 610;
  St Petersburg trams 14, 16, 28, 29, 33.
- **Anita said yes to both** (12-25): R44's new wording, and putting such lines right when a save is opened. Example: St Petersburg tram 33 at the
  Kryukov canal, whose outward trains go from 22.3 to 15.1 km and pass the stop.
- **This is what the spec already says.** `docs/track-and-service.md`, "Per-direction stops and smart allocation": the other way takes "the
  nearest station of the stop's complex whose platform its trains pass on their own track". The code doesn't check the passing.
- No goal is made less true, and there is no new refusal or rollback.

### Files of round 4
- `sim/src/track/runs.rs`: `autofill_in`, `resplit`, `resplit_routed`, `PathHint`, `seed_empty_lap1`; `path_stands`, `stand_in_to_stop`, `stops_on_route` (new)
- `sim/src/track/perdir.rs`: `one_way_station` (new); `way_group`, `serving_members`, `stand_nodes`; `serving_station` goes; `partner_back` as on master (`partner_path` goes)
- `sim/src/track/wasm/stop_places.rs`: `StopPlaces` (`short_list` goes), `new_ways`, `best_runs`, `add_stop_with`; the place by hop times (new)
- `sim/src/track/wasm/order_table.rs`: `HopTable`, its two searches from one station made callable; `quickest_runs` returns the route too
- `sim/src/track/wasm/lines.rs`: `click_path`, `add_stop_in`, `one_way_stop_in`, `served_both_ways`, `slot_cand`, `toggle_stops` (reads only), `passed_stations`, `stopped_at`, `tiers_in`, `loop_tiers`, `search_hint` goes
- `sim/src/track/wasm/platforms.rs`: `click_visit` (reader of `stand_nodes`), `commit_line_in`, `commit_order` (the known route), `plan_click`, `platform_reach_at`, the tree's `search_hint` call goes
- `sim/src/track/save/migrate_runs.rs`: `migrate_runs`; `sim/src/track/world/load.rs`: `reload_with`; `sim/src/track/world/impact.rs` and `wasm/onetrack.rs`: the way back given to `autofill_in`
- `app/src/map/stopMarkers.ts`: `tiersFrom`, the tag
- `docs/track-rules.md` R44, R67, D4, E25; `docs/track-and-service.md` "Per-direction stops" and "Stations on one-way track"; `docs/ui-building.md`, the shift-click paragraph; `changelog/next.json` by `changelog.py`
- Tests: `runs_tests.rs`, `wasm/perdir_tests.rs`, `wasm/stop_edit_tests.rs`, `wasm/station_join_tests.rs`

### Done
`agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `hover-count.mjs` on the four stops, `proof.mjs` C22 and S35, `edit-work.mjs` typical and big, one look at the tag in the
running game, `node trainworld/checks/gates.mjs --change fix`.

### Order, time, 0.5.2
Step 1 the hover where trains pass (done), 1b the third form for the rest (60 minutes), 2 the rule, deletes and shift-click (60), 3 saves (60), 4 G and loops (30), 5 the tag (20), 6 tests, docs, proofs (55): **about 4 and three quarter hours** from here, plus review.
It still fits before the evening of 12-27.
**Step 1b and the others:** it changes `best_runs`, `add_stop_with` and `plan_click`, which step 2 changes too (`stand_in_to_stop` is called first there, before any place is looked for), so the same builder does it after step 2. Step 3 (saves) is not touched. One detail for step 2: in the tree `StopPlaces::new` and `new_ways` ask `way_limited`; that becomes `one_way_station(n)`, so a four-track station still gets both ways. `one_way_kept` beside it stays.
**Smaller part of this round:** none alone. The rule without 3 drops directions in saves, and without 4 G misses stations.

### 12-25 15:40: the four tests that kept failing, and the code added for them
From reading the tree, nothing run. Where this section and a bullet of Round 4 differ, this section holds. Do the steps in order; the only stops are the ones named.

**Verdicts**

| Test | Code or expectation | Result to expect |
|---|---|---|
| `an_auto_stop_stands_at_the_complex_station_serving_its_way`, track made one way | **Code is wrong** (R44) | 1 run, as the test says |
| `t5674_reload_resplits_and_routes_predating_line` | Master's body holds, unchanged. Only the sub-cases Round 4 asked for fail (`drop_back` true; the reversed 0.4 line after it was never reached). **Cause not found by reading**; step 4 settles it | master's body as is |
| `t6972_refused_click_after_hover_reuses_its_answer` | **Scene is wrong**, code untouched | all of master's assertions |
| `t7618_a_bound_drops_no_winner`, one-way legs | **Expectation is outdated**; `same_pick` still holds | see step 3 |

**Step 1. A stop leaves the run its station no longer serves: one function, before the line is routed.**
- Why it failed: `rederive_ops` routes the line first, with N still in both runs. That finds a detour which does stand at N going the wrong way round, and `resplit` then sees nothing to drop. The checks added in `resplit` and `onetrack.rs` come too late, or are never reached.
- New function in `runs.rs`, given the runs, the stops and (where there are any) the two stored paths. It looks only at a middle stop, on an open simple line, that **both** runs make at its own node, one-way station, not pinned. A run loses its copy where:
  - the stop's stored side is known: the station serves the other side but not this one (`serves_way`, by `side == 0`);
  - the side is not known (a stop just read from an old save): the run's stored path runs and does not stand there (`path_stands`).
  - It never takes both copies: where both would go, both stay and the split decides as today.
- Two callers. `rederive_ops`, right before its last `route_once`, without paths; `resplit`, in place of the whole `cleaned` block, with its paths.
- A saved detour stays: both its copies arrive by the side the station serves. That needs no look at the path, so an edit elsewhere that breaks the path can't drop it either.
- **Goes:** the "path no longer runs" half of `resplit`'s check; the `serves_way` check in `onetrack.rs` `stop_valid`, if any of it is left (only a platform edit gets there, never a track's direction). `serves_way` in `perdir.rs` becomes `pub(crate)` for the new function.

**Step 2. `load.rs`: one method in place of four copies.**
- One method on `TrackWorld`: line data, which run, a path, the line's saved marks. It works out the wanted stops and the picks itself and calls `stops_on_route`. The wanted list has two forms: every stop the run should make, or only the one-way stops the run lacks (not marked `one`, stations on one-way track included).
- Three calls stay, each for a way known at a different moment:
  1. before `keep_backs`: the way out, and the way back where the save holds one (every stop);
  2. in the fill, where the saved way out no longer runs: run 0 against the saved way out (only what it lacks). L4 of the day-73 save needs it;
  3. in the fill, after routing: the routed way back (every stop), into `d.runs` as well.
- **Goes:** the pass after `keep_backs`, with `had_back`. It was added for `t5674`, didn't change its result, and the held saves passed 11 of 11 before it.

**Step 3. The place by hop times, and `t7618`.**
- The two results are the same trip mirrored. Old: trains go out to D, then on the way back run past D, round the loop, stop at S and pass D. New: they pass D on the way out, go round the loop, stop at S, and end at D. Same track, same stops, same round trip; one direction rides round the loop in both. So it is an equal choice, no wrong stop, and D4 (quickest round trip) is met. An equal choice stays on run 0 in `autofill_in` already.
- `one_leg` changes from `["T B C D", "D S C B T"]` to `["T B C S D", "D C B T"]`, for both running sides. `end`, `passed` and `legs` stay. The check that only line ends are filled in (`filled.iter().all(is_end)`) stays out: a place between stops is a candidate of its own now.
- In `unpassed_one_way_places`, compare the extra time in whole milliseconds, so rounding can't pick the direction. Equal: a line end first (as `beats_choice` has it), then run 0, then the earlier place.
- `plan_click`: the first place whose pinned runs can be priced wins; the second is looked at only if the first has none. No comparing of two places by price (the added `take(2)` into one `pick_best_runs`): the button then gives the same place as the click, and pays for one.
- **Stays:** no turn charged at a line's first stop (`k == 0`), since the stored time doesn't hold one either; `stand_in_to_stop` before "Off" in `plan_click`, which the second-click table asks for; the end place's search and hops by the station's other side, since a train that turned there leaves by it; `dry_click` giving no rows where the hover skips its dry run (`lines.rs`), as "The hover" has it.

**Step 4. `t5674`.**
- Keep `drop_back` false, the predating save, and "a neighbor never listed is still passed".
- For the case without a stored way back, first add one control to the same run: the same scene and file with PE **not linked** to PW. No neighbor can come into it, so this rule does nothing there. Print for the control and the failing case, from the fill: does the way out run, was a round trip found, is its way out the stored one, does the check pass.
- **Control broken too:** the scene can't be opened without a way back whatever this rule does. Take out `drop_back` true, the reversed 0.4 case and the control. Lines without a stored way back stay covered by the day-73 save (L1, L4) and `t7526_a_04_stop_on_one_way_track_stays_one_way`.
- **Control runs:** the stand-in breaks the line. That is a real fault in step 2's third call. Stop and report the printed values; add no code for it.

**Step 5. `t6972`: two scenes.**
- Part 1 (hover, then the refused click) keeps the tree's split spur, where B serves both ways and only the track to it is one way.
- Part 2 (another eastbound platform) and part 3 start from a new scene, exactly master's: the spur to 3800, B at 3400, both its tracks eastbound, then master's lines unchanged. In the tree's scene the track set two-way is the approach, not B's own, so B's line has no way back and its stop no platform to compare with.

**Step 6. Checks, in this order:** the four tests; the module tests; `held-saves.mjs --landing` (11 of 11, 0 failures); `hover-count.mjs --click` on Boston 50:4991 (under 38 G, was 36.6) and the four hovers. If one of the four tests still fails, stop and report its values: no new production code for a test.

### 12-25 15:50: the last three failures
From reading the built tree, nothing run. No production code changes: all three are test scenes or expectations. Where this section and 15:40 differ, this one holds (it replaces 15:40's verdict that the first test's number was right for its scene).

| Test | Cause | Old | New |
|---|---|---|---|
| `an_auto_stop_stands_at_the_complex_station_serving_its_way`, track made one way | the scene can't show the rule | 1 run stops at N, on the kerbside scene | 1 run, on a new scene; on the kerbside scene, every run that stops at N arrives the way N serves (no count) |
| `t5674_reload_resplits_and_routes_predating_line`, control | a Construct with nothing planned | returns 0 | the call goes |
| `t7618_a_bound_drops_no_winner`, ring with its first stop moved | the approved rule itself | `[P2 for P, B, D, P2 for P]` | `[P, B, D, P2, P]` |

**Step 1. `an_auto_stop…`: a scene where the stop really loses a direction.**
- What the code does, edit by edit. If the way back passed N against its new way, its path breaks, the line reaches `affected_lines`, and both `resplit` and `rederive_ops` take N out of the way back (its stored side is known). Nothing after them puts it back: `autofill_in` keeps both only where both are listed, and no longer looks at linked stations. The result would be 1.
- So 2 means the way back never passed N that way. On the kerbside scene N's track joins only the eastbound track of each double (by which the joins gave it its way), so a way back can stand at N only by turning round and coming through eastbound. Making the track one way eastbound changes nothing for it: the path still runs, both copies stand where N serves, and `drop_unserved_one_way` rightly leaves them. That is a detour the line already had, and Anita's answer for those is "leave them". R44 is met.
- This is worked out from the code, not seen. The run below shows it.
- Kerbside block: keep the two edits and the "two-way leg serves both runs" check. In place of the count of 1, assert R44 itself: for each run that lists N at its own node, its side is below 2 and `serves_way` is true for that side.
- New block, both running sides: single track 0 to 2000 and 4000 to 6000, joined by two single legs bowed 400 m north and south, with the bend points of `split_doubles`. One-platform stations P at 500 and Q at 5500, and N at 3000 on the north leg. No links. Set both legs to both ways (3) and construct. Line P, N, Q. Assert N does not count as one way and both runs stop at it. Then set the north leg one way, west to east. Assert N is one way, the line is not broken, the run toward Q stops at N, the run toward P doesn't. The way back has the south leg, so no detour is needed.
- Print once, in both blocks, before and after the last edit: running side, the leg's way, `serves_way` of N both ways, each run as (node, side, pin), whether each stored path runs, whether the line is broken.

| What the run shows | Meaning |
|---|---|
| Kerbside assertion holds, new block gives 1 | settled; take the prints out |
| Kerbside: N's side is 2 or more in a run | the stop was never settled, so the function had no side to go by: a real R44 fault. Stop and report |
| Kerbside: the side is known and N doesn't serve it | the copy came back after the drop: a real R44 fault. Stop and report the runs before and after |
| New block gives 2 with N one way | same as the row above. Stop and report |
| New block: N isn't one way, or both runs didn't stop at it before the edit | the scene is wrong, not the code. Report what was printed |

**Step 2. `t5674`: no Construct after the stations.**
- The stations and track are built by the one Construct before the control. A rail line plans nothing by itself, so the next Construct has nothing to do and returns 1.
- Take out three calls: in the control, in the `drop_back` loop, and in the reversed 0.4 case. The one after the stations stays.
- In the control, put the line's saved runs and way back in again before it is removed, as the loop does.
- Then 15:40's step 4 applies as written: control broken too, take out `drop_back` true, the reversed 0.4 case and the control; control runs, stop and report the printed values.

**Step 3. `t7618`, ring with its first stop moved.**
- Each pair is (station the train stands at, station it serves) for run 0, in order. It is no count of searches and no cost, so the 38 G bar has no part in it. 8 is P, 9 is P2, 5 and 7 are B and D.
- Old: a click on P2 moved the loop's first stop from P to P2, since P2 is linked to P. New: P keeps its stop and P2 is added right before it, where trains pass it. The loop is closed, so P stands at both ends of the list: five entries.
- None of 15:40's steps moved it. It is Round 4's rule: `stand_nodes` no longer lists linked stations, so the click no longer takes P2 for a platform of P. It only shows now because the test used to stop earlier. The new list is right: P2 is another station, and a click adds the station clicked. R67 is about another platform of the same station.
- Expectation: old `[(beside, first), (st_b, st_b), (st_d, st_d), (beside, first)]`, new `[(first, first), (st_b, st_b), (st_d, st_d), (beside, beside), (first, first)]`.
- The scene must still give the floor check a lap that starts and ends at another station than its first stop is listed as; older saves hold those. So use two copies of the scene. On one, click and assert the new list. On the other, don't click: write P2 for P into both ends of run 0, picked, with the last stop's side, route it on the track and apply it as `store_stand_in` does. Assert the old list there, and give that copy to the checks after it, unchanged.
- If that copy doesn't keep the old list, stop and report it. No code for it.

**Step 4. One run that answers everything.** Parts of these tests have never been reached: in `an_auto_stop…` the saved detour and the two-way loop, in `t5674` the loop and the reversed 0.4 case, in `t7618` everything after the moved ring. For this run only, put each unreached block of the first two in a test function of its own, so one failure doesn't hide the next; put them back after. Then the checks of 15:40's step 6 in their order: held saves 11 of 11 with 0 failures, Boston 50:4991 under 38 G.

**Can it be settled today?** The third, yes. The second, yes: either result of the control has its next step. The first, yes if the run shows the first row of its table. If it shows an R44 fault, or a block never reached before fails for a reason not written here, leave T-7764 for the next update: that would be a new cause, and the cutoff is the evening of 12-27.

### 12-25 late afternoon: the five failures, run and settled
Eight single-test runs in tree t7764, with prints, both running sides each time. Where this differs from 15:40 and 15:50, this holds. T-7764 goes into the update after 0.5.2.

**Four of the five are the scene. One is the code: two-way loops.** The kerbside failure is not the R44 fault that 15:50's table made of it.

| Failure | Verdict | What was printed |
|---|---|---|
| kerbside, `an_auto_stop…` | scene | N is taken out of run 0 (`d0=true d1=false`, candidate `[P,Q] / [Q,N,P]`), then no route is found (`found=false`). The line is left broken with its old stop list |
| single legs | scene | with the stations added inside their track piece: both runs at N before, one run after, not broken |
| two-way loop, one-way click | **code** | clicking RM turns the loop into `[A,D,C,B,RM]` four times over, or `[A,RE,A,D,C,B,RM,B,C,D,A]` with new crossovers |
| `t5674` drop_back | scene | the line runs, its way back passes PW, PW isn't stored. The migration gives `[W,PE] / []`: the last stop is lost before any stand-in is looked for |
| `t5674` reversed 0.4 | scene | with the saving world's runs and way back put back after the save: `[E, PW for PE, W] / [W,PE,E]`, as expected |

**Kerbside, in full.**
- Which step leaves run 0 at N: none puts it back. The re-route after the track edit takes N out, finds no way to run the result, and leaves the line as it was, broken. No train runs, so nothing arrives at N the wrong way.
- Why no route: the line was laid while N's track was two-way and never needed crossovers at P and Q. Once that track is one way, any split needs trains to turn there.
- Master: its own split (S standing in for N on the other run), routed by hand in the same state, isn't found either (`found=false`), and is found once the crossovers exist. So master's line should break here too. Worked out in the tree; master itself was not run.
- What a player sees: the line shows as broken after the track is made one way. When crossovers are laid at the ends (the scene does it with a second line), it mends by itself and stops at N in one direction only.
- 15:50 was wrong on two points: the way back did pass N, and a line left broken was missing from its table.

**The loop fault.**
- Which step: the click finds the right lap and the right place. Then the commit rebuilds both laps from the line's single list of stops (`routing_base`, `simple_split`). One list can't say "only the other lap stops here", so RM lands in the lap that passes it the wrong way, and the router adds turns or extra laps to reach it.
- Two more ways into the same fault: adding any two-way station to a loop that already has a one-way stop on its second lap, and taking a stop off such a loop (five times round).
- Master: with Round 4's lap insert switched off, RE then RM gives the same reversing line, and the code that rebuilds loops is unchanged from the merge base. So master very likely has it when a loop gets one-way stations on both laps. Not run on master. The four-times-round result on a first click is Round 4's own.
- What a player sees: one click on a one-way station makes the loop's trains reverse at stations and builds crossovers they didn't ask for, or lists every stop several times.

**Tried and left in the tree: edit a loop's laps as they are stored.** Three small changes, no new rule row (R44 and D4 cover it):
- `wasm/platforms.rs`, `routing_base`: a loop with two laps isn't rebuilt from the one list.
- `wasm/stop_places.rs`, `loop_lap_insert`: takes any station the laps pass, where they pass it. A two-way station needs both laps to pass it; otherwise the ordinary search places it. The one-way-only condition is gone.
- `wasm/lines.rs`, `removal_runs_in`: a loop that still closes without the stop just loses that stop.
- Printed with all three: RE and RM in either order, then a two-way station X, take out and put back RE or RM, take out X, take out and put back C, take out A (the loop's first stop). Every step ends unbroken, once round, RE only in lap 0 and RM only in lap 1. The loop at the end is the same after save and load.
- Tried and dropped: a rule in `autofill_in` keeping a one-way station in its lap (it gave more extra laps), and one pass for stand-ins at the end of loading (it never fired).
- On the cleaned tree, `t7764_tmp_two_way_loop_one_way_click` and `a_loop_with_a_way_back_of_its_own_runs_both_ways` pass. No wider run was made.

**Does Round 4's model hold?** Yes: a click adds only the station clicked. It holds for open lines as built. The part that changes is loops: until now they were still rebuilt from one list after the click. Now an add or a removal on a two-lap loop touches only that stop. The load code stays as it is; lines saved without a way back stay covered by the day-73 save and `t7526`.

**Steps left**
1. **Settle the scenes.** Kerbside: only a line that runs has to meet R44; let the line break, lay crossovers with a second line, and expect one run at N once it has mended. Single legs: add the stations inside their track piece. `t5674`: take out `drop_back` true and its control (15:40 said so already); in the reversed case put the runs and way back back after the save.
2. **Merge the temporary tests.** Each `t7764_tmp_*` goes back into the test it came from or goes out, with `print_r44`. The loop part gains the clicks listed above.
3. **One open question on loops:** a track edit beside a loop that has RE in one lap and RM in the other. That path (`resplit`) still fills from one list and was not run. If it reshapes the loop, give it the same treatment as `routing_base`: leave a two-lap loop alone unless a lap no longer runs. Compare with master in the same run.
4. **Bring the tree up to master**, then apply `artifacts/trainworld/scratch/t7764/stopMarkers.patch` once T-7832 is in.
5. **Checks:** the changed tests, the module tests, hover against click on a loop (`t6966_ghost_rows_are_the_clicks_rows`), held saves (11 of 11, 0 failures), Boston 50:4991 under 38 G and the four hovers.
6. **Code review**, then landing. E25's wording still waits for Anita.

**Stop rule:** a test that fails after step 2 and passes on master in the same run is printed first, as here, before any code is changed for it.

**Estimate:** one builder session, about 2 to 3 hours, most of it test runs and the held saves. If step 3 shows the fault, one more hour. This is a judgement: the wider tests haven't seen the loop changes, and they are the likeliest place for a surprise.

**Left changed in the tree by this diagnosis:** the three loop changes above; `stopMarkers.ts` back at its merge base and a note about it in the tree's `notes/T-7764.md`. All prints and the diagnosis test are out, checked against a diff taken before they went in.

### Is round 3 a step or a detour?
**Mostly a detour, and skipped: she confirmed this round (12-25 13:35).** Round 3 is about choosing a good neighbor; her rule chooses none.
- **Kept from the tree:** `path_stands`, `resplit` being given both stored paths, "does a stored path pass the clicked station" (now decides which stations go by the hop times), `hover-count.mjs` and its counts.
- **Changed:** `new_ways` (the other run may always pass), R44, the docs paragraph, expected test results.
- **Deleted:** the function that picks a neighbor, the unpassed flag from `search_cycle`, the way-back search for stand-ins, the loop laps' passing test, the stored pick of round 2 B, the fresh-route repair.
- **No way back to round 3:** the rule is approved, and only the hover of a station no train passes was open (12-25).

### Round 2: after the code review (replaced by round 4, kept for the record)
Both findings hold. Neither needs a new search on a hover, a new saved field or a save level.

**A. A loop's second lap (finding 1).** The line's stored return path is the way without the stop, so use that.
- `PathHint` gets one variant that shares `Search`'s arm and also carries that path: `d.back`'s path where `Network::path_runs` accepts it. The
  callers that change an existing line's stops give it: `slot_cand` (hover and click), `refill`, `set_stops_data` and `one_way_stop_in`'s `keep_in`.
- `autofill_in` reads it only when the new order is closed and only for run 1. It must not take the empty second path a closed `Search`
  or `BackHint::Search` returns as "passes nothing".
- **Where a closed order has no usable stored return** (a new line made from a whole list, a broken loop, a two-way loop from a one-way one), run 1
  takes the nearest serving neighbor, as on master. So a detour can still arise there.
- An open line being closed has its return path stored too, which is lap 1 but for the closing hop.
- Limit: if the whole stop list of a loop is replaced at once, the stored path is of the old list. It can pick or skip a neighbor wrongly there;
  the player can click the neighbor.
- Cost: no search, one walk along a stored path. Stop rule: in one test run, `take_search_counts` gives the same counts for a hover of E on the
  loop with M linked as with M unlinked (where no stand-in is asked for, so the work is master's). If linked costs more, loops keep master's answer
  for lap 1 and this plan is changed to say so.
- Seen in saves: Hong Kong, St Petersburg and the two player saves have 15 loops, 8 of them two-way, and none of the two-way ones lists or passes such a station. No
  hover on a save shows this case, so the test scene is the check.

**B. A stop the player asked to be served both ways (finding 2).** Store the ask as what it is, a pick (`Pin::Pinned`), which saves already hold and
every fill keeps (`pinned_in`, goal Track 6). The stop list's track chip stores its choice this way (`set_stop_pick`).
- `one_way_stop_in`, the branch that adds the missing run through `served_both_ways`: where the station is `way_limited`, build two candidates and commit
  the quicker by `choose_runs_in`, as the branch above it does: the added run stops (1) at the neighbor, or (2) at the listed station itself by the side
  the kept run uses. Both are pinned with their side. That is the same choice the route makes today, now remembered. If neither
  has a price, commit (1) as an Auto stop, as today. An ordinary two-way station stays Auto.
- `resplit`'s fresh-route test (step 3) becomes: a `way_limited` stop between the ends that both runs make, where **both stand at its own node or
  either copy is pinned**. The stored path of such a line has the turn in it and reads wrongly. Seen on master: tram 28 with its other way picked by the
  chip lost its own platform's direction after a save and load (`a1.txt`). With a fresh route the pick stays and the other run is read right (by reading).
- So from now on an Auto stop at its own node in both runs is never a player's ask, and putting it right on load and on edits stays as built.
- **Why not "only once, when an older save is opened"**: a save does say its level (`net` level in `decode.rs`, now 114), so it could be done. It would not be
  enough: adding any other stop to the line fills every stop again and drops the player's direction, with no load involved.
- **Older saves**: a stop on one-way track that the player shift-clicked to both ways, and that trains reach by turning back, looks exactly like the
  fault. It is put right on opening and stops being served that way. The player can shift-click it again, and then it stays.
- Cost: one shift-click prices two ways, not one. One search per load, and per edit touching it, for a line with such a pick. No hover cost.

**C. Texts (finding 3).** `docs/track-and-service.md`, same paragraph: "the run its station doesn't serve goes round by the other station" becomes "the run its
station doesn't serve stops at its stand-in, or passes where it has none"; add that a shift-click to both ways is kept as a pick. The
`resplit_routed` comment: "and the routed runs split the settled candidate the same way".

**Tests for round 2**, in the same two tests' files, no new test name needed:
- R44's test: a loop case on `scenes::double_ring()`, both running sides, with E and linked M each on one track of the ring. A click on E gives lap 0 at one and lap 1 at the other, as
  on master; with M off the ring, lap 1 passes. The hover's search counts are the same linked and unlinked.
- `t3348_split_legs_stop_each_way_on_its_own_leg` keeps its results. Add a shift-click to both ways where turning back to E is quicker than reaching M: both runs
  still make the stop after another stop is added, after an edit touching E, and after a save and load. The same with M picked by the chip.
- If either scene can't be built in 2 tries, stop and report the shape needed.

**Added time**: about 45 minutes. The hover count on the Boston save is still owed before landing.

### Round 3: the floor (replaced by round 4 unless its last section says otherwise)
**Decided: a neighbor has to be passed only where the line's trains already pass the stop itself. A stop that neither run passes is filled as on master.**
Then `new_ways` can ask for the partner there again, Boston 50:4991 keeps master's answer and work, and `t7618_a_bound_drops_no_winner` keeps its expected fill.

**Why not an exact floor for each place.** The reading is right: the other run's route is the same for every place, so what it passes is known from the
line's stored paths with no search. But it can't help here. Line C passes neither 34th St nor 35th St, so the exact answer for the other run is "may
pass" at every place, which is the floor the builder already has. The same holds in `t7618`'s one-way legs: the line ends at 1,300 m and the legs start at 2,000 m.
Those places are filled in because one run going out alone is a real, cheaper candidate. By reading, most of the gap from floor to price is that the floor may
run track against its way (`undirected_steps`; it has to, for stub turns and new crossovers). Closing it needs a second way to skip places, which this plan rules out.

**What it means in the game.**
| | 34th St goes | Trip | Served |
|---|---|---|---|
| master, and this round | at the line's end | +7,107 s | both ways |
| rule as worded in rounds 1 and 2 | between 81st and 72nd Street | +2,077 s | way back only, which grows from 34 to 97 km |

The second is quicker, but one way of the line makes a 62 km detour and the other never stops. It costs 108.8 G against 8.3 G per hover. The six lines this task is
about are all of the other kind: one run already passes the stop, so they come out as proved. This keeps a player's click on a one-way street pair the line
doesn't use yet working as it does today: both ways move there.

**What to build**
1. `runs.rs`: one function picks a new stand-in: given the serving members nearest first, the run's path, and whether the stop is unpassed, it gives the first member not
   taken that is of the same station, or that `path_stands` on the path, or any where the stop is unpassed. `pick_alt` and `new_ways` both call it. That is the one owner.
2. Which paths it asks (`SearchWithBack` carries both stored paths, and gets a name that says so; `search_hint` still decides whether they are usable, now by `path_runs` on both):
   - **A stop not on the line yet, with usable stored paths:** the stored ones. Unpassed means `path_serves` is false on both. So hover and fill read one fact, whatever the place.
   - **A stop already on the line, or no usable stored paths** (new line, broken line): the route `search_cycle` finds. Unpassed means it had to send a run there, which its loop
     already works out; it hands that back. No search is added. This keeps a line with such a stop from losing a direction at the next edit.
   - **`Run0` and `Stops`:** the given path has the stop on it, so a new stand-in must be passed, as built.
   - **Closed orders:** a run passes a neighbor if either stored lap does. `slot_orders` also tries a circle's stops reversed, where lap 1 runs as the stored lap 0 did, so
     round 2's "lap 1 asks `d.back`" reads the wrong lap there and could prefer a reversed loop that drops the neighbor (by reading). Platforms serve one way, so asking both laps is safe.
     Unpassed is asked of both laps too. Loops have no floors, so `new_ways` doesn't matter to them.
3. `stop_places.rs` `new_ways` is master's again (`beside`, `alone`, the `leg_heading` partner), with the partner chosen by the function in 1 from the line's stored paths, for each run its own.
   - **The other run may pass (None)** where no member is chosen, for `exact` and `no_pick` (`slot_cand` drops new stand-ins), where the complex already has a stop
     or stand-in on the line, and where the stored paths aren't usable. None is always a true floor, only a looser one.
   - So the list stays one per station. No list per place is needed: the same function with the same paths fills every place.
4. `docs/track-rules.md` R44 (30 words): "A run an Auto stop's station can't serve keeps its stand-in, else takes the nearest it passes (any if neither run passes the stop), unless a
   listed stop serves it." `docs/track-and-service.md`, same paragraph: one sentence saying the same. The changelog item stays true.

Nothing else of rounds 1 and 2 changes.

**Checks**
- `hover-count.mjs` on Boston 50:4991: same answer as master and the same counts of `autofill_in`, `plain`, `rcs` and `floor`. Instructions reported; what is added is a few walks along stored paths.
- The same script for stops a run does pass: `60:3581` and `62:3828` on the St Petersburg save, `61:1527` on the Hong Kong one. The answer may differ (that is the fix). The floor is
  looser there where the neighbor isn't passed, so counts can rise. **If any count is over master's, report both and stop.** I can't tell the number by reading.
- `t7618_a_bound_drops_no_winner`: all its present expectations unchanged. Add two scenes to it, both running sides: the line of `t3348` (one-way legs, both passed) and the R44 test's line with M
  linked but not passed. `same_pick` (bounds on, off, checked) must hold in both; report which places are filled in and what the platform buttons give.
- R44's test gets two cases: a line that passes neither of a linked pair of one-way legs, with a stop beyond them, gets both when one is clicked, as on master, and still has both after another stop is
  added and after a save and load; a two-way loop entered in the reversed order keeps both laps' stops.
- `proof.mjs` C22 and S35 again: same results as the builder's last run.

**Asked and answered 12-25 (round 4):** when you click a one-way station the line doesn't run past in either direction, should trains keep going there both ways, as today? The other choice sends only one direction there. On the
Boston save that adds 35 minutes to line C's round trip where today's answer adds 118, but one direction makes a 62 km detour, and hovering gets 13 times as heavy. I'd keep today's.

**Added time**: about 40 minutes.

### The cause (run)
A stop whose platform serves one way gets a stand-in for the other way: `autofill_in` (`pick_alt`) takes the nearest station of the complex
that faces the right way, wherever it is. If it is on a street the line never uses, the route has to go somewhere to make the stop. A
stand-in also counts as served at the listed station itself (`Stand::matches_node`), so the quickest answer is often to run on, turn round
and come back to the listed station the other way. `settle_auto` then writes that down, and the stop reads as served both ways at one platform.

Test: in memory, set the stop's station apart from its neighbors, take the stop off the line and put it back.

| Line, stop | Nearest stand-in, passed? | Out km now | Out km, no such stand-in | Then stops |
|---|---|---|---|---|
| Hong Kong 610, Leung Choi Lane | 79 m, no | 16.99 | 13.72 | out at Tai Hing (North), 83 m, which it passes; back here |
| tram 16, Lermontovskij prospekt | 104 m, no | 14.76 | 14.36 | back only |
| tram 28, 13-ya Krasnoarmeyskaya | 115 m, no | 18.36 | 18.01 | back only |
| tram 33, Kryukov canal | 120 m, no | 22.32 | 15.08 | back only |
| tram 14, Rizhskiy prospekt (tram 14's rows: one stop after the other) | 106 m, no | 24.64 | 18.62 | out only (back 17.64 to 16.63) |
| tram 14, Staro-Petergofskiy | 99 m, no | 18.62 | 17.39 | back only |

- Tram 29 has tram 16's stop: back 13.85 to 13.45, then out only. The 8th is tram 14's Klinicheskaya ulitsa, whose stand-in is
  really used but not passed: out 24.64 to 17.84, then back only (with the one stop changed). All three of tram 14's together: 16.61 out, 16.63 back.
- **Deciding again from the saved detour can make a line worse.** 610's way back passes the platform and its way out makes the detour. Re-split
  from the stored path with no usable stand-in, it kept the 16.99 km way out and the way back lost the stop. Split from a fresh route without
  the stop, all 6 lines came out right and stayed so through two saves and loads. Hence step 3.
- The other 4 stand-ins on the two networks are all passed already and stay.
- **T-7764.md was wrong on two points**: the cause is not a failed match against the route, and 610's stop is Leung Choi Lane, not
  Shek Pai (Shek Pai has platforms both ways). TASKS.md's context names Shek Pai too.

### The rule (replaced by round 4, as are "What changes", "Deletes", "What the player will see", "Tests" and "Estimate" below)
**A run gets a new stand-in only at a platform its trains already pass on their way, or at another platform of the same station; otherwise
that run passes the stop.** Round 3 adds: where neither run passes the stop itself, the nearest will do, as on master.

- "Already pass" is asked of the route found without the stop, which `autofill_in` has already searched (`PathHint::Search`).
- **Same station counts without passing**, since a four-track station with platforms on its inner tracks is one station to the
  player: the run may change pair to reach it (`t4909_tap_on_the_other_nodes_moves_the_forward_run`).
- A stand-in already stored stays, as today: it may be one the player asked for by shift-click (goal Track 6). So a saved tram 14 keeps
  Klinicheskaya ulitsa's (about 0.8 km) until that stop is taken off and put on.
- "Unless another listed stop serves that way" is still judged over the whole complex, before the passing test.

Nothing simpler works: dropping stand-ins breaks one-way street pairs, which want one stop on both legs (T-3960). Making a stand-in
count only at its own node (`matches_node`) would send trains down the other street or leave the line with no route.

**Track rules: 0 added, 0 removed, R44 reworded** (30 words; round 3 has the wording to use):
"An Auto stop whose station can't serve a run's direction uses the stand-in it had, else the nearest the run passes in its complex, unless a
listed stop serves it."

### What changes
1. `runs.rs` `autofill_in`, `pick_alt`: the new-stand-in branch also asks whether run `r` passes the member. One small helper beside
   `stand_at` answers it with `stand_at` itself (R24's owner: right track, right side) over that run's path; `station_of` equal also passes.
2. `runs.rs` `PathHint::Run0` carries run 0's path and either run 1's path or the view to search it in, as run 1's stand-ins need run 1's route:
   - `resplit` takes both paths; `resplit_routed` passes `base` and `cy_runs` whole.
   - `impact.rs`: the stale check (`resplit`) and the refill of empty runs pass the return they have (`back_path`, `runs[1]`).
   - `onetrack.rs` passes `back_path`.
   - No return known (`load.rs` filling an old save's return; the test helper `cycle_line`): `autofill_in` searches for one with the lists `Search`
     uses, only when some stop needs a stand-in. `load.rs` gives the line's own `view` (`View::of_built`), so a built line's return is not
     looked for on blueprint track. The saved way out is kept as it is.
3. (Widened by round 2 B.) `runs.rs` `resplit`: a line where a stop between the ends serves one way (`way_limited`) yet both runs stand at its own node is split with
   `PathHint::Search(view)`, not from its stored path, which has the detour in it. `resplit_routed`'s checks stay: it must route and be no slower.
4. `runs.rs` `seed_empty_lap1`: its `!d.exact` branch goes, in this landing, as it is a `Run0` call with no return. It can't be reached: `impact.rs`
   calls it only for a loop, and `load.rs` only for a loop or an exact line (both read on master). Its `cx` parameter goes too.
5. `stop_places.rs` `new_ways`: see round 3.
6. `docs/track-rules.md` R44; `docs/track-and-service.md`, that same paragraph: add "or another platform of the same station", that a
   stored stand-in stays, and step 3.

`served_both_ways` (shift-click) still finds the nearest serving station, passed or not: there the player asked (round 2 B). `stop_ways` is unchanged:
it offers the complex's platforms, but shows no chip where run 0 neither passes the stop nor has a stand-in (as on master). Waypoints have no stand-ins, so nothing changes for them.

### Readers (grep, master; of the older rounds)
Owner of the stand-in choice: `autofill_in`.
- `serving_members`: runs.rs:801 (owner), perdir.rs:135 (`serving_station`), perdir.rs:519 (`stop_ways`, choices), wasm/stop_places.rs:81 (`new_ways`,
  stays, round 3); test runs_tests.rs:756. `serving_station`: wasm/lines.rs:1529 (`served_both_ways`). `one_way_kept`: wasm/stop_places.rs:71
- `PathHint::Run0`: runs.rs:626, 729, 1134; wasm/mend.rs:346; wasm/onetrack.rs:235; world/impact.rs:432; world/load.rs:163; tests runs_tests.rs:440, 743, 768, wasm/balloon_tests.rs:270
  (it has `cy.runs[1]` in hand)
- `resplit`: runs.rs:1153, 1180; world/impact.rs:298; tests runs_tests.rs:795, wasm/stand_in_tests.rs:115
- `resplit_routed`: world/impact.rs:392, 433; world/load.rs:9; test runs_tests.rs:624
- `seed_empty_lap1`: world/impact.rs:364; world/load.rs:177, 251 (all three drop `cx`)
- Callers with `PathHint::Search` need no edit, but for the four in round 2 A (wasm/lines.rs:69, 1125, 1513, 1621): net/cycle.rs:217; net/edit.rs:487, 491; wasm/crossovers.rs:873; wasm/gap.rs:540; wasm/lines.rs:69, 100, 240, 818,
  1125, 1482, 1513, 1621; wasm/order_table.rs:584; wasm/platforms.rs:513, 644; wasm/stop_places.rs:97; world/load.rs:249. `Stops`: wasm/route_search.rs:117.

### Deletes
- `PathHint::Run0` with one path. No second form stays.
- `seed_empty_lap1`'s `!d.exact` branch and its `cx` parameter.
- No save format change. Saved detours are put right by the re-split loading already does.

### What the player will see
- Trains no longer run past a one-platform stop, turn and come back for it. The stop shows as served one way (half dot), or both ways where
  the trains already pass a neighbor that serves the other way.
- A line already carrying the detour comes right when its save is loaded or at the next change to its stops.
- **Known limit**: if the way back would rather use a third track, that direction now passes the stop, where today it is pulled over to the
  neighbor. The player can click the neighbor to list it too.
- No in-game text changes. Changelog, one raw item: "Trains no longer take a detour to serve a stop that has a platform on the other track only."

### Edit time and derived state
- One walk along a route already in hand, only for a stop that needs a new stand-in. Step 3 adds a search on an edit only for a touched line
  still served both ways at a one-way stop, which the player saves have none of. Loading adds one search per such line, and per old
  line whose return is missing and that has a stop needing a stand-in.
- Hover: the counts asked for are in round 3. T-7724 got line 50 on the Boston save
  from 45 places to 1. The worker writes its own count, `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7764/hover-count.mjs`, against the
  WASM interface, the way `scratch/t7744/loop-hover.mjs` does it: hover (`click_path`) station 4991 for line 50 on
  `C:/Users/anita/projects/maps/artifacts/trainworld/feedback/discord/bug-reports/1585459668912832625-1-trainsworld-boston-day-1287.save`, in master's build and the tree's, printing instructions, `autofill_in` calls
  and whether the answers match. If the tree does more work than master, report both counts and stop there for the orchestrator's call.
- `node trainworld/checks/edit-work.mjs <tree> --saves typical`: no more work than master in the same run.
- Derived state: none.

### Tests
Extend `runs_tests.rs` `an_auto_stop_stands_at_the_complex_station_serving_its_way` (R44's row, so no new test). Fixture: its own `double_line()`
scene with E on one track, both running sides. Build the linked neighbor M on a separate double track beside the line, joined to it
further along, so trains could reach it but don't pass it. Show:
1. With only M, E is in one run, and both runs are as long as the same line's without E. On master this fails: say what master gave.
2. With M nearer and W on the line further off, the return stands at W (the 610 case).
3. The same runs come from a new line, a click that adds E, and setting the whole list.
4. A stored stand-in at M stays after another stop is added.
5. A line saved with the detour (E in both runs) loads as in 1, whichever way the detour runs; the way that passes E's platform never loses E.

If 1 doesn't fail on master within 2 tries, stop and report the shape needed.

Must stay as they are: `t3348_split_legs_stop_each_way_on_its_own_leg`, `t3348_one_track_pair_on_double_stops_both_ways`,
`t4909_tap_on_the_other_nodes_moves_the_forward_run`, `t5674_resplit_invariant_across_leg_flips`, `t5674_reload_resplits_and_routes_predating_line`,
`t7526_a_04_stop_on_one_way_track_stays_one_way`, `t7661_the_other_lap_closes_at_a_platform_it_can_stop_at`. If one changes, stop and report old and new.
`t7618_a_bound_drops_no_winner` keeps its present expectations too (round 3).

Then one game run in the tree, by full path (`proof.mjs` now takes the WASM folder as its last argument):
- `node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7764/proof.mjs C22 C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7363/community/5j8mn3wn-r4.save 61:1527 <tree>/trainworld/app/src/wasm/track`
- `node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7764/proof.mjs S35 C:/Users/anita/Downloads/trainsworld-saint-petersburg-day-5592.save 59:3263,60:3581,61:3263,62:3828,64:3491 <tree>/trainworld/app/src/wasm/track`

Each line's first row (as loaded) should already be without the detour; master's figures are in the table above. The conversion itself could only
be imitated, so a line that still has the detour as loaded, or serves its stop neither way, is a stop-and-report.

### Files of rounds 1 to 3
- trainworld/sim/src/track/runs.rs#autofill_in#resplit#resplit_routed#seed_empty_lap1#PathHint and the pass helper (new)
- trainworld/sim/src/track/world/impact.rs (stale check, refill, `seed_empty_lap1` call)
- trainworld/sim/src/track/world/load.rs (the old-return fill; the two `seed_empty_lap1` calls)
- trainworld/sim/src/track/wasm/onetrack.rs (one call)
- trainworld/sim/src/track/wasm/mend.rs#cycle_line
- trainworld/sim/src/track/wasm/lines.rs#one_way_stop_in#served_both_ways#slot_cand#refill#set_stops_data (round 2)
- trainworld/sim/src/track/wasm/stop_places.rs#new_ways
- trainworld/docs/track-rules.md (R44), trainworld/docs/track-and-service.md (one paragraph)
- trainworld/sim/src/track/runs_tests.rs
- trainworld/sim/src/track/wasm/perdir_tests.rs (round 2)
- trainworld/sim/src/track/wasm/stand_in_tests.rs (call shape only)
- trainworld/sim/src/track/wasm/balloon_tests.rs (call shape only)

Order: T-7744 lands first. In its tree `new_ways` and every `Run0` call are as on master; only `floors` and `choose` differ. Tree t7799 changes
track-rules.md: whichever lands second rebases.

### Done (replaced by round 4)
`agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, the two counts and the game run above,
`node trainworld/checks/gates.mjs --change fix`.

### Estimate
About 100 minutes, about 45 more for round 2 and 40 for round 3. The closest landing is T-7661 (98 lines added, 50 removed); this should be about that size. Builder: Neon. The parts to
watch are step 3 and the return search for old saves.

### Not asked for
Nothing.

VERDICT: simplest

## Production files

What is left after 2867ce9a0: the last step of t7526, whose old expected result R44 replaces (a shift-click at a one-way station is refused and changes nothing).

- trainworld/sim/src/track/wasm/conns_tests.rs#t7526_a_04_stop_on_one_way_track_stays_one_way
