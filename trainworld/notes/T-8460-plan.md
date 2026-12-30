# T-8460: a waypoint on a stopped line comes within seconds

After T-8418 (needs its `late_on_lap` and `Reach::Fails.late`). Read from master and tree t8418; nothing built. The only times are T-8418's: line 29 of Polska day 15922, native test build, crossovers off.

**Fault.** `price_vias` searches a line without a route once per place, without a limit, then tries a crossover proposal per place: 104 searches in 222 s, 32 proposals in 272 s, and stopped there. The waypoint then goes in unrouted at the place `added_behind` calls nearest in a straight line, for which no search was needed.

**Rule.** A line that has no route is asked once why. The waypoint goes where the refused trip already passes the clicked track; if it doesn't, to the nearest place in a straight line, as today. Only that one place is searched. It goes in whether or not the line then runs.
- My first proposal, the least `cycle_floor`, is wrong here. It counts track either way, so the same two stations out and back tie, and run 0 wins; Dębica's late hop is on run 1. Track on a long way can also lie next to another hop.

**How (`via_slot`, before `price_vias`).**
1. The line has no path: search it as it stands, without the new waypoint (1.8 s on line 29). If it finds a route (track changed, or an edit's view), price every place as today.
2. The search ends late with a trip in hand: `late_on_lap` hands back that trip and all its late hops, not only the first. Find the clicked spot on it, in the direction it runs. In a late hop: that is the place. Only in other hops, or nowhere: nearest in a straight line.
3. Ended by the early proof (`late_hop`), so no trip: nearest place. A long-way waypoint may then land in the wrong hop; the player drags it.
4. No way at all, not late: nearest place, no search with the waypoint. A waypoint can't make a way.
5. For a place from step 2: one search with the waypoint in. A trip: commit it as today. None: `Unrouted` with that place. Rows clicked from the list (`by`) and `WrongWay` keep their hop and refusal; the other run isn't searched, since a line without a route gave no trip there either.

**1. Stops: same rule, same task.** `price_slots` has the same loop: with no trip found there is no limit, so every place is searched and proposed for. `nearest_cut_off` already skips it, but only for a station proven cut off. A stop on the long way splits the late hop as a waypoint does, so the place is the late hop where the trip passes the station, else `nearest_runs`. Two differences: a normal line may still be put in order afterwards (R77), and platforms are filled as today. Not timed: time one stop click on line 29 first. If it is under 5 s, leave stops alone and say so in the report.
**2. Line 29's two hops.** Its search has a trip in hand, so step 2 applies: Kielce's long way gives Śródmieście to Szydłówek (run 0), Dębica's gives Dębica Wschodnia to Pustynia (run 1). One waypoint leaves it stopped, but in the right hop; the second makes it run, the long way both times. Today neither would be sure of its hop. By reading: the timed case must show it.
**3. The crossover proposal.** Keep one, because a waypoint click may lay the crossover a stopped line lacks. Ask it first for the line without the waypoint. Its search with crossovers has the same early proofs (`broken_hop`, `late_hop`), which a waypoint switches off; that is why it ran 26 s. No answer: no proposal with the waypoint, unless step 2 placed it in a late hop. An answer: one proposal with the waypoint. So at most two, bounded by proof and not by a clock. Whether the first is quick on line 29 isn't known: measure it before writing the rest. If it isn't, drop proposals on stopped lines; the next stop edit still offers them.
**4. Hover.** `via_path` runs the same click dry, so the answer is the same. A new spot forgets the hover's steps, so the answers that don't depend on the spot (step 1, and the proposal without the waypoint) go in `StopMemo`, keyed by the line's data and view, and drop with it on any edit. First pointer move: about 2 s in the worker on line 29, in the pauses hovers already take (500 ms). Later moves: a straight-line comparison, plus one search (2 s on average, 4.8 s at most there) only over a late hop's long way.
**5. While it works.** Stop clicks and waypoints are counted in `stopsQueued`; the "Saving stops" tag shows only after stop editing is left. Show the same tag during editing too, once an edit has been out for 1 s (my number, so quick clicks don't flash it). No new text. A waypoint click on the map is counted there (`sendLineEdit`). In `tools.ts` only the condition for the tag changes.
**6. What a player loses.** On a stopped line the place may not be the quickest: nobody looks at the others. A waypoint that would have made the line run from another place leaves it stopped, mainly after step 3. They can drag it, or add it from a row of the stop list. Once the line runs, nothing moves a waypoint by itself. Lines that run: no change.

**Rules touched.** R53 gets one sentence, for Anita's yes: "On a line that isn't running it goes where the refused trip passes it, else to the nearest hop." Kept: R25 (stays on its track and run), R77, R33, R80, R123.
**Tests (extend).** `t8418_hour_detour_between_stops`: two late hops, one on each run; a waypoint on each long way lands in its hop, the second makes it run. `t6022_unreachable_waypoint_breaks_line`: `take_search_counts` stays the same with twice the stops. `t7618_a_waypoint_click_builds_what_its_hover_showed`: also on a stopped line, and one whose end crossover is gone. `t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way`: the same for a stop. Timed once for the report, line 29 before and after: a waypoint on the direct track (piece 818), on each long way, a hover move and a stop. Aim: under 5 s each. With `bound_mode` Check off for these: Check compares against every place.
**Names.** New: `RefusedTrip`, `stopped_place`; neither is in master or t8418. T-7193 (`passing.rs`) touches none of these files. T-8371's plan doesn't name `vias.rs`; whoever lands second rebases.
**Builder.** Opus: search and memo in one change. Review: the memo's key, and steps 2 and 3.

## Production files
- `trainworld/sim/src/track/net/cycle.rs` #late_on_lap #route_reach #RefusedTrip
- `trainworld/sim/src/track/wasm/vias.rs` #via_slot #price_vias #stopped_place
- `trainworld/sim/src/track/wasm/slot_price.rs` #price_slots
- `trainworld/sim/src/track/wasm/stop_places.rs` #best_or_nearest
- `trainworld/sim/src/track/world.rs` #StopMemo
- `trainworld/app/src/map/tools.ts`
- `trainworld/docs/track-rules.md`
