**T-8021 review.** I read the code only. Nothing in this final version has been compiled or tested, and the note says so too.

**1. Station condition (`shunt.rs:420`): holds, apart from one rare layout**
- **Direction along the piece:** fine. `at_cut` handles both directions (`derived.rs:393`), and the loop looks only at cuts between the farther switch and the turning piece.
- **Two-way track, return passing both switches:** it keeps the nearer switch, as on master. The rest of the way back is ordinary running.
- **Return leaving at the farther switch:** it still measures from there and still reads as waiting, one-way track included. This matches section 4 and master.
- **Gap (from reading, not reproduced):** three usable switches X0, X1, X2 within one shunt length on one-way track, an unbuilt station between X1 and X2, and the return leaving at X0.
  - The check at X1 sees a mirrored return and stops at X2, so X0 is never considered. Master measures from X0 and reads the line as waiting.
  - A planned line could then read as not waiting. It takes three switches that all allow a wrong-way exit, so I would note it and not fix it.
- **Known leftover:** on a running line returning through both switches, drawing a station between them moves the measuring point from the farther switch to the nearer one.
  - Its timetable grows by a few seconds, and the search (`steps.rs:91`) still uses the farther switch. "Measured once" is not true there.
  - Master has the same mismatch, but its timetable doesn't move when the station is drawn. The note mentions only the planned line leaving at X1, so add this case.

**2. Callers: all correct**
- I checked every call to `reversal`, `shunt_spans`, `entry_runs`, `travelled`, `wrong_cost`, `via_hits`, `serve_walk` and `line_cycle_cost`. None still passes a view, and no removed name is left in the code.
- `slot_price.rs:223`, `route_search.rs:23-31` and `:148-171` are back to master's form. `line_cycle_cost` rightly lost its `#[cfg(test)]`, since `slot_price.rs` uses it in the game.
- `build.rs:165-175` takes the remaining length from the same result as the span. That is safer than master, whose `shunt_len_at` ignored the run's stops.

**3. Old saves: times can shift a few seconds; the stored route isn't rewritten by this code**
- No save format change. Only shunts with two or more fitting switches get shorter, by the distance between those switches each way: about 3 s of running for Warsaw's 73 m, about 9 s for 200 m.
- Two effects go beyond "a few seconds". The diagnosis does not name either:
  - **Nearest switch lacks room, farther one fits:** master calls this too short (`LinePath`) or a track-end turn. It now counts as a shunt, so a refused line can become valid, or a train can turn before the track end. Both follow the rule.
  - **Waypoint on the cut-off tail:** it is no longer passed, so a later edit could route the line differently. The note lists this as left for separate work.
- The earlier count found 0 changed spans and 0 lost waypoints on 1,757 lines, but it predates this condition. Rerun it before landing.

**4. Tests: none weakened against master**
- The two removed tests were added by this task and never existed on master. They guarded:
  - `unbuilt_station_does_not_move_a_turn`: drawing a station leaves a running line's length alone, and the line doesn't wait. The length half should still hold in that scene. The no-waiting half went with the exception that section 4 removes.
  - `wrong_way_return_waits_for_the_station`: a wrong-way return waits. Its scene was invalid, because X2 had no way out.
- The converted tests keep their expected spans and lengths. `settle_owed` is in the right place (`turns_tests.rs:2173`).
- **No test reaches the new condition**, since no t8021 scene has a station cut inside a mirrored shunt. A cheap one: add an unbuilt station between the switches in `t8021_return_through_both_switches` and expect span 1.

**5. Simpler than master? Slightly, yes**
- `shunt_span` and `shunt_len_at` are gone, one function picks the switch and the length, and `shunt_move` replaces two skip rules. The station condition is the one added special case, on the edge but what section 4 asked for.
- `track-and-service.md:2132` states the first-switch rule without the station exception. Half a sentence would fix it.

**Before landing:** the listed tests, the Warsaw replay and the 41-save count must pass. This PASS covers the code as read and does not replace them.

VERDICT: PASS
