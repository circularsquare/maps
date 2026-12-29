# T-8209: a stop or waypoint goes exactly where it was clicked, or is refused

Written 2026-12-28 by the track lead. Anita, 12-28: "waypoint: no.... it goes where you click..." and "yeah there should be no exceptions to like exact mode clicking a waypoint or stop, it
should go exactly where u click." Found by reading; nothing run. Checked twice; the second time it passes, with fixes that are worked in (`T-8209-check.md`). Sonnet or Opus, about 60 min. **Start after T-8169**, which changes the same clicks, and T-8232.
**Row 4 and change 4 were added 12-29 and are not checked yet:** check them against master before this is handed over.

## The rule

**A click on a platform puts the stop on that platform, a click on a track puts the waypoint on that track. A click that can't be done there is refused with its reason, never moved.**

A stop's or waypoint's place in the line's order is another matter: the quickest round trip picks it (R53, D4), and the hover shows it.

## What breaks it today

| # | Click | What happens |
|---|---|---|
| 1 | Exact line, "Add a stop after" waiting, click on the station's drawn body beside its platform circles | a stop on whatever platform the route takes, then kept as if picked. The hover doesn't say which |
| 2 | Line without Exact stops, "Add a stop after" waiting, click on a platform circle | the stop goes on the line, the platform clicked is forgotten: `add_exact_stop_after_in` fills the runs in again from those before the click |
| 3 | A waypoint clicked on a platform circle | the track drawn nearest the pointer. Circles are pushed apart when zoomed out, so it can be the track beside |
| 4 | Exact end loop run both ways, with a waypoint on the loop in each lap; click on the platform the train uses on its way home | the stop goes on that platform, but can land in the list before the waypoint: a long extra trip, or no route (found by Opus, `t8181-8232d-opus2.md` B1; read, not run) |

## The change

1. `app/src/map/lineTool.ts` `aimAt`: the test that answers with `tools.exactPlatHint` for a drawn station moves up, so that it holds with a row waiting too. One test for both, and the row goes on waiting.
2. `sim/src/track/wasm/platforms.rs` `add_exact_stop_after_in`, not exact: the new stop keeps the side and place clicked, by the same path as a click on a circle without a row (`plan_click`, `move_visit`). No second way of pinning.
   As there, a click between two stops on a platform of one side adds that platform only: the station's stop goes from the other run and the stop counts as one way. On a one-way station the filled-in run can lack
   the station: put the picked stop in, don't look for it.
   If the A circle still exists by then, its place (254) counts as a real platform here: treat it as no pick. T-7911 and T-8169 should have taken A away.
3. `viaTrack`: over a circle, answer with the platform's own piece and track, read from the station (`anchor ?? slotsOn`, and `placeSlots`, which goes by place alone), planned ones too.
   Its place along the piece: a station at a piece's end has no `anchorM`, so use the end that is its node, as `platAnchors` does.
   No way over screen pixels and `trackPoint`. Where `placeSlots` has no entry (platforms on a track beside that isn't joined, E15), `trackPoint` at the pointer, as today.
   The hover, the click, the touch button and the drag all go through `viaTrack`, so one change covers them.

4. `sim/src/track/wasm/stop_places.rs`: **a stop put into an exact loop's lap goes in at the pass the train makes at that platform.** T-8232 has that already for the stem (`lap_passes`, `LapPass`: the hop and how many of its waypoints are behind the train).
   `put_in_laps` asks the same: the pass on its hop at the stop's own side and platform, the first pass on it for a stop with none, and `insert_stop` with its count. Only where the lap doesn't pass the station on that hop, today's way (`Circuit::with_runs`, by distance).
   So a platform click has to say its platform before the place is made: `plan_click` pins the stop after `StopPlaces::all` has put it in, too late to know which pass is meant. `StopPlaces` gets the picked stop in place of `RunStop::auto`. Shift click goes through `put_in_laps` too.
   First the scene on master, in `balloon_tests.rs` `t6544_end_loop_runs_both_ways`. If it doesn't go wrong in 2 runs, leave 4 out and say so.

**Stays as it is:**
- A click on the stem of an exact end loop adds one stop on the way out and one on the way home, and doesn't compare times (T-8232). See the call below.
- Zoomed out so far that the circles are hidden, a click on a station adds a stop each way (one stop, with a row waiting) on platforms the game picks, or takes off all the line's stops there. Hers: "yes exception
  fine" (12-25), "we can remove every stop" (12-19). No platform was clicked.
- A waypoint on a one-way loop's other rail stays there, with the long lap (T-8163).
- Setting a loop One way takes off way-back waypoints that the one lap can't pass. Exact stops off and on again forgets the picks (T-5416). A click with no route stays where it was made, and the hover warns in red.
- Dragging a waypoint keeps its track but can change which stops it is between.
- **Loading:** `vias_to_passing_run` runs on every load, not only for old saves, and moves a waypoint its route misses. By reading, that takes a line that is broken already. No player reported it, and a limit by save level
  needs a new level and four files. Left.

**Stops and waypoints:** both, that is the task. **Edit time:** none. **Derived state:** none. **Goals:** none further away; Track 8's count stays the same.

## Call on D4 and the stem, 12-29

D4: "Clicking a station adds it where the round trip is quickest". On the stem of an exact end loop run both ways, `stem_stops` puts the stop at the first lap's first pass and the second lap's last, without comparing. **The code stays, and D4 gets no clause.** Trains pass at both places already, so neither makes them go another way.
Comparing would bring back what T-8232 mends: both laps at the platform on the way out. `docs/track-and-service.md` says it ("whichever is quicker"), as it does for D4's other details. If D4 goes to Anita for another reason, add it then.

## The row for `docs/track-rules.md` (Anita's yes, 12-28)

**R25.** New: "A waypoint stays on the track you clicked, on one run; that run passes it in order, like an exact stop."
Old: "A waypoint is on one run; that run passes it in order on the waypoint's own track, like an exact stop."
R67 says it for platforms already, and stays.

## Done

- One game run, on `four_track()` of `docs/test-scenes.md` with a station: 1 at zoom 15; 2 with each of the four platforms; 3 at zoom 13 with a waypoint on each circle. Read back the stored platform or track each time.
  If a case doesn't reproduce on master in 2 runs, stop and report the shape you need.
- 2: a case in `waypoint_row_insertion` (`wasm/vias_tests.rs`), the test that adds a stop after a row without Exact stops.
- Typecheck, Rust tests. One changelog item, area track. No new strings: `tools.exactPlatHint` is reused.
- Send it back to the track lead if T-7911 or T-8169 has changed what a click on a station does with Exact stops on.

## Production files

- trainworld/app/src/map/lineTool.ts#*
- trainworld/app/src/map/stopMarkers.ts#*
- trainworld/sim/src/track/wasm/platforms.rs#add_exact_stop_after_in
- trainworld/sim/src/track/wasm/platforms.rs#plan_click
- trainworld/sim/src/track/wasm/stop_places.rs#put_in_laps#StopPlaces
- trainworld/sim/src/track/wasm/vias_tests.rs
- trainworld/sim/src/track/wasm/balloon_tests.rs
- trainworld/docs/track-rules.md
- trainworld/changelog/next.json

VERDICT: simplest
