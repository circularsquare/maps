# T-8209: a stop or waypoint goes exactly where it was clicked, or is refused

Written 2026-12-28 by the track lead, looked through against master 12-30 (after T-8169, 9e9bcd60f). Anita, 12-28: "waypoint: no.... it goes where you click..." and "yeah there should be no exceptions to like exact mode clicking a waypoint or stop, it
should go exactly where u click." Checked twice before (`T-8209-check.md`). Sonnet. **Ready to start.**

## Call of 12-30: two of the four rows go, only the app changes

- **Row 2 is gone from the game.** While a row waits, a line without Exact stops shows plain station markers and no platform circles (`buttonsFor`, `adding()`), so no platform can be clicked. `add_exact_stop_after_in` is gone too: `put_stop_by` took its place.
- **Row 4 is left out.** It is real: on a built end loop the round trip went from 1,433 to 2,815 s where 1,580 is right. But it needs Exact stops, both laps stopping at the same side of a station on the stem, no stop on the loop, a waypoint on it in each lap, and a click on a station past that stop. If one lap differs, the quickest pick takes the lap that is right.
  The stop does go on the platform clicked; only its place in the order is wrong, the hover shows the long way, and the click can be undone. On five players' saves 59 stops were taken off and clicked again beside a waypoint (`e326.mjs`; 3 of them on loops run both ways): all 59 came back in the same place with the same way.
  Reopen if a player meets it. Then: `plan_click`'s `run_inserts` builds a loop's places itself and never goes through `put_in_laps`, so the change belongs where both insert, with the count of waypoints from `lap_passes`. Scene: `e330.mjs`.
- **Rows 1 and 3 are as written**, read again on master. New for row 3: since T-8169 `StopMarkers.hit` answers for the whole station on a lit circle of a line without Exact stops, so `viaTrack` has to read the circle before that step.

## The rule

**A click on a platform puts the stop on that platform, a click on a track puts the waypoint on that track. A click that can't be done there is refused with its reason, never moved.**

A stop's or waypoint's place in the line's order is another matter: the quickest round trip picks it (R53, D4), and the hover shows it.

## What breaks it today

| # | Click | What happens |
|---|---|---|
| 1 | Exact line, "Add a stop after" waiting, click on the station's drawn body beside its platform circles | a stop on whatever platform the route takes, then kept as if picked. The hover doesn't say which |
| 3 | A waypoint clicked on a platform circle | the track drawn nearest the pointer. Circles are pushed apart when zoomed out, so it can be the track beside |

## The change

1. `app/src/map/lineTool.ts` `aimAt`: the test that answers with `tools.exactPlatHint` for a drawn station moves up, so that it holds with a row waiting too. One test for both, and the row goes on waiting.
2. `viaTrack`: over a circle, answer with the platform's own piece and track, read from the station (`anchor ?? slotsOn`, and `placeSlots`, which goes by place alone), planned ones too.
   `StopMarkers.hit` folds a lit circle of a line without Exact stops into its station: split off the part that finds the circle, and let both use it. A station marker (no platform) stays `trackPoint`.
   Its place along the piece: a station at a piece's end has no `anchorM`, so use the end that is its node, as `platAnchors` does.
   No way over screen pixels and `trackPoint`. Where `placeSlots` has no entry (platforms on a track beside that isn't joined, E15), `trackPoint` at the pointer, as today.
   The hover, the click, the touch button and the drag all go through `viaTrack`, so one change covers them.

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

- One game run, on `four_track()` of `docs/test-scenes.md` with a station and an exact line: 1 at zoom 15; 3 at zoom 13 with a waypoint on each circle, then the same line without Exact stops and a waypoint dragged onto a lit circle. Read back the stored platform or track each time.
  If a case doesn't reproduce on master in 2 runs, stop and report the shape you need.
- Typecheck. One changelog item, area track. No new strings: `tools.exactPlatHint` is reused.

## Production files

- trainworld/app/src/map/lineTool.ts#*
- trainworld/app/src/map/stopMarkers.ts#*
- trainworld/docs/track-rules.md
- trainworld/changelog/next.json

VERDICT: simplest
