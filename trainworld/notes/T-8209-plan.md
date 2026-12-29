# T-8209: a stop or waypoint goes exactly where it was clicked, or is refused

Written 2026-12-28 by the track lead. Anita, 12-28: "waypoint: no.... it goes where you click..." and "yeah there should be no exceptions to like exact mode clicking a waypoint or stop, it
should go exactly where u click." Found by reading (a helper's sweep, the first four checked again by me); nothing run. Sonnet or Opus, about 45 min.

## The rule

**With Exact stops on, a stop goes on the platform clicked. On any line, a waypoint goes on the track clicked. A click that can't be done there is refused with its reason, never moved.**

A stop's or waypoint's place in the line's order is another matter: the quickest round trip picks it (R53, D4), and the hover shows it.

## What breaks it today

| # | Click | What happens | Change |
|---|---|---|---|
| 1 | Exact line, "Add a stop after" waiting, click on the station's drawn body beside its platform circles | a stop on whatever platform the route takes, then kept as if picked. The hover doesn't say which | the notice the same click gives without a waiting row (`tools.exactPlatHint`), and the row goes on waiting |
| 2 | Exact line, zoomed out under 12.5, a station with two or more platforms (its circles are hidden) | a stop each way on platforms the game picks; on a station the line stops at, all its stops go | **Anita's answer decides** (below) |
| 3 | A waypoint clicked on a platform circle | the track drawn nearest the pointer. Circles are pushed apart when zoomed out, so it can be the track beside | the track of that circle |
| 4 | Opening a save | `vias_to_passing_run` moves a waypoint its route misses to the track beside or to the other run. It is a conversion for old saves, but runs on every load | only for saves from before T-6488 (`1cb9b346b`) |

## The change

1. `app/src/map/lineTool.ts` `aimAt`: the test that answers with `tools.exactPlatHint` for a drawn station moves up, so that it holds with a row waiting too. One test, asked once, for both.
2. By her answer. If refused: the same place, without `hasPlats`: an exact line takes only circles. It needs a new notice, "Zoom in to click a platform", in the hover too. Stations with one platform show
   their circle at every zoom, so nothing changes for them. If the platforms have not come from the worker yet, the same notice is wrong: then do nothing, as on bare track.
3. `viaTrack`: over a circle (`onMark` with a side and place), ask `trackPoint` at the platform's own place on its track, not at the pointer. Take the unpushed spot from what the circles are laid out from. If the
   platforms carry no such spot, stop and say so: don't work one out from offsets.
   The hover, the click, the touch button and the drag all go through `viaTrack`, so one change covers them.
4. `world/load.rs`: call `vias_to_passing_run` only under the save level that T-6488 brought in. If it brought none in, use the level before this landing's.

**Stays as it is:**
- A waypoint on a one-way loop's other rail stays there, with the long lap (T-8163).
- Setting a loop One way takes off way-back waypoints that the one lap can't pass. Nobody clicked there; it stands in the wiki's text on waypoints and undo brings them back.
- Exact stops off and on again forgets the picks (by design, T-5416). A click with no route is accepted where it was made, and the hover warns in red.
- Dragging a waypoint keeps its track but can change which stops it is between.

**Stops and waypoints:** both, that is the task. **Edit time:** none. **Derived state:** none. **Goals:** none further away.

## The row for `docs/track-rules.md`, for Anita's yes

**R118, a new row:** "Clicking a platform or a track puts the stop or waypoint exactly there; where it can't go, the click is refused, never moved."
No old text: today R67 says it for platforms on exact lines, R25 that a waypoint keeps its own track, and nothing says it for the click. R53 and R67 stay as they are (R67 has no words left).
The table has 109 rows, 110 are allowed (hers, 12-28), and T-7911 takes one out.

`docs/track-and-service.md`, "Zoomed out, a click on a station adds a stop each way", follows her answer.

## Done

- One game run on an exact line at a station with four platforms: 1 at zoom 15, 2 at zoom 12, 3 at zoom 13 with a waypoint on each of the four circles. Read back the stored platform or track each time.
- 4: a unit test beside the one that covers `vias_to_passing_run` in `wasm/vias_tests.rs` (extend it, and name it in R118): a save written now, with a waypoint its broken line misses, comes back on the same track.
- Typecheck, Rust tests. One changelog item, area lines.
- **Start after T-7911's landing 4 and T-8169**: they change the same clicks. If either changes what a click on a station does with Exact stops on, send this back to the track lead.

## Production files

- trainworld/app/src/map/lineTool.ts#*
- trainworld/app/src/map/stopMarkers.ts#*
- trainworld/app/src/i18n/messages/en.json
- trainworld/sim/src/track/world/load.rs
- trainworld/sim/src/track/wasm/vias_tests.rs
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md
- trainworld/changelog/next.json

VERDICT: simplest
