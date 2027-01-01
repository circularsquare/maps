# T-8320: laying bus stops, what is odd and what to change (2027-01-01)

Played on master ec2667cf3 (working copy, New York, `?new=1`, city data of freeze 20261231-152131, mouse only, 1280x800).
Picture for Anita: `artifacts/trainworld/review/bus-laying.png`. Screenshots and scripts: `artifacts/trainworld/scratch/buslay/`.
The right half of the picture is the real game with the stops put there by hand, except "Remove stop", which is drawn on.

## 1. What is odd, most players first
The order is my guess at how many players each one meets. "Code" means read, not seen.

1. **Clicks while drawing aren't stops.** 5 clicks along 14th Street, unevenly spaced, gave 5 stops, but the middle 3 were
   spread evenly (about 360 m apart), none of them where I clicked. Expected: a stop at each click. Trams and ferries do stop where you click.
2. **Two kinds of dots look alike.** While drawing, a filled dot is a click and a small ring is a stop, in the same colour,
   often side by side. The tag counts stops, the bar at the bottom counts points.
3. **Dragging a stop doesn't move it.** On the finished line it opens Edit route and adds a dot where I let go. The stop stays.
   Saving says "Route changed" and every stop is where it was. In stop editing, the same drag pans the map.
4. **No obvious way to add a stop.** Clicking the line selects it. Edit route, then clicking the road: nothing happens (the tag says
   "Drag to add a point", which adds no stop). Only Stops > Manual, low in the panel, does it. On Auto there is no Edit stops button.
5. **Manual throws the stops away.** 5 stops became 2, the ends. To change one stop you place all the others again.
6. **No obvious way to take one out.** On Auto the stop's own panel has no button for it, and the Delete key does nothing. The
   Delete tool over a stop offers "Remove Bus 2", the whole line. (I hovered, and did not click.) In Manual a click takes it out.
7. **A road with separate sides** (Queens Boulevard). The line runs both ways on the side I drew. In stop editing, clicking the
   far side does nothing and says nothing. What works: draw out on one side and back on the other, right click the first point,
   choose Manual, click each side. That gives a one way loop with a stop facing each way.
8. **A pair of one way avenues** (1st and 2nd). Drawn on 1st only, buses run both ways on it, as "Buses obey one-way streets"
   is off and sits in Settings. With it on, the out and back loop worked and the arrows helped. Code: a line that isn't a loop still
   comes back against the arrows with it on (players' requests g030, g238).
9. **Another line moves your stops.** A second bus line on the same street took the first from 5 stops to 4. Deleting the first
   gave the second its fifth back. Auto places them again around shared stops.
10. **Clicking the first point deletes it**, where I would try to close a loop. The tag says so. Trams do the same, so leave it.

The plan's leads: all hold except the phone one. Code: holding a finger does what shift click does (T-8198). Not played on a phone.
What was fine: the road following, stop editing once found, and a far side stop once the line runs there.

## 2. The rule
**A bus stop is where you put it, and it is a thing you can click, drag and delete.** The game only adds stops where you left a long gap.
One list of points: a click makes a stop, dragging the road makes a bend with no stop (as now), shift click makes a point
with no stop, which is what shift click does for a train's or ferry's waypoint.

- **Do what trams do:** a click while editing adds or takes out a stop, a drag moves it along the street, Delete takes out that stop,
  and a stop never moves because another line came by.
- **Stay different:** a bus draws its road and stops in one go, as it has no track. Trams still need track, then stops, then a line.
- Track, train, tram and ferry tools are not touched: every change is in bus code or the bus branch of Delete.
- **Old lines don't move.** Points drawn before have no stop mark and stay bends. Only new clicks are stops.

## 3. The changes
Numbers match the picture. Minutes are guesses for one builder, tests and docs included. Nothing was built.

| # | Change | Files | Minutes |
|---|---|---|---|
| 1 | A click while drawing is a stop. Auto fills only between: a gap of 800 m or more gets stops about every 400 m | `sim/src/track/bus.rs` (`plan_by`: a new point bit beside `K_CORNER`, put in `fixed`, as kept stops are; gaps beside a clicked stop round down), `app/src/map/busDraw.ts` (one kind of dot for a stop, a smaller one for a bend) | 90 |
| 2 | Dragging a stop moves it, with no tool on, in Edit route and in stop editing. An automatic stop becomes a placed one. Off the street, the route follows | `busDraw.ts` (`preHit`, `openOnDrag`, `insertPoint`), `busStops.ts`, one edit that moves a by-hand stop in `sim/src/track/wasm/bus.rs` | 70 |
| 3 | In Edit route, clicking the road adds a stop and clicking a stop takes it out | `busDraw.ts` | 40 |
| 4 | Delete over a bus stop takes out that stop. Over the road between stops it still takes the line | `app/src/map/toolDelete.ts`, `app/src/game/remove.ts` | 30 |
| 5 | Choosing Manual starts from the stops the line has | `wasm/bus.rs` (`set_bus_hand`), its tests, ui-building.md | 25 |
| 6 | On a road with separate sides the way back takes its own side, and one click puts a stop on both | `app/src/map/roadGraph.ts` (it already finds the other side, 4 to 40 m away), `busDraw.ts`, perhaps `bus.rs` | 90 or more, needs its own plan |

- **Order:** 5 first (small, helps today), then 1, 2, 3 and 4, then 6. Taking out an automatic stop (3 and 4) turns the line
  to Manual with the rest kept, so 5 comes before them.
- **6, the cheap way:** the tool sends the loop I drew by hand. Open: the panel then says "Lap" and "One way", Edit route shows the
  points twice, and streets without separate sides must still get one stop for both ways. Two avenues a block apart stay drawn by hand.
- **Changed on purpose:** two clicks far apart still give a whole line, but 1.4 km gets 4 stops, not 5. A tool tip or Help row that
  says "point" for a stop changes too. Strings go to her with the builds: "Remove stop" is the only new one drawn here.
- **Not proposed:** closing a loop by clicking the first point (trams too), and moving "Buses obey one-way streets" out of Settings.
- **9 is only partly cured:** clicked stops stay, automatic ones between them can still move for another line.
- **Check when building:** whether an older build opens a save that has the new bit, and that the two players' saves load with no stop moved.

## 4. Questions for Anita
1. When you draw a bus line, should each click be a stop, with the game adding more only where you leave 800 m or more between
   clicks? **Yes.** Two far clicks still make a whole line.
2. On a wide road with separate sides, should the bus come back on the other side by itself, with one click putting a stop on
   both sides? **Yes**, as the last piece, since it is the biggest.
3. Dragging a bus stop today bends the route. Should it move the stop along the street, and bend the route only when you drag it
   to another street? **Yes.** You can still bend the route by dragging the road between stops.
