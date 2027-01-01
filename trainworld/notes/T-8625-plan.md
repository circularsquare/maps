# T-8625: the isochrone picture is drawn a few ms at a time

On top of T-8615's landing 2 (read in `.tw-trees/t8615`, January 1 01:10). One way of slicing for both pictures and the darker line.

**What a player sees.** After a pin or a pan the page stops for a moment: 0.16 s here, up to 0.5 s at phone speed (T-8615's measurements). A dense view is worse, see below. The picture stays the same.

**The cause, in parts** (`slices.ts` in `artifacts/trainworld/scratch/t8625p`, on landing 2's code in node, 1836 x 1071 pixels, 82,600 cells, near the most a view may hold; the computer was full, so read the proportions):
| Part | ms, in one piece | When |
|---|---|---|
| Which cell owns each pixel (`ownership`), outlines included | 810 to 860 | a new view, or a city's cells arriving |
| Colors (`paint`) | 26 to 38 | every picture, hovering too |
| Light lines (`drawContours`) | 59 to 96 | every picture; the world's once |
| The darker line (`drawEdge`) | 44 to 115, without its water test | once the world is whole, and after an edit |

In the game landing 2 measured 91 to 120 ms for the darker line and 15 to 44 for the world's light lines. So slicing `ownership` alone isn't enough: the lines are over 50 ms too.

**What slicing can't fix.** In T-8615's run the second longest task, 129 ms after a jump, was panel text, not the picture, and 51 ms was MapLibre. So the goal should read
"no task of the isochrone picture over 50 ms". The panel text is a question of its own, if anyone meets it.

**Rule.** Everything that draws the isochrone map works at most 10 ms at a time, and what the player sees changes in one step at the end, colors and hover together.

**Change.**
1. `workers/yieldNow.ts`: `inSlices(steps, live)`, about ten lines. It runs a generator for 10 ms, waits with `yieldNow`, asks `live()`, goes on. It returns the result, or undefined once `live()` is
   false. The first slice runs at once. It **always settles**: `run` in `travelTime.ts` waits for it, and a promise that never ends would leave the isochrone map dead until a reload (`laterTask` drops its work silently).
2. Generators in place of loops: `ownership` and `travelGeometry` (a yield per cell and per merged parent), `paint` (per row), `drawContours` and `drawEdge` (per pass of the blur, per row). Never inside `scan`: its `hits` list is shared.
3. `travelWorld.ts`: `slice` and its `laterTask` go. One generator does `fill`, the look every 250 ms, then the lines; `live` is `running === box && styleUp(map)`. The darker line goes through `inSlices` too, the
   drives' list included; `live` is its three checks of today. 4 ms becomes 10: at phone speed the world took 12.9 s for 2.0 s of work in 481 slices, the rest was waiting between them.
4. `travelTime.ts` `draw` becomes async:
   - `visible`, `geometry`, the raster and `travelPicture` are all set after the last slice, and only if `active()`.
   - A reply that comes while drawing is not dropped, as `drawing` would do now: the picture is drawn once more when this one is done.
   - "Calculating" ends with the picture. `travelParts` no longer clears `travelStatus`; `draw` does at the end, when no reply was missing at its start. Otherwise the 250 ms timer could leave "Updating" up for good.

**Cases.** Hover while a picture is drawn: it is finished, then the newest point (as now, or a moving mouse would never get one). Edit, pan, closing the map, a new style in the middle: dropped, the old picture stays.
A late city; a view that must go coarser; a hidden tab (`yieldNow` runs there). The world's fill and the first picture after a pan run at once: each gets half the time, so that picture takes up to twice as long. Accepted: about 0.3 s here.

**What else could move.** The time to a finished picture grows a little, since frames are drawn in between. Nothing outside the isochrone map. Old saves: nothing is saved.
`terrainTint.ts` has a third slicer of its own, on `setTimeout`; it works and stays. No words or rules change.

**Tests.** `travelPicture.test.ts` and `travelContours.test.ts` run the generators to the end with a small `whole(steps)`; no expected result changes. New, in `yieldNow.test.ts`: a run that is let go of settles with undefined.
One game run on the typical save (3 cores, pin at Nagoya, a jump to Tokyo, the world, one edit): log the longest slice of each part, compare one finished picture's pixels with master's, move the mouse for 5 s, and close the map in the middle of a picture and open it again.

**Worth it:** yes, but small: a short stop, in one view that a player opens now and then. Sonnet can build it; an Opus review, for what may happen between two slices.

**January 1 by about 15:00:** wait until after 0.6. Landing 2 is hours old, and the risk here is a picture that stays stuck, which is worse than 0.16 s. Nothing needs Anita.

## Production files
- trainworld/app/src/workers/yieldNow.ts: small
- trainworld/app/src/workers/yieldNow.test.ts (new)
- trainworld/app/src/map/travelPicture.ts
- trainworld/app/src/map/travelContours.ts
- trainworld/app/src/map/travelTime.ts
- trainworld/app/src/map/travelWorld.ts
- trainworld/app/src/map/travelState.ts: one line
- trainworld/app/src/map/travelPicture.test.ts
- trainworld/app/src/map/travelContours.test.ts
- trainworld/docs/ui-demand-views.md: "slices of 4 ms"
