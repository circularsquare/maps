# T-8625: the isochrone picture is drawn in a worker

Read on master with T-8615's landing 2 (9b58e0ef2). For after 0.6. Nothing here has been run in the game but the timings named.

**What a player sees.** After a pin or a pan the page stops for a moment: 0.16 s here, up to 0.5 s at phone speed (T-8615). A dense view is worse, see below. Hovering without a pin stops it a little at every picture. The pictures stay the same.

**The cause, in parts** (`slices.ts` in `artifacts/trainworld/scratch/t8625p`: node, 1836 x 1071 pixels, 82,600 cells, near the most a view may hold; the computer was full, so read the proportions):
| Part | ms, in one piece | When |
|---|---|---|
| Which cell owns each pixel (`ownership`), outlines included | 810 to 860 | a new view, or a city's cells arriving |
| Colors (`paint`) | 26 to 38 | every picture, hovering too |
| Light lines (`drawContours`) | 59 to 96 | every picture; the world's once |
| The darker line (`drawEdge`) | 44 to 115, without its water test; 91 to 120 in the game with it | once the world is whole, and after an edit |

**Goal.** No task of the isochrone picture over 50 ms on the page. Panel text (129 ms after a jump) and MapLibre (51 ms) were the next longest in T-8615's run and are not part of this.

**A worker, and not slices on the page.** Slices can be interrupted between any two of them, in three places that each need their own clean-up, while a worker's picture comes back whole and the page asks one question: is it still wanted?
It also leaves the drawing code as plain loops, takes hovering's colors and lines off the page, and puts the water samples and the search for short stretches in `drawEdge` off it with no work of their own.
None of the running workers fits: a demand worker can be in a solve for minutes, and the others belong to one city, one save or one short job. So a thin one of its own, like `shadeMesh.worker.ts`.

**Rule.** The page decides what to draw and shows it; the worker draws and remembers nothing. What the player sees changes in one step, colors, hover and note together, and only if the picture is still wanted.

**Change.**
1. `workers/travelDraw.worker.ts`, new: one picture or one darker line per message. Each message holds all it needs, and the pixels and areas come back without a copy.
   - Picture: box, resolution, rows, answers, and the areas if the page has them for this view (a copy, 8 MB at most; the page needs its own for hovering). Back: pixels, times, and areas if they were made.
   - Darker line: the two pictures' areas and times, `parked`, the drives by area (the page looks them up, as now), box, and the water mask.
2. `map/travelDraw.ts`, new: starts the worker when the isochrone map opens, and returns a promise per message. It **always settles**: closing the map ends the worker and gives every waiting call undefined.
   If the worker can't start or dies, the same function runs on the page, as the shade does.
3. `travelPicture.ts` takes `picture`'s drawing half from `travelTime.ts`; `travelGeometry` stays on the page and says whether the areas are kept. The colors move from `travelState.ts` to a file without signals, `map/travelColours.ts`, since the worker can't load the page's state.
4. `travelTime.ts`, `draw` waits for the worker:
   - **Whole or not** is `!replies.includes(null)`, read once at its start. It sets `completeAt`, and it clears the note at the end. Today `completeAt` is read from the note being empty, so moving the clearing alone would leave it
     null, and then the world behind the pin and the darker line never draw. `travelParts` no longer clears the note.
   - `visible`, `geometry`, the raster and `travelPicture` are set after the answer, and only if `active()`.
   - Draws of one view run one after another (a chain of promises). `drawing` keeps its meaning, "one is waiting to start", so a city that answers during a draw gets one more draw.
5. `travelTime.ts`, `schedule`: **a new pin drops the picture being made for anything else** (`epoch++` when a pin is set and `current.point` isn't it). Hovering doesn't, or a moving mouse would never get a picture.
6. `travelWorld.ts`: only `outline` changes. It waits for the worker, then checks again what it checks after the drives (same frame, same world, style up). The world's filling stays in its 4 ms slices on the page, with its light lines
   in one piece at the end: 15 to 44 ms, once a view. So `running` is cleared as today: `slice` calls `stop()` when the style is gone. Nothing there can stay set.

**A new pin during a picture, today.** The old pin's picture is finished and shown, its marker too, until the new one's is there: 0.05 to 0.08 s here, 0.25 s at phone speed (T-8615's click to picture). It takes a second click before the
first pin's picture has come, which is as short, unless a city is slow to answer. So few players meet it, and it is the smaller half. The old pin's world never starts (`begin` asks for the current pin). Without change 5 the wait for the worker would make it
commoner: up to about 0.9 s in a dense view. The new pin still waits for the questions already asked.

**Cases.** Pan, edit, closing the map or a new style during a draw: dropped, the old picture stays. A picture in the worker can't be stopped, so the next one waits for it, 0.9 s at worst; today the page is stopped for that long.
A late city; a view that must go coarser (still decided on the page, before the worker); closing and opening again during a draw; a hidden tab (a late city's draw waits for a frame, as now).

**What else could move.** About 20 MB is copied or handed over per full-size picture, a few ms by estimate, not measured; the builder logs it. The worker takes some memory while the map is open. Old saves: nothing is saved. No words or rules change.

**Tests.** `travelPicture.test.ts` and `travelContours.test.ts` call the same functions; `travelState.test.ts` changes its import. No expected result changes. New, in `travelDraw.test.ts` with a stand-in worker: closing settles a waiting call, and a dead worker still gives the picture.
One game run on the typical save (3 cores): pin at Nagoya, jump to Tokyo, the world and the darker line there, one edit, a second pin 30 ms after a first (only the second may show), the mouse moving for 5 s, closing in the middle of a picture and opening again.
Log the longest task of each, and compare one finished picture's pixels with master's.

**Worth it:** yes, but small: a short stop, in a view that a player opens now and then. Opus builds or reviews, for the waiting in `draw`. Nothing needs Anita. Docs: who draws the picture in `ui-demand-views.md`, and the worker in `code-map.md`.

## From the second check (all to be built in)
- The worker may import nothing that reads a page signal or the translations. `travelIndex` (demandProtocol.ts) brings in periods.ts and i18n: move the one line to a pure module. `mercLat` comes from terrainBlocks.ts, never terrain.ts.
- `level()` waits for its first `draw()`, or `busy` clears during the draw and the next hover cancels the picture.
- The page side settles every call also when `postMessage` throws and on `onmessageerror`, both by drawing on the page, and ignores replies from a worker it has ended.
- `areas` is copied to the worker, never handed over, since hovering reads it on the page. The worker starts at the first draw, not when the map opens.

## Production files
- trainworld/app/src/workers/travelDraw.worker.ts (new), trainworld/app/src/map/travelDraw.ts (new), trainworld/app/src/map/travelColours.ts (new, moved code)
- trainworld/app/src/map/travelTime.ts, trainworld/app/src/map/travelPicture.ts, trainworld/app/src/map/travelContours.ts
- trainworld/app/src/map/travelWorld.ts, trainworld/app/src/map/travelState.ts
- trainworld/app/src/map/basemap.ts, trainworld/app/src/ui/ToolNotes.tsx: imports only
- trainworld/app/src/map/travelDraw.test.ts (new), trainworld/app/src/map/travelState.test.ts
- trainworld/docs/ui-demand-views.md, trainworld/docs/code-map.md: a line each
