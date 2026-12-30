# T-8482 landing 2 plan: hexagon edges and a longer color scale

Written 12-30 against landing 1's code as it stood in tree t8482 that afternoon (not landed yet). The app was not built or run. App only: no Rust, no WASM build. Starts after landing 1 is on master.

**Differs from her words**: no rounds from near to far (she dropped them, 12-30: "clicks are quite fast now. nvm about the rounds thing"). And pink in place of red on the scale: she picked version B of the picture (12-30: "i liek color map B").

## Model and invariant
**Every pixel belongs to the nearest cell place, and a place with no cell in it stays clear.** Today only real cells compete for a pixel, so an edge with no neighbor needs a second rule, a fixed distance, and that draws a circle. With the empty places competing too, one rule draws every edge.
Simpler ways that don't work:
- A smaller radius still draws circles, and opens gaps between cells.
- H3's own cell outlines need a library that neither the app nor the sim has. Merged big cells beside small ones would also leave slivers, since a big H3 cell's outline isn't its seven children's.

No track rule rows added or removed. No goal is made less true. Nothing saved.

## Why the edges were circles
Each cell's color could reach 0.75 of a cell width from its center. Between two cells the border falls halfway, which makes the hexagons. Beside a gap (a park, farmland, the end of the city) nothing stops the color but that distance, so the edge is an arc. `groups` in `demandWorkerTravel.ts` sets the distance, `picture` in `travelTime.ts` applies it. The lobes are plain in `artifacts/trainworld/scratch/t8382/cairo-dark-near.png`, bottom right.
Cells exist only where people live or work, so the edge is where the city's data ends. It isn't a limit on travel time.

## What the player will see
- The outer edge and the edges of gaps are hexagon sides, like the borders between cells.
- Colors keep changing up to 10 hours, in her order: light yellow, light green, light blue, light purple, pink, dark yellow, dark green, dark blue, dark purple, dark red.
- The bar reads 0min, 30min, 1h, 2h, 4h, 10h.
- The first picture after switching the tool on comes sooner when several cities are in view.

## Steps
1. **Empty places** (`travelTime.ts`, new helper `emptyPlaces`, on the page because neighboring cities come from different workers).
   - For each cell drawn, take its neighbors of the same size (nearer than 1.35 of the usual spacing). Their directions, folded to 60 degrees and averaged, and their mean distance give its six places. A cell with no such neighbor uses the average of its size in the picture.
   - A place is empty when no cell's center is nearer than half the larger of the two spacings. That handles big cells beside small ones and groups whose center is off the middle.
   - Look cells up through a grid of buckets, not a scan of all pairs.
2. **Who owns each pixel** (`picture`). Split it in two:
   - `ownership`: the area number per pixel, from the centers and the empty places. An empty place wins its pixels and leaves them clear.
   - `paint`: colors and minutes from the area numbers.
   - The centers don't depend on the spot, so ownership is kept while the view, the level and the centers are the same, and a hover only paints. The 25 to 31 ms of drawing (T-8382) is mostly ownership, so this should make hovers lighter. Not measured.
   - The 0.75 reach stays, only as a limit on how far to look. It no longer shows.
3. **Scale** (`travelState.ts`). One function gives a time's place on the bar, and the gradient, marks, marker and cell colors all read it, as they do now.
   - Even steps of 15 minutes for the first four (0, 15, 30, 45, 60 min), then logarithmic from 60 min to 10 h in five equal steps (60, 95, 151, 239, 379, 600 min). 10 h and more keep the last color.
   - Colors, in order: `fff6b0 a8e37d 8ac6fa b893f7 f0609a 93791a 2a6b20 2f4d85 541a78 5c0a12` (version B, Anita's pick; version A had `f4534c` as the fifth).
   - Marks at 0, 30, 60, 120, 240 and 600 min, through the game's own duration text (`minutesText` turns 0 into 1min, so use `tDurationMin`). On a 300 px bar they sit at 0, 67, 133, 184, 234 and 300 px, so none touch. The builder checks the longest language (German "10 Std.") in the same screenshot run.
   - The hover's figure uses the same duration text, so 190 minutes reads "3h 10min to the pin" (now "190 min to the pin").
4. **Head start** (`watchTravel`): switching the tool on calls `loadMarketRows()`. One line. See below.

## The first click
What only the first one waits for, read from the code:
- **A 14.9 MB file (`market-rows.json`)**, fetched and read on the page the first time another city is in view (`ask`). Around Tokyo that is always. It only says which cities a walk can cross between. Later clicks have it already. Step 4 starts it when the tool is switched on. With a single city in view the file would then be fetched without need; the browser keeps it.
- **Trips still calculating.** Today's legend says "Calculating travel times" for that wait too, so her picture can't tell the two apart. Landing 1 says "Calculating trips" instead.
- **The clicked city's data**, if it isn't loaded, and possibly the walks around water, 0.6 to 1.2 ms a station (notes/T-8382-plan.md).

With landing 1 the first hover already starts everything but the file, so nothing more is planned here. How much of her wait was the file is not measured. The builder's game run notes the time of the first and the second click.

## The scale, checked
Picture: `C:\Users\anita\projects\maps\artifacts\trainworld\review\t8482-scale.png`. Both versions, legend and cells over a light and a dark map at the new opacity (221 of 255), and the bars as two kinds of red-green color blindness show them.
- **Order**: every color is darker than the one before (lightness 96, 85, 80, 74, 66, 58, 47, 43, 36, 31), so a light and a dark version of one color can't be mixed up.
- **Red-green color blind**: worst pair of times at least 1.5 steps apart, as a color difference (about 2 is barely visible). Today's scale 5.6, version A 4.4 (red at about 65 min against dark green at about 2 h), version B 7.6. The hover gives the figure either way.
- **Dark map**: 6 h and more are the faintest there, still visible in the picture. Grey for "no route" can be close to some colors for color blind players, as it is today.
- Settled: B, Anita's pick (12-30).

## How far out it measures
No limit on time, and none is added. Transit counts however long it takes. Walking all the way counts up to 10 km (`WALK_REACH_KM`), walking to a station up to 3 km. Colored cells are those of the cities whose data is loaded and in view, and a cell with neither option is grey. Past 10 h the color stays dark red and the hover still gives the time.

## Edge rule, checked
A scratch script compared both rules with H3's true cells on made-up coverage near Cairo and Tokyo, with holes and merged big cells (about 820 and 960 cells). Colored outside the true cells: circles 4.8% and 8.1%, empty places 0.2% and 0.3%. Left clear by mistake: 0.5% and 1.1%. Zoomed out, where areas are groups, 2.5% to 3.6% is left clear at edges, on areas 4 to 11 pixels wide.

## Derived state
The ownership kept in step 2 is made from the view, level and centers, and is replaced when any differs. Dropped when the tool closes. No edit or preview does more work.

## Readers (grep in tree t8482)
- `picture`: travelTime.ts only. Its `area` and `minutes` go to `travelPicture` in travelState.ts, read by the hover and the legend's marker: same shape after.
- `travelColour`: travelTime.ts. `travelPercent`, `travelGradient`, `travelMarks`: ToolNotes.tsx. Owner of all: travelState.ts.
- `loadMarketRows`: marketRule.ts:250 (owner, fetches once and shares the wait), intercityView.ts:342, tripView.ts:527, MarketTrip.tsx, travelTime.ts `ask`. The call in `ask` stays: it waits for whatever is left.
- The area's radius (fourth number per area): written by `groups`, read by `picture` only.

## Strings
| Key | Where | Old -> new |
|---|---|---|
| marks on the bar | legend | "15 min, 30 min, 45 min, 60 min, 90 min, 120 min" -> "0min, 30min, 1h, 2h, 4h, 10h" (the game's duration text, no new key) |
| `travel.time` | hover | text unchanged, its time now reads "38min" or "3h 10min" |

No changelog line if it goes out in the same update as T-3418.

## Not asked for
Nothing: the scale is settled, version B (12-30).

## Deletes
The old stops and colors, and the pixel loop in `picture` that both chose the owner and painted.

## Tests and done
- New `travelPicture.test.ts` for `emptyPlaces` and `ownership`: a lone cell among its neighbors' gaps is six-sided; a big cell beside small ones leaves no hole between them; two cities' cells side by side get no empty place between. Its comment cites docs/ui-demand-views.md "Travel time to here". `emptyPlaces`, `ownership` and `paint` move to a new `travelPicture.ts` so the test needs no map.
- `travelState.test.ts`: add that a time's place rises all the way from 0 to 600 min and stays at the end after. No expected value changes.
- `npm run check --prefix trainworld/app`, then `npm run test:ts --prefix trainworld/app src/map/travelPicture.test.ts` and the same for `src/map/travelState.test.ts`.
- One game run on `artifacts/trainworld/perfbench/saves/player-big.save`: `node trainworld/checks/play.mjs start <save> --port <your Vite>`, then `do --file <probe.js>`. Pin at Cairo (31.2357, 30.0444), zoom 13 light and dark at the city's southeast edge, zoom 9 light. Note the first and second click's times in the report, no pass mark.
- Done when no edge in the zoom 13 pictures is an arc and the bar shows the six marks.
- Docs: `docs/ui-demand-views.md` "Travel time to here" (marks, scale, edges), `docs/code-map.md` for the new file.

Budget row: App logic (typecheck + 1 game run showing the change; no benchmarks)

Estimate: 75 min, Astra. Waits for landing 1 on master.

## Production files
- `trainworld/app/src/map/travelPicture.ts` (new)
- `trainworld/app/src/map/travelPicture.test.ts` (new)
- `trainworld/app/src/map/travelTime.ts#picture#startTravelTime`
- `trainworld/app/src/map/travelState.ts#travelMarks#travelPosition#travelPercent#travelGradient#travelColour#travelTag#watchTravel`
- `trainworld/app/src/map/travelState.test.ts`
- `trainworld/app/src/ui/ToolNotes.tsx#TimeBar`
- `trainworld/docs/ui-demand-views.md`
- `trainworld/docs/code-map.md`
VERDICT: simplest

## Settled after the check (`T-8482-check-L2.md`)
- `void loadMarketRows()` goes in the `travelOpen` effect of `startTravelTime` (`travelTime.ts`), not in `watchTravel`: there it would fetch inside `travelState.test.ts`.
- The kept ownership is compared by value (view box, resolution, cell centers and radii), never by object: `ask` makes new objects each time. It is dropped when the tool closes.
- `loadMarketRows()` also fetches `market-drives.bin`; the first click's timing in the report counts both files.
- Scale B is Anita's pick (12-30); the check read the plan just before that was written in.
