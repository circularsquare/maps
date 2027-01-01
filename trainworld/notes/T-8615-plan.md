# T-8615 plan: a pinned isochrone map fills the whole world, with contour lines

**What the player sees first.** Pin a point. Today's picture comes first. Then the land around it fills in, outward from the pin, until every place the game covers has a color: about a second
later on this computer. Those places show the fastest trip by car or plane, darker than the places your network or a walk reaches. Hover: "14 hours to the pin by car or plane".
Faint light lines run through the colors at 15 and 30 min, then 1, 2, 4, 8 and 16 h, pinned or hovering. In a second landing, one darker line goes round the part where transit beats the car or plane.

Picture: `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t8615\b-contours.png`. A typical player's save, pin at Nagoya station. Times are the game's own (its WASM run in node; cars and planes by the market's rules).
Top: the world. Below: the same city twice, the darker line counting parking (left, proposed) and driving alone (right).

Marks: [read] in the code, [ran] a scratch script here, [guess]. Nothing built, no game run. Neon's check: `T-8615-check.md`, all its gaps are settled below.

## Anita's words (12-31)
"could we make it so that if we wait long enough it just keeps computing for the whole world if pinned?" Then: "lets do B darker where you'd need car or plane"; "show light contour lines on the map [...] one at 15 min,
one at 30 min, etc. but farther apart for the later ones [...] maybe could just do like white at 0.1 opacity"; "a darker contour line for like the point at which car/plane beats out transit."

## Rule
With a pin, a place your network or a walk reaches keeps that time and its full color. Every other place shows the quickest trip by car or plane, at 60% of the color over the land gray.
- Real minutes, as the trip explorer gives long trips [read, `game/marketRule.ts`]:
  - car: `c.driveMin + c.crossings.reduce((s, x) => s + x.min, 0)`, never `total` (it mixes in money and parking);
  - plane: `flight.min`, which has the terminal, the wait, the flight and both airport drives the rows give. **At both ends a city with a flight uses only its own airports**, so between two city middles the map's plane time is the
    Trip panel's. A city without one (no airports in its row, or under 250 km from the other city) drives to or from the middle of a city that has one, and that city's own airport drive counts on top.
    1,523 of the 4,950 cities have no airports (Kyiv, Alexandria). The Trip panel shows no flight for those. (Changed after the review, orchestrator 12-31: an airport isn't at its city's middle, it is up to 5 hours away.)
- Past 24 h: one dark purple as now, full time in the hover. Stays dark: sea, land with nobody, lands without cities in the game (most of Africa), islands with no airport or road to one.
- Countries the player hasn't opened are filled too. Deactivated cities stay as today.

## Landing 1: the world, look B, the light lines
**Model**, new `app/src/map/travelWorld.ts`, on the page (no worker, no Rust):
1. Sources: the pin, and each of the 3,427 cities with flights at its middle, with its plane time. Planes land by the pin city's own airports; where it has none, at the 6 cities with flights quickest to drive from to the pin.
2. A cell's time is the least of the car all the way and its own city's plane, or without one each source plus the drive to it, on the same connected land. (By city instead it is a patchwork, 20 h beside 6 h [ran].)
3. Per city keep only the sources that can win in its box (best at its middle + twice the drive across the box), then test its cells against those. Exact.
4. **All of it in 4 ms slices, step 3 included**: a city's short list is made when that city's turn comes (about 0.13 ms each), never all 20M distances at once (0.45 s in one go here [ran]). Cities in view only, nearest the pin first.
5. Starts when pinned and today's picture is complete (`completeAt`). A new pin or unpinning stops the run at once; the last pin's world stays up until the new pin's first picture. Short lists stay for the pin, so a pan redoes cells only. Edits start nothing.

**Cells**: `app/src/game/world-cells.bin`, H3 resolution 5 cells with people, by city: 260,336 cells, 304 KB, 124 KB zipped [ran]. The script is written and reads back the same [ran]:
move `artifacts/trainworld/scratch/t8615/world_cells.py` to `pipeline/`; the format is at its top. The orchestrator runs it with `--tree` in the builder's tree. Load by `new URL("../game/world-cells.bin", import.meta.url)`.
Parents when zoomed out, children when zoomed in, down to 6 px. Outside `freeze.GAME` until the first freeze after 0.6.

**Drawing**: a second raster, `travel-world`, under today's.
- `mapRaster` gets a `before` parameter; `travel-world` goes in before `travel-time`. Without it, it would cover today's hexagons.
- It covers open cities too. While it is there, today's raster leaves cells with no way to the pin clear, so it shows through.
- The shade over unopened countries and outside the focused city is drawn above both rasters, so skip it while the map is open: `travelOpen.peek()` in `shadeLayer.ts` `render`, and `travelOpen` in its repaint effect. This also makes today's picture full color outside the focused city, as the docs already say.
- Pan or zoom: the old image stays, stretched by the map, until the new one is whole. Hover reads the minutes through the **drawn** image's box, never the live view.

**Light lines**, new `app/src/map/travelContours.ts`, for both rasters. Working code: `scratch/t8615/contour.mjs` (`soften`, `lines`).
- The colors stay one per cell. For the lines alone, take ln(1 + hours) at every 2nd to 4th pixel (half a cell, at least 2), blur it three times with a box one cell wide, over pixels that have a time, and blend between the samples.
  A pixel's opacity is how near it is to a level, divided by the slope, so lines are smooth and one width at every zoom.
- White at 30% on the bright part, 18% on the dark part, 1 CSS px wide, phone too (the image has one pixel per CSS pixel). At 18% they hardly showed on the pale colors [ran]. Two numbers in `travelState.ts`.
- No line is drawn where a sample has no time: lines stop at the edge of the bright part and at gaps, and run under the sea, which is drawn on top. Bright and dark are softened apart, so the jump between them makes no false line.
- While the world fills, lines wait for the last paint.

**Hover and click**
- `travelPointer`: deactivated and water exits stay first. Then, with a pin, an unopened country gives a point like any other, and the time comes from the world picture.
- `travelMinutes` and `travelTag` use the world's time when today's isn't finite (`!Number.isFinite`), since a cell with no way is Infinity there.
- A click in an unopened country already opens it today and clears the pin. Now it opens it (`showZoneRealm`) and puts the pin there. Country circles and opening by zooming in stay as they are.

## Landing 2: the darker line, right after, on its own (it needs Rust and the long tests)
- **Driving time near the pin**, for the line alone, comes from the trip explorer's own rule, not 85 km/h. New `travel_drives(cells, pin)` beside `travel_cells` in `travel_time.rs`, about 20 lines calling what `trip.rs` `explain` calls (`drive_min_f`, `place_min_per_km`,
  `park_mean`, `home_park_cell`): the drive and the explorer's Parking together. `TravelArea` gets `byCar`, answered in the same rows as today. Asked once per pin and resolution, of the pin's city alone: about 32,000 cells round Nagoya, 4 to 11 ms [ran], one pack that is already open.
- **Colors and hover keep landing 1's long-trip rule everywhere** (orchestrator, after the first build). With the explorer's drives in them, the pin's city was mottled: cells in its pack beside cells that only `world-cells.bin` has.
- **The line counts parking** (finding a space, and its price in minutes, as the explorer shows). Driving alone beats transit in 96% of the places the network reaches round Nagoya and 80% round Tokyo, so the line is a few specks (right half). With parking it is 17% and 9%,
  close to what the game's riders weigh (37% and 9%) [ran], and the line is one clean outline (left half). (Where my run stopped short, about a seventh of Nagoya's places, the picture uses the pin's parking alone.) Elsewhere: long-trip car + half the pin's parking, as the Trip panel splits a long trip's between two (`CAR_SHARED_BY`; changed after the review), or the plane as it is.
- Drawing: soften ln(other / transit), held to ±0.4, with every land pixel off the network counted as a win for the car. So the line closes round the part where transit wins instead of breaking into dashes at the network's edge.
  Black at 54% (90% of the picture's 60%), 2 px, blur 1.5 cells. The sea has no value, so the line stops there. That left short bits between the channels of a harbor: stretches and rings shorter than 6 cells are left out (orchestrator), unless the picture's edge cuts them (review).
  Drawn as a raster of its own, `travel-edge`, over today's once the world is whole; an edit redraws it with the new times.
- What the player sees in a city where the car wins almost everywhere (a pin in a suburb without a station): no line, or a small ring round a station. That is the true answer, so nothing more is added.
- **Where the two driving rules meet**, at the edge of the pin's city, only the line can jump: about 53 against 57 min at 50 km from Nagoya, 70 against 77 at 75 km. Worst from a rural or suburban pin: 30 against 44 min at 30 km [ran]. Left as it is.

**Settled (orchestrator, 12-31 22:20):** the darker line counts parking, as the trip explorer shows a drive (left in b-contours.png). Anita, 22:30: "yeha we can go with left and count parking. i liek the light lines. the dark contour line is a bit strong and we can maybe 60% its opacity". So the darker line was drawn at 60% of the opacity it has in the picture, and the light lines stay as pictured. Having seen Tokyo in the game, Anita, 01-01: "lets not do 60% and revert to 90%". It is at 90% of the picture's.

## Costs
| | Counted or measured | |
|---|---|---|
| Outlines, 6 px cells, 1900 x 1000 | 20,000 for the world, at most 43,500 | 0.1 to 0.4 s, in slices [ran] |
| World full | | about 1 s here, 5 to 10 s on a phone [guess] |
| A repaint, colors | 1.9M pixels | 17 ms [ran] |
| **Light lines, each repaint, today's hover picture too** | 12 passes over the samples, 1 over the pixels | **+20 ms at 1900 x 1000, +11 at 1300 x 920** [ran]; +34 for the whole world, once. Phone about 0.4M pixels, +15 ms [guess] |
| Memory | minutes and pixels | 15 MB here, about 3 MB on a phone |

So hovering pays about twice the painting per new picture, and no extra questions to the workers. Edits pay nothing until the picture repaints.

**Approximations**: within a city the drive to its middle is added to its airport drive; a whole city is on one land; nobody rests on a 30 h drive; the lines are softened by about a cell.

## Texts
| Where | Old | New |
|---|---|---|
| Hover, pinned, on a darker place (`travel.byOther`) | Nothing modeled here / No route to the pin | {time} to the pin by car or plane |

Nothing explains the darker line in words. Changelog, area other, `--note "follows c371"`: landing 1 "pin a point on the isochrone map and the rest of the world fills in with travel times by car and plane" and
"added contour lines to the isochrone map", in one item; landing 2 "a darker line on the isochrone map where driving or flying gets quicker than transit".
Docs: "Isochrone map" in `ui-demand-views.md` (scope, gaps, "without smoothing", "No journey includes driving"), a line each in `code-map.md`.

## Tests
- `travelWorld.test.ts` (new): whole pairs against the Trip panel's figures, Inverness and Kyiv among them; on 50 made-up cities the short lists give the same times as trying every source; other land gets none; the file's cells read back.
- `travelContours.test.ts` (new): a level through a plain slope comes out 1 px wide where it should; none across a gap. `travelState.test.ts`: the tag takes the world's time on NaN and on Infinity. No expected result changes.
- Landing 2: `travel_time/tests.rs`: `travel_drives` equals `trip`'s drive and parking for a few cells; `travelQueries.test.ts`: the drives come in the same rows and leave the network's times alone;
  `travelContours.test.ts`: the line closes where the times meet, and a small ring is left out; `travelWorld.test.ts`: the short lists hold with parking.
- One game check each (`play.mjs`, typical save): pin, zoom to the world, wait, screenshot; log time to full and the longest slice; hover and click an unopened country; lay one track while it fills. Commands: `node trainworld/checks/ts-test.mjs <file>`, typecheck; landing 2 also `agent_cargo.py wasm` and `test --full`.

## Order and time [guess]
1. Landing 1: 3 hours, a review, the landing. It can ship alone. 2. Landing 2: 1.5 to 2 hours and the long tests; if it slips, landing 1 is whole without it.
Later, not in either: the player's stations as sources (drive to a station, then ride), which shows drives riders don't make and is a yes of its own; the freeze writing the cell file.

## Production files
- `trainworld/pipeline/world_cells.py` (new)
- `trainworld/app/src/game/world-cells.bin` (new)
- `trainworld/app/src/map/travelWorld.ts` (new)
- `trainworld/app/src/map/travelWorld.test.ts` (new)
- `trainworld/app/src/map/travelContours.ts` (new)
- `trainworld/app/src/map/travelContours.test.ts` (new)
- `trainworld/app/src/map/travelTime.ts`
- `trainworld/app/src/map/travelPicture.ts`
- `trainworld/app/src/map/travelState.ts`
- `trainworld/app/src/map/travelState.test.ts`
- `trainworld/app/src/map/terrainTint.ts`
- `trainworld/app/src/map/shadeLayer.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-demand-views.md`
- `trainworld/docs/code-map.md`
- `trainworld/app/src/map/regionWater.ts`
- `trainworld/sim/src/demand/trip.rs`
- `trainworld/sim/src/demand/travel_time.rs`
- `trainworld/sim/src/demand/travel_time/tests.rs`
- `trainworld/app/src/workers/demandProtocol.ts`
- `trainworld/app/src/workers/demandWorkerTravel.ts`
- `trainworld/app/src/workers/travelQueries.test.ts`
