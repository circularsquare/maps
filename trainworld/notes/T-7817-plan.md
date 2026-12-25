# T-7817 plan: a camera move costs little, with all cities on too

Written 2026-12-25 against master 395f6cd8c, from notes/T-7817-measure.md, the measurer's CPU profiles and the code. No game was run for
it. Two landings, each on its own, in either order. No track rule rows added or removed.

**Differs from what was asked:** landing 1 also culls track, lines and stations, since they share the fault. Landing 2 still settles the
bubble names while the map moves, but only at the moments listed there.

## What is really wrong (goes further than the measurement)
1. **On the globe, everything past the horizon counts as on screen.** `mercToCss` gives NaN for a point behind the horizon, and all the
   corner tests (`TrainIndex.boxVisible`, `boxVisibility`) answer "on screen" for a NaN corner.
   - At zoom 11 the horizon is only about 750-810 km away. So the far lines of a big save all pass the line test, and then every one of
     their blocks is tested, four corners each.
   - Worked out with made-up cameras like MapLibre's and 4 km boxes spread over the region: master keeps 95.9% from Singapore and 91.7% from
     Tel Aviv. The test below keeps 0.01%.
   - It fits the measured counts at z11: Asia draws 6,414 station instances (3,207 stations, twice) and 7,803 trains, so nothing was culled.
2. **The corner test can also drop a box that is on screen.** A big box bows past its corners on the globe. In the same script it dropped 641
   of 46,797 boxes holding a drawn point. `TrainIndex` guards against it (`GLOBE_WIDE_U`), and so does `queryPoint`; `visibleRanges` doesn't.
3. **A globe pan also fires MapLibre's `zoom`.** So each frame of a z5 pan makes all bubbles again and settles the names twice
   (`render`, then `placeLabels` on `move`). In the 4 s Asia profile: `render` 1.29 s, `measureText` 0.67 s.
   Names up to a full screen outside the page are measured too, though they can never be placed.

## Landing 1: one test for "is this box on screen"

**Rule: a box is off screen only when all of it is outside one edge of the view or past the horizon, and a train's stretch is asked about
only when a train is on it, once per camera.**

- **The shared test** replaces both copies. `viewPlanes(lc, w, h, margin)` (new, gl.ts) turns the camera into 4 edges, plus the horizon.
  - Each edge is one sum over the position the shader's `project` uses: the flat part weighted 1 - t, the globe part weighted t. So flat,
    globe and the blend between zoom 11 and 12 are one formula with no branch.
  - A box is its middle plus a reach: half its sides on the flat part; on the sphere, 2 pi x half its diagonal (Mercator) x the largest
    cos(latitude) in the box, at most 2. It is off when middle plus reach is still outside one edge.
  - The horizon is used only from t 0.999, where the shader clips exactly there. In the blend the edges do the work.
  - Antimeridian: the sphere part wraps by itself, and the flat part uses the same local units as the shader. Tilt: edges are in clip space, so
    a point behind the camera needs no special case.
  - Script check: 300,000 random boxes and cameras (zoom 2-12, tilt to 60 degrees, five values of t, some past the antimeridian): none with a
    drawn point was called off screen. Script: C:\Users\anita\AppData\Local\Temp\claude\s\012984362534\scratchpad\t7817\planes.mjs.
- **trainCull.ts `TrainIndex`**
  - `updateCamera`: on a new camera, makes the planes and clears the answers. It tests nothing.
  - `query`: for each line, first skip hidden ones and those with no trips, then ask about the line's box, then only the blocks under each
    running train. Answers are kept as unasked / on / off until the camera changes.
  - `syncNetwork`: as now, but the line answers are one byte per line in place of the `visLines` list.
- **strokeLod.ts `boxVisibility`, `visibleRanges`**: take the planes in place of `project`, w, h and margin. "inside" is when the whole box
  clears every edge.
- **Callers**: `pickStrokes` (both margins), `StationIndex.query`, `drawBand` in toolMarks.ts (planes from the overlay's camera and the
  anchor `toScreen` uses), and the calls in rendererDraw.ts `strokeDraws`, `stationsPass`, `trainsPass`.
- **Why nothing simpler works.** Skipping lines with no trains fixes only the inactive case; with all cities on every far line still
  passes. Storing each corner's globe position costs 48 bytes a block and still tests every block. Treating NaN as off would hide wide
  boxes that reach over the horizon into view.

**Work per camera move, counted**

| | master | after |
|---|---|---|
| line boxes | every line, 4 corners | lines with trips, 1 middle |
| block boxes | every block of each line kept, 4 corners (on the globe nearly the whole save) | only blocks under a running train of a line on screen, once each |
| exp/sin/cos per box | 12 | 3, plus 2 exp for the cos(latitude) |

Still camera: no tests of blocks already asked about. Memory: nothing added per block (the 1 byte each has now stays); per line 1 byte replaces 4.
The builder reads the big save's block count (`blockVis.length`) and gives it in the report; it isn't known without a game.

**What the player will see:** the same picture, with smoother panning from about zoom 7 to 12 on the globe on big saves.

**Readers** (`grep` of app/src and checks)

| thing | readers | owner |
|---|---|---|
| `boxVisibility` | strokeLod.ts:128, toolMarks.ts:105 | strokeLod.ts |
| `visibleRanges` | rendererStrokes.ts:531, stationCull.ts:284 | strokeLod.ts |
| `TrainIndex.query` | rendererDraw.ts:1044 | trainCull.ts |
| `StationIndex.query` | rendererDraw.ts:637 | stationCull.ts |
| `lineBlocks` (unchanged) | trainCull.ts:131, pick.ts:318 | trainCull.ts |

`StationIndex.queryPoint` keeps its own corner test: it asks "near the pointer", runs once per pointer move, and its flat path needs no
projection. It is safe (NaN and wide boxes are kept) but slow on the globe. A follow-up, not this landing.

## Deletes
- `TrainIndex.boxVisible`, `pt`, `visLines`, `visLineCount`, `GLOBE_WIDE_U`, and the eager block loop in `updateCamera`.
- The corner loop in `boxVisibility`, and the `proj` closure in `StationIndex.query`.
- The `cam` and `a` parameters of both `query` functions where nothing else reads them.

### Production files, landing 1
- `trainworld/app/src/map/gl.ts#viewPlanes` (new function)
- `trainworld/app/src/map/strokeLod.ts#boxVisibility#visibleRanges`
- `trainworld/app/src/map/trainCull.ts#TrainIndex#GLOBE_WIDE_U#use`
- `trainworld/app/src/map/stationCull.ts#StationIndex#use`
- `trainworld/app/src/map/rendererStrokes.ts#pickStrokes#use`
- `trainworld/app/src/map/rendererDraw.ts#strokeDraws#stationsPass#trainsPass`
- `trainworld/app/src/map/toolMarks.ts#drawBand#use`
- `trainworld/app/src/map/viewPlanes.test.ts#*` (new)
- `trainworld/docs/architecture.md` ("Culled stations, bridges and trains")

**Done when** (App logic: typecheck, one game session, this measurement)
- The new test shows: over random boxes and cameras, none holding a point the shader draws is off screen, for flat, globe, blend, tilt and
  the antimeridian. It cites docs/architecture.md "Culled stations, bridges and trains". A silent miss here is a vanished train.
- `play.mjs do --file` with the measurer's `asiaA-more.js` and `bigA-more.js`, run before the first edit (that is master) and after, same
  Vite and saves. At `z11-base`: `draw` and `js` below master's and about those of master's `z11-no-traincull` in the same run; `tr`,
  `st` and `strokes` below master's.
- One screenshot each, before and after with the clock paused at the same minute: z11 Singapore, z8 tilted, z11.5, and a line at the horizon at
  z10. Same trains and lines.
- **Stop rule:** track and lines will now be gathered for the view on the globe, as they already are from zoom 12, which is main-thread work
  on some frames. If `draw` with everything in is above `draw` with only the train part in, stop and report both.

**Estimate: 75 minutes.** Opus: a wrong answer here is quiet. Changelog: one item (smoother panning on big saves).

## Landing 2: bubbles and their names follow the camera

**Rule: bubbles and names are made when what they show changes. In between, a camera move only carries them.**

Doable: yes. A plain move measures no text and chooses no places.

- **Bubbles are made again** (`build`) when figures, cities or settings change (the effects, as now), when the zoom has moved 1/50 of a
  level, when it crosses one of the file's zoom limits, and exactly at the end of a move. 1/50 is about 0.3 px on the biggest bubble. The
  drift of a globe pan then makes a few builds, not one a frame; a real zoom still makes them every frame.
- **Names are settled** (`settleLabels`, from `placeLabels`) when the bubbles' inputs change, at each tenth of a zoom level (`zq`, the
  step `spaceDots` uses), on resize, after a quarter of a view of movement, and when the move ends. The quarter view is there so
  that a long drag doesn't run out of names.
- **Otherwise names follow** (`followLabels`): each shown name, at most 8, keeps its offset from its bubble. One projection and one transform
  each, hidden when its bubble goes behind the globe.
- **One `move` handler** in place of `zoom` -> `render` and `move` -> `placeLabels`; `moveend` settles. `zoomed` stays as it is.
- **Text is measured once per text and font**: `textWidth(font, text)` in labelLayout.ts keeps widths until the font string changes, with a
  cap on entries. stationLabels.ts uses it in place of its own `measureText` call.
- **Names that can't be placed aren't measured**: a bubble more than its radius plus 5 px off the page fails all four positions today, so
  the cut in `placeLabels` and `flatBox` tightens from a screen's width to that. The result is the same.
- **Why not simpler:** the 100 ms throttle in map/moving.ts alone would still settle ten times a second and measure again.

**Gray for deactivated cities.** The color is decided in one place, the disc loop of `renderCities` (intercityView.ts).
- It becomes `zoneColour(id, rail, walk, rest, none)` (new, same file): `shareUnknown()` from palette.ts for an inactive city, else
  `bubbleColour`. That gray is already used for "train share not known yet" and has a light and a dark map value (160 and 190).
- Same size, same opacity, a plain disc with no blue dot inside (edge 1, not `edgeOf`).
- An unopened city stays a small opaque white dot with a gray rim, also if it is inactive. So: small and white is unopened, full size and gray
  is deactivated.
- What must agree: the city panel's title mark, which works out the same color itself (`CityInspector`), uses `zoneColour`. The hover
  leaves its mode bar out for an inactive city; today it has none only while no figures are held. The map has no legend for these
  bubbles, and the color setting shows no swatch of them.
- `isInactive` is read while drawing, so nothing is cached and nothing needs refreshing.

**What the player will see**
- While moving: names stay fixed to their bubbles and no longer flip sides or swap mid-drag. A name can slide off the edge with its bubble.
  A city coming into view gets its name after up to a quarter of a screen, or on stopping.
- Right after stopping: names settle once. One or two near the edges may appear or change side.
- Deactivated cities: gray bubbles where they were red.

**Readers:** `placeLabels`, `flatBox`, `texts` and `labelPool` are private to intercityView.ts. `labelFont`: intercityView.ts:265,
stationLabels.ts:425. `bubbleColour` for a whole city: intercityView.ts:426, CityInspector.tsx:91.

**Deletes:** the `zoom` -> `render` and `move` -> `placeLabels` listeners, the one-screen margin, the direct `measureText` calls in both files, and
`CityInspector`'s own color sum.

### Production files, landing 2
- `trainworld/app/src/map/intercityView.ts#startIntercityView#flatBox#use`, and `zoneColour` (new function)
- `trainworld/app/src/map/labelLayout.ts#textWidth` (new function)
- `trainworld/app/src/map/stationLabels.ts#StationLabels#use`
- `trainworld/app/src/ui/inspector/CityInspector.tsx#CityInspector#use`
- `trainworld/docs/ui-demand-views.md` ("Zoomed far out: one bubble per zone"), `trainworld/docs/architecture.md` ("While the camera moves")

**Done when** (App logic: typecheck, one game session, this measurement)
- Counted with temporary counters over the measurer's 4 s z5 pan, before the first edit and after: builds, settles, `measureText` calls and
  `labelFont` calls. After: no settle or measure on a frame that met none of the conditions above. Counters removed before the report.
- `asiaA-more.js` and `bigA-more.js`: `js` and `busy` at `z5-base` below master's in the same session.
- Screenshots with `asia-B.save`, light and dark: gray, white and colored bubbles on one map, and one mid-drag with names on their bubbles.

**Estimate: 60 minutes.** Sonnet: the choices are made here. Changelog: one item (gray, and smoother).

## Not asked for
- Settled by the orchestrator, 12-25: the hover of a deactivated city's bubble says "Inactive", the string its city panel already uses (reused, so no new text). It is in landing 2.

## Both landings
- **Edit time:** no work added per edit or preview. `syncNetwork` does what it does now.
- **Derived state:** landing 1, the answers per camera, cleared by the camera key and by a new network, as `blockVis` is today. Landing 2, the
  shown names' offsets, replaced at each settle; text widths depend only on text and font.
- **Goals:** none further away. Track 4 (trains drawn on their track) is untouched.
- **Overlap** (`overlap.mjs launch`, 12-25): landing 1's list is clear, t7802 holding only `placeMarks` in toolMarks.ts. Landing 2 must wait for
  t7788, which holds intercityView.ts and `CityInspector`. t7815 holds none of these files; t7738 has architecture.md open.
- **Not a figure to promise:** the measurement's readings were taken with all 14 cores busy, so only same-session comparisons count.

VERDICT: simplest
