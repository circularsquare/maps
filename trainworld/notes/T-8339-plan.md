# T-8339: no freeze when the map stops with a build tool out

**Call made mid-build, 12-30 00:04 (orchestrator, to t8339):** Neon's review passes the code but for one point: terrainTint.ts calls checkPatches() without import.meta.env.DEV, so the comparison (and up to 16 MB of kept pixels) is in a player's build. Gate it with import.meta.env.DEV && checkPatches(), as clockClient.ts does, and see that the whole verifier falls away with it. If you find it is one line, also repaint when the map is resized without a move (map 'resize'); if it is more, leave it and say so. Then the typecheck, terrainPaint.test.ts and gates, no new game run, and report.

**Calls after the check (orchestrator, 12-29; notes/T-8339-check.md, PASS WITH FIXES). They come before the text below:**
- Built after T-3418's landing 2 is on master. Its shared helpers for the image's box and drawing (`rasterBox`, `mapRaster`, `updateImage`) stay the one copy: move or reuse them, don't write `wanted` again. Read master's terrainTint.ts first.
- Hiding the wash keeps the image (visibility only), so putting the tool away and taking it out again paints nothing.
- Add the `timed(...)` calls around each paint and each slice, so the paints can be counted. Master's count of five for five short pans is taken from its code.
- Snapshot the terrain blocks with a margin of 500 m, since a hexagon at the image's edge can have its centre in the next block.

12-29, from reading master; no new run. The brown terrain wash is meant (docs/ui-map.md "The class tint"), not the relief shading.

## What exists

`redraw` in map/terrainTint.ts runs at each `moveend`, and 50 ms after a tool, theme or `terrainVersion` change. It goes through every pixel of one image, up to 2,048 a side, in one go: 85-137 ms in replays of Anita's save. In her recording 3.9 s are certain and 18.2 s more inferred, of 233.7 s.
- The image covers the view and half its size again on each side, so that a pan shows it. But the key it is kept by holds the view's exact box, so any move at all draws it again.
- `terrainVersion` goes up with every block that arrives, also one far from the image.
- `terrainGrids` never changes a block: `addTerrainGrid` skips one it has, and `dropTerrainGrids` only takes out (without a new version).

## Rule

The wash is drawn only when the screen would show something the kept image doesn't have, and never for longer than a slice at a time.

## What is kept, and what drops it

Kept: the last image shown, with its box, its pixels per world width, its theme, and the blocks missing when it was drawn. It is good while all of these hold; otherwise a new one is drawn:

| Must drop it | How it is seen |
|---|---|
| The view reaches outside the image | the view's box (without margin) inside the kept box |
| Zoomed in, so it would look coarser | pixels per world width now wanted at most 5% above the kept ones (on the globe a pan alone changes them a little) |
| Theme | the kept theme |
| A block that was missing has come | any key of the kept `missing` list now in `terrainGrids` |
| New map style (the source is made again, empty) | `add` clears it, as now |

A dropped block does not drop it: the block's classes are the world's and stay true. Tool off or Terrain off only hides it; the table is asked again when it shows.

## Steps

1. New `map/terrainPaint.ts`, no MapLibre in it: `wanted(view, size, theme)` (box, W, H: the sums of today's `redraw`), `stillGood(kept, view, wanted, has)` (the table), and `paint(job)`, today's pixel loop as a generator that yields after each 16 rows. The job takes the blocks its box touches once, at the start (`blocksTouching`), so a block dropped midway leaves no hole.
2. `terrainTint.ts`: `redraw` asks `stillGood` of the shown image, then of the one being drawn; when neither is good it starts a new job and stops the old one. Slices of 4 ms on `setTimeout(0)`, as `CellLevels` has them. The old image stays on the map until the new one is ready.
3. The end stays as it is (`putImageData`, `toBlob` or `encodePng`, `updateImage`), shown only if its job is still the newest. Only then does it become the kept one.
4. Dispose, `style.load` and hiding stop a running job; showing asks again.

Not chosen: a worker. It needs a second copy of the blocks, kept in step, for work that fits in slices.

## How it is shown to hold

- `?patch=check` (`checkPatches`, game/worldDiff.ts): every time an image is kept instead of drawn, and after every sliced draw, the same box is painted from nothing in one go and compared pixel by pixel; a difference is `console.error("T-8339 check: …")`. The page then keeps the pixels too, only in that mode. A block dropped since is read from the job's own blocks.
- In that mode also: the view lies inside the image shown.

## What could break, as a player would see it

- Brown missing at the screen's edge, or old brown after a theme change: the table above.
- Hexes a little soft after a small zoom in: at most 5%.
- After a long pan the new brown comes some tenths of a second later than now, the bare edge visible meanwhile. Today it comes with the freeze.

## Tests

- New `trainworld/app/src/map/terrainPaint.test.ts`, citing docs/ui-map.md "The class tint": `paint` in slices equals `paint` in one go, and equals `hexClass` at 500 points; `stillGood` for each row of the table, both ways (pan inside and past the margin, zoom in and out, theme, a missing block that comes, a block far away that comes, a sea block that never comes, a view over the 180th meridian); a block dropped during a paint leaves no hole.
- `npm run test:ts --prefix trainworld/app src/map/terrainPaint.test.ts`, `npm run check --prefix trainworld/app`.
- One game run with `?patch=check`, track tool, zoom 11 above Innsbruck (as checks/t1270-terrain.mjs): five pans inside the margin, two past it, zoom in and out, change theme, turn the tool off and on. No console error. One screenshot in each theme, the same as master's.
- `edit-work.mjs` is not needed: no worker changes.

## Done when (counted in that run with `timed`, against master)

Five pans inside the margin: 0 paints (master 5). A pan past it: 1 paint, in more than one slice. A block arriving outside the image: 0.

## Docs

docs/ui-map.md "The class tint": when it is drawn again, and in slices. docs/code-map.md: terrainPaint.ts beside terrainTint.ts.

## Production files

- `trainworld/app/src/map/terrainTint.ts`
- `trainworld/app/src/map/terrainPaint.ts`
