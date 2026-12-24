# T-7605 plan: regional satellite imagery shows only where it has a picture

By reading, plus seven map tiles fetched on 12-23 (kept in `artifacts/trainworld/scratch/orchestrator/orch15/reports/tiles/`). Nothing was built or run. Paths are from `trainworld/`. Lines are master's; the release tree r051 has the same file.

## Cause (confirmed on the tiles)

`app/src/map/basemap.ts` 116-123 stacks three imagery layers: Sentinel-2 for the world, with Japan's (GSI) and the US's (USGS) on top. The two regional ones are asked for over a plain rectangle, and where they have no picture they don't say so: they answer 200 with a painted tile, which covers the world layer.

| Tile | Answer | What it is |
|---|---|---|
| Japan's, Sihwa Lake, zoom 13 | 200, 2,475 bytes | White land and navy sea in coarse blocks. The white is (254,252,255), exactly the commonest color in Kim Min-seok's picture |
| World, same place | 200 | A good picture, hidden under it |
| Japan's, same place, zoom 15 | 404 | Correct; the map then keeps showing the zoom 13 tile |
| US, southern Quebec, zooms 10 and 13 | 200, 2,419 and 872 bytes | All white, all clear. The 3,000-byte test (line 108) already drops these |
| US, on the Quebec border, zoom 9 | 200, 25,973 bytes | Real picture with a white strip across the top. Too big for the test, so the strip shows |

- Japan's layer has no test at all. The rectangle also takes in Korea, the Russian coast and part of China's.
- The US test is by tile size, so it can't handle a tile that is part picture. Zoomed out, one such tile covers hundreds of kilometers. Toronto, Vancouver and Tijuana are the same case.

Connor sent no picture, so that he saw this strip is likely, not proven.

## The rule

**A regional picture covers the world picture only where it has one.** Decide by pixel, from the tile itself: not by rectangle, country outline or tile size.

## What changes

1. **One protocol for regional imagery** replaces `twusgs`: it takes a source id, fetches the tile, and clears the pixels the server painted as "nothing here".
2. **Each regional source lists its blank colors** in `SAT_SOURCES`: Japan (254,252,255) and (7,36,104); the US (255,255,255). Match within about 6 per channel, since the tiles are JPEG.
3. **Only flat areas count.** An 8 by 8 block is blank when all 64 pixels match; then matching pixels touching a blank block join it, so edges are clean. White roofs, snow and small bright spots stay as they are.
4. **The answer:**
   - No blank block: the bytes as they came, untouched.
   - All blank or already clear: a 404 as today, so the world layer shows.
   - Part blank: an `ImageBitmap` with those pixels clear. MapLibre 6.13 takes one from a protocol as it is (`util/image_request.ts` `doImageRequest`, read).
5. Delete `USGS_BLANK_BYTES` and its test.
6. Keep `bounds`: they save requests far from Japan and the US.
7. Japan's painted sea near Japan's own coast goes clear too, and the world picture's sea shows. That is wanted: one sea color.

**Rejected**
- Smaller rectangles: Korea, Russia and Japan overlap in every rectangle, and land borders can't be cut that way.
- Country outlines: the game loads them only for places in play, and a tile on a border still needs cutting.

## Production files

- trainworld/app/src/map/basemap.ts
- trainworld/docs/ui-map.md

If the pixel work is over about 40 lines, give it its own file, `trainworld/app/src/map/satTiles.ts`.

## Docs

`docs/ui-map.md` "Satellite": replace what it says about USGS blanks with the rule.

## Proof

Typecheck, and one game run with Satellite on, Base map slider at 100%, light theme. Pictures:
1. Sihwa Lake, 126.72 E 37.24 N, zoom 12 and 14: Sentinel imagery, no white or navy blocks.
2. Quebec border, 72.4 W 45.05 N, zoom 8: no white strip.
3. Tokyo and Manhattan, zoom 15: sharp as before, no holes in white roofs.

## What could go wrong

- **Speed:** each regional tile is now decoded once more to read its pixels. Measure one tile in the game run. If it is over about 5 ms, first skip tiles whose four corners and center aren't blank colors only if that can't miss a strip; otherwise do the work off the main thread.
- **Privacy browsers** (Brave, LibreWolf, Firefox with fingerprint protection) add noise to pixels read from a canvas. `map/canvasRead.ts` `canvasReadsTrue` says whether reads can be trusted. Where they can't, leave the regional layers out: the world picture everywhere beats blocks. Check that the noise also spoils the answered picture; if it does, that is a second reason.
- **Holes in real pictures:** snowfields in Hokkaido or the Rockies that are flat white show the world picture underneath instead. Harmless: same place, a little softer.
- **Fading imagery:** a clear pixel shows the world layer at the same slider setting, so brightness matches.
- The servers may change their blank colors. The blocks then come back; nothing else breaks.

## Player text

None. One changelog item (fix): the satellite map shows imagery in Korea and along the US border.

Size: one landing, about 60 lines.
