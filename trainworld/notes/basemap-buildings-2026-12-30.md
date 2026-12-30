# Would dropping the base map's buildings help? (2026-12-30)

Anita: "would hiding the buildings in general help with performance at all? if so i'd like to maybe juts drop drawing them
entirely." No code changed. Scripts and tiles: `../artifacts/trainworld/scratch/basemap-buildings/` (`node count2.mjs tiles`).

## What draws them [read]
- One layer, `building` in `app/public/basemap/positron.json`: a flat fill with a 1 px outline, source layer `building`.
  Positron says from zoom 12, but none of 3,741 zoom 12 tiles kept from T-2192 holds any [measured], so they show from **zoom 13** in.
- Painted by `paintFor` in `app/src/map/basemap.ts`, both themes: 4% off the land colour (light: about #eee8df on #f3eee5),
  outline 8%. The Base map slider fades them. No setting of their own.
- Satellite: they stay under the imagery, seen only with the slider below 100%, but are built all the same.
- Why: they came with Positron and were repainted. No task, note or decision found asks for them.
- Nothing else reads them. Bus roads and road prices fetch the same tiles and read roads; station names read street and place
  names; Travel time reads `water`; the station buildings players draw are the game's own. Costs, the underground check, the
  schematic and thumbnails don't use the layer. The words "buildings" in docs/ui-map.md, docs/ui-panels.md and one
  translator note (`settingsTab.basemap` in context.json) would go.
- Travel time: cells drawn under the base map's water and roads are also under the buildings, which sit above `waterway`.

## Count [measured: one centre tile each for Tokyo, New York, Paris, Seoul, London, Houston; tiles of 2026-12-27]
"Built" is what MapLibre 6.13 makes of a tile, redone with its own steps (ring sorting, earcut). "Rest" is the other fills and
lines the game draws. Names, terrain, imagery and our own network are not counted.

| Tile | Zipped | Zipped bytes that are buildings | Building corners | Rest's corners | Buildings, graphics memory | Rest |
|---|---|---|---|---|---|---|
| Tokyo z13 | 139 kB | 30% | 28,094 | 32,447 | 383 kB | 390 kB |
| New York z13 | 106 kB | 35% | 23,269 | 11,606 | 309 kB | 135 kB |
| Paris z13 | 178 kB | 22% | 22,854 | 14,589 | 307 kB | 172 kB |
| Tokyo z14 | 407 kB | 30% | 70,124 | 22,835 | 792 kB | 281 kB |
| New York z14 | 459 kB | 24% | 51,755 | 11,797 | 600 kB | 146 kB |
| Paris z14 | 688 kB | 13% | 51,781 | 25,142 | 635 kB | 309 kB |
| All six, z13 | | 29% | 54% of all | | 57% of all, 291 kB a tile | |
| All six, z14 | | 19% | 72% of all | | 71% of all, 487 kB a tile | |

- By count of features they are few (0% at z13, 4% at z14): the tiles merge buildings into a few big shapes.
- Tiles stop at zoom 14; MapLibre builds the z14 tile again at each whole zoom past it (`reparseOverscaled`) [read].
- Per frame: 2 of the 15 to 26 draw calls a tile's fills and lines take [counted from the code, not traced].
- Earlier figures: panning Manhattan at z12-16 held 60 fps, 4.7 ms of main thread a frame, about 70% of it the base map
  (T-714, `notes/perf-survey.md`). No earlier measurement of a single base map layer was found.

## What it saves
- **Not drawing them**: all the shape work and graphics memory above. A screen of about 12 dense z14 tiles: roughly 6 MB
  [estimate, 12 x 487 kB]. Tiles appear sooner after a zoom or pan in a dense city [expected, not timed].
- **Not saved: the download.** The tiles are OpenFreeMap's, a third party's, and come whole. Leaving buildings out (29% of
  z13 bytes, 19% of z14) would mean making and hosting our own tiles.
- Trip calculation, edits and loading a save's figures don't touch this layer.
- Hiding against removing: MapLibre skips a hidden layer before building shapes, but still reads its feature list
  (`worker_tile.ts`), at most 1,257 features here. No real difference.

## What is lost
Zoom 13 in: the faint texture of city blocks, covering 16-69% of the ground in these tiles. Most use at 15 and closer, for
judging where a station sits among blocks. Roads, parks, water and names stay.

## Smallest change
Add `"building"` to `HIDDEN` in `app/src/map/basemap.ts` (used by `restyle`) and delete its line in `paintFor`; reword the comment
on `HIDDEN`; the doc words above. One screenshot at z15.
