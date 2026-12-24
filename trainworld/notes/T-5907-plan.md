# T-5907 plan: the shade is a mask of stored shapes

## Call made mid-build, 12-24
The orchestrator's: each grown realm shape is clipped to the ungrown union of all zones, its holes filled. Realms still overlap
each other by 50 m, so no crack can show between them, and no shape reaches out to sea past the zones' own edge, so a focused zone has no pale strip along its coast.
At a hidden realm's land border the strip stays (master is off by up to 300 m there either way). "Its edge sits 50 m further out" below now holds only there.

By reading and offline counts, 2026-12-24. No game run. Counts come from the scripts in artifacts/trainworld/scratch/t5907/.

## The rule
**The shade is one world-wide cover, and it is left out wherever a stored clear shape is drawn. Nothing ever computes "the world minus the zones".**

- The outlines file gets stored clear shapes, keyed by the realms they need: `luzon`, or `laos+thailand+vietnam` for dead space those three enclose.
- A clear shape counts once every realm in its key is shown. The focused zone's own boundary and sea are the other clear shape.
- Each frame the shapes mark the stencil (a per-pixel mark the map's canvas already has). Then the cover shades each unmarked pixel once.
- A bad triangle can only be wrong inside its own shape: none has the world's edge as a corner.

**What this does for the goal:** it removes the fault two earlier bands shared (T-1025, T-1617) and the 12 double-darkened zones in point 4 below.
Palawan's band was not reproduced, so this is not a proven fix for that report.

## Where the diagnosis is wrong
1. **Masking zone by zone would make new dark spots.** Zones inside one realm leave 10,884 enclosed holes, 9,471 under 1 km2. Today's cut
   clears them on purpose (`unionHoles`). A mask of zones would shade them all. Hence realm shapes with their holes filled.
2. **Zone rings are also worse to draw.** All zones have 1,531,519 vertices, the stored shapes 343,074. Earcut covers the wrong area on 76
   of 7,214 zone rings (they cross themselves), and on 0 of the 2,032 stored shapes.
3. **"No private `frameRenderContext` needed" is false.** MapLibre remembers whose tile masks are in the stencil (`currentStencilSource`).
   Without `clearStencil()` through that handle, the next layer of the same source draws through our marks. The handle exists in 6.13.0
   (render/painter.ts:107, frame_render_context.ts:207).
4. **The focus shade is a weaker suspect than it says.** I ran `tw-city-outside`'s shape through MapLibre's tiling and earcut offline. Palawan
   (`pty`) is right at zooms 5 to 8. Of 1,100 other zones at zoom 7, none has a band. 12 have small patches shaded twice (Kyiv the
   largest, 1,831 pixels in one 512 by 512 tile). So expect step 0 to be clean.

## Why a band can't happen
- **Very small islands:** one under a pixel may stay shaded far out, as now. It can't leave a line.
- **Tile seams, zooms between tile levels:** the shade has no tiles and no rounding to a tile's grid. Every zoom draws the same triangles.
- **Overlapping or touching shapes:** marking a pixel twice is the same as once. Each realm shape is stored 50 m larger, so neighbors overlap.
- **Holes:** stored filled. Dead space between realms is a shape of its own (1,033 today), clear when all its realms are shown, as now.
- **Land and sea of the focused zone:** 33 of 59 coastal zones sampled have small gaps between them (12.8 km2 at most). The pipeline adds those
  gaps to the zone's `water`.
- **180 degrees:** no shape reaches it (-160.3 to 178.6). On the flat map the cover is one rectangle over every world copy, so it has no seam.
  On the globe it is a 64 by 64 grid running one column past its start. The stencil lets a pixel be shaded once only.
- **Cracks between triangles:** two triangles that share an edge are split at the same point, or not at all. T-1617's line fits a break of that rule:
  today's realm shade for Japan has a 20 degree edge with 23 other triangles' corners partway along it (tkind.mjs; along 45.67 N, not the 128.43 E line she saw on October's data). The stored shapes have none.
  - **Halving for the globe** (`cutForGlobe` in shadeLayer.ts) keeps the rule. A triangle is done only when all its edges are at most `GLOBE_EDGE`, and it is
    only ever split at the middle of an edge longer than that. So an edge's own two ends decide whether and where it splits, and both neighbors
    do the same. The new code keeps one middle vertex per edge, so both use the same one. Checked: no split edge survives whole on either side.
  - **Earcut** can break it by dropping a corner that lies exactly on a line. That happens on 0 of the 2,032 stored shapes, and on 3 edges in the
    4,560 exact zone boundaries I got through (`dhi`, `knx`, `bhb`). Those three could still show a pixel-thin line. Left as is.

## Graphics card
| | Now | After |
|---|---|---|
| Contexts, framebuffers, textures | none of its own | none |
| Shader programs | 1 small one, plus MapLibre's fill | the same small one, a few lines shorter |
| Stencil | MapLibre always asks for one (ui/map.ts:4208) and marks its tiles in it; the realm shade clears it twice a frame | same buffer, same two clears |
| Buffers, Japan shown | 218 KB | 85 KB |
| Buffers, every realm shown (a map start, until the first station) | 6.6 MB, uploaded again when globe and flat change over | 6.9 MB, uploaded once |
| Buffers, focused zone | MapLibre tiles, in view only | 25 KB median, 0.4 MB Palawan, 2.9 MB the largest (`nod`) |
| Draws a frame | shade triangles, plus a tile mask and a fill per tile | the shapes in view, then two covers |

- Memory: 8 bytes a vertex, measured from the shape's own corner and drawn by index (now 48 bytes a triangle).
- Overdraw: shown ground gets one stencil write with color off. Shaded ground costs what it does now. Two MapLibre layers go. This is no fix for lost graphics (T-7628), but adds no shader, context or framebuffer.
- The one place it costs more: a very large focused zone at street zoom sends all its triangles, where tiles sent only those in view. For `nod` that is
  147,000 vertices a frame, for the median zone 1,257. Shapes out of view are skipped by box.

## What the player sees
**Same:** both colors and opacities in the light and dark map, hard edges without softening, the shade over land and water, under labels, track and
the zone outlines' focus lines. Same circles, hovers and clicks. A focus change still swaps in one step, and an unloaded focus is still fully shaded (T-904).

**Different, all small:**
- The realm shade moves from above the zone outlines (0.7 px lines) to below them. Its edge sits 50 m further out, half a pixel at zoom 10.
- A hidden realm enclosed by shown ones is shaded like any hidden realm. By reading, today it is cleared.
- A focused zone still loading is gray because its shape isn't marked yet. Its sea is gray too until it loads. Now only the land is.
- The double-dark patches from point 4 go. No strings change. One changelog item (schematic area, `--fix`).

## Step 0, before any code
`node trainworld/checks/play.mjs start pty --port <the builder's own Vite>` on unchanged master code, realm shown, `pty` focused, light, Terrain off, view 118.74 E, 9.74 N, zoom 7.5, one shot.
- **Clean (expected):** juna's band was most likely the old border between `pup` and `rxa`, merged into `pty` on 12-08, but that stays unproven. Note it and build on.
- **A band:** hide `tw-city-outside`, then `tw-realms-inactive`, in the same game. If it goes with either, this plan covers it: build, and shoot the
  same view after. If it goes with neither, stop and report the layer. Don't patch Palawan.

## Landing 1: the stored shapes (data; the game ignores them)
- `zone_outlines.py`: one helper, `solid(polys)` (union, grown 50 m, outer rings only, `geom.unite`). It makes each realm's shape, the gaps left in
  the union of all realms keyed by the realms they touch, and the land and sea gaps added to `water`. New key `shapes`, same ring format: the file grows by about a fifth.
- `write_realms` puts a shape in the file of the first realm in its key: all its realms are shown, so all their files are loaded.
- `vite.config.ts`: delete `splitOutlinesByRealm`, a second copy of that split (the folder is always written now). A build fails if `outlines.json`
  has no `shapes`, since without them the whole world would be shaded. `REALMS_DEF`, `REALM_IDS` and `REALM_BY_COUNTRY` go with it.
- **Check:** the script itself stops if a shape is invalid or a zone's inside point is outside its realm's shape. A worker isn't allowed to run
  `zone_outlines.py` (checked), so the orchestrator runs it after landing. Landing 2 needs that data, and a release needs a freeze made after it.

## Landing 2: the mask, and the old way deleted
- `main.ts` owns the one layer: it makes it, adds it to the map first and hands it to the three starters below, so none of them adds a shade layer.
  t7630 holds main.ts for now, so this landing waits for it or rebases on it.
- `shadeLayer.ts`: one layer, `tw-shade`, where `tw-city-outside` is now. Bit 1 marks shown realms, bit 2 the focused zone. Then the `inactive` cover
  where bit 1 is unset and the `outside` cover where bit 2 is unset. World copies move the center in doubles, not in the shader. If the
  handle in point 3 is missing, it draws nothing and logs once.
- `shadeMesh.ts` and `shadeMesh.worker.ts` (new): rings to vertices and indices by earcut, rings without area dropped, long edges halved for the globe.
  One small worker replaces two. On the main thread if it can't start.
- `coarseOutlines.ts` packs and merges `shapes` as it does `zones`. `realmOverlay.ts`, `cityBoundaries.ts`, `zoneLoading.ts`: take the layer from `main.ts` and say which shapes are clear, nothing else about the shade.
- **Goes:** boundaryGeometry.ts lines 190-810 (`ShadeCut`, `unionHoles`, `keyhole`, `outsideZones`, `outsideCity`, `outsideOutline`, `unionOutline`,
  `footprintRings`, their helpers), `shade.worker.ts`, `focusShade.worker.ts`, `shadeCutter`, the sea worker code, the `tw-city-outside` and
  `tw-zone-loading` sources and layers, `shadePaint`, `followShade`, `outsidePaint`. About 950 lines out and 350-450 in over both landings (estimate).
- **Readers, searched in app, checks, tools and pipeline:** only the files above. `cityGeometry` and `OutlineEdges` stay. `tw-city-focus` (read by `checks/city-browser.mjs`) and the `twZoneLoading` debug read stay too.
- **Docs:** ui-map.md, zones.md (Realms), ui-demand-views.md (loading gray), code-map.md, memory-breakdown.md, architecture.md, world-run.md.
- **Check:** typecheck and one game run: Palawan at zoom 7.5; Laos, Thailand and Vietnam shown at zoom 5, flat and globe; one coast at zoom 13, dark.
- **After the landing, not the builder's:** headless Chrome never showed T-1617's line, so one look on 8800 with Anita's card: Tsushima, 128.43 E,
  zooms 7 and 12, Japan and Korea shown. A line there means two triangles split a shared edge differently: fix that split, never the drawing.
- No edit, trial or save path is touched, and the game keeps no derived state: the shapes are written with the outlines they come from.

## Production files
trainworld/app/src/main.ts
trainworld/pipeline/zone_outlines.py
trainworld/app/vite.config.ts
trainworld/app/src/map/shadeLayer.ts
trainworld/app/src/map/shadeMesh.ts
trainworld/app/src/workers/shadeMesh.worker.ts
trainworld/app/src/workers/shade.worker.ts
trainworld/app/src/workers/focusShade.worker.ts
trainworld/app/src/map/boundaryGeometry.ts
trainworld/app/src/map/coarseOutlines.ts
trainworld/app/src/map/realmOverlay.ts
trainworld/app/src/map/cityBoundaries.ts
trainworld/app/src/map/zoneLoading.ts
trainworld/app/src/game/shadeTable.ts
trainworld/app/src/game/shades.ts
