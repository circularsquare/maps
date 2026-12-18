# T-6976 plan: the hillshade's flat mask leaves the main thread (option 2), and what option 1 would cost

Written 12-18 against master 7028b3606 by p6976 (read-only). Paths under `trainworld/app/src/` unless they start
with `trainworld/`. Inputs: notes/T-6976.md (her calls), notes/T-6976-diagnosis.md (the measurements), notes/T-1881.md.
Nothing here was run except the tile count and size sample for part 1 (scratch: `p6976/count_tiles.py`).

Her rule: "lets investigate how much option 1 would cost and go with option 2 if 1 is a lot". Part 1 says option 1
is a lot (a 260 GB second copy of the world's height tiles to build, upload and pay for every month, redone on every
terrain rebuild); part 2 is the build.

## Part 1: option 1, pre-smoothed height tiles hosted on R2

What the game would load: the flattened tiles are z10, z11 and z12 only (`FLAT_MIN_Z` 10 in map/demFlat.ts; the
`terrain-dem` source's maxzoom is 12 in map/basemap.ts, MapLibre overzooms above). Below z10 the public tiles stay.

Method for the tile count: the 19,341 one-degree blocks in `data/terrain-world-v2` (the files exist only for land,
29.8% of the 64,800) are the land mask; a Web Mercator tile counts if its box meets any listed block. Bytes: HEAD of
40 random land tiles per zoom on the public Terrain Tiles bucket (mean, since storage sums).

| Item | Figure | Assumption marks |
|---|---|---|
| Land tiles z10 / z11 / z12 | 284,722 / 1,120,275 / 4,443,830 = **5.85 M** | counted; a tile with any land block counts whole |
| Bytes a tile (mean) z10 / z11 / z12 | 64 KB / 40 KB / 44 KB | (A1) 40-tile samples; smoothed PNGs assumed the same size (blurred heights add fraction bits, could be +-30%) |
| Total stored | **about 258 GB** | from the two rows above |
| Storage | **about $3.90 a month** ($0.015 per GB-month) | (A2) R2 list prices as in notes/T-2990.md; the 10 GB free tier is already used by the packs (16 GB in the bucket) |
| Upload, Class A | **about $26 one-off** (5.85 M PUTs at $4.50 a million), again on every terrain rebuild | (A3) one object a tile; a single PMTiles archive would make this near zero but needs a PMTiles reader for the hillshade |
| Reads, Class B | **$0.36 per million tile loads that reach R2**; at 17,218 plays a day (busiest of last 7, ops history 12-18) x 300 tile loads a play: 155 M loads a month. All from R2: **about $53 a month**; with 80% edge-cache hits: **about $8 a month** | (A4) 300 tile loads a play is a guess (the diagnosis saw ~100 tiles per 290 km pan); (A5) 80% hit ratio is a guess: the packs hit ~99% (26.9 M hits a day against 3.6 M R2 reads a month), but 5.85 M distinct tiles are a long tail |
| Egress | $0 | R2 has none |
| Build time | download 258 GB of source tiles (free AWS open data; about 6 h at 100 Mbit/s), smooth 5.85 M tiles (about 33-65 core-hours at 20-40 ms a tile: 4-8 h on 8 cores), 260 GB of local disk | (A6) line speed, per-tile cost and core count are guesses |
| Upload time | 258 GB: about 14 h at 40 Mbit/s up | (A7) her uplink is unknown |
| Agent time | a new pipeline stage, a hosting path, the game's source switch, attribution: about 2-3 h of agents plus a day of machine time | |

So: about **$26 and a day or two of machine time once** (again per terrain rebuild), then **about $4 storage plus
$8-53 reads a month**, growing with players. Against that, today's public tiles cost nothing. Option 2 below removes
the stutter on its own, so option 1 is not needed for speed: after option 2 the main thread does no per-pixel or
per-cell work for a hillshade tile, the same as a plain tile. What option 1 would add beyond that is not speed: the
smoothed shade showing before the terrain blocks arrive (no 1.5 s wait, no redraw pop) and no 8-neighbour downloads.

## Part 2: option 2

### Simplest model and invariant
- **Invariant: the main thread does no per-cell or per-pixel work for a hillshade tile.** It picks the blocks a tile
  touches and hands their class grids and the tile's bytes to `workers/demFlat.worker.ts`; the worker works out the
  flat mask and the flattened tile. The mask is byte-identical to master's (same cells, same mean, same bilinear).
- **Where the flatness is worked out, three ways weighed:**
  - Shipped in the packs or terrain files (her wording of option 2): a new field in every `.terrain` file, a world
    terrain rebuild, re-upload of the blocks, a pipeline and decoder change. Exact at block edges, but the most work.
  - Once per block when it is decoded, kept beside the grid (the diagnosis's fix (a)): a cell's 5 x 5 mean reaches 2
    cells into neighbour blocks, so each block's border ring is wrong until its neighbours arrive, and stale after
    they are dropped. That is derived state repaired on every block arrival and drop.
  - **Per tile in the worker (picked):** gather the tile's cell window (plus 2 cells of reach and 1 for the bilinear)
    from the grids into a 0/1 array, two running-sum passes give every cell's 25-cell count, then the same bilinear
    as now. About 75k cells on a z10 tile, a millisecond or so in the worker, beside a blur that already costs more.
    Nothing stored, nothing to repair, no pipeline or data change. The terrain classes never change during play, so
    working it out per tile from the grids is as good as storing it.
- Why nothing simpler works: raising `FLAT_MIN_Z` to 12 (the stopgap) drops the smoothing at z10-11, which she said to
  keep. Moving `flatMask` into the worker unchanged would also fix the main thread, but its per-cell `Map` and 25
  lookups a cell would make each z10 tile 50-450 ms of worker queue, so tiles would show their shade late.
- Track rules: none touched. Rows added 0, removed 0. Goals: none made less true.

### Changes
- **game/terrainBlocks.ts** (pure, worker-safe): gains `ClassGrid`, `classAt` and `mercLat`, moved from
  game/terrain.ts, which re-exports them so its readers don't change (as it already does for `BLOCK_CELLS`). The
  worker can't import game/terrain.ts (signals and lazy texts).
- **workers/demFlat.worker.ts**
  - `DemFlatIn` becomes two kinds: `mask` (id, z, x, y, the grids of the tile's blocks by key) and `flatten` (today's
    fields). `DemFlatOut` gains `mask?: Uint8Array | null`.
  - New `flatMask(z, x, y, grids)`: master's function moved here, its `seen` map and 25 `isFlat` calls a cell
    replaced by the window fill and two running-sum passes. Cells of a block not in `grids` count as not flat (as
    now); rows off the world count as not flat; columns wrap at 180 degrees (as now). `MASK_REACH` moves with it.
  - `onmessage` answers `mask` with the mask transferred back (null when none of the tile is flat), `flatten` as now.
- **map/demFlat.ts**
  - `flatMask`, `MASK_REACH` and the local `mercLat` go (`tileBox` imports `mercLat`).
  - `flattenDem`: after the grid wait, posts a `mask` request with the `terrainGrids` entries for `keys`, then
    continues as today (null mask: `noFlat`, return own; else fetch the 8 neighbours and post `flatten`). The two
    round trips keep master's "no neighbour downloads when nothing is flat".
  - `post` takes either kind. The grids are copied by `postMessage` (about 230 KB a block, 1-4 blocks a tile); if the
    after-probe shows `flattenDem` in any long frame, the fix is a worker-side copy of the grids sent once per block
    from `addTerrainGrid` and dropped in `dropTerrainGrids`, not more work per tile.
- **Not changed:** the grid wait (`gridsFor`, 1.5 s) and the redraw of provisional tiles; the diagnosis's "flatten one
  tile per task" is no longer needed, since a tile's main-thread share is now a few block lookups and a post.
- **Docs:** trainworld/docs/ui-map.md, the "Flat ground is drawn flat" sentence: the flatness is worked out in the
  worker from the tile's blocks. trainworld/docs/code-map.md: `demFlat.worker.ts` "flat-ground mask and blur".

### Readers, from a search
- `flatMask`: map/demFlat.ts:189 (only caller). Owner after: workers/demFlat.worker.ts.
- `classAt`, `ClassGrid`: game/terrain.ts:20-24, :57-60 (`hexClass`), :65, :86-99; map/demFlat.ts:10, :86, :93;
  map/terrainTint.ts:11, :102. Owner after: game/terrainBlocks.ts, re-exported.
- `mercLat`: game/terrain.ts:46, :51; map/demFlat.ts:54 (copy, goes), :58, :112; map/terrainTint.ts:11. Owner after:
  game/terrainBlocks.ts.
- `DemFlatIn`/`DemFlatOut`: map/demFlat.ts:8, :156-161, :202; workers/demFlat.worker.ts:11-12, :111-117.
- `demFlatStats` / `window.twDemFlat`: map/demFlat.ts:25-26, :177-205; trainworld/checks/t2901-terrain-world.mjs:136
  (reads `flattened`, kept).
- `flattenDem`: map/basemap.ts:27, :317 (signature unchanged).

## Deletes
- map/demFlat.ts: `flatMask`, `MASK_REACH`, the local `mercLat` copy (one of the duplicates T-2360 listed).

## What the player will see
Nothing different in the hillshade: the same smoothing at the same zooms, pixel for pixel. Panning and zooming into
new ground no longer hitches while the shade loads (on her Asia save that was 38 of 44 long frames on a zoom in and
out, and 59-61 of 62 on a long z9 pan). The other stalls the diagnosis lists (re-anchor on a city switch, the Lines tab
each game hour T-6999, the demand apply) stay; they are smaller and rarer and become what is left.

## Not asked for
- Option 1's one real extra is the smoothed shade appearing before the terrain blocks load (no redraw pop). Worth it
  for that alone? I'd say no at its cost.

## Edit time and derived state
- No edit-time work: this runs per hillshade tile, never per edit, preview, stop or line. No whole-world scan.
- Derived state: none. The mask is worked out from the grids on each tile, as now, only in the worker.

## Production files
- app/src/workers/demFlat.worker.ts#DemFlatIn#DemFlatOut#flatMask#onmessage
- app/src/map/demFlat.ts#flatMask#MASK_REACH#mercLat#flattenDem#post#tileBox
- app/src/game/terrainBlocks.ts#ClassGrid#classAt#mercLat
- app/src/game/terrain.ts#ClassGrid#classAt#mercLat (moved out, re-exported)
- trainworld/docs/ui-map.md, trainworld/docs/code-map.md

## Done command, checks, budget
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- **Same mask (stop rule):** a one-off scratch script (not a standing test) with master's `flatMask` copied in and the
  new one imported, both fed real blocks decoded with `decodeClassGrid` from `data/terrain-world-v2` (Leeds 53_-2,
  St Petersburg 59_30, and one Asia block on her save's network), every z10-z12 tile over those blocks, block subsets
  with one neighbour missing included: masks byte-equal. Any difference stops the build. Runs with `npx vite-node`
  from trainworld/app, so the builder is Claude.
- `node trainworld/checks/t2901-terrain-world.mjs` (its `twDemFlat.flattened > 0` read shows tiles still flatten).
- **The check she asked for, before and after in one run:** the diagnosis's probe (`artifacts/trainworld/scratch/
  d6976/`: probe.mjs, run.mjs, analyze.mjs) on master's build and the tree's, same machine and core pin: zoom 8 to 15
  and back at the network on Leeds, St Petersburg and Asia; the z9 700 km pan and the z10 empty-ground pan on Asia.
  Report long frames and their ms per scenario, master beside the tree. Done when no long frame in the tree's runs
  is attributed to `flattenDem` or the demFlat worker's reply (master: 13 / 21 / 38 on the zooms, 59-61 on the pan).
- Budget: "App logic" plus the probe she asked for (about 30-40 min of game checks, about half the diagnosis's 85).
  No benchmarks.

## Estimate and builder
- About 60-90 lines changed. App logic agents: median 13 min (agent_tokens stats); edit-speed median 26 min.
  **Build about 30-40 min, the before/after probe about 30-40 min: 60-80 min in one run.**
- **Builder: Claude Sonnet.** Not track work, the files are known, the mask check is pass/fail; vite-node needs
  Claude. The probe could be a separate Sonnet builder after landing if the run is long.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing in the shade; the hitch on new ground goes
gaps: none open; option 1 parked at about $26 once plus $12-57 a month and a 258 GB build, not needed for speed
